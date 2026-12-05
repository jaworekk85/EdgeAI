"""Run three explicit CPU policies under two residency modes, using existing assets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from edge_ai.config import ExperimentConfig, read_yaml
from edge_ai.controllers.spec import AdaptiveSpec, VariantBinding
from edge_ai.datasets.manifest import DatasetManifest
from edge_ai.datasets.stream import ConditionedStream, ManifestStream
from edge_ai.devices.profile import capture_device_profile
from edge_ai.profiling.adaptive import profile_adaptive
from edge_ai.records.schema import RunRecord
from edge_ai.records.store import ResultStore
from edge_ai.reference import (
    load_prepared,
    load_reference_config,
    reference_experiment,
    with_baseline,
)
from edge_ai.reporting.adaptive import read_oracle_report, write_oracle_report
from edge_ai.reporting.render import render_reports
from edge_ai.utils.artifacts import ArtifactIdentity, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, positive, safe_name, to_dict, validate_types


@dataclass(frozen=True)
class AdaptiveSuite:
    experiment: str
    runtime: Literal["onnxruntime", "pytorch"]
    threshold: float
    warmup_iterations: int

    def __post_init__(self):
        validate_types(self)
        safe_name(self.experiment, "adaptive experiment")
        positive(self.warmup_iterations, "warmup iterations", zero=True)
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")


def worker(config, manifest, workspace):
    private = config.workload.privacy == "private"
    stream = ConditionedStream(
        manifest, workspace, config.workload.conditions, config.workload.frame_rate, config.seed,
        private=private,
    ) if config.observe_conditions else ManifestStream(manifest, workspace, private=private)
    bindings = config.adaptive.catalog
    sizes = [item.artifact.verify(workspace, private=private).stat().st_size for item in bindings]
    if config.model.runtime == "onnxruntime":
        from edge_ai.runtimes.onnxruntime import ONNXRuntime

        runtimes = {item.model.id: ONNXRuntime(workspace, item.artifact, config.execution,
                                              private=private) for item in bindings}
        packages = ("onnxruntime", "numpy", "Pillow", "psutil")
    else:
        from edge_ai.runtimes.pytorch import PyTorchRuntime

        runtimes = {item.model.id: PyTorchRuntime(workspace, item.artifact, config.execution,
                                                private=private) for item in bindings}
        packages = ("torch", "torchvision", "numpy", "Pillow", "psutil")
    provenance = capture_provenance(workspace, runtime_packages=packages)
    if config.model.runtime == "pytorch":
        provenance.runtime_versions["pytorch"] = provenance.runtime_versions["torch"]
    return profile_adaptive(
        config, manifest, runtimes, stream.batch, provenance=provenance,
        device=capture_device_profile(), model_file_bytes=sum(sizes),
    )


def execute_worker(config, manifest, workspace):
    """One isolated process; shared by ordinary adaptive and condition suites."""
    with tempfile.TemporaryDirectory(prefix="edge-adaptive-") as temporary:
        request = Path(temporary) / "request.json"
        response = Path(temporary) / "response.json"
        request.write_text(
            json.dumps(dict(config=to_dict(config), manifest=to_dict(manifest))), encoding="utf-8",
        )
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "worker", "--workspace", str(workspace),
             "--request", str(request), "--response", str(response)],
            capture_output=True, text=True, timeout=110,
        )
        if completed.returncode:
            raise RuntimeError(f"adaptive worker failed: {completed.stderr}")
        return from_dict(RunRecord, json.loads(response.read_text(encoding="utf-8")))


def run(suite, prepared, workspace, reference_config):
    from edge_ai.models.variant import ModelVariant

    reference = load_reference_config(reference_config, workspace)
    assets = load_prepared(prepared, reference, workspace)
    by_arch = {item["model"]["architecture"]: item for item in assets["variants"]}
    catalog = tuple(VariantBinding(
        replace(from_dict(ModelVariant, by_arch[name]["model"]), runtime=suite.runtime),
        from_dict(ArtifactIdentity, by_arch[name][suite.runtime]),
    ) for name in ("mobilenet_v3_small", "mobilenet_v3_large"))
    manifest = from_dict(DatasetManifest, assets["manifest"])
    store = ResultStore(workspace)
    output = []
    for residency in ("all", "one"):
        records = []
        for policy, static_id in (("static", catalog[0].model.id),
                                  ("static", catalog[1].model.id), ("threshold", None)):
            spec = AdaptiveSpec(catalog, catalog[0].model.id, catalog[1].model.id,
                                policy, residency, static_id, suite.threshold)
            config = reference_experiment(
                reference, catalog[0].model, catalog[0].artifact, manifest,
                assets["manifest_path"], experiment=suite.experiment,
            )
            config = replace(config, adaptive=spec, protocol=replace(
                config.protocol, warmup_iterations=suite.warmup_iterations,
            ))
            record = execute_worker(config, manifest, workspace)
            records.append(with_baseline(record, records[0] if records else None))
            print(f"Profile complete: {spec.name}", flush=True)
        reports = render_reports(records)
        paths = [store.write(record, reports=reports) for record in records]
        oracle = write_oracle_report(workspace, paths[0], paths[1])
        read_oracle_report(workspace, oracle)
        for path in paths:
            print(path, flush=True)
        print(f"Offline oracle: {oracle}", flush=True)
        output.extend(paths)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "worker"))
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/adaptive_cpu.yaml"),
    )
    parser.add_argument("--reference-config", type=Path,
                        default=Path("configs/experiments/reference_cpu.yaml"))
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--response", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    if args.command == "worker":
        if args.request is None or args.response is None:
            parser.error("worker requires --request and --response")
        data = json.loads(args.request.read_text(encoding="utf-8"))
        record = worker(from_dict(ExperimentConfig, data["config"]),
                        from_dict(DatasetManifest, data["manifest"]), workspace)
        with args.response.open("x", encoding="utf-8") as stream:
            json.dump(to_dict(record), stream, allow_nan=False)
    else:
        if args.prepared is None:
            parser.error("run requires verified --prepared assets; no implicit downloads")
        config_path = workspace_file(workspace, args.config.as_posix())
        if not config_path.is_relative_to(workspace / "configs"):
            parser.error("public suite configuration must be under configs/")
        suite = from_dict(AdaptiveSuite, read_yaml(config_path))
        run(suite, (workspace / args.prepared).resolve(strict=True), workspace,
            args.reference_config)


if __name__ == "__main__":
    main()
