"""Nine fixed CPU policy/condition runs with explicit robustness comparison."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from run_adaptive_cpu import execute_worker

from edge_ai.conditions.schedule import validate_conditions
from edge_ai.conditions.spec import Condition
from edge_ai.config import read_yaml
from edge_ai.controllers.spec import AdaptiveSpec, VariantBinding
from edge_ai.datasets.manifest import DatasetManifest
from edge_ai.models.variant import ModelVariant
from edge_ai.records.conditions import verify_condition_inputs
from edge_ai.records.store import ResultStore
from edge_ai.reference import (
    load_prepared,
    load_reference_config,
    reference_experiment,
    with_baseline,
)
from edge_ai.reporting.render import render_reports
from edge_ai.utils.artifacts import ArtifactIdentity, workspace_file
from edge_ai.utils.serialization import from_dict, positive, safe_name, validate_types


@dataclass(frozen=True)
class InputProfile:
    name: Literal["clean", "static", "scheduled"]
    conditions: tuple[Condition, ...]

    def __post_init__(self):
        validate_types(self)
        scheduled = any(c.schedule for c in self.conditions)
        if (self.name == "clean") != (not self.conditions) or (
            self.name == "scheduled"
        ) != scheduled:
            raise ValueError("input profile label differs from its condition behavior")


@dataclass(frozen=True)
class ConditionSuite:
    experiment: str
    runtime: Literal["onnxruntime", "pytorch"]
    threshold: float
    warmup_iterations: int
    frame_rate: float
    profiles: tuple[InputProfile, ...]

    def __post_init__(self):
        validate_types(self)
        safe_name(self.experiment, "condition experiment")
        positive(self.frame_rate, "logical frame rate")
        positive(self.warmup_iterations, "warmup iterations", zero=True)
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")
        if tuple(p.name for p in self.profiles) != ("clean", "static", "scheduled"):
            raise ValueError("bounded suite requires clean, static and scheduled profiles in order")
        for profile in self.profiles:
            validate_conditions(profile.conditions, self.frame_rate)


def run(suite, prepared, workspace, reference_config):
    reference = load_reference_config(reference_config, workspace)
    assets = load_prepared(prepared, reference, workspace)
    by_arch = {item["model"]["architecture"]: item for item in assets["variants"]}
    catalog = tuple(VariantBinding(
        replace(from_dict(ModelVariant, by_arch[name]["model"]), runtime=suite.runtime),
        from_dict(ArtifactIdentity, by_arch[name][suite.runtime]),
    ) for name in ("mobilenet_v3_small", "mobilenet_v3_large"))
    manifest = from_dict(DatasetManifest, assets["manifest"])
    records, clean, profile_inputs = [], {}, {}
    for profile in suite.profiles:
        for policy, static_id in (("static", catalog[0].model.id),
                                  ("static", catalog[1].model.id), ("threshold", None)):
            spec = AdaptiveSpec(catalog, catalog[0].model.id, catalog[1].model.id,
                                policy, "all", static_id, suite.threshold)
            config = reference_experiment(reference, catalog[0].model, catalog[0].artifact,
                                          manifest, assets["manifest_path"],
                                          experiment=suite.experiment)
            config = replace(
                config, adaptive=spec, observe_conditions=True,
                workload=replace(config.workload, conditions=profile.conditions,
                                 frame_rate=suite.frame_rate),
                protocol=replace(config.protocol, warmup_iterations=suite.warmup_iterations),
            )
            record = execute_worker(config, manifest, workspace)
            observations = tuple(f.observation for f in record.adaptive.frames)
            if profile.name in profile_inputs and observations != profile_inputs[profile.name]:
                raise ValueError("conditioned inputs differ across policy runs")
            profile_inputs[profile.name] = observations
            key = (policy, static_id)
            baseline = clean.get(key) if profile.name != "clean" else (
                records[0] if records else None
            )
            record = with_baseline(record, baseline)
            if profile.name == "clean":
                clean[key] = record
            records.append(record)
            print(f"Profile complete: {profile.name} / {spec.name}", flush=True)
    reports = render_reports(records, allow_mismatch=True)
    store = ResultStore(workspace)
    paths = [store.write(record, reports=reports) for record in records]
    for path in paths:
        verify_condition_inputs(workspace, path)
        print(path, flush=True)
    print("Condition replay complete: 9 runs; all input fingerprints reverified", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path,
                        default=Path("configs/experiments/conditions_cpu.yaml"))
    parser.add_argument("--reference-config", type=Path,
                        default=Path("configs/experiments/reference_cpu.yaml"))
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    config_path = workspace_file(workspace, args.config.as_posix())
    if not config_path.is_relative_to(workspace / "configs"):
        parser.error("suite configuration must be under configs/")
    suite = from_dict(ConditionSuite, read_yaml(config_path))
    run(suite, (workspace / args.prepared).resolve(strict=True), workspace, args.reference_config)


if __name__ == "__main__":
    main()
