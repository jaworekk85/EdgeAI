"""Frozen parking classifier inference with the CPU profiler and immutable result store."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.model import ARCHITECTURE
from applications.camera_pv.train import load_trained
from edge_ai.compression.spec import CompressionSpec
from edge_ai.config import ExecutionSettings, ExperimentConfig
from edge_ai.datasets.classification import ClassificationManifest
from edge_ai.datasets.workload import Workload
from edge_ai.devices.profile import capture_device_profile
from edge_ai.evaluation.classification import top1_correct
from edge_ai.models.variant import ModelVariant
from edge_ai.profiling.protocol import ProfilingProtocol
from edge_ai.profiling.runner import profile_cpu
from edge_ai.records.classification import ClassificationTrace
from edge_ai.records.schema import RunRecord
from edge_ai.records.store import ResultStore, new_run_id
from edge_ai.reporting.comparison import baseline_changes, comparison_rows
from edge_ai.reporting.render import render_reports
from edge_ai.runtimes.onnxruntime import ONNXRuntime
from edge_ai.utils.artifacts import ArtifactIdentity, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict


def metrics_from_record(record: RunRecord) -> dict:
    labels = [s["label"] for s in record.dataset_manifest["samples"]]
    predictions = [
        max(range(len(row)), key=row.__getitem__) for row in record.classification.logits
    ]
    metrics = occupancy_metrics(labels, predictions)
    groups = defaultdict(lambda: ([], []))
    for sample, prediction in zip(record.dataset_manifest["samples"], predictions):
        day = Path(sample["path"]).parent.name
        groups[day][0].append(sample["label"])
        groups[day][1].append(prediction)
    return {
        "model": metrics,
        "always_occupied_reference": occupancy_metrics(labels, [1] * len(labels)),
        "by_day": {day: occupancy_metrics(*values) for day, values in groups.items()},
        "threshold": "argmax logits (two classes); no test tuning",
        "scope": "per labeled prepared crop; camera/cropping/radio outside measurement",
    }


def benchmark(
    workspace: Path, trained: Path, *, split="test", evaluation: Path | None = None,
    baseline: Path | None = None,
) -> Path:
    workspace = workspace.resolve(strict=True)
    assets = load_trained(workspace, trained)
    private = assets["privacy"] == "private"
    if split not in assets["manifests"] and evaluation is None:
        raise ValueError("requested split requires an explicit evaluation manifest")
    manifest = from_dict(
        ClassificationManifest, assets["manifests"].get(split, assets["manifests"]["validation"]),
    )
    if evaluation is not None:
        evaluation = (workspace / evaluation).resolve(strict=True)
        private |= evaluation.is_relative_to((workspace / "private").resolve())
        evaluation = workspace_file(
            workspace, evaluation.relative_to(workspace).as_posix(), private=private,
        )
        override = from_dict(
            ClassificationManifest, json.loads(evaluation.read_text(encoding="utf-8")),
        )
        if (override.split != split or override.class_names != manifest.class_names
                or override.transform != manifest.transform or override.seed != manifest.seed):
            raise ValueError("evaluation override differs in split/classes/transform/seed")
        old_days = {
            Path(row["path"]).parent.name
            for name in ("train", "validation", "calibration") if name in assets["manifests"]
            for row in assets["manifests"][name]["samples"]
        }
        if split == "test" and old_days & {Path(s.path).parent.name for s in override.samples}:
            raise ValueError("evaluation days overlap training/validation")
        manifest = override
    manifest.verify(workspace, private=private)
    artifact = from_dict(ArtifactIdentity, assets["onnx"])
    identifier = (
        "parking_ds_cnn" if assets["architecture"] == ARCHITECTURE else assets["architecture"]
    )
    if assets.get("precision") == "int8":
        identifier += "_int8"
    variant = ModelVariant(
        identifier,
        "tiny_depthwise_separable", "classification",
        f"local_training:{assets['training']['path']}#sha256={assets['training']['sha256']}",
        artifact.checkpoint_sha256, assets.get("precision", "fp32"),
        from_dict(CompressionSpec, assets["nominal"]),
        manifest.transform.size, "onnxruntime", assets["architecture"],
    )
    config = ExperimentConfig(
        f"camera_pv_{split}" if split != "test" else "camera_pv_classifier",
        assets["config"]["seed"], variant,
        Workload(
            "classification", "dataset", manifest.source_manifest_path, manifest.transform.size, 1,
            privacy="private" if private else "public", split=split,
            subset="labeled crops; complete selected days",
            manifest_sha256=manifest.digest(),
        ),
        protocol=ProfilingProtocol(warmup_iterations=10, iterations=len(manifest.samples)),
        artifact=artifact, execution=ExecutionSettings(),
    )
    provenance = capture_provenance(
        workspace, runtime_packages=("onnxruntime", "numpy", "Pillow", "psutil"),
    )
    logits = []

    def score(output, label):
        logits.append(tuple(float(x) for x in output[0]))
        return top1_correct(output, label)

    runtime = ONNXRuntime(workspace, artifact, config.execution, private=private)
    result = profile_cpu(
        runtime, config, lambda i: manifest.batch(workspace, i, private=private), score=score,
    )
    record = RunRecord(
        new_run_id(config), config, provenance, capture_device_profile(), result.timings,
        result.memory, result.run_duration_s, end_to_end_timings=result.end_to_end_timings,
        quality_metric="top1_accuracy", quality=result.quality, schema_version=7,
        dataset_manifest=to_dict(manifest), classification=ClassificationTrace(tuple(logits)),
    )
    if baseline is not None:
        previous = ResultStore(workspace).read(workspace / baseline)
        comparison_rows([previous, record])
        config = replace(config, baseline_id=previous.run_id,
                         changed_components=tuple(sorted(baseline_changes(previous, record))))
        record = replace(record, config=config, run_id=new_run_id(config))
    details = metrics_from_record(record)
    reports = render_reports([record])
    comparison = json.loads(reports["comparison.json"])
    comparison["application"] = {"camera_pv": details, "training": assets["training"]}
    reports["comparison.json"] = json.dumps(comparison, indent=2, allow_nan=False).encode()
    metrics = details["model"]
    report = [
        "", "## Parking occupancy", "", details["scope"], "",
        f"Classes: 0=free, 1=occupied. Unlabeled crops excluded. Frozen model; split={split}.",
        "", f"Balanced accuracy: {metrics['balanced_accuracy']:.6f}",
        f"Macro F1: {metrics['macro_f1']:.6f}",
        f"False-free count: {metrics['false_free_count']}",
        f"False-free rate among occupied: {metrics['false_free_rate_on_occupied']:.6f}",
        f"Error fraction among predicted free: {metrics['error_fraction_among_predicted_free']}",
        "", "Confusion matrix: true rows / predicted columns; order free, occupied.",
        json.dumps(metrics["confusion_true_rows_predicted_columns"]), "",
        "Always-occupied decision reference (not another network or measured runtime):",
        json.dumps(details["always_occupied_reference"], sort_keys=True), "",
        "Single camera, five predefined spaces, daytime; no field or hardware energy validation.",
    ]
    reports["report.md"] += ("\n".join(report) + "\n").encode()
    return ResultStore(workspace).write(record, reports=reports)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "calibration", "test"), default="test")
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    path = benchmark(Path.cwd(), args.trained, split=args.split, evaluation=args.evaluation,
                     baseline=args.baseline)
    print(f"Classifier result: {path.relative_to(Path.cwd()).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
