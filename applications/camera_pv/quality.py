"""One bounded masked-ROI training/INT8 experiment with separate threshold days."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from applications.camera_pv.benchmark import benchmark, metrics_from_record
from applications.camera_pv.improvement import (
    finish,
    free_scores,
    read_document,
    reference,
    reserve,
    select_threshold,
)
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.pklot import Selection, load_manifest, prepare_subset
from applications.camera_pv.train import (
    TrainingSpec,
    load_trained,
    prepare_manifests,
    train,
    write_json,
)
from edge_ai.compression.quantization import quantize_onnx
from edge_ai.compression.recipe import CompressionRecipe
from edge_ai.compression.spec import CompressionSpec
from edge_ai.datasets.classification import ClassificationManifest
from edge_ai.records.store import ResultStore
from edge_ai.reporting.comparison import comparison_rows
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict


def freeze(workspace: Path, plan_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    inputs = {
        key: reference(workspace, Path(plan[key]))
        for key in (
            "development_selection",
            "fresh_selection",
            "training_config",
            "baseline_trained",
            "baseline_decision",
        )
    }
    resolved = {
        key: json.loads((workspace / inputs[key]["path"]).read_text(encoding="utf-8"))
        for key in ("development_selection", "fresh_selection", "training_config")
    }
    used = set()
    for name in ("official_selection.json", "fresh_selection.json", "sample_selection.json"):
        path = Path("applications/camera_pv") / name
        inputs[name] = reference(workspace, path)
        used.update(json.loads((workspace / path).read_text())["day_splits"])
    development = from_dict(Selection, resolved["development_selection"])
    fresh = from_dict(Selection, resolved["fresh_selection"])
    spec = from_dict(TrainingSpec, resolved["training_config"])
    fixed_rule = {"max_error_among_predicted_free": 0.01, "min_recall_free": 0.5,
                  "min_predicted_free": 50, "minimum_threshold": 0.5}
    if (
        development.purpose != "development_only"
        or fresh.purpose != "evaluation_only"
        or development.crop_mode != "polygon_mask"
        or fresh.crop_mode != "polygon_mask"
        or set(fresh.day_splits) & (used | set(development.day_splits))
        or spec.checkpoint_rule != "free_recall_at_risk"
        or spec.max_parameters > 20000
        or plan["threshold_rule"] != fixed_rule
    ):
        raise ValueError("quality protocol violates bounded/disjoint data design")
    output = reserve(workspace, "camera_pv_quality_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            **resolved,
            "plan_source": plan_ref,
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    return output


def checked_assets(workspace: Path, protocol: dict, trained: Path) -> dict:
    assets = load_trained(workspace, trained)
    if assets["privacy"] != "public" or assets["config"] != protocol["training_config"]:
        raise ValueError("quality experiment requires frozen public training recipe")
    manifest = assets["manifests"]["train"]
    source = workspace_file(workspace, manifest["source_manifest_path"])
    digest = manifest["source_manifest_sha256"]
    marker = json.loads((source.parent / "complete.json").read_text(encoding="utf-8"))
    if marker != {"manifest_sha256": digest} or sha256_file(source) != digest:
        raise ValueError("quality training source completion/hash mismatch")
    # Preparation already verified all pixels/labels. Check the bound immutable source
    # here; inference/quantization independently verify every crop they actually use.
    selection = from_dict(Selection, json.loads(source.read_text(encoding="utf-8"))["selection"])
    if to_dict(selection) != protocol["development_selection"]:
        raise ValueError("quality training source differs from frozen selection")
    metadata = json.loads((workspace / assets["training"]["path"]).read_text())
    if datetime.fromisoformat(metadata["provenance"]["captured_at_utc"]) < datetime.fromisoformat(
        protocol["provenance"]["captured_at_utc"]
    ):
        raise ValueError("quality training predates frozen protocol")
    return assets


def train_frozen(workspace: Path, protocol_path: Path, prepared: Path) -> Path:
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    parking = load_manifest(workspace, prepared)
    if private or to_dict(parking.selection) != protocol["development_selection"]:
        raise ValueError("prepared development data differ from public frozen plan")
    return train(workspace, prepared, from_dict(TrainingSpec, protocol["training_config"]))


def quantize(workspace: Path, protocol_path: Path, trained: Path) -> Path:
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    if private:
        raise ValueError("quality INT8 currently requires public inputs")
    assets = checked_assets(workspace, protocol, trained)
    if assets.get("precision", "fp32") != "fp32":
        raise ValueError("INT8 requires original FP32 training output")
    training = from_dict(ClassificationManifest, assets["manifests"]["train"])
    count = min(protocol["plan"]["quantization"]["calibration_samples"], len(training.samples))
    if count < 2:
        raise ValueError("INT8 calibration requires at least two inputs")
    indices = [i * (len(training.samples) - 1) // (count - 1) for i in range(count)]
    calibration = replace(training, samples=tuple(training.samples[i] for i in indices))
    for split in ("validation", "calibration"):
        calibration.require_disjoint(from_dict(ClassificationManifest, assets["manifests"][split]))
    evaluation = from_dict(ClassificationManifest, assets["manifests"]["validation"])
    batches = tuple(
        evaluation.batch(workspace, i)[0] for i in range(min(32, len(evaluation.samples)))
    )
    output = reserve(workspace, "camera_pv_quality_int8", False)
    identity, spec = quantize_onnx(
        from_dict(ArtifactIdentity, assets["onnx"]),
        from_dict(CompressionSpec, assets["nominal"]),
        CompressionRecipe("parking_int8", "int8"),
        output / "onnx",
        workspace=workspace,
        verification_batches=batches,
        calibration=calibration,
        evaluation=evaluation,
    )
    write_json(
        output / "prepared.json",
        {
            **assets,
            "precision": "int8",
            "onnx": identity,
            "nominal": spec,
            "float_prepared": reference(workspace, trained),
            "quality_protocol": reference(workspace, protocol_path / "protocol.json"),
        },
    )
    write_json(
        output / "complete.json",
        {
            "prepared_sha256": reference(workspace, output / "prepared.json")["sha256"],
        },
    )
    return output / "prepared.json"


def decide(workspace: Path, protocol_path: Path, trained: Path) -> Path:
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    if private:
        raise ValueError("quality decision currently requires public inputs")
    assets = checked_assets(workspace, protocol, trained)
    run = benchmark(workspace, trained, split="calibration")
    record = ResultStore(workspace).read(run)
    labels = [s["label"] for s in record.dataset_manifest["samples"]]
    point = select_threshold(labels, free_scores(record), protocol["plan"]["threshold_rule"])
    output = reserve(workspace, "camera_pv_quality_decision", False)
    write_json(
        output / "decision.json",
        {
            **point,
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "trained": reference(workspace, trained),
            "record": reference(workspace, run / "metrics.json"),
            "checkpoint_sha256": assets["checkpoint"]["sha256"],
            "onnx_sha256": assets["onnx"]["sha256"],
            "role": "threshold-only calibration days, disjoint from checkpoint validation",
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("decision.json",))
    return output


def prepare_fresh(workspace: Path, protocol_path: Path, source: Path) -> Path:
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    if private:
        raise ValueError("quality evaluation currently requires public inputs")
    selection = from_dict(Selection, protocol["fresh_selection"])
    output = reserve(workspace, "camera_pv_quality_evaluation", False)
    for name, mode in (("masked", "polygon_mask"), ("box", "box")):
        prepared = prepare_subset(
            workspace,
            source,
            replace(selection, crop_mode=mode),
            source_description="quality preregistered fresh evaluation",
        )
        manifests, data_private, _ = prepare_manifests(
            workspace,
            prepared,
            from_dict(TrainingSpec, protocol["training_config"]),
            splits=("test",),
        )
        if data_private:
            raise ValueError("fresh public protocol cannot consume private data")
        write_json(output / f"{name}.json", manifests["test"])
    finish(output, ("masked.json", "box.json"))
    return output


def operating_metrics(record, threshold):
    if threshold is None:
        return None
    labels = [s["label"] for s in record.dataset_manifest["samples"]]
    return occupancy_metrics(labels, [0 if p >= threshold else 1 for p in free_scores(record)])


def assess(workspace: Path, protocol_path: Path, decisions: list[Path], runs: list[Path]) -> Path:
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    if private or len(decisions) != 2 or len(runs) != 3:
        raise ValueError("quality assessment requires public baseline/FP32/INT8 evidence")
    store = ResultStore(workspace)
    records = [store.read(workspace / path) for path in runs]
    baseline, fp32, int8 = records
    if [r.config.model.precision for r in records] != ["fp32", "fp32", "int8"]:
        raise ValueError("quality assessment expects old FP32, new FP32, then new INT8")
    comparison_rows([fp32, int8])
    expected_days = set(protocol["fresh_selection"]["day_splits"])
    lineages = []
    for index, record in enumerate(records):
        if record.config.workload.split != "test" or record.config.workload.privacy != "public":
            raise ValueError("assessment requires public test records")
        parking = load_manifest(
            workspace, Path(record.dataset_manifest["source_manifest_path"]).parent
        )
        if set(parking.selection.day_splits) != expected_days:
            raise ValueError("assessment dates differ from preregistered holdout")
        selection = from_dict(Selection, protocol["fresh_selection"])
        if index == 0:
            selection = replace(selection, crop_mode="box")
        if parking.selection != selection:
            raise ValueError("fresh ROI selection differs from the frozen pipeline")
        lineages.append(
            [
                (s.timestamp, s.slot_id, s.occupied, s.image.sha256, s.annotation.sha256)
                for s in parking.samples
                if s.occupied is not None
            ]
        )
    if lineages[0] != lineages[1] or lineages[1] != lineages[2]:
        raise ValueError("pipeline comparison requires identical source frames/slots/labels")
    frozen_baseline = protocol["inputs"]["baseline_trained"]
    if reference(workspace, Path(frozen_baseline["path"])) != frozen_baseline:
        raise ValueError("baseline preparation changed after preregistration")
    old = load_trained(workspace, Path(frozen_baseline["path"]))
    if baseline.config.artifact.sha256 != old["onnx"]["sha256"]:
        raise ValueError("baseline is not the frozen old model")
    old_decision = protocol["inputs"]["baseline_decision"]
    if reference(workspace, Path(old_decision["path"])) != old_decision:
        raise ValueError("old operating point changed")
    thresholds = [json.loads((workspace / old_decision["path"]).read_text())["threshold"]]
    decision_refs = []
    for decision_path, record in zip(decisions, (fp32, int8)):
        decision, decision_private = read_document(workspace, decision_path, "decision.json")
        if (
            decision_private
            or decision["protocol"] != reference(workspace, protocol_path / "protocol.json")
            or record.config.artifact.sha256 != decision["onnx_sha256"]
            or record.config.model.weights_digest != decision["checkpoint_sha256"]
        ):
            raise ValueError("operating point/checkpoint/protocol mismatch")
        for key in ("record", "trained"):
            if reference(workspace, Path(decision[key]["path"])) != decision[key]:
                raise ValueError("decision input hash mismatch")
        fitted = store.read(workspace / Path(decision["record"]["path"]).parent)
        assets = checked_assets(workspace, protocol, Path(decision["trained"]["path"]))
        if (fitted.config.workload.split != "calibration"
                or fitted.dataset_manifest != assets["manifests"]["calibration"]
                or fitted.config.artifact.sha256 != decision["onnx_sha256"]):
            raise ValueError("threshold may only use reserved calibration days")
        point = select_threshold(
            [s["label"] for s in fitted.dataset_manifest["samples"]],
            free_scores(fitted),
            protocol["plan"]["threshold_rule"],
        )
        if any(point[k] != decision[k] for k in ("status", "threshold", "metrics")):
            raise ValueError("decision disagrees with calibration evidence")
        for test_record in records:
            if datetime.fromisoformat(
                test_record.provenance.captured_at_utc
            ) < datetime.fromisoformat(decision["provenance"]["captured_at_utc"]):
                raise ValueError("fresh inference predates frozen operating points")
        thresholds.append(decision["threshold"])
        decision_refs.append(reference(workspace, decision_path / "decision.json"))
    rows = {}
    costs = {}
    for name, record, threshold in zip(("old_box", "new_fp32", "new_int8"), records, thresholds):
        rows[name + "_argmax"] = metrics_from_record(record)["model"]
        rows[name + "_threshold"] = operating_metrics(record, threshold)
        costs[name] = {
            "parameters": record.config.model.compression.parameters,
            "onnx_bytes": record.memory.model_file_bytes,
            "mean_model_ms": record.timings.summary(1)["mean_s"] * 1000,
            "peak_process_rss_bytes": record.memory.peak_ram_bytes,
        }
    drop = (fp32.quality - int8.quality) * 100
    goals_met = {}
    rule = protocol["plan"]["threshold_rule"]
    for name in ("old_box", "new_fp32", "new_int8"):
        metric = rows[name + "_threshold"]
        passed = False
        if metric is not None:
            matrix = metric["confusion_true_rows_predicted_columns"]
            risk = metric["error_fraction_among_predicted_free"]
            passed = (risk is not None and risk <= rule["max_error_among_predicted_free"]
                      and metric["recall_free"] >= rule["min_recall_free"]
                      and matrix[0][0] + matrix[1][0] >= rule["min_predicted_free"])
        goals_met[name] = passed
    output = reserve(workspace, "camera_pv_quality", False, result=True)
    value = {
        "rows": rows,
        "costs": costs,
        "thresholds": thresholds,
        "fresh_days": sorted(expected_days),
        "int8_accuracy_drop_pp": drop,
        "fresh_operating_goals_met": goals_met,
        "int8_accuracy_gate_passed": drop
        <= protocol["plan"]["quantization"]["max_accuracy_drop_pp"],
        "protocol": reference(workspace, protocol_path / "protocol.json"),
        "decisions": decision_refs,
        "runs": [reference(workspace, p / "metrics.json") for p in runs],
        "provenance": capture_provenance(workspace),
        "limits": "combined data/ROI/checkpoint change; one camera; two test days; "
        "no measured energy; "
        "crop generation and threshold overhead outside inference timing; RSS is process RAM",
    }
    write_json(output / "assessment.json", value)
    lines = [
        "# Masked ROI / expanded data / operating-point selection / INT8",
        "",
        f"Fresh days: {', '.join(sorted(expected_days))}",
        f"INT8 accuracy drop: {drop:.4f} pp; gate: {value['int8_accuracy_gate_passed']}",
        f"Fresh operating goals met: {goals_met}",
        "These are empirical fractions, not statistical guarantees on future days.",
        "",
        "| Method | Accuracy | Balanced accuracy | False free | Error among free | Free recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metric in rows.items():
        if metric is None:
            lines.append(f"| {name} | no feasible calibration threshold | | | | |")
        else:
            risk = metric["error_fraction_among_predicted_free"]
            risk_text = "unavailable" if risk is None else f"{risk:.4%}"
            lines.append(
                f"| {name} | {metric['accuracy']:.4%} | {metric['balanced_accuracy']:.4%} | "
                f"{metric['false_free_count']} | {risk_text} | {metric['recall_free']:.4%} |"
            )
    lines += [
        "",
        "| Model | Parameters | ONNX bytes | Mean CPU ms | Peak process RSS bytes |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, cost in costs.items():
        lines.append(
            f"| {name} | {cost['parameters']} | {cost['onnx_bytes']} | "
            f"{cost['mean_model_ms']:.4f} | {cost['peak_process_rss_bytes']} |"
        )
    lines += ["", value["limits"], ""]
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    finish(output, ("assessment.json", "report.md"))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("--plan", type=Path, default=Path("applications/camera_pv/quality_plan.json"))
    for name, argument in (
        ("train", "prepared"),
        ("quantize", "trained"),
        ("decide", "trained"),
        ("prepare-fresh", "source"),
    ):
        p = commands.add_parser(name)
        p.add_argument("--protocol", type=Path, required=True)
        p.add_argument(f"--{argument}", type=Path, required=True)
    p = commands.add_parser("assess")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--decisions", type=Path, nargs=2, required=True)
    p.add_argument("--runs", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "freeze":
        output = freeze(workspace, args.plan)
    elif args.command == "train":
        output = train_frozen(workspace, args.protocol, args.prepared)
    elif args.command == "quantize":
        output = quantize(workspace, args.protocol, args.trained)
    elif args.command == "decide":
        output = decide(workspace, args.protocol, args.trained)
    elif args.command == "prepare-fresh":
        output = prepare_fresh(workspace, args.protocol, args.source)
    else:
        output = assess(workspace, args.protocol, args.decisions, args.runs)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
