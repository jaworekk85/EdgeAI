"""Frozen improvement protocol, validation diagnostics and derived decision assessment."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.pklot import Selection, load_manifest
from applications.camera_pv.train import TrainingSpec, load_trained, prepare_manifests, write_json
from edge_ai.records.store import ResultStore, new_run_id
from edge_ai.reporting.comparison import comparison_rows
from edge_ai.utils.artifacts import sha256_file, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict


def reference(workspace: Path, path: Path, *, private=False) -> dict:
    path = (workspace / path).resolve(strict=True)
    path = workspace_file(workspace, path.relative_to(workspace).as_posix(), private=private)
    return {"path": path.relative_to(workspace).as_posix(), "sha256": sha256_file(path)}


def reserve(workspace: Path, name: str, private: bool, *, result=False) -> Path:
    tree = "results" if result else "artifacts"
    parent = (workspace / (f"private/{tree}" if private else tree) / name).resolve()
    if (
        not parent.is_relative_to(workspace)
        or parent.is_relative_to((workspace / "private").resolve()) != private
    ):
        raise ValueError("improvement artifact privacy/path mismatch")
    path = parent / new_run_id({"kind": name})
    path.mkdir(parents=True, exist_ok=False)
    return path


def finish(path: Path, names: tuple[str, ...]) -> None:
    write_json(
        path / "complete.json", {"files": {name: sha256_file(path / name) for name in names}}
    )


def read_document(workspace: Path, path: Path, name: str) -> tuple[dict, bool]:
    path = (workspace / path).resolve(strict=True)
    private = path.is_relative_to((workspace / "private").resolve())
    if not path.is_relative_to(workspace):
        raise ValueError("improvement document escapes workspace")
    marker = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    if name not in marker["files"]:
        raise ValueError("improvement completion marker does not bind requested document")
    for relative, digest in marker["files"].items():
        file = workspace_file(
            workspace, (path / relative).relative_to(workspace).as_posix(), private=private
        )
        if not file.is_relative_to(path) or sha256_file(file) != digest:
            raise ValueError("improvement document hash/path mismatch")
    return json.loads((path / name).read_text(encoding="utf-8")), private


def freeze(workspace: Path, plan_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_path = (workspace / plan_path).resolve(strict=True)
    private = plan_path.is_relative_to((workspace / "private").resolve())
    plan = json.loads(
        workspace_file(
            workspace,
            plan_path.relative_to(workspace).as_posix(),
            private=private,
        ).read_text(encoding="utf-8")
    )
    inputs = {}
    for key in ("baseline_trained", "training_config", "fresh_selection"):
        candidate = (workspace / plan[key]).resolve(strict=True)
        private |= candidate.is_relative_to((workspace / "private").resolve())
        inputs[key] = reference(workspace, candidate, private=private)
    data = workspace / plan["development_data"] / "manifest.json"
    private |= data.resolve().is_relative_to((workspace / "private").resolve())
    inputs["development_manifest"] = reference(workspace, data, private=private)
    fresh = json.loads((workspace / inputs["fresh_selection"]["path"]).read_text())
    old = json.loads(data.read_text(encoding="utf-8"))
    if set(fresh["day_splits"]) & set(old["selection"]["day_splits"]):
        raise ValueError("fresh dates overlap previously used development days")
    if fresh.get("purpose") != "evaluation_only":
        raise ValueError("fresh data must be explicitly evaluation-only")
    output = reserve(workspace, "camera_pv_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "training_config": json.loads(
                (workspace / inputs["training_config"]["path"]).read_text()
            ),
            "fresh_selection": fresh,
            "provenance": capture_provenance(workspace),
            "protocol_source": reference(workspace, plan_path, private=private),
        },
    )
    finish(output, ("protocol.json",))
    return output


def free_scores(record) -> list[float]:
    if record.schema_version != 7 or record.dataset_manifest["class_names"] != ["free", "occupied"]:
        raise ValueError("operating points require binary parking classification evidence")
    scores = []
    for free, occupied in record.classification.logits:
        maximum = max(free, occupied)
        numerator = math.exp(free - maximum)
        scores.append(numerator / (numerator + math.exp(occupied - maximum)))
    return scores


def prepare_evaluation(workspace: Path, protocol_path: Path, prepared: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    parking = load_manifest(workspace, prepared)
    expected = from_dict(Selection, protocol["fresh_selection"])
    if parking.selection != expected:
        raise ValueError("evaluation selection differs from frozen fresh selection")
    spec = from_dict(TrainingSpec, protocol["training_config"])
    manifests, data_private, _ = prepare_manifests(workspace, prepared, spec, splits=("test",))
    private |= data_private
    output = reserve(workspace, "camera_pv_evaluation", private)
    write_json(output / "manifest.json", manifests["test"])
    finish(output, ("manifest.json",))
    return output / "manifest.json"


def select_threshold(labels: list[int], scores: list[float], rule: dict) -> dict:
    if (
        not labels
        or len(labels) != len(scores)
        or set(labels) != {0, 1}
        or any(not math.isfinite(p) or not 0 <= p <= 1 for p in scores)
    ):
        raise ValueError("threshold selection requires matching finite binary validation data")
    if (
        not 0 <= rule["max_error_among_predicted_free"] < 1
        or not 0 < rule["min_recall_free"] <= 1
        or not 0.5 <= rule["minimum_threshold"] <= 1
        or type(rule["min_predicted_free"]) is not int
        or rule["min_predicted_free"] < 1
    ):
        raise ValueError("invalid conservative operating-point constraints")
    candidates = sorted(
        {rule["minimum_threshold"], *(p for p in scores if p >= rule["minimum_threshold"])}
    )
    feasible = []
    for threshold in candidates:
        predictions = [0 if p >= threshold else 1 for p in scores]
        metrics = occupancy_metrics(labels, predictions)
        support = predictions.count(0)
        risk = metrics["error_fraction_among_predicted_free"]
        if (
            support >= rule["min_predicted_free"]
            and risk is not None
            and risk <= rule["max_error_among_predicted_free"]
            and metrics["recall_free"] >= rule["min_recall_free"]
        ):
            feasible.append((metrics["recall_free"], -risk, -threshold, threshold, metrics))
    if not feasible:
        return {"status": "no_feasible_threshold", "threshold": None, "metrics": None}
    best = max(feasible, key=lambda x: x[:3])
    return {"status": "validation_constraints_met", "threshold": best[3], "metrics": best[4]}


def audit(workspace: Path, run: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    record = ResultStore(workspace).read(workspace / run)
    if record.config.workload.split != "validation":
        raise ValueError("error review must use validation only")
    scores = free_scores(record)
    cases = []
    for index, (sample, score) in enumerate(zip(record.dataset_manifest["samples"], scores)):
        predicted = 0 if score >= 0.5 else 1
        if predicted != sample["label"]:
            cases.append(
                {
                    "index": index,
                    **sample,
                    "prediction": predicted,
                    "free_score": score,
                    "kind": "false_free" if predicted == 0 else "false_busy",
                    "day": Path(sample["path"]).parent.name,
                    "slot": Path(sample["path"]).stem.rsplit("_", 1)[-1],
                }
            )
    private = record.config.workload.privacy == "private"
    output = reserve(workspace, "camera_pv_diagnostics", private)
    selected = []
    for kind in ("false_free", "false_busy"):
        selected.extend(
            sorted(
                (c for c in cases if c["kind"] == kind),
                key=lambda c: c["free_score"] if kind == "false_free" else -c["free_score"],
                reverse=True,
            )[:12]
        )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    figure = Figure(figsize=(12, max(2, 2 * math.ceil(len(selected) / 6))))
    FigureCanvasAgg(figure)
    if not selected:
        figure.add_subplot().text(0.5, 0.5, "No validation errors", ha="center")
    for index, case in enumerate(selected):
        image = workspace_file(workspace, case["path"], private=private)
        if sha256_file(image) != case["sha256"]:
            raise ValueError("diagnostic crop differs from measured input")
        axis = figure.add_subplot(math.ceil(len(selected) / 6), 6, index + 1)
        axis.imshow(imread(image))
        axis.set_title(
            f"{case['kind']} p_free={case['free_score']:.3f}\n{case['day']} slot {case['slot']}",
            fontsize=7,
        )
        axis.axis("off")
    figure.tight_layout()
    with (output / "errors.png").open("xb") as stream:
        figure.savefig(stream, format="png")
    write_json(
        output / "audit.json",
        {
            "scope": "validation error review; no labels changed",
            "record": reference(workspace, workspace / run / "metrics.json", private=private),
            "counts": dict(Counter(c["kind"] for c in cases)),
            "by_slot": dict(Counter(c["slot"] for c in cases)),
            "cases": cases,
            "grid_indices": [c["index"] for c in selected],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("audit.json", "errors.png"))
    return output


def calibrate(workspace: Path, protocol_path: Path, run: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    record = ResultStore(workspace).read(workspace / run)
    if record.config.workload.split != "validation":
        raise ValueError("threshold fitting requires validation, never test")
    private |= record.config.workload.privacy == "private"
    expected = protocol["training_config"]["architecture"]
    if record.config.model.architecture != expected:
        raise ValueError("threshold model differs from preregistered architecture")
    if (record.dataset_manifest["source_manifest_sha256"]
            != protocol["inputs"]["development_manifest"]["sha256"]):
        raise ValueError("validation source differs from preregistered development data")
    source = record.config.model.weights_source
    prefix = "local_training:"
    if not source.startswith(prefix) or "#sha256=" not in source:
        raise ValueError("threshold fitting requires identified training metadata")
    path, digest = source[len(prefix):].rsplit("#sha256=", 1)
    metadata_path = workspace_file(workspace, path, private=private)
    if sha256_file(metadata_path) != digest:
        raise ValueError("threshold training metadata hash mismatch")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata["config"] != protocol["training_config"]
            or metadata["checkpoint"]["sha256"] != record.config.model.weights_digest):
        raise ValueError("training recipe/checkpoint differs from frozen protocol")
    if datetime.fromisoformat(metadata["provenance"]["captured_at_utc"]) < datetime.fromisoformat(
        protocol["provenance"]["captured_at_utc"]
    ):
        raise ValueError("training predates frozen improvement protocol")
    scores = free_scores(record)
    labels = [s["label"] for s in record.dataset_manifest["samples"]]
    result = select_threshold(labels, scores, protocol["plan"]["threshold_rule"])
    output = reserve(workspace, "camera_pv_decisions", private)
    write_json(
        output / "decision.json",
        {
            **result,
            "rule": protocol["plan"]["threshold_rule"],
            "protocol": reference(
                workspace, workspace / protocol_path / "protocol.json", private=private
            ),
            "validation_record": reference(
                workspace, workspace / run / "metrics.json", private=private
            ),
            "checkpoint_sha256": record.config.model.weights_digest,
            "onnx_sha256": record.config.artifact.sha256,
            "score": "stable softmax free class; operating score, not calibrated error probability",
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("decision.json",))
    return output


def assess(
    workspace: Path, protocol_path: Path, decision_path: Path, baseline_run: Path, wide_run: Path
) -> Path:
    workspace = workspace.resolve(strict=True)
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    decision, decision_private = read_document(workspace, decision_path, "decision.json")
    if decision["protocol"] != reference(
        workspace, workspace / protocol_path / "protocol.json", private=private or decision_private
    ):
        raise ValueError("decision belongs to another improvement protocol")
    store = ResultStore(workspace)
    validation_ref = decision["validation_record"]
    if reference(workspace, Path(validation_ref["path"]),
                 private=private or decision_private) != validation_ref:
        raise ValueError("decision validation record hash mismatch")
    validation = store.read(workspace / Path(validation_ref["path"]).parent)
    fitted = select_threshold(
        [s["label"] for s in validation.dataset_manifest["samples"]],
        free_scores(validation), protocol["plan"]["threshold_rule"],
    )
    if (validation.config.workload.split != "validation"
            or validation.config.model.weights_digest != decision["checkpoint_sha256"]
            or validation.config.artifact.sha256 != decision["onnx_sha256"]
            or any(decision[key] != fitted[key] for key in ("threshold", "status", "metrics"))):
        raise ValueError("decision differs from frozen validation evidence")
    baseline = store.read(workspace / baseline_run)
    wide = store.read(workspace / wide_run)
    if baseline.config.workload.privacy != wide.config.workload.privacy:
        raise ValueError("public/private evaluations cannot share an assessment")
    private |= decision_private or wide.config.workload.privacy == "private"
    comparison_rows([baseline, wide])
    fresh_source = load_manifest(
        workspace, Path(wide.dataset_manifest["source_manifest_path"]).parent,
    )
    if fresh_source.selection != from_dict(Selection, protocol["fresh_selection"]):
        raise ValueError("assessment source differs from frozen fresh selection")
    expected_days = set(protocol["fresh_selection"]["day_splits"])
    for record in (baseline, wide):
        if (
            record.config.workload.split != "test"
            or {Path(s["path"]).parent.name for s in record.dataset_manifest["samples"]}
            != expected_days
        ):
            raise ValueError("assessment does not use exactly the preregistered fresh days")
        if datetime.fromisoformat(record.provenance.captured_at_utc) < datetime.fromisoformat(
            decision["provenance"]["captured_at_utc"]
        ):
            raise ValueError("fresh evaluation predates frozen threshold")
    if (
        wide.config.model.weights_digest != decision["checkpoint_sha256"]
        or wide.config.artifact.sha256 != decision["onnx_sha256"]
    ):
        raise ValueError("threshold belongs to another checkpoint/export")
    old_reference = protocol["inputs"]["baseline_trained"]
    if reference(workspace, Path(old_reference["path"]), private=private) != old_reference:
        raise ValueError("baseline preparation differs from frozen protocol")
    old_assets = load_trained(workspace, Path(old_reference["path"]))
    if baseline.config.model.weights_digest != old_assets["checkpoint"]["sha256"]:
        raise ValueError("baseline differs from preregistered frozen model")
    labels = [s["label"] for s in wide.dataset_manifest["samples"]]
    rows = {}
    for name, record in (("tiny_argmax", baseline), ("wide_argmax", wide)):
        scores = free_scores(record)
        rows[name] = occupancy_metrics(labels, [0 if p >= 0.5 else 1 for p in scores])
    rows["wide_threshold"] = (
        occupancy_metrics(
            labels,
            [0 if p >= decision["threshold"] else 1 for p in free_scores(wide)],
        )
        if decision["threshold"] is not None
        else None
    )
    threshold_metrics = rows["wide_threshold"]
    rule = protocol["plan"]["threshold_rule"]
    fresh_constraints_met = False
    if threshold_metrics is not None:
        matrix = threshold_metrics["confusion_true_rows_predicted_columns"]
        risk = threshold_metrics["error_fraction_among_predicted_free"]
        fresh_constraints_met = (
            risk is not None and risk <= rule["max_error_among_predicted_free"]
            and threshold_metrics["recall_free"] >= rule["min_recall_free"]
            and matrix[0][0] + matrix[1][0] >= rule["min_predicted_free"]
        )
    output = reserve(workspace, "camera_pv_improvement", private, result=True)
    value = {
        "purpose": "derived decision analysis; not another inference run",
        "protocol": decision["protocol"],
        "decision": reference(
            workspace, workspace / decision_path / "decision.json", private=private
        ),
        "baseline": reference(
            workspace, workspace / baseline_run / "metrics.json", private=private
        ),
        "wide": reference(workspace, workspace / wide_run / "metrics.json", private=private),
        "rows": rows,
        "fresh_constraints_met": fresh_constraints_met,
        "constraint_scope": "empirical fraction; not a statistical guarantee on future days",
        "fresh_days": sorted(expected_days),
        "model_costs": {
            name: {
                "parameters": r.config.model.compression.parameters,
                "onnx_bytes": r.memory.model_file_bytes,
                "model_mean_ms": r.timings.summary(1)["mean_s"] * 1000,
            }
            for name, r in (("tiny", baseline), ("wide", wide))
        },
        "provenance": capture_provenance(workspace),
        "limits": "one camera; correlated images; no hardware energy; threshold overhead not timed",
    }
    write_json(output / "assessment.json", value)
    lines = [
        "# Camera/PV classifier improvement",
        "",
        value["purpose"],
        "",
        f"Fresh dates: {', '.join(sorted(expected_days))}",
        f"Frozen threshold: {decision['threshold']}; validation status: {decision['status']}",
        f"Constraints also met on fresh days: {fresh_constraints_met}",
        value["constraint_scope"],
        "",
        "| Method | Accuracy | Balanced accuracy | False free | "
        "Error among predicted free | Free recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in rows.items():
        if metrics is not None:
            risk = metrics["error_fraction_among_predicted_free"]
            risk_text = "unavailable" if risk is None else f"{risk:.4%}"
            lines.append(
                f"| {name} | {metrics['accuracy']:.4%} | {metrics['balanced_accuracy']:.4%} | "
                f"{metrics['false_free_count']} | "
                f"{risk_text} | "
                f"{metrics['recall_free']:.4%} |"
            )
    lines.extend(("", "| Model | Parameters | ONNX bytes | Mean CPU model ms |",
                  "| --- | ---: | ---: | ---: |"))
    for name, cost in value["model_costs"].items():
        lines.append(f"| {name} | {cost['parameters']} | {cost['onnx_bytes']} | "
                     f"{cost['model_mean_ms']:.4f} |")
    lines.extend(
        (
            "",
            "Cost refers to classifier inference only; energy unavailable.",
            "Policy trades fewer false-free indications for potentially missed free spaces.",
            value["limits"],
            "",
        )
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    finish(output, ("assessment.json", "report.md"))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freezing = commands.add_parser("freeze")
    freezing.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/improvement_plan.json")
    )
    auditing = commands.add_parser("audit")
    auditing.add_argument("--run", type=Path, required=True)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--protocol", type=Path, required=True)
    calibration.add_argument("--run", type=Path, required=True)
    preparation = commands.add_parser("prepare-evaluation")
    preparation.add_argument("--protocol", type=Path, required=True)
    preparation.add_argument("--prepared", type=Path, required=True)
    assessment = commands.add_parser("assess")
    for name in ("protocol", "decision", "baseline", "wide"):
        assessment.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "freeze":
        output = freeze(workspace, args.plan)
    elif args.command == "audit":
        output = audit(workspace, args.run)
    elif args.command == "calibrate":
        output = calibrate(workspace, args.protocol, args.run)
    elif args.command == "prepare-evaluation":
        output = prepare_evaluation(workspace, args.protocol, args.prepared)
    else:
        output = assess(workspace, args.protocol, args.decision, args.baseline, args.wide)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
