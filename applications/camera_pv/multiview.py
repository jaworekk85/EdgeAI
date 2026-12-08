"""One fixed all-slot/two-view CNN repair; calibration completes before test loading."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.model import build_model
from applications.camera_pv.multiview_data import cache
from applications.camera_pv.train import TrainingSpec, load_trained, validate_model, write_json
from edge_ai.compression.accounting import count_nominal
from edge_ai.devices.profile import capture_device_profile
from edge_ai.export.onnx import export_onnx
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict


def check_refs(workspace: Path, refs, private: bool) -> None:
    for ref in refs:
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("frozen input/code identity mismatch")


def load_data(workspace: Path, path: Path) -> tuple[dict, bool]:
    data, private = read_document(workspace, path, "manifest.json")
    check_refs(workspace, [*data["inputs"].values(), *data["code"]], private)
    return data, private


def selection_key(per_camera: dict) -> tuple[float, float, float]:
    values = [v["metrics"]["balanced_accuracy"] for v in per_camera.values()]
    if not values or any(v is None for v in values):
        raise ValueError("checkpoint selection requires both classes per camera")
    return (
        min(values),
        sum(values) / len(values),
        -sum(v["loss"] for v in per_camera.values()) / len(values),
    )


def fit(model, training, validation, spec: TrainingSpec):
    import torch

    images, labels, _, _ = training
    val_images, val_labels, val_cameras, _ = validation
    camera_sets = {}
    for camera in sorted(set(val_cameras)):
        indices = [i for i, c in enumerate(val_cameras) if c == camera]
        camera_sets[camera] = val_images[indices], val_labels[indices]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=spec.learning_rate,
        weight_decay=spec.weight_decay,
    )
    generator = torch.Generator().manual_seed(spec.seed)
    best_key, best_state, best_epoch, stale = None, None, 0, 0
    history = []
    for epoch in range(1, spec.epochs + 1):
        started = perf_counter()
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        loss_sum = 0.0
        for start in range(0, len(labels), spec.batch_size):
            indices = order[start : start + spec.batch_size]
            batch = images[indices].clone()
            if spec.horizontal_flip:
                flip = torch.rand(len(indices), generator=generator) < 0.5
                batch[flip] = batch[flip].flip(-1)
            if spec.brightness_delta:
                factors = (
                    1
                    + (torch.rand((len(indices), 1, 1, 1), generator=generator) * 2 - 1)
                    * spec.brightness_delta
                )
                batch = (((batch + 1) / 2 * factors).clamp(0, 1) - 0.5) / 0.5
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), labels[indices])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
        per_camera = {}
        for camera, tensors in camera_sets.items():
            loss, metrics = validate_model(model, *tensors, spec.batch_size)
            per_camera[camera] = {"loss": loss, "metrics": metrics}
        key = selection_key(per_camera)
        if best_key is None or key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / len(labels),
                "validation": per_camera,
                "selection_key": key,
                "elapsed_s": perf_counter() - started,
            }
        )
        print(
            f"Epoch {epoch}: worst/mean validation balanced accuracy "
            f"{key[0]:.4f}/{key[1]:.4f}; {history[-1]['elapsed_s']:.1f}s",
            flush=True,
        )
        if stale >= spec.patience:
            break
    model.load_state_dict(best_state, strict=True)
    return model.eval(), history, best_epoch


def train(workspace: Path, data_path: Path) -> Path:
    import torch

    data, private = load_data(workspace, data_path)
    spec = from_dict(TrainingSpec, data["plan"]["training"])
    output = reserve(workspace, "camera_pv_multiview", private)
    write_json(output / "incomplete.json", {"status": "incomplete"})
    torch.set_num_threads(spec.training_threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(spec.seed)
    torch.use_deterministic_algorithms(True)
    training = cache(workspace, data, "train", private=private)
    validation = cache(workspace, data, "validation", private=private)
    model = build_model(spec.architecture)
    if sum(p.numel() for p in model.parameters()) > spec.max_parameters:
        raise ValueError("parameter cap exceeded")
    provenance = capture_provenance(
        workspace,
        runtime_packages=("torch", "numpy", "Pillow", "onnxruntime", "onnx"),
    )
    model, history, epoch = fit(model, training, validation, spec)
    checkpoint = output / "weights.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    artifact = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    batches = tuple(validation[0][i : i + 1].numpy() for i in range(min(32, len(validation[0]))))
    onnx = export_onnx(
        model,
        validation[0][:1],
        output / "onnx",
        workspace=workspace,
        checkpoint_sha256=digest,
        verification_batches=batches,
    )
    write_json(
        output / "trained.json",
        {
            "data": reference(workspace, data_path / "manifest.json", private=private),
            "config": spec,
            "checkpoint": artifact,
            "onnx": onnx,
            "nominal": count_nominal(model, (1, 3, 64, 64)),
            "best_epoch": epoch,
            "history": history,
            "provenance": provenance,
            "device": capture_device_profile(),
            "selection_rule": data["plan"]["checkpoint_selection"],
            "cache_counts": {
                role: dict(Counter(tensors[2]))
                for role, tensors in (("train", training), ("validation", validation))
            },
            "selection_inputs": {"train": training[3], "validation": validation[3]},
            "calibration_or_test_loaded": False,
        },
    )
    finish(
        output, tuple(p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file())
    )
    return output


def load_assets(workspace: Path, data_path: Path, trained_path: Path):
    data, private = load_data(workspace, data_path)
    trained, trained_private = read_document(workspace, trained_path, "trained.json")
    private |= trained_private
    if trained["data"] != reference(workspace, data_path / "manifest.json", private=private):
        raise ValueError("trained model belongs to another data split")
    if trained["config"] != data["plan"]["training"]:
        raise ValueError("trained recipe differs from frozen plan")
    for key in ("checkpoint", "onnx"):
        from_dict(ArtifactIdentity, trained[key]).verify(workspace, private=private)
    return data, trained, private


def infer(workspace: Path, artifact: dict, tensors, *, private: bool) -> list[dict]:
    import onnxruntime as ort

    path = from_dict(ArtifactIdentity, artifact).verify(workspace, private=private)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    rows = []
    for index, sample in enumerate(tensors[3]):
        logits = session.run(None, {"images": tensors[0][index : index + 1].numpy()})[0][0].tolist()
        if len(logits) != 2 or not all(math.isfinite(x) for x in logits):
            raise ValueError("nonfinite/nonbinary model output")
        maximum = max(logits)
        free, occupied = (math.exp(x - maximum) for x in logits)
        rows.append(
            {
                **sample,
                "logits": logits,
                "free_score": free / (free + occupied),
                "argmax": 0 if logits[0] >= logits[1] else 1,
            }
        )
        if (index + 1) % 2000 == 0:
            print(f"Multiview inference: {index + 1}/{len(tensors[3])}", flush=True)
    return rows


def meets_rule(metrics: dict, rule: dict) -> bool:
    matrix = metrics["confusion_true_rows_predicted_columns"]
    risk = metrics["error_fraction_among_predicted_free"]
    recall = metrics["recall_free"]
    return (
        matrix[0][0] + matrix[1][0] >= rule["min_predicted_free"]
        and risk is not None
        and risk <= rule["max_error_among_predicted_free"]
        and recall is not None
        and recall >= rule["min_recall_free"]
    )


def select_threshold(rows: list[dict], rule: dict) -> dict:
    """Linear sweep after sorting, including ties; each camera must meet the gate."""
    if (
        not rows
        or not 0 <= rule["max_error_among_predicted_free"] < 1
        or not 0 < rule["min_recall_free"] <= 1
        or not 0.5 <= rule["minimum_threshold"] <= 1
        or type(rule["min_predicted_free"]) is not int
        or rule["min_predicted_free"] < 1
    ):
        raise ValueError("invalid calibration data/rule")
    counts = {}
    for row in rows:
        if (
            type(row["label"]) is not int
            or row["label"] not in (0, 1)
            or not math.isfinite(row["free_score"])
            or not 0 <= row["free_score"] <= 1
        ):
            raise ValueError("invalid calibration label/score")
        counts.setdefault(row["camera"], [0, 0])[row["label"]] += 1
    if any(not all(values) for values in counts.values()):
        raise ValueError("both classes required per calibration camera")
    selected = {c: [0, 0] for c in counts}
    ordered = sorted(rows, key=lambda r: r["free_score"], reverse=True)
    thresholds = sorted(
        {
            rule["minimum_threshold"],
            *(r["free_score"] for r in rows if r["free_score"] >= rule["minimum_threshold"]),
        },
        reverse=True,
    )
    index, best = 0, None
    for threshold in thresholds:
        while index < len(ordered) and ordered[index]["free_score"] >= threshold:
            row = ordered[index]
            selected[row["camera"]][row["label"]] += 1
            index += 1
        values = {}
        for camera, (total_free, _) in counts.items():
            true_free, false_free = selected[camera]
            support = true_free + false_free
            values[camera] = {
                "recall_free": true_free / total_free,
                "error_fraction_among_predicted_free": false_free / support if support else None,
                "predicted_free": support,
            }
        if all(
            v["predicted_free"] >= rule["min_predicted_free"]
            and v["error_fraction_among_predicted_free"] <= rule["max_error_among_predicted_free"]
            and v["recall_free"] >= rule["min_recall_free"]
            for v in values.values()
        ):
            recalls = [v["recall_free"] for v in values.values()]
            key = (
                min(recalls),
                sum(recalls) / len(recalls),
                -max(v["error_fraction_among_predicted_free"] for v in values.values()),
                -threshold,
            )
            if best is None or key > best[0]:
                best = key, threshold, values
    if best is None:
        return {"status": "no_feasible_threshold", "threshold": None, "per_camera": None}
    return {"status": "calibration_constraints_met", "threshold": best[1], "per_camera": best[2]}


def decide(workspace: Path, data_path: Path, trained_path: Path) -> Path:
    data, trained, private = load_assets(workspace, data_path, trained_path)
    tensors = cache(workspace, data, "calibration", private=private)
    rows = infer(workspace, trained["onnx"], tensors, private=private)
    rule = data["plan"]["threshold_rule"]
    output = reserve(workspace, "camera_pv_multiview_decision", private)
    write_json(
        output / "decision.json",
        {
            **select_threshold(rows, rule),
            "rule": rule,
            "predictions": rows,
            "data": trained["data"],
            "trained": reference(workspace, trained_path / "trained.json", private=private),
            "onnx_sha256": trained["onnx"]["sha256"],
            "provenance": capture_provenance(workspace),
            "score": "stable softmax free class; operating score, not calibrated error probability",
            "test_loaded": False,
        },
    )
    finish(output, ("decision.json",))
    return output


def grouped_metrics(rows: list[dict], threshold: float | None) -> dict:
    result = {}
    for camera in sorted({r["camera"] for r in rows}):
        subset = [r for r in rows if r["camera"] == camera]
        labels = [r["label"] for r in subset]
        result[camera] = {
            "argmax": occupancy_metrics(labels, [r["argmax"] for r in subset]),
            "threshold": None
            if threshold is None
            else occupancy_metrics(
                labels, [0 if r["free_score"] >= threshold else 1 for r in subset]
            ),
        }
    return result


def assess(workspace: Path, data_path: Path, trained_path: Path, decision_path: Path) -> Path:
    data, trained, private = load_assets(workspace, data_path, trained_path)
    decision, decision_private = read_document(workspace, decision_path, "decision.json")
    private |= decision_private
    if (
        decision["trained"] != reference(workspace, trained_path / "trained.json", private=private)
        or decision["data"] != trained["data"]
        or decision["onnx_sha256"] != trained["onnx"]["sha256"]
        or decision["rule"] != data["plan"]["threshold_rule"]
    ):
        raise ValueError("decision/model/data identity mismatch")
    fitted = select_threshold(decision["predictions"], decision["rule"])
    if any(decision[key] != fitted[key] for key in fitted):
        raise ValueError("decision differs from calibration evidence")
    baseline = load_trained(workspace, Path(data["plan"]["baseline"]))
    old_decision, old_private = read_document(
        workspace,
        Path(data["plan"]["baseline_decision"]),
        "decision.json",
    )
    private |= old_private
    if old_decision["onnx_sha256"] != baseline["onnx"]["sha256"]:
        raise ValueError("baseline threshold/export mismatch")
    # All gates above complete before test image/XML parsing and model inference.
    started = capture_provenance(workspace, runtime_packages=("onnxruntime", "numpy", "Pillow"))
    tensors = cache(workspace, data, "test", private=private)
    new_rows = infer(workspace, trained["onnx"], tensors, private=private)
    old_rows = infer(workspace, baseline["onnx"], tensors, private=private)
    rows = {
        "baseline": grouped_metrics(old_rows, old_decision["threshold"]),
        "multiview": grouped_metrics(new_rows, decision["threshold"]),
    }
    daily = {
        day: grouped_metrics(
            [r for r in new_rows if r["timestamp"][:10] == day], decision["threshold"]
        )
        for day in sorted({r["timestamp"][:10] for r in new_rows})
    }
    constraints = {
        c: (v["threshold"] is not None and meets_rule(v["threshold"], decision["rule"]))
        for c, v in rows["multiview"].items()
    }
    output = reserve(workspace, "camera_pv_multiview_assessment", private)
    write_json(
        output / "assessment.json",
        {
            "data": trained["data"],
            "trained": decision["trained"],
            "decision": reference(workspace, decision_path / "decision.json", private=private),
            "baseline": reference(workspace, Path(data["plan"]["baseline"]), private=private),
            "baseline_decision": reference(
                workspace,
                Path(data["plan"]["baseline_decision"]) / "decision.json",
                private=private,
            ),
            "rows": rows,
            "per_day": daily,
            "test_constraints_met_per_camera": constraints,
            "predictions": {"baseline": old_rows, "multiview": new_rows},
            "provenance": started,
            "device": capture_device_profile(),
            "scope": data["scope"],
            "comparison": "same exact RGB64 tensors, CPU ONNX FP32 batch 1, one thread; "
            "training data and checkpoint selection changed together",
            "quality_only": True,
            "latency_or_energy_measured": False,
        },
    )
    lines = [
        "# Camera/PV: all-slot two-view repair",
        "",
        f"Selected epoch: {trained['best_epoch']}; global threshold: {decision['threshold']}",
        f"Calibration: {decision['status']}; test gates per camera: {constraints}",
        "",
        "| Model | Camera | Rule | Accuracy | Balanced accuracy | False free | "
        "Error among predicted free | Free recall |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, cameras in rows.items():
        for camera, methods in cameras.items():
            for method, m in methods.items():
                if m is None:
                    continue
                risk = m["error_fraction_among_predicted_free"]
                matrix = m["confusion_true_rows_predicted_columns"]
                risk_text = "unknown" if risk is None else f"{risk:.2%}"
                lines.append(
                    f"| {model} | {camera} | {method} | {m['accuracy']:.2%} | "
                    f"{m['balanced_accuracy']:.2%} | "
                    f"{m['false_free_count']}/{matrix[0][0] + matrix[1][0]} | "
                    f"{risk_text} | {m['recall_free']:.2%} |"
                )
    lines.extend(
        (
            "",
            data["scope"],
            "",
            "Empirical fractions on correlated frames, not a future-error guarantee. "
            "Original labels retained; no relabeling or parking-clearance inference. "
            "No timing, measured energy, nighttime or new physical parking evidence.",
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
    for command in ("train", "decide", "assess"):
        sub = commands.add_parser(command)
        sub.add_argument("--data", type=Path, required=True)
        if command != "train":
            sub.add_argument("--trained", type=Path, required=True)
        if command == "assess":
            sub.add_argument("--decision", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "train":
        output = train(workspace, args.data)
    elif args.command == "decide":
        output = decide(workspace, args.data, args.trained)
    else:
        output = assess(workspace, args.data, args.trained, args.decision)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
