"""One CPU INT8 MobileNet with TRAIN-only scales and separately frozen decision."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import (
    check_refs,
    grouped_metrics,
    meets_rule,
    select_threshold,
)
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import MEAN, STD, load_bank
from applications.camera_pv.transfer_study import load as load_parent
from applications.camera_pv.transfer_study import predictions
from edge_ai.compression.quantization import quantize_onnx
from edge_ai.compression.recipe import CompressionRecipe
from edge_ai.compression.spec import CompressionSpec
from edge_ai.compression.verification import verify_prepared_identity
from edge_ai.datasets.classification import ClassificationManifest, ImageTransform, LabeledImage
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.artifacts import ArtifactIdentity
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict


def freeze(workspace, plan_path):
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    trained, _ = read_document(workspace, Path(plan["trained"]), "trained.json")
    decision, _ = read_document(workspace, Path(plan["decision"]), "decision.json")
    assessment, _ = read_document(workspace, Path(plan["assessment"]), "report.json")
    parent, _ = load_parent(workspace, Path(trained["protocol"]["path"]).parent)
    trained_ref = reference(workspace, Path(plan["trained"]) / "trained.json")
    if (
        trained["stage"] != "mobilenet_expanded"
        or decision["trained"] != trained_ref
        or assessment["models"]["mobilenet_expanded"]["trained"] != trained_ref
        or decision["threshold"] is None
    ):
        raise ValueError("requires the selected FP32 MobileNet and matching baseline evidence")
    fitted = select_threshold(decision["predictions"], decision["rule"])
    if any(decision[k] != v for k, v in fitted.items()):
        raise ValueError("baseline threshold differs from its calibration")
    recipe = from_dict(CompressionRecipe, plan["recipe"])
    if (
        recipe.method != "int8"
        or recipe.int8_scope != "all"
        or plan["train_samples_per_camera_class"] != 48
        or plan["verification_samples_per_camera"] != 16
        or (plan["timing_samples"], plan["timing_repetitions"], plan["timing_warmup"])
        != (256, 3, 20)
        or plan["seed"] != 7
    ):
        raise ValueError("INT8 plan exceeds the one-candidate CPU scope")
    banks, _ = read_document(workspace, Path(trained["banks"]["path"]).parent, "banks.json")
    inputs = {
        "plan": plan_ref,
        "trained": trained_ref,
        "decision": reference(workspace, Path(plan["decision"]) / "decision.json"),
        "assessment": reference(workspace, Path(plan["assessment"]) / "report.json"),
        "baseline_predictions": reference(
            workspace, Path(plan["assessment"]) / "mobilenet_expanded_predictions.json"
        ),
        "parent": trained["protocol"],
        "banks": trained["banks"],
        **{role: ref for role, ref in banks["banks"].items()},
        **{"test_" + role: ref for role, ref in assessment["banks"].items()},
    }
    check_refs(workspace, inputs.values(), False)
    paths = (
        "applications/camera_pv/mobilenet_int8.py",
        "src/edge_ai/compression/quantization.py",
        "src/edge_ai/compression/verification.py",
        "src/edge_ai/compression/recipe.py",
        "src/edge_ai/compression/spec.py",
        "src/edge_ai/compression/pruning.py",
        "src/edge_ai/datasets/classification.py",
        *(r["path"] for r in parent["code"]),
    )
    output = reserve(workspace, "camera_pv_mobilenet_int8_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "rule": decision["rule"],
            "fp32_threshold": decision["threshold"],
            "code": [reference(workspace, Path(p)) for p in dict.fromkeys(paths)],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def load(workspace, path):
    protocol, private = read_document(workspace, path, "protocol.json")
    if private:
        raise ValueError("public INT8 study cannot consume private inputs")
    check_refs(workspace, [*protocol["inputs"].values(), *protocol["code"]], False)
    return protocol


def training_indices(rows, count):
    if not rows or any(r["role"] != "train" for r in rows):
        raise ValueError("scale fitting may only select TRAIN sources")
    selected = []
    for camera in sorted({r["camera"] for r in rows}):
        for label in (0, 1):
            group = [i for i, r in enumerate(rows) if r["camera"] == camera and r["label"] == label]
            if len(group) < count:
                raise ValueError("insufficient training support for frozen camera/class quota")
            selected.extend(uniform(group, count))
    return selected


def export_manifest(workspace, bank, indices, role, output):
    import numpy as np
    from PIL import Image

    if role not in ("train", "validation") or any(bank.rows[i]["role"] != role for i in indices):
        raise ValueError("calibration adapter cannot relabel source roles")
    (output / role).mkdir()
    samples, sources = [], []
    transform = ImageTransform(size=(96, 96), mean=MEAN, std=STD)
    for index in indices:
        row = bank.rows[index]
        path = output / role / f"{index:06d}.png"
        Image.fromarray(np.ascontiguousarray(bank.images[index].transpose(1, 2, 0))).save(path)
        value = transform.apply(path)
        digest = hashlib.sha256(value.tobytes()).hexdigest()
        if digest != row["input_sha256"]:
            raise ValueError("PNG adapter changed the exact normalized model input")
        ref = reference(workspace, path)
        samples.append(LabeledImage(ref["path"], ref["sha256"], row["label"]))
        sources.append({"bank_index": index, **row})
    source = reference(workspace, bank.path / "bank.json")
    manifest = ClassificationManifest(
        "parking_native_rgb96",
        role,
        7,
        ("free", "occupied"),
        tuple(samples),
        transform,
        source["path"],
        source["sha256"],
    )
    return manifest, sources


def prepare(workspace, protocol_path):
    import torch

    torch.set_num_threads(1)
    protocol = load(workspace, protocol_path)
    train = load_bank(workspace, Path(protocol["inputs"]["train"]["path"]).parent)
    validation = load_bank(workspace, Path(protocol["inputs"]["validation"]["path"]).parent)
    indices = training_indices(train.rows, protocol["plan"]["train_samples_per_camera_class"])
    probes = [
        i
        for camera in sorted({r["camera"] for r in validation.rows})
        for i in uniform(
            [i for i, r in enumerate(validation.rows) if r["camera"] == camera],
            protocol["plan"]["verification_samples_per_camera"],
        )
    ]
    output = reserve(workspace, "camera_pv_mobilenet_int8_inputs", False)
    calibration, sources = export_manifest(workspace, train, indices, "train", output)
    verification, verification_sources = export_manifest(
        workspace, validation, probes, "validation", output
    )
    calibration.require_disjoint(verification)
    write_json(
        output / "inputs.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "calibration": calibration,
            "verification": verification,
            "scale_sources": sources,
            "verification_sources": verification_sources,
            "test_loaded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def graph_storage(path):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path), load_external_data=False)
    payload = Counter()
    for tensor in model.graph.initializer:
        payload[onnx.TensorProto.DataType.Name(tensor.data_type)] += numpy_helper.to_array(
            tensor
        ).nbytes
    return {
        "file_bytes": path.stat().st_size,
        "initializer_bytes_by_dtype": dict(payload),
        "graph_operators": dict(Counter(n.op_type for n in model.graph.node)),
        "scope": "Conv/Gemm/MatMul QDQ INT8; floating I/O and other operators retained. "
        "Host ONNX artifact, not an all-integer ESP-DL deployment or MCU RAM profile.",
    }


def quantize(workspace, protocol_path, inputs_path):
    protocol = load(workspace, protocol_path)
    assets, _ = read_document(workspace, inputs_path, "inputs.json")
    if assets["protocol"] != reference(workspace, protocol_path / "protocol.json"):
        raise ValueError("quantization inputs belong to another protocol")
    if any(r["role"] != "train" for r in assets["scale_sources"]):
        raise ValueError("nontraining source reached scale fitting")
    calibration = from_dict(ClassificationManifest, assets["calibration"])
    evaluation = from_dict(ClassificationManifest, assets["verification"])
    if {
        "path": calibration.source_manifest_path,
        "sha256": calibration.source_manifest_sha256,
    } != protocol["inputs"]["train"]:
        raise ValueError("scale-fitting manifest does not bind the frozen TRAIN bank")
    trained, _ = read_document(
        workspace, Path(protocol["inputs"]["trained"]["path"]).parent, "trained.json"
    )
    output = reserve(workspace, "camera_pv_mobilenet_int8", False)
    batches = tuple(evaluation.batch(workspace, i)[0] for i in range(len(evaluation.samples)))
    print("Calibrating INT8 on", len(calibration.samples), "TRAIN inputs", flush=True)
    identity, spec = quantize_onnx(
        from_dict(ArtifactIdentity, trained["onnx"]),
        from_dict(CompressionSpec, trained["nominal"]),
        from_dict(CompressionRecipe, protocol["plan"]["recipe"]),
        output / "onnx",
        workspace=workspace,
        verification_batches=batches,
        calibration=calibration,
        evaluation=evaluation,
    )
    verify_prepared_identity(identity, workspace)
    write_json(
        output / "prepared.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "float_trained": protocol["inputs"]["trained"],
            "scale_inputs": reference(workspace, inputs_path / "inputs.json"),
            "onnx": identity,
            "nominal": spec,
            "graph": graph_storage(workspace / identity.path),
            "test_loaded": False,
            "device": capture_device_profile(),
            "provenance": capture_provenance(
                workspace, runtime_packages=("onnx", "onnxruntime", "numpy")
            ),
        },
    )
    close(output)
    return output


def require_decision(decision, prepared_ref, rule):
    if decision["prepared"] != prepared_ref or decision["rule"] != rule:
        raise ValueError("INT8 threshold bound to another model/rule")
    if any(r["role"] != "calibration" for r in decision["predictions"]):
        raise ValueError("threshold fitting requires calibration sources only")
    fitted = select_threshold(decision["predictions"], rule)
    if any(decision[k] != v for k, v in fitted.items()):
        raise ValueError("threshold differs from recorded calibration")


def calibrate(workspace, protocol_path, prepared_path):
    protocol = load(workspace, protocol_path)
    prepared, _ = read_document(workspace, prepared_path, "prepared.json")
    if prepared["protocol"] != reference(workspace, protocol_path / "protocol.json"):
        raise ValueError("compressed model belongs to another protocol")
    verify_prepared_identity(from_dict(ArtifactIdentity, prepared["onnx"]), workspace)
    bank = load_bank(workspace, Path(protocol["inputs"]["calibration"]["path"]).parent)
    if any(r["role"] != "calibration" for r in bank.rows):
        raise ValueError("non-calibration bank in threshold fitting")
    rows = predictions(workspace, prepared["onnx"], bank)
    output = reserve(workspace, "camera_pv_mobilenet_int8_decision", False)
    write_json(
        output / "decision.json",
        {
            **select_threshold(rows, protocol["rule"]),
            "rule": protocol["rule"],
            "predictions": rows,
            "prepared": reference(workspace, prepared_path / "prepared.json"),
            "protocol": prepared["protocol"],
            "test_loaded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def require_paired(left, right):
    fields = ("camera", "timestamp", "slot_id", "label", "input_sha256")
    if [tuple(r[k] for k in fields) for r in left] != [tuple(r[k] for k in fields) for r in right]:
        raise ValueError(
            "FP32/INT8 require identical ordered targets, labels and model-input bytes"
        )


def timing(workspace, variants, bank, plan):
    import numpy as np
    import onnxruntime as ort
    import psutil

    if any(r["role"] != "validation" for r in bank.rows):
        raise ValueError("timing uses only frozen validation inputs")
    indices = uniform(list(range(len(bank.rows))), plan["timing_samples"])
    batches = tuple(bank.gather([i]).numpy() for i in indices)
    for index, batch in zip(indices, batches):
        if hashlib.sha256(batch.tobytes()).hexdigest() != bank.rows[index]["input_sha256"]:
            raise ValueError("latency input differs from its frozen fingerprint")
    process = psutil.Process()
    original = process.cpu_affinity()
    process.cpu_affinity([original[0]])
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sessions = {
            name: ort.InferenceSession(
                str(workspace / ref["path"]),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            for name, ref in variants.items()
        }
        for session in sessions.values():
            for i in range(plan["timing_warmup"]):
                session.run(None, {"images": batches[i % len(batches)]})
        traces = {name: [] for name in sessions}
        names = list(sessions)
        for repeat in range(plan["timing_repetitions"]):
            for index, batch in enumerate(batches):
                order = names if (index + repeat) % 2 == 0 else names[::-1]
                for name in order:
                    started = perf_counter_ns()
                    sessions[name].run(None, {"images": batch})
                    traces[name].append(
                        {
                            "repeat": repeat,
                            "bank_index": indices[index],
                            "input_sha256": bank.rows[indices[index]]["input_sha256"],
                            "elapsed_ns": perf_counter_ns() - started,
                        }
                    )
        summaries = {
            name: {
                "count": len(values),
                "mean_ms": float(np.mean([v["elapsed_ns"] for v in values]) / 1e6),
                "p50_ms": float(np.percentile([v["elapsed_ns"] for v in values], 50) / 1e6),
                "p95_ms": float(np.percentile([v["elapsed_ns"] for v in values], 95) / 1e6),
            }
            for name, values in traces.items()
        }
        return {
            "samples": traces,
            "summary": summaries,
            "affinity": process.cpu_affinity(),
            "threads": 1,
            "batch_size": 1,
            "input_shape": [1, 3, 96, 96],
            "scope": "Interleaved paired CPU ORT inference only; warm-up/preprocessing "
            "excluded. No conversion to MCU latency or energy.",
        }
    finally:
        process.cpu_affinity(original)


def pooled(rows):
    return [{**r, "camera": "CNR_all"} for r in rows if r["camera"].startswith("CNR")]


def assess(workspace, protocol_path, prepared_path, decision_path):
    import torch

    torch.set_num_threads(1)
    protocol = load(workspace, protocol_path)
    prepared, _ = read_document(workspace, prepared_path, "prepared.json")
    if prepared["protocol"] != reference(workspace, protocol_path / "protocol.json"):
        raise ValueError("INT8 model/protocol mismatch")
    verify_prepared_identity(from_dict(ArtifactIdentity, prepared["onnx"]), workspace)
    decision, _ = read_document(workspace, decision_path, "decision.json")
    require_decision(
        decision, reference(workspace, prepared_path / "prepared.json"), protocol["rule"]
    )
    trained, _ = read_document(
        workspace, Path(protocol["inputs"]["trained"]["path"]).parent, "trained.json"
    )
    # Model, quantizer and threshold are immutable before retrospective test replay.
    baseline = json.loads(
        (workspace / protocol["inputs"]["baseline_predictions"]["path"]).read_text(encoding="utf-8")
    )["rows"]
    rows = []
    for key, ref in protocol["inputs"].items():
        if key.startswith("test_"):
            bank = load_bank(workspace, Path(ref["path"]).parent)
            if any(r["role"] != "test" for r in bank.rows):
                raise ValueError("retrospective evaluation bank role mismatch")
            rows.extend(predictions(workspace, prepared["onnx"], bank))
    # JSON serialization sorts bank keys; align to the already fixed baseline order.
    index = {(r["camera"], r["timestamp"], r["slot_id"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != len(baseline):
        raise ValueError("test target count or uniqueness changed")
    rows = [index[r["camera"], r["timestamp"], r["slot_id"]] for r in baseline]
    require_paired(baseline, rows)
    metrics = {}
    for name, values, threshold in (
        ("fp32", baseline, protocol["fp32_threshold"]),
        ("int8_original_cut", rows, protocol["fp32_threshold"]),
        ("int8_calibrated_cut", rows, decision["threshold"]),
    ):
        metrics[name] = grouped_metrics(values, threshold)
        for value in metrics[name].values():
            value["meets_internal_rule"] = value["threshold"] is not None and meets_rule(
                value["threshold"], protocol["rule"]
            )
        metrics[name].update(grouped_metrics(pooled(values), threshold))
    validation = load_bank(workspace, Path(protocol["inputs"]["validation"]["path"]).parent)
    timings = timing(
        workspace, {"fp32": trained["onnx"], "int8": prepared["onnx"]}, validation, protocol["plan"]
    )
    output = reserve(workspace, "camera_pv_mobilenet_int8_assessment", False)
    write_json(
        output / "predictions.json",
        {"rows": rows, "prepared": reference(workspace, prepared_path / "prepared.json")},
    )
    write_json(output / "timing.json", timings)
    report = {
        "protocol": reference(workspace, protocol_path / "protocol.json"),
        "prepared": reference(workspace, prepared_path / "prepared.json"),
        "decision": reference(workspace, decision_path / "decision.json"),
        "metrics": metrics,
        "fp32_threshold": protocol["fp32_threshold"],
        "int8_threshold": decision["threshold"],
        "test_count": len(rows),
        "argmax_agreement": sum(a["argmax"] == b["argmax"] for a, b in zip(baseline, rows))
        / len(rows),
        "fp32_graph": graph_storage(workspace / trained["onnx"]["path"]),
        "int8_graph": prepared["graph"],
        "kernel_evidence": prepared["nominal"]["details"]["kernel_evidence"],
        "timing": timings["summary"],
        "energy_j": None,
        "energy_estimate_j": None,
        "scope": protocol["plan"]["scope"],
        "device": capture_device_profile(),
        "provenance": capture_provenance(
            workspace, runtime_packages=("onnx", "onnxruntime", "numpy", "torch")
        ),
    }
    write_json(output / "report.json", report)
    lines = [
        "# MobileNet CPU INT8 assessment",
        "",
        report["scope"],
        "",
        f"Exact paired input count: {len(rows)}; "
        f"argmax agreement {report['argmax_agreement']:.2%}.",
        "",
        "| Model | ONNX bytes | Mean CPU ms | Median CPU ms | p95 CPU ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("fp32", "int8"):
        t = timings["summary"][name]
        lines.append(
            f"| {name} | {report[name + '_graph']['file_bytes']} | {t['mean_ms']:.3f} | "
            f"{t['p50_ms']:.3f} | {t['p95_ms']:.3f} |"
        )
    lines += [
        "",
        f"FP32 cut {protocol['fp32_threshold']}; INT8 calibrated cut {decision['threshold']}.",
        "Quality: accuracy uses argmax; false-free risk and free recall use the indicated cut. "
        "CNR_all is descriptive pooled data; per-camera requirements remain separate.",
        "",
        "| Variant | Camera | Accuracy | False free / reported free | Free recall |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, cameras in metrics.items():
        for camera, value in cameras.items():
            m = value["threshold"]
            if m is None:
                risk_text, recall_text = "no feasible calibration cut", "-"
            else:
                matrix = m["confusion_true_rows_predicted_columns"]
                risk = m["error_fraction_among_predicted_free"]
                risk_text = (
                    f"{m['false_free_count']}/{matrix[0][0] + matrix[1][0]} ("
                    + ("undefined" if risk is None else f"{risk:.2%}")
                    + ")"
                )
                recall_text = "undefined" if m["recall_free"] is None else f"{m['recall_free']:.2%}"
            lines.append(
                f"| {name} | {camera} | {value['argmax']['accuracy']:.2%} | "
                f"{risk_text} | {recall_text} |"
            )
    lines += [
        "",
        prepared["graph"]["scope"],
        "",
        "Integer kernels are verified by a hashed CPU execution profile. Neither ONNX file "
        "size nor CPU latency establishes ESP32 scratch/RAM requirements or energy savings. "
        "Test inputs were previously observed; no fresh generalization or automatic promotion.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "prepare", "quantize", "calibrate", "assess"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/mobilenet_int8_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "freeze":
        result = freeze(workspace, args.plan)
    elif args.command == "prepare":
        result = prepare(workspace, args.protocol)
    elif args.command == "quantize":
        result = quantize(workspace, args.protocol, args.inputs)
    elif args.command == "calibrate":
        result = calibrate(workspace, args.protocol, args.prepared)
    else:
        result = assess(workspace, args.protocol, args.prepared, args.decision)
    print(result.relative_to(workspace).as_posix(), flush=True)
