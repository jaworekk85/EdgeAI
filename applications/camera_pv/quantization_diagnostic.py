"""Frozen, bounded TRAIN/VAL diagnosis of MobileNet quantization losses."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.mobilenet_int8 import load as load_parent
from applications.camera_pv.multiview import check_refs
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.provenance import capture_provenance
from scripts.diagnose_int8 import component_controls


def freeze(workspace: Path, plan_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    if (
        plan["train_per_camera_class"],
        plan["validation_top_activation_sites"],
        plan["validation_top_parameter_groups"],
        plan["seed"],
    ) != (8, 3, 1, 7):
        raise ValueError("diagnostic exceeds its bounded recipe")
    parent = load_parent(workspace, Path(plan["parent_protocol"]))
    ptq, _ = read_document(workspace, Path(plan["ptq_prepared"]), "prepared.json")
    qat, _ = read_document(workspace, Path(plan["qat_prepared"]), "prepared.json")
    if ptq["float_trained"] != qat["float_trained"] or qat["protocol"] != reference(
        workspace, Path(plan["parent_protocol"]) / "protocol.json"
    ):
        raise ValueError("diagnostic sources have different trained ancestors")
    assets, _ = read_document(
        workspace, Path(parent["inputs"]["initialization_inputs"]["path"]).parent, "inputs.json"
    )
    groups = defaultdict(list)
    for row in assets["scale_sources"]:
        if row["role"] != "train":
            raise ValueError("scale probes must be TRAIN")
        groups[row["camera"], row["label"]].append(row)
    sources = []
    for key in sorted(groups):
        if len(groups[key]) < plan["train_per_camera_class"]:
            raise ValueError("insufficient TRAIN probes")
        sources.extend(uniform(groups[key], plan["train_per_camera_class"]))
    if len(sources) != 176 or len(assets["verification_sources"]) != 32:
        raise ValueError("requires the frozen 176 TRAIN / 32 VAL probe scope")
    inputs = {
        "plan": plan_ref,
        "parent": reference(workspace, Path(plan["parent_protocol"]) / "protocol.json"),
        "ptq_prepared": reference(workspace, Path(plan["ptq_prepared"]) / "prepared.json"),
        "qat_prepared": reference(workspace, Path(plan["qat_prepared"]) / "prepared.json"),
        "fp32": reference(workspace, Path(ptq["onnx"]["path"]).parent / "preprocessed.onnx"),
        "ptq": {k: ptq["onnx"][k] for k in ("path", "sha256")},
        "qat": {k: qat["onnx"][k] for k in ("path", "sha256")},
        "train": parent["inputs"]["train"],
        "validation": parent["inputs"]["validation"],
        "initialization_inputs": parent["inputs"]["initialization_inputs"],
    }
    check_refs(workspace, inputs.values(), False)
    output = reserve(workspace, "camera_pv_quantization_diagnostic_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "train_probes": sources,
            "validation_probes": assets["verification_sources"],
            "code": [
                *parent["code"],
                *[
                    reference(workspace, Path(p))
                    for p in (
                        "applications/camera_pv/quantization_diagnostic.py",
                        "scripts/diagnose_int8.py",
                        "applications/camera_pv/transfer_data.py",
                        "applications/camera_pv/metrics.py",
                        "applications/camera_pv/generalization.py",
                        "applications/camera_pv/improvement.py",
                        "applications/camera_pv/train.py",
                        "applications/camera_pv/roi_study.py",
                    )
                ],
            ],
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "numpy", "onnx", "onnxruntime")
            ),
        },
    )
    close(output)
    return output


def catalog(float_model, qdq_model) -> tuple[list[dict], list[dict]]:
    """Map quantizer aliases to matching original operator outputs, including logits."""
    from onnx import numpy_helper

    nodes = defaultdict(list)
    for n in float_model.graph.node:
        nodes[n.name, n.op_type].append(n)
    values = {v.name for v in float_model.graph.input}
    values.update(v for n in float_model.graph.node for v in n.output)
    aliases = {}
    for n in qdq_model.graph.node:
        matches = nodes[n.name, n.op_type]
        if len(matches) == 1:
            aliases.update(zip(n.output, matches[0].output, strict=True))
    initializers = {v.name: numpy_helper.to_array(v) for v in qdq_model.graph.initializer}
    originals = {v.name for v in float_model.graph.initializer}
    activations, rounded = [], {}
    for n in qdq_model.graph.node:
        if n.op_type == "QuantizeLinear":
            source = n.input[0] if n.input[0] in values else aliases.get(n.input[0])
            if source not in values or initializers[n.input[1]].size != 1:
                raise ValueError("unmapped activation or unsupported per-channel grid")
            activations.append(
                {
                    "kind": "activation",
                    "name": source,
                    "quantizer": n.name,
                    "scale": n.input[1],
                    "zero": n.input[2],
                }
            )
        elif n.op_type == "DequantizeLinear" and n.input[0] in initializers:
            source = n.input[0].removesuffix("_quantized")
            if source not in originals:
                raise ValueError("quantized constant has no FP32 counterpart")
            rounded[source] = n.name
    groups = []
    uses = Counter(v for n in float_model.graph.node for v in n.input)
    for n in float_model.graph.node:
        if n.op_type in ("Conv", "Gemm"):
            names = list(n.input[1:])
            if any(uses[name] != 1 for name in names):
                raise ValueError("isolated parameter groups require unshared constants")
            if any(name not in rounded for name in names):
                raise ValueError("unmapped Conv/Gemm constants")
            groups.append(
                {
                    "kind": "parameters",
                    "name": n.name,
                    "operator": n.op_type,
                    "constants": names,
                    "dequantizers": [rounded[name] for name in names],
                }
            )
    if len({s["name"] for s in activations}) != len(activations):
        raise ValueError("ambiguous duplicate activation site")
    return activations, groups


def intervene(float_model, qdq_model, spec: dict):
    """One fixed-grid activation or one stored-constant group; all else stays FP32."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    model = copy.deepcopy(float_model)
    constants = {v.name: numpy_helper.to_array(v) for v in qdq_model.graph.initializer}
    qnodes = {n.name: n for n in qdq_model.graph.node}
    if spec["kind"] == "parameters":
        replacements = {}
        for name, dqname in zip(spec["constants"], spec["dequantizers"], strict=True):
            dq = qnodes[dqname]
            encoded = constants[dq.input[0]].astype(np.float32)
            scale = constants[dq.input[1]]
            zero = constants[dq.input[2]].astype(np.float32)
            axis = next((a.i for a in dq.attribute if a.name == "axis"), 1)
            shape = [1] * encoded.ndim
            shape[axis] = scale.size
            replacements[name] = (encoded - zero.reshape(shape)) * scale.reshape(shape)
        for t in model.graph.initializer:
            if t.name in replacements:
                t.CopyFrom(numpy_helper.from_array(replacements[t.name], t.name))
    elif spec["kind"] == "activation":
        target = spec["name"]
        names = {t.name for t in model.graph.initializer}
        names.update(v for n in model.graph.node for v in (*n.input, *n.output))
        injected = ("diagnostic_scale", "diagnostic_zero", "diagnostic_q", "diagnostic_dq")
        if any(name in names for name in injected):
            raise ValueError("diagnostic graph-name collision")
        scale, zero, quant, dequant = injected
        for destination, source in ((scale, spec["scale"]), (zero, spec["zero"])):
            model.graph.initializer.append(
                numpy_helper.from_array(constants[source].copy(), destination)
            )
        q = helper.make_node("QuantizeLinear", [target, scale, zero], [quant], name="diagnostic_Q")
        dq = helper.make_node(
            "DequantizeLinear", [quant, scale, zero], [dequant], name="diagnostic_DQ"
        )
        new_nodes = []
        if target in {v.name for v in model.graph.input}:
            new_nodes.extend((q, dq))
        for n in model.graph.node:
            n.input[:] = [dequant if v == target else v for v in n.input]
            new_nodes.append(n)
            if target in n.output:
                new_nodes.extend((q, dq))
        for output in model.graph.output:
            if output.name == target:
                output.name = dequant
        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
    else:
        raise ValueError("unknown diagnostic intervention")
    onnx.checker.check_model(model)
    return model


def batches(bank, sources: list[dict], role: str) -> tuple:
    if role not in ("train", "validation") or any(r["role"] != role for r in bank.rows):
        raise ValueError("diagnostic accepts TRAIN/VAL banks only")
    arrays = []
    seen = set()
    for row in sources:
        index = row["bank_index"]
        if index in seen or index < 0 or index >= len(bank.rows):
            raise ValueError("invalid or duplicate probe index")
        seen.add(index)
        if row["role"] != role or any(
            row[k] != bank.rows[index][k]
            for k in ("camera", "timestamp", "slot_id", "label", "input_sha256")
        ):
            raise ValueError("probe source identity/role changed")
        value = bank.gather([index]).numpy()
        if hashlib.sha256(value.tobytes()).hexdigest() != row["input_sha256"]:
            raise ValueError("probe normalized pixels changed")
        arrays.append(value)
    return tuple(arrays)


def evaluate(model_bytes: bytes, arrays: tuple, rows: list[dict], baseline=None) -> dict:
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
    outputs = [runtime.run(None, {runtime.get_inputs()[0].name: x})[0][0] for x in arrays]
    logits = np.asarray(outputs, dtype=np.float64)
    if logits.shape != (len(rows), 2) or not np.isfinite(logits).all():
        raise ValueError("invalid diagnostic logits")
    labels = np.asarray([r["label"] for r in rows])
    predicted = logits.argmax(1)
    shifted = logits - logits.max(1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(rows)), labels]
    result = {
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "loss": float(losses.mean()),
        "metrics": occupancy_metrics(labels.tolist(), predicted.tolist()),
        "logits": logits.tolist(),
        "per_camera": {},
    }
    for camera in sorted({r["camera"] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r["camera"] == camera]
        result["per_camera"][camera] = occupancy_metrics(
            labels[ix].tolist(), predicted[ix].tolist()
        )
    if baseline is not None:
        reference_logits = np.asarray(baseline["logits"])
        result.update(
            loss_increase=result["loss"] - baseline["loss"],
            lost_correct=int(
                np.count_nonzero((reference_logits.argmax(1) == labels) & (predicted != labels))
            ),
            logit_rmse=float(np.sqrt(np.mean((logits - reference_logits) ** 2))),
        )
    return result


def grid_errors(float_model, qdq_model, sites: list[dict], arrays: tuple) -> list[dict]:
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    model = copy.deepcopy(float_model)
    del model.graph.output[:]
    for spec in sites:
        model.graph.output.append(
            helper.make_tensor_value_info(spec["name"], TensorProto.FLOAT, None)
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    runtime = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    constants = {v.name: numpy_helper.to_array(v) for v in qdq_model.graph.initializer}
    totals = [
        dict(
            count=0,
            clamped_count=0,
            squared_signal=0.0,
            squared_error=0.0,
            min_value=float("inf"),
            max_value=-float("inf"),
        )
        for _ in sites
    ]
    for x in arrays:
        outputs = runtime.run(None, {runtime.get_inputs()[0].name: x})
        for spec, accumulator, value in zip(sites, totals, outputs, strict=True):
            scale, zero = float(constants[spec["scale"]]), constants[spec["zero"]]
            limits = np.iinfo(zero.dtype)
            codes = np.rint(value / scale) + float(zero)
            restored = (np.clip(codes, limits.min, limits.max) - float(zero)) * scale
            accumulator["count"] += value.size
            accumulator["clamped_count"] += int(
                np.count_nonzero((codes < limits.min) | (codes > limits.max))
            )
            accumulator["squared_signal"] += float(np.sum(value.astype(np.float64) ** 2))
            accumulator["squared_error"] += float(
                np.sum((restored.astype(np.float64) - value) ** 2)
            )
            accumulator["min_value"] = min(accumulator["min_value"], float(value.min()))
            accumulator["max_value"] = max(accumulator["max_value"], float(value.max()))
    return [
        {
            **spec,
            **a,
            "scale_value": float(constants[spec["scale"]]),
            "clamped_fraction": a["clamped_count"] / a["count"],
            "relative_l2": (a["squared_error"] / max(a["squared_signal"], 1e-24)) ** 0.5,
        }
        for spec, a in zip(sites, totals, strict=True)
    ]


def select_interventions(interventions: list[dict], limits: dict[str, int]) -> list[dict]:
    selected = []
    for kind, limit in limits.items():
        ranked = sorted(
            [v for v in interventions if v["spec"]["kind"] == kind],
            key=lambda v: (
                -v["probe_results"]["train"]["loss_increase"],
                -v["probe_results"]["train"]["lost_correct"],
                v["spec"]["name"],
            ),
        )
        selected.extend(v["spec"] for v in ranked[:limit])
    return selected


def run(workspace: Path, protocol_path: Path) -> Path:
    import onnx
    import torch

    protocol, _ = read_document(workspace, protocol_path, "protocol.json")
    check_refs(workspace, [*protocol["inputs"].values(), *protocol["code"]], False)
    plan, inputs = protocol["plan"], protocol["inputs"]
    torch.set_num_threads(1)
    training = load_bank(workspace, Path(inputs["train"]["path"]).parent)
    validation = load_bank(workspace, Path(inputs["validation"]["path"]).parent)
    sources = {"train": protocol["train_probes"], "validation": protocol["validation_probes"]}
    arrays = {
        "train": batches(training, sources["train"], "train"),
        "validation": batches(validation, sources["validation"], "validation"),
    }
    floating = onnx.load(str(workspace / inputs["fp32"]["path"]))
    quantized = onnx.load(str(workspace / inputs["ptq"]["path"]))
    sites, groups = catalog(floating, quantized)
    if len(sites) > plan["max_activation_sites"] or len(groups) > plan["max_parameter_groups"]:
        raise ValueError("graph exceeds bounded sensitivity scan")
    output = reserve(workspace, "camera_pv_quantization_diagnostic", False)
    controls_dir = output / "controls"
    controls_dir.mkdir()
    components = component_controls(
        workspace / inputs["fp32"]["path"], workspace / inputs["ptq"]["path"], controls_dir
    )
    models = {n: (workspace / inputs[n]["path"]).read_bytes() for n in ("fp32", "ptq", "qat")}
    models.update(
        {n: control["path"].read_bytes() for n, control in components["controls"].items()}
    )
    screens = {}
    for role in arrays:
        screens[role] = {}
        for name, model in models.items():
            screens[role][name] = evaluate(
                model, arrays[role], sources[role], screens[role].get("fp32")
            )
    print("Component controls evaluated on TRAIN/VAL probes", flush=True)
    grids = {
        role: grid_errors(floating, quantized, sites, values) for role, values in arrays.items()
    }
    interventions = []
    for index, spec in enumerate([*sites, *groups]):
        started = perf_counter()
        data = intervene(floating, quantized, spec).SerializeToString()
        values = {
            role: evaluate(data, arrays[role], sources[role], screens[role]["fp32"])
            for role in arrays
        }
        interventions.append(
            {"spec": spec, "probe_results": values, "elapsed_s": perf_counter() - started}
        )
        if (index + 1) % 20 == 0:
            print(f"Sensitivity {index + 1}/{len(sites) + len(groups)}", flush=True)
    selected = select_interventions(
        interventions,
        {
            "activation": plan["validation_top_activation_sites"],
            "parameters": plan["validation_top_parameter_groups"],
        },
    )
    full_rows = [{**r, "bank_index": i} for i, r in enumerate(validation.rows)]
    full_arrays = batches(validation, full_rows, "validation")
    confirmed = {}
    for name, data in models.items():
        confirmed[name] = evaluate(data, full_arrays, full_rows, confirmed.get("fp32"))
        print("Full VAL", name, confirmed[name]["metrics"]["accuracy"], flush=True)
    for index, spec in enumerate(selected):
        data = intervene(floating, quantized, spec).SerializeToString()
        path = controls_dir / f"confirmed_{index:02d}.onnx"
        with path.open("xb") as stream:
            stream.write(data)
        confirmed[f"isolated_{index:02d}"] = {
            **evaluate(data, full_arrays, full_rows, confirmed["fp32"]),
            "spec": spec,
            "onnx": reference(workspace, path),
        }
        print(
            "Full VAL isolated",
            spec["name"],
            confirmed[f"isolated_{index:02d}"]["metrics"]["accuracy"],
            flush=True,
        )
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "scope": plan["scope"],
            "sources": sources,
            "full_validation_rows": full_rows,
            "components": {
                **components,
                "controls": {
                    name: {**v, "path": reference(workspace, v["path"])}
                    for name, v in components["controls"].items()
                },
            },
            "probes": screens,
            "activation_grids": grids,
            "interventions": interventions,
            "confirmation": confirmed,
            "ranking_role": "train",
            "test_or_threshold_calibration_loaded": False,
            "integer_kernel_claim_for_controls": False,
            "energy_j": None,
            "energy_estimate_j": None,
            "device": capture_device_profile(),
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "numpy", "onnx", "onnxruntime")
            ),
        },
    )
    lines = [
        "# MobileNet quantization diagnosis",
        "",
        plan["scope"],
        "",
        "| Full VAL model/control | Accuracy | Mean CE |",
        "| --- | ---: | ---: |",
    ]
    lines += [
        f"| {name} | {v['metrics']['accuracy']:.2%} | {v['loss']:.5f} |"
        for name, v in confirmed.items()
    ]
    lines += [
        "",
        "Isolated controls execute FP32 arithmetic with selected rounding interventions. "
        "They are not deployment candidates. Sites ranked only on TRAIN probes; "
        "VAL confirms diagnostics, no test or threshold fit. No measured latency/energy claim.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("applications/camera_pv/quantization_diagnostic_plan.json"),
    )
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.plan)
        if args.command == "freeze"
        else run(Path.cwd(), args.protocol)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
