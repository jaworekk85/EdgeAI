"""One fixed FP32-prefix/INT8 MobileNet candidate with existing role/evidence guards."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mobilenet_int8 import (
    assess,
    calibrate,
    graph_storage,
    load,
    require_paired,
)
from applications.camera_pv.multiview import check_refs
from applications.camera_pv.quantization_diagnostic import select_interventions
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.compression.recipe import CompressionDetails, CompressionRecipe
from edge_ai.compression.spec import CompressionSpec
from edge_ai.compression.verification import (
    finish,
    probe_onnx,
    reserve_directory,
    verify_float_graphs,
    verify_prepared_identity,
)
from edge_ai.datasets.classification import ClassificationManifest
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict


def prefix_convolutions(model, activations: list[str]) -> list[str]:
    """All Conv ancestors of protected tensors, preserving original graph order."""
    producers = {v: i for i, n in enumerate(model.graph.node) for v in n.output}
    leaves = {v.name for v in (*model.graph.input, *model.graph.initializer)}
    pending, visited = list(activations), set()
    for name in activations:
        if name not in producers:
            raise ValueError("unknown protected activation")
    while pending:
        name = pending.pop()
        if name in leaves or not name:
            continue
        if name not in producers:
            raise ValueError("unresolved prefix graph input")
        index = producers[name]
        if index not in visited:
            visited.add(index)
            pending.extend(model.graph.node[index].input)
    result = [
        n.name for i, n in enumerate(model.graph.node) if i in visited and n.op_type == "Conv"
    ]
    if not result or len(set(result)) != len(result) or not all(result):
        raise ValueError("protected Conv names must be nonempty and unique")
    return result


def verify_prefix(source, derived, activations: list[str], excluded: list[str]) -> dict:
    import numpy as np
    from onnx import numpy_helper

    originals = {n.name: n for n in source.graph.node if n.op_type == "Conv"}
    converted = {n.name: n for n in derived.graph.node if n.op_type == "Conv"}
    a = {t.name: numpy_helper.to_array(t) for t in source.graph.initializer}
    b = {t.name: numpy_helper.to_array(t) for t in derived.graph.initializer}
    boundaries = set(activations) | {v for name in excluded for v in originals[name].output}
    for n in derived.graph.node:
        if (
            n.op_type == "QuantizeLinear"
            and n.input[0].removesuffix("_QuantizeLinear_Input") in boundaries
        ):
            raise ValueError("quantization reached a protected activation")
    float_elements = 0
    for name in excluded:
        old, new = originals[name], converted[name]
        if list(new.input) != list(old.input) or list(new.output) != list(old.output):
            raise ValueError("protected Conv interfaces changed")
        for value in old.input[1:]:
            if (
                value not in b
                or b[value].dtype != np.float32
                or not np.array_equal(a[value], b[value])
            ):
                raise ValueError("protected Conv constants changed")
        float_elements += a[old.input[1]].size
    expected = {
        n.input[1]
        for n in source.graph.node
        if n.op_type in ("Conv", "Gemm", "MatMul") and n.name not in excluded
    }
    quantized = {
        name.removesuffix("_quantized"): value
        for name, value in b.items()
        if value.dtype == np.int8 and value.ndim >= 2
    }
    if set(quantized) != expected:
        raise ValueError("remaining matrix weights were not quantized as declared")
    return {
        "protected_convolutions": excluded,
        "protected_activations": activations,
        "fp32_weight_elements": int(float_elements),
        "int8_weight_elements": sum(v.size for v in quantized.values()),
        "int8_weight_names": sorted(name + "_quantized" for name in quantized),
        "fp32_prefix_verified": True,
    }


def quantize_graph(source: Path, destination: Path, reader, excluded: list[str]):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    if destination.exists():
        raise ValueError("quantized destination already exists")
    quantize_static(
        source,
        destination,
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        nodes_to_exclude=excluded,
        calibrate_method=CalibrationMethod.MinMax,
        calibration_providers=["CPUExecutionProvider"],
        use_external_data_format=False,
    )


def freeze(workspace: Path, plan_path: Path) -> Path:
    import onnx

    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    parent = load(workspace, Path(plan["parent_protocol"]))
    diagnostic, _ = read_document(workspace, Path(plan["diagnostic"]), "report.json")
    selected = select_interventions(diagnostic["interventions"], {"activation": 3})
    if plan["protect_activations"] != [v["name"] for v in selected]:
        raise ValueError("protected prefix must match the preceding TRAIN-only ranking")
    if (
        plan["seed"],
        plan["timing_samples"],
        plan["timing_repetitions"],
        plan["timing_warmup"],
    ) != (7, 256, 3, 20):
        raise ValueError("candidate differs from its fixed scope")
    diagnostic_protocol, _ = read_document(
        workspace, Path(diagnostic["protocol"]["path"]).parent, "protocol.json"
    )
    check_refs(
        workspace, [*diagnostic_protocol["inputs"].values(), *diagnostic_protocol["code"]], False
    )
    ptq, _ = read_document(workspace, Path(plan["ptq_prepared"]), "prepared.json")
    fp32 = reference(workspace, Path(ptq["onnx"]["path"]).parent / "preprocessed.onnx")
    if (
        diagnostic_protocol["inputs"]["fp32"] != fp32
        or ptq["float_trained"] != parent["inputs"]["trained"]
    ):
        raise ValueError("diagnostic/quantizer FP32 ancestor mismatch")
    excluded = prefix_convolutions(
        onnx.load(str(workspace / fp32["path"])), plan["protect_activations"]
    )
    inputs = {
        **parent["inputs"],
        "plan": plan_ref,
        "fp32_preprocessed": fp32,
        "parent_int8_protocol": reference(
            workspace, Path(plan["parent_protocol"]) / "protocol.json"
        ),
        "initialization_inputs": reference(
            workspace, Path(plan["initialization_inputs"]) / "inputs.json"
        ),
        "diagnostic": reference(workspace, Path(plan["diagnostic"]) / "report.json"),
        "ptq_assessment": reference(workspace, Path(plan["ptq_assessment"]) / "report.json"),
        "qat_assessment": reference(workspace, Path(plan["qat_assessment"]) / "report.json"),
    }
    for name in ("ptq_assessment", "qat_assessment"):
        read_document(workspace, Path(inputs[name]["path"]).parent, "report.json")
        inputs[name + "_predictions"] = reference(
            workspace, Path(inputs[name]["path"]).parent / "predictions.json"
        )
    check_refs(workspace, inputs.values(), False)
    output = reserve(workspace, "camera_pv_mixed_precision_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "rule": parent["rule"],
            "fp32_threshold": parent["fp32_threshold"],
            "protected_nodes": excluded,
            "code": [
                *parent["code"],
                *[
                    reference(workspace, Path(p))
                    for p in (
                        "applications/camera_pv/mixed_precision.py",
                        "applications/camera_pv/quantization_diagnostic.py",
                    )
                ],
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def require_inputs(assets: dict, protocol: dict):
    if assets["protocol"] != protocol["inputs"]["parent_int8_protocol"]:
        raise ValueError("scale inputs belong to another parent protocol")
    if len(assets["scale_sources"]) != 1056 or any(
        r["role"] != "train" for r in assets["scale_sources"]
    ):
        raise ValueError("scale fitting requires exactly the frozen 1056 TRAIN inputs")
    calibration = from_dict(ClassificationManifest, assets["calibration"])
    evaluation = from_dict(ClassificationManifest, assets["verification"])
    if len(calibration.samples) != 1056 or len(evaluation.samples) != 32:
        raise ValueError("frozen scale/verification manifest counts changed")
    if calibration.split != "train" or any(
        r["role"] != "validation" for r in assets["verification_sources"]
    ):
        raise ValueError("scale fitting and verification roles changed")
    if {
        "path": calibration.source_manifest_path,
        "sha256": calibration.source_manifest_sha256,
    } != protocol["inputs"]["train"]:
        raise ValueError("scale manifest is not bound to the frozen TRAIN bank")
    if (
        evaluation.split != "validation"
        or {
            "path": evaluation.source_manifest_path,
            "sha256": evaluation.source_manifest_sha256,
        }
        != protocol["inputs"]["validation"]
    ):
        raise ValueError("verification manifest is not bound to the frozen VAL bank")
    calibration.require_disjoint(evaluation)
    return calibration, evaluation


def quantize(workspace: Path, protocol_path: Path) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader

    protocol = load(workspace, protocol_path)
    plan, inputs = protocol["plan"], protocol["inputs"]
    assets, _ = read_document(
        workspace, Path(inputs["initialization_inputs"]["path"]).parent, "inputs.json"
    )
    calibration, evaluation = require_inputs(assets, protocol)
    calibration.verify(workspace)
    evaluation.verify(workspace)
    trained, _ = read_document(workspace, Path(inputs["trained"]["path"]).parent, "trained.json")
    source = from_dict(ArtifactIdentity, trained["onnx"])
    fp32_path = workspace / inputs["fp32_preprocessed"]["path"]
    probes = tuple(evaluation.batch(workspace, i)[0] for i in range(len(evaluation.samples)))
    verify_float_graphs(source.verify(workspace), fp32_path, probes)
    original = onnx.load(str(fp32_path))
    if prefix_convolutions(original, plan["protect_activations"]) != protocol["protected_nodes"]:
        raise ValueError("protected prefix changed after freezing")
    output = reserve(workspace, "camera_pv_mixed_precision", False)
    root = reserve_directory(output / "onnx", workspace)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.index = 0

        def get_next(self):
            if self.index == len(calibration.samples):
                return None
            value, _ = calibration.batch(workspace, self.index)
            self.index += 1
            return {original.graph.input[0].name: value}

    print("Mixed precision: FP32 Conv prefix", protocol["protected_nodes"], flush=True)
    quantize_graph(fp32_path, root / "model.onnx", Reader(), protocol["protected_nodes"])
    coverage = verify_prefix(
        original,
        onnx.load(str(root / "model.onnx")),
        plan["protect_activations"],
        protocol["protected_nodes"],
    )
    evidence = probe_onnx(root / "model.onnx", probes, workspace, quantized=True)
    scope = (
        "Mixed FP32 prefix / S8S8 INT8 remaining matrix weights and QDQ boundaries; "
        "floating I/O, protected prefix and other fallback operators. CPU-only artifact, "
        "not all-integer MCU compilation, RAM proof or measured energy."
    )
    details = CompressionDetails(
        CompressionRecipe("parking_mobile_fp32_prefix", "int8"),
        source,
        tuple(coverage["int8_weight_names"]),
        coverage["int8_weight_elements"],
        coverage["int8_weight_elements"] + coverage["fp32_weight_elements"],
        scope,
        package_versions(("onnx", "onnxruntime", "numpy")),
        calibration_manifest=calibration,
        kernel_evidence=evidence,
    )
    identity = ArtifactIdentity(
        (root / "model.onnx").relative_to(workspace).as_posix(),
        sha256_file(root / "model.onnx"),
        "onnx",
        source.checkpoint_sha256,
        {
            "compression_details": to_dict(details),
            "fp32_prefix": coverage,
            "preprocessed_source": inputs["fp32_preprocessed"],
            "settings": {
                "per_channel": True,
                "signed": True,
                "format": "QDQ",
                "calibration": "MinMax",
                "excluded_nodes": protocol["protected_nodes"],
            },
        },
    )
    finish(identity, root)
    verify_prepared_identity(identity, workspace)
    nominal = replace(
        from_dict(CompressionSpec, trained["nominal"]),
        method="quantization",
        precision="int8",
        calibration=calibration.digest(),
        kernel_support=True,
        kernel_support_method="observed integer CPU operators with protected FP32 prefix",
        details=details,
    )
    write_json(
        output / "prepared.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "float_trained": inputs["trained"],
            "onnx": identity,
            "nominal": nominal,
            "scale_inputs": inputs["initialization_inputs"],
            "graph": {**graph_storage(root / "model.onnx"), **coverage, "scope": scope},
            "test_or_threshold_calibration_loaded": False,
            "device": capture_device_profile(),
            "provenance": capture_provenance(
                workspace, runtime_packages=("onnx", "onnxruntime", "numpy")
            ),
        },
    )
    close(output)
    return output


def review(workspace, protocol_path, prepared_path, decision_path):
    protocol = load(workspace, protocol_path)
    result = assess(workspace, protocol_path, prepared_path, decision_path)
    paired, _ = read_document(workspace, result, "report.json")
    current = json.loads((result / "predictions.json").read_text(encoding="utf-8"))["rows"]
    metrics = {"fp32": paired["metrics"]["fp32"]}
    for name, key in (("ptq", "int8_original_cut"), ("qat", "int8_calibrated_cut")):
        ref = protocol["inputs"][name + "_assessment"]
        old, _ = read_document(workspace, Path(ref["path"]).parent, "report.json")
        rows = json.loads(
            (workspace / protocol["inputs"][name + "_assessment_predictions"]["path"]).read_text(
                encoding="utf-8"
            )
        )["rows"]
        require_paired(rows, current)
        metrics[name] = old["metrics"][key]
    metrics["mixed"] = paired["metrics"]["int8_calibrated_cut"]
    output = reserve(workspace, "camera_pv_mixed_precision_review", False)
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "assessment": reference(workspace, result / "report.json"),
            "metrics": metrics,
            "paired_cpu_timing": paired["timing"],
            "scope": protocol["plan"]["scope"],
            "provenance": capture_provenance(workspace),
        },
    )
    lines = [
        "# Mixed-precision MobileNet review",
        "",
        protocol["plan"]["scope"],
        "",
        "| Model | UFPR04 accuracy | UFPR05 accuracy | PUCPR accuracy | CNR accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, values in metrics.items():
        numbers = " | ".join(
            f"{values[c]['argmax']['accuracy']:.2%}"
            for c in ("UFPR04", "UFPR05", "PUCPR", "CNR_all")
        )
        lines.append(f"| {name} | {numbers} |")
    lines += [
        "",
        f"Calibrated mixed threshold: {paired['int8_threshold']}. Detailed risk/recall, size "
        "and new paired FP32/mixed timings are in the assessment; prior PTQ/QAT timings "
        "are not treated as paired measurements. No fresh test, MCU or energy claim.",
        "",
        f"Assessment: `{(result / 'report.md').relative_to(workspace).as_posix()}`.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "quantize", "calibrate", "assess"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/mixed_precision_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "freeze":
        result = freeze(workspace, args.plan)
    elif args.command == "quantize":
        result = quantize(workspace, args.protocol)
    elif args.command == "calibrate":
        result = calibrate(workspace, args.protocol, args.prepared)
    else:
        result = review(workspace, args.protocol, args.prepared, args.decision)
    print(result.relative_to(workspace).as_posix(), flush=True)
