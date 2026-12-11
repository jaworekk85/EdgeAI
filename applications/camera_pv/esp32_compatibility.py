"""Read-only ESP-DL importer/export probe; no training or requantization."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import math
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance


def graph_facts(model) -> dict:
    import numpy as np
    from onnx import numpy_helper

    arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    qdq = [n for n in model.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
    scales = {n.input[1] for n in qdq}
    zeros = {n.input[2] for n in qdq if len(n.input) > 2 and n.input[2]}
    payload = Counter()
    for array in arrays.values():
        payload[str(array.dtype)] += array.nbytes
    direct_float_conv = [
        n.name
        for n in model.graph.node
        if n.op_type == "Conv" and n.input[1] in arrays and arrays[n.input[1]].dtype == np.float32
    ]
    return {
        "operators": dict(Counter(n.op_type for n in model.graph.node)),
        "initializer_bytes_by_dtype": dict(payload),
        "initializer_total_bytes": sum(payload.values()),
        "scale_tensors": len(scales),
        "per_channel_scale_tensors": sum(arrays[n].size > 1 for n in scales),
        "non_power_of_two_scale_tensors": sum(
            bool(np.any(np.frexp(arrays[n])[0] != 0.5)) for n in scales
        ),
        "nonzero_zero_point_tensors": sum(bool(np.any(arrays[n] != 0)) for n in zeros),
        "direct_fp32_convolutions": direct_float_conv,
    }


def tensor_estimate(model) -> dict:
    """Sequential raw-ONNX tensors, no fusion/reuse/scratch; never MCU peak RAM."""
    import numpy as np
    import onnx

    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    constants = {t.name for t in model.graph.initializer}
    sizes, unknown = {}, []
    for value in [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]:
        tensor = value.type.tensor_type
        if not tensor.HasField("shape") or any(
            not d.HasField("dim_value") or d.dim_value <= 0 for d in tensor.shape.dim
        ):
            unknown.append(value.name)
            continue
        sizes[value.name] = (
            math.prod(d.dim_value for d in tensor.shape.dim)
            * np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)).itemsize
        )
    uses = Counter(name for n in model.graph.node for name in n.input if name)
    outputs = {v.name for v in model.graph.output}
    live = {v.name for v in model.graph.input if v.name not in constants}
    missing = {
        name
        for n in model.graph.node
        for name in (*n.input, *n.output)
        if name and name not in constants and name not in sizes
    }
    peak = sum(sizes.get(name, 0) for name in live)
    for node in model.graph.node:
        live.update(name for name in node.output if name and name not in constants)
        peak = max(peak, sum(sizes.get(name, 0) for name in live))
        for name in node.input:
            uses[name] -= 1
            if uses[name] == 0 and name not in outputs:
                live.discard(name)
        for name in node.output:
            if uses[name] == 0 and name not in outputs:
                live.discard(name)
    return {
        "sequential_unfused_tensors_bytes": peak if not missing else None,
        "unknown_values": sorted(set(unknown) | missing),
        "basis": "Static ONNX shapes, simultaneous input/output tensors, no in-place reuse; "
        "DQ weight outputs included, constant initializers excluded. Not a compiled MCU "
        "allocation, upper bound or fit proof; excludes scratch, runtime, alignment, camera, "
        "radio, stacks and fragmentation. Backend folding/fusion can change this estimate.",
        "camera_rgb565_1280x720_bytes": 1280 * 720 * 2,
        "camera_rgb888_1280x720_bytes": 1280 * 720 * 3,
        "compiled_mcu_peak_bytes": None,
    }


def probe(workspace: Path, trained_path: Path, tool_path: Path) -> Path:
    import onnx
    import torch

    trained, _ = read_document(workspace, trained_path, "trained.json")
    source = trained["onnx"]
    source_path = workspace / source["path"]
    if sha256_file(source_path) != source["sha256"]:
        raise ValueError("deployment source model changed")
    output = reserve(workspace, "camera_pv_esp32_compatibility", False)
    wheel_refs = [reference(workspace, p) for p in sorted(tool_path.parent.glob("*.whl"))]
    write_json(
        output / "protocol.json",
        {
            "trained": reference(workspace, trained_path / "trained.json"),
            "source": source,
            "code": reference(workspace, Path(__file__)),
            "tool_wheels": wheel_refs,
            "scope": "One CPU diagnostic of the exact source graph. Import/trace and debug-only "
            "ESP-DL FP32 export on a disposable copy. No QAT, PTQ, new scale fitting, labels, "
            "quality comparison, promotion, firmware/hardware or measured-energy claim.",
            "provenance": capture_provenance(workspace),
        },
    )
    model = onnx.load(str(source_path))
    onnx.checker.check_model(model)
    facts, memory = graph_facts(model), tensor_estimate(model)
    sys.path.insert(0, str(tool_path.resolve(strict=True)))
    from packaging.requirements import Requirement

    versions, unmet = {}, []
    for package in ("esp-ppq", "onnxsim", "onnxscript", "cryptography", "rich"):
        versions[package] = importlib.metadata.version(package)
        for value in importlib.metadata.requires(package) or []:
            requirement = Requirement(value)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            try:
                version = importlib.metadata.version(requirement.name)
            except importlib.metadata.PackageNotFoundError:
                version = None
            if version is None or version not in requirement.specifier:
                unmet.append({"requirement": value, "observed": version})
    if unmet:
        raise ValueError(f"isolated ESP-PPQ dependencies unmet: {unmet}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dummy = torch.zeros(1, 3, 96, 96)
    attempts = {}
    with (output / "tool.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            from esp_ppq.api import espdl_quantize_onnx, load_onnx_graph
            from esp_ppq.executor import TorchExecutor

            for stage in ("import_and_trace", "debug_export"):
                try:
                    if stage == "import_and_trace":
                        graph = load_onnx_graph(str(source_path))
                        attempts["parsed_operations"] = len(graph.operations)
                        TorchExecutor(graph, device="cpu").tracing_operation_meta(dummy)
                    else:
                        # The vendor API simplifies and overwrites its ONNX input!
                        # Always pass a new disposable copy, never the source artifact.
                        copied = output / "export_input.onnx"
                        shutil.copyfile(source_path, copied)
                        espdl_quantize_onnx(
                            onnx_import_file=str(copied),
                            espdl_export_file=str(output / "debug_only.espdl"),
                            calib_dataloader=[dummy],
                            calib_steps=1,
                            input_shape=[1, 3, 96, 96],
                            target="esp32s3",
                            quant_type="none",
                            device="cpu",
                            error_report=False,
                        )
                    attempts[stage] = {"status": "completed"}
                except Exception as exc:
                    traceback.print_exc(file=log)
                    attempts[stage] = {
                        "status": "failed",
                        "exception": type(exc).__name__,
                        "message": str(exc),
                    }
    if sha256_file(source_path) != source["sha256"]:
        raise ValueError("vendor probe modified the original model")
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, output / "protocol.json"),
            "source": source,
            "graph": facts,
            "memory_estimate": memory,
            "attempts": attempts,
            "tool_versions": versions,
            "unmet_dependencies": unmet,
            "native_toolchain": {
                name: shutil.which(name)
                for name in ("idf.py", "xtensa-esp32s3-elf-gcc", "cmake", "ninja")
            },
            "native_firmware_build": "not_attempted_no_verified_deployable_model",
            "verdict": "current_QDQ_FP32_graph_not_verified_deployable_as_is_via_ESP_DL",
            "hardware_fit_verified": False,
            "source_unchanged": True,
            "energy_j": None,
            "energy_estimate_j": None,
            "sources": [
                "https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html",
                "https://github.com/espressif/esp-dl/blob/master/operator_support_state.md",
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--tool-path", type=Path, required=True)
    args = parser.parse_args()
    result = probe(Path.cwd(), args.trained, args.tool_path)
    print(result.relative_to(Path.cwd()).as_posix())
