"""Frozen native ESP32 INT8/INT16 preparation for the parking YOLO segmenter."""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import quantiles
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.provenance import capture_provenance

PLAN = Path("applications/camera_pv/yolo_precision_plan.json")
TRAINED = Path("results/camera_pv_parking_augmented/20261212T185141845585Z_77e6795871")
DATA = Path("artifacts/camera_pv_carpk_transfer_reviewed/20261212T185141845585Z_77e6795871")
TOOLS = Path("artifacts/esp32_tool_downloads/env")


def tensor_from_bgr(image):
    import numpy as np
    import torch

    if image.shape != (320, 320, 3):
        raise ValueError("exact320px BGR crops required")
    return (
        torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))).float()[None]
        / 255
    )


def init(w):
    from applications.camera_pv.segmentation_finetune import environment

    environment(w)
    import cv2
    import torch

    cv2.setNumThreads(2)
    torch.manual_seed(7)


def tool_environment(w):
    sys.path.insert(0, str(w / TOOLS))


def freeze_sources(w, out):
    files = [
        Path(__file__).relative_to(w),
        PLAN,
        Path("applications/camera_pv/esp32_bias_guard.py"),
        Path("applications/camera_pv/esp32_native_model.py"),
    ]
    refs = []
    for path in files:
        target = out / "code" / path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(w / path, target)
        refs.append(reference(w, target))
    return refs


def prepare(w):
    init(w)
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from ultralytics import YOLO

    selected, _ = read_document(w, TRAINED, "selection.json")
    data, _ = read_document(w, DATA, "protocol.json")
    out = reserve(w, "camera_pv_yolo_precision_protocol", False)
    code = freeze_sources(w, out)
    train = [t for t in data["tiles"] if t["role"] == "train"]
    validation = [t for t in data["tiles"] if t["role"] == "val"]
    samples = quantiles(train, 64)
    model = YOLO(str(w / selected["weights"]["path"])).model.float().eval()
    parameters = sum(t.numel() for t in model.parameters())
    model.fuse(verbose=False)
    head = model.model[-1]
    head.export = True
    head.format = "onnx"
    head.dynamic = False
    sample = tensor_from_bgr(cv2.imread(str(w / samples[0]["image"]["path"])))
    graph = out / "model_fp32.onnx"
    with torch.inference_mode():
        expected = model(sample)
        torch.onnx.export(
            model,
            sample,
            str(graph),
            input_names=["images"],
            output_names=["detections", "prototypes"],
            opset_version=18,
            dynamo=False,
            do_constant_folding=True,
        )
    exported = onnx.load(str(graph))
    onnx.checker.check_model(exported)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    checks = []
    for t in quantiles(validation, 3):
        batch = tensor_from_bgr(cv2.imread(str(w / t["image"]["path"])))
        with torch.inference_mode():
            gold = [x.numpy() for x in model(batch)]
        actual = session.run(None, {"images": batch.numpy()})
        checks.append(
            {
                "input": t["image"],
                "maximum_absolute_error": [
                    float(np.max(np.abs(a - b))) for a, b in zip(gold, actual)
                ],
                "allclose": [
                    bool(np.allclose(a, b, rtol=1e-3, atol=2e-3)) for a, b in zip(gold, actual)
                ],
            }
        )
    if not all(all(c["allclose"]) for c in checks):
        raise ValueError("export parity failed; preserve export and diagnose before quantization")
    write_json(
        out / "protocol.json",
        {
            "plan": json.loads((w / PLAN).read_text()),
            "source": selected["weights"],
            "prepared": reference(w, DATA / "protocol.json"),
            "onnx": reference(w, graph),
            "calibration": samples,
            "validation": validation,
            "input_shape": [1, 3, 320, 320],
            "seed": 7,
            "parameters_unfused": parameters,
            "output_shapes": [list(t.shape) for t in expected],
            "parity": checks,
            "operators": dict(Counter(n.op_type for n in exported.graph.node)),
            "code": code,
            "tool_wheels": [reference(w, p) for p in (w / TOOLS.parent).glob("*.whl")],
            "device": capture_device_profile(),
            "provenance": capture_provenance(
                w, runtime_packages=("torch", "ultralytics", "onnx", "onnxruntime")
            ),
        },
    )
    finish(out, tuple(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
    print("PROTOCOL", out, flush=True)


def graph_inventory(graph, bits):
    from esp_ppq.IR import QuantableOperation

    rows = []
    for op in graph.operations.values():
        row = {"name": op.name, "type": op.type, "platform": op.platform.name}
        if isinstance(op, QuantableOperation):
            row["input_bits"] = [c.num_of_bits for c in op.input_quant_config]
            row["output_bits"] = [c.num_of_bits for c in op.output_quant_config]
            row["states"] = [c.state.name for c in op.config]
        if op.type in ("Conv", "ConvTranspose", "Gemm"):
            if not isinstance(op, QuantableOperation):
                raise ValueError("weighted op stayed floating point")
            if any(
                c.num_of_bits != bits for c in (*op.input_quant_config[:2], *op.output_quant_config)
            ):
                raise ValueError("unexpected mixed weighted precision")
        rows.append(row)
    return {"operations": rows, "platform_counts": dict(Counter(r["platform"] for r in rows))}


def quantize(w, protocol, bits):
    init(w)
    import cv2
    import torch

    tool_environment(w)
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import (
        espdl_quantize_onnx,
        export_ppq_graph,
        get_target_platform,
        load_native_graph,
    )
    from esp_ppq.executor import TorchExecutor
    from esp_ppq.parser import NativeExporter

    from applications.camera_pv.esp32_bias_guard import guard_bias_ranges, parameters_digest
    from applications.camera_pv.esp32_native_model import grid_digest

    p, _ = read_document(w, protocol, "protocol.json")
    for r in [p["source"], p["onnx"], *[t["image"] for t in p["calibration"]]]:
        if reference(w, Path(r["path"])) != r:
            raise ValueError("frozen source/calibration changed")
    out = reserve(w, f"camera_pv_yolo_int{bits}", False)
    code = freeze_sources(w, out)
    write_json(
        out / "binding.json",
        {
            "protocol": reference(w, protocol / "protocol.json"),
            "bits": bits,
            "target": "esp32s3",
            "calibration_roles": [t["role"] for t in p["calibration"]],
            "code": code,
            "provenance": capture_provenance(w),
        },
    )
    batches = [tensor_from_bgr(cv2.imread(str(w / t["image"]["path"]))) for t in p["calibration"]]
    setting = QuantizationSettingFactory.espdl_setting(num_of_bits=bits)
    setting.quantize_parameter_setting.calib_algorithm = "minmax"
    setting.quantize_activation_setting.calib_algorithm = "minmax"
    print("QUANTIZING", bits, out, flush=True)
    # ESP-PPQ simplifies and writes onnx_import_file in place. Never pass a sealed source.
    copied = out / "quantize_input.onnx"
    shutil.copyfile(w / p["onnx"]["path"], copied)
    try:
        with (out / "tool.log").open("x", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                graph = espdl_quantize_onnx(
                    str(copied),
                    str(out / "unused.espdl"),
                    batches,
                    len(batches),
                    p["input_shape"],
                    target="esp32s3",
                    quant_type="w8a8" if bits == 8 else "w16a16",
                    debug=bits == 16,
                    setting=setting,
                    device="cpu",
                    error_report=False,
                    skip_export=True,
                )
        before = parameters_digest(graph)
        repair = guard_bias_ranges(graph)
        assert parameters_digest(graph) == before
        inventory = graph_inventory(graph, bits)
        write_json(out / "precision.json", inventory)
        write_json(out / "bias_guard.json", repair)
        NativeExporter().export(str(out / "graph.native"), graph)
        sample = batches[0]
        with torch.inference_mode():
            expected = TorchExecutor(graph, device="cpu").forward(sample)
        outputs = list(graph.outputs)
        with (out / "export.log").open("x", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                export_ppq_graph(
                    graph,
                    get_target_platform(
                        "esp32s3", quant_type="w8a8" if bits == 8 else "w16a16", debug=bits == 16
                    ),
                    str(out / "model.espdl"),
                    str(out / "quantization.json"),
                    values_for_test={
                        "inputs": {next(iter(graph.inputs)): sample},
                        "outputs": dict(zip(outputs, expected)),
                    },
                )
        reloaded = load_native_graph(str(out / "graph.native"))
        assert grid_digest(reloaded) == grid_digest(graph)
        with torch.inference_mode():
            actual = TorchExecutor(reloaded, device="cpu").forward(sample)
        if not all(torch.equal(a, b) for a, b in zip(expected, actual)):
            raise ValueError("native save/reload changed output")
        write_json(
            out / "model.json",
            {
                "bits": bits,
                "native": reference(w, out / "graph.native"),
                "espdl": reference(w, out / "model.espdl"),
                "bytes": (out / "model.espdl").stat().st_size,
                "outputs": outputs,
                "output_shapes": [list(v.shape) for v in expected],
                "roundtrip_exact": True,
                "trained": False,
                "grid_digest": grid_digest(graph),
                "host_simulation_only": True,
                "energy_j": None,
                "energy_estimate_j": None,
            },
        )
        if reference(w, Path(p["onnx"]["path"])) != p["onnx"]:
            raise ValueError("native tool changed the sealed source")
        finish(out, tuple(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
        print("MODEL", out, flush=True)
    except Exception:
        (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("FAILED", out, flush=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "quantize"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--bits", type=int, choices=(8, 16))
    a = parser.parse_args()
    w = Path.cwd().resolve()
    prepare(w) if a.action == "prepare" else quantize(w, a.protocol, a.bits)
