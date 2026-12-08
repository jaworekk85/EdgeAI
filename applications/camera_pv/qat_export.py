"""QAT export guard allowing one final-grid rounding step, with equal decisions."""

from __future__ import annotations

from applications.camera_pv.improvement import reference
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.qat_model import grid_hashes
from applications.camera_pv.transfer_study import predictions


def rounding_guard(maximum, step, top1):
    if not top1 or maximum > step * 1.01 + 1e-6:
        raise ValueError("QAT export exceeds one output step or changes a probe decision")


def export_integer(model, probes, path):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import numpy_helper

    initial_codes_equal = model.export(path)
    graph = onnx.load(str(path)).graph
    final = next(n for n in graph.node if graph.output[0].name in n.output)
    arrays = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    if final.op_type != "DequantizeLinear" or arrays[final.input[1]].size != 1:
        raise ValueError("QAT rounding guard requires an explicit scalar output grid")
    step = float(arrays[final.input[1]])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    optimized = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    unfused = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    maximum, simulated, top1, sim_top1 = 0.0, 0.0, True, True
    with torch.inference_mode():
        for batch in probes:
            a = optimized.run(None, {optimized.get_inputs()[0].name: batch})[0]
            b = unfused.run(None, {unfused.get_inputs()[0].name: batch})[0]
            c = model(torch.from_numpy(batch.copy())).numpy()
            if not np.isfinite(a).all() or a.shape != c.shape:
                raise ValueError("invalid QAT export logits")
            maximum = max(maximum, float(np.max(np.abs(a - b))))
            simulated = max(simulated, float(np.max(np.abs(b - c))))
            top1 &= bool(np.array_equal(a.argmax(1), b.argmax(1)))
            sim_top1 &= bool(np.array_equal(b.argmax(1), c.argmax(1)))
    rounding_guard(maximum, step, top1)
    return {
        "samples": len(probes),
        "max_abs_logit_difference": maximum,
        "output_step": step,
        "maximum_allowed_output_steps": 1,
        "top1_equal": top1,
        "initial_integer_codes_equal": initial_codes_equal,
        "qat_simulation_max_abs_error": simulated,
        "qat_simulation_top1_equal": sim_top1,
    }


def exported_validation(workspace, model, bank, probes, directory):
    import torch

    if any(r["role"] != "validation" for r in bank.rows):
        raise ValueError("QAT checkpoint selection requires validation sources")
    model.eval()
    before = grid_hashes(model)
    directory.mkdir()
    parity = export_integer(model, probes, directory / "model.onnx")
    artifact = reference(workspace, directory / "model.onnx")
    rows = predictions(workspace, artifact, bank)
    metrics = {}
    for camera in sorted({r["camera"] for r in rows}):
        subset = [r for r in rows if r["camera"] == camera]
        labels = [r["label"] for r in subset]
        metrics[camera] = {
            "loss": float(
                torch.nn.functional.cross_entropy(
                    torch.tensor([r["logits"] for r in subset]), torch.tensor(labels)
                )
            ),
            "metrics": occupancy_metrics(labels, [r["argmax"] for r in subset]),
        }
    if before != grid_hashes(model):
        raise ValueError("validation changed fixed QAT grids")
    return metrics, {"onnx": artifact, "parity": parity}
