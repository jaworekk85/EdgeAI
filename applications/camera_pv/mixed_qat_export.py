"""Verify exact QAT graph/master export; backend rounding is diagnostic only.

The untouched mixed source already differs across ORT optimization modes.
Updating integer initializers does not perform a graph conversion. Export
fidelity therefore checks every code against the masters independently, plus
unchanged operators, grids and FP32 constants. Quality uses optimized ONNX VAL.
"""

from __future__ import annotations

from applications.camera_pv.improvement import reference
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.qat_model import grid_hashes
from applications.camera_pv.qat_resume import same_graph
from applications.camera_pv.transfer_study import predictions


def verify_master_codes(model, exported):
    import numpy as np
    from onnx import numpy_helper

    arrays = {t.name: numpy_helper.to_array(t) for t in exported.graph.initializer}
    total = 0
    for name, (key, scale_name, zero_name, axis) in model.specs.items():
        value = model.masters[key].detach().cpu().double().numpy()
        scale = model.constant(scale_name).cpu().double().numpy()
        zero = model.constant(zero_name).cpu().double().numpy()
        shape = [1] * value.ndim
        shape[axis] = scale.size
        limits = np.iinfo(arrays[name].dtype)
        expected = np.clip(
            np.rint(value / scale.reshape(shape) + zero.reshape(shape)), limits.min, limits.max
        ).astype(arrays[name].dtype)
        if not np.array_equal(expected, arrays[name]):
            raise ValueError("exported integer codes differ from the actual QAT masters")
        total += expected.size
    return {
        "master_integer_codes_exact": True,
        "checked_integer_elements": int(total),
        "checked_tensors": len(model.specs),
    }


def export_integer(workspace, model, probes, path, source):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    initial_codes_equal = model.export(path)
    exported = onnx.load(str(path))
    onnx.checker.check_model(exported)
    changed = same_graph(workspace, source, reference(workspace, path))
    exact = verify_master_codes(model, exported)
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
            if not all(np.isfinite(v).all() for v in (a, b, c)) or a.shape != c.shape:
                raise ValueError("invalid mixed QAT classifier logits")
            maximum = max(maximum, float(np.max(np.abs(a - b))))
            simulated = max(simulated, float(np.max(np.abs(b - c))))
            top1 &= bool(np.array_equal(a.argmax(1), b.argmax(1)))
            sim_top1 &= bool(np.array_equal(b.argmax(1), c.argmax(1)))
    return {
        **exact,
        "samples": len(probes),
        "initial_integer_codes_equal": initial_codes_equal,
        "changed_integer_tensors": changed,
        "graph_and_nonlearned_constants_unchanged": True,
        "max_abs_logit_difference": maximum,
        "top1_equal": top1,
        "qat_simulation_max_abs_error": simulated,
        "qat_simulation_top1_equal": sim_top1,
        "backend_rounding_is_diagnostic_only": True,
    }


def exported_validation(workspace, model, bank, probes, directory, source):
    import torch

    if any(r["role"] != "validation" for r in bank.rows):
        raise ValueError("QAT checkpoint selection requires validation sources")
    model.eval()
    before = grid_hashes(model)
    directory.mkdir()
    parity = export_integer(workspace, model, probes, directory / "model.onnx", source)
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
        raise ValueError("validation changed frozen QAT prefix/grid buffers")
    return metrics, {"onnx": artifact, "parity": parity}
