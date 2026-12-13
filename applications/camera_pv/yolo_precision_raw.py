"""Equivalent separate raw YOLO heads; floating decode is explicit postprocessing."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.train import write_json
from applications.camera_pv.yolo_precision import freeze_sources, init, tensor_from_bgr


def decode(regression, scores, coefficients, prototypes):
    import torch

    batch, channels, count = regression.shape
    if channels != 64 or count != 2100 or scores.shape != (batch, 80, 2100):
        raise ValueError("unexpected fixed320/80-class YOLO raw head")
    distributions = regression.reshape(batch, 4, 16, count).softmax(2)
    distance = (distributions * torch.arange(16, dtype=regression.dtype).reshape(1, 1, 16, 1)).sum(
        2
    )
    anchors = []
    strides = []
    for size, stride in ((40, 8), (20, 16), (10, 32)):
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        anchors.append(torch.stack((x, y)).reshape(2, -1).to(regression.dtype) + 0.5)
        strides.append(torch.full((1, size * size), stride, dtype=regression.dtype))
    anchor = torch.cat(anchors, 1)[None]
    stride = torch.cat(strides, 1)[None]
    left = anchor - distance[:, :2]
    right = anchor + distance[:, 2:]
    box = torch.cat(((left + right) / 2, right - left), 1) * stride
    return torch.cat((box, scores.sigmoid(), coefficients), 1), prototypes


def prepare(w, parent):
    init(w)
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    p, _ = read_document(w, parent, "protocol.json")
    out = reserve(w, "camera_pv_yolo_raw_precision_protocol", False)
    graph = onnx.load(str(w / p["onnx"]["path"]))
    producers = {n: op for op in graph.graph.node for n in op.output}
    final = producers["detections"]
    if final.op_type != "Concat" or len(final.input) != 3:
        raise ValueError("unrecognized YOLO decode tail")
    sigmoid = producers[final.input[1]]
    if sigmoid.op_type != "Sigmoid":
        raise ValueError("unrecognized score decoder")
    split = producers[sigmoid.input[0]]
    if split.op_type != "Split" or len(split.output) != 2:
        raise ValueError("unrecognized raw head split")
    names = {
        "regression": split.output[0],
        "scores": split.output[1],
        "coefficients": final.input[2],
        "prototypes": "prototypes",
    }
    path = out / "model_fp32.onnx"
    onnx.utils.extract_model(
        str(w / p["onnx"]["path"]), str(path), ["images"], list(names.values())
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    full = ort.InferenceSession(
        str(w / p["onnx"]["path"]), options, providers=["CPUExecutionProvider"]
    )
    raw = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    parity = []
    for t in p["validation"][::18]:
        batch = tensor_from_bgr(cv2.imread(str(w / t["image"]["path"])))
        expected = full.run(None, {"images": batch.numpy()})
        values = raw.run(list(names.values()), {"images": batch.numpy()})
        with torch.inference_mode():
            actual = decode(*(torch.from_numpy(a) for a in values))
        errors = [float(np.max(np.abs(a - b.numpy()))) for a, b in zip(expected, actual)]
        if not all(
            np.allclose(a, b.numpy(), rtol=1e-3, atol=2e-3) for a, b in zip(expected, actual)
        ):
            raise ValueError("raw heads+decode changed mathematical outputs")
        parity.append({"input": t["image"], "maximum_absolute_error": errors})
    code = freeze_sources(w, out)
    target = out / "code" / Path(__file__).name
    shutil.copyfile(Path(__file__), target)
    code.append(reference(w, target))
    p.update(
        onnx=reference(w, path),
        parent_protocol=reference(w, parent / "protocol.json"),
        raw_output_names=names,
        output_format="separate_raw_heads",
        code=code,
        raw_decode_parity=parity,
        output_shapes=[
            [d.dim_value for d in o.type.tensor_type.shape.dim]
            for o in onnx.load(str(path)).graph.output
        ],
    )
    p["plan"] = {
        **p["plan"],
        "conversion_amendment": "Shared coordinate/score INT8 output scale8 zeroed probabilities. "
        "Expose raw regression/class logits, coefficients and prototypes before decode. "
        "Same learned operations/weights, unchanged input/masks. DFL/anchors/sigmoid/NMS/mask "
        "reconstruction are explicit FP32 postprocessing outside native model. "
        "Same correction for both widths, chosen from TRAIN/VAL diagnosis, no TEST tuning.",
    }
    write_json(out / "protocol.json", p)
    finish(out, tuple(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file()))
    print("RAW_PROTOCOL", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    a = parser.parse_args()
    prepare(Path.cwd().resolve(), a.parent)
