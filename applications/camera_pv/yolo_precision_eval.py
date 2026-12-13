"""Identical segmentation postprocessing for FP32 and vendor native-grid simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.segmentation import SegmentationSpec, reproject_mask
from applications.camera_pv.segmentation_pilot import predict
from applications.camera_pv.segmentation_quality import aggregate, metrics
from applications.camera_pv.train import write_json
from applications.camera_pv.yolo_precision import init, tensor_from_bgr, tool_environment
from edge_ai.utils.provenance import capture_provenance


class Predictor:
    def __init__(self, w, protocol, native=None):
        import torch

        p, _ = read_document(w, protocol, "protocol.json")
        self.native = native
        self.raw_names = p.get("raw_output_names")
        if native is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(w / p["onnx"]["path"]), options, providers=["CPUExecutionProvider"]
            )
        else:
            tool_environment(w)
            from esp_ppq.api import load_native_graph
            from esp_ppq.executor import TorchExecutor

            model, _ = read_document(w, native, "model.json")
            self.graph = load_native_graph(str(w / model["native"]["path"]))
            self.executor = TorchExecutor(self.graph, device="cpu")
        self.torch = torch

    def raw(self, batch):
        if self.native is None:
            values = [
                self.torch.from_numpy(x) for x in self.session.run(None, {"images": batch.numpy()})
            ]
            names = [o.name for o in self.session.get_outputs()]
        else:
            values = [v.float() for v in self.executor.forward(batch)]
            names = list(self.graph.outputs)
        if self.raw_names:
            from applications.camera_pv.yolo_precision_raw import decode

            by_name = dict(zip(names, values))
            return decode(
                *(
                    by_name[self.raw_names[k]]
                    for k in ("regression", "scores", "coefficients", "prototypes")
                )
            )
        return values

    def predict(self, source, **kwargs):
        from ultralytics.engine.results import Results
        from ultralytics.utils import nms, ops

        if kwargs.get("imgsz") != 320 or not kwargs.get("retina_masks"):
            raise ValueError("precision adapter requires unchanged320 retina-mask path")
        with self.torch.inference_mode():
            values = self.raw(tensor_from_bgr(source))
            predictions = next(x for x in values if x.ndim == 3)
            proto = next(x for x in values if x.ndim == 4)
            decoded = nms.non_max_suppression(
                predictions,
                conf_thres=kwargs["conf"],
                iou_thres=kwargs["iou"],
                classes=kwargs["classes"],
                nc=80,
                max_det=kwargs["max_det"],
            )[0]
            masks = None
            if len(decoded):
                masks = ops.process_mask_native(
                    proto[0], decoded[:, 6:], decoded[:, :4], source.shape[:2]
                )
                keep = masks.amax((-2, -1)) > 0
                decoded, masks = decoded[keep], masks[keep]
            return [
                Results(
                    source,
                    path="",
                    names={i: str(i) for i in range(80)},
                    boxes=decoded[:, :6],
                    masks=masks,
                )
            ]


def reference_masks(path):
    import cv2
    import numpy as np

    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if fields[0] != "2":
            raise ValueError("parking VAL must contain car class2")
        coords = np.asarray(list(map(float, fields[1:])), dtype="float32").reshape(-1, 2)
        canvas = np.zeros((320, 320), dtype="uint8")
        cv2.fillPoly(canvas, [np.rint(coords * 320).astype("int32")], 1)
        mask = reproject_mask(canvas.astype(bool), "car", 1.0, (0, 0, 320, 320), (320, 320), 0)
        if mask is None:
            raise ValueError("empty manual-derived VAL target")
        out.append(mask)
    return out


def validate(w, protocol, models):
    init(w)
    import cv2
    import numpy as np

    from ultralytics import YOLO

    p, _ = read_document(w, protocol, "protocol.json")
    out = reserve(w, "camera_pv_yolo_precision_validation", False)
    write_json(
        out / "protocol.json",
        {
            "source": reference(w, protocol / "protocol.json"),
            "models": [reference(w, m / "model.json") for m in models],
            "code": reference(w, Path(__file__).relative_to(w)),
            "rule": (
                "frozen widths,54 original VAL crops,320 input,IoU0.5; "
                "QAT trigger1pp recall/F1 drop"
            ),
            "provenance": capture_provenance(w),
        },
    )
    baseline = Predictor(w, protocol)
    pytorch = YOLO(str(w / p["source"]["path"]))
    parity = []
    for t in p["validation"][::18]:
        image = cv2.imread(str(w / t["image"]["path"]))
        a = predict(pytorch, image, (0, 0, 320, 320), (320, 320), 0, SegmentationSpec())
        b = predict(baseline, image, (0, 0, 320, 320), (320, 320), 0, SegmentationSpec())
        exact = len(a) == len(b) and all(
            x.label == y.label and x.box == y.box and np.array_equal(x.mask, y.mask)
            for x, y in zip(a, b)
        )
        parity.append(
            {"input": t["image"], "same_instances_boxes_masks": exact, "counts": [len(a), len(b)]}
        )
    if not all(r["same_instances_boxes_masks"] for r in parity):
        write_json(out / "failed_parity.json", parity)
        raise ValueError("FP32 postprocessing differs; diagnose before width comparison")
    del pytorch
    results = {}
    for name, native in [
        ("fp32", None),
        *[(f"int{read_document(w, m, 'model.json')[0]['bits']}", m) for m in models],
    ]:
        backend = baseline if native is None else Predictor(w, protocol, native)
        rows = []
        for i, t in enumerate(p["validation"]):
            image = cv2.imread(str(w / t["image"]["path"]))
            targets = reference_masks(w / t["label"]["path"])
            predictions = predict(
                backend, image, (0, 0, 320, 320), (320, 320), 0, SegmentationSpec()
            )
            row = {
                "input": t["image"],
                "label": t["label"],
                "metrics": metrics(targets, predictions, (320, 320)),
            }
            rows.append(row)
            if (i + 1) % 18 == 0:
                print("VAL", name, i + 1, "/54", flush=True)
        summary = aggregate([r["metrics"] for r in rows])
        for m in summary.values():
            m["f1"] = (
                2 * m["tp"] / (2 * m["tp"] + m["fp"] + m["fn"])
                if 2 * m["tp"] + m["fp"] + m["fn"]
                else None
            )
        results[name] = {"summary": summary, "rows": rows}
        print("SUMMARY", name, json.dumps(summary["mask"]), flush=True)
        if native is not None:
            del backend
    base = results["fp32"]["summary"]["mask"]
    for name in ("int8", "int16"):
        current = results[name]["summary"]["mask"]
        results[name]["qat_triggered"] = any(base[k] - current[k] > 0.01 for k in ("recall", "f1"))
    write_json(
        out / "report.json",
        {
            "results": results,
            "fp32_postprocessing_parity": parity,
            "energy_j": None,
            "energy_estimate_j": None,
            "scope": "CPU native-grid simulation, not board execution",
            "provenance": capture_provenance(w),
        },
    )
    finish(out, ("protocol.json", "report.json"))
    print("VALIDATION", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs=2, required=True)
    a = parser.parse_args()
    validate(Path.cwd().resolve(), a.protocol, a.models)
