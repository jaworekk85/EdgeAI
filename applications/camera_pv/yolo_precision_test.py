"""Frozen-width descriptive test on human CARPK boxes and PKLot occupancy labels."""

from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

from applications.camera_pv.box_mask_pilot import parse_boxes
from applications.camera_pv.carpk_transfer_eval import (
    CALIBRATION,
    PRIOR,
    REFINEMENT,
    BoxReference,
    pooled,
)
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.parking_decision import decide, summarize
from applications.camera_pv.pklot import parse_annotation
from applications.camera_pv.segmentation import SegmentationSpec, tile_boxes, visible_union
from applications.camera_pv.segmentation_pilot import predict, save_variant
from applications.camera_pv.segmentation_quality import match
from applications.camera_pv.segmentation_refinements import monitoring_masks, refine
from applications.camera_pv.train import write_json
from applications.camera_pv.yolo_precision import init
from applications.camera_pv.yolo_precision_eval import Predictor
from edge_ai.utils.provenance import capture_provenance

DATA = Path("artifacts/camera_pv_carpk_transfer_data/20261212T184349382990Z_cf3177a06c")
OLD = Path("artifacts/camera_pv_parking_augmented/20261211T230307381055Z_3de5cd3ee4")


def run(w, protocol, int8, int16):
    init(w)
    import cv2
    import numpy as np

    source, _ = read_document(w, DATA, "source.json")
    old, _ = read_document(w, OLD, "protocol.json")
    maps, _ = read_document(w, REFINEMENT, "selection.json")
    cal, _ = read_document(w, CALIBRATION, "calibration.json")
    before, _ = read_document(w, PRIOR, "report.json")
    frames = [{**f, "dataset": "carpk"} for f in source["frames"] if f["role"] == "test"]
    frames += [{**f, "dataset": "pklot"} for f in old["frames"] if f["role"] == "test"]
    out = reserve(w, "camera_pv_yolo_precision_test", False)
    copy = out / "evaluation.py"
    shutil.copyfile(Path(__file__), copy)
    write_json(
        out / "protocol.json",
        {
            "source": reference(w, protocol / "protocol.json"),
            "models": {
                "int8": reference(w, int8 / "model.json"),
                "int16": reference(w, int16 / "model.json"),
            },
            "frames": frames,
            "threshold": cal["choice"]["threshold"],
            "maps": maps["maps"],
            "postprocessing": maps["selected"],
            "code": reference(w, copy),
            "scope": "Reused TEST descriptive comparison, no width/threshold/QAT selection here",
            "provenance": capture_provenance(w),
        },
    )
    results = {}
    for name, native in (("fp32", None), ("int8_qat", int8), ("int16", int16)):
        backend = Predictor(w, protocol, native)
        carpk = []
        slots = []
        for i, f in enumerate(frames):
            folder = out / name / f"frame_{i:03d}"
            folder.mkdir(parents=True, exist_ok=False)
            if reference(w, Path(f["image"]["path"])) != f["image"]:
                raise ValueError("test source changed")
            image = cv2.imread(str(w / f["image"]["path"]))
            h, width = image.shape[:2]
            raw = []
            for cid, tile in enumerate(tile_boxes(width, h, SegmentationSpec())):
                x, y, right, bottom = tile
                raw.extend(
                    predict(
                        backend,
                        image[y:bottom, x:right].copy(),
                        tile,
                        (width, h),
                        cid,
                        SegmentationSpec(),
                    )
                )
            metadata = save_variant(folder, "tiled", image, raw, [], SegmentationSpec())
            row = {"frame": f, "raw": metadata}
            if f["dataset"] == "carpk":
                gt = [
                    BoxReference(a.box)
                    for a in parse_boxes((w / f["annotation"]["path"]).read_text(), width, h)
                ]
                predictions = refine(
                    raw, np.ones((h, width), dtype=bool), SegmentationSpec(), maps["selected"]
                )
                counts = match(gt, predictions, boxes=True)
                carpk.append(counts)
                row["box"] = counts
            else:
                union = visible_union(raw, (width, h))
                known, unknown, _ = monitoring_masks(f["metadata"], maps["maps"][f["camera"]])
                truth = parse_annotation(
                    w / f["slot_xml"]["path"], f["camera"], None, allow_unlabeled=True
                )
                decisions = []
                for slot_id, (label, polygon, _) in truth.items():
                    result = decide(
                        slot_id, polygon, union, known, unknown, cal["choice"]["threshold"]
                    )
                    decisions.append(
                        {
                            "frame": i,
                            "image": f["image"],
                            "camera": f["camera"],
                            "slot_id": slot_id,
                            "truth": label,
                            "prediction": result.prediction,
                            "occupied_fraction": result.occupied_fraction,
                            "reason": result.reason,
                        }
                    )
                slots.extend(decisions)
                row["slots"] = decisions
            write_json(folder / "metrics.json", row)
            finish(folder, tuple(p.name for p in folder.iterdir() if p.is_file()))
            print("TEST", name, i + 1, "/24", flush=True)
        results[name] = {"carpk": pooled(carpk), "pklot": summarize(slots)}
        del backend
        gc.collect()
    # Same source FP32 control must reproduce the prior occupancy operating point.
    if results["fp32"]["pklot"] != before["results"]["selected"]["slot_metrics"]:
        # PRIOR is pre-CARPK; bind the latest assessment with two more true frees.
        latest, _ = read_document(
            w,
            Path("artifacts/camera_pv_carpk_transfer_assessment/20261212T185927117537Z_8144b59241"),
            "report.json",
        )
        if results["fp32"]["pklot"] != latest["pklot"]["candidate"]:
            raise ValueError("FP32 source replay changed slot decisions")
    write_json(
        out / "report.json",
        {
            "results": results,
            "energy_j": None,
            "energy_estimate_j": None,
            "scope": (
                "Host native-grid simulation; not proof of integer board output parity "
                "or full-node memory/energy"
            ),
            "provenance": capture_provenance(w),
        },
    )
    finish(out, ("protocol.json", "report.json", "evaluation.py"))
    print("TEST_REPORT", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "int8", "int16"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    run(Path.cwd().resolve(), a.protocol, a.int8, a.int16)
