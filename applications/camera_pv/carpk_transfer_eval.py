"""Frozen GF2 box evaluation and descriptive PKLot slot regression, before/after."""

from __future__ import annotations

import argparse
import gc
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from applications.camera_pv.box_mask_pilot import parse_boxes
from applications.camera_pv.carpk_transfer_data import OLD, PLAN, STUDENT
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.parking_augmented_assess import REFINEMENT, freeze, slot_rows
from applications.camera_pv.parking_decision import summarize
from applications.camera_pv.segmentation import SegmentationSpec, tile_boxes
from applications.camera_pv.segmentation_finetune import environment
from applications.camera_pv.segmentation_pilot import predict, save_variant
from applications.camera_pv.segmentation_quality import match, run
from applications.camera_pv.segmentation_refinements import refine
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

PRIOR = Path("artifacts/camera_pv_parking_augmented_assessment/20261211T232140114952Z_dc84de45a1")
CALIBRATION = Path(
    "artifacts/camera_pv_parking_proxy_calibration/20261211T230643697763Z_1abd23570b"
)


@dataclass(frozen=True)
class BoxReference:
    box: tuple[int, int, int, int]
    confidence: float = 1.0


def pooled(rows):
    counts = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn")}
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {
        **counts,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def assess(w, data, prepared, trained):
    environment(w)
    import cv2
    import numpy as np
    import torch

    from ultralytics import YOLO

    torch.set_num_threads(1)
    torch.manual_seed(7)
    source, _ = read_document(w, data, "source.json")
    protocol, _ = read_document(w, prepared, "protocol.json")
    selection, _ = read_document(w, trained, "selection.json")
    baseline, _ = read_document(w, STUDENT, "selection.json")
    refinement, _ = read_document(w, REFINEMENT, "selection.json")
    cal, _ = read_document(w, CALIBRATION, "calibration.json")
    prior, _ = read_document(w, PRIOR, "report.json")
    if selection["protocol"] != reference(w, prepared / "protocol.json"):
        raise ValueError("model selection from a different mixed-data protocol")
    epoch = selection["selected"]["epoch"]
    checkpoints = list(trained.glob(f"epoch_{epoch:03d}_*/resume.pt"))
    if len(checkpoints) != 1:
        raise ValueError("candidate checkpoint not uniquely bound")
    weights = {"baseline": baseline["weights"], "candidate": reference(w, checkpoints[0])}
    frames = [f for f in source["frames"] if f["role"] == "test"]
    if len(frames) != 6 or any(f["location"] != "GF2" for f in frames):
        raise ValueError("held-out GF2 frame mismatch")
    if any(f["location"] == "GF2" for f in source["frames"] if f["role"] == "train"):
        raise ValueError("held-out location leaked to TRAIN")
    out = reserve(w, "camera_pv_carpk_transfer_assessment", False)
    code = []
    for path in (
        Path(__file__).relative_to(w),
        Path("applications/camera_pv/segmentation_quality.py"),
        Path("applications/camera_pv/segmentation_refinements.py"),
        Path("applications/camera_pv/segmentation_pilot.py"),
        PLAN,
    ):
        target = out / "code" / path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(w / path, target)
        code.append(reference(w, target))
    write_json(
        out / "protocol.json",
        {
            "frames": frames,
            "weights": weights,
            "prepared": reference(w, prepared / "protocol.json"),
            "selection": reference(w, trained / "selection.json"),
            "acquisition": reference(w, data / "source.json"),
            "spec": SegmentationSpec(),
            "matching": "mask-enclosing boxes IoU>=0.5, confidence greedy",
            "pseudo_masks_used_as_test_truth": False,
            "code": code,
            "provenance": capture_provenance(w),
        },
    )
    # Freeze PKLot protocols before any TEST inference as well.
    pk_protocol = freeze(
        w,
        OLD,
        weights["candidate"],
        "test",
        (reference(w, trained / "selection.json"), reference(w, CALIBRATION / "calibration.json")),
    )
    results = {}
    for name, weight in weights.items():
        if reference(w, Path(weight["path"])) != weight:
            raise ValueError("frozen evaluation weights changed")
        model = YOLO(str(w / weight["path"]), task="segment")
        if sum(t.numel() for t in model.model.parameters()) != 2876848:
            raise ValueError("student architecture grew or changed")
        rows = []
        for i, f in enumerate(frames):
            folder = out / name / f"frame_{i:03d}"
            folder.mkdir(parents=True, exist_ok=False)
            for key in ("image", "annotation"):
                if reference(w, Path(f[key]["path"])) != f[key]:
                    raise ValueError("frozen test input changed")
            image = cv2.imread(str(w / f["image"]["path"]))
            h, width = image.shape[:2]
            gt = [
                BoxReference(a.box)
                for a in parse_boxes((w / f["annotation"]["path"]).read_text(), width, h)
            ]
            raw, calls = [], []
            for cid, tile in enumerate(tile_boxes(width, h, SegmentationSpec())):
                x, y, right, bottom = tile
                start = perf_counter()
                found = predict(
                    model,
                    image[y:bottom, x:right].copy(),
                    tile,
                    (width, h),
                    cid,
                    SegmentationSpec(),
                )
                calls.append({"tile": tile, "seconds": perf_counter() - start})
                raw.extend(found)
            raw_meta = save_variant(folder, "tiled", image, raw, calls, SegmentationSpec())
            predictions = refine(
                raw, np.ones((h, width), dtype=bool), SegmentationSpec(), refinement["selected"]
            )
            matches = match(gt, predictions, boxes=True)
            row = {
                "frame": f,
                "truth": [list(a.box) for a in gt],
                "predictions": [{"box": p.box, "confidence": p.confidence} for p in predictions],
                "box": matches,
                "raw": raw_meta,
                "calls": calls,
            }
            write_json(folder / "metrics.json", row)
            finish(folder, tuple(p.name for p in folder.iterdir() if p.is_file()))
            rows.append(matches)
            print(
                f"GF2 {name} {i + 1}/6 TP={matches['tp']} FP={matches['fp']} FN={matches['fn']}",
                flush=True,
            )
        results[name] = {"boxes": pooled(rows), "frames": len(frames)}
        del model
        gc.collect()
    pk_study = run(w, pk_protocol)
    if not (pk_study / "complete.json").exists():
        print("PKLOT_PENDING", pk_study, flush=True)
        return
    pk_report, _ = read_document(w, pk_study, "report.json")
    old_raw, _ = read_document(
        w, Path(prior["results"]["selected"]["raw"]["path"]).parent, "report.json"
    )
    if [f["image"] for f in pk_report["frames"]] != [f["image"] for f in old_raw["frames"]]:
        raise ValueError("PKLot regression inputs/order changed")
    slot_decisions = slot_rows(w, pk_study, cal["choice"]["threshold"], refinement["maps"])
    write_json(
        out / "report.json",
        {
            "carpk": results,
            "pklot": {
                "baseline": prior["results"]["selected"]["slot_metrics"],
                "candidate": summarize(slot_decisions),
                "candidate_rows": slot_decisions,
                "baseline_source": reference(w, PRIOR / "report.json"),
                "candidate_source": reference(w, pk_study / "report.json"),
            },
            "selected_on_original_val": selection["new_weights_selected"],
            "baseline_val_map": selection["baseline_val_map"],
            "candidate_val_map": selection["selected"]["metrics"]["metrics/mAP50-95(M)"],
            "candidate_epoch": epoch,
            "pseudo_train_tiles": protocol["pseudo_tiles"],
            "provenance": capture_provenance(w, runtime_packages=("ultralytics", "torch", "numpy")),
            "energy_j": None,
            "energy_estimate_j": None,
            "limits": (
                "GF2 internal held-out boxes only; previous PKLot TEST descriptive regression. "
                "No mask accuracy against pseudo-labels, night, gap geometry or board/PV proof."
            ),
        },
    )
    finish(out, ("protocol.json", "report.json"))
    print("ASSESSMENT", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    a = parser.parse_args()
    assess(Path.cwd().resolve(), a.data, a.prepared, a.trained)
