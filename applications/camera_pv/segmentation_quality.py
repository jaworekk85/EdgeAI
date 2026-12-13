"""Evaluation-only vehicle mask matching inside complete annotation regions."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from applications.camera_pv.esp32_checkpoints import pause_requested, worker
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import (
    canonical_image_path,
    local_index,
    read_annotations,
    select_frames,
)
from applications.camera_pv.segmentation import (
    SegmentationSpec,
    duplicate_groups,
    mask_intersection,
    reproject_mask,
    tile_boxes,
    visible_union,
)
from applications.camera_pv.segmentation_pilot import CODE_PATHS, PACKAGES, predict, save_variant
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict

SOURCE = Path("artifacts/camera_pv_metapklot_annotations/20261211T171021091958Z_90c9d7e610")
CODE = (*CODE_PATHS, "applications/camera_pv/metapklot.py",
        "applications/camera_pv/segmentation_quality.py",
        "applications/camera_pv/esp32_checkpoints.py")


def freeze(w: Path) -> Path:
    plan_path = Path("applications/camera_pv/metapklot_plan.json")
    plan = json.loads((w / plan_path).read_text())
    source, _ = read_document(w, SOURCE, "source.json")
    old, _ = read_document(w, Path(plan["model_protocol"]), "protocol.json")
    documents = {r["camera"]: read_annotations(w / r["archive"]["path"])
                 for r in source["sources"]}
    local = local_index(w)
    excluded = {("UFPR05", f["timestamp"][:10]) for f in old["frames"]}
    selected = select_frames(documents, local, plan, excluded)
    frames = []
    for row in selected:
        camera, meta = row["camera"], row["metadata"]
        ids = {c["id"] for c in documents[camera]["categories"] if c["name"].lower() == "car"}
        if not ids:
            raise ValueError("vehicle category missing")
        paths = sorted(local[canonical_image_path(meta["file_name"])])
        refs = [reference(w, p) for p in paths]
        if len({r["sha256"] for r in refs}) != 1:
            raise ValueError("local originals with same filename differ")
        annotations = [a for a in documents[camera]["annotations"]
                       if a["image_id"] == meta["id"] and a["category_id"] in ids]
        if any(a.get("iscrowd", 0) != 0 for a in annotations):
            raise ValueError("crowd annotation unsupported")
        frames.append({**row, "image": refs[0], "annotations": annotations})
    output = reserve(w, "camera_pv_segmentation_quality_protocol", False)
    write_json(output / "protocol.json", {
        "plan": plan, "spec": old["spec"], "frames": frames,
        "inputs": [reference(w, plan_path), reference(w, SOURCE / "source.json"),
                   *[r["archive"] for r in source["sources"]], old["weights"],
                   reference(w, Path(plan["model_protocol"]) / "protocol.json")],
        "weights": old["weights"], "code": [reference(w, Path(p)) for p in CODE],
        "device": capture_device_profile(),
        "provenance": capture_provenance(w, runtime_packages=(*PACKAGES, "pycocotools")),
    })
    finish(output, ("protocol.json",))
    return output


def verify(w, p):
    for r in [*p["inputs"], *p["code"], *[f["image"] for f in p["frames"]]]:
        if reference(w, Path(r["path"])) != r:
            raise ValueError("quality protocol input/code hash mismatch")


def region(meta):
    import numpy as np

    width, height = meta["width"], meta["height"]
    x, y, rw, rh = meta["annotationsRectangle"]
    if any(type(v) is not int for v in (x, y, rw, rh)) or not (
        0 <= x < x + rw <= width and 0 <= y < y + rh <= height
    ):
        raise ValueError("complete annotation rectangle invalid")
    result = np.zeros((height, width), dtype=bool)
    result[y:y + rh, x:x + rw] = True
    return result


def clip(mask, roi, score=1.0, call=0):
    height, width = roi.shape
    return reproject_mask(mask & roi, "car", score, (0, 0, width, height),
                          (width, height), call)


def truth(frame, roi):
    import numpy as np
    from pycocotools import mask as coco

    h, w = roi.shape
    items = []
    for a in frame["annotations"]:
        polygons = a["segmentation"]
        if not isinstance(polygons, list) or not polygons or any(
            len(p) < 6 or len(p) % 2 or not np.isfinite(p).all() for p in polygons
        ):
            raise ValueError("finite vehicle polygons required")
        mask = coco.decode(coco.merge(coco.frPyObjects(polygons, h, w))).astype(bool)
        item = clip(mask, roi)
        if item is not None:
            items.append(item)
    return items


def grouped(items, roi, spec):
    import numpy as np

    output = []
    for group in duplicate_groups(items, spec.duplicate_mask_fraction):
        mask = np.zeros_like(roi)
        for i in group:
            x0, y0, x1, y1 = items[i].box
            mask[y0:y1, x0:x1] |= items[i].mask
        item = clip(mask, roi, max(items[i].confidence for i in group))
        if item is not None:
            output.append(item)
    return output


def match(gt, predictions, *, boxes=False, threshold=0.5):
    used, matches = set(), []
    for i in sorted(range(len(predictions)), key=lambda i: (-predictions[i].confidence, i)):
        a = predictions[i]
        best, value = None, 0.0
        for j, b in enumerate(gt):
            if j in used:
                continue
            if boxes:
                inter = max(0, min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])) * max(
                    0, min(a.box[3], b.box[3]) - max(a.box[1], b.box[1]))
                areas = [(v.box[2] - v.box[0]) * (v.box[3] - v.box[1]) for v in (a, b)]
            else:
                inter = mask_intersection(a, b)
                areas = [int(v.mask.sum()) for v in (a, b)]
            iou = inter / (sum(areas) - inter)
            if iou > value:
                best, value = j, iou
        if best is not None and value >= threshold:
            used.add(best)
            matches.append({"prediction": i, "truth": best, "iou": value})
    tp = len(matches)
    return {"tp": tp, "fp": len(predictions) - tp, "fn": len(gt) - tp, "matches": matches}


def metrics(gt, pred, size):
    import numpy as np

    a, b = visible_union(gt, size), visible_union(pred, size)
    return {"mask": match(gt, pred), "box": match(gt, pred, boxes=True),
            "pixel": {"tp": int(np.count_nonzero(a & b)),
                      "fp": int(np.count_nonzero(~a & b)),
                      "fn": int(np.count_nonzero(a & ~b))}}


def aggregate(rows):
    result = {}
    for kind in ("mask", "box", "pixel"):
        counts = {key: sum(r[kind][key] for r in rows) for key in ("tp", "fp", "fn")}
        tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
        result[kind] = {**counts, "precision": tp / (tp + fp) if tp + fp else None,
                        "recall": tp / (tp + fn) if tp + fn else None,
                        "iou": tp / (tp + fp + fn) if tp + fp + fn else None}
    return result


def run(w, protocol_path, study=None):
    p, _ = read_document(w, protocol_path, "protocol.json")
    verify(w, p)
    study = study or reserve(w, "camera_pv_segmentation_quality", False, result=True)
    binding = reference(w, protocol_path / "protocol.json")
    if (study / "binding.json").exists():
        if json.loads((study / "binding.json").read_text()) != binding:
            raise ValueError("resume protocol mismatch")
    else:
        write_json(study / "binding.json", binding)
    print(f"STUDY {study}", flush=True)
    with worker(study) as (session, controls):
        os.environ["YOLO_CONFIG_DIR"] = str(w / "artifacts/camera_pv_segmentation_runtime")
        os.environ["YOLO_AUTOINSTALL"] = "false"
        import cv2
        import torch

        from ultralytics import YOLO

        torch.set_num_threads(1)
        torch.manual_seed(p["spec"]["seed"])
        model = YOLO(str(w / p["weights"]["path"]), task="segment")
        spec = from_dict(SegmentationSpec, p["spec"])
        rows = []
        for index, frame in enumerate(p["frames"]):
            checkpoint = study / f"frame_{index:03d}"
            if (checkpoint / "complete.json").exists():
                doc, _ = read_document(w, checkpoint, "metrics.json")
                rows.append(doc)
                continue
            if pause_requested(controls, session):
                return study
            # Preserve interrupted directories; new attempt gets its own unique subdirectory.
            if checkpoint.exists():
                raise ValueError("unsealed frame preserved; review before resuming")
            checkpoint.mkdir()
            roi = region(frame["metadata"])
            gt = truth(frame, roi)
            image = cv2.imread(str(w / frame["image"]["path"]))
            if image is None or image.shape[:2] != roi.shape:
                raise ValueError("original image dimensions mismatch")
            h, width = roi.shape
            doc = {"index": index, "camera": frame["camera"], "weather": frame["weather"],
                   "image": frame["image"], "ground_truth_instances": len(gt), "variants": {}}
            for name, tiles in (("full", [(0, 0, width, h)]),
                                ("tiled", tile_boxes(width, h, spec))):
                items, calls = [], []
                for cid, tile in enumerate(tiles):
                    x0, y0, x1, y1 = tile
                    start = perf_counter()
                    found = predict(model, image[y0:y1, x0:x1].copy(), tile,
                                    (width, h), cid, spec)
                    calls.append({"seconds": perf_counter() - start, "tile": tile})
                    items.extend(found)
                raw = save_variant(checkpoint, name, image, items, calls, spec)
                predictions = grouped(items, roi, spec)
                doc["variants"][name] = {"metrics": metrics(gt, predictions, (width, h)),
                                         "raw": raw}
            write_json(checkpoint / "metrics.json", doc)
            finish(checkpoint, tuple(f.name for f in checkpoint.iterdir() if f.is_file()))
            rows.append(doc)
            print(f"{index + 1}/36 {frame['camera']} {frame['weather']} "
                  f"GT={len(gt)} {doc['variants']['tiled']['metrics']['mask']['tp']} matched",
                  flush=True)
        verify(w, p)
        summary = {}
        for variant in ("full", "tiled"):
            groups = defaultdict(list)
            for row in rows:
                m = row["variants"][variant]["metrics"]
                for key in ("all", row["camera"], row["weather"]):
                    groups[key].append(m)
            summary[variant] = {key: aggregate(values) for key, values in groups.items()}
        write_json(study / "report.json", {"protocol": binding, "summary": summary,
                   "frames": rows, "energy_j": None, "energy_estimate_j": None,
                   "provenance": capture_provenance(w, runtime_packages=(*PACKAGES, "pycocotools")),
                   "limits": p["plan"]["scope"]})
        finish(study, ("binding.json", "report.json"))
    print(json.dumps(summary, indent=2), flush=True)
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--study", type=Path)
    a = parser.parse_args()
    w = Path.cwd().resolve()
    print(freeze(w) if a.action == "freeze" else run(w, a.protocol, a.study))


if __name__ == "__main__":
    main()
