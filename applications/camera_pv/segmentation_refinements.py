"""Validation-selected mask postprocessing and explicit image-plane unknown regions."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.segmentation import (
    SegmentationSpec,
    VehicleMask,
    duplicate_groups,
    mask_intersection,
)
from applications.camera_pv.segmentation_quality import (
    CODE,
    aggregate,
    grouped,
    metrics,
    region,
    run,
    truth,
)
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict

PLAN = Path("applications/camera_pv/segmentation_refinement_plan.json")
POLICIES = ("legacy", "representative", "whole_mask_nms")


def refine(items, roi, spec, policy):
    if policy == "legacy":
        return grouped(items, roi, spec)
    if policy == "representative":
        selected = [group[0] for group in duplicate_groups(items, spec.duplicate_mask_fraction)]
    elif policy == "whole_mask_nms":
        selected = []
        for i in sorted(
            range(len(items)),
            key=lambda i: (
                items[i].touches_internal_tile_edge,
                -items[i].confidence,
                i,
            ),
        ):
            a = items[i]
            duplicate = False
            for j in selected:
                b = items[j]
                if a.call_id == b.call_id:
                    continue
                inter = mask_intersection(a, b)
                aa, ba = int(a.mask.sum()), int(b.mask.sum())
                if inter / (aa + ba - inter) >= 0.5 or inter / min(aa, ba) >= 0.65:
                    duplicate = True
                    break
            if not duplicate:
                selected.append(i)
    else:
        raise ValueError("unknown postprocessing policy")
    output = []
    for i in selected:
        item = items[i]
        x, y, right, bottom = item.box
        local = item.mask & roi[y:bottom, x:right]
        if local.any():
            output.append(
                VehicleMask(
                    item.label,
                    item.confidence,
                    item.box,
                    local,
                    item.call_id,
                    item.touches_internal_tile_edge,
                )
            )
    return output


def monitoring_masks(meta, calibration):
    import cv2
    import numpy as np

    complete = region(meta)
    parking = np.zeros(complete.shape, dtype="uint8")
    unknown = np.zeros_like(parking)
    for polygon in [calibration["parking"], *calibration["unknown"]]:
        points = np.asarray(polygon)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError("calibrated polygon required")
        if (
            (points < 0).any()
            or (points[:, 0] > meta["width"]).any()
            or (points[:, 1] > meta["height"]).any()
        ):
            raise ValueError("calibration outside image")
    cv2.fillPoly(parking, [np.asarray(calibration["parking"], dtype="int32")], 1)
    for polygon in calibration["unknown"]:
        cv2.fillPoly(unknown, [np.asarray(polygon, dtype="int32")], 1)
    parking = parking.astype(bool) & complete
    unknown = unknown.astype(bool) & parking
    return parking & ~unknown, unknown, complete & ~parking


def read_raw(w, study, i):
    import hashlib

    import numpy as np

    checkpoint = study / f"frame_{i:03d}"
    row, _ = read_document(w, checkpoint, "metrics.json")
    raw = row["variants"]["tiled"]["raw"]
    items = []
    with np.load(w / checkpoint / "tiled_masks.npz", allow_pickle=False) as arrays:
        for r in raw["raw_instances"]:
            mask = arrays[r["mask_array"]]
            if hashlib.sha256(mask.tobytes()).hexdigest() != r["mask_sha256"]:
                raise ValueError("raw mask fingerprint mismatch")
            items.append(
                VehicleMask(
                    r["label"],
                    r["confidence"],
                    tuple(r["box"]),
                    mask,
                    r["call_id"],
                    r["touches_internal_tile_edge"],
                )
            )
    return items


def evaluate_saved(w, study, policy, maps=None):
    report, _ = read_document(w, study, "report.json")
    p, _ = read_document(w, Path(report["protocol"]["path"]).parent, "protocol.json")
    spec = from_dict(SegmentationSpec, p["spec"])
    rows = []
    for i, frame in enumerate(p["frames"]):
        roi = region(frame["metadata"])
        gt = truth(frame, roi)
        items = read_raw(w, study, i)
        start = perf_counter()
        pred = refine(items, roi, spec, policy)
        elapsed = perf_counter() - start
        row = {
            "camera": frame["camera"],
            "image": frame["image"],
            "all": metrics(gt, pred, (roi.shape[1], roi.shape[0])),
            "postprocess_seconds_host": elapsed,
        }
        if maps:
            known, unknown, outside = monitoring_masks(frame["metadata"], maps[frame["camera"]])
            gt_known, pred_known = [], []
            unknown_count = outside_count = 0
            for item in gt:
                x, y, right, bottom = item.box
                if (item.mask & unknown[y:bottom, x:right]).any():
                    unknown_count += 1
                    continue
                if not (item.mask & known[y:bottom, x:right]).any():
                    outside_count += 1
                    continue
                gt_known.append(item)
            for item in pred:
                x, y, right, bottom = item.box
                if (item.mask & unknown[y:bottom, x:right]).any():
                    continue
                if (item.mask & known[y:bottom, x:right]).any():
                    pred_known.append(item)
            row["known_only"] = metrics(gt_known, pred_known, (roi.shape[1], roi.shape[0]))
            row.update(
                unknown_truth=unknown_count,
                outside_truth=outside_count,
                original_truth=len(gt),
                known_truth=len(gt_known),
                unknown_pixels=int(unknown.sum()),
                outside_pixels=int(outside.sum()),
            )
        rows.append(row)
    summary = {"all": aggregate([r["all"] for r in rows])}
    if maps:
        summary.update(
            known_only=aggregate([r["known_only"] for r in rows]),
            counts={
                k: sum(r[k] for r in rows)
                for k in ("original_truth", "known_truth", "unknown_truth", "outside_truth")
            },
        )
    return {"summary": summary, "rows": rows}


def validation(w):
    plan = json.loads((w / PLAN).read_text())
    training, _ = read_document(w, Path(plan["training_protocol"]), "protocol.json")
    old, _ = read_document(w, Path(training["plan"]["source_quality"]), "protocol.json")
    frames = [f for f in training["frames"] if f["role"] == "val"]
    protocol = reserve(w, "camera_pv_segmentation_refinement_val_protocol", False)
    write_json(
        protocol / "protocol.json",
        {
            "plan": old["plan"],
            "spec": old["spec"],
            "frames": frames,
            "weights": reference(w, Path(plan["weights"])),
            "inputs": [
                reference(w, PLAN),
                reference(w, Path(plan["training_protocol"]) / "protocol.json"),
                reference(w, Path(plan["weights"])),
            ],
            "code": [
                reference(w, Path(p))
                for p in (*CODE, "applications/camera_pv/segmentation_refinements.py")
            ],
            "provenance": capture_provenance(w),
        },
    )
    finish(protocol, ("protocol.json",))
    study = run(w, protocol)
    results = {policy: evaluate_saved(w, study, policy) for policy in POLICIES}
    baseline = results["legacy"]["summary"]["all"]["mask"]
    eligible = [
        policy
        for policy in POLICIES
        if results[policy]["summary"]["all"]["mask"]["recall"] >= baseline["recall"] - 0.01
    ]

    def f1(policy):
        m = results[policy]["summary"]["all"]["mask"]
        return 2 * m["tp"] / (2 * m["tp"] + m["fp"] + m["fn"])

    selected = max(eligible, key=f1)
    output = reserve(w, "camera_pv_segmentation_refinement_selection", False)
    write_json(
        output / "selection.json",
        {
            "selected": selected,
            "results": results,
            "val_raw": reference(w, study / "report.json"),
            "plan": reference(w, PLAN),
            "maps": plan["maps"],
            "provenance": capture_provenance(w),
        },
    )
    finish(output, ("selection.json",))
    print("SELECTION", output, selected, flush=True)
    return output


if __name__ == "__main__":
    validation(Path.cwd().resolve())
