"""Image-space occupancy proxy for annotated slots, not metric unmarked-gap fit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SlotDecision:
    slot_id: int
    prediction: Literal["free", "occupied", "unknown"]
    occupied_fraction: float | None
    reason: str


def decide(slot_id, polygon, vehicle_mask, known, unknown, threshold):
    import numpy as np
    from PIL import Image, ImageDraw

    if not 0 < threshold <= 1:
        raise ValueError("slot overlap threshold must be in (0,1]")
    if vehicle_mask.dtype != np.bool_ or known.dtype != np.bool_ or unknown.dtype != np.bool_:
        raise ValueError("boolean image masks required")
    if vehicle_mask.ndim != 2 or known.shape != vehicle_mask.shape or unknown.shape != known.shape:
        raise ValueError("matching image-plane masks required")
    h, w = vehicle_mask.shape
    if len(polygon) < 3 or not all(len(p) == 2 and np.isfinite(p).all() for p in polygon):
        return SlotDecision(slot_id, "unknown", None, "invalid_polygon")
    if any(x < 0 or y < 0 or x >= w or y >= h for x, y in polygon):
        return SlotDecision(slot_id, "unknown", None, "outside_frame")
    canvas = Image.new("1", (w, h))
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in polygon], fill=1)
    target = np.asarray(canvas, dtype=bool)
    area = int(target.sum())
    if not area:
        return SlotDecision(slot_id, "unknown", None, "empty_polygon")
    if (target & unknown).any():
        return SlotDecision(slot_id, "unknown", None, "unknown_region")
    if (target & ~known).any():
        return SlotDecision(slot_id, "unknown", None, "outside_monitored")
    fraction = float((target & vehicle_mask).sum()) / area
    return SlotDecision(
        slot_id, "occupied" if fraction >= threshold else "free", fraction, "image_space_proxy_only"
    )


def summarize(rows):
    labeled = [r for r in rows if r["truth"] in (0, 1)]
    unknown = sum(r["prediction"] == "unknown" for r in labeled)
    predicted_free = [r for r in labeled if r["prediction"] == "free"]
    false_free = sum(r["truth"] == 1 for r in predicted_free)
    true_free = sum(r["truth"] == 0 for r in predicted_free)
    free_total = sum(r["truth"] == 0 for r in labeled)
    return {
        "labeled": len(labeled),
        "unlabeled": len(rows) - len(labeled),
        "unknown": unknown,
        "coverage": (len(labeled) - unknown) / len(labeled) if labeled else None,
        "predicted_free": len(predicted_free),
        "false_free": false_free,
        "false_occupied": sum(r["truth"] == 0 and r["prediction"] == "occupied" for r in labeled),
        "error_among_predicted_free": false_free / len(predicted_free) if predicted_free else None,
        "true_free_found": true_free,
        "true_free_total": free_total,
        "free_recall_full_population": true_free / free_total if free_total else None,
    }


def choose_threshold(evaluations):
    """One baseline-VAL-only operating point; infeasibility remains explicit."""
    feasible = []
    for threshold, metrics in evaluations:
        if (
            metrics["predicted_free"] >= 10
            and metrics["error_among_predicted_free"] is not None
            and metrics["error_among_predicted_free"] <= 0.01
        ):
            feasible.append((threshold, metrics))
    if feasible:
        threshold, metrics = max(
            feasible, key=lambda r: (r[1]["free_recall_full_population"], -r[0])
        )
        return {"threshold": threshold, "calibration_passed": True, "metrics": metrics}
    supported = [r for r in evaluations if r[1]["predicted_free"] > 0]
    if not supported:
        return {
            "threshold": evaluations[0][0],
            "calibration_passed": False,
            "metrics": evaluations[0][1],
        }
    threshold, metrics = min(supported, key=lambda r: (r[1]["error_among_predicted_free"], r[0]))
    return {"threshold": threshold, "calibration_passed": False, "metrics": metrics}
