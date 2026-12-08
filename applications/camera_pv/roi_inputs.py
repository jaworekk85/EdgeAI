"""Original or expanded ground-polygon crops, coverage and explicit exclusions."""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from applications.camera_pv.pklot import FileIdentity, crop_slot, parse_annotation
from edge_ai.datasets.classification import ImageTransform


def crop_with_coverage(image, polygon, box, margin: float):
    from PIL import Image, ImageDraw

    if not math.isfinite(margin) or not 0 <= margin <= 0.5:
        raise ValueError("context margin must be finite and bounded")
    if margin:
        cx, cy = (box[0] + box[2] - 1) / 2, (box[1] + box[3] - 1) / 2
        expanded = tuple(
            (round(cx + (x - cx) * (1 + 2 * margin)), round(cy + (y - cy) * (1 + 2 * margin)))
            for x, y in polygon
        )
        xs, ys = zip(*expanded)
        box = (
            max(0, min(xs)),
            max(0, min(ys)),
            min(image.width, max(xs) + 1),
            min(image.height, max(ys) + 1),
        )
        polygon = expanded
    crop = crop_slot(image, box, polygon, "polygon_mask")
    mask = Image.new("RGB", crop.size, "black")
    ImageDraw.Draw(mask).polygon([(x - box[0], y - box[1]) for x, y in polygon], fill="white")
    return crop, mask, box, polygon


def read_slots(xml: Path, camera: str):
    try:
        return parse_annotation(xml, camera, None, allow_unlabeled=True), []
    except ValueError as exc:
        if not str(exc).startswith("contour "):
            raise
    # The strict reader already validated byte limits, entities, camera and IDs.
    # Quarantine only malformed contour geometry, never camera/label/XML errors.
    root = ET.fromstring(xml.read_text(encoding="utf-8-sig"))
    slots, excluded = {}, []
    for space in root.findall("space"):
        slot = int(space.attrib["id"])
        try:
            slots.update(parse_annotation(xml, camera, (slot,), allow_unlabeled=True))
        except ValueError as exc:
            if not str(exc).startswith("contour "):
                raise
            label = space.get("occupied")
            if label not in (None, "0", "1"):
                raise ValueError("invalid occupancy cannot be silently excluded") from exc
            excluded.append(
                {
                    "slot_id": slot,
                    "label": None if label is None else int(label),
                    "reason": str(exc),
                }
            )
    return slots, excluded


def cache(workspace: Path, data: dict, role: str, margin: float, *, private: bool):
    import numpy as np
    import torch
    from PIL import Image

    if role not in {"train", "validation", "calibration", "test"}:
        raise ValueError("unknown role")
    images, labels, cameras, samples, masks, excluded = [], [], [], [], [], []
    frames = [f for f in data["frames"] if f["role"] == role]
    for index, frame in enumerate(frames):
        path = FileIdentity(**frame["image"]).verify(workspace, private=private)
        xml = FileIdentity(**frame["annotation"]).verify(workspace, private=private)
        spaces, invalid = read_slots(xml, frame["camera"])
        excluded.extend(
            {"camera": frame["camera"], "timestamp": frame["timestamp"], **r} for r in invalid
        )
        with Image.open(path) as raw:
            image = raw.convert("RGB")
        for slot, (label, polygon, box) in sorted(spaces.items()):
            reason = None
            if label is None:
                reason = "unlabeled"
            elif not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
                reason = "original target not fully inside source image"
            if reason:
                excluded.append(
                    {
                        "camera": frame["camera"],
                        "timestamp": frame["timestamp"],
                        "slot_id": slot,
                        "label": label,
                        "reason": reason,
                    }
                )
                continue
            crop, mask, used_box, used_polygon = crop_with_coverage(image, polygon, box, margin)
            tensor = ImageTransform().apply_image(crop)[0]
            coverage = (ImageTransform().apply_image(mask)[0][:1] + 1) / 2
            images.append(tensor)
            masks.append(coverage)
            labels.append(label)
            cameras.append(frame["camera"])
            samples.append(
                {
                    "camera": frame["camera"],
                    "timestamp": frame["timestamp"],
                    "slot_id": slot,
                    "label": label,
                    "box": used_box,
                    "polygon": used_polygon,
                    "input_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
                }
            )
        if (index + 1) % 50 == 0:
            print(f"ROI cache {role} margin={margin}: {index + 1}/{len(frames)}", flush=True)
    if not images or set(labels) != {0, 1}:
        raise ValueError("cache requires both labeled classes")
    return (
        torch.from_numpy(np.stack(images)),
        torch.tensor(labels, dtype=torch.long),
        cameras,
        samples,
        torch.from_numpy(np.stack(masks)),
        excluded,
    )


def require_same_targets(
    left: list[dict], right: list[dict], *, exact_inputs: bool = False
) -> None:
    fields = ("camera", "timestamp", "slot_id", "label")
    if exact_inputs:
        fields += ("input_sha256",)

    def identities(rows):
        return sorted(tuple(r[k] for k in fields) for r in rows)

    if len(left) != len(right) or identities(left) != identities(right):
        raise ValueError("comparisons require matching source targets/labels and declared inputs")
