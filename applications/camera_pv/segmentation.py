"""Sequential image tiles and visible vehicle masks; no ground-space decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from edge_ai.utils.serialization import validate_types

VEHICLES = {2: "car", 5: "bus", 7: "truck"}  # COCO contiguous zero-based IDs


@dataclass(frozen=True)
class SegmentationSpec:
    tile_size: int = 320
    overlap: int = 160
    confidence: float = 0.35
    nms_iou: float = 0.55
    duplicate_mask_fraction: float = 0.65
    threads: int = 1
    seed: int = 7

    def __post_init__(self):
        validate_types(self)
        if self.tile_size != 320 or not 0 < self.overlap < self.tile_size:
            raise ValueError("pilot requires 320-pixel tiles with positive overlap")
        if self.threads != 1 or self.seed < 0:
            raise ValueError("pilot requires one CPU thread and nonnegative seed")
        for key in ("confidence", "nms_iou", "duplicate_mask_fraction"):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError("finite fractions in (0,1] required")


def axis_origins(length: int, size: int, overlap: int) -> list[int]:
    if any(type(v) is not int for v in (length, size, overlap)):
        raise ValueError("tile dimensions must be integers")
    if length <= 0 or size <= 0 or not 0 <= overlap < size:
        raise ValueError("positive dimensions and overlap below tile size required")
    if length <= size:
        return [0]
    result = list(range(0, length - size + 1, size - overlap))
    if result[-1] != length - size:
        result.append(length - size)
    return result


def tile_boxes(width: int, height: int, spec: SegmentationSpec) -> list[tuple[int, ...]]:
    return [
        (x, y, min(x + spec.tile_size, width), min(y + spec.tile_size, height))
        for y in axis_origins(height, spec.tile_size, spec.overlap)
        for x in axis_origins(width, spec.tile_size, spec.overlap)
    ]


@dataclass(frozen=True)
class VehicleMask:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # tight half-open mask box in full-frame coordinates
    mask: Any  # cropped bool ndarray, imported/validated only when used
    call_id: int
    touches_internal_tile_edge: bool

    def __post_init__(self):
        import numpy as np

        if self.label not in VEHICLES.values() or not math.isfinite(self.confidence):
            raise ValueError("finite known vehicle mask required")
        x0, y0, x1, y1 = self.box
        if (
            not 0 <= self.confidence <= 1
            or any(type(v) is not int for v in self.box)
            or not (0 <= x0 < x1 and 0 <= y0 < y1)
            or not isinstance(self.mask, np.ndarray)
            or self.mask.dtype != np.bool_
            or self.mask.shape != (y1 - y0, x1 - x0)
            or not self.mask.any()
        ):
            raise ValueError("positive tight box and nonempty matching bool mask required")


def reproject_mask(mask, label, confidence, tile, frame_size, call_id) -> VehicleMask | None:
    """Keep exact binary pixels, including disconnected components, at original scale."""
    import numpy as np

    left, top, right, bottom = tile
    width, height = frame_size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("tile outside original frame")
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != (bottom - top, right - left):
        raise ValueError("native-resolution boolean tile mask required")
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    edge = (
        (left > 0 and x0 <= 1) or (top > 0 and y0 <= 1)
        or (right < width and x1 >= right - left - 1)
        or (bottom < height and y1 >= bottom - top - 1)
    )
    return VehicleMask(
        label, float(confidence), (left + x0, top + y0, left + x1, top + y1),
        mask[y0:y1, x0:x1].copy(), call_id, bool(edge),
    )


def mask_intersection(a: VehicleMask, b: VehicleMask) -> int:
    import numpy as np

    x0, y0 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
    x1, y1 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
    if x0 >= x1 or y0 >= y1:
        return 0
    return int(np.count_nonzero(
        a.mask[y0 - a.box[1]:y1 - a.box[1], x0 - a.box[0]:x1 - a.box[0]]
        & b.mask[y0 - b.box[1]:y1 - b.box[1], x0 - b.box[0]:x1 - b.box[0]]
    ))


def duplicate_groups(instances: list[VehicleMask], threshold: float) -> list[list[int]]:
    """Greedy cross-tile mask containment heuristic; not certified vehicle identities.

    Prefer complete silhouettes. Never collapse two objects from the same call;
    compare a candidate to every group member to preserve this constraint.
    """
    if not 0 < threshold <= 1:
        raise ValueError("duplicate threshold must be in (0,1]")
    order = sorted(range(len(instances)), key=lambda i: (
        instances[i].touches_internal_tile_edge, -instances[i].confidence, i,
    ))
    groups: list[list[int]] = []
    areas = [int(item.mask.sum()) for item in instances]
    for index in order:
        item = instances[index]
        for group in groups:
            if any(instances[j].call_id == item.call_id for j in group):
                continue
            representative = group[0]
            fraction = mask_intersection(item, instances[representative]) / min(
                areas[index], areas[representative],
            )
            if fraction >= threshold:
                group.append(index)
                break
        else:
            groups.append([index])
    return groups


def visible_union(instances: list[VehicleMask], size: tuple[int, int]):
    """Union ALL raw masks; grouping must never discard part of a silhouette.

    False means 'no predicted vehicle pixel', never 'usable parking ground'.
    """
    import numpy as np

    width, height = size
    union = np.zeros((height, width), dtype=np.bool_)
    for item in instances:
        x0, y0, x1, y1 = item.box
        if x1 > width or y1 > height:
            raise ValueError("mask outside requested frame")
        union[y0:y1, x0:x1] |= item.mask
    return union
