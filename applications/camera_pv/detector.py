"""One optional pretrained vehicle detector and image-space overlap diagnostics."""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from applications.camera_pv.improvement import finish, reference, reserve
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import positive, validate_types

WEIGHTS_URL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
WEIGHTS_PREFIX = "a79551df"
MAX_WEIGHT_BYTES = 20 * 1024**2
VEHICLES = {3: "car", 6: "bus", 8: "truck"}


@dataclass(frozen=True)
class DetectorSpec:
    seed: int = 7
    score_threshold: float = 0.35
    nms_threshold: float = 0.55
    slot_overlap_threshold: float = 0.05
    threads: int = 1
    warmup: int = 2
    repetitions: int = 5
    rss_interval_s: float = 0.01

    def __post_init__(self):
        validate_types(self)
        positive(self.seed, "seed", zero=True)
        for key in ("score_threshold", "nms_threshold", "slot_overlap_threshold"):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError(f"{key} requires finite fraction in (0,1]")
        if (
            self.threads != 1
            or not 1 <= self.warmup <= 10
            or not 1 <= self.repetitions <= 20
            or not 0.001 <= self.rss_interval_s <= 0.1
        ):
            raise ValueError("detector pilot exceeds bounded CPU protocol")


@dataclass(frozen=True)
class VehicleBox:
    label: Literal["car", "bus", "truck"]
    score: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self):
        validate_types(self)
        if not 0 <= self.score <= 1 or not (
            self.xyxy[0] < self.xyxy[2] and self.xyxy[1] < self.xyxy[3]
        ):
            raise ValueError("vehicle box requires score and positive finite extent")


def fetch_weights(workspace: Path, *, opener=urllib.request.urlopen) -> Path:
    """Explicit acquisition only; inference never downloads or overwrites weights."""
    workspace = workspace.resolve(strict=True)
    output = reserve(workspace, "camera_pv_detector_weights", False)
    path = output / "weights.pth"
    with opener(WEIGHTS_URL, timeout=30) as response:
        if not response.geturl().startswith("https://download.pytorch.org/"):
            raise ValueError("unexpected model download origin")
        with path.open("xb") as stream:
            count = 0
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > MAX_WEIGHT_BYTES:
                    raise ValueError("weight download exceeds bounded size")
                stream.write(chunk)
    digest = sha256_file(path)
    if not digest.startswith(WEIGHTS_PREFIX):
        raise ValueError("publisher weight SHA-256 prefix mismatch")
    write_json(
        output / "source.json",
        {
            "url": WEIGHTS_URL,
            "publisher_sha256_prefix": WEIGHTS_PREFIX,
            "weights": reference(workspace, path),
            "bytes": count,
            "architecture": "ssdlite320_mobilenet_v3_large",
            "weights_enum": "COCO_V1",
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("source.json", "weights.pth"))
    return output


def polygon_area(points) -> float:
    if len(points) < 3:
        return 0.0
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, [*points[1:], points[0]]))) / 2


def intersection_area(polygon, box) -> float:
    """Clip a simple (possibly concave) contour by an axis-aligned rectangle."""
    points = [tuple(float(v) for v in point) for point in polygon]
    if (
        len(points) < 3
        or any(len(p) != 2 for p in points)
        or not all(math.isfinite(v) for p in points for v in p)
        or len(box) != 4
        or not all(math.isfinite(v) for v in box)
        or not (box[0] < box[2] and box[1] < box[3])
    ):
        raise ValueError("finite contour and positive box required")
    for axis, bound, sign in ((0, box[0], 1), (0, box[2], -1), (1, box[1], 1), (1, box[3], -1)):
        clipped = []
        if not points:
            return 0.0
        previous = points[-1]
        for current in points:
            inside = sign * (current[axis] - bound) >= 0
            was_inside = sign * (previous[axis] - bound) >= 0
            if inside != was_inside:
                t = (bound - previous[axis]) / (current[axis] - previous[axis])
                clipped.append(tuple(previous[i] + t * (current[i] - previous[i]) for i in (0, 1)))
            if inside:
                clipped.append(current)
            previous = current
        points = clipped
    return polygon_area(points)


def overlaps(polygon, detections: list[VehicleBox], threshold: float) -> dict:
    if not 0 < threshold <= 1:
        raise ValueError("overlap threshold must be in (0,1]")
    if len(polygon) < 3 or any(
        len(p) != 2 or not all(math.isfinite(v) for v in p) for p in polygon
    ):
        raise ValueError("finite target polygon required")
    area = polygon_area(polygon)
    if area <= 0:
        raise ValueError("target polygon requires positive area")
    values = []
    for index, detection in enumerate(detections):
        intersection = intersection_area(polygon, detection.xyxy)
        if intersection > 0:
            values.append(
                {
                    "box_id": index,
                    "intersection_pixels_squared": intersection,
                    "slot_area_fraction": min(1.0, intersection / area),
                    "signal": intersection / area >= threshold,
                }
            )
    return {
        "slot_area_pixels_squared": area,
        "intersections": values,
        "max_single_box_fraction": max((v["slot_area_fraction"] for v in values), default=0.0),
        "overlap_signal": any(v["signal"] for v in values),
        "meaning": "image-space heuristic only; not physical blockage or free area",
    }


def decode_boxes(boxes, labels, scores, size, spec: DetectorSpec) -> list[VehicleBox]:
    if len(boxes) != len(labels) or len(boxes) != len(scores):
        raise ValueError("detector output arrays differ")
    result = []
    width, height = size
    for box, label, score in zip(boxes, labels, scores):
        if label not in VEHICLES or score < spec.score_threshold:
            continue
        detection = VehicleBox(VEHICLES[label], float(score), tuple(float(v) for v in box))
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError("detector output outside original image coordinates")
        result.append(detection)
    return result


def load_detector(weights: Path, spec: DetectorSpec):
    import torch
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    torch.manual_seed(spec.seed)
    torch.set_num_threads(spec.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=91,
        score_thresh=spec.score_threshold,
        nms_thresh=spec.nms_threshold,
    ).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model, SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()
