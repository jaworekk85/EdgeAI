"""One bounded shared RGB stretch from valid acquired parking-region pixels."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from edge_ai.utils.serialization import validate_types


@dataclass(frozen=True)
class ContrastSpec:
    low_percentile: int = 5
    high_percentile: int = 95
    target_span: int = 192
    minimum_span: int = 16
    maximum_gain: float = 1.5
    sample_stride: int = 8
    pivot: float = 127.5

    def __post_init__(self):
        validate_types(self)
        if not (0 < self.low_percentile < self.high_percentile < 100):
            raise ValueError("ordered interior percentiles required")
        if not (0 < self.minimum_span < self.target_span <= 255):
            raise ValueError("invalid bounded contrast span")
        if not (1 <= self.maximum_gain <= 2 and 1 <= self.sample_stride <= 32):
            raise ValueError("contrast gain/sampling outside bounded scope")
        if self.pivot != 127.5:
            raise ValueError("uint8 midpoint pivot required")


def parking_envelope(geometries: dict) -> list[int]:
    boxes = [g["box"] for g in geometries.values()]
    if not boxes:
        raise ValueError("fixed VAL geometry required")
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def normalize_contrast(pixels, valid, box: list[int], spec: ContrastSpec):
    """Never include polygon-mask black fill or invalid acquisition borders in statistics."""
    import numpy as np

    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("RGB888 uint8 acquired image required")
    h, w = pixels.shape[:2]
    if valid.dtype != np.bool_ or valid.shape != (h, w):
        raise ValueError("real-source boolean support required")
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError("parking envelope outside acquired frame")
    rgb = pixels[y0 : y1 : spec.sample_stride, x0 : x1 : spec.sample_stride].astype(np.int32)
    keep = valid[y0 : y1 : spec.sample_stride, x0 : x1 : spec.sample_stride]
    y = ((77 * rgb[..., 0] + 150 * rgb[..., 1] + 29 * rgb[..., 2] + 128) >> 8)[keep]
    hist = np.bincount(y, minlength=256).astype("<u4")
    count = int(hist.sum())
    low, high, gain, reason = None, None, 1.0, "no_valid_samples"
    if count:
        cumulative = np.cumsum(hist, dtype=np.int64)
        low = int(np.searchsorted(cumulative, (spec.low_percentile * count + 99) // 100))
        high = int(np.searchsorted(cumulative, (spec.high_percentile * count + 99) // 100))
        span = high - low
        if span < spec.minimum_span:
            reason = "flat_or_near_flat_identity"
        elif span >= spec.target_span:
            reason = "already_wide_identity"
        else:
            gain = min(spec.maximum_gain, spec.target_span / span)
            reason = "bounded_stretch"
    lut = np.clip(np.floor((np.arange(256) - spec.pivot) * gain + spec.pivot + 0.5), 0, 255).astype(
        np.uint8
    )
    result = lut[pixels]
    return result, {
        "gain": gain,
        "reason": reason,
        "low": low,
        "high": high,
        "span": None if low is None else high - low,
        "sample_count": count,
        "histogram_sha256": hashlib.sha256(hist.tobytes()).hexdigest(),
        "lut_sha256": hashlib.sha256(lut.tobytes()).hexdigest(),
        "box": box,
    }
