"""Sample-mean-preserving RGB565 contrast tables fused into fixed ROI preparation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from applications.camera_pv.esp32_system import expand565
from edge_ai.utils.serialization import validate_types


@dataclass(frozen=True)
class BrightnessContrastSpec:
    low_percentile: int = 5
    high_percentile: int = 95
    target_span: int = 192
    minimum_span: int = 16
    maximum_gain: float = 1.5
    sample_stride: int = 8
    offset_iterations: int = 16
    mean_tolerance: float = 0.5

    def __post_init__(self):
        validate_types(self)
        if not 0 < self.low_percentile < self.high_percentile < 100:
            raise ValueError("ordered interior percentiles required")
        if not 0 < self.minimum_span < self.target_span <= 255:
            raise ValueError("invalid bounded contrast span")
        if not (1 <= self.maximum_gain <= 2 and 1 <= self.sample_stride <= 32):
            raise ValueError("gain/sampling outside bounded scope")
        if not (8 <= self.offset_iterations <= 24 and 0 <= self.mean_tolerance <= 1):
            raise ValueError("offset search/tolerance outside bounded scope")


def channel_tables(gain: float, intercept: float):
    import numpy as np

    tables = []
    for bits in (5, 6, 5):
        raw = np.arange(2**bits, dtype=np.uint16)
        levels = (raw << (8 - bits)) | (raw >> (2 * bits - 8))
        adjusted = np.clip(np.floor(levels * gain + intercept + 0.5), 0, 255).astype(np.uint16)
        codes = adjusted >> (8 - bits)
        tables.append(((codes << (8 - bits)) | (codes >> (2 * bits - 8))).astype(np.uint8))
    return tuple(tables)


def mapped_rgb(packed, tables):
    import numpy as np

    return np.stack(
        (tables[0][packed >> 11], tables[1][(packed >> 5) & 63], tables[2][packed & 31]), -1
    )


def luminance(rgb):
    import numpy as np

    v = rgb.astype(np.int32)
    return (77 * v[..., 0] + 150 * v[..., 1] + 29 * v[..., 2] + 128) >> 8


def build_tables(packed, valid, box: list[int], spec: BrightnessContrastSpec):
    import numpy as np

    if packed.ndim != 2 or packed.dtype != np.dtype("<u2"):
        raise ValueError("packed little-endian RGB565 frame required")
    if valid.dtype != np.bool_ or valid.shape != packed.shape:
        raise ValueError("boolean real-source support required")
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= packed.shape[1] or not 0 <= y0 < y1 <= packed.shape[0]:
        raise ValueError("parking envelope outside frame")
    area = packed[y0 : y1 : spec.sample_stride, x0 : x1 : spec.sample_stride]
    keep = valid[y0 : y1 : spec.sample_stride, x0 : x1 : spec.sample_stride]
    sample = area[keep]
    before_rgb = expand565(sample)
    y = luminance(before_rgb)
    hist = np.bincount(y, minlength=256).astype("<u4")
    count = len(sample)
    mean = float(y.mean()) if count else None
    low, high, gain, intercept, reason = None, None, 1.0, 0.0, "no_valid_samples"
    tables = channel_tables(1.0, 0.0)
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
            # Search only an image-derived intercept. No labels/model outputs are consulted.
            left, right = -gain * 255 - 1, 256.0
            for _ in range(spec.offset_iterations):
                middle = (left + right) / 2
                test = channel_tables(gain, middle)
                if float(luminance(mapped_rgb(sample, test)).mean()) < mean:
                    left = middle
                else:
                    right = middle
            options = []
            for b in (left, right, (1 - gain) * mean):
                trial = channel_tables(gain, b)
                error = abs(float(luminance(mapped_rgb(sample, trial)).mean()) - mean)
                options.append((error, abs(b - (1 - gain) * mean), b, trial))
            error, _, intercept, tables = min(options, key=lambda x: x[:2])
            if error > spec.mean_tolerance:
                gain, intercept, tables = 1.0, 0.0, channel_tables(1.0, 0.0)
                reason = "brightness_tolerance_identity"
            else:
                reason = "sample_mean_preserving_stretch"
    after_rgb = mapped_rgb(sample, tables)
    after = float(luminance(after_rgb).mean()) if count else None
    return tables, {
        "gain": gain,
        "intercept": intercept,
        "pivot": mean,
        "reason": reason,
        "low": low,
        "high": high,
        "span": None if low is None else high - low,
        "sample_count": count,
        "sample_mean_before": mean,
        "sample_mean_after": after,
        "sample_mean_error": None if mean is None else abs(after - mean),
        "sample_endpoint_fraction_before": float(((before_rgb == 0) | (before_rgb == 255)).mean())
        if count
        else None,
        "sample_endpoint_fraction_after": float(((after_rgb == 0) | (after_rgb == 255)).mean())
        if count
        else None,
        "histogram_sha256": hashlib.sha256(hist.tobytes()).hexdigest(),
        "lut_sha256": hashlib.sha256(b"".join(t.tobytes() for t in tables)).hexdigest(),
        "lookup_payload_bytes": sum(t.nbytes for t in tables),
        "histogram_payload_bytes": hist.nbytes,
        "box": box,
    }


def corrected_packed(packed, tables):
    """Straightforward mathematical reference; not used by fused ROI inference."""
    from applications.camera_pv.esp32_system import rgb565

    return rgb565(mapped_rgb(packed, tables))


def corrected_hash(packed, tables):
    """Hash the corrected RGB565 stream with bounded32-row provenance scratch."""
    digest = hashlib.sha256()
    for y in range(0, packed.shape[0], 32):
        digest.update(corrected_packed(packed[y : y + 32], tables).tobytes())
    return digest.hexdigest()


def fused_bilinear(packed, calibrated, lut, tables):
    import numpy as np
    from PIL import Image

    box = calibrated["box"]
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= packed.shape[1] or not 0 <= y0 < y1 <= packed.shape[0]:
        raise ValueError("ROI outside frame")
    pixels = mapped_rgb(packed[y0:y1, x0:x1], tables)
    pixels[np.asarray(calibrated["mask"].crop(box)) == 0] = 0
    pixels = np.asarray(Image.fromarray(pixels).resize((96, 96), Image.Resampling.BILINEAR))
    return np.stack([lut[c, pixels[..., c]] for c in range(3)], -1).astype("<i2")
