"""Float RGB transforms; importing metadata/core never imports NumPy."""

import hashlib
import json
from math import ceil

from edge_ai.conditions.observations import InputStats


def apply_conditions(pixels, conditions):
    import numpy as np

    if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.float32 or pixels.ndim != 3
            or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1
            or not np.isfinite(pixels).all() or np.any(pixels < 0) or np.any(pixels > 1)):
        raise ValueError("transforms require finite float32 HWC RGB pixels in [0, 1]")
    array = pixels.copy()
    for condition in conditions:
        condition.__post_init__()
        value = condition.value
        if condition.kind == "brightness":
            if value != 1:
                array = np.clip(array.astype(np.float64) * value, 0, 1).astype(np.float32)
        elif condition.kind == "gaussian_blur":
            if value:
                radius = ceil(3 * value)
                offsets = np.arange(-radius, radius + 1, dtype=np.float64)
                kernel = np.exp(-0.5 * (offsets / value) ** 2)
                kernel /= kernel.sum()
                for axis in (0, 1):
                    padding = [(0, 0)] * 3
                    padding[axis] = (radius, radius)
                    padded = np.pad(array, padding, mode="reflect")
                    windows = np.lib.stride_tricks.sliding_window_view(
                        padded, len(kernel), axis=axis,
                    )
                    array = np.sum(windows * kernel, axis=-1).astype(np.float32)
                array = np.clip(array, 0, 1)
        elif condition.kind == "gaussian_noise":
            if value:
                rng = np.random.Generator(np.random.PCG64(condition.seed))
                noise = rng.normal(0, value, array.shape)
                array = np.clip(array.astype(np.float64) + noise, 0, 1).astype(np.float32)
    return np.ascontiguousarray(array, dtype=np.float32)


def pixel_statistics(pixels) -> InputStats:
    import numpy as np

    return InputStats(float(np.mean(pixels, dtype=np.float64)),
                      float(np.std(pixels, dtype=np.float64)))


def tensor_digest(batch) -> str:
    import numpy as np

    if not isinstance(batch, np.ndarray) or batch.dtype != np.float32 or batch.ndim != 4:
        raise ValueError("input fingerprint requires a float32 NCHW array")
    header = json.dumps(["NCHW-f32le-v1", list(batch.shape)], separators=(",", ":")).encode()
    return hashlib.sha256(header + b"\x00" + np.asarray(batch, dtype="<f4").tobytes()).hexdigest()
