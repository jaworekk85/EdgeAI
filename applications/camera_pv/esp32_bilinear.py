"""Precompute Pillow11.3-compatible bilinear weights for the application MCU probe.

Numerical contract: Pillow11.3.0 src/libImaging/Resample.c (22-bit separable
coefficients, rounded8-bit intermediate). The MCU code is application-local.
https://github.com/python-pillow/Pillow/blob/11.3.0/src/libImaging/Resample.c
"""

from __future__ import annotations

import math


def coefficients(length: int) -> list[tuple[int, list[int]]]:
    if type(length) is not int or not 1 <= length <= 1280:
        raise ValueError("unsupported crop length")
    scale = length / 96
    support = max(1.0, scale)
    result = []
    for i in range(96):
        center = (i + 0.5) * scale
        start = max(0, int(center - support + 0.5))
        end = min(length, int(center + support + 0.5))
        weights = [max(0.0, 1 - abs((j - center + 0.5) / support)) for j in range(start, end)]
        total = sum(weights)
        result.append((start, [math.floor(0.5 + v / total * (1 << 22)) for v in weights]))
    return result


def reference_resize(pixels):
    """Integer port oracle used against the independent installed Pillow implementation."""
    import numpy as np

    height, width, channels = pixels.shape
    if pixels.dtype != np.uint8 or channels != 3:
        raise ValueError("uint8 RGB crop required")
    temp = np.empty((height, 96, 3), dtype=np.uint8)
    for x, (start, weights) in enumerate(coefficients(width)):
        values = pixels[:, start : start + len(weights)].astype(np.int64)
        temp[:, x] = ((values * np.asarray(weights)[None, :, None]).sum(1) + (1 << 21)) >> 22
    out = np.empty((96, 96, 3), dtype=np.uint8)
    for y, (start, weights) in enumerate(coefficients(height)):
        values = temp[start : start + len(weights)].astype(np.int64)
        out[y] = ((values * np.asarray(weights)[:, None, None]).sum(0) + (1 << 21)) >> 22
    return out
