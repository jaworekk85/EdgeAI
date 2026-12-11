"""Quantized sample mean, fused/reference pixel parity and allocation trace scope."""

import subprocess
import sys
import tracemalloc

import pytest

from applications.camera_pv.brightness_contrast import (
    BrightnessContrastSpec,
    build_tables,
    channel_tables,
    corrected_hash,
    corrected_packed,
    fused_bilinear,
    luminance,
)
from applications.camera_pv.contrast_normalization import ContrastSpec, normalize_contrast
from applications.camera_pv.esp32_contrast_cost import traced_peak
from applications.camera_pv.esp32_preprocessing import bilinear_roi
from applications.camera_pv.esp32_system import expand565, normalization_lut, rgb565


def test_new_tools_keep_optional_imports_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import applications.camera_pv.esp32_contrast_preserve; "
            "assert not any(k in sys.modules for k in ('torch','numpy','cv2','PIL'))",
        ],
        check=True,
    )


def test_all_rgb565_codes_roundtrip_identity_and_stream_hash():
    np = pytest.importorskip("numpy")
    packed = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    tables = channel_tables(1.0, 0.0)
    np.testing.assert_array_equal(corrected_packed(packed, tables), packed)
    import hashlib

    assert corrected_hash(packed, tables) == hashlib.sha256(packed.tobytes()).hexdigest()


@pytest.mark.parametrize("low,high", [(8, 80), (100, 150), (190, 245)])
def test_mean_preserved_after_clipping_and_rgb565_quantization(low, high):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    packed = rgb565(rng.integers(low, high, (80, 120, 3), dtype=np.uint8))
    before = packed.copy()
    valid = np.ones(packed.shape, bool)
    spec = BrightnessContrastSpec(sample_stride=1)
    tables, info = build_tables(packed, valid, [0, 0, 120, 80], spec)
    result = corrected_packed(packed, tables)
    actual_mean_error = abs(
        float(luminance(expand565(result)).mean()) - float(luminance(expand565(packed)).mean())
    )
    assert actual_mean_error == info["sample_mean_error"] <= 0.5
    assert 1 <= info["gain"] <= 1.5
    if low < 190:
        assert info["gain"] > 1
    elif info["gain"] == 1:
        assert info["reason"] == "brightness_tolerance_identity"
    assert info["lookup_payload_bytes"] == 128 and info["histogram_payload_bytes"] == 1024
    assert all(t.dtype == np.uint8 and (np.diff(t.astype(int)) >= 0).all() for t in tables)
    np.testing.assert_array_equal(packed, before)
    repeated, repeated_info = build_tables(packed, valid, [0, 0, 120, 80], spec)
    assert repeated_info == info
    for a, b in zip(tables, repeated):
        np.testing.assert_array_equal(a, b)


def test_dark_image_is_not_darkened_like_fixed_pivot_variant():
    np = pytest.importorskip("numpy")
    rgb = np.random.default_rng(7).integers(10, 85, (80, 120, 3), dtype=np.uint8)
    packed = rgb565(rgb)
    acquired = expand565(packed)
    valid = np.ones(packed.shape, bool)
    old, _ = normalize_contrast(acquired, valid, [0, 0, 120, 80], ContrastSpec(sample_stride=1))
    _, info = build_tables(packed, valid, [0, 0, 120, 80], BrightnessContrastSpec(sample_stride=1))
    mean = float(luminance(acquired).mean())
    old_error = abs(float(luminance(expand565(rgb565(old))).mean()) - mean)
    assert old_error > 15 and info["sample_mean_error"] <= 0.5


def test_flat_empty_and_invalid_border_statistics():
    np = pytest.importorskip("numpy")
    pixels = np.full((32, 32, 3), 130, np.uint8)
    packed = rgb565(pixels)
    for valid in (np.ones(packed.shape, bool), np.zeros(packed.shape, bool)):
        tables, info = build_tables(packed, valid, [0, 0, 32, 32], BrightnessContrastSpec())
        assert info["gain"] == 1
        np.testing.assert_array_equal(corrected_packed(packed, tables), packed)
    pixels[:4] = 0
    pixels[4:8] = 255
    valid = np.ones(pixels.shape[:2], bool)
    valid[:8] = False
    _, info = build_tables(
        rgb565(pixels), valid, [0, 0, 32, 32], BrightnessContrastSpec(sample_stride=1)
    )
    assert info["sample_count"] == 32 * 24 and info["span"] == 0


def test_fused_roi_matches_straightforward_full_frame_and_preserves_black_mask():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    packed = np.random.default_rng(19).integers(0, 65536, (96, 128), dtype=np.uint16)
    tables = channel_tables(1.3, -20.0)
    mask = Image.new("L", (128, 96), 0)
    ImageDraw.Draw(mask).polygon([(10, 10), (80, 15), (65, 85), (8, 70)], fill=1)
    geometry = {"box": [8, 10, 81, 86], "mask": mask}
    lut = normalization_lut(-13)
    actual = fused_bilinear(packed, geometry, lut, tables)
    expected = bilinear_roi(corrected_packed(packed, tables), geometry, lut)
    np.testing.assert_array_equal(actual, expected)
    assert actual[0, -1].tolist() == lut[:, 0].tolist()


@pytest.mark.parametrize(
    "change",
    [
        {"offset_iterations": 0},
        {"mean_tolerance": -1.0},
        {"mean_tolerance": float("nan")},
        {"sample_stride": True},
    ],
)
def test_invalid_scope_refused(change):
    with pytest.raises((ValueError, TypeError)):
        BrightnessContrastSpec(**change)


def test_extra_allocation_trace_is_separate_and_not_nested():
    np = pytest.importorskip("numpy")
    traced = traced_peak(lambda: np.empty(16384, np.uint8))
    assert traced["peak_extra_bytes"] >= traced["current_extra_bytes"] >= 0
    assert not tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="isolated"):
            traced_peak(lambda: None)
    finally:
        tracemalloc.stop()
