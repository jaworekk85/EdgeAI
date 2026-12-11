"""Check baseline equivalence, mask ordering, geometry isolation and VAL-only ranking."""

import copy

import pytest

from applications.camera_pv.esp32_pipeline_quality import calibration_map
from applications.camera_pv.esp32_preprocessing import VARIANTS, bilinear_roi, geometry, nominate
from applications.camera_pv.esp32_system import expand565, normalization_lut, rgb565


def test_geometry_matches_baseline_and_rejects_test_even_after_first_slot():
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    row = {
        "slot_id": 1,
        "polygon": [[10, 10], [50, 20], [40, 60]],
        "role": "validation",
        "timestamp": "first",
    }
    base = calibration_map([row])["1"]
    got = geometry([row, {**row, "timestamp": "later"}], (640, 360))["1"]
    assert got["box"] == base["box"]
    assert got["polygon"] == base["polygon"]
    assert got["source_timestamp"] == "first"
    x0, y0, x1, y1 = got["box"]
    xx = x0 + (2 * np.arange(96) + 1) * (x1 - x0) // 192
    yy = y0 + (2 * np.arange(96) + 1) * (y1 - y0) // 192
    np.testing.assert_array_equal(np.asarray(got["mask"])[yy[:, None], xx[None, :]], base["mask"])
    with pytest.raises(ValueError, match="VAL"):
        geometry([row, {**row, "role": "test"}], (640, 360))


def test_bilinear_masks_before_interpolation_and_applies_fixed_lut():
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("torch")
    row = {
        "slot_id": 1,
        "polygon": [[0, 0], [8, 0], [0, 8]],
        "role": "validation",
        "timestamp": "first",
    }
    calibrated = geometry([row], (1280, 720))["1"]
    pixels = np.full((9, 9, 3), 255, dtype=np.uint8)
    packed = rgb565(pixels)
    lut = normalization_lut(-13)
    got = bilinear_roi(packed, calibrated, lut)
    masked = expand565(packed).copy()
    mask = np.asarray(calibrated["mask"].crop(calibrated["box"]))
    masked[mask == 0] = 0
    expected_rgb = np.asarray(Image.fromarray(masked).resize((96, 96), Image.Resampling.BILINEAR))
    expected = np.stack([lut[c, expected_rgb[..., c]] for c in range(3)], -1)
    np.testing.assert_array_equal(got, expected)
    assert got.dtype == np.dtype("<i2")
    # Interpolating a mask edge produces intermediate pixels, not a sharp post-resize cut.
    assert ((expected_rgb > 0) & (expected_rgb < 255)).any()
    changed = pixels.copy()
    changed[mask == 0] = 17
    np.testing.assert_array_equal(got, bilinear_roi(rgb565(changed), calibrated, lut))


def test_nomination_requires_gate_then_risk_recall_and_frozen_tie_order():
    rule = {
        "min_predicted_free": 50,
        "max_error_among_predicted_free": 0.01,
        "min_recall_free": 0.5,
    }

    def metric(risk, recall):
        return {
            "pooled": {
                "PUCPR": {
                    "threshold": {
                        "confusion_true_rows_predicted_columns": [[100, 10], [0, 100]],
                        "error_fraction_among_predicted_free": risk,
                        "recall_free": recall,
                    }
                }
            }
        }

    metrics = {name: metric(0.02, 0.99) for name, _ in VARIANTS}
    assert nominate(metrics, rule) is None
    metrics["current"] = metric(0, 0.6)
    metrics["bilinear640"] = metric(0, 0.7)
    metrics["bilinear1280"] = copy.deepcopy(metrics["bilinear640"])
    assert nominate(metrics, rule) == "bilinear640"
    metrics["bilinear1280"] = metric(0.001, 0.99)
    assert nominate(metrics, rule) == "bilinear640"
