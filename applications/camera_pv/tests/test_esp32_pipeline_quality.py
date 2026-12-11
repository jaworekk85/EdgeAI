"""Frozen calibration geometry must never be refit on test frames or labels."""

import pytest

from applications.camera_pv.esp32_pipeline_quality import calibration_map


def test_geometry_uses_first_val_view_and_ignores_labels():
    pytest.importorskip("PIL")
    np = pytest.importorskip("numpy")
    row = {
        "slot_id": 1,
        "polygon": [[10, 10], [20, 10], [20, 20], [10, 20]],
        "role": "validation",
        "timestamp": "first",
        "label": 0,
    }
    later = {
        **row,
        "polygon": [[100, 100], [200, 100], [200, 200], [100, 200]],
        "timestamp": "later",
        "label": 1,
    }
    got = calibration_map([row, later])["1"]
    other_label = calibration_map([{**row, "label": 1}])["1"]
    assert got["source_timestamp"] == "first"
    assert got["box"] == [5, 5, 11, 11]
    np.testing.assert_array_equal(got["mask"], other_label["mask"])
    with pytest.raises(ValueError, match="VAL"):
        calibration_map([{**row, "role": "test"}])
