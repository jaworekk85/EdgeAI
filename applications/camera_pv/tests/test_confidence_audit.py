import math

import pytest

from applications.camera_pv.confidence_audit import calibration, distribution, threshold_grid


def prediction(p, label):
    margin = math.log(p / (1 - p)) if 0 < p < 1 else 1000 if p == 1 else -1000
    return {
        "free_score": p,
        "label": label,
        "logits": [margin, 0.0],
        "argmax": 0 if p >= 0.5 else 1,
    }


def test_calibrated_bin_has_zero_ece_and_known_brier():
    rows = [prediction(0.8, label) for label in (0, 0, 0, 0, 1)]
    metrics = calibration(rows)
    assert metrics["free_class_ece_10"] == pytest.approx(0)
    assert metrics["top_label_ece_10"] == pytest.approx(0)
    assert metrics["binary_brier"] == pytest.approx(0.16)


def test_saturated_wrong_scores_have_finite_log_loss_and_last_bin():
    metrics = calibration([prediction(1.0, 1), prediction(0.0, 0)])
    assert metrics["nll"] == pytest.approx(1000)
    assert metrics["top_label_reliability"][0]["bin"] == 9
    assert metrics["top_label_ece_10"] == 1
    assert distribution([])["median"] is None


def test_no_predicted_free_is_unavailable_not_zero_risk():
    rows = [prediction(0.2, 0), prediction(0.3, 1)]
    for result in threshold_grid(rows):
        assert result["predicted_free"] == 0
        assert result["error_fraction_among_predicted_free"] is None
        assert result["recall_free"] == 0


def test_corrupt_scores_are_rejected_against_logits():
    row = prediction(0.8, 0)
    row["free_score"] = 0.9
    with pytest.raises(ValueError, match="differs"):
        calibration([row])
