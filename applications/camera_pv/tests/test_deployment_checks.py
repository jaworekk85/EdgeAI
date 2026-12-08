"""Frozen-score preprocessing, explicit unknowns and full-node estimated accounting."""

import hashlib
import math

import pytest

from applications.camera_pv.deployment_checks import conditional, paired, score, simulate_week
from applications.camera_pv.energy_sim import BatterySpec, NodeBudget


def budget():
    return NodeBudget(0.005, 0.0001, 0.2, 0.4, 0.7, 0.05, 0.6, 5, "hypothetical fixture")


@pytest.mark.parametrize("interval", [60, 300, 900])
def test_minute_schedules_charge_every_component_without_measured_energy(interval):
    node = budget()
    result = simulate_week(BatterySpec(100.0), node, [0.0] * 168, 0.0, interval)
    summary = result["summary"]
    expected = 168 * 3600 // interval
    assert summary["planned_cycles"] == summary["completed_cycles"] == expected
    for key, value in node.cycle_components().items():
        assert summary["components_estimate_j"][key] == pytest.approx(value * expected)
    assert result["energy_j"] is None
    assert result["energy_estimate_j"] == pytest.approx(
        expected * sum(node.cycle_components().values()) + node.sleep_w * 168 * 3600
    )
    assert abs(summary["balance_error_estimate_j"]) < 1e-5
    assert len(result["trace"]) == 168 and summary["off_seconds"] == 0


def test_empty_battery_and_invalid_pv_never_create_energy_or_false_cycles():
    result = simulate_week(BatterySpec(0.01), budget(), [0.0] * 168, 1.0, 60)
    summary = result["summary"]
    assert 0 < summary["completed_cycles"] < summary["planned_cycles"]
    assert summary["off_seconds"] > 0 and summary["min_estimate_wh"] >= 0
    assert abs(summary["balance_error_estimate_j"]) < 1e-5
    with pytest.raises(ValueError, match="invalid modeled"):
        simulate_week(BatterySpec(1.0), budget(), [math.nan] * 168, 1.0, 60)
    with pytest.raises(ValueError, match="bounded"):
        simulate_week(BatterySpec(1.0), budget(), [0.0] * 168, 1.0, 120)


def test_motion_scores_match_transfer_normalization_and_missing_pixels_skip_inference():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from applications.camera_pv.transfer_data import normalize

    class Session:
        inputs = []

        def run(self, names, feed):
            self.inputs.append(feed["images"])
            return [np.array([[math.log(3), 0.0]], dtype=np.float32)]

    session = Session()
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    target = dict(slot_id=1, occupied=0, polygon=[[0, 0], [95, 0], [95, 95], [0, 95]])
    rows = score(image, np.ones((96, 96), bool), [target], session, 0.8)
    expected = normalize(image.transpose(2, 0, 1)[None]).numpy()
    assert np.array_equal(session.inputs[0], expected)
    assert rows[0]["input_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert rows[0]["prediction"] == 1 and rows[0]["free_score"] == pytest.approx(0.75)
    invalid = np.ones((96, 96), bool)
    invalid[50, 50] = False
    rows = score(image, invalid, [target], session, 0.8)
    assert rows[0]["prediction"] is None and len(session.inputs) == 1
    assert conditional(rows)["coverage"] == 0 and conditional(rows)["metrics"] is None


def test_unknowns_stay_in_coverage_denominator_and_false_free_risk_is_explicit():
    value = conditional(
        [
            dict(label=0, prediction=0),
            dict(label=1, prediction=0),
            dict(label=1, prediction=None),
            dict(label=None, prediction=0),
        ]
    )
    assert value["targets"] == 3 and value["classified"] == 2
    assert value["coverage"] == pytest.approx(2 / 3)
    assert value["metrics"]["error_fraction_among_predicted_free"] == 0.5


def test_paired_comparison_matches_targets_and_reports_available_common_subset():
    left = [dict(slot_id=1, label=0, prediction=0), dict(slot_id=2, label=1, prediction=0)]
    right = [dict(slot_id=1, label=0, prediction=None), dict(slot_id=2, label=1, prediction=1)]
    result = paired(left, right)
    assert result["common_uncorrected"]["classified"] == 1
    assert result["common_uncorrected"]["metrics"]["accuracy"] == 0
    assert result["common_corrected"]["metrics"]["accuracy"] == 1
    with pytest.raises(ValueError, match="identical ordered"):
        paired(left, right[::-1])
