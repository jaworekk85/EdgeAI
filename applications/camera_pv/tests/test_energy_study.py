import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from applications.camera_pv.energy_sim import BatterySpec
from applications.camera_pv.energy_study import SamplingPolicy, simulate_hourly
from applications.camera_pv.pvgis import normalize
from applications.camera_pv.robustness_pilot import scaled_budget
from applications.camera_pv.tests.test_energy import budget


def test_hourly_input_units_and_no_double_derating():
    result = simulate_hourly(
        BatterySpec(10.0, initial_fraction=0.0), budget(), [0.5, 0.5], 2.0, SamplingPolicy()
    )
    assert result["summary"]["pv_bus_estimate_j"] == 7200
    assert result["summary"]["final_estimate_wh"] == pytest.approx(1.8)
    assert abs(result["summary"]["balance_error_estimate_j"]) < 1e-8


def test_policies_only_use_soc_and_charge_for_every_completed_cycle():
    policy = SamplingPolicy(None)
    assert [policy.interval(x) for x in (0.8, 0.5, 0.49, 0.25, 0.24)] == [300, 300, 600, 600, 900]
    result = simulate_hourly(
        BatterySpec(1.0, initial_fraction=0.4),
        budget(capture_j=1.0),
        [0.0],
        0.0,
        policy,
        record_cycles=True,
    )
    assert result["summary"]["planned_cycles"] == 6
    assert [r["time_s"] for r in result["cycles"]] == list(range(0, 3600, 600))
    assert result["summary"]["cycle_estimate_j"] == 6
    assert abs(result["summary"]["balance_error_estimate_j"]) < 1e-8


def test_global_sensitivity_scales_standby_compute_and_radio():
    base = budget(
        sleep_w=0.005,
        off_w=0.001,
        capture_j=0.4,
        alignment_j=0.7,
        inference_per_slot_j=0.02,
        radio_j=0.6,
    )
    doubled = scaled_budget(base, 2.0)
    assert doubled.sleep_w == 0.01 and doubled.off_w == 0.002
    assert doubled.radio_j == 1.2 and doubled.inference_per_slot_j == 0.04
    assert sum(doubled.cycle_components().values()) == 2 * sum(base.cycle_components().values())


def test_pvgis_full_year_normalization_and_missing_hours_rejected():
    plan = json.loads((Path(__file__).parents[1] / "robustness_plan.json").read_text())
    request = plan["pv_request"]
    start = datetime(2023, 1, 1, 0, 10)
    value = {
        "inputs": {
            "location": {"latitude": request["lat"], "longitude": request["lon"]},
            "pv_module": {"peak_power": 1.0, "system_loss": 14},
            "mounting_system": {"fixed": {"slope": {"value": 60}, "azimuth": {"value": 0}}},
            "meteo_data": {"radiation_db": "PVGIS-SARAH3", "year_min": 2023, "year_max": 2023},
        },
        "outputs": {
            "hourly": [
                {"time": (start + timedelta(hours=i)).strftime("%Y%m%d:%H%M"), "P": 500.0}
                for i in range(8760)
            ]
        },
    }
    rows = normalize(value, request)
    assert len(rows) == 8760 and rows[0]["modeled_w_per_wp"] == 0.5
    assert rows[0]["timestamp_utc"] == "2023-01-01T00:10:00+00:00"
    value["outputs"]["hourly"].pop(5)
    with pytest.raises(ValueError, match="no gap filling"):
        normalize(value, request)


@pytest.mark.parametrize(
    "policy", [lambda: SamplingPolicy(60), lambda: SamplingPolicy(None, low_fraction=0.6)]
)
def test_invalid_policy_rejected(policy):
    with pytest.raises(ValueError):
        policy()
