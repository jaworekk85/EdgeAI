import subprocess
import sys

import pytest

from applications.camera_pv.energy_replay import EvaluationFrame, PredictionFrame, replay
from applications.camera_pv.energy_sim import (
    BatterySpec,
    BatteryState,
    NodeBudget,
    PVSpec,
    ScheduleSpec,
    simulate,
)


def budget(**kwargs):
    values = dict(
        sleep_w=0.0,
        off_w=0.0,
        wake_j=0.0,
        capture_j=0.0,
        alignment_j=0.0,
        inference_per_slot_j=0.0,
        radio_j=0.0,
        slots=1,
        assumption_basis="analytic fixture",
    )
    return NodeBudget(**(values | kwargs))


def test_analytic_cutoff_restart_and_energy_conservation():
    battery = BatterySpec(1.0, 0.5, 0.1, 0.2, 1.0, 1.0)
    state = BatteryState(battery, budget(sleep_w=1.0))
    state.advance(3600, 0)
    assert state.energy_j == pytest.approx(360)
    assert not state.online
    assert state.ledger["off_seconds"] == pytest.approx(2160)
    assert state.switches == [{"time_s": 1440.0, "online": False}]
    state.advance(360, 1.0, at_s=3600)
    assert state.energy_j == pytest.approx(720) and state.online
    assert state.switches[-1] == {"time_s": 3960.0, "online": True}
    assert abs(state.balance_error()) < 1e-8


def test_saturation_losses_and_direct_solar_load_are_not_double_counted():
    state = BatteryState(BatterySpec(1.0, 0.5, charge_efficiency=0.5), budget())
    state.advance(2000, 2.0)
    assert state.energy_j == pytest.approx(3600)
    assert state.ledger["charge_loss_estimate_j"] == pytest.approx(1800)
    assert state.ledger["spill_estimate_j"] == pytest.approx(400)
    assert abs(state.balance_error()) < 1e-8
    direct = BatteryState(BatterySpec(1.0), budget(sleep_w=0.5))
    direct.advance(3600, 0.5)
    assert direct.energy_j == direct.initial_j
    assert direct.ledger["standby_estimate_j"] == 1800
    assert direct.ledger["charge_loss_estimate_j"] == 0
    assert abs(direct.balance_error()) < 1e-8


def test_empty_battery_unserved_quiescent_load_and_atomic_cycles():
    state = BatteryState(
        BatterySpec(1.0, initial_fraction=0.01, discharge_efficiency=1.0), budget(off_w=0.1)
    )
    state.advance(10000, 0)
    assert state.energy_j == 0
    assert state.ledger["unserved_standby_estimate_j"] == pytest.approx(964)
    assert abs(state.balance_error()) < 1e-8
    active = BatteryState(BatterySpec(1.0, 0.21, 0.1, 0.2, 1.0, 0.5), budget(capture_j=300.0))
    before = active.energy_j
    cycle = active.cycle(0)
    assert not cycle["completed"] and cycle["reason"] == "insufficient_reserve"
    assert active.energy_j == before and active.ledger["cycle_estimate_j"] == 0
    affordable = BatteryState(
        BatterySpec(1.0, 0.5, discharge_efficiency=0.5), budget(capture_j=300.0)
    )
    assert affordable.cycle(0)["completed"]
    assert affordable.initial_j - affordable.energy_j == 600
    assert affordable.ledger["discharge_loss_estimate_j"] == 300
    assert affordable.components["capture"] == 300
    assert abs(affordable.balance_error()) < 1e-8


def test_triangular_pv_has_analytic_daily_integral_and_sim_is_deterministic():
    pv = PVSpec(0.25, 0.65, 6.0, 18.0, (1.0,))
    generated = sum(pv.bus_power(t + 30) * 60 for t in range(0, 86400, 60)) / 3600
    assert generated == pytest.approx(0.25 * 0.65 * 6)
    spec = (BatterySpec(1.0), budget(sleep_w=0.005, capture_j=2.0), pv, ScheduleSpec())
    first, second = simulate(*spec), simulate(*spec)
    assert first == second
    assert first["summary"]["planned_cycles"] == 288
    assert first["summary"]["completed_cycles"] == 288
    assert first["energy_j"] is None and first["energy_estimate_j"] > 0
    assert all(0 <= r["battery_estimate_wh"] <= 1 for r in first["trace"])
    assert abs(first["summary"]["balance_error_estimate_j"]) < 1e-6


def test_replay_is_causal_preserves_source_age_and_expires_through_data_gaps():
    schedule = ScheduleSpec(10, 1, 100, 100)
    predictions = [PredictionFrame(5.0, (0,), "a"), PredictionFrame(200.0, (1,), "b")]
    cycles = [{"time_s": t, "completed": True} for t in (0, 10, 100, 120)]
    truth = [EvaluationFrame(t, (0,)) for t in (0.0, 5.0, 10.0, 105.0, 106.0, 200.0)]
    result = replay(cycles, predictions, truth, schedule, 300, 1)
    assert [d["source_time_s"] for d in result["deliveries"]] == [5, 5]
    assert result["summary"]["repeated_source_deliveries"] == 1
    assert result["summary"]["successful_cycles_without_dataset_frame"] == 2
    assert result["summary"]["fresh_slot_time_fraction"] == pytest.approx(95 / 300)
    assert result["sampled_statuses"][-1]["published_predictions"] == (None,)
    assert result["summary"]["unknown_at_labeled_frame_slots"] == 4
    assert result["summary"]["conditional_occupancy_metrics"]["count"] == 2


def test_failed_cycles_do_not_publish_and_truth_cannot_change_deliveries():
    predictions = [PredictionFrame(0.0, (0, 1), "frame")]
    cycles = [{"time_s": 0, "completed": False}, {"time_s": 10, "completed": True}]
    schedule = ScheduleSpec(10, 1, 50, 50)
    one = replay(cycles, predictions, [EvaluationFrame(20.0, (0, None))], schedule, 100, 2)
    two = replay(cycles, predictions, [EvaluationFrame(20.0, (1, 0))], schedule, 100, 2)
    assert one["deliveries"] == two["deliveries"]
    assert one["deliveries"][0]["time_s"] == 10
    assert one["summary"]["unlabeled_frame_slots"] == 1
    assert one["summary"]["mean_source_age_when_fresh_s"] == pytest.approx(30)
    no_power = replay(
        [{"time_s": 0, "completed": False}],
        predictions,
        [EvaluationFrame(20.0, (0, 1))],
        schedule,
        100,
        2,
    )
    assert no_power["summary"]["conditional_occupancy_metrics"] is None
    assert no_power["summary"]["sampled_prediction_coverage"] == 0


@pytest.mark.parametrize(
    "value",
    [
        lambda: BatterySpec(-1),
        lambda: BatterySpec(1, initial_fraction=float("nan")),
        lambda: BatterySpec(1, reserve_fraction=0.5, restart_fraction=0.4),
        lambda: BatterySpec(1, charge_efficiency=1.1),
        lambda: ScheduleSpec(interval_s=301, step_s=60),
        lambda: ScheduleSpec(max_source_age_s=1000, status_ttl_s=100),
        lambda: PVSpec(1, 1, 18, 6, (1,)),
        lambda: PVSpec(1, 1, 6, 18, (float("nan"),)),
        lambda: budget(sleep_w=-1),
        lambda: budget(assumption_basis=""),
    ],
)
def test_bad_physical_or_time_configuration_is_rejected(value):
    with pytest.raises(ValueError):
        value()


def test_unordered_future_and_mismatched_replay_inputs_rejected():
    with pytest.raises(ValueError):
        replay([], [PredictionFrame(200.0, (1,), "future")], [], ScheduleSpec(), 100, 1)
    with pytest.raises(ValueError):
        replay([], [PredictionFrame(0.0, (1, 0), "wrong slots")], [], ScheduleSpec(), 100, 1)


def test_energy_modules_import_without_heavy_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import applications.camera_pv.energy_pilot; "
                "assert not any(x in sys.modules for x in "
                "('torch','onnxruntime','numpy','PIL','matplotlib','cv2'))"
            ),
        ],
        check=True,
    )
