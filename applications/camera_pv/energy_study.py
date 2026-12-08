"""Hourly modeled-PV scenarios and fixed/battery-only sampling, without image access."""

from __future__ import annotations

from dataclasses import dataclass

from applications.camera_pv.energy_sim import BatterySpec, BatteryState, NodeBudget
from edge_ai.utils.serialization import validate_types


@dataclass(frozen=True)
class SamplingPolicy:
    fixed_s: int | None = 300
    high_fraction: float = 0.5
    low_fraction: float = 0.25
    intervals_s: tuple[int, int, int] = (300, 600, 900)

    def __post_init__(self):
        validate_types(self)
        if (
            self.fixed_s not in (None, 300, 600, 900)
            or not 0 <= self.low_fraction < self.high_fraction <= 1
            or self.intervals_s != (300, 600, 900)
        ):
            raise ValueError("sampling study is bounded to 5/10/15 minutes and SOC thresholds")

    def interval(self, fraction: float) -> int:
        if not 0 <= fraction <= 1:
            raise ValueError("battery fraction outside [0,1]")
        if self.fixed_s is not None:
            return self.fixed_s
        return (
            self.intervals_s[0]
            if fraction >= self.high_fraction
            else (self.intervals_s[1] if fraction >= self.low_fraction else self.intervals_s[2])
        )


def simulate_hourly(
    battery: BatterySpec,
    node: NodeBudget,
    per_wp: list[float],
    panel_w: float,
    policy: SamplingPolicy,
    *,
    record_cycles=False,
) -> dict:
    import math

    if (
        not per_wp
        or len(per_wp) > 8784
        or not math.isfinite(panel_w)
        or panel_w < 0
        or any(not math.isfinite(v) or v < 0 for v in per_wp)
    ):
        raise ValueError("hourly study requires bounded nonnegative modeled PV")
    state = BatteryState(battery, node)
    horizon, due, planned, completed = len(per_wp) * 3600, 0, 0, 0
    trace, cycles = [], []
    for at_s in range(0, horizon, 300):
        if at_s >= due:
            fraction = min(1.0, max(0.0, state.energy_j / state.capacity_j))
            interval = policy.interval(fraction)
            cycle = {**state.cycle(at_s), "interval_s": interval, "decision_soc": fraction}
            planned += 1
            completed += cycle["completed"]
            if record_cycles:
                cycles.append(cycle)
            due = at_s + interval
        state.advance(300, per_wp[at_s // 3600] * panel_w, at_s=at_s)
        if (at_s + 300) % 3600 == 0:
            trace.append(
                {
                    "time_s": at_s + 300,
                    "battery_estimate_wh": state.energy_j / 3600,
                    "online": state.online,
                    "off_seconds_cumulative": state.ledger["off_seconds"],
                    "pv_bus_estimate_w": per_wp[at_s // 3600] * panel_w,
                }
            )
    error = state.balance_error()
    if abs(error) > 1e-7 * max(1.0, state.initial_j + state.ledger["pv_bus_estimate_j"]):
        raise ValueError("hourly scenario violates energy conservation")
    return {
        "trace": trace,
        "cycles": cycles,
        "switches": state.switches,
        "summary": {
            **state.ledger,
            "components_estimate_j": state.components,
            "initial_estimate_wh": state.initial_j / 3600,
            "final_estimate_wh": state.energy_j / 3600,
            "min_estimate_wh": state.minimum_j / 3600,
            "planned_cycles": planned,
            "completed_cycles": completed,
            "balance_error_estimate_j": error,
        },
        "energy_j": None,
        "energy_estimate_j": state.ledger["standby_estimate_j"] + state.ledger["cycle_estimate_j"],
        "estimate_method": "PVGIS modeled hourly W/Wp held constant; 300-second bus-load "
        "accounting with exact reserve/restart crossing, configured hypothetical node and "
        "battery losses. No additional PV efficiency factor or hardware energy measurements.",
    }
