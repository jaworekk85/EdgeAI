"""Deterministic, estimated battery/PV accounting; no image or model dependencies."""

from __future__ import annotations

from dataclasses import dataclass

from edge_ai.utils.serialization import positive, validate_types


@dataclass(frozen=True)
class BatterySpec:
    capacity_wh: float
    initial_fraction: float = 0.8
    reserve_fraction: float = 0.1
    restart_fraction: float = 0.2
    charge_efficiency: float = 0.9
    discharge_efficiency: float = 0.9

    def __post_init__(self):
        validate_types(self)
        positive(self.capacity_wh, "capacity Wh")
        if (
            not 0 <= self.initial_fraction <= 1
            or not 0 <= self.reserve_fraction < self.restart_fraction <= 1
            or not 0 < self.charge_efficiency <= 1
            or not 0 < self.discharge_efficiency <= 1
        ):
            raise ValueError("invalid battery fractions or efficiencies")


@dataclass(frozen=True)
class NodeBudget:
    sleep_w: float
    off_w: float
    wake_j: float
    capture_j: float
    alignment_j: float
    inference_per_slot_j: float
    radio_j: float
    slots: int
    assumption_basis: str

    def __post_init__(self):
        validate_types(self)
        for key in (
            "sleep_w",
            "off_w",
            "wake_j",
            "capture_j",
            "alignment_j",
            "inference_per_slot_j",
            "radio_j",
        ):
            positive(getattr(self, key), key, zero=True)
        if not 1 <= self.slots <= 100 or not self.assumption_basis.strip():
            raise ValueError("node budget requires bounded slots and assumption provenance")

    def cycle_components(self):
        return {
            "wake": self.wake_j,
            "capture": self.capture_j,
            "alignment": self.alignment_j,
            "inference": self.inference_per_slot_j * self.slots,
            "radio": self.radio_j,
        }


@dataclass(frozen=True)
class ScheduleSpec:
    interval_s: int = 300
    step_s: int = 60
    max_source_age_s: int = 300
    status_ttl_s: int = 900

    def __post_init__(self):
        validate_types(self)
        if (
            not 1 <= self.step_s <= self.interval_s <= 86400
            or self.interval_s % self.step_s
            or not 0 <= self.max_source_age_s <= self.status_ttl_s <= 86400
        ):
            raise ValueError("invalid fixed schedule, step or freshness bounds")


@dataclass(frozen=True)
class PVSpec:
    panel_w: float
    efficiency: float
    sunrise_hour: float
    sunset_hour: float
    daily_factors: tuple[float, ...]

    def __post_init__(self):
        validate_types(self)
        positive(self.panel_w, "panel watts", zero=True)
        if (
            not 0 < self.efficiency <= 1
            or not 0 <= self.sunrise_hour < self.sunset_hour <= 24
            or not 1 <= len(self.daily_factors) <= 31
            or any(not 0 <= factor <= 1 for factor in self.daily_factors)
        ):
            raise ValueError("PV requires bounded synthetic days and factors")

    def bus_power(self, seconds: float) -> float:
        day = int(seconds // 86400)
        if not 0 <= day < len(self.daily_factors):
            raise ValueError("PV time outside configured horizon")
        hour = seconds % 86400 / 3600
        midpoint = (self.sunrise_hour + self.sunset_hour) / 2
        triangle = max(0.0, 1 - abs(hour - midpoint) / (midpoint - self.sunrise_hour))
        return self.panel_w * self.efficiency * self.daily_factors[day] * triangle


class BatteryState:
    """Piecewise constant PV/load; exact reserve/restart crossing within each step."""

    def __init__(self, spec: BatterySpec, node: NodeBudget):
        self.spec, self.node = spec, node
        self.capacity_j = spec.capacity_wh * 3600
        self.energy_j = self.capacity_j * spec.initial_fraction
        self.initial_j = self.energy_j
        self.minimum_j = self.energy_j
        self.online = self.energy_j >= self.capacity_j * spec.restart_fraction
        self.ledger = dict.fromkeys(
            (
                "pv_bus_estimate_j",
                "standby_estimate_j",
                "cycle_estimate_j",
                "charge_loss_estimate_j",
                "discharge_loss_estimate_j",
                "spill_estimate_j",
                "unserved_standby_estimate_j",
                "off_seconds",
            ),
            0.0,
        )
        self.components = dict.fromkeys(node.cycle_components(), 0.0)
        self.switches = []

    def advance(self, seconds: float, pv_w: float, *, at_s: float = 0):
        positive(seconds, "advance seconds", zero=True)
        positive(pv_w, "PV watts", zero=True)
        remaining, elapsed = seconds, 0.0
        while remaining > 1e-9:
            load = self.node.sleep_w if self.online else self.node.off_w
            net = pv_w - load
            rate = (
                net * self.spec.charge_efficiency
                if net >= 0
                else net / self.spec.discharge_efficiency
            )
            duration, switch = remaining, False
            threshold = self.capacity_j * (
                self.spec.reserve_fraction if self.online else self.spec.restart_fraction
            )
            if (self.online and rate < 0) or (not self.online and rate > 0):
                crossing = max(0.0, (threshold - self.energy_j) / rate)
                if crossing <= duration:
                    duration, switch = crossing, True
            self.ledger["pv_bus_estimate_j"] += pv_w * duration
            if not self.online:
                self.ledger["off_seconds"] += duration
            if net >= 0:
                stored = min(
                    net * duration * self.spec.charge_efficiency,
                    max(0.0, self.capacity_j - self.energy_j),
                )
                input_to_battery = stored / self.spec.charge_efficiency
                self.energy_j += stored
                self.ledger["charge_loss_estimate_j"] += input_to_battery - stored
                self.ledger["spill_estimate_j"] += max(0.0, net * duration - input_to_battery)
                self.ledger["standby_estimate_j"] += load * duration
            else:
                withdrawn = min(-net * duration / self.spec.discharge_efficiency, self.energy_j)
                delivered = withdrawn * self.spec.discharge_efficiency
                self.energy_j -= withdrawn
                self.ledger["discharge_loss_estimate_j"] += withdrawn - delivered
                served = min(load * duration, pv_w * duration + delivered)
                self.ledger["standby_estimate_j"] += served
                self.ledger["unserved_standby_estimate_j"] += max(0.0, load * duration - served)
            elapsed += duration
            remaining -= duration
            self.minimum_j = min(self.minimum_j, self.energy_j)
            if switch:
                self.energy_j = threshold
                self.online = not self.online
                self.switches.append({"time_s": at_s + elapsed, "online": self.online})

    def cycle(self, at_s: float) -> dict:
        before = self.energy_j
        components = self.node.cycle_components()
        bus_cost = sum(components.values())
        required = bus_cost / self.spec.discharge_efficiency
        reserve = self.capacity_j * self.spec.reserve_fraction
        completed = self.online and self.energy_j - required >= reserve - 1e-9
        reason = (
            "completed" if completed else ("off" if not self.online else "insufficient_reserve")
        )
        if completed:
            self.energy_j = max(reserve, self.energy_j - required)
            self.minimum_j = min(self.minimum_j, self.energy_j)
            self.ledger["cycle_estimate_j"] += bus_cost
            self.ledger["discharge_loss_estimate_j"] += required - bus_cost
            for key, value in components.items():
                self.components[key] += value
            if self.energy_j <= reserve + 1e-9:
                self.online = False
                self.switches.append({"time_s": at_s, "online": False})
        return {
            "time_s": at_s,
            "completed": completed,
            "reason": reason,
            "battery_before_estimate_j": before,
            "battery_after_estimate_j": self.energy_j,
        }

    def balance_error(self) -> float:
        used = sum(
            self.ledger[k]
            for k in (
                "standby_estimate_j",
                "cycle_estimate_j",
                "charge_loss_estimate_j",
                "discharge_loss_estimate_j",
                "spill_estimate_j",
            )
        )
        return self.initial_j + self.ledger["pv_bus_estimate_j"] - used - self.energy_j


def simulate(battery: BatterySpec, node: NodeBudget, pv: PVSpec, schedule: ScheduleSpec) -> dict:
    horizon = len(pv.daily_factors) * 86400
    if horizon % schedule.step_s or horizon // schedule.step_s > 500000:
        raise ValueError("simulation requires bounded complete PV steps")
    state = BatteryState(battery, node)
    trace = [
        {
            "time_s": 0,
            "battery_estimate_wh": state.energy_j / 3600,
            "online": state.online,
            "pv_bus_estimate_w": 0.0,
        }
    ]
    cycles = []
    for at_s in range(0, horizon, schedule.step_s):
        if at_s % schedule.interval_s == 0:
            cycles.append(state.cycle(at_s))
        power = pv.bus_power(at_s + schedule.step_s / 2)
        state.advance(schedule.step_s, power, at_s=at_s)
        trace.append(
            {
                "time_s": at_s + schedule.step_s,
                "battery_estimate_wh": state.energy_j / 3600,
                "online": state.online,
                "pv_bus_estimate_w": power,
            }
        )
    error = state.balance_error()
    if abs(error) > 1e-7 * max(1.0, state.initial_j + state.ledger["pv_bus_estimate_j"]):
        raise ValueError("estimated energy balance failed")
    return {
        "battery": battery,
        "node": node,
        "pv": pv,
        "schedule": schedule,
        "trace": trace,
        "cycles": cycles,
        "switches": state.switches,
        "summary": {
            **state.ledger,
            "components_estimate_j": state.components,
            "initial_estimate_wh": state.initial_j / 3600,
            "final_estimate_wh": state.energy_j / 3600,
            "balance_error_estimate_j": error,
            "planned_cycles": len(cycles),
            "completed_cycles": sum(c["completed"] for c in cycles),
            "min_estimate_wh": state.minimum_j / 3600,
        },
        "energy_j": None,
        "energy_estimate_j": state.ledger["standby_estimate_j"] + state.ledger["cycle_estimate_j"],
        "estimate_method": "configured hypothetical bus loads, atomic cycles, battery "
        "efficiencies and midpoint piecewise-constant triangular PV; no hardware measurements",
    }
