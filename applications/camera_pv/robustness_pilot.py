"""Three ordered, frozen energy studies; no training or new perception claims."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

from applications.camera_pv.energy_pilot import write_csv
from applications.camera_pv.energy_replay import EvaluationFrame, PredictionFrame, replay
from applications.camera_pv.energy_sim import BatterySpec, NodeBudget, ScheduleSpec
from applications.camera_pv.energy_study import SamplingPolicy, simulate_hourly
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict

CODE_PATHS = (
    "applications/camera_pv/pvgis.py",
    "applications/camera_pv/energy_study.py",
    "applications/camera_pv/robustness_pilot.py",
    "applications/camera_pv/energy_sim.py",
    "applications/camera_pv/energy_replay.py",
)
STAGES = ("profile", "sensitivity", "schedules")


def freeze(workspace: Path, plan_path: Path, pv_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    pv, private = read_document(workspace, pv_path, "source.json")
    base, base_private = read_document(workspace, Path(plan["base_replay"]), "report.json")
    if pv["request"] != plan["pv_request"]:
        raise ValueError("PV request differs from study plan")
    inputs = {
        "plan": plan_ref,
        "pv_source": reference(workspace, pv_path / "source.json", private=True),
        "pv_hourly": pv["hourly"],
        "base_plan": reference(workspace, Path(plan["base_energy_plan"]), private=True),
        "base_report": reference(
            workspace, Path(plan["base_replay"]) / "report.json", private=True
        ),
        "predictions": reference(
            workspace, Path(plan["base_replay"]) / "predictions.json", private=True
        ),
    }
    private |= base_private or any(
        (workspace / r["path"]).is_relative_to(workspace / "private") for r in inputs.values()
    )
    for ref in inputs.values():
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("robustness input hash mismatch")
    base_plan = json.loads((workspace / inputs["base_plan"]["path"]).read_text(encoding="utf-8"))
    previous, _ = read_document(workspace, Path(base["protocol"]["path"]).parent, "protocol.json")
    if previous["plan"] != base_plan or plan["replay_hours"] != base_plan["days"] * 24:
        raise ValueError("cached replay and base plan/horizon differ")
    if (
        plan["fixed_intervals_s"] != [300, 600, 900]
        or plan["step_s"] != 300
        or not 1 <= len(plan["cost_multipliers"]) <= 8
        or any(type(v) not in (int, float) or not 0 < v <= 10 for v in plan["cost_multipliers"])
    ):
        raise ValueError("study exceeds bounded registered matrix")
    SamplingPolicy(
        None,
        plan["adaptive"]["high_fraction"],
        plan["adaptive"]["low_fraction"],
        tuple(plan["adaptive"]["intervals_s"]),
    )
    output = reserve(workspace, "camera_pv_robustness_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "schema_version": 1,
            "plan": plan,
            "base_plan": base_plan,
            "inputs": inputs,
            "code": [reference(workspace, Path(p)) for p in CODE_PATHS],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    return output


def scaled_budget(node: NodeBudget, factor: float) -> NodeBudget:
    if not 0 < factor <= 10:
        raise ValueError("bounded positive cost multiplier required")
    keys = (
        "sleep_w",
        "off_w",
        "wake_j",
        "capture_j",
        "alignment_j",
        "inference_per_slot_j",
        "radio_j",
    )
    return replace(
        node,
        **{k: getattr(node, k) * factor for k in keys},
        assumption_basis=node.assumption_basis + f"; all costs multiplied by {factor:g}",
    )


def run(workspace: Path, protocol_path: Path, stage: str, previous: Path | None = None) -> Path:
    workspace = workspace.resolve(strict=True)
    if stage not in STAGES:
        raise ValueError("unknown study stage")
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    for ref in [*protocol["inputs"].values(), *protocol["code"]]:
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("frozen robustness input/code hash mismatch")
    protocol_ref = reference(workspace, protocol_path / "protocol.json", private=private)
    prior = None
    index = STAGES.index(stage)
    if index:
        if previous is None:
            raise ValueError("previous completed stage is required")
        prior_value, prior_private = read_document(workspace, previous, "report.json")
        private |= prior_private
        if prior_value["stage"] != STAGES[index - 1] or prior_value["protocol"] != protocol_ref:
            raise ValueError("study stages must use the same protocol in order")
        prior = reference(workspace, previous / "report.json", private=private)
    plan, base = protocol["plan"], protocol["base_plan"]
    with (workspace / protocol["inputs"]["pv_hourly"]["path"]).open(
        encoding="utf-8", newline=""
    ) as stream:
        hourly = list(csv.DictReader(stream))
    powers = [float(r["modeled_w_per_wp"]) for r in hourly]
    monthly = defaultdict(float)
    for row, power in zip(hourly, powers):
        monthly[row["timestamp_utc"][:7]] += power
    cache = json.loads((workspace / protocol["inputs"]["predictions"]["path"]).read_text())
    predictions = [
        PredictionFrame(f["time_s"], tuple(r["prediction"] for r in f["slots"]), f["image"]["path"])
        for f in cache["frames"]
    ]
    truth = [
        EvaluationFrame(f["time_s"], tuple(r["label"] for r in f["slots"])) for f in cache["frames"]
    ]
    node = from_dict(NodeBudget, base["node"])
    variants = [("fixed_300", SamplingPolicy())]
    factors = plan["cost_multipliers"] if stage == "sensitivity" else [1.0]
    if stage == "schedules":
        variants = [(f"fixed_{v}", SamplingPolicy(v)) for v in plan["fixed_intervals_s"]]
        variants.append(
            (
                "battery_rule",
                SamplingPolicy(
                    None,
                    plan["adaptive"]["high_fraction"],
                    plan["adaptive"]["low_fraction"],
                    tuple(plan["adaptive"]["intervals_s"]),
                ),
            )
        )
        start = plan["replay_pv_start_hour"]
        powers = powers[start : start + plan["replay_hours"]]
        if len(powers) != plan["replay_hours"]:
            raise ValueError("incomplete registered replay PV window")
    output = reserve(workspace, "camera_pv_" + stage, private)
    rows, files = [], []
    for capacity, panel, factor, (name, policy) in product(
        base["battery_capacities_wh"], base["panel_powers_w"], factors, variants
    ):
        battery = from_dict(BatterySpec, {**base["battery"], "capacity_wh": capacity})
        budget = scaled_budget(node, factor)
        value = simulate_hourly(
            battery, budget, powers, panel, policy, record_cycles=stage == "schedules"
        )
        identifier = f"case_{len(rows):02d}"
        folder = output / identifier
        folder.mkdir()
        write_csv(folder / "hourly.csv", value.pop("trace"))
        files.append(identifier + "/hourly.csv")
        cycles = value.pop("cycles")
        quality = None
        if stage == "schedules":
            quality = replay(
                cycles,
                predictions,
                truth,
                from_dict(ScheduleSpec, base["schedule"]),
                len(powers) * 3600,
                node.slots,
            )
            write_csv(folder / "cycles.csv", cycles)
            write_json(folder / "replay.json", quality)
            files.extend((identifier + "/cycles.csv", identifier + "/replay.json"))
        resolved = {
            "battery": battery,
            "panel_w": panel,
            "node": budget,
            "policy": policy,
            "cost_factor": factor,
            "policy_name": name,
            "hours": len(powers),
        }
        write_json(folder / "scenario.json", {"config": resolved, **value})
        files.append(identifier + "/scenario.json")
        rows.append(
            {
                "id": identifier,
                "config": resolved,
                "energy": value["summary"],
                "replay": quality["summary"] if quality else None,
            }
        )
    report_value = {
        "schema_version": 1,
        "stage": stage,
        "protocol": protocol_ref,
        "previous": prior,
        "monthly_modeled_wh_per_wp": dict(monthly),
        "annual_modeled_wh_per_wp": sum(monthly.values()),
        "cases": rows,
        "energy_j": None,
        "energy_estimate_j": None,
        "estimate_method": "per-case alternatives; meteorology-based modeled PV "
        "and hypothetical loads",
        "limits": plan["interpretation"],
        "provenance": capture_provenance(workspace),
    }
    write_json(output / "report.json", report_value)
    report(output, report_value)
    finish(output, ("report.json", "report.md", *files))
    return output


def report(output, value):
    lines = [
        f"# {value['stage']}: Krakow PV / fixed node study",
        "",
        value["limits"],
        "",
        f"Annual modeled yield: {value['annual_modeled_wh_per_wp']:.2f} Wh per installed Wp. "
        "PVGIS SARAH3, 2023, fixed south/60 degrees, system loss 14% already included.",
        "",
        "| Battery Wh | Panel W | Cost factor | Policy | Completed/planned | Off h | Final Wh | "
        "Frame-label coverage | Conditional accuracy |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in value["cases"]:
        config, energy, quality = row["config"], row["energy"], row["replay"]
        coverage = f"{quality['sampled_prediction_coverage']:.2%}" if quality else "n/a"
        metrics = quality["conditional_occupancy_metrics"] if quality else None
        accuracy = f"{metrics['accuracy']:.2%}" if metrics else "n/a"
        lines.append(
            f"| {config['battery'].capacity_wh:g} | {config['panel_w']:g} | "
            f"{config['cost_factor']:g} | {config['policy_name']} | "
            f"{energy['completed_cycles']}/{energy['planned_cycles']} | "
            f"{energy['off_seconds'] / 3600:.2f} | {energy['final_estimate_wh']:.3f} | "
            f"{coverage} | {accuracy} |"
        )
    lines.extend(
        [
            "",
            "Hourly battery traces are sampled summaries; exact within-step cutoff/restart "
            "events and conserved bus ledgers are in scenario.json. No energy is measured.",
            "",
            "Sensitivity scales every load, including standby, together. Sampling policies "
            "receive only current SOC; no future sunlight or parking labels. Schedule-stage "
            "quality uses a fixed seven-day January window crossed with the old Brazilian replay, "
            "not a synchronized field observation. Inspect unknown coverage and false-free "
            "counts in replay.json; conditional accuracy is not a standalone CNN test.",
            "",
        ]
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("freeze")
    command.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/robustness_plan.json")
    )
    command.add_argument("--pv", type=Path, required=True)
    command = sub.add_parser("run")
    command.add_argument("--protocol", type=Path, required=True)
    command.add_argument("--stage", choices=STAGES, required=True)
    command.add_argument("--previous", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    output = (
        freeze(workspace, args.plan, args.pv)
        if args.command == "freeze"
        else run(workspace, args.protocol, args.stage, args.previous)
    )
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
