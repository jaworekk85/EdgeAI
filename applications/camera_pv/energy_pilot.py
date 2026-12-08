"""Frozen fixed-schedule energy scenarios with causal saved-parking-image replay."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

from applications.camera_pv.energy_replay import EvaluationFrame, PredictionFrame, replay
from applications.camera_pv.energy_sim import (
    BatterySpec,
    NodeBudget,
    PVSpec,
    ScheduleSpec,
    simulate,
)
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.pklot import FileIdentity, Selection
from applications.camera_pv.train import load_trained, write_json
from edge_ai.datasets.classification import ImageTransform
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict

CODE_PATHS = (
    "applications/camera_pv/energy_sim.py",
    "applications/camera_pv/energy_replay.py",
    "applications/camera_pv/energy_pilot.py",
    "src/edge_ai/datasets/classification.py",
)


def scenarios(plan: dict) -> list[dict]:
    if (
        type(plan["days"]) is not int
        or not 1 <= plan["days"] <= 31
        or not 1
        <= len(plan["profiles"]) * len(plan["battery_capacities_wh"]) * len(plan["panel_powers_w"])
        <= 24
    ):
        raise ValueError("energy pilot requires bounded days and scenario matrix")
    node = from_dict(NodeBudget, plan["node"])
    schedule = from_dict(ScheduleSpec, plan["schedule"])
    result = []
    for profile, capacity, panel in product(
        plan["profiles"], plan["battery_capacities_wh"], plan["panel_powers_w"]
    ):
        battery = from_dict(BatterySpec, {**plan["battery"], "capacity_wh": capacity})
        pv = from_dict(
            PVSpec,
            {
                "panel_w": panel,
                "efficiency": plan["pv_efficiency"],
                **{k: v for k, v in profile.items() if k != "name"},
            },
        )
        if len(pv.daily_factors) != plan["days"]:
            raise ValueError("PV profiles must match full simulation horizon")
        result.append(
            {
                "id": f"scenario_{len(result):02d}",
                "profile": profile["name"],
                "battery": battery,
                "pv": pv,
                "node": node,
                "schedule": schedule,
            }
        )
    return result


def freeze(workspace: Path, plan_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    resolved = scenarios(plan)
    start = datetime.fromisoformat(plan["start"])
    if (
        start.tzinfo is not None
        or start.isoformat() != plan["start"]
        or start.time().isoformat() != "00:00:00"
    ):
        raise ValueError(
            "energy pilot starts at canonical source-local midnight, no timezone claim"
        )
    inputs = {
        "plan": plan_ref,
        "source_manifest": reference(workspace, Path(plan["source_manifest"]), private=True),
        "trained": reference(workspace, Path(plan["trained"]), private=True),
        "decision": reference(workspace, Path(plan["decision"]) / "decision.json", private=True),
    }
    private = any(
        (workspace / ref["path"]).is_relative_to(workspace / "private") for ref in inputs.values()
    )
    source_path = workspace / inputs["source_manifest"]["path"]
    marker = json.loads((source_path.parent / "complete.json").read_text())
    if marker != {"manifest_sha256": inputs["source_manifest"]["sha256"]}:
        raise ValueError("energy replay source completion mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    selection = from_dict(Selection, source["selection"])
    assets = load_trained(workspace, Path(plan["trained"]))
    decision, decision_private = read_document(workspace, Path(plan["decision"]), "decision.json")
    private |= decision_private or assets["privacy"] == "private"
    threshold = decision["threshold"]
    if (
        decision["trained"] != inputs["trained"]
        or decision["onnx_sha256"] != assets["onnx"]["sha256"]
        or decision["checkpoint_sha256"] != assets["checkpoint"]["sha256"]
        or assets["manifests"]["train"]["source_manifest_sha256"]
        != inputs["source_manifest"]["sha256"]
        or assets.get("precision", "fp32") != "fp32"
        or assets["manifests"]["train"]["class_names"] != ["free", "occupied"]
        or type(threshold) not in (int, float)
        or not 0.5 <= threshold <= 1
    ):
        raise ValueError("energy pilot requires matched frozen FP32 model, decision and source")
    inputs["decision_record"] = decision["record"]
    for ref in inputs.values():
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("energy input hash mismatch")
    stop = start + timedelta(days=plan["days"])
    frames = {}
    for row in source["samples"]:
        at = datetime.fromisoformat(row["timestamp"])
        if row["split"] == "train" and start <= at < stop:
            if selection.day_splits.get(at.date().isoformat()) != "train" or at.tzinfo is not None:
                raise ValueError("energy pilot may only replay source-local training days")
            frames.setdefault(row["timestamp"], []).append(row)
    if not frames or len(frames) > 5000 or len(selection.slot_ids) != resolved[0]["node"].slots:
        raise ValueError("energy pilot requires bounded frames and matching node slot count")
    ordered = []
    for timestamp, samples in sorted(frames.items()):
        samples.sort(key=lambda r: r["slot_id"])
        if tuple(r["slot_id"] for r in samples) != selection.slot_ids or any(
            (r["image"], r["annotation"]) != (samples[0]["image"], samples[0]["annotation"])
            for r in samples
        ):
            raise ValueError("one replay frame requires complete, consistent slot identities")
        ordered.append(
            {
                "timestamp": timestamp,
                "time_s": (datetime.fromisoformat(timestamp) - start).total_seconds(),
                "samples": samples,
            }
        )
    output = reserve(workspace, "camera_pv_energy_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "schema_version": 1,
            "plan": plan,
            "inputs": inputs,
            "threshold": threshold,
            "frames": ordered,
            "scenarios": resolved,
            "transform": assets["manifests"]["train"]["transform"],
            "onnx": assets["onnx"],
            "code": [reference(workspace, Path(p)) for p in CODE_PATHS],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    return output


def predict(workspace, protocol, private):
    import onnxruntime as ort

    assets = load_trained(workspace, Path(protocol["inputs"]["trained"]["path"]))
    if assets["onnx"] != protocol["onnx"]:
        raise ValueError("frozen energy model changed")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(workspace / assets["onnx"]["path"]),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    transform = from_dict(ImageTransform, protocol["transform"])
    cache = []
    for index, frame in enumerate(protocol["frames"]):
        rows = []
        for sample in frame["samples"]:
            path = from_dict(FileIdentity, sample["crop"]).verify(workspace, private=private)
            logits = [
                float(v)
                for v in session.run(None, {session.get_inputs()[0].name: transform.apply(path)})[
                    0
                ][0]
            ]
            if len(logits) != 2 or not all(math.isfinite(v) for v in logits):
                raise ValueError("finite binary logits required")
            maximum = max(logits)
            scores = [math.exp(v - maximum) for v in logits]
            free_score = scores[0] / sum(scores)
            rows.append(
                {
                    "slot_id": sample["slot_id"],
                    "label": sample["occupied"],
                    "prediction": 0 if free_score >= protocol["threshold"] else 1,
                    "free_score": free_score,
                    "logits": logits,
                    "crop": sample["crop"],
                }
            )
        cache.append(
            {
                "time_s": frame["time_s"],
                "timestamp": frame["timestamp"],
                "image": frame["samples"][0]["image"],
                "slots": rows,
            }
        )
        if (index + 1) % 100 == 0:
            print(f"Energy replay predictions: {index + 1}/{len(protocol['frames'])}", flush=True)
    return cache


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(workspace: Path, protocol_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    for ref in [*protocol["inputs"].values(), *protocol["code"]]:
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("frozen energy input/code hash mismatch")
    cache = predict(workspace, protocol, private)
    predictions = [
        PredictionFrame(f["time_s"], tuple(r["prediction"] for r in f["slots"]), f["image"]["path"])
        for f in cache
    ]
    truth = [EvaluationFrame(f["time_s"], tuple(r["label"] for r in f["slots"])) for f in cache]
    output = reserve(workspace, "camera_pv_energy", private)
    write_json(
        output / "predictions.json",
        {
            "frames": cache,
            "method": "offline inference cache; replay exposes only paid causal observations",
            "threshold": protocol["threshold"],
            "model": protocol["onnx"],
        },
    )
    files, summaries, plot_rows = ["predictions.json"], [], []
    for item in protocol["scenarios"]:
        spec = {
            key: from_dict(cls, item[key])
            for key, cls in (
                ("battery", BatterySpec),
                ("node", NodeBudget),
                ("pv", PVSpec),
                ("schedule", ScheduleSpec),
            )
        }
        result = simulate(**spec)
        replayed = replay(
            result["cycles"],
            predictions,
            truth,
            spec["schedule"],
            protocol["plan"]["days"] * 86400,
            spec["node"].slots,
        )
        folder = output / item["id"]
        folder.mkdir()
        write_csv(folder / "battery.csv", result.pop("trace"))
        write_csv(folder / "cycles.csv", result.pop("cycles"))
        # Plot reads the already written, bound trace; all energy values are estimates.
        plot_rows.append((item, folder / "battery.csv"))
        write_json(
            folder / "scenario.json",
            {"id": item["id"], "profile": item["profile"], **result, "replay": replayed},
        )
        summaries.append(
            {
                "id": item["id"],
                "profile": item["profile"],
                "spec": item,
                "energy": result["summary"],
                "replay": replayed["summary"],
            }
        )
        files.extend(
            f"{item['id']}/{name}" for name in ("battery.csv", "cycles.csv", "scenario.json")
        )
        print(f"Energy simulation: {item['id']} ({item['profile']})", flush=True)
    value = {
        "schema_version": 1,
        "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
        "scenarios": summaries,
        "source_frames": len(cache),
        "source_days": sorted({f["timestamp"][:10] for f in cache}),
        "source_slot_samples": sum(len(f["slots"]) for f in cache),
        "duration_days": protocol["plan"]["days"],
        "energy_j": None,
        "energy_estimate_j": None,
        "estimate_method": "per-scenario estimated energy only; see scenario.json, "
        "no summed alternatives",
        "limits": protocol["plan"]["interpretation"],
        "timestamp_basis": "source-local naive times; no geographic timezone "
        "or weather attribution",
        "device": capture_device_profile(),
        "provenance": capture_provenance(
            workspace, runtime_packages=("onnxruntime", "numpy", "Pillow", "matplotlib")
        ),
    }
    plot(plot_rows, output)
    write_json(output / "report.json", value)
    report(output, value)
    finish(output, ("report.json", "report.md", "battery.png", "battery.svg", *files))
    return output


def plot(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    profiles = list(dict.fromkeys(item["profile"] for item, _ in rows))
    figure, axes = plt.subplots(
        len(profiles), 1, figsize=(11, 3 * len(profiles)), sharex=True, squeeze=False
    )
    for axis, profile in zip(axes[:, 0], profiles):
        for item, path in rows:
            if item["profile"] != profile:
                continue
            with path.open(newline="", encoding="utf-8") as stream:
                trace = list(csv.DictReader(stream))
            axis.plot(
                [float(r["time_s"]) / 3600 for r in trace],
                [
                    100 * float(r["battery_estimate_wh"]) / item["battery"]["capacity_wh"]
                    for r in trace
                ],
                label=f"{item['battery']['capacity_wh']:g} Wh / {item['pv']['panel_w']:g} W",
                linewidth=1.5,
            )
        axis.set(title=profile, ylabel="Battery (%) [estimated]", ylim=(0, 105))
        reserve = next(
            item["battery"]["reserve_fraction"] * 100
            for item, _ in rows
            if item["profile"] == profile
        )
        axis.axhline(reserve, color="gray", linestyle="--", linewidth=0.8)
        axis.grid(alpha=0.25)
        axis.legend(ncol=4, fontsize=8)
    axes[-1, 0].set_xlabel("Hours from source-local start")
    interval = rows[0][0]["schedule"]["interval_s"]
    figure.suptitle(f"Fixed {interval}-second schedule: hypothetical budgets and synthetic PV")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output / "battery.png", dpi=140)
    figure.savefig(output / "battery.svg")
    plt.close(figure)


def report(output, value):
    spec = value["scenarios"][0]["spec"]
    schedule = spec["schedule"]
    node = from_dict(NodeBudget, spec["node"])
    cycle_j = sum(node.cycle_components().values())
    lines = [
        "# Fixed-schedule battery/PV simulation",
        "",
        "ALL ENERGY AND BATTERY VALUES ARE ESTIMATED. Hypothetical costs/profiles, "
        "not hardware sizing advice or weather measurements. No energy inferred from CPU timings.",
        "",
        f"Source: {value['source_frames']} real frames / {value['source_slot_samples']} "
        f"slot samples on {len(value['source_days'])} training days within a "
        f"{value['duration_days']}-day horizon. Original timestamps/gaps retained. "
        "Missing nights/days do not provide perception evidence.",
        "",
        f"Always scheduled: one complete {cycle_j:g} J cycle every {schedule['interval_s']} s, "
        f"including wake/capture/alignment/{node.slots} inferences/radio. "
        "Sleep and off draw charged separately. Whole cycle "
        "reserved above the battery reserve before any action; incomplete operations not modeled.",
        "",
        f"Latest causal frame, max age {schedule['max_source_age_s']} s; original source "
        f"time preserved. TTL {schedule['status_ttl_s']} s. Repeated frames do not become "
        "fresh captures. Conservative FP32 threshold frozen before replay.",
        "",
        "| Profile | Battery Wh | Panel W | Cycles completed/planned | Off h | Min battery Wh | "
        "Frame-label coverage | Conditional accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in value["scenarios"]:
        energy, replayed, spec = row["energy"], row["replay"], row["spec"]
        metrics = replayed["conditional_occupancy_metrics"]
        coverage = replayed["sampled_prediction_coverage"]
        accuracy = f"{metrics['accuracy']:.2%}" if metrics else "unavailable"
        lines.append(
            f"| {row['profile']} | {spec['battery']['capacity_wh']:g} | "
            f"{spec['pv']['panel_w']:g} | {energy['completed_cycles']}/"
            f"{energy['planned_cycles']} | {energy['off_seconds'] / 3600:.2f} | "
            f"{energy['min_estimate_wh']:.3f} | {coverage:.2%} | {accuracy} |"
        )
    lines.extend(
        [
            "",
            "![Estimated battery trajectories](battery.png)",
            "",
            "Per-scenario JSON: full configuration, bus ledger/losses/spill/balance check, "
            "source-age freshness, unknown coverage and conditional confusion matrix. "
            "CSV: minute battery trace and every scheduled cycle. predictions.json pins source "
            "crops, logits and frozen model/threshold. "
            "No ground truth interpolated between frames.",
            "",
            "Fewer predictions can raise conditional accuracy; always inspect unknown coverage. "
            "No detector, adaptive schedule, night classifier validation, physical alignment "
            "failures, cold/aging battery model or stochastic radio failures in this scope.",
            "",
            "Review this baseline before adaptation or hardware conclusions.",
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
        "--plan", type=Path, default=Path("applications/camera_pv/energy_plan.json")
    )
    command = sub.add_parser("run")
    command.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    output = (
        freeze(workspace, args.plan) if args.command == "freeze" else run(workspace, args.protocol)
    )
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
