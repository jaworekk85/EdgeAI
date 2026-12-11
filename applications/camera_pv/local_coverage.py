"""Frozen-policy PUCPR check on new weekdays; selection uses metadata only."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.local_adaptation import require_local_decision
from applications.camera_pv.local_adaptation_data import extract, filtered_bank
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.mobilenet_int8 import load, require_paired
from applications.camera_pv.multiview import grouped_metrics, meets_rule
from applications.camera_pv.official_data import eligible_days, verify_archive
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
from applications.camera_pv.transfer_study import predictions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance

WEATHERS = ("Sunny", "Rainy", "Cloudy")


def select_frames(catalog: dict, excluded: set[str], after: str, plan: dict) -> list[dict]:
    eligible = set(eligible_days(catalog)) - excluded
    selected, used = [], set()
    for weather in WEATHERS:
        candidates = {}
        for day in sorted(eligible):
            if day <= after or date.fromisoformat(day).weekday() >= 5 or day in used:
                continue
            frames = sorted(
                (
                    f
                    for f in catalog["frames"]
                    if f["day"] == day
                    and f["weather"] == weather
                    and plan["start_hour"] <= int(f["timestamp"][11:13]) < plan["end_hour"]
                ),
                key=lambda f: f["timestamp"],
            )
            if len(frames) >= plan["frames_per_day"]:
                candidates[day] = frames
        days = list(candidates)[: plan["days_per_weather"]]
        if len(days) != plan["days_per_weather"]:
            raise ValueError(f"insufficient fresh weekday/daytime dates for {weather}")
        used.update(days)
        for day in days:
            selected.extend(
                {**f, "camera": "PUCPR", "role": "test", "slot_ids": None}
                for f in uniform(candidates[day], plan["frames_per_day"])
            )
    return sorted(selected, key=lambda f: f["timestamp"])


def freeze(workspace: Path, plan_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    if any(
        plan[k] != v
        for k, v in dict(
            days_per_weather=2,
            frames_per_day=12,
            start_hour=10,
            end_hour=16,
            minimum_class_targets_per_weather=200,
            minimum_occupied_fraction_per_weather=0.2,
            training_threads=2,
            preferred_cpu_affinity=[4, 6],
            minimum_available_gib=4,
            seed=7,
        ).items()
    ):
        raise ValueError("coverage check differs from its fixed evaluation-only scope")
    parent_path = Path(plan["parent_protocol"])
    parent = load(workspace, parent_path)
    trained, _ = read_document(workspace, Path(plan["trained"]), "trained.json")
    decision, _ = read_document(workspace, Path(plan["decision"]), "decision.json")
    parent_ref = reference(workspace, parent_path / "protocol.json")
    trained_ref = reference(workspace, Path(plan["trained"]) / "trained.json")
    if trained["protocol"] != parent_ref:
        raise ValueError("local trained model belongs to another protocol")
    require_local_decision(decision, parent, parent_ref, trained_ref, trained["banks"])
    source, _ = read_document(
        workspace, Path(parent["inputs"]["source_prepared"]["path"]).parent, "prepared.json"
    )
    excluded = set(parent["excluded_prior_days"]) | {
        d for dates in parent["roles"].values() for d in dates
    }
    prior = []
    for path in sorted((workspace / "artifacts").glob("camera_pv*/*/bank.json")):
        bank = json.loads(path.read_text(encoding="utf-8"))
        excluded.update(r["timestamp"][:10] for r in bank["rows"] if r["camera"] == "PUCPR")
        prior.append(reference(workspace, path))
    catalog_ref = reference(workspace, Path(plan["catalog"]))
    catalog = json.loads((workspace / catalog_ref["path"]).read_text(encoding="utf-8"))
    _, archive = verify_archive(workspace)
    if catalog["camera"] != "PUCPR" or catalog["archive"] != archive:
        raise ValueError("coverage catalog/archive mismatch")
    after = max(parent["roles"]["test"])
    frames = select_frames(catalog, excluded, after, plan)
    output = reserve(workspace, "camera_pv_local_coverage_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": {
                "plan": plan_ref,
                "parent": parent_ref,
                "trained": trained_ref,
                "decision": reference(workspace, Path(plan["decision"]) / "decision.json"),
                "source_prepared": parent["inputs"]["source_prepared"],
                "catalog": catalog_ref,
                **{f"prior_bank_{i}": ref for i, ref in enumerate(prior)},
            },
            "frames": frames,
            "archive": archive,
            "excluded_prior_days": sorted(excluded),
            "after": after,
            "rule": parent["rule"],
            "models": {"parent": source["onnx"], "adapted": trained["onnx"]},
            "policies": {
                "parent_global": {"model": "parent", "cut": decision["parent_global_cut"]},
                "parent_local": {"model": "parent", "cut": decision["parent_local"]["threshold"]},
                "adapted_local": {
                    "model": "adapted",
                    "cut": decision["adapted_local"]["threshold"],
                },
            },
            "code": [*parent["code"], reference(workspace, Path(__file__))],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    print("Frozen coverage days", sorted({f["day"] for f in frames}), flush=True)
    return output


def require_frozen_policies(
    protocol: dict, parent: dict, trained: dict, decision: dict, source: dict
) -> None:
    expected = {
        "parent_global": {"model": "parent", "cut": decision["parent_global_cut"]},
        "parent_local": {"model": "parent", "cut": decision["parent_local"]["threshold"]},
        "adapted_local": {"model": "adapted", "cut": decision["adapted_local"]["threshold"]},
    }
    if (
        protocol["policies"] != expected
        or protocol["rule"] != parent["rule"]
        or protocol["models"] != {"parent": source["onnx"], "adapted": trained["onnx"]}
    ):
        raise ValueError("coverage check must retain the frozen models, cuts and rule")


def class_coverage(rows: list[dict], plan: dict) -> dict:
    counts = {}
    for weather in WEATHERS:
        subset = [r for r in rows if r["weather"] == weather]
        free = sum(r["label"] == 0 for r in subset)
        occupied = sum(r["label"] == 1 for r in subset)
        fraction = occupied / len(subset) if subset else 0.0
        counts[weather] = {
            "free": free,
            "occupied": occupied,
            "occupied_fraction": fraction,
            "adequate": min(free, occupied) >= plan["minimum_class_targets_per_weather"]
            and fraction >= plan["minimum_occupied_fraction_per_weather"],
        }
    return counts


def run(workspace: Path, protocol_path: Path) -> Path:
    protocol = load(workspace, protocol_path)
    refs = protocol["inputs"]
    parent = load(workspace, Path(refs["parent"]["path"]).parent)
    trained, _ = read_document(workspace, Path(refs["trained"]["path"]).parent, "trained.json")
    decision, _ = read_document(workspace, Path(refs["decision"]["path"]).parent, "decision.json")
    source, _ = read_document(
        workspace, Path(refs["source_prepared"]["path"]).parent, "prepared.json"
    )
    if (
        refs["source_prepared"] != parent["inputs"]["source_prepared"]
        or trained["protocol"] != refs["parent"]
    ):
        raise ValueError("coverage source/model lineage changed")
    require_local_decision(decision, parent, refs["parent"], refs["trained"], trained["banks"])
    require_frozen_policies(protocol, parent, trained, decision, source)
    # Validate both immutable models before any new image/label decoding.
    for model in protocol["models"].values():
        if sha256_file(workspace / model["path"]) != model["sha256"]:
            raise ValueError("coverage model changed")
    resources = configure_cpu(protocol["plan"])
    forbidden = set()
    for key, ref in refs.items():
        if key.startswith("prior_bank_"):
            bank = json.loads((workspace / ref["path"]).read_text(encoding="utf-8"))
            forbidden.update(r["input_sha256"] for r in bank["rows"])
    raw = extract(workspace, protocol, protocol_path)
    packet, _ = read_document(workspace, raw, "manifest.json")
    bank_path = filtered_bank(
        workspace,
        packet,
        "test",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "raw": reference(workspace, raw / "manifest.json"),
        },
        forbidden,
    )
    bank = load_bank(workspace, bank_path)
    frame_map = {f["timestamp"]: f for f in protocol["frames"]}
    if any(
        r["role"] != "test" or r["camera"] != "PUCPR" or r["timestamp"] not in frame_map
        for r in bank.rows
    ):
        raise ValueError("coverage bank escaped the frozen test selection")
    rows = {
        name: [
            {**r, "weather": frame_map[r["timestamp"]]["weather"]}
            for r in predictions(workspace, model, bank)
        ]
        for name, model in protocol["models"].items()
    }
    require_paired(rows["parent"], rows["adapted"])
    metrics = {}
    for group, key, values in (
        ("pooled", None, ["PUCPR"]),
        ("by_weather", "weather", WEATHERS),
        ("by_day", "day", sorted({f["day"] for f in protocol["frames"]})),
    ):
        metrics[group] = {}
        for value in values:
            policies = {}
            for name, policy in protocol["policies"].items():
                rs = [
                    r
                    for r in rows[policy["model"]]
                    if key is None or (r["timestamp"][:10] if key == "day" else r[key]) == value
                ]
                m = grouped_metrics(rs, policy["cut"]).get("PUCPR")
                policies[name] = {
                    "metrics": m,
                    "passes": m is not None
                    and m["threshold"] is not None
                    and meets_rule(m["threshold"], protocol["rule"]),
                }
            metrics[group][value] = policies
    coverage = class_coverage(rows["parent"], protocol["plan"])
    output = reserve(workspace, "camera_pv_local_coverage", False)
    write_json(output / "predictions.json", rows)
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "bank": reference(workspace, bank_path / "bank.json"),
            "models": protocol["models"],
            "policies": protocol["policies"],
            "metrics": metrics,
            "class_coverage": coverage,
            "coverage_adequate": all(v["adequate"] for v in coverage.values()),
            "days": sorted({f["day"] for f in protocol["frames"]}),
            "full_frames": len(protocol["frames"]),
            "targets": len(bank.rows),
            "historical_input_overlap": len(forbidden & {r["input_sha256"] for r in bank.rows}),
            "no_training_or_threshold_fitting": True,
            "scope": protocol["plan"]["scope"],
            "resources": resources,
            "energy_j": None,
            "energy_estimate_j": None,
            "provenance": capture_provenance(workspace),
        },
    )
    lines = [
        "# PUCPR weekday coverage check",
        "",
        protocol["plan"]["scope"],
        "",
        "| Group | Policy | False-free risk | Free recall | Pass |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for group in ("pooled", "by_weather", "by_day"):
        for value, policies in metrics[group].items():
            for name, entry in policies.items():
                t = None if entry["metrics"] is None else entry["metrics"]["threshold"]
                risk = None if t is None else t["error_fraction_among_predicted_free"]
                recall = None if t is None else t["recall_free"]
                lines.append(f"| {value} | {name} | {risk} | {recall} | {entry['passes']} |")
    lines += [
        "",
        "Actual class coverage: " + json.dumps(coverage),
        "",
        "72 correlated full frames/6 target-site days, weekday/daytime only. "
        "No independent-crop uncertainty or all-hours/field-readiness claim. "
        "All frozen days retained, including any deficient/failing groups. "
        "No new model or cut selection; no hardware energy measured.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/local_coverage_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    result = (
        freeze(workspace, args.plan) if args.command == "freeze" else run(workspace, args.protocol)
    )
    print(result.relative_to(workspace).as_posix(), flush=True)
