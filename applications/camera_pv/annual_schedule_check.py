"""Full-year energy check of the already frozen sampling policies; no annual image labels."""

import argparse
import csv
from itertools import product
from pathlib import Path

from applications.camera_pv.energy_pilot import write_csv
from applications.camera_pv.energy_sim import BatterySpec, NodeBudget
from applications.camera_pv.energy_study import SamplingPolicy, simulate_hourly
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict


def run(workspace: Path, previous: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    schedules, private = read_document(workspace, previous, "report.json")
    if schedules["stage"] != "schedules":
        raise ValueError("annual check follows the completed schedule comparison")
    protocol, _ = read_document(
        workspace, Path(schedules["protocol"]["path"]).parent, "protocol.json"
    )
    for ref in [*protocol["inputs"].values(), *protocol["code"]]:
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("annual check input/code changed")
    with (workspace / protocol["inputs"]["pv_hourly"]["path"]).open(
        encoding="utf-8", newline=""
    ) as stream:
        powers = [float(r["modeled_w_per_wp"]) for r in csv.DictReader(stream)]
    output = reserve(workspace, "camera_pv_schedules_annual", private)
    write_json(
        output / "protocol.json",
        {
            "previous": reference(workspace, previous / "report.json", private=private),
            "source_protocol": schedules["protocol"],
            "code": reference(workspace, Path("applications/camera_pv/annual_schedule_check.py")),
            "scope": "Full-year extension after the short comparison; identical registered "
            "policies and budgets, no parameter fitting or annual perception ground truth.",
        },
    )
    plan, base = protocol["plan"], protocol["base_plan"]
    policies = [(f"fixed_{n}", SamplingPolicy(n)) for n in plan["fixed_intervals_s"]]
    policies.append(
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
    rows, files = [], []
    for capacity, panel, (name, policy) in product(
        base["battery_capacities_wh"], base["panel_powers_w"], policies
    ):
        battery = from_dict(BatterySpec, {**base["battery"], "capacity_wh": capacity})
        result = simulate_hourly(
            battery, from_dict(NodeBudget, base["node"]), powers, panel, policy
        )
        identifier = f"case_{len(rows):02d}"
        folder = output / identifier
        folder.mkdir()
        write_csv(folder / "hourly.csv", result.pop("trace"))
        result.pop("cycles")
        write_json(folder / "scenario.json", result)
        rows.append(
            {"battery_wh": capacity, "panel_w": panel, "policy": name, "energy": result["summary"]}
        )
        files.extend((identifier + "/hourly.csv", identifier + "/scenario.json"))
    write_json(
        output / "report.json",
        {
            "cases": rows,
            "energy_j": None,
            "quality_metrics": None,
            "provenance": capture_provenance(workspace),
        },
    )
    lines = [
        "# Full-year energy extension: unchanged sampling policies",
        "",
        "Annual energy only, no annual perception quality claim. All budgets remain estimates.",
        "",
        "| Battery Wh | Panel W | Policy | Completed/planned | Off h |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        e = row["energy"]
        lines.append(
            f"| {row['battery_wh']} | {row['panel_w']} | {row['policy']} | "
            f"{e['completed_cycles']}/{e['planned_cycles']} | {e['off_seconds'] / 3600:.2f} |"
        )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    finish(output, ("protocol.json", "report.json", "report.md", *files))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    print(run(Path.cwd(), args.previous).relative_to(Path.cwd()).as_posix(), flush=True)
