"""Day-separated PUCPR packets/banks; test decoding requires frozen local cuts."""

from __future__ import annotations

import tarfile
from collections import defaultdict
from pathlib import Path

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import check_refs
from applications.camera_pv.official_data import camera_members, eligible_days, verify_archive
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank, pklot_bank, save_bank
from edge_ai.utils.provenance import capture_provenance


def select_days(catalog: dict, excluded: set[str]) -> dict[str, list[str]]:
    available = [
        d
        for d in eligible_days(catalog)
        if d not in excluded and catalog["days"][d]["frames"] >= 12
    ]
    if len(available) < 10:
        raise ValueError("insufficient uninspected PUCPR dates")
    roles = {"train": available[:3], "validation": [available[3]]}
    after = roles["validation"][-1]
    for role in ("calibration", "test"):
        chosen = []
        for weather in ("Sunny", "Rainy", "Cloudy"):
            candidates = [
                d
                for d in available
                if d > after
                and max(catalog["days"][d]["weather"], key=catalog["days"][d]["weather"].get)
                == weather
            ]
            if not candidates:
                raise ValueError("insufficient later weather-separated PUCPR dates")
            chosen.append(candidates[0])
        roles[role] = sorted(chosen)
        after = max(chosen)
    ordered = [d for days in roles.values() for d in days]
    if len(set(ordered)) != len(ordered) or set(ordered) & excluded:
        raise ValueError("local role dates overlap or include previously inspected data")
    return roles


def extract(workspace: Path, protocol: dict, protocol_path: Path) -> Path:
    archive, identity = verify_archive(workspace)
    if identity != protocol["archive"]:
        raise ValueError("official archive changed")
    wanted = {
        f[k]["member"]: f[k]["bytes"] for f in protocol["frames"] for k in ("image", "annotation")
    }
    output = reserve(workspace, "camera_pv_local_raw", False)
    saved = {}
    with tarfile.open(archive, "r|gz") as stream:
        for member, path, _ in camera_members(stream, "PUCPR"):
            if member.name not in wanted:
                continue
            if member.size != wanted.pop(member.name):
                raise ValueError("selected member size changed")
            target = output / Path(*path.parts[2:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as content:
                data = content.read(member.size + 1)
            if len(data) != member.size:
                raise ValueError("truncated local source")
            with target.open("xb") as destination:
                destination.write(data)
            saved[member.name] = reference(workspace, target)
            if not wanted:
                break
    if wanted:
        raise ValueError("selected local frames missing from archive")
    frames = [
        {k: f[k] for k in ("camera", "timestamp", "weather", "role", "slot_ids")}
        | {"image": saved[f["image"]["member"]], "annotation": saved[f["annotation"]["member"]]}
        for f in protocol["frames"]
    ]
    write_json(
        output / "manifest.json",
        {
            "frames": frames,
            "archive": identity,
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "scope": "Raw copies only; CAL/TEST labels and pixels remain undecoded until gates.",
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def replay_indices(rows: list[dict], count: int) -> list[int]:
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["role"] != "train" or row["camera"] == "PUCPR":
            raise ValueError("replay must be original non-PUCPR TRAIN only")
        groups[row["camera"], row["label"]].append(i)
    quotient, remainder = divmod(count, len(groups))
    selected = []
    for i, key in enumerate(sorted(groups)):
        n = quotient + (i < remainder)
        if n > len(groups[key]):
            raise ValueError("insufficient unique replay targets")
        if n:
            selected.extend(uniform(groups[key], n))
    return selected


def filtered_bank(
    workspace: Path, packet: dict, role: str, inputs: dict, forbidden: set[str]
) -> Path:
    raw = pklot_bank(workspace, packet["frames"], role, inputs)
    bank = load_bank(workspace, raw)
    keep, excluded = [], []
    for i, row in enumerate(bank.rows):
        if row["input_sha256"] in forbidden:
            excluded.append({**row, "reason": "cross-role exact normalized-input duplicate"})
        else:
            keep.append(i)
    if not keep:
        raise ValueError("no independent local targets remain")
    if not excluded:
        return raw

    def produce():
        for i in keep:
            yield bank.rows[i], bank.images[i]

    return save_bank(
        workspace,
        [bank.rows[i] for i in keep],
        produce,
        "camera_pv_local_" + role,
        {**inputs, "unfiltered": reference(workspace, raw / "bank.json")},
        exclusions=excluded,
    )


def prepare(workspace: Path, protocol_path: Path) -> Path:
    protocol, _ = read_document(workspace, protocol_path, "protocol.json")
    check_refs(workspace, [*protocol["inputs"].values(), *protocol["code"]], False)
    raw = extract(workspace, protocol, protocol_path)
    packet, _ = read_document(workspace, raw, "manifest.json")
    inputs = {
        "protocol": reference(workspace, protocol_path / "protocol.json"),
        "raw": reference(workspace, raw / "manifest.json"),
    }
    local_path = filtered_bank(workspace, packet, "train", inputs, set())
    local = load_bank(workspace, local_path)
    replay_path = Path(protocol["inputs"]["replay_train"]["path"]).parent
    replay = load_bank(workspace, replay_path)
    selected = replay_indices(replay.rows, len(local.rows))
    rows = [*local.rows, *[replay.rows[i] for i in selected]]

    def produce():
        for i, row in enumerate(local.rows):
            yield row, local.images[i]
        for i in selected:
            yield replay.rows[i], replay.images[i]

    mixture_path = save_bank(
        workspace,
        rows,
        produce,
        "camera_pv_local_mixture",
        {
            **inputs,
            "local_train": reference(workspace, local_path / "bank.json"),
            "replay_train": protocol["inputs"]["replay_train"],
            "replay_bank_indices": selected,
        },
    )
    mixture = load_bank(workspace, mixture_path)
    validation = filtered_bank(
        workspace, packet, "validation", inputs, {r["input_sha256"] for r in mixture.rows}
    )
    output = reserve(workspace, "camera_pv_local_banks", False)
    write_json(
        output / "banks.json",
        {
            **inputs,
            "train": reference(workspace, mixture_path / "bank.json"),
            "validation": reference(workspace, validation / "bank.json"),
            "local_training_targets": len(local.rows),
            "replay_training_targets": len(selected),
            "calibration_or_test_decoded": False,
        },
    )
    close(output)
    return output


def later_bank(
    workspace: Path,
    protocol: dict,
    banks_path: Path,
    role: str,
    trained_path: Path,
    decision_path: Path | None = None,
):
    if role not in ("calibration", "test"):
        raise ValueError("later bank role must be calibration or test")
    if role == "test" and decision_path is None:
        raise ValueError("test decoding requires completed local decisions")
    trained, _ = read_document(workspace, trained_path, "trained.json")
    banks, _ = read_document(workspace, banks_path, "banks.json")
    if (
        trained["banks"] != reference(workspace, banks_path / "banks.json")
        or trained.get("data_protocol", trained["protocol"]) != banks["protocol"]
        or banks["protocol"] != protocol["inputs"].get("data_protocol", trained["protocol"])
    ):
        raise ValueError("selected model/bank lineage mismatch")
    if trained["source_prepared"] != protocol["inputs"]["source_prepared"]:
        raise ValueError("local source model lineage mismatch")
    roles = ["train", "validation"]
    forbidden = set()
    for name in roles:
        bank = load_bank(workspace, Path(banks[name]["path"]).parent)
        forbidden.update(r["input_sha256"] for r in bank.rows)
    extra = {"trained": reference(workspace, trained_path / "trained.json")}
    if role == "test":
        if decision_path is None:
            raise ValueError("test decoding requires completed local decisions")
        decision, _ = read_document(workspace, decision_path, "decision.json")
        if decision["trained"] != extra["trained"] or decision["banks"] != reference(
            workspace, banks_path / "banks.json"
        ):
            raise ValueError("test gate decision lineage mismatch")
        for name in ("parent_local", "adapted_local"):
            if decision[name]["status"] not in (
                "calibration_constraints_met",
                "no_feasible_threshold",
            ):
                raise ValueError("local threshold selection is incomplete")
        calibration = load_bank(workspace, Path(decision["calibration_bank"]["path"]).parent)
        forbidden.update(r["input_sha256"] for r in calibration.rows)
        extra["decision"] = reference(workspace, decision_path / "decision.json")
    packet, _ = read_document(workspace, Path(banks["raw"]["path"]).parent, "manifest.json")
    if packet["protocol"] != banks["protocol"]:
        raise ValueError("raw packet belongs to another local protocol")
    return filtered_bank(
        workspace, packet, role, {"protocol": banks["protocol"], **extra}, forbidden
    )
