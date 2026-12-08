"""Bounded CNRPark-EXT expansion, with official day roles and no test decoding."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import check_refs
from applications.camera_pv.official_data import eligible_days
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank, save_bank
from applications.camera_pv.transfer_study import load
from edge_ai.utils.provenance import capture_provenance

PREFIX = "splits/CNRPark-EXT/"
# Four labels appeared in a 250-byte format preview of the authors' mixed list.
# No pixels/scores were inspected. Exclude these exact targets from final testing.
PREVIEWED = [
    "RAINY/2016-02-12/camera7/R_2016-02-12_12.25_C07_275.jpg",
    "SUNNY/2016-01-15/camera7/S_2016-01-15_09.41_C07_284.jpg",
    "OVERCAST/2015-12-03/camera1/O_2015-12-03_16.41_C01_224.jpg",
    "OVERCAST/2015-12-19/camera1/O_2015-12-19_13.18_C01_265.jpg",
]
PATTERN = re.compile(
    r"(SUNNY|OVERCAST|RAINY)/(\d{4}-\d{2}-\d{2})/camera([1-9])/"
    r"[SOR]_(\d{4}-\d{2}-\d{2})_(\d{2})\.(\d{2})_C(\d{2})_(\d+)\.jpg"
)


def checked_zip(path: Path):
    """Validate the entire directory; no extraction and no decoding of image bytes."""
    stream = zipfile.ZipFile(path)
    names, total = set(), 0
    try:
        for info in stream.infolist():
            name = PurePosixPath(info.filename)
            total += info.file_size
            if (
                info.filename in names
                or name.is_absolute()
                or ".." in name.parts
                or "\\" in info.filename
                or ":" in info.filename
                or ((info.external_attr >> 16) & 0o170000) == 0o120000
                or total > 2 * 1024**3
                or info.file_size > 64 * 1024**2
            ):
                raise ValueError("unsafe/oversized dataset ZIP")
            names.add(info.filename)
        return stream
    except Exception:
        stream.close()
        raise


def days(stream, split):
    values = stream.read(PREFIX + split + "_days.txt").decode("ascii").split()
    if (
        not values
        or len(set(values)) != len(values)
        or any(not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) for d in values)
    ):
        raise ValueError("invalid official day list")
    return sorted(values)


def patch_identity(name: str):
    found = PATTERN.fullmatch(name)
    if not found:
        raise ValueError("invalid CNR patch identity")
    weather, day, camera, date, hour, minute, cam, slot = found.groups()
    if day != date or int(camera) != int(cam) or int(hour) > 23 or int(minute) > 59:
        raise ValueError("CNR path and capture identity disagree")
    return dict(
        camera="CNR" + cam,
        timestamp=f"{day}T{hour}:{minute}:00",
        slot_id=int(slot),
        weather=weather,
        day=day,
        patch=name,
    )


def selection(stream, split, allowed_days, budget=None, *, test_unlocked=False):
    if split not in ("train", "val", "test") or (split == "test" and not test_unlocked):
        raise ValueError("test labels require completed three-stage assessment gate")
    rows = []
    role = {"train": "train", "val": "calibration", "test": "test"}[split]
    for line in stream.read(PREFIX + split + ".txt").decode("ascii").splitlines():
        name, label = line.rsplit(" ", 1)
        row = patch_identity(name)
        if label not in ("0", "1") or row["day"] not in allowed_days:
            raise ValueError("official label/day boundary changed")
        rows.append(
            {
                **row,
                "label": int(label),
                "role": role,
                "source_split": split,
                "geometry": "author rectangular patch up to 150x150; no ground-polygon mask",
            }
        )
    if len({r["patch"] for r in rows}) != len(rows):
        raise ValueError("duplicate official patch")
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["patch"]):
        groups[row["day"], row["camera"]].append(row)
    if budget is None or budget >= len(rows):
        return [r for key in sorted(groups) for r in groups[key]]
    if budget < len(groups):
        raise ValueError("budget cannot cover every day/camera group")
    sizes = dict.fromkeys(groups, 0)
    remaining = budget
    while remaining:
        for key in sorted(groups):
            if sizes[key] < len(groups[key]) and remaining:
                sizes[key] += 1
                remaining -= 1
    return [r for key in sorted(groups) for r in uniform(groups[key], sizes[key])]


def freeze(workspace: Path, parent_path: Path, banks_path: Path):
    parent, private = load(workspace, parent_path)
    if private:
        raise ValueError("public expansion must not consume private sources")
    inputs = {
        "parent": reference(workspace, parent_path / "protocol.json"),
        "banks": reference(workspace, banks_path / "banks.json"),
    }
    for key, filename in (("cnr_ext", "CNR-EXT-Patches-150x150.zip"), ("cnr_splits", "splits.zip")):
        root = Path("data/camera_pv_transfer_assets") / key
        read_document(workspace, root, "source.json")
        inputs[key] = reference(workspace, root / filename)
        inputs[key + "_source"] = reference(workspace, root / "source.json")
    with checked_zip(workspace / inputs["cnr_splits"]["path"]) as stream:
        roles = {s: days(stream, s) for s in ("train", "val", "test")}
    if any(
        set(roles[a]) & set(roles[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("official days overlap across roles")
    prior, _ = read_document(
        workspace, Path(parent["inputs"]["previous_protocol"]["path"]).parent, "protocol.json"
    )
    blocked = sorted(set(prior["excluded_prior_pucpr_days"]) | set(prior["fresh_days"]))
    if len(blocked) != 9:
        raise ValueError("all nine previously inspected PUCPR days must be excluded")
    catalog_path = Path("data/pklot_official/catalog_PUCPR_v1.json")
    import json

    catalog = json.loads((workspace / catalog_path).read_text(encoding="utf-8"))
    inputs["catalog"] = reference(workspace, catalog_path)
    available = [
        d for d in eligible_days(catalog) if d not in blocked and catalog["days"][d]["frames"] >= 24
    ]
    if len(available) < 3:
        raise ValueError("insufficient fresh PUCPR days")
    fresh_days = uniform(available, 3)
    frames = [
        {**f, "camera": "PUCPR", "role": "test", "slot_ids": None}
        for day in fresh_days
        for f in uniform([f for f in catalog["frames"] if f["day"] == day], 12)
    ]
    output = reserve(workspace, "camera_pv_transfer_expansion_protocol", False)
    write_json(
        output / "expansion.json",
        {
            "inputs": inputs,
            "official_days": roles,
            "max_cnr_train": 24000,
            "sampling": "uniform day/camera quotas without label balancing; all selected new "
            "rows once; cycle prior 16685-entry training sampler to equal new count",
            "checkpoint": "unchanged UFPR validation; CNR official val used only for calibration",
            "fresh_days": fresh_days,
            "excluded_prior_pucpr_days": blocked,
            "fresh_frames": frames,
            "pklot_archive": catalog["archive"],
            "test_budget": 12000,
            "previewed_labels_excluded_from_test": PREVIEWED,
            "scope": "ACPDS inaccessible (all four author URLs HTTP403). CNR-EXT adds one "
            "parking site/nine cameras; test is new days of known sites after expansion. "
            "Stage1->2 changes both data and additional optimization, not a causal "
            "ablation. Stage1 calibration has two cameras; stages2/3 eleven. "
            "No test images or scores decoded; four mixed-list label preview targets "
            "are explicitly excluded from final test. No test tuning.",
            "license": {"name": "ODbL 1.0", "source": "https://cnrpark.it/"},
            "code": [reference(workspace, Path(__file__).relative_to(workspace))],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def load_expansion(workspace, path):
    plan, private = read_document(workspace, path, "expansion.json")
    check_refs(workspace, [*plan["inputs"].values(), *plan["code"]], private)
    load(workspace, Path(plan["inputs"]["parent"]["path"]).parent)
    return plan


def patch_pixels(raw):
    import numpy as np
    from PIL import Image

    from edge_ai.datasets.classification import ImageTransform

    transform = ImageTransform(size=(96, 96), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    with Image.open(io.BytesIO(raw)) as image:
        # Border patches in the official archive retain their clipped dimensions.
        if not (0 < min(image.size) <= max(image.size) == 150):
            raise ValueError("unexpected author patch dimensions")
        size = image.size
        value = transform.apply_image(image.convert("RGB"))[0]
    return np.rint(value * 255).astype(np.uint8), size


def cnr_bank(workspace, plan, split, *, test_unlocked=False, forbidden_hashes=()):
    with checked_zip(workspace / plan["inputs"]["cnr_splits"]["path"]) as stream:
        rows = selection(
            stream,
            split,
            plan["official_days"][split],
            plan["max_cnr_train"]
            if split == "train"
            else plan["test_budget"]
            if split == "test"
            else None,
            test_unlocked=test_unlocked,
        )
    banned, excluded, accepted = set(forbidden_hashes), [], []
    # Hash selected raw bytes before image decoding; omit cross-role duplicates.
    with checked_zip(workspace / plan["inputs"]["cnr_ext"]["path"]) as stream:
        for row in rows:
            raw = stream.read("PATCHES/" + row["patch"])
            digest = hashlib.sha256(raw).hexdigest()
            if digest in banned or (split == "test" and row["patch"] in PREVIEWED):
                excluded.append({**row, "reason": "cross-role exact source duplicate or preview"})
            else:
                accepted.append({**row, "source_sha256": digest})

    def produce():
        with checked_zip(workspace / plan["inputs"]["cnr_ext"]["path"]) as stream:
            for row in accepted:
                raw = stream.read("PATCHES/" + row["patch"])
                if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
                    raise ValueError("CNR source changed between hashing and decoding")
                pixels, size = patch_pixels(raw)
                yield {**row, "source_dimensions": size}, pixels

    return save_bank(
        workspace, accepted, produce, "camera_pv_cnr_" + split, plan["inputs"], exclusions=excluded
    )


def expand(workspace, path):
    plan = load_expansion(workspace, path)
    base, _ = read_document(workspace, Path(plan["inputs"]["banks"]["path"]).parent, "banks.json")
    new_train = cnr_bank(workspace, plan, "train")
    added_train = load_bank(workspace, new_train)
    new_cal = cnr_bank(
        workspace, plan, "val", forbidden_hashes={r["source_sha256"] for r in added_train.rows}
    )
    refs = {"expansion": reference(workspace, path / "expansion.json")}
    joined = {}
    for role, extra in (("train", new_train), ("calibration", new_cal)):
        old_path = Path(base["banks"][role]["path"]).parent
        old, new = load_bank(workspace, old_path), load_bank(workspace, extra)
        rows = old.rows + new.rows

        def produce(old=old, new=new):
            for bank in (old, new):
                for i, row in enumerate(bank.rows):
                    yield row, bank.images[i]

        joined[role] = save_bank(
            workspace,
            rows,
            produce,
            "camera_pv_transfer_expanded_" + role,
            {
                **refs,
                "old": base["banks"][role],
                "added": reference(workspace, extra / "bank.json"),
            },
        )
    old_count = len(load_bank(workspace, Path(base["banks"]["train"]["path"]).parent).rows)
    new_count = len(added_train.rows)
    old_epoch = base["epoch_bank_indices"]
    indices = [old_epoch[i % len(old_epoch)] for i in range(new_count)]
    indices += list(range(old_count, old_count + new_count))
    output = reserve(workspace, "camera_pv_transfer_expanded_banks", False)
    write_json(
        output / "banks.json",
        {
            "protocol": base["protocol"],
            "expanded": True,
            **refs,
            "banks": {
                "validation": base["banks"]["validation"],
                **{r: reference(workspace, p / "bank.json") for r, p in joined.items()},
            },
            "epoch_bank_indices": indices,
            "test_decoded": False,
            "new_training_targets": new_count,
            "original_training_targets": old_count,
            "epoch_source_counts": {"original": new_count, "CNR": new_count},
        },
    )
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "prepare"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--banks", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.protocol, args.banks)
        if args.command == "freeze"
        else expand(Path.cwd(), args.protocol)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
