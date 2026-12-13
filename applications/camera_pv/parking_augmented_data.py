"""Whole-day expanded TRAIN frames and fresh public slot-proxy evaluation data."""

from __future__ import annotations

import json
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import (
    canonical_image_path,
    local_index,
    quantiles,
    read_annotations,
)
from applications.camera_pv.official_data import verify_archive
from applications.camera_pv.segmentation import SegmentationSpec, tile_boxes
from applications.camera_pv.segmentation_finetune import environment
from applications.camera_pv.segmentation_quality import SOURCE, region, truth
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

OLD = Path("artifacts/camera_pv_segmentation_finetune/20261211T210956884604Z_bec859c59c")
HARD = Path("artifacts/camera_pv_segmentation_hardening/20261211T221825402068Z_56dfdbaae7")
ASSESS = Path(
    "artifacts/camera_pv_segmentation_finetune_assessment/20261211T211400860492Z_fde4bdb7ab"
)
PLAN = Path("applications/camera_pv/parking_augmented_plan.json")


def materialize(w, frames, output):
    local = local_index(w)
    xmls = subprocess.run(
        ["rg", "--files", "data", "artifacts", "-g", "*.xml"],
        cwd=w,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    xml_index = {}
    for path in xmls:
        parts = Path(path).parts
        for i, part in enumerate(parts):
            if part in ("PUCPR", "UFPR04", "UFPR05") and len(parts[i:]) == 4:
                xml_index.setdefault(Path(*parts[i:]).as_posix(), Path(path))
    wanted = {}
    for f in frames:
        key = canonical_image_path(f["metadata"]["file_name"])
        if key in local:
            f["image"] = reference(w, sorted(local[key])[0])
        else:
            wanted["PKLot/PKLot/" + key] = (f, "image", key)
        if f["role"] != "train":
            xml_key = str(Path(key).with_suffix(".xml")).replace("\\", "/")
            if xml_key in xml_index:
                f["slot_xml"] = reference(w, xml_index[xml_key])
            else:
                wanted["PKLot/PKLot/" + xml_key] = (f, "slot_xml", xml_key)
    write_json(
        output / "requested.json",
        {
            "frames": [{k: f[k] for k in ("camera", "day", "role", "metadata")} for f in frames],
            "archive_members": list(wanted),
            "selection": "metadata only; before decoding TRAIN/VAL/TEST pixels",
        },
    )
    # Documented original PKLot directory typo; capture filename/date is correct.
    corrected = {}
    for member, value in wanted.items():
        physical = member.replace(
            "/PUCPR/Cloudy/2012-10-16/", "/PUCPR/Cloudy/2012-09-16/"
        )
        corrected[physical] = value
    wanted = corrected
    if wanted:
        archive, identity = verify_archive(w)
        print("EXTRACT", len(wanted), "cached original JPEG/XML files", flush=True)
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if member.name not in wanted:
                    continue
                f, kind, key = wanted.pop(member.name)
                if not member.isfile() or not 0 < member.size <= 10 * 1024**2:
                    raise ValueError("unexpected original frame member")
                path = output / "originals" / key
                path.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as content, path.open("xb") as dest:
                    dest.write(content.read())
                f[kind] = reference(w, path)
                if not wanted:
                    break
        if wanted:
            raise ValueError("requested original files missing")
        write_json(output / "archive.json", identity)


def prepare(w):
    import cv2
    import yaml

    environment(w)
    from ultralytics import YOLO

    plan = json.loads((w / PLAN).read_text())
    old, _ = read_document(w, OLD, "protocol.json")
    hard, _ = read_document(w, HARD, "protocol.json")
    quality, _ = read_document(w, Path(old["plan"]["source_quality"]), "protocol.json")
    assess, _ = read_document(w, ASSESS, "report.json")
    previous, _ = read_document(
        w, Path(assess["results"]["candidate"]["report"]["path"]).parent, "report.json"
    )
    previous_test, _ = read_document(w, Path(previous["protocol"]["path"]).parent, "protocol.json")
    pilot, _ = read_document(w, Path(quality["plan"]["model_protocol"]), "protocol.json")
    excluded = {
        (f["camera"], f["day"])
        for f in [*old["frames"], *hard["frames"], *quality["frames"], *previous_test["frames"]]
    }
    excluded |= {("UFPR05", f["timestamp"][:10]) for f in pilot["frames"]}
    train_days = {(f["camera"], f["day"]) for f in old["frames"] if f["role"] == "train"}
    source, _ = read_document(w, SOURCE, "source.json")
    frames = []
    for src in source["sources"]:
        camera = src["camera"]
        d = read_annotations(w / src["archive"]["path"])
        annotations = defaultdict(list)
        car_ids = {c["id"] for c in d["categories"] if c["name"].lower() == "car"}
        for ann in d["annotations"]:
            if ann["category_id"] in car_ids:
                annotations[ann["image_id"]].append(ann)
        by_day = defaultdict(list)
        for meta in d["images"]:
            by_day[canonical_image_path(meta["file_name"]).split("/")[2]].append(meta)
        fresh = quantiles(
            sorted(
                day
                for day, rows in by_day.items()
                if len(rows) >= 2 and (camera, day) not in excluded
            ),
            3,
        )
        for day in sorted(by_day):
            role = "train" if (camera, day) in train_days else "test" if day in fresh else None
            if role is None:
                continue
            count = min(6, len(by_day[day])) if role == "train" else 2
            for meta in quantiles(sorted(by_day[day], key=lambda m: m["file_name"]), count):
                frames.append(
                    {
                        "camera": camera,
                        "day": day,
                        "weather": canonical_image_path(meta["file_name"]).split("/")[1],
                        "role": role,
                        "metadata": meta,
                        "annotations": annotations[meta["id"]],
                    }
                )
    frames += [dict(f) for f in old["frames"] if f["role"] == "val"]
    roles = {
        r: {(f["camera"], f["day"]) for f in frames if f["role"] == r}
        for r in ("train", "val", "test")
    }
    assert (
        not roles["train"] & roles["val"]
        and not roles["train"] & roles["test"]
        and not roles["val"] & roles["test"]
    )
    assert not roles["test"] & excluded
    output = reserve(w, "camera_pv_parking_augmented", False)
    materialize(w, frames, output)
    work = w / "artifacts/camera_pv_segmentation_work" / output.name
    for role in ("train", "val"):
        for kind in ("images", "labels"):
            (work / kind / role).mkdir(parents=True, exist_ok=False)
    tiles = []
    for f in frames:
        if f["role"] == "test":
            continue
        meta = f["metadata"]
        image = cv2.imread(str(w / f["image"]["path"]))
        roi = region(meta)
        gt = truth(f, roi)
        boxes = quantiles(
            [
                t
                for t in tile_boxes(meta["width"], meta["height"], SegmentationSpec())
                if roi[t[1] : t[3], t[0] : t[2]].all()
            ],
            6,
        )
        for x, y, right, bottom in boxes:
            name = f"{f['camera']}_{meta['id']}_{x}_{y}"
            path = work / "images" / f["role"] / (name + ".png")
            label = work / "labels" / f["role"] / (name + ".txt")
            cv2.imwrite(str(path), image[y:bottom, x:right])
            lines = []
            for item in gt:
                a, b, c, e = item.box
                left, top, endx, endy = max(x, a), max(y, b), min(right, c), min(bottom, e)
                if left >= endx or top >= endy:
                    continue
                mask = item.mask[top - b : endy - b, left - a : endx - a].astype("uint8")
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if len(contour) >= 3:
                        coords = [
                            ((float(px) + left - x) / 320, (float(py) + top - y) / 320)
                            for px, py in contour[:, 0, :]
                        ]
                        lines.append("2 " + " ".join(f"{v:.8f}" for pair in coords for v in pair))
            label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tiles.append(
                {
                    "image": reference(w, path),
                    "label": reference(w, label),
                    "role": f["role"],
                    "source": f["image"],
                    "tile": [x, y, right, bottom],
                }
            )
    model = YOLO(str(w / plan["weights"]))
    data = work / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {"path": str(work), "train": "images/train", "val": "images/val", "names": model.names}
        ),
        encoding="utf-8",
    )
    recipe = {
        **old["plan"]["training"],
        "epochs": plan["epochs"],
        "lr0": 0.00005,
        "degrees": 3,
        "translate": 0.04,
        "scale": 0.1,
        "fliplr": 0.5,
        "hsv_v": 0.2,
    }
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "frames": frames,
            "tiles": tiles,
            "data": reference(w, data),
            "work": str(work),
            "weights": reference(w, Path(plan["weights"])),
            "training": recipe,
            "inputs": [
                reference(w, PLAN),
                reference(w, OLD / "protocol.json"),
                reference(w, HARD / "protocol.json"),
                *[src["archive"] for src in source["sources"]],
            ],
            "code": [
                reference(w, Path(p))
                for p in (
                    "applications/camera_pv/parking_augmented_data.py",
                    "applications/camera_pv/parking_augmented_train.py",
                )
            ],
            "provenance": capture_provenance(w, runtime_packages=("torch", "ultralytics")),
        },
    )
    finish(output, tuple(str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()))
    print(
        "PREPARED",
        output,
        len([f for f in frames if f["role"] == "train"]),
        "TRAIN frames",
        flush=True,
    )
    return output


if __name__ == "__main__":
    prepare(Path.cwd().resolve())
