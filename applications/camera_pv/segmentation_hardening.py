"""One TRAIN-only hard-example replay fit and a fresh whole-day comparison."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import (
    canonical_image_path,
    local_index,
    quantiles,
    read_annotations,
)
from applications.camera_pv.segmentation import SegmentationSpec
from applications.camera_pv.segmentation_finetune import environment, train
from applications.camera_pv.segmentation_pilot import predict
from applications.camera_pv.segmentation_quality import CODE, SOURCE, metrics, run, truth
from applications.camera_pv.segmentation_refinements import PLAN, evaluate_saved
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

PREVIOUS = Path("artifacts/camera_pv_segmentation_finetune/20261211T210956884604Z_bec859c59c")
ASSESSMENT = Path(
    "artifacts/camera_pv_segmentation_finetune_assessment/20261211T211400860492Z_fde4bdb7ab"
)
REFINEMENT = Path(
    "artifacts/camera_pv_segmentation_refinement_selection/20261211T221021304095Z_88c777acff"
)


def fresh_frames(w, previous):
    import tarfile

    from applications.camera_pv.official_data import verify_archive

    prior, _ = read_document(w, Path(previous["plan"]["source_quality"]), "protocol.json")
    assessed, _ = read_document(w, ASSESSMENT, "report.json")
    old_report, _ = read_document(
        w, Path(assessed["results"]["candidate"]["report"]["path"]).parent, "report.json"
    )
    old_test, _ = read_document(w, Path(old_report["protocol"]["path"]).parent, "protocol.json")
    pilot, _ = read_document(w, Path(prior["plan"]["model_protocol"]), "protocol.json")
    excluded = {
        (f["camera"], f["day"])
        for f in [*previous["frames"], *prior["frames"], *old_test["frames"]]
    }
    excluded |= {("UFPR05", f["timestamp"][:10]) for f in pilot["frames"]}
    sources, _ = read_document(w, SOURCE, "source.json")
    local = local_index(w)
    output = []
    for source in sources["sources"]:
        camera = source["camera"]
        doc = read_annotations(w / source["archive"]["path"])
        car_ids = {c["id"] for c in doc["categories"] if c["name"].lower() == "car"}
        for weather in ("Sunny", "Cloudy", "Rainy"):
            by_day = defaultdict(list)
            for meta in doc["images"]:
                key = canonical_image_path(meta["file_name"])
                _, kind, day, _ = key.split("/")
                if key in local and kind == weather and (camera, day) not in excluded:
                    by_day[day].append(meta)
            eligible = sorted(d for d in by_day if len(by_day[d]) >= 2)
            if not eligible:
                # Expand raw copies only from the already cached, verified public archive.
                by_day.clear()
                for meta in doc["images"]:
                    key = canonical_image_path(meta["file_name"])
                    _, kind, day, _ = key.split("/")
                    if kind == weather and (camera, day) not in excluded:
                        by_day[day].append(meta)
                eligible = sorted(d for d in by_day if len(by_day[d]) >= 2)
            requested_weather = weather
            if not eligible:
                # Some weather strata have no unexposed annotated dates left.
                # Keep camera/day independence; record the actual substitute weather.
                by_day.clear()
                for meta in doc["images"]:
                    key = canonical_image_path(meta["file_name"])
                    _, kind, day, _ = key.split("/")
                    if (camera, day) not in excluded:
                        by_day[day].append(meta)
                eligible = sorted(d for d in by_day if len(by_day[d]) >= 2)
            day = quantiles(eligible, 1)[0]
            excluded.add((camera, day))
            for meta in quantiles(sorted(by_day[day], key=lambda m: m["file_name"]), 2):
                output.append(
                    {
                        "camera": camera,
                        "weather": canonical_image_path(meta["file_name"]).split("/")[1],
                        "requested_weather": requested_weather,
                        "day": day,
                        "role": "test",
                        "metadata": meta,
                        "image": (
                            reference(w, sorted(local[canonical_image_path(meta["file_name"])])[0])
                            if canonical_image_path(meta["file_name"]) in local
                            else None
                        ),
                        "annotations": [
                            a
                            for a in doc["annotations"]
                            if a["image_id"] == meta["id"] and a["category_id"] in car_ids
                        ],
                    }
                )
    missing = [f for f in output if f["image"] is None]
    if missing:
        raw = reserve(w, "camera_pv_segmentation_fresh_raw", False)
        archive, identity = verify_archive(w)
        write_json(
            raw / "requested.json",
            {
                "frames": [f["metadata"] for f in missing],
                "archive": identity,
                "selection": "metadata only, before pixel decode/mining",
            },
        )
        wanted = {
            "PKLot/PKLot/" + canonical_image_path(f["metadata"]["file_name"]): f for f in missing
        }
        print("EXTRACT FRESH", len(wanted), "raw JPEGs from cached archive", flush=True)
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if member.name not in wanted:
                    continue
                if not member.isfile() or not 0 < member.size <= 10 * 1024**2:
                    raise ValueError("unexpected raw JPEG member")
                frame = wanted.pop(member.name)
                destination = raw / canonical_image_path(frame["metadata"]["file_name"])
                destination.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as content, destination.open("xb") as target:
                    target.write(content.read())
                frame["image"] = reference(w, destination)
                if not wanted:
                    break
        if wanted:
            raise ValueError("requested fresh JPEGs absent from cached archive")
        write_json(
            raw / "source.json",
            {
                "requested": reference(w, raw / "requested.json"),
                "images": [f["image"] for f in missing],
                "archive": identity,
            },
        )
        finish(
            raw,
            (
                "requested.json",
                "source.json",
                *[str(Path(f["image"]["path"]).relative_to(raw.relative_to(w))) for f in missing],
            ),
        )
    assert len(output) == 18
    return output


def prepare(w):
    import cv2
    import numpy as np
    import yaml

    environment(w)
    from ultralytics import YOLO

    previous, _ = read_document(w, PREVIOUS, "protocol.json")
    plan = json.loads((w / PLAN).read_text())
    fresh = fresh_frames(w, previous)
    output = reserve(w, "camera_pv_segmentation_hardening", False)
    write_json(
        output / "heldout.json",
        {"frames": fresh, "rule": "unseen camera/dates only, selected before mining"},
    )
    print("HELDOUT FROZEN", output, flush=True)
    model = YOLO(str(w / plan["weights"]))
    work = w / "artifacts/camera_pv_segmentation_work" / output.name
    for role in ("train", "val"):
        for kind in ("images", "labels"):
            (work / kind / role).mkdir(parents=True, exist_ok=False)
    frames = {f["image"]["sha256"]: f for f in previous["frames"] if f["role"] == "train"}
    files = []
    mining = []
    for row in previous["tiles"]:
        role = row["role"]
        image = work / "images" / role / Path(row["image"]["path"]).name
        label = work / "labels" / role / Path(row["label"]["path"]).name
        for key, dest in (("image", image), ("label", label)):
            if reference(w, Path(row[key]["path"])) != row[key]:
                raise ValueError("original tile changed")
            shutil.copyfile(w / row[key]["path"], dest)
        new = {**row, "image": reference(w, image), "label": reference(w, label)}
        files.append(new)
        if role != "train":
            continue
        frame = frames[row["frame"]["sha256"]]
        polygons = []
        for line in label.read_text().splitlines():
            fields = line.split()
            if fields:
                if fields[0] != "2":
                    raise ValueError("hard mining requires car labels")
                polygons.append({"segmentation": [[float(v) * 320 for v in fields[1:]]]})
        gt = truth({"annotations": polygons}, np.ones((320, 320), dtype=bool))
        pred = predict(
            model, cv2.imread(str(image)), (0, 0, 320, 320), (320, 320), 0, SegmentationSpec()
        )
        m = metrics(gt, pred, (320, 320))["mask"]
        mining.append(
            {
                "tile": new,
                "camera": frame["camera"],
                "weather": frame["weather"],
                "score": 2 * m["fp"] + m["fn"],
                "metrics": m,
            }
        )
        if len(mining) % 36 == 0:
            print("MINED TRAIN", len(mining), "/216", flush=True)
    bank = defaultdict(list)
    for row in mining:
        bank[(row["camera"], row["weather"])].append(row)
    chosen = []
    for key in sorted(bank):
        candidates = sorted(bank[key], key=lambda r: (-r["score"], r["tile"]["image"]["path"]))
        for row in [r for r in candidates if r["score"] > 0][:4]:
            copied = {**row["tile"]}
            for kind, folder in (("image", "images"), ("label", "labels")):
                source = w / row["tile"][kind]["path"]
                dest = work / folder / "train" / ("hard_" + source.name)
                shutil.copyfile(source, dest)
                copied[kind] = reference(w, dest)
            files.append(copied)
            chosen.append(row)
    data = work / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {"path": str(work), "train": "images/train", "val": "images/val", "names": model.names}
        ),
        encoding="utf-8",
    )
    newplan = {
        **previous["plan"],
        "status": "user_authorized_targeted_hard_replay",
        "training": {**previous["plan"]["training"], "epochs": 2, "lr0": 0.00005},
    }
    codes = (
        *CODE,
        "applications/camera_pv/segmentation_finetune.py",
        "applications/camera_pv/segmentation_refinements.py",
        "applications/camera_pv/segmentation_hardening.py",
    )
    write_json(
        output / "protocol.json",
        {
            "plan": newplan,
            "frames": [f for f in previous["frames"] if f["role"] != "test"] + fresh,
            "tiles": files,
            "data": reference(w, data),
            "work": str(work),
            "weights": reference(w, Path(plan["weights"])),
            "inputs": [
                reference(w, PLAN),
                reference(w, PREVIOUS / "protocol.json"),
                reference(w, output / "heldout.json"),
            ],
            "code": [reference(w, Path(p)) for p in codes],
            "mining": mining,
            "replayed": chosen,
            "provenance": capture_provenance(w, runtime_packages=("torch", "ultralytics")),
        },
    )
    finish(output, ("protocol.json", "heldout.json"))
    print("PREPARED", output, "extra tiles", len(chosen), flush=True)
    return output


def execute(w, prepared):
    environment(w)
    from ultralytics import YOLO

    p, _ = read_document(w, prepared, "protocol.json")
    baseline = YOLO(str(w / p["weights"]["path"]))
    val = baseline.val(
        data=str(w / p["data"]["path"]),
        imgsz=320,
        batch=4,
        device="cpu",
        workers=0,
        plots=False,
        project=str(Path(p["work"]) / "initial_val"),
        name="run",
    )
    baseline_map = float(val.seg.map)
    del baseline
    trained = train(w, prepared)
    if not (trained / "complete.json").exists():
        return
    selected, _ = read_document(w, trained, "selection.json")
    winner = selected["best"]
    epoch = next(
        d for d in trained.glob(f"epoch_{winner['epoch']:03d}_*") if (d / "complete.json").exists()
    )
    checkpoint = reference(w, epoch / "resume.pt")
    promoted = winner["metrics"]["metrics/mAP50-95(M)"] > baseline_map
    if not promoted:
        checkpoint = p["weights"]
    selection = reserve(w, "camera_pv_segmentation_hardening_selection", False)
    write_json(
        selection / "selection.json",
        {
            "baseline_val_map": baseline_map,
            "new_val_map": winner["metrics"]["metrics/mAP50-95(M)"],
            "new_weights_selected": promoted,
            "weights": checkpoint,
            "training_selection": reference(w, trained / "selection.json"),
        },
    )
    finish(selection, ("selection.json",))
    refinement, _ = read_document(w, REFINEMENT, "selection.json")
    old, _ = read_document(w, Path(p["plan"]["source_quality"]), "protocol.json")
    output = reserve(w, "camera_pv_segmentation_hardening_assessment", False)
    results = {}
    for name, weights in (("previous", p["weights"]), ("selected", checkpoint)):
        protocol = reserve(w, "camera_pv_segmentation_hardening_test_protocol", False)
        write_json(
            protocol / "protocol.json",
            {
                "plan": old["plan"],
                "spec": old["spec"],
                "frames": [f for f in p["frames"] if f["role"] == "test"],
                "weights": weights,
                "inputs": [
                    reference(w, prepared / "protocol.json"),
                    reference(w, selection / "selection.json"),
                    weights,
                ],
                "code": [
                    reference(w, Path(c))
                    for c in (*CODE, "applications/camera_pv/segmentation_hardening.py")
                ],
                "provenance": capture_provenance(w),
            },
        )
        finish(protocol, ("protocol.json",))
        study = run(w, protocol)
        if not (study / "complete.json").exists():
            return
        results[name] = {
            "raw": reference(w, study / "report.json"),
            "refined": evaluate_saved(w, study, refinement["selected"], refinement["maps"]),
            "legacy": evaluate_saved(w, study, "legacy"),
        }
    write_json(
        output / "report.json",
        {
            "results": results,
            "selection": reference(w, selection / "selection.json"),
            "refinement": reference(w, REFINEMENT / "selection.json"),
            "energy_j": None,
            "energy_estimate_j": None,
            "provenance": capture_provenance(w),
        },
    )
    finish(output, ("report.json",))
    print("ASSESSMENT", output, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "execute"))
    parser.add_argument("--prepared", type=Path)
    a = parser.parse_args()
    w = Path.cwd().resolve()
    prepare(w) if a.action == "prepare" else execute(w, a.prepared)
