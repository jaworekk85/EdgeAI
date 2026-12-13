"""One CPU parking-mask fine-tune with whole-day roles and sealed epoch snapshots."""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.esp32_checkpoints import pause_requested, worker
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import (
    canonical_image_path,
    local_index,
    quantiles,
    read_annotations,
)
from applications.camera_pv.segmentation import SegmentationSpec, tile_boxes
from applications.camera_pv.segmentation_quality import SOURCE, region, truth
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance


def environment(w):
    os.environ["YOLO_CONFIG_DIR"] = str(w / "artifacts/camera_pv_segmentation_runtime")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_VERBOSE"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    torch.set_num_threads(2)


def split_days(available, excluded):
    dates = quantiles(sorted(set(available) - set(excluded)), 4)
    return {"train": dates[:2], "val": dates[2:3], "test": dates[3:]}


def prepare(w):
    import cv2
    import yaml

    environment(w)
    from ultralytics import YOLO

    plan_path = Path("applications/camera_pv/segmentation_finetune_plan.json")
    plan = json.loads((w / plan_path).read_text())
    previous, _ = read_document(w, Path(plan["source_quality"]), "protocol.json")
    source, _ = read_document(w, SOURCE, "source.json")
    excluded = {(f["camera"], f["day"]) for f in previous["frames"]}
    old, _ = read_document(w, Path(previous["plan"]["model_protocol"]), "protocol.json")
    excluded |= {("UFPR05", f["timestamp"][:10]) for f in old["frames"]}
    local = local_index(w)
    study = reserve(w, "camera_pv_segmentation_finetune", False)
    work = w / "artifacts/camera_pv_segmentation_work" / study.name
    work.mkdir(parents=True, exist_ok=False)
    rows, files = [], []
    for role in ("train", "val"):
        (work / f"images/{role}").mkdir(parents=True)
        (work / f"labels/{role}").mkdir(parents=True)
    for source_row in source["sources"]:
        camera = source_row["camera"]
        d = read_annotations(w / source_row["archive"]["path"])
        annotations = defaultdict(list)
        car_ids = {c["id"] for c in d["categories"] if c["name"].lower() == "car"}
        for a in d["annotations"]:
            if a["category_id"] in car_ids:
                annotations[a["image_id"]].append(a)
        for weather in ("Sunny", "Cloudy", "Rainy"):
            days = defaultdict(list)
            for meta in d["images"]:
                key = canonical_image_path(meta["file_name"])
                if key in local and key.split("/")[1] == weather:
                    days[key.split("/")[2]].append(meta)
            eligible = [day for day in days if len(days[day]) >= 2]
            roles = split_days(eligible, [day for cam, day in excluded if cam == camera])
            for role, dates in roles.items():
                for day in dates:
                    for meta in quantiles(sorted(days[day], key=lambda m: m["file_name"]),
                                          1 if role == "val" else 2):
                        key = canonical_image_path(meta["file_name"])
                        image_ref = reference(w, sorted(local[key])[0])
                        frame = {"camera": camera, "weather": weather, "day": day,
                                 "role": role, "metadata": meta, "image": image_ref,
                                 "annotations": annotations[meta["id"]]}
                        rows.append(frame)
                        if role == "test":
                            continue  # Held-out pixels/annotation masks never decoded for training.
                        image = cv2.imread(str(w / image_ref["path"]))
                        roi = region(meta)
                        gt = truth(frame, roi)
                        tiles = [t for t in tile_boxes(meta["width"], meta["height"],
                                                     SegmentationSpec())
                                 if roi[t[1]:t[3], t[0]:t[2]].all()]
                        for tile in quantiles(tiles, plan["tiles_per_frame"]):
                            x, y, right, bottom = tile
                            name = f"{camera}_{meta['id']}_{x}_{y}"
                            target = work / f"images/{role}/{name}.png"
                            label = work / f"labels/{role}/{name}.txt"
                            cv2.imwrite(str(target), image[y:bottom, x:right])
                            labels, small = [], 0
                            for item in gt:
                                a, b, c, e = item.box
                                left, top = max(x, a), max(y, b)
                                endx, endy = min(right, c), min(bottom, e)
                                if left >= endx or top >= endy:
                                    continue
                                mask = item.mask[top-b:endy-b, left-a:endx-a].astype("uint8")
                                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                                              cv2.CHAIN_APPROX_SIMPLE)
                                for contour in contours:
                                    points = contour[:, 0, :]
                                    if len(points) < 3:
                                        small += 1
                                        continue
                                    coords = [(float(px + left-x)/320, float(py + top-y)/320)
                                              for px, py in points]
                                    labels.append("2 " + " ".join(
                                        f"{v:.8f}" for pair in coords for v in pair))
                            label.write_text("\n".join(labels)+"\n", encoding="utf-8")
                            files.append({"image": reference(w, target),
                                          "label": reference(w, label), "role": role,
                                          "frame": image_ref, "tile": tile,
                                          "ignored_tiny_fragments": small})
    model = YOLO(str(w / previous["weights"]["path"]))
    data = work / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(work), "train": "images/train",
                                   "val": "images/val", "names": model.names}), encoding="utf-8")
    write_json(study / "protocol.json", {
        "plan": plan, "frames": rows, "tiles": files, "data": reference(w, data),
        "weights": previous["weights"], "work": str(work),
        "inputs": [reference(w, plan_path),
                   reference(w, Path(plan["source_quality"])/"protocol.json"),
                   *[r["archive"] for r in source["sources"]]],
        "code": [reference(w, Path(p)) for p in (
            "applications/camera_pv/segmentation_finetune.py",
            "applications/camera_pv/metapklot.py",
            "applications/camera_pv/segmentation_quality.py",
            "applications/camera_pv/segmentation.py")],
        "provenance": capture_provenance(w, runtime_packages=("torch", "ultralytics")),
    })
    # Protocol is sealed separately; epoch outputs use new child directories.
    finish(study, ("protocol.json",))
    print(study, flush=True)
    return study


class Paused(Exception):
    pass


def train(w, prepared):
    environment(w)
    import numpy as np
    import torch

    from ultralytics import YOLO

    p, _ = read_document(w, prepared, "protocol.json")
    def verify():
        refs = [*p["inputs"], *p["code"], p["weights"], p["data"]]
        refs += [r[key] for r in p["tiles"] for key in ("image", "label")]
        for r in refs:
            if reference(w, Path(r["path"])) != r:
                raise ValueError("frozen training input/code changed")
    verify()
    results = w / "results/camera_pv_segmentation_finetune" / prepared.name
    results.mkdir(parents=True, exist_ok=True)
    print(f"TRAINING {results}", flush=True)
    with worker(results) as (session, controls):
        epochs = sorted(results.glob("epoch_*/complete.json"))
        resume_state = None
        if epochs:
            latest = epochs[-1].parent
            read_document(w, latest, "metrics.json")
            model = YOLO(str(latest / "resume.pt"))
            resume_state = torch.load(
                latest/"full_state.pt", map_location="cpu", weights_only=False)
        else:
            model = YOLO(str(w / p["weights"]["path"]))
        def restore(t):
            if resume_state is not None:
                t.model.load_state_dict(resume_state["model"])
                t.optimizer.load_state_dict(resume_state["optimizer"])
                t.ema.ema.load_state_dict(resume_state["ema"])
                random.setstate(resume_state["random"])
                np.random.set_state(resume_state["numpy"])
                torch.set_rng_state(resume_state["torch"])
        def snapshot(t):
            verify()
            directory = results / f"epoch_{t.epoch:03d}_{uuid4().hex}"
            directory.mkdir()
            shutil.copyfile(t.last, directory / "resume.pt")
            torch.save({"model": t.model.state_dict(), "optimizer": t.optimizer.state_dict(),
                        "ema": t.ema.ema.state_dict(), "random": random.getstate(),
                        "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
                       directory/"full_state.pt")
            write_json(directory/"metrics.json", {"epoch": t.epoch,
                       "metrics": {k: float(v) for k, v in t.metrics.items()},
                       "protocol": reference(w, prepared/"protocol.json")})
            finish(directory, ("metrics.json", "resume.pt", "full_state.pt"))
            print(f"SEALED EPOCH {t.epoch+1}/3 {directory}", flush=True)
            if pause_requested(controls, session):
                raise Paused()
        model.add_callback("on_train_start", restore)
        model.add_callback("on_model_save", snapshot)
        args = dict(p["plan"]["training"])
        args.update(data=str(w / p["data"]["path"]), project=str(Path(p["work"])/"trainer"),
                    name="fit", exist_ok=True, resume=bool(epochs))
        try:
            model.train(**args)
        except Paused:
            print("PAUSED after sealed epoch", flush=True)
            return results
        records = [read_document(w, f.parent, "metrics.json")[0]
                   for f in sorted(results.glob("epoch_*/complete.json"))]
        best = max(records, key=lambda r: (r["metrics"]["metrics/mAP50-95(M)"], -r["epoch"]))
        write_json(results/"selection.json", {"best": best, "epochs": records,
                   "protocol": reference(w, prepared/"protocol.json"),
                   "test_used_for_selection": False})
        finish(results, ("selection.json",))
    print(results, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    w = Path.cwd().resolve()
    prepare(w) if args.action == "prepare" else train(w, args.prepared)


if __name__ == "__main__":
    main()
