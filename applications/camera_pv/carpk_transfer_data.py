"""Bounded CARPK transfer data: disjoint locations, screened pseudo-labels and CPU mix."""

from __future__ import annotations

import argparse
import getpass
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from applications.camera_pv.box_mask_pilot import parse_boxes, screen
from applications.camera_pv.carpk_acquire import PARAMS, URL, RemoteZip, safe_member
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import quantiles
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

PLAN = Path("applications/camera_pv/carpk_transfer_plan.json")
CACHE = Path("artifacts/camera_pv_carpk_range_pilot/20261212T182511655169Z_0caba15dd0")
OLD = Path("artifacts/camera_pv_parking_augmented/20261211T230307381055Z_3de5cd3ee4")
STUDENT = Path("results/camera_pv_parking_augmented/20261211T230307381055Z_3de5cd3ee4")
TEACHER = Path("artifacts/camera_pv_box_mask_weights/20261212T012131349222Z_17782657d7")


def freeze_code(w, out):
    files = [
        Path(__file__).relative_to(w),
        PLAN,
        Path("applications/camera_pv/box_mask_pilot.py"),
        Path("applications/camera_pv/carpk_acquire.py"),
        Path("applications/camera_pv/parking_augmented_train.py"),
    ]
    refs = []
    for source in files:
        target = out / "code" / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(w / source, target)
        refs.append(reference(w, target))
    return refs


def selected_roles(names):
    groups = defaultdict(list)
    if len(set(names)) != len(names):
        raise ValueError("duplicate official CARPK train identifiers")
    for name in sorted(names):
        if Path(name).name != name or not name.replace("_", "").isalnum():
            raise ValueError("invalid identifier")
        groups[name.rsplit("_", 1)[0]].append(name)
    frames = []
    for group, items in sorted(groups.items()):
        location = group.split("_")[-1]
        if location not in ("NTU", "GF1", "GF2"):
            raise ValueError("unexpected scene; review split before decoding")
        role = "test" if location == "GF2" else "train"
        frames += [
            {"identifier": n, "location": location, "sequence": group, "role": role}
            for n in quantiles(items, 3 if role == "test" else 6)
        ]
    if len(frames) != 30 or sum(f["role"] == "test" for f in frames) != 6:
        raise ValueError("unexpected official metadata coverage")
    return frames


def acquire(w):
    source, _ = read_document(w, CACHE, "source.json")
    names = (w / CACHE / "data/ImageSets/train.txt").read_text().split()
    frames = selected_roles(names)
    password = getpass.getpass("Archive password (not saved): ").encode()
    out = reserve(w, "camera_pv_carpk_transfer_data", False)
    code = freeze_code(w, out)
    write_json(
        out / "selection.json",
        {
            "frames": frames,
            "plan": reference(w, PLAN),
            "official_train_list": reference(w, CACHE / "data/ImageSets/train.txt"),
            "selection_before_image_decoding": True,
            "code": code,
        },
    )
    print("ACQUISITION", out, flush=True)
    remote = RemoteZip(out)
    if remote.size != source["archive_total_bytes"] or remote.etag != source["etag"]:
        raise ValueError("official archive version changed")
    for r in source["ranges"]:
        target = out / r["file"]
        shutil.copyfile(w / CACHE / r["file"], target)
        block = r["start"] // 1024**2
        remote.blocks[block] = target.read_bytes()
        remote.records.append(dict(r))
    with remote, zipfile.ZipFile(remote) as z:
        members = {str(safe_member(n)): n for n in z.namelist() if not n.endswith("/")}
        prefix = next(
            n.removesuffix("ImageSets/train.txt")
            for n in members
            if n.endswith("CARPK_devkit/data/ImageSets/train.txt")
        )
        for i, f in enumerate(frames):
            for kind, suffix, key in (
                ("Images", ".png", "image"),
                ("Annotations", ".txt", "annotation"),
            ):
                member = prefix + kind + "/" + f["identifier"] + suffix
                info = z.getinfo(members[member])
                if not 0 < info.file_size < 15 * 1024**2:
                    raise ValueError("unexpected original member size")
                target = out / "data" / kind / (f["identifier"] + suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info, pwd=password) as src, target.open("xb") as dest:
                    dest.write(src.read())
                f[key] = reference(w, target)
                f[key + "_crc32"] = info.CRC
            print(f"FRAME {i + 1}/{len(frames)} {f['role']} {f['identifier']}", flush=True)
        write_json(
            out / "source.json",
            {
                "frames": frames,
                "url": URL,
                "params": PARAMS,
                "archive_total_bytes": remote.size,
                "etag": remote.etag,
                "ranges": remote.records,
                "cached_source": reference(w, CACHE / "source.json"),
                "downloaded_and_reused_range_bytes": sum(len(x) for x in remote.blocks.values()),
                "credential_saved": False,
                "full_archive_sha256": None,
                "code": code,
                "provenance": capture_provenance(w),
            },
        )
    password = b""
    finish(out, tuple(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file()))
    print("DATA", out, flush=True)


def teach(w, data):
    from applications.camera_pv.segmentation_finetune import environment

    environment(w)
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from ultralytics.models.sam import SAM2Predictor

    cv2.setNumThreads(2)
    source, _ = read_document(w, data, "source.json")
    teacher, _ = read_document(w, TEACHER, "source.json")
    out = reserve(w, "camera_pv_carpk_transfer_masks", False)
    code = freeze_code(w, out)
    write_json(
        out / "binding.json",
        {
            "source": reference(w, data / "source.json"),
            "teacher": teacher["weights"],
            "plan": reference(w, PLAN),
            "code": code,
            "provenance": capture_provenance(w),
        },
    )
    predictor = SAM2Predictor(
        overrides={
            "model": str(w / teacher["weights"]["path"]),
            "device": "cpu",
            "imgsz": 1024,
            "conf": 0.0,
            "verbose": False,
            "save": False,
        }
    )
    frames = []
    for i, f in enumerate(x for x in source["frames"] if x["role"] == "train"):
        image = cv2.imread(str(w / f["image"]["path"]))
        h, width = image.shape[:2]
        boxes = parse_boxes((w / f["annotation"]["path"]).read_text(), width, h)
        folder = out / f"frame_{i:03d}"
        folder.mkdir()
        with torch.inference_mode():
            predictor.set_image(image)
        rows = []
        shown = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        pixels = np.array(shown)
        for start in range(0, len(boxes), 8):
            chunk = boxes[start : start + 8]
            result = predictor(bboxes=[a.box for a in chunk])[0]
            found = (
                {
                    int(k): (m.cpu().numpy().astype(bool), float(s))
                    for k, m, s in zip(
                        result.boxes.cls.tolist(), result.masks.data, result.boxes.conf.tolist()
                    )
                }
                if result.masks is not None
                else {}
            )
            for j, a in enumerate(chunk):
                mask, score = found.get(j, (np.zeros((h, width), dtype=bool), 0.0))
                checks = screen(mask, a.box, score)
                accepted = (
                    checks["screen_passed"] and score >= 0.9 and checks["largest_component"] >= 0.95
                )
                ys, xs = np.where(mask)
                bound = (
                    (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
                    if len(xs)
                    else (0, 0, 1, 1)
                )
                x, y, right, bottom = bound
                target = folder / f"mask_{a.identifier}.npz"
                np.savez_compressed(target, mask=mask[y:bottom, x:right])
                rows.append(
                    {
                        "identifier": a.identifier,
                        "box": a.box,
                        "mask_box": bound,
                        "teacher_score": score,
                        "screen": checks,
                        "accepted": accepted,
                        "mask": reference(w, target),
                    }
                )
                if accepted:
                    pixels[mask] = (pixels[mask] * 0.6 + np.array([0, 200, 255]) * 0.4).astype(
                        "uint8"
                    )
        predictor.reset_image()
        shown = Image.fromarray(pixels)
        draw = ImageDraw.Draw(shown)
        for row in rows:
            x, y, right, bottom = row["box"]
            draw.rectangle(
                (x, y, right - 1, bottom - 1), outline="lime" if row["accepted"] else "red", width=2
            )
            draw.text((x, y), row["identifier"], fill="yellow")
        shown.save(folder / "review.png")
        write_json(folder / "masks.json", {"frame": f, "width": width, "height": h, "rows": rows})
        finish(folder, tuple(p.name for p in folder.iterdir() if p.is_file()))
        frames.append(reference(w, folder / "masks.json"))
        print(
            f"TEACH {i + 1}/24 {f['identifier']} "
            f"accepted {sum(r['accepted'] for r in rows)}/{len(rows)}",
            flush=True,
        )
    write_json(
        out / "report.json",
        {
            "frames": frames,
            "binding": reference(w, out / "binding.json"),
            "status": "unverified_pseudo_labels_for_visual_review",
            "energy_j": None,
            "provenance": capture_provenance(w, runtime_packages=("ultralytics", "torch", "numpy")),
        },
    )
    finish(out, ("binding.json", "report.json"))
    print("MASKS", out, flush=True)


def tile_is_safe(tile, rows):
    x, y, right, bottom = tile

    def intersects(b):
        return max(x, b[0]) < min(right, b[2]) and max(y, b[1]) < min(bottom, b[3])

    return all(
        r["accepted"] or not (intersects(r["box"]) or intersects(r["mask_box"])) for r in rows
    )


def mix(w, masks):
    import cv2
    import numpy as np
    import yaml

    from applications.camera_pv.segmentation import SegmentationSpec, tile_boxes

    report, _ = read_document(w, masks, "report.json")
    old, _ = read_document(w, OLD, "protocol.json")
    selected, _ = read_document(w, STUDENT, "selection.json")
    out = reserve(w, "camera_pv_carpk_transfer_prepared", False)
    work = w / "artifacts/camera_pv_segmentation_work" / out.name
    for role in ("train", "val"):
        for kind in ("images", "labels"):
            (work / kind / role).mkdir(parents=True, exist_ok=False)
    tiles = []
    for i, t in enumerate(old["tiles"]):
        role = t["role"]
        image = work / "images" / role / f"original_{i:04d}.png"
        label = work / "labels" / role / f"original_{i:04d}.txt"
        shutil.copyfile(w / t["image"]["path"], image)
        shutil.copyfile(w / t["label"]["path"], label)
        tiles.append(
            {
                "image": reference(w, image),
                "label": reference(w, label),
                "role": role,
                "source": t["source"],
                "kind": "original",
            }
        )
    candidates = []
    for i, f in enumerate(report["frames"]):
        doc, _ = read_document(w, Path(f["path"]).parent, "masks.json")
        negatives = 0
        for tile in quantiles(tile_boxes(doc["width"], doc["height"], SegmentationSpec()), 12):
            if tile_is_safe(tile, doc["rows"]):
                x, y, right, bottom = tile
                positive = any(
                    max(x, r["box"][0]) < min(right, r["box"][2])
                    and max(y, r["box"][1]) < min(bottom, r["box"][3])
                    for r in doc["rows"]
                )
                if not positive:
                    if negatives >= 1:
                        continue
                    negatives += 1
                candidates.append((i, doc, tile))
    chosen = quantiles(candidates, min(192, len(candidates)))
    if len(chosen) < 24:
        raise ValueError("too few safe mixed tiles; review rather than train")
    montage = []
    excluded = []
    from PIL import Image, ImageDraw

    for k, (i, doc, tile) in enumerate(chosen):
        x, y, right, bottom = tile
        image = cv2.imread(str(w / doc["frame"]["image"]["path"]))[y:bottom, x:right].copy()
        lines = []
        usable = True
        overlay = image.copy()
        for row in doc["rows"]:
            a, b, c, d = row["mask_box"]
            left, top, endx, endy = max(x, a), max(y, b), min(right, c), min(bottom, d)
            if left >= endx or top >= endy:
                continue
            if not row["accepted"]:
                raise ValueError("rejected mask entered safe tile")
            with np.load(w / row["mask"]["path"], allow_pickle=False) as arrays:
                local = arrays["mask"][top - b : endy - b, left - a : endx - a].astype("uint8")
            contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if local.any() and any(len(c) < 3 for c in contours):
                usable = False
                break
            for contour in contours:
                if len(contour) >= 3:
                    coords = [
                        ((float(px) + left - x) / 320, (float(py) + top - y) / 320)
                        for px, py in contour[:, 0, :]
                    ]
                    lines.append("2 " + " ".join(f"{v:.8f}" for pair in coords for v in pair))
            region = overlay[top - y : endy - y, left - x : endx - x]
            region[local.astype(bool)] = (
                region[local.astype(bool)] * 0.5 + np.array([255, 200, 0]) * 0.5
            ).astype("uint8")
        if not usable:
            excluded.append({"candidate": k, "reason": "unusable_contour_entire_tile_rejected"})
            continue
        imgpath = work / "images/train" / f"carpk_{k:04d}.png"
        label = work / "labels/train" / f"carpk_{k:04d}.txt"
        cv2.imwrite(str(imgpath), image)
        label.write_text("\n".join(lines) + "\n")
        tiles.append(
            {
                "image": reference(w, imgpath),
                "label": reference(w, label),
                "role": "train",
                "source": doc["frame"]["image"],
                "tile": tile,
                "kind": "carpk_pseudo",
            }
        )
        panel = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(panel).text((3, 3), f"tile{k} frame{i}", fill="red")
        montage.append(panel)
    for start in range(0, len(montage), 12):
        page = Image.new("RGB", (1280, 960), "white")
        for i, panel in enumerate(montage[start : start + 12]):
            page.paste(panel, ((i % 4) * 320, (i // 4) * 320))
        page.save(out / f"review_{start // 12:02d}.png")
    if len(montage) < 24:
        raise ValueError("too few safe, usable tiles; inspect preserved preparation")
    data = work / "data.yaml"
    import yaml as yaml_module

    names = yaml_module.safe_load((w / old["data"]["path"]).read_text())["names"]
    data.write_text(
        yaml.safe_dump(
            {"path": str(work), "train": "images/train", "val": "images/val", "names": names}
        )
    )
    recipe = {**old["training"], "epochs": 3, "lr0": 0.00002}
    write_json(
        out / "protocol.json",
        {
            "plan": json.loads((w / PLAN).read_text()),
            "tiles": tiles,
            "frames": [],
            "weights": selected["weights"],
            "data": reference(w, data),
            "work": str(work),
            "training": recipe,
            "code": freeze_code(w, out),
            "inputs": [
                reference(w, masks / "report.json"),
                reference(w, OLD / "protocol.json"),
                reference(w, STUDENT / "selection.json"),
                reference(w, PLAN),
            ],
            "pseudo_tiles": len(montage),
            "excluded_contour_tiles": excluded,
            "source_mask_frames": report["frames"],
            "provenance": capture_provenance(w),
        },
    )
    finish(out, tuple(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
    print("PREPARED", out, "PSEUDO_TILES", len(montage), flush=True)


def approve(w, prepared, excluded):
    """Seal assistant visual decisions separately; never pretend these are human masks."""
    import yaml

    p, _ = read_document(w, prepared, "protocol.json")
    out = reserve(w, "camera_pv_carpk_transfer_reviewed", False)
    removed = set(excluded)
    tiles = [t for t in p["tiles"] if Path(t["image"]["path"]).stem not in removed]
    if len(p["tiles"]) - len(tiles) != len(removed):
        raise ValueError("unknown visual exclusion identifiers")
    qa = {
        "source": reference(w, prepared / "protocol.json"),
        "excluded_tile_stems": sorted(removed),
        "review": "Assistant visually inspected all selected CARPK tile montages before training. "
        "Not independent human mask annotations or a quantitative quality certificate.",
        "sheets": [reference(w, f) for f in sorted(prepared.glob("review_*.png"))],
        "provenance": capture_provenance(w),
    }
    write_json(out / "visual_review.json", qa)
    work = Path(p["work"])
    train_list = work / (out.name + "_train.txt")
    train_list.write_text(
        "\n".join(str(w / t["image"]["path"]) for t in tiles if t["role"] == "train") + "\n"
    )
    config = yaml.safe_load((w / p["data"]["path"]).read_text())
    config["train"] = str(train_list)
    data = work / (out.name + "_data.yaml")
    data.write_text(yaml.safe_dump(config))
    p.update(
        tiles=tiles,
        data=reference(w, data),
        pseudo_tiles=sum(t["kind"] == "carpk_pseudo" for t in tiles),
        inputs=[
            *p["inputs"],
            reference(w, prepared / "protocol.json"),
            reference(w, out / "visual_review.json"),
            reference(w, train_list),
        ],
        code=freeze_code(w, out),
    )
    write_json(out / "protocol.json", p)
    finish(out, tuple(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file()))
    print("REVIEWED", out, "PSEUDO_TILES", p["pseudo_tiles"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "teach", "mix", "approve"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--exclude", nargs="*", default=[])
    a = parser.parse_args()
    w = Path.cwd().resolve()
    if a.action == "acquire":
        acquire(w)
    elif a.action == "teach":
        teach(w, a.data)
    elif a.action == "mix":
        mix(w, a.masks)
    else:
        approve(w, a.prepared, a.exclude)
