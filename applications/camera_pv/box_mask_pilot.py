"""Bounded CPU box-to-mask assistance; all outputs remain unverified pseudo-labels."""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import quantiles
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.provenance import capture_provenance

PLAN = Path("applications/camera_pv/box_mask_plan.json")
PREPARED = Path("artifacts/camera_pv_parking_augmented/20261211T230307381055Z_3de5cd3ee4")
URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt"


@dataclass(frozen=True)
class Prompt:
    identifier: str
    box: tuple[int, int, int, int]


def parse_boxes(text: str, width: int, height: int) -> list[Prompt]:
    """CARPK x1,y1,x2,y2,optional class; coordinates must fit the original image."""
    prompts = []
    for i, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) not in (4, 5):
            raise ValueError("CARPK annotation must have4 or5 fields")
        values = [float(v) for v in fields]
        if not all(math.isfinite(v) and v.is_integer() for v in values):
            raise ValueError("finite integer CARPK coordinates required")
        x, y, right, bottom = map(int, values[:4])
        if not (0 <= x < right <= width and 0 <= y < bottom <= height):
            raise ValueError("CARPK box outside image")
        prompts.append(Prompt(str(i), (x, y, right, bottom)))
    if not prompts:
        raise ValueError("no CARPK annotations")
    return prompts


def screen(mask, box, score=None):
    import cv2
    import numpy as np

    x, y, right, bottom = box
    area = int(mask.sum())
    inside = int(mask[y:bottom, x:right].sum())
    fraction = area / ((right - x) * (bottom - y))
    containment = inside / area if area else 0.0
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), 8)
    largest = float(np.max(stats[1:, cv2.CC_STAT_AREA])) / area if area else 0.0
    checks = {
        "nonempty": area > 0,
        "containment": containment >= 0.95,
        "area_fraction": 0.2 <= fraction <= 0.95,
        "largest_component": largest >= 0.8,
        "teacher_quality": score is None or score >= 0.8,
    }
    return {
        "checks": checks,
        "screen_passed": all(checks.values()),
        "containment": containment,
        "area_fraction": fraction,
        "largest_component": largest,
        "status": "unverified_pseudo_label_not_ground_truth",
    }


def acquire(w):
    output = reserve(w, "camera_pv_box_mask_weights", False)
    target = output / "sam2.1_t.pt"
    request = urllib.request.Request(URL, headers={"User-Agent": "EdgeAI-box-mask-pilot"})
    with urllib.request.urlopen(request, timeout=60) as response, target.open("xb") as dest:
        count = 0
        while chunk := response.read(1024**2):
            count += len(chunk)
            if count > 180 * 1024**2:
                raise ValueError("teacher checkpoint exceeds180MiB bound")
            dest.write(chunk)
    write_json(
        output / "source.json",
        {
            "url": URL,
            "weights": reference(w, target),
            "bytes": count,
            "hash_scope": "locally acquired SHA256, not independently published checksum",
            "implementation": "Ultralytics8.3.221 SAM2.1 implementation; teacher offline only",
            "provenance": capture_provenance(w),
        },
    )
    finish(output, ("source.json", target.name))
    print(output, flush=True)


def prepare(w, weights, carpk=None):
    from PIL import Image

    source, _ = read_document(w, weights, "source.json")
    output = reserve(w, "camera_pv_box_mask_protocol", False)
    frames, inputs = [], [reference(w, PLAN), reference(w, weights / "source.json")]
    if carpk is None:
        from applications.camera_pv.segmentation_quality import region, truth

        p, _ = read_document(w, PREPARED, "protocol.json")
        inputs.append(reference(w, PREPARED / "protocol.json"))
        for camera in ("PUCPR", "UFPR04", "UFPR05"):
            candidates = [f for f in p["frames"] if f["role"] == "train" and f["camera"] == camera]
            for f in quantiles(candidates, 2):
                items = sorted(truth(f, region(f["metadata"])), key=lambda a: int(a.mask.sum()))
                chosen = quantiles(items, min(3, len(items)))
                rows = []
                for i, item in enumerate(chosen):
                    import numpy as np

                    target = output / f"truth_{len(frames):02d}_{i}.npz"
                    np.savez_compressed(target, mask=item.mask)
                    rows.append(
                        {"identifier": str(i), "box": item.box, "truth": reference(w, target)}
                    )
                frames.append(
                    {"image": f["image"], "camera": camera, "source_role": "train", "prompts": rows}
                )
    else:
        from collections import defaultdict

        root = (w / carpk).resolve(strict=True)
        if not root.is_relative_to(w) or "private" in root.relative_to(w).parts:
            raise ValueError("public CARPK data must be inside public workspace")
        split = root / "ImageSets/train.txt"
        inputs.append(reference(w, split))
        groups = defaultdict(list)
        names = split.read_text(encoding="utf-8").split()
        if len(names) != len(set(names)):
            raise ValueError("duplicate CARPK train identifiers")
        for name in sorted(names):
            if Path(name).name != name or not name.replace("_", "").isalnum():
                raise ValueError("invalid CARPK identifier")
            groups[name.rsplit("_", 1)[0]].append(name)
        selected = [
            name
            for group in quantiles(sorted(groups), min(3, len(groups)))
            for name in quantiles(groups[group], min(2, len(groups[group])))
        ]
        for name in selected:
            image = root / "Images" / (name + ".png")
            labels = root / "Annotations" / (name + ".txt")
            with Image.open(image) as img:
                width, height = img.size
            boxes = parse_boxes(labels.read_text(), width, height)
            chosen = quantiles(
                sorted(boxes, key=lambda a: (a.box[2] - a.box[0]) * (a.box[3] - a.box[1])),
                min(3, len(boxes)),
            )
            frames.append(
                {
                    "image": reference(w, image),
                    "camera": name.rsplit("_", 1)[0],
                    "source_role": "official_train",
                    "annotation": reference(w, labels),
                    "prompts": [vars(a) for a in chosen],
                }
            )
    if not frames or any(not f["prompts"] for f in frames):
        raise ValueError("nonempty bounded pilot required")
    write_json(
        output / "protocol.json",
        {
            "frames": frames,
            "weights": source["weights"],
            "inputs": inputs,
            "dataset": "CARPK" if carpk else "MetaPKLot_TRAIN_teacher_control_not_CARPK",
            "plan": json.loads((w / PLAN).read_text()),
            "code": [
                reference(w, Path(__file__).relative_to(w)),
                *[
                    reference(w, Path("applications/camera_pv") / name)
                    for name in (
                        "segmentation_quality.py",
                        "segmentation.py",
                        "metapklot.py",
                        "segmentation_finetune.py",
                        "improvement.py",
                        "train.py",
                    )
                ],
            ],
            "provenance": capture_provenance(w),
        },
    )
    finish(output, tuple(f.name for f in output.iterdir() if f.is_file()))
    print(output, flush=True)


def run(w, prepared):
    from applications.camera_pv.segmentation_finetune import environment

    environment(w)
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    from ultralytics import SAM

    cv2.setNumThreads(2)
    p, _ = read_document(w, prepared, "protocol.json")
    refs = [*p["inputs"], *p["code"], p["weights"]]
    refs += [f["image"] for f in p["frames"]]
    refs += [a["truth"] for f in p["frames"] for a in f["prompts"] if "truth" in a]
    refs += [f["annotation"] for f in p["frames"] if "annotation" in f]
    for ref in refs:
        if reference(w, Path(ref["path"])) != ref:
            raise ValueError("frozen input/code changed")
    out = reserve(w, "camera_pv_box_mask_pilot", False, result=True)
    model = SAM(str(w / p["weights"]["path"]))
    rows, panels = [], []
    for index, frame in enumerate(p["frames"]):
        image = cv2.imread(str(w / frame["image"]["path"]))
        boxes = [a["box"] for a in frame["prompts"]]
        start = perf_counter()
        result = model.predict(
            image, bboxes=boxes, device="cpu", imgsz=1024, conf=0.0, verbose=False, save=False
        )[0]
        sam_seconds = perf_counter() - start
        masks = (
            {
                int(cls): (mask.cpu().numpy().astype(bool), float(score))
                for cls, mask, score in zip(
                    result.boxes.cls.tolist(), result.masks.data, result.boxes.conf.tolist()
                )
            }
            if result.masks
            else {}
        )
        for j, a in enumerate(frame["prompts"]):
            x, y, right, bottom = a["box"]
            truth_mask = None
            if "truth" in a:
                with np.load(w / a["truth"]["path"], allow_pickle=False) as arrays:
                    truth_mask = np.zeros(image.shape[:2], dtype=bool)
                    truth_mask[y:bottom, x:right] = arrays["mask"]
            start = perf_counter()
            cv2.setRNGSeed(7)
            gc = np.zeros(image.shape[:2], dtype="uint8")
            cv2.grabCut(
                image,
                gc,
                (x, y, right - x, bottom - y),
                np.zeros((1, 65)),
                np.zeros((1, 65)),
                5,
                cv2.GC_INIT_WITH_RECT,
            )
            grab = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
            methods = {
                "grabcut": (grab, None, perf_counter() - start),
                "sam2": (*masks.get(j, (np.zeros_like(grab), None)), sam_seconds),
            }
            panel = Image.new("RGB", (900, 245), "white")
            crop = (
                max(0, x - 20),
                max(0, y - 20),
                min(image.shape[1], right + 20),
                min(image.shape[0], bottom + 20),
            )
            for column, (method, (mask, score, elapsed)) in enumerate(methods.items(), 1):
                path = out / f"f{index:02d}_p{j:02d}_{method}.npz"
                np.savez_compressed(path, mask=mask)
                union = int((mask | truth_mask).sum()) if truth_mask is not None else 0
                iou = int((mask & truth_mask).sum()) / union if union else None
                rows.append(
                    {
                        "frame": index,
                        "camera": frame["camera"],
                        "prompt": a,
                        "method": method,
                        "teacher_score": score,
                        "screen": screen(mask, a["box"], score),
                        "reference_iou": iou,
                        "seconds_host": elapsed,
                        "timing_scope": "whole_frame_sam_call" if method == "sam2" else "one_box",
                        "mask": reference(w, path),
                    }
                )
                pixels = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pixels[mask] = (pixels[mask] * 0.5 + np.array([0, 200, 255]) * 0.5).astype("uint8")
                shown = Image.fromarray(pixels)
                ImageDraw.Draw(shown).rectangle(
                    (x, y, right - 1, bottom - 1), outline="red", width=2
                )
                shown = shown.crop(crop)
                shown.thumbnail((290, 200))
                panel.paste(shown, (column * 300 + 5, 35))
                label = f"{method} IoU={iou:.3f}" if iou is not None else method
                ImageDraw.Draw(panel).text((column * 300 + 5, 5), label, fill="black")
            pixels = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if truth_mask is not None:
                pixels[truth_mask] = (
                    pixels[truth_mask] * 0.5 + np.array([0, 255, 0]) * 0.5
                ).astype("uint8")
            shown = Image.fromarray(pixels).crop(crop)
            shown.thumbnail((290, 200))
            panel.paste(shown, (5, 35))
            ImageDraw.Draw(panel).text(
                (5, 5), f"f{index} p{j} {frame['camera']} reference/input", fill="black"
            )
            panels.append(panel)
        print(f"FRAME {index + 1}/{len(p['frames'])} {frame['camera']}", flush=True)
    for start in range(0, len(panels), 6):
        batch = panels[start : start + 6]
        page = Image.new("RGB", (900, 245 * len(batch)), "white")
        for i, panel in enumerate(batch):
            page.paste(panel, (0, 245 * i))
        page.save(out / f"review_{start // 6:02d}.png")
    write_json(
        out / "report.json",
        {
            "protocol": reference(w, prepared / "protocol.json"),
            "dataset": p["dataset"],
            "rows": rows,
            "energy_j": None,
            "energy_estimate_j": None,
            "device": capture_device_profile(),
            "provenance": capture_provenance(w, runtime_packages=("ultralytics", "torch", "numpy")),
            "limits": (
                "Unverified pseudo-labels. No student training. "
                "TRAIN-only control, not final evaluation."
            ),
        },
    )
    finish(out, tuple(f.name for f in out.iterdir() if f.is_file()))
    print("COMPLETE", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "prepare", "run"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--carpk", type=Path, help="Authorized CARPK_devkit/data directory")
    a = parser.parse_args()
    w = Path.cwd().resolve()
    if a.action == "acquire":
        acquire(w)
    elif a.action == "prepare":
        prepare(w, a.weights, a.carpk)
    else:
        run(w, a.prepared)
