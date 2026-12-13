"""Read-only categorization of frozen segmentation failures; no policy fitting."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.segmentation import (
    SegmentationSpec,
    VehicleMask,
    duplicate_groups,
    mask_intersection,
    visible_union,
)
from applications.camera_pv.segmentation_quality import clip, grouped, match, region, truth, verify
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict

ASSESSMENT = Path(
    "artifacts/camera_pv_segmentation_finetune_assessment/20261211T211400860492Z_fde4bdb7ab"
)


def pair_facts(pred, target):
    intersection = mask_intersection(pred, target)
    pa, ga = int(pred.mask.sum()), int(target.mask.sum())
    return {
        "iou": intersection / (pa + ga - intersection),
        "prediction_inside_truth": intersection / pa,
        "truth_covered": intersection / ga,
        "intersection": intersection,
    }


def categorize(gt, predictions, matches):
    paired_gt = {m["truth"] for m in matches}
    paired_predictions = {m["prediction"] for m in matches}
    fp, fn = [], []
    for i, pred in enumerate(predictions):
        if i in paired_predictions:
            continue
        values = [pair_facts(pred, target) for target in gt]
        best = max(range(len(gt)), key=lambda j: values[j]["iou"]) if gt else None
        facts = (
            values[best]
            if best is not None
            else {"iou": 0, "prediction_inside_truth": 0, "truth_covered": 0, "intersection": 0}
        )
        if facts["iou"] >= 0.5:
            category = "duplicate_at_match_iou"
        elif facts["prediction_inside_truth"] >= 0.5 and best in paired_gt:
            category = "fragment_of_already_matched_car"
        elif facts["intersection"] > 0:
            category = "overlaps_car_but_bad_outline"
        else:
            category = "no_overlap_with_annotated_car"
        fp.append(
            {
                "prediction": i,
                "truth": best,
                "category": category,
                "confidence": pred.confidence,
                "box": pred.box,
                **facts,
            }
        )
    for j, target in enumerate(gt):
        if j in paired_gt:
            continue
        values = [pair_facts(pred, target) for pred in predictions]
        best = max(range(len(predictions)), key=lambda i: values[i]["iou"]) if predictions else None
        facts = values[best] if best is not None else {"iou": 0}
        category = (
            "shared_prediction_or_assignment"
            if facts["iou"] >= 0.5
            else "outline_below_match_iou"
            if facts["iou"] >= 0.1
            else "no_prediction_with_iou_0_1"
        )
        fn.append(
            {"truth": j, "prediction": best, "category": category, "box": target.box, **facts}
        )
    return fp, fn


def run(w):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    assessment, _ = read_document(w, ASSESSMENT, "report.json")
    report_path = Path(assessment["results"]["candidate"]["report"]["path"])
    report, _ = read_document(w, report_path.parent, "report.json")
    protocol, _ = read_document(w, Path(report["protocol"]["path"]).parent, "protocol.json")
    verify(w, protocol)
    output = reserve(w, "camera_pv_segmentation_diagnosis", False)
    frames, examples = [], defaultdict(list)
    checked = 0
    for index, frame in enumerate(protocol["frames"]):
        checkpoint = report_path.parent / f"frame_{index:03d}"
        row, _ = read_document(w, checkpoint, "metrics.json")
        roi = region(frame["metadata"])
        gt = truth(frame, roi)
        raw = row["variants"]["tiled"]["raw"]
        items = []
        with np.load(w / checkpoint / "tiled_masks.npz", allow_pickle=False) as arrays:
            for r in raw["raw_instances"]:
                mask = arrays[r["mask_array"]]
                assert hashlib.sha256(mask.tobytes()).hexdigest() == r["mask_sha256"]
                items.append(
                    VehicleMask(
                        r["label"],
                        r["confidence"],
                        tuple(r["box"]),
                        mask,
                        r["call_id"],
                        r["touches_internal_tile_edge"],
                    )
                )
                checked += 1
        spec = from_dict(SegmentationSpec, protocol["spec"])
        pred = grouped(items, roi, spec)
        links = []
        for group in duplicate_groups(items, spec.duplicate_mask_fraction):
            if (
                clip(visible_union([items[i] for i in group], (roi.shape[1], roi.shape[0])), roi)
                is not None
            ):
                raw_targets = set()
                for i in group:
                    values = [pair_facts(items[i], target)["iou"] for target in gt]
                    if values and max(values) >= 0.5:
                        raw_targets.add(int(np.argmax(values)))
                links.append(
                    {
                        "raw_ids": group,
                        "seam": any(items[i].touches_internal_tile_edge for i in group),
                        "calls": sorted({items[i].call_id for i in group}),
                        "raw_members_match_distinct_cars": sorted(raw_targets),
                    }
                )
        assert len(links) == len(pred)
        m = match(gt, pred)
        assert m == row["variants"]["tiled"]["metrics"]["mask"]
        fp, fn = categorize(gt, pred, m["matches"])
        for error in fp:
            error.update(links[error["prediction"]])
        frames.append(
            {
                "index": index,
                "camera": frame["camera"],
                "weather": frame["weather"],
                "image": frame["image"],
                "fp": fp,
                "fn": fn,
            }
        )
        for kind, errors in (("fp", fp), ("fn", fn)):
            for error in errors:
                key = kind + "_" + error["category"]
                current = examples[key]
                if len([v for v in current if v[2]["camera"] == frame["camera"]]) < 2 and not any(
                    v[0] == index for v in current
                ):
                    examples[key].append((index, error, frame, pred, gt))
        print(f"Diagnosed {index + 1}/18", flush=True)
    counts = {
        kind: dict(Counter(e["category"] for f in frames for e in f[kind])) for kind in ("fp", "fn")
    }
    score_summary = {}
    for category in counts["fp"]:
        errors = [e for f in frames for e in f["fp"] if e["category"] == category]
        score_summary[category] = {
            "confidence_median": float(np.median([e["confidence"] for e in errors])),
            "seam": sum(e["seam"] for e in errors),
        }
    names = []
    for key, values in examples.items():
        canvas = Image.new("RGB", (960, ((len(values) + 1) // 2) * 360), "white")
        for n, (index, error, frame, pred, gt) in enumerate(values):
            image = cv2.imread(str(w / frame["image"]["path"]))
            x, y, right, bottom = error["box"]
            left, top = max(0, x - 70), max(0, y - 70)
            endx, endy = min(image.shape[1], right + 70), min(image.shape[0], bottom + 70)
            for item in gt:
                a, b, _, _ = item.box
                contours, _ = cv2.findContours(
                    item.mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(
                    image, [c + np.array([[[a, b]]]) for c in contours], -1, (0, 255, 0), 1
                )
            for item in pred:
                a, b, c, d = item.box
                cv2.rectangle(image, (a, b), (c - 1, d - 1), (0, 180, 255), 1)
            cv2.rectangle(image, (x, y), (right - 1, bottom - 1), (0, 0, 255), 2)
            panel = Image.fromarray(cv2.cvtColor(image[top:endy, left:endx], cv2.COLOR_BGR2RGB))
            panel.thumbnail((480, 330))
            position = ((n % 2) * 480, (n // 2) * 360 + 25)
            canvas.paste(panel, position)
            ImageDraw.Draw(canvas).text(
                ((n % 2) * 480 + 4, (n // 2) * 360 + 5),
                f"frame {index} {frame['camera']} IoU={error['iou']:.2f}",
                fill="black",
            )
        name = key + ".png"
        canvas.save(output / name)
        names.append(name)
    assert sum(counts["fp"].values()) == 196 and sum(counts["fn"].values()) == 99
    write_json(
        output / "report.json",
        {
            "assessment": reference(w, ASSESSMENT / "report.json"),
            "source_report": reference(w, report_path),
            "counts": counts,
            "scores": score_summary,
            "frames": frames,
            "verified_masks": checked,
            "code": reference(w, Path("applications/camera_pv/segmentation_diagnosis.py")),
            "provenance": capture_provenance(w),
            "limits": "Descriptive post-TEST audit, no threshold/merging fit, no new inference. "
            "Overlap categories are geometric proxies, not verified error causes. "
            "No-overlap predictions may expose unlabeled objects; visually inspect.",
        },
    )
    lines = [
        "# Diagnoza segmentacji po douczaniu",
        "",
        "Bez uczenia, nowych predykcji i zmiany progów.",
        "",
        "## Kategorie geometryczne",
        "",
        str(counts),
        "",
        str(score_summary),
        "",
        "Zielone obrysy: oznaczenia; żółte ramki: przewidywania; czerwone: analizowany przypadek.",
        "",
    ]
    for name in names:
        lines += [f"### {name[:-4]}", "", f"![Przykłady]({name})", ""]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    finish(output, ("report.json", "report.md", *names))
    print(output, counts, score_summary, flush=True)
    return output


if __name__ == "__main__":
    run(Path.cwd().resolve())
