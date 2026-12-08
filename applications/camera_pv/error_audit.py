"""Post-test visual diagnostics from frozen predictions; no inference or label changes."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.pklot import FileIdentity, crop_slot, parse_annotation
from applications.camera_pv.train import write_json
from edge_ai.datasets.classification import ImageTransform
from edge_ai.utils.provenance import capture_provenance


def select_cases(rows: list[dict], threshold: float) -> list[dict]:
    errors = [r for r in rows if r["label"] == 1 and r["free_score"] >= threshold]
    errors.sort(
        key=lambda r: (
            0 if r["camera"] == "UFPR05" and r["timestamp"].startswith("2013-04-15") else 1,
            r["camera"],
            r["timestamp"],
            r["slot_id"],
        )
    )
    controls = []
    for camera, slot in sorted({(r["camera"], r["slot_id"]) for r in errors}):
        anchor = next(r for r in errors if r["camera"] == camera and r["slot_id"] == slot)
        stamp = datetime.fromisoformat(anchor["timestamp"])
        for label in (1, 0):
            candidates = [
                r
                for r in rows
                if r["camera"] == camera
                and r["slot_id"] == slot
                and r["label"] == label
                and (0 if r["free_score"] >= threshold else 1) == label
            ]
            if candidates:
                nearest = min(
                    candidates,
                    key=lambda r: (
                        abs((datetime.fromisoformat(r["timestamp"]) - stamp).total_seconds()),
                        r["timestamp"],
                    ),
                )
                controls.append(
                    {**nearest, "audit_kind": "occupied_control" if label else "free_control"}
                )
    return [{**r, "audit_kind": "false_free"} for r in errors] + controls


def run(workspace: Path, assessment_path: Path) -> Path:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    workspace = workspace.resolve(strict=True)
    assessment, private = read_document(workspace, assessment_path, "assessment.json")
    for key in ("data", "decision", "trained"):
        ref = assessment[key]
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("frozen assessment input identity mismatch")
    data, data_private = read_document(
        workspace, Path(assessment["data"]["path"]).parent, "manifest.json"
    )
    decision, decision_private = read_document(
        workspace,
        Path(assessment["decision"]["path"]).parent,
        "decision.json",
    )
    private |= data_private or decision_private
    threshold = decision["threshold"]
    if threshold is None:
        raise ValueError("visual false-free audit requires an existing frozen operating threshold")
    frames = {(f["camera"], f["timestamp"]): f for f in data["frames"] if f["role"] == "test"}
    rows = assessment["predictions"]["multiview"]
    selected = select_cases(rows, threshold)
    if not selected:
        raise ValueError("no false-free errors to inspect")
    output = reserve(workspace, "camera_pv_error_audit", private)
    font = ImageFont.load_default(size=15)
    examples, files = [], []
    for start in range(0, len(selected), 5):
        batch = selected[start : start + 5]
        sheet = Image.new("RGB", (1300, len(batch) * 250), "#f0f1f3")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(batch):
            frame = frames[(row["camera"], row["timestamp"])]
            path = FileIdentity(**frame["image"]).verify(workspace, private=private)
            xml = FileIdentity(**frame["annotation"]).verify(workspace, private=private)
            label, polygon, box = parse_annotation(
                xml,
                row["camera"],
                (row["slot_id"],),
                allow_unlabeled=True,
            )[row["slot_id"]]
            if label != row["label"]:
                raise ValueError("stored evaluation label differs from source XML")
            with Image.open(path) as raw:
                image = raw.convert("RGB")
            crop = image.crop(box)
            masked = crop_slot(image, box, polygon, "polygon_mask")
            tensor = ImageTransform().apply_image(masked)
            if hashlib.sha256(tensor.tobytes()).hexdigest() != row["input_sha256"]:
                raise ValueError("audit input differs from evaluated tensor")
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            context_box = (
                max(0, x1 - width),
                max(0, y1 - height),
                min(image.width, x2 + width),
                min(image.height, y2 + height),
            )
            marked = image.copy()
            ImageDraw.Draw(marked).line([*polygon, polygon[0]], fill="#00ffff", width=3)
            input_image = Image.fromarray(
                np.rint(((tensor[0].transpose(1, 2, 0) + 1) / 2) * 255).astype("uint8"),
            )
            case_id = f"case_{start + index + 1:03d}"
            y = index * 250
            draw.text(
                (8, y + 5),
                f"{case_id} {row['camera']} {row['timestamp']} "
                f"slot {row['slot_id']} {row['audit_kind']} XML={label} "
                f"p_free={row['free_score']:.8f}",
                font=font,
                fill="black",
            )
            previews = (
                (marked, (240, 180)),
                (marked.crop(context_box), (360, 180)),
                (crop, (200, 180)),
                (masked, (200, 180)),
                (input_image.resize((160, 160), Image.Resampling.NEAREST), (160, 160)),
            )
            for x, (preview, size), title in zip(
                (5, 255, 630, 845, 1070),
                previews,
                ("full", "target/context", "raw box", "masked", "64x64"),
            ):
                draw.text((x, y + 30), title, font=font, fill="black")
                sheet.paste(ImageOps.contain(preview, size), (x, y + 58))
            examples.append(
                {
                    **row,
                    "case_id": case_id,
                    "sheet": f"sheet_{start // 5 + 1:02d}.png",
                    "image": frame["image"],
                    "annotation": frame["annotation"],
                    "weather": frame["weather"],
                    "box": box,
                    "polygon": polygon,
                    "context_box": context_box,
                    "input_hash_reproduced": True,
                }
            )
        name = f"sheet_{start // 5 + 1:02d}.png"
        sheet.save(output / name)
        files.append(name)
    write_json(
        output / "audit.json",
        {
            "scope": "Post-test descriptive visual audit; test is now inspected. No training, "
            "new inference, threshold fitting, relabeling or corrected quality metrics.",
            "source": reference(workspace, assessment_path / "assessment.json", private=private),
            "data": assessment["data"],
            "decision": assessment["decision"],
            "trained": assessment["trained"],
            "threshold": threshold,
            "examples": examples,
            "case_counts": dict(Counter(r["audit_kind"] for r in examples)),
            "selection": "Every frozen-threshold false-free error on both cameras; Apr15 first. "
            "Per affected camera/slot: nearest correct occupied and free test example "
            "by absolute timestamp distance to first error, when available.",
            "code": [
                reference(workspace, Path(p))
                for p in (
                    "applications/camera_pv/error_audit.py",
                    "applications/camera_pv/pklot.py",
                    "src/edge_ai/datasets/classification.py",
                )
            ],
            "provenance": capture_provenance(workspace, runtime_packages=("numpy", "Pillow")),
        },
    )
    finish(output, ("audit.json", *files))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", type=Path, required=True)
    args = parser.parse_args()
    print(run(Path.cwd(), args.assessment).relative_to(Path.cwd()).as_posix(), flush=True)
