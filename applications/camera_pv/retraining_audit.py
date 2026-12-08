"""Reconstruct representative failures before the single multiview retraining run."""

import argparse
import hashlib
from pathlib import Path

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.pklot import FileIdentity, contour_box, crop_slot
from applications.camera_pv.train import write_json
from edge_ai.datasets.classification import ImageTransform
from edge_ai.utils.provenance import capture_provenance


def select_examples(rows):
    result = []
    for group in ("new_slots_6_40", "new_camera_UFPR04"):
        for kind in ("false_free", "false_busy", "correct"):
            candidates = [
                r
                for r in rows
                if r["group"] == group
                and r["label"] is not None
                and (
                    "correct"
                    if r["argmax"] == r["label"]
                    else "false_free"
                    if r["argmax"] == 0
                    else "false_busy"
                )
                == kind
            ]
            candidates.sort(key=lambda r: (r["timestamp"], r["slot_id"]))
            if candidates:
                result.extend({**r, "audit_kind": kind} for r in uniform(candidates, 3))
    controls = [r for r in rows if r["group"] == "known_slots_1_5"]
    if controls:
        result.extend({**r, "audit_kind": "known_control"} for r in uniform(controls, 2))
    return result


def run(workspace: Path, source: Path) -> Path:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    workspace = workspace.resolve(strict=True)
    value, private = read_document(workspace, source, "report.json")
    selected = select_examples(value["predictions"])
    output = reserve(workspace, "camera_pv_retraining_audit", private)
    files, examples = [], []
    font = ImageFont.load_default(size=15)
    for start in range(0, len(selected), 5):
        sheet = Image.new("RGB", (1100, 5 * 240), "#eef0f3")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(selected[start : start + 5]):
            path = FileIdentity(**row["image"]).verify(workspace, private=private)
            FileIdentity(**row["annotation"]).verify(workspace, private=private)
            with Image.open(path) as raw:
                image = raw.convert("RGB")
            polygon = [tuple(p) for p in row["polygon"]]
            box = contour_box(tuple(polygon))
            masked = crop_slot(image, box, polygon, "polygon_mask")
            tensor = ImageTransform().apply_image(masked)
            if hashlib.sha256(tensor.tobytes()).hexdigest() != row["input_sha256"]:
                raise ValueError("audited preprocessing does not reproduce original input")
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            context_box = (
                max(0, x1 - width),
                max(0, y1 - height),
                min(image.width, x2 + width),
                min(image.height, y2 + height),
            )
            ImageDraw.Draw(image).line([*polygon, polygon[0]], fill="#00ffdd", width=3)
            input_image = Image.fromarray(
                np.rint(((tensor[0].transpose(1, 2, 0) + 1) / 2) * 255).astype("uint8")
            )
            y = index * 240
            caption = f"{row['camera']} {row['timestamp']} slot {row['slot_id']}: "
            caption += f"{row['audit_kind']}; truth={row['label']}, argmax={row['argmax']}"
            draw.text((8, y + 5), caption, font=font, fill="black")
            previews = (
                (image, (260, 180)),
                (image.crop(context_box), (330, 180)),
                (masked, (210, 180)),
                (input_image.resize((180, 180)), (180, 180)),
            )
            for x, (preview, size), title in zip(
                (5, 280, 630, 870),
                previews,
                ("full frame", "context", "masked crop", "64x64 input"),
            ):
                draw.text((x, y + 28), title, font=font, fill="black")
                tile = ImageOps.contain(preview, size)
                sheet.paste(tile, (x, y + 55))
            examples.append(
                {**row, "box": box, "context_box": context_box, "input_sha256_reproduced": True}
            )
        name = f"sheet_{start // 5 + 1:02d}.png"
        sheet.save(output / name)
        files.append(name)
    write_json(
        output / "audit.json",
        {
            "source": reference(workspace, source / "report.json", private=private),
            "examples": examples,
            "scope": "provisional visual audit, not corrected labels",
            "all_input_hashes_reproduced": True,
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("audit.json", *files))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    print(run(Path.cwd(), args.source).relative_to(Path.cwd()).as_posix(), flush=True)
