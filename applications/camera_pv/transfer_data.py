"""Immutable uint8 ROI banks for transfer learning; source roles remain explicit."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.pklot import FileIdentity
from applications.camera_pv.roi_inputs import crop_with_coverage, read_slots
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.datasets.classification import ImageTransform
from edge_ai.utils.provenance import capture_provenance

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalize(pixels):
    import torch

    value = torch.from_numpy(pixels.copy()).float().div_(255)
    return (value - value.new_tensor(MEAN).view(1, 3, 1, 1)) / value.new_tensor(STD).view(
        1, 3, 1, 1
    )


@dataclass
class Bank:
    images: object
    rows: list[dict]
    path: Path

    def gather(self, indices):
        return normalize(self.images[indices])


def load_bank(workspace: Path, path: Path) -> Bank:
    import numpy as np

    document, _ = read_document(workspace, path, "bank.json")
    images = np.load(workspace / document["images"]["path"], mmap_mode="r")
    if images.shape != (len(document["rows"]), 3, 96, 96) or images.dtype != np.uint8:
        raise ValueError("unexpected bank shape/dtype")
    return Bank(images, document["rows"], path)


def save_bank(
    workspace: Path,
    rows: list[dict],
    producer,
    kind: str,
    inputs: dict,
    private=False,
    exclusions=None,
):
    import numpy as np

    if not rows or len({(r["camera"], r["timestamp"], r["slot_id"]) for r in rows}) != len(rows):
        raise ValueError("nonempty unique source targets required")
    if len({r["role"] for r in rows}) != 1:
        raise ValueError("a bank cannot mix training/evaluation roles")
    output = reserve(workspace, kind, private)
    path = output / "images.npy"
    pixels = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.uint8, shape=(len(rows), 3, 96, 96)
    )
    saved = []
    for index, (row, image) in enumerate(producer()):
        if index >= len(rows) or any(
            row[k] != rows[index][k] for k in ("camera", "timestamp", "slot_id", "label", "role")
        ):
            raise ValueError("ROI producer changed the ordered source identities")
        pixels[index] = image
        value = normalize(image[None]).numpy()
        saved.append(
            {
                **row,
                "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "parent_input_sha256": row.get("input_sha256"),
                "input_sha256": hashlib.sha256(value.tobytes()).hexdigest(),
            }
        )
        if (index + 1) % 4000 == 0:
            print(kind, f"{index + 1}/{len(rows)} crops", flush=True)
    if len(saved) != len(rows):
        raise ValueError("ROI producer omitted selected targets")
    pixels.flush()
    del pixels
    write_json(
        output / "bank.json",
        {
            "rows": saved,
            "images": reference(workspace, path, private=private),
            "inputs": inputs,
            "exclusions": exclusions or [],
            "transform": {
                "side": 96,
                "mean": MEAN,
                "std": STD,
                "method": "native masked ROI -> bilinear letterbox RGB96 -> uint8 -> "
                "ImageNet normalization",
            },
            "provenance": capture_provenance(
                workspace, runtime_packages=("numpy", "Pillow", "torch")
            ),
        },
    )
    close(output)
    return output


def pklot_bank(
    workspace: Path,
    frames: list[dict],
    role: str,
    inputs: dict,
    selected_rows: list[dict] | None = None,
    private=False,
) -> Path:
    import numpy as np
    from PIL import Image

    selected_frames = [f for f in frames if f["role"] == role]
    frame_map = {(f["camera"], f["timestamp"]): f for f in selected_frames}
    if len(frame_map) != len(selected_frames):
        raise ValueError("duplicate source frame")
    targets, slots_by_frame, exclusions = [], {}, []
    if selected_rows is None:
        for key, frame in frame_map.items():
            xml = FileIdentity(**frame["annotation"]).verify(workspace, private=private)
            slots, invalid = read_slots(xml, frame["camera"])
            exclusions.extend({"camera": key[0], "timestamp": key[1], **r} for r in invalid)
            slots_by_frame[key] = slots
            targets.extend(
                {
                    "camera": key[0],
                    "timestamp": key[1],
                    "slot_id": slot,
                    "label": value[0],
                    "role": role,
                }
                for slot, value in sorted(slots.items())
                if value[0] is not None
            )
            exclusions.extend(
                {
                    "camera": key[0],
                    "timestamp": key[1],
                    "slot_id": slot,
                    "label": None,
                    "reason": "unlabeled",
                }
                for slot, value in slots.items()
                if value[0] is None
            )
    else:
        if role != "train" or any(r.get("role") != "train" for r in selected_rows):
            raise ValueError("sampling pool can only select training sources")
        targets = [{**r, "role": role} for r in selected_rows]
    ordered_frames = defaultdict(list)
    for row in targets:
        key = row["camera"], row["timestamp"]
        if key not in frame_map:
            raise ValueError("target source belongs to another role")
        ordered_frames[key].append(row)
    if [r for rs in ordered_frames.values() for r in rs] != targets:
        raise ValueError("source pool must preserve contiguous frame groups")

    def produce():
        transform = ImageTransform(size=(96, 96), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
        for key, rows in ordered_frames.items():
            frame = frame_map[key]
            image_path = FileIdentity(**frame["image"]).verify(workspace, private=private)
            xml = FileIdentity(**frame["annotation"]).verify(workspace, private=private)
            slots = slots_by_frame.get(key) or read_slots(xml, frame["camera"])[0]
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                for row in rows:
                    slot = slots[row["slot_id"]]
                    if slot[0] != row["label"]:
                        raise ValueError("selected occupancy changed")
                    # Original contour policy, no context expansion or label correction.
                    crop, _, box, polygon = crop_with_coverage(image, slot[1], slot[2], 0.0)
                    if selected_rows is not None:
                        old = ImageTransform().apply_image(crop)[0]
                        if hashlib.sha256(old.tobytes()).hexdigest() != row["input_sha256"]:
                            raise ValueError(
                                "selected source differs from the original RGB64 input"
                            )
                    raw = np.rint(transform.apply_image(crop)[0] * 255).astype(np.uint8)
                    yield (
                        {
                            **row,
                            "box": box,
                            "polygon": polygon,
                            "source_sha256": frame["image"]["sha256"],
                        },
                        raw,
                    )

    return save_bank(
        workspace, targets, produce, f"camera_pv_transfer_{role}", inputs, private, exclusions
    )
