"""Local PKLot preparation; dataset artifacts, not inference RunRecords."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from edge_ai.utils.artifacts import sha256_file, validate_digest, workspace_file
from edge_ai.utils.provenance import Provenance, capture_provenance
from edge_ai.utils.serialization import from_dict, positive, to_dict, validate_types

Split = Literal["train", "validation", "calibration", "test"]
CAMERAS = ("UFPR04", "UFPR05", "PUCPR")
CROP_METHOD = "RGB axis-aligned contour bounding box; inclusive extrema; no rotation/resize"
MASK_METHOD = "RGB contour bounding box; outside polygon black; inclusive extrema; no resize"


@dataclass(frozen=True)
class Selection:
    camera: Literal["UFPR04", "UFPR05", "PUCPR"]
    slot_ids: tuple[int, ...]
    day_splits: dict[str, Split]
    max_frames_per_day: int = 12
    unlabeled_policy: Literal["error", "preserve"] = "error"
    purpose: Literal["development", "development_only", "evaluation_only"] = "development"
    crop_mode: Literal["box", "polygon_mask"] = "box"

    def __post_init__(self) -> None:
        validate_types(self)
        if not self.slot_ids or tuple(sorted(set(self.slot_ids))) != self.slot_ids:
            raise ValueError("slot_ids must be nonempty, unique and sorted")
        for slot in self.slot_ids:
            positive(slot, "slot ID")
        if not self.day_splits:
            raise ValueError("explicit whole-day splits are required")
        for day in self.day_splits:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError("days must use YYYY-MM-DD")
        if (self.purpose == "development"
                and not {"train", "test"}.issubset(self.day_splits.values())):
            raise ValueError("at least one train day and one test day are required")
        if self.purpose == "evaluation_only" and set(self.day_splits.values()) != {"test"}:
            raise ValueError("evaluation-only selections must contain test days only")
        if self.purpose == "development_only" and set(self.day_splits.values()) != {
            "train", "validation", "calibration",
        }:
            raise ValueError("development-only requires train, validation and calibration only")
        positive(self.max_frames_per_day, "max_frames_per_day")


@dataclass(frozen=True)
class FileIdentity:
    path: str
    sha256: str

    def __post_init__(self) -> None:
        validate_types(self)
        if not self.path or Path(self.path).is_absolute() or ".." in Path(self.path).parts:
            raise ValueError("file paths must be confined and workspace-relative")
        validate_digest(self.sha256)

    def verify(self, workspace: Path, *, private: bool) -> Path:
        path = workspace_file(workspace, self.path, private=private)
        if sha256_file(path) != self.sha256:
            raise ValueError(f"SHA-256 mismatch: {self.path}")
        return path


@dataclass(frozen=True)
class ParkingSample:
    timestamp: str
    split: Split
    slot_id: int
    occupied: Literal[0, 1] | None
    image: FileIdentity
    annotation: FileIdentity
    polygon: tuple[tuple[int, int], ...]
    box: tuple[int, int, int, int]
    crop: FileIdentity
    occupancy_unavailable_reason: Literal["source annotation has no occupancy label"] | None = None

    def __post_init__(self) -> None:
        validate_types(self)
        timestamp = datetime.fromisoformat(self.timestamp)
        if timestamp.tzinfo is not None or timestamp.isoformat() != self.timestamp:
            raise ValueError("capture time must be canonical naive source-local time")
        positive(self.slot_id, "slot ID")
        if (self.occupied is None) != (self.occupancy_unavailable_reason is not None):
            raise ValueError("unlabeled occupancy requires an explicit unavailable reason")
        if len(set(self.polygon)) < 3 or self.box != contour_box(self.polygon):
            raise ValueError("invalid contour or crop box")


@dataclass(frozen=True)
class ParkingManifest:
    schema_version: Literal[1, 2, 3]
    selection: Selection
    source_root: str
    source_description: str
    source_metadata: FileIdentity | None
    provenance: Provenance
    samples: tuple[ParkingSample, ...]
    crop_method: Literal[
        "RGB axis-aligned contour bounding box; inclusive extrema; no rotation/resize",
        "RGB contour bounding box; outside polygon black; inclusive extrema; no resize",
    ] = CROP_METHOD
    timestamp_basis: Literal["source-local; timezone unspecified"] = (
        "source-local; timezone unspecified"
    )

    def __post_init__(self) -> None:
        validate_types(self)
        expected = MASK_METHOD if self.selection.crop_mode == "polygon_mask" else CROP_METHOD
        if self.crop_method != expected or (self.schema_version < 3 and expected != CROP_METHOD):
            raise ValueError("crop mode/method/schema mismatch")
        if self.schema_version == 1 and (
            self.selection.unlabeled_policy != "error"
            or any(s.occupied is None for s in self.samples)
        ):
            raise ValueError("legacy manifest schema 1 cannot preserve unlabeled occupancy")
        if not self.source_description.strip() or not self.samples:
            raise ValueError("source description and samples are required")
        root = Path(self.source_root)
        if root.is_absolute() or ".." in root.parts or not self.source_root:
            raise ValueError("source_root must be confined and workspace-relative")
        keys = [(s.timestamp, s.slot_id) for s in self.samples]
        if keys != sorted(set(keys)):
            raise ValueError("samples must be unique and chronological by timestamp/slot")
        frames: dict[str, list[ParkingSample]] = {}
        for sample in self.samples:
            if sample.occupied is None and self.selection.unlabeled_policy != "preserve":
                raise ValueError("unlabeled occupancy requires an explicit preserve policy")
            if self.selection.day_splits.get(sample.timestamp[:10]) != sample.split:
                raise ValueError("sample split disagrees with whole-day assignment")
            if not Path(sample.image.path).is_relative_to(root):
                raise ValueError("image escapes declared source root")
            if not Path(sample.annotation.path).is_relative_to(root):
                raise ValueError("annotation escapes declared source root")
            frames.setdefault(sample.timestamp, []).append(sample)
        seen_images: dict[str, str] = {}
        days: dict[str, int] = {}
        crops = set()
        for timestamp, samples in frames.items():
            if tuple(s.slot_id for s in samples) != self.selection.slot_ids:
                raise ValueError("each frame must contain every selected slot")
            if len({s.image for s in samples}) != 1 or len({s.annotation for s in samples}) != 1:
                raise ValueError("one timestamp must reference one image/XML pair")
            sample = samples[0]
            previous = seen_images.setdefault(sample.image.sha256, timestamp)
            if previous != timestamp:
                raise ValueError("duplicate source image content at different timestamps")
            day = timestamp[:10]
            days[day] = days.get(day, 0) + 1
            for entry in samples:
                if entry.crop.path in crops:
                    raise ValueError("duplicate crop path")
                crops.add(entry.crop.path)
        if set(days) != set(self.selection.day_splits):
            raise ValueError("a requested day has no frames")
        if max(days.values()) > self.selection.max_frames_per_day:
            raise ValueError("manifest exceeds frame limit")


def contour_box(polygon: tuple[tuple[int, int], ...]) -> tuple[int, int, int, int]:
    if len(set(polygon)) < 3 or any(x < 0 or y < 0 for x, y in polygon):
        raise ValueError("contour requires at least three distinct nonnegative points")
    area = sum(
        x * polygon[(i + 1) % len(polygon)][1] - y * polygon[(i + 1) % len(polygon)][0]
        for i, (x, y) in enumerate(polygon)
    )
    if area == 0:
        raise ValueError("contour has zero area")
    xs, ys = zip(*polygon)
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def parse_annotation(
    path: Path, camera: str, slot_ids: tuple[int, ...] | None, *, allow_unlabeled: bool = False,
):
    """Read explicit labels/contours; slot_ids=None reads all slots in the XML.

    Never infer a missing label as vacant.
    """
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("annotation is oversized or contains a DTD/entity declaration")
    text = raw.decode("utf-8-sig")
    root = ET.fromstring(text)
    if root.tag != "parking" or root.get("id", "").upper() != camera:
        raise ValueError("annotation camera mismatch")
    slots = {}
    for space in root.findall("space"):
        slot = int(space.attrib["id"])
        if slot in slots:
            raise ValueError("duplicate slot ID in annotation")
        slots[slot] = space
    selected = {}
    for slot in sorted(slots) if slot_ids is None else slot_ids:
        if slot not in slots:
            raise ValueError(f"missing requested slot {slot}")
        space = slots[slot]
        occupancy = space.get("occupied")
        if occupancy not in ("0", "1") and not (occupancy is None and allow_unlabeled):
            raise ValueError(f"missing/unknown occupancy for slot {slot}")
        polygon = tuple(
            (int(point.attrib["x"]), int(point.attrib["y"]))
            for point in space.findall("contour/*")
            if point.tag in ("point", "Point")
        )
        selected[slot] = (
            int(occupancy) if occupancy is not None else None, polygon, contour_box(polygon),
        )
    return selected


def _identity(workspace: Path, path: Path, *, private: bool) -> FileIdentity:
    relative = path.resolve(strict=True).relative_to(workspace).as_posix()
    checked = workspace_file(workspace, relative, private=private)
    return FileIdentity(relative, sha256_file(checked))


def crop_slot(image, box, polygon, mode):
    from PIL import Image, ImageDraw

    crop = image.crop(box)
    if mode == "polygon_mask":
        mask = Image.new("L", crop.size, 0)
        ImageDraw.Draw(mask).polygon([(x - box[0], y - box[1]) for x, y in polygon], fill=255)
        crop = Image.composite(crop, Image.new("RGB", crop.size, (0, 0, 0)), mask)
    return crop


def _json_bytes(value) -> bytes:
    return (json.dumps(to_dict(value), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _private(workspace: Path, path: Path) -> bool:
    return path.resolve().is_relative_to((workspace / "private").resolve())


def prepare_subset(
    workspace: Path, source_root: Path, selection: Selection, *, source_description: str,
    destination: Path | None = None,
) -> Path:
    from PIL import Image

    workspace = workspace.resolve(strict=True)
    source_root = (workspace / source_root).resolve(strict=True)
    if not source_root.is_relative_to(workspace) or not source_root.is_dir():
        raise ValueError("source root must be a directory inside the workspace")
    private = _private(workspace, source_root)
    parent = (workspace / ("private/data/camera_pv" if private else "data/camera_pv")).resolve()
    if not parent.is_relative_to(workspace) or _private(workspace, parent) != private:
        raise ValueError("preparation root escapes its routed workspace tree")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + uuid4().hex[:10]
    destination = (workspace / destination).resolve() if destination else parent / name
    if not destination.is_relative_to(parent) or destination == parent:
        raise ValueError("destination must be a new directory under the routed camera_pv data root")
    camera_root = (source_root / selection.camera).resolve(strict=True)
    if not camera_root.is_relative_to(source_root):
        raise ValueError("camera directory escapes source root")
    candidates: dict[str, list[tuple[str, Path]]] = {d: [] for d in selection.day_splits}
    for path in sorted(camera_root.rglob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        timestamp = datetime.strptime(path.stem, "%Y-%m-%d_%H_%M_%S").isoformat()
        day = timestamp[:10]
        if day in candidates:
            candidates[day].append((timestamp, path))
    if any(not frames for frames in candidates.values()):
        raise ValueError("a requested day has no source images")
    for frames in candidates.values():
        if len({timestamp for timestamp, _ in frames}) != len(frames):
            raise ValueError("duplicate source timestamp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    samples = []
    total_frames = sum(
        min(len(frames), selection.max_frames_per_day) for frames in candidates.values()
    )
    processed_frames = 0
    last_progress = time.monotonic()
    for day, frames in sorted(candidates.items()):
        for timestamp, path in sorted(frames)[:selection.max_frames_per_day]:
            image_id = _identity(workspace, path, private=private)
            xml_path = path.with_suffix(".xml")
            xml_id = _identity(workspace, xml_path, private=private)
            slots = parse_annotation(
                xml_path, selection.camera, selection.slot_ids,
                allow_unlabeled=selection.unlabeled_policy == "preserve",
            )
            with Image.open(path) as source:
                image = source.convert("RGB")
                for slot, (occupied, polygon, box) in slots.items():
                    if box[2] > image.width or box[3] > image.height:
                        raise ValueError("contour lies outside the image")
                    crop = destination / "crops" / day / f"{path.stem}_{slot:03d}.png"
                    crop.parent.mkdir(parents=True, exist_ok=True)
                    with crop.open("xb") as stream:
                        crop_slot(image, box, polygon, selection.crop_mode).save(
                            stream, format="PNG",
                        )
                    samples.append(ParkingSample(
                        timestamp, selection.day_splits[day], slot, occupied, image_id, xml_id,
                        polygon, box, _identity(workspace, crop, private=private),
                        "source annotation has no occupancy label" if occupied is None else None,
                    ))
            processed_frames += 1
            if time.monotonic() - last_progress >= 10:
                print(f"Prepared {processed_frames}/{total_frames} frames; {len(samples)} crops",
                      flush=True)
                last_progress = time.monotonic()
    metadata = source_root / "source.json"
    manifest = ParkingManifest(
        3 if selection.crop_mode == "polygon_mask" else 2,
        selection, source_root.relative_to(workspace).as_posix(), source_description,
        _identity(workspace, metadata, private=private) if metadata.exists() else None,
        capture_provenance(workspace, runtime_packages=("Pillow",)), tuple(samples),
        MASK_METHOD if selection.crop_mode == "polygon_mask" else CROP_METHOD,
    )
    payload = _json_bytes(manifest)
    with (destination / "manifest.json").open("xb") as stream:
        stream.write(payload)
    _verify_files(workspace, destination, manifest)
    with (destination / "complete.json").open("xb") as stream:
        stream.write(_json_bytes({"manifest_sha256": hashlib.sha256(payload).hexdigest()}))
    return destination


def load_manifest(workspace: Path, prepared: Path) -> ParkingManifest:
    """Read completion/manifest identity; consumers still verify the assets they use."""
    workspace = workspace.resolve(strict=True)
    prepared = (workspace / prepared).resolve(strict=True)
    if not prepared.is_relative_to(workspace):
        raise ValueError("prepared directory escapes workspace")
    private = _private(workspace, prepared)
    complete = json.loads((prepared / "complete.json").read_text(encoding="utf-8"))
    manifest_path = workspace_file(
        workspace, (prepared / "manifest.json").relative_to(workspace).as_posix(), private=private,
    )
    if complete != {"manifest_sha256": sha256_file(manifest_path)}:
        raise ValueError("manifest completion hash mismatch")
    manifest = from_dict(ParkingManifest, json.loads(manifest_path.read_text(encoding="utf-8")))
    return manifest


def verify_subset(workspace: Path, prepared: Path) -> ParkingManifest:
    """Verify sources, XML semantics and RGB crop pixels, not just output hashes."""
    workspace = workspace.resolve(strict=True)
    prepared = (workspace / prepared).resolve(strict=True)
    manifest = load_manifest(workspace, prepared)
    _verify_files(workspace, prepared, manifest)
    return manifest


def _verify_files(workspace: Path, prepared: Path, manifest: ParkingManifest) -> None:
    from PIL import Image

    private = _private(workspace, prepared)
    if manifest.source_metadata:
        metadata_path = manifest.source_metadata.verify(workspace, private=private)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        downloads = {entry["path"]: entry["sha256"] for entry in metadata["downloaded_files"]}
        for sample in manifest.samples:
            for identity in (sample.image, sample.annotation):
                path = Path(identity.path).relative_to(manifest.source_root).as_posix()
                if downloads.get(path) != identity.sha256:
                    raise ValueError("source file disagrees with download provenance")
    groups: dict[str, list[ParkingSample]] = {}
    for sample in manifest.samples:
        groups.setdefault(sample.timestamp, []).append(sample)
    for timestamp, samples in groups.items():
        first = samples[0]
        image_path = first.image.verify(workspace, private=private)
        xml_path = first.annotation.verify(workspace, private=private)
        if image_path.stem != datetime.fromisoformat(timestamp).strftime("%Y-%m-%d_%H_%M_%S"):
            raise ValueError("timestamp disagrees with source image name")
        if xml_path != image_path.with_suffix(".xml"):
            raise ValueError("annotation is not the matching source XML")
        slots = parse_annotation(
            xml_path, manifest.selection.camera, manifest.selection.slot_ids,
            allow_unlabeled=manifest.selection.unlabeled_policy == "preserve",
        )
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            for sample in samples:
                if slots[sample.slot_id] != (sample.occupied, sample.polygon, sample.box):
                    raise ValueError("sample label/geometry disagrees with source annotation")
                if sample.box[2] > image.width or sample.box[3] > image.height:
                    raise ValueError("contour lies outside the image")
                crop_path = sample.crop.verify(workspace, private=private)
                if not crop_path.is_relative_to(prepared / "crops"):
                    raise ValueError("crop escapes preparation directory")
                expected = crop_slot(
                    image, sample.box, sample.polygon, manifest.selection.crop_mode,
                )
                with Image.open(crop_path) as crop:
                    if crop.mode != "RGB" or crop.size != expected.size:
                        raise ValueError("crop mode/size mismatch")
                    if crop.tobytes() != expected.tobytes():
                        raise ValueError("crop pixels disagree with source image")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--source-root", type=Path, required=True)
    prepare.add_argument("--selection", type=Path, required=True)
    prepare.add_argument("--source-description", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "prepare":
        selection = from_dict(Selection, json.loads(args.selection.read_text(encoding="utf-8")))
        result = prepare_subset(
            workspace, args.source_root, selection, source_description=args.source_description,
        )
        print(f"Prepared: {result.relative_to(workspace).as_posix()}")
    else:
        result = verify_subset(workspace, args.prepared)
        print(f"Verified {len(result.samples)} crops")


if __name__ == "__main__":
    main()
