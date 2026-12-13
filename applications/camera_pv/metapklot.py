"""Pinned public vehicle annotations and metadata-only local image selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path, PurePosixPath

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

REPOSITORY = "https://github.com/DSBD-Research/MetaPKLot-Dataset"
ASSETS = {
    "PUCPR": ("pucpr_cars.tar.xz", 3194472, "b2b135f59d832bae84538b0d686e2587e06bd7e4"),
    "UFPR04": ("ufpr04_cars.tar.xz", 1426408, "a208873ead0b4907ec56f601e815ecbe55d1ee05"),
    "UFPR05": ("ufpr05_cars.tar.xz", 1593204, "72f66fe8b319f5843ff9734e6f2da855656a9700"),
}


def acquire(workspace: Path, *, opener=urllib.request.urlopen) -> Path:
    output = reserve(workspace, "camera_pv_metapklot_annotations", False)
    sources = []
    for camera, (name, expected_size, expected_blob) in ASSETS.items():
        url = f"https://raw.githubusercontent.com/DSBD-Research/MetaPKLot-Dataset/main/annotations/original/cars/PKLot/{name}"
        target = output / name
        with opener(url, timeout=40) as response, target.open("xb") as stream:
            count = 0
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > expected_size:
                    raise ValueError("annotation download exceeds pinned size")
                stream.write(chunk)
        content = target.read_bytes()
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if len(content) != expected_size or blob != expected_blob:
            raise ValueError("upstream Git blob/size mismatch; preserve bytes and review")
        sources.append({"camera": camera, "url": url, "git_blob_sha1": blob,
                        "bytes": len(content), "archive": reference(workspace, target)})
    write_json(output / "source.json", {
        "repository": REPOSITORY, "sources": sources,
        "terms": "PKLot source images CC BY4.0; retain MetaPKLot authors/citation. "
                 "Annotations from public official repository; no blanket license inferred.",
        "provenance": capture_provenance(workspace),
    })
    finish(output, ("source.json", *(row[0] for row in ASSETS.values())))
    return output


def read_annotations(path: Path) -> dict:
    """Never extract archive entries to disk; reject links/traversal/oversized JSON."""
    with tarfile.open(path, "r:xz") as archive:
        files = []
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if member.issym() or member.islnk() or ".." in parts or member.name.startswith("/"):
                raise ValueError("unsafe annotation archive member")
            if member.isfile():
                if not member.name.endswith(".json") or member.size > 300 * 1024**2:
                    raise ValueError("unexpected annotation archive file")
                files.append(member)
        if len(files) != 1:
            raise ValueError("one COCO vehicle JSON required per camera")
        stream = archive.extractfile(files[0])
        if stream is None:
            raise ValueError("missing annotation payload")
        with stream:
            document = json.load(stream)
    if not {"images", "annotations", "categories"} <= document.keys():
        raise ValueError("COCO vehicle annotation structure missing")
    return document


def canonical_image_path(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError("invalid upstream image path")
    parts = path.parts
    if parts and parts[0] == "PKLot":
        parts = parts[1:]
        path = PurePosixPath(*parts)
    if len(parts) != 4 or parts[0] not in ASSETS or parts[1] not in (
        "Sunny", "Cloudy", "Rainy",
    ) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}\.jpg", parts[-1]):
        raise ValueError("unexpected PKLot camera/weather/date/name")
    if parts[2] != parts[-1][:10]:
        raise ValueError("upstream image date differs from folder")
    return path.as_posix()


def local_index(workspace: Path) -> dict[str, list[Path]]:
    """Use rg for a bounded public-tree index; never search private or model caches."""
    import subprocess

    completed = subprocess.run(
        ["rg", "--files", "data", "artifacts", "-g", "*.jpg"], cwd=workspace,
        capture_output=True, text=True, check=True, timeout=60,
    )
    result: dict[str, list[Path]] = defaultdict(list)
    for relative in completed.stdout.splitlines():
        path = Path(relative)
        parts = path.parts
        for i, part in enumerate(parts):
            if part in ASSETS and len(parts[i:]) == 4:
                try:
                    key = canonical_image_path(PurePosixPath(*parts[i:]).as_posix())
                except ValueError:
                    continue
                result[key].append(path)
    return dict(result)


def quantiles(values: list, count: int) -> list:
    if len(values) < count or count < 1:
        raise ValueError("insufficient distinct metadata candidates")
    return [values[((i + 1) * len(values)) // (count + 1)] for i in range(count)]


def select_frames(documents, local, plan, excluded_days) -> list[dict]:
    """No annotations, occupancy or pixels influence frame/date selection."""
    output = []
    for camera in plan["cameras"]:
        images = documents[camera]["images"]
        for weather in plan["weather"]:
            by_day = defaultdict(list)
            for image in images:
                key = canonical_image_path(image["file_name"])
                _, kind, day, _ = key.split("/")
                if kind != weather or key not in local or (camera, day) in excluded_days:
                    continue
                by_day[day].append(image)
            days = [day for day in sorted(by_day)
                    if len(by_day[day]) >= plan["frames_per_day"]]
            for day in quantiles(days, plan["days_per_camera_weather"]):
                frames = sorted(by_day[day], key=lambda row: row["file_name"])
                for image in quantiles(frames, plan["frames_per_day"]):
                    output.append({"camera": camera, "weather": weather, "day": day,
                                   "metadata": image})
    if len(output) != 36:
        raise ValueError("this bounded diagnostic requires36 selected frames")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "inspect"))
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd().resolve()
    if args.action == "fetch":
        print(acquire(workspace))
    elif args.source:
        source, _ = read_document(workspace, args.source, "source.json")
        for row in source["sources"]:
            document = read_annotations(workspace / row["archive"]["path"])
            print(row["camera"], len(document["images"]), len(document["annotations"]))
            print(json.dumps({"image": document["images"][0],
                              "annotation": document["annotations"][0]}, ensure_ascii=False))
    else:
        parser.error("inspect requires --source")


if __name__ == "__main__":
    main()
