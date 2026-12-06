"""Explicit, bounded download of pinned third-party PKLot smoke assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from edge_ai.utils.artifacts import sha256_file, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict

SOURCES = Path("applications/camera_pv/sample_sources.json")
MAX_BYTES = 32 * 1024 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024


def fetch_sample(workspace: Path, *, opener=urllib.request.urlopen) -> Path:
    workspace = workspace.resolve(strict=True)
    source_path = workspace_file(workspace, SOURCES.as_posix())
    spec = json.loads(source_path.read_text(encoding="utf-8"))
    commit = spec["mirror_commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("sample source requires a pinned commit")
    files = spec["files"]
    if not files or len(files) > 40 or sum(f["bytes"] for f in files) > MAX_BYTES:
        raise ValueError("sample exceeds download budget")
    paths = set()
    for entry in files:
        path = Path(entry["path"])
        if path.is_absolute() or ".." in path.parts or path.suffix not in (".png", ".xml"):
            raise ValueError("invalid sample destination")
        if path.as_posix() in paths:
            raise ValueError("duplicate sample destination")
        paths.add(path.as_posix())
        prefix = f"https://raw.githubusercontent.com/zincalex/POLO-CV/{commit}/ParkingLot_dataset/"
        if not entry["url"].startswith(prefix):
            raise ValueError("sample URL must reference the pinned mirror revision")
        if type(entry["bytes"]) is not int or not 0 < entry["bytes"] <= MAX_FILE_BYTES:
            raise ValueError("invalid sample file size")
        if not re.fullmatch(r"[0-9a-f]{40}", entry["git_blob_sha1"]):
            raise ValueError("invalid source Git blob identity")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + uuid4().hex[:10]
    parent = (workspace / "data/camera_pv_sources").resolve()
    if (not parent.is_relative_to(workspace)
            or parent.is_relative_to((workspace / "private").resolve())):
        raise ValueError("public download root escapes the public workspace")
    destination = parent / name
    destination.mkdir(parents=True, exist_ok=False)
    downloaded = []
    for entry in files:
        with opener(entry["url"], timeout=30) as response:
            payload = response.read(entry["bytes"] + 1)
        if len(payload) != entry["bytes"]:
            raise ValueError("downloaded length differs from pinned source")
        git_blob = b"blob " + str(len(payload)).encode() + b"\0" + payload
        if hashlib.sha1(git_blob).hexdigest() != entry["git_blob_sha1"]:
            raise ValueError("downloaded bytes differ from pinned Git blob")
        target = destination / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
        downloaded.append({**entry, "sha256": hashlib.sha256(payload).hexdigest()})
    metadata = {
        "source_spec": spec, "source_spec_sha256": sha256_file(source_path),
        "provenance": to_dict(capture_provenance(workspace)), "downloaded_files": downloaded,
    }
    with (destination / "source.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    destination = fetch_sample(Path.cwd())
    print(f"Source: {destination.relative_to(Path.cwd()).as_posix()}")
    print("15 selected third-party frames; pipeline smoke only; not a temporal benchmark")


if __name__ == "__main__":
    main()
