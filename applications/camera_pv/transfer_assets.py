"""Bounded acquisition of reviewed weights and public parking archives."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file

ASSETS = {
    "cnr_ext": (
        "https://github.com/fabiocarrara/deep-parking/releases/download/archive/CNR-EXT-Patches-150x150.zip",
        "CNR-EXT-Patches-150x150.zip",
        600 * 1024**2,
    ),
    "cnr_splits": (
        "https://github.com/fabiocarrara/deep-parking/releases/download/archive/splits.zip",
        "splits.zip",
        32 * 1024**2,
    ),
    "acpds_google": (
        "https://storage.googleapis.com/pd-datasets/rois_gopro.zip",
        "rois_gopro.zip",
        4 * 1024**3,
    ),
    "weights": (
        "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
        "mobilenet_v3_small-047dcff4.pth",
        16 * 1024**2,
    ),
    "acpds_author_s3": (
        "https://mm-sharing.s3.eu-west-1.amazonaws.com/parking/rois_gopro.zip",
        "rois_gopro.zip",
        4 * 1024**3,
    ),
}


def fetch(workspace: Path, name: str) -> Path:
    url, filename, limit = ASSETS[name]
    root = (workspace / "data/camera_pv_transfer_assets" / name).resolve()
    if not root.is_relative_to(workspace.resolve()):
        raise ValueError("asset destination escapes workspace")
    if (root / "complete.json").exists():
        read_document(workspace, root, "source.json")
        return root
    root.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            size = int(r.headers["Content-Length"]) if r.headers.get("Content-Length") else None
            request = {
                "url": url,
                "bytes": size,
                "etag": r.headers.get("ETag"),
                "last_modified": r.headers.get("Last-Modified"),
            }
    except urllib.error.HTTPError as error:
        if error.code not in (403, 405):
            raise
        size = None
        request = {"url": url, "bytes": None, "etag": None, "last_modified": None}
    if size is not None and not 0 < size <= limit:
        raise ValueError("asset exceeds reviewed size bound")
    request_path = root / "request.json"
    if request_path.exists():
        if json.loads(request_path.read_text(encoding="utf-8")) != request:
            raise ValueError("upstream asset changed; partial bytes preserved")
    else:
        write_json(request_path, request)
    partial = root / (filename + ".part")
    if partial.is_symlink() or (root / filename).exists():
        raise ValueError("unexpected existing asset path")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {}
    if offset:
        validator = request["etag"] or request["last_modified"]
        if not validator:
            raise ValueError("cannot safely resume without HTTP validator")
        headers = {"Range": f"bytes={offset}-", "If-Range": validator}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        if offset and (
            r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
        ):
            raise ValueError("server did not preserve requested resume offset")
        with partial.open("ab" if offset else "xb") as stream:
            total, progress = offset, time.monotonic()
            while chunk := r.read(1024**2):
                total += len(chunk)
                if total > limit:
                    raise ValueError("asset exceeds reviewed size bound")
                stream.write(chunk)
                if time.monotonic() - progress >= 5:
                    print(name, f"{total / 1024**2:.1f} MiB", flush=True)
                    progress = time.monotonic()
    if size is not None and total != size:
        raise ValueError("truncated download; resumable partial preserved")
    digest = sha256_file(partial)
    if name == "weights" and not digest.startswith("047dcff4"):
        raise ValueError("official checkpoint SHA prefix mismatch")
    partial.rename(root / filename)
    write_json(
        root / "source.json",
        {
            **request,
            "actual_bytes": total,
            "sha256": digest,
            "file": filename,
            "source_page": "https://github.com/martin-marek/parking-space-occupancy"
            if name.startswith("acpds")
            else "https://github.com/fabiocarrara/deep-parking/releases/tag/archive"
            if name.startswith("cnr")
            else "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html",
        },
    )
    finish(root, (filename, "request.json", "source.json"))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch",))
    parser.add_argument("--asset", choices=tuple(ASSETS), action="append")
    args = parser.parse_args()
    for asset in args.asset or ("weights", "cnr_ext", "cnr_splits"):
        print(fetch(Path.cwd(), asset).relative_to(Path.cwd()).as_posix(), flush=True)
