"""Explicit official PKLot acquisition and selective, immutable data preparation."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from uuid import uuid4

from applications.camera_pv.pklot import CAMERAS, Selection
from edge_ai.utils.artifacts import sha256_file, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict

ARCHIVE_URL = "https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz"
ARCHIVE_BYTES = 4_898_276_304
CHUNK_BYTES = 4 * 1024 * 1024
MAX_UNPACKED_BYTES = 16 * 1024**3


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(to_dict(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def archive_root(workspace: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    root = (workspace / "data/pklot_official").resolve()
    if (not root.is_relative_to(workspace)
            or root.is_relative_to((workspace / "private").resolve())):
        raise ValueError("official archive cache must stay in the public workspace")
    return root


def verify_archive(workspace: Path) -> tuple[Path, dict]:
    workspace = workspace.resolve(strict=True)
    root = archive_root(workspace)
    archive = workspace_file(workspace, (root / "PKLot.tar.gz").relative_to(workspace).as_posix())
    complete = workspace_file(workspace, (root / "complete.json").relative_to(workspace).as_posix())
    metadata = json.loads(complete.read_text(encoding="utf-8"))
    if (metadata["url"] != ARCHIVE_URL or metadata["bytes"] != ARCHIVE_BYTES
            or archive.stat().st_size != ARCHIVE_BYTES
            or sha256_file(archive) != metadata["sha256"]):
        raise ValueError("official archive identity mismatch")
    return archive, metadata


def fetch_archive(workspace: Path, *, opener=urllib.request.urlopen) -> Path:
    """Resume only incomplete cache bytes with an unchanged HTTP object validator."""
    workspace = workspace.resolve(strict=True)
    root = archive_root(workspace)
    if (root / "complete.json").exists():
        return verify_archive(workspace)[0]
    root.mkdir(parents=True, exist_ok=True)
    head_request = urllib.request.Request(ARCHIVE_URL, method="HEAD")
    with opener(head_request, timeout=30) as response:
        identity = {
            "url": ARCHIVE_URL, "bytes": int(response.headers["Content-Length"]),
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
        }
    if identity["bytes"] != ARCHIVE_BYTES:
        raise ValueError("upstream archive size changed; review before downloading")
    request_path = root / "request.json"
    if (root / "PKLot.tar.gz").exists() and not request_path.exists():
        raise ValueError("partial cache has no original request identity")
    if request_path.exists():
        if json.loads(request_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("upstream archive identity changed; partial cache was preserved")
    else:
        write_json(request_path, identity)
    archive = root / "PKLot.tar.gz"
    if archive.is_symlink():
        raise ValueError("archive cache cannot be a symlink")
    offset = archive.stat().st_size if archive.exists() else 0
    if offset > ARCHIVE_BYTES:
        raise ValueError("partial cache exceeds expected archive size")
    digest = hashlib.sha256()
    if offset:
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
                digest.update(chunk)
    if offset < ARCHIVE_BYTES:
        headers = {}
        if offset:
            validator = identity["etag"] or identity["last_modified"]
            if not validator:
                raise ValueError("cannot safely resume without an upstream validator")
            headers = {"Range": f"bytes={offset}-", "If-Range": validator}
        request = urllib.request.Request(ARCHIVE_URL, headers=headers)
        with opener(request, timeout=30) as response:
            if offset:
                expected = f"bytes {offset}-{ARCHIVE_BYTES - 1}/{ARCHIVE_BYTES}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("server did not honor the validated resume range")
            elif response.status != 200:
                raise ValueError("unexpected archive response status")
            for key, header in (("etag", "ETag"), ("last_modified", "Last-Modified")):
                if identity[key] and response.headers.get(header) != identity[key]:
                    raise ValueError("archive changed between HEAD and GET")
            last_progress = time.monotonic()
            started = last_progress
            starting_offset = offset
            print(f"Official PKLot: {offset}/{ARCHIVE_BYTES} bytes", flush=True)
            with archive.open("ab" if offset else "xb") as stream:
                for chunk in iter(lambda: response.read(CHUNK_BYTES), b""):
                    if offset + len(chunk) > ARCHIVE_BYTES:
                        raise ValueError("archive response exceeds expected length")
                    stream.write(chunk)
                    digest.update(chunk)
                    offset += len(chunk)
                    now = time.monotonic()
                    if now - last_progress >= 10:
                        rate = (offset - starting_offset) / (now - started) / 1_000_000
                        print(f"Downloaded {offset / 1e9:.2f} / 4.90 GB; {rate:.2f} MB/s",
                              flush=True)
                        last_progress = now
        if offset != ARCHIVE_BYTES:
            raise ValueError("incomplete archive download; rerun fetch to resume")
    metadata = {
        **identity, "sha256": digest.hexdigest(),
        "hash_basis": "locally observed SHA-256; no independent upstream checksum supplied",
        "provenance": to_dict(capture_provenance(workspace)),
    }
    write_json(root / "complete.json", metadata)
    print(f"Archive complete: SHA-256 {metadata['sha256']}", flush=True)
    return archive


def camera_members(source: tarfile.TarFile, camera: str):
    """Inspect every member; never use extract/extractall or trust tar paths/types."""
    total = count = 0
    last_progress = time.monotonic()
    for member in source:
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or "\\" in member.name:
            raise ValueError("unsafe archive member path")
        if not (member.isdir() or member.isfile()):
            raise ValueError("unsupported archive member type")
        total += member.size
        count += 1
        if total > MAX_UNPACKED_BYTES:
            raise ValueError("archive exceeds unpacked byte budget")
        if time.monotonic() - last_progress >= 10:
            print(f"Scanned {count} archive entries; {total / 1e9:.2f} GB unpacked", flush=True)
            last_progress = time.monotonic()
        if member.isdir() or path.parts[:3] != ("PKLot", "PKLot", camera):
            continue
        if (len(path.parts) != 6 or path.suffix not in (".jpg", ".xml")
                or path.parts[3] not in ("Cloudy", "Rainy", "Sunny")):
            raise ValueError("unexpected original PKLot camera layout")
        timestamp = datetime.strptime(path.stem, "%Y-%m-%d_%H_%M_%S")
        if not 0 < member.size <= 10 * 1024 * 1024:
            raise ValueError("unexpected camera member size")
        yield member, path, timestamp.isoformat()


def scan_catalog(archive: Path, camera: str) -> dict:
    if camera not in CAMERAS:
        raise ValueError("unknown PKLot camera")
    pairs = {}
    date_conflicts = []
    with tarfile.open(archive, "r|gz") as source:
        for member, path, timestamp in camera_members(source, camera):
            if timestamp[:10] != path.parts[4]:
                date_conflicts.append({
                    "member": member.name, "capture_day": timestamp[:10],
                    "directory_day": path.parts[4],
                })
                continue
            key = path.with_suffix("").as_posix()
            pair = pairs.setdefault(key, {
                "timestamp": timestamp, "day": path.parts[4], "weather": path.parts[3],
            })
            role = "image" if path.suffix == ".jpg" else "annotation"
            if role in pair:
                raise ValueError("duplicate original archive member")
            pair[role] = {"member": member.name, "bytes": member.size}
    frames = sorted(
        (p for p in pairs.values() if "image" in p and "annotation" in p),
        key=lambda p: (p["timestamp"], p["weather"]),
    )
    if not frames:
        raise ValueError("archive has no complete image/XML pairs for requested camera")
    if len({p["timestamp"] for p in frames}) != len(frames):
        raise ValueError("duplicate source timestamps in archive")
    days = {}
    for frame in frames:
        entry = days.setdefault(frame["day"], {"frames": 0, "weather": {}})
        entry["frames"] += 1
        weather = entry["weather"]
        weather[frame["weather"]] = weather.get(frame["weather"], 0) + 1
    unpaired = [p for p in pairs.values() if "image" not in p or "annotation" not in p]
    return {
        "camera": camera, "frames": frames, "days": days, "unpaired": unpaired,
        "date_conflicts": date_conflicts,
    }


def eligible_days(catalog: dict) -> list[str]:
    blocked = {item["day"] for item in catalog.get("unpaired", [])}
    for conflict in catalog.get("date_conflicts", []):
        blocked.update((conflict["capture_day"], conflict["directory_day"]))
    return sorted(set(catalog["days"]) - blocked)


def catalog_archive(workspace: Path, camera: str) -> Path:
    archive, identity = verify_archive(workspace)
    destination = archive.parent / f"catalog_{camera}_v1.json"
    if destination.exists():
        value = json.loads(destination.read_text(encoding="utf-8"))
        if value["archive"]["sha256"] != identity["sha256"] or value["camera"] != camera:
            raise ValueError("catalog archive identity mismatch")
        return destination
    value = scan_catalog(archive, camera)
    write_json(destination, {
        **value, "schema_version": 1, "archive": identity,
        "provenance": to_dict(capture_provenance(workspace)),
    })
    return destination


def plan_selection(catalog: dict) -> Selection:
    """Fifteen date-spaced days, then chronological 9/3/3 splits; no label access."""
    days = eligible_days(catalog)
    if len(days) < 15:
        raise ValueError("at least 15 source days are required")
    chosen = [days[i * (len(days) - 1) // 14] for i in range(15)]
    splits = {
        day: "train" if index < 9 else "validation" if index < 12 else "test"
        for index, day in enumerate(chosen)
    }
    limit = max(catalog["days"][day]["frames"] for day in chosen)
    return Selection(catalog["camera"], (1, 2, 3, 4, 5), splits, limit, "preserve")


def extract_selection(workspace: Path, catalog_path: Path, selection: Selection) -> Path:
    workspace = workspace.resolve(strict=True)
    archive, identity = verify_archive(workspace)
    catalog_path = workspace_file(
        workspace, (workspace / catalog_path).resolve().relative_to(workspace).as_posix(),
    )
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if (catalog["archive"]["sha256"] != identity["sha256"]
            or catalog["camera"] != selection.camera):
        raise ValueError("selection/catalog/archive mismatch")
    wanted = {}
    if not set(selection.day_splits).issubset(eligible_days(catalog)):
        raise ValueError("requested days are absent or have unresolved source date/pair anomalies")
    for day in selection.day_splits:
        frames = [f for f in catalog["frames"] if f["day"] == day]
        if not frames:
            raise ValueError("requested day absent from catalog")
        for frame in frames[:selection.max_frames_per_day]:
            for role in ("image", "annotation"):
                item = frame[role]
                if item["member"] in wanted:
                    raise ValueError("duplicate selected archive member")
                wanted[item["member"]] = item["bytes"]
    parent = (workspace / "data/camera_pv_sources").resolve()
    if (not parent.is_relative_to(workspace)
            or parent.is_relative_to((workspace / "private").resolve())):
        raise ValueError("official sources must stay in the public workspace")
    name = datetime.now(timezone.utc).strftime("official_%Y%m%dT%H%M%S%fZ_") + uuid4().hex[:10]
    destination = parent / name
    destination.mkdir(parents=True, exist_ok=False)
    extracted = []
    with tarfile.open(archive, "r|gz") as source:
        for member, path, _ in camera_members(source, selection.camera):
            if member.name not in wanted:
                continue
            if wanted.pop(member.name) != member.size:
                raise ValueError("selected member size disagrees with catalog")
            relative = PurePosixPath(*path.parts[2:])
            target = destination / relative.as_posix()
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as stream:
                payload = stream.read(member.size + 1)
            if len(payload) != member.size:
                raise ValueError("truncated selected archive member")
            with target.open("xb") as stream:
                stream.write(payload)
            extracted.append({
                "path": relative.as_posix(), "archive_member": member.name,
                "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            })
            if not wanted:
                break
    if wanted:
        raise ValueError("selected members missing; incomplete extraction was preserved")
    write_json(destination / "source.json", {
        "dataset": "PKLot official original full frames and XML; unmodified member bytes",
        "license": "CC BY 4.0; Almeida et al., Expert Systems with Applications, 2015",
        "archive": {**identity, "path": archive.relative_to(workspace).as_posix()},
        "catalog_sha256": sha256_file(catalog_path), "selection": to_dict(selection),
        "provenance": to_dict(capture_provenance(workspace)),
        "downloaded_files": sorted(extracted, key=lambda x: x["path"]),
    })
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch")
    catalog = commands.add_parser("catalog")
    catalog.add_argument("--camera", choices=CAMERAS, default="UFPR05")
    extract = commands.add_parser("extract")
    extract.add_argument("--catalog", type=Path, required=True)
    extract.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "fetch":
        result = fetch_archive(workspace)
    elif args.command == "catalog":
        result = catalog_archive(workspace, args.camera)
    else:
        selection_path = workspace_file(
            workspace, (workspace / args.selection).resolve().relative_to(workspace).as_posix(),
        )
        selection = from_dict(Selection, json.loads(selection_path.read_text(encoding="utf-8")))
        result = extract_selection(workspace, args.catalog, selection)
    print(result.relative_to(workspace).as_posix())


if __name__ == "__main__":
    main()
