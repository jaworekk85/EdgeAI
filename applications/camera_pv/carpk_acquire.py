"""Official CARPK archive acquisition and bounded TRAIN-only pilot extraction."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metapklot import quantiles
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance

PAGE = "https://lafi.github.io/LPN/"
URL = "https://drive.usercontent.google.com/download"
PARAMS = {
    "id": "0BwSzgS8Mm48Ud2h2dW40Wko3a1E",
    "export": "download",
    "confirm": "t",
    "resourcekey": "0-34K_uP-vYM7EWq0Q2iIVaw",
}


def checked_range(header: str, start: int, end: int, total: int | None = None) -> int:
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header)
    if not match:
        raise ValueError("server did not confirm requested byte range")
    a, b, size = map(int, match.groups())
    if (a, b) != (start, min(end, size - 1)) or (total is not None and total != size):
        raise ValueError("remote archive range/version changed")
    if not 0 < size <= 3 * 1024**3:
        raise ValueError("remote archive exceeds3GiB bound")
    return size


class RemoteZip(io.RawIOBase):
    """Fetch only ZIP directory and selected member blocks, preserving each response."""

    def __init__(self, out: Path):
        import requests

        self.session = requests.Session()
        self.out, self.position, self.blocks = out, 0, {}
        self.records = []
        response = self.session.get(
            URL, params=PARAMS, headers={"Range": "bytes=0-0"}, timeout=(20, 40)
        )
        if response.status_code != 206:
            raise ValueError("Drive does not support partial ZIP access")
        self.size = checked_range(response.headers.get("Content-Range", ""), 0, 0)
        self.etag = response.headers.get("ETag")

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if not 0 <= self.position <= self.size:
            raise ValueError("seek outside remote ZIP")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        size = min(self.size - self.position, size if size >= 0 else self.size)
        if size > 15 * 1024**2:
            raise ValueError("unbounded remote ZIP read")
        output = bytearray()
        while size:
            block, offset = divmod(self.position, 1024**2)
            if block not in self.blocks:
                start = block * 1024**2
                end = min(start + 1024**2 - 1, self.size - 1)
                response = self.session.get(
                    URL, params=PARAMS, headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 40)
                )
                if response.status_code != 206:
                    raise ValueError("partial archive request was not honored")
                checked_range(response.headers.get("Content-Range", ""), start, end, self.size)
                if self.etag != response.headers.get("ETag"):
                    raise ValueError("remote archive identity changed")
                if len(response.content) != end - start + 1:
                    raise ValueError("truncated remote ZIP range")
                target = self.out / f"range_{block:05d}.bin"
                with target.open("xb") as stream:
                    stream.write(response.content)
                self.blocks[block] = response.content
                self.records.append(
                    {
                        "start": start,
                        "end": end,
                        "file": target.name,
                        "sha256": hashlib.sha256(response.content).hexdigest(),
                    }
                )
            chunk = self.blocks[block][offset : offset + size]
            output.extend(chunk)
            self.position += len(chunk)
            size -= len(chunk)
        return bytes(output)

    def close(self):
        self.session.close()
        super().close()


def pilot(w: Path):
    import getpass

    password = getpass.getpass("Archive password (not saved): ").encode()
    if not password:
        raise ValueError("password required")
    out = reserve(w, "camera_pv_carpk_range_pilot", False)
    print("RANGE_PILOT", out, flush=True)
    with RemoteZip(out) as remote, zipfile.ZipFile(remote) as z:
        names = {str(safe_member(n)): n for n in z.namelist() if not n.endswith("/")}
        train = [n for n in names if n.endswith("CARPK_devkit/data/ImageSets/train.txt")]
        if len(train) != 1:
            raise ValueError("official train list not uniquely found")
        prefix = train[0].removesuffix("ImageSets/train.txt")
        files = []

        def copy(member):
            info = z.getinfo(names[member])
            if not 0 < info.file_size < 15 * 1024**2:
                raise ValueError("pilot member exceeds size bound")
            target = out / "data" / str(safe_member(member.removeprefix(prefix)))
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info, pwd=password) as src, target.open("xb") as dest:
                dest.write(src.read())
            files.append({"member": member, "crc32": info.CRC, "file": reference(w, target)})
            return target

        train_file = copy(train[0])
        groups = defaultdict(list)
        identifiers = train_file.read_text(encoding="utf-8-sig").split()
        for name in sorted(identifiers):
            if Path(name).name != name or not name.replace("_", "").isalnum():
                raise ValueError("invalid frame identifier")
            groups[name.rsplit("_", 1)[0]].append(name)
        selected = [
            n
            for g in quantiles(sorted(groups), min(3, len(groups)))
            for n in quantiles(groups[g], min(2, len(groups[g])))
        ]
        write_json(
            out / "selection.json",
            {
                "identifiers": selected,
                "source_role": "official_train_only",
                "sequence_groups": {g: len(v) for g, v in groups.items()},
                "selection": "filename sequence/frame quantiles, before image decoding",
            },
        )
        for name in selected:
            copy(prefix + "Annotations/" + name + ".txt")
            copy(prefix + "Images/" + name + ".png")
            print("EXTRACTED", name, flush=True)
        write_json(
            out / "source.json",
            {
                "official_page": PAGE,
                "url": URL,
                "params": PARAMS,
                "archive_total_bytes": remote.size,
                "etag": remote.etag,
                "ranges": remote.records,
                "files": files,
                "credential_saved": False,
                "downloaded_bytes": sum(len(x) for x in remote.blocks.values()),
                "hash_scope": "Only downloaded ZIP ranges/members; no full-archive SHA256 claim",
                "code": reference(w, Path(__file__).relative_to(w)),
                "provenance": capture_provenance(w),
            },
        )
    password = b""
    finish(out, tuple(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
    print("PILOT_DATA", out / "data", flush=True)


def acquire(w: Path) -> None:
    import requests

    out = reserve(w, "camera_pv_carpk_archive", False)
    target = out / "datasets.zip"
    print("DOWNLOAD", out, flush=True)
    digest, count, reported = hashlib.sha256(), 0, 0
    with requests.get(URL, params=PARAMS, stream=True, timeout=(30, 60)) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", ""):
            raise ValueError("Drive returned a web page rather than the dataset archive")
        with target.open("xb") as dest:
            for chunk in response.iter_content(4 * 1024**2):
                count += len(chunk)
                if count > 3 * 1024**3:
                    raise ValueError("official archive exceeds3GiB bound")
                digest.update(chunk)
                dest.write(chunk)
                if count - reported >= 128 * 1024**2:
                    print("DOWNLOADED_MiB", count // 1024**2, flush=True)
                    reported = count
    if not zipfile.is_zipfile(target):
        raise ValueError("official response is not a ZIP archive")
    write_json(
        out / "source.json",
        {
            "official_page": PAGE,
            "url": URL,
            "params": PARAMS,
            "archive": {"path": target.relative_to(w).as_posix(), "sha256": digest.hexdigest()},
            "bytes": count,
            "hash_scope": "locally acquired SHA256, not author checksum",
            "code": reference(w, Path(__file__).relative_to(w)),
            "provenance": capture_provenance(w),
        },
    )
    finish(out, ("source.json", "datasets.zip"))
    print("ARCHIVE", out, flush=True)


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError("unsafe ZIP member")
    return path


def extract(w: Path, archive: Path) -> None:
    source, _ = read_document(w, archive, "source.json")
    if reference(w, Path(source["archive"]["path"])) != source["archive"]:
        raise ValueError("archive fingerprint mismatch")
    print("Archive password (stdin, not saved):", flush=True)
    password = sys.stdin.buffer.readline().rstrip(b"\r\n")
    if not password:
        raise ValueError("password required")
    out = reserve(w, "camera_pv_carpk_pilot_data", False)
    files = []
    with zipfile.ZipFile(w / source["archive"]["path"]) as z:
        names = {str(safe_member(n)): n for n in z.namelist() if not n.endswith("/")}
        train = [n for n in names if n.endswith("CARPK_devkit/data/ImageSets/train.txt")]
        if len(train) != 1:
            raise ValueError("official CARPK train list not uniquely found")
        prefix = train[0].removesuffix("ImageSets/train.txt")

        def copy(member):
            info = z.getinfo(names[member])
            if not 0 < info.file_size < 15 * 1024**2:
                raise ValueError("unexpected pilot file size")
            relative = safe_member(member.removeprefix(prefix))
            target = out / "data" / str(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info, pwd=password) as src, target.open("xb") as dest:
                dest.write(src.read())
            files.append({"member": member, "crc32": info.CRC, "file": reference(w, target)})
            return target

        train_file = copy(train[0])
        groups = defaultdict(list)
        identifiers = train_file.read_text(encoding="utf-8-sig").split()
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("duplicate official train identifiers")
        for name in sorted(identifiers):
            if Path(name).name != name or not name.replace("_", "").isalnum():
                raise ValueError("unsafe CARPK frame identifier")
            groups[name.rsplit("_", 1)[0]].append(name)
        selected = [
            n
            for g in quantiles(sorted(groups), min(3, len(groups)))
            for n in quantiles(groups[g], min(2, len(groups[g])))
        ]
        write_json(
            out / "selection.json",
            {
                "identifiers": selected,
                "source_role": "official_train_only",
                "selection": (
                    "filename sequence quantiles then two frame quantiles; no pixels decoded"
                ),
                "sequence_groups": {g: len(v) for g, v in groups.items()},
                "archive": reference(w, archive / "source.json"),
                "code": reference(w, Path(__file__).relative_to(w)),
                "provenance": capture_provenance(w),
            },
        )
        for name in selected:
            copy(prefix + "Annotations/" + name + ".txt")
            copy(prefix + "Images/" + name + ".png")
            print("EXTRACTED", name, flush=True)
    password = b""
    write_json(
        out / "files.json", {"files": files, "test_images_decoded": 0, "credential_saved": False}
    )
    finish(out, tuple(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
    print("PILOT_DATA", out / "data", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "extract", "pilot"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    w = Path.cwd().resolve()
    if args.action == "pilot":
        pilot(w)
    else:
        acquire(w) if args.action == "acquire" else extract(w, args.archive)
