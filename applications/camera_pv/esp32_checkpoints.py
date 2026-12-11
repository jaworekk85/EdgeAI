"""Application-local append-only checkpoints and cooperative worker pause control."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.improvement import read_document
from edge_ai.utils.artifacts import sha256_file


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def durable_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


@dataclass
class Journal:
    workspace: Path
    path: Path
    protocol_sha256: str
    case: str

    def read(self) -> list[dict]:
        chunks = []
        if not self.path.exists():
            return []
        for directory in self.path.iterdir():
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError("unexpected checkpoint entry")
            if not (directory / "complete.json").exists():
                continue  # Preserve interrupted writes; they never become accepted results.
            doc, _ = read_document(self.workspace, directory, "rows.json")
            if doc["protocol_sha256"] != self.protocol_sha256 or doc["case"] != self.case:
                raise ValueError("checkpoint protocol/case mismatch")
            chunks.append(doc)
        chunks.sort(key=lambda c: c["start"])
        rows = []
        for chunk in chunks:
            if chunk["start"] != len(rows) or not chunk["rows"]:
                raise ValueError("checkpoint overlap, gap or empty chunk")
            for row in chunk["rows"]:
                if row["index"] != len(rows):
                    raise ValueError("checkpoint target order mismatch")
                rows.append(row)
        return rows

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        start = rows[0]["index"]
        if [r["index"] for r in rows] != list(range(start, start + len(rows))):
            raise ValueError("noncontiguous checkpoint rows")
        self.path.mkdir(exist_ok=True, parents=True)
        directory = self.path / f"{start:06d}_{uuid4().hex}"
        directory.mkdir()
        durable_json(
            directory / "rows.json",
            {
                "protocol_sha256": self.protocol_sha256,
                "case": self.case,
                "start": start,
                "rows": rows,
            },
        )
        durable_json(
            directory / "complete.json",
            {
                "files": {"rows.json": sha256_file(directory / "rows.json")},
            },
        )


def process_case(
    journal: Journal,
    total: int,
    compute: Callable[[int], dict],
    should_pause: Callable[[], bool],
    guard: Callable[[], None],
    checkpoint_rows: int = 50,
    progress: Callable[[int], None] = lambda _: None,
) -> bool:
    """Return False after cooperative pause; never recompute committed examples."""
    existing = journal.read()
    if len(existing) > total or not 1 <= checkpoint_rows <= 200:
        raise ValueError("invalid checkpoint count/size")
    pending = []

    def flush():
        if pending:
            guard()
            journal.append(pending)
            pending.clear()

    try:
        for index in range(len(existing), total):
            if should_pause():
                flush()
                return False
            row = compute(index)
            if row["index"] != index:
                raise ValueError("computation returned the wrong target")
            pending.append(row)
            if len(pending) >= checkpoint_rows:
                flush()
                progress(index + 1)
        flush()
    except KeyboardInterrupt:
        flush()
        return False
    except Exception:
        flush()
        raise
    return True


def controls(study: Path) -> Path:
    return study.parent.parent / (study.parent.name + "_control") / study.name


@contextmanager
def kernel_lease(path: Path):
    """OS releases this exclusive lease even after an abrupt worker exit."""
    stream = path.open("a+b")
    acquired = False
    try:
        if not os.fstat(stream.fileno()).st_size:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("study already has an active worker") from exc
        acquired = True
        yield
    finally:
        if acquired:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)
        stream.close()


@contextmanager
def worker(study: Path) -> Iterator[tuple[str, Path]]:
    import psutil

    root = controls(study)
    root.mkdir(exist_ok=True, parents=True)
    with kernel_lease(root / "worker.lease"):
        if (study / "complete.json").exists():
            raise FileExistsError("completed study cannot acquire a worker")
        lock = root / "worker.lock"
        if lock.exists():
            try:
                previous = json.loads(lock.read_text(encoding="utf-8"))
                process = psutil.Process(previous["pid"])
                active = abs(process.create_time() - previous["created"]) < 0.001
            except psutil.NoSuchProcess:
                active = False
            except (ValueError, KeyError, psutil.AccessDenied) as exc:
                raise RuntimeError("cannot safely determine existing worker ownership") from exc
            if active:
                raise RuntimeError("study already has an active worker")
            lock.rename(root / ("abandoned_lock_" + uuid4().hex + ".json"))
        session = uuid4().hex
        own = {
            "pid": os.getpid(),
            "created": psutil.Process().create_time(),
            "session": session,
            "started_at_utc": stamp(),
        }
        durable_json(lock, own)
        try:
            yield session, root
        finally:
            if json.loads(lock.read_text(encoding="utf-8")) == own:
                lock.unlink()  # Ephemeral control file, outside immutable result data.


def pause_requested(root: Path, session: str) -> bool:
    return any(root.glob(f"pause_{session}_*.json"))


def request_pause(study: Path) -> dict:
    if (study / "complete.json").exists():
        return {"status": "complete"}
    root = controls(study)
    lock = root / "worker.lock"
    if not lock.exists():
        return {"status": "not_running"}
    owner = json.loads(lock.read_text(encoding="utf-8"))
    request = {"session": owner["session"], "requested_at_utc": stamp()}
    durable_json(root / f"pause_{owner['session']}_{uuid4().hex}.json", request)
    return {"status": "pause_requested", **request}
