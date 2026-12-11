"""Durable local receiver for native records; repeated IDs require identical bytes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import zlib
from pathlib import Path

from applications.camera_pv.esp32_system_browser import image_receipt

HEADER = struct.Struct("<8sIIIIiiIII")
MAGIC = b"EAIQ0001"


def decode_record(payload: bytes) -> dict:
    if len(payload) < HEADER.size:
        raise ValueError("record truncated")
    magic, sequence, width, height, size, free, occupied, decision, crc, model_crc = (
        HEADER.unpack_from(payload)
    )
    if (
        magic != MAGIC
        or (width, height) != (640, 360)
        or size != len(payload) - HEADER.size
        or decision not in (0, 1)
        or not all(-32768 <= n <= 32767 for n in (free, occupied))
    ):
        raise ValueError("record layout/length invalid")
    photo = payload[HEADER.size :]
    receipt = image_receipt(photo, sequence)
    if receipt["crc"] != crc:
        raise ValueError("JPEG checksum mismatch")
    return {
        "sequence": sequence,
        "logits": [free, occupied],
        "free": decision,
        "jpeg": receipt,
        "model_crc": model_crc,
        "payload_crc": zlib.crc32(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }


class Receiver:
    """One SQLite transaction owns payload and metadata; acknowledges after commit."""

    def __init__(self, path: Path):
        self.path = path
        connection = sqlite3.connect(path)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS records ("
                "node TEXT NOT NULL, sequence INTEGER NOT NULL, "
                "sha256 TEXT NOT NULL, payload BLOB NOT NULL, metadata TEXT NOT NULL, "
                "label INTEGER, PRIMARY KEY(node,sequence))"
            )
            connection.commit()
        finally:
            connection.close()

    def accept(self, node: str, sequence: int, payload: bytes) -> tuple[int, dict]:
        value = decode_record(payload)
        if value["sequence"] != sequence or not node or len(node) > 64:
            raise ValueError("record identity mismatch")
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT sha256 FROM records WHERE node=? AND sequence=?", (node, sequence)
            ).fetchone()
            if row is not None:
                if row[0] != value["payload_sha256"]:
                    raise ValueError("conflicting reuse of record ID")
                code = 200
            else:
                connection.execute(
                    "INSERT INTO records VALUES (?,?,?,?,?,NULL)",
                    (
                        node,
                        sequence,
                        value["payload_sha256"],
                        payload,
                        json.dumps(value, sort_keys=True),
                    ),
                )
                code = 201
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()
        return code, value

    def rows(self) -> list[dict]:
        connection = sqlite3.connect(self.path)
        try:
            return [
                json.loads(r[0])
                for r in connection.execute("SELECT metadata FROM records ORDER BY sequence")
            ]
        finally:
            connection.close()
