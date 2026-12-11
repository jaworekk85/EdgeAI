"""Join native flash lifecycle with durable server records; never infer delivery from send()."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import statistics
import zlib
from pathlib import Path

from applications.camera_pv.esp32_delivery import HEADER, decode_record
from applications.camera_pv.improvement import read_document, reference
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file


def inspect_lifecycle(uart: str, total: int) -> dict:
    if re.findall(r"SYS_DONE (\d+) (\d+)", uart) != [(str(total), "0")] or "SYS_FAIL" in uart:
        raise ValueError("native completion failed")
    if re.findall(r"SYS_SELF_TEST (-?\d+)", uart) != ["0"] * 3:
        raise ValueError("all three boot self-tests required")
    if re.findall(r"Q_RESET (\w+) (\d+)", uart) != [("before_send", "0"), ("after_ack", "1")]:
        raise ValueError("both native reset fault points required")
    boots = [tuple(map(int, row)) for row in re.findall(r"Q_BOOT (\d+) (\d+) (\d+)", uart)]
    if boots != [(0, 0, 0), (1, 1, 1), (2, 3, 1)]:
        raise ValueError("nonvolatile IDs/queue did not survive reboot")
    accepted = [tuple(map(int, row)) for row in re.findall(r"Q_ACCEPT (\d+) (\d+) (\d+)", uart)]
    if [r[0] for r in accepted] != list(range(total)) or "Q_BACKPRESSURE" in uart:
        raise ValueError("accepted images missing, duplicated or unexpectedly refused")
    acked = list(map(int, re.findall(r"Q_ACK (\d+)", uart)))
    if acked != list(range(total)):
        raise ValueError("accepted image not eventually acknowledged exactly once")
    pending, sizes, maximum, max_bytes = set(), {r[0]: r[1] + HEADER.size for r in accepted}, 0, 0
    for line in uart.splitlines():
        if line.startswith("Q_ACCEPT "):
            key = int(line.split()[1])
            pending.add(key)
            maximum = max(maximum, len(pending))
            max_bytes = max(max_bytes, sum(sizes[n] for n in pending))
        elif line.startswith("Q_ACK "):
            key = int(line.split()[1])
            if key not in pending:
                raise ValueError("receipt for unknown pending image")
            pending.remove(key)
        elif line.startswith("Q_BOOT ") and int(line.split()[3]) != len(pending):
            raise ValueError("reboot discarded accepted pending records")
    if pending or maximum > 16 or max_bytes > 2097152:
        raise ValueError("queue did not drain within bounded storage")
    cycles = [
        tuple(map(int, r)) for r in re.findall(r"Q_CYCLE (\d+) (\d+) (\d+) (\d+) (\d+)", uart)
    ]
    if [r[0] for r in cycles] != list(range(2, total)) or any(r[4] != r[0] * 60 for r in cycles):
        raise ValueError("capture/virtual-time cycle ledger incomplete")
    gate = None
    if total == 200:
        drained = [r for r in cycles if r[0] >= 20 and r[1] == 0]
        if len(drained) < 40:
            raise ValueError("insufficient post-warmup drained cycles")
        gate = {}
        for column, name in ((2, "internal_8bit"), (3, "psram")):
            free = [r[column] for r in drained]
            end_drop = statistics.mean(free[:20]) - statistics.mean(free[-20:])
            spread = max(free) - min(free)
            if end_drop > 1024 or spread > 4096:
                raise ValueError("drained-cycle heap did not remain stable")
            gate[name] = {
                "end_mean_free_drop_bytes": end_drop,
                "range_bytes": spread,
                "minimum_free_at_drained_cycle": min(free),
            }
    memory = [
        tuple(map(int, r[1:]))
        for r in re.findall(r"SYS_MEMORY (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)", uart)
    ]
    if not memory or any(
        not 0 <= minimum <= free <= size or not 0 <= largest <= free
        for cap, size, free, minimum, largest in memory
    ):
        raise ValueError("invalid heap ledger")
    return {
        "accepted": len(accepted),
        "acknowledged": len(acked),
        "boots": boots,
        "maximum_pending_records": maximum,
        "maximum_pending_bytes": max_bytes,
        "heap_gate": gate,
        "psram_peak_bytes": max(
            size - minimum for cap, size, _, minimum, _ in memory if cap == 1024
        ),
        "psram_minimum_free_bytes": min(minimum for cap, _, _, minimum, _ in memory if cap == 1024),
        "internal_8bit_minimum_free_bytes": min(
            minimum for cap, _, _, minimum, _ in memory if cap == 2052
        ),
    }


def collect(workspace: Path, study_path: Path) -> dict:
    w, out = workspace.resolve(), (workspace / study_path).resolve()
    if not out.is_relative_to(w) or (out / "complete.json").exists():
        raise ValueError("new workspace study required")
    p = json.loads((out / "protocol.json").read_text())
    for ref in p["project_files"] + p["code"] + p["libraries"]:
        if sha256_file(w / ref["path"]) != ref["sha256"]:
            raise ValueError("frozen project/source/library changed")
    source, _ = read_document(
        w, Path("artifacts/camera_pv_esp32_system/20261209T210227011099Z_3c0ebcae4c"), "report.json"
    )
    total = p["cycles"]
    actual = sorted(out.glob("system_attempt_*"))[-1]
    state = json.loads((actual / "browser_result.json").read_text())
    if state["status"] != "done" or [r["index"] for r in state["feeds"]] != list(range(total)):
        raise ValueError("not all native camera captures completed")
    uart = (actual / "uart.log").read_text()
    report = inspect_lifecycle(uart, total)
    capture = [tuple(map(int, r)) for r in re.findall(r"SYS_INPUT (\d+) (\d+) (\d+)", uart)]
    outputs = [
        tuple(map(int, r)) for r in re.findall(r"SYS_RESULT (\d+) (-?\d+) (-?\d+) ([01])", uart)
    ]
    if [r[0] for r in capture] != list(range(total)) or [r[0] for r in outputs] != list(
        range(total)
    ):
        raise ValueError("native capture/result sequence incomplete")
    model_crc = zlib.crc32((out / "project/main/model.espdl").read_bytes())
    connection = sqlite3.connect("file:" + str(actual / "receiver.sqlite3") + "?mode=ro", uri=True)
    try:
        records = connection.execute(
            "SELECT sequence,sha256,payload,label FROM records ORDER BY sequence"
        ).fetchall()
    finally:
        connection.close()
    if [r[0] for r in records] != list(range(total)) or any(r[3] is not None for r in records):
        raise ValueError("server record set incomplete or predictions used as labels")
    maximum_error = 0
    for (index, frame_crc, input_crc), output, stored in zip(capture, outputs, records):
        case = p["cases"][index % 2]
        if (frame_crc, input_crc) != (case["frame_crc"], case["input_crc"]):
            raise ValueError("native acquisition/preprocessing changed")
        _, free, occupied, decision = output
        error = max(abs(a - b) for a, b in zip((free, occupied), case["expected_codes"]))
        if error > 1 or decision != case["free_decision"]:
            raise ValueError("native model outputs changed")
        maximum_error = max(maximum_error, error)
        decoded = decode_record(stored[2])
        if (
            decoded["payload_sha256"] != stored[1]
            or decoded["model_crc"] != model_crc
            or decoded["logits"] != [free, occupied]
            or decoded["free"] != decision
            or decoded["jpeg"]["crc"] != [3767215609, 399087368][index % 2]
        ):
            raise ValueError("stored payload/image/model does not match native provenance")
    journal = json.loads((actual / "receipts.json").read_text())["attempts"]
    if (
        sum(e["status"] == 201 for e in journal) != total
        or sum(e.get("reply_lost", False) for e in journal) != 1
    ):
        raise ValueError("server commit/lost-reply scenario incomplete")
    if sum(e["status"] == 200 for e in journal) < 2 or not any(e["status"] == 503 for e in journal):
        raise ValueError("duplicate/outage path not exercised")
    if total == 200 and set(
        e["capture"] for e in journal if 50 <= e["capture"] < 60 and e["status"] == 503
    ) != set(range(50, 60)):
        raise ValueError("ten-capture outage not exercised")
    snapshots = []
    for name in ("esp32_delivery.py", "esp32_delivery_browser.py", "esp32_delivery_results.py"):
        dest = out / "sources" / name
        if not dest.exists():
            shutil.copyfile(w / "applications/camera_pv" / name, dest)
        snapshots.append(reference(w, dest))
    report.update(
        {
            "passed": True,
            "native_cycles": total,
            "server_unique_records": len(records),
            "maximum_output_code_difference": maximum_error,
            "duplicate_receipts": sum(e["status"] == 200 for e in journal),
            "server503_responses": sum(e["status"] == 503 for e in journal),
            "sources": snapshots,
            "protocol": reference(w, out / "protocol.json"),
            "uart": reference(w, actual / "uart.log"),
            "database": reference(w, actual / "receiver.sqlite3"),
            "logical_interval_s": 60,
            "logical_interval_is_wall_time": False,
            "energy_j": None,
            "energy_estimate_j": None,
            "hardware_time_s": None,
            "physical_board_verified": False,
            "training_performed": False,
            "source_smoke": source["protocol"],
        }
    )
    write_json(out / "report.json", report)
    close(out)
    print(json.dumps(report, indent=2), flush=True)
    return report
