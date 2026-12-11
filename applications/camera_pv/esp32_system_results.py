"""Independent checks of native acquisition, model, image receipts and heap ledgers."""

from __future__ import annotations

import math
import re


def collect(workspace, study_path):
    """Seal actual receipts and an unlabelled SQLite image collection after acceptance."""
    import json
    import shutil
    import sqlite3

    import numpy as np
    from PIL import Image

    from applications.camera_pv.esp32_system import expand565
    from applications.camera_pv.esp32_system_browser import image_receipt
    from applications.camera_pv.improvement import read_document, reference
    from applications.camera_pv.roi_study import close
    from applications.camera_pv.train import write_json
    from edge_ai.devices.profile import capture_device_profile
    from edge_ai.utils.artifacts import sha256_file
    from edge_ai.utils.provenance import capture_provenance
    from edge_ai.utils.serialization import to_dict

    w, out = workspace.resolve(), (workspace / study_path).resolve()
    if not out.is_relative_to(w) or (out / "complete.json").exists():
        raise ValueError("new workspace study required")
    p = json.loads((out / "protocol.json").read_text())
    if (
        sha256_file(out / "protocol.json")
        != json.loads((out / "protocol.complete.json").read_text())["sha256"]
    ):
        raise ValueError("frozen protocol changed")
    for ref in p["project_files"] + p["code"] + p["libraries"]:
        if sha256_file(w / ref["path"]) != ref["sha256"]:
            raise ValueError("frozen project/code/library changed")
    source, _ = read_document(w, w / p["plan"]["source"], "protocol.json")
    if (w / source["model"]["path"]).read_bytes() != (
        out / "project/main/model.espdl"
    ).read_bytes():
        raise ValueError("selected model changed")
    attempts = sorted(out.glob("system_attempt_*"))
    actual = attempts[-1]
    state = json.loads((actual / "browser_result.json").read_text())
    if state["status"] != "done" or [f["index"] for f in state["feeds"]] != [0, 1]:
        raise ValueError("virtual camera/browser did not complete")
    receipts = json.loads((actual / "receipts.json").read_text())
    report = summarize_system((actual / "uart.log").read_text(), p, receipts)
    for caps in (2052, 1024):
        cycle_free = [
            m["free"] for m in report["heap"] if m["stage"] == "cycle_end" and m["caps"] == caps
        ]
        if len(set(cycle_free)) != 1:
            raise ValueError("cycle-end heap grew between the two cycles")
    samples, quality = [], []
    for case in p["cases"]:
        index = case["index"]
        if sha256_file(w / case["fixture"]["path"]) != case["fixture"]["sha256"]:
            raise ValueError("virtual camera fixture changed")
        if (w / case["fixture"]["path"]).read_bytes() != (
            actual / "web" / f"frame_{index}.rgb"
        ).read_bytes():
            raise ValueError("browser was shown a different camera fixture")
        path = actual / f"received_image_{index}.jpg"
        if image_receipt(path.read_bytes(), index) != receipts["received"]["image"][str(index)]:
            raise ValueError("received image changed after acceptance")
        wire = np.load(out / "fixtures" / f"frame_{index}.npy")
        with Image.open(path) as image:
            decoded = np.asarray(image.convert("RGB"), dtype=np.float64)
        original = expand565(wire).astype(np.float64)
        mse = float(np.mean((decoded - original) ** 2))
        quality.append(
            {
                "index": index,
                "mae_rgb": float(np.mean(np.abs(decoded - original))),
                "psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
            }
        )
        samples.append(
            {
                "sequence": index,
                "image": reference(w, path),
                "camera_id": case["source"]["camera"],
                "source_timestamp": case["source"]["timestamp"],
                "timestamp_basis": "historical public frame replay, not live capture",
                "model": p["model"],
                "slot_id": case["source"]["slot_id"],
                "calibration": {"box": case["box"], "polygon": case["polygon"]},
                "prediction": receipts["received"]["status"][str(index)],
                "label": None,
                "label_status": "needs_review",
            }
        )
    database = out / "collection.sqlite3"
    if database.exists():
        raise FileExistsError(database)
    connection = sqlite3.connect(database)
    try:
        connection.execute(
            "CREATE TABLE images (sequence INTEGER PRIMARY KEY, "
            "image_path TEXT NOT NULL, sha256 TEXT NOT NULL, "
            "metadata_json TEXT NOT NULL, label INTEGER, "
            "label_status TEXT NOT NULL CHECK(label_status='needs_review'))"
        )
        connection.executemany(
            "INSERT INTO images VALUES (?, ?, ?, ?, NULL, 'needs_review')",
            [
                (
                    s["sequence"],
                    s["image"]["path"],
                    s["image"]["sha256"],
                    json.dumps(s, sort_keys=True),
                )
                for s in samples
            ],
        )
        connection.commit()
        assert (
            connection.execute("SELECT count(*) FROM images WHERE label IS NULL").fetchone()[0] == 2
        )
    finally:
        connection.close()
    write_json(
        out / "collection.json",
        {
            "samples": samples,
            "database": reference(w, database),
            "no_training": True,
            "predictions_are_not_labels": True,
        },
    )
    snapshots = []
    for name in ("esp32_system_browser.py", "esp32_system_results.py", "esp32_system_web.html"):
        path = w / "applications/camera_pv" / name
        dest = out / "sources" / name
        shutil.copyfile(path, dest)
        snapshots.append(reference(w, dest))
    firmware = out / "project/build/merged-binary.bin"
    report.update(
        {
            "protocol": reference(w, out / "protocol.json"),
            "firmware": reference(w, firmware),
            "firmware_bytes": firmware.stat().st_size,
            "uart": reference(w, actual / "uart.log"),
            "receipts": reference(w, actual / "receipts.json"),
            "collection": reference(w, out / "collection.json"),
            "code": snapshots,
            "jpeg_quality_observed": quality,
            "no_training": True,
            "no_threshold_fitting": True,
            "provenance": to_dict(capture_provenance(w)),
            "host_device": to_dict(capture_device_profile()),
            "tools": {"esp_idf": "5.5.2", "esp_dl": "3.3.14", "esp_emu": "1.4.0", "relay": "2.0.0"},
            "limitations": [
                "two known-frame640x360 fixed-calibration smoke; not accuracy assessment",
                "nearest-neighbor preprocessing differs from full dataset baseline",
                "virtual OV2640 pins, not physical XIAO/OV3660 validation",
                "emulated Wi-Fi with local HTTP only; no TLS, real RF or energy",
                "one HTTP503 retry in RAM; no persistent offline queue or reset recovery",
                "no camera-motion registration, PV/sleep or on-device training",
            ],
        }
    )
    write_json(out / "report.json", report)
    (out / "report.md").write_text(
        "# Native integrated smoke passed\n\n"
        "Two public full parking frames shown to virtual OV2640. Native RGB565 acquisition, "
        "ROI nearest-neighbor sampling/masking/normalization and model outputs match CPU exactly. "
        "Same selected INT16 network/cut; no training.\n\n"
        f"JPEG640x360 quality70: {report['jpeg_bytes']} bytes; "
        "server received both files and statuses. "
        "An injected HTTP503 forced a byte-identical successful retry. "
        "Human-review staging is in collection.sqlite3; "
        "both labels are NULL, model predictions stored separately.\n\n"
        f"PSRAM peak{report['psram_peak_bytes']} B, "
        f"minimum free{report['psram_minimum_free_bytes']} B; "
        f"internal8-bit heap peak{report['internal_8bit_peak_bytes']} B, "
        f"minimum free{report['internal_8bit_minimum_free_bytes']} B. "
        f"Firmware{report['firmware_bytes']} B. "
        "Cycle-end heap free is equal across these two cycles.\n\n"
        "Software-only result, not physical sensor/RF/board-fit/time/energy verification. "
        "No alignment, TLS, durable offline queue, sleep/PV or training in this milestone.\n",
        encoding="utf-8",
    )
    close(out)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("heap", "code", "host_device", "provenance")
            },
            indent=2,
        )
    )
    return report


def summarize_system(uart: str, protocol: dict, receipts: dict) -> dict:
    cases = protocol["cases"]
    if len(cases) != 2 or [c["index"] for c in cases] != [0, 1]:
        raise ValueError("exactly two ordered cases required")
    if (
        re.findall(r"SYS_DONE (\d+) (\d+)", uart) != [("2", "0")]
        or re.findall(r"SYS_SELF_TEST (-?\d+)", uart) != ["0"]
        or re.findall(r"SYS_START psram=(\d+)", uart) != ["8388608"]
        or uart.count("SYS_WIFI ready") != 1
        or "SYS_FAIL" in uart
    ):
        raise ValueError("native completion, self-test, network or PSRAM check failed")
    inputs = re.findall(r"SYS_INPUT (\d+) (\d+) (\d+)", uart)
    outputs = re.findall(r"SYS_RESULT (\d+) (-?\d+) (-?\d+) ([01])", uart)
    jpegs = re.findall(r"SYS_JPEG (\d+) (\d+) (\d+)", uart)
    if any([int(r[0]) for r in rows] != [0, 1] for rows in (inputs, outputs, jpegs)):
        raise ValueError("missing, duplicate or reordered frame results")
    if any(set(receipts["received"][kind]) != {"0", "1"} for kind in ("status", "image")):
        raise ValueError("missing or unexpected received status/image")
    margin = math.log(protocol["threshold"] / (1 - protocol["threshold"]))
    errors, sizes = [], []
    for case, capture, output, jpeg in zip(cases, inputs, outputs, jpegs):
        index = case["index"]
        if list(map(int, capture[1:])) != [case["frame_crc"], case["input_crc"]]:
            raise ValueError("acquisition/preprocessing input mismatch")
        free, occupied, decision = map(int, output[1:])
        error = max(abs(a - b) for a, b in zip((free, occupied), case["expected_codes"]))
        if (
            not all(-32768 <= n <= 32767 for n in (free, occupied))
            or error > 1
            or int(occupied > free) != case["argmax"]
            or decision != case["free_decision"]
            or decision != int((free - occupied) * 2.0**-10 >= margin)
        ):
            raise ValueError("native model outputs/decisions mismatch")
        length, crc = map(int, jpeg[1:])
        image, status = (receipts["received"][kind][str(index)] for kind in ("image", "status"))
        if (
            image["sequence"] != index
            or image["bytes"] != length
            or image["crc"] != crc
            or (image["width"], image["height"]) != (640, 360)
            or status
            != {
                "sequence": index,
                "free": decision,
                "logits": [free, occupied],
                "jpeg_bytes": length,
                "jpeg_crc": crc,
            }
        ):
            raise ValueError("received image/status do not match native outputs")
        errors.append(error)
        sizes.append(length)
    posts = [
        (kind, int(index), int(attempt), int(sent), int(code))
        for kind, index, attempt, sent, code in re.findall(
            r"SYS_POST (status|image) (\d+) (\d+) (\d+) (-?\d+)", uart
        )
    ]
    expected_order = [
        ("status", 0, 0, 201),
        ("image", 0, 0, 503),
        ("image", 0, 1, 201),
        ("status", 1, 0, 201),
        ("image", 1, 0, 201),
    ]
    if [(kind, i, a, code) for kind, i, a, _, code in posts] != expected_order:
        raise ValueError("expected a bounded HTTP503 retry and all successful deliveries")
    journal = receipts["attempts"]
    if len(journal) != len(posts):
        raise ValueError("gateway journal incomplete")
    for entry, (kind, index, _, sent, code) in zip(journal, posts):
        if (entry["kind"], entry["sequence"], entry["bytes"], entry["status"]) != (
            kind,
            index,
            sent,
            code,
        ):
            raise ValueError("gateway and firmware transfer ledgers disagree")
    if journal[1]["sha256"] != journal[2]["sha256"]:
        raise ValueError("retry changed image payload")
    memory = []
    stages = (
        ["start", "wifi", "model", "camera"]
        + ["inference", "jpeg", "upload", "cycle_end"] * 2
        + ["released"]
    )
    rows = re.findall(r"SYS_MEMORY (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)", uart)
    if [(r[0], int(r[1])) for r in rows] != [(s, cap) for s in stages for cap in (2052, 1024)]:
        raise ValueError("whole-program heap ledger incomplete")
    for stage, caps, total, free, minimum, largest in rows:
        caps, total, free, minimum, largest = map(int, (caps, total, free, minimum, largest))
        if (
            not 0 <= minimum <= free <= total
            or not 0 <= largest <= free
            or (caps == 1024 and total > 8388608)
        ):
            raise ValueError("invalid emulated heap accounting")
        memory.append(
            {
                "stage": stage,
                "caps": caps,
                "total": total,
                "free": free,
                "minimum_free": minimum,
                "largest_free_block": largest,
                "peak_allocated": total - minimum,
            }
        )
    return {
        "passed": True,
        "frames": 2,
        "maximum_output_code_difference": max(errors),
        "jpeg_bytes": sizes,
        "retry_verified": True,
        "heap": memory,
        "psram_peak_bytes": max(m["peak_allocated"] for m in memory if m["caps"] == 1024),
        "psram_minimum_free_bytes": min(m["minimum_free"] for m in memory if m["caps"] == 1024),
        "internal_8bit_peak_bytes": max(m["peak_allocated"] for m in memory if m["caps"] == 2052),
        "internal_8bit_minimum_free_bytes": min(
            m["minimum_free"] for m in memory if m["caps"] == 2052
        ),
        "physical_camera_verified": False,
        "physical_rf_verified": False,
        "energy_j": None,
        "energy_estimate_j": None,
        "hardware_time_s": None,
    }
