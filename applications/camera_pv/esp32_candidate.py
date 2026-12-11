"""Native1280 memory/arithmetic/JPEG/network probe; flash replay bypasses the sensor."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import re
import shutil
import sys
import zlib
from pathlib import Path

from applications.camera_pv.esp32_bilinear import coefficients
from applications.camera_pv.esp32_preprocessing import bilinear_roi, geometry
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import normalization_lut, rgb565
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def initializer(value) -> str:
    return json.dumps(value).replace("[", "{").replace("]", "}")


def build_candidate(w: Path, study: Path) -> None:
    target = (w / study).resolve()
    if not target.is_relative_to(w.resolve()) or (target / "complete.json").exists():
        raise ValueError("completed or outside-workspace candidate cannot be built")
    from applications.camera_pv.esp32_emulator import build

    build(w, target)


def prepare(w: Path) -> Path:
    import numpy as np
    import torch
    from PIL import Image

    plan_path = w / "applications/camera_pv/esp32_validation_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    source = Path("artifacts/camera_pv_esp32_system/20261209T210227011099Z_3c0ebcae4c")
    parent, _ = read_document(w, source, "protocol.json")
    compare, _ = read_document(w, Path(plan["source_comparison"]), "protocol.json")
    val, _ = read_document(w, Path(compare["validation"]["path"]).parent, "bank.json")
    gs = geometry(val["rows"], (1280, 720))
    slots = uniform(sorted(gs, key=int), 8)
    sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
    with contextlib.redirect_stdout(io.StringIO()):
        from esp_ppq.api import load_native_graph
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    executor = native_executor(load_native_graph(str(w / compare["graph"]["path"])))
    lut = normalization_lut(-13)
    out = reserve(w, "camera_pv_esp32_candidate", False)
    project = out / "project"
    for ref in parent["project_files"]:
        old = w / ref["path"]
        if reference(w, old) != ref:
            raise ValueError("original native project changed")
        target = project / old.relative_to(w / source / "project")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old, target)
    (out / "fixtures").mkdir()
    # Keep the existing transport runner's unused fixtures; no virtual sensor is attached.
    for i in range(2):
        shutil.copyfile(
            w / source / "fixtures" / f"frame_{i}.rgb", out / "fixtures" / f"frame_{i}.rgb"
        )
    margin = math.log(compare["fixed_threshold"] / (1 - compare["fixed_threshold"]))
    header = [
        "#pragma once",
        '#include "resize.hpp"',
        "constexpr int INPUT_EXP=-13;",
        "constexpr double OUTPUT_STEP=0.0009765625;",
        f"constexpr double CUT_MARGIN={margin:.17g};",
        "constexpr int16_t NORMALIZE[3][256]=" + initializer(lut.tolist()) + ";",
    ]
    descriptions = []
    for index, slot in enumerate(slots):
        g = gs[slot]
        x0, y0, x1, y1 = g["box"]
        mask = np.asarray(g["mask"].crop(g["box"])).ravel().tolist()
        header.append(f"constexpr uint8_t mask{index}[]=" + initializer(mask) + ";")
        axes = []
        for axis, length in (("x", x1 - x0), ("y", y1 - y0)):
            values = coefficients(length)
            stride = max(len(v) for _, v in values)
            label = f"axis{index}{axis}"
            header += [
                f"constexpr uint16_t {label}s[]=" + initializer([a for a, _ in values]) + ";",
                f"constexpr uint16_t {label}n[]=" + initializer([len(v) for _, v in values]) + ";",
                f"constexpr int32_t {label}w[]="
                + initializer([v for _, vs in values for v in vs + [0] * (stride - len(vs))])
                + ";",
            ]
            axes.append("{" + f"{label}s,{label}n,{label}w,{stride}" + "}")
        descriptions.append(
            "{" + f"{x0},{y0},{x1 - x0},{y1 - y0},mask{index}," + ",".join(axes) + "}"
        )
    header.append("constexpr ResizePlan PLANS[]={" + ",".join(descriptions) + "};")
    # Budget scratch for every calibrated slot, including larger slots not selected as probes.
    scratch = max(g["box"][3] - g["box"][1] for g in gs.values()) * 96 * 3
    header.append(f"constexpr size_t SCRATCH_BYTES={scratch};")
    main = project / "main"
    (main / "candidate_cases.h").write_text("\n".join(header), encoding="utf-8")
    cases, packed_frames = [], []
    for index, case in enumerate(parent["cases"]):
        image_path = w / case["frame"]["path"]
        if reference(w, image_path) != case["frame"]:
            raise ValueError("replay frame changed")
        with Image.open(image_path) as image:
            if image.size != (1280, 720):
                raise ValueError("replay frame size changed")
            packed = rgb565(np.asarray(image.convert("RGB")))
        packed_frames.append(packed.tobytes())
        for slot in slots:
            codes = bilinear_roi(packed, gs[slot], lut)
            value = torch.from_numpy(codes.astype(np.float32).transpose(2, 0, 1)[None]) * 2.0**-13
            with torch.inference_mode():
                logits = executor.forward(value)[0].numpy().ravel()
            expected = np.rint(logits / 2.0**-10).astype(int).tolist()
            cases.append(
                {
                    "index": len(cases),
                    "frame_index": index,
                    "slot_id": slot,
                    "box": gs[slot]["box"],
                    "frame": case["frame"],
                    "frame_crc": zlib.crc32(packed.tobytes()),
                    "input_crc": zlib.crc32(codes.tobytes()),
                    "expected_codes": expected,
                    "free_decision": int(
                        (expected[0] - expected[1]) * 2.0**-10
                        >= math.log(compare["fixed_threshold"] / (1 - compare["fixed_threshold"]))
                    ),
                }
            )
    (main / "frames.bin").write_bytes(b"".join(packed_frames))
    template = w / "applications/camera_pv/esp32_bilinear_firmware"
    for name in ("resize.cpp", "resize.hpp"):
        shutil.copyfile(template / name, main / name)
    old_main = (main / "app_main.cpp").read_text(encoding="utf-8")
    prefix = old_main.split('extern "C" void app_main()', 1)[0]
    prefix = prefix.replace("WIDTH=640, HEIGHT=360", "WIDTH=1280, HEIGHT=720")
    prefix = prefix.replace('#include "system_cases.h"', '#include "candidate_cases.h"')
    (main / "app_main.cpp").write_text(
        prefix + (template / "body.cpp.in").read_text(), encoding="utf-8"
    )
    cmake = (
        (main / "CMakeLists.txt")
        .read_text()
        .replace("SRCS app_main.cpp", "SRCS app_main.cpp resize.cpp")
    )
    (main / "CMakeLists.txt").write_text(
        cmake + "\ntarget_add_binary_data(${COMPONENT_LIB} frames.bin BINARY)\n"
    )
    (project / "partitions.csv").write_text(
        "# Replay probe only: no durable queue partition\n"
        "nvs,data,nvs,0x9000,0x6000,\nphy_init,data,phy,0xf000,0x1000,\n"
        "factory,app,factory,0x10000,0x7f0000,\n"
    )
    sources = []
    for path in [
        Path(__file__),
        plan_path,
        *template.iterdir(),
        w / "applications/camera_pv/esp32_bilinear.py",
        w / "applications/camera_pv/esp32_candidate_web.html",
        w / "applications/camera_pv/esp32_system_browser.py",
        w / "applications/camera_pv/esp32_preprocessing.py",
        w / "applications/camera_pv/esp32_reference.py",
    ]:
        dest = out / "sources" / path.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, dest)
        sources.append(reference(w, dest))
    write_json(
        out / "protocol.json",
        {
            "plan": {**parent["plan"], "scope": plan["mcu"]["scope"]},
            "candidate_plan": plan,
            "source_system": reference(w, w / source / "protocol.json"),
            "model": compare["model"],
            "graph": compare["graph"],
            "cases": cases,
            "slots": slots,
            "scratch_bytes": scratch,
            "fixture_flash_bytes": 2 * 1280 * 720 * 2,
            "libraries": parent["libraries"],
            "code": sources,
            "project_files": [reference(w, p) for p in project.rglob("*") if p.is_file()],
            "provenance": to_dict(
                capture_provenance(w, runtime_packages=("torch", "numpy", "Pillow"))
            ),
        },
    )
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print("PREPARED", out.relative_to(w), flush=True)
    return out


def browse(w: Path, study: Path) -> None:
    from PIL import Image

    from applications.camera_pv import esp32_system_browser as transport

    def receipt(body: bytes, index: int) -> dict:
        with Image.open(io.BytesIO(body)) as image:
            image.load()
            if image.format != "JPEG" or image.size != (1280, 720):
                raise ValueError("candidate JPEG format/dimensions mismatch")
        return {
            "sequence": index,
            "bytes": len(body),
            "crc": zlib.crc32(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "width": 1280,
            "height": 720,
        }

    original_receipt, original_html = transport.image_receipt, transport.browser_html
    template = Path(__file__).with_name("esp32_candidate_web.html").read_text()
    transport.image_receipt = receipt
    transport.browser_html = lambda url: template.replace("RELAY_URL", json.dumps(url))
    try:
        transport.run(w, study)
    finally:
        transport.image_receipt, transport.browser_html = original_receipt, original_html


def collect(w: Path, study: Path) -> dict:
    out = w / study
    if (out / "complete.json").exists():
        raise FileExistsError("completed candidate probe is immutable")
    p = json.loads((out / "protocol.json").read_text())
    if (
        sha256_file(out / "protocol.json")
        != json.loads((out / "protocol.complete.json").read_text())["sha256"]
    ):
        raise ValueError("candidate protocol changed")
    for ref in [*p["code"], *p["project_files"], *p["libraries"], p["model"], p["graph"]]:
        if reference(w, Path(ref["path"])) != ref:
            raise ValueError("frozen candidate input changed")
    attempt = sorted(out.glob("system_attempt_*"))[-1]
    text = (attempt / "uart.log").read_text(encoding="utf-8")
    state = json.loads((attempt / "browser_result.json").read_text())
    if sha256_file(attempt / "web/firmware.bin") != sha256_file(
        out / "project/build/merged-binary.bin"
    ):
        raise ValueError("executed firmware differs from retained build")
    if state["status"] != "done" or state.get("camera_capture") is not False:
        raise ValueError("candidate emulator did not finish as a replay")
    if "SYS_FAIL" in text or re.findall(r"SYS_SELF_TEST (\d+)", text) != ["0"]:
        raise ValueError("native failure or self-test failure")
    if re.findall(r"SYS_DONE (\d+) (\d+)", text) != [("2", "0")]:
        raise ValueError("native completion mismatch")
    inputs = [tuple(map(int, v)) for v in re.findall(r"SYS_INPUT (\d+) (\d+) (\d+)", text)]
    results = [
        tuple(map(int, v)) for v in re.findall(r"SYS_RESULT (\d+) (-?\d+) (-?\d+) (\d+)", text)
    ]
    if inputs != [(c["index"], c["frame_crc"], c["input_crc"]) for c in p["cases"]]:
        raise ValueError("native frame/input CRC mismatch")
    if results != [(c["index"], *c["expected_codes"], c["free_decision"]) for c in p["cases"]]:
        raise ValueError("native output/decision mismatch")
    receipts = json.loads((attempt / "receipts.json").read_text())
    jpegs = [tuple(map(int, v)) for v in re.findall(r"SYS_JPEG (\d+) (\d+) (\d+)", text)]
    if len(jpegs) != 2 or set(receipts["received"]["image"]) != {"0", "1"}:
        raise ValueError("incomplete JPEG delivery")
    if set(receipts["received"]["status"]) != {"0", "1"}:
        raise ValueError("incomplete status delivery")
    for index, length, crc in jpegs:
        image = receipts["received"]["image"][str(index)]
        if (image["bytes"], image["crc"], image["width"], image["height"]) != (
            length,
            crc,
            1280,
            720,
        ):
            raise ValueError("JPEG receipt mismatch")
        if sha256_file(attempt / f"received_image_{index}.jpg") != image["sha256"]:
            raise ValueError("received image changed")
        status = receipts["received"]["status"][str(index)]
        expected_status = {
            "sequence": index,
            "width": 1280,
            "height": 720,
            "probes": 8,
            "jpeg_bytes": length,
            "jpeg_crc": crc,
        }
        if status != expected_status:
            raise ValueError("image/status association mismatch")
        if json.loads((attempt / f"received_status_{index}.json").read_text()) != status:
            raise ValueError("received status changed")
    image_zero = [r for r in receipts["attempts"] if r["kind"] == "image" and r["sequence"] == 0]
    if [r["status"] for r in image_zero] != [503, 201] or len(
        {r["sha256"] for r in image_zero}
    ) != 1:
        raise ValueError("injected503 was not retried byte-identically")
    memory = [
        tuple([stage, *map(int, nums)])
        for stage, *nums in re.findall(r"SYS_MEMORY (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)", text)
    ]
    heaps = {}
    if len(memory) < 12 or not {"wifi", "model", "jpeg", "cycle_end"} <= {v[0] for v in memory}:
        raise ValueError("incomplete memory evidence")
    for cap in sorted({v[1] for v in memory}):
        rows = [v for v in memory if v[1] == cap]
        heaps[str(cap)] = {
            "peak_allocated_bytes": max(v[2] - v[4] for v in rows),
            "minimum_free_bytes": min(v[4] for v in rows),
            "minimum_largest_block_bytes": min(v[5] for v in rows),
            "total_bytes": rows[0][2],
        }
        drained = [v[3] for v in rows if v[0] == "cycle_end"]
        if len(drained) != 2 or abs(drained[1] - drained[0]) > 4096:
            raise ValueError("unexpected retained memory after two cycles")
    report = {
        "probes_exact": len(results),
        "frames_replayed": 2,
        "camera_capture": False,
        "heaps": heaps,
        "jpegs": receipts["received"]["image"],
        "transport_attempts": receipts["attempts"],
        "memory_trace": memory,
        "firmware_bytes": (out / "project/build/edgeai_system.bin").stat().st_size,
        "executed_firmware": reference(w, attempt / "web/firmware.bin"),
        "runtime_files": [reference(w, f) for f in (attempt / "web/pkg").iterdir() if f.is_file()],
        "artificial_fixture_flash_bytes": p["fixture_flash_bytes"],
        "host_wall_time_s": state["host_elapsed_s"],
        "energy_j": None,
        "energy_estimate_j": None,
        "hardware_time_s": None,
        "limitations": p["candidate_plan"]["mcu"]["scope"],
    }
    write_json(out / "report.json", report)
    close(out)
    print("COMPLETE", study, json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "build", "browse", "collect"))
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "prepare":
        prepare(workspace)
    elif args.command == "build":
        build_candidate(workspace, args.study)
    elif args.command == "browse":
        browse(workspace, args.study)
    else:
        collect(workspace, args.study)
