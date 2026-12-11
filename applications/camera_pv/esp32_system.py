"""Bounded camera/model/JPEG/local-network smoke; optional tools stay isolated."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import shutil
import sys
import zlib
from pathlib import Path

from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def rgb565(pixels):
    import numpy as np

    rgb = np.asarray(pixels, dtype=np.uint16)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or (rgb > 255).any():
        raise ValueError("RGB888 frame required")
    return ((rgb[..., 0] >> 3) << 11 | (rgb[..., 1] >> 2) << 5 | rgb[..., 2] >> 3).astype("<u2")


def expand565(packed):
    import numpy as np

    r, g, b = packed >> 11, (packed >> 5) & 63, packed & 31
    return np.stack(((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)), -1).astype(
        np.uint8
    )


def normalization_lut(exponent: int):
    import numpy as np

    from applications.camera_pv.transfer_data import normalize

    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, None, None, :], (1, 3, 1, 256))
    scaled = normalize(ramp).numpy()[0, :, 0] / np.float32(2.0**exponent)
    codes = np.floor(scaled + np.float32(0.5))
    if (codes < -32768).any() or (codes > 32767).any():
        raise ValueError("normalization exceeds fixed model input range")
    return codes.astype("<i2")


def sample_roi(packed, box: list[int], mask, lut):
    import numpy as np

    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= packed.shape[1] and 0 <= y0 < y1 <= packed.shape[0]):
        raise ValueError("ROI outside frame")
    if np.shape(mask) != (96, 96):
        raise ValueError("fixed96 polygon mask required")
    xs = x0 + (2 * np.arange(96) + 1) * (x1 - x0) // 192
    ys = y0 + (2 * np.arange(96) + 1) * (y1 - y0) // 192
    rgb = expand565(packed[ys[:, None], xs[None, :]])
    rgb[np.asarray(mask) == 0] = 0
    return np.stack([lut[c, rgb[..., c]] for c in range(3)], -1).astype("<i2")


def prepare(workspace: Path, plan_path: Path) -> Path:
    import numpy as np
    import torch
    from PIL import Image, ImageDraw

    w = workspace.resolve()
    plan = json.loads((w / plan_path).read_text(encoding="utf-8"))
    if plan["frame_size"] != [640, 360] or plan["source_probe_indices"] != [0, 8]:
        raise ValueError("outside the reviewed two-frame scope")
    parent, _ = read_document(w, Path(plan["source"]), "protocol.json")
    # Bind the original public full-frame lineage rather than substituting crop mosaics.
    raw_path = Path("artifacts/camera_pv_local_raw/20261208T190830530859Z_094fa3e1a4")
    raw, _ = read_document(w, raw_path, "manifest.json")
    qat = Path("artifacts/camera_pv_esp32_int16_qat/20261209T114641365936Z_2fbb49390e")
    selected, _ = read_document(w, qat, "selected.json")
    sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
    with contextlib.redirect_stdout(io.StringIO()):
        from esp_ppq.api import load_native_graph
    torch.set_num_threads(2)
    graph = load_native_graph(str(w / selected["native_graph"]["path"]))
    executor = native_executor(graph)
    out = reserve(w, "camera_pv_esp32_system", False)
    project = out / "project"
    template = w / "applications/camera_pv/esp32_system_firmware"
    shutil.copytree(template, project)
    (out / "sources").mkdir()
    code = []
    for path in [Path(__file__), w / "applications/camera_pv/esp32_reference.py", w / plan_path]:
        dest = out / "sources" / path.name
        shutil.copyfile(path, dest)
        code.append(reference(w, dest))
    (out / "fixtures").mkdir()
    main = project / "main"
    shutil.copyfile(w / parent["model"]["path"], main / "model.espdl")
    lut = normalization_lut(parent["input_exponent"])
    masks, cases = [], []
    width, height = plan["frame_size"]
    for index, probe in enumerate(plan["source_probe_indices"]):
        row = parent["cases"][probe]["source"]
        frame = next(
            f
            for f in raw["frames"]
            if f["camera"] == row["camera"] and f["timestamp"] == row["timestamp"]
        )
        path = w / frame["image"]["path"]
        if sha256_file(path) != frame["image"]["sha256"]:
            raise ValueError("source parking frame changed")
        with Image.open(path) as image:
            sx, sy = width / image.width, height / image.height
            pixels = np.asarray(
                image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            )
        polygon = [(round(x * sx), round(y * sy)) for x, y in row["polygon"]]
        xs, ys = zip(*polygon)
        box = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
        mask_frame = Image.new("L", (width, height))
        ImageDraw.Draw(mask_frame).polygon(polygon, fill=1)
        xx = box[0] + (2 * np.arange(96) + 1) * (box[2] - box[0]) // 192
        yy = box[1] + (2 * np.arange(96) + 1) * (box[3] - box[1]) // 192
        mask = np.asarray(mask_frame)[yy[:, None], xx[None, :]]
        masks.append(mask)
        packed = rgb565(pixels)
        codes = sample_roi(packed, box, mask, lut)
        value = torch.from_numpy(codes.astype(np.float32).transpose(2, 0, 1)[None])
        value *= 2.0 ** parent["input_exponent"]
        with torch.inference_mode():
            logits = executor.forward(value)[0].numpy().ravel()
        expected = np.rint(logits / 2.0 ** parent["output_exponent"]).astype(int).tolist()
        fixture = out / "fixtures" / f"frame_{index}.rgb"
        fixture.write_bytes(pixels.tobytes())
        np.save(out / "fixtures" / f"frame_{index}.npy", packed)
        (out / "fixtures" / f"input_{index}.bin").write_bytes(codes.tobytes())
        cases.append(
            {
                "index": index,
                "source": row,
                "frame": frame["image"],
                "fixture": reference(w, fixture),
                "box": box,
                "polygon": polygon,
                "frame_crc": zlib.crc32(packed.tobytes()),
                "input_crc": zlib.crc32(codes.tobytes()),
                "expected_codes": expected,
                "argmax": int(expected[1] > expected[0]),
                "free_decision": int(
                    (expected[0] - expected[1]) * 2.0 ** parent["output_exponent"]
                    >= math.log(parent["threshold"] / (1 - parent["threshold"]))
                ),
            }
        )
    (main / "masks.bin").write_bytes(np.stack(masks).tobytes())
    margin = math.log(parent["threshold"] / (1 - parent["threshold"]))
    header = [
        "#pragma once",
        "#include <cstdint>",
        f"constexpr int INPUT_EXP={parent['input_exponent']};",
        f"constexpr double CUT_MARGIN={margin:.17g};",
        f"constexpr double OUTPUT_STEP={2.0 ** parent['output_exponent']:.17g};",
        "constexpr int16_t NORMALIZE[3][256] = "
        + json.dumps(lut.tolist()).replace("[", "{").replace("]", "}")
        + ";",
        "constexpr int BOXES[2][4] = "
        + json.dumps([c["box"] for c in cases]).replace("[", "{").replace("]", "}")
        + ";",
    ]
    (main / "system_cases.h").write_text("\n".join(header), encoding="utf-8")
    # Reuse pinned NN/JPEG libraries read-only, with their original headers and SDK.
    old_build = (
        w / "artifacts/camera_pv_esp32_emulator/20261209T171940294321Z_2c11ebc70c/project/build"
    )
    vendor = w / plan["tool_root"] / "esp-dl/esp-dl"
    include = [
        "dl",
        "dl/tool/include",
        "dl/tensor/include",
        "dl/base",
        "dl/base/isa",
        "dl/base/isa/c",
        "dl/base/isa/tie728",
        "dl/base/isa/xtensa",
        "dl/math/include",
        "dl/model/include",
        "dl/module/include",
        "fbs_loader/include",
        "vision/image",
        "vision/image/isa",
    ]
    component = project / "components/esp-dl"
    component.mkdir(parents=True)
    libs = [
        old_build / "esp-idf/esp-dl/libesp-dl.a",
        vendor / "fbs_loader/lib/esp32s3/libfbs_model.a",
    ]
    cmake = "idf_component_register(INCLUDE_DIRS " + " ".join(
        '"' + (vendor / p).as_posix() + '"' for p in include
    )
    cmake += (
        " REQUIRES esp_hw_support esp_mm esp_partition esp_timer mbedtls"
        " spi_flash dl_fft esp_new_jpeg)\n"
    )
    cmake += (
        "target_link_libraries(${COMPONENT_LIB} INTERFACE "
        + " ".join('"' + p.as_posix() + '"' for p in libs)
        + ")\n"
    )
    (component / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
    managed = old_build.parent / "managed_components"
    (project / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.16)\nset(EXTRA_COMPONENT_DIRS "'
        + managed.as_posix()
        + '")\n'
        "include($ENV{IDF_PATH}/tools/cmake/project.cmake)\n"
        "idf_build_set_property(MINIMAL_BUILD ON)\nproject(edgeai_system)\n",
        encoding="utf-8",
    )
    protocol = {
        "plan": plan,
        "source": reference(w, Path(plan["source"]) / "protocol.json"),
        "model": reference(w, main / "model.espdl"),
        "cases": cases,
        "threshold": parent["threshold"],
        "code": code,
        "libraries": [reference(w, p) for p in libs],
        "project_files": [reference(w, p) for p in project.rglob("*") if p.is_file()],
        "provenance": to_dict(capture_provenance(w, runtime_packages=("torch", "numpy", "Pillow"))),
    }
    write_json(out / "protocol.json", protocol)
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print(out.relative_to(w), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/esp32_system_plan.json")
    )
    args = parser.parse_args()
    prepare(Path.cwd(), args.plan)
