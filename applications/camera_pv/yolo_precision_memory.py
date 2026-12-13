"""Compile an allocation-only ESP32-S3 probe with pinned cached SDK libraries."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import re
import subprocess
from collections import Counter
from ctypes import wintypes
from pathlib import Path

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.train import write_json
from applications.camera_pv.yolo_precision import init, tool_environment

BASE = Path("artifacts/camera_pv_esp32_system/20261209T203410602095Z_1abe64b42c/project/build")
ROOT = Path("artifacts/esp32_emulator_setup")
BODY = r"""
#include <cstdio>
#include <cstdint>
#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_psram.h"
extern const uint8_t model_espdl[] asm("_binary_model_espdl_start");
static void memory(const char *stage) {
 for(auto cap:{MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT,MALLOC_CAP_SPIRAM})
  printf("EDGEAI_MEMORY %s %u %u %u %u %u\n",stage,unsigned(cap),
   unsigned(heap_caps_get_total_size(cap)),unsigned(heap_caps_get_free_size(cap)),
   unsigned(heap_caps_get_minimum_free_size(cap)),unsigned(heap_caps_get_largest_free_block(cap)));
 fflush(stdout);
}
static void failed(size_t size,uint32_t caps,const char *function) {
 printf("EDGEAI_FAIL allocation %u %u %s\n",unsigned(size),unsigned(caps),function);fflush(stdout);
}
extern "C" void app_main() {
 printf("EDGEAI_START allocation_only\nEDGEAI_PSRAM %u\n",unsigned(esp_psram_get_size()));
 heap_caps_register_failed_alloc_callback(failed);
 memory("before");
 for(bool copy:{false,true}) {
  printf("EDGEAI_MODE param_copy=%d\n",int(copy));fflush(stdout);
  auto *model=new dl::Model(reinterpret_cast<const char*>(model_espdl),
    fbs::MODEL_LOCATION_IN_FLASH_RODATA,64*1024,dl::MEMORY_MANAGER_GREEDY,nullptr,copy);
  memory(copy?"copy_loaded":"flash_loaded");
  printf("EDGEAI_MODEL_OK %d %u %u\n",int(copy),unsigned(model->get_inputs().size()),
    unsigned(model->get_outputs().size()));fflush(stdout);
  delete model;
  memory(copy?"copy_released":"flash_released");
 }
 printf("EDGEAI_DONE 0 0\n");fflush(stdout);
}
"""


def binary_info(path, bits):
    from esp_ppq.parser.espdl import helper

    blob = path.read_bytes()
    if blob[:4] != b"EDL2":
        raise ValueError("unexpected model format")
    graph = helper.Model.Model.GetRootAs(blob[16:], 0).Graph()
    constants = {
        graph.Initializer(i).Name().decode(): graph.Initializer(i)
        for i in range(graph.InitializerLength())
    }
    types = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 13: 8}

    def tensor(t):
        shape = [int(t.Dims(i)) for i in range(t.DimsLength())]
        return {
            "name": t.Name().decode(),
            "shape": shape,
            "dtype": int(t.DataType()),
            "bytes": math.prod(shape) * types[t.DataType()],
        }

    matrices = {}
    for i in range(graph.NodeLength()):
        node = graph.Node(i)
        if node.OpType().decode() in ("Conv", "Gemm", "ConvTranspose"):
            weight = constants[node.Input(1).decode()]
            matrices[node.Name().decode()] = int(weight.DataType())
    if not matrices or set(matrices.values()) != {3 if bits == 8 else 5}:
        raise ValueError("serialized matrices do not match requested precision")
    return {
        "file_bytes": len(blob),
        "matrix_count": len(matrices),
        "matrix_dtypes": matrices,
        "constant_payload_bytes": sum(tensor(t)["bytes"] for t in constants.values()),
        "constant_dtype_counts": dict(Counter(str(t.DataType()) for t in constants.values())),
        "inputs": [helper.printable_value_info(graph.Input(i)) for i in range(graph.InputLength())],
        "outputs": [
            helper.printable_value_info(graph.Output(i)) for i in range(graph.OutputLength())
        ],
        "test_vectors_embedded": bool(
            graph.TestInputsValueLength() or graph.TestOutputsValueLength()
        ),
    }


def command_args(command):
    n = ctypes.c_int()
    fn = ctypes.windll.shell32.CommandLineToArgvW
    fn.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    fn.restype = ctypes.POINTER(wintypes.LPWSTR)
    p = fn(command, ctypes.byref(n))
    result = [p[i] for i in range(n.value)]
    ctypes.windll.kernel32.LocalFree(p)
    return result


def prepare(w, native):
    init(w)
    tool_environment(w)
    import contextlib

    from esp_ppq.api import export_ppq_graph, get_target_platform, load_native_graph

    model, _ = read_document(w, native, "model.json")
    bits = model["bits"]
    out = reserve(w, f"camera_pv_yolo_int{bits}_allocation", False)
    project = out / "project"
    main = project / "main"
    main.mkdir(parents=True)
    (main / "app_main.cpp").write_text(BODY)
    graph = load_native_graph(str(w / model["native"]["path"]))
    with (out / "production_export.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            export_ppq_graph(
                graph,
                get_target_platform(
                    "esp32s3", quant_type="w8a8" if bits == 8 else "w16a16", debug=bits == 16
                ),
                str(main / "model.espdl"),
                str(out / "production_quantization.json"),
            )
    facts = binary_info(main / "model.espdl", bits)
    write_json(out / "binary.json", facts)
    write_json(
        out / "protocol.json",
        {
            "model": reference(w, native / "model.json"),
            "production_binary": reference(w, main / "model.espdl"),
            "plan": {"tool_root": ROOT.as_posix()},
            "scope": (
                "Allocation only in ESP32-S3 emulator with8MiB PSRAM/8MiB flash; "
                "no inference/camera/radio/energy proof"
            ),
            "param_copy_modes": [False, True],
            "internal_pool_bytes": 65536,
            "firmware_source": reference(w, main / "app_main.cpp"),
            "code": reference(w, Path(__file__).relative_to(w)),
        },
    )
    print("ALLOCATION_PROJECT", out, flush=True)


def build(w, study):
    out = w / study
    base = w / BASE
    root = w / ROOT
    build = out / "project/build"
    build.mkdir(exist_ok=False)
    tools = root / "tools/xtensa-esp-elf/xtensa-esp-elf/bin"
    commands = []

    def run(command, cwd=base):
        commands.append({"command": list(map(str, command)), "cwd": str(cwd)})
        with (build / f"stage_{len(commands):02d}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run(
                list(map(str, command)), cwd=cwd, stdout=log, stderr=subprocess.STDOUT
            )
        if result.returncode:
            print((build / f"stage_{len(commands):02d}.log").read_text()[-5000:], flush=True)
            raise RuntimeError("allocation firmware build failed")

    entry = next(
        r
        for r in json.loads((base / "compile_commands.json").read_text())
        if r["file"].endswith("app_main.cpp")
    )
    cmd = command_args(entry["command"])
    cmd[cmd.index("-o") + 1] = str(build / "app_main.cpp.obj")
    cmd[cmd.index("-c") + 1] = str(out / "project/main/app_main.cpp")
    for flag in ("-MF", "-MT"):
        if flag in cmd:
            cmd[cmd.index(flag) + 1] = str(
                build / ("main.d" if flag == "-MF" else "app_main.cpp.obj")
            )
    run(cmd)
    run(
        [
            tools / "xtensa-esp32s3-elf-objcopy.exe",
            "-I",
            "binary",
            "-O",
            "elf32-xtensa-le",
            "-B",
            "xtensa",
            "--set-section-alignment",
            ".data=16",
            "--rename-section",
            ".data=.rodata.embedded",
            "model.espdl",
            build / "model.o",
        ],
        out / "project/main",
    )
    library = build / "libmain.a"
    run(
        [
            tools / "xtensa-esp32s3-elf-ar.exe",
            "rcs",
            library,
            build / "app_main.cpp.obj",
            build / "model.o",
        ]
    )
    ninja = (base / "build.ninja").read_text()
    block = ninja[ninja.index("build edgeai_system.elf:") :].split("\n\n", 1)[0]
    values = dict(re.findall(r"^  (\w+) = (.*)$", block, re.M))
    flags = values["LINK_FLAGS"].replace(
        (base / "edgeai_system.map").as_posix(), (build / "probe.map").as_posix()
    )
    libs = values["LINK_LIBRARIES"].replace("esp-idf/main/libmain.a", library.as_posix())
    objects = block.splitlines()[0].split(" | ", 1)[0].split()[3:]
    rsp = build / "link.rsp"
    rsp.write_text(
        " ".join(
            [
                values["FLAGS"],
                flags,
                values["LINK_PATH"],
                *objects,
                libs,
                "-o",
                (build / "probe.elf").as_posix(),
            ]
        )
    )
    run([tools / "xtensa-esp32s3-elf-g++.exe", "@" + str(rsp)])
    python = root / "python/Scripts/python.exe"
    run(
        [
            python,
            "-m",
            "esptool",
            "--chip",
            "esp32s3",
            "elf2image",
            "--flash_mode",
            "dio",
            "--flash_freq",
            "80m",
            "--flash_size",
            "8MB",
            "-o",
            build / "probe.bin",
            build / "probe.elf",
        ]
    )
    csv = build / "partitions.csv"
    csv.write_text(
        "nvs,data,nvs,0x9000,0x4000\nphy_init,data,phy,0xd000,0x1000\nfactory,app,factory,0x10000,0x7f0000\n"
    )
    run(
        [
            python,
            root / "idf/components/partition_table/gen_esp32part.py",
            csv,
            build / "partition.bin",
        ]
    )
    run(
        [
            python,
            "-m",
            "esptool",
            "--chip",
            "esp32s3",
            "merge_bin",
            "--flash_mode",
            "dio",
            "--flash_freq",
            "80m",
            "--flash_size",
            "8MB",
            "-o",
            build / "merged-binary.bin",
            "0x0",
            base / "bootloader/bootloader.bin",
            "0x8000",
            build / "partition.bin",
            "0x10000",
            build / "probe.bin",
        ]
    )
    write_json(
        out / "build.json",
        {
            "commands": commands,
            "sdk_build": reference(w, BASE / "build.ninja"),
            "sdk_libraries": [reference(w, p) for p in (base / "esp-idf").rglob("*.a")],
            "firmware": reference(w, build / "merged-binary.bin"),
        },
    )
    print("BUILT", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "build", "browser"))
    parser.add_argument("--native", type=Path)
    parser.add_argument("--study", type=Path)
    a = parser.parse_args()
    w = Path.cwd().resolve()
    if a.action == "prepare":
        prepare(w, a.native)
    elif a.action == "build":
        build(w, a.study)
    else:
        from applications.camera_pv.esp32_emulator_browser import run_browser

        run_browser(w, a.study)
