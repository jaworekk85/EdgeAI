"""Prepare immutable native ESP32-S3 probes; compile/run with isolated tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mobilenet_int8 import load
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance


def input_codes(value, exponent: int):
    import numpy as np

    value = np.asarray(value, dtype=np.float32)
    if value.shape != (1, 3, 96, 96) or not np.isfinite(value).all():
        raise ValueError("native probe requires finite normalized NCHW RGB96")
    rounded = np.floor(value / np.float32(2.0**exponent) + np.float32(0.5))
    if (rounded < -32768).any() or (rounded > 32767).any():
        raise ValueError("native probe input exceeds INT16 range")
    return rounded.astype("<i2").transpose(0, 2, 3, 1).copy()


def prepare(workspace: Path, plan_path: Path):
    import numpy as np

    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    if (
        plan["probe_count"],
        plan["maximum_output_code_difference"],
        plan["psram_bytes"],
        plan["flash_bytes"],
    ) != (32, 1, 8388608, 8388608):
        raise ValueError("emulator probe differs from its fixed scope")
    parent = load(workspace, Path(plan["source_protocol"]))
    source_path = Path(plan["source_study"])
    selected, _ = read_document(workspace, source_path, "selected.json")
    decision, _ = read_document(workspace, source_path / "decision", "decision.json")
    predictions, _ = read_document(workspace, source_path, "predictions.json")
    if selected["protocol"] != reference(
        workspace, Path(plan["source_protocol"]) / "protocol.json"
    ) or decision["selected"] != reference(workspace, source_path / "selected.json"):
        raise ValueError("native emulator model/decision lineage mismatch")
    sys.path.insert(0, str(workspace / "artifacts/esp32_tool_downloads/env"))
    from esp_ppq.parser.espdl import helper

    model_path = workspace / selected["espdl"]["path"]
    graph = helper.Model.Model.GetRootAs(model_path.read_bytes()[16:], 0).Graph()
    input_exponent, output_exponent = (
        int(graph.Input(0).Exponents(0)),
        int(graph.Output(0).Exponents(0)),
    )
    bank = load_bank(workspace, Path(parent["inputs"]["validation"]["path"]).parent)
    if len(bank.rows) != 399 or any(r["role"] != "validation" for r in bank.rows):
        raise ValueError("native probes require399 source VAL rows")
    indices = uniform(list(range(399)), 32)
    output = reserve(workspace, "camera_pv_esp32_emulator", False)
    project = output / "project"
    shutil.copytree(workspace / "applications/camera_pv/esp32_firmware", project)
    shutil.copyfile(model_path, project / "main/model.espdl")
    cases, arrays = [], []
    for i in indices:
        value = bank.gather([i]).numpy()
        row = bank.rows[i]
        if hashlib.sha256(value.tobytes()).hexdigest() != row["input_sha256"]:
            raise ValueError("native probe normalized input identity mismatch")
        predicted = predictions["validation"][i]
        if any(
            predicted[k] != row[k]
            for k in ("camera", "timestamp", "slot_id", "label", "input_sha256")
        ):
            raise ValueError("native probe source output pairing mismatch")
        codes = input_codes(value, input_exponent)
        arrays.append(codes)
        logits = np.asarray(predicted["logits"], dtype=np.float64)
        expected = np.rint(logits / 2.0**output_exponent).astype(np.int64)
        if (
            not np.array_equal(expected * 2.0**output_exponent, logits)
            or abs(expected).max() > 32767
        ):
            raise ValueError("source logits do not lie on the native INT16 output grid")
        cases.append(
            {
                "bank_index": i,
                "source": row,
                "input_codes_sha256": hashlib.sha256(codes.tobytes()).hexdigest(),
                "expected_codes": expected.tolist(),
                "argmax": predicted["argmax"],
                "free_decision": int(predicted["free_score"] >= decision["threshold"]),
            }
        )
    with (project / "main/inputs.bin").open("xb") as stream:
        for array in arrays:
            stream.write(array.tobytes())
    threshold_margin = math.log(decision["threshold"] / (1 - decision["threshold"]))
    lines = [
        "#pragma once",
        "#include <cstdint>",
        "constexpr int PROBE_COUNT = 32;",
        "constexpr int PROBE_ELEMENTS = 27648;",
        f"constexpr int PROBE_INPUT_EXPONENT = {input_exponent};",
        f"constexpr int PROBE_OUTPUT_EXPONENT = {output_exponent};",
        f"constexpr double PROBE_THRESHOLD_MARGIN = {threshold_margin:.17g};",
        "constexpr int16_t PROBE_EXPECTED[32][2] = {"
        + ",".join("{" + ",".join(map(str, c["expected_codes"])) + "}" for c in cases)
        + "};",
        "constexpr int PROBE_ARGMAX[32] = {" + ",".join(str(c["argmax"]) for c in cases) + "};",
        "constexpr int PROBE_FREE_DECISION[32] = {"
        + ",".join(str(c["free_decision"]) for c in cases)
        + "};",
    ]
    (project / "main/probe_cases.h").write_text("\n".join(lines) + "\n", encoding="utf-8")
    root = workspace / plan["tool_root"]
    commits = {}
    for name, key in (("idf", "esp_idf_commit"), ("esp-dl", "esp_dl_commit")):
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root / name, text=True
        ).strip()
        if commit != plan[key]:
            raise ValueError("native tool source commit changed")
        commits[name] = commit
    code = [
        reference(workspace, Path(__file__)),
        *[
            reference(workspace, p)
            for p in (workspace / "applications/camera_pv/esp32_firmware").rglob("*")
            if p.is_file()
        ],
    ]
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "plan_file": plan_ref,
            "model": selected["espdl"],
            "source_selected": reference(workspace, source_path / "selected.json"),
            "source_decision": reference(workspace, source_path / "decision/decision.json"),
            "validation_bank": parent["inputs"]["validation"],
            "code": code,
            "commits": commits,
            "input_exponent": input_exponent,
            "output_exponent": output_exponent,
            "threshold": decision["threshold"],
            "inputs": reference(workspace, project / "main/inputs.bin"),
            "cases": cases,
            "emulator_wasm": reference(
                workspace, root / "emulator/esp-emu-1.4.0-wasm/www/pkg/esp_emu_bg.wasm"
            ),
            "emulator_js": reference(
                workspace, root / "emulator/esp-emu-1.4.0-wasm/www/pkg/esp_emu.js"
            ),
            "provenance": capture_provenance(workspace),
        },
    )
    (output / "protocol.complete.json").write_text(
        json.dumps({"sha256": sha256_file(output / "protocol.json")}), encoding="utf-8"
    )
    print(output.relative_to(workspace).as_posix(), flush=True)
    return output


def build_environment(workspace: Path, plan: dict) -> dict:
    root = (workspace / plan["tool_root"]).resolve()
    env = os.environ.copy()
    bins = [
        root / "python/Scripts",
        root / "tools/xtensa-esp-elf/xtensa-esp-elf/bin",
        root / "tools/cmake/cmake-3.30.2-windows-x86_64/bin",
        root / "tools/ninja",
        root / "tools/esp32ulp-elf/esp32ulp-elf/bin",
    ]
    env["PATH"] = os.pathsep.join(map(str, bins)) + os.pathsep + env["PATH"]
    env.update(
        IDF_PATH=str(root / "idf"),
        IDF_PYTHON_ENV_PATH=str(root / "python"),
        IDF_TOOLS_PATH=str(root / "idf-tools"),
        IDF_PYTHON_CHECK_CONSTRAINTS="no",
        IDF_SKIP_CHECK_SUBMODULES="1",
        IDF_TARGET="esp32s3",
        IDF_COMPONENT_CACHE_PATH=str(root / "component-cache"),
        IDF_ROM_ELF_DIR=str(root / "tools/esp-rom-elfs/esp-rom-elfs"),
        PYTHONUTF8="1",
    )
    return env


def build(workspace: Path, study: Path):
    output = workspace / study
    protocol = json.loads((output / "protocol.json").read_text())
    for ref in protocol["code"]:
        if sha256_file(workspace / ref["path"]) != ref["sha256"]:
            raise ValueError("frozen emulator code changed")
    env = build_environment(workspace, protocol["plan"])
    root = workspace / protocol["plan"]["tool_root"]
    command = [
        str(root / "python/Scripts/python.exe"),
        str(root / "idf/tools/idf.py"),
        "-D",
        "EDGEAI_ESP_DL_DIR=" + (root / "esp-dl/esp-dl").as_posix(),
        "reconfigure",
    ]
    with (output / "build.log").open("x", encoding="utf-8") as log:
        result = subprocess.run(
            command, cwd=output / "project", env=env, stdout=log, stderr=subprocess.STDOUT
        )
    print("native configure exit", result.returncode, flush=True)
    if result.returncode:
        print((output / "build.log").read_text(encoding="utf-8")[-6500:], flush=True)
        raise RuntimeError("native firmware build failed; see immutable attempt log")
    cmake = root / "tools/cmake/cmake-3.30.2-windows-x86_64/bin/cmake.exe"
    commands = [
        [str(cmake), "--build", "build", "--parallel", "2"],
        [str(root / "python/Scripts/python.exe"), str(root / "idf/tools/idf.py"), "merge-bin"],
    ]
    for i, command in enumerate(commands):
        with (output / f"build_stage_{i}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run(
                command, cwd=output / "project", env=env, stdout=log, stderr=subprocess.STDOUT
            )
        print("native build stage", i, "exit", result.returncode, flush=True)
        if result.returncode:
            print((output / f"build_stage_{i}.log").read_text(encoding="utf-8")[-6500:], flush=True)
            raise RuntimeError("native firmware compilation failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "build"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/esp32_emulator_plan.json")
    )
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(Path.cwd(), args.plan)
    else:
        build(Path.cwd(), args.study)
