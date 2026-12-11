"""Prepare immutable native flash-queue/repeated-scene studies using isolated SDK tools."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def prepare(workspace: Path, cycles: int) -> Path:
    if cycles not in (6, 200):
        raise ValueError("only the reviewed6/200-cycle scopes are supported")
    w = workspace.resolve()
    source = Path("artifacts/camera_pv_esp32_system/20261209T210227011099Z_3c0ebcae4c")
    p, _ = read_document(w, source, "protocol.json")
    out = reserve(w, "camera_pv_esp32_delivery" if cycles == 6 else "camera_pv_esp32_soak", False)
    project = out / "project"
    project.mkdir()
    (project / "main").mkdir()
    (out / "fixtures").mkdir()
    (out / "sources").mkdir()
    for ref in p["project_files"]:
        path = w / ref["path"]
        relative = path.relative_to(w / source / "project")
        dest = project / relative
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)
    for path in (w / source / "fixtures").iterdir():
        shutil.copyfile(path, out / "fixtures" / path.name)
    template = w / "applications/camera_pv/esp32_delivery_firmware"
    for path in template.iterdir():
        if path.suffix == ".in":
            continue
        shutil.copyfile(path, project / "main" / path.name)
    body = (template / "app_main.cpp.in").read_text(encoding="utf-8")
    body = body.replace("@CYCLES@", str(cycles)).replace("@LAST_ID@", str(cycles - 1))
    (project / "main/app_main.cpp").write_text(body, encoding="utf-8")
    cmake = (
        (project / "main/CMakeLists.txt")
        .read_text()
        .replace("SRCS app_main.cpp", "SRCS app_main.cpp delivery.cpp")
        .replace("esp_new_jpeg)", "esp_new_jpeg spiffs)")
    )
    (project / "main/CMakeLists.txt").write_text(cmake)
    (project / "partitions.csv").write_text(
        "# Name, Type, SubType, Offset, Size, Flags\nnvs,data,nvs,0x9000,0x6000,\n"
        "phy_init,data,phy,0xf000,0x1000,\nfactory,app,factory,0x10000,0x4f0000,\n"
        "queue,data,spiffs,0x500000,0x300000,\n"
    )
    sources = []
    for path in [
        Path(__file__),
        w / "applications/camera_pv/esp32_followup_plan.json",
        w / "applications/camera_pv/esp32_delivery.py",
        *template.iterdir(),
    ]:
        dest = out / "sources" / path.name
        shutil.copyfile(path, dest)
        sources.append(reference(w, dest))
    protocol = {
        **p,
        "source_system": reference(w, source / "report.json"),
        "cycles": cycles,
        "heap_gate": {
            "warmup_cycles": 20,
            "maximum_free_range_bytes": 4096,
            "maximum_end_mean_drop_bytes": 1024,
            "mean_window": 20,
        },
        "plan": {
            **p["plan"],
            "scope": "Native durable queue and repeated-scene soak, see followup plan",
        },
        "followup": json.loads((w / "applications/camera_pv/esp32_followup_plan.json").read_text()),
        "code": sources,
        "project_files": [reference(w, f) for f in project.rglob("*") if f.is_file()],
        "provenance": to_dict(capture_provenance(w)),
    }
    write_json(out / "protocol.json", protocol)
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print(out.relative_to(w), flush=True)

    return out


def build(workspace: Path, study: Path) -> None:
    target = (workspace / study).resolve()
    if not target.is_relative_to(workspace.resolve()) or (target / "complete.json").exists():
        raise ValueError("completed or outside-workspace studies cannot be built")
    from applications.camera_pv.esp32_emulator import build as native_build

    native_build(workspace, study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cycles", type=int, choices=(6, 200))
    mode.add_argument("--build", type=Path)
    args = parser.parse_args()
    if args.build:
        build(Path.cwd(), args.build)
    else:
        prepare(Path.cwd(), args.cycles)
