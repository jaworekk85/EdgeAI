"""Repeat allocation with the vendor default PSRAM arena; preserve prior attempts."""

import shutil
from pathlib import Path

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.train import write_json
from applications.camera_pv.yolo_precision_memory import BODY, build


def repeat(workspace: Path, parent: Path) -> Path:
    protocol, _ = read_document(workspace, parent, "protocol.json")
    out = reserve(workspace, "camera_pv_yolo_psram_allocation", False)
    main = out / "project/main"
    main.mkdir(parents=True)
    for name in ("binary.json",):
        shutil.copyfile(workspace / parent / name, out / name)
    shutil.copyfile(workspace / parent / "project/main/model.espdl", main / "model.espdl")
    source = BODY.replace("64*1024", "0").replace(
        "function);fflush(stdout);", 'function);memory("failed");fflush(stdout);'
    )
    (main / "app_main.cpp").write_text(source)
    protocol.update(
        parent=reference(workspace, parent / "protocol.json"),
        internal_pool_bytes=0,
        production_binary=reference(workspace, main / "model.espdl"),
        firmware_source=reference(workspace, main / "app_main.cpp"),
        code=reference(workspace, Path(__file__).relative_to(workspace)),
    )
    write_json(out / "protocol.json", protocol)
    build(workspace, out.relative_to(workspace))
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    args = parser.parse_args()
    print("PROJECT", repeat(Path.cwd().resolve(), args.parent), flush=True)
