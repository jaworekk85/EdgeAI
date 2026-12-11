"""Sequential continuation: wait for training, then holdout and camera correction."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.esp32_checkpoints import (
    controls,
    pause_requested,
    request_pause,
    stamp,
    worker,
)
from applications.camera_pv.esp32_recovery import load_protocol
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file

MODULE = "applications.camera_pv.esp32_recovery_followup"
START = "<!-- esp32-recovery-progress -->"
END = "<!-- /esp32-recovery-progress -->"


def note(w: Path, text: str):
    path = w / "STATUS.md"
    value = path.read_text(encoding="utf-8")
    block = f"{START}\n{text}\n{END}"
    if START in value and END in value:
        value = value[: value.index(START)] + block + value[value.index(END) + len(END) :]
    else:
        value = value.replace(
            "## Limits and next work\n", "## Limits and next work\n\n" + block + "\n", 1
        )
    path.write_text(value, encoding="utf-8")


def checked(w: Path, out: Path) -> dict:
    if out.resolve().parent != w.resolve() / "artifacts/camera_pv_esp32_recovery_queue":
        raise ValueError("outside continuation queue workspace")
    p = json.loads((out / "protocol.json").read_text())
    marker = json.loads((out / "protocol.complete.json").read_text())
    if sha256_file(out / "protocol.json") != marker["sha256"]:
        raise ValueError("queue protocol changed")
    for ref in [p["parent"], *p["code"]]:
        if reference(w, Path(ref["path"])) != ref:
            raise ValueError("queue source changed")
    return p


def prepare(w: Path, parent: Path) -> Path:
    parent = (w / parent).resolve(strict=True)
    load_protocol(w, parent)
    out = reserve(w, "camera_pv_esp32_recovery_queue", False)
    code = [
        reference(w, w / "applications/camera_pv" / name)
        for name in ("esp32_recovery_queue.py", "esp32_recovery_followup.py", "alignment.py")
    ]
    write_json(
        out / "protocol.json",
        {
            "parent": reference(w, parent / "protocol.json"),
            "code": code,
            "scope": "Only the user-authorized three steps in order; "
            "manual pause only; never start followup before sealed training selection/evaluation.",
            "at_utc": stamp(),
        },
    )
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print("QUEUE", out.relative_to(w), flush=True)
    return out


def request_all(w: Path, out: Path) -> dict:
    p = checked(w, out)
    result = {
        "queue": request_pause(out),
        "training": request_pause((w / p["parent"]["path"]).parent),
    }
    if (out / "followup.json").exists():
        child = json.loads((out / "followup.json").read_text())
        result["followup"] = request_pause((w / child["path"]).parent)
    return result


def launch(w: Path, module: str, study: Path, logdir: Path, label: str):
    stream = (logdir / (label + ".stdout.log")).open("xb")
    try:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", module, "resume", "--study", str(study.relative_to(w))],
            cwd=w,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    finally:
        stream.close()
    return process


def active(study: Path) -> bool:
    import psutil

    lock = controls(study) / "worker.lock"
    if not lock.exists():
        return False
    owner = json.loads(lock.read_text())
    try:
        return abs(psutil.Process(owner["pid"]).create_time() - owner["created"]) < 0.001
    except psutil.NoSuchProcess:
        return False


def wait_stage(study: Path, stopped, process=None) -> str:
    while True:
        if stopped():
            request_pause(study)
            # A just-launched worker may not have acquired its lease yet: keep requesting.
            if process is not None and process.poll() is None:
                time.sleep(1)
                continue
            if active(study):
                time.sleep(1)
                continue
            return "paused"
        if (study / "complete.json").exists():
            if process is not None:
                process.wait()
            return "complete"
        if process is not None:
            if process.poll() is not None:
                return "incomplete"
        elif not active(study):
            return "incomplete"
        time.sleep(5)


def run(w: Path, study: Path, resume: bool = False):
    out = (w / study).resolve(strict=True)
    p = checked(w, out)
    parent = (w / p["parent"]["path"]).parent
    with worker(out) as (session, control):
        logdir = out / "sessions" / session
        logdir.mkdir(parents=True)
        write_json(logdir / "start.json", {"at_utc": stamp(), "resume": resume})

        def stopped():
            return pause_requested(control, session)

        def end(status, stage):
            write_json(logdir / "end.json", {"status": status, "stage": stage, "at_utc": stamp()})
            print("QUEUE", status, stage, flush=True)
            note(
                w,
                f"INT16 robustness continuation: {status} at {stage}. "
                f"Queue `{out.relative_to(w).as_posix()}`.",
            )
            return False

        try:
            child_process = None
            if resume and not (parent / "complete.json").exists() and not active(parent):
                child_process = launch(
                    w, "applications.camera_pv.esp32_recovery", parent, logdir, "training"
                )
            state = wait_stage(parent, stopped, child_process)
            if state != "complete":
                return end(state, "training")
            read_document(w, parent, "report.json")
            if stopped():
                return end("paused", "after_training")
            note(
                w,
                "INT16 robustness: training/selection and retrospective comparison sealed at "
                f"`{parent.relative_to(w).as_posix()}`. Reserved-day confirmation and camera "
                "correction follow; no automatic deployment.",
            )
            if not (out / "followup.json").exists():
                from applications.camera_pv.esp32_recovery_followup import freeze

                child = freeze(w, parent)
                write_json(out / "followup.json", reference(w, child / "protocol.json"))
            child_ref = json.loads((out / "followup.json").read_text())
            if reference(w, Path(child_ref["path"])) != child_ref:
                raise ValueError("queued followup identity changed")
            child = (w / child_ref["path"]).parent
            if stopped():
                return end("paused", "before_followup")
            if (child / "complete.json").exists():
                state = "complete"
            else:
                child_process = launch(w, MODULE, child, logdir, "followup")
                state = wait_stage(child, stopped, child_process)
            if state != "complete":
                return end(state, "followup")
            read_document(w, child, "report.json")
            write_json(
                out / "report.json",
                {
                    "training": reference(w, parent / "report.json"),
                    "followup": reference(w, child / "report.json"),
                    "status": "complete",
                    "energy_j": None,
                    "energy_estimate_j": None,
                },
            )
            write_json(logdir / "end.json", {"status": "complete", "at_utc": stamp()})
            close(out)
            note(
                w,
                "All three authorized robustness steps complete. Training: "
                f"`{parent.relative_to(w).as_posix()}`; reserved-day confirmation and "
                f"fixed-reference camera correction: `{child.relative_to(w).as_posix()}`. "
                "Results require review; no automatic promotion. Stop here.",
            )
            print("QUEUE_COMPLETE", out.relative_to(w), flush=True)
            return True
        except Exception as exc:
            write_json(
                logdir / ("failure_" + uuid4().hex + ".json"),
                {"error": repr(exc), "at_utc": stamp()},
            )
            note(
                w,
                f"Robustness queue stopped on an error: {exc!r}. Preserve all runs; "
                f"inspect `{logdir.relative_to(w).as_posix()}` before resuming.",
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "resume", "pause"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    w = Path.cwd()
    if args.command == "prepare":
        prepare(w, args.parent)
    elif args.command == "pause":
        print(request_all(w, (w / args.study).resolve()))
    else:
        run(w, args.study, resume=args.command == "resume")
