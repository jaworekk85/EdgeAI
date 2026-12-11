"""One brightness-preserving contrast trial with fused input and CPU cost evidence."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.brightness_contrast import (
    BrightnessContrastSpec,
    build_tables,
    corrected_hash,
    fused_bilinear,
)
from applications.camera_pv.contrast_normalization import parking_envelope
from applications.camera_pv.esp32_bias_guard import parameters_digest
from applications.camera_pv.esp32_checkpoints import (
    pause_requested,
    request_pause,
    stamp,
    worker,
)
from applications.camera_pv.esp32_conditions import transform, usable
from applications.camera_pv.esp32_contrast import cases, nomination
from applications.camera_pv.esp32_contrast_cost import cost_and_parity
from applications.camera_pv.esp32_native_model import grid_digest
from applications.camera_pv.esp32_preprocessing import bilinear_roi
from applications.camera_pv.esp32_recovery import load_protocol as recovery_protocol
from applications.camera_pv.esp32_recovery_data import PACKAGES, RecoveryData
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import rgb565
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


class FusedFrameInputs:
    def __init__(self, data, spec):
        self.data, self.spec = data, spec
        self.envelope = parking_envelope(data.gs)
        self.last = {}

    def frame(self, row, role, condition):
        key = (role, row["camera"], row["timestamp"], condition["name"])
        if self.last.get("key") != key:
            pixels, valid = transform(self.data.pixels(row, role), condition)
            packed = rgb565(pixels)
            started = time.perf_counter()
            tables, info = build_tables(packed, valid, self.envelope, self.spec)
            info.update(
                host_filter_seconds=time.perf_counter() - started,
                acquired_sha256=hashlib.sha256(packed.tobytes()).hexdigest(),
                corrected_sha256=corrected_hash(packed, tables),
                frame_hash_encoding="little-endian RGB565; corrected stream hashed in32-row blocks",
            )
            self.last = {
                "key": key,
                "packed": packed,
                "valid": valid,
                "tables": tables,
                "info": info,
            }
        return self.last

    def sample(self, row, role, condition, corrected):
        import numpy as np
        import torch

        f = self.frame(row, role, condition)
        g = self.data.gs[str(row["slot_id"])]
        if not usable(f["valid"], g["box"], (1280, 720)):
            return None, None
        codes = (
            fused_bilinear(f["packed"], g, self.data.lut, f["tables"])
            if corrected
            else bilinear_roi(f["packed"], g, self.data.lut)
        )
        value = np.ascontiguousarray(
            codes.astype(np.float32).transpose(2, 0, 1)[None]
        ) * np.float32(2**-13)
        return torch.from_numpy(value), hashlib.sha256(value.tobytes()).hexdigest()


def freeze(w):
    plan_path = w / "applications/camera_pv/esp32_contrast_preserve_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if asdict(BrightnessContrastSpec(**plan["contrast"])) != asdict(BrightnessContrastSpec()):
        raise ValueError("outside the one brightness-preserving recipe")
    if plan["conditions"] != ["clean", "darker", "brighter", "low_contrast"]:
        raise ValueError("unreviewed condition scope")
    parent = w / plan["source_recovery"]
    p = recovery_protocol(w, parent)
    selected, _ = read_document(w, parent, "selected.json")
    report, _ = read_document(w, parent, "report.json")
    old_dir = w / plan["previous_contrast"]
    old, _ = read_document(w, old_dir, "report.json")
    old_protocol, _ = read_document(w, old_dir, "protocol.json")
    if (
        old["graph"] != selected["graph"]
        or old["threshold"] != p["threshold"]
        or old_protocol["parent"] != reference(w, parent / "protocol.json")
    ):
        raise ValueError("previous correction comparison changed model/cut/parent")
    out = reserve(w, "camera_pv_esp32_contrast_preserve", False)
    (out / "sources").mkdir()
    paths = {Path(__file__).resolve(), plan_path.resolve()}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.suffix == ".py" and any(
                path.is_relative_to(w / root) for root in ("applications/camera_pv", "src/edge_ai")
            ):
                paths.add(path)
    code = []
    for path in sorted(paths):
        live = reference(w, path)
        dest = out / "sources" / (live["sha256"][:16] + "_" + path.name)
        if not dest.exists():
            shutil.copyfile(path, dest)
        code.append({"live": live, "snapshot": reference(w, dest)})
    write_json(
        out / "protocol.json",
        {
            "plan": plan,
            "parent": reference(w, parent / "protocol.json"),
            "parent_report": reference(w, parent / "report.json"),
            "previous": reference(w, old_dir / "report.json"),
            "selected": reference(w, parent / "selected.json"),
            "graph": selected["graph"],
            "binary": selected["binary"],
            "epoch": selected["epoch"],
            "parameter_sha256": report["parameter_sha256"],
            "grid_sha256": report["grid_sha256"],
            "threshold": p["threshold"],
            "rule": p["rule"],
            "code": code,
            "packages": package_versions(PACKAGES),
            "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
        },
    )
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print("PREPARED", out.relative_to(w), flush=True)
    return out


def load(w, out):
    if out.resolve().parent != w.resolve() / "artifacts/camera_pv_esp32_contrast_preserve":
        raise ValueError("outside brightness-preserving workspace")
    marker = json.loads((out / "protocol.complete.json").read_text())
    if sha256_file(out / "protocol.json") != marker["sha256"]:
        raise ValueError("brightness protocol changed")
    return json.loads((out / "protocol.json").read_text())


def run(w, study):
    import cv2

    out = (w / study).resolve(strict=True)
    p = load(w, out)
    if (out / "complete.json").exists():
        raise FileExistsError("completed brightness comparison cannot resume")
    parent_dir = (w / p["parent"]["path"]).parent
    parent = recovery_protocol(w, parent_dir)
    with worker(out) as (session, control):
        logdir = out / "sessions" / session
        logdir.mkdir(parents=True)
        write_json(
            logdir / "start.json",
            {
                "at_utc": stamp(),
                "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
            },
        )

        def paused():
            return pause_requested(control, session)

        def end_paused(stage):
            write_json(logdir / "end.json", {"status": "paused", "stage": stage, "at_utc": stamp()})
            return False

        try:
            refs = [
                p[k] for k in ("parent", "parent_report", "previous", "selected", "graph", "binary")
            ]
            refs += [r[k] for r in p["code"] + parent["code"] for k in ("live", "snapshot")]
            for ref in refs:
                if reference(w, Path(ref["path"])) != ref:
                    raise ValueError("frozen brightness source changed")
            read_document(w, parent_dir, "report.json")
            if package_versions(PACKAGES) != p["packages"]:
                raise ValueError("brightness runtime versions changed")
            resources = configure_cpu(p["plan"])
            cv2.setNumThreads(1)
            write_json(
                logdir / "resources.json",
                {
                    "resources": resources,
                    "device": to_dict(capture_device_profile()),
                    "opencv_threads": cv2.getNumThreads(),
                },
            )
            sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
            with contextlib.redirect_stdout(io.StringIO()):
                from esp_ppq.api import load_native_graph
            graph = load_native_graph(str(w / p["graph"]["path"]))

            def guard():
                if (
                    parameters_digest(graph) != p["parameter_sha256"]
                    or grid_digest(graph) != p["grid_sha256"]
                ):
                    raise ValueError("brightness inference changed model/grids")

            guard()
            data = RecoveryData(w, parent, parent_dir)
            frames = FusedFrameInputs(data, BrightnessContrastSpec(**p["plan"]["contrast"]))
            cost_dir = out / "cost"
            if not (cost_dir / "complete.json").exists():
                cost = cost_and_parity(w, out, p, parent, frames, paused, guard)
                if cost is None:
                    return end_paused("cost_and_parity")
                cost_dir.mkdir(exist_ok=True)
                write_json(cost_dir / "report.json", cost)
                close(cost_dir)
            read_document(w, cost_dir, "report.json")
            executor = native_executor(graph)
            val_dir = out / "validation"
            if not (val_dir / "complete.json").exists():
                val = cases(
                    w,
                    out,
                    p,
                    parent,
                    frames,
                    executor,
                    "validation",
                    data.validation.rows,
                    paused,
                    guard,
                )
                if val is None:
                    return end_paused("validation")
                verdict = nomination(val)
                val_dir.mkdir(exist_ok=True)
                write_json(
                    val_dir / "report.json",
                    {
                        "metrics": val,
                        "verdict": verdict,
                        "threshold": p["threshold"],
                        "contrast": p["plan"]["contrast"],
                    },
                )
                close(val_dir)
                print("VAL_COMPLETE", verdict, flush=True)
            validation, _ = read_document(w, val_dir, "report.json")
            decision_dir = out / "decision"
            if not (decision_dir / "complete.json").exists():
                decision_dir.mkdir(exist_ok=True)
                write_json(
                    decision_dir / "decision.json",
                    {
                        **validation["verdict"],
                        "validation": reference(w, val_dir / "report.json"),
                        "graph": p["graph"],
                        "threshold": p["threshold"],
                        "contrast": p["plan"]["contrast"],
                    },
                )
                close(decision_dir)
            decision, _ = read_document(w, decision_dir, "decision.json")
            if (
                decision["validation"] != reference(w, val_dir / "report.json")
                or decision["contrast"] != p["plan"]["contrast"]
                or decision["test_pixels_decoded"]
            ):
                raise ValueError("brightness TEST gate changed")
            if paused():
                return end_paused("before_test")
            data.enable_test()
            tested = cases(
                w, out, p, parent, frames, executor, "test", parent["targets"], paused, guard
            )
            if tested is None:
                return end_paused("test")
            guard()
            previous, _ = read_document(w, Path(p["previous"]["path"]).parent, "report.json")
            report = {
                "metrics": tested,
                "previous_fixed_pivot_metrics": previous["metrics"],
                "previous": p["previous"],
                "cost": reference(w, cost_dir / "report.json"),
                "validation": reference(w, val_dir / "report.json"),
                "decision": reference(w, decision_dir / "decision.json"),
                "nominated_on_val": decision["nominated_on_val"],
                "graph": p["graph"],
                "binary": p["binary"],
                "threshold": p["threshold"],
                "parameter_sha256": parameters_digest(graph),
                "grid_sha256": grid_digest(graph),
                "new_training": False,
                "retrospective_test_reuse": True,
                "hardware_fit_verified": False,
                "energy_j": None,
                "energy_estimate_j": None,
                "limits": "Sample-mean preservation is not a per-ROI/whole-frame guarantee. "
                "Host timing/traced allocations are not MCU energy, RAM or latency. "
                "Same known TEST, one frozen candidate; no automatic adoption.",
            }
            write_json(out / "report.json", report)
            write_json(logdir / "end.json", {"status": "complete", "at_utc": stamp()})
            close(out)
            print("PRESERVE_COMPLETE", out.relative_to(w), flush=True)
            return True
        except Exception as exc:
            write_json(
                logdir / ("failure_" + uuid4().hex + ".json"),
                {"error": repr(exc), "at_utc": stamp()},
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "resume", "pause"))
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    w = Path.cwd()
    if args.command == "prepare":
        freeze(w)
    elif args.command == "pause":
        load(w, (w / args.study).resolve())
        print(request_pause((w / args.study).resolve()))
    else:
        run(w, args.study)
