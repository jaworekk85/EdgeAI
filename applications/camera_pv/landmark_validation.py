"""Immutable VAL-only calibration controls for the static-landmark position corrector."""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from applications.camera_pv.alignment import transform_points
from applications.camera_pv.esp32_conditions import transform
from applications.camera_pv.esp32_recovery import load_protocol
from applications.camera_pv.esp32_recovery_data import PACKAGES, RecoveryData
from applications.camera_pv.esp32_recovery_followup import consistency, motion_matrix
from applications.camera_pv.esp32_system import expand565, rgb565
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.landmark_alignment import LandmarkAligner, LandmarkSpec
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict

MOTION_NAMES = ("clean", "shift_left", "shift_right", "rotate_left", "rotate_right")


def load_inputs(w, plan):
    parent_dir = w / plan["source_recovery"]
    p = load_protocol(w, parent_dir)
    read_document(w, parent_dir, "report.json")
    data = RecoveryData(w, p, parent_dir)
    frames = list({r["timestamp"]: r for r in data.validation.rows}.values())
    frames.sort(key=lambda r: r["timestamp"])
    ref = next(r for r in frames if r["timestamp"] == plan["reference_timestamp"])
    points = [xy for g in data.gs.values() for xy in g["polygon"]]
    return p, data, frames, ref, points


def run(w):
    import cv2
    import numpy as np

    plan_path = w / "applications/camera_pv/landmark_alignment_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    resources = configure_cpu(plan)
    cv2.setNumThreads(1)
    p, data, frames, ref, points = load_inputs(w, plan)
    out = reserve(w, "camera_pv_landmark_calibration", False)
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
            "source_parent": reference(w, w / plan["source_recovery"] / "protocol.json"),
            "validation": p["validation"],
            "raw_train_val": p["raw_train_val"],
            "reference": ref,
            "code": code,
            "resources": resources,
            "device": to_dict(capture_device_profile()),
            "packages": package_versions(PACKAGES),
            "test_pixels_decoded": False,
            "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
        },
    )
    original = data.pixels(ref, "validation")
    acquired = expand565(rgb565(original))
    aligner = LandmarkAligner(
        acquired,
        plan["static_polygons"],
        [g["polygon"] for g in data.gs.values()],
        LandmarkSpec(**plan["alignment"]),
    )
    reference_controls = []

    def estimate(image):
        started = time.perf_counter()
        result = asdict(aligner.estimate(image))
        return {
            "result": result,
            "diagnostics": aligner.last,
            "host_alignment_seconds": time.perf_counter() - started,
        }

    for c in p["conditions"]:
        pixels, _ = transform(original, c)
        row = {"condition": c["name"], **estimate(expand565(rgb565(pixels)))}
        r = row["result"]
        row["max_vertex_error_pixels"] = (
            float(
                np.linalg.norm(
                    transform_points(points, motion_matrix(c))
                    - transform_points(points, r["reference_to_current"]),
                    axis=1,
                ).max()
            )
            if r["accepted"]
            else None
        )
        reference_controls.append(row)
    changed = acquired.copy()
    for g in data.gs.values():
        cv2.fillPoly(changed, [np.asarray(g["polygon"], np.int32)], (160, 30, 200))
    parking = estimate(changed)
    parking["max_vertex_error_pixels"] = (
        float(
            np.linalg.norm(
                transform_points(points, parking["result"]["reference_to_current"])
                - np.asarray(points),
                axis=1,
            ).max()
        )
        if parking["result"]["accepted"]
        else None
    )
    negative = {
        "blank": np.full_like(acquired, 127),
        "unrelated": np.random.default_rng(99).integers(0, 256, acquired.shape, dtype=np.uint8),
    }
    occluded = acquired.copy()
    occluded[cv2.dilate(aligner.mask, np.ones((61, 61), np.uint8)) > 0] = 127
    negative["occluded"] = occluded
    large, _ = transform(original, {**p["conditions"][0], "degrees": 6, "dx": 70})
    negative["large_motion"] = expand565(rgb565(large))
    negative_results = {name: estimate(pixels) for name, pixels in negative.items()}
    cross = []
    for frame in frames:
        by_condition = {}
        for c in [c for c in p["conditions"] if c["name"] in MOTION_NAMES]:
            pixels, _ = transform(data.pixels(frame, "validation"), c)
            row = {
                "timestamp": frame["timestamp"],
                "condition": c["name"],
                **estimate(expand565(rgb565(pixels))),
            }
            by_condition[c["name"]] = row
        for c in [c for c in p["conditions"] if c["name"] in MOTION_NAMES]:
            row = by_condition[c["name"]]
            row["relative_consistency"] = consistency(
                by_condition["clean"]["result"], row["result"], c, points
            )
            cross.append(row)
    errors = [
        r["relative_consistency"]["max_pixels"]
        for r in cross
        if r["relative_consistency"] is not None
    ]
    checks = {
        "reference_motion_acceptance_geometry": all(
            r["result"]["accepted"] and r["max_vertex_error_pixels"] <= 2
            for r in reference_controls
            if r["condition"] in MOTION_NAMES
        ),
        "parking_changes_ignored": parking["result"]["accepted"]
        and parking["max_vertex_error_pixels"] <= 2,
        "cross_val_coverage": sum(r["result"]["accepted"] for r in cross) / len(cross) >= 0.8,
        "cross_val_relative_geometry": bool(errors) and float(np.percentile(errors, 95)) <= 2,
        "negative_controls_reject": all(
            not r["result"]["accepted"] for r in negative_results.values()
        ),
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "reference_feature_regions": {
            str(k): v for k, v in Counter(aligner.regions.tolist()).items()
        },
        "mask_pixels": int(np.count_nonzero(aligner.mask)),
        "reference_controls": reference_controls,
        "parking_changes": parking,
        "negative_controls": negative_results,
        "cross_validation": cross,
        "cross_val_accepted": sum(r["result"]["accepted"] for r in cross),
        "cross_val_total": len(cross),
        "relative_error_p95": float(np.percentile(errors, 95)) if errors else None,
        "energy_j": None,
        "energy_estimate_j": None,
        "limits": "VAL-only development/calibration. Relative consistency is not absolute "
        "field pose truth. No TEST/model inference.",
    }
    write_json(out / "report.json", report)
    close(out)
    print("VAL_CALIBRATION", out.relative_to(w), "PASS", report["passed"], checks, flush=True)
    for r in reference_controls:
        print(
            "REF", r["condition"], r["result"]["reason"], r["max_vertex_error_pixels"], flush=True
        )
    for r in cross:
        print("VAL", r["timestamp"], r["condition"], r["result"]["reason"], flush=True)
    return out


if __name__ == "__main__":
    run(Path.cwd())
