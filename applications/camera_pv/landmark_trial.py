"""Frozen landmark alignment followed by paired current-INT16 occupancy replay."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.alignment import AlignmentResult
from applications.camera_pv.brightness_contrast import (
    BrightnessContrastSpec,
    build_tables,
    fused_bilinear,
)
from applications.camera_pv.contrast_normalization import parking_envelope
from applications.camera_pv.esp32_bias_guard import parameters_digest
from applications.camera_pv.esp32_checkpoints import (
    Journal,
    pause_requested,
    process_case,
    request_pause,
    stamp,
    worker,
)
from applications.camera_pv.esp32_conditions import transform, usable
from applications.camera_pv.esp32_contrast import baseline, identity, quality
from applications.camera_pv.esp32_native_model import grid_digest
from applications.camera_pv.esp32_preprocessing import bilinear_roi
from applications.camera_pv.esp32_recovery import prediction
from applications.camera_pv.esp32_recovery_followup import consistency, rectify_supported
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import expand565, rgb565
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.landmark_alignment import LandmarkAligner, LandmarkSpec
from applications.camera_pv.landmark_validation import MOTION_NAMES, load_inputs
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def map_transform(reference_to_current, reference_to_map):
    import numpy as np

    current = np.vstack([np.asarray(reference_to_current, np.float64), [0, 0, 1]])
    calibration = np.vstack([np.asarray(reference_to_map, np.float64), [0, 0, 1]])
    return (current @ np.linalg.inv(calibration))[:2]


def freeze(w, calibration):
    import cv2

    cal_dir = (w / calibration).resolve(strict=True)
    cal, _ = read_document(w, cal_dir, "report.json")
    cp, _ = read_document(w, cal_dir, "protocol.json")
    if not cal["passed"]:
        raise ValueError("VAL geometry controls must pass before TEST")
    for r in cp["code"]:
        if reference(w, Path(r["live"]["path"])) != r["live"]:
            raise ValueError("calibrated algorithm changed before freeze")
    plan = cp["plan"]
    p, data, frames, ref, _ = load_inputs(w, plan)
    cv2.setNumThreads(1)
    aligner = LandmarkAligner(
        expand565(rgb565(data.pixels(ref, "validation"))),
        plan["static_polygons"],
        [g["polygon"] for g in data.gs.values()],
        LandmarkSpec(**plan["alignment"]),
    )
    first = frames[0]
    bridge = aligner.estimate(expand565(rgb565(data.pixels(first, "validation"))))
    if not bridge.accepted:
        raise ValueError("VAL map/reference coordinate bridge unavailable")
    parent_dir = w / plan["source_recovery"]
    selected, _ = read_document(w, parent_dir, "selected.json")
    parent_report, _ = read_document(w, parent_dir, "report.json")
    contrast_dir = w / plan["source_contrast"]
    contrast, _ = read_document(w, contrast_dir, "report.json")
    if contrast["graph"] != selected["graph"] or contrast["threshold"] != p["threshold"]:
        raise ValueError("contrast and occupancy model/cut differ")
    out = reserve(w, "camera_pv_landmark_trial", False)
    (out / "sources").mkdir()
    paths = {Path(__file__).resolve()}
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
            "calibration": reference(w, cal_dir / "report.json"),
            "calibration_protocol": reference(w, cal_dir / "protocol.json"),
            "parent": reference(w, parent_dir / "protocol.json"),
            "parent_report": reference(w, parent_dir / "report.json"),
            "contrast": reference(w, contrast_dir / "report.json"),
            "contrast_protocol": reference(w, contrast_dir / "protocol.json"),
            "epoch": selected["epoch"],
            "graph": selected["graph"],
            "binary": selected["binary"],
            "parameter_sha256": parent_report["parameter_sha256"],
            "grid_sha256": parent_report["grid_sha256"],
            "threshold": p["threshold"],
            "rule": p["rule"],
            "reference_to_map": asdict(bridge),
            "map_frame": first,
            "reference": ref,
            "map_geometry_timestamps": sorted({g["source_timestamp"] for g in data.gs.values()}),
            "bridge_scope": "Use accepted VAL reference->first-VAL map-frame estimate; "
            "map->current = reference->current * inverse(reference->map). "
            "No TEST geometry used to construct the map.",
            "code": code,
            "packages": package_versions(PACKAGES),
            "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
            "test_pixels_decoded": False,
        },
    )
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print("PREPARED", out.relative_to(w), flush=True)
    return out


PACKAGES = ("torch", "numpy", "Pillow", "opencv-python-headless")


def load(w, out):
    if out.resolve().parent != w.resolve() / "artifacts/camera_pv_landmark_trial":
        raise ValueError("outside landmark workspace")
    if (
        sha256_file(out / "protocol.json")
        != json.loads((out / "protocol.complete.json").read_text())["sha256"]
    ):
        raise ValueError("landmark protocol changed")
    return json.loads((out / "protocol.json").read_text())


def work(w, out, key, total, compute, paused, guard=lambda: None):
    journal = Journal(w, out / "cases" / key, sha256_file(out / "protocol.json"), key)
    if not process_case(
        journal,
        total,
        compute,
        paused,
        guard,
        50,
        lambda n: print("LANDMARK", key, n, "/", total, flush=True),
    ):
        return None
    return journal.read()


class Inputs:
    def __init__(self, data, aligner, p, registrations):
        self.data, self.aligner, self.p, self.registrations = data, aligner, p, registrations
        self.envelope = parking_envelope(data.gs)
        self.last = {}

    def sample(self, row, condition, variant):
        import numpy as np
        import torch

        key = (condition["name"], row["camera"], row["timestamp"], variant)
        registration = self.registrations[condition["name"]][(row["camera"], row["timestamp"])]
        if variant != "uncorrected_contrast" and not registration["result"]["accepted"]:
            return None, None
        if self.last.get("key") != key:
            pixels, valid = transform(self.data.pixels(row, "test"), condition)
            packed = rgb565(pixels)
            if hashlib.sha256(packed.tobytes()).hexdigest() != registration["acquired_sha256"]:
                raise ValueError("registered acquisition changed")
            if variant != "uncorrected_contrast":
                result = AlignmentResult(**registration["result"])
                mapped = map_transform(
                    result.reference_to_current, self.p["reference_to_map"]["reference_to_current"]
                )
                result = replace(result, reference_to_current=tuple(map(tuple, mapped)))
                pixels, valid = rectify_supported(self.aligner, expand565(packed), valid, result)
                packed = rgb565(pixels)
            tables, info = (None, None)
            if variant != "aligned":
                tables, info = build_tables(packed, valid, self.envelope, BrightnessContrastSpec())
            self.last = {
                "key": key,
                "packed": packed,
                "valid": valid,
                "tables": tables,
                "info": info,
            }
        g = self.data.gs[str(row["slot_id"])]
        if not usable(self.last["valid"], g["box"], (1280, 720)):
            return None, None
        codes = (
            bilinear_roi(self.last["packed"], g, self.data.lut)
            if variant == "aligned"
            else fused_bilinear(self.last["packed"], g, self.data.lut, self.last["tables"])
        )
        values = np.ascontiguousarray(
            codes.astype(np.float32).transpose(2, 0, 1)[None]
        ) * np.float32(2**-13)
        return torch.from_numpy(values), hashlib.sha256(values.tobytes()).hexdigest()


def compare(original, corrected, p):
    if len(original) != len(corrected) or [identity(r) for r in original] != [
        identity(r) for r in corrected
    ]:
        raise ValueError("paired comparison identities differ")
    common = [
        i
        for i, row in enumerate(corrected)
        if row["free_score"] is not None and original[i]["free_score"] is not None
    ]
    return {
        "original_all": quality(original, p["threshold"], p["rule"]),
        "corrected_all": quality(corrected, p["threshold"], p["rule"]),
        "common_targets": len(common),
        "original_common": quality([original[i] for i in common], p["threshold"], p["rule"])
        if common
        else None,
        "corrected_common": quality([corrected[i] for i in common], p["threshold"], p["rule"])
        if common
        else None,
    }


def run(w, study):
    import cv2
    import numpy as np

    out = (w / study).resolve(strict=True)
    p = load(w, out)
    if (out / "complete.json").exists():
        raise FileExistsError("completed landmark trial cannot resume")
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
                p[k]
                for k in (
                    "calibration",
                    "calibration_protocol",
                    "parent",
                    "parent_report",
                    "contrast",
                    "contrast_protocol",
                    "graph",
                    "binary",
                )
            ]
            refs += [r[k] for r in p["code"] for k in ("live", "snapshot")]
            for ref in refs:
                if reference(w, Path(ref["path"])) != ref:
                    raise ValueError("frozen landmark source changed")
            if package_versions(PACKAGES) != p["packages"]:
                raise ValueError("landmark runtime versions changed")
            resources = configure_cpu(p["plan"])
            cv2.setNumThreads(1)
            write_json(
                logdir / "resources.json",
                {"resources": resources, "device": to_dict(capture_device_profile())},
            )
            parent, data, _, ref_row, points = load_inputs(w, p["plan"])
            cal, _ = read_document(w, Path(p["calibration"]["path"]).parent, "report.json")
            if not cal["passed"]:
                raise ValueError("landmark TEST gate failed")
            aligner = LandmarkAligner(
                expand565(rgb565(data.pixels(ref_row, "validation"))),
                p["plan"]["static_polygons"],
                [g["polygon"] for g in data.gs.values()],
                LandmarkSpec(**p["plan"]["alignment"]),
            )
            data.enable_test()
            conditions = [c for c in parent["conditions"] if c["name"] in MOTION_NAMES]
            frame_keys = list(
                dict.fromkeys((r["camera"], r["timestamp"]) for r in parent["targets"])
            )
            registrations = {}
            for c in conditions:

                def register(i):
                    frame = data.frames[frame_keys[i]]
                    pixels, _ = transform(data.pixels(frame, "test"), c)
                    packed = rgb565(pixels)
                    started = time.perf_counter()
                    result = aligner.estimate(expand565(packed))
                    return {
                        "index": i,
                        "camera": frame["camera"],
                        "timestamp": frame["timestamp"],
                        "condition": c["name"],
                        "result": asdict(result),
                        "diagnostics": aligner.last,
                        "acquired_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
                        "host_alignment_seconds": time.perf_counter() - started,
                    }

                rows = work(w, out, "registration_" + c["name"], len(frame_keys), register, paused)
                if rows is None:
                    return end_paused("registration")
                registrations[c["name"]] = {(r["camera"], r["timestamp"]): r for r in rows}
            relative = []
            for c in conditions:
                for fk in frame_keys:
                    relative.append(
                        {
                            "condition": c["name"],
                            "camera": fk[0],
                            "timestamp": fk[1],
                            "error": consistency(
                                registrations["clean"][fk]["result"],
                                registrations[c["name"]][fk]["result"],
                                c,
                                points,
                            ),
                        }
                    )
            errors = [r["error"]["max_pixels"] for r in relative if r["error"] is not None]
            counts = {
                name: sum(r["result"]["accepted"] for r in records.values())
                for name, records in registrations.items()
            }
            geometric_support = (
                sum(counts.values()) / (len(conditions) * len(frame_keys)) >= 0.8
                and bool(errors)
                and float(np.percentile(errors, 95)) <= 2
            )
            geometry = {
                "accepted_frames": counts,
                "frames_per_condition": len(frame_keys),
                "relative_consistency": relative,
                "relative_error_p95": float(np.percentile(errors, 95)) if errors else None,
                "supports_classifier_comparison": geometric_support,
                "limits": "Relative synthetic consistency, not absolute field pose truth. "
                "Fixed VAL reference and gates; no TEST calibration.",
            }
            gd = out / "geometry"
            if not (gd / "complete.json").exists():
                gd.mkdir(exist_ok=True)
                write_json(gd / "report.json", geometry)
                close(gd)
            print("GEOMETRY", counts, "p95", geometry["relative_error_p95"], flush=True)
            if not geometric_support:
                write_json(
                    out / "report.json",
                    {
                        "geometry": reference(w, gd / "report.json"),
                        "classifier_evaluated": False,
                        "reason": "frozen geometry support gate failed",
                        "energy_j": None,
                        "energy_estimate_j": None,
                    },
                )
                write_json(logdir / "end.json", {"status": "complete", "at_utc": stamp()})
                close(out)
                return True
            sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
            with contextlib.redirect_stdout(io.StringIO()):
                from esp_ppq.api import load_native_graph
            graph = load_native_graph(str(w / p["graph"]["path"]))

            def guard():
                if (
                    parameters_digest(graph) != p["parameter_sha256"]
                    or grid_digest(graph) != p["grid_sha256"]
                ):
                    raise ValueError("landmark inference changed model/grids")

            guard()
            executor = native_executor(graph)
            source = {c["name"]: baseline(w, p, "test", c, parent["targets"]) for c in conditions}
            cache = {}

            def remember(row, origin):
                if row["input_sha256"] is None:
                    return
                hit = cache.setdefault(
                    row["input_sha256"], {"logits": row["logits"], "origin": origin}
                )
                if hit["logits"] != row["logits"]:
                    raise ValueError("one model input has conflicting cached logits")

            for name, rows in source.items():
                for r in rows:
                    remember(r, f"parent:test_{p['epoch']}_{name}:{r['index']}")
            contrast_dir = (w / p["contrast_protocol"]["path"]).parent
            clean_contrast = Journal(
                w, contrast_dir / "cases/test_clean", p["contrast_protocol"]["sha256"], "test_clean"
            ).read()
            if [identity(r) for r in clean_contrast] != [identity(r) for r in parent["targets"]]:
                raise ValueError("contrast cache target identities differ")
            for row in clean_contrast:
                remember(row, f"contrast:test_clean:{row['index']}")
            for path in (out / "cases").glob("prediction_*"):
                rows = Journal(w, path, sha256_file(out / "protocol.json"), path.name).read()
                for row in rows:
                    if identity(row) != identity(parent["targets"][row["index"]]):
                        raise ValueError("resumed target identity changed")
                    remember(row, f"{path.name}:{row['index']}")
            probes = [
                (c, i) for c in conditions for i in uniform(list(range(len(parent["targets"]))), 3)
            ]

            def probe(i):
                c, index = probes[i]
                row = parent["targets"][index]
                value, digest = data.evaluated(row, c, "test")
                actual = prediction(executor, value, row, index, digest)
                if (
                    digest != source[c["name"]][index]["input_sha256"]
                    or actual["logits"] != source[c["name"]][index]["logits"]
                ):
                    raise ValueError("source numerical/input probe mismatch")
                return {
                    "index": i,
                    "condition": c["name"],
                    "target_index": index,
                    "passed": True,
                    "input_sha256": digest,
                }

            if work(w, out, "baseline_probes", len(probes), probe, paused, guard) is None:
                return end_paused("probes")
            inputs = Inputs(data, aligner, p, registrations)
            metrics, sources = {}, {}
            for c in conditions:
                predictions = {}
                for variant in ("uncorrected_contrast", "aligned", "aligned_contrast"):
                    key = "prediction_" + c["name"] + "_" + variant

                    def compute(i):
                        row = parent["targets"][i]
                        value, digest = inputs.sample(row, c, variant)
                        result = prediction(executor, None, row, i, digest)
                        if value is None:
                            result["prediction_source"] = "unknown_alignment_or_source_support"
                        elif digest in cache:
                            hit = cache[digest]
                            logits = hit["logits"]
                            m = max(logits)
                            result.update(
                                logits=logits,
                                argmax=int(logits[1] > logits[0]),
                                free_score=1 / (1 + math.exp(logits[1] - logits[0])),
                                loss=m
                                + math.log(sum(math.exp(x - m) for x in logits))
                                - logits[row["label"]],
                                prediction_source="verified_input_cache",
                                cache_origin=hit["origin"],
                            )
                        else:
                            result = prediction(executor, value, row, i, digest)
                            result["prediction_source"] = "inferred"
                        result.update(condition=c["name"], variant=variant)
                        remember(result, f"{key}:{i}")
                        return result

                    rows = work(w, out, key, len(parent["targets"]), compute, paused, guard)
                    if rows is None:
                        return end_paused("classification")
                    predictions[variant] = rows
                    sources[key] = {
                        name: sum(r["prediction_source"] == name for r in rows)
                        for name in sorted({r["prediction_source"] for r in rows})
                    }
                metrics[c["name"]] = {
                    "alignment_only": compare(source[c["name"]], predictions["aligned"], p),
                    "contrast_only": compare(
                        source[c["name"]], predictions["uncorrected_contrast"], p
                    ),
                    "alignment_plus_contrast": compare(
                        predictions["uncorrected_contrast"], predictions["aligned_contrast"], p
                    ),
                    "combined_vs_original": compare(
                        source[c["name"]], predictions["aligned_contrast"], p
                    ),
                }
            guard()
            report = {
                "geometry": reference(w, gd / "report.json"),
                "metrics": metrics,
                "prediction_sources": sources,
                "classifier_evaluated": True,
                "graph": p["graph"],
                "binary": p["binary"],
                "threshold": p["threshold"],
                "parameter_sha256": parameters_digest(graph),
                "grid_sha256": grid_digest(graph),
                "retrospective_test_reuse": True,
                "hardware_fit_verified": False,
                "energy_j": None,
                "energy_estimate_j": None,
                "limits": "Known same-site images, fixed VAL templates/gates/map bridge. "
                "Synthetic image-plane motion; not physical parallax, night or MCU proof. "
                "Contrast remains a review candidate. No training/promotion.",
            }
            write_json(out / "report.json", report)
            write_json(logdir / "end.json", {"status": "complete", "at_utc": stamp()})
            close(out)
            print("LANDMARK_COMPLETE", out.relative_to(w), flush=True)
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
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    w = Path.cwd()
    if args.command == "prepare":
        freeze(w, args.calibration)
    elif args.command == "pause":
        load(w, (w / args.study).resolve())
        print(request_pause((w / args.study).resolve()))
    else:
        run(w, args.study)
