"""Frozen holdout and fixed-reference alignment after the bounded INT16 continuation."""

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

from applications.camera_pv.alignment import (
    AlignmentResult,
    AlignmentSpec,
    CameraAligner,
    static_mask,
    transform_points,
)
from applications.camera_pv.esp32_bias_guard import parameters_digest
from applications.camera_pv.esp32_checkpoints import (
    Journal,
    pause_requested,
    process_case,
    request_pause,
    stamp,
    worker,
)
from applications.camera_pv.esp32_conditions import summary, transform
from applications.camera_pv.esp32_native_model import grid_digest
from applications.camera_pv.esp32_recovery import load_protocol as recovery_protocol
from applications.camera_pv.esp32_recovery import prediction
from applications.camera_pv.esp32_recovery_data import PACKAGES, RecoveryData
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import expand565, rgb565
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.local_adaptation_data import extract
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.pklot import parse_annotation
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def freeze(w: Path, parent: Path) -> Path:
    parent = (w / parent).resolve(strict=True)
    p = recovery_protocol(w, parent)
    selected, _ = read_document(w, parent, "selected.json")
    read_document(w, parent, "report.json")
    raw, _ = read_document(w, Path(p["raw_train_val"]["path"]).parent, "manifest.json")
    frames = [f for f in raw["frames"] if f["role"] == "validation"]
    ref = min(
        frames,
        key=lambda f: (
            abs(int(f["timestamp"][11:13]) * 60 + int(f["timestamp"][14:16]) - 720),
            f["timestamp"],
        ),
    )
    out = reserve(w, "camera_pv_esp32_recovery_followup", False)
    sources = out / "sources"
    sources.mkdir()
    paths = {Path(__file__).resolve(), w / "applications/camera_pv/alignment.py"}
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
        dest = sources / (live["sha256"][:16] + "_" + path.name)
        if not dest.exists():
            shutil.copyfile(path, dest)
        code.append({"live": live, "snapshot": reference(w, dest)})
    write_json(
        out / "protocol.json",
        {
            "parent": reference(w, parent / "protocol.json"),
            "parent_report": reference(w, parent / "report.json"),
            "selected": reference(w, parent / "selected.json"),
            "models": {"source": p["graph"], "selected": selected["graph"]},
            "reference_frame": ref,
            "alignment_spec": asdict(AlignmentSpec(min_span_fraction=0.05)),
            "plan": p["plan"],
            "code": code,
            "packages": package_versions(PACKAGES),
            "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
        },
    )
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print("PREPARED_FOLLOWUP", out.relative_to(w), flush=True)
    return out


def load(w: Path, out: Path) -> dict:
    out = out.resolve(strict=True)
    if out.parent != w.resolve() / "artifacts/camera_pv_esp32_recovery_followup":
        raise ValueError("outside followup workspace")
    if (
        sha256_file(out / "protocol.json")
        != json.loads((out / "protocol.complete.json").read_text())["sha256"]
    ):
        raise ValueError("followup protocol changed")
    return json.loads((out / "protocol.json").read_text())


def collect_identities(doc, inputs: set[str], frames: set[str]) -> None:
    if isinstance(doc, dict):
        digest = doc.get("input_sha256")
        if isinstance(digest, str):
            inputs.add(digest)
        elif isinstance(digest, list):
            inputs.update(digest)
        inputs.update(doc.get("paired_input_sha256", []))
        if "camera" in doc and "timestamp" in doc and isinstance(doc.get("image"), dict):
            if "sha256" in doc["image"]:
                frames.add(doc["image"]["sha256"])
        for value in doc.values():
            collect_identities(value, inputs, frames)
    elif isinstance(doc, list):
        for value in doc:
            collect_identities(value, inputs, frames)


def rectify_supported(aligner, pixels, valid, result):
    """Retain support of the initial synthetic acquisition as well as rectification."""
    import cv2
    import numpy as np

    corrected, support = aligner.rectify(pixels, result)
    h, w = valid.shape
    support &= (
        cv2.warpAffine(
            valid.astype(np.float32),
            np.asarray(result.reference_to_current),
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        >= 1.0
    )
    return corrected, support


def motion_matrix(condition, size=(1280, 720)):
    import cv2

    w, h = size
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), condition["degrees"], 1)
    matrix[:, 2] += [condition["dx"], condition["dy"]]
    return matrix


def consistency(clean, moved, condition, points):
    """Relative synthetic consistency only; clean field registration has no pose truth."""
    import numpy as np

    if not clean["accepted"] or not moved["accepted"]:
        return None
    a = np.vstack([np.asarray(clean["reference_to_current"]), [0, 0, 1]])
    b = np.vstack([motion_matrix(condition), [0, 0, 1]])
    expected = transform_points(points, (b @ a)[:2])
    actual = transform_points(points, moved["reference_to_current"])
    errors = np.linalg.norm(actual - expected, axis=1)
    return {"median_pixels": float(np.median(errors)), "max_pixels": float(errors.max())}


def journal_rows(w, out, key, total, compute, paused, guard=lambda: None):
    journal = Journal(w, out / "cases" / key, sha256_file(out / "protocol.json"), key)
    if not process_case(
        journal,
        total,
        compute,
        paused,
        guard,
        50,
        lambda n: print("FOLLOWUP", key, n, "/", total, flush=True),
    ):
        return None
    return journal.read()


def holdout(w, out, p, parent, data, models, paused):
    """Freeze duplicate exclusions before comparing the two graphs on the reserved day."""
    import hashlib

    if not parent["holdout_frames"]:
        return {"status": "unavailable", "reason": "no unused weekday with four frames"}
    forbidden_path = out / "forbidden.json"
    if not forbidden_path.exists():
        inputs, frames = set(), set()
        for ref in parent["prior_sources"]:
            if reference(w, Path(ref["path"])) != ref:
                raise ValueError("prior duplicate-source identity changed")
            collect_identities(json.loads((w / ref["path"]).read_text()), inputs, frames)
        parent_dir = (w / p["parent"]["path"]).parent
        for path in (parent_dir / "cases").glob("*/*/rows.json"):
            if not (path.parent / "complete.json").exists():
                continue
            doc, _ = read_document(w, path.parent, "rows.json")
            collect_identities(doc, inputs, frames)

        def training_hash(i):
            epoch, index = divmod(i, len(data.training.rows))
            tensor = data.train(index, epoch + 1)
            return {
                "index": i,
                "input_sha256": None
                if tensor is None
                else hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
            }

        used = journal_rows(
            w, out, "training_input_identities", 2 * len(data.training.rows), training_hash, paused
        )
        if used is None:
            return None
        inputs.update(r["input_sha256"] for r in used if r["input_sha256"] is not None)
        write_json(forbidden_path, {"input_sha256": sorted(inputs), "frame_sha256": sorted(frames)})
    forbidden = json.loads(forbidden_path.read_text())
    inputs, frames = set(forbidden["input_sha256"]), set(forbidden["frame_sha256"])
    if paused():
        return None
    if not (out / "holdout_raw.json").exists():
        raw_path = extract(
            w,
            {"archive": parent["archive"], "frames": parent["holdout_frames"]},
            (w / p["parent"]["path"]).parent,
        )
        write_json(out / "holdout_raw.json", reference(w, raw_path / "manifest.json"))
    raw_ref = json.loads((out / "holdout_raw.json").read_text())
    if reference(w, Path(raw_ref["path"])) != raw_ref:
        raise ValueError("holdout raw manifest changed")
    raw, _ = read_document(w, Path(raw_ref["path"]).parent, "manifest.json")
    data.frames.update({(f["camera"], f["timestamp"]): f for f in raw["frames"]})
    data.test_enabled = True  # Parent selection and its sealed report were checked in freeze/run.
    if not (out / "holdout_targets.json").exists():
        targets, exclusions = [], []
        clean = next(c for c in parent["conditions"] if c["name"] == "clean")
        for frame in raw["frames"]:
            if frame["image"]["sha256"] in frames:
                exclusions.append({"frame": frame, "reason": "prior identical full frame"})
                continue
            if reference(w, Path(frame["annotation"]["path"])) != frame["annotation"]:
                raise ValueError("holdout annotation changed")
            labels = parse_annotation(
                w / frame["annotation"]["path"], "PUCPR", None, allow_unlabeled=True
            )
            for slot, (label, _, _) in sorted(labels.items()):
                row = {k: frame[k] for k in ("camera", "timestamp", "weather", "role")}
                row.update(slot_id=slot, label=label)
                if label is None or str(slot) not in data.gs:
                    exclusions.append({**row, "reason": "unlabeled or outside fixed calibration"})
                    continue
                _, digest = data.evaluated(row, clean, "test")
                if digest is None or digest in inputs:
                    exclusions.append(
                        {
                            **row,
                            "reason": "prior exact input or invalid support",
                            "input_sha256": digest,
                        }
                    )
                    continue
                targets.append(row)
        write_json(out / "holdout_targets.json", {"targets": targets, "exclusions": exclusions})
    packet = json.loads((out / "holdout_targets.json").read_text())
    rows = packet["targets"]
    metrics = {}
    for model_name, graph in models.items():
        executor = native_executor(graph)
        params, grids = parameters_digest(graph), grid_digest(graph)

        def guard():
            if parameters_digest(graph) != params or grid_digest(graph) != grids:
                raise ValueError("holdout inference changed model")

        for condition in [
            c for c in parent["conditions"] if c["name"] in ("clean", "darker", "low_contrast")
        ]:
            key = "holdout_" + model_name + "_" + condition["name"]

            def compute(i):
                value, digest = data.evaluated(rows[i], condition, "test")
                return prediction(executor, value, rows[i], i, digest)

            values = journal_rows(w, out, key, len(rows), compute, paused, guard)
            if values is None:
                return None
            metrics[key] = summary(values, parent["threshold"], parent["rule"])
    return {
        "metrics": metrics,
        "targets": len(rows),
        "raw_frames": len(raw["frames"]),
        "exclusions": packet["exclusions"],
        "days": sorted({f["timestamp"][:10] for f in raw["frames"]}),
        "limits": "One reserved same-site day; actual class/weather coverage only. "
        "No threshold fitting, recipe selection, or field-risk guarantee.",
    }


def alignment(w, out, p, parent, data, models, paused):
    import cv2
    import numpy as np

    frame = p["reference_frame"]
    reference_pixels = expand565(rgb565(data.pixels(frame, "validation")))
    mask = static_mask(
        (1280, 720),
        p["plan"]["alignment"]["ground_polygons"],
        [g["polygon"] for g in data.gs.values()],
        p["alignment_spec"]["descriptor_margin_pixels"],
    )
    aligner = CameraAligner(reference_pixels, mask, AlignmentSpec(**p["alignment_spec"]))
    conditions = [
        c
        for c in parent["conditions"]
        if c["name"] in ("clean", "shift_left", "shift_right", "rotate_left", "rotate_right")
    ]
    points = [[x, y] for g in data.gs.values() for x, y in g["polygon"]]
    if not (out / "preflight.json").exists():
        probes = []
        for c in conditions:
            pixels, _ = transform(data.pixels(frame, "validation"), c)
            result = asdict(aligner.estimate(expand565(rgb565(pixels))))
            error = None
            if result["accepted"]:
                expected = transform_points(points, motion_matrix(c))
                actual = transform_points(points, result["reference_to_current"])
                error = float(np.linalg.norm(expected - actual, axis=1).max())
            probes.append(
                {
                    "condition": c["name"],
                    "result": result,
                    "absolute_synthetic_max_error_pixels": error,
                }
            )
        occluded = reference_pixels.copy()
        occluded[aligner.search_mask > 0] = 127
        large = {**conditions[0], "degrees": 6, "dx": 70}
        large_pixels, _ = transform(reference_pixels, large)
        controls = {
            "blank": np.zeros_like(reference_pixels),
            "ground_occluded": occluded,
            "outside_motion_scope": large_pixels,
        }
        negative = {name: asdict(aligner.estimate(image)) for name, image in controls.items()}
        passed = all(
            r["result"]["accepted"] and r["absolute_synthetic_max_error_pixels"] <= 2
            for r in probes
        )
        passed &= all(not r["accepted"] for r in negative.values())
        write_json(
            out / "preflight.json",
            {
                "reference": frame,
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                "mask_pixels": int(np.count_nonzero(mask)),
                "reference_features": len(aligner.keypoints),
                "positive": probes,
                "negative": negative,
                "passes_declared_controls": passed,
                "limits": "VAL-only synthetic control. No mask/gate changes follow this result. "
                "A failure does not authorize deployment; TEST stays diagnostic.",
            },
        )
    if paused():
        return None
    data.enable_test()
    frames = list(dict.fromkeys((r["camera"], r["timestamp"]) for r in parent["targets"]))
    registrations = {}
    for condition in conditions:
        key = "registration_" + condition["name"]

        def compute(i):
            target_frame = data.frames[frames[i]]
            pixels, _ = transform(data.pixels(target_frame, "test"), condition)
            acquired = expand565(rgb565(pixels))
            started = time.perf_counter()
            result = aligner.estimate(acquired)
            return {
                "index": i,
                "camera": frames[i][0],
                "timestamp": frames[i][1],
                "result": asdict(result),
                "acquired_sha256": hashlib.sha256(acquired.tobytes()).hexdigest(),
                "host_alignment_seconds": time.perf_counter() - started,
            }

        rows = journal_rows(w, out, key, len(frames), compute, paused)
        if rows is None:
            return None
        registrations[condition["name"]] = {(r["camera"], r["timestamp"]): r for r in rows}
    parent_dir = (w / p["parent"]["path"]).parent
    selected = json.loads((w / p["selected"]["path"]).read_text())
    source_dir = w / parent["plan"]["source_conditions"]
    metrics = {}
    for name, graph in models.items():
        executor = native_executor(graph)
        params, grids = parameters_digest(graph), grid_digest(graph)

        def guard():
            if parameters_digest(graph) != params or grid_digest(graph) != grids:
                raise ValueError("correction inference changed model")

        for condition in conditions:
            key = "corrected_" + name + "_" + condition["name"]
            corrected_cache = {}

            def compute(i):
                row = parent["targets"][i]
                fk = row["camera"], row["timestamp"]
                record = registrations[condition["name"]][fk]
                result = AlignmentResult(**record["result"])
                digest, value = None, None
                if result.accepted:
                    if corrected_cache.get("key") != fk:
                        pixels, valid = transform(data.pixels(row, "test"), condition)
                        acquired = expand565(rgb565(pixels))
                        if (
                            hashlib.sha256(acquired.tobytes()).hexdigest()
                            != record["acquired_sha256"]
                        ):
                            raise ValueError("registered acquisition changed")
                        corrected, support = rectify_supported(aligner, acquired, valid, result)
                        corrected_cache.update(key=fk, pixels=corrected, valid=support)
                    value, digest = data.encode(
                        corrected_cache["pixels"], corrected_cache["valid"], row
                    )
                output = prediction(executor, value, row, i, digest)
                output.update(
                    condition=condition["name"],
                    alignment_accepted=result.accepted,
                    unknown_reason=None
                    if value is not None
                    else (result.reason if not result.accepted else "invalid_source_support"),
                )
                return output

            corrected = journal_rows(w, out, key, len(parent["targets"]), compute, paused, guard)
            if corrected is None:
                return None
            if name == "source":
                cache_case = condition["name"] + "__bilinear1280"
                cache_dir = source_dir
                binding = sha256_file(cache_dir / "protocol.json")
            else:
                cache_case = f"test_{selected['epoch']}_{condition['name']}"
                cache_dir = parent_dir
                binding = hashlib.sha256(
                    (sha256_file(parent_dir / "protocol.json") + params).encode()
                ).hexdigest()
            original = Journal(w, cache_dir / "cases" / cache_case, binding, cache_case).read()
            if len(original) != len(corrected) or any(
                any(a[k] != b[k] for k in ("camera", "timestamp", "slot_id", "label"))
                for a, b in zip(original, corrected)
            ):
                raise ValueError("uncorrected comparison target identities changed")
            common = [
                i
                for i, r in enumerate(corrected)
                if r["free_score"] is not None and original[i]["free_score"] is not None
            ]
            metrics[key] = {
                "uncorrected_all": summary(original, parent["threshold"], parent["rule"]),
                "corrected_all": summary(corrected, parent["threshold"], parent["rule"]),
                "common_targets": len(common),
                "uncorrected_common": summary(
                    [original[i] for i in common], parent["threshold"], parent["rule"]
                ),
                "corrected_common": summary(
                    [corrected[i] for i in common], parent["threshold"], parent["rule"]
                ),
                "baseline_case": cache_case,
                "baseline_protocol": reference(w, cache_dir / "protocol.json"),
            }
    relative = []
    for c in conditions:
        for fk in frames:
            clean = registrations["clean"][fk]["result"]
            moved = registrations[c["name"]][fk]["result"]
            relative.append(
                {
                    "camera": fk[0],
                    "timestamp": fk[1],
                    "condition": c["name"],
                    "error": consistency(clean, moved, c, points),
                }
            )
    return {
        "metrics": metrics,
        "relative_motion_consistency": relative,
        "accepted_frames": {
            name: sum(r["result"]["accepted"] for r in rows.values())
            for name, rows in registrations.items()
        },
        "frames_per_condition": len(frames),
        "opencv_threads": cv2.getNumThreads(),
        "limits": "One fixed VAL reference across all TEST days. Rejections are unknown. "
        "Relative consistency is not absolute field pose truth. CPU only; no "
        "MCU integration, physical parallax, RAM, time or energy verification.",
    }


def run(w: Path, study: Path):
    import cv2

    out = (w / study).resolve(strict=True)
    p = load(w, out)
    if (out / "complete.json").exists():
        raise FileExistsError("completed followup cannot resume")
    parent_dir = (w / p["parent"]["path"]).parent
    parent = recovery_protocol(w, parent_dir)
    with worker(out) as (session, control):
        logdir = out / "sessions" / session
        logdir.mkdir(parents=True)
        write_json(logdir / "start.json", {"at_utc": stamp()})

        def paused():
            return pause_requested(control, session)

        try:
            for ref in [
                p["parent"],
                p["parent_report"],
                p["selected"],
                *p["models"].values(),
                *(r[k] for r in p["code"] for k in ("live", "snapshot")),
                *(r[k] for r in parent["code"] for k in ("live", "snapshot")),
            ]:
                if reference(w, Path(ref["path"])) != ref:
                    raise ValueError("followup frozen source/model changed")
            read_document(w, parent_dir, "report.json")
            if package_versions(PACKAGES) != p["packages"]:
                raise ValueError("followup runtime changed")
            resources = configure_cpu(p["plan"])
            cv2.setNumThreads(1)
            write_json(
                logdir / "resources.json",
                {"resources": resources, "device": to_dict(capture_device_profile())},
            )
            sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
            with contextlib.redirect_stdout(io.StringIO()):
                from esp_ppq.api import load_native_graph
            models = {k: load_native_graph(str(w / ref["path"])) for k, ref in p["models"].items()}
            data = RecoveryData(w, parent, parent_dir)
            for name, stage in (("holdout", holdout), ("alignment", alignment)):
                result_dir = out / name
                if (result_dir / "complete.json").exists():
                    read_document(w, result_dir, "report.json")
                    continue
                result = stage(w, out, p, parent, data, models, paused)
                if result is None:
                    write_json(
                        logdir / "end.json", {"status": "paused", "stage": name, "at_utc": stamp()}
                    )
                    return False
                result_dir.mkdir(exist_ok=True)
                write_json(result_dir / "report.json", result)
                close(result_dir)
                print("STAGE_COMPLETE", name, flush=True)
            write_json(
                out / "report.json",
                {
                    "holdout": reference(w, out / "holdout/report.json"),
                    "alignment": reference(w, out / "alignment/report.json"),
                    "models": p["models"],
                    "threshold": parent["threshold"],
                    "hardware_fit_verified": False,
                    "energy_j": None,
                    "energy_estimate_j": None,
                    "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
                },
            )
            write_json(logdir / "end.json", {"status": "complete", "at_utc": stamp()})
            close(out)
            print("FOLLOWUP_COMPLETE", out.relative_to(w), flush=True)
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
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    w = Path.cwd()
    if args.command == "prepare":
        freeze(w, args.parent)
    elif args.command == "pause":
        print(request_pause((w / args.study).resolve()))
    else:
        run(w, args.study)
