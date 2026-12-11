"""Resumable CPU light/motion replay with fixed ROI geometry, model and threshold."""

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
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.esp32_checkpoints import (
    Journal,
    durable_json,
    pause_requested,
    process_case,
    request_pause,
    stamp,
    worker,
)
from applications.camera_pv.esp32_pipeline_quality import calibration_map
from applications.camera_pv.esp32_preprocessing import bilinear_roi, geometry
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import normalization_lut, rgb565, sample_roi
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.multiview import grouped_metrics, meets_rule
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict

PACKAGES = ("torch", "numpy", "Pillow", "opencv-python-headless")
VARIANTS = (("current", (640, 360)), ("bilinear1280", (1280, 720)))
CONDITION_NAMES = (
    "clean",
    "darker",
    "brighter",
    "low_contrast",
    "shift_right",
    "shift_left",
    "rotate_left",
    "rotate_right",
)


def transform(pixels, condition: dict):
    """Warp full RGB888 first; retain a real-source validity mask for border abstention."""
    import cv2
    import numpy as np

    height, width = pixels.shape[:2]
    if pixels.dtype != np.uint8 or pixels.shape != (height, width, 3):
        raise ValueError("RGB888 full frame required")
    if condition["dx"] or condition["dy"] or condition["degrees"]:
        matrix = cv2.getRotationMatrix2D(
            ((width - 1) / 2, (height - 1) / 2), condition["degrees"], 1
        )
        matrix[:, 2] += [condition["dx"], condition["dy"]]
        result = cv2.warpAffine(pixels, matrix, (width, height), flags=cv2.INTER_LINEAR)
        valid = (
            cv2.warpAffine(
                np.ones((height, width), np.float32),
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
            )
            >= 1.0
        )
    else:
        result, valid = pixels.copy(), np.ones((height, width), dtype=bool)
    if condition["brightness"] != 10:
        result = np.clip(
            (result.astype(np.int32) * condition["brightness"] + 5) // 10, 0, 255
        ).astype(np.uint8)
    if condition["contrast"] != 10:
        result = np.clip(
            ((2 * result.astype(np.int32) - 255) * condition["contrast"] + 2560) // 20, 0, 255
        ).astype(np.uint8)
    return result, valid


def usable(valid, box: list[int], size: tuple[int, int]) -> bool:
    """Conservative whole-crop support, including the640 full-frame resize halo."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        return False
    if size == (640, 360):
        x0, y0, x1, y1 = (
            max(0, 2 * x0 - 2),
            max(0, 2 * y0 - 2),
            min(1280, 2 * x1 + 2),
            min(720, 2 * y1 + 2),
        )
    elif size != (1280, 720):
        raise ValueError("unreviewed resolution")
    return bool(valid[y0:y1, x0:x1].all())


def summary(rows: list[dict], cut: float, rule: dict) -> dict:
    def group(part: list[dict]):
        known = [r for r in part if r["free_score"] is not None]
        free = sum(r["label"] == 0 for r in part)
        found = sum(
            r["label"] == 0 and r["free_score"] is not None and r["free_score"] >= cut for r in part
        )
        metrics = grouped_metrics(known, cut).get("PUCPR") if known else None
        gate = dict(metrics["threshold"]) if metrics else None
        recall = found / free if free else None
        if gate is not None:
            gate["recall_free"] = recall  # Unknown free slots remain in the denominator.
        return {
            "total": len(part),
            "classified": len(known),
            "unknown": len(part) - len(known),
            "free_targets": free,
            "free_found": found,
            "recall_free_all_targets": recall,
            "conditional": metrics,
            "passes_original_rule": bool(gate and meets_rule(gate, rule)),
        }

    return {
        "pooled": group(rows),
        "by_weather": {
            s: group([r for r in rows if r["weather"] == s])
            for s in sorted({r["weather"] for r in rows})
        },
        "by_day": {
            s: group([r for r in rows if r["timestamp"][:10] == s])
            for s in sorted({r["timestamp"][:10] for r in rows})
        },
    }


def checked_study(w: Path, study: Path) -> Path:
    out = (w / study).resolve(strict=True)
    if (
        not out.is_relative_to(w.resolve())
        or out.parent != w.resolve() / "artifacts/camera_pv_esp32_conditions"
    ):
        raise ValueError("expected a public condition-study directory inside workspace")
    return out


def load_protocol(w: Path, out: Path) -> dict:
    marker = json.loads((out / "protocol.complete.json").read_text())
    if sha256_file(out / "protocol.json") != marker["sha256"]:
        raise ValueError("condition protocol changed")
    return json.loads((out / "protocol.json").read_text())


def prepare(w: Path) -> Path:
    plan_path = w / "applications/camera_pv/esp32_conditions_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if tuple(c["name"] for c in plan["conditions"]) != CONDITION_NAMES or plan["variants"] != [
        v[0] for v in VARIANTS
    ]:
        raise ValueError("outside reviewed conditions/variants")
    source = Path(plan["source"])
    p, _ = read_document(w, source, "protocol.json")
    frozen, _ = read_document(w, Path(p["frozen"]["path"]).parent, "protocol.json")
    if len(p["targets"]) != plan["expected_targets"]:
        raise ValueError("source population changed")
    out = reserve(w, "camera_pv_esp32_conditions", False)
    snapshots = []
    files = {Path(__file__).resolve(), plan_path.resolve()}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and any(
                path.is_relative_to(w / root) for root in ("applications/camera_pv", "src/edge_ai")
            ):
                files.add(path)
    vendor = w / "artifacts/esp32_tool_downloads/env/esp_ppq"
    files.update(p for p in vendor.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    (out / "sources").mkdir()
    for path in sorted(files):
        live = reference(w, path)
        dest = out / "sources" / (live["sha256"][:16] + "_" + path.name)
        if not dest.exists():
            shutil.copyfile(path, dest)
        snapshots.append({"live": live, "snapshot": reference(w, dest)})
    baselines = {}
    for name, _ in VARIANTS:
        b, _ = read_document(w, source, name + ".json")
        if [
            tuple(r[k] for k in ("camera", "timestamp", "slot_id", "label")) for r in b["rows"]
        ] != [
            tuple(r[k] for k in ("camera", "timestamp", "slot_id", "label")) for r in p["targets"]
        ]:
            raise ValueError("baseline ordered population changed")
        baselines[name] = reference(w, w / source / (name + ".json"))
    write_json(
        out / "protocol.json",
        {
            "plan": plan,
            "source": reference(w, w / source / "protocol.json"),
            "baselines": baselines,
            "targets": p["targets"],
            "raw": p["raw"],
            "validation": frozen["validation"],
            "model": frozen["model"],
            "graph": frozen["graph"],
            "threshold": frozen["threshold"],
            "rule": frozen["rule"],
            "code": snapshots,
            "packages": package_versions(PACKAGES),
            "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
        },
    )
    durable_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print("PREPARED", out.relative_to(w), flush=True)
    return out


def journals(w: Path, out: Path, p: dict):
    digest = sha256_file(out / "protocol.json")
    for condition in p["plan"]["conditions"]:
        for name, size in VARIANTS:
            key = condition["name"] + "__" + name
            yield condition, name, size, Journal(w, out / "cases" / key, digest, key)


def status(w: Path, study: Path) -> dict:
    out = checked_study(w, study)
    p = load_protocol(w, out)
    counts = {j.case: len(j.read()) for *_, j in journals(w, out, p)}
    return {
        "status": "complete" if (out / "complete.json").exists() else "incomplete",
        "done": sum(counts.values()),
        "total": len(p["targets"]) * len(counts),
        "cases": counts,
    }


def run(w: Path, study: Path) -> bool:
    out = checked_study(w, study)
    if (out / "complete.json").exists():
        raise FileExistsError("completed condition study cannot be resumed")
    p = load_protocol(w, out)
    with worker(out) as (session, control):
        directory = out / "sessions" / session
        directory.mkdir(parents=True)
        write_json(
            directory / "start.json",
            {
                "at_utc": stamp(),
                "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
            },
        )
        started = time.monotonic()
        progress_file = (directory / "progress.jsonl").open("x", encoding="utf-8")

        def emit(event: dict):
            message = {
                "at_utc": stamp(),
                "session_host_s": round(time.monotonic() - started, 3),
                **event,
            }
            print(json.dumps(message), flush=True)
            progress_file.write(json.dumps(message) + "\n")
            progress_file.flush()

        def pending_pause():
            return pause_requested(control, session)
        try:
            for entry in p["code"]:
                for ref in (entry["live"], entry["snapshot"]):
                    if reference(w, Path(ref["path"])) != ref:
                        raise ValueError("frozen execution code changed: " + ref["path"])
            if package_versions(PACKAGES) != p["packages"]:
                raise ValueError("runtime package versions changed since preparation")
            for ref in (
                p["raw"],
                p["validation"],
                p["model"],
                p["graph"],
                *p["baselines"].values(),
            ):
                if reference(w, Path(ref["path"])) != ref:
                    raise ValueError("source input/model changed")
            if pending_pause():
                write_json(directory / "end.json", {"status": "paused", "at_utc": stamp()})
                return False
            import cv2
            import numpy as np
            import psutil
            import torch
            from PIL import Image

            from applications.camera_pv.esp32_bias_guard import parameters_digest
            from applications.camera_pv.esp32_native_model import grid_digest

            resources = configure_cpu(p["plan"])
            if hasattr(psutil, "NORMAL_PRIORITY_CLASS"):
                psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
            resources["priority"] = int(psutil.Process().nice())
            cv2.setNumThreads(1)
            write_json(
                directory / "resources.json",
                {
                    "resources": resources,
                    "opencv_threads": cv2.getNumThreads(),
                    "device": to_dict(capture_device_profile()),
                },
            )
            raw, _ = read_document(w, Path(p["raw"]["path"]).parent, "manifest.json")
            val, _ = read_document(w, Path(p["validation"]["path"]).parent, "bank.json")
            frames = {(f["camera"], f["timestamp"]): f for f in raw["frames"]}
            nearest, smooth = calibration_map(val["rows"]), geometry(val["rows"], (1280, 720))
            lut, targets = normalization_lut(-13), p["targets"]
            old, cache = {}, {}

            def cache_row(row: dict, origin: dict):
                if row["free_score"] is None:
                    return
                key = row["input_sha256"]
                if key in cache and cache[key]["logits"] != row["logits"]:
                    raise ValueError("one input has conflicting cached logits")
                cache.setdefault(key, {"logits": row["logits"], "origin": origin})

            for name, ref in p["baselines"].items():
                doc, _ = read_document(w, Path(ref["path"]).parent, name + ".json")
                old[name] = doc["rows"]
                for i, row in enumerate(doc["rows"]):
                    cache_row(row, {"baseline": ref, "index": i})
            existing = {}
            for condition, name, size, journal in journals(w, out, p):
                rows = journal.read()
                if len(rows) > len(targets):
                    raise ValueError("too many checkpoint targets")
                for i, row in enumerate(rows):
                    if any(
                        row[k] != targets[i][k] for k in ("camera", "timestamp", "slot_id", "label")
                    ):
                        raise ValueError("checkpoint source identities differ")
                    cache_row(row, {"case": journal.case, "index": i})
                existing[journal.case] = len(rows)
            sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
            with contextlib.redirect_stdout(io.StringIO()):
                from esp_ppq.api import load_native_graph
            graph = load_native_graph(str(w / p["graph"]["path"]))
            parameter_digest, grid = parameters_digest(graph), grid_digest(graph)
            executor = native_executor(graph)

            def guard():
                if parameters_digest(graph) != parameter_digest or grid_digest(graph) != grid:
                    raise ValueError("model parameters/grids changed during inference")

            current_frame = {}

            def sample(index, condition, name, size):
                row = targets[index]
                key = (condition["name"], name, row["camera"], row["timestamp"])
                if current_frame.get("key") != key:
                    frame = frames[row["camera"], row["timestamp"]]
                    if reference(w, Path(frame["image"]["path"])) != frame["image"]:
                        raise ValueError("full frame changed")
                    with Image.open(w / frame["image"]["path"]) as image:
                        if image.size != (1280, 720):
                            raise ValueError("source resolution changed")
                        pixels, valid = transform(np.asarray(image.convert("RGB")), condition)
                    resized = np.asarray(
                        Image.fromarray(pixels).resize(size, Image.Resampling.BILINEAR)
                    )
                    current_frame.clear()
                    current_frame.update(
                        key=key,
                        pixels=rgb565(resized),
                        valid=valid,
                        frame_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                    )
                g = (
                    nearest[str(row["slot_id"])]
                    if name == "current"
                    else smooth[str(row["slot_id"])]
                )
                if not usable(current_frame["valid"], g["box"], size):
                    return None, None
                codes = (
                    sample_roi(current_frame["pixels"], g["box"], g["mask"], lut)
                    if name == "current"
                    else bilinear_roi(current_frame["pixels"], g, lut)
                )
                value = np.ascontiguousarray(
                    codes.astype(np.float32).transpose(2, 0, 1)[None]
                ) * np.float32(2.0**-13)
                return value, hashlib.sha256(value.tobytes()).hexdigest()

            clean = p["plan"]["conditions"][0]
            for name, size in VARIANTS:
                for index in uniform(list(range(len(targets))), 8):
                    if pending_pause():
                        write_json(directory / "end.json", {"status": "paused", "at_utc": stamp()})
                        return False
                    value, digest = sample(index, clean, name, size)
                    with torch.inference_mode():
                        logits = (
                            executor.forward(torch.from_numpy(value))[0].numpy().ravel().tolist()
                        )
                    if (
                        digest != old[name][index]["input_sha256"]
                        or logits != old[name][index]["logits"]
                    ):
                        raise ValueError("numerical baseline probe mismatch")
            emit(
                {
                    "event": "probes_passed",
                    "count": 16,
                    "previously_completed": sum(existing.values()),
                }
            )
            for condition, name, size, journal in journals(w, out, p):
                if existing[journal.case] == len(targets):
                    continue

                def compute(index):
                    row = targets[index]
                    value, digest = sample(index, condition, name, size)
                    result = {
                        **row,
                        "index": index,
                        "condition": condition["name"],
                        "variant": name,
                        "input_sha256": digest,
                        "frame_sha256": current_frame["frame_sha256"],
                        "logits": None,
                        "argmax": None,
                        "free_score": None,
                        "cpu_reference_forward_s": None,
                        "prediction_source": "unknown_border",
                    }
                    if value is None:
                        return result
                    if condition["name"] == "clean" and digest != old[name][index]["input_sha256"]:
                        raise ValueError("clean input differs from sealed baseline")
                    if digest in cache:
                        logits = cache[digest]["logits"]
                        result["prediction_source"] = cache[digest]["origin"]
                    else:
                        tick = time.perf_counter()
                        with torch.inference_mode():
                            logits = (
                                executor.forward(torch.from_numpy(value))[0]
                                .numpy()
                                .ravel()
                                .tolist()
                            )
                        result["cpu_reference_forward_s"] = time.perf_counter() - tick
                        result["prediction_source"] = "inference"
                    result.update(
                        logits=logits,
                        argmax=int(logits[1] > logits[0]),
                        free_score=1 / (1 + math.exp(logits[1] - logits[0])),
                    )
                    cache_row(result, {"case": journal.case, "index": index})
                    return result

                emit({"event": "case_start", "case": journal.case, "done": existing[journal.case]})
                completed = process_case(
                    journal,
                    len(targets),
                    compute,
                    pending_pause,
                    guard,
                    p["plan"]["checkpoint_rows"],
                    lambda n: emit({"case": journal.case, "done": n}),
                )
                if not completed:
                    guard()
                    requests = sorted(control.glob(f"pause_{session}_*.json"))
                    for request in requests:
                        shutil.copyfile(request, directory / request.name)
                    write_json(
                        directory / "end.json",
                        {"status": "paused", "at_utc": stamp(), "progress": status(w, out)},
                    )
                    emit({"event": "paused"})
                    return False
            guard()
            report_cases = {}
            for condition, name, size, journal in journals(w, out, p):
                rows = journal.read()
                report_cases[journal.case] = {
                    "condition": condition,
                    "variant": name,
                    "summary": summary(rows, p["threshold"], p["rule"]),
                    "inferred": sum(r["prediction_source"] == "inference" for r in rows),
                    "unknown": sum(r["free_score"] is None for r in rows),
                    "changed_known_decisions": sum(
                        r["free_score"] is not None
                        and (r["free_score"] >= p["threshold"])
                        != (b["free_score"] >= p["threshold"])
                        for r, b in zip(rows, old[name])
                    ),
                }
            write_json(
                out / "report.json",
                {
                    "cases": report_cases,
                    "model": p["model"],
                    "threshold": p["threshold"],
                    "parameter_sha256": parameter_digest,
                    "grid_sha256": grid,
                    "targets_per_case": len(targets),
                    "frame_count": len(frames),
                    "retrospective_test_reuse": True,
                    "no_training": True,
                    "no_threshold_fitting": True,
                    "roi_correction": False,
                    "energy_j": None,
                    "energy_estimate_j": None,
                    "hardware_time_s": None,
                    "limits": p["plan"]["scope"],
                },
            )
            lines = [
                "# Fixed-ROI light/motion diagnostic",
                "",
                "Same model/cut,24 reused PUCPR frames. Synthetic motion; "
                "no correction or physical-board proof.",
                "",
                "| Condition | Preparation | False free / reported free | "
                "Free recall, all targets | Unknown |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
            for case in report_cases.values():
                s = case["summary"]["pooled"]
                m = s["conditional"]["threshold"] if s["conditional"] else None
                matrix = m["confusion_true_rows_predicted_columns"] if m else [[0, 0], [0, 0]]
                ratio = f"{matrix[1][0]}/{matrix[0][0] + matrix[1][0]}"
                recall = (
                    f"{s['recall_free_all_targets']:.2%}"
                    if s["recall_free_all_targets"] is not None
                    else "unavailable"
                )
                lines.append(
                    f"| {case['condition']['name']} | {case['variant']} | "
                    f"{ratio} | {recall} | {s['unknown']} |"
                )
            (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            write_json(directory / "end.json", {"status": "complete", "at_utc": stamp()})
            progress_file.close()
            close(out)
            print("COMPLETE", out.relative_to(w), flush=True)
            return True
        except Exception as exc:
            write_json(
                directory / ("failure_" + uuid4().hex + ".json"),
                {"at_utc": stamp(), "error": repr(exc)},
            )
            raise
        finally:
            progress_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "resume", "pause", "status"))
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "prepare":
        prepare(workspace)
    elif args.command in ("run", "resume"):
        run(workspace, args.study)
    elif args.command == "pause":
        print(json.dumps(request_pause(checked_study(workspace, args.study))), flush=True)
    else:
        print(json.dumps(status(workspace, args.study)), flush=True)
