"""Frozen two-variant comparison on unused same-site days; metadata-only selection."""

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
from datetime import date
from pathlib import Path

from applications.camera_pv.esp32_pipeline_quality import calibration_map
from applications.camera_pv.esp32_preprocessing import bilinear_roi, geometry, summarize
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import normalization_lut, rgb565, sample_roi
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.local_adaptation_data import extract
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.multiview import meets_rule
from applications.camera_pv.official_data import eligible_days, verify_archive
from applications.camera_pv.pklot import parse_annotation
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def referenced_days(value) -> set[str]:
    if isinstance(value, dict):
        found = (
            {value["timestamp"][:10]}
            if value.get("camera") == "PUCPR" and "timestamp" in value
            else set()
        )
        found.update(value.get("excluded_prior_days", []))
        return found | set().union(*(referenced_days(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(referenced_days(v) for v in value))
    return set()


def select(catalog: dict, excluded: set[str], plan: dict) -> list[dict]:
    result, used = [], set(excluded)
    for weather in ("Sunny", "Rainy", "Cloudy"):
        for day in eligible_days(catalog):
            if day in used or date.fromisoformat(day).weekday() >= 5:
                continue
            frames = [
                f
                for f in catalog["frames"]
                if f["day"] == day
                and f["weather"] == weather
                and plan["start_hour"] <= int(f["timestamp"][11:13]) < plan["end_hour"]
            ]
            if len(frames) < plan["frames_per_weather"]:
                continue
            result.extend(
                {**f, "camera": "PUCPR", "role": "test", "slot_ids": None}
                for f in uniform(
                    sorted(frames, key=lambda f: f["timestamp"]), plan["frames_per_weather"]
                )
            )
            used.add(day)
            break
        else:
            raise ValueError("insufficient unused weekday frames for " + weather)
    return sorted(result, key=lambda f: f["timestamp"])


def freeze(w: Path) -> Path:
    plan_path = w / "applications/camera_pv/esp32_validation_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["fresh"]["variants"] != ["current", "bilinear1280"]:
        raise ValueError("unreviewed variants")
    comparison = Path(plan["source_comparison"])
    parent, _ = read_document(w, comparison, "protocol.json")
    previous, _ = read_document(w, comparison, "report.json")
    inputs, documents, excluded = {}, {}, set()
    paths = set()
    for pattern in (
        "camera_pv*/*/bank.json",
        "camera_pv*/*/manifest.json",
        "camera_pv*/*/protocol.json",
    ):
        paths.update((w / "artifacts").glob(pattern))
    paths.update((w / "data").glob("camera_pv*/*/manifest.json"))
    forbidden, frame_hashes = set(), set()

    def identities(value):
        if isinstance(value, dict):
            if "input_sha256" in value:
                forbidden.add(value["input_sha256"])
            if "camera" in value and "timestamp" in value and isinstance(value.get("image"), dict):
                if "sha256" in value["image"]:
                    frame_hashes.add(value["image"]["sha256"])
            for v in value.values():
                identities(v)
        elif isinstance(value, list):
            for v in value:
                identities(v)

    for i, path in enumerate(sorted(paths)):
        doc = json.loads(path.read_text(encoding="utf-8"))
        excluded |= referenced_days(doc)
        identities(doc)
        inputs[str(i)] = reference(w, path)
    for path in [
        w / previous["baseline_predictions"]["path"],
        *(w / comparison).glob("validation_*.json"),
        *(w / comparison).glob("test_*.json"),
    ]:
        path = w / path
        identities(json.loads(path.read_text(encoding="utf-8")))
        documents[path.name + str(len(documents))] = reference(w, path)
    catalog = json.loads((w / plan["catalog"]).read_text(encoding="utf-8"))
    frames = select(catalog, excluded, plan["fresh"])
    _, archive = verify_archive(w)
    if archive != catalog["archive"]:
        raise ValueError("catalog/archive identity changed")
    out = reserve(w, "camera_pv_esp32_fresh_protocol", False)
    code = []
    for path in [*sorted((w / "applications/camera_pv").glob("*.py")), plan_path]:
        dest = out / "sources" / path.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, dest)
        code.append(reference(w, dest))
    write_json(
        out / "forbidden.json",
        {"input_sha256": sorted(forbidden), "frame_sha256": sorted(frame_hashes)},
    )
    write_json(
        out / "protocol.json",
        {
            "plan": plan,
            "source_comparison": reference(w, w / comparison / "protocol.json"),
            "model": parent["model"],
            "graph": parent["graph"],
            "validation": parent["validation"],
            "threshold": parent["fixed_threshold"],
            "rule": parent["rule"],
            "archive": archive,
            "frames": frames,
            "catalog": reference(w, Path(plan["catalog"])),
            "excluded_prior_days": sorted(excluded),
            "prior_sources": inputs,
            "prior_predictions": documents,
            "code": code,
            "forbidden": reference(w, out / "forbidden.json"),
            "provenance": to_dict(capture_provenance(w)),
        },
    )
    close(out)
    print("FROZEN", out.relative_to(w), sorted({f["day"] for f in frames}), flush=True)
    return out


def run(w: Path, frozen: Path) -> Path:
    import numpy as np
    import torch
    from PIL import Image

    from applications.camera_pv.esp32_bias_guard import parameters_digest
    from applications.camera_pv.esp32_native_model import grid_digest

    started = time.monotonic()
    p, _ = read_document(w, frozen, "protocol.json")
    for ref in [p["model"], p["graph"], p["validation"], p["forbidden"], *p["code"]]:
        if reference(w, Path(ref["path"])) != ref:
            raise ValueError("frozen input changed")
    for ref in p["code"]:
        name = Path(ref["path"]).name
        path = w / "applications/camera_pv" / name
        if path.exists() and sha256_file(path) != ref["sha256"]:
            raise ValueError("live application differs from frozen code: " + name)
    resources = configure_cpu(p["plan"])
    raw_path = extract(w, p, frozen)
    raw, _ = read_document(w, raw_path, "manifest.json")
    val, _ = read_document(w, Path(p["validation"]["path"]).parent, "bank.json")
    nearest = calibration_map(val["rows"])
    smooth = geometry(val["rows"], (1280, 720))
    forbidden = json.loads((w / p["forbidden"]["path"]).read_text())
    forbidden_inputs, forbidden_frames = (
        set(forbidden["input_sha256"]),
        set(forbidden["frame_sha256"]),
    )
    lut = normalization_lut(-13)
    frames, targets, exclusions = {}, [], []

    def inputs(frame_key, slot):
        small, large = frames[frame_key]
        g = nearest[str(slot)]
        codes = [
            sample_roi(small, g["box"], g["mask"], lut),
            bilinear_roi(large, smooth[str(slot)], lut),
        ]
        values = [
            np.ascontiguousarray(c.astype(np.float32).transpose(2, 0, 1)[None])
            * np.float32(2.0**-13)
            for c in codes
        ]
        return values

    for f in raw["frames"]:
        if f["image"]["sha256"] in forbidden_frames:
            exclusions.append(
                {
                    "camera": f["camera"],
                    "timestamp": f["timestamp"],
                    "reason": "previous identical full frame",
                }
            )
            continue
        with Image.open(w / f["image"]["path"]) as image:
            if image.size != (1280, 720):
                raise ValueError("unexpected frame size")
            large = np.asarray(image.convert("RGB"))
            small = np.asarray(image.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR))
        key = f["camera"], f["timestamp"]
        frames[key] = rgb565(small), rgb565(large)
        labels = parse_annotation(w / f["annotation"]["path"], "PUCPR", None, allow_unlabeled=True)
        for slot, (label, _, _) in sorted(labels.items()):
            row = {
                "camera": "PUCPR",
                "timestamp": f["timestamp"],
                "slot_id": slot,
                "label": label,
                "role": "test",
                "weather": f["weather"],
            }
            if label is None or str(slot) not in nearest:
                exclusions.append({**row, "reason": "unlabeled or not in fixed calibration"})
                continue
            hashes = [hashlib.sha256(v.tobytes()).hexdigest() for v in inputs(key, slot)]
            if set(hashes) & forbidden_inputs:
                exclusions.append(
                    {
                        **row,
                        "input_sha256": hashes,
                        "reason": "prior exact input under at least one variant",
                    }
                )
                continue
            targets.append({**row, "paired_input_sha256": hashes})
    if not targets:
        raise ValueError("no independent paired targets remain")
    out = reserve(w, "camera_pv_esp32_fresh", False)
    write_json(
        out / "protocol.json",
        {
            "frozen": reference(w, w / frozen / "protocol.json"),
            "raw": reference(w, raw_path / "manifest.json"),
            "resources": resources,
            "device": to_dict(capture_device_profile()),
            "targets": targets,
            "exclusions": exclusions,
            "provenance": to_dict(
                capture_provenance(w, runtime_packages=("torch", "numpy", "Pillow"))
            ),
        },
    )
    print("STUDY", out.relative_to(w), "targets", len(targets), flush=True)
    sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
    with contextlib.redirect_stdout(io.StringIO()):
        from esp_ppq.api import load_native_graph
    graph = load_native_graph(str(w / p["graph"]["path"]))
    params, grids = parameters_digest(graph), grid_digest(graph)
    executor, metrics = native_executor(graph), {}
    for index, name in enumerate(p["plan"]["fresh"]["variants"]):
        rows = []
        for i, row in enumerate(targets):
            value = inputs((row["camera"], row["timestamp"]), row["slot_id"])[index]
            if hashlib.sha256(value.tobytes()).hexdigest() != row["paired_input_sha256"][index]:
                raise ValueError("prepared target changed")
            tick = time.perf_counter()
            with torch.inference_mode():
                logits = executor.forward(torch.from_numpy(value))[0].numpy().ravel().tolist()
            elapsed = time.perf_counter() - tick
            score = 1 / (1 + math.exp(logits[1] - logits[0]))
            rows.append(
                {
                    **row,
                    "input_sha256": row["paired_input_sha256"][index],
                    "logits": logits,
                    "argmax": int(logits[1] > logits[0]),
                    "free_score": score,
                    "cpu_reference_forward_s": elapsed,
                }
            )
            if (i + 1) % 200 == 0 or i + 1 == len(targets):
                print(
                    name,
                    i + 1,
                    "/",
                    len(targets),
                    "host_s",
                    round(time.monotonic() - started),
                    flush=True,
                )
        metrics[name] = summarize(rows, p["threshold"])
        write_json(out / (name + ".json"), {"rows": rows, "metrics": metrics[name]})
    if parameters_digest(graph) != params or grid_digest(graph) != grids:
        raise ValueError("parameters or quantization grids changed")
    report = {
        "metrics": metrics,
        "count_per_variant": len(targets),
        "frames": len(frames),
        "days": sorted({r["timestamp"][:10] for r in targets}),
        "passes": {
            n: {
                s: meets_rule(m["PUCPR"]["threshold"], p["rule"])
                for s, m in v["by_weather"].items()
            }
            for n, v in metrics.items()
        },
        "parameter_sha256": params,
        "grid_sha256": grids,
        "exclusions": exclusions,
        "threshold": p["threshold"],
        "host_wall_time_s": time.monotonic() - started,
        "energy_j": None,
        "energy_estimate_j": None,
        "hardware_time_s": None,
        "limits": "Same site/view, one weekday per weather, correlated frames. "
        "Earlier unused dates, "
        "not chronological future. No refit, automatic promotion or field guarantee.",
    }
    write_json(out / "report.json", report)
    close(out)
    print("COMPLETE", out.relative_to(w), json.dumps(metrics), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "freeze":
        freeze(workspace)
    else:
        run(workspace, args.protocol)
