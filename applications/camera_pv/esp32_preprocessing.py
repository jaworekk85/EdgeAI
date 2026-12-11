"""Bounded CPU input-preparation comparison; no training or threshold fitting."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import time
from pathlib import Path

from applications.camera_pv.esp32_pipeline_quality import calibration_map
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import expand565, normalization_lut, rgb565, sample_roi
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import grouped_metrics, meets_rule
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict

VARIANTS = (("current", (640, 360)), ("bilinear640", (640, 360)), ("bilinear1280", (1280, 720)))


def geometry(rows: list[dict], size: tuple[int, int]) -> dict:
    """Use first VAL polygon per slot; preserve the previous baseline rasterization."""
    from PIL import Image, ImageDraw

    if size not in ((640, 360), (1280, 720)):
        raise ValueError("unreviewed frame size")
    if any(row["role"] != "validation" for row in rows):
        raise ValueError("VAL-only calibration required")
    result = {}
    for row in rows:
        key = str(row["slot_id"])
        if key in result:
            continue
        points = [(round(x * size[0] / 1280), round(y * size[1] / 720)) for x, y in row["polygon"]]
        xs, ys = zip(*points)
        box = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
            raise ValueError("calibrated ROI outside frame")
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).polygon(points, fill=1)
        result[key] = {
            "box": box,
            "polygon": points,
            "mask": mask,
            "source_timestamp": row["timestamp"],
            "role": row["role"],
        }
    return result


def bilinear_roi(packed, calibrated: dict, lut):
    """RGB565 expansion, black polygon exterior, PIL bilinear resize, then INT16 LUT."""
    import numpy as np
    from PIL import Image

    box = calibrated["box"]
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= packed.shape[1] and 0 <= y0 < y1 <= packed.shape[0]):
        raise ValueError("ROI outside frame")
    pixels = expand565(packed[y0:y1, x0:x1]).copy()
    pixels[np.asarray(calibrated["mask"].crop(box)) == 0] = 0
    pixels = np.asarray(Image.fromarray(pixels).resize((96, 96), Image.Resampling.BILINEAR))
    return np.stack([lut[c, pixels[..., c]] for c in range(3)], -1).astype("<i2")


def summarize(rows: list[dict], cut: float) -> dict:
    return {
        "pooled": grouped_metrics(rows, cut),
        "by_weather": {
            key: grouped_metrics([r for r in rows if r["weather"] == key], cut)
            for key in sorted({r["weather"] for r in rows})
        },
        "by_day": {
            key: grouped_metrics([r for r in rows if r["timestamp"][:10] == key], cut)
            for key in sorted({r["timestamp"][:10] for r in rows})
        },
    }


def nominate(metrics: dict, rule: dict) -> str | None:
    eligible = []
    for index, (name, _) in enumerate(VARIANTS):
        pooled = metrics[name]["pooled"]["PUCPR"]["threshold"]
        if meets_rule(pooled, rule):
            eligible.append(
                (pooled["error_fraction_among_predicted_free"], -pooled["recall_free"], index, name)
            )
    return min(eligible)[-1] if eligible else None


def identity(row: dict) -> tuple:
    return tuple(row[k] for k in ("camera", "timestamp", "slot_id", "label"))


def run(workspace: Path) -> Path:
    import numpy as np
    import torch
    from PIL import Image

    from applications.camera_pv.esp32_bias_guard import parameters_digest
    from applications.camera_pv.esp32_native_model import grid_digest

    started = time.monotonic()
    w = workspace.resolve()
    plan_path = w / "applications/camera_pv/esp32_preprocessing_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["status"] != "user_authorized_2026-12-10" or plan["cpu_threads"] != 2:
        raise ValueError("outside approved execution scope")
    expected = [(n, list(s)) for n, s in VARIANTS]
    if [(v["name"], v["frame_size"]) for v in plan["variants"]] != expected:
        raise ValueError("unreviewed variants")
    source = Path(plan["source_quality"])
    baseline, _ = read_document(w, source, "protocol.json")
    for ref in [baseline["graph"], baseline["model"], *baseline["code"]]:
        if reference(w, Path(ref["path"])) != ref:
            raise ValueError("baseline provenance changed")
    for filename in ("esp32_system.py", "esp32_reference.py", "esp32_pipeline_quality.py"):
        old = next(r for r in baseline["code"] if Path(r["path"]).name == filename)
        if sha256_file(w / "applications/camera_pv" / filename) != old["sha256"]:
            raise ValueError("baseline implementation changed")
    val, _ = read_document(w, Path(baseline["validation"]["path"]).parent, "bank.json")
    val_raw, _ = read_document(w, Path(val["inputs"]["raw"]["path"]).parent, "manifest.json")
    original, _ = read_document(
        w,
        Path("artifacts/camera_pv_esp32_int16_qat_protocol/20261209T114628431486Z_981d53c788"),
        "protocol.json",
    )
    if len(val["rows"]) != 399 or {r["role"] for r in val["rows"]} != {"validation"}:
        raise ValueError("unexpected VAL population")
    cut, rule = baseline["fixed_cut"], original["rule"]
    calibrations = {size: geometry(val["rows"], size) for _, size in VARIANTS}
    nearest = calibration_map(val["rows"])
    old_cal, _ = read_document(w, source, "calibration.json")
    serial_cal = {
        key: {k: v for k, v in data.items() if k != "mask"} for key, data in nearest.items()
    }
    if json.loads(json.dumps(serial_cal)) != old_cal or len(nearest) != 100:
        raise ValueError("fixed calibration differs from baseline")
    out = reserve(w, "camera_pv_esp32_preprocessing", False)
    print("STUDY", out.relative_to(w), flush=True)
    sources = []
    for path in [
        *sorted((w / "applications/camera_pv").glob("*.py")),
        *sorted((w / "src/edge_ai").rglob("*.py")),
        plan_path,
    ]:
        target = out / "sources" / path.relative_to(w)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        sources.append(reference(w, target))
    write_json(
        out / "calibration.json",
        {
            str(size): {key: {k: v for k, v in g.items() if k != "mask"} for key, g in gs.items()}
            for size, gs in calibrations.items()
        },
    )
    write_json(
        out / "protocol.json",
        {
            "plan": plan,
            "code": sources,
            "baseline": reference(w, w / source / "protocol.json"),
            "model": baseline["model"],
            "graph": baseline["graph"],
            "validation": baseline["validation"],
            "validation_raw": val["inputs"]["raw"],
            "test": baseline["test"],
            "test_raw": baseline["raw"],
            "fixed_threshold": cut,
            "rule": rule,
            "seed": None,
            "input_exponent": -13,
            "output_exponent": -10,
            "preparation": "PIL RGB bilinear full-frame resize; RGB565 truncation/bit replication; "
            "VAL-only integer polygon and inclusive bounding box; "
            "nearest center sampling or black-mask-before-PIL-BILINEAR96; fixed LUT",
            "calibration": reference(w, out / "calibration.json"),
            "device": to_dict(capture_device_profile()),
            "provenance": to_dict(
                capture_provenance(w, runtime_packages=("torch", "numpy", "Pillow"))
            ),
            "energy_j": None,
            "energy_estimate_j": None,
            "hardware_time_s": None,
            "limits": "CPU reference only. TEST repeatedly reused, descriptive comparison. "
            "1280 sensor capture/MCU kernel/RAM/energy not verified. No training/deployment.",
        },
    )
    sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
    with contextlib.redirect_stdout(io.StringIO()):
        from esp_ppq.api import load_native_graph
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    graph = load_native_graph(str(w / baseline["graph"]["path"]))
    parameters, grids = parameters_digest(graph), grid_digest(graph)
    executor, lut = native_executor(graph), normalization_lut(-13)
    source_frames, input_bindings = {}, []

    def replay(bank: dict, raw: dict, name: str, size: tuple[int, int], role: str) -> list[dict]:
        frames = {(f["camera"], f["timestamp"]): f for f in raw["frames"]}
        rows, cache = [], {}
        for i, row in enumerate(bank["rows"]):
            key = row["camera"], row["timestamp"]
            frame = frames[key]
            if frame["role"] != role or row["role"] != role:
                raise ValueError("split identity mismatch")
            if key not in cache:
                path = w / frame["image"]["path"]
                if sha256_file(path) != frame["image"]["sha256"]:
                    raise ValueError("source frame changed")
                with Image.open(path) as image:
                    if image.size != (1280, 720):
                        raise ValueError("unexpected source resolution")
                    pixels = np.asarray(
                        image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                    )
                cache.clear()
                cache[key] = rgb565(pixels)
                source_frames["|".join(key)] = frame["image"]
            calibrated = calibrations[size][str(row["slot_id"])]
            if name == "current":
                g = nearest[str(row["slot_id"])]
                codes = sample_roi(cache[key], g["box"], g["mask"], lut)
            else:
                codes = bilinear_roi(cache[key], calibrated, lut)
            value = torch.from_numpy(codes.astype(np.float32).transpose(2, 0, 1)[None])
            value *= 2.0**-13
            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = executor.forward(value)[0].numpy().ravel().tolist()
            elapsed = time.perf_counter() - t0
            score = 1 / (1 + math.exp(logits[1] - logits[0]))
            rows.append(
                {
                    **row,
                    "parent_input_sha256": row["input_sha256"],
                    "input_sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
                    "deployed_box": calibrated["box"],
                    "logits": logits,
                    "argmax": int(logits[1] > logits[0]),
                    "free_score": score,
                    "weather": frame["weather"],
                    "cpu_reference_forward_s": elapsed,
                }
            )
            if (i + 1) % 100 == 0 or i + 1 == len(bank["rows"]):
                print(
                    role,
                    name,
                    i + 1,
                    "/",
                    len(bank["rows"]),
                    "host_elapsed_s",
                    round(time.monotonic() - started),
                    flush=True,
                )
        if parameters_digest(graph) != parameters or grid_digest(graph) != grids:
            raise ValueError("model parameters/grids changed")
        return rows

    validation, metrics = {}, {}
    for name, size in VARIANTS:
        rows = replay(val, val_raw, name, size, "validation")
        validation[name], metrics[name] = rows, summarize(rows, cut)
        write_json(out / f"validation_{name}.json", {"rows": rows, "metrics": metrics[name]})
    nomination = nominate(metrics, rule)
    write_json(
        out / "validation_nomination.json",
        {
            "candidate": nomination,
            "metrics": metrics,
            "rule": plan["validation_nomination"],
            "made_before_loading_test_predictions": True,
        },
    )
    print("VAL nomination", nomination, flush=True)
    test, _ = read_document(w, Path(baseline["test"]["path"]).parent, "bank.json")
    test_raw, _ = read_document(w, Path(baseline["raw"]["path"]).parent, "manifest.json")
    old, _ = read_document(w, source, "predictions.json")
    if len(test["rows"]) != 6017 or [identity(r) for r in test["rows"]] != [
        identity(r) for r in old["test"]
    ]:
        raise ValueError("frozen TEST population mismatch")
    # Verify inputs/logits at spread-out sites before reusing the sealed baseline.
    indices = [0, len(test["rows"]) // 2, len(test["rows"]) - 1]
    probes = replay(
        {"rows": [test["rows"][i] for i in indices]}, test_raw, "current", (640, 360), "test"
    )
    for index, probe in zip(indices, probes):
        for key in ("input_sha256", "logits", "free_score", "deployed_box"):
            if probe[key] != old["test"][index][key]:
                raise ValueError("baseline replay mismatch: " + key)
    all_test = {"current": old["test"]}
    for name, size in VARIANTS[1:]:
        rows = replay(test, test_raw, name, size, "test")
        if [identity(r) for r in rows] != [identity(r) for r in old["test"]]:
            raise ValueError("paired comparison mismatch")
        all_test[name] = rows
        write_json(out / f"test_{name}.json", {"rows": rows, "metrics": summarize(rows, cut)})
    for name, rows in all_test.items():
        input_bindings.append(
            {
                "variant": name,
                "count": len(rows),
                "inputs_sha256": hashlib.sha256(
                    "".join(r["input_sha256"] for r in rows).encode()
                ).hexdigest(),
            }
        )
    report = {
        "validation_candidate": nomination,
        "validation": metrics,
        "test": {name: summarize(rows, cut) for name, rows in all_test.items()},
        "baseline_predictions": reference(w, w / source / "predictions.json"),
        "baseline_probe_indices": indices,
        "baseline_probes_exact": True,
        "test_count_per_variant": 6017,
        "validation_count_per_variant": 399,
        "exclusions_added": [],
        "parameter_sha256": parameters,
        "grid_sha256": grids,
        "source_frames": source_frames,
        "input_bindings": input_bindings,
        "no_training": True,
        "no_threshold_fitting": True,
        "no_deployment": True,
        "retrospective_test_reuse": True,
        "host_wall_time_s": time.monotonic() - started,
        "energy_j": None,
        "energy_estimate_j": None,
        "hardware_time_s": None,
    }
    write_json(out / "report.json", report)
    lines = [
        "# CPU image preparation comparison",
        "",
        f"VAL nominee: {nomination}.",
        "",
        "Same model and fixed threshold; repeatedly reused TEST, descriptive only.",
        "",
        "| Variant | Argmax accuracy | False free / predicted free | Free recall |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, summary in report["test"].items():
        values = summary["pooled"]["PUCPR"]
        arg, gate = values["argmax"], values["threshold"]
        matrix = gate["confusion_true_rows_predicted_columns"]
        lines.append(
            f"| {name} | {arg['accuracy']:.4%} | "
            f"{matrix[1][0]}/{matrix[0][0] + matrix[1][0]} | "
            f"{gate['recall_free']:.4%} |"
        )
    lines += [
        "",
        "1280 acquisition, bilinear MCU implementation, RAM and energy remain unverified.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(out)
    print("COMPLETE", out.relative_to(w), flush=True)
    print("\n".join(lines), flush=True)
    return out


if __name__ == "__main__":
    run(Path.cwd())
