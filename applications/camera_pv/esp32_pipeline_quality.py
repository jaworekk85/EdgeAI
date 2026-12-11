"""One fixed-camera preprocessing replay, unchanged model/cut and retrospective TEST."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
from pathlib import Path

from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import normalization_lut, rgb565, sample_roi
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import grouped_metrics, meets_rule
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def calibration_map(rows: list[dict], original_size=(1280, 720)) -> dict:
    import numpy as np
    from PIL import Image, ImageDraw

    result = {}
    for row in rows:
        key = str(row["slot_id"])
        if key in result:
            continue
        sx, sy = 640 / original_size[0], 360 / original_size[1]
        polygon = [(round(x * sx), round(y * sy)) for x, y in row["polygon"]]
        xs, ys = zip(*polygon)
        box = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
        frame = Image.new("L", (640, 360))
        ImageDraw.Draw(frame).polygon(polygon, fill=1)
        xx = box[0] + (2 * np.arange(96) + 1) * (box[2] - box[0]) // 192
        yy = box[1] + (2 * np.arange(96) + 1) * (box[3] - box[1]) // 192
        result[key] = {
            "box": box,
            "polygon": polygon,
            "mask": np.asarray(frame)[yy[:, None], xx[None, :]],
            "source_timestamp": row["timestamp"],
            "role": row["role"],
        }
    if any(v["role"] != "validation" for v in result.values()):
        raise ValueError("calibration geometry must come from VAL only")
    return result


def run(workspace: Path) -> Path:
    import numpy as np
    import torch
    from PIL import Image

    from applications.camera_pv.esp32_bias_guard import parameters_digest
    from applications.camera_pv.esp32_native_model import grid_digest

    w = workspace.resolve()
    plan_path = Path("applications/camera_pv/esp32_followup_plan.json")
    plan = json.loads((w / plan_path).read_text())
    system, _ = read_document(w, Path(plan["source_system"]), "protocol.json")
    parent, _ = read_document(w, Path(system["plan"]["source"]), "protocol.json")
    val, _ = read_document(w, Path(parent["validation_bank"]["path"]).parent, "bank.json")
    qat_path = Path("artifacts/camera_pv_esp32_int16_qat/20261209T114641365936Z_2fbb49390e")
    selected, _ = read_document(w, qat_path, "selected.json")
    qat_protocol, _ = read_document(
        w,
        Path("artifacts/camera_pv_esp32_int16_qat_protocol/20261209T114628431486Z_981d53c788"),
        "protocol.json",
    )
    bank, _ = read_document(w, Path(qat_protocol["inputs"]["test"]["path"]).parent, "bank.json")
    raw_path = Path(bank["inputs"]["raw"]["path"]).parent
    raw, _ = read_document(w, raw_path, "manifest.json")
    frames = {(f["camera"], f["timestamp"]): f for f in raw["frames"]}
    assert len(bank["rows"]) == plan["quality"]["expected_test_count"]
    out = reserve(w, "camera_pv_esp32_pipeline_quality", False)
    (out / "sources").mkdir()
    code = []
    for path in [
        Path(__file__),
        w / plan_path,
        w / "applications/camera_pv/esp32_system.py",
        w / "applications/camera_pv/esp32_reference.py",
    ]:
        dest = out / "sources" / path.name
        shutil.copyfile(path, dest)
        code.append(reference(w, dest))
    geometries = calibration_map(val["rows"])
    assert {str(r["slot_id"]) for r in bank["rows"]} <= set(geometries)
    write_json(
        out / "calibration.json",
        {key: {k: v for k, v in data.items() if k != "mask"} for key, data in geometries.items()},
    )
    write_json(
        out / "protocol.json",
        {
            "plan": plan,
            "code": code,
            "fixed_cut": parent["threshold"],
            "graph": selected["native_graph"],
            "model": system["model"],
            "calibration": reference(w, out / "calibration.json"),
            "validation": parent["validation_bank"],
            "test": qat_protocol["inputs"]["test"],
            "raw": reference(w, raw_path / "manifest.json"),
            "seed": None,
            "provenance": to_dict(capture_provenance(w, runtime_packages=("torch", "Pillow"))),
        },
    )
    sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
    with contextlib.redirect_stdout(io.StringIO()):
        from esp_ppq.api import load_native_graph
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    graph = load_native_graph(str(w / selected["native_graph"]["path"]))
    parameters, grids = parameters_digest(graph), grid_digest(graph)
    executor, lut = native_executor(graph), normalization_lut(parent["input_exponent"])
    predictions, cache, source_frames = [], {}, {}
    for i, row in enumerate(bank["rows"]):
        key = row["camera"], row["timestamp"]
        frame = frames[key]
        assert frame["role"] == "test"
        if key not in cache:
            path = w / frame["image"]["path"]
            assert sha256_file(path) == frame["image"]["sha256"]
            with Image.open(path) as image:
                assert image.size == (1280, 720)
                pixels = np.asarray(
                    image.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR)
                )
            cache.clear()
            cache[key] = rgb565(pixels)
            source_frames["|".join(key)] = frame["image"]
        geometry = geometries[str(row["slot_id"])]
        codes = sample_roi(cache[key], geometry["box"], geometry["mask"], lut)
        value = torch.from_numpy(codes.astype(np.float32).transpose(2, 0, 1)[None])
        value *= 2.0 ** parent["input_exponent"]
        with torch.inference_mode():
            logits = executor.forward(value)[0].numpy().ravel().tolist()
        score = 1 / (1 + math.exp(logits[1] - logits[0]))
        predictions.append(
            {
                **row,
                "parent_input_sha256": row["input_sha256"],
                "input_sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
                "deployed_box": geometry["box"],
                "logits": logits,
                "argmax": int(logits[1] > logits[0]),
                "free_score": score,
                "weather": frame["weather"],
            }
        )
        if (i + 1) % 500 == 0:
            print("Quality", i + 1, "/", len(bank["rows"]), flush=True)
    assert parameters_digest(graph) == parameters and grid_digest(graph) == grids
    old, _ = read_document(w, Path(plan["source_reference"]), "predictions.json")
    assert len(old["test"]) == len(predictions)
    for a, b in zip(old["test"], predictions):
        assert all(a[k] == b[k] for k in ("camera", "timestamp", "slot_id", "label"))
    cut = parent["threshold"]
    metrics = {
        "pooled": grouped_metrics(predictions, cut),
        "by_weather": {
            s: grouped_metrics([r for r in predictions if r["weather"] == s], cut)
            for s in ("Sunny", "Cloudy", "Rainy")
        },
        "by_day": {
            s: grouped_metrics([r for r in predictions if r["timestamp"][:10] == s], cut)
            for s in sorted({r["timestamp"][:10] for r in predictions})
        },
    }
    write_json(out / "predictions.json", {"test": predictions})
    write_json(
        out / "errors.json",
        {"threshold_errors": [r for r in predictions if int(r["free_score"] < cut) != r["label"]]},
    )
    report = {
        "metrics": metrics,
        "baseline": grouped_metrics(old["test"], cut),
        "count": len(predictions),
        "frames": len(source_frames),
        "exclusions_added": [],
        "argmax_changes": sum(a["argmax"] != b["argmax"] for a, b in zip(old["test"], predictions)),
        "fixed_cut_changes": sum(
            (a["free_score"] >= cut) != (b["free_score"] >= cut)
            for a, b in zip(old["test"], predictions)
        ),
        "passes": {
            s: meets_rule(m["PUCPR"]["threshold"], qat_protocol["rule"])
            for s, m in metrics["by_weather"].items()
        },
        "parameter_sha256": parameters,
        "grid_sha256": grids,
        "fixed_threshold": cut,
        "source_frames": source_frames,
        "no_training": True,
        "no_threshold_fitting": True,
        "retrospective_test_reuse": True,
        "execution": "CPU native reference; full-dataset firmware arithmetic not emulated",
        "energy_j": None,
        "energy_estimate_j": None,
        "hardware_time_s": None,
    }
    write_json(out / "report.json", report)
    close(out)
    print(out.relative_to(w), flush=True)
    print(json.dumps({"pooled": metrics["pooled"], "passes": report["passes"]}), flush=True)
    return out


if __name__ == "__main__":
    run(Path.cwd())
