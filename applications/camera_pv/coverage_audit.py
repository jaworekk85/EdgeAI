"""Baseline train/validation coverage and errors; no calibration/test inference."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.multiview import infer, load_data
from applications.camera_pv.roi_inputs import cache, require_same_targets
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance


def time_bucket(timestamp: str) -> str:
    hour = int(timestamp[11:13])
    return "early" if hour < 9 else "late" if hour >= 15 else "middle"


def intensity_stats(images, coverage) -> list[dict]:
    import numpy as np

    stats = []
    for start in range(0, len(images), 256):
        pixels = (images[start : start + 256].numpy() + 1) / 2
        valid = coverage[start : start + 256, 0].numpy() > 0.99
        gray = (
            pixels * np.array((0.299, 0.587, 0.114), dtype=np.float32)[None, :, None, None]
        ).sum(1)
        count = valid.sum((1, 2)).clip(1)
        mean = (gray * valid).sum((1, 2)) / count
        variance = (((gray - mean[:, None, None]) ** 2) * valid).sum((1, 2)) / count
        bright = ((gray > 0.85) & valid).sum((1, 2)) / count
        dark = ((gray < 0.15) & valid).sum((1, 2)) / count
        stats.extend(
            {
                "gray_mean": float(m),
                "gray_std": float(v**0.5),
                "bright_fraction": float(b),
                "dark_fraction": float(d),
            }
            for m, v, b, d in zip(mean, variance, bright, dark)
        )
    return stats


def summarize(rows: list[dict], threshold: float) -> dict:
    labels = [r["label"] for r in rows]
    return {
        "count": len(rows),
        "free": labels.count(0),
        "occupied": labels.count(1),
        "argmax": occupancy_metrics(labels, [r["argmax"] for r in rows]),
        "threshold": occupancy_metrics(
            labels, [0 if r["free_score"] >= threshold else 1 for r in rows]
        ),
        "weather": dict(Counter(r["weather"] for r in rows)),
        "time_bucket": dict(Counter(r["time_bucket"] for r in rows)),
        "occupied_sunny_edges": sum(
            r["label"] == 1 and r["weather"] == "Sunny" and r["time_bucket"] != "middle"
            for r in rows
        ),
        "occupied_high_brightness": sum(
            r["label"] == 1 and r["bright_fraction"] >= 0.25 for r in rows
        ),
        "occupied_low_mean": sum(r["label"] == 1 and r["gray_mean"] < 0.25 for r in rows),
        "mean_gray": sum(r["gray_mean"] for r in rows) / len(rows),
    }


def run(workspace: Path, data_path: Path, trained_path: Path, decision_path: Path) -> Path:
    import torch

    torch.set_num_threads(1)
    data, private = load_data(workspace, data_path)
    trained, trained_private = read_document(workspace, trained_path, "trained.json")
    decision, decision_private = read_document(workspace, decision_path, "decision.json")
    private |= trained_private or decision_private
    source = reference(workspace, data_path / "manifest.json", private=private)
    if (
        trained["data"] != source
        or decision["data"] != source
        or decision["onnx_sha256"] != trained["onnx"]["sha256"]
    ):
        raise ValueError("coverage model/decision/source mismatch")
    output = reserve(workspace, "camera_pv_coverage", private)
    rows, excluded = [], {}
    frames = {(f["camera"], f["timestamp"]): f for f in data["frames"]}
    for role in ("train", "validation"):
        tensors = cache(workspace, data, role, 0.0, private=private)
        require_same_targets(trained["selection_inputs"][role], tensors[3], exact_inputs=True)
        predictions = infer(workspace, trained["onnx"], tensors, private=private)
        stats = intensity_stats(tensors[0], tensors[4])
        for prediction, stat in zip(predictions, stats):
            frame = frames[prediction["camera"], prediction["timestamp"]]
            rows.append(
                {
                    **prediction,
                    **stat,
                    "role": role,
                    "weather": frame["weather"],
                    "time_bucket": time_bucket(prediction["timestamp"]),
                }
            )
        excluded[role] = tensors[5]
        del tensors
    groups = defaultdict(list)
    for r in rows:
        groups[(r["role"], r["camera"], r["slot_id"])].append(r)
    summaries = [
        {
            "role": role,
            "camera": camera,
            "slot_id": slot,
            **summarize(values, decision["threshold"]),
        }
        for (role, camera, slot), values in sorted(groups.items())
    ]
    totals = {
        role: {
            camera: summarize(
                [r for r in rows if r["role"] == role and r["camera"] == camera],
                decision["threshold"],
            )
            for camera in sorted({r["camera"] for r in rows})
        }
        for role in ("train", "validation")
    }
    write_json(
        output / "audit.json",
        {
            "data": source,
            "trained": reference(workspace, trained_path / "trained.json", private=private),
            "decision": reference(workspace, decision_path / "decision.json", private=private),
            "threshold": decision["threshold"],
            "rows": rows,
            "groups": summaries,
            "totals": totals,
            "excluded": excluded,
            "scope": "Baseline inference on original train/validation only. "
            "Post-training diagnostics, not independent performance. "
            "No calibration/test inference. Filename-hour buckets have no asserted timezone. "
            "Image intensity is not measured weather "
            "or physical illuminance. Slot/view focus is informed by prior explored test failures.",
            "code": [
                reference(workspace, Path(p))
                for p in (
                    "applications/camera_pv/coverage_audit.py",
                    "applications/camera_pv/roi_inputs.py",
                    "applications/camera_pv/multiview.py",
                )
            ],
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "numpy", "Pillow", "onnxruntime")
            ),
        },
    )
    lines = [
        "# Baseline train/validation coverage",
        "",
        "Image-intensity proxies and dataset-clock buckets, not measured illumination. "
        "Training/validation diagnostics only; no test or threshold fitting.",
        "",
        "| Role | Camera | Slot | Free | Occupied | Occupied sunny edges | "
        "Occupied bright | Argmax false free | Threshold false free |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in summaries:
        lines.append(
            f"| {g['role']} | {g['camera']} | {g['slot_id']} | {g['free']} | "
            f"{g['occupied']} | {g['occupied_sunny_edges']} | {g['occupied_high_brightness']} | "
            f"{g['argmax']['false_free_count']} | {g['threshold']['false_free_count']} |"
        )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join((*lines, "")))
    finish(output, ("audit.json", "report.md"))
    print(
        "Per-camera totals:",
        {
            role: {
                c: (s["count"], s["argmax"]["accuracy"], s["threshold"]["false_free_count"])
                for c, s in cameras.items()
            }
            for role, cameras in totals.items()
        },
        flush=True,
    )
    for g in summaries:
        if (g["camera"] == "UFPR05" and g["slot_id"] in (38, 39, 40)) or (
            g["camera"] == "UFPR04" and g["slot_id"] == 28
        ):
            print(
                {
                    k: g[k]
                    for k in (
                        "role",
                        "camera",
                        "slot_id",
                        "free",
                        "occupied",
                        "occupied_sunny_edges",
                        "occupied_high_brightness",
                    )
                },
                "false-free:",
                g["argmax"]["false_free_count"],
                g["threshold"]["false_free_count"],
                flush=True,
            )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("artifacts/camera_pv_multiview_data/20261207T004415014952Z_a55edae051"),
    )
    parser.add_argument(
        "--trained",
        type=Path,
        default=Path("artifacts/camera_pv_multiview/20261207T004443421185Z_49c705dc9a"),
    )
    parser.add_argument(
        "--decision",
        type=Path,
        default=Path("artifacts/camera_pv_multiview_decision/20261207T005459486525Z_17c1ad8c68"),
    )
    args = parser.parse_args()
    print(
        run(Path.cwd(), args.data, args.trained, args.decision).relative_to(Path.cwd()).as_posix(),
        flush=True,
    )
