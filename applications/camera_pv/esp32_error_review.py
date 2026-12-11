"""Read-only confidence/input review of the sealed light/motion diagnostic."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from applications.camera_pv.esp32_conditions import journals, transform
from applications.camera_pv.esp32_preprocessing import bilinear_roi, geometry
from applications.camera_pv.esp32_system import normalization_lut, rgb565
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json


def run(w: Path) -> Path:
    import hashlib

    import matplotlib
    import numpy as np
    from PIL import Image

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan_path = w / "applications/camera_pv/esp32_recovery_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    source = w / plan["source_conditions"]
    p, _ = read_document(w, source, "protocol.json")
    read_document(w, source, "report.json")
    raw, _ = read_document(w, Path(p["raw"]["path"]).parent, "manifest.json")
    val, _ = read_document(w, Path(p["validation"]["path"]).parent, "bank.json")
    frames = {(f["camera"], f["timestamp"]): f for f in raw["frames"]}
    gs, lut = geometry(val["rows"], (1280, 720)), normalization_lut(-13)
    selected, statistics = [], {}
    old, _ = read_document(
        w, Path(p["baselines"]["bilinear1280"]["path"]).parent, "bilinear1280.json"
    )
    for condition, name, size, journal in journals(w, source, p):
        if name != "bilinear1280":
            continue
        rows = journal.read()
        errors = [
            r
            for r in rows
            if r["label"] == 1 and r["free_score"] is not None and r["free_score"] >= p["threshold"]
        ]
        known = [r for r in rows if r["free_score"] is not None]
        correct = [r for r in known if int(r["free_score"] < p["threshold"]) == r["label"]]
        wrong = [r for r in known if int(r["free_score"] < p["threshold"]) != r["label"]]

        def percentiles(values):
            return (
                dict(
                    zip(
                        ("min", "median", "p90", "max"),
                        map(float, np.percentile(values, [0, 50, 90, 100])),
                    )
                )
                if values
                else None
            )

        statistics[condition["name"]] = {
            "false_free_count": len(errors),
            "false_free_scores": percentiles([r["free_score"] for r in errors]),
            "false_free_score_at_least_099": sum(r["free_score"] >= 0.99 for r in errors),
            "correct_decision_confidence": percentiles(
                [max(r["free_score"], 1 - r["free_score"]) for r in correct]
            ),
            "wrong_decision_confidence": percentiles(
                [max(r["free_score"], 1 - r["free_score"]) for r in wrong]
            ),
        }
        if condition["name"] in plan["diagnostics"]["conditions"] and errors:
            selected.append((condition, max(errors, key=lambda r: r["free_score"])))
    out = reserve(w, "camera_pv_esp32_error_review", False)
    shutil.copyfile(Path(__file__), out / "review_source.py")
    fig, axes = plt.subplots(len(selected), 3, figsize=(10, 2.4 * len(selected)), squeeze=False)
    examples = []
    for axes_row, (condition, row) in zip(axes, selected):
        f = frames[row["camera"], row["timestamp"]]
        path = w / f["image"]["path"]
        if reference(w, path) != f["image"]:
            raise ValueError("review frame changed")
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
        g = gs[str(row["slot_id"])]
        perturbed, _ = transform(pixels, condition)
        pictures = []
        for value in (pixels, perturbed):
            codes = bilinear_roi(rgb565(value), g, lut)
            normal = np.ascontiguousarray(
                codes.astype(np.float32).transpose(2, 0, 1)[None]
            ) * np.float32(2**-13)
            expected = old["rows"][row["index"]] if value is pixels else row
            if hashlib.sha256(normal.tobytes()).hexdigest() != expected["input_sha256"]:
                raise ValueError("review does not reproduce actual model input")
            decoded = np.stack(
                [np.searchsorted(lut[c], codes[..., c]) for c in range(3)], -1
            ).astype(np.uint8)
            pictures.append(decoded)
        x0, y0, x1, y1 = g["box"]
        context = pixels[max(0, y0 - 8) : min(720, y1 + 8), max(0, x0 - 8) : min(1280, x1 + 8)]
        for ax, picture in zip(axes_row, [context, *pictures]):
            ax.imshow(picture, interpolation="nearest")
            ax.axis("off")
        axes_row[0].set_title(
            f"{condition['name']} / slot{row['slot_id']}\n{row['timestamp']} / occupied", fontsize=9
        )
        axes_row[1].set_title(
            f"Actual clean input\np(free)={old['rows'][row['index']]['free_score']:.4f}", fontsize=9
        )
        axes_row[2].set_title(f"Actual stressed input\np(free)={row['free_score']:.4f}", fontsize=9)
        examples.append({"condition": condition, "row": row, "frame": f["image"], "box": g["box"]})
    fig.tight_layout()
    fig.savefig(out / "errors.png", dpi=160)
    plt.close(fig)
    write_json(
        out / "report.json",
        {
            "source": reference(w, source / "report.json"),
            "plan": plan,
            "statistics": statistics,
            "examples": examples,
            "training_images_added": 0,
            "limits": "Previously evaluated TEST diagnostic only; "
            "not training data or calibrated probability evidence.",
        },
    )
    (out / "report.md").write_text(
        "# Error/confidence review\n\nThe strongest low-contrast false-free score is "
        f"{statistics['low_contrast']['false_free_scores']['max']:.6f}; "
        f"{statistics['low_contrast']['false_free_score_at_least_099']}/67 errors "
        "score at least0.99.\n\n"
        "High softmax confidence is not a calibrated guarantee of being correct. "
        "Inspect exact clean/stressed inputs in errors.png. "
        "No diagnostic TEST image was added to training.\n",
        encoding="utf-8",
    )
    close(out)
    print("REVIEW", out.relative_to(w), flush=True)
    return out


if __name__ == "__main__":
    run(Path.cwd())
