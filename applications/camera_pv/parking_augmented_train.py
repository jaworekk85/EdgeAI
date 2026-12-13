"""Bounded broader TRAIN augmentation, immutable epochs and validation-only selection."""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.esp32_checkpoints import pause_requested, worker
from applications.camera_pv.improvement import finish, read_document, reference
from applications.camera_pv.segmentation_finetune import Paused, environment
from applications.camera_pv.train import write_json
from edge_ai.utils.provenance import capture_provenance


def photometry(images):
    """Only RGB values change; geometry and target masks are untouched."""
    import torch
    import torch.nn.functional as functional

    b, _, h, w = images.shape
    random_values = torch.rand((b, 7, 1, 1), device=images.device)
    mean = images.mean(dim=(2, 3), keepdim=True)
    contrasted = (images - mean) * (0.7 + 0.6 * random_values[:, 0:1]) + mean
    gamma = 0.75 + 0.6 * random_values[:, 1:2]
    adjusted = contrasted.clamp(0, 1).pow(gamma) * (0.75 + 0.5 * random_values[:, 2:3])
    ramp = torch.linspace(0, 1, w, device=images.device).view(1, 1, 1, w)
    ramp = torch.where(random_values[:, 3:4] < 0.5, ramp, 1 - ramp)
    adjusted = adjusted * (1 - 0.25 * random_values[:, 4:5] * ramp)
    adjusted = adjusted + torch.randn_like(adjusted) * 0.015 * random_values[:, 5:6]
    blurred = functional.avg_pool2d(adjusted, 3, stride=1, padding=1, count_include_pad=False)
    adjusted = torch.where(random_values[:, 6:7] < 0.15, blurred, adjusted)
    enabled = torch.rand((b, 1, 1, 1), device=images.device) < 0.7
    return torch.where(enabled, adjusted.clamp(0, 1), images)


def trainer_class():
    from ultralytics.models.yolo.segment import SegmentationTrainer

    class AugmentedTrainer(SegmentationTrainer):
        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            batch["img"] = photometry(batch["img"])
            return batch

    return AugmentedTrainer


def train(w, prepared):
    environment(w)
    os.environ["MPLCONFIGDIR"] = str(w / "artifacts/camera_pv_segmentation_runtime/matplotlib")
    import numpy as np
    import torch

    from ultralytics import YOLO

    p, _ = read_document(w, prepared, "protocol.json")

    def verify():
        refs = [*p["inputs"], *p["code"], p["weights"], p["data"]]
        refs += [r[k] for r in p["tiles"] for k in ("image", "label")]
        refs += [f[k] for f in p["frames"] for k in ("image", "slot_xml") if k in f]
        for r in refs:
            if reference(w, Path(r["path"])) != r:
                raise ValueError("frozen augmented-training input/code changed")

    verify()
    result = w / "results/camera_pv_parking_augmented" / prepared.name
    result.mkdir(parents=True, exist_ok=True)
    print("TRAINING", result, flush=True)
    with worker(result) as (session, control):
        epochs = sorted(result.glob("epoch_*/complete.json"))
        resume_state = None
        if epochs:
            last = epochs[-1].parent
            read_document(w, last, "metrics.json")
            model = YOLO(str(last / "resume.pt"))
            resume_state = torch.load(
                last / "full_state.pt", map_location="cpu", weights_only=False
            )
        else:
            baseline = YOLO(str(w / p["weights"]["path"]))
            val = baseline.val(
                data=str(w / p["data"]["path"]),
                imgsz=320,
                batch=4,
                device="cpu",
                workers=0,
                plots=False,
                project=str(Path(p["work"]) / "initial_val"),
                name="run",
            )
            write_json(
                result / "baseline.json", {"val_map": float(val.seg.map), "weights": p["weights"]}
            )
            del baseline
            model = YOLO(str(w / p["weights"]["path"]))

        def restore(t):
            if resume_state is not None:
                t.model.load_state_dict(resume_state["model"])
                t.optimizer.load_state_dict(resume_state["optimizer"])
                t.ema.ema.load_state_dict(resume_state["ema"])
                random.setstate(resume_state["random"])
                np.random.set_state(resume_state["numpy"])
                torch.set_rng_state(resume_state["torch"])

        def save(t):
            verify()
            path = result / f"epoch_{t.epoch:03d}_{uuid4().hex}"
            path.mkdir()
            shutil.copyfile(t.last, path / "resume.pt")
            torch.save(
                {
                    "model": t.model.state_dict(),
                    "optimizer": t.optimizer.state_dict(),
                    "ema": t.ema.ema.state_dict(),
                    "scheduler": t.scheduler.state_dict(),
                    "random": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                },
                path / "full_state.pt",
            )
            write_json(
                path / "metrics.json",
                {
                    "epoch": t.epoch,
                    "metrics": {k: float(v) for k, v in t.metrics.items()},
                    "protocol": reference(w, prepared / "protocol.json"),
                },
            )
            finish(path, ("resume.pt", "full_state.pt", "metrics.json"))
            print(
                f"SEALED EPOCH {t.epoch + 1}/{p['training']['epochs']} "
                f"mask-map={t.metrics['metrics/mAP50-95(M)']}",
                flush=True,
            )
            if pause_requested(control, session):
                raise Paused()

        model.add_callback("on_train_start", restore)
        model.add_callback("on_model_save", save)
        args = {
            **p["training"],
            "data": str(w / p["data"]["path"]),
            "project": str(Path(p["work"]) / "trainer"),
            "name": "fit",
            "exist_ok": True,
            "resume": bool(epochs),
        }
        try:
            model.train(trainer=trainer_class(), **args)
        except Paused:
            print("PAUSED at sealed epoch", flush=True)
            return result
        records = [
            (f.parent, read_document(w, f.parent, "metrics.json")[0])
            for f in sorted(result.glob("epoch_*/complete.json"))
        ]
        selected_path, selected = max(
            records, key=lambda r: (r[1]["metrics"]["metrics/mAP50-95(M)"], -r[1]["epoch"])
        )
        initial = json.loads((result / "baseline.json").read_text())
        new = selected["metrics"]["metrics/mAP50-95(M)"] > initial["val_map"]
        weights = reference(w, selected_path / "resume.pt") if new else p["weights"]
        write_json(
            result / "selection.json",
            {
                "weights": weights,
                "new_weights_selected": new,
                "baseline_val_map": initial["val_map"],
                "selected": selected,
                "epochs": [r for _, r in records],
                "protocol": reference(w, prepared / "protocol.json"),
                "provenance": capture_provenance(w),
            },
        )
        verify()
        finish(result, ("baseline.json", "selection.json"))
    print("SELECTED", result, flush=True)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    a = parser.parse_args()
    train(Path.cwd().resolve(), a.prepared)
