"""Frozen TRAIN/VAL image preparation for one full-INT16 robustness continuation."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from datetime import date
from pathlib import Path

from applications.camera_pv.esp32_conditions import transform, usable
from applications.camera_pv.esp32_fresh import referenced_days
from applications.camera_pv.esp32_preprocessing import bilinear_roi, geometry
from applications.camera_pv.esp32_system import normalization_lut, rgb565
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.official_data import eligible_days
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
from edge_ai.devices.profile import package_versions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict

PACKAGES = ("torch", "numpy", "Pillow", "opencv-python-headless")


def augmentation(seed: int, epoch: int, index: int) -> dict:
    rng = random.Random(f"{seed}/{epoch}/{index}")
    mode = "clean" if rng.random() < 0.25 else rng.choice(("photo", "motion", "combined"))
    photo, motion = mode in ("photo", "combined"), mode in ("motion", "combined")
    return {
        "mode": mode,
        "brightness": rng.uniform(0.65, 1.35) if photo else 1.0,
        "contrast": rng.uniform(0.65, 1.25) if photo else 1.0,
        "dx": 0,
        "dy": 0,
        "degrees": rng.uniform(-1, 1) if motion else 0.0,
    }


def augment_frame(pixels, spec: dict):
    import numpy as np

    moved, valid = transform(
        pixels, {"brightness": 10, "contrast": 10, **{k: spec[k] for k in ("dx", "dy", "degrees")}}
    )
    value = np.clip(np.floor(moved.astype(np.float64) * spec["brightness"] + 0.5), 0, 255)
    value = np.clip(np.floor((value - 127.5) * spec["contrast"] + 127.5 + 0.5), 0, 255).astype(
        np.uint8
    )
    return value, valid


def prepare(w: Path, supersedes: Path | None = None) -> Path:
    plan_path = w / "applications/camera_pv/esp32_recovery_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    conditions, _ = read_document(w, Path(plan["source_conditions"]), "protocol.json")
    q, _ = read_document(w, Path(plan["source_training_protocol"]), "protocol.json")
    if reference(w, Path(plan["source_graph"])) != conditions["graph"]:
        raise ValueError("recovery source differs from the checked stress graph")
    train, _ = read_document(w, Path(q["inputs"]["train"]["path"]).parent, "bank.json")
    val, _ = read_document(w, Path(q["inputs"]["validation"]["path"]).parent, "bank.json")
    if len(train["rows"]) != 2398 or any(r["role"] != "train" for r in train["rows"]):
        raise ValueError("original TRAIN-only identities required")
    if len(val["rows"]) != 399 or any(r["role"] != "validation" for r in val["rows"]):
        raise ValueError("original VAL identities required")
    excluded, prior = set(), []
    for pattern in (
        "camera_pv*/*/bank.json",
        "camera_pv*/*/manifest.json",
        "camera_pv*/*/protocol.json",
    ):
        for path in sorted((w / "artifacts").glob(pattern)):
            excluded |= referenced_days(json.loads(path.read_text(encoding="utf-8")))
            prior.append(reference(w, path))
    catalog_path = w / "data/pklot_official/catalog_PUCPR_v1.json"
    catalog = json.loads(catalog_path.read_text())
    holdout = []
    for day in eligible_days(catalog):
        if day in excluded or date.fromisoformat(day).weekday() >= 5:
            continue
        frames = [
            f for f in catalog["frames"] if f["day"] == day and 8 <= int(f["timestamp"][11:13]) < 16
        ]
        if len(frames) >= 4:
            holdout = [
                {**f, "camera": "PUCPR", "role": "test", "slot_ids": None}
                for f in uniform(frames, 4)
            ]
            break
    previous = None
    if supersedes is not None:
        previous_path = (w / supersedes).resolve(strict=True)
        if previous_path.parent != w.resolve() / "artifacts/camera_pv_esp32_recovery":
            raise ValueError("replacement requires an earlier recovery preparation")
        if (previous_path / "selected.json").exists():
            raise ValueError("cannot replace a selected study")
        for state_path in previous_path.glob("checkpoints/*/state.json"):
            state = json.loads(state_path.read_text())
            if state["epoch"] != 0 or state["phase"] != "validation":
                raise ValueError("cannot replace a study after training began")
        for case in (previous_path / "cases").glob("*"):
            if not case.name.startswith("validation_0_"):
                raise ValueError("cannot replace a study with post-training evaluation")
        from applications.camera_pv.esp32_checkpoints import controls

        if (controls(previous_path) / "worker.lock").exists():
            raise ValueError("cannot replace a running study")
        old = json.loads((previous_path / "protocol.json").read_text())
        marker = json.loads((previous_path / "protocol.complete.json").read_text())
        if sha256_file(previous_path / "protocol.json") != marker["sha256"]:
            raise ValueError("superseded protocol changed")
        if old["graph"] != conditions["graph"]:
            raise ValueError("replacement source graph changed")
        # Preserve its metadata-only holdout reservation; no pixels have been decoded.
        holdout = old["holdout_frames"]
        previous = reference(w, previous_path / "protocol.json")
    out = reserve(w, "camera_pv_esp32_recovery", False)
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
    paths.update(
        p
        for p in (w / "artifacts/esp32_tool_downloads/env/esp_ppq").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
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
            "supersedes_preparation": previous,
            "graph": conditions["graph"],
            "source_binary": conditions["model"],
            "train": q["inputs"]["train"],
            "validation": q["inputs"]["validation"],
            "raw_train_val": train["inputs"]["raw"],
            "weighted_names": q["weighted_names"],
            "threshold": conditions["threshold"],
            "rule": conditions["rule"],
            "conditions": conditions["plan"]["conditions"],
            "targets": conditions["targets"],
            "test_raw": conditions["raw"],
            "source_stress": reference(w, Path(plan["source_conditions"]) / "report.json"),
            "prior_sources": prior,
            "excluded_prior_days": sorted(excluded),
            "holdout_frames": holdout,
            "catalog": reference(w, catalog_path),
            "archive": catalog["archive"],
            "code": code,
            "packages": package_versions(PACKAGES),
            "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
        },
    )
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print(
        "PREPARED",
        out.relative_to(w),
        "holdout_days",
        sorted({f["day"] for f in holdout}),
        flush=True,
    )
    return out


class RecoveryData:
    def __init__(self, w: Path, p: dict, out: Path):
        self.w, self.p, self.out = w, p, out
        self.training = load_bank(w, Path(p["train"]["path"]).parent)
        self.validation = load_bank(w, Path(p["validation"]["path"]).parent)
        raw, _ = read_document(w, Path(p["raw_train_val"]["path"]).parent, "manifest.json")
        self.frames = {
            (f["camera"], f["timestamp"]): f
            for f in raw["frames"]
            if f["role"] in ("train", "validation")
        }
        self.gs = geometry(self.validation.rows, (1280, 720))
        self.lut = normalization_lut(-13)
        self.originals = {}
        self.last = {}
        self.test_enabled = False

    def pixels(self, row: dict, role: str):
        import numpy as np
        from PIL import Image

        if row["role"] != role or (role == "test" and not self.test_enabled):
            raise ValueError("image role/selection gate violation")
        key = row["camera"], row["timestamp"]
        frame = self.frames[key]
        if frame["role"] != role:
            raise ValueError("raw source role mismatch")
        if key not in self.originals:
            path = self.w / frame["image"]["path"]
            if reference(self.w, path) != frame["image"]:
                raise ValueError("image changed")
            with Image.open(path) as image:
                if image.size != (1280, 720):
                    raise ValueError("unexpected local camera resolution")
                self.originals[key] = np.asarray(image.convert("RGB"))
        return self.originals[key]

    def encode(self, pixels, valid, row):
        import numpy as np
        import torch

        g = self.gs[str(row["slot_id"])]
        if not usable(valid, g["box"], (1280, 720)):
            return None, None
        codes = bilinear_roi(rgb565(pixels), g, self.lut)
        value = np.ascontiguousarray(
            codes.astype(np.float32).transpose(2, 0, 1)[None]
        ) * np.float32(2**-13)
        return torch.from_numpy(value), hashlib.sha256(value.tobytes()).hexdigest()

    def train(self, index: int, epoch: int):
        row = self.training.rows[index]
        if row["role"] != "train":
            raise ValueError("non-TRAIN sample in optimizer")
        if row["camera"] != "PUCPR":
            return self.training.gather([index])
        pixels, valid = augment_frame(
            self.pixels(row, "train"), augmentation(self.p["plan"]["seed"], epoch, index)
        )
        return self.encode(pixels, valid, row)[0]

    def evaluated(self, row: dict, condition: dict, role: str):
        key = (role, row["camera"], row["timestamp"], condition["name"])
        if self.last.get("key") != key:
            pixels, valid = transform(self.pixels(row, role), condition)
            self.last = {"key": key, "pixels": pixels, "valid": valid}
        return self.encode(self.last["pixels"], self.last["valid"], row)

    def enable_test(self):
        if not (self.out / "selected.json").exists():
            raise ValueError("TEST decode requires frozen selection")
        raw, _ = read_document(self.w, Path(self.p["test_raw"]["path"]).parent, "manifest.json")
        self.frames.update({(f["camera"], f["timestamp"]): f for f in raw["frames"]})
        self.test_enabled = True
