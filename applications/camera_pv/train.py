"""One fixed CPU training recipe; test images are not loaded during training."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.model import ARCHITECTURE, WIDE_ARCHITECTURE, build_model
from applications.camera_pv.pklot import load_manifest
from edge_ai.compression.accounting import count_nominal
from edge_ai.datasets.classification import ClassificationManifest, ImageTransform, LabeledImage
from edge_ai.devices.profile import capture_device_profile
from edge_ai.export.onnx import export_onnx
from edge_ai.records.store import new_run_id
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file, workspace_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, positive, to_dict, validate_types


@dataclass(frozen=True)
class TrainingSpec:
    seed: int = 7
    epochs: int = 30
    patience: int = 6
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    training_threads: int = 4
    brightness_delta: float = 0.15
    horizontal_flip: bool = True
    architecture: Literal["parking_ds_cnn_v1", "parking_ds_cnn_wide_v1"] = ARCHITECTURE
    checkpoint_rule: Literal["balanced_accuracy", "free_recall_at_risk"] = "balanced_accuracy"
    max_parameters: int = 20000

    def __post_init__(self) -> None:
        validate_types(self)
        positive(self.seed, "seed", zero=True)
        for name in ("epochs", "patience", "batch_size", "learning_rate", "training_threads"):
            positive(getattr(self, name), name)
        positive(self.weight_decay, "weight decay", zero=True)
        positive(self.max_parameters, "maximum parameters")
        if self.epochs > 100 or not 0 <= self.brightness_delta <= 0.5:
            raise ValueError("training recipe exceeds bounded epochs/augmentation")


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(to_dict(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def prepare_manifests(
    workspace: Path, prepared: Path, spec: TrainingSpec, *, splits=("train", "validation", "test"),
):
    workspace = workspace.resolve(strict=True)
    prepared = (workspace / prepared).resolve(strict=True)
    private = prepared.is_relative_to((workspace / "private").resolve())
    manifest = load_manifest(workspace, prepared)
    if manifest.source_metadata:
        manifest.source_metadata.verify(workspace, private=private)
    source_path = (prepared / "manifest.json").relative_to(workspace).as_posix()
    source_digest = sha256_file(prepared / "manifest.json")
    manifests = {}
    for split in splits:
        rows = [s for s in manifest.samples if s.split == split and s.occupied is not None]
        if {s.occupied for s in rows} != {0, 1}:
            raise ValueError(f"{split} requires both labeled classes")
        manifests[split] = ClassificationManifest(
            f"PKLot_{manifest.selection.camera}", split, spec.seed, ("free", "occupied"),
            tuple(LabeledImage(s.crop.path, s.crop.sha256, s.occupied) for s in rows),
            ImageTransform(), source_path, source_digest,
        )
    return manifests, private, sum(s.occupied is None for s in manifest.samples)


def cache_split(workspace: Path, manifest: ClassificationManifest, *, private: bool):
    import numpy as np
    import torch

    manifest.verify(workspace, private=private)
    images = []
    labels = []
    for index in range(len(manifest.samples)):
        image, label = manifest.batch(workspace, index, private=private)
        images.append(image[0])
        labels.append(label)
        if (index + 1) % 500 == 0:
            print(f"Cached {manifest.split}: {index + 1}/{len(manifest.samples)}", flush=True)
    return torch.from_numpy(np.stack(images)), torch.tensor(labels, dtype=torch.long)


def validate_model(model, images, labels, batch_size: int, *, operating_point=False):
    import torch

    model.eval()
    loss_sum = 0.0
    predictions = []
    scores = []
    with torch.inference_mode():
        for start in range(0, len(labels), batch_size):
            logits = model(images[start:start + batch_size])
            loss_sum += float(torch.nn.functional.cross_entropy(
                logits, labels[start:start + batch_size], reduction="sum",
            ))
            predictions.extend(logits.argmax(1).tolist())
            if operating_point:
                scores.extend(logits.double().softmax(1)[:, 0].tolist())
    metrics = occupancy_metrics(labels.tolist(), predictions)
    if operating_point:
        from applications.camera_pv.improvement import select_threshold

        metrics["operating_point"] = select_threshold(labels.tolist(), scores, {
            "max_error_among_predicted_free": 0.01, "min_recall_free": 0.5,
            "min_predicted_free": 50, "minimum_threshold": 0.5,
        })
    return loss_sum / len(labels), metrics


def fit(model, training, validation, spec: TrainingSpec):
    import torch

    images, labels = training
    optimizer = torch.optim.Adam(
        model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay,
    )
    generator = torch.Generator().manual_seed(spec.seed)
    best_key = None
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, spec.epochs + 1):
        started = perf_counter()
        model.train()
        loss_sum = 0.0
        order = torch.randperm(len(labels), generator=generator)
        for start in range(0, len(labels), spec.batch_size):
            indices = order[start:start + spec.batch_size]
            batch = images[indices].clone()
            if spec.horizontal_flip:
                flip = torch.rand(len(indices), generator=generator) < 0.5
                batch[flip] = batch[flip].flip(-1)
            if spec.brightness_delta:
                factors = 1 + (torch.rand(
                    (len(indices), 1, 1, 1), generator=generator,
                ) * 2 - 1) * spec.brightness_delta
                batch = (((batch + 1) / 2 * factors).clamp(0, 1) - 0.5) / 0.5
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = torch.nn.functional.cross_entropy(logits, labels[indices])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
        validation_loss, metrics = validate_model(
            model, *validation, spec.batch_size,
            operating_point=spec.checkpoint_rule == "free_recall_at_risk",
        )
        key = checkpoint_key(metrics, validation_loss, spec.checkpoint_rule)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        entry = {
            "epoch": epoch, "train_loss": loss_sum / len(labels),
            "validation_loss": validation_loss, "validation": metrics,
            "elapsed_s": perf_counter() - started,
        }
        history.append(entry)
        print(f"Epoch {epoch}: loss={entry['train_loss']:.4f}; "
              f"val balanced accuracy={metrics['balanced_accuracy']:.4f}; "
              f"{entry['elapsed_s']:.1f}s", flush=True)
        if stale >= spec.patience:
            break
    model.load_state_dict(best_state, strict=True)
    return model.eval(), history, best_epoch


def checkpoint_key(metrics, loss, rule):
    if rule == "balanced_accuracy":
        return (metrics["balanced_accuracy"], -loss)
    point = metrics["operating_point"]
    if point["metrics"] is None:
        return (0, 0.0, 0.0, -loss)
    selected = point["metrics"]
    return (1, selected["recall_free"], -selected["error_fraction_among_predicted_free"], -loss)


def largest_activation_bytes(model, example):
    """Largest individual output tensor; excludes concurrent buffers and runtime scratch."""
    import torch

    sizes = []
    hooks = [module.register_forward_hook(
        lambda _module, _inputs, output: sizes.append(output.numel() * output.element_size()),
    ) for module in model.modules() if not tuple(module.children())]
    try:
        with torch.inference_mode():
            model(example)
    finally:
        for hook in hooks:
            hook.remove()
    return max(sizes)


def train(workspace: Path, prepared: Path, spec: TrainingSpec, *, private_config=False) -> Path:
    import torch

    workspace = workspace.resolve(strict=True)
    parking = load_manifest(workspace, prepared)
    splits = ("train", "validation", "calibration") if (
        parking.selection.purpose == "development_only"
    ) else ("train", "validation", "test")
    manifests, private, missing = prepare_manifests(workspace, prepared, spec, splits=splits)
    private = private or private_config
    parent = (workspace / ("private/artifacts/camera_pv" if private else "artifacts/camera_pv"))
    parent = parent.resolve()
    if not parent.is_relative_to(workspace):
        raise ValueError("training artifact root escapes workspace")
    if parent.is_relative_to((workspace / "private").resolve()) != private:
        raise ValueError("training artifact privacy routing mismatch")
    destination = parent / new_run_id(spec)
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "incomplete.json", {"status": "incomplete"})
    torch.set_num_threads(spec.training_threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(spec.seed)
    torch.use_deterministic_algorithms(True)
    provenance = capture_provenance(
        workspace, runtime_packages=("torch", "numpy", "Pillow", "onnxruntime", "onnx"),
    )
    training = cache_split(workspace, manifests["train"], private=private)
    validation = cache_split(workspace, manifests["validation"], private=private)
    initial = build_model(spec.architecture)
    if sum(p.numel() for p in initial.parameters()) > spec.max_parameters:
        raise ValueError("model exceeds preregistered parameter budget")
    model, history, best_epoch = fit(initial, training, validation, spec)
    checkpoint = destination / "weights.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    artifact = ArtifactIdentity(checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint",
                                digest)
    nominal = count_nominal(model, (1, 3, 64, 64))
    training_metadata = {
        "architecture": spec.architecture, "config": spec, "provenance": provenance,
        "device": capture_device_profile(), "history": history, "best_epoch": best_epoch,
        "selection_rule": spec.checkpoint_rule,
        "decision_rule": "argmax two logits; fixed, no test-set threshold tuning",
        "test_images_used_for_training_or_selection": False,
        "training_manifest_sha256": manifests["train"].digest(),
        "validation_manifest_sha256": manifests["validation"].digest(),
        "missing_labels_excluded": missing, "checkpoint": artifact, "nominal": nominal,
        "largest_layer_output_bytes_fp32": largest_activation_bytes(model, validation[0][:1]),
        "activation_accounting": "one output tensor; not peak arena; concurrent buffers, "
                                 "input, scratch and runtime excluded",
    }
    write_json(destination / "training.json", training_metadata)
    batches = tuple(validation[0][i:i + 1].numpy() for i in range(min(32, len(validation[0]))))
    onnx = export_onnx(
        model, validation[0][:1], destination / "onnx", workspace=workspace,
        checkpoint_sha256=digest, verification_batches=batches,
    )
    write_json(destination / "prepared.json", {
        "privacy": "private" if private else "public", "architecture": spec.architecture,
        "config": spec, "checkpoint": artifact, "onnx": onnx, "nominal": nominal,
        "training": {"path": (destination / "training.json").relative_to(workspace).as_posix(),
                     "sha256": sha256_file(destination / "training.json")},
        "manifests": manifests,
    })
    write_json(destination / "complete.json", {
        "prepared_sha256": sha256_file(destination / "prepared.json"),
    })
    return destination / "prepared.json"


def load_trained(workspace: Path, prepared: Path) -> dict:
    workspace = workspace.resolve(strict=True)
    path = (workspace / prepared).resolve(strict=True)
    private = path.is_relative_to((workspace / "private").resolve())
    path = workspace_file(workspace, path.relative_to(workspace).as_posix(), private=private)
    marker = json.loads((path.parent / "complete.json").read_text(encoding="utf-8"))
    if marker != {"prepared_sha256": sha256_file(path)}:
        raise ValueError("training preparation completion hash mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (value["architecture"] not in (ARCHITECTURE, WIDE_ARCHITECTURE)
            or value["config"].get("architecture", ARCHITECTURE) != value["architecture"]
            or (value["privacy"] == "private") != private):
        raise ValueError("training identity/privacy mismatch")
    info = value["training"]
    training_path = workspace_file(workspace, info["path"], private=private)
    if sha256_file(training_path) != info["sha256"]:
        raise ValueError("training metadata hash mismatch")
    metadata = json.loads(training_path.read_text(encoding="utf-8"))
    if metadata["config"] != value["config"] or metadata["checkpoint"] != value["checkpoint"]:
        raise ValueError("training configuration/checkpoint identity mismatch")
    for key in ("checkpoint", "onnx"):
        from_dict(ArtifactIdentity, value[key]).verify(workspace, private=private)
    if value.get("precision") == "int8":
        from edge_ai.compression.verification import verify_prepared_identity

        if private:
            raise ValueError("INT8 preparation currently requires public inputs")
        verify_prepared_identity(from_dict(ArtifactIdentity, value["onnx"]), workspace)
    if not {"train", "validation"}.issubset(value["manifests"]):
        raise ValueError("training preparation requires train/validation manifests")
    for split in value["manifests"]:
        manifest = from_dict(ClassificationManifest, value["manifests"][split])
        if manifest.split != split or manifest.seed != value["config"]["seed"]:
            raise ValueError("training dataset identity mismatch")
        key = "training" if split == "train" else split
        if split in ("train", "validation") and (
            manifest.digest() != metadata[f"{key}_manifest_sha256"]
        ):
            raise ValueError("training/validation manifest hash mismatch")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("applications/camera_pv/train_config.json"),
    )
    args = parser.parse_args()
    config_path = (Path.cwd() / args.config).resolve(strict=True)
    private_config = config_path.is_relative_to((Path.cwd() / "private").resolve())
    config_path = workspace_file(
        Path.cwd(), config_path.relative_to(Path.cwd()).as_posix(), private=private_config,
    )
    spec = from_dict(TrainingSpec, json.loads(config_path.read_text(encoding="utf-8")))
    output = train(Path.cwd(), args.prepared, spec, private_config=private_config)
    print(f"Trained preparation: {output.relative_to(Path.cwd()).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
