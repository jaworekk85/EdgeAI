"""One normalized CNN repair, gated by training-only learnability before full fit."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.larger_study import (
    assess,
    decide,
    require_fresh_frames,
    reusable_bank,
)
from applications.camera_pv.multiview import infer, selection_key
from applications.camera_pv.roi_inputs import cache, require_same_targets
from applications.camera_pv.roi_study import close
from applications.camera_pv.targeted_study import extra_cache, load_protocol, load_sources
from applications.camera_pv.train import TrainingSpec, validate_model, write_json
from edge_ai.compression.accounting import count_nominal
from edge_ai.devices.profile import capture_device_profile
from edge_ai.export.onnx import export_onnx
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict

ARCHITECTURE = "parking_ds_cnn_normalized_v1"


@dataclass(frozen=True)
class NormalizedSpec(TrainingSpec):
    architecture: Literal["parking_ds_cnn_normalized_v1"] = ARCHITECTURE
    optimizer: Literal["adamw_weight_decay_on_weights_only"] = "adamw_weight_decay_on_weights_only"
    max_parameters: int = 150000


def build_model():
    import torch.nn as nn

    layers = []

    def add(inputs, outputs, kernel, stride=1, groups=1):
        layers.extend(
            (
                nn.Conv2d(
                    inputs,
                    outputs,
                    kernel,
                    stride=stride,
                    padding=kernel // 2,
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm2d(outputs),
                nn.ReLU(),
            )
        )

    add(3, 64, 3, 2)
    for inputs, outputs in ((64, 128), (128, 256), (256, 256)):
        add(inputs, inputs, 3, 2, inputs)
        add(inputs, outputs, 1)
    model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 2))
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.01)
            nn.init.zeros_(module.bias)
    return model


def optimizer_for(model, spec):
    import torch

    decay, unchanged = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else unchanged).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": spec.weight_decay},
            {"params": unchanged, "weight_decay": 0.0},
        ],
        lr=spec.learning_rate,
    )


def learnability(model, images, labels, spec, rule):
    import torch

    optimizer = optimizer_for(model, spec)
    history, consecutive = [], 0
    for step in range(1, rule["max_steps"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(images), labels)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite learnability loss")
        loss.backward()
        optimizer.step()
        if step % rule["check_every"] == 0:
            model.eval()
            with torch.inference_mode():
                logits = model(images)
                eval_loss = float(torch.nn.functional.cross_entropy(logits, labels))
                accuracy = float((logits.argmax(1) == labels).float().mean())
            passed = accuracy >= rule["min_accuracy"] and eval_loss <= rule["max_eval_loss"]
            consecutive = consecutive + 1 if passed else 0
            entry = {
                "step": step,
                "train_loss": float(loss.detach()),
                "eval_loss": eval_loss,
                "accuracy": accuracy,
                "consecutive": consecutive,
            }
            history.append(entry)
            print("Train-only gate:", entry, flush=True)
            if consecutive >= rule["consecutive_checks"]:
                return {"passed": True, "history": history, "rule": rule}
    return {"passed": False, "history": history, "rule": rule}


def freeze(workspace: Path, plan_path: Path):
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    previous, data, private = load_protocol(workspace, Path(plan["previous_protocol"]))
    private |= (workspace / plan_ref["path"]).is_relative_to(workspace / "private")
    if plan["gate"] != {
        "max_steps": 200,
        "check_every": 10,
        "min_accuracy": 1.0,
        "max_eval_loss": 0.1,
        "consecutive_checks": 2,
    }:
        raise ValueError("learnability gate must match the reviewed bounded repair")
    training = {
        **previous["training"],
        "architecture": plan["architecture"],
        "optimizer": "adamw_weight_decay_on_weights_only",
    }
    from_dict(NormalizedSpec, training)
    audit, ap = read_document(workspace, Path(plan["training_audit"]), "analysis.json")
    fresh, fp = read_document(workspace, Path(plan["fresh_sources"]), "manifest.json")
    private |= ap or fp
    if audit["sampling"] != previous["inputs"]["sampling"] or len(audit["rows"]) != 64:
        raise ValueError("learnability subset must match the frozen training-only audit")
    inputs = {
        **previous["inputs"],
        "plan": plan_ref,
        "previous_protocol": reference(
            workspace, Path(plan["previous_protocol"]) / "protocol.json", private=private
        ),
        "audit": reference(
            workspace, Path(plan["training_audit"]) / "analysis.json", private=private
        ),
        "fresh_sources": reference(
            workspace, Path(plan["fresh_sources"]) / "manifest.json", private=private
        ),
    }
    prior = [
        read_document(workspace, Path(inputs[k]["path"]).parent, "manifest.json")[0]
        for k in ("older_pucpr_sources", "prior_pucpr_sources")
    ]
    require_fresh_frames(previous, fresh, [data, *prior])
    paths = (
        "applications/camera_pv/normalized_study.py",
        "applications/camera_pv/larger_study.py",
        *(ref["path"] for ref in previous["code"]),
    )
    output = reserve(workspace, "camera_pv_normalized_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "plan": {**previous["plan"], **plan},
            "training": training,
            "inputs": inputs,
            "threshold_rule": previous["threshold_rule"],
            "sampling_spec": previous["sampling_spec"],
            "archive": previous["archive"],
            "frames": previous["frames"],
            "fresh_days": previous["fresh_days"],
            "excluded_prior_pucpr_days": previous["excluded_prior_pucpr_days"],
            "gate": plan["gate"],
            "gate_rows": audit["rows"],
            "code": [reference(workspace, Path(p)) for p in dict.fromkeys(paths)],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    sources = reserve(workspace, "camera_pv_normalized_sources", private)
    write_json(
        sources / "manifest.json",
        {
            **fresh,
            "protocol": reference(workspace, output / "protocol.json", private=private),
            "reused_raw_sources": inputs["fresh_sources"],
            "pixels_or_labels_decoded": False,
        },
    )
    close(sources)
    print("Sources:", sources.relative_to(workspace).as_posix(), flush=True)
    return output


def fit(model, training, validation, spec, output):
    import torch

    images, labels = training[:2]
    val_images, val_labels, val_cameras = validation[:3]
    cameras = {}
    for camera in sorted(set(val_cameras)):
        indices = [i for i, c in enumerate(val_cameras) if c == camera]
        cameras[camera] = val_images[indices], val_labels[indices]
    optimizer = optimizer_for(model, spec)
    generator = torch.Generator().manual_seed(spec.seed)
    best_key, best_state, best_epoch, stale, history = None, None, 0, 0, []
    for epoch in range(1, spec.epochs + 1):
        start_time = perf_counter()
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        loss_sum = 0.0
        for start in range(0, len(labels), spec.batch_size):
            ix = order[start : start + spec.batch_size]
            batch = images[ix].clone()
            if spec.horizontal_flip:
                flip = torch.rand(len(ix), generator=generator) < 0.5
                batch[flip] = batch[flip].flip(-1)
            factors = (
                1
                + (torch.rand((len(ix), 1, 1, 1), generator=generator) * 2 - 1)
                * spec.brightness_delta
            )
            batch = (((batch + 1) / 2 * factors).clamp(0, 1) - 0.5) / 0.5
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), labels[ix])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite normalized training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ix)
        per_camera = {}
        for camera, tensors in cameras.items():
            val_loss, metrics = validate_model(model, *tensors, spec.batch_size)
            per_camera[camera] = {"loss": val_loss, "metrics": metrics}
        key = selection_key(per_camera)
        if best_key is None or key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            stale += 1
        entry = {
            "epoch": epoch,
            "train_loss": loss_sum / len(labels),
            "validation": per_camera,
            "selection_key": key,
            "elapsed_s": perf_counter() - start_time,
        }
        history.append(entry)
        write_json(output / f"epoch_{epoch:03d}.json", entry)
        print(
            f"Epoch {epoch}: worst/mean balanced accuracy {key[0]:.4f}/{key[1]:.4f}; "
            f"{entry['elapsed_s']:.1f}s; stale={stale}",
            flush=True,
        )
        if stale >= spec.patience:
            break
    model.load_state_dict(best_state, strict=True)
    return model.eval(), history, best_epoch


def run(workspace: Path, protocol_path: Path):
    import psutil
    import torch

    protocol, data, private = load_protocol(workspace, protocol_path)
    inputs, plan = protocol["inputs"], protocol["plan"]
    _, old_data, supplement, _ = load_sources(
        workspace, Path(plan["targeted_protocol"]), Path(plan["targeted_sources"])
    )
    baseline, _ = read_document(
        workspace, Path(inputs["baseline_trained"]["path"]).parent, "trained.json"
    )
    saved, _ = read_document(workspace, Path(inputs["sampling"]["path"]).parent, "sampling.json")
    spec = from_dict(NormalizedSpec, protocol["training"])
    torch.set_num_threads(spec.training_threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    supported = torch.set_flush_denormal(True)
    process = psutil.Process()
    before = process.cpu_affinity()
    selected = [c for c in (0, 2, 4, 6) if c in before]
    if len(selected) == 4:
        process.cpu_affinity(selected)
    output = reserve(workspace, "camera_pv_normalized_training", private)
    write_json(
        output / "runtime.json",
        {
            "affinity_before": before,
            "affinity_actual": process.cpu_affinity(),
            "threads": spec.training_threads,
            "flush_denormal_supported": supported,
        },
    )
    base = cache(workspace, data, "train", 0.0, private=private)
    extra = extra_cache(workspace, supplement, old_data, baseline, private)
    rows = [*base[3], *extra[3]]
    bank = reusable_bank(saved, rows, protocol["sampling_spec"])
    images, labels = torch.cat((base[0], extra[0])), torch.cat((base[1], extra[1]))
    del base, extra
    wanted = {(r["camera"], r["timestamp"], r["slot_id"]) for r in protocol["gate_rows"]}
    selected_ix = [
        i for i, r in enumerate(rows) if (r["camera"], r["timestamp"], r["slot_id"]) in wanted
    ]
    require_same_targets(protocol["gate_rows"], [rows[i] for i in selected_ix], exact_inputs=True)
    torch.manual_seed(spec.seed)
    probe = build_model()
    gate = learnability(probe, images[selected_ix], labels[selected_ix], spec, protocol["gate"])
    gate.update({"rows": protocol["gate_rows"], "state_discarded_before_full_fit": True})
    write_json(output / "gate.json", gate)
    del probe
    if not gate["passed"]:
        torch.set_flush_denormal(False)
        write_json(
            output / "stopped.json",
            {
                "reason": "training-only learnability gate failed",
                "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            },
        )
        close(output)
        return output
    validation = cache(workspace, data, "validation", 0.0, private=private)
    epoch_data = (images[bank], labels[bank])
    del images, labels
    torch.manual_seed(spec.seed)  # Gate updates and BatchNorm statistics are discarded.
    model = build_model()
    if sum(p.numel() for p in model.parameters()) != 115074:
        raise ValueError("normalized model parameter contract changed")
    write_json(
        output / "full_fit_initial_state.json",
        {
            "seed": spec.seed,
            "state": {n: sha256_tensor(v) for n, v in model.state_dict().items()},
            "gate_state_reused": False,
        },
    )
    try:
        model, history, epoch = fit(model, epoch_data, validation, spec, output)
    finally:
        torch.set_flush_denormal(False)
    del epoch_data
    checkpoint = output / "weights.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    artifact = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    val_ix = [
        i
        for c in sorted(set(validation[2]))
        for i in [i for i, v in enumerate(validation[2]) if v == c][:16]
    ]
    onnx = export_onnx(
        model,
        validation[0][:1],
        output / "onnx",
        workspace=workspace,
        checkpoint_sha256=digest,
        verification_batches=tuple(validation[0][i : i + 1].numpy() for i in val_ix),
    )
    write_json(
        output / "trained.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "architecture": ARCHITECTURE,
            "config": spec,
            "checkpoint": artifact,
            "onnx": onnx,
            "nominal": count_nominal(model, (1, 3, 64, 64)),
            "best_epoch": epoch,
            "history": history,
            "validation_predictions": infer(workspace, to_dict(onnx), validation, private=private),
            "sampling": inputs["sampling"],
            "gate": reference(workspace, output / "gate.json", private=private),
            "calibration_or_test_loaded": False,
            "flush_denormal_restored_false": True,
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "numpy", "Pillow", "onnxruntime", "onnx")
            ),
            "device": capture_device_profile(),
        },
    )
    close(output)
    return output


def sha256_tensor(value):
    import hashlib

    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze").add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/normalized_plan.json")
    )
    for name in ("run", "decide", "assess"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--protocol", type=Path, required=True)
        if name == "decide":
            cmd.add_argument("--training", type=Path, required=True)
        if name == "assess":
            cmd.add_argument("--sources", type=Path, required=True)
            cmd.add_argument("--decision", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "freeze":
        output = freeze(root, args.plan)
    elif args.command == "run":
        output = run(root, args.protocol)
    elif args.command == "decide":
        output = decide(root, args.protocol, args.training)
    else:
        decision, _ = read_document(root, args.decision, "decision.json")
        if decision["threshold"] is None:
            raise ValueError("normalized repair has no feasible threshold; preserve fresh test")
        output = assess(root, args.protocol, args.sources, args.decision)
    print(output.relative_to(root).as_posix(), flush=True)


if __name__ == "__main__":
    main()
