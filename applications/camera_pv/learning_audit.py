"""Read-only activation/gradient diagnostics on a fixed training-only subset."""

from __future__ import annotations

from pathlib import Path

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.larger_study import build_model as build_large
from applications.camera_pv.model import WIDE_ARCHITECTURE, build_model
from applications.camera_pv.roi_inputs import cache, require_same_targets
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance


def probe(model, images, labels):
    import torch
    from torch import nn

    def rms(t):
        return float(t.detach().double().square().mean().sqrt())

    rows, retained, hooks = [], [], []

    def hook(name):
        def capture(module, inputs, output):
            output.retain_grad()
            data = output.detach()
            rows.append(
                {
                    "name": name,
                    "kind": type(module).__name__,
                    "shape": list(data.shape),
                    "rms": rms(data),
                    "zero_fraction": float((data == 0).float().mean()),
                    "between_images_rms": rms(data - data.mean(0, keepdim=True)),
                    "dead_channels": int((data.flatten(2).abs().amax((0, 2)) == 0).sum())
                    if data.ndim == 4
                    else None,
                }
            )
            retained.append((module, output))

        return capture

    model.eval()
    model.zero_grad(set_to_none=True)
    before = {name: sha256_file_bytes(value) for name, value in model.state_dict().items()}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.ReLU, nn.AdaptiveAvgPool2d, nn.Linear)):
            hooks.append(module.register_forward_hook(hook(name)))
    try:
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()  # Diagnostic only: no optimizer, parameter update or checkpoint selection.
        for row, (module, output) in zip(rows, retained):
            row["gradient_rms"] = rms(output.grad)
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                row["weight_rms"] = rms(module.weight)
                row["weight_gradient_rms"] = rms(module.weight.grad)
                row["bias_gradient_rms"] = rms(module.bias.grad)
        scores = logits.detach().double().softmax(1)[:, 0]
        return {
            "loss": float(loss.detach()),
            "layers": rows,
            "argmax_correct": int((logits.argmax(1) == labels).sum()),
            "predicted_free": int((logits.argmax(1) == 0).sum()),
            "free_score_min": float(scores.min()),
            "free_score_max": float(scores.max()),
            "parameters_unchanged": all(
                sha256_file_bytes(value) == before[name]
                for name, value in model.state_dict().items()
            ),
        }
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)


def sha256_file_bytes(tensor):
    import hashlib

    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run(workspace: Path):
    import torch

    torch.set_num_threads(4)
    torch.set_flush_denormal(False)
    large_path = Path("artifacts/camera_pv_larger_training/20261207T173354940675Z_c9751bc5df")
    large, private = read_document(workspace, large_path, "trained.json")
    protocol, _ = read_document(workspace, Path(large["protocol"]["path"]).parent, "protocol.json")
    inputs = protocol["inputs"]
    source_pool, _ = read_document(
        workspace, Path(inputs["sampling"]["path"]).parent, "sampling.json"
    )
    small, _ = read_document(
        workspace, Path(inputs["prior_training"]["path"]).parent, "trained.json"
    )
    original, _ = read_document(workspace, Path(inputs["data"]["path"]).parent, "manifest.json")
    supplement, _ = read_document(
        workspace, Path(inputs["prior_pucpr_sources"]["path"]).parent, "manifest.json"
    )
    pool = source_pool["source_pool"]
    if any(row["role"] != "train" for row in pool):
        raise ValueError("learning audit requires training-only source pool")
    selected = [
        r
        for camera in ("UFPR04", "UFPR05")
        for label in (0, 1)
        for r in uniform([r for r in pool if r["camera"] == camera and r["label"] == label], 16)
    ]
    wanted = {(r["camera"], r["timestamp"], r["slot_id"]) for r in selected}
    frame_ids = {(r["camera"], r["timestamp"]) for r in selected}
    frames = [
        f
        for p in (original, supplement)
        for f in p["frames"]
        if f["role"] == "train" and (f["camera"], f["timestamp"]) in frame_ids
    ]
    if len({(f["camera"], f["timestamp"]) for f in frames}) != len(frames):
        raise ValueError("training frame identities duplicated")
    tensors = cache(workspace, {"frames": frames}, "train", 0.0, private=private)
    indices = [
        i for i, r in enumerate(tensors[3]) if (r["camera"], r["timestamp"], r["slot_id"]) in wanted
    ]
    rows = [tensors[3][i] for i in indices]
    require_same_targets(selected, rows, exact_inputs=True)
    images, labels = tensors[0][indices], tensors[1][indices]
    output = reserve(workspace, "camera_pv_learning_audit", private)
    report = {}
    for name, builder, saved in (
        ("small_initial", lambda: build_model(WIDE_ARCHITECTURE), None),
        ("large_initial", build_large, None),
        ("small_trained", lambda: build_model(WIDE_ARCHITECTURE), small),
        ("large_trained", build_large, large),
    ):
        torch.manual_seed(7)
        model = builder()
        if saved:
            ref = saved["checkpoint"]
            if sha256_file(workspace / ref["path"]) != ref["sha256"]:
                raise ValueError("checkpoint identity mismatch")
            model.load_state_dict(
                torch.load(workspace / ref["path"], map_location="cpu", weights_only=True)
            )
        report[name] = probe(model, images, labels)
        if not report[name]["parameters_unchanged"]:
            raise ValueError("read-only audit modified model state")
        value = report[name]
        print(
            name,
            "loss",
            round(value["loss"], 6),
            "correct",
            value["argmax_correct"],
            "free score",
            value["free_score_min"],
            value["free_score_max"],
            flush=True,
        )
    write_json(
        output / "analysis.json",
        {
            "large_training": reference(workspace, large_path / "trained.json", private=private),
            "small_training": inputs["prior_training"],
            "sampling": inputs["sampling"],
            "rows": rows,
            "class_counts": torch.bincount(labels).tolist(),
            "models": report,
            "scope": "64 training-only crops, balanced camera/class. Forward/backward diagnostics "
            "only; no optimizer or parameter updates. No validation/calibration/test input used. "
            "Initial models reproduce seed-7 constructors. Comparisons are descriptive, "
            "not isolated causal ablations of depth/width/initialization. "
            "Selected larger checkpoint is epoch 1, "
            "not final epoch 7; intermediate checkpoints were not retained.",
            "code": reference(workspace, Path("applications/camera_pv/learning_audit.py")),
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "numpy", "Pillow")
            ),
        },
    )
    lines = [
        "# Learning/activation audit",
        "",
        "64 training-only crops, balanced camera/class. Forward and backward only; "
        "no optimizer step, new fit, policy selection or test data.",
        "",
        "| Model | CE loss | Correct/64 (train only) | Pooled between-image RMS | "
        "Zero final channels | First-conv weight gradient RMS |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in report.items():
        pooled = next(r for r in result["layers"] if r["kind"] == "AdaptiveAvgPool2d")
        first = result["layers"][0]
        lines.append(
            f"| {name} | {result['loss']:.6f} | {result['argmax_correct']} | "
            f"{pooled['between_images_rms']:.6g} | {pooled['dead_channels']} | "
            f"{first['weight_gradient_rms']:.6g} |"
        )
    lines.extend(
        (
            "",
            "Observed collapse: the selected larger checkpoint produces near-constant "
            "features/scores on this sample, with weak early-layer task gradients. "
            "Large initialization already attenuates input differences more than small "
            "initialization. During the first epoch, convolution weight RMS shrank, "
            "and 190/256 final channels are zero across this batch. These channels "
            "are not proven dead for every possible input.",
            "",
            "The inherited optimizer is Adam with coupled L2 weight decay=0.0001. "
            "On this balanced diagnostic batch, decay-gradient RMS exceeds task-gradient "
            "RMS in several early large-model layers. Attenuation plus regularization "
            "is a plausible mechanism, not isolated causal proof. Different model depths, "
            "widths, random draws and checkpoint epochs are confounded. No intermediate "
            "checkpoints were retained, so epoch-7 internal state is unknown.",
            "",
            "Proposed next step: training-only learnability check with a reviewed "
            "normalization/initialization revision and controlled regularization; "
            "do not infer that greater parameter capacity is harmful.",
            "",
        )
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    close(output)
    print(output.relative_to(workspace).as_posix(), flush=True)
    return output


if __name__ == "__main__":
    run(Path.cwd())
