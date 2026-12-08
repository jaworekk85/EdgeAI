"""Sequential transfer-learning batch, CPU only, with immutable role-specific banks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import check_refs, select_threshold, selection_key
from applications.camera_pv.roi_study import close
from applications.camera_pv.targeted_study import load_protocol
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import MEAN, STD, load_bank, pklot_bank
from edge_ai.compression.accounting import count_nominal
from edge_ai.devices.profile import capture_device_profile
from edge_ai.export.onnx import export_onnx
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance


def build_mobile(workspace: Path, weights: dict):
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v3_small

    path = workspace / weights["path"]
    if sha256_file(path) != weights["sha256"]:
        raise ValueError("pretraining checkpoint changed")
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.classifier = nn.Linear(576, 2)
    if sum(p.numel() for p in model.parameters()) != 928162:
        raise ValueError("MobileNet binary-head architecture changed")
    return model


def build_intermediate():
    import torch.nn as nn

    layers = []
    for inputs, outputs, kernel, stride, groups in (
        (3, 32, 3, 2, 1),
        (32, 32, 3, 2, 32),
        (32, 64, 1, 1, 1),
        (64, 64, 3, 2, 64),
        (64, 128, 1, 1, 1),
        (128, 128, 3, 2, 128),
        (128, 128, 1, 1, 1),
    ):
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
    model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 2))
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.01)
            nn.init.zeros_(module.bias)
    return model


def freeze(workspace: Path, plan_path: Path):
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    old, data, private = load_protocol(workspace, Path(plan["previous_protocol"]))
    private |= (workspace / plan_ref["path"]).is_relative_to(workspace / "private")
    if (
        plan["stages"] != ["mobilenet_existing", "mobilenet_expanded", "intermediate_expanded"]
        or plan["input_side"] != 96
    ):
        raise ValueError("batch differs from reviewed three-stage RGB96 scope")
    source, _ = read_document(workspace, Path(plan["weights"]), "source.json")
    weights = reference(workspace, Path(plan["weights"]) / source["file"])
    inputs = {
        **old["inputs"],
        "plan": plan_ref,
        "previous_protocol": reference(
            workspace, Path(plan["previous_protocol"]) / "protocol.json", private=private
        ),
        "pretrained_source": reference(workspace, Path(plan["weights"]) / "source.json"),
        "pretrained_weights": weights,
    }
    paths = (
        "applications/camera_pv/transfer_study.py",
        "applications/camera_pv/transfer_data.py",
        *(r["path"] for r in old["code"]),
    )
    output = reserve(workspace, "camera_pv_transfer_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "data_plan": old["plan"],
            "threshold_rule": old["threshold_rule"],
            "code": [reference(workspace, Path(p)) for p in dict.fromkeys(paths)],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def load(workspace, protocol_path):
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    check_refs(workspace, [*protocol["inputs"].values(), *protocol["code"]], private)
    return protocol, private


def prepare(workspace: Path, protocol_path: Path):
    protocol, private = load(workspace, protocol_path)
    refs = protocol["inputs"]
    data, _ = read_document(workspace, Path(refs["data"]["path"]).parent, "manifest.json")
    supplement, _ = read_document(
        workspace, Path(refs["prior_pucpr_sources"]["path"]).parent, "manifest.json"
    )
    # The normalized protocol's prior_pucpr_sources is the original targeted packet,
    # containing the supplementary TRAIN frames as well as older evaluation bytes.
    sampling, _ = read_document(workspace, Path(refs["sampling"]["path"]).parent, "sampling.json")
    train_frames = [f for p in (data, supplement) for f in p["frames"] if f["role"] == "train"]
    banks = {
        "train": pklot_bank(
            workspace,
            train_frames,
            "train",
            refs,
            selected_rows=sampling["source_pool"],
            private=private,
        )
    }
    for role in ("validation", "calibration"):
        banks[role] = pklot_bank(workspace, data["frames"], role, refs, private=private)
    output = reserve(workspace, "camera_pv_transfer_banks", private)
    write_json(
        output / "banks.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "banks": {
                k: reference(workspace, p / "bank.json", private=private) for k, p in banks.items()
            },
            "epoch_bank_indices": sampling["epoch_bank_indices"],
            "test_decoded": False,
        },
    )
    close(output)
    return output


def evaluate(model, bank, batch_size):
    import torch

    from applications.camera_pv.metrics import occupancy_metrics

    model.eval()
    values = {}
    with torch.inference_mode():
        for start in range(0, len(bank.rows), batch_size):
            rows = bank.rows[start : start + batch_size]
            logits = model(bank.gather(slice(start, start + batch_size)))
            labels = torch.tensor([r["label"] for r in rows])
            loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none").tolist()
            predictions = logits.argmax(1).tolist()
            for row, y, prediction, value in zip(rows, labels.tolist(), predictions, loss):
                bucket = values.setdefault(row["camera"], ([], [], []))
                bucket[0].append(y)
                bucket[1].append(prediction)
                bucket[2].append(value)
    return {
        c: {"loss": sum(v[2]) / len(v[2]), "metrics": occupancy_metrics(v[0], v[1])}
        for c, v in values.items()
    }


def fit(model, training, validation, bank_indices, plan, stage, output):
    import torch

    student = stage == "intermediate_expanded"
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim > 1],
                "weight_decay": plan["weight_decay"],
            },
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=plan["intermediate_lr"] if student else plan["finetune_lr"],
    )
    generator = torch.Generator().manual_seed(plan["seed"])
    best_key, best_state, best_epoch, stale, history = None, None, 0, 0, []
    for epoch in range(1, plan[stage + "_epochs"] + 1):
        started = perf_counter()
        head_only = stage == "mobilenet_existing" and epoch <= plan["head_epochs"]
        if not student:
            for p in model.features.parameters():
                p.requires_grad_(not head_only)
        for group in optimizer.param_groups:
            group["lr"] = (
                plan["intermediate_lr"]
                if student
                else plan["head_lr"]
                if head_only
                else plan["finetune_lr"]
            )
        model.train()
        if head_only:
            model.features.eval()  # No pretrained BN-statistic updates during head warm-up.
        order = torch.randperm(len(bank_indices), generator=generator).tolist()
        loss_sum = 0.0
        for start in range(0, len(order), plan["batch_size"]):
            ix = [bank_indices[i] for i in order[start : start + plan["batch_size"]]]
            batch = training.gather(ix)
            flip = torch.rand(len(ix), generator=generator) < 0.5
            batch[flip] = batch[flip].flip(-1)
            mean, std = (
                batch.new_tensor(MEAN).view(1, 3, 1, 1),
                batch.new_tensor(STD).view(1, 3, 1, 1),
            )
            factors = (
                1
                + (torch.rand((len(ix), 1, 1, 1), generator=generator) * 2 - 1)
                * plan["brightness_delta"]
            )
            batch = (((batch * std + mean) * factors).clamp(0, 1) - mean) / std
            labels = torch.tensor([training.rows[i]["label"] for i in ix])
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), labels)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite transfer loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ix)
            if start and start // plan["batch_size"] % 60 == 0:
                print(stage, epoch, f"trained {start}/{len(order)}", flush=True)
        metrics = evaluate(model, validation, plan["batch_size"])
        key = selection_key(metrics)
        if best_key is None or key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            stale += 1
        entry = {
            "epoch": epoch,
            "head_only": head_only,
            "train_loss": loss_sum / len(order),
            "validation": metrics,
            "selection_key": key,
            "elapsed_s": perf_counter() - started,
        }
        history.append(entry)
        write_json(output / f"epoch_{epoch:03d}.json", entry)
        print(
            stage,
            f"epoch {epoch}: worst/mean BA {key[0]:.4f}/{key[1]:.4f}; "
            f"{entry['elapsed_s']:.1f}s; stale={stale}",
            flush=True,
        )
        if stale >= plan["patience"] and not head_only:
            break
    model.load_state_dict(best_state, strict=True)
    return model.eval(), history, best_epoch


def predictions(workspace, artifact, bank):
    import hashlib

    import onnxruntime as ort

    path = workspace / artifact["path"]
    if sha256_file(path) != artifact["sha256"]:
        raise ValueError("inference artifact changed")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    result = []
    for i, row in enumerate(bank.rows):
        image = bank.gather([i]).numpy()
        if hashlib.sha256(image.tobytes()).hexdigest() != row["input_sha256"]:
            raise ValueError("inference pixels differ from bank fingerprint")
        logits = session.run(None, {"images": image})[0][0].tolist()
        if len(logits) != 2 or not all(math.isfinite(x) for x in logits):
            raise ValueError("invalid transfer logits")
        a, b = [math.exp(x - max(logits)) for x in logits]
        result.append(
            {
                **row,
                "logits": logits,
                "free_score": a / (a + b),
                "argmax": 0 if logits[0] >= logits[1] else 1,
            }
        )
        if (i + 1) % 4000 == 0:
            print("Transfer inference", i + 1, "/", len(bank.rows), flush=True)
    return result


def run(workspace, protocol_path, banks_path, stage="mobilenet_existing", warm_start=None):
    import psutil
    import torch

    protocol, private = load(workspace, protocol_path)
    banks, bp = read_document(workspace, banks_path, "banks.json")
    private |= bp
    if banks["protocol"] != reference(workspace, protocol_path / "protocol.json", private=private):
        raise ValueError("banks belong to another protocol")
    plan = protocol["plan"]
    if stage not in plan["stages"]:
        raise ValueError("unreviewed training stage")
    if stage == "mobilenet_existing" and (warm_start is not None or banks.get("expanded")):
        raise ValueError("first stage must use the original bank and ImageNet initialization")
    if stage != "mobilenet_existing" and (warm_start is None or not banks.get("expanded")):
        raise ValueError("later stages require expanded banks and a completed predecessor")
    torch.set_num_threads(plan["training_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["seed"])
    affinity = psutil.Process().cpu_affinity()
    chosen = [c for c in (0, 2, 4, 6) if c in affinity]
    if len(chosen) == 4:
        psutil.Process().cpu_affinity(chosen)
    training = load_bank(workspace, Path(banks["banks"]["train"]["path"]).parent)
    validation = load_bank(workspace, Path(banks["banks"]["validation"]["path"]).parent)
    if any(r["role"] != "train" for r in training.rows) or any(
        r["role"] != "validation" for r in validation.rows
    ):
        raise ValueError("source bank role crossed training/checkpoint boundary")
    output = reserve(workspace, "camera_pv_" + stage, private)
    model = (
        build_intermediate()
        if stage == "intermediate_expanded"
        else build_mobile(workspace, protocol["inputs"]["pretrained_weights"])
    )
    if stage == "intermediate_expanded":
        from types import SimpleNamespace

        from applications.camera_pv.generalization import uniform
        from applications.camera_pv.normalized_study import learnability

        chosen = [
            i
            for camera in ("UFPR04", "UFPR05")
            for label in (0, 1)
            for i in uniform(
                [
                    i
                    for i, row in enumerate(training.rows)
                    if row["camera"] == camera and row["label"] == label
                ],
                16,
            )
        ]
        labels = torch.tensor([training.rows[i]["label"] for i in chosen])
        gate = learnability(
            model,
            training.gather(chosen),
            labels,
            SimpleNamespace(
                learning_rate=plan["intermediate_lr"], weight_decay=plan["weight_decay"]
            ),
            plan["student_gate"],
        )
        write_json(
            output / "gate.json",
            {**gate, "rows": [training.rows[i] for i in chosen], "state_discarded": True},
        )
        if not gate["passed"]:
            write_json(output / "stopped.json", {"reason": "student learnability gate failed"})
            close(output)
            return output
        torch.manual_seed(plan["seed"])
        model = build_intermediate()
    if warm_start is not None:
        previous, _ = read_document(workspace, warm_start, "trained.json")
        expected = "mobilenet_existing" if stage == "mobilenet_expanded" else "mobilenet_expanded"
        if previous["stage"] != expected or previous["protocol"] != reference(
            workspace, protocol_path / "protocol.json", private=private
        ):
            raise ValueError("training stages must run in reviewed order")
        checkpoint = previous["checkpoint"]
        if sha256_file(workspace / checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("warm-start identity changed")
        if stage == "mobilenet_expanded":
            model.load_state_dict(
                torch.load(workspace / checkpoint["path"], map_location="cpu", weights_only=True),
                strict=True,
            )
    supported = torch.set_flush_denormal(True)
    write_json(
        output / "started.json",
        {
            "stage": stage,
            "plan": plan,
            "warm_start": None
            if warm_start is None
            else reference(workspace, warm_start / "trained.json", private=private),
            "affinity": psutil.Process().cpu_affinity(),
            "flush_denormal_supported": supported,
            "source_banks": reference(workspace, banks_path / "banks.json", private=private),
        },
    )
    try:
        model, history, epoch = fit(
            model, training, validation, banks["epoch_bank_indices"], plan, stage, output
        )
    finally:
        torch.set_flush_denormal(False)
    checkpoint = output / "weights.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    artifact = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    samples = [
        i
        for c in sorted({r["camera"] for r in validation.rows})
        for i in [i for i, r in enumerate(validation.rows) if r["camera"] == c][:16]
    ]
    onnx = export_onnx(
        model,
        validation.gather([0]),
        output / "onnx",
        workspace=workspace,
        checkpoint_sha256=digest,
        verification_batches=tuple(validation.gather([i]).numpy() for i in samples),
    )
    write_json(
        output / "trained.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "banks": reference(workspace, banks_path / "banks.json", private=private),
            "stage": stage,
            "config": plan,
            "checkpoint": artifact,
            "onnx": onnx,
            "best_epoch": epoch,
            "history": history,
            "nominal": count_nominal(model, (1, 3, 96, 96)),
            "provenance": capture_provenance(
                workspace,
                runtime_packages=("torch", "torchvision", "numpy", "Pillow", "onnx", "onnxruntime"),
            ),
            "device": capture_device_profile(),
            "calibration_or_test_loaded": False,
        },
    )
    close(output)
    return output


def calibrate(workspace, protocol_path, banks_path, training_path):
    protocol, private = load(workspace, protocol_path)
    banks, _ = read_document(workspace, banks_path, "banks.json")
    trained, _ = read_document(workspace, training_path, "trained.json")
    if trained["banks"] != reference(workspace, banks_path / "banks.json", private=private):
        raise ValueError("training/calibration bank mismatch")
    bank = load_bank(workspace, Path(banks["banks"]["calibration"]["path"]).parent)
    if any(r["role"] != "calibration" for r in bank.rows):
        raise ValueError("calibration bank has wrong source roles")
    rows = predictions(workspace, trained["onnx"], bank)
    output = reserve(workspace, "camera_pv_transfer_decision", private)
    write_json(
        output / "decision.json",
        {
            **select_threshold(rows, protocol["threshold_rule"]),
            "rule": protocol["threshold_rule"],
            "predictions": rows,
            "stage": trained["stage"],
            "trained": reference(workspace, training_path / "trained.json", private=private),
            "protocol": trained["protocol"],
            "test_decoded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze").add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/transfer_plan.json")
    )
    for name in ("prepare", "run", "calibrate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--protocol", type=Path, required=True)
        if name != "prepare":
            cmd.add_argument("--banks", type=Path, required=True)
        if name == "calibrate":
            cmd.add_argument("--training", type=Path, required=True)
        if name == "run":
            cmd.add_argument(
                "--stage",
                choices=("mobilenet_existing", "mobilenet_expanded", "intermediate_expanded"),
                default="mobilenet_existing",
            )
            cmd.add_argument("--warm-start", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "freeze":
        output = freeze(root, args.plan)
    elif args.command == "prepare":
        output = prepare(root, args.protocol)
    elif args.command == "run":
        output = run(root, args.protocol, args.banks, args.stage, args.warm_start)
    else:
        output = calibrate(root, args.protocol, args.banks, args.training)
    print(output.relative_to(root).as_posix(), flush=True)


if __name__ == "__main__":
    main()
