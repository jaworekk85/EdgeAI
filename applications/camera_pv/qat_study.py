"""One fixed CPU MobileNet QAT fine-tune, export, calibration and paired review."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.mobilenet_int8 import assess, calibrate, load, require_paired
from applications.camera_pv.multiview import check_refs, selection_key
from applications.camera_pv.qat_model import (
    build_model,
    export_integer,
    grid_hashes,
    integer_payload,
    parameter_hashes,
)
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import MEAN, STD, load_bank
from applications.camera_pv.transfer_study import predictions
from edge_ai.compression.recipe import CompressionDetails, CompressionRecipe
from edge_ai.compression.spec import CompressionSpec
from edge_ai.compression.verification import (
    finish,
    probe_onnx,
    reserve_directory,
    verify_prepared_identity,
)
from edge_ai.datasets.classification import ClassificationManifest
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict


def freeze(workspace, plan_path):
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    parent = load(workspace, Path(plan["parent_protocol"]))
    assets, _ = read_document(workspace, Path(plan["initialization_inputs"]), "inputs.json")
    if assets["protocol"] != reference(workspace, Path(plan["parent_protocol"]) / "protocol.json"):
        raise ValueError("QAT initialization sources belong to another parent")
    expected = dict(
        seed=7,
        epochs=6,
        fixed_grids=True,
        learning_rate=1e-5,
        weight_decay=1e-4,
        batch_size=128,
        warmup_batch_size=32,
        brightness_delta=0.15,
        training_threads=4,
        timing_samples=256,
        timing_repetitions=3,
        timing_warmup=20,
    )
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("QAT plan differs from the bounded fine-tuning recipe")
    ptq, _ = read_document(workspace, Path(plan["ptq_prepared"]), "prepared.json")
    previous, _ = read_document(workspace, Path(plan["ptq_assessment"]), "report.json")
    if previous["prepared"] != reference(workspace, Path(plan["ptq_prepared"]) / "prepared.json"):
        raise ValueError("PTQ comparison lineage mismatch")
    inputs = {
        **parent["inputs"],
        "plan": plan_ref,
        "parent_int8_protocol": reference(
            workspace, Path(plan["parent_protocol"]) / "protocol.json"
        ),
        "initialization_inputs": reference(
            workspace, Path(plan["initialization_inputs"]) / "inputs.json"
        ),
        "ptq_prepared": reference(workspace, Path(plan["ptq_prepared"]) / "prepared.json"),
        "ptq_assessment": reference(workspace, Path(plan["ptq_assessment"]) / "report.json"),
        "ptq_predictions": reference(workspace, Path(plan["ptq_assessment"]) / "predictions.json"),
    }
    check_refs(workspace, inputs.values(), False)
    if ptq["float_trained"] != inputs["trained"]:
        raise ValueError("QAT and PTQ must share the same trained FP32 ancestor")
    code = [
        *parent["code"],
        *[
            reference(workspace, Path(p))
            for p in ("applications/camera_pv/qat_study.py", "applications/camera_pv/qat_model.py")
        ],
    ]
    output = reserve(workspace, "camera_pv_qat_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "rule": parent["rule"],
            "fp32_threshold": parent["fp32_threshold"],
            "code": code,
            "quantization": {
                "activation": "original fixed PTQ per-tensor S8 grids",
                "weight": "original fixed per-channel symmetric S8 grids",
                "bias": "original INT32 grids, float64 master bias and identity STE",
                "export": "replace integer initializers in the verified source QDQ graph only",
            },
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def training_sources(bank, sources):
    if any(r["role"] != "train" for r in bank.rows):
        raise ValueError("QAT may fit weights/scales on TRAIN sources only")
    indices = []
    for row in sources:
        index = row["bank_index"]
        if row["role"] != "train" or any(
            row[k] != bank.rows[index][k]
            for k in ("camera", "timestamp", "slot_id", "label", "input_sha256")
        ):
            raise ValueError("observer initialization source identity/role changed")
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate QAT observer initialization target")
    return indices


def exported_validation(workspace, model, bank, probes, directory):
    import torch

    if any(r["role"] != "validation" for r in bank.rows):
        raise ValueError("QAT checkpoint selection requires validation sources")
    model.eval()
    before = grid_hashes(model)
    directory.mkdir()
    parity = export_integer(model, probes, directory / "model.onnx")
    artifact = reference(workspace, directory / "model.onnx")
    rows = predictions(workspace, artifact, bank)
    metrics = {}
    for camera in sorted({r["camera"] for r in rows}):
        subset = [r for r in rows if r["camera"] == camera]
        labels = [r["label"] for r in subset]
        loss = torch.nn.functional.cross_entropy(
            torch.tensor([r["logits"] for r in subset]), torch.tensor(labels)
        )
        metrics[camera] = {
            "loss": float(loss),
            "metrics": occupancy_metrics(labels, [r["argmax"] for r in subset]),
        }
    if before != grid_hashes(model):
        raise ValueError("validation updated QAT observer state")
    return metrics, {"onnx": artifact, "parity": parity}


def train(workspace, protocol_path):
    import psutil
    import torch

    protocol = load(workspace, protocol_path)
    plan, inputs = protocol["plan"], protocol["inputs"]
    torch.set_num_threads(plan["training_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["seed"])
    affinity = psutil.Process().cpu_affinity()
    chosen = [i for i in (0, 2, 4, 6) if i in affinity]
    if len(chosen) == 4:
        psutil.Process().cpu_affinity(chosen)
    original, _ = read_document(workspace, Path(inputs["trained"]["path"]).parent, "trained.json")
    assets, _ = read_document(
        workspace, Path(inputs["initialization_inputs"]["path"]).parent, "inputs.json"
    )
    banks, _ = read_document(workspace, Path(inputs["banks"]["path"]).parent, "banks.json")
    training = load_bank(workspace, Path(inputs["train"]["path"]).parent)
    validation = load_bank(workspace, Path(inputs["validation"]["path"]).parent)
    init_indices = training_sources(training, assets["scale_sources"])
    epoch_indices = banks["epoch_bank_indices"]
    if len(epoch_indices) != 48000 or any(i < 0 or i >= len(training.rows) for i in epoch_indices):
        raise ValueError("QAT must retain the frozen 48000-entry TRAIN epoch bank")
    probe_indices = [r["bank_index"] for r in assets["verification_sources"]]
    for row, index in zip(assets["verification_sources"], probe_indices):
        if (
            row["role"] != "validation"
            or row["input_sha256"] != validation.rows[index]["input_sha256"]
        ):
            raise ValueError("export verification source changed")
    probes = tuple(validation.gather([i]).numpy() for i in probe_indices)
    output = reserve(workspace, "camera_pv_qat_training", False)
    ptq, _ = read_document(workspace, Path(inputs["ptq_prepared"]["path"]).parent, "prepared.json")
    verify_prepared_identity(from_dict(ArtifactIdentity, ptq["onnx"]), workspace)
    model = build_model(workspace, ptq["onnx"])
    initial_parameters, initial_grids = parameter_hashes(model), grid_hashes(model)

    gate_indices = init_indices[: plan["warmup_batch_size"]]
    loss = torch.nn.functional.cross_entropy(
        model(training.gather(gate_indices)),
        torch.tensor([training.rows[i]["label"] for i in gate_indices]),
    )
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if (
        not gradients
        or not all(torch.isfinite(g).all() for g in gradients)
        or not any(g.abs().sum() > 0 for g in gradients)
    ):
        raise ValueError("QAT backward graph has no finite nonzero gradients")
    model.zero_grad(set_to_none=True)
    if parameter_hashes(model) != initial_parameters:
        raise ValueError("backward-only gate changed source weights")
    initial_validation, export_gate = exported_validation(
        workspace, model, validation, probes, output / "export_gate"
    )
    if not export_gate["parity"]["initial_integer_codes_equal"]:
        raise ValueError("initial QAT export changed source integer codes")
    gate_evidence = probe_onnx(output / "export_gate/model.onnx", probes, workspace, quantized=True)
    write_json(
        output / "gate.json",
        {
            "initial_integer_codes_equal": export_gate["parity"]["initial_integer_codes_equal"],
            "backward_loss": float(loss.detach()),
            "backward_only_weights_unchanged": True,
            "fixed_source_grids_unchanged": grid_hashes(model) == initial_grids,
            "initial_validation": initial_validation,
            "integer_export": export_gate,
            "integer_kernel_evidence": gate_evidence,
            "inherited_grid_sources": inputs["initialization_inputs"],
            "test_or_calibration_loaded": False,
        },
    )
    print(
        "QAT export/backward gates passed; initial validation",
        selection_key(initial_validation),
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim > 1],
                "weight_decay": plan["weight_decay"],
            },
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=plan["learning_rate"],
    )
    generator = torch.Generator().manual_seed(plan["seed"])
    best_key, best_state, best_epoch, history = None, None, None, []
    best_export = None
    flush = torch.set_flush_denormal(True)
    write_json(
        output / "started.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "source_checkpoint": original["checkpoint"],
            "plan": plan,
            "initial_parameter_hashes": initial_parameters,
            "initial_grid_hashes": initial_grids,
            "source_ptq": inputs["ptq_prepared"],
            "affinity": psutil.Process().cpu_affinity(),
            "flush_denormal_supported": flush,
        },
    )
    try:
        for epoch in range(1, plan["epochs"] + 1):
            started = perf_counter()
            model.train()
            order = torch.randperm(len(epoch_indices), generator=generator).tolist()
            loss_sum = 0.0
            for start in range(0, len(order), plan["batch_size"]):
                ix = [epoch_indices[i] for i in order[start : start + plan["batch_size"]]]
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
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(
                    model(batch), torch.tensor([training.rows[i]["label"] for i in ix])
                )
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite QAT training loss")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(ix)
                if start and start // plan["batch_size"] % 60 == 0:
                    print("QAT", epoch, f"trained {start}/{len(order)}", flush=True)
            if grid_hashes(model) != initial_grids:
                raise ValueError("QAT changed its fixed source grids")
            metrics, exported = exported_validation(
                workspace, model, validation, probes, output / f"epoch_{epoch:03d}_onnx"
            )
            key = selection_key(metrics)
            if best_key is None or key > best_key:
                best_key, best_epoch = key, epoch
                best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
                best_export = exported
            entry = {
                "epoch": epoch,
                "observers_updating": False,
                "checkpoint_eligible": True,
                "train_loss": loss_sum / len(order),
                "validation_integer_model": metrics,
                "validation_onnx": exported,
                "selection_key": key,
                "elapsed_s": perf_counter() - started,
                "fixed_source_grids_unchanged": grid_hashes(model) == initial_grids,
                "validation_observers_unchanged": True,
                "grid_frozen": True,
            }
            history.append(entry)
            write_json(output / f"epoch_{epoch:03d}.json", entry)
            print(
                f"QAT epoch {epoch}: worst/mean BA {key[0]:.4f}/{key[1]:.4f}; "
                f"{entry['elapsed_s']:.1f}s; grids=fixed",
                flush=True,
            )
    finally:
        torch.set_flush_denormal(False)
    model.load_state_dict(best_state, strict=True)
    model.eval()
    changed = [
        name for name, value in parameter_hashes(model).items() if value != initial_parameters[name]
    ]
    if not changed:
        raise ValueError("QAT fine-tuning changed no learned parameters")
    checkpoint = output / "weights_qat.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    checkpoint_id = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    root = reserve_directory(output / "onnx", workspace)
    source_onnx = workspace / best_export["onnx"]["path"]
    if sha256_file(source_onnx) != best_export["onnx"]["sha256"]:
        raise ValueError("selected validation graph changed")
    with (root / "model.onnx").open("xb") as stream:
        stream.write(source_onnx.read_bytes())
    parity = best_export["parity"]
    payload = integer_payload(root / "model.onnx")
    evidence = probe_onnx(root / "model.onnx", probes, workspace, quantized=True)
    initialization = from_dict(ClassificationManifest, assets["calibration"])
    ptq, _ = read_document(workspace, Path(inputs["ptq_prepared"]["path"]).parent, "prepared.json")
    details = CompressionDetails(
        CompressionRecipe("parking_mobile_qat", "int8"),
        checkpoint_id,
        tuple(payload["weight_names"]),
        payload["int8_weight_elements"],
        ptq["nominal"]["details"]["total_weight_elements"],
        "Fixed-grid QAT: inherited S8 activation/per-channel S8 matrix and INT32 bias grids. "
        "The embedded 1056 TRAIN manifest describes the unchanged source scale calibration. "
        "Float masters start at dequantized PTQ weights; STE learns weights on the frozen "
        "full TRAIN bank. No scale fitting, BN updates or graph conversion at export; "
        "floating I/O/nonquantized ONNX operations remain.",
        package_versions(("torch", "torchvision", "onnx", "onnxruntime", "numpy")),
        calibration_manifest=initialization,
        kernel_evidence=evidence,
    )
    identity = ArtifactIdentity(
        (root / "model.onnx").relative_to(workspace).as_posix(),
        sha256_file(root / "model.onnx"),
        "onnx",
        digest,
        {
            "compression_details": to_dict(details),
            "qat_export_parity": parity,
            "settings": protocol["quantization"],
            "qat_sources": {
                "training_bank": inputs["train"],
                "sampler": inputs["banks"],
                "observer_update_epochs": [],
                "frozen_grid_epochs": [1, 2, 3, 4, 5, 6],
                "selected_epoch": best_epoch,
            },
        },
    )
    finish(identity, root)
    verify_prepared_identity(identity, workspace)
    nominal = replace(
        from_dict(CompressionSpec, original["nominal"]),
        parameters=sum(p.numel() for p in model.parameters()),
        counting_method="source architecture partial Conv2d/Linear FLOPs inherited; "
        "actual folded-graph master parameter count; quantization ops excluded",
        method="quantization",
        precision="int8",
        calibration=initialization.digest(),
        kernel_support=True,
        kernel_support_method="observed quantized CPU kernels after QAT integer export",
        details=details,
    )
    write_json(
        output / "trained.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "source_checkpoint": original["checkpoint"],
            "checkpoint": checkpoint_id,
            "best_epoch": best_epoch,
            "history": history,
            "initial_validation": initial_validation,
            "source_parameter_count": original["nominal"]["parameters"],
            "qat_parameter_count": nominal.parameters,
            "batchnorm_handling": "already folded in source PTQ graph; no BN in QAT",
            "changed_parameter_tensors": changed,
            "parameter_hashes": parameter_hashes(model),
            "fixed_source_grids_unchanged": grid_hashes(model) == initial_grids,
            "frozen_observer_hashes": grid_hashes(model),
            "full_training_bank": inputs["train"],
            "epoch_sampler": inputs["banks"],
            "device": capture_device_profile(),
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "torchvision", "numpy")
            ),
        },
    )
    write_json(
        output / "prepared.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "float_trained": inputs["trained"],
            "qat_training": reference(workspace, output / "trained.json"),
            "onnx": identity,
            "nominal": nominal,
            "graph": {
                **payload,
                "scope": "QAT-derived ONNX with stored S8 matrices and fixed S8 activation grids; "
                "CPU integer kernels observed, floating I/O/nonquantized operators retained. "
                "Not an ESP-DL compilation or MCU memory/energy measurement.",
            },
            "scale_inputs": inputs["initialization_inputs"],
            "test_or_calibration_loaded": False,
            "device": capture_device_profile(),
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def review(workspace, protocol_path, prepared_path, decision_path):
    protocol = load(workspace, protocol_path)
    paired_path = assess(workspace, protocol_path, prepared_path, decision_path)
    paired, _ = read_document(workspace, paired_path, "report.json")
    ptq, _ = read_document(
        workspace, Path(protocol["inputs"]["ptq_assessment"]["path"]).parent, "report.json"
    )
    old_rows = json.loads((workspace / protocol["inputs"]["ptq_predictions"]["path"]).read_text())[
        "rows"
    ]
    new_rows = json.loads((paired_path / "predictions.json").read_text())["rows"]
    require_paired(old_rows, new_rows)
    output = reserve(workspace, "camera_pv_qat_review", False)
    metrics = {
        "fp32": paired["metrics"]["fp32"],
        "ptq": ptq["metrics"]["int8_original_cut"],
        "qat": paired["metrics"]["int8_calibrated_cut"],
    }
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "qat_assessment": reference(workspace, paired_path / "report.json"),
            "ptq_assessment": protocol["inputs"]["ptq_assessment"],
            "metrics": metrics,
            "timing_paired_fp32_qat": paired["timing"],
            "scope": protocol["plan"]["scope"],
            "provenance": capture_provenance(workspace),
        },
    )
    lines = [
        "# MobileNet QAT review",
        "",
        protocol["plan"]["scope"],
        "",
        "| Model | UFPR04 accuracy | UFPR05 accuracy | PUCPR accuracy | CNR accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, values in metrics.items():
        numbers = " | ".join(
            f"{values[c]['argmax']['accuracy']:.2%}"
            for c in ("UFPR04", "UFPR05", "PUCPR", "CNR_all")
        )
        lines.append(f"| {name} | {numbers} |")
    lines += [
        "",
        f"QAT threshold: {paired['int8_threshold']}; see the paired assessment for "
        "per-camera false-free risk, recall, size and timing. PTQ is shown as a retained "
        "failed comparison; its original FP32 cut is not an accepted operating policy.",
        "",
        "CPU timing is paired only for FP32/QAT in the new run; old PTQ timing is not "
        "combined as if measured in the same session. No energy or MCU fit claim.",
        "",
        f"Paired report: `{(paired_path / 'report.md').relative_to(workspace).as_posix()}`.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "train", "calibrate", "assess"))
    parser.add_argument("--plan", type=Path, default=Path("applications/camera_pv/qat_plan.json"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "freeze":
        result = freeze(workspace, args.plan)
    elif args.command == "train":
        result = train(workspace, args.protocol)
    elif args.command == "calibrate":
        result = calibrate(workspace, args.protocol, args.prepared)
    else:
        result = review(workspace, args.protocol, args.prepared, args.decision)
    print(result.relative_to(workspace).as_posix(), flush=True)
