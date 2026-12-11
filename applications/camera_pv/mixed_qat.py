"""CPU-limited QAT of the mixed graph, keeping its FP32 prefix and grids frozen."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mixed_precision import require_inputs, verify_prefix
from applications.camera_pv.mixed_qat_export import exported_validation
from applications.camera_pv.mobilenet_int8 import (
    assess,
    calibrate,
    graph_storage,
    load,
    require_paired,
)
from applications.camera_pv.multiview import check_refs, selection_key
from applications.camera_pv.qat_model import (
    build_model,
    grid_hashes,
    integer_payload,
    parameter_hashes,
)
from applications.camera_pv.qat_resume import same_graph
from applications.camera_pv.qat_study import training_sources
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import MEAN, STD, load_bank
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


def freeze(workspace: Path, plan_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    expected = dict(
        epochs=3,
        batch_size=128,
        learning_rate=1e-5,
        weight_decay=1e-4,
        brightness_delta=0.15,
        training_threads=2,
        seed=7,
        priority="below_normal",
        preferred_cpu_affinity=[4, 6],
        minimum_available_gib=4,
        timing_samples=256,
        timing_repetitions=3,
        timing_warmup=20,
    )
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("mixed QAT differs from the bounded CPU trial")
    parent = load(workspace, Path(plan["parent_protocol"]))
    source, _ = read_document(workspace, Path(plan["mixed_prepared"]), "prepared.json")
    if source["protocol"] != reference(workspace, Path(plan["parent_protocol"]) / "protocol.json"):
        raise ValueError("mixed source belongs to another protocol")
    assessment, _ = read_document(workspace, Path(plan["mixed_assessment"]), "report.json")
    if assessment["prepared"] != reference(
        workspace, Path(plan["mixed_prepared"]) / "prepared.json"
    ):
        raise ValueError("mixed baseline assessment mismatch")
    inputs = {
        **parent["inputs"],
        "plan": plan_ref,
        "mixed_protocol": reference(workspace, Path(plan["parent_protocol"]) / "protocol.json"),
        "mixed_prepared": reference(workspace, Path(plan["mixed_prepared"]) / "prepared.json"),
        "mixed_assessment": reference(workspace, Path(plan["mixed_assessment"]) / "report.json"),
        "mixed_assessment_predictions": reference(
            workspace, Path(plan["mixed_assessment"]) / "predictions.json"
        ),
        "initial_gate_diagnostic": reference(
            workspace, Path(plan["initial_gate_diagnostic"]) / "report.json"
        ),
    }
    check_refs(workspace, inputs.values(), False)
    output = reserve(workspace, "camera_pv_mixed_qat_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "rule": parent["rule"],
            "fp32_threshold": parent["fp32_threshold"],
            "protected_nodes": parent["protected_nodes"],
            "protect_activations": parent["plan"]["protect_activations"],
            "code": [
                *parent["code"],
                *[
                    reference(workspace, Path(p))
                    for p in (
                        "applications/camera_pv/mixed_qat.py",
                        "applications/camera_pv/mixed_qat_export.py",
                        "applications/camera_pv/qat_model.py",
                        "applications/camera_pv/qat_export.py",
                        "applications/camera_pv/qat_resume.py",
                        "applications/camera_pv/qat_study.py",
                    )
                ],
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def configure_cpu(plan: dict) -> dict:
    import psutil
    import torch

    available = psutil.virtual_memory().available / 2**30
    if available < plan["minimum_available_gib"]:
        raise RuntimeError("insufficient available host RAM for the bounded CPU trial")
    torch.set_num_threads(plan["training_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["seed"])
    process = psutil.Process()
    allowed = process.cpu_affinity()
    selected = plan["preferred_cpu_affinity"]
    if not all(i in allowed for i in selected):
        selected = allowed[::2][: plan["training_threads"]]
    process.cpu_affinity(selected)
    process.nice(
        psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS") else 10
    )
    return {
        "threads": torch.get_num_threads(),
        "affinity": process.cpu_affinity(),
        "priority": int(process.nice()),
        "available_gib_before_loading": available,
        "tensor_device": "cpu",
        "torch_build": str(torch.__version__),
        "cuda_model_allocations": 0,
    }


def augment(batch, generator, brightness: float):
    import torch

    flip = torch.rand(len(batch), generator=generator) < 0.5
    batch[flip] = batch[flip].flip(-1)
    mean, std = batch.new_tensor(MEAN).view(1, 3, 1, 1), batch.new_tensor(STD).view(1, 3, 1, 1)
    factors = 1 + (torch.rand((len(batch), 1, 1, 1), generator=generator) * 2 - 1) * brightness
    return (((batch * std + mean) * factors).clamp(0, 1) - mean) / std


def train(workspace: Path, protocol_path: Path) -> Path:
    import onnx
    import torch

    protocol = load(workspace, protocol_path)
    plan, inputs = protocol["plan"], protocol["inputs"]
    resources = configure_cpu(plan)
    source, _ = read_document(
        workspace, Path(inputs["mixed_prepared"]["path"]).parent, "prepared.json"
    )
    verify_prepared_identity(from_dict(ArtifactIdentity, source["onnx"]), workspace)
    assets, _ = read_document(
        workspace, Path(inputs["initialization_inputs"]["path"]).parent, "inputs.json"
    )
    require_inputs(assets, protocol)
    banks, _ = read_document(workspace, Path(inputs["banks"]["path"]).parent, "banks.json")
    training = load_bank(workspace, Path(inputs["train"]["path"]).parent)
    validation = load_bank(workspace, Path(inputs["validation"]["path"]).parent)
    gate_indices = training_sources(training, assets["scale_sources"])[:32]
    indices = banks["epoch_bank_indices"]
    if len(indices) != 48000 or any(i < 0 or i >= len(training.rows) for i in indices):
        raise ValueError("frozen TRAIN epoch sampler changed")
    for row in assets["verification_sources"]:
        expected = validation.rows[row["bank_index"]]
        if row["role"] != "validation" or any(
            row[k] != expected[k]
            for k in ("camera", "timestamp", "slot_id", "label", "input_sha256")
        ):
            raise ValueError("VAL verification source changed")
    probes = tuple(
        validation.gather([r["bank_index"]]).numpy() for r in assets["verification_sources"]
    )
    model = build_model(workspace, source["onnx"])
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("mixed QAT must remain on CPU")
    initial_parameters, initial_grids = parameter_hashes(model), grid_hashes(model)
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
        raise ValueError("no finite nonzero gradients in mixed QAT backward gate")
    model.zero_grad(set_to_none=True)
    if parameter_hashes(model) != initial_parameters or grid_hashes(model) != initial_grids:
        raise ValueError("backward-only gate changed source state")
    output = reserve(workspace, "camera_pv_mixed_qat", False)
    initial_validation, initial_export = exported_validation(
        workspace, model, validation, probes, output / "initial_onnx", source["onnx"]
    )
    if not initial_export["parity"]["initial_integer_codes_equal"]:
        raise ValueError("initial export changed source integer codes")
    write_json(
        output / "started.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "source_mixed": inputs["mixed_prepared"],
            "resources": resources,
            "initial_parameter_hashes": initial_parameters,
            "initial_buffer_hashes": initial_grids,
            "initial_validation": initial_validation,
            "initial_export": initial_export,
            "backward_gate_loss": float(loss.detach()),
            "test_or_threshold_calibration_loaded": False,
        },
    )
    print(
        "Mixed QAT gates passed; CPU",
        resources,
        "initial VAL",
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
    history, best_key, best_export, best_epoch = [], None, None, None
    torch.set_flush_denormal(True)
    try:
        for epoch in range(1, plan["epochs"] + 1):
            started = perf_counter()
            model.train()
            order = torch.randperm(len(indices), generator=generator).tolist()
            loss_sum = 0.0
            for start in range(0, len(order), plan["batch_size"]):
                ix = [indices[i] for i in order[start : start + plan["batch_size"]]]
                batch = augment(training.gather(ix), generator, plan["brightness_delta"])
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(
                    model(batch), torch.tensor([training.rows[i]["label"] for i in ix])
                )
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite mixed QAT loss")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(ix)
                if start and start // plan["batch_size"] % 60 == 0:
                    print("Mixed QAT", epoch, f"trained {start}/48000", flush=True)
            if grid_hashes(model) != initial_grids:
                raise ValueError("QAT changed frozen prefix/grids/constants")
            state_path = output / f"epoch_{epoch:03d}_state.pt"
            with state_path.open("xb") as stream:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "generator": generator.get_state(),
                        "epoch": epoch,
                    },
                    stream,
                )
            entry = {
                "epoch": epoch,
                "train_loss": loss_sum / len(indices),
                "state": reference(workspace, state_path),
                "frozen_buffers_unchanged": True,
            }
            try:
                metrics, exported = exported_validation(
                    workspace,
                    model,
                    validation,
                    probes,
                    output / f"epoch_{epoch:03d}_onnx",
                    source["onnx"],
                )
            except ValueError as error:
                if "QAT export exceeds" not in str(error):
                    raise
                entry["export_rejected"] = str(error)
                print("Mixed QAT epoch", epoch, "export rejected; full state retained", flush=True)
            else:
                same_graph(workspace, source["onnx"], exported["onnx"])
                key = selection_key(metrics)
                entry.update(
                    validation_integer_model=metrics, validation_onnx=exported, selection_key=key
                )
                if best_key is None or key > best_key:
                    best_key, best_epoch, best_export = key, epoch, exported
                print(
                    f"Mixed QAT epoch {epoch}: worst/mean BA {key[0]:.4f}/{key[1]:.4f}", flush=True
                )
            entry["elapsed_s"] = perf_counter() - started
            history.append(entry)
            write_json(output / f"epoch_{epoch:03d}.json", entry)
    finally:
        torch.set_flush_denormal(False)
    if best_export is None:
        write_json(
            output / "rejected.json",
            {
                "status": "no_valid_trained_export",
                "history": history,
                "protocol": reference(workspace, protocol_path / "protocol.json"),
                "resources": resources,
                "test_or_threshold_calibration_loaded": False,
                "provenance": capture_provenance(workspace),
            },
        )
        close(output)
        return output
    selected_state = output / f"epoch_{best_epoch:03d}_state.pt"
    model.load_state_dict(
        torch.load(selected_state, map_location="cpu", weights_only=True)["model"]
    )
    checkpoint = output / "weights_qat.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    model.export(output / "checkpoint_roundtrip.onnx")
    if sha256_file(output / "checkpoint_roundtrip.onnx") != best_export["onnx"]["sha256"]:
        raise ValueError("selected master checkpoint does not reproduce its validated ONNX")
    changed = same_graph(workspace, source["onnx"], best_export["onnx"])
    if not changed:
        raise ValueError("QAT changed no published integer weights/biases")
    original = onnx.load(str(workspace / inputs["fp32_preprocessed"]["path"]))
    derived = onnx.load(str(workspace / best_export["onnx"]["path"]))
    coverage = verify_prefix(
        original, derived, protocol["protect_activations"], protocol["protected_nodes"]
    )
    digest = sha256_file(checkpoint)
    checkpoint_id = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    root = reserve_directory(output / "onnx", workspace)
    with (root / "model.onnx").open("xb") as stream:
        stream.write((workspace / best_export["onnx"]["path"]).read_bytes())
    payload = integer_payload(root / "model.onnx")
    evidence = probe_onnx(root / "model.onnx", probes, workspace, quantized=True)
    initialization = from_dict(ClassificationManifest, assets["calibration"])
    scope = (
        "Mixed QAT: bit-identical frozen FP32 prefix; learned INT8 matrices and INT32 biases "
        "with inherited fixed grids. CPU integer kernels observed, other float operators retained; "
        "not MCU compilation, measured energy or an all-integer model."
    )
    details = CompressionDetails(
        CompressionRecipe("parking_mixed_qat", "int8"),
        checkpoint_id,
        tuple(payload["weight_names"]),
        payload["int8_weight_elements"],
        source["nominal"]["details"]["total_weight_elements"],
        scope,
        package_versions(("torch", "onnx", "onnxruntime", "numpy")),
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
            "fp32_prefix": coverage,
            "qat_export_parity": best_export["parity"],
            "source_mixed": inputs["mixed_prepared"],
            "selected_epoch": best_epoch,
            "checkpoint_roundtrip_byte_identical": True,
        },
    )
    finish(identity, root)
    verify_prepared_identity(identity, workspace)
    nominal = replace(
        from_dict(CompressionSpec, source["nominal"]),
        details=details,
        calibration=initialization.digest(),
        kernel_support_method="observed integer CPU kernels after mixed QAT",
    )
    write_json(
        output / "trained.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "source_mixed": inputs["mixed_prepared"],
            "checkpoint": checkpoint_id,
            "optimizer_checkpoint": reference(workspace, selected_state),
            "best_epoch": best_epoch,
            "history": history,
            "initial_validation": initial_validation,
            "changed_integer_tensors": changed,
            "trainable_master_parameters": sum(p.numel() for p in model.parameters()),
            "full_architecture_nominal_parameters": nominal.parameters,
            "frozen_prefix_and_grids_unchanged": grid_hashes(model) == initial_grids,
            "resources": resources,
            "checkpoint_roundtrip_byte_identical": True,
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "onnx", "onnxruntime", "numpy")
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
            "graph": {**graph_storage(root / "model.onnx"), **coverage, "scope": scope},
            "scale_inputs": inputs["initialization_inputs"],
            "test_or_threshold_calibration_loaded": False,
            "device": capture_device_profile(),
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def review(workspace, protocol_path, prepared_path, decision_path):
    protocol = load(workspace, protocol_path)
    result = assess(workspace, protocol_path, prepared_path, decision_path)
    paired, _ = read_document(workspace, result, "report.json")
    current = json.loads((result / "predictions.json").read_text(encoding="utf-8"))["rows"]
    metrics = {"fp32": paired["metrics"]["fp32"]}
    for name in ("ptq", "qat", "mixed"):
        old, _ = read_document(
            workspace, Path(protocol["inputs"][name + "_assessment"]["path"]).parent, "report.json"
        )
        rows = json.loads(
            (workspace / protocol["inputs"][name + "_assessment_predictions"]["path"]).read_text(
                encoding="utf-8"
            )
        )["rows"]
        require_paired(rows, current)
        metrics[name] = old["metrics"][
            "int8_original_cut" if name == "ptq" else "int8_calibrated_cut"
        ]
    metrics["mixed_qat"] = paired["metrics"]["int8_calibrated_cut"]
    output = reserve(workspace, "camera_pv_mixed_qat_review", False)
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "assessment": reference(workspace, result / "report.json"),
            "metrics": metrics,
            "paired_cpu_timing": paired["timing"],
            "scope": protocol["plan"]["scope"],
            "provenance": capture_provenance(workspace),
        },
    )
    lines = [
        "# Mixed QAT review",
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
        f"Calibrated mixed-QAT threshold: {paired['int8_threshold']}. CPU timings are paired "
        "only for FP32 and this candidate; old timings are not paired. "
        "No fresh test, MCU or energy claim.",
        "",
        f"Assessment: `{(result / 'report.md').relative_to(workspace).as_posix()}`.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "train", "calibrate", "assess"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/mixed_qat_plan.json")
    )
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
