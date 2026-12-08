"""Recover two completed QAT epochs and finish the four authorized epochs."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mobilenet_int8 import calibrate, load
from applications.camera_pv.multiview import check_refs, selection_key
from applications.camera_pv.qat_export import exported_validation
from applications.camera_pv.qat_model import (
    build_model,
    grid_hashes,
    integer_payload,
    parameter_hashes,
)
from applications.camera_pv.qat_study import review, training_sources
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


def same_graph(workspace, parent, candidate):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    check_refs(
        workspace, ({k: ref[k] for k in ("path", "sha256")} for ref in (parent, candidate)), False
    )
    a, b = [onnx.load(str(workspace / x["path"])).graph for x in (parent, candidate)]
    if (
        [n.SerializeToString() for n in a.node] != [n.SerializeToString() for n in b.node]
        or [n.SerializeToString() for n in a.input] != [n.SerializeToString() for n in b.input]
        or [n.SerializeToString() for n in a.output] != [n.SerializeToString() for n in b.output]
    ):
        raise ValueError("recovered model changed graph operators/interfaces")
    aa, bb = [{t.name: numpy_helper.to_array(t) for t in g.initializer} for g in (a, b)]
    allowed = set(build_model(workspace, parent).specs)
    if aa.keys() != bb.keys():
        raise ValueError("recovered model changed initializer names")
    changed = []
    for name in aa:
        x, y = aa[name], bb[name]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("recovered model changed tensor type/shape")
        if not np.array_equal(x, y):
            if name not in allowed:
                raise ValueError("recovered model changed fixed scales/constants")
            changed.append(name)
    return changed


def freeze(workspace, plan_path):
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text())
    parent = load(workspace, Path(plan["interrupted_protocol"]))
    if plan["remaining_epochs"] != 4 or any(
        plan[k] != v for k, v in parent["plan"].items() if k != "scope"
    ):
        raise ValueError("recovery may not change the authorized training recipe")
    interrupted = Path(plan["interrupted_training"])
    first = json.loads((workspace / interrupted / "epoch_001.json").read_text())
    source = reference(workspace, interrupted / "epoch_002_onnx/model.onnx")
    ptq, _ = read_document(
        workspace, Path(parent["inputs"]["ptq_prepared"]["path"]).parent, "prepared.json"
    )
    if not same_graph(workspace, ptq["onnx"], source):
        raise ValueError("no learned integer values recovered")
    inputs = {
        **parent["inputs"],
        "plan": plan_ref,
        "interrupted_protocol": reference(
            workspace, Path(plan["interrupted_protocol"]) / "protocol.json"
        ),
        "interrupted_gate": reference(workspace, interrupted / "gate.json"),
        "epoch1": reference(workspace, interrupted / "epoch_001.json"),
        "epoch1_onnx": first["validation_onnx"]["onnx"],
        "resume_onnx": source,
        "rounding_diagnostic": reference(
            workspace, Path(plan["rounding_diagnostic"]) / "report.json"
        ),
    }
    check_refs(workspace, inputs.values(), False)
    output = reserve(workspace, "camera_pv_qat_resume_protocol", False)
    write_json(
        output / "protocol.json",
        {
            **parent,
            "plan": plan,
            "inputs": inputs,
            "code": [
                *parent["code"],
                *[
                    reference(workspace, Path(p))
                    for p in (
                        "applications/camera_pv/qat_resume.py",
                        "applications/camera_pv/qat_export.py",
                    )
                ],
            ],
            "quantization": {
                **parent["quantization"],
                "rounding_guard": "one output grid step + equal probe top1",
            },
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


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
    if all(i in affinity for i in (0, 2, 4, 6)):
        psutil.Process().cpu_affinity([0, 2, 4, 6])
    original, _ = read_document(workspace, Path(inputs["trained"]["path"]).parent, "trained.json")
    ptq, _ = read_document(workspace, Path(inputs["ptq_prepared"]["path"]).parent, "prepared.json")
    assets, _ = read_document(
        workspace, Path(inputs["initialization_inputs"]["path"]).parent, "inputs.json"
    )
    banks, _ = read_document(workspace, Path(inputs["banks"]["path"]).parent, "banks.json")
    training = load_bank(workspace, Path(inputs["train"]["path"]).parent)
    validation = load_bank(workspace, Path(inputs["validation"]["path"]).parent)
    training_sources(training, assets["scale_sources"])
    epoch_indices = banks["epoch_bank_indices"]
    if len(epoch_indices) != 48000:
        raise ValueError("TRAIN sampler changed")
    for row in assets["verification_sources"]:
        if (
            row["role"] != "validation"
            or row["input_sha256"] != validation.rows[row["bank_index"]]["input_sha256"]
        ):
            raise ValueError("verification probe identity/role changed")
    probes = tuple(
        validation.gather([r["bank_index"]]).numpy() for r in assets["verification_sources"]
    )
    output = reserve(workspace, "camera_pv_qat_resumed_training", False)
    initial_parameters = parameter_hashes(build_model(workspace, ptq["onnx"]))
    initial_validation = json.loads((workspace / inputs["interrupted_gate"]["path"]).read_text())[
        "initial_validation"
    ]
    history = []
    best_key, best_epoch, best_export = None, None, None
    for epoch, artifact in ((1, inputs["epoch1_onnx"]), (2, inputs["resume_onnx"])):
        recovered = build_model(workspace, artifact)
        same_graph(workspace, ptq["onnx"], artifact)
        metrics, exported = exported_validation(
            workspace, recovered, validation, probes, output / f"epoch_{epoch:03d}_onnx"
        )
        if not exported["parity"]["initial_integer_codes_equal"]:
            raise ValueError("recovery changed integer codes")
        entry = {
            "epoch": epoch,
            "recovered_integer_artifact": artifact,
            "validation_integer_model": metrics,
            "validation_onnx": exported,
            "selection_key": selection_key(metrics),
            "optimizer_state_available": False,
        }
        history.append(entry)
        write_json(output / f"epoch_{epoch:03d}.json", entry)
        if best_key is None or selection_key(metrics) > best_key:
            best_key, best_epoch, best_export = selection_key(metrics), epoch, exported
        print("Recovered QAT epoch", epoch, "worst/mean BA", selection_key(metrics)[:2], flush=True)
    model = build_model(workspace, inputs["resume_onnx"])
    initial_grids = grid_hashes(model)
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
    # Replay only random draws to retain the uninterrupted epoch3-6 input order/augmentation.
    for _ in range(2):
        torch.randperm(len(epoch_indices), generator=generator)
        for start in range(0, len(epoch_indices), plan["batch_size"]):
            n = min(plan["batch_size"], len(epoch_indices) - start)
            torch.rand(n, generator=generator)
            torch.rand((n, 1, 1, 1), generator=generator)
    write_json(
        output / "started.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "resume_onnx": inputs["resume_onnx"],
            "optimizer_restarted": True,
            "masters_reconstructed_from_integer_weights": True,
            "epoch3_random_draws_continued": True,
        },
    )
    torch.set_flush_denormal(True)
    try:
        for epoch in range(3, 7):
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
                    print("QAT", epoch, f"trained {start}/48000", flush=True)
            if grid_hashes(model) != initial_grids:
                raise ValueError("QAT changed fixed grid state")
            # Persist before export so a guard failure cannot lose learned weights or optimizer.
            durable = output / f"epoch_{epoch:03d}_state.pt"
            with durable.open("xb") as stream:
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
                "train_loss": loss_sum / len(order),
                "state": reference(workspace, durable),
                "fixed_source_grids_unchanged": True,
            }
            try:
                metrics, exported = exported_validation(
                    workspace, model, validation, probes, output / f"epoch_{epoch:03d}_onnx"
                )
            except ValueError as error:
                if "QAT export exceeds" not in str(error):
                    raise
                entry["export_rejected"] = str(error)
                print("QAT epoch", epoch, "export rejected; durable state retained", flush=True)
            else:
                key = selection_key(metrics)
                entry.update(
                    validation_integer_model=metrics, validation_onnx=exported, selection_key=key
                )
                if key > best_key:
                    best_key, best_epoch, best_export = key, epoch, exported
                print(f"QAT epoch {epoch}: worst/mean BA {key[0]:.4f}/{key[1]:.4f}", flush=True)
            entry["elapsed_s"] = perf_counter() - started
            history.append(entry)
            write_json(output / f"epoch_{epoch:03d}.json", entry)
    finally:
        torch.set_flush_denormal(False)
    # The published checkpoint is an exact dequantization of the selected integer model;
    # durable epoch3-6 files above additionally retain actual optimizer/master states.
    model = build_model(workspace, best_export["onnx"])
    changed = [
        name for name, value in parameter_hashes(model).items() if value != initial_parameters[name]
    ]
    changed_integer = same_graph(workspace, ptq["onnx"], best_export["onnx"])
    if not changed_integer:
        raise ValueError("selected QAT model changed no integer weights/biases")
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
            "fixed_source_grids_unchanged": True,
            "changed_integer_tensor_names": changed_integer,
            "optimizer_restarted_after_epoch": 2,
            "checkpoint_kind": "exact dequantization of selected integer model",
            "selected_graph_buffer_hashes": grid_hashes(model),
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "train", "calibrate", "assess"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/qat_resume_plan.json")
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
