"""One PUCPR-specific fine-tune; local threshold-only control and sealed new-day test."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.local_adaptation_data import later_bank, prepare, select_days
from applications.camera_pv.mixed_precision import verify_prefix
from applications.camera_pv.mixed_qat import augment, configure_cpu
from applications.camera_pv.mixed_qat_export import exported_validation
from applications.camera_pv.mobilenet_int8 import load, require_paired
from applications.camera_pv.multiview import (
    check_refs,
    grouped_metrics,
    meets_rule,
    select_threshold,
    selection_key,
)
from applications.camera_pv.official_data import verify_archive
from applications.camera_pv.qat_model import build_model, grid_hashes, integer_payload
from applications.camera_pv.qat_resume import same_graph
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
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


def freeze(workspace: Path, plan_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    expected = dict(
        train_days=3,
        train_frames_per_day=4,
        validation_frames=4,
        calibration_frames_per_day=6,
        test_frames_per_day=12,
        epochs=3,
        batch_size=64,
        learning_rate=1e-5,
        weight_decay=1e-4,
        brightness_delta=0.15,
        training_threads=2,
        seed=7,
        preferred_cpu_affinity=[4, 6],
        minimum_available_gib=4,
    )
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("local adaptation exceeds its one-candidate budget")
    parent = load(workspace, Path(plan["parent_protocol"]))
    source, _ = read_document(workspace, Path(plan["source_prepared"]), "prepared.json")
    source_ref = reference(workspace, Path(plan["source_prepared"]) / "prepared.json")
    decision, _ = read_document(workspace, Path(plan["source_decision"]), "decision.json")
    if (
        source["protocol"] != reference(workspace, Path(plan["parent_protocol"]) / "protocol.json")
        or decision["prepared"] != source_ref
        or decision["threshold"] is None
    ):
        raise ValueError("source model/operating-point lineage mismatch")
    history, _ = read_document(workspace, Path(plan["exclusion_protocol"]), "expansion.json")
    excluded = set(history["excluded_prior_pucpr_days"]) | set(history["fresh_days"])
    if len(excluded) != 12:
        raise ValueError("expected all12 previously inspected PUCPR dates")
    prior_banks = []
    for path in sorted((workspace / "artifacts").glob("camera_pv*/*/bank.json")):
        bank = json.loads(path.read_text(encoding="utf-8"))
        dates = {r["timestamp"][:10] for r in bank.get("rows", []) if r.get("camera") == "PUCPR"}
        if dates:
            excluded.update(dates)
            prior_banks.append(reference(workspace, path))
    catalog_ref = reference(workspace, Path(plan["catalog"]))
    catalog = json.loads((workspace / catalog_ref["path"]).read_text(encoding="utf-8"))
    _, archive = verify_archive(workspace)
    if catalog["camera"] != "PUCPR" or catalog["archive"] != archive:
        raise ValueError("PUCPR catalog/archive mismatch")
    roles = {} if plan.get("reuse_data_protocol") else select_days(catalog, excluded)
    counts = dict(train=4, validation=4, calibration=6, test=12)
    frames = [
        {**f, "camera": "PUCPR", "role": role, "slot_ids": None}
        for role, dates in roles.items()
        for day in dates
        for f in uniform([f for f in catalog["frames"] if f["day"] == day], counts[role])
    ]
    inputs = {
        "plan": plan_ref,
        "parent": reference(workspace, Path(plan["parent_protocol"]) / "protocol.json"),
        "source_prepared": source_ref,
        "source_decision": reference(workspace, Path(plan["source_decision"]) / "decision.json"),
        "catalog": catalog_ref,
        "exclusion_protocol": reference(
            workspace, Path(plan["exclusion_protocol"]) / "expansion.json"
        ),
        "replay_train": parent["inputs"]["train"],
        "retention_validation": parent["inputs"]["validation"],
        "fp32_preprocessed": parent["inputs"]["fp32_preprocessed"],
        "initialization_inputs": parent["inputs"]["initialization_inputs"],
        "source_trained": source["qat_training"],
        **{f"prior_bank_{i}": ref for i, ref in enumerate(prior_banks)},
    }
    if plan.get("reuse_data_protocol"):
        # A pre-fit engineering repair must retain the original dates and banks.
        original_path = Path(plan["reuse_data_protocol"])
        original, _ = read_document(workspace, original_path, "protocol.json")
        if original["plan"] != {k: v for k, v in plan.items() if k != "reuse_data_protocol"}:
            raise ValueError("data recovery cannot change the experiment plan")
        roles, frames = original["roles"], original["frames"]
        excluded, archive = set(original["excluded_prior_days"]), original["archive"]
        inputs = {
            **original["inputs"],
            "plan": plan_ref,
            "data_protocol": reference(workspace, original_path / "protocol.json"),
        }
    check_refs(workspace, inputs.values(), False)
    output = reserve(workspace, "camera_pv_local_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "roles": roles,
            "frames": frames,
            "excluded_prior_days": sorted(excluded),
            "archive": archive,
            "rule": parent["rule"],
            "original_cut": decision["threshold"],
            "protected_nodes": parent["protected_nodes"],
            "protect_activations": parent["protect_activations"],
            "code": [
                *parent["code"],
                *[
                    reference(workspace, Path(p))
                    for p in (
                        "applications/camera_pv/local_adaptation.py",
                        "applications/camera_pv/local_adaptation_data.py",
                        "applications/camera_pv/official_data.py",
                        "applications/camera_pv/transfer_data.py",
                        "applications/camera_pv/roi_inputs.py",
                        "applications/camera_pv/pklot.py",
                    )
                ],
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    print("Frozen local day roles", roles, flush=True)
    return output


def train(workspace: Path, protocol_path: Path, banks_path: Path) -> Path:
    import onnx
    import torch

    protocol = load(workspace, protocol_path)
    plan, inputs = protocol["plan"], protocol["inputs"]
    resources = configure_cpu(plan)
    banks, _ = read_document(workspace, banks_path, "banks.json")
    protocol_ref = reference(workspace, protocol_path / "protocol.json")
    if banks["protocol"] != inputs.get("data_protocol", protocol_ref):
        raise ValueError("local banks belong to another protocol")
    source, _ = read_document(
        workspace, Path(inputs["source_prepared"]["path"]).parent, "prepared.json"
    )
    verify_prepared_identity(from_dict(ArtifactIdentity, source["onnx"]), workspace)
    source_trained, _ = read_document(
        workspace, Path(inputs["source_trained"]["path"]).parent, "trained.json"
    )
    if source["onnx"]["checkpoint_sha256"] != source_trained["checkpoint"]["sha256"]:
        raise ValueError("source master checkpoint mismatch")
    training = load_bank(workspace, Path(banks["train"]["path"]).parent)
    validation = load_bank(workspace, Path(banks["validation"]["path"]).parent)
    if any(r["role"] != "train" for r in training.rows) or any(
        r["role"] != "validation" for r in validation.rows
    ):
        raise ValueError("local training/validation role changed")
    model = build_model(workspace, source["onnx"])
    model.load_state_dict(
        torch.load(
            workspace / source_trained["checkpoint"]["path"], map_location="cpu", weights_only=True
        )
    )
    buffers = grid_hashes(model)
    probe_indices = uniform(list(range(len(validation.rows))), min(32, len(validation.rows)))
    probes = tuple(validation.gather([i]).numpy() for i in probe_indices)
    output = reserve(workspace, "camera_pv_local_training", False)
    initial, initial_export = exported_validation(
        workspace, model, validation, probes, output / "initial_onnx", source["onnx"]
    )
    # Loading a checkpoint mutates NumPy-backed code buffers in the interpreter.
    # Compare immutable files rather than its mutable "initial codes" baseline.
    if initial_export["onnx"]["sha256"] != source["onnx"]["sha256"]:
        raise ValueError("warm start changed the source published integer model")
    write_json(
        output / "started.json",
        {
            "protocol": protocol_ref,
            "data_protocol": banks["protocol"],
            "banks": reference(workspace, banks_path / "banks.json"),
            "resources": resources,
            "initial_validation": initial,
            "source_checkpoint": source_trained["checkpoint"],
            "optimizer_restarted": True,
            "calibration_or_test_loaded": False,
        },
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
    best_key, best_export, best_epoch = None, None, None
    history = []
    torch.set_flush_denormal(True)
    try:
        for epoch in range(1, plan["epochs"] + 1):
            started = perf_counter()
            model.train()
            order = torch.randperm(len(training.rows), generator=generator).tolist()
            loss_sum = 0.0
            for start in range(0, len(order), plan["batch_size"]):
                ix = order[start : start + plan["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(
                    model(augment(training.gather(ix), generator, plan["brightness_delta"])),
                    torch.tensor([training.rows[i]["label"] for i in ix]),
                )
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite local adaptation loss")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(ix)
            if grid_hashes(model) != buffers:
                raise ValueError("local adaptation changed frozen prefix/grids")
            state_path = output / f"epoch_{epoch:03d}.pt"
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
            metrics, exported = exported_validation(
                workspace,
                model,
                validation,
                probes,
                output / f"epoch_{epoch:03d}_onnx",
                source["onnx"],
            )
            key = selection_key(metrics)
            if best_key is None or key > best_key:
                best_key, best_epoch, best_export = key, epoch, exported
            entry = {
                "epoch": epoch,
                "train_loss": loss_sum / len(order),
                "validation": metrics,
                "export": exported,
                "selection_key": key,
                "state": reference(workspace, state_path),
                "elapsed_s": perf_counter() - started,
            }
            history.append(entry)
            write_json(output / f"epoch_{epoch:03d}.json", entry)
            print("Local adaptation epoch", epoch, "VAL", key, flush=True)
    finally:
        torch.set_flush_denormal(False)
    model.load_state_dict(
        torch.load(output / f"epoch_{best_epoch:03d}.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    checkpoint = output / "weights_local.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    model.export(output / "checkpoint_roundtrip.onnx")
    if sha256_file(output / "checkpoint_roundtrip.onnx") != best_export["onnx"]["sha256"]:
        raise ValueError("local checkpoint/validated graph mismatch")
    changed = same_graph(workspace, source["onnx"], best_export["onnx"])
    if not changed:
        raise ValueError("local adaptation changed no integer parameters")
    coverage = verify_prefix(
        onnx.load(str(workspace / inputs["fp32_preprocessed"]["path"])),
        onnx.load(str(workspace / best_export["onnx"]["path"])),
        protocol["protect_activations"],
        protocol["protected_nodes"],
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
    initialization = from_dict(
        ClassificationManifest, source["nominal"]["details"]["calibration_manifest"]
    )
    scope = (
        "PUCPR-specific fixed-grid QAT with equal original-TRAIN replay; frozen FP32 prefix. "
        "Original TRAIN calibration manifest describes inherited unchanged grids, not local "
        "decision calibration. No global promotion, new-site generalization, MCU or energy claim."
    )
    details = CompressionDetails(
        CompressionRecipe("parking_local_pucpr", "int8"),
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
            "source_prepared": inputs["source_prepared"],
            "selected_epoch": best_epoch,
        },
    )
    finish(identity, root)
    verify_prepared_identity(identity, workspace)
    nominal = replace(
        from_dict(CompressionSpec, source["nominal"]),
        details=details,
        calibration=initialization.digest(),
    )
    write_json(
        output / "trained.json",
        {
            "protocol": protocol_ref,
            "data_protocol": banks["protocol"],
            "banks": reference(workspace, banks_path / "banks.json"),
            "source_prepared": inputs["source_prepared"],
            "checkpoint": checkpoint_id,
            "onnx": identity,
            "nominal": nominal,
            "best_epoch": best_epoch,
            "history": history,
            "initial_validation": initial,
            "changed_integer_tensors": changed,
            "resources": resources,
            "frozen_prefix_and_grids_unchanged": grid_hashes(model) == buffers,
            "calibration_or_test_loaded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def calibrate(workspace: Path, protocol_path: Path, banks_path: Path, trained_path: Path) -> Path:
    protocol = load(workspace, protocol_path)
    configure_cpu(protocol["plan"])
    trained, _ = read_document(workspace, trained_path, "trained.json")
    source, _ = read_document(
        workspace, Path(protocol["inputs"]["source_prepared"]["path"]).parent, "prepared.json"
    )
    path = later_bank(workspace, protocol, banks_path, "calibration", trained_path)
    bank = load_bank(workspace, path)
    rows = {
        "parent": predictions(workspace, source["onnx"], bank),
        "adapted": predictions(workspace, trained["onnx"], bank),
    }
    require_paired(rows["parent"], rows["adapted"])
    output = reserve(workspace, "camera_pv_local_decision", False)
    write_json(
        output / "decision.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "banks": reference(workspace, banks_path / "banks.json"),
            "trained": reference(workspace, trained_path / "trained.json"),
            "source_prepared": protocol["inputs"]["source_prepared"],
            "calibration_bank": reference(workspace, path / "bank.json"),
            "parent_global_cut": protocol["original_cut"],
            "parent_local": select_threshold(rows["parent"], protocol["rule"]),
            "adapted_local": select_threshold(rows["adapted"], protocol["rule"]),
            "predictions": rows,
            "rule": protocol["rule"],
            "test_decoded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def require_local_decision(decision, protocol, protocol_ref, trained_ref, banks_ref):
    if (
        decision["protocol"] != protocol_ref
        or decision["trained"] != trained_ref
        or decision["banks"] != banks_ref
        or decision["source_prepared"] != protocol["inputs"]["source_prepared"]
        or decision["parent_global_cut"] != protocol["original_cut"]
        or decision["rule"] != protocol["rule"]
    ):
        raise ValueError("local operating policies/source/model lineage changed")
    require_paired(decision["predictions"]["parent"], decision["predictions"]["adapted"])
    for name in ("parent_local", "adapted_local"):
        model_name = "parent" if name == "parent_local" else "adapted"
        rows = decision["predictions"][model_name]
        if any(r["role"] != "calibration" for r in rows):
            raise ValueError("local threshold fitting requires CAL only")
        if select_threshold(rows, protocol["rule"]) != decision[name]:
            raise ValueError("local threshold differs from frozen calibration")


def assess(
    workspace: Path, protocol_path: Path, banks_path: Path, trained_path: Path, decision_path: Path
) -> Path:
    protocol = load(workspace, protocol_path)
    configure_cpu(protocol["plan"])
    trained, _ = read_document(workspace, trained_path, "trained.json")
    decision, _ = read_document(workspace, decision_path, "decision.json")
    source, _ = read_document(
        workspace, Path(protocol["inputs"]["source_prepared"]["path"]).parent, "prepared.json"
    )
    require_local_decision(
        decision,
        protocol,
        reference(workspace, protocol_path / "protocol.json"),
        reference(workspace, trained_path / "trained.json"),
        reference(workspace, banks_path / "banks.json"),
    )
    path = later_bank(workspace, protocol, banks_path, "test", trained_path, decision_path)
    bank = load_bank(workspace, path)
    rows = {
        "parent": predictions(workspace, source["onnx"], bank),
        "adapted": predictions(workspace, trained["onnx"], bank),
    }
    require_paired(rows["parent"], rows["adapted"])
    policies = {
        "parent_global": ("parent", decision["parent_global_cut"]),
        "parent_local": ("parent", decision["parent_local"]["threshold"]),
        "adapted_local": ("adapted", decision["adapted_local"]["threshold"]),
    }
    metrics = {name: grouped_metrics(rows[model], cut) for name, (model, cut) in policies.items()}
    by_day = {
        day: {
            name: grouped_metrics([r for r in rows[model] if r["timestamp"][:10] == day], cut)
            for name, (model, cut) in policies.items()
        }
        for day in protocol["roles"]["test"]
    }
    retention = load_bank(
        workspace, Path(protocol["inputs"]["retention_validation"]["path"]).parent
    )
    retention_rows = {
        "parent": predictions(workspace, source["onnx"], retention),
        "adapted": predictions(workspace, trained["onnx"], retention),
    }
    retention_metrics = {name: grouped_metrics(rs, None) for name, rs in retention_rows.items()}
    output = reserve(workspace, "camera_pv_local_assessment", False)
    write_json(output / "predictions.json", {"test": rows, "retention_validation": retention_rows})
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "trained": reference(workspace, trained_path / "trained.json"),
            "decision": reference(workspace, decision_path / "decision.json"),
            "test_bank": reference(workspace, path / "bank.json"),
            "test_count": len(bank.rows),
            "metrics": metrics,
            "by_day": by_day,
            "retention_validation": retention_metrics,
            "retention_used_for_selection": False,
            "passes": {
                name: False
                if v["PUCPR"]["threshold"] is None
                else meets_rule(v["PUCPR"]["threshold"], protocol["rule"])
                for name, v in metrics.items()
            },
            "scope": protocol["plan"]["scope"],
            "site_is_now_seen": True,
            "energy_j": None,
            "energy_estimate_j": None,
            "device": capture_device_profile(),
            "provenance": capture_provenance(workspace),
        },
    )
    lines = [
        "# Local PUCPR adaptation",
        "",
        protocol["plan"]["scope"],
        "",
        "| Policy | Test accuracy | False-free risk | Free recall |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, v in metrics.items():
        m = v["PUCPR"]
        t = m["threshold"]
        risk = "no feasible cut" if t is None else str(t["error_fraction_among_predicted_free"])
        recall = "-" if t is None else str(t["recall_free"])
        lines.append(f"| {name} | {m['argmax']['accuracy']:.2%} | {risk} | {recall} |")
    lines += [
        "",
        "PUCPR is now a seen target site. Days and exact cross-role inputs are separated; "
        "this does not establish improved unseen-site generalization. Parent model unchanged. "
        "Threshold-only control separates local confidence calibration from weight learning. "
        "Other-camera VAL is retrospective and was not used for checkpoint selection. "
        "No MCU/energy claim.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "prepare", "train", "calibrate", "assess"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/local_adaptation_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--banks", type=Path)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    w = Path.cwd()
    if args.command == "freeze":
        result = freeze(w, args.plan)
    elif args.command == "prepare":
        result = prepare(w, args.protocol)
    elif args.command == "train":
        result = train(w, args.protocol, args.banks)
    elif args.command == "calibrate":
        result = calibrate(w, args.protocol, args.banks, args.trained)
    else:
        result = assess(w, args.protocol, args.banks, args.trained, args.decision)
    print(result.relative_to(w).as_posix(), flush=True)
