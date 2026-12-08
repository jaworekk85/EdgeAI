"""One larger masked-RGB64 CNN; frozen prior sampling and new transfer days."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.multiview import (
    check_refs,
    fit,
    grouped_metrics,
    infer,
    meets_rule,
    select_threshold,
)
from applications.camera_pv.official_data import eligible_days
from applications.camera_pv.roi_inputs import cache, require_same_targets
from applications.camera_pv.roi_study import close
from applications.camera_pv.targeted_sampling import SamplingSpec, build_bank
from applications.camera_pv.targeted_study import extra_cache, load_protocol, load_sources, prepare
from applications.camera_pv.train import TrainingSpec, write_json
from edge_ai.compression.accounting import count_nominal
from edge_ai.devices.profile import capture_device_profile
from edge_ai.export.onnx import export_onnx
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict

ARCHITECTURE = "parking_ds_cnn_large_v1"


@dataclass(frozen=True)
class LargerSpec(TrainingSpec):
    architecture: Literal["parking_ds_cnn_large_v1"] = ARCHITECTURE
    max_parameters: int = 150000


def build_model():
    import torch.nn as nn

    layers = [nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.ReLU()]
    for inputs, outputs in ((64, 128), (128, 256), (256, 256)):
        layers.extend(
            (
                nn.Conv2d(inputs, inputs, 3, stride=2, padding=1, groups=inputs),
                nn.ReLU(),
                nn.Conv2d(inputs, outputs, 1),
                nn.ReLU(),
            )
        )
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 2))


def reusable_bank(saved: dict, rows: list[dict], spec: dict) -> list[int]:
    """Reject any source/role/pixel/sampling change before fitting the candidate."""
    require_same_targets(saved["source_pool"], rows, exact_inputs=True)
    fields = ("camera", "timestamp", "slot_id", "label", "input_sha256")
    if [tuple(r[k] for k in fields) for r in saved["source_pool"]] != [
        tuple(r[k] for k in fields) for r in rows
    ]:
        raise ValueError("prior source ordering must be preserved")
    if any(r.get("role") != "train" for r in saved["source_pool"]):
        raise ValueError("epoch bank must contain training sources only")
    indices, summary = build_bank(saved["source_pool"], from_dict(SamplingSpec, spec))
    if indices != saved["epoch_bank_indices"] or summary != saved["summary"]:
        raise ValueError("prior epoch bank cannot be reconstructed")
    return indices


def require_fresh_frames(protocol: dict, packet: dict, previous_packets: list[dict]) -> None:
    old_hashes = {f["image"]["sha256"] for p in previous_packets for f in p["frames"]}
    frames = packet["frames"]
    hashes = [f["image"]["sha256"] for f in frames]
    if (
        len(set(hashes)) != len(hashes)
        or old_hashes.intersection(hashes)
        or {f["timestamp"][:10] for f in frames} != set(protocol["fresh_days"])
        or any(f["role"] != "test" or f["camera"] != "PUCPR" for f in frames)
    ):
        raise ValueError("fresh transfer days/roles/source bytes overlap earlier evidence")


def freeze(workspace: Path, plan_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    old, data, packet, private = load_sources(
        workspace, Path(plan["targeted_protocol"]), Path(plan["targeted_sources"])
    )
    private |= (workspace / plan_ref["path"]).is_relative_to(workspace / "private")
    training = {
        **old["training"],
        "architecture": plan["architecture"],
        "max_parameters": plan["max_parameters"],
    }
    from_dict(LargerSpec, training)
    if (plan["input_side"], plan["fresh_days"], plan["frames_per_day"]) != (64, 3, 12):
        raise ValueError("larger pilot requires frozen RGB64 and three transfer days")
    data_ref = reference(workspace, Path(plan["data"]) / "manifest.json", private=private)
    if data_ref != old["inputs"]["data"]:
        raise ValueError("larger candidate must preserve the prior day split")
    trial_path = Path(plan["targeted_trial"])
    trial, tp = read_document(workspace, trial_path, "trial.json")
    trained, wp = read_document(workspace, trial_path / "training", "trained.json")
    decision, dp = read_document(workspace, trial_path / "decision", "decision.json")
    private |= tp or wp or dp
    inputs = {
        "plan": plan_ref,
        "data": data_ref,
        "prior_protocol": reference(
            workspace, Path(plan["targeted_protocol"]) / "protocol.json", private=private
        ),
        "prior_pucpr_sources": reference(
            workspace, Path(plan["targeted_sources"]) / "manifest.json", private=private
        ),
        "prior_trial": reference(workspace, trial_path / "trial.json", private=private),
        "prior_training": reference(
            workspace, trial_path / "training/trained.json", private=private
        ),
        "prior_decision": reference(
            workspace, trial_path / "decision/decision.json", private=private
        ),
        "sampling": trained["sampling"],
        "baseline_trained": old["inputs"]["baseline_trained"],
        "baseline_decision": old["inputs"]["baseline_decision"],
    }
    if (
        trial["protocol"] != inputs["prior_protocol"]
        or trial["sources"] != inputs["prior_pucpr_sources"]
        or trial["training"] != inputs["prior_training"]
        or trial["decision"] != inputs["prior_decision"]
        or decision["trained"] != inputs["prior_training"]
        or decision["onnx_sha256"] != trained["onnx"]["sha256"]
    ):
        raise ValueError("prior trial lineage mismatch")
    inputs["prior_weights"], inputs["prior_onnx"] = (
        {k: trained[n][k] for k in ("path", "sha256")} for n in ("checkpoint", "onnx")
    )
    previous, pp = read_document(
        workspace, Path(old["inputs"]["prior_pucpr_sources"]["path"]).parent, "manifest.json"
    )
    private |= pp
    inputs["older_pucpr_sources"] = old["inputs"]["prior_pucpr_sources"]
    blocked = {
        f["timestamp"][:10]
        for p in (packet, previous)
        for f in p["frames"]
        if f["camera"] == "PUCPR"
    }
    if len(blocked) != 6:
        raise ValueError("all six previously evaluated PUCPR days must be excluded")
    catalog_path = Path("data/pklot_official/catalog_PUCPR_v1.json")
    catalog = json.loads((workspace / catalog_path).read_text(encoding="utf-8"))
    if catalog["archive"] != old["archive"] or catalog["camera"] != "PUCPR":
        raise ValueError("catalog/archive identity mismatch")
    inputs["catalog"] = reference(workspace, catalog_path)
    eligible = [
        d for d in eligible_days(catalog) if d not in blocked and catalog["days"][d]["frames"] >= 24
    ]
    if len(eligible) < 3:
        raise ValueError("insufficient unused transfer days")
    days = uniform(eligible, 3)
    frames = [
        {**f, "camera": "PUCPR", "role": "test", "slot_ids": None}
        for day in days
        for f in uniform([f for f in catalog["frames"] if f["day"] == day], 12)
    ]
    paths = (
        "applications/camera_pv/larger_study.py",
        "applications/camera_pv/targeted_study.py",
        "applications/camera_pv/targeted_sampling.py",
        "applications/camera_pv/roi_inputs.py",
        "applications/camera_pv/roi_study.py",
        *(r["path"] for r in data["code"]),
    )
    output = reserve(workspace, "camera_pv_larger_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "training": training,
            "threshold_rule": old["threshold_rule"],
            "sampling_spec": old["plan"]["sampling"],
            "archive": old["archive"],
            "frames": frames,
            "fresh_days": days,
            "excluded_prior_pucpr_days": sorted(blocked),
            "code": [reference(workspace, Path(p)) for p in dict.fromkeys(paths)],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    print("Fresh PUCPR days:", days, flush=True)
    return output


def run(workspace: Path, protocol_path: Path) -> Path:
    import torch

    protocol, data, private = load_protocol(workspace, protocol_path)
    plan, inputs = protocol["plan"], protocol["inputs"]
    _, old_data, packet, source_private = load_sources(
        workspace, Path(plan["targeted_protocol"]), Path(plan["targeted_sources"])
    )
    private |= source_private
    baseline, _ = read_document(
        workspace, Path(inputs["baseline_trained"]["path"]).parent, "trained.json"
    )
    saved, _ = read_document(workspace, Path(inputs["sampling"]["path"]).parent, "sampling.json")
    spec = from_dict(LargerSpec, protocol["training"])
    output = reserve(workspace, "camera_pv_larger_training", private)
    torch.set_num_threads(spec.training_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(spec.seed)
    torch.use_deterministic_algorithms(True)
    import psutil

    process = psutil.Process()
    allowed = process.cpu_affinity()
    # Same four physical performance-core indices as the preceding local pilot.
    selected = [c for c in (0, 2, 4, 6) if c in allowed]
    if len(selected) == 4:
        process.cpu_affinity(selected)
    supported = torch.set_flush_denormal(True)
    write_json(
        output / "runtime.json",
        {
            "training_threads": spec.training_threads,
            "affinity_before": allowed,
            "affinity_requested": selected,
            "affinity_actual": process.cpu_affinity(),
            "flush_denormal_supported": supported,
            "scope": "Own process only; no target latency or energy claim.",
        },
    )
    base = cache(workspace, data, "train", 0.0, private=private)
    validation = cache(workspace, data, "validation", 0.0, private=private)
    supplement = extra_cache(workspace, packet, old_data, baseline, private)
    rows = [*base[3], *supplement[3]]
    indices = reusable_bank(saved, rows, protocol["sampling_spec"])
    images, labels = torch.cat((base[0], supplement[0])), torch.cat((base[1], supplement[1]))
    del base, supplement
    epoch_data = (
        images[indices],
        labels[indices],
        [rows[i]["camera"] for i in indices],
        [rows[i] for i in indices],
    )
    del images, labels
    model = build_model()
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != 113922 or parameters > spec.max_parameters:
        raise ValueError("larger architecture parameter contract changed")
    print(
        "Training larger CNN:", parameters, "parameters;", len(indices), "crops/epoch", flush=True
    )
    try:
        model, history, epoch = fit(model, epoch_data, validation[:4], spec)
    finally:
        torch.set_flush_denormal(False)
    del epoch_data
    checkpoint = output / "weights.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    identity = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    selected_val = [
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
        verification_batches=tuple(validation[0][i : i + 1].numpy() for i in selected_val),
    )
    predictions = infer(workspace, to_dict(onnx), validation, private=private)
    write_json(
        output / "trained.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "config": spec,
            "architecture": ARCHITECTURE,
            "checkpoint": identity,
            "onnx": onnx,
            "nominal": count_nominal(model, (1, 3, 64, 64)),
            "best_epoch": epoch,
            "history": history,
            "sampling": inputs["sampling"],
            "epoch_bank_count": len(indices),
            "validation_predictions": predictions,
            "calibration_or_test_loaded": False,
            "provenance": capture_provenance(
                workspace, runtime_packages=("torch", "numpy", "Pillow", "onnxruntime", "onnx")
            ),
            "device": capture_device_profile(),
            "flush_denormal_restored_false": True,
        },
    )
    close(output)
    return output


def decide(workspace: Path, protocol_path: Path, training_path: Path) -> Path:
    protocol, data, private = load_protocol(workspace, protocol_path)
    trained, tp = read_document(workspace, training_path, "trained.json")
    private |= tp
    if (
        trained["protocol"]
        != reference(workspace, protocol_path / "protocol.json", private=private)
        or trained["config"] != protocol["training"]
    ):
        raise ValueError("training/protocol mismatch")
    check_refs(
        workspace,
        [{k: trained[n][k] for k in ("path", "sha256")} for n in ("checkpoint", "onnx")],
        private,
    )
    tensors = cache(workspace, data, "calibration", 0.0, private=private)
    predictions = infer(workspace, trained["onnx"], tensors, private=private)
    old, _ = read_document(
        workspace, Path(protocol["inputs"]["prior_decision"]["path"]).parent, "decision.json"
    )
    require_same_targets(old["predictions"], predictions, exact_inputs=True)
    output = reserve(workspace, "camera_pv_larger_decision", private)
    write_json(
        output / "decision.json",
        {
            **select_threshold(predictions, protocol["threshold_rule"]),
            "rule": protocol["threshold_rule"],
            "predictions": predictions,
            "trained": reference(workspace, training_path / "trained.json", private=private),
            "protocol": trained["protocol"],
            "onnx_sha256": trained["onnx"]["sha256"],
            "test_decoded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def assess(workspace: Path, protocol_path: Path, sources_path: Path, decision_path: Path) -> Path:
    protocol, data, packet, private = load_sources(workspace, protocol_path, sources_path)
    decision, dp = read_document(workspace, decision_path, "decision.json")
    private |= dp
    if decision["protocol"] != reference(
        workspace, protocol_path / "protocol.json", private=private
    ):
        raise ValueError("decision/protocol mismatch before test decoding")
    trained, _ = read_document(workspace, Path(decision["trained"]["path"]).parent, "trained.json")
    if (
        reference(workspace, Path(decision["trained"]["path"]), private=private)
        != decision["trained"]
        or decision["onnx_sha256"] != trained["onnx"]["sha256"]
        or trained["protocol"] != decision["protocol"]
        or trained["config"] != protocol["training"]
        or decision["rule"] != protocol["threshold_rule"]
        or trained["onnx"]["checkpoint_sha256"] != trained["checkpoint"]["sha256"]
    ):
        raise ValueError("decision/model lineage mismatch")
    for key in ("checkpoint", "onnx"):
        from_dict(ArtifactIdentity, trained[key]).verify(workspace, private=private)
    selected = select_threshold(decision["predictions"], decision["rule"])
    if any(selected[k] != decision[k] for k in selected):
        raise ValueError("decision differs from frozen calibration evidence")
    inputs = protocol["inputs"]
    previous_packets = [
        read_document(workspace, Path(inputs[k]["path"]).parent, "manifest.json")[0]
        for k in ("older_pucpr_sources", "prior_pucpr_sources")
    ]
    require_fresh_frames(protocol, packet, [data, *previous_packets])
    models, thresholds = {"larger": trained["onnx"]}, {"larger": decision["threshold"]}
    for name, train_key, decision_key in (
        ("baseline", "baseline_trained", "baseline_decision"),
        ("targeted", "prior_training", "prior_decision"),
    ):
        td, _ = read_document(workspace, Path(inputs[train_key]["path"]).parent, "trained.json")
        dd, _ = read_document(workspace, Path(inputs[decision_key]["path"]).parent, "decision.json")
        if dd["onnx_sha256"] != td["onnx"]["sha256"]:
            raise ValueError("comparison model/decision mismatch")
        models[name], thresholds[name] = td["onnx"], dd["threshold"]
    metrics, predictions, coverage = {}, {}, {}
    for domain, document in (("ufpr_retrospective", data), ("pucpr_new_days", packet)):
        tensors = cache(workspace, document, "test", 0.0, private=private)
        predictions[domain] = {
            n: infer(workspace, a, tensors, private=private) for n, a in models.items()
        }
        for rows in predictions[domain].values():
            require_same_targets(tensors[3], rows, exact_inputs=True)
        metrics[domain] = {
            n: grouped_metrics(rows, thresholds[n]) for n, rows in predictions[domain].items()
        }
        coverage[domain] = {"labeled": len(tensors[3]), "excluded": tensors[5]}
        del tensors
    gates = {
        d: {
            n: {
                c: r["threshold"] is not None
                and meets_rule(r["threshold"], protocol["threshold_rule"])
                for c, r in cameras.items()
            }
            for n, cameras in methods.items()
        }
        for d, methods in metrics.items()
    }
    output = reserve(workspace, "camera_pv_larger_assessment", private)
    write_json(
        output / "assessment.json",
        {
            "protocol": decision["protocol"],
            "decision": reference(workspace, decision_path / "decision.json", private=private),
            "sources": reference(workspace, sources_path / "manifest.json", private=private),
            "metrics": metrics,
            "predictions": predictions,
            "coverage": coverage,
            "gates": gates,
            "thresholds": thresholds,
            "scope": protocol["plan"]["scope"],
            "provenance": capture_provenance(
                workspace, runtime_packages=("numpy", "Pillow", "onnxruntime")
            ),
        },
    )
    lines = [
        "# Larger Camera/PV CNN",
        "",
        protocol["plan"]["scope"],
        "",
        f"Epoch {trained['best_epoch']}; frozen threshold {decision['threshold']}; "
        f"new days {protocol['fresh_days']}.",
        "",
        "| Domain | Model | Camera | Argmax accuracy | False free/support | Risk | Free recall |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for d, methods in metrics.items():
        for n, cameras in methods.items():
            for c, r in cameras.items():
                m = r["threshold"]
                support = (
                    None
                    if m is None
                    else sum(row[0] for row in m["confusion_true_rows_predicted_columns"])
                )
                risk = None if m is None else m["error_fraction_among_predicted_free"]
                risk_text = "unknown" if risk is None else f"{risk:.2%}"
                line = f"| {d} | {n} | {c} | {r['argmax']['accuracy']:.2%} | " + (
                    "n/a | n/a | n/a |"
                    if m is None
                    else f"{m['false_free_count']}/{support} | {risk_text} | "
                    f"{m['recall_free']:.2%} |"
                )
                lines.append(line)
    lines.extend(
        (
            "",
            f"Gates: {gates}",
            "",
            "No post-test retuning or automatic model replacement. "
            "Old UFPR is retrospective; fresh dates are from the previously evaluated "
            "PUCPR camera. Correlated image fractions are not service guarantees. "
            "FP32 CPU only; no INT8/energy/hardware claim.",
            "",
        )
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    close(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze").add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/larger_plan.json")
    )
    for name in ("prepare", "run", "decide", "assess"):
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
    elif args.command == "prepare":
        output = prepare(root, args.protocol)
    elif args.command == "run":
        output = run(root, args.protocol)
    elif args.command == "decide":
        output = decide(root, args.protocol, args.training)
    else:
        output = assess(root, args.protocol, args.sources, args.decision)
    print(output.relative_to(root).as_posix(), flush=True)


if __name__ == "__main__":
    main()
