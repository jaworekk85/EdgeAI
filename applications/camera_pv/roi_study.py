"""Two preregistered sequential photometry/context trials, then frozen transfer test."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path, PurePosixPath
from time import perf_counter

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.model import build_model
from applications.camera_pv.multiview import (
    check_refs,
    grouped_metrics,
    infer,
    load_data,
    meets_rule,
    select_threshold,
    selection_key,
)
from applications.camera_pv.official_data import (
    camera_members,
    catalog_archive,
    eligible_days,
    verify_archive,
)
from applications.camera_pv.photometric import PhotometricSpec, augment
from applications.camera_pv.roi_inputs import cache, require_same_targets
from applications.camera_pv.train import TrainingSpec, validate_model, write_json
from edge_ai.compression.accounting import count_nominal
from edge_ai.devices.profile import capture_device_profile
from edge_ai.export.onnx import export_onnx
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict

NAMES = ("augmentation", "augmentation_context")


def close(output: Path) -> None:
    finish(
        output, tuple(p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file())
    )


def freeze(workspace: Path, plan_path: Path) -> Path:
    source = reference(workspace, plan_path, private=True)
    private = (workspace / source["path"]).is_relative_to(workspace / "private")
    plan = json.loads((workspace / source["path"]).read_text(encoding="utf-8"))
    spec = from_dict(TrainingSpec, plan["training"])
    from_dict(PhotometricSpec, plan["photometric"])
    if plan["variants"] != [
        {"name": NAMES[0], "context_margin": 0.0},
        {"name": NAMES[1], "context_margin": 0.2},
    ]:
        raise ValueError("exactly the two reviewed variants are permitted")
    data, data_private = load_data(workspace, Path(plan["data"]))
    private |= data_private
    old_training = dict(data["plan"]["training"])
    old_training["brightness_delta"] = 0.0
    if to_dict(spec) != old_training or plan["threshold_rule"] != data["plan"]["threshold_rule"]:
        raise ValueError("training or operating-point rules differ from the bounded study")
    inputs = {
        "plan": source,
        "data": reference(workspace, Path(plan["data"]) / "manifest.json", private=private),
    }
    for key, name in (
        ("baseline_trained", "trained.json"),
        ("baseline_decision", "decision.json"),
        ("baseline_assessment", "assessment.json"),
    ):
        value, value_private = read_document(workspace, Path(plan[key]), name)
        private |= value_private
        inputs[key] = reference(workspace, Path(plan[key]) / name, private=private)
        if value["data"] != inputs["data"]:
            raise ValueError("baseline/data source mismatch")
    fresh = plan["fresh"]
    if fresh != {"camera": "PUCPR", "days": 3, "frames_per_day": 12, "min_frames_in_day": 24}:
        raise ValueError("fresh transfer selection differs from reviewed bounded scope")
    catalog_path = catalog_archive(workspace, fresh["camera"])
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    days = [
        d
        for d in eligible_days(catalog)
        if catalog["days"][d]["frames"] >= fresh["min_frames_in_day"]
    ]
    if len(days) < fresh["days"]:
        raise ValueError("insufficient eligible fresh transfer days")
    chosen = uniform(days, fresh["days"])
    frames = [
        f
        for day in chosen
        for f in uniform(
            [f for f in catalog["frames"] if f["day"] == day],
            fresh["frames_per_day"],
        )
    ]
    inputs["fresh_catalog"] = reference(workspace, catalog_path)
    code = [
        reference(workspace, Path(p))
        for p in (
            "applications/camera_pv/roi_study.py",
            "applications/camera_pv/roi_inputs.py",
            "applications/camera_pv/photometric.py",
            *(r["path"] for r in data["code"]),
        )
    ]
    output = reserve(workspace, "camera_pv_roi_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "code": code,
            "fresh_selection": {
                "camera": fresh["camera"],
                "days": chosen,
                "frames": frames,
                "archive": catalog["archive"],
                "state": "metadata_only",
            },
            "geometry_policy": "Unlabeled or malformed/out-of-image original targets are excluded "
            "with original label/reason retained; image-edge context is clipped. "
            "Camera/XML/unknown-label errors fail rather than disappear.",
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    return output


def load_protocol(workspace: Path, path: Path):
    protocol, private = read_document(workspace, path, "protocol.json")
    check_refs(workspace, [*protocol["inputs"].values(), *protocol["code"]], private)
    data, data_private = load_data(workspace, Path(protocol["inputs"]["data"]["path"]).parent)
    return protocol, data, private or data_private


def trial_path(workspace: Path, protocol_path: Path, name: str, private: bool) -> Path:
    if name not in NAMES:
        raise ValueError("unknown trial")
    parent = workspace / ("private/artifacts" if private else "artifacts") / "camera_pv_roi_trials"
    path = (parent / protocol_path.name / name).resolve()
    if not path.is_relative_to(workspace) or path.is_relative_to(workspace / "private") != private:
        raise ValueError("trial privacy/path mismatch")
    return path


def load_trial(workspace: Path, protocol_path: Path, name: str, protocol: dict, private: bool):
    path = trial_path(workspace, protocol_path, name, private)
    trial, trial_private = read_document(workspace, path, "trial.json")
    expected_previous = (
        None
        if name == NAMES[0]
        else reference(
            workspace,
            trial_path(workspace, protocol_path, NAMES[0], private) / "trial.json",
            private=private,
        )
    )
    if (
        trial_private != private
        or trial["name"] != name
        or trial["previous_trial"] != expected_previous
        or trial["protocol"]
        != reference(workspace, protocol_path / "protocol.json", private=private)
    ):
        raise ValueError("trial belongs to another protocol")
    trained, _ = read_document(workspace, path / "training", "trained.json")
    decision, _ = read_document(workspace, path / "decision", "decision.json")
    for key in ("checkpoint", "onnx"):
        from_dict(ArtifactIdentity, trained[key]).verify(workspace, private=private)
    expected_variant = next(v for v in protocol["plan"]["variants"] if v["name"] == name)
    if (
        trained["variant"] != expected_variant
        or trained["protocol"] != trial["protocol"]
        or trained["config"] != protocol["plan"]["training"]
        or trained["photometric"] != protocol["plan"]["photometric"]
        or decision["trained"]
        != reference(workspace, path / "training/trained.json", private=private)
        or decision["onnx_sha256"] != trained["onnx"]["sha256"]
        or decision["rule"] != protocol["plan"]["threshold_rule"]
    ):
        raise ValueError("trial configuration/model/decision mismatch")
    if trained["onnx"]["checkpoint_sha256"] != trained["checkpoint"]["sha256"]:
        raise ValueError("export does not belong to the selected checkpoint")
    original_calibration, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_decision"]), "decision.json"
    )
    require_same_targets(
        original_calibration["predictions"],
        decision["predictions"],
        exact_inputs=expected_variant["context_margin"] == 0,
    )
    fitted = select_threshold(decision["predictions"], decision["rule"])
    if any(decision[k] != fitted[k] for k in fitted):
        raise ValueError("decision differs from calibration evidence")
    return trained, decision


def fit(
    model, training, validation, spec: TrainingSpec, photometric: PhotometricSpec, output: Path
):
    import torch

    images, labels, _, _, coverage, _ = training
    val_images, val_labels, val_cameras = validation[:3]
    camera_sets = {}
    for camera in sorted(set(val_cameras)):
        idx = [i for i, c in enumerate(val_cameras) if c == camera]
        camera_sets[camera] = val_images[idx], val_labels[idx]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay
    )
    generator = torch.Generator().manual_seed(spec.seed)
    best_key, best_state, best_epoch, stale = None, None, 0, 0
    history = []
    for epoch in range(1, spec.epochs + 1):
        started = perf_counter()
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        loss_sum = 0.0
        for start in range(0, len(labels), spec.batch_size):
            indices = order[start : start + spec.batch_size]
            batch, masks = images[indices].clone(), coverage[indices].clone()
            if spec.horizontal_flip:
                flip = torch.rand(len(indices), generator=generator) < 0.5
                batch[flip], masks[flip] = batch[flip].flip(-1), masks[flip].flip(-1)
            batch = augment(batch, masks, photometric, generator)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), labels[indices])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
            if start and start // spec.batch_size % 40 == 0:
                print(f"Epoch {epoch}: trained {start}/{len(labels)} crops", flush=True)
        per_camera = {}
        for camera, tensors in camera_sets.items():
            loss, metrics = validate_model(model, *tensors, spec.batch_size)
            per_camera[camera] = {"loss": loss, "metrics": metrics}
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
            "elapsed_s": perf_counter() - started,
        }
        history.append(entry)
        write_json(output / f"epoch_{epoch:03d}.json", entry)
        print(
            f"Epoch {epoch}: worst/mean validation balanced accuracy {key[0]:.4f}/{key[1]:.4f}; "
            f"{entry['elapsed_s']:.1f}s; stale={stale}",
            flush=True,
        )
        if stale >= spec.patience:
            break
    model.load_state_dict(best_state, strict=True)
    return model.eval(), history, best_epoch


def run(workspace: Path, protocol_path: Path, name: str) -> Path:
    import torch

    protocol, data, private = load_protocol(workspace, protocol_path)
    previous = None
    if name == NAMES[1]:
        load_trial(workspace, protocol_path, NAMES[0], protocol, private)
        previous = reference(
            workspace,
            trial_path(workspace, protocol_path, NAMES[0], private) / "trial.json",
            private=private,
        )
    variant = next(v for v in protocol["plan"]["variants"] if v["name"] == name)
    output = trial_path(workspace, protocol_path, name, private)
    output.mkdir(parents=True, exist_ok=False)
    training_dir, decision_dir = output / "training", output / "decision"
    training_dir.mkdir()
    decision_dir.mkdir()
    spec = from_dict(TrainingSpec, protocol["plan"]["training"])
    photometric = from_dict(PhotometricSpec, protocol["plan"]["photometric"])
    torch.set_num_threads(spec.training_threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(spec.seed)
    torch.use_deterministic_algorithms(True)
    margin = variant["context_margin"]
    training = cache(workspace, data, "train", margin, private=private)
    validation = cache(workspace, data, "validation", margin, private=private)
    baseline, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_trained"]), "trained.json"
    )
    for role, tensors in (("train", training), ("validation", validation)):
        require_same_targets(
            baseline["selection_inputs"][role], tensors[3], exact_inputs=margin == 0
        )
    model = build_model(spec.architecture)
    if sum(p.numel() for p in model.parameters()) != 12546:
        raise ValueError("unchanged model parameter count required")
    provenance = capture_provenance(
        workspace, runtime_packages=("torch", "numpy", "Pillow", "onnxruntime", "onnx")
    )
    model, history, epoch = fit(model, training, validation, spec, photometric, training_dir)
    checkpoint = training_dir / "weights.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    identity = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    indices = []
    for camera in sorted(set(validation[2])):
        indices.extend([i for i, c in enumerate(validation[2]) if c == camera][:16])
    onnx = export_onnx(
        model,
        validation[0][:1],
        training_dir / "onnx",
        workspace=workspace,
        checkpoint_sha256=digest,
        verification_batches=tuple(validation[0][i : i + 1].numpy() for i in indices),
    )
    write_json(
        training_dir / "trained.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "variant": variant,
            "config": spec,
            "photometric": photometric,
            "checkpoint": identity,
            "onnx": onnx,
            "nominal": count_nominal(model, (1, 3, 64, 64)),
            "best_epoch": epoch,
            "history": history,
            "provenance": provenance,
            "device": capture_device_profile(),
            "selection_inputs": {"train": training[3], "validation": validation[3]},
            "exclusions": {"train": training[5], "validation": validation[5]},
            "calibration_or_test_loaded": False,
        },
    )
    close(training_dir)
    del training, validation, model
    calibration = cache(workspace, data, "calibration", margin, private=private)
    predictions = infer(workspace, to_dict(onnx), calibration, private=private)
    rule = protocol["plan"]["threshold_rule"]
    point = select_threshold(predictions, rule)
    write_json(
        decision_dir / "decision.json",
        {
            **point,
            "rule": rule,
            "predictions": predictions,
            "exclusions": calibration[5],
            "trained": reference(workspace, training_dir / "trained.json", private=private),
            "onnx_sha256": onnx.sha256,
            "test_loaded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(decision_dir)
    write_json(
        output / "trial.json",
        {
            "name": name,
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "previous_trial": previous,
            "training": reference(workspace, training_dir / "trained.json", private=private),
            "decision": reference(workspace, decision_dir / "decision.json", private=private),
        },
    )
    close(output)
    print(f"{name} calibration: {point}", flush=True)
    return output


def prepare_fresh(
    workspace: Path, protocol_path: Path, protocol: dict, decisions: list[dict], private: bool
):
    # Called only after both completed trials and their calibration decisions pass checks.
    archive, identity = verify_archive(workspace)
    selection = protocol["fresh_selection"]
    if identity != selection["archive"]:
        raise ValueError("fresh archive differs from frozen selection")
    output = reserve(workspace, "camera_pv_roi_fresh", private)
    wanted = {
        f[k]["member"]: f[k]["bytes"] for f in selection["frames"] for k in ("image", "annotation")
    }
    saved = {}
    with tarfile.open(archive, "r|gz") as stream:
        for member, path, _ in camera_members(stream, selection["camera"]):
            if member.name not in wanted:
                continue
            if member.size != wanted.pop(member.name):
                raise ValueError("fresh source size differs from catalog")
            relative = PurePosixPath(*path.parts[2:]).as_posix()
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as content:
                payload = content.read(member.size + 1)
            if len(payload) != member.size:
                raise ValueError("truncated fresh source")
            with target.open("xb") as destination:
                destination.write(payload)
            saved[member.name] = reference(workspace, target, private=private)
            if not wanted:
                break
    if wanted:
        raise ValueError("missing frozen transfer inputs")
    old_data, _ = load_data(workspace, Path(protocol["inputs"]["data"]["path"]).parent)
    old_hashes = {f["image"]["sha256"] for f in old_data["frames"]}
    fresh_hashes = [saved[f["image"]["member"]]["sha256"] for f in selection["frames"]]
    if len(set(fresh_hashes)) != len(fresh_hashes) or old_hashes.intersection(fresh_hashes):
        raise ValueError("fresh source image duplicates another selected frame or prior UFPR data")
    frames = [
        {
            "camera": selection["camera"],
            "timestamp": f["timestamp"],
            "weather": f["weather"],
            "role": "test",
            "image": saved[f["image"]["member"]],
            "annotation": saved[f["annotation"]["member"]],
        }
        for f in selection["frames"]
    ]
    manifest = {
        "frames": frames,
        "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
        "decisions": decisions,
        "archive": identity,
        "provenance": capture_provenance(workspace),
    }
    write_json(output / "manifest.json", manifest)
    close(output)
    return output, manifest


def assess(workspace: Path, protocol_path: Path) -> Path:
    protocol, data, private = load_protocol(workspace, protocol_path)
    trials = {name: load_trial(workspace, protocol_path, name, protocol, private) for name in NAMES}
    decision_refs = [
        reference(
            workspace,
            trial_path(workspace, protocol_path, name, private) / "decision/decision.json",
            private=private,
        )
        for name in NAMES
    ]
    baseline, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_trained"]), "trained.json"
    )
    old_decision, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_decision"]), "decision.json"
    )
    old_report, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_assessment"]), "assessment.json"
    )
    output = reserve(workspace, "camera_pv_roi_assessment", private)
    fresh_path, fresh_data = prepare_fresh(
        workspace, protocol_path, protocol, decision_refs, private
    )
    predictions, metrics, coverage = {}, {}, {}
    for domain, source in (("ufpr_retrospective", data), ("pucpr_transfer", fresh_data)):
        zero = cache(workspace, source, "test", 0.0, private=private)
        if domain == "ufpr_retrospective":
            old_rows = old_report["predictions"]["multiview"]
            require_same_targets(old_rows, zero[3], exact_inputs=True)
        else:
            old_rows = infer(workspace, baseline["onnx"], zero, private=private)
        predictions[domain] = {"baseline": old_rows}
        metrics[domain] = {"baseline": grouped_metrics(old_rows, old_decision["threshold"])}
        coverage[domain] = {"baseline": {"evaluated": len(old_rows), "excluded": zero[5]}}
        for name, (trained, decision) in trials.items():
            margin = trained["variant"]["context_margin"]
            tensors = (
                zero if margin == 0 else cache(workspace, source, "test", margin, private=private)
            )
            require_same_targets(zero[3], tensors[3], exact_inputs=margin == 0)
            rows = infer(workspace, trained["onnx"], tensors, private=private)
            predictions[domain][name] = rows
            metrics[domain][name] = grouped_metrics(rows, decision["threshold"])
            coverage[domain][name] = {"evaluated": len(rows), "excluded": tensors[5]}
        del tensors, zero
    gates = {
        domain: {
            name: {
                camera: (
                    m["threshold"] is not None
                    and meets_rule(m["threshold"], protocol["plan"]["threshold_rule"])
                )
                for camera, m in cameras.items()
            }
            for name, cameras in methods.items()
        }
        for domain, methods in metrics.items()
    }
    write_json(
        output / "assessment.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "decisions": decision_refs,
            "fresh_data": reference(workspace, fresh_path / "manifest.json", private=private),
            "metrics": metrics,
            "coverage": coverage,
            "gates": gates,
            "predictions": predictions,
            "scope": protocol["plan"]["scope"],
            "provenance": capture_provenance(
                workspace, runtime_packages=("onnxruntime", "numpy", "Pillow")
            ),
            "device": capture_device_profile(),
            "quality_only": True,
            "inference": "CPU ONNX FP32 batch 1, one thread; source targets/labels matched. "
            "B intentionally has different spatial preprocessing and input fingerprints.",
        },
    )
    lines = [
        "# Camera/PV: training photometry and context",
        "",
        protocol["plan"]["scope"],
        "",
        "| Domain | Model | Camera | Rule | Accuracy | Balanced accuracy | "
        "False free | Risk | Free recall |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for domain, methods in metrics.items():
        for name, cameras in methods.items():
            for camera, rules in cameras.items():
                for rule, m in rules.items():
                    if m is None:
                        continue
                    matrix = m["confusion_true_rows_predicted_columns"]
                    risk = m["error_fraction_among_predicted_free"]
                    risk_text = "unknown" if risk is None else f"{risk:.2%}"
                    lines.append(
                        f"| {domain} | {name} | {camera} | {rule} | {m['accuracy']:.2%} | "
                        f"{m['balanced_accuracy']:.2%} | {m['false_free_count']}/"
                        f"{matrix[0][0] + matrix[1][0]} | "
                        f"{risk_text} | {m['recall_free']:.2%} |"
                    )
    lines.extend(
        (
            "",
            f"Test gates per domain/model/camera: {gates}",
            "",
            "Every candidate retains 12,546 parameters and RGB64. No latency/energy/INT8 evidence. "
            "Empirical correlated-frame fractions are not future-error guarantees. "
            "PUCPR is a new transfer domain; old UFPR is retrospective. No post-test tuning. "
            "Excluded/unknown original targets and reasons remain in assessment.json.",
            "",
        )
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    close(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/roi_study_plan.json")
    )
    running = commands.add_parser("run")
    running.add_argument("--protocol", type=Path, required=True)
    running.add_argument("--variant", choices=NAMES, required=True)
    assessment = commands.add_parser("assess")
    assessment.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "freeze":
        output = freeze(workspace, args.plan)
    elif args.command == "run":
        output = run(workspace, args.protocol, args.variant)
    else:
        output = assess(workspace, args.protocol)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
