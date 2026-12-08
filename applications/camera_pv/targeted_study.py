"""One targeted-data/sampling candidate; original ROI and a new PUCPR day subset."""

from __future__ import annotations

import argparse
import json
import tarfile
import time
from collections import Counter
from pathlib import Path, PurePosixPath

from applications.camera_pv.coverage_audit import time_bucket
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.model import build_model
from applications.camera_pv.multiview import (
    check_refs,
    fit,
    grouped_metrics,
    infer,
    load_data,
    meets_rule,
    select_threshold,
)
from applications.camera_pv.official_data import eligible_days, verify_archive
from applications.camera_pv.roi_inputs import cache, require_same_targets
from applications.camera_pv.roi_study import close
from applications.camera_pv.targeted_sampling import SamplingSpec, build_bank
from applications.camera_pv.train import TrainingSpec, write_json
from edge_ai.compression.accounting import count_nominal
from edge_ai.devices.profile import capture_device_profile
from edge_ai.export.onnx import export_onnx
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict


def freeze(workspace: Path, plan_path: Path) -> Path:
    source = reference(workspace, plan_path, private=True)
    private = (workspace / source["path"]).is_relative_to(workspace / "private")
    plan = json.loads((workspace / source["path"]).read_text(encoding="utf-8"))
    sampling = from_dict(SamplingSpec, plan["sampling"])
    data, data_private = load_data(workspace, Path(plan["data"]))
    private |= data_private
    spec = from_dict(TrainingSpec, data["plan"]["training"])
    if spec.architecture != "parking_ds_cnn_wide_v1" or spec.seed != sampling.seed:
        raise ValueError("original model and a common seed are required")
    if plan["supplement"] != {
        "frames_per_window_per_day": 3,
        "weather": "Sunny",
        "windows": ["early", "late"],
    }:
        raise ValueError("supplement differs from bounded reviewed rule")
    if plan["fresh"] != {
        "camera": "PUCPR",
        "days": 3,
        "frames_per_day": 12,
        "min_frames_in_day": 24,
    }:
        raise ValueError("fresh-day selection differs from reviewed rule")
    inputs = {
        "plan": source,
        "data": reference(workspace, Path(plan["data"]) / "manifest.json", private=private),
    }
    docs = {}
    for key, name in (
        ("baseline_trained", "trained.json"),
        ("baseline_decision", "decision.json"),
        ("baseline_assessment", "assessment.json"),
        ("coverage_audit", "audit.json"),
        ("previous_transfer_protocol", "protocol.json"),
        ("previous_transfer_assessment", "assessment.json"),
    ):
        doc, doc_private = read_document(workspace, Path(plan[key]), name)
        private |= doc_private
        docs[key] = doc
        inputs[key] = reference(workspace, Path(plan[key]) / name, private=private)
    prior_source_ref = docs["previous_transfer_assessment"]["fresh_data"]
    if reference(workspace, Path(prior_source_ref["path"]), private=private) != prior_source_ref:
        raise ValueError("prior transfer source identity mismatch")
    inputs["prior_pucpr_sources"] = prior_source_ref
    for key in ("baseline_trained", "baseline_decision", "baseline_assessment", "coverage_audit"):
        if docs[key]["data"] != inputs["data"]:
            raise ValueError("baseline/audit source mismatch")
    if docs["coverage_audit"]["trained"] != inputs["baseline_trained"]:
        raise ValueError("coverage audit belongs to another model")
    check_refs(workspace, docs["coverage_audit"]["code"], private)
    archive, identity = verify_archive(workspace)
    del archive
    frames = []
    old_times = {(f["camera"], f["timestamp"]) for f in data["frames"]}
    catalogs = {}
    for camera in (*sampling.groups, "PUCPR"):
        path = Path("data/pklot_official") / f"catalog_{camera}_v1.json"
        catalog = json.loads((workspace / path).read_text(encoding="utf-8"))
        if catalog["archive"] != identity or catalog["camera"] != camera:
            raise ValueError("catalog/archive identity mismatch")
        catalogs[camera] = catalog
        inputs[camera] = reference(workspace, path)
    for camera, slots in sampling.groups.items():
        catalog = catalogs[camera]
        for day, role in sorted(data["roles"][camera].items()):
            if role != "train":
                continue
            for window in plan["supplement"]["windows"]:
                candidates = [
                    f
                    for f in catalog["frames"]
                    if f["day"] == day
                    and f["weather"] == "Sunny"
                    and time_bucket(f["timestamp"]) == window
                    and (camera, f["timestamp"]) not in old_times
                ]
                if candidates:
                    frames.extend(
                        {**f, "camera": camera, "role": "train", "slot_ids": list(slots)}
                        for f in uniform(candidates, 3)
                    )
    if not frames:
        raise ValueError("no additional training-only timestamps satisfy the selection")
    previous = docs["previous_transfer_protocol"]["fresh_selection"]
    if previous["camera"] != "PUCPR":
        raise ValueError("previous-transfer camera mismatch")
    blocked = set(previous["days"])
    catalog = catalogs["PUCPR"]
    available = [
        d for d in eligible_days(catalog) if d not in blocked and catalog["days"][d]["frames"] >= 24
    ]
    if len(available) < 3:
        raise ValueError("insufficient previously uninspected PUCPR days")
    days = uniform(available, 3)
    for day in days:
        frames.extend(
            {**f, "camera": "PUCPR", "role": "test", "slot_ids": None}
            for f in uniform([f for f in catalog["frames"] if f["day"] == day], 12)
        )
    output = reserve(workspace, "camera_pv_targeted_protocol", private)
    paths = (
        "applications/camera_pv/targeted_study.py",
        "applications/camera_pv/targeted_sampling.py",
        "applications/camera_pv/coverage_audit.py",
        "applications/camera_pv/roi_inputs.py",
        "applications/camera_pv/roi_study.py",
        *(r["path"] for r in data["code"]),
    )
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "training": spec,
            "threshold_rule": data["plan"]["threshold_rule"],
            "inputs": inputs,
            "frames": frames,
            "archive": identity,
            "fresh_days": days,
            "excluded_prior_pucpr_days": sorted(blocked),
            "code": [reference(workspace, Path(p)) for p in paths],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    print(
        "Supplement frames:",
        dict(Counter(f["camera"] for f in frames if f["role"] == "train")),
        "new PUCPR days:",
        days,
        flush=True,
    )
    return output


def load_protocol(workspace: Path, path: Path):
    protocol, private = read_document(workspace, path, "protocol.json")
    check_refs(workspace, [*protocol["inputs"].values(), *protocol["code"]], private)
    data, data_private = load_data(workspace, Path(protocol["inputs"]["data"]["path"]).parent)
    return protocol, data, private or data_private


def prepare(workspace: Path, protocol_path: Path) -> Path:
    protocol, data, private = load_protocol(workspace, protocol_path)
    archive, identity = verify_archive(workspace)
    if identity != protocol["archive"]:
        raise ValueError("source archive changed")
    output = reserve(workspace, "camera_pv_targeted_sources", private)
    wanted = {
        f[k]["member"]: f[k]["bytes"] for f in protocol["frames"] for k in ("image", "annotation")
    }
    saved = {}
    total = 0
    progress = time.monotonic()
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            total += member.size
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in member.name
                or not (member.isdir() or member.isfile())
                or total > 16 * 1024**3
            ):
                raise ValueError("unsafe/oversized archive")
            if time.monotonic() - progress >= 10:
                print(
                    f"Targeted source scan: {len(saved)}/{len(protocol['frames']) * 2} files",
                    flush=True,
                )
                progress = time.monotonic()
            if member.name not in wanted:
                continue
            if (
                not member.isfile()
                or member.size != wanted.pop(member.name)
                or member.size > 10 * 1024**2
            ):
                raise ValueError("selected source size/type differs from catalog")
            relative = PurePosixPath(*path.parts[2:]).as_posix()
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as content:
                payload = content.read(member.size + 1)
            if len(payload) != member.size:
                raise ValueError("truncated source")
            with target.open("xb") as destination:
                destination.write(payload)
            saved[member.name] = reference(workspace, target, private=private)
            if not wanted:
                break
    if wanted:
        raise ValueError("missing selected source members")
    frames = [
        {k: f[k] for k in ("camera", "timestamp", "weather", "role", "slot_ids")}
        | {"image": saved[f["image"]["member"]], "annotation": saved[f["annotation"]["member"]]}
        for f in protocol["frames"]
    ]
    old_hashes = {f["image"]["sha256"]: f["role"] for f in data["frames"]}
    prior_sources, _ = read_document(
        workspace, Path(protocol["inputs"]["prior_pucpr_sources"]["path"]).parent, "manifest.json"
    )
    prior_hashes = {f["image"]["sha256"] for f in prior_sources["frames"]}
    seen = {}
    for f in frames:
        digest, role = f["image"]["sha256"], f["role"]
        if (
            (role == "test" and digest in prior_hashes)
            or (digest in seen and seen[digest] != role)
            or (digest in old_hashes and (role == "test" or old_hashes[digest] != "train"))
        ):
            raise ValueError("source image crosses a training/evaluation boundary")
        seen[digest] = role
    write_json(
        output / "manifest.json",
        {
            "frames": frames,
            "archive": identity,
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "scope": "Raw selected bytes only; PUCPR labels/pixels must not be decoded "
            "until decision completion.",
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def load_sources(workspace: Path, protocol_path: Path, source_path: Path):
    protocol, data, private = load_protocol(workspace, protocol_path)
    packet, source_private = read_document(workspace, source_path, "manifest.json")
    private |= source_private
    if packet["protocol"] != reference(workspace, protocol_path / "protocol.json", private=private):
        raise ValueError("source packet belongs to another protocol")
    expected = [(f["camera"], f["timestamp"], f["role"], f["slot_ids"]) for f in protocol["frames"]]
    actual = [(f["camera"], f["timestamp"], f["role"], f["slot_ids"]) for f in packet["frames"]]
    if actual != expected:
        raise ValueError("source packet selection differs from frozen metadata")
    return protocol, data, packet, private


def tag_training(rows: list[dict], frames: dict, origin: str) -> list[dict]:
    if any(
        frames[r["camera"], r["timestamp"]]["role"] != "train" or r.get("role", "train") != "train"
        for r in rows
    ):
        raise ValueError("training tags cannot relabel validation/calibration/test roles")
    return [
        {
            **r,
            "role": "train",
            "origin": origin,
            "weather": frames[r["camera"], r["timestamp"]]["weather"],
            "time_bucket": time_bucket(r["timestamp"]),
            "priority": (
                frames[r["camera"], r["timestamp"]]["weather"] == "Sunny"
                and time_bucket(r["timestamp"]) != "middle"
            )
            or r["argmax"] != r["label"],
        }
        for r in rows
    ]


def extra_cache(workspace: Path, packet: dict, data: dict, baseline: dict, private: bool):
    extra_frames = [f for f in packet["frames"] if f["role"] == "train"]
    selected = {(f["camera"], f["timestamp"]): set(f["slot_ids"]) for f in extra_frames}
    # A supplement may contain one class only. Existing TRAIN anchors satisfy the
    # shared cache's two-class guard, then are removed along with unselected slots.
    base_frames = {(f["camera"], f["timestamp"]): f for f in data["frames"] if f["role"] == "train"}
    anchors = {}
    for label in (0, 1):
        row = next(r for r in baseline["selection_inputs"]["train"] if r["label"] == label)
        key = row["camera"], row["timestamp"]
        anchors[key] = base_frames[key]
    all_data = cache(
        workspace, {"frames": [*extra_frames, *anchors.values()]}, "train", 0.0, private=private
    )
    indices = [
        i
        for i, r in enumerate(all_data[3])
        if r["slot_id"] in selected.get((r["camera"], r["timestamp"]), ())
    ]
    if not indices:
        raise ValueError("no labeled supplementary focused targets")
    excluded = [
        r for r in all_data[5] if r["slot_id"] in selected.get((r["camera"], r["timestamp"]), ())
    ]
    return (
        all_data[0][indices],
        all_data[1][indices],
        [all_data[2][i] for i in indices],
        [all_data[3][i] for i in indices],
        all_data[4][indices],
        excluded,
    )


def run(workspace: Path, protocol_path: Path, source_path: Path) -> Path:
    import torch

    protocol, data, packet, private = load_sources(workspace, protocol_path, source_path)
    plan = protocol["plan"]
    spec = from_dict(TrainingSpec, protocol["training"])
    output = (
        workspace
        / ("private/artifacts" if private else "artifacts")
        / "camera_pv_targeted_trials"
        / protocol_path.name
    ).resolve()
    if (
        not output.is_relative_to(workspace)
        or output.is_relative_to(workspace / "private") != private
    ):
        raise ValueError("trial privacy/path mismatch")
    output.mkdir(parents=True, exist_ok=False)
    training_dir, decision_dir = output / "training", output / "decision"
    training_dir.mkdir()
    decision_dir.mkdir()
    supported = torch.set_flush_denormal(plan["runtime"]["flush_denormal_during_training"])
    torch.set_num_threads(spec.training_threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(spec.seed)
    torch.use_deterministic_algorithms(True)
    baseline, _ = read_document(workspace, Path(plan["baseline_trained"]), "trained.json")
    audit, _ = read_document(workspace, Path(plan["coverage_audit"]), "audit.json")
    base = cache(workspace, data, "train", 0.0, private=private)
    validation = cache(workspace, data, "validation", 0.0, private=private)
    require_same_targets(baseline["selection_inputs"]["train"], base[3], exact_inputs=True)
    require_same_targets(
        baseline["selection_inputs"]["validation"], validation[3], exact_inputs=True
    )
    supplemental = extra_cache(workspace, packet, data, baseline, private)
    extra_predictions = infer(workspace, baseline["onnx"], supplemental, private=private)
    frame_map = {(f["camera"], f["timestamp"]): f for f in (*data["frames"], *packet["frames"])}
    original_rows = [r for r in audit["rows"] if r["role"] == "train"]
    require_same_targets(original_rows, base[3], exact_inputs=True)
    rows = [
        *tag_training(original_rows, frame_map, "baseline_train"),
        *tag_training(extra_predictions, frame_map, "supplement"),
    ]
    pool_x = torch.cat((base[0], supplemental[0]))
    pool_y = torch.cat((base[1], supplemental[1]))
    indices, sampling = build_bank(rows, from_dict(SamplingSpec, plan["sampling"]))
    write_json(
        training_dir / "sampling.json",
        {
            "spec": plan["sampling"],
            "source_pool": rows,
            "epoch_bank_indices": indices,
            "summary": sampling,
            "supplement_exclusions": supplemental[5],
            "source_manifest": reference(workspace, source_path / "manifest.json", private=private),
        },
    )
    del base, supplemental
    epoch_data = (
        pool_x[indices],
        pool_y[indices],
        [rows[i]["camera"] for i in indices],
        [rows[i] for i in indices],
    )
    model = build_model(spec.architecture)
    if sum(p.numel() for p in model.parameters()) != 12546:
        raise ValueError("original architecture/parameter count required")
    try:
        import psutil

        affinity = psutil.Process().cpu_affinity()
    except (ImportError, AttributeError):
        affinity = None
    provenance = capture_provenance(
        workspace, runtime_packages=("torch", "numpy", "Pillow", "onnxruntime", "onnx")
    )
    print("Training pool/bank:", sampling, flush=True)
    try:
        model, history, epoch = fit(model, epoch_data, validation[:4], spec)
    finally:
        torch.set_flush_denormal(False)
    del epoch_data
    checkpoint = training_dir / "weights.pt"
    with checkpoint.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    digest = sha256_file(checkpoint)
    identity = ArtifactIdentity(
        checkpoint.relative_to(workspace).as_posix(), digest, "checkpoint", digest
    )
    selected = [
        i
        for camera in sorted(set(validation[2]))
        for i in [i for i, c in enumerate(validation[2]) if c == camera][:16]
    ]
    onnx = export_onnx(
        model,
        validation[0][:1],
        training_dir / "onnx",
        workspace=workspace,
        checkpoint_sha256=digest,
        verification_batches=tuple(validation[0][i : i + 1].numpy() for i in selected),
    )
    validation_predictions = infer(workspace, to_dict(onnx), validation, private=private)
    pool_data = (pool_x, pool_y, [r["camera"] for r in rows], rows)
    train_predictions = infer(workspace, to_dict(onnx), pool_data, private=private)
    write_json(
        training_dir / "trained.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "sources": reference(workspace, source_path / "manifest.json", private=private),
            "config": spec,
            "checkpoint": identity,
            "onnx": onnx,
            "nominal": count_nominal(model, (1, 3, 64, 64)),
            "best_epoch": epoch,
            "history": history,
            "sampling": reference(workspace, training_dir / "sampling.json", private=private),
            "training_predictions": train_predictions,
            "validation_predictions": validation_predictions,
            "runtime": {
                "flush_denormal_requested": plan["runtime"]["flush_denormal_during_training"],
                "flush_denormal_supported": supported,
                "restored_false_before_export": True,
                "training_threads": spec.training_threads,
                "allowed_cpu_indices": affinity,
            },
            "provenance": provenance,
            "device": capture_device_profile(),
            "test_decoded": False,
        },
    )
    close(training_dir)
    del model, pool_x, pool_y, pool_data, validation
    calibration = cache(workspace, data, "calibration", 0.0, private=private)
    predictions = infer(workspace, to_dict(onnx), calibration, private=private)
    old_decision, _ = read_document(workspace, Path(plan["baseline_decision"]), "decision.json")
    require_same_targets(old_decision["predictions"], predictions, exact_inputs=True)
    rule = protocol["threshold_rule"]
    point = select_threshold(predictions, rule)
    write_json(
        decision_dir / "decision.json",
        {
            **point,
            "rule": rule,
            "predictions": predictions,
            "trained": reference(workspace, training_dir / "trained.json", private=private),
            "onnx_sha256": onnx.sha256,
            "test_decoded": False,
            "provenance": capture_provenance(workspace),
        },
    )
    close(decision_dir)
    write_json(
        output / "trial.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "sources": reference(workspace, source_path / "manifest.json", private=private),
            "training": reference(workspace, training_dir / "trained.json", private=private),
            "decision": reference(workspace, decision_dir / "decision.json", private=private),
        },
    )
    close(output)
    print("Calibration:", point, flush=True)
    return output


def assess(workspace: Path, protocol_path: Path, source_path: Path, trial_path: Path) -> Path:
    protocol, data, packet, private = load_sources(workspace, protocol_path, source_path)
    trial, trial_private = read_document(workspace, trial_path, "trial.json")
    private |= trial_private
    if trial["protocol"] != reference(
        workspace, protocol_path / "protocol.json", private=private
    ) or trial["sources"] != reference(workspace, source_path / "manifest.json", private=private):
        raise ValueError("trial/protocol/source mismatch before test decoding")
    trained, _ = read_document(workspace, trial_path / "training", "trained.json")
    decision, _ = read_document(workspace, trial_path / "decision", "decision.json")
    if (
        trained["protocol"] != trial["protocol"]
        or trained["sources"] != trial["sources"]
        or trained["config"] != protocol["training"]
        or trained["onnx"]["checkpoint_sha256"] != trained["checkpoint"]["sha256"]
        or decision["trained"]
        != reference(workspace, trial_path / "training/trained.json", private=private)
        or decision["onnx_sha256"] != trained["onnx"]["sha256"]
        or decision["rule"] != protocol["threshold_rule"]
    ):
        raise ValueError("model/decision mismatch before test decoding")
    for key in ("checkpoint", "onnx"):
        from_dict(ArtifactIdentity, trained[key]).verify(workspace, private=private)
    fitted = select_threshold(decision["predictions"], decision["rule"])
    if any(decision[k] != fitted[k] for k in fitted):
        raise ValueError("decision differs from calibration evidence")
    old_cal, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_decision"]), "decision.json"
    )
    require_same_targets(old_cal["predictions"], decision["predictions"], exact_inputs=True)
    baseline, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_trained"]), "trained.json"
    )
    old_test, _ = read_document(
        workspace, Path(protocol["plan"]["baseline_assessment"]), "assessment.json"
    )
    output = reserve(workspace, "camera_pv_targeted_assessment", private)
    predictions, metrics, coverage, focused = {}, {}, {}, {}
    groups = protocol["plan"]["sampling"]["groups"]
    for domain, source in (("ufpr_retrospective", data), ("pucpr_new_days", packet)):
        tensors = cache(workspace, source, "test", 0.0, private=private)
        if domain == "ufpr_retrospective":
            old_rows = old_test["predictions"]["multiview"]
            require_same_targets(old_rows, tensors[3], exact_inputs=True)
        else:
            old_rows = infer(workspace, baseline["onnx"], tensors, private=private)
        new_rows = infer(workspace, trained["onnx"], tensors, private=private)
        require_same_targets(old_rows, new_rows, exact_inputs=True)
        predictions[domain] = {"baseline": old_rows, "targeted": new_rows}
        metrics[domain] = {
            "baseline": grouped_metrics(old_rows, old_cal["threshold"]),
            "targeted": grouped_metrics(new_rows, decision["threshold"]),
        }
        coverage[domain] = {"evaluated": len(new_rows), "excluded": tensors[5]}
        if domain == "ufpr_retrospective":
            focused[domain] = {
                name: [
                    {
                        "camera": camera,
                        "slot_id": slot,
                        **grouped_metrics(
                            [r for r in rows if r["camera"] == camera and r["slot_id"] == slot],
                            threshold,
                        )[camera],
                    }
                    for camera, slots in groups.items()
                    for slot in slots
                ]
                for name, rows, threshold in (
                    ("baseline", old_rows, old_cal["threshold"]),
                    ("targeted", new_rows, decision["threshold"]),
                )
            }
        del tensors
    gates = {
        d: {
            n: {
                c: (
                    m["threshold"] is not None
                    and meets_rule(m["threshold"], protocol["threshold_rule"])
                )
                for c, m in cameras.items()
            }
            for n, cameras in methods.items()
        }
        for d, methods in metrics.items()
    }
    write_json(
        output / "assessment.json",
        {
            "protocol": trial["protocol"],
            "sources": trial["sources"],
            "trained": decision["trained"],
            "decision": reference(
                workspace, trial_path / "decision/decision.json", private=private
            ),
            "metrics": metrics,
            "focused_groups": focused,
            "coverage": coverage,
            "gates": gates,
            "predictions": predictions,
            "scope": protocol["plan"]["scope"],
            "provenance": capture_provenance(
                workspace, runtime_packages=("numpy", "Pillow", "onnxruntime")
            ),
            "device": capture_device_profile(),
            "quality_only": True,
        },
    )
    lines = [
        "# Camera/PV targeted data/sampling",
        "",
        protocol["plan"]["scope"],
        "",
        f"Selected epoch: {trained['best_epoch']}; frozen threshold: {decision['threshold']}",
        "",
        "| Domain | Model | Camera | Rule | Accuracy | False free | Risk | Free recall |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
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
                        f"{m['false_free_count']}/{matrix[0][0] + matrix[1][0]} | "
                        f"{risk_text} | {m['recall_free']:.2%} |"
                    )
    lines.extend(
        (
            "",
            f"Gates: {gates}",
            "",
            "Same RGB64 input pixels for each paired target. "
            "Old UFPR is retrospective; PUCPR has new days of the previously evaluated camera. "
            "Focused-group metrics and explicit unknown-source coverage remain in assessment.json. "
            "Empirical correlated-image fractions are not future guarantees. No post-test changes.",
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
    freeze_cmd = commands.add_parser("freeze")
    freeze_cmd.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/targeted_plan.json")
    )
    for command in ("prepare", "run", "assess"):
        sub = commands.add_parser(command)
        sub.add_argument("--protocol", type=Path, required=True)
        if command in ("run", "assess"):
            sub.add_argument("--sources", type=Path, required=True)
        if command == "assess":
            sub.add_argument("--trial", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "freeze":
        output = freeze(root, args.plan)
    elif args.command == "prepare":
        output = prepare(root, args.protocol)
    elif args.command == "run":
        output = run(root, args.protocol, args.sources)
    else:
        output = assess(root, args.protocol, args.sources, args.trial)
    print(output.relative_to(root).as_posix(), flush=True)


if __name__ == "__main__":
    main()
