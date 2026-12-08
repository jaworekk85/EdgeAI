"""Metadata-only multiview day splits and verified all-slot in-memory crop caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.official_data import eligible_days, verify_archive
from applications.camera_pv.pklot import FileIdentity, crop_slot, parse_annotation
from applications.camera_pv.train import TrainingSpec, load_trained, write_json
from edge_ai.datasets.classification import ImageTransform
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict


def split_days(catalog: dict, test_blocked: set[str], plan: dict) -> dict[str, str]:
    for key in (
        "test_days_per_camera",
        "validation_days_per_camera",
        "calibration_days_per_camera",
        "min_frames_in_day",
        "frames_per_train_day",
        "frames_per_other_day",
    ):
        if type(plan[key]) is not int or plan[key] < 1:
            raise ValueError("split counts must be positive integers")
    days = [
        d
        for d in eligible_days(catalog)
        if catalog["days"][d]["frames"] >= plan["min_frames_in_day"]
    ]
    test_pool = [d for d in days if d not in test_blocked]
    if len(test_pool) < plan["test_days_per_camera"]:
        raise ValueError("insufficient eligible held-out dates")
    tests = uniform(test_pool, plan["test_days_per_camera"])
    remaining = [d for d in days if d not in tests]
    if len(remaining) <= plan["validation_days_per_camera"] + plan["calibration_days_per_camera"]:
        raise ValueError("insufficient development dates")
    validation = uniform(remaining, plan["validation_days_per_camera"])
    remaining = [d for d in remaining if d not in validation]
    calibration = uniform(remaining, plan["calibration_days_per_camera"])
    train = [d for d in remaining if d not in calibration]
    if not train:
        raise ValueError("split leaves no training dates")
    roles = {
        day: role
        for role, dates in (
            ("train", train),
            ("validation", validation),
            ("calibration", calibration),
            ("test", tests),
        )
        for day in dates
    }
    if len(roles) != len(days):
        raise ValueError("day split contains overlaps or missing dates")
    return roles


def prepare(workspace: Path, plan_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    private = (workspace / plan_ref["path"]).is_relative_to(workspace / "private")
    plan = json.loads((workspace / plan_ref["path"]).read_text())
    spec = from_dict(TrainingSpec, plan["training"])
    if spec.architecture != "parking_ds_cnn_wide_v1" or spec.max_parameters != 20000:
        raise ValueError("multiview repair retains the original bounded architecture")
    audit, audit_private = read_document(workspace, Path(plan["audit"]), "audit.json")
    private |= audit_private
    assets = load_trained(workspace, Path(plan["baseline"]))
    private |= assets["privacy"] == "private"
    old_source = Path(assets["manifests"]["train"]["source_manifest_path"])
    old_ref = reference(workspace, old_source, private=private)
    if old_ref["sha256"] != assets["manifests"]["train"]["source_manifest_sha256"]:
        raise ValueError("baseline source identity mismatch")
    old = json.loads((workspace / old_source).read_text())
    # Block the entire prior evaluation, not only the illustrated audit subset.
    previous_ref = reference(workspace, Path(audit["source"]["path"]), private=private)
    if previous_ref != audit["source"]:
        raise ValueError("audit source identity mismatch")
    previous, previous_private = read_document(
        workspace, Path(previous_ref["path"]).parent, "report.json"
    )
    private |= previous_private
    audit_dates = {r["timestamp"][:10] for r in previous["predictions"] if r["camera"] == "UFPR04"}
    archive, identity = verify_archive(workspace)
    frames, roles = [], {}
    refs = {
        "plan": plan_ref,
        "baseline": reference(workspace, Path(plan["baseline"]), private=private),
        "baseline_source": old_ref,
        "previous_evaluation": previous_ref,
        "baseline_decision": reference(
            workspace, Path(plan["baseline_decision"]) / "decision.json", private=private
        ),
        "audit": reference(workspace, Path(plan["audit"]) / "audit.json", private=private),
    }
    for camera in ("UFPR05", "UFPR04"):
        path = Path("data/pklot_official") / f"catalog_{camera}_v1.json"
        catalog = json.loads((workspace / path).read_text())
        if catalog["archive"]["sha256"] != identity["sha256"]:
            raise ValueError("catalog archive mismatch")
        refs[camera] = reference(workspace, path)
        blocked = set(old["selection"]["day_splits"]) if camera == "UFPR05" else audit_dates
        roles[camera] = split_days(catalog, blocked, plan)
        for day, role in sorted(roles[camera].items()):
            candidates = sorted(
                [f for f in catalog["frames"] if f["day"] == day], key=lambda f: f["timestamp"]
            )
            count = (
                plan["frames_per_train_day"] if role == "train" else plan["frames_per_other_day"]
            )
            frames.extend({**f, "camera": camera, "role": role} for f in uniform(candidates, count))
    output = reserve(workspace, "camera_pv_multiview_data", private)
    # Freeze all assignments before any selected annotation or image is read.
    write_json(
        output / "selection.json",
        {
            "plan": plan,
            "inputs": refs,
            "roles": roles,
            "frames": frames,
            "archive": identity,
            "provenance": capture_provenance(workspace),
        },
    )
    wanted = {f[k]["member"]: f[k]["bytes"] for f in frames for k in ("image", "annotation")}
    saved, files = {}, ["selection.json"]
    total = 0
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
                raise ValueError("unsafe or oversized archive")
            if member.name not in wanted:
                continue
            if (
                not member.isfile()
                or member.size != wanted.pop(member.name)
                or member.size > 10 * 1024**2
            ):
                raise ValueError("selected archive entry mismatch")
            relative = PurePosixPath(*path.parts[2:]).as_posix()
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as content:
                payload = content.read(member.size + 1)
            if len(payload) != member.size:
                raise ValueError("truncated selected source")
            with target.open("xb") as destination:
                destination.write(payload)
            saved[member.name] = reference(workspace, target, private=private)
            files.append(relative)
            if len(saved) % 100 == 0:
                print(f"Multiview extraction: {len(saved)}/{len(frames) * 2} files", flush=True)
            if not wanted:
                break
    if wanted:
        raise ValueError("selected sources missing; incomplete preparation preserved")
    resolved = [
        {
            "camera": f["camera"],
            "role": f["role"],
            "timestamp": f["timestamp"],
            "weather": f["weather"],
            "image": saved[f["image"]["member"]],
            "annotation": saved[f["annotation"]["member"]],
        }
        for f in frames
    ]
    seen = {}
    for frame in resolved:
        digest, role = frame["image"]["sha256"], frame["role"]
        if digest in seen and seen[digest] != role:
            raise ValueError("identical source frame crosses split roles")
        seen[digest] = role
    write_json(
        output / "manifest.json",
        {
            "plan": plan,
            "inputs": refs,
            "roles": roles,
            "frames": resolved,
            "code": [
                reference(workspace, Path(p))
                for p in (
                    "applications/camera_pv/multiview_data.py",
                    "applications/camera_pv/multiview.py",
                    "applications/camera_pv/model.py",
                    "applications/camera_pv/pklot.py",
                    "applications/camera_pv/train.py",
                    "applications/camera_pv/metrics.py",
                    "applications/camera_pv/improvement.py",
                    "applications/camera_pv/official_data.py",
                    "applications/camera_pv/generalization.py",
                    "src/edge_ai/export/onnx.py",
                    "src/edge_ai/datasets/classification.py",
                )
            ],
            "scope": plan["interpretation"],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("manifest.json", *files))
    return output


def rebind_reader(workspace: Path, previous_path: Path) -> Path:
    """New immutable reader revision with identical sources, dates and sampling.

    Used before the first optimizer step when official XML's Point spelling exposed
    a parser bug. The original source preparation and aborted run are preserved.
    """
    previous, private = read_document(workspace, previous_path, "manifest.json")
    for ref in previous["inputs"].values():
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("source preparation input identity mismatch")
    output = reserve(workspace, "camera_pv_multiview_data", private)
    source = reference(workspace, previous_path / "manifest.json", private=private)
    revision = {
        "reason": "Official XML uses both point and Point; accept both without geometry changes. "
        "Sources, day roles, sampling and labels unchanged.",
        "source_preparation": source,
        "provenance": capture_provenance(workspace),
    }
    write_json(
        output / "selection.json",
        {
            **revision,
            "roles": previous["roles"],
            "inherited_selection": reference(
                workspace, previous_path / "selection.json", private=private
            ),
        },
    )
    write_json(
        output / "manifest.json",
        {
            **previous,
            "inputs": {**previous["inputs"], "source_preparation": source},
            "code": [reference(workspace, Path(ref["path"])) for ref in previous["code"]],
            "reader_revision": revision,
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("selection.json", "manifest.json"))
    return output


def cache(workspace: Path, data: dict, role: str, *, private: bool):
    import numpy as np
    import torch
    from PIL import Image

    if role not in {"train", "validation", "calibration", "test"}:
        raise ValueError("unknown cache role")
    images, labels, cameras, samples = [], [], [], []
    selected = [f for f in data["frames"] if f["role"] == role]
    for index, frame in enumerate(selected):
        path = FileIdentity(**frame["image"]).verify(workspace, private=private)
        xml = FileIdentity(**frame["annotation"]).verify(workspace, private=private)
        spaces = parse_annotation(xml, frame["camera"], None, allow_unlabeled=True)
        with Image.open(path) as raw:
            image = raw.convert("RGB")
        for slot, (label, polygon, box) in sorted(spaces.items()):
            if label is None:
                continue
            if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
                raise ValueError("source polygon outside image")
            tensor = ImageTransform().apply_image(crop_slot(image, box, polygon, "polygon_mask"))[0]
            images.append(tensor)
            labels.append(label)
            cameras.append(frame["camera"])
            samples.append(
                {
                    "camera": frame["camera"],
                    "timestamp": frame["timestamp"],
                    "slot_id": slot,
                    "label": label,
                    "input_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
                }
            )
        if (index + 1) % 50 == 0:
            print(f"Multiview cache {role}: {index + 1}/{len(selected)} frames", flush=True)
    if not images or set(labels) != {0, 1}:
        raise ValueError("cache requires both labeled classes")
    return (
        torch.from_numpy(np.stack(images)),
        torch.tensor(labels, dtype=torch.long),
        cameras,
        samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/multiview_plan.json")
    )
    parser.add_argument(
        "--reuse-data",
        type=Path,
        help="freeze reader correction with unchanged already verified sources",
    )
    args = parser.parse_args()
    output = (
        rebind_reader(Path.cwd(), args.reuse_data)
        if args.reuse_data
        else prepare(Path.cwd(), args.plan)
    )
    print(output.relative_to(Path.cwd()).as_posix(), flush=True)
