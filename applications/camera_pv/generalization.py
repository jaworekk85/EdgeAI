"""Bounded, metadata-selected spatial/view generalization of the frozen parking CNN."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.official_data import (
    camera_members,
    catalog_archive,
    eligible_days,
    verify_archive,
)
from applications.camera_pv.pklot import FileIdentity, crop_slot, parse_annotation
from applications.camera_pv.train import load_trained, write_json
from edge_ai.datasets.classification import ImageTransform
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict


def uniform(rows, count):
    if not rows or count < 1:
        raise ValueError("nonempty bounded metadata selection required")
    count = min(count, len(rows))
    return (
        [rows[0]]
        if count == 1
        else [rows[i * (len(rows) - 1) // (count - 1)] for i in range(count)]
    )


def select_new_view(catalog: dict, count: int) -> list[dict]:
    candidates = {
        day: sorted(
            [f for f in catalog["frames"] if f["day"] == day and f["weather"] == "Sunny"],
            key=lambda f: f["timestamp"],
        )
        for day in eligible_days(catalog)
    }
    days = sorted(day for day, frames in candidates.items() if len(frames) >= count)
    if len(days) < 3 or not 1 <= count <= 20:
        raise ValueError("new view requires at least three eligible sunny dates and bounded frames")
    chosen = [days[(len(days) - 1) // 3], days[2 * (len(days) - 1) // 3]]
    if len(set(chosen)) != 2:
        raise ValueError("new view date rule must produce two distinct dates")
    return [f for day in chosen for f in uniform(candidates[day], count)]


def acquire(workspace: Path, plan_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    private = (workspace / plan_ref["path"]).is_relative_to(workspace / "private")
    plan = json.loads((workspace / plan_ref["path"]).read_text())
    if plan["new_camera"] != "UFPR04" or plan["new_view_days"] != 2:
        raise ValueError("this pilot supports one new view and two dates")
    catalog_path = catalog_archive(workspace, plan["new_camera"])
    catalog = json.loads(catalog_path.read_text())
    selected = select_new_view(catalog, plan["new_view_frames_per_day"])
    archive, identity = verify_archive(workspace)
    wanted = {
        f[key]["member"]: f[key]["bytes"] for f in selected for key in ("image", "annotation")
    }
    output = reserve(workspace, "camera_pv_generalization_source", private)
    saved, files = {}, []
    with tarfile.open(archive, "r|gz") as stream:
        for member, path, _ in camera_members(stream, plan["new_camera"]):
            if member.name not in wanted:
                continue
            if member.size != wanted.pop(member.name):
                raise ValueError("archive entry differs from frozen catalog")
            with stream.extractfile(member) as content:
                payload = content.read(member.size + 1)
            if len(payload) != member.size:
                raise ValueError("truncated selected original frame/XML")
            name = PurePosixPath(*path.parts[2:]).as_posix()
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as destination:
                destination.write(payload)
            saved[member.name] = reference(workspace, target, private=private)
            files.append(name)
            if not wanted:
                break
    if wanted:
        raise ValueError("selected original entries missing; incomplete extraction retained")
    frames = [
        {
            "camera": plan["new_camera"],
            "timestamp": f["timestamp"],
            "weather": f["weather"],
            "image": saved[f["image"]["member"]],
            "annotation": saved[f["annotation"]["member"]],
        }
        for f in selected
    ]
    write_json(
        output / "source.json",
        {
            "plan": plan_ref,
            "archive": identity,
            "catalog": reference(workspace, catalog_path),
            "frames": frames,
            "selection_rule": plan["selection_rule"],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("source.json", *files))
    return output


def freeze(workspace: Path, plan_path: Path, source_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text())
    new, private = read_document(workspace, source_path, "source.json")
    decision, decision_private = read_document(workspace, Path(plan["decision"]), "decision.json")
    assets = load_trained(workspace, Path(plan["trained"]))
    refs = {
        "plan": plan_ref,
        "new_source": reference(workspace, source_path / "source.json", private=True),
        "holdout": reference(workspace, Path(plan["holdout_manifest"]), private=True),
        "trained": reference(workspace, Path(plan["trained"]), private=True),
        "decision": reference(workspace, Path(plan["decision"]) / "decision.json", private=True),
    }
    private |= decision_private or any(
        (workspace / ref["path"]).is_relative_to(workspace / "private") for ref in refs.values()
    )
    if (
        new["plan"] != plan_ref
        or assets.get("precision", "fp32") != "fp32"
        or decision["trained"] != refs["trained"]
        or decision["onnx_sha256"] != assets["onnx"]["sha256"]
        or decision["checkpoint_sha256"] != assets["checkpoint"]["sha256"]
        or decision["threshold"] is None
    ):
        raise ValueError("new-view study requires matched frozen source/model/threshold")
    original = json.loads((workspace / refs["holdout"]["path"]).read_text())
    marker = json.loads(
        (workspace / refs["holdout"]["path"]).parent.joinpath("complete.json").read_text()
    )
    if (
        marker != {"manifest_sha256": refs["holdout"]["sha256"]}
        or original["selection"]["camera"] != "UFPR05"
    ):
        raise ValueError("same-view evaluation source identity mismatch")
    days = defaultdict(dict)
    for row in original["samples"]:
        if row["split"] != "test":
            raise ValueError("same-view generalization requires held-out dates")
        days[row["timestamp"][:10]][row["timestamp"]] = row
    if len(days) != 2 or not 1 <= plan["same_view_frames_per_day"] <= 30:
        raise ValueError("same-view pilot requires two bounded original test days")
    frames = []
    for day, samples in sorted(days.items()):
        for row in uniform([samples[t] for t in sorted(samples)], plan["same_view_frames_per_day"]):
            frames.append(
                {
                    "camera": "UFPR05",
                    "timestamp": row["timestamp"],
                    "image": row["image"],
                    "annotation": row["annotation"],
                }
            )
    frames += new["frames"]
    for frame in frames:
        for key in ("image", "annotation"):
            from_dict(FileIdentity, frame[key]).verify(workspace, private=private)
    output = reserve(workspace, "camera_pv_generalization_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": refs,
            "frames": frames,
            "threshold": decision["threshold"],
            "onnx": assets["onnx"],
            "transform": assets["manifests"]["train"]["transform"],
            "code": [
                reference(workspace, Path(p))
                for p in (
                    "applications/camera_pv/generalization.py",
                    "applications/camera_pv/pklot.py",
                    "src/edge_ai/datasets/classification.py",
                )
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    return output


def run(workspace: Path, protocol_path: Path) -> Path:
    import onnxruntime as ort
    from PIL import Image

    workspace = workspace.resolve(strict=True)
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    for ref in [*protocol["inputs"].values(), *protocol["code"]]:
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("frozen generalization input/code hash mismatch")
    assets = load_trained(workspace, Path(protocol["inputs"]["trained"]["path"]))
    if assets["onnx"] != protocol["onnx"]:
        raise ValueError("frozen ONNX identity changed")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(workspace / assets["onnx"]["path"]),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    transform = from_dict(ImageTransform, protocol["transform"])
    rows = []
    for frame in protocol["frames"]:
        image_path = from_dict(FileIdentity, frame["image"]).verify(workspace, private=private)
        annotation_path = from_dict(FileIdentity, frame["annotation"]).verify(
            workspace, private=private
        )
        spaces = parse_annotation(annotation_path, frame["camera"], None, allow_unlabeled=True)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        for slot, (label, polygon, box) in sorted(spaces.items()):
            group = (
                "new_camera_UFPR04"
                if frame["camera"] == "UFPR04"
                else ("known_slots_1_5" if slot <= 5 else "new_slots_6_40")
            )
            crop = crop_slot(image, box, polygon, "polygon_mask")
            tensor = transform.apply_image(crop)
            logits = [
                float(v) for v in session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
            ]
            if len(logits) != 2 or not all(math.isfinite(v) for v in logits):
                raise ValueError("finite binary logits required")
            maximum = max(logits)
            scores = [math.exp(v - maximum) for v in logits]
            probability = scores[0] / sum(scores)
            rows.append(
                {
                    "group": group,
                    "timestamp": frame["timestamp"],
                    "camera": frame["camera"],
                    "slot_id": slot,
                    "label": label,
                    "polygon": polygon,
                    "image": frame["image"],
                    "annotation": frame["annotation"],
                    "input_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
                    "logits": logits,
                    "free_score": probability,
                    "argmax": 0 if logits[0] >= logits[1] else 1,
                    "conservative": 0 if probability >= protocol["threshold"] else 1,
                }
            )
    summaries = {}
    for group in sorted({r["group"] for r in rows}):
        selected = [r for r in rows if r["group"] == group]
        labeled = [r for r in selected if r["label"] is not None]
        summaries[group] = {
            "frames": len({r["timestamp"] for r in selected}),
            "samples": len(selected),
            "unlabeled": len(selected) - len(labeled),
            **{
                name: occupancy_metrics([r["label"] for r in labeled], [r[name] for r in labeled])
                for name in ("argmax", "conservative")
            },
        }
    output = reserve(workspace, "camera_pv_generalization", private)
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
            "groups": summaries,
            "predictions": rows,
            "energy_j": None,
            "limits": protocol["plan"]["interpretation"],
            "provenance": capture_provenance(
                workspace, runtime_packages=("onnxruntime", "Pillow", "numpy")
            ),
        },
    )
    lines = [
        "# Frozen CNN spatial/view generalization",
        "",
        protocol["plan"]["interpretation"],
        "",
        "| Group | Labeled crops | Argmax accuracy | Conservative accuracy | "
        "Free recall | False-free / predicted-free |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, summary in summaries.items():
        metrics = summary["conservative"]
        matrix = metrics["confusion_true_rows_predicted_columns"]
        predicted_free = matrix[0][0] + matrix[1][0]
        recall = f"{metrics['recall_free']:.2%}" if metrics["recall_free"] is not None else "n/a"
        lines.append(
            f"| {name} | {metrics['count']} | {summary['argmax']['accuracy']:.2%} | "
            f"{metrics['accuracy']:.2%} | {recall} | "
            f"{metrics['false_free_count']}/{predicted_free} |"
        )
    lines.extend(
        [
            "",
            "No training or recalibration. These are bounded, correlated samples; "
            "camera and place generalization are distinct from an independent new field test.",
            "",
        ]
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    finish(output, ("report.json", "report.md"))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("acquire")
    command.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/generalization_plan.json")
    )
    command = sub.add_parser("freeze")
    command.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/generalization_plan.json")
    )
    command.add_argument("--source", type=Path, required=True)
    command = sub.add_parser("run")
    command.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "acquire":
        output = acquire(workspace, args.plan)
    elif args.command == "freeze":
        output = freeze(workspace, args.plan, args.source)
    else:
        output = run(workspace, args.protocol)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
