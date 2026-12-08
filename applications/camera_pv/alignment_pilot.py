"""Frozen, development-only camera-alignment pilot; no training or detector."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

from applications.camera_pv.alignment import (
    AlignmentResult,
    AlignmentSpec,
    CameraAligner,
    slot_crop,
    static_mask,
    transform_points,
)
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.pklot import FileIdentity, parse_annotation
from applications.camera_pv.train import load_trained, write_json
from edge_ai.datasets.classification import ImageTransform
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict

CODE_PATHS = (
    "applications/camera_pv/alignment.py",
    "applications/camera_pv/alignment_pilot.py",
    "applications/camera_pv/pklot.py",
    "src/edge_ai/datasets/classification.py",
)


def freeze(workspace: Path, plan_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    pilot, private = read_document(workspace, Path(plan["pilot"]), "manifest.json")
    inputs = {
        "plan": plan_ref,
        "pilot": reference(workspace, Path(plan["pilot"]) / "manifest.json", private=True),
        "config": reference(workspace, Path(plan["alignment_config"]), private=True),
        "trained": reference(workspace, Path(plan["trained"]), private=True),
        "source_manifest": pilot["source_manifest"],
    }
    private |= any(
        (workspace / ref["path"]).is_relative_to(workspace / "private") for ref in inputs.values()
    )
    for ref in inputs.values():
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("alignment input hash mismatch")
    source_path = workspace / inputs["source_manifest"]["path"]
    marker = json.loads((source_path.parent / "complete.json").read_text())
    if marker != {"manifest_sha256": inputs["source_manifest"]["sha256"]}:
        raise ValueError("source completion mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    config = json.loads((workspace / inputs["config"]["path"]).read_text(encoding="utf-8"))
    from_dict(AlignmentSpec, config)
    if (
        source["selection"]["camera"] != plan["camera"]
        or plan["warmup"] < 1
        or not 1 <= plan["repetitions"] <= 10
        or plan["opencv_threads"] != 1
        or plan["ort_threads"] != 1
        or not 1 <= len(plan["motions"]) <= 20
    ):
        raise ValueError("alignment plan exceeds bounded CPU scope")
    frames = {}
    for sample in source["samples"]:
        if sample["split"] == "train":
            group = frames.setdefault(sample["timestamp"], [])
            if group and (group[0]["image"], group[0]["annotation"]) != (
                sample["image"],
                sample["annotation"],
            ):
                raise ValueError("inconsistent frame identities")
            group.append(sample)
    pairs = []
    for stamp in sorted({c["source"]["timestamp"] for c in pilot["cases"]}):
        if stamp not in frames or source["selection"]["day_splits"].get(stamp[:10]) != "train":
            raise ValueError("alignment pilot may use only training-day anchors")
        earlier = [t for t in frames if t[:10] == stamp[:10] and t < stamp]
        ref = (
            min(
                earlier,
                key=lambda t: abs(
                    (datetime.fromisoformat(stamp) - datetime.fromisoformat(t)).total_seconds()
                    - 1800,
                ),
            )
            if earlier
            else stamp
        )
        pairs.append(
            {
                "anchor": frames[stamp][0],
                "reference": frames[ref][0],
                "targets": frames[stamp],
                "same_frame_reference": ref == stamp,
            }
        )
    if (
        not pairs
        or len(pairs) > 18
        or len({p["anchor"]["timestamp"][:10] for p in pairs}) != len(pairs)
    ):
        raise ValueError("alignment pilot requires one anchor per day, at most 18 days")
    # Validate images/XML before reserving a complete protocol. Their identities are pinned below.
    for pair in pairs:
        for row in (pair["anchor"], pair["reference"]):
            for key in ("image", "annotation"):
                from_dict(FileIdentity, row[key]).verify(workspace, private=private)
    output = reserve(workspace, "camera_pv_alignment_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "schema_version": 1,
            "plan": plan,
            "config": config,
            "inputs": inputs,
            "pairs": pairs,
            "code": [reference(workspace, Path(p)) for p in CODE_PATHS],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    return output


def classify(image, valid, targets, session, transform):
    rows = []
    for target in targets:
        crop = slot_crop(image, valid, target["polygon"])
        logits = (
            None
            if crop is None
            else session.run(
                None,
                {session.get_inputs()[0].name: transform.apply_image(crop)},
            )[0][0]
        )
        rows.append(
            {
                "slot_id": target["slot_id"],
                "label": target["occupied"],
                "prediction": None if logits is None else int(logits.argmax()),
                "logits": None if logits is None else [float(x) for x in logits],
            }
        )
    return rows


def summarize(rows, acceptance):
    import numpy as np

    nominal = [r for r in rows if r["expected"] == "accept"]
    accepted = [r for r in nominal if r["alignment"]["accepted"]]
    errors = [r["geometry_after_mean_pixels"] for r in accepted]
    common_before, common_after, labels = [], [], []
    corrected_count, total = 0, 0
    all_before, all_before_labels = [], []
    for row in nominal:
        for before, after in zip(row["uncorrected"], row["corrected"]):
            if before["label"] is None:
                continue
            total += 1
            if after["prediction"] is not None:
                corrected_count += 1
            if before["prediction"] is not None:
                all_before.append(before["prediction"])
                all_before_labels.append(before["label"])
            if before["prediction"] is not None and after["prediction"] is not None:
                labels.append(before["label"])
                common_before.append(before["prediction"])
                common_after.append(after["prediction"])
    before = occupancy_metrics(labels, common_before) if labels else None
    after = occupancy_metrics(labels, common_after) if labels else None
    bad_accepts = sum(r["alignment"]["accepted"] for r in rows if r["expected"] == "reject")
    rate = len(accepted) / len(nominal) if nominal else 0.0
    p95 = float(np.percentile(errors, 95)) if errors else None
    criteria = {
        "nominal_acceptance": rate >= acceptance["min_nominal_acceptance"],
        "accepted_geometry": p95 is not None
        and p95 <= acceptance["max_accepted_geometry_p95_pixels"],
        "bad_rejection": bad_accepts <= acceptance["max_bad_accepts"],
        "matched_classification": before is not None
        and (before["accuracy"] - after["accuracy"]) * 100
        <= acceptance["max_common_accuracy_drop_pp"],
    }
    return {
        "nominal_frames": len(nominal),
        "accepted_nominal": len(accepted),
        "nominal_acceptance": rate,
        "bad_controls": len(rows) - len(nominal),
        "bad_accepts": bad_accepts,
        "accepted_geometry_mean_p95_pixels": p95,
        "geometry_before_mean_pixels": float(
            np.mean([r["geometry_before_mean_pixels"] for r in nominal])
        ),
        "geometry_before_on_accepted_mean_pixels": float(
            np.mean([r["geometry_before_mean_pixels"] for r in accepted])
        )
        if accepted
        else None,
        "geometry_after_on_accepted_mean_pixels": float(np.mean(errors)) if errors else None,
        "classification_targets": total,
        "classified_after": corrected_count,
        "classification_coverage": corrected_count / total if total else 0.0,
        "all_available_uncorrected": occupancy_metrics(all_before_labels, all_before)
        if all_before
        else None,
        "common_uncorrected": before,
        "common_corrected": after,
        "rejections": dict(
            Counter(r["alignment"]["reason"] for r in rows if not r["alignment"]["accepted"])
        ),
        "criteria": criteria,
        "passed": all(criteria.values()),
    }


def run(workspace: Path, protocol_path: Path) -> Path:
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageDraw

    workspace = workspace.resolve(strict=True)
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    for ref in [*protocol["inputs"].values(), *protocol["code"]]:
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("frozen alignment input/code hash mismatch")
    spec = from_dict(AlignmentSpec, protocol["config"])
    plan = protocol["plan"]
    assets = load_trained(workspace, Path(protocol["inputs"]["trained"]["path"]))
    if (
        assets["manifests"]["train"]["source_manifest_sha256"]
        != protocol["inputs"]["source_manifest"]["sha256"]
    ):
        raise ValueError("classifier and pilot must share bound development source")
    if assets.get("precision", "fp32") != "fp32" or assets["manifests"]["train"]["class_names"] != [
        "free",
        "occupied",
    ]:
        raise ValueError("alignment pilot requires frozen binary FP32 model")
    transform = from_dict(ImageTransform, assets["manifests"]["train"]["transform"])
    cv2.setNumThreads(plan["opencv_threads"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = plan["ort_threads"]
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(workspace / assets["onnx"]["path"]),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    output = reserve(workspace, "camera_pv_alignment", private)
    files, rows, maps, setup = [], [], [], []
    (output / "maps").mkdir()
    (output / "examples").mkdir()
    for index, pair in enumerate(protocol["pairs"]):
        images, annotations = {}, {}
        for key in ("reference", "anchor"):
            row = pair[key]
            path = from_dict(FileIdentity, row["image"]).verify(workspace, private=private)
            with Image.open(path) as image:
                if list(image.size) != plan["image_size"]:
                    raise ValueError("camera image size differs from frozen map")
                images[key] = np.asarray(image.convert("RGB"))
            path = from_dict(FileIdentity, row["annotation"]).verify(workspace, private=private)
            annotations[key] = parse_annotation(path, plan["camera"], None, allow_unlabeled=True)
        for target in pair["targets"]:
            label, polygon, _ = annotations["anchor"][target["slot_id"]]
            if label != target["occupied"] or polygon != tuple(tuple(p) for p in target["polygon"]):
                raise ValueError("pilot label/geometry differs from verified XML")
        started = perf_counter()
        mask = static_mask(
            tuple(plan["image_size"]),
            plan["static_polygons"],
            [v[1] for v in annotations["reference"].values()],
            spec.descriptor_margin_pixels,
        )
        aligner = CameraAligner(images["reference"], mask, spec)
        setup.append(perf_counter() - started)
        stamp = pair["anchor"]["timestamp"]
        ref_name = f"maps/{index:02d}_reference.png"
        mask_name = f"maps/{index:02d}_static_mask.png"
        Image.fromarray(images["reference"]).save(output / ref_name)
        Image.fromarray(mask).save(output / mask_name)
        files.extend((ref_name, mask_name))
        maps.append(
            {
                "schema_version": 1,
                "camera": plan["camera"],
                "image_size": plan["image_size"],
                "source": pair["reference"],
                "reference_image": reference(workspace, output / ref_name, private=private),
                "static_mask": reference(workspace, output / mask_name, private=private),
                "slots": [
                    {"id": i, "polygon": value[1]}
                    for i, value in sorted(annotations["reference"].items())
                ],
                "same_frame_reference": pair["same_frame_reference"],
            }
        )
        image = images["anchor"]
        height, width = image.shape[:2]
        reference_targets = [
            {**t, "polygon": annotations["reference"][t["slot_id"]][1]} for t in pair["targets"]
        ]
        clean = classify(image, np.ones((height, width), bool), pair["targets"], session, transform)
        for motion in plan["motions"]:
            truth = cv2.getRotationMatrix2D(
                ((width - 1) / 2, (height - 1) / 2), motion["degrees"], 1.0
            )
            truth[:, 2] += [motion["dx"], motion["dy"]]
            current = cv2.warpAffine(image, truth, (width, height), flags=cv2.INTER_LINEAR)
            valid = (
                cv2.warpAffine(
                    np.ones((height, width), np.float32),
                    truth,
                    (width, height),
                    flags=cv2.INTER_LINEAR,
                )
                >= 1.0
            )
            if motion["kind"] == "blank":
                current[:] = 127
            elif motion["kind"] == "static_occluded":
                current[aligner.search_mask > 0] = 127
            elif motion["kind"] != "motion":
                raise ValueError("unknown frozen image condition")
            for _ in range(plan["warmup"]):
                aligner.estimate(current)
            elapsed = []
            for _ in range(plan["repetitions"]):
                started = perf_counter()
                result = aligner.estimate(current)
                elapsed.append(perf_counter() - started)
            corrected = [dict(t, prediction=None, logits=None) for t in clean]
            error_after, rectify_seconds = None, None
            expected_points = np.concatenate(
                [
                    transform_points(annotations["anchor"][i][1], truth)
                    for i in sorted(annotations["reference"])
                ]
            )
            reference_points = np.concatenate(
                [
                    np.asarray(annotations["reference"][i][1], dtype=np.float64)
                    for i in sorted(annotations["reference"])
                ]
            )
            if result.accepted:
                started = perf_counter()
                fixed, visible = aligner.rectify(current, result)
                # Mask out synthetic border pixels as well as pixels outside the current image.
                visible &= (
                    cv2.warpAffine(
                        valid.astype(np.float32),
                        np.asarray(result.reference_to_current),
                        (width, height),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    )
                    >= 1.0
                )
                rectify_seconds = perf_counter() - started
                corrected = classify(fixed, visible, reference_targets, session, transform)
                error_after = float(
                    np.linalg.norm(
                        transform_points(reference_points, result.reference_to_current)
                        - expected_points,
                        axis=1,
                    ).mean()
                )
            oracle = None
            if motion["expected"] == "accept":
                # Offline comparator only: the estimator never receives this known matrix.
                truth_result = AlignmentResult(True, "offline_truth", to_dict(truth.tolist()))
                fixed, visible = aligner.rectify(current, truth_result)
                visible &= (
                    cv2.warpAffine(
                        valid.astype(np.float32),
                        truth,
                        (width, height),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    )
                    >= 1.0
                )
                oracle = classify(fixed, visible, pair["targets"], session, transform)
            rows.append(
                {
                    "timestamp": stamp,
                    "reference_timestamp": pair["reference"]["timestamp"],
                    "same_frame_reference": pair["same_frame_reference"],
                    "motion": motion["name"],
                    "expected": motion["expected"],
                    "known_image_transform": truth.tolist(),
                    "map_index": index,
                    "generated_rgb_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
                    "generated_shape": list(current.shape),
                    "generated_dtype": str(current.dtype),
                    "alignment": to_dict(result),
                    "alignment_seconds": elapsed,
                    "rectify_seconds_single_observation": rectify_seconds,
                    "geometry_before_mean_pixels": float(
                        np.linalg.norm(reference_points - expected_points, axis=1).mean()
                    ),
                    "geometry_after_mean_pixels": error_after,
                    "clean": clean,
                    "uncorrected": classify(current, valid, reference_targets, session, transform),
                    "corrected": corrected,
                    "offline_known_transform": oracle,
                }
            )
            if index < 3 and motion["name"] in ("identity", "combined"):
                preview = Image.fromarray(current)
                draw = ImageDraw.Draw(preview)
                for target in reference_targets:
                    points = [tuple(p) for p in target["polygon"]]
                    draw.line([*points, points[0]], fill="#ff5e5e", width=2)
                    true_points = [
                        tuple(p)
                        for p in transform_points(
                            annotations["anchor"][target["slot_id"]][1], truth
                        )
                    ]
                    draw.line([*true_points, true_points[0]], fill="#77ff33", width=2)
                    if result.accepted:
                        points = [
                            tuple(p) for p in transform_points(points, result.reference_to_current)
                        ]
                        draw.line([*points, points[0]], fill="#00ddff", width=2)
                name = f"examples/{index:02d}_{motion['name']}.png"
                preview.save(output / name)
                files.append(name)
        print(f"Alignment: {index + 1}/{len(protocol['pairs'])} days", flush=True)
    summary = summarize(rows, plan["acceptance"])
    all_times = [t for row in rows for t in row["alignment_seconds"]]
    summary["alignment_latency_ms"] = {
        "median": float(np.median(all_times) * 1000),
        "p95": float(np.percentile(all_times, 95) * 1000),
        "scope": "cached-reference estimate only; all conditions incl. cheap rejections; "
        "no I/O/inference",
    }
    value = {
        "schema_version": 1,
        "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
        "model": assets["onnx"],
        "maps": maps,
        "rows": rows,
        "summary": summary,
        "reference_setup_seconds": setup,
        "device": capture_device_profile(),
        "provenance": capture_provenance(
            workspace, runtime_packages=("numpy", "Pillow", "opencv-python-headless", "onnxruntime")
        ),
        "energy_j": None,
        "energy_estimate_j": None,
        "energy_unavailable_reason": "No power measurement or energy model in alignment pilot",
        "limits": "Development frames, one camera, repeated synthetic image-plane motions. "
        "Geometry uses transformed XML, not physical motion ground truth. "
        "No camera translation/parallax validation or comfort/energy claim. "
        "Classification uses frozen FP32 argmax, not the conservative operating threshold.",
    }
    write_json(output / "report.json", value)
    write_report(output, value)
    finish(output, ("report.json", "report.md", "examples.html", *files))
    return output


def write_report(output, value):
    summary = value["summary"]
    lines = [
        "# Small camera-motion alignment pilot",
        "",
        value["limits"],
        "",
        f"Acceptance criteria: {summary['criteria']}; passed={summary['passed']}.",
        "",
        f"Nominal accepted: {summary['accepted_nominal']}/{summary['nominal_frames']}; "
        f"bad controls accepted: {summary['bad_accepts']}/{summary['bad_controls']}.",
        "",
        f"Corrected labeled-target coverage: {summary['classified_after']}/"
        f"{summary['classification_targets']}.",
        "",
        "Geometry after correction is conditional on accepted frames; see coverage above.",
        "",
        f"Mean point error, matched accepted frames: "
        f"{summary['geometry_before_on_accepted_mean_pixels']} -> "
        f"{summary['geometry_after_on_accepted_mean_pixels']} px.",
        "",
        f"95th percentile of accepted per-frame mean errors: "
        f"{summary['accepted_geometry_mean_p95_pixels']} px.",
        "",
    ]
    for name in ("all_available_uncorrected", "common_uncorrected", "common_corrected"):
        lines.extend([f"{name}: {summary[name]}", ""])
    lines.extend(
        [
            f"Alignment latency (ms): {summary['alignment_latency_ms']}",
            "",
            "Raw times, predictions, refusals, exact sources and maps: report.json.",
            "",
            "Review this milestone before any detector or PV experiment.",
            "",
        ]
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    pictures = []
    for path in sorted((output / "examples").glob("*.png")):
        data = base64.b64encode(path.read_bytes()).decode()
        pictures.append(
            f'<h2>{path.stem}</h2><img alt="Contours" src="data:image/png;base64,{data}">'
        )
    with (output / "examples.html").open("x", encoding="utf-8") as stream:
        stream.write(
            """<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Alignment examples</title><style>body{font:18px system-ui;max-width:1300px;margin:auto}
img{max-width:100%}</style><h1>Alignment examples</h1>
<p>Red: unchanged reference contour. Green: synthetically transformed XML contour.
Cyan: estimated contour, if accepted. Missing cyan means unknown.</p>"""
            + "\n".join(pictures)
            + "</html>"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("freeze")
    command.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/alignment_plan.json")
    )
    command = sub.add_parser("run")
    command.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    output = (
        freeze(workspace, args.plan) if args.command == "freeze" else run(workspace, args.protocol)
    )
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
