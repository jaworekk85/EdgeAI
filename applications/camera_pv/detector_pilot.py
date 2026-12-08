"""Frozen full-frame detector inspection on a few previously selected parking cases."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
from time import perf_counter

from applications.camera_pv.detector import (
    WEIGHTS_PREFIX,
    WEIGHTS_URL,
    DetectorSpec,
    decode_boxes,
    fetch_weights,
    load_detector,
    overlaps,
)
from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.pklot import FileIdentity, parse_annotation
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile
from edge_ai.profiling.memory import RSSSampler
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict

CODE_PATHS = (
    "applications/camera_pv/detector.py",
    "applications/camera_pv/detector_pilot.py",
    "applications/camera_pv/pklot.py",
)


def freeze(workspace: Path, plan_path: Path, weights_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    plan_ref = reference(workspace, plan_path, private=True)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    spec = from_dict(DetectorSpec, plan["spec"])
    if (
        plan["architecture"] != "ssdlite320_mobilenet_v3_large"
        or plan["weights"] != "COCO_V1"
        or plan["input_size"] != [320, 320]
    ):
        raise ValueError("pilot supports one fixed pretrained detector")
    shortlist, private = read_document(workspace, Path(plan["shortlist"]), "manifest.json")
    pilot_ref = shortlist["pilot"]
    pilot, pilot_private = read_document(workspace, Path(pilot_ref["path"]).parent, "manifest.json")
    weights, weights_private = read_document(workspace, weights_path, "source.json")
    inputs = {
        "plan": plan_ref,
        "pilot": pilot_ref,
        "source_manifest": pilot["source_manifest"],
        "shortlist": reference(workspace, Path(plan["shortlist"]) / "manifest.json", private=True),
        "weight_source": reference(workspace, weights_path / "source.json", private=True),
        "weights": weights["weights"],
    }
    private |= (
        pilot_private
        or weights_private
        or any(
            (workspace / r["path"]).is_relative_to(workspace / "private") for r in inputs.values()
        )
    )
    for ref in inputs.values():
        if reference(workspace, Path(ref["path"]), private=private) != ref:
            raise ValueError("detector input hash mismatch")
    if (
        weights["url"] != WEIGHTS_URL
        or weights["publisher_sha256_prefix"] != WEIGHTS_PREFIX
        or not weights["weights"]["sha256"].startswith(WEIGHTS_PREFIX)
    ):
        raise ValueError("detector requires pinned official COCO weights")
    source_path = workspace / inputs["source_manifest"]["path"]
    source = json.loads(source_path.read_text(encoding="utf-8"))
    marker = json.loads((source_path.parent / "complete.json").read_text())
    if marker != {"manifest_sha256": inputs["source_manifest"]["sha256"]}:
        raise ValueError("detector development source completion mismatch")
    originals = {}
    for row in source["samples"]:
        if row["split"] == "train":
            pair = (row["image"], row["annotation"])
            if originals.setdefault(row["timestamp"], pair) != pair:
                raise ValueError("one timestamp must reference one original frame")
    cases = {c["id"]: c for c in pilot["cases"]}
    ids = [e["id"] for e in shortlist["examples"]]
    if not 1 <= len(ids) <= 6 or len(set(ids)) != len(ids):
        raise ValueError("detector pilot requires at most six unique cases")
    selected = []
    for identifier in ids:
        case = cases[identifier]
        row = case["source"]
        if (
            row["split"] != "train"
            or source["selection"]["day_splits"].get(row["timestamp"][:10]) != "train"
            or originals.get(row["timestamp"]) != (row["image"], row["annotation"])
        ):
            raise ValueError("detector pilot uses matching training-day originals only")
        from_dict(FileIdentity, row["image"]).verify(workspace, private=private)
        path = from_dict(FileIdentity, row["annotation"]).verify(workspace, private=private)
        label, polygon, _ = parse_annotation(
            path, source["selection"]["camera"], (row["slot_id"],), allow_unlabeled=True
        )[row["slot_id"]]
        if label != row["occupied"] or polygon != tuple(tuple(p) for p in row["polygon"]):
            raise ValueError("case geometry/occupancy differs from verified XML")
        selected.append(case)
    output = reserve(workspace, "camera_pv_detector_protocol", private)
    write_json(
        output / "protocol.json",
        {
            "schema_version": 1,
            "plan": plan,
            "spec": spec,
            "cases": selected,
            "inputs": inputs,
            "code": [reference(workspace, Path(p)) for p in CODE_PATHS],
            "provenance": capture_provenance(workspace),
        },
    )
    finish(output, ("protocol.json",))
    return output


def infer_frames(workspace, protocol, private):
    """Called in a fresh CLI process; sampler includes imports, loading and inference."""
    spec = from_dict(DetectorSpec, protocol["spec"])
    weights = workspace / protocol["inputs"]["weights"]["path"]
    sampler = RSSSampler(spec.rss_interval_s)
    sampler.start()
    try:
        import torch
        from PIL import Image

        started = perf_counter()
        model, preprocessing = load_detector(weights, spec)
        setup_seconds = perf_counter() - started
        parameters = sum(p.numel() for p in model.parameters())
        frames = {}
        with torch.inference_mode():
            for case in protocol["cases"]:
                identity = case["source"]["image"]
                key = identity["path"]
                if key in frames:
                    if frames[key]["image"] != identity:
                        raise ValueError("duplicate image path has inconsistent hash")
                    continue
                path = from_dict(FileIdentity, identity).verify(workspace, private=private)
                with Image.open(path) as raw:
                    image = raw.convert("RGB")
                if list(image.size) != case["image_size"]:
                    raise ValueError("detector image size differs from case geometry")
                started = perf_counter()
                tensor = preprocessing(image)
                preprocessing_seconds = perf_counter() - started
                for _ in range(spec.warmup):
                    model([tensor])
                elapsed, fingerprints = [], []
                for _ in range(spec.repetitions):
                    started = perf_counter()
                    result = model([tensor])[0]
                    elapsed.append(perf_counter() - started)
                    detections = decode_boxes(
                        result["boxes"].tolist(),
                        result["labels"].tolist(),
                        result["scores"].tolist(),
                        image.size,
                        spec,
                    )
                    fingerprints.append(
                        hashlib.sha256(
                            json.dumps(
                                to_dict(detections), sort_keys=True, allow_nan=False
                            ).encode()
                        ).hexdigest()
                    )
                frames[key] = {
                    "image": identity,
                    "timestamp": case["source"]["timestamp"],
                    "image_size": list(image.size),
                    "detections": to_dict(detections),
                    "inference_seconds": elapsed,
                    "preprocessing_seconds_single_observation": preprocessing_seconds,
                    "repeat_output_sha256": fingerprints,
                    "repeat_outputs_identical": len(set(fingerprints)) == 1,
                    "input_tensor_sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
                    "input_tensor_shape": list(tensor.shape),
                    "input_tensor_dtype": str(tensor.dtype),
                }
                print(f"Detector: {len(frames)} unique frames", flush=True)
    finally:
        memory = sampler.stop(weights.stat().st_size)
    return list(frames.values()), memory, parameters, setup_seconds


def run(workspace: Path, protocol_path: Path) -> Path:
    workspace = workspace.resolve(strict=True)
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    for identity in [*protocol["inputs"].values(), *protocol["code"]]:
        if reference(workspace, Path(identity["path"]), private=private) != identity:
            raise ValueError("frozen detector input/code hash mismatch")
    spec = from_dict(DetectorSpec, protocol["spec"])
    frames, memory, parameters, setup_seconds = infer_frames(workspace, protocol, private)
    output = reserve(workspace, "camera_pv_detector", private)
    (output / "frames").mkdir()
    (output / "examples").mkdir()
    by_image = {f["image"]["path"]: index for index, f in enumerate(frames)}
    cases = []
    for case in protocol["cases"]:
        index = by_image[case["source"]["image"]["path"]]
        boxes = [from_dict_vehicle(b) for b in frames[index]["detections"]]
        cases.append(
            {
                "id": case["id"],
                "frame_index": index,
                "source": case["source"],
                "context_box": case["context_box"],
                "image_size": case["image_size"],
                "overlap": overlaps(case["source"]["polygon"], boxes, spec.slot_overlap_threshold),
            }
        )
    times = sorted(t * 1000 for f in frames for t in f["inference_seconds"])

    # Linear percentile interpolation, consistent with numpy's default method.
    def percentile(q):
        position = (len(times) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(times) - 1)
        return times[lower] + (times[upper] - times[lower]) * (position - lower)

    value = {
        "schema_version": 1,
        "protocol": reference(workspace, protocol_path / "protocol.json", private=private),
        "spec": spec,
        "frames": frames,
        "cases": cases,
        "model": {
            "architecture": protocol["plan"]["architecture"],
            "weights": "COCO_V1",
            "precision": "fp32",
            "parameters": parameters,
            "checkpoint": protocol["inputs"]["weights"],
            "input_size": [320, 320],
        },
        "summary": {
            "cases": len(cases),
            "unique_frames": len(frames),
            "vehicle_detections": sum(len(f["detections"]) for f in frames),
            "cases_with_overlap_signal": sum(c["overlap"]["overlap_signal"] for c in cases),
            "latency_ms": {
                "median": percentile(0.5),
                "p95": percentile(0.95),
                "scope": "batch-1 model call, includes internal resize/normalize/NMS; "
                "excludes disk decode, PIL-to-tensor and geometry",
            },
        },
        "memory": memory,
        "load_seconds_excluding_torch_import": setup_seconds,
        "device": capture_device_profile(),
        "training_ready": False,
        "formal_quality_metrics": None,
        "formal_quality_unavailable_reason": "No labeled detection/physical obstruction "
        "ground truth",
        "energy_j": None,
        "energy_estimate_j": None,
        "energy_unavailable_reason": "No power measurement or energy model",
        "provenance": capture_provenance(
            workspace, runtime_packages=("torch", "torchvision", "Pillow", "numpy", "psutil")
        ),
    }
    files = render(workspace, output, value, private)
    write_json(output / "report.json", value)
    write_report(output, value)
    finish(output, ("report.json", "report.md", "examples.html", *files))
    return output


def from_dict_vehicle(value):
    from applications.camera_pv.detector import VehicleBox

    return from_dict(VehicleBox, value)


def render(workspace, output, value, private):
    from PIL import Image, ImageDraw, ImageFont

    files, pictures = [], []
    font = ImageFont.load_default(size=14)
    for index, frame in enumerate(value["frames"]):
        source = from_dict(FileIdentity, frame["image"]).verify(workspace, private=private)
        name = f"frames/{index:02d}{source.suffix}"
        with (output / name).open("xb") as stream:
            stream.write(source.read_bytes())
        frame["frame_copy"] = reference(workspace, output / name, private=private)
        files.append(name)
    for case in value["cases"]:
        frame = value["frames"][case["frame_index"]]
        with Image.open(workspace / frame["frame_copy"]["path"]) as raw:
            image = raw.convert("RGB")
        draw = ImageDraw.Draw(image)
        flagged = {i["box_id"] for i in case["overlap"]["intersections"] if i["signal"]}
        for index, box in enumerate(frame["detections"]):
            color = "#ff7700" if index in flagged else "#ffff55"
            draw.rectangle(box["xyxy"], outline=color, width=2)
            x, y = box["xyxy"][:2]
            draw.text(
                (x, max(0, y - 16)),
                f"{index}: {box['label']} {box['score']:.2f}",
                fill="black",
                stroke_width=2,
                stroke_fill=color,
                font=font,
            )
        polygon = [tuple(p) for p in case["source"]["polygon"]]
        draw.line([*polygon, polygon[0]], fill="#00ffdd", width=3)
        names = []
        for kind, preview in (("full", image), ("context", image.crop(case["context_box"]))):
            name = f"examples/{case['id']}_{kind}.png"
            preview.save(output / name)
            files.append(name)
            names.append(name)

        def picture(name):
            data = base64.b64encode((output / name).read_bytes()).decode()
            return f'<img alt="Vehicles and parking contour" src="data:image/png;base64,{data}">'

        pictures.append(
            f"<article><h2>{html.escape(case['id'])}</h2><p>Max single-box overlap: "
            f"{case['overlap']['max_single_box_fraction']:.1%}; "
            f"signal: {case['overlap']['overlap_signal']}</p>"
            + picture(names[1])
            + "<details><summary>Full frame</summary>"
            + picture(names[0])
            + "</details></article>"
        )
    with (output / "examples.html").open("x", encoding="utf-8") as stream:
        stream.write(
            """<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Vehicle detector pilot</title><style>body{font:18px system-ui;max-width:1280px;
margin:20px auto;padding:10px}img{max-width:100%}article{border-top:1px solid #999}</style>
<h1>Vehicle boxes versus parking contours</h1><p>Cyan: target slot. Yellow: detected
car/bus/truck. Orange: box covers at least 5% of target area. Labels show box ID and score.
Image overlap does not establish physical blockage. No detection does not establish vacancy.</p>"""
            + "\n".join(pictures)
            + "</html>"
        )
    return files


def write_report(output, value):
    summary = value["summary"]
    lines = [
        "# Pretrained vehicle detector pilot",
        "",
        "Six selected development cases, no training or tuning; image-space overlap only. "
        "No detection/obstruction ground truth, mAP, metric clearance or energy claim.",
        "",
        f"Summary: {summary}",
        "",
        f"Model: {value['model']['architecture']}; {value['model']['parameters']} parameters; "
        f"checkpoint {value['memory'].model_file_bytes} bytes.",
        "",
        f"Sampled process RSS peak: {value['memory'].peak_ram_bytes} bytes. "
        "Includes imports, native libraries, model and inputs; not model-only RAM. "
        "Raw times and RSS samples in report.json; samples may miss short peaks.",
        "",
        "| Case | Vehicle detections in full frame | Maximum box / slot area | Signal |",
        "| --- | ---: | ---: | --- |",
    ]
    for case in value["cases"]:
        frame = value["frames"][case["frame_index"]]
        lines.append(
            f"| {case['id']} | {len(frame['detections'])} | "
            f"{case['overlap']['max_single_box_fraction']:.2%} | "
            f"{case['overlap']['overlap_signal']} |"
        )
    lines.extend(
        [
            "",
            "Inspect examples.html before drawing conclusions. Overlap signals are not "
            "confirmed obstructions; no overlap is not confirmed usability.",
            "",
            "Stop for review before a PV simulation or another model.",
            "",
        ]
    )
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch")
    command = sub.add_parser("freeze")
    command.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/detector_plan.json")
    )
    command.add_argument("--weights", type=Path, required=True)
    command = sub.add_parser("run")
    command.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    workspace = Path.cwd()
    if args.command == "fetch":
        output = fetch_weights(workspace)
    elif args.command == "freeze":
        output = freeze(workspace, args.plan, args.weights)
    else:
        output = run(workspace, args.protocol)
    print(output.relative_to(workspace).as_posix(), flush=True)


if __name__ == "__main__":
    main()
