"""Frozen CPU feasibility: one pretrained segmenter, full frame versus tiled calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.segmentation import (
    VEHICLES,
    SegmentationSpec,
    duplicate_groups,
    reproject_mask,
    tile_boxes,
    visible_union,
)
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile
from edge_ai.profiling.memory import RSSSampler
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt"
PACKAGE_VERSION = "8.3.221"
CODE_PATHS = (
    "applications/camera_pv/segmentation.py",
    "applications/camera_pv/segmentation_pilot.py",
    "applications/camera_pv/improvement.py",
    "applications/camera_pv/train.py",
    "src/edge_ai/utils/artifacts.py",
    "src/edge_ai/utils/provenance.py",
    "src/edge_ai/utils/serialization.py",
    "src/edge_ai/devices/profile.py",
    "src/edge_ai/profiling/memory.py",
)
PACKAGES = ("torch", "torchvision", "ultralytics", "numpy", "Pillow", "psutil",
            "opencv-python-headless", "ultralytics-thop", "scipy", "polars", "requests")


def acquire(workspace: Path) -> Path:
    output = reserve(workspace, "camera_pv_segmentation_weights", False)
    target = output / "yolo11n-seg.pt"
    request = urllib.request.Request(WEIGHTS_URL, headers={"User-Agent": "EdgeAI-feasibility"})
    with urllib.request.urlopen(request, timeout=40) as response:
        host = urlparse(response.geturl()).hostname or ""
        if host != "github.com" and not host.endswith(".githubusercontent.com"):
            raise ValueError("unexpected model download origin")
        count = 0
        with target.open("xb") as stream:
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > 25 * 1024**2:
                    raise ValueError("model acquisition exceeds 25 MiB bound")
                stream.write(chunk)
    write_json(output / "source.json", {
        "url": WEIGHTS_URL, "weights": reference(workspace, target), "bytes": count,
        "license": "AGPL-3.0; deployment/distribution license not decided",
        "hash_scope": "local acquired SHA256; not an independently published checksum",
        "provenance": capture_provenance(workspace),
    })
    finish(output, ("source.json", "yolo11n-seg.pt"))
    return output


def freeze(workspace: Path, plan_path: Path, weights_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    spec = from_dict(SegmentationSpec, plan["spec"])
    if (plan["model"], plan["package_version"], plan["weights_url"]) != (
        "yolo11n-seg", PACKAGE_VERSION, WEIGHTS_URL,
    ):
        raise ValueError("pilot is limited to one pinned pretrained segmenter")
    source, source_private = read_document(
        workspace, Path(plan["source_protocol"]), "protocol.json",
    )
    weights, weights_private = read_document(workspace, weights_path, "source.json")
    if source_private or weights_private or weights["url"] != WEIGHTS_URL:
        raise ValueError("this pilot supports public source inputs only")
    frames = {}
    for case in source["cases"]:
        sample = case["source"]
        if sample["split"] != "train":
            raise ValueError("exploratory segmentation uses training-day sources only")
        image = reference(workspace, Path(sample["image"]["path"]))
        if image != sample["image"]:
            raise ValueError("source image hash mismatch")
        frames.setdefault(image["path"], {
            "image": image, "timestamp": sample["timestamp"], "size": case["image_size"],
            "weather": case["weather"],
        })
    if len(frames) != 5:
        raise ValueError("pilot requires the five frozen earlier detector frames")
    output = reserve(workspace, "camera_pv_segmentation_protocol", False)
    write_json(output / "protocol.json", {
        "plan": plan, "spec": spec, "frames": list(frames.values()),
        "plan_source": plan_ref,
        "source_protocol": reference(workspace, Path(plan["source_protocol"]) / "protocol.json"),
        "weight_source": reference(workspace, weights_path / "source.json"),
        "weights": weights["weights"],
        "code": [reference(workspace, Path(p)) for p in CODE_PATHS],
        "provenance": capture_provenance(workspace, runtime_packages=PACKAGES),
    })
    finish(output, ("protocol.json",))
    return output


def verify(workspace: Path, protocol: dict):
    for identity in (
        protocol["plan_source"], protocol["source_protocol"], protocol["weight_source"],
        protocol["weights"], *protocol["code"], *(f["image"] for f in protocol["frames"]),
    ):
        if reference(workspace, Path(identity["path"])) != identity:
            raise ValueError("frozen segmentation input/code hash mismatch")
    if version("ultralytics") != PACKAGE_VERSION:
        raise ValueError("Ultralytics package version differs from protocol")


def predict(model, image, tile, frame_size, call_id, spec):
    result = model.predict(
        source=image, imgsz=spec.tile_size, device="cpu", half=False, batch=1,
        conf=spec.confidence, iou=spec.nms_iou, classes=list(VEHICLES),
        retina_masks=True, rect=False, augment=False, max_det=100,
        save=False, verbose=False,
    )[0]
    items = []
    if result.masks is not None:
        masks = result.masks.data.cpu().numpy() > 0.5
        if len(masks) != len(result.boxes):
            raise ValueError("box/mask output counts differ")
        for mask, label, score in zip(
            masks, result.boxes.cls.tolist(), result.boxes.conf.tolist(),
        ):
            item = reproject_mask(mask, VEHICLES[int(label)], score, tile, frame_size, call_id)
            if item is not None:
                items.append(item)
    return items


def tensor_observer():
    """Largest individual exposed tensor only; not a peak live-memory estimator."""
    import torch

    largest = {"elements": 0}

    def observe(name, value):
        if isinstance(value, torch.Tensor):
            if value.numel() > largest["elements"]:
                largest.update(
                    module=name, shape=list(value.shape), dtype=str(value.dtype),
                    elements=value.numel(), fp32_host_bytes=value.numel() * value.element_size(),
                )
        elif isinstance(value, (tuple, list)):
            for item in value:
                observe(name, item)
        elif isinstance(value, dict):
            for item in value.values():
                observe(name, item)
    return largest, observe


def save_variant(output, prefix, image, items, calls, spec):
    import numpy as np
    from PIL import Image, ImageDraw

    height, width = image.shape[:2]
    union = visible_union(items, (width, height))
    groups = duplicate_groups(items, spec.duplicate_mask_fraction)
    arrays = {f"mask_{i:04d}": item.mask for i, item in enumerate(items)}
    arrays["visible_vehicle_union"] = union
    with (output / f"{prefix}_masks.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    records = [{
        "label": item.label, "confidence": item.confidence, "box": item.box,
        "call_id": item.call_id, "touches_internal_tile_edge": item.touches_internal_tile_edge,
        "mask_array": f"mask_{i:04d}", "mask_pixels": int(item.mask.sum()),
        "mask_sha256": hashlib.sha256(item.mask.tobytes()).hexdigest(),
    } for i, item in enumerate(items)]
    rgb = image[:, :, ::-1].copy()
    blended = rgb.copy()
    blended[union] = (0.55 * rgb[union] + 0.45 * np.array([255, 80, 20])).astype("uint8")
    canvas = Image.fromarray(blended)
    draw = ImageDraw.Draw(canvas)
    for number, group in enumerate(groups, 1):
        first = items[group[0]]
        x0, y0, x1, y1 = first.box
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="yellow", width=1)
        draw.text((x0, max(0, y0 - 12)), f"{number} {first.confidence:.2f}", fill="yellow")
    canvas.save(output / f"{prefix}_overlay.png")
    Image.fromarray(union.astype("uint8") * 255).save(output / f"{prefix}_visible.png")
    return {
        "raw_instances": records, "duplicate_groups": groups, "group_count": len(groups),
        "internal_edge_instances": sum(i.touches_internal_tile_edge for i in items),
        "visible_union_pixels": int(union.sum()),
        "calls": calls, "frame_seconds": sum(c["seconds"] for c in calls),
        "timing_scope": "per-call copy, preprocess, model, masks, CPU reprojection; "
                        "excludes disk decode, cross-tile merging and visual output",
    }


def run(workspace: Path, protocol_path: Path) -> Path:
    protocol, private = read_document(workspace, protocol_path, "protocol.json")
    if private:
        raise ValueError("private integration requires a separately reviewed protocol")
    verify(workspace, protocol)
    spec = from_dict(SegmentationSpec, protocol["spec"])
    output = reserve(workspace, "camera_pv_segmentation", False, result=True)
    # Library settings/caches are separate from immutable scientific result directories.
    os.environ["YOLO_CONFIG_DIR"] = str(workspace / "artifacts/camera_pv_segmentation_runtime")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_VERBOSE"] = "false"
    sampler = RSSSampler(0.01)
    sampler.start()
    try:
        import cv2
        import torch
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        torch.manual_seed(spec.seed)
        torch.set_num_threads(spec.threads)
        torch.set_num_interop_threads(1)
        model = YOLO(str(workspace / protocol["weights"]["path"]), task="segment")
        model.model.float().eval()
        parameters = sum(p.numel() for p in model.model.parameters())
        bias = sum(p.numel() for name, p in model.model.named_parameters() if name.endswith("bias"))
        largest, observe = tensor_observer()
        hooks = [module.register_forward_hook(
            lambda module, args, value, name=name: observe(name, (args, value)),
        ) for name, module in model.model.named_modules()]
        import numpy as np

        warmup = np.zeros((spec.tile_size, spec.tile_size, 3), dtype=np.uint8)
        started = perf_counter()
        predict(model, warmup, (0, 0, 320, 320), (320, 320), -1, spec)
        warmup_seconds = perf_counter() - started
        for hook in hooks:
            hook.remove()
        predict(model, warmup, (0, 0, 320, 320), (320, 320), -1, spec)
        frames = []
        for index, frame in enumerate(protocol["frames"]):
            image = cv2.imread(str(workspace / frame["image"]["path"]))
            if image is None or list(image.shape[1::-1]) != frame["size"]:
                raise ValueError("frame decode/size mismatch")
            width, height = frame["size"]
            row = {"source": frame, "variants": {}}
            for variant, boxes in (
                ("full", [(0, 0, width, height)]),
                ("tiled", tile_boxes(width, height, spec)),
            ):
                items, calls = [], []
                for call_id, tile in enumerate(boxes):
                    x0, y0, x1, y1 = tile
                    crop = image[y0:y1, x0:x1]
                    fingerprint = hashlib.sha256(crop.tobytes()).hexdigest()
                    started = perf_counter()
                    found = predict(model, crop.copy(), tile, (width, height), call_id, spec)
                    elapsed = perf_counter() - started
                    items.extend(found)
                    calls.append({"tile": tile, "input_bgr_sha256": fingerprint,
                                  "seconds": elapsed, "raw_instances": len(found)})
                row["variants"][variant] = save_variant(
                    output, f"frame_{index:02d}_{variant}", image, items, calls, spec,
                )
                print(f"Frame {index + 1}/5 {variant}: {len(items)} raw masks, "
                      f"{len(row['variants'][variant]['duplicate_groups'])} groups", flush=True)
            frames.append(row)
    finally:
        memory = sampler.stop((workspace / protocol["weights"]["path"]).stat().st_size)
    verify(workspace, protocol)
    nominal = {
        "parameters_unfused": parameters,
        "hypothetical_int8_nonbias_int32_bias_bytes": parameters - bias + 4 * bias,
        "hypothetical_all_int16_parameter_bytes": parameters * 2,
        "largest_exposed_host_tensor": largest,
        "same_tensor_hypothetical_int8_bytes": largest["elements"],
        "input_int8_bytes": 320 * 320 * 3,
        "one_tile_bitpacked_mask_bytes": 320 * 320 // 8,
        "scope": "Nominal counts only, not a quantized model or MCU peak RAM. Largest tensor "
                 "excludes simultaneous live tensors, internal temporaries and kernel scratch. "
                 "Quantization support/quality, parameter buffers/scales, camera, full scene map, "
                 "radio and end-to-end energy remain unverified. Host stores all masks for audit; "
                 "an embedded port would need a bounded streaming merge.",
    }
    write_json(output / "report.json", {
        "protocol": reference(workspace, protocol_path / "protocol.json"),
        "spec": spec, "model": protocol["weights"], "frames": frames,
        "nominal_embedded_budget": nominal, "memory": memory,
        "warmup_seconds_first_call_excluded": warmup_seconds,
        "device": capture_device_profile(),
        "provenance": capture_provenance(workspace, runtime_packages=PACKAGES),
        "formal_quality_metrics": None, "energy_j": None, "energy_estimate_j": None,
        "limits": protocol["plan"]["interpretation"] + " " + protocol["plan"]["hardware_gate"],
    })
    lines = ["# Tiled vehicle segmentation — CPU feasibility", "",
             "Same five explored training-day frames; no training or threshold search.", "",
             "| Frame | Full groups | Tiled groups (heuristic) | Tiles | Full s | Tiled s |",
             "|---|---:|---:|---:|---:|---:|"]
    for index, frame in enumerate(frames):
        full, tiled = frame["variants"]["full"], frame["variants"]["tiled"]
        lines.append(f"| {index} | {full['group_count']} | {tiled['group_count']} | "
                     f"{len(tiled['calls'])} | {full['frame_seconds']:.3f} | "
                     f"{tiled['frame_seconds']:.3f} |")
    lines += ["", "Group counts are NOT detection accuracy. Missing masks do not prove free space.",
              "No car-mask truth, ground-plane calibration or maneuverability assessment.",
              "", f"Parameters: {parameters:,}; hypothetical INT8 weights+INT32 bias: "
              f"{nominal['hypothetical_int8_nonbias_int32_bias_bytes']:,} bytes.",
              f"Host sampled process RSS peak: {memory.peak_ram_bytes:,} bytes; not MCU RAM.",
              "", nominal["scope"], "", "Stop for review before further model/geometry work."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    finish(output, tuple(p.name for p in sorted(output.iterdir()) if p.is_file()))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "freeze", "run"))
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/segmentation_plan.json"),
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    if args.action == "fetch":
        path = acquire(workspace)
    elif args.action == "freeze" and args.weights:
        path = freeze(workspace, args.plan, args.weights)
    elif args.action == "run" and args.protocol:
        path = run(workspace, args.protocol)
    else:
        parser.error("freeze requires --weights; run requires --protocol")
    print(path, flush=True)


if __name__ == "__main__":
    main()
