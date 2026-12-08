"""Frozen MobileNet motion diagnostics and hypothetical complete-node PV budgets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import replace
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
from applications.camera_pv.energy_sim import BatterySpec, BatteryState, NodeBudget
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.multiview import check_refs, select_threshold
from applications.camera_pv.pklot import FileIdentity, parse_annotation
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import normalize
from edge_ai.datasets.classification import ImageTransform
from edge_ai.devices.profile import capture_device_profile
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import from_dict, to_dict


def freeze(workspace: Path, plan_path: Path):
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    trained, _ = read_document(workspace, Path(plan["trained"]), "trained.json")
    decision, _ = read_document(workspace, Path(plan["decision"]), "decision.json")
    alignment, _ = read_document(workspace, Path(plan["alignment_protocol"]), "protocol.json")
    pv, _ = read_document(workspace, Path(plan["pv_protocol"]), "protocol.json")
    trained_ref = reference(workspace, Path(plan["trained"]) / "trained.json")
    if (
        trained["stage"] != "mobilenet_expanded"
        or trained["nominal"]["parameters"] != 928162
        or trained["nominal"]["counting_input_shape"] != [1, 3, 96, 96]
        or decision["trained"] != trained_ref
        or decision["threshold"] is None
    ):
        raise ValueError("requires the selected RGB96 MobileNet and its completed threshold")
    fitted = select_threshold(decision["predictions"], decision["rule"])
    if any(decision[k] != v for k, v in fitted.items()):
        raise ValueError("threshold differs from frozen calibration")
    if (
        plan["hours"] != 168
        or plan["intervals_s"] != [60, 300, 900]
        or plan["inference_estimate_j_per_slot"] != [0.01, 0.05, 0.2]
        or plan["whole_node_cost_factors"] != [1.0, 5.0]
        or plan["battery_capacities_wh"] != [1.0, 3.0]
        or plan["panel_powers_w"] != [0.25, 1.0]
    ):
        raise ValueError("energy matrix differs from the bounded sensitivity design")
    if alignment["plan"]["camera"] != "UFPR05" or len(alignment["pairs"]) != 15:
        raise ValueError("requires the existing 15-pair UFPR05 motion diagnostic")
    inputs = {
        "plan": plan_ref,
        "trained": trained_ref,
        "decision": reference(workspace, Path(plan["decision"]) / "decision.json"),
        "alignment_protocol": reference(
            workspace, Path(plan["alignment_protocol"]) / "protocol.json"
        ),
        "pv_protocol": reference(workspace, Path(plan["pv_protocol"]) / "protocol.json"),
        "budget_report": reference(workspace, Path(plan["budget_report"])),
        "onnx": {k: trained["onnx"][k] for k in ("path", "sha256")},
        "pv_source": pv["inputs"]["pv_source"],
        "pv_hourly": pv["inputs"]["pv_hourly"],
    }
    check_refs(workspace, [*inputs.values(), *pv["code"]], False)
    alignment_code, code_mismatches = [], []
    for previous in alignment["code"]:
        current = reference(workspace, Path(previous["path"]))
        if current != previous:
            if previous["path"] != "applications/camera_pv/pklot.py":
                raise ValueError("unexpected change to the original alignment implementation")
            code_mismatches.append(
                {
                    "previous": previous,
                    "current": current,
                    "scope": "Current shared XML parser also accepts uppercase Point tags. "
                    "Revalidate every pinned target label/contour; new-run preprocessing "
                    "is bound separately. No old-model performance comparison is claimed.",
                }
            )
        alignment_code.append(current)
    for pair in alignment["pairs"]:
        for key in ("anchor", "reference"):
            for value in ("image", "annotation"):
                FileIdentity(**pair[key][value]).verify(workspace, private=False)
    output = reserve(workspace, "camera_pv_deployment_checks_protocol", False)
    code = [
        *alignment_code,
        *pv["code"],
        *[
            reference(workspace, Path(p))
            for p in (
                "applications/camera_pv/deployment_checks.py",
                "applications/camera_pv/transfer_data.py",
            )
        ],
    ]
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "threshold": decision["threshold"],
            "alignment": alignment,
            "base_energy": pv["base_plan"],
            "declared_prior_code_mismatches": code_mismatches,
            "code": list({r["path"]: r for r in code}.values()),
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def load(workspace, path):
    protocol, private = read_document(workspace, path, "protocol.json")
    if private:
        raise ValueError("this public diagnostic does not accept private inputs")
    check_refs(workspace, [*protocol["inputs"].values(), *protocol["code"]], False)
    return protocol


def score(image, valid, targets, session, threshold):
    import numpy as np

    transform = ImageTransform(size=(96, 96), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    rows = []
    for target in targets:
        crop = slot_crop(image, valid, target["polygon"])
        logits, value, probability = None, None, None
        if crop is not None:
            raw = np.rint(transform.apply_image(crop)[0] * 255).astype(np.uint8)
            value = normalize(raw[None]).numpy()
            logits = session.run(None, {"images": value})[0][0].tolist()
            if len(logits) != 2 or not all(math.isfinite(x) for x in logits):
                raise ValueError("invalid motion-diagnostic logits")
            a, b = [math.exp(v - max(logits)) for v in logits]
            probability = a / (a + b)
        rows.append(
            {
                "slot_id": target["slot_id"],
                "label": target["occupied"],
                "prediction": None if logits is None else int(probability < threshold),
                "free_score": probability,
                "logits": logits,
                "input_sha256": None
                if value is None
                else hashlib.sha256(value.tobytes()).hexdigest(),
            }
        )
    return rows


def conditional(rows):
    labeled = [r for r in rows if r["label"] is not None]
    known = [r for r in labeled if r["prediction"] is not None]
    return {
        "targets": len(labeled),
        "classified": len(known),
        "coverage": len(known) / len(labeled) if labeled else 0.0,
        "metrics": occupancy_metrics([r["label"] for r in known], [r["prediction"] for r in known])
        if known
        else None,
    }


def paired(left, right):
    keys = ("slot_id", "label")
    if [tuple(r[k] for k in keys) for r in left] != [tuple(r[k] for k in keys) for r in right]:
        raise ValueError("paired motion metrics require identical ordered targets/labels")
    common = [
        (a, b)
        for a, b in zip(left, right)
        if a["prediction"] is not None and b["prediction"] is not None
    ]
    return {
        "common_uncorrected": conditional([a for a, _ in common]),
        "common_corrected": conditional([b for _, b in common]),
    }


def motion(workspace, protocol_path):
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    from PIL import Image

    protocol = load(workspace, protocol_path)
    old = protocol["alignment"]
    plan, threshold = old["plan"], protocol["threshold"]
    spec = from_dict(AlignmentSpec, old["config"])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(workspace / protocol["inputs"]["onnx"]["path"]),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    output = reserve(workspace, "camera_pv_mobilenet_motion", False)
    rows = []
    for index, pair in enumerate(old["pairs"]):
        images, annotations = {}, {}
        for name in ("reference", "anchor"):
            source = pair[name]
            with Image.open(
                FileIdentity(**source["image"]).verify(workspace, private=False)
            ) as raw:
                images[name] = np.asarray(raw.convert("RGB"))
            if tuple(images[name].shape[:2][::-1]) != tuple(plan["image_size"]):
                raise ValueError("motion source dimensions changed")
            annotations[name] = parse_annotation(
                FileIdentity(**source["annotation"]).verify(workspace, private=False),
                "UFPR05",
                None,
                allow_unlabeled=True,
            )
        for target in pair["targets"]:
            label, polygon, _ = annotations["anchor"][target["slot_id"]]
            if label != target["occupied"] or polygon != tuple(map(tuple, target["polygon"])):
                raise ValueError("motion target label/geometry changed")
        mask = static_mask(
            tuple(plan["image_size"]),
            plan["static_polygons"],
            [v[1] for v in annotations["reference"].values()],
            spec.descriptor_margin_pixels,
        )
        started = perf_counter()
        aligner = CameraAligner(images["reference"], mask, spec)
        setup_seconds = perf_counter() - started
        image = images["anchor"]
        height, width = image.shape[:2]
        targets = [
            {**t, "polygon": annotations["reference"][t["slot_id"]][1]} for t in pair["targets"]
        ]
        clean = score(image, np.ones((height, width), bool), pair["targets"], session, threshold)
        ref_points = np.concatenate(
            [
                np.asarray(annotations["reference"][i][1], float)
                for i in sorted(annotations["reference"])
            ]
        )
        for condition in plan["motions"]:
            truth = cv2.getRotationMatrix2D(
                ((width - 1) / 2, (height - 1) / 2), condition["degrees"], 1.0
            )
            truth[:, 2] += [condition["dx"], condition["dy"]]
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
            if condition["kind"] == "blank":
                current[:] = 127
            elif condition["kind"] == "static_occluded":
                current[aligner.search_mask > 0] = 127
            elif condition["kind"] != "motion":
                raise ValueError("unknown frozen image condition")
            aligner.estimate(current)  # Warm-up excluded from timing.
            durations = []
            for _ in range(plan["repetitions"]):
                started = perf_counter()
                result = aligner.estimate(current)
                durations.append(perf_counter() - started)
            corrected = [
                {**r, "prediction": None, "logits": None, "free_score": None, "input_sha256": None}
                for r in clean
            ]
            expected = np.concatenate(
                [
                    transform_points(annotations["anchor"][i][1], truth)
                    for i in sorted(annotations["reference"])
                ]
            )
            geometry, rectify_seconds = None, None
            if result.accepted:
                started = perf_counter()
                fixed, visible = aligner.rectify(current, result)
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
                corrected = score(fixed, visible, targets, session, threshold)
                geometry = float(
                    np.linalg.norm(
                        transform_points(ref_points, result.reference_to_current) - expected, axis=1
                    ).mean()
                )
            oracle = None
            if condition["expected"] == "accept":
                # Offline interpolation/geometry control; never supplied to estimate().
                fixed, visible = aligner.rectify(
                    current,
                    AlignmentResult(True, "offline_truth", tuple(map(tuple, truth.tolist()))),
                )
                visible &= (
                    cv2.warpAffine(
                        valid.astype(np.float32),
                        truth,
                        (width, height),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    )
                    >= 1.0
                )
                oracle = score(fixed, visible, pair["targets"], session, threshold)
            rows.append(
                {
                    "pair": index,
                    "timestamp": pair["anchor"]["timestamp"],
                    "reference_timestamp": pair["reference"]["timestamp"],
                    "same_frame_reference": pair["same_frame_reference"],
                    "motion": condition["name"],
                    "expected": condition["expected"],
                    "known_image_transform": truth.tolist(),
                    "alignment": to_dict(result),
                    "generated_rgb_sha256": hashlib.sha256(current.tobytes()).hexdigest(),
                    "setup_seconds": setup_seconds,
                    "alignment_seconds": durations,
                    "rectify_seconds": rectify_seconds,
                    "geometry_after_mean_pixels": geometry,
                    "clean": clean,
                    "uncorrected": score(current, valid, targets, session, threshold),
                    "corrected": corrected,
                    "offline_oracle": oracle,
                }
            )
        print("Motion pair", index + 1, "/", len(old["pairs"]), flush=True)
    summary = {}
    for condition in plan["motions"]:
        subset = [r for r in rows if r["motion"] == condition["name"]]
        value = {
            mode: conditional([v for r in subset for v in r[mode]])
            for mode in ("clean", "uncorrected", "corrected")
        }
        value.update(
            paired(
                [v for r in subset for v in r["uncorrected"]],
                [v for r in subset for v in r["corrected"]],
            )
        )
        accepted = [r for r in subset if r["alignment"]["accepted"]]
        value.update(
            accepted=len(accepted),
            frames=len(subset),
            geometry_mean_pixels=float(np.mean([r["geometry_after_mean_pixels"] for r in accepted]))
            if accepted
            else None,
            rejections=dict(
                Counter(r["alignment"]["reason"] for r in subset if not r["alignment"]["accepted"])
            ),
        )
        summary[condition["name"]] = value
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "model": protocol["inputs"]["onnx"],
            "threshold": threshold,
            "rows": rows,
            "summary": summary,
            "energy_j": None,
            "energy_estimate_j": None,
            "scope": protocol["plan"]["scope"],
            "device": capture_device_profile(),
            "provenance": capture_provenance(
                workspace,
                runtime_packages=(
                    "numpy",
                    "torch",
                    "Pillow",
                    "onnxruntime",
                    "opencv-python-headless",
                ),
            ),
        },
    )
    lines = [
        "# MobileNet camera-motion diagnostic",
        "",
        protocol["plan"]["scope"],
        "",
        "Coverage and accuracy are conditional on real visible pixels; rejected registration "
        "and missing ROI pixels yield unknown. Accuracy below uses the common classified "
        "targets for each condition; the JSON also reports all-available metrics. "
        "No oracle transformation enters the estimator.",
        "",
        "| Condition | Accepted | Paired raw accuracy | Paired corrected accuracy | "
        "Raw coverage | Corrected coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, value in summary.items():

        def percent(mode):
            m = value[mode]["metrics"]
            return "unknown" if m is None else f"{m['accuracy']:.2%}"

        lines.append(
            f"| {name} | {value['accepted']}/{value['frames']} | {percent('common_uncorrected')} | "
            f"{percent('common_corrected')} | {value['uncorrected']['coverage']:.2%} | "
            f"{value['corrected']['coverage']:.2%} |"
        )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


def simulate_week(battery, node, powers, panel_w, interval_s):
    if (
        interval_s not in (60, 300, 900)
        or len(powers) != 168
        or not math.isfinite(panel_w)
        or panel_w < 0
    ):
        raise ValueError("bounded one-week, positive-power, 1/5/15-minute scenario required")
    if any(not math.isfinite(p) or p < 0 for p in powers):
        raise ValueError("invalid modeled PV")
    state = BatteryState(battery, node)
    completed, trace = 0, []
    for at_s in range(0, 168 * 3600, 60):
        if at_s % interval_s == 0:
            completed += state.cycle(at_s)["completed"]
        state.advance(60, powers[at_s // 3600] * panel_w, at_s=at_s)
        if (at_s + 60) % 3600 == 0:
            trace.append(
                {
                    "at_s": at_s + 60,
                    "battery_estimate_wh": state.energy_j / 3600,
                    "online": state.online,
                }
            )
    error = state.balance_error()
    if abs(error) > 1e-6 * max(1.0, state.initial_j + state.ledger["pv_bus_estimate_j"]):
        raise ValueError("energy conservation violated")
    return {
        "trace": trace,
        "switches": state.switches,
        "summary": {
            **state.ledger,
            "components_estimate_j": state.components,
            "planned_cycles": 168 * 3600 // interval_s,
            "completed_cycles": completed,
            "initial_estimate_wh": state.initial_j / 3600,
            "final_estimate_wh": state.energy_j / 3600,
            "min_estimate_wh": state.minimum_j / 3600,
            "balance_error_estimate_j": error,
        },
        "energy_j": None,
        "energy_estimate_j": state.ledger["standby_estimate_j"] + state.ledger["cycle_estimate_j"],
        "estimate_method": "Hypothetical complete-node event costs and standby powers; "
        "cached modeled PVGIS hourly power, exact battery reserve/restart crossings. "
        "60-second accounting; no conversion from CPU timing or parameter count.",
    }


def energy(workspace, protocol_path):
    protocol = load(workspace, protocol_path)
    plan, base = protocol["plan"], protocol["base_energy"]
    with (workspace / protocol["inputs"]["pv_hourly"]["path"]).open(
        newline="", encoding="utf-8"
    ) as f:
        hourly = list(csv.DictReader(f))
    powers = [float(r["modeled_w_per_wp"]) for r in hourly]
    if len(powers) != 8760 or any(not math.isfinite(p) or p < 0 for p in powers):
        raise ValueError("requires the completed 2023 modeled-PV year")
    start = min(range(len(powers) - 168 + 1), key=lambda i: sum(powers[i : i + 168]))
    windows = {
        "darkest_modeled_week": powers[start : start + 168],
        "zero_pv_stress_week": [0.0] * 168,
    }
    output = reserve(workspace, "camera_pv_mobilenet_energy_estimates", False)
    cases = []
    for profile, values in windows.items():
        for inference in plan["inference_estimate_j_per_slot"]:
            node = from_dict(NodeBudget, {**base["node"], "inference_per_slot_j": inference})
            for factor in plan["whole_node_cost_factors"]:
                scaled = replace(
                    node,
                    **{
                        k: getattr(node, k) * factor
                        for k in (
                            "sleep_w",
                            "off_w",
                            "wake_j",
                            "capture_j",
                            "alignment_j",
                            "inference_per_slot_j",
                            "radio_j",
                        )
                    },
                    assumption_basis="Sensitivity only; hypothetical whole-node factor "
                    + str(factor),
                )
                for interval in plan["intervals_s"]:
                    for capacity in plan["battery_capacities_wh"]:
                        for panel in plan["panel_powers_w"]:
                            result = simulate_week(
                                BatterySpec(capacity, **base["battery"]),
                                scaled,
                                values,
                                panel,
                                interval,
                            )
                            index = len(cases)
                            name = f"case_{index:03d}.json"
                            write_json(output / name, result)
                            cases.append(
                                {
                                    "profile": profile,
                                    "inference_base_estimate_j": inference,
                                    "whole_node_cost_factor": factor,
                                    "interval_s": interval,
                                    "capacity_wh": capacity,
                                    "panel_w": panel,
                                    "node": to_dict(scaled),
                                    "summary": result["summary"],
                                    "continuous_demand_estimate_wh_per_day": scaled.sleep_w * 24
                                    + sum(scaled.cycle_components().values())
                                    * 86400
                                    / interval
                                    / 3600,
                                    "result": reference(workspace, output / name),
                                }
                            )
    write_json(
        output / "report.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "model_context": protocol["inputs"]["trained"],
            "cases": cases,
            "darkest_week_start_utc": hourly[start]["timestamp_utc"],
            "darkest_week_end_utc": hourly[start + 167]["timestamp_utc"],
            "darkest_week_modeled_wh_per_wp": sum(windows["darkest_modeled_week"]),
            "energy_j": None,
            "energy_estimate_j": None,
            "scope": plan["scope"] + " No coupling of Polish PV weather to Brazilian images, "
            "no fresh-status/quality claim from virtual 1-minute cycles. One week does not "
            "establish annual autonomy; cold/aging battery, shading and target power unknown.",
            "provenance": capture_provenance(workspace),
            "device": capture_device_profile(),
        },
    )
    lines = [
        "# MobileNet complete-node energy sensitivity",
        "",
        "All energy is ESTIMATED. "
        "The inference-cost grid is hypothetical; its values are not MobileNet/ESP32 measurements. "
        "Camera, registration, radio and sleep are included, with a whole-node x5 stress case.",
        "",
        f"Lowest modeled-PV week starts {hourly[start]['timestamp_utc']}; "
        f"yield {sum(windows['darkest_modeled_week']):.3f} Wh/Wp in this cached 2023 profile.",
        "",
        "| Profile | Base J/ROI | Node factor | Minutes | Battery Wh | PV Wp | "
        "Cycles | Off h | Final Wh |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cases:
        s = c["summary"]
        lines.append(
            f"| {c['profile']} | {c['inference_base_estimate_j']} | "
            f"{c['whole_node_cost_factor']} | "
            f"{c['interval_s'] / 60:g} | {c['capacity_wh']} | {c['panel_w']} | "
            f"{s['completed_cycles']}/{s['planned_cycles']} | {s['off_seconds'] / 3600:.2f} | "
            f"{s['final_estimate_wh']:.3f} |"
        )
    lines += [
        "",
        "One-week scenarios, not a hardware power measurement or annual-autonomy proof. "
        "Synthetic zero-PV stress is separate from PVGIS. Source weather is not attached "
        "to Brazilian parking labels. No inference energy is derived from CPU latency.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "motion", "energy"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/deployment_checks_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.plan)
        if args.command == "freeze"
        else motion(Path.cwd(), args.protocol)
        if args.command == "motion"
        else energy(Path.cwd(), args.protocol)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
