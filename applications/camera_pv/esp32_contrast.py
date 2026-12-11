"""One fixed contrast correction, paired against the unchanged INT16 input path."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.contrast_normalization import (
    ContrastSpec,
    normalize_contrast,
    parking_envelope,
)
from applications.camera_pv.esp32_bias_guard import parameters_digest
from applications.camera_pv.esp32_checkpoints import (
    Journal,
    pause_requested,
    process_case,
    request_pause,
    stamp,
    worker,
)
from applications.camera_pv.esp32_conditions import summary, transform
from applications.camera_pv.esp32_native_model import grid_digest
from applications.camera_pv.esp32_recovery import load_protocol as recovery_protocol
from applications.camera_pv.esp32_recovery import prediction
from applications.camera_pv.esp32_recovery_data import PACKAGES, RecoveryData
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.esp32_system import expand565, rgb565
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def freeze(w: Path) -> Path:
    plan_path = w / "applications/camera_pv/esp32_contrast_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    spec = ContrastSpec(**plan["contrast"])
    if asdict(spec) != asdict(ContrastSpec()) or plan["conditions"] != [
        "clean",
        "darker",
        "brighter",
        "low_contrast",
    ]:
        raise ValueError("outside the one bounded contrast recipe")
    parent = w / plan["source_recovery"]
    p = recovery_protocol(w, parent)
    selected, _ = read_document(w, parent, "selected.json")
    report, _ = read_document(w, parent, "report.json")
    if report["selected"] != reference(w, parent / "selected.json"):
        raise ValueError("selected model report binding mismatch")
    out = reserve(w, "camera_pv_esp32_contrast", False)
    (out / "sources").mkdir()
    paths = {Path(__file__).resolve(), plan_path.resolve()}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.suffix == ".py" and any(
                path.is_relative_to(w / root) for root in ("applications/camera_pv", "src/edge_ai")
            ):
                paths.add(path)
    code = []
    for path in sorted(paths):
        live = reference(w, path)
        dest = out / "sources" / (live["sha256"][:16] + "_" + path.name)
        if not dest.exists():
            shutil.copyfile(path, dest)
        code.append({"live": live, "snapshot": reference(w, dest)})
    write_json(
        out / "protocol.json",
        {
            "plan": plan,
            "parent": reference(w, parent / "protocol.json"),
            "parent_report": reference(w, parent / "report.json"),
            "selected": reference(w, parent / "selected.json"),
            "graph": selected["graph"],
            "binary": selected["binary"],
            "epoch": selected["epoch"],
            "parameter_sha256": report["parameter_sha256"],
            "grid_sha256": report["grid_sha256"],
            "threshold": p["threshold"],
            "rule": p["rule"],
            "code": code,
            "packages": package_versions(PACKAGES),
            "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
        },
    )
    write_json(out / "protocol.complete.json", {"sha256": sha256_file(out / "protocol.json")})
    print("PREPARED", out.relative_to(w), flush=True)
    return out


def load(w: Path, out: Path) -> dict:
    if out.resolve().parent != w.resolve() / "artifacts/camera_pv_esp32_contrast":
        raise ValueError("outside contrast study workspace")
    marker = json.loads((out / "protocol.complete.json").read_text())
    if sha256_file(out / "protocol.json") != marker["sha256"]:
        raise ValueError("contrast protocol changed")
    return json.loads((out / "protocol.json").read_text())


def identity(row):
    return tuple(row[k] for k in ("camera", "timestamp", "slot_id", "label"))


def baseline(w, p, role, condition, targets):
    parent = (w / p["parent"]["path"]).parent
    key = f"{role}_{p['epoch']}_{condition['name']}"
    binding = hashlib.sha256((p["parent"]["sha256"] + p["parameter_sha256"]).encode()).hexdigest()
    rows = Journal(w, parent / "cases" / key, binding, key).read()
    if len(rows) != len(targets) or [identity(r) for r in rows] != [identity(r) for r in targets]:
        raise ValueError("contrast baseline target identities differ")
    return rows


class FrameInputs:
    def __init__(self, data, spec):
        self.data, self.spec = data, spec
        self.envelope = parking_envelope(data.gs)
        self.last = {}

    def frame(self, row, role, condition):
        key = (role, row["camera"], row["timestamp"], condition["name"])
        if self.last.get("key") != key:
            pixels, valid = transform(self.data.pixels(row, role), condition)
            acquired = expand565(rgb565(pixels))
            started = time.perf_counter()
            corrected, info = normalize_contrast(acquired, valid, self.envelope, self.spec)
            info.update(
                host_filter_seconds=time.perf_counter() - started,
                acquired_sha256=hashlib.sha256(acquired.tobytes()).hexdigest(),
                corrected_sha256=hashlib.sha256(corrected.tobytes()).hexdigest(),
            )
            self.last = {
                "key": key,
                "pixels": pixels,
                "corrected": corrected,
                "valid": valid,
                "info": info,
            }
        return self.last

    def sample(self, row, role, condition, corrected):
        f = self.frame(row, role, condition)
        return self.data.encode(f["corrected"] if corrected else f["pixels"], f["valid"], row)


def quality(rows, cut, rule):
    s = summary(rows, cut, rule)
    occupied = sum(r["label"] == 1 for r in rows)
    correct = sum(
        r["label"] == 1 and r["free_score"] is not None and r["free_score"] < cut for r in rows
    )
    ba = (
        ((s["pooled"]["recall_free_all_targets"] or 0) + correct / occupied) / 2
        if occupied
        else None
    )
    return {"summary": s, "balanced_accuracy": ba}


def nomination(metrics):
    old, new = metrics["clean"]["baseline"], metrics["clean"]["corrected"]

    def recall(q):
        return q["summary"]["pooled"]["recall_free_all_targets"] or 0

    def risk(q):
        s = q["summary"]["pooled"]["conditional"]
        return None if s is None else s["threshold"]["error_fraction_among_predicted_free"]

    a, b = risk(new), risk(old)
    lo, ln = metrics["low_contrast"]["baseline"], metrics["low_contrast"]["corrected"]
    lnr, lor = risk(ln), risk(lo)
    checks = {
        "clean_balanced_accuracy_floor": new["balanced_accuracy"]
        >= old["balanced_accuracy"] - 0.005,
        "clean_free_recall_floor": recall(new) >= recall(old) - 0.01,
        "clean_risk_ceiling": a is not None and a <= max(b or 0, 0.01),
        "low_contrast_risk_improves": lnr is not None and lor is not None and lnr < lor,
        "low_contrast_free_recall_floor": recall(ln) >= recall(lo) - 0.02,
    }
    for name in ("darker", "brighter"):
        v = metrics[name]
        checks[name + "_balanced_accuracy_floor"] = (
            v["corrected"]["balanced_accuracy"] >= v["baseline"]["balanced_accuracy"] - 0.01
        )
    return {
        "nominated_on_val": all(checks.values()),
        "checks": checks,
        "test_pixels_decoded": False,
        "parameters_changed": False,
        "note": "One fixed candidate. TEST remains diagnostic even when nomination fails.",
    }


def cases(w, out, p, parent, frames, executor, role, targets, paused, guard):
    metrics = {}
    conditions = [c for c in parent["conditions"] if c["name"] in p["plan"]["conditions"]]
    for c in conditions:
        source = baseline(w, p, role, c, targets)
        cache = {}
        for r in source:
            if r["input_sha256"] is not None:
                previous = cache.setdefault(r["input_sha256"], r)
                if previous["logits"] != r["logits"]:
                    raise ValueError("one baseline input has conflicting logits")
        unique_frames = list(dict.fromkeys((r["camera"], r["timestamp"]) for r in targets))
        first = {(r["camera"], r["timestamp"]): r for r in reversed(targets)}
        frame_key = f"frames_{role}_{c['name']}"
        frame_journal = Journal(
            w, out / "cases" / frame_key, sha256_file(out / "protocol.json"), frame_key
        )

        def telemetry(i):
            row = first[unique_frames[i]]
            info = frames.frame(row, role, c)["info"]
            return {
                "index": i,
                "camera": row["camera"],
                "timestamp": row["timestamp"],
                "condition": c["name"],
                **info,
            }

        if not process_case(frame_journal, len(unique_frames), telemetry, paused, guard):
            return None
        frame_rows = frame_journal.read()
        frozen_frames = {(r["camera"], r["timestamp"]): r for r in frame_rows}
        # Numerical probes precede any baseline cache reuse for each role/condition.
        probes_key = f"probes_{role}_{c['name']}"
        probe_indices = uniform(list(range(len(targets))), 3)
        probes = Journal(
            w, out / "cases" / probes_key, sha256_file(out / "protocol.json"), probes_key
        )

        def probe(i):
            index = probe_indices[i]
            tensor, digest = frames.sample(targets[index], role, c, False)
            actual = prediction(executor, tensor, targets[index], index, digest)
            if (
                digest != source[index]["input_sha256"]
                or actual["logits"] != source[index]["logits"]
            ):
                raise ValueError("baseline preparation/numerical parity probe failed")
            return {
                "index": i,
                "target_index": index,
                "input_sha256": digest,
                "logits": actual["logits"],
                "passed": True,
            }

        if not process_case(probes, len(probe_indices), probe, paused, guard):
            return None
        key = f"{role}_{c['name']}"
        journal = Journal(w, out / "cases" / key, sha256_file(out / "protocol.json"), key)

        def compute(i):
            row = targets[i]
            _, baseline_hash = frames.sample(row, role, c, False)
            if baseline_hash != source[i]["input_sha256"]:
                raise ValueError("paired baseline input changed")
            value, digest = frames.sample(row, role, c, True)
            info = frames.frame(row, role, c)["info"]
            expected = frozen_frames[(row["camera"], row["timestamp"])]
            for name in ("acquired_sha256", "corrected_sha256", "histogram_sha256", "lut_sha256"):
                if info[name] != expected[name]:
                    raise ValueError("frozen frame correction changed")
            result = prediction(executor, None, row, i, digest)
            if value is not None:
                if digest in cache:
                    hit = cache[digest]
                    result.update({k: hit[k] for k in ("logits", "argmax", "free_score", "loss")})
                    m = max(result["logits"])
                    result["loss"] = (
                        m
                        + math.log(sum(math.exp(x - m) for x in result["logits"]))
                        - result["logits"][row["label"]]
                    )
                    result["prediction_source"] = "verified_baseline_input_cache"
                else:
                    result = prediction(executor, value, row, i, digest)
                    result["prediction_source"] = "inferred"
            else:
                result["prediction_source"] = "unknown_source_support"
            result.update(
                weather=frames.data.frames[(row["camera"], row["timestamp"])]["weather"],
                condition=c["name"],
                baseline_input_sha256=baseline_hash,
                contrast_gain=info["gain"],
            )
            return result

        if not process_case(
            journal,
            len(targets),
            compute,
            paused,
            guard,
            50,
            lambda n: print("CONTRAST", key, n, "/", len(targets), flush=True),
        ):
            return None
        corrected = journal.read()
        for i, row in enumerate(corrected):
            if (
                identity(row) != identity(targets[i])
                or row["baseline_input_sha256"] != source[i]["input_sha256"]
            ):
                raise ValueError("resumed paired identity changed")
        known = [
            (a, b)
            for a, b in zip(source, corrected)
            if a["free_score"] is not None and b["free_score"] is not None
        ]
        cut = p["threshold"]

        def fixed(r):
            return int(r["free_score"] < cut)

        metrics[c["name"]] = {
            "baseline": quality(source, cut, p["rule"]),
            "corrected": quality(corrected, cut, p["rule"]),
            "paired_decisions": {
                "common": len(known),
                "changed": sum(fixed(a) != fixed(b) for a, b in known),
                "fixed_errors": sum(
                    fixed(a) != a["label"] and fixed(b) == b["label"] for a, b in known
                ),
                "introduced_errors": sum(
                    fixed(a) == a["label"] and fixed(b) != b["label"] for a, b in known
                ),
            },
            "prediction_sources": dict(Counter(r["prediction_source"] for r in corrected)),
            "frame_count": len(frame_rows),
            "active_correction_frames": sum(r["gain"] > 1 for r in frame_rows),
            "gain_min": min(r["gain"] for r in frame_rows),
            "gain_max": max(r["gain"] for r in frame_rows),
        }
    return metrics


def run(w: Path, study: Path):
    import cv2

    out = (w / study).resolve(strict=True)
    p = load(w, out)
    if (out / "complete.json").exists():
        raise FileExistsError("completed contrast comparison cannot resume")
    parent_dir = (w / p["parent"]["path"]).parent
    parent = recovery_protocol(w, parent_dir)
    with worker(out) as (session, control):
        logdir = out / "sessions" / session
        logdir.mkdir(parents=True)
        write_json(
            logdir / "start.json",
            {
                "at_utc": stamp(),
                "provenance": to_dict(capture_provenance(w, runtime_packages=PACKAGES)),
            },
        )

        def paused():
            return pause_requested(control, session)

        def end_paused(stage):
            write_json(logdir / "end.json", {"status": "paused", "stage": stage, "at_utc": stamp()})
            return False

        try:
            refs = [
                p["parent"],
                p["parent_report"],
                p["selected"],
                p["graph"],
                p["binary"],
                *(r[k] for r in p["code"] for k in ("live", "snapshot")),
                *(r[k] for r in parent["code"] for k in ("live", "snapshot")),
            ]
            for ref in refs:
                if reference(w, Path(ref["path"])) != ref:
                    raise ValueError("frozen contrast source changed")
            read_document(w, parent_dir, "report.json")
            if package_versions(PACKAGES) != p["packages"]:
                raise ValueError("contrast runtime versions changed")
            resources = configure_cpu(p["plan"])
            cv2.setNumThreads(1)
            write_json(
                logdir / "resources.json",
                {
                    "resources": resources,
                    "device": to_dict(capture_device_profile()),
                    "opencv_threads": cv2.getNumThreads(),
                },
            )
            sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
            with contextlib.redirect_stdout(io.StringIO()):
                from esp_ppq.api import load_native_graph
            graph = load_native_graph(str(w / p["graph"]["path"]))

            def guard():
                if (
                    parameters_digest(graph) != p["parameter_sha256"]
                    or grid_digest(graph) != p["grid_sha256"]
                ):
                    raise ValueError("contrast inference changed model/grids")

            guard()
            data = RecoveryData(w, parent, parent_dir)
            frames = FrameInputs(data, ContrastSpec(**p["plan"]["contrast"]))
            executor = native_executor(graph)
            val_dir = out / "validation"
            if not (val_dir / "complete.json").exists():
                val = cases(
                    w,
                    out,
                    p,
                    parent,
                    frames,
                    executor,
                    "validation",
                    data.validation.rows,
                    paused,
                    guard,
                )
                if val is None:
                    return end_paused("validation")
                verdict = nomination(val)
                val_dir.mkdir(exist_ok=True)
                write_json(
                    val_dir / "report.json",
                    {
                        "metrics": val,
                        "verdict": verdict,
                        "threshold": p["threshold"],
                        "contrast": p["plan"]["contrast"],
                    },
                )
                close(val_dir)
                print("VAL_COMPLETE", verdict, flush=True)
            validation, _ = read_document(w, val_dir, "report.json")
            if not (out / "decision.json").exists():
                write_json(
                    out / "decision.json",
                    {
                        **validation["verdict"],
                        "validation": reference(w, val_dir / "report.json"),
                        "graph": p["graph"],
                        "threshold": p["threshold"],
                        "contrast": p["plan"]["contrast"],
                    },
                )
            if paused():
                return end_paused("before_test")
            decision = json.loads((out / "decision.json").read_text())
            if (
                decision["validation"] != reference(w, val_dir / "report.json")
                or decision["contrast"] != p["plan"]["contrast"]
                or decision["test_pixels_decoded"]
            ):
                raise ValueError("contrast TEST gate changed")
            data.enable_test()
            tested = cases(
                w, out, p, parent, frames, executor, "test", parent["targets"], paused, guard
            )
            if tested is None:
                return end_paused("test")
            guard()
            report = {
                "metrics": tested,
                "validation": reference(w, val_dir / "report.json"),
                "decision": reference(w, out / "decision.json"),
                "nominated_on_val": decision["nominated_on_val"],
                "graph": p["graph"],
                "binary": p["binary"],
                "threshold": p["threshold"],
                "parameter_sha256": parameters_digest(graph),
                "grid_sha256": grid_digest(graph),
                "frame_statistics_envelope": frames.envelope,
                "test_targets_per_condition": len(parent["targets"]),
                "new_training": False,
                "retrospective_test_reuse": True,
                "hardware_fit_verified": False,
                "energy_j": None,
                "energy_estimate_j": None,
                "limits": "One synthetic same-site diagnostic; reused TEST, "
                "no new independent evidence. "
                "No new model weights or threshold. Host filter timings include NumPy allocations, "
                "not MCU execution/energy. No automatic promotion or retraining authorized.",
            }
            write_json(out / "report.json", report)
            lines = [
                "# Bounded contrast correction",
                "",
                "Current INT16 model/cut unchanged; reused TEST.",
                "",
                "| Condition | False-free risk before / after | Free recall before / after |",
                "| --- | --- | --- |",
            ]
            for name, result in tested.items():
                sides = [result[k]["summary"]["pooled"] for k in ("baseline", "corrected")]
                risks = [
                    s["conditional"]["threshold"]["error_fraction_among_predicted_free"]
                    for s in sides
                ]
                recalls = [s["recall_free_all_targets"] for s in sides]

                def fmt(x):
                    return "NA" if x is None else f"{100 * x:.3f}%"

                lines.append(
                    f"| {name} | {' / '.join(map(fmt, risks))} | {' / '.join(map(fmt, recalls))} |"
                )
            lines += [
                "",
                f"Nominated on VAL: {decision['nominated_on_val']}.",
                "",
                report["limits"],
            ]
            with (out / "report.md").open("x", encoding="utf-8") as stream:
                stream.write("\n".join(lines) + "\n")
            write_json(logdir / "end.json", {"status": "complete", "at_utc": stamp()})
            close(out)
            print("CONTRAST_COMPLETE", out.relative_to(w), flush=True)
            return True
        except Exception as exc:
            write_json(
                logdir / ("failure_" + uuid4().hex + ".json"),
                {"error": repr(exc), "at_utc": stamp()},
            )
            raise


def status(w: Path, study: Path):
    out = (w / study).resolve(strict=True)
    load(w, out)
    counts = {}
    for path in (out / "cases").glob("*"):
        journal = Journal(w, path, sha256_file(out / "protocol.json"), path.name)
        counts[path.name] = len(journal.read())
    return {
        "complete": (out / "complete.json").exists(),
        "cases": counts,
        "validation_verdict": json.loads((out / "decision.json").read_text())
        if (out / "decision.json").exists()
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "resume", "pause", "status"))
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    w = Path.cwd()
    if args.command == "prepare":
        freeze(w)
    elif args.command == "pause":
        load(w, (w / args.study).resolve())
        print(request_pause((w / args.study).resolve()))
    elif args.command == "status":
        print(json.dumps(status(w, args.study)))
    else:
        run(w, args.study)
