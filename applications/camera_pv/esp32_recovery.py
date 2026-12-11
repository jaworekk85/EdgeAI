"""One resumable fixed-grid QAT continuation and sealed before/after comparison."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path
from uuid import uuid4

from applications.camera_pv.esp32_bias_guard import parameters_digest
from applications.camera_pv.esp32_bias_repair import check_bias_fit
from applications.camera_pv.esp32_checkpoints import (
    Journal,
    pause_requested,
    process_case,
    stamp,
    worker,
)
from applications.camera_pv.esp32_conditions import summary
from applications.camera_pv.esp32_int16 import binary_inventory, require_int16
from applications.camera_pv.esp32_int16_qat import enforce_ranges, parameter_limits
from applications.camera_pv.esp32_native_model import grid_digest, precision_inventory
from applications.camera_pv.esp32_recovery_data import PACKAGES, RecoveryData, prepare
from applications.camera_pv.esp32_reference import native_executor
from applications.camera_pv.improvement import read_document, reference
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from edge_ai.devices.profile import capture_device_profile, package_versions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance
from edge_ai.utils.serialization import to_dict


def load_protocol(w: Path, out: Path) -> dict:
    out = out.resolve(strict=True)
    if out.parent != w.resolve() / "artifacts/camera_pv_esp32_recovery":
        raise ValueError("outside recovery workspace")
    if (
        sha256_file(out / "protocol.json")
        != json.loads((out / "protocol.complete.json").read_text())["sha256"]
    ):
        raise ValueError("recovery protocol changed")
    return json.loads((out / "protocol.json").read_text())


def latest(w: Path, out: Path):
    found = []
    for path in (out / "checkpoints").glob("*") if (out / "checkpoints").exists() else []:
        if (path / "complete.json").exists():
            state, _ = read_document(w, path, "state.json")
            found.append((state["sequence"], path, state))
    return max(found, key=lambda r: r[0]) if found else None


def snapshot(w, out, graph, optimizer, limits, state):
    import torch
    from esp_ppq.parser import NativeExporter

    enforce_ranges(limits, project=False)
    check_bias_fit(graph)
    for _, value, _, _ in limits:
        if value.grad is not None and not torch.isfinite(value.grad).all():
            raise ValueError("nonfinite checkpoint gradient")
    prior = latest(w, out)
    seq = prior[0] + 1 if prior else 0
    path = out / "checkpoints" / f"{seq:05d}_{uuid4().hex}"
    path.mkdir(parents=True)
    NativeExporter().export(str(path / "graph.native"), graph)
    with (path / "optimizer.pt").open("xb") as stream:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "names": [r[0] for r in limits],
                "gradients": [
                    None if r[1].grad is None else r[1].grad.detach().clone() for r in limits
                ],
                "torch_rng": torch.get_rng_state(),
            },
            stream,
        )
        stream.flush()
        os.fsync(stream.fileno())
    write_json(
        path / "state.json",
        {
            **state,
            "sequence": seq,
            "parameter_sha256": parameters_digest(graph),
            "grid_sha256": grid_digest(graph),
            "graph": reference(w, path / "graph.native"),
            "at_utc": stamp(),
        },
    )
    close(path)
    return path


def make_optimizer(graph, plan):
    import torch

    limits = parameter_limits(graph)
    for _, value, _, _ in limits:
        value.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [r[1] for r in limits if r[1].ndim > 1],
                "weight_decay": plan["weight_decay"],
            },
            {"params": [r[1] for r in limits if r[1].ndim == 1], "weight_decay": 0.0},
        ],
        lr=plan["learning_rate"],
    )
    return limits, optimizer


def restore(w, out, load_graph, plan):
    import torch

    item = latest(w, out)
    if item is None:
        return None
    _, path, state = item
    graph = load_graph(str(w / state["graph"]["path"]))
    limits, optimizer = make_optimizer(graph, plan)
    saved = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
    if saved["names"] != [r[0] for r in limits]:
        raise ValueError("checkpoint parameter order changed")
    optimizer.load_state_dict(saved["optimizer"])
    for (_, value, _, _), gradient in zip(limits, saved["gradients"]):
        value.grad = None if gradient is None else gradient.clone()
    torch.set_rng_state(saved["torch_rng"])
    if (
        parameters_digest(graph) != state["parameter_sha256"]
        or grid_digest(graph) != state["grid_sha256"]
    ):
        raise ValueError("checkpoint model/grids changed")
    return graph, limits, optimizer, state


def prediction(executor, value, row, index, digest):
    import torch

    result = {
        **row,
        "index": index,
        "input_sha256": digest,
        "logits": None,
        "argmax": None,
        "free_score": None,
        "loss": None,
    }
    if value is None:
        return result
    with torch.inference_mode():
        logits = executor.forward(value)[0].numpy().ravel().tolist()
    if not all(math.isfinite(x) for x in logits):
        raise ValueError("nonfinite recovery output")
    m = max(logits)
    result.update(
        logits=logits,
        argmax=int(logits[1] > logits[0]),
        free_score=1 / (1 + math.exp(logits[1] - logits[0])),
        loss=m + math.log(sum(math.exp(x - m) for x in logits)) - logits[row["label"]],
    )
    return result


def evaluated(w, out, p, graph, data, rows, role, epoch, paused):
    executor = native_executor(graph)
    digest = parameters_digest(graph)
    grid = grid_digest(graph)

    def guard():
        if parameters_digest(graph) != digest or grid_digest(graph) != grid:
            raise ValueError("evaluation changed model")

    metrics = {}
    for condition in p["conditions"]:
        key = f"{role}_{epoch}_{condition['name']}"
        binding = hashlib.sha256((sha256_file(out / "protocol.json") + digest).encode()).hexdigest()
        journal = Journal(w, out / "cases" / key, binding, key)

        def compute(index):
            tensor, identity = data.evaluated(rows[index], condition, role)
            result = prediction(executor, tensor, rows[index], index, identity)
            result.update(
                condition=condition["name"],
                epoch=epoch,
                weather=data.frames[(rows[index]["camera"], rows[index]["timestamp"])]["weather"],
                deployed_box=data.gs[str(rows[index]["slot_id"])]["box"],
            )
            return result

        if not process_case(
            journal,
            len(rows),
            compute,
            paused,
            guard,
            50,
            lambda n: print("EVAL", key, n, "/", len(rows), flush=True),
        ):
            return None
        values = journal.read()
        s = summary(values, p["threshold"], p["rule"])
        total_occ = sum(r["label"] == 1 for r in values)
        correct_occ = sum(
            r["label"] == 1 and r["free_score"] is not None and r["free_score"] < p["threshold"]
            for r in values
        )
        ba = ((s["pooled"]["recall_free_all_targets"] or 0) + correct_occ / total_occ) / 2
        metrics[condition["name"]] = {
            "summary": s,
            "balanced_accuracy": ba,
            "loss": sum(r["loss"] if r["loss"] is not None else 1e6 for r in values) / len(values),
        }
    return metrics


def selection_key(result):
    return (
        min(r["balanced_accuracy"] for r in result.values()),
        sum(r["balanced_accuracy"] for r in result.values()) / len(result),
        -sum(r["loss"] for r in result.values()) / len(result),
    )


def eligible(result, source, ceiling):
    a, b = result["clean"], source["clean"]
    am = a["summary"]["pooled"]
    bm = b["summary"]["pooled"]
    risk = (
        am["conditional"]["threshold"]["error_fraction_among_predicted_free"]
        if am["conditional"]
        else None
    )
    old = bm["conditional"]["threshold"]["error_fraction_among_predicted_free"]
    return (
        risk is not None
        and risk <= max(old or 0, ceiling)
        and a["balanced_accuracy"] >= b["balanced_accuracy"] - 0.01
        and (am["recall_free_all_targets"] or 0) >= (bm["recall_free_all_targets"] or 0) - 0.02
    )


def export_selected(w, out, p, entry, data, load_graph):
    import torch
    from esp_ppq.api import export_ppq_graph, get_target_platform

    if entry["epoch"] == 0:
        return p["graph"], p["source_binary"]
    directory = out / "export"
    directory.mkdir()
    graph = load_graph(str(w / entry["graph"]["path"]))
    require_int16(precision_inventory(graph, p["weighted_names"]))
    check_bias_fit(graph)
    sample, _ = data.evaluated(data.validation.rows[0], p["conditions"][0], "validation")
    with torch.inference_mode():
        expected = native_executor(graph).forward(sample)[0]
    with (directory / "export.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            export_ppq_graph(
                graph,
                get_target_platform("esp32s3", quant_type="w16a16", debug=True),
                str(directory / "model.espdl"),
                str(directory / "quantization.json"),
                values_for_test={
                    "inputs": {next(iter(graph.inputs)): sample},
                    "outputs": {next(iter(graph.outputs)): expected},
                },
            )
    inventory = binary_inventory(directory / "model.espdl")
    if set(inventory["matrix_data_types"]) != set(p["weighted_names"]) or set(
        inventory["matrix_data_types"].values()
    ) != {5}:
        raise ValueError("export weighted matrix IDs changed")
    write_json(directory / "binary.json", inventory)
    close(directory)
    return entry["graph"], reference(w, directory / "model.espdl")


def run(w: Path, study: Path):
    import psutil
    import torch

    out = (w / study).resolve()
    p = load_protocol(w, out)
    if (out / "complete.json").exists():
        raise FileExistsError("completed recovery cannot resume")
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

        try:
            for entry in p["code"]:
                for ref in (entry["live"], entry["snapshot"]):
                    if reference(w, Path(ref["path"])) != ref:
                        raise ValueError("frozen recovery code changed")
            if package_versions(PACKAGES) != p["packages"]:
                raise ValueError("runtime versions changed")
            for ref in (p["graph"], p["train"], p["validation"], p["source_binary"]):
                if reference(w, Path(ref["path"])) != ref:
                    raise ValueError("source identity changed")
            resources = configure_cpu(p["plan"])
            if hasattr(psutil, "NORMAL_PRIORITY_CLASS"):
                psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
            resources["priority"] = int(psutil.Process().nice())
            write_json(
                logdir / "resources.json",
                {"resources": resources, "device": to_dict(capture_device_profile())},
            )
            sys.path.insert(0, str(w / "artifacts/esp32_tool_downloads/env"))
            with contextlib.redirect_stdout(io.StringIO()):
                from esp_ppq.api import load_native_graph
            source = load_native_graph(str(w / p["graph"]["path"]))
            source_grid = grid_digest(source)
            data = RecoveryData(w, p, out)
            train_plan = p["plan"]["training"]
            if not (out / "selected.json").exists():
                restored = restore(w, out, load_native_graph, train_plan)
                if restored is None:
                    graph = source
                    original_parameters = parameters_digest(graph)
                    limits, optimizer = make_optimizer(graph, train_plan)
                    probe = native_executor(graph).forward_with_gradient(data.train(0, 0))[0]
                    loss = torch.nn.functional.cross_entropy(
                        probe, torch.tensor([data.training.rows[0]["label"]])
                    )
                    loss.backward()
                    if not torch.isfinite(loss) or any(
                        r[1].grad is None or not torch.isfinite(r[1].grad).all() for r in limits
                    ):
                        raise ValueError("corrected native TRAIN-only gradient probe failed")
                    if (
                        parameters_digest(graph) != original_parameters
                        or grid_digest(graph) != source_grid
                    ):
                        raise ValueError("gradient probe changed source parameters/grids")
                    write_json(
                        out / "gradient_probe.json",
                        {
                            "role": "train",
                            "index": 0,
                            "loss": float(loss.detach()),
                            "nonzero_gradients": sum(
                                int(torch.count_nonzero(r[1].grad)) for r in limits
                            ),
                        },
                    )
                    optimizer.zero_grad(set_to_none=True)
                    state = {
                        "phase": "validation",
                        "epoch": 0,
                        "position": 0,
                        "loss_sum": 0.0,
                        "skipped": 0,
                        "projected": 0,
                    }
                    snapshot(w, out, graph, optimizer, limits, state)
                while True:
                    graph, limits, optimizer, state = restore(w, out, load_native_graph, train_plan)
                    if grid_digest(graph) != source_grid:
                        raise ValueError("fixed grids changed")
                    if paused():
                        write_json(
                            logdir / "end.json",
                            {"status": "paused", "state": state, "at_utc": stamp()},
                        )
                        return False
                    if state["phase"] == "finished":
                        break
                    if state["phase"] == "validation":
                        results = evaluated(
                            w,
                            out,
                            p,
                            graph,
                            data,
                            data.validation.rows,
                            "validation",
                            state["epoch"],
                            paused,
                        )
                        if results is None:
                            write_json(
                                logdir / "end.json",
                                {"status": "paused", "state": state, "at_utc": stamp()},
                            )
                            return False
                        score_dir = out / "scores" / f"epoch_{state['epoch']}"
                        if not (score_dir / "complete.json").exists():
                            score_dir.mkdir(parents=True)
                            current = latest(w, out)[2]
                            write_json(
                                score_dir / "score.json",
                                {
                                    "epoch": state["epoch"],
                                    "graph": current["graph"],
                                    "results": results,
                                    "train_loss": state["loss_sum"]
                                    / max(1, 2398 - state["skipped"]),
                                },
                            )
                            close(score_dir)
                        print("VAL_EPOCH", state["epoch"], selection_key(results), flush=True)
                        if state["epoch"] == train_plan["epochs"]:
                            state["phase"] = "finished"
                        else:
                            state.update(
                                phase="train",
                                epoch=state["epoch"] + 1,
                                position=0,
                                loss_sum=0.0,
                                skipped=0,
                                projected=0,
                            )
                        snapshot(w, out, graph, optimizer, limits, state)
                        continue
                    order = torch.randperm(
                        len(data.training.rows),
                        generator=torch.Generator().manual_seed(p["plan"]["seed"] + state["epoch"]),
                    ).tolist()
                    executor = native_executor(graph)
                    for position in range(state["position"], len(order)):
                        if paused():
                            snapshot(w, out, graph, optimizer, limits, state)
                            write_json(
                                logdir / "end.json",
                                {"status": "paused", "state": state, "at_utc": stamp()},
                            )
                            return False
                        if position % train_plan["gradient_accumulation"] == 0:
                            optimizer.zero_grad(set_to_none=True)
                        i = order[position]
                        tensor = data.train(i, state["epoch"])
                        if tensor is None:
                            state["skipped"] += 1
                        else:
                            logits = executor.forward_with_gradient(tensor)[0]
                            loss = torch.nn.functional.cross_entropy(
                                logits, torch.tensor([data.training.rows[i]["label"]])
                            )
                            if not torch.isfinite(loss):
                                raise ValueError("nonfinite training loss")
                            count = min(
                                train_plan["gradient_accumulation"],
                                len(order)
                                - (position // train_plan["gradient_accumulation"])
                                * train_plan["gradient_accumulation"],
                            )
                            (loss / count).backward()
                            state["loss_sum"] += float(loss.detach())
                        state["position"] = position + 1
                        if state["position"] % train_plan["gradient_accumulation"] == 0 or state[
                            "position"
                        ] == len(order):
                            if any(
                                r[1].grad is None or not torch.isfinite(r[1].grad).all()
                                for r in limits
                            ):
                                raise ValueError("invalid accumulated gradient")
                            optimizer.step()
                            state["projected"] += enforce_ranges(limits, project=True)
                            optimizer.zero_grad(set_to_none=True)
                            if grid_digest(graph) != source_grid:
                                raise ValueError("optimizer changed grids")
                        if state["position"] % train_plan["snapshot_examples"] == 0:
                            snapshot(w, out, graph, optimizer, limits, state)
                            print(
                                "TRAIN",
                                state["epoch"],
                                state["position"],
                                "/",
                                len(order),
                                flush=True,
                            )
                    state["phase"] = "validation"
                    snapshot(w, out, graph, optimizer, limits, state)
                entries = []
                for epoch in range(train_plan["epochs"] + 1):
                    entry, _ = read_document(w, out / "scores" / f"epoch_{epoch}", "score.json")
                    entries.append(entry)
                allowed = [
                    e
                    for e in entries
                    if eligible(
                        e["results"],
                        entries[0]["results"],
                        p["rule"]["max_error_among_predicted_free"],
                    )
                ]
                best = max(allowed, key=lambda e: selection_key(e["results"]))
                graph_ref, binary = export_selected(w, out, p, best, data, load_native_graph)
                write_json(
                    out / "selected.json",
                    {
                        "epoch": best["epoch"],
                        "graph": graph_ref,
                        "binary": binary,
                        "history": entries,
                        "eligible_epochs": [e["epoch"] for e in allowed],
                        "test_pixels_decoded": False,
                        "threshold": p["threshold"],
                        "selection_rule": train_plan["selection"],
                    },
                )
            selected = json.loads((out / "selected.json").read_text())
            graph = load_native_graph(str(w / selected["graph"]["path"]))
            require_int16(precision_inventory(graph, p["weighted_names"]))
            check_bias_fit(graph)
            data.enable_test()
            results = evaluated(
                w, out, p, graph, data, p["targets"], "test", selected["epoch"], paused
            )
            if results is None:
                write_json(logdir / "end.json", {"status": "paused", "at_utc": stamp()})
                return False
            write_json(
                out / "report.json",
                {
                    "selected": reference(w, out / "selected.json"),
                    "metrics": results,
                    "threshold": p["threshold"],
                    "no_threshold_fitting": True,
                    "retrospective_test_reuse": True,
                    "parameter_sha256": parameters_digest(graph),
                    "grid_sha256": grid_digest(graph),
                    "hardware_fit_verified": False,
                    "native_binary": selected["binary"],
                    "optional_holdout_pending": bool(p["holdout_frames"]),
                    "energy_j": None,
                    "energy_estimate_j": None,
                },
            )
            write_json(logdir / "end.json", {"status": "complete", "at_utc": stamp()})
            close(out)
            print("COMPLETE", out.relative_to(w), flush=True)
            return True
        except Exception as exc:
            write_json(
                logdir / ("failure_" + uuid4().hex + ".json"),
                {"error": repr(exc), "at_utc": stamp()},
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "resume", "pause"))
    parser.add_argument("--study", type=Path)
    parser.add_argument("--supersedes", type=Path)
    args = parser.parse_args()
    w = Path.cwd()
    if args.command == "prepare":
        prepare(w, args.supersedes)
    elif args.command == "pause":
        from applications.camera_pv.esp32_checkpoints import request_pause

        out = (w / args.study).resolve()
        load_protocol(w, out)
        print(json.dumps(request_pause(out)))
    else:
        run(w, args.study)
