"""One parameter-derived native range correction, optional short QAT, paired quality."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from applications.camera_pv.esp32_bias_guard import guard_bias_ranges, required_factor
from applications.camera_pv.esp32_native import score, selection_key
from applications.camera_pv.esp32_native_model import (
    grid_digest,
    precision_inventory,
    predict_executor,
    save_native,
)
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mixed_qat import augment, configure_cpu
from applications.camera_pv.mobilenet_int8 import load, require_paired
from applications.camera_pv.multiview import grouped_metrics, meets_rule, select_threshold
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance


def freeze(workspace: Path, plan_path: Path):
    plan_ref = reference(workspace, plan_path)
    repair = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    parent = load(workspace, Path(repair["native_protocol"]))
    old, _ = read_document(workspace, Path(repair["previous_study"]), "started.json")
    if old["protocol"] != reference(workspace, Path(repair["native_protocol"]) / "protocol.json"):
        raise ValueError("bias repair previous native source lineage mismatch")
    output = reserve(workspace, "camera_pv_esp32_bias_protocol", False)
    write_json(
        output / "protocol.json",
        {
            **parent,
            "plan": {**parent["plan"], "scope": repair["scope"]},
            "inputs": {
                **parent["inputs"],
                "plan": plan_ref,
                "native_protocol": old["protocol"],
                "previous_study": reference(
                    workspace, Path(repair["previous_study"]) / "report.json"
                ),
                "initial_graph": reference(
                    workspace, Path(repair["previous_study"]) / "initial/graph.native"
                ),
            },
            "code": [
                *parent["code"],
                reference(workspace, Path(__file__)),
                reference(workspace, Path("applications/camera_pv/esp32_bias_guard.py")),
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def check_bias_fit(graph):
    for op in graph.operations.values():
        if op.type in ("Conv", "Gemm") and len(op.inputs) == 3:
            value, cfg = op.inputs[2].value.detach(), op.input_quant_config[2]
            if (
                required_factor(
                    float(value.min()),
                    float(value.max()),
                    float(cfg.scale),
                    cfg.quant_min,
                    cfg.quant_max,
                )
                != 1
            ):
                raise ValueError("QAT bias left its repaired fixed range")


def fit(workspace, graph, output, protocol, validation, initial_score, sample):
    import torch
    from esp_ppq.executor import TorchExecutor

    plan = protocol["plan"]
    history = [{"epoch": 0, "validation": initial_score, "directory": "initial"}]
    grids = grid_digest(graph)
    training = load_bank(workspace, Path(protocol["inputs"]["train"]["path"]).parent)
    if any(r["role"] != "train" for r in training.rows):
        raise ValueError("bias repair QAT requires original TRAIN only")
    params = list(
        {
            v.name: v.value
            for op in graph.operations.values()
            if op.type in ("Conv", "Gemm")
            for v in op.inputs[1:]
            if v.is_parameter and v.value.is_floating_point()
        }.values()
    )
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": plan["weight_decay"]},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=plan["learning_rate"],
    )
    generator = torch.Generator().manual_seed(plan["seed"])
    executor = TorchExecutor(graph, device="cpu")
    for epoch in range(1, plan["epochs_if_needed"] + 1):
        started = perf_counter()
        order = torch.randperm(len(training.rows), generator=generator).tolist()
        total_loss = 0.0
        for start in range(0, len(order), plan["gradient_accumulation"]):
            indices = order[start : start + plan["gradient_accumulation"]]
            optimizer.zero_grad(set_to_none=True)
            for i in indices:
                batch = augment(training.gather([i]), generator, plan["brightness_delta"])
                logits = executor.forward_with_gradient(batch)[0]
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.tensor([training.rows[i]["label"]])
                )
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite repaired QAT loss")
                (loss / len(indices)).backward()
                total_loss += float(loss.detach())
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise ValueError("repaired QAT gradient missing or nonfinite")
            optimizer.step()
        if grid_digest(graph) != grids:
            raise ValueError("QAT changed the repaired fixed grids")
        check_bias_fit(graph)
        result = score(predict_executor(executor, validation))
        directory = f"epoch_{epoch:03d}"
        save_native(workspace, graph, output / directory, sample)
        with (output / directory / "optimizer.pt").open("xb") as stream:
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "generator": generator.get_state(),
                    "epoch": epoch,
                },
                stream,
            )
        entry = {
            "epoch": epoch,
            "validation": result,
            "directory": directory,
            "train_loss": total_loss / len(order),
            "elapsed_s": perf_counter() - started,
        }
        history.append(entry)
        write_json(output / f"epoch_{epoch:03d}.json", entry)
        print("Repaired native QAT epoch", epoch, "VAL", selection_key(result), flush=True)
    return history


def run(workspace: Path, protocol_path: Path):
    protocol = load(workspace, protocol_path)
    refs, plan = protocol["inputs"], protocol["plan"]
    sys.path.insert(0, str((workspace / plan["tool_path"]).resolve(strict=True)))
    from esp_ppq.api import load_native_graph
    from esp_ppq.executor import TorchExecutor

    resources = configure_cpu(plan)
    source, _ = read_document(workspace, Path(refs["trained"]["path"]).parent, "trained.json")
    old_selected, _ = read_document(
        workspace, Path(refs["previous_study"]["path"]).parent, "selected.json"
    )
    if sha256_file(workspace / refs["initial_graph"]["path"]) != refs["initial_graph"]["sha256"]:
        raise ValueError("bias repair initial model changed")
    graph = load_native_graph(str(workspace / refs["initial_graph"]["path"]))
    precision_inventory(graph, protocol["protected_convolutions"])
    output = reserve(workspace, "camera_pv_esp32_bias_repair", False)
    write_json(
        output / "started.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "resources": resources,
            "cal_or_test_loaded": False,
        },
    )
    repair = guard_bias_ranges(graph)
    write_json(output / "repair.json", repair)
    print("Bias range repair", repair["repairs"], flush=True)
    grids = grid_digest(graph)
    check_bias_fit(graph)
    validation = load_bank(workspace, Path(refs["validation"]["path"]).parent)
    if any(r["role"] != "validation" for r in validation.rows):
        raise ValueError("bias repair requires VAL for model selection")
    sample = validation.gather([0])
    initial_rows = predict_executor(TorchExecutor(graph, device="cpu"), validation)
    initial_score = score(initial_rows)
    save_native(workspace, graph, output / "initial", sample)
    write_json(output / "initial_validation.json", initial_score)
    print("Repaired native initial VAL", selection_key(initial_score), flush=True)
    needs_qat = (
        old_selected["source_validation"]["metrics"]["balanced_accuracy"]
        - initial_score["metrics"]["balanced_accuracy"]
        > plan["qat_trigger_balanced_accuracy_drop"]
    )
    history = (
        fit(workspace, graph, output, protocol, validation, initial_score, sample)
        if needs_qat
        else [{"epoch": 0, "validation": initial_score, "directory": "initial"}]
    )
    best = max(history, key=lambda h: selection_key(h["validation"]))
    chosen = output / best["directory"]
    selected = load_native_graph(str(chosen / "graph.native"))
    if grid_digest(selected) != grids:
        raise ValueError("serialized repair changed fixed grids")
    check_bias_fit(selected)
    precision_inventory(selected, protocol["protected_convolutions"])
    rows = predict_executor(TorchExecutor(selected, device="cpu"), validation)
    if score(rows) != best["validation"]:
        raise ValueError("serialized repaired model differs from validated selection")
    write_json(
        output / "selected.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "espdl": reference(workspace, chosen / "model.espdl"),
            "native_graph": reference(workspace, chosen / "graph.native"),
            "history": history,
            "best_epoch": best["epoch"],
            "qat_triggered": needs_qat,
            "source_validation": old_selected["source_validation"],
            "repair": reference(workspace, output / "repair.json"),
            "calibration_or_test_loaded": False,
        },
    )
    cal = load_bank(workspace, Path(refs["calibration"]["path"]).parent)
    if any(r["role"] != "calibration" for r in cal.rows):
        raise ValueError("repaired native threshold requires CAL only")
    cal_rows = predict_executor(TorchExecutor(selected, device="cpu"), cal)
    cut = select_threshold(cal_rows, protocol["rule"])
    decision_path = output / "decision"
    decision_path.mkdir()
    write_json(
        decision_path / "decision.json",
        {
            "selected": reference(workspace, output / "selected.json"),
            "calibration": refs["calibration"],
            "rule": protocol["rule"],
            **cut,
            "predictions": cal_rows,
            "test_loaded": False,
        },
    )
    close(decision_path)
    print("Repaired native CAL", cut["status"], cut["threshold"], flush=True)
    test = load_bank(workspace, Path(refs["test"]["path"]).parent)
    if any(r["role"] != "test" for r in test.rows):
        raise ValueError("repaired native final comparison requires TEST only")
    previous, _ = read_document(
        workspace, Path(refs["coverage_predictions"]["path"]).parent, "predictions.json"
    )
    test_rows = predict_executor(TorchExecutor(selected, device="cpu"), test)
    require_paired(previous["adapted"], test_rows)
    for a, b in zip(test_rows, previous["adapted"]):
        a["weather"] = b["weather"]
    metrics = {
        "pooled": grouped_metrics(test_rows, cut["threshold"]),
        "by_weather": {
            weather: grouped_metrics(
                [r for r in test_rows if r["weather"] == weather], cut["threshold"]
            )
            for weather in ("Sunny", "Rainy", "Cloudy")
        },
        "by_day": {
            day: grouped_metrics(
                [r for r in test_rows if r["timestamp"][:10] == day], cut["threshold"]
            )
            for day in sorted({r["timestamp"][:10] for r in test_rows})
        },
    }
    write_json(output / "predictions.json", {"validation": rows, "test": test_rows})
    write_json(
        output / "report.json",
        {
            "selected": reference(workspace, output / "selected.json"),
            "decision": reference(workspace, decision_path / "decision.json"),
            "metrics": metrics,
            "test_bank": refs["test"],
            "test_count": len(test_rows),
            "passes": {
                weather: cut["threshold"] is not None
                and meets_rule(v["PUCPR"]["threshold"], protocol["rule"])
                for weather, v in metrics["by_weather"].items()
            },
            "source_coverage": refs["coverage"],
            "retrospective_test_reuse": True,
            "native_firmware_compiled": False,
            "hardware_fit_verified": False,
            "energy_j": None,
            "energy_estimate_j": None,
            "provenance": capture_provenance(workspace),
        },
    )
    if sha256_file(workspace / source["onnx"]["path"]) != source["onnx"]["sha256"]:
        raise ValueError("range repair modified the original model")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/esp32_bias_repair_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.plan)
        if args.command == "freeze"
        else run(Path.cwd(), args.protocol)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
