"""One native ESP32 INT8/INT16 trial, optionally followed by three short QAT epochs."""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

from applications.camera_pv.esp32_native_model import (
    ancestors,
    grid_digest,
    precision_inventory,
    predict_executor,
    restore_float,
    save_native,
)
from applications.camera_pv.generalization import uniform
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.local_adaptation import require_local_decision
from applications.camera_pv.metrics import occupancy_metrics
from applications.camera_pv.mixed_qat import augment, configure_cpu
from applications.camera_pv.mobilenet_int8 import load, require_paired
from applications.camera_pv.multiview import grouped_metrics, meets_rule, select_threshold
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
from applications.camera_pv.transfer_study import predictions
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance


def freeze(workspace: Path, plan_path: Path):
    import onnx

    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    parent = load(workspace, Path(plan["parent_protocol"]))
    trained, _ = read_document(workspace, Path(plan["trained"]), "trained.json")
    banks, _ = read_document(workspace, Path(plan["banks"]), "banks.json")
    decision, _ = read_document(workspace, Path(plan["decision"]), "decision.json")
    coverage, _ = read_document(workspace, Path(plan["coverage"]), "report.json")
    parent_ref = reference(workspace, Path(plan["parent_protocol"]) / "protocol.json")
    trained_ref = reference(workspace, Path(plan["trained"]) / "trained.json")
    require_local_decision(decision, parent, parent_ref, trained_ref, trained["banks"])
    if (
        trained["protocol"] != parent_ref
        or trained["banks"] != reference(workspace, Path(plan["banks"]) / "banks.json")
        or coverage["models"]["adapted"] != trained["onnx"]
    ):
        raise ValueError("native source/data lineage mismatch")
    expected = dict(
        target="esp32s3",
        scale_samples=512,
        epochs_if_needed=3,
        qat_trigger_balanced_accuracy_drop=0.005,
        learning_rate=1e-5,
        weight_decay=1e-4,
        gradient_accumulation=64,
        brightness_delta=0.15,
        training_threads=2,
        seed=7,
        preferred_cpu_affinity=[4, 6],
        minimum_available_gib=4,
    )
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("native candidate differs from the bounded reviewed plan")
    train = json.loads((workspace / banks["train"]["path"]).read_text(encoding="utf-8"))
    if any(r["role"] != "train" for r in train["rows"]):
        raise ValueError("native scale fitting requires original TRAIN only")
    indices = uniform(list(range(len(train["rows"]))), plan["scale_samples"])
    original = parent["inputs"]["fp32_preprocessed"]
    prefix = ancestors(onnx.load(str(workspace / original["path"])), parent["protect_activations"])
    inputs = {
        "plan": plan_ref,
        "parent": parent_ref,
        "trained": trained_ref,
        "decision": reference(workspace, Path(plan["decision"]) / "decision.json"),
        "coverage": reference(workspace, Path(plan["coverage"]) / "report.json"),
        "coverage_predictions": reference(workspace, Path(plan["coverage"]) / "predictions.json"),
        "train": banks["train"],
        "validation": banks["validation"],
        "calibration": decision["calibration_bank"],
        "test": coverage["bank"],
        "float_original": original,
        **{
            f"wheel_{i}": reference(workspace, p)
            for i, p in enumerate(sorted((workspace / plan["tool_path"]).parent.glob("*.whl")))
        },
    }
    output = reserve(workspace, "camera_pv_esp32_native_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": plan,
            "inputs": inputs,
            "rule": parent["rule"],
            "prefix_operations": prefix,
            "protected_convolutions": parent["protected_nodes"],
            "scale_bank_indices": indices,
            "scale_sources": [train["rows"][i] for i in indices],
            "code": [
                *parent["code"],
                reference(workspace, Path(__file__)),
                reference(workspace, Path("applications/camera_pv/esp32_native_model.py")),
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def score(rows):
    import torch

    labels = [r["label"] for r in rows]
    metrics = occupancy_metrics(labels, [r["argmax"] for r in rows])
    loss = float(
        torch.nn.functional.cross_entropy(
            torch.tensor([r["logits"] for r in rows]), torch.tensor(labels)
        )
    )
    return {"metrics": metrics, "loss": loss}


def selection_key(result):
    return result["metrics"]["balanced_accuracy"], -result["loss"]


def run(workspace: Path, protocol_path: Path):
    protocol = load(workspace, protocol_path)
    plan, refs = protocol["plan"], protocol["inputs"]
    sys.path.insert(0, str((workspace / plan["tool_path"]).resolve(strict=True)))
    import torch
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx, get_target_platform, load_native_graph
    from esp_ppq.executor import TorchExecutor

    resources = configure_cpu(plan)
    trained, _ = read_document(workspace, Path(refs["trained"]["path"]).parent, "trained.json")
    training = load_bank(workspace, Path(refs["train"]["path"]).parent)
    validation = load_bank(workspace, Path(refs["validation"]["path"]).parent)
    if (
        any(r["role"] != "train" for r in training.rows)
        or any(r["role"] != "validation" for r in validation.rows)
        or [training.rows[i] for i in protocol["scale_bank_indices"]] != protocol["scale_sources"]
    ):
        raise ValueError("native TRAIN/VAL roles or scale input identities changed")
    output = reserve(workspace, "camera_pv_esp32_native", False)
    write_json(
        output / "started.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "resources": resources,
            "cal_or_test_loaded": False,
        },
    )
    floating, restoration = restore_float(
        workspace,
        trained["onnx"],
        trained["checkpoint"],
        refs["float_original"],
        output / "float_master.onnx",
    )
    write_json(output / "float_restoration.json", restoration)
    source_rows = predictions(workspace, trained["onnx"], validation)
    float_rows = predictions(
        workspace, reference(workspace, output / "float_master.onnx"), validation
    )
    source_score, float_score = score(source_rows), score(float_rows)
    write_json(output / "controls.json", {"source": source_score, "float_master": float_score})
    shutil.copyfile(output / "float_master.onnx", output / "quantize_input.onnx")
    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_parameter_setting.calib_algorithm = "minmax"
    setting.quantize_activation_setting.calib_algorithm = "minmax"
    for name in protocol["prefix_operations"]:
        setting.dispatching_table.append(name, get_target_platform("esp32s3", quant_type="w16a16"))
    calibration_inputs = [training.gather([i]) for i in protocol["scale_bank_indices"]]
    print(
        "Restored masters; fitting native grids on",
        len(calibration_inputs),
        "TRAIN inputs",
        flush=True,
    )
    with (output / "tool.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            graph = espdl_quantize_onnx(
                str(output / "quantize_input.onnx"),
                str(output / "unused.espdl"),
                calibration_inputs,
                len(calibration_inputs),
                [1, 3, 96, 96],
                target="esp32s3",
                quant_type="w8a8",
                setting=setting,
                device="cpu",
                error_report=False,
                skip_export=True,
            )
    inventory = precision_inventory(graph, protocol["protected_convolutions"])
    write_json(output / "precision.json", inventory)
    grids = grid_digest(graph)
    sample = validation.gather([0])
    baseline_native = predict_executor(TorchExecutor(graph, device="cpu"), validation)
    initial_score = score(baseline_native)
    save_native(workspace, graph, output / "initial", sample)
    print("Native initial VAL", selection_key(initial_score), flush=True)
    history = [{"epoch": 0, "validation": initial_score, "directory": "initial"}]
    best_key, best_directory, best_epoch = selection_key(initial_score), "initial", 0
    needs_qat = (
        source_score["metrics"]["balanced_accuracy"] - initial_score["metrics"]["balanced_accuracy"]
        > plan["qat_trigger_balanced_accuracy_drop"]
    )
    if needs_qat:
        variables = {
            var.name: var
            for op in graph.operations.values()
            if op.type in ("Conv", "Gemm")
            for var in op.inputs[1:]
            if var.is_parameter and var.value.is_floating_point()
        }
        params = [v.value for v in variables.values()]
        for value in params:
            value.requires_grad_(True)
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
            start_time = perf_counter()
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
                        raise ValueError("nonfinite native QAT loss")
                    (loss / len(indices)).backward()
                    total_loss += float(loss.detach())
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                    raise ValueError("native QAT parameter gradient missing or nonfinite")
                optimizer.step()
            if grid_digest(graph) != grids:
                raise ValueError("native QAT changed fixed scales or precision")
            rows = predict_executor(executor, validation)
            result = score(rows)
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
                "elapsed_s": perf_counter() - start_time,
            }
            history.append(entry)
            write_json(output / f"epoch_{epoch:03d}.json", entry)
            if selection_key(result) > best_key:
                best_key, best_directory, best_epoch = selection_key(result), directory, epoch
            print("Native QAT epoch", epoch, "VAL", selection_key(result), flush=True)
    selected = load_native_graph(str(output / best_directory / "graph.native"))
    precision_inventory(selected, protocol["protected_convolutions"])
    if grid_digest(selected) != grids:
        raise ValueError("serialized native graph changed fixed scales")
    chosen_rows = predict_executor(TorchExecutor(selected, device="cpu"), validation)
    if score(chosen_rows) != history[best_epoch]["validation"]:
        raise ValueError("serialized native model differs from validated selection")
    write_json(
        output / "selected.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "native_graph": reference(workspace, output / best_directory / "graph.native"),
            "espdl": reference(workspace, output / best_directory / "model.espdl"),
            "best_epoch": best_epoch,
            "history": history,
            "qat_triggered": needs_qat,
            "source_validation": source_score,
            "float_master_validation": float_score,
            "calibration_or_test_loaded": False,
        },
    )
    cal = load_bank(workspace, Path(refs["calibration"]["path"]).parent)
    if any(r["role"] != "calibration" for r in cal.rows):
        raise ValueError("native decision fitting needs CAL only")
    cal_rows = predict_executor(TorchExecutor(selected, device="cpu"), cal)
    local = select_threshold(cal_rows, protocol["rule"])
    decision_dir = output / "decision"
    decision_dir.mkdir()
    write_json(
        decision_dir / "decision.json",
        {
            "selected": reference(workspace, output / "selected.json"),
            "calibration": refs["calibration"],
            "rule": protocol["rule"],
            **local,
            "predictions": cal_rows,
            "test_loaded": False,
        },
    )
    close(decision_dir)
    test = load_bank(workspace, Path(refs["test"]["path"]).parent)
    if any(r["role"] != "test" for r in test.rows):
        raise ValueError("native final comparison requires TEST only")
    previous, _ = read_document(
        workspace, Path(refs["coverage_predictions"]["path"]).parent, "predictions.json"
    )
    test_rows = predict_executor(TorchExecutor(selected, device="cpu"), test)
    require_paired(previous["adapted"], test_rows)
    for a, b in zip(test_rows, previous["adapted"]):
        a["weather"] = b["weather"]
    metrics = {
        "pooled": grouped_metrics(test_rows, local["threshold"]),
        "by_weather": {
            weather: grouped_metrics(
                [r for r in test_rows if r["weather"] == weather], local["threshold"]
            )
            for weather in ("Sunny", "Rainy", "Cloudy")
        },
    }
    write_json(output / "predictions.json", {"validation": chosen_rows, "test": test_rows})
    write_json(
        output / "report.json",
        {
            "selected": reference(workspace, output / "selected.json"),
            "decision": reference(workspace, decision_dir / "decision.json"),
            "metrics": metrics,
            "test_bank": refs["test"],
            "test_count": len(test_rows),
            "passes": {
                weather: local["threshold"] is not None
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
    if sha256_file(workspace / trained["onnx"]["path"]) != trained["onnx"]["sha256"]:
        raise ValueError("native trial changed its original source")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/esp32_native_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.plan)
        if args.command == "freeze"
        else run(Path.cwd(), args.protocol)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
