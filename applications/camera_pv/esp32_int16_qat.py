"""One fixed-grid full-INT16 fine-tune; preserve source and include epoch zero."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

from applications.camera_pv.esp32_bias_guard import parameters_digest
from applications.camera_pv.esp32_bias_repair import check_bias_fit
from applications.camera_pv.esp32_int16 import binary_inventory, require_int16
from applications.camera_pv.esp32_native import score, selection_key
from applications.camera_pv.esp32_native_model import (
    grid_digest,
    precision_inventory,
    predict_executor,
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


def representable_bounds(value, cfg) -> tuple[float, float]:
    """Inward rounding prevents float32 masters exceeding a 40-bit bias bound."""
    import torch

    scale, offset = float(cfg.scale), float(cfg.offset)
    if not math.isfinite(scale) or scale <= 0 or offset != 0:
        raise ValueError("INT16 QAT requires a finite symmetric fixed grid")
    low, high = cfg.quant_min * scale, cfg.quant_max * scale
    lo, hi = value.new_tensor(low), value.new_tensor(high)
    if float(lo) < low:
        lo = torch.nextafter(lo, value.new_tensor(math.inf))
    if float(hi) > high:
        hi = torch.nextafter(hi, value.new_tensor(-math.inf))
    if not math.isfinite(float(lo)) or not math.isfinite(float(hi)) or lo > hi:
        raise ValueError("INT16 QAT master has no representable range")
    return float(lo), float(hi)


def parameter_limits(graph) -> list:
    limits = {}
    for op in graph.operations.values():
        if op.type not in ("Conv", "Gemm"):
            continue
        for variable, cfg in zip(op.inputs[1:], op.input_quant_config[1:]):
            if not variable.is_parameter or not variable.value.is_floating_point():
                raise ValueError("INT16 QAT requires floating master copies")
            low, high = representable_bounds(variable.value, cfg)
            if variable.name in limits:
                old = limits[variable.name]
                if old[1] is not variable.value or (old[2], old[3]) != (low, high):
                    raise ValueError("incompatible shared master ranges")
            limits[variable.name] = (variable.name, variable.value, low, high)
    if not limits:
        raise ValueError("INT16 QAT has no trainable parameters")
    return list(limits.values())


def enforce_ranges(limits: list, *, project: bool) -> int:
    import torch

    changed = 0
    with torch.no_grad():
        for name, value, low, high in limits:
            if not torch.isfinite(value).all():
                raise ValueError(f"nonfinite INT16 QAT master: {name}")
            count = int(((value < low) | (value > high)).sum())
            if count and not project:
                raise ValueError(f"INT16 QAT master exceeds its fixed range: {name}")
            if count:
                value.clamp_(low, high)
            changed += count
    return changed


def require_validation_rows(rows: list) -> None:
    if len(rows) != 399 or any(row["role"] != "validation" for row in rows):
        raise ValueError("INT16 QAT source parity requires399 VAL-only rows")


def freeze(workspace: Path, plan_path: Path) -> Path:
    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    expected = dict(
        epochs=2,
        learning_rate=5e-6,
        weight_decay=1e-4,
        gradient_accumulation=64,
        brightness_delta=0.15,
        training_threads=2,
        preferred_cpu_affinity=[4, 6],
        minimum_available_gib=4,
        seed=7,
    )
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("INT16 QAT differs from the bounded two-epoch trial")
    parent = load(workspace, Path(plan["source_protocol"]))
    validation_ref = reference(workspace, Path(plan["source_validation"]))
    validation_rows, _ = read_document(
        workspace, Path(validation_ref["path"]).parent, "source_validation.json"
    )
    require_validation_rows(validation_rows)
    study = Path(plan["source_study"])
    selected, _ = read_document(workspace, study, "selected.json")
    report, _ = read_document(workspace, study, "report.json")
    parent_ref = reference(workspace, Path(plan["source_protocol"]) / "protocol.json")
    selected_ref = reference(workspace, study / "selected.json")
    if selected["protocol"] != parent_ref or report["selected"] != selected_ref:
        raise ValueError("INT16 QAT source lineage mismatch")
    output = reserve(workspace, "camera_pv_esp32_int16_qat_protocol", False)
    write_json(
        output / "protocol.json",
        {
            **parent,
            "plan": {**parent["plan"], **plan},
            "inputs": {
                **parent["inputs"],
                "plan": plan_ref,
                "int16_protocol": parent_ref,
                "int16_source": reference(workspace, study / "report.json"),
                "int16_selected": selected_ref,
                "int16_graph": selected["native_graph"],
                "int16_binary": selected["espdl"],
                "source_validation": validation_ref,
                "int16_predictions": reference(workspace, study / "predictions.json"),
            },
            "code": [*parent["code"], reference(workspace, Path(__file__))],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def save_checkpoint(workspace, graph, directory, sample, names):
    from esp_ppq.api import export_ppq_graph, get_target_platform
    from esp_ppq.executor import TorchExecutor
    from esp_ppq.parser import NativeExporter

    directory.mkdir()
    require_int16(precision_inventory(graph, names))
    check_bias_fit(graph)
    enforce_ranges(parameter_limits(graph), project=False)
    NativeExporter().export(str(directory / "graph.native"), graph)
    expected = TorchExecutor(graph, device="cpu").forward(sample)[0]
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
    binary = binary_inventory(directory / "model.espdl")
    if set(binary["matrix_data_types"]) != set(names):
        raise ValueError("INT16 QAT serialized matrix identities changed")
    write_json(directory / "binary.json", binary)
    return {
        "native_graph": reference(workspace, directory / "graph.native"),
        "espdl": reference(workspace, directory / "model.espdl"),
    }


def fit(workspace, graph, output, protocol, validation, initial_score):
    import torch
    from esp_ppq.executor import TorchExecutor

    plan, refs = protocol["plan"], protocol["inputs"]
    training = load_bank(workspace, Path(refs["train"]["path"]).parent)
    if len(training.rows) != 2398 or any(r["role"] != "train" for r in training.rows):
        raise ValueError("INT16 QAT requires the original2398 TRAIN samples only")
    limits = parameter_limits(graph)
    enforce_ranges(limits, project=False)
    params = [entry[1] for entry in limits]
    for param in params:
        param.requires_grad_(True)
    executor = TorchExecutor(graph, device="cpu")
    grids, original = grid_digest(graph), parameters_digest(graph)
    probe_start = perf_counter()
    probe = executor.forward_with_gradient(training.gather([0]))[0]
    loss = torch.nn.functional.cross_entropy(probe, torch.tensor([training.rows[0]["label"]]))
    loss.backward()
    if not torch.isfinite(loss) or any(
        p.grad is None or not torch.isfinite(p.grad).all() for p in params
    ):
        raise ValueError("INT16 QAT TRAIN-only gradient probe failed")
    nonzero = sum(int(torch.count_nonzero(p.grad)) for p in params)
    if not nonzero or parameters_digest(graph) != original or grid_digest(graph) != grids:
        raise ValueError("INT16 QAT probe changed parameters/grids or has no learning signal")
    write_json(
        output / "gradient_probe.json",
        {
            "role": "train",
            "row": training.rows[0],
            "loss": float(loss.detach()),
            "nonzero_gradients": nonzero,
            "parameters_unchanged": True,
            "grids_unchanged": True,
            "elapsed_s": perf_counter() - probe_start,
        },
    )
    for param in params:
        param.grad = None
    print("INT16 QAT backward probe passed; nonzero gradients", nonzero, flush=True)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": plan["weight_decay"]},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=plan["learning_rate"],
    )
    generator = torch.Generator().manual_seed(plan["seed"])
    history = [
        {
            "epoch": 0,
            "validation": initial_score,
            "native_graph": refs["int16_graph"],
            "espdl": refs["int16_binary"],
        }
    ]
    for epoch in range(1, plan["epochs"] + 1):
        started = perf_counter()
        order = torch.randperm(len(training.rows), generator=generator).tolist()
        total_loss, projected = 0.0, 0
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
                    raise ValueError("nonfinite INT16 QAT loss")
                (loss / len(indices)).backward()
                total_loss += float(loss.detach())
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise ValueError("INT16 QAT gradient missing or nonfinite")
            optimizer.step()
            projected += enforce_ranges(limits, project=True)
            if grid_digest(graph) != grids:
                raise ValueError("INT16 QAT changed the fixed grids")
            if (start // plan["gradient_accumulation"] + 1) % 4 == 0:
                print(
                    "INT16 QAT epoch",
                    epoch,
                    "TRAIN",
                    start + len(indices),
                    "/",
                    len(order),
                    "elapsed_s",
                    round(perf_counter() - started),
                    flush=True,
                )
        check_bias_fit(graph)
        result_rows = predict_executor(executor, validation)
        result = score(result_rows)
        model = save_checkpoint(
            workspace,
            graph,
            output / f"epoch_{epoch:03d}",
            validation.gather([0]),
            protocol["weighted_names"],
        )
        write_json(output / f"epoch_{epoch:03d}" / "validation.json", result_rows)
        with (output / f"epoch_{epoch:03d}" / "optimizer.pt").open("xb") as stream:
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
            **model,
            "validation_predictions": reference(
                workspace, output / f"epoch_{epoch:03d}" / "validation.json"
            ),
            "train_loss": total_loss / len(order),
            "projected_values": projected,
            "elapsed_s": perf_counter() - started,
        }
        history.append(entry)
        write_json(output / f"epoch_{epoch:03d}.json", entry)
        print("INT16 QAT epoch", epoch, "VAL", selection_key(result), flush=True)
    return history


def run(workspace: Path, protocol_path: Path) -> Path:
    protocol = load(workspace, protocol_path)
    plan, refs = protocol["plan"], protocol["inputs"]
    sys.path.insert(0, str((workspace / plan["tool_path"]).resolve(strict=True)))
    from esp_ppq.api import load_native_graph
    from esp_ppq.executor import TorchExecutor

    resources = configure_cpu(plan)
    output = reserve(workspace, "camera_pv_esp32_int16_qat", False)
    write_json(
        output / "started.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "resources": resources,
            "cal_or_test_loaded": False,
        },
    )
    graph = load_native_graph(str(workspace / refs["int16_graph"]["path"]))
    require_int16(precision_inventory(graph, protocol["weighted_names"]))
    check_bias_fit(graph)
    grids = grid_digest(graph)
    validation = load_bank(workspace, Path(refs["validation"]["path"]).parent)
    if any(r["role"] != "validation" for r in validation.rows):
        raise ValueError("INT16 QAT selection requires VAL")
    source, _ = read_document(
        workspace, Path(refs["int16_selected"]["path"]).parent, "selected.json"
    )
    source_validation, _ = read_document(
        workspace, Path(refs["source_validation"]["path"]).parent, "source_validation.json"
    )
    require_validation_rows(source_validation)
    initial_rows = predict_executor(TorchExecutor(graph, device="cpu"), validation)
    if initial_rows != source_validation or score(initial_rows) != source["validation"]:
        raise ValueError("INT16 QAT did not reproduce source VAL exactly")
    print("INT16 source VAL reproduced; starting two-epoch QAT", flush=True)
    history = fit(workspace, graph, output, protocol, validation, source["validation"])
    best = max(history, key=lambda entry: selection_key(entry["validation"]))
    selected = load_native_graph(str(workspace / best["native_graph"]["path"]))
    if grid_digest(selected) != grids:
        raise ValueError("selected INT16 QAT grids differ from the original")
    require_int16(precision_inventory(selected, protocol["weighted_names"]))
    check_bias_fit(selected)
    enforce_ranges(parameter_limits(selected), project=False)
    selected_rows = predict_executor(TorchExecutor(selected, device="cpu"), validation)
    if score(selected_rows) != best["validation"]:
        raise ValueError("serialized INT16 QAT selection changed validation")
    # Full row/logit parity, not only an equal aggregate score.
    expected_rows = (
        initial_rows
        if best["epoch"] == 0
        else json.loads(
            (workspace / best["validation_predictions"]["path"]).read_text(encoding="utf-8")
        )
    )
    if expected_rows != selected_rows:
        raise ValueError("serialized INT16 QAT selection changed VAL logits")
    binary = binary_inventory(workspace / best["espdl"]["path"])
    write_json(
        output / "selected.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "native_graph": best["native_graph"],
            "espdl": best["espdl"],
            "binary": binary,
            "history": history,
            "best_epoch": best["epoch"],
            "calibration_or_test_loaded": False,
        },
    )
    cal = load_bank(workspace, Path(refs["calibration"]["path"]).parent)
    if any(r["role"] != "calibration" for r in cal.rows):
        raise ValueError("INT16 QAT cut fitting requires CAL")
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
    old_rows, _ = read_document(
        workspace, Path(refs["int16_predictions"]["path"]).parent, "predictions.json"
    )
    print(
        "INT16 QAT selected epoch",
        best["epoch"],
        "CAL",
        cut["status"],
        cut["threshold"],
        flush=True,
    )
    test = load_bank(workspace, Path(refs["test"]["path"]).parent)
    if any(r["role"] != "test" for r in test.rows):
        raise ValueError("INT16 QAT final comparison requires TEST")
    test_rows = predict_executor(TorchExecutor(selected, device="cpu"), test)
    require_paired(old_rows["test"], test_rows)
    for row, old in zip(test_rows, old_rows["test"]):
        row["weather"] = old["weather"]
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
    write_json(output / "predictions.json", {"validation": selected_rows, "test": test_rows})
    write_json(
        output / "report.json",
        {
            "selected": reference(workspace, output / "selected.json"),
            "decision": reference(workspace, decision_path / "decision.json"),
            "metrics": metrics,
            "passes": {
                weather: cut["threshold"] is not None
                and meets_rule(v["PUCPR"]["threshold"], protocol["rule"])
                for weather, v in metrics["by_weather"].items()
            },
            "test_count": len(test_rows),
            "test_bank": refs["test"],
            "source": refs["int16_source"],
            "retrospective_test_reuse": True,
            "reference_mode": "vendor high-precision INT16 CPU simulation; not hardware parity",
            "native_firmware_compiled": False,
            "hardware_fit_verified": False,
            "energy_j": None,
            "energy_estimate_j": None,
            "provenance": capture_provenance(workspace),
        },
    )
    for ref in (refs["int16_graph"], refs["int16_binary"]):
        if sha256_file(workspace / ref["path"]) != ref["sha256"]:
            raise ValueError("INT16 QAT changed its source model")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/esp32_int16_qat_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.plan)
        if args.command == "freeze"
        else run(Path.cwd(), args.protocol)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
