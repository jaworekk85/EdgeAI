"""One all-INT16 native model; same masters/data, no training or precision search."""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import struct
import sys
from collections import Counter
from pathlib import Path

from applications.camera_pv.esp32_bias_guard import guard_bias_ranges, parameters_digest
from applications.camera_pv.esp32_bias_repair import check_bias_fit
from applications.camera_pv.esp32_native import score
from applications.camera_pv.esp32_native_model import (
    grid_digest,
    precision_inventory,
    predict_executor,
)
from applications.camera_pv.improvement import read_document, reference, reserve
from applications.camera_pv.mixed_qat import configure_cpu
from applications.camera_pv.mobilenet_int8 import load, require_paired
from applications.camera_pv.multiview import grouped_metrics, meets_rule, select_threshold
from applications.camera_pv.roi_study import close
from applications.camera_pv.train import write_json
from applications.camera_pv.transfer_data import load_bank
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import capture_provenance


def require_int16(inventory: dict) -> None:
    values = inventory["weighted_operations"]
    if not values or any(
        v["bits"] != [16, 16, 16] or v["platform"] not in ("ESPDL_S3_INT16", "ESPDL_S3_H_PRE_INT16")
        for v in values.values()
    ):
        raise ValueError(
            "full INT16 trial contains a non-native or lower-precision weighted operation"
        )


def binary_inventory(path: Path) -> dict:
    from esp_ppq.parser.espdl import helper

    body = path.read_bytes()
    if body[:4] != b"EDL2":
        raise ValueError("unexpected ESP-DL binary signature")
    encrypted, length = struct.unpack("<II", body[4:12])
    if encrypted or length + 16 != len(body):
        raise ValueError("unexpected encrypted or truncated ESP-DL binary")
    graph = helper.Model.Model.GetRootAs(body[16:], 0).Graph()
    constants = {
        graph.Initializer(i).Name().decode(): graph.Initializer(i)
        for i in range(graph.InitializerLength())
    }
    matrices = {}
    for i in range(graph.NodeLength()):
        node = graph.Node(i)
        if node.OpType().decode() in ("Conv", "Gemm"):
            matrices[node.Name().decode()] = int(constants[node.Input(1).decode()].DataType())
    if not matrices or any(dtype != 5 for dtype in matrices.values()):
        raise ValueError("exported full INT16 binary contains non-INT16 matrices")
    return {
        "file_bytes": len(body),
        "matrix_data_types": matrices,
        "initializer_data_type_counts": dict(
            Counter(str(t.DataType()) for t in constants.values())
        ),
    }


def freeze(workspace: Path, plan_path: Path):
    import onnx

    plan_ref = reference(workspace, plan_path)
    plan = json.loads((workspace / plan_ref["path"]).read_text(encoding="utf-8"))
    if any(
        plan[k] != v
        for k, v in dict(
            target="esp32s3",
            quant_type="w16a16",
            debug_int16_simulation=True,
            scale_samples=512,
            training_threads=2,
            preferred_cpu_affinity=[4, 6],
            minimum_available_gib=4,
            seed=7,
        ).items()
    ):
        raise ValueError("full INT16 trial differs from its fixed scope")
    parent = load(workspace, Path(plan["native_protocol"]))
    started, _ = read_document(workspace, Path(plan["native_study"]), "started.json")
    if started["protocol"] != reference(workspace, Path(plan["native_protocol"]) / "protocol.json"):
        raise ValueError("full INT16 true-master source lineage mismatch")
    floating = reference(workspace, Path(plan["native_study"]) / "float_master.onnx")
    model = onnx.load(str(workspace / floating["path"]))
    names = [n.name for n in model.graph.node if n.op_type in ("Conv", "Gemm")]
    if len(names) != 53 or len(set(names)) != 53:
        raise ValueError("full INT16 source architecture changed")
    output = reserve(workspace, "camera_pv_esp32_int16_protocol", False)
    write_json(
        output / "protocol.json",
        {
            "plan": {**plan, "tool_path": parent["plan"]["tool_path"]},
            "inputs": {
                **parent["inputs"],
                "plan": plan_ref,
                "native_protocol": started["protocol"],
                "float_master": floating,
                "previous_native": reference(workspace, Path(plan["native_study"]) / "report.json"),
                "float_controls": reference(
                    workspace, Path(plan["native_study"]) / "controls.json"
                ),
            },
            "rule": parent["rule"],
            "scale_bank_indices": parent["scale_bank_indices"],
            "scale_sources": parent["scale_sources"],
            "weighted_names": names,
            "code": [
                *parent["code"],
                reference(workspace, Path(__file__)),
                reference(workspace, Path("applications/camera_pv/esp32_bias_guard.py")),
                reference(workspace, Path("applications/camera_pv/esp32_bias_repair.py")),
            ],
            "provenance": capture_provenance(workspace),
        },
    )
    close(output)
    return output


def run(workspace: Path, protocol_path: Path):
    protocol = load(workspace, protocol_path)
    refs, plan = protocol["inputs"], protocol["plan"]
    sys.path.insert(0, str((workspace / plan["tool_path"]).resolve(strict=True)))
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import (
        espdl_quantize_onnx,
        export_ppq_graph,
        get_target_platform,
        load_native_graph,
    )
    from esp_ppq.executor import TorchExecutor
    from esp_ppq.parser import NativeExporter

    resources = configure_cpu(plan)
    source, _ = read_document(workspace, Path(refs["trained"]["path"]).parent, "trained.json")
    train = load_bank(workspace, Path(refs["train"]["path"]).parent)
    if (
        any(r["role"] != "train" for r in train.rows)
        or [train.rows[i] for i in protocol["scale_bank_indices"]] != protocol["scale_sources"]
    ):
        raise ValueError("INT16 scale fitting source roles or identities changed")
    output = reserve(workspace, "camera_pv_esp32_int16", False)
    write_json(
        output / "started.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "resources": resources,
            "cal_or_test_loaded": False,
        },
    )
    copied = output / "quantize_input.onnx"
    shutil.copyfile(workspace / refs["float_master"]["path"], copied)
    setting = QuantizationSettingFactory.espdl_setting(num_of_bits=16)
    batches = [train.gather([i]) for i in protocol["scale_bank_indices"]]
    print("Preparing all INT16 on", len(batches), "TRAIN inputs; no training", flush=True)
    with (output / "tool.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            graph = espdl_quantize_onnx(
                str(copied),
                str(output / "unused.espdl"),
                batches,
                len(batches),
                [1, 3, 96, 96],
                target="esp32s3",
                quant_type="w16a16",
                debug=True,
                setting=setting,
                device="cpu",
                error_report=False,
                skip_export=True,
            )
    before_guard = parameters_digest(graph)
    repair = guard_bias_ranges(graph)
    if parameters_digest(graph) != before_guard:
        raise ValueError("INT16 range guard changed the masters")
    check_bias_fit(graph)
    inventory = precision_inventory(graph, protocol["weighted_names"])
    require_int16(inventory)
    write_json(output / "repair.json", repair)
    write_json(output / "precision.json", inventory)
    print("All53 weighted operations INT16; range corrections", len(repair["repairs"]), flush=True)
    grids = grid_digest(graph)
    validation = load_bank(workspace, Path(refs["validation"]["path"]).parent)
    if any(r["role"] != "validation" for r in validation.rows):
        raise ValueError("INT16 quality check requires VAL")
    rows = predict_executor(TorchExecutor(graph, device="cpu"), validation)
    validation_score = score(rows)
    print("All INT16 VAL", validation_score["metrics"]["accuracy"], flush=True)
    model_path = output / "model"
    model_path.mkdir()
    NativeExporter().export(str(model_path / "graph.native"), graph)
    sample = validation.gather([0])
    expected = TorchExecutor(graph, device="cpu").forward(sample)[0]
    with (output / "export.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            export_ppq_graph(
                graph,
                get_target_platform("esp32s3", quant_type="w16a16", debug=True),
                str(model_path / "model.espdl"),
                str(model_path / "quantization.json"),
                values_for_test={
                    "inputs": {next(iter(graph.inputs)): sample},
                    "outputs": {next(iter(graph.outputs)): expected},
                },
            )
    binary = binary_inventory(model_path / "model.espdl")
    if set(binary["matrix_data_types"]) != set(protocol["weighted_names"]):
        raise ValueError("serialized INT16 weighted operation identities changed")
    write_json(output / "binary.json", binary)
    selected = load_native_graph(str(model_path / "graph.native"))
    if grid_digest(selected) != grids:
        raise ValueError("serialized INT16 graph changed grids")
    check_bias_fit(selected)
    require_int16(precision_inventory(selected, protocol["weighted_names"]))
    reloaded = predict_executor(TorchExecutor(selected, device="cpu"), validation)
    if score(reloaded) != validation_score or reloaded != rows:
        raise ValueError("serialized INT16 graph did not reproduce VAL logits/inputs")
    write_json(
        output / "selected.json",
        {
            "protocol": reference(workspace, protocol_path / "protocol.json"),
            "espdl": reference(workspace, model_path / "model.espdl"),
            "native_graph": reference(workspace, model_path / "graph.native"),
            "validation": validation_score,
            "trained": False,
            "calibration_or_test_loaded": False,
        },
    )
    cal = load_bank(workspace, Path(refs["calibration"]["path"]).parent)
    if any(r["role"] != "calibration" for r in cal.rows):
        raise ValueError("INT16 cut fitting requires CAL only")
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
    print("All INT16 CAL", cut["status"], cut["threshold"], flush=True)
    test = load_bank(workspace, Path(refs["test"]["path"]).parent)
    if any(r["role"] != "test" for r in test.rows):
        raise ValueError("INT16 final comparison requires TEST only")
    previous, _ = read_document(
        workspace, Path(refs["coverage_predictions"]["path"]).parent, "predictions.json"
    )
    test_rows = predict_executor(TorchExecutor(selected, device="cpu"), test)
    require_paired(previous["adapted"], test_rows)
    for row, old in zip(test_rows, previous["adapted"]):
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
    write_json(output / "predictions.json", {"validation": reloaded, "test": test_rows})
    write_json(
        output / "report.json",
        {
            "selected": reference(workspace, output / "selected.json"),
            "decision": reference(workspace, decision_path / "decision.json"),
            "metrics": metrics,
            "test_count": len(test_rows),
            "test_bank": refs["test"],
            "passes": {
                weather: cut["threshold"] is not None
                and meets_rule(v["PUCPR"]["threshold"], protocol["rule"])
                for weather, v in metrics["by_weather"].items()
            },
            "binary": reference(workspace, output / "binary.json"),
            "no_training": True,
            "source_coverage": refs["coverage"],
            "retrospective_test_reuse": True,
            "reference_mode": "vendor high-precision INT16 CPU simulation; not hardware parity",
            "native_firmware_compiled": False,
            "hardware_fit_verified": False,
            "energy_j": None,
            "energy_estimate_j": None,
            "provenance": capture_provenance(workspace),
        },
    )
    if sha256_file(workspace / source["onnx"]["path"]) != source["onnx"]["sha256"]:
        raise ValueError("full INT16 trial changed the published source")
    close(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument(
        "--plan", type=Path, default=Path("applications/camera_pv/esp32_int16_plan.json")
    )
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    result = (
        freeze(Path.cwd(), args.plan)
        if args.command == "freeze"
        else run(Path.cwd(), args.protocol)
    )
    print(result.relative_to(Path.cwd()).as_posix(), flush=True)
