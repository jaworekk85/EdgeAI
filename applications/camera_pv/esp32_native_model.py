"""Native-grid ESP32 helpers; preserve the real warm-start masters and source graph."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path

from applications.camera_pv.improvement import reference
from applications.camera_pv.qat_model import build_model
from applications.camera_pv.train import write_json


def ancestors(model, outputs: list[str]) -> list[str]:
    producers = {v: n for n in model.graph.node for v in n.output}
    leaves = {v.name for v in (*model.graph.input, *model.graph.initializer)}
    pending, visited = list(outputs), set()
    while pending:
        value = pending.pop()
        if value in leaves:
            continue
        if value not in producers:
            raise ValueError("unresolved protected native activation")
        node = producers[value]
        if node.name not in visited:
            visited.add(node.name)
            pending.extend(n for n in node.input if n)
    return [n.name for n in model.graph.node if n.name in visited]


def restore_float(workspace: Path, source: dict, checkpoint: dict, original: dict, target: Path):
    import numpy as np
    import onnx
    import torch
    from onnx import numpy_helper

    from edge_ai.utils.artifacts import sha256_file

    if sha256_file(workspace / checkpoint["path"]) != checkpoint["sha256"]:
        raise ValueError("native warm-start checkpoint changed")
    if sha256_file(workspace / original["path"]) != original["sha256"]:
        raise ValueError("native original float graph changed")
    warm = build_model(workspace, source)
    warm.load_state_dict(
        torch.load(workspace / checkpoint["path"], weights_only=True, map_location="cpu")
    )
    roundtrip = target.with_name("source_roundtrip.onnx")
    warm.export(roundtrip)
    if sha256_file(roundtrip) != source["sha256"]:
        raise ValueError("native warm start does not reproduce the published source")
    mixed = onnx.load(str(workspace / source["path"]))
    floating = onnx.load(str(workspace / original["path"]))
    nodes = {n.name: n for n in mixed.graph.node if n.op_type in ("Conv", "Gemm")}
    producers = {v: n for n in mixed.graph.node for v in n.output}
    arrays = {t.name: numpy_helper.to_array(t) for t in floating.graph.initializer}
    replacements, from_masters, from_frozen = {}, [], []
    for node in floating.graph.node:
        if node.op_type not in ("Conv", "Gemm"):
            continue
        partner = nodes.pop(node.name)
        if partner.op_type != node.op_type or len(partner.input) != len(node.input):
            raise ValueError("native warm-start weighted graph changed")
        for original_name, name in zip(node.input[1:], partner.input[1:]):
            if name in warm.constants:
                value = warm.constant(name).detach().cpu().numpy()
                from_frozen.append(original_name)
            else:
                dq = producers[name]
                if dq.op_type != "DequantizeLinear" or dq.input[0] not in warm.specs:
                    raise ValueError("native parameter lacks actual master")
                key = warm.specs[dq.input[0]][0]
                value = warm.masters[key].detach().cpu().numpy()
                from_masters.append(original_name)
            value = value.astype(arrays[original_name].dtype)
            if value.shape != arrays[original_name].shape:
                raise ValueError("native master parameter shape mismatch")
            if original_name in replacements and not np.array_equal(
                replacements[original_name], value
            ):
                raise ValueError("incompatible shared native parameter")
            replacements[original_name] = value
    if nodes:
        raise ValueError("native source contains unmatched weighted operations")
    for tensor in floating.graph.initializer:
        if tensor.name in replacements:
            tensor.CopyFrom(numpy_helper.from_array(replacements[tensor.name], tensor.name))
    onnx.checker.check_model(floating)
    with target.open("xb") as stream:
        stream.write(floating.SerializeToString())
    return floating, {
        "master_parameters": from_masters,
        "frozen_parameters": from_frozen,
        "method": "Original float operators, actual trained master weights/biases; "
        "FP32 prefix copied bit-for-bit. Old activation/weight grids removed. "
        "This float control is not the previous published QDQ model.",
    }


def predict_executor(executor, bank, *, gradient=False):
    import torch

    rows = []
    with torch.enable_grad() if gradient else torch.inference_mode():
        for i, row in enumerate(bank.rows):
            batch = bank.gather([i])
            if hashlib.sha256(batch.numpy().tobytes()).hexdigest() != row["input_sha256"]:
                raise ValueError("native inference input identity changed")
            logits = executor.forward(batch)[0].detach().cpu().reshape(-1).tolist()
            if len(logits) != 2 or not all(math.isfinite(x) for x in logits):
                raise ValueError("nonfinite native classifier output")
            free, occupied = (math.exp(x - max(logits)) for x in logits)
            rows.append(
                {
                    **row,
                    "logits": logits,
                    "argmax": int(logits[1] > logits[0]),
                    "free_score": free / (free + occupied),
                }
            )
            if (i + 1) % 1000 == 0:
                print("Native CPU inference", i + 1, "/", len(bank.rows), flush=True)
    return rows


def grid_digest(graph) -> str:
    import torch
    from esp_ppq.IR import QuantableOperation

    digest = hashlib.sha256()
    for op in graph.operations.values():
        if not isinstance(op, QuantableOperation):
            continue
        digest.update(op.name.encode())
        for cfg in op.config:
            digest.update(
                str(
                    (
                        cfg.num_of_bits,
                        cfg.quant_min,
                        cfg.quant_max,
                        cfg.policy.to_dict(),
                        cfg.rounding.name,
                        cfg.state.name,
                    )
                ).encode()
            )
            for value in (cfg.scale, cfg.offset):
                if value is not None:
                    digest.update(torch.as_tensor(value).cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def precision_inventory(graph, protected: list[str]) -> dict:
    from esp_ppq.IR import QuantableOperation

    conv = {}
    for op in graph.operations.values():
        if op.type not in ("Conv", "Gemm"):
            continue
        if not isinstance(op, QuantableOperation):
            raise ValueError("native weighted operation remains floating point")
        bits = [c.num_of_bits for c in (*op.input_quant_config[:2], *op.output_quant_config)]
        if any(b not in (8, 16) for b in bits):
            raise ValueError("unexpected native weighted precision")
        conv[op.name] = {"bits": bits, "platform": op.platform.name}
    for name in protected:
        if name not in conv or conv[name]["bits"] != [16, 16, 16]:
            raise ValueError("native prefix was not retained at INT16")
    return {
        "weighted_operations": conv,
        "platform_counts": dict(Counter(v["platform"] for v in conv.values())),
    }


def save_native(workspace, graph, directory, sample):
    from esp_ppq.api import export_ppq_graph
    from esp_ppq.core import TargetPlatform
    from esp_ppq.executor import TorchExecutor
    from esp_ppq.parser import NativeExporter

    directory.mkdir()
    NativeExporter().export(str(directory / "graph.native"), graph)
    expected = TorchExecutor(graph, device="cpu").forward(sample)[0]
    export_ppq_graph(
        graph,
        TargetPlatform.ESPDL_S3_INT8,
        str(directory / "model.espdl"),
        str(directory / "quantization.json"),
        values_for_test={
            "inputs": {next(iter(graph.inputs)): sample},
            "outputs": {next(iter(graph.outputs)): expected},
        },
    )
    if not (directory / "model.espdl").is_file():
        raise ValueError("native export did not create its model")
    write_json(
        directory / "identity.json",
        {
            "espdl": reference(workspace, directory / "model.espdl"),
            "simulator_graph": reference(workspace, directory / "graph.native"),
            "scope": "Vendor CPU simulation and export only; no firmware/board numerical proof.",
        },
    )
    return reference(workspace, directory / "model.espdl")
