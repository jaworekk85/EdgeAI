"""One fixed-grid numeric-distillation QAT attempt; TRAIN only, VAL-only choice."""

from __future__ import annotations

import argparse
import contextlib
import shutil
from pathlib import Path

from applications.camera_pv.improvement import finish, read_document, reference, reserve
from applications.camera_pv.segmentation import SegmentationSpec
from applications.camera_pv.segmentation_pilot import predict
from applications.camera_pv.segmentation_quality import aggregate, metrics
from applications.camera_pv.train import write_json
from applications.camera_pv.yolo_precision import (
    graph_inventory,
    init,
    tensor_from_bgr,
    tool_environment,
)
from applications.camera_pv.yolo_precision_eval import Predictor, reference_masks
from edge_ai.utils.provenance import capture_provenance


def score(w, p, backend):
    import cv2

    rows = []
    for t in p["validation"]:
        image = cv2.imread(str(w / t["image"]["path"]))
        gt = reference_masks(w / t["label"]["path"])
        pred = predict(backend, image, (0, 0, 320, 320), (320, 320), 0, SegmentationSpec())
        rows.append(metrics(gt, pred, (320, 320)))
    summary = aggregate(rows)
    for m in summary.values():
        m["f1"] = 2 * m["tp"] / (2 * m["tp"] + m["fp"] + m["fn"])
    return summary


def run(w, protocol, native, validation):
    init(w)
    import cv2
    import torch

    tool_environment(w)
    from esp_ppq.api import export_ppq_graph, get_target_platform
    from esp_ppq.parser import NativeExporter

    from applications.camera_pv.esp32_bias_repair import check_bias_fit
    from applications.camera_pv.esp32_native_model import grid_digest

    p, _ = read_document(w, protocol, "protocol.json")
    model, _ = read_document(w, native, "model.json")
    val, _ = read_document(w, validation, "report.json")
    key = f"int{model['bits']}"
    if not val["results"][key]["qat_triggered"]:
        raise ValueError("QAT not needed by frozen VAL rule")
    if any(t["role"] != "train" for t in p["calibration"]):
        raise ValueError("QAT TRAIN leakage")
    out = reserve(w, f"camera_pv_yolo_{key}_qat", False)
    code = out / "qat.py"
    shutil.copyfile(Path(__file__), code)
    write_json(
        out / "protocol.json",
        {
            "source": reference(w, native / "model.json"),
            "data": reference(w, protocol / "protocol.json"),
            "validation": reference(w, validation / "report.json"),
            "epochs": 3,
            "learning_rate": 1e-6,
            "gradient_accumulation": 8,
            "seed": 7,
            "training": (
                "Frozen native grids, normalized raw-output MSE to FP32 teacher, "
                "all learned weighted parameters"
            ),
            "code": reference(w, code),
            "provenance": capture_provenance(w),
        },
    )
    backend = Predictor(w, protocol, native)
    teacher = Predictor(w, protocol)
    names = [
        p["raw_output_names"][k] for k in ("regression", "scores", "coefficients", "prototypes")
    ]
    teacher_cache = []
    for t in p["calibration"]:
        batch = tensor_from_bgr(cv2.imread(str(w / t["image"]["path"])))
        outputs = [
            torch.from_numpy(a) for a in teacher.session.run(names, {"images": batch.numpy()})
        ]
        teacher_cache.append((batch, outputs))
    variables = {
        v.name: v
        for op in backend.graph.operations.values()
        if op.type in ("Conv", "Gemm", "ConvTranspose")
        for v in op.inputs[1:]
        if v.is_parameter and v.value.is_floating_point()
    }
    for v in variables.values():
        v.value = v.value.detach().clone().requires_grad_(True)
    # Rebuild executor after replacing parameter leaves.
    from esp_ppq.executor import TorchExecutor

    backend.executor = TorchExecutor(backend.graph, device="cpu")
    params = [v.value for v in variables.values()]
    optimizer = torch.optim.AdamW(params, lr=1e-6, weight_decay=0)
    grids = grid_digest(backend.graph)

    def loss_for(batch, targets):
        predicted = backend.executor.forward_with_gradient(batch, output_names=names)
        losses = [
            ((a - b) / (b.std().detach().clamp_min(1))).square().mean()
            for a, b in zip(predicted, targets)
        ]
        return losses[0] + 4 * losses[1] + losses[2] + losses[3]

    probe_loss = loss_for(*teacher_cache[0])
    probe_loss.backward()
    if not torch.isfinite(probe_loss) or any(
        t.grad is None or not torch.isfinite(t.grad).all() for t in params
    ):
        write_json(
            out / "gradient_failure.json",
            {"connected": sum(t.grad is not None for t in params), "total": len(params)},
        )
        raise ValueError("native QAT gradients unavailable; diagnose before changing weights")
    optimizer.zero_grad(set_to_none=True)
    history = [
        {
            "epoch": 0,
            "metrics": val["results"][key]["summary"],
            "source": reference(w, native / "model.json"),
        }
    ]
    best = (history[0]["metrics"]["mask"]["f1"], history[0]["metrics"]["mask"]["recall"])
    selected = native
    generator = torch.Generator().manual_seed(7)
    for epoch in range(1, 4):
        order = torch.randperm(len(teacher_cache), generator=generator).tolist()
        losses = []
        for start in range(0, len(order), 8):
            optimizer.zero_grad(set_to_none=True)
            ids = order[start : start + 8]
            for i in ids:
                loss = loss_for(*teacher_cache[i])
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite QAT distillation")
                (loss / len(ids)).backward()
                losses.append(float(loss.detach()))
            if any(t.grad is None or not torch.isfinite(t.grad).all() for t in params):
                raise ValueError("invalid QAT gradients")
            optimizer.step()
        if grid_digest(backend.graph) != grids:
            raise ValueError("QAT changed frozen grids")
        check_bias_fit(backend.graph)
        result = score(w, p, backend)
        folder = out / f"epoch_{epoch:03d}"
        folder.mkdir()
        NativeExporter().export(str(folder / "graph.native"), backend.graph)
        with torch.inference_mode():
            expected = backend.executor.forward(teacher_cache[0][0])
        with (folder / "export.log").open("x", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                export_ppq_graph(
                    backend.graph,
                    get_target_platform("esp32s3", quant_type="w8a8"),
                    str(folder / "model.espdl"),
                    str(folder / "quantization.json"),
                    values_for_test={
                        "inputs": {next(iter(backend.graph.inputs)): teacher_cache[0][0]},
                        "outputs": dict(zip(backend.graph.outputs, expected)),
                    },
                )
        graph_inventory(backend.graph, model["bits"])
        write_json(
            folder / "model.json",
            {
                "bits": model["bits"],
                "native": reference(w, folder / "graph.native"),
                "espdl": reference(w, folder / "model.espdl"),
                "bytes": (folder / "model.espdl").stat().st_size,
                "trained": True,
                "epoch": epoch,
                "grid_digest": grids,
                "validation": result,
            },
        )
        with (folder / "optimizer.pt").open("xb") as stream:
            torch.save(
                {"optimizer": optimizer.state_dict(), "generator": generator.get_state()}, stream
            )
        finish(folder, tuple(f.name for f in folder.iterdir() if f.is_file()))
        history.append(
            {
                "epoch": epoch,
                "metrics": result,
                "loss": sum(losses) / len(losses),
                "source": reference(w, folder / "model.json"),
            }
        )
        candidate = (result["mask"]["f1"], result["mask"]["recall"])
        if candidate > best:
            best = candidate
            selected = folder
        print("QAT", epoch, "mask", result["mask"], flush=True)
    chosen, _ = read_document(w, selected, "model.json")
    check = Predictor(w, protocol, selected)
    verified = score(w, p, check)
    target = next(
        h["metrics"] for h in history if h["source"] == reference(w, selected / "model.json")
    )
    if verified != target:
        raise ValueError("QAT reload changed VAL metrics")
    write_json(
        out / "selection.json",
        {
            "model": reference(w, selected / "model.json"),
            "history": history,
            "trained": chosen["trained"],
            "selection": "VAL mask F1, recall tie-break; original PTQ eligible",
            "test_loaded": False,
            "energy_j": None,
            "energy_estimate_j": None,
        },
    )
    finish(out, ("protocol.json", "selection.json", "qat.py"))
    print("QAT_SELECTED", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "native", "validation"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    run(Path.cwd().resolve(), a.protocol, a.native, a.validation)
