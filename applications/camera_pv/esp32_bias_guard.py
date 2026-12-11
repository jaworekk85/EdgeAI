"""Deterministic native-grid range repair derived from parameters, never labels."""

from __future__ import annotations

import hashlib
import math


def required_factor(minimum: float, maximum: float, scale: float, low: int, high: int) -> int:
    """Smallest power-of-two enlargement encompassing unrounded master values."""
    if (
        not all(math.isfinite(v) for v in (minimum, maximum, scale))
        or minimum > maximum
        or scale <= 0
        or low >= 0
        or high <= 0
    ):
        raise ValueError("invalid bias range or scale")
    ratio = max(1.0, minimum / (low * scale), maximum / (high * scale))
    exponent = max(0, math.ceil(math.log2(ratio)))
    return 2**exponent


def parameters_digest(graph) -> str:
    digest = hashlib.sha256()
    for name, var in sorted(graph.variables.items()):
        if var.is_parameter:
            value = var.value.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def configuration_snapshot(graph) -> dict:
    result = {}
    for op in graph.operations.values():
        if not hasattr(op, "config"):
            continue
        for side, configs in (("input", op.input_quant_config), ("output", op.output_quant_config)):
            for i, cfg in enumerate(configs):
                result[f"{op.name}:{side}:{i}"] = {
                    "scale": None if cfg.scale is None else cfg.scale.detach().cpu().tolist(),
                    "offset": None if cfg.offset is None else cfg.offset.detach().cpu().tolist(),
                    "bits": cfg.num_of_bits,
                    "limits": [cfg.quant_min, cfg.quant_max],
                    "policy": cfg.policy.to_dict(),
                    "rounding": cfg.rounding.name,
                    "state": cfg.state.name,
                }
    return result


def guard_bias_ranges(graph) -> dict:
    import torch

    before_parameters = parameters_digest(graph)
    before = configuration_snapshot(graph)
    weighted = [
        op
        for op in graph.operations.values()
        if op.type in ("Conv", "Gemm") and len(op.inputs) == 3
    ]
    repairs = []
    for _ in range(len(weighted) + 1):
        changed = False
        for op in weighted:
            ci, cw, cb = op.input_quant_config[:3]
            if any(
                c.scale is None or c.scale.numel() != 1 or bool(torch.any(c.offset != 0))
                for c in (ci, cw, cb)
            ):
                raise ValueError("bias guard requires scalar symmetric native grids")
            if not torch.equal(cb.scale, ci.scale * cw.scale):
                raise ValueError("native bias scale is not input scale times weight scale")
            value = op.inputs[2].value.detach()
            factor = required_factor(
                float(value.min()), float(value.max()), float(cb.scale), cb.quant_min, cb.quant_max
            )
            if factor > 1:
                root = ci.dominated_by
                old = float(root.scale)
                root.scale = root.scale * factor
                repairs.append(
                    {
                        "operation": op.name,
                        "parameter": op.inputs[2].name,
                        "bias_minimum": float(value.min()),
                        "bias_maximum": float(value.max()),
                        "factor": factor,
                        "input_scale_before": old,
                        "input_scale_after": float(root.scale),
                    }
                )
                changed = True
                # Shared activation roots can feed several weighted operations.
                # Refresh every dependent bias product, including non-offending consumers.
                for other in weighted:
                    ai, aw, ab = other.input_quant_config[:3]
                    ab.dominated_by.scale = (ai.scale * aw.scale).detach().clone()
        if not changed:
            break
    else:
        raise ValueError("native bias range guard did not converge")
    after = configuration_snapshot(graph)
    changes = {}
    for key in before:
        if {k: v for k, v in before[key].items() if k != "scale"} != {
            k: v for k, v in after[key].items() if k != "scale"
        }:
            raise ValueError("bias guard changed a policy, state or zero point")
        if before[key]["scale"] != after[key]["scale"]:
            old, new = before[key]["scale"], after[key]["scale"]
            if not isinstance(old, (float, int)) or not isinstance(new, (float, int)):
                raise ValueError("bias guard changed a non-scalar grid")
            ratio = new / old
            if ratio < 1 or math.frexp(ratio)[0] != 0.5:
                raise ValueError("bias guard changed scales by a non-power-of-two factor")
            changes[key] = {"before": old, "after": new}
    for op in weighted:
        cfg = op.input_quant_config[2]
        value = op.inputs[2].value.detach()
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
            raise ValueError("bias remains outside the repaired range")
    if parameters_digest(graph) != before_parameters:
        raise ValueError("bias guard changed trained parameters")
    return {
        "repairs": repairs,
        "changed_configurations": changes,
        "parameter_sha256": before_parameters,
        "weights_unchanged": True,
        "all_weighted_biases_representable": True,
        "method": "Monotone power-of-two input-scale enlargement from master bias bounds; "
        "refresh all coupled bias products, preserving policies/widths/zero points/weights. "
        "No labels, predictions, calibration or test data determine the correction.",
    }
