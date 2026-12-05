"""Strict executable conditions and logical-time schedules with local hashed seeds."""

import hashlib
import json

from edge_ai.conditions.observations import ResolvedCondition
from edge_ai.conditions.spec import Condition
from edge_ai.utils.artifacts import validate_digest
from edge_ai.utils.serialization import from_dict, positive, to_dict


def parameter_value(kind: str, parameters: dict) -> float:
    if kind not in ("brightness", "gaussian_blur", "gaussian_noise"):
        raise ValueError(f"unsupported executable condition: {kind}")
    key = "factor" if kind == "brightness" else "sigma"
    if set(parameters) != {key}:
        raise ValueError(f"{kind} requires only the '{key}' parameter")
    value = parameters[key]
    positive(value, key, zero=True)
    if kind == "gaussian_blur" and value > 64:
        raise ValueError("CPU Gaussian blur sigma must be at most 64 pixels")
    return float(value)


def validate_conditions(conditions: tuple[Condition, ...], frame_rate: float | None) -> None:
    if frame_rate is not None:
        positive(frame_rate, "logical frame rate")
    for condition in conditions:
        from_dict(Condition, to_dict(condition))
        parameter_value(condition.kind, condition.parameters)
        if condition.schedule and frame_rate is None:
            raise ValueError("scheduled conditions require an explicit logical frame rate")
        for _, parameters in condition.schedule:
            parameter_value(condition.kind, parameters)


def resolve_conditions(conditions, frame_rate, run_seed, source_sha256, index):
    validate_conditions(conditions, frame_rate)
    validate_digest(source_sha256)
    for value, name in ((run_seed, "run seed"), (index, "input index")):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        positive(value, name, zero=True)
    time_s = index / frame_rate if frame_rate is not None else 0.0
    resolved = []
    for position, condition in enumerate(conditions):
        parameters = condition.parameters
        for timestamp, update in condition.schedule:
            if timestamp > time_s:
                break
            parameters = update
        identity = json.dumps([run_seed, condition.seed, position, source_sha256, index],
                              separators=(",", ":")).encode()
        seed = int.from_bytes(hashlib.sha256(identity).digest()[:16], "big")
        resolved.append(ResolvedCondition(condition.kind,
                                          parameter_value(condition.kind, parameters), seed))
    return time_s, tuple(resolved)
