"""Immutable condition and signal metadata, without image/runtime dependencies."""

from dataclasses import dataclass
from math import log
from typing import Literal

from edge_ai.utils.artifacts import validate_digest
from edge_ai.utils.serialization import nonempty, positive, safe_name, validate_types


@dataclass(frozen=True)
class ResolvedCondition:
    kind: Literal["brightness", "gaussian_blur", "gaussian_noise"]
    value: float
    seed: int

    def __post_init__(self):
        validate_types(self)
        positive(self.value, "condition strength", zero=True)
        positive(self.seed, "derived condition seed", zero=True)
        if self.seed >= 2**128:
            raise ValueError("condition seed must fit in 128 bits")
        if self.kind == "gaussian_blur" and self.value > 64:
            raise ValueError("CPU Gaussian blur sigma must be at most 64 pixels")


@dataclass(frozen=True)
class InputStats:
    mean: float
    std: float

    def __post_init__(self):
        validate_types(self)
        if not 0 <= self.mean <= 1 or not 0 <= self.std <= 0.5:
            raise ValueError("pixel statistics must describe RGB values in [0, 1]")


@dataclass(frozen=True)
class InputObservation:
    index: int
    logical_time_s: float
    conditions: tuple[ResolvedCondition, ...]
    tensor_sha256: str
    pixel_stats: InputStats
    numpy_version: str
    implementation: Literal["rgb_conditions_v1_pcg64_f32le"] = "rgb_conditions_v1_pcg64_f32le"

    def __post_init__(self):
        validate_types(self)
        positive(self.index, "observed input index", zero=True)
        positive(self.logical_time_s, "logical source time", zero=True)
        validate_digest(self.tensor_sha256)
        nonempty(self.numpy_version, "NumPy version")
        if type(self.conditions) is not tuple:
            raise ValueError("resolved conditions must be immutable")


@dataclass(frozen=True)
class ModelSignal:
    variant_id: str
    confidence: float
    entropy_nats: float
    classes: int

    def __post_init__(self):
        validate_types(self)
        safe_name(self.variant_id, "signal model")
        positive(self.classes, "class count")
        if not 0 <= self.confidence <= 1 or not 0 <= self.entropy_nats <= log(self.classes) + 1e-12:
            raise ValueError("invalid confidence or entropy")


@dataclass(frozen=True)
class AdequacySignals:
    models: tuple[ModelSignal, ...]
    disagreement: bool | None
    unavailable_reason: str | None

    def __post_init__(self):
        validate_types(self)
        if type(self.models) is not tuple or not self.models:
            raise ValueError("signals require immutable executed-model observations")
        if len({model.variant_id for model in self.models}) != len(self.models):
            raise ValueError("duplicate model signal")
        if (self.disagreement is None) != (self.unavailable_reason is not None):
            raise ValueError("unavailable disagreement requires an explicit reason")
        if self.unavailable_reason is not None:
            nonempty(self.unavailable_reason, "unavailable signal reason")
