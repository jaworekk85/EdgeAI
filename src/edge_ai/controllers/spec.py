"""Explicit adaptive catalog and policies, independent of inference libraries."""

from dataclasses import dataclass
from typing import Literal

from edge_ai.models.variant import ModelVariant
from edge_ai.utils.artifacts import ArtifactIdentity
from edge_ai.utils.serialization import safe_name, validate_types


@dataclass(frozen=True)
class VariantBinding:
    model: ModelVariant
    artifact: ArtifactIdentity | None = None

    def __post_init__(self) -> None:
        validate_types(self)
        if self.model.runtime not in ("mock", "pytorch", "onnxruntime"):
            raise ValueError("adaptive CPU catalog requires a supported CPU/mock backend")
        if self.model.compression.method != "none" or self.model.precision != "fp32":
            raise ValueError("initial adaptive catalog supports original FP32 variants only")
        if self.model.compression.details is not None:
            raise ValueError("adaptive FP32 catalog cannot contain transformed lineage")
        if self.model.runtime != "mock" and self.artifact is None:
            raise ValueError("real adaptive variants require artifact identity")
        if self.artifact is not None:
            expected = {"pytorch": "checkpoint", "onnxruntime": "onnx"}
            if self.artifact.checkpoint_sha256 != self.model.weights_digest or (
                self.model.runtime in expected
                and self.artifact.role != expected[self.model.runtime]
            ):
                raise ValueError("adaptive artifact differs from model identity/runtime")


@dataclass(frozen=True)
class AdaptiveSpec:
    catalog: tuple[VariantBinding, ...]
    small_id: str
    large_id: str
    policy: Literal["static", "threshold"]
    residency: Literal["all", "one"]
    static_id: str | None = None
    threshold: float = 0.8

    def __post_init__(self) -> None:
        validate_types(self)
        identifiers = [item.model.id for item in self.catalog]
        if len(identifiers) < 2 or len(set(identifiers)) != len(identifiers):
            raise ValueError("adaptive catalog requires at least two unique variants")
        for value in (self.small_id, self.large_id):
            safe_name(value, "adaptive variant id")
            if value not in identifiers:
                raise ValueError("controller variant is absent from catalog")
        if self.small_id == self.large_id:
            raise ValueError("scout and fallback must be distinct variants")
        if self.policy == "static":
            if self.static_id not in identifiers:
                raise ValueError("static controller requires a catalog variant")
        elif self.static_id is not None:
            raise ValueError("threshold controller does not use static_id")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")
        first = self.catalog[0].model
        if any((item.model.runtime, item.model.resolution, item.model.task) != (
            first.runtime, first.resolution, first.task,
        ) for item in self.catalog):
            raise ValueError("adaptive catalog requires matching runtime, resolution and task")

    @property
    def name(self) -> str:
        return f"{self.policy}-{self.static_id or 'cascade'}-{self.residency}"
