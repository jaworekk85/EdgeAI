"""Label-free live controller contract and numerically stable classification scores."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Protocol

from edge_ai.conditions.observations import AdequacySignals, InputStats
from edge_ai.utils.serialization import positive, safe_name, validate_types


@dataclass(frozen=True)
class Scores:
    logits: tuple[float, ...]

    def __post_init__(self) -> None:
        validate_types(self)
        if type(self.logits) is not tuple or not self.logits:
            raise ValueError("classification requires nonempty finite logits")

    @property
    def prediction(self) -> int:
        return max(range(len(self.logits)), key=self.logits.__getitem__)

    @property
    def confidence(self) -> float:
        maximum = max(self.logits)
        return 1 / sum(exp(value - maximum) for value in self.logits)


@dataclass(frozen=True)
class Context:
    index: int
    previous_variant: str | None = None
    scout_confidence: float | None = None
    input_statistics: InputStats | None = None

    def __post_init__(self) -> None:
        validate_types(self)
        positive(self.index, "input index", zero=True)
        if self.previous_variant is not None:
            safe_name(self.previous_variant, "previous variant")
        if self.scout_confidence is not None and not 0 <= self.scout_confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")


@dataclass(frozen=True)
class Action:
    variant_id: str
    final: bool = True

    def __post_init__(self) -> None:
        validate_types(self)
        safe_name(self.variant_id, "selected variant")


@dataclass(frozen=True)
class Feedback:
    index: int
    variant_id: str
    prediction: int
    confidence: float
    adequacy: AdequacySignals | None = None

    def __post_init__(self) -> None:
        validate_types(self)
        positive(self.index, "feedback input", zero=True)
        safe_name(self.variant_id, "feedback variant")
        positive(self.prediction, "prediction", zero=True)
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")


class Controller(Protocol):
    def select(self, context: Context) -> Action: ...

    def update(self, feedback: Feedback) -> None: ...
