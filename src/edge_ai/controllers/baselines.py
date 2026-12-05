"""Static and current-input confidence policies. Oracle analysis is offline only."""

from dataclasses import dataclass

from edge_ai.controllers.base import Action, Context, Feedback
from edge_ai.controllers.spec import AdaptiveSpec
from edge_ai.utils.serialization import validate_types


@dataclass
class StaticController:
    variant_id: str

    def __post_init__(self) -> None:
        validate_types(self)
        Action(self.variant_id)

    def select(self, context: Context) -> Action:
        return Action(self.variant_id)

    def update(self, feedback: Feedback) -> None:
        pass


@dataclass
class ThresholdController:
    small_id: str
    large_id: str
    threshold: float

    def __post_init__(self) -> None:
        validate_types(self)
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")
        Action(self.small_id)
        Action(self.large_id)
        if self.small_id == self.large_id:
            raise ValueError("scout and fallback must differ")

    def select(self, context: Context) -> Action:
        if context.scout_confidence is None:
            return Action(self.small_id, final=False)
        return Action(
            self.small_id if context.scout_confidence >= self.threshold else self.large_id,
        )

    def update(self, feedback: Feedback) -> None:
        pass


def configured_controller(spec: AdaptiveSpec) -> StaticController | ThresholdController:
    """Two explicit concrete policies; no registration or class-name loading."""
    if spec.policy == "static":
        return StaticController(spec.static_id)
    return ThresholdController(spec.small_id, spec.large_id, spec.threshold)
