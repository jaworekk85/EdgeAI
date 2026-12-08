"""Causal delivery/freshness replay; truth is used only at supplied frame timestamps."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Literal

from applications.camera_pv.energy_sim import ScheduleSpec
from applications.camera_pv.metrics import occupancy_metrics
from edge_ai.utils.serialization import positive, validate_types

Occupancy = Literal[0, 1] | None


@dataclass(frozen=True)
class PredictionFrame:
    time_s: float
    predictions: tuple[Occupancy, ...]
    source_id: str

    def __post_init__(self):
        validate_types(self)
        positive(self.time_s, "prediction time", zero=True)
        if not self.source_id or not self.predictions:
            raise ValueError("prediction requires source identity and slot values")


@dataclass(frozen=True)
class EvaluationFrame:
    time_s: float
    labels: tuple[Occupancy, ...]

    def __post_init__(self):
        validate_types(self)
        positive(self.time_s, "evaluation time", zero=True)
        if not self.labels:
            raise ValueError("evaluation requires explicit slot labels")


def replay(
    cycles: list[dict],
    predictions: list[PredictionFrame],
    truth: list[EvaluationFrame],
    schedule: ScheduleSpec,
    horizon_s: int,
    slots: int,
) -> dict:
    positive(horizon_s, "replay horizon")
    positive(slots, "replay slots")
    for frames, attribute in ((predictions, "predictions"), (truth, "labels")):
        times = [f.time_s for f in frames]
        if (
            times != sorted(set(times))
            or any(not 0 <= t < horizon_s for t in times)
            or any(len(getattr(f, attribute)) != slots for f in frames)
        ):
            raise ValueError("replay requires ordered unique in-horizon frames with matching slots")
    times = [c["time_s"] for c in cycles]
    if times != sorted(set(times)) or any(not 0 <= t < horizon_s for t in times):
        raise ValueError("cycles require ordered unique in-horizon times")
    source_times = [f.time_s for f in predictions]
    deliveries, missing, repeated = [], 0, 0
    last_source = None
    for cycle in cycles:
        if not cycle["completed"]:
            continue
        at_s = cycle["time_s"]
        index = bisect_right(source_times, at_s) - 1
        if index < 0 or at_s - source_times[index] > schedule.max_source_age_s:
            missing += 1
            continue
        frame = predictions[index]
        repeated += frame.source_id == last_source
        deliveries.append(
            {
                "time_s": at_s,
                "source_time_s": frame.time_s,
                "source_id": frame.source_id,
                "predictions": frame.predictions,
            }
        )
        last_source = frame.source_id
    known_seconds, age_integral = 0.0, 0.0
    for index, delivery in enumerate(deliveries):
        begin = delivery["time_s"]
        end = min(
            deliveries[index + 1]["time_s"] if index + 1 < len(deliveries) else horizon_s,
            delivery["source_time_s"] + schedule.status_ttl_s,
        )
        if end > begin:
            known = sum(p is not None for p in delivery["predictions"])
            known_seconds += known * (end - begin)
            age_integral += (
                known
                * (
                    (end - delivery["source_time_s"]) ** 2
                    - (begin - delivery["source_time_s"]) ** 2
                )
                / 2
            )
    labels, outputs = [], []
    unknown, unlabeled, scored = 0, 0, []
    delivery_times = [d["time_s"] for d in deliveries]
    for frame in truth:
        index = bisect_right(delivery_times, frame.time_s) - 1
        delivery = deliveries[index] if index >= 0 else None
        current = (
            delivery["predictions"]
            if delivery is not None
            and (frame.time_s - delivery["source_time_s"] <= schedule.status_ttl_s)
            else (None,) * slots
        )
        for label, prediction in zip(frame.labels, current):
            if label is None:
                unlabeled += 1
            elif prediction is None:
                unknown += 1
            else:
                labels.append(label)
                outputs.append(prediction)
        scored.append({"time_s": frame.time_s, "published_predictions": current})
    count = len(labels) + unknown
    return {
        "deliveries": deliveries,
        "sampled_statuses": scored,
        "summary": {
            "successful_cycles_without_dataset_frame": missing,
            "deliveries": len(deliveries),
            "repeated_source_deliveries": repeated,
            "unique_delivered_sources": len({d["source_id"] for d in deliveries}),
            "fresh_slot_time_fraction": known_seconds / (horizon_s * slots),
            "mean_source_age_when_fresh_s": age_integral / known_seconds if known_seconds else None,
            "labeled_frame_slots": count,
            "unknown_at_labeled_frame_slots": unknown,
            "sampled_prediction_coverage": len(labels) / count if count else None,
            "unlabeled_frame_slots": unlabeled,
            "conditional_occupancy_metrics": occupancy_metrics(labels, outputs) if labels else None,
            "quality_scope": "only supplied labeled frame timestamps; no truth interpolation. "
            "Freshness uses original source age, not delivery age; no night perception evidence.",
        },
    }
