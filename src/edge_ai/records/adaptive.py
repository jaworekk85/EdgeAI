"""Auditable adaptive stages; summaries are reconstructed from actual execution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from edge_ai.conditions.observations import AdequacySignals, InputObservation
from edge_ai.controllers.base import Action, Context, Scores
from edge_ai.controllers.baselines import configured_controller
from edge_ai.datasets.manifest import DatasetManifest
from edge_ai.power.trace import EnergyResult, PowerTrace, energy_from_trace
from edge_ai.utils.artifacts import validate_digest
from edge_ai.utils.serialization import from_dict, positive, safe_name


@dataclass(frozen=True)
class Stage:
    kind: Literal["input", "select", "load", "release", "prepare", "warmup",
                  "infer", "output", "signals", "feedback"]
    start_s: float
    end_s: float
    residents: tuple[str, ...]
    variant_id: str | None = None
    action: Action | None = None
    scores: Scores | None = None
    warmup_iterations: int | None = None

    def __post_init__(self) -> None:
        # Child objects contain immutable tuples and already validate themselves.
        # Reconstructing the entire logits tree at every nesting level is quadratic
        # in validation depth; deserialize children once and check this layer here.
        kinds = ("input", "select", "load", "release", "prepare", "warmup",
                 "infer", "output", "signals", "feedback")
        if self.kind not in kinds or type(self.kind) is not str:
            raise ValueError("unknown adaptive stage kind")
        if type(self.residents) is not tuple or any(type(v) is not str for v in self.residents):
            raise ValueError("residents must be an immutable tuple of variant IDs")
        if self.variant_id is not None and type(self.variant_id) is not str:
            raise ValueError("stage variant must be a string")
        if self.action is not None and type(self.action) is not Action:
            raise ValueError("selection requires a typed action")
        if self.scores is not None and type(self.scores) is not Scores:
            raise ValueError("output requires typed immutable scores")
        positive(self.start_s, "stage start", zero=True)
        positive(self.end_s, "stage end", zero=True)
        if self.end_s < self.start_s:
            raise ValueError("stage duration must be nonnegative")
        for value in self.residents:
            safe_name(value, "resident variant")
        if len(set(self.residents)) != len(self.residents):
            raise ValueError("duplicate resident variant")
        if self.variant_id is not None:
            safe_name(self.variant_id, "stage variant")
        if (self.kind == "select") != (self.action is not None):
            raise ValueError("selection stages require their action exclusively")
        if self.action is not None and self.variant_id != self.action.variant_id:
            raise ValueError("selection action differs from stage variant")
        if (self.kind == "output") != (self.scores is not None):
            raise ValueError("only materialized output stages carry scores")
        if (self.kind == "warmup") != (self.warmup_iterations is not None):
            raise ValueError("warmup stage requires its iteration count exclusively")
        if self.warmup_iterations is not None:
            if type(self.warmup_iterations) is not int:
                raise ValueError("warmup count must be an integer")
            positive(self.warmup_iterations, "warmup count", zero=True)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class Frame:
    index: int
    sample_sha256: str
    label: int
    final_variant: str
    start_s: float
    end_s: float
    stages: tuple[Stage, ...]
    observation: InputObservation | None = None
    signals: AdequacySignals | None = None

    def __post_init__(self) -> None:
        if type(self.index) is not int or type(self.label) is not int:
            raise ValueError("frame index and label must be integers")
        if type(self.sample_sha256) is not str or type(self.final_variant) is not str:
            raise ValueError("frame identities must be strings")
        if type(self.stages) is not tuple or any(type(s) is not Stage for s in self.stages):
            raise ValueError("frame requires an immutable tuple of typed stages")
        if self.observation is not None and type(self.observation) is not InputObservation:
            raise ValueError("frame requires typed input observations")
        if self.signals is not None and type(self.signals) is not AdequacySignals:
            raise ValueError("frame requires typed adequacy signals")
        if (self.observation is None) != (self.signals is None):
            raise ValueError("observed frames require both input and signal metadata")
        positive(self.index, "frame index", zero=True)
        positive(self.label, "evaluation label", zero=True)
        validate_digest(self.sample_sha256)
        safe_name(self.final_variant, "final variant")
        positive(self.start_s, "frame start", zero=True)
        positive(self.end_s, "frame end", zero=True)
        if self.end_s <= self.start_s or not self.stages:
            raise ValueError("frame needs positive duration and execution stages")

    @property
    def output(self) -> Scores:
        return [stage.scores for stage in self.stages if stage.kind == "output"][-1]

    @property
    def inferences(self) -> tuple[Stage, ...]:
        return tuple(stage for stage in self.stages if stage.kind == "infer")


@dataclass(frozen=True)
class AdaptiveTrace:
    startup: tuple[Stage, ...]
    frames: tuple[Frame, ...]
    shutdown: tuple[Stage, ...]
    cold_power: PowerTrace
    cold_energy: EnergyResult

    def __post_init__(self) -> None:
        parts = ((self.startup, Stage), (self.frames, Frame), (self.shutdown, Stage))
        for value, expected in parts:
            if type(value) is not tuple or any(type(item) is not expected for item in value):
                raise ValueError("adaptive trace requires immutable typed stage/frame tuples")
        if type(self.cold_power) is not PowerTrace or type(self.cold_energy) is not EnergyResult:
            raise ValueError("adaptive cold window requires typed power and energy evidence")
        if not self.frames or not self.startup or not self.shutdown:
            raise ValueError("adaptive trace needs startup, frames and shutdown")

    @property
    def stages(self) -> tuple[Stage, ...]:
        return self.startup + tuple(s for f in self.frames for s in f.stages) + self.shutdown

    def summary(self) -> dict:
        return {
            "frames": len(self.frames),
            "inference_calls": sum(len(f.inferences) for f in self.frames),
            "loads": sum(s.kind == "load" for s in self.stages),
            "active_loads": sum(s.kind == "load" for f in self.frames for s in f.stages),
            "warmup_calls": sum(s.warmup_iterations or 0 for s in self.stages),
            "cold_elapsed_s": self.cold_energy.window_end_s - self.cold_energy.window_start_s,
            "cold_energy_estimate_j": self.cold_energy.energy_estimate_j,
            "active_load_release_warmup_s": sum(
                s.duration_s for f in self.frames for s in f.stages
                if s.kind in ("load", "release", "warmup")
            ),
            "active_stage_seconds": {
                kind: sum(s.duration_s for f in self.frames for s in f.stages if s.kind == kind)
                for kind in ("input", "select", "load", "release", "prepare", "warmup",
                             "infer", "output", "signals", "feedback")
            },
            "final_variant_counts": {
                key: sum(f.final_variant == key for f in self.frames)
                for key in sorted({f.final_variant for f in self.frames})
            },
            "inference_variant_counts": {
                key: sum(s.variant_id == key for f in self.frames for s in f.inferences)
                for key in sorted({s.variant_id for f in self.frames for s in f.inferences})
            },
            "maximum_residents": max(len(s.residents) for s in self.stages),
        }


def validate_adaptive(record) -> None:
    config, trace = record.config, record.adaptive
    spec = config.adaptive
    if spec is None or trace is None:
        raise ValueError("schema 5 requires adaptive configuration and raw execution trace")
    manifest = from_dict(DatasetManifest, record.dataset_manifest)
    expected_count = config.protocol.iterations * config.protocol.repetitions
    if len(trace.frames) != expected_count or config.protocol.iterations != len(manifest.samples):
        raise ValueError("adaptive stream must contain complete ordered manifest passes")
    if any(len(t.starts_s) != expected_count for t in (record.timings, record.end_to_end_timings)):
        raise ValueError("adaptive aggregate traces must match the input count")
    if (record.timings.measured, record.timings.clock) != (
        record.end_to_end_timings.measured, record.end_to_end_timings.clock,
    ):
        raise ValueError("adaptive model and end-to-end timing provenance differs")
    identifiers = {item.model.id for item in spec.catalog}
    residents, warmed = set(), set()
    previous_end = -1.0
    previous_stage = None
    for stage in trace.stages:
        if stage.start_s + 1e-12 < previous_end:
            raise ValueError("adaptive stages overlap or are out of order")
        previous_end = stage.end_s
        key = stage.variant_id
        if key is not None and key not in identifiers:
            raise ValueError("unknown variant in adaptive stage")
        if stage.kind == "load":
            if key is None or key in residents:
                raise ValueError("load requires a nonresident catalog variant")
            residents.add(key)
        elif stage.kind == "release":
            if key not in residents:
                raise ValueError("release requires a resident variant")
            residents.remove(key)
            warmed.discard(key)
        elif stage.kind in ("prepare", "warmup", "infer", "output"):
            if key not in residents:
                raise ValueError("execution requires a resident variant")
            if stage.kind == "warmup":
                if stage.warmup_iterations != config.protocol.warmup_iterations or (
                    previous_stage is None or previous_stage.kind != "prepare"
                    or previous_stage.variant_id != key
                ):
                    raise ValueError("warmup iterations differ from protocol")
                warmed.add(key)
            if stage.kind == "infer" and (key not in warmed or stage.duration_s <= 0):
                raise ValueError("inference requires completed warmup and positive duration")
        if set(stage.residents) != residents or (spec.residency == "one" and len(residents) > 1):
            raise ValueError("recorded model residency differs from lifecycle events")
        previous_stage = stage
    if residents:
        raise ValueError("adaptive shutdown must release every loaded model")
    if any(s.kind not in ("input", "load", "prepare", "warmup") for s in trace.startup):
        raise ValueError("startup cannot contain measured inference or live decisions")
    if any(s.kind != "release" for s in trace.shutdown):
        raise ValueError("shutdown may only release models")
    initial = spec.static_id if spec.policy == "static" else spec.small_id
    expected_loaded = identifiers if spec.residency == "all" else {initial}
    if set(trace.startup[-1].residents) != expected_loaded:
        raise ValueError("startup residency differs from configured loading strategy")
    if spec.residency == "all" and any(
        s.kind in ("load", "release", "warmup") for f in trace.frames for s in f.stages
    ):
        raise ValueError("all-resident replay must keep its catalog loaded and warmed")
    previous_variant = None
    previous_frame_end = trace.startup[-1].end_s
    policy = configured_controller(spec)
    for index, frame in enumerate(trace.frames):
        sample = manifest.samples[index % len(manifest.samples)]
        if (frame.index, frame.sample_sha256, frame.label) != (index, sample.sha256, sample.label):
            raise ValueError("frame order, identity or evaluation label differs from manifest")
        if record.schema_version == 6:
            from edge_ai.records.conditions import validate_frame_conditions

            validate_frame_conditions(record, frame)
        elif frame.observation is not None or any(s.kind == "signals" for s in frame.stages):
            raise ValueError("condition observations and signals require schema version 6")
        if frame.start_s < previous_frame_end or frame.end_s < frame.stages[-1].end_s:
            raise ValueError("invalid frame timing boundaries")
        previous_frame_end = frame.end_s
        if frame.stages[0].kind != "input" or frame.stages[0].start_s < frame.start_s:
            raise ValueError("frame must charge input preparation")
        if frame.stages[-1].kind != "feedback":
            raise ValueError("frame must charge controller feedback")
        if sum(s.kind == "input" for s in frame.stages) != 1 or sum(
            s.kind == "feedback" for s in frame.stages
        ) != 1 or frame.stages[-1].variant_id != frame.final_variant:
            raise ValueError("each frame needs exactly one input and final feedback")
        outputs = [s for s in frame.stages if s.kind == "output"]
        selections = [s.action for s in frame.stages if s.kind == "select"]
        input_stats = frame.observation.pixel_stats if frame.observation else None
        first = policy.select(Context(index, previous_variant, input_statistics=input_stats))
        expected_selections, expected_inferences = [first], [first.variant_id]
        if not first.final:
            if not outputs:
                raise ValueError("threshold decision requires current-input scout output")
            second = policy.select(Context(index, previous_variant, outputs[0].scores.confidence,
                                           input_stats))
            expected_selections.append(second)
            if second.variant_id != first.variant_id:
                expected_inferences.append(second.variant_id)
        if selections != expected_selections or [s.variant_id for s in frame.inferences] != (
            expected_inferences
        ) or [s.variant_id for s in outputs] != expected_inferences:
            raise ValueError("executed path differs from configured controller decisions")
        if frame.final_variant != expected_selections[-1].variant_id:
            raise ValueError("final variant differs from selected action")
        decisions = [i for i, s in enumerate(frame.stages) if s.kind == "select"]
        inferences = [i for i, s in enumerate(frame.stages) if s.kind == "infer"]
        if decisions[0] >= inferences[0] or (len(decisions) == 2 and (
            decisions[1] <= inferences[0] + 1
            or (len(inferences) == 2 and decisions[1] >= inferences[1])
        )):
            raise ValueError("selection must precede execution and follow its current scout")
        for position, stage in enumerate(frame.stages):
            if stage.kind == "infer":
                if position == 0 or position + 1 >= len(frame.stages) or (
                    frame.stages[position - 1].kind != "prepare"
                    or frame.stages[position + 1].kind != "output"
                    or frame.stages[position - 1].variant_id != stage.variant_id
                    or frame.stages[position + 1].variant_id != stage.variant_id
                ):
                    raise ValueError("inference requires charged preparation and materialization")
        if any(frame.label >= len(s.scores.logits) for s in outputs):
            raise ValueError("evaluation label is outside model output classes")
        model_start = frame.inferences[0].start_s
        model_duration = sum(s.duration_s for s in frame.inferences)
        if not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in (
            (record.timings.starts_s[index], model_start),
            (record.timings.durations_s[index], model_duration),
            (record.end_to_end_timings.starts_s[index], frame.start_s),
            (record.end_to_end_timings.durations_s[index], frame.end_s - frame.start_s),
        )):
            raise ValueError("aggregate timings differ from adaptive raw stages")
        previous_variant = frame.final_variant
    actual_quality = sum(f.output.prediction == f.label for f in trace.frames) / expected_count
    if record.quality != actual_quality:
        raise ValueError("adaptive quality differs from per-input outputs")
    cold = trace.cold_power
    for power_trace, watts in (
        (cold, config.power.assumed_watts), (record.power_trace, config.power.assumed_watts),
        (record.idle_power_trace, config.power.assumed_idle_watts),
    ):
        if power_trace.metadata.source != "constant_mock" or power_trace.metadata.measured or any(
            value != watts for value in power_trace.watts["total"]
        ):
            raise ValueError("adaptive synthetic power must match its declared assumptions")
    if cold.metadata.measured or trace.cold_energy.energy_j is not None:
        raise ValueError("CPU adaptive cold energy is estimated, not measured")
    expected_energy = energy_from_trace(
        cold, rail="total", start_s=cold.timestamps_s[0], end_s=cold.timestamps_s[-1],
        inference_count=expected_count, idle_power_w=record.energy.idle_power_w,
    )
    if trace.cold_energy != expected_energy or not (
        cold.timestamps_s[0] <= trace.startup[0].start_s
        and trace.frames[-1].end_s <= record.energy.window_end_s <= cold.timestamps_s[-1]
        and record.energy.window_start_s <= trace.frames[0].start_s
        and trace.startup[-1].end_s <= record.energy.window_start_s
        and trace.shutdown[0].start_s >= cold.timestamps_s[-1]
    ):
        raise ValueError("cold/active energy windows disagree with lifecycle traces")
    if trace.shutdown[-1].end_s - cold.timestamps_s[0] > record.run_duration_s + 1e-12:
        raise ValueError("run duration must cover startup, active execution and shutdown")
