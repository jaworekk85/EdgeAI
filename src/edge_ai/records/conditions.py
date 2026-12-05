"""Schema-6 metadata checks and explicit asset-dependent input replay verification."""

from pathlib import Path

from edge_ai.conditions.schedule import resolve_conditions
from edge_ai.conditions.signals import adequacy_signals


def validate_frame_conditions(record, frame) -> None:
    config = record.config
    observation = frame.observation
    if observation is None or frame.signals is None:
        raise ValueError("schema 6 requires per-input observations and signals")
    time_s, resolved = resolve_conditions(config.workload.conditions, config.workload.frame_rate,
                                         config.seed, frame.sample_sha256, frame.index)
    if (observation.index, observation.logical_time_s, observation.conditions) != (
        frame.index, time_s, resolved,
    ):
        raise ValueError("input conditions or seeds differ from the resolved schedule")
    if observation.numpy_version != record.provenance.runtime_versions.get("numpy"):
        raise ValueError("input NumPy version differs from run provenance")
    outputs = {s.variant_id: s.scores for s in frame.stages if s.kind == "output"}
    if not outputs:
        raise ValueError("signals require executed model outputs")
    expected = adequacy_signals(outputs, config.adaptive.small_id, config.adaptive.large_id)
    if expected != frame.signals:
        raise ValueError("adequacy signals differ from executed outputs")
    positions = [i for i, stage in enumerate(frame.stages) if stage.kind == "signals"]
    output_positions = [i for i, stage in enumerate(frame.stages) if stage.kind == "output"]
    if len(positions) != 1 or not output_positions[-1] < positions[0] < len(frame.stages) - 1:
        raise ValueError("signal diagnostics must be charged after outputs and before feedback")
    if frame.stages[positions[0]].variant_id is not None:
        raise ValueError("signal stage describes the executed output set, not a model inference")


def verify_condition_inputs(workspace: Path, run: Path) -> int:
    """Recreate input fingerprints/statistics; ordinary record reads need no assets."""
    from edge_ai.datasets.manifest import DatasetManifest
    from edge_ai.datasets.stream import ConditionedStream
    from edge_ai.records.store import ResultStore
    from edge_ai.utils.serialization import from_dict

    record = ResultStore(workspace).read(run)
    if record.schema_version != 6:
        raise ValueError("input replay verification requires schema 6")
    config = record.config
    source = ConditionedStream(
        from_dict(DatasetManifest, record.dataset_manifest), workspace,
        config.workload.conditions, config.workload.frame_rate, config.seed,
        private=config.workload.privacy == "private",
    )
    for frame in record.adaptive.frames:
        item = source.batch(frame.index)
        if item.observation != frame.observation or item.label != frame.label:
            raise ValueError("replayed input fingerprint/statistics differ from recorded input")
    return len(record.adaptive.frames)
