"""Serial CPU/mock replay including controller, scout and model lifecycle costs."""

from __future__ import annotations

from time import perf_counter, sleep

from edge_ai.controllers.base import Context, Feedback, Scores
from edge_ai.controllers.baselines import configured_controller
from edge_ai.datasets.stream import StreamItem
from edge_ai.power.trace import energy_from_trace, integrate_trace
from edge_ai.power.window_mock import WindowMockPower
from edge_ai.profiling.memory import RSSSampler
from edge_ai.records.adaptive import AdaptiveTrace, Frame, Stage
from edge_ai.records.schema import RunRecord, TimingTrace
from edge_ai.records.store import new_run_id
from edge_ai.utils.serialization import from_dict, to_dict


def classification_scores(output) -> Scores:
    if isinstance(output, Scores):
        return output
    from edge_ai.evaluation.classification import numpy_logits

    return Scores(tuple(float(value) for value in numpy_logits(output)[0]))


def profile_adaptive(
    config, manifest, runtimes, batch_source, *, provenance, device,
    clock=perf_counter, pause=sleep, sampler=None, measured=True, controller=None,
    materialize=classification_scores, model_file_bytes=None,
) -> RunRecord:
    """Use explicit runtime instances. Typed trace construction follows measurement."""
    from edge_ai.config import ExperimentConfig

    from_dict(ExperimentConfig, to_dict(config))
    spec = config.adaptive
    if spec is None or config.execution is None or config.power is None:
        raise ValueError("adaptive profiling requires catalog, execution and power settings")
    if manifest.digest() != config.workload.manifest_sha256:
        raise ValueError("adaptive stream manifest differs from configuration")
    models = {binding.model.id: binding.model for binding in spec.catalog}
    if set(runtimes) != set(models) or len({id(r) for r in runtimes.values()}) != len(models):
        raise ValueError("provide one distinct runtime instance per catalog variant")
    if models[spec.small_id].runtime != "mock" and not measured:
        raise ValueError("real CPU runtimes require measured timings")
    controller = controller or configured_controller(spec)
    sampler = sampler or RSSSampler(config.execution.memory_interval_s)
    power = config.power
    idle = WindowMockPower(power.assumed_idle_watts, power.sampling_hz, clock=clock)
    active = WindowMockPower(power.assumed_watts, power.sampling_hz, clock=clock)
    cold = WindowMockPower(power.assumed_watts, power.sampling_hz, clock=clock)
    residents, touched = set(), set()
    sampling = idle_started = active_started = cold_started = False
    run_start = clock()
    target_events = []
    current_observation = None

    def read_input(index):
        item = batch_source(index)
        if config.observe_conditions:
            from edge_ai.conditions.transforms import tensor_digest

            if not isinstance(item, StreamItem) or item.observation.index != index:
                raise ValueError("observed replay requires matching per-input source metadata")
            if tensor_digest(item.batch) != item.observation.tensor_sha256:
                raise ValueError("actual input batch differs from its declared fingerprint")
        return item

    def unpack(item):
        if isinstance(item, StreamItem):
            if not config.observe_conditions:
                raise ValueError("observed stream items require observe_conditions=True")
            return item.batch, item.label, item.observation
        if config.observe_conditions:
            raise ValueError("observed replay requires per-input metadata from its source")
        batch, label = item
        return batch, label, None

    def stage(kind, key, operation):
        start = clock()
        result = operation()
        end = clock()
        target_events.append(dict(
            kind=kind, start_s=start, end_s=end, residents=tuple(sorted(residents)),
            variant_id=key if kind != "select" else result.variant_id,
            action=result if kind == "select" else None,
            scores=result if kind == "output" else None,
            warmup_iterations=config.protocol.warmup_iterations if kind == "warmup" else None,
        ))
        return result

    def release(key):
        def operation():
            runtimes[key].release()
            residents.remove(key)
            touched.discard(key)
        stage("release", key, operation)

    def prepare(key, batch):
        def operation():
            if current_observation is not None:
                from edge_ai.conditions.transforms import tensor_digest

                if tensor_digest(batch) != current_observation.tensor_sha256:
                    raise ValueError("model input changed since the observed preparation")
            native = runtimes[key].prepare_batch(batch)
            runtimes[key].synchronize()
            return native
        return stage("prepare", key, operation)

    def ensure_loaded(key, batch):
        if key in residents:
            return
        if spec.residency == "one":
            for old in tuple(sorted(residents)):
                release(old)

        def load():
            touched.add(key)  # Cleanup also covers partially failed loads.
            runtimes[key].load(models[key])
            residents.add(key)

        stage("load", key, load)
        def bind():
            native = runtimes[key].prepare_batch(batch)
            runtimes[key].bind_batch(native)
            runtimes[key].synchronize()
        stage("prepare", key, bind)
        def warmup():
            runtimes[key].warmup(config.protocol.warmup_iterations)
            runtimes[key].synchronize()
        stage("warmup", key, warmup)

    def infer(key, batch):
        if key not in runtimes:
            raise ValueError("controller selected an unknown catalog variant")
        ensure_loaded(key, batch)
        native = prepare(key, batch)
        def operation():
            output = runtimes[key].infer(native)
            runtimes[key].synchronize()
            return output
        output = stage("infer", key, operation)
        return stage("output", key, lambda: materialize(output))

    try:
        sampler.start()
        sampling = True
        idle.start()
        idle_started = True
        pause(power.idle_duration_s)
        idle_trace = idle.stop()
        idle_started = False
        cold.start()
        cold_started = True
        representative, _, _ = unpack(stage("input", None, lambda: read_input(0)))
        initial = spec.static_id if spec.policy == "static" else spec.small_id
        for key in models if spec.residency == "all" else (initial,):
            ensure_loaded(key, representative)
        startup = target_events
        frames, previous = [], None
        active.start()
        active_started = True
        for index in range(config.protocol.iterations * config.protocol.repetitions):
            target_events = []
            start = clock()
            batch, label, observation = unpack(stage("input", None, lambda: read_input(index)))
            current_observation = observation
            input_stats = observation.pixel_stats if observation is not None else None
            sample = manifest.samples[index % len(manifest.samples)]
            if label != sample.label:
                raise ValueError("evaluation label differs from stream manifest")
            action = stage("select", None, lambda: controller.select(
                Context(index, previous, input_statistics=input_stats)
            ))
            scores = infer(action.variant_id, batch)
            outputs = {action.variant_id: scores}
            if not action.final:
                action = stage("select", None, lambda: controller.select(
                    Context(index, previous, scores.confidence, input_stats)
                ))
                if not action.final:
                    raise ValueError("threshold controller must finalize after its scout")
                if action.variant_id != spec.small_id:
                    scores = infer(action.variant_id, batch)
                    outputs[action.variant_id] = scores
            diagnostics = None
            if config.observe_conditions:
                from edge_ai.conditions.signals import adequacy_signals

                diagnostics = stage("signals", None, lambda: adequacy_signals(
                    outputs, spec.small_id, spec.large_id,
                ))
            stage("feedback", action.variant_id, lambda: controller.update(
                Feedback(index, action.variant_id, scores.prediction, scores.confidence,
                         diagnostics)
            ))
            end = clock()
            frames.append(dict(index=index, sample_sha256=sample.sha256, label=label,
                               final_variant=action.variant_id, start_s=start, end_s=end,
                               stages=target_events, observation=observation, signals=diagnostics))
            previous = action.variant_id
        active_trace = active.stop()
        active_started = False
        cold_trace = cold.stop()
        cold_started = False
        target_events = []
        for key in tuple(sorted(residents)):
            release(key)
        shutdown = target_events
        memory = sampler.stop(model_file_bytes)
        sampling = False
        run_duration = clock() - run_start
    finally:
        errors = []
        power_sources = ((idle, idle_started), (active, active_started), (cold, cold_started))
        for source, started in power_sources:
            try:
                if started:
                    source.stop()
            except Exception as exc:
                errors.append(exc)
        if sampling:
            try:
                sampler.stop()
            except Exception as exc:
                errors.append(exc)
        for key in tuple(sorted(touched)):
            try:
                runtimes[key].release()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError("adaptive runtime cleanup failed") from errors[0]
    # Validate/serialize the complete trace outside the active/cold windows.
    frame_records = tuple(Frame(**{**frame, "stages": tuple(Stage(**s) for s in frame["stages"])})
                          for frame in frames)
    idle_mean = integrate_trace(
        idle_trace, "total", idle_trace.timestamps_s[0], idle_trace.timestamps_s[-1],
    ) / (idle_trace.timestamps_s[-1] - idle_trace.timestamps_s[0])
    def energy(trace):
        return energy_from_trace(
            trace, rail="total", start_s=trace.timestamps_s[0], end_s=trace.timestamps_s[-1],
            inference_count=len(frame_records), idle_power_w=idle_mean,
        )
    clock_name = "monotonic" if measured else "synthetic"
    model_trace = TimingTrace(
        tuple(f.inferences[0].start_s for f in frame_records),
        tuple(sum(s.duration_s for s in f.inferences) for f in frame_records),
        config.protocol.warmup_iterations, measured=measured, clock=clock_name,
    )
    end_to_end = TimingTrace(
        tuple(f.start_s for f in frame_records),
        tuple(f.end_s - f.start_s for f in frame_records),
        config.protocol.warmup_iterations, measured=measured, clock=clock_name, scope="end_to_end",
    )
    return RunRecord(
        new_run_id(config), config, provenance, device, model_trace, memory, run_duration,
        power_trace=active_trace, energy=energy(active_trace), end_to_end_timings=end_to_end,
        quality_metric="top1_accuracy",
        quality=sum(f.output.prediction == f.label for f in frame_records) / len(frame_records),
        schema_version=6 if config.observe_conditions else 5,
        idle_power_trace=idle_trace, dataset_manifest=to_dict(manifest),
        adaptive=AdaptiveTrace(tuple(Stage(**s) for s in startup), frame_records,
                               tuple(Stage(**s) for s in shutdown), cold_trace, energy(cold_trace)),
    )
