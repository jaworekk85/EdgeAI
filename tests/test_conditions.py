"""Deterministic pixel arithmetic, charged diagnostics and schema-6 provenance."""

from dataclasses import replace
from math import log

import pytest

from edge_ai.conditions.observations import ResolvedCondition
from edge_ai.conditions.schedule import resolve_conditions, validate_conditions
from edge_ai.conditions.signals import adequacy_signals, entropy_nats
from edge_ai.conditions.spec import Condition
from edge_ai.conditions.transforms import apply_conditions
from edge_ai.config import ExecutionSettings, PowerSettings
from edge_ai.controllers.base import Scores
from edge_ai.controllers.baselines import configured_controller
from edge_ai.controllers.spec import AdaptiveSpec, VariantBinding
from edge_ai.datasets.manifest import DatasetManifest, ImageSample
from edge_ai.datasets.preprocessing import PreprocessingSpec, preprocess_image
from edge_ai.datasets.stream import ConditionedStream, StreamItem
from edge_ai.profiling.adaptive import profile_adaptive
from edge_ai.profiling.protocol import ProfilingProtocol
from edge_ai.records.conditions import verify_condition_inputs
from edge_ai.records.schema import RunRecord
from edge_ai.records.store import ResultStore
from edge_ai.reporting.comparison import baseline_changes, comparison_rows
from edge_ai.runtimes.base import MemoryReport
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.serialization import from_dict, to_dict


@pytest.fixture
def np():
    return pytest.importorskip("numpy")


def test_stable_entropy_and_executed_model_availability():
    uniform, certain = Scores((10000.0,) * 3), Scores((-10000.0, 10000.0))
    assert entropy_nats(uniform) == pytest.approx(log(3))
    assert entropy_nats(certain) == 0
    partial = adequacy_signals({"small": uniform}, "small", "large")
    assert partial.disagreement is None and partial.unavailable_reason == "large_not_executed"
    full = adequacy_signals({"small": uniform, "large": certain}, "small", "large")
    assert full.disagreement is True and full.unavailable_reason is None


def test_logical_schedule_boundaries_and_stable_seed_identity():
    condition = Condition("brightness", 11, {"factor": 1.0}, ((5.0, {"factor": 0.5}),))
    before = resolve_conditions((condition,), 2.0, 7, "a" * 64, 9)
    boundary = resolve_conditions((condition,), 2.0, 7, "a" * 64, 10)
    assert before[0] == 4.5 and before[1][0].value == 1
    assert boundary[0] == 5 and boundary[1][0].value == 0.5
    assert boundary == resolve_conditions((condition,), 2.0, 7, "a" * 64, 10)
    assert before[1][0].seed != boundary[1][0].seed
    assert boundary != resolve_conditions((condition,), 2.0, 8, "a" * 64, 10)
    with pytest.raises(ValueError, match="frame rate"):
        validate_conditions((condition,), None)


@pytest.mark.parametrize("condition", [
    Condition("unknown", 7, {}), Condition("brightness", 7, {"factor": True}),
    Condition("brightness", 7, {"factor": -1}), Condition("gaussian_noise", 7, {"sigma": -1}),
    Condition("gaussian_blur", 7, {"sigma": 65}),
    Condition("brightness", 7, {"factor": 1, "extra": 2}),
    Condition("brightness", 7, {"factor": 1}, ((1.0, {"sigma": 1}),)),
])
def test_execution_rejects_invalid_parameters_but_metadata_remains_readable(condition):
    assert from_dict(Condition, to_dict(condition)) == condition
    with pytest.raises(ValueError):
        validate_conditions((condition,), 1.0)


def test_identity_nonmutation_brightness_bounds_and_order(np):
    source = np.full((4, 4, 3), 0.75, dtype=np.float32)
    original = source.copy()
    identities = (ResolvedCondition("brightness", 1, 0), ResolvedCondition("gaussian_blur", 0, 0),
                  ResolvedCondition("gaussian_noise", 0, 0))
    result = apply_conditions(source, identities)
    assert np.array_equal(result, source) and not np.shares_memory(result, source)
    twice = ResolvedCondition("brightness", 2, 0)
    half = ResolvedCondition("brightness", 0.5, 0)
    assert np.all(apply_conditions(source, (twice, half)) == 0.5)
    assert np.all(apply_conditions(source, (half, twice)) == 0.75)
    assert np.array_equal(source, original)


def test_float_gaussian_blur_constant_and_impulse(np):
    blur = (ResolvedCondition("gaussian_blur", 1, 0),)
    constant = np.full((11, 11, 3), 0.25123, dtype=np.float32)
    assert np.allclose(apply_conditions(constant, blur), constant, atol=1e-7)
    impulse = np.zeros_like(constant)
    impulse[5, 5, :] = 1
    result = apply_conditions(impulse, blur)
    assert result[:, :, 0].sum() == pytest.approx(1, abs=1e-6)
    assert 0 < result[5, 5, 0] < 1
    assert np.array_equal(result, result[::-1])
    assert np.array_equal(result, result[:, ::-1])


def test_noise_repeatability_local_rng_and_different_seeds(np):
    original_state = np.random.get_state()
    try:
        np.random.seed(123)
        state = np.random.get_state()
        source = np.full((12, 12, 3), 0.5, dtype=np.float32)
        a = apply_conditions(source, (ResolvedCondition("gaussian_noise", 0.03, 7),))
        b = apply_conditions(source, (ResolvedCondition("gaussian_noise", 0.03, 7),))
        c = apply_conditions(source, (ResolvedCondition("gaussian_noise", 0.03, 8),))
        assert np.array_equal(a, b) and not np.array_equal(a, c)
        after = np.random.get_state()
        assert state[0] == after[0] and np.array_equal(state[1], after[1])
        assert state[2:] == after[2:]
        assert np.isfinite(a).all() and np.min(a) >= 0 and np.max(a) <= 1
    finally:
        np.random.set_state(original_state)


@pytest.fixture
def observed_case(tmp_path, record, np):
    image = pytest.importorskip("PIL.Image")
    samples = []
    for index in range(2):
        path = tmp_path / f"image{index}.JPEG"
        image.new("RGB", (12, 10), (120 + index * 10, 90, 60)).save(path)
        samples.append(ImageSample(path.name, sha256_file(path), 0, "n01440764"))
    preprocessing = PreprocessingSpec(resize_short_edge=8, crop=(8, 8))
    manifest = DatasetManifest("imagenette2-160", "val", 7, tuple(samples), preprocessing,
                               "fixture:generated", "c" * 64, 100)
    small = replace(record.config.model, id="small", task="classification")
    large = replace(small, id="large")
    spec = AdaptiveSpec((VariantBinding(small), VariantBinding(large)),
                        "small", "large", "threshold", "all")
    config = replace(
        record.config, model=small, adaptive=spec, observe_conditions=True,
        workload=replace(record.config.workload, task="classification", source="dataset",
                         source_id="manifest.json", split="val", preprocessing=preprocessing,
                         manifest_sha256=manifest.digest(), frame_rate=1.0),
        protocol=ProfilingProtocol(1, 2, 1), execution=ExecutionSettings(), power=PowerSettings(),
    )

    class Clock:
        now = 0.0

        def __call__(self):
            self.now += 0.001
            return self.now

        def advance(self, amount):
            self.now += amount

    class Runtime:
        def __init__(self, clock, large=False):
            self.clock, self.large = clock, large

        def load(self, model):
            self.clock.advance(0.01)

        def prepare_batch(self, batch):
            return batch

        def bind_batch(self, batch):
            pass

        def warmup(self, count):
            self.clock.advance(count * 0.002)

        def synchronize(self):
            pass

        def infer(self, batch):
            self.clock.advance(0.005)
            return Scores((0.0, 4.0)) if self.large else Scores((0.0, 0.0))

        def release(self):
            pass

    class Sampler:
        def start(self):
            pass

        def stop(self, size=None):
            return MemoryReport(method="synthetic fixture")

    def run(
        conditions=(), policy="threshold", source_override=None, controller=None, repetitions=1,
    ):
        selected = replace(spec, policy=policy, static_id="small" if policy == "static" else None)
        chosen = replace(config, adaptive=selected,
                         protocol=replace(config.protocol, repetitions=repetitions),
                         workload=replace(config.workload, conditions=conditions))
        stream = ConditionedStream(manifest, tmp_path, conditions, 1.0, 7)
        clock = Clock()
        result = profile_adaptive(
            chosen, manifest, {"small": Runtime(clock), "large": Runtime(clock, large=True)},
            source_override or stream.batch, clock=clock, pause=clock.advance, sampler=Sampler(),
            provenance=replace(record.provenance,
                               runtime_versions={"mock": "1", "numpy": np.__version__}),
            device=record.device, measured=False, controller=controller,
        )
        return result, stream

    return tmp_path, manifest, config, run


def test_clean_compatibility_and_identical_inputs_across_policies(observed_case, np):
    workspace, manifest, _, run = observed_case
    a, stream = run()
    b, _ = run(policy="static")
    assert a.schema_version == 6 and a.adaptive.summary()["inference_calls"] == 4
    assert [f.observation for f in a.adaptive.frames] == [f.observation for f in b.adaptive.frames]
    assert all(f.signals.disagreement is True for f in a.adaptive.frames)
    assert all(f.signals.unavailable_reason == "large_not_executed" for f in b.adaptive.frames)
    assert all(s.duration_s > 0 for f in a.adaptive.frames for s in f.stages if s.kind == "signals")
    expected = preprocess_image(workspace / manifest.samples[0].path, manifest.preprocessing)
    assert np.array_equal(stream.batch(0).batch, expected)
    assert from_dict(RunRecord, to_dict(a)) == a


def test_hook_metadata_is_label_free_and_charged(observed_case):
    _, _, config, run = observed_case
    delegate = configured_controller(config.adaptive)
    contexts, feedback = [], []

    class Observer:
        def select(self, context):
            contexts.append(context)
            assert context.input_statistics is not None and not hasattr(context, "label")
            return delegate.select(context)

        def update(self, item):
            feedback.append(item)
            assert item.adequacy is not None and not hasattr(item, "label")

    result, _ = run(controller=Observer())
    assert len(contexts) == 4 and len(feedback) == 2
    assert result.adaptive.summary()["active_stage_seconds"]["signals"] > 0


@pytest.mark.parametrize("field", [
    "seed", "time", "entropy", "disagreement", "missing_stage", "schema",
])
def test_tampered_conditions_or_diagnostics_are_rejected(observed_case, field):
    _, _, _, run = observed_case
    result, _ = run((Condition("brightness", 7, {"factor": 0.5}),))
    raw = to_dict(result)
    frame = raw["adaptive"]["frames"][0]
    if field == "seed":
        frame["observation"]["conditions"][0]["seed"] += 1
    elif field == "time":
        frame["observation"]["logical_time_s"] = 100.0
    elif field == "entropy":
        frame["signals"]["models"][0]["entropy_nats"] = 0
    elif field == "disagreement":
        frame["signals"]["disagreement"] = False
    elif field == "missing_stage":
        frame["stages"] = [s for s in frame["stages"] if s["kind"] != "signals"]
    else:
        raw["schema_version"] = 5
    with pytest.raises(ValueError):
        from_dict(RunRecord, raw)


def test_condition_comparison_requires_explicit_override(observed_case, capsys):
    _, _, _, run = observed_case
    a, _ = run()
    b, _ = run((Condition("brightness", 7, {"factor": 0.5}),))
    assert baseline_changes(a, b) == {"conditions"}
    with pytest.raises(ValueError, match="conditions"):
        comparison_rows([a, b])
    rows = comparison_rows([a, b], allow_mismatch=True)
    assert "conditions" in capsys.readouterr().out
    assert rows[0]["settings_mismatch"] and rows[1]["condition_profile"] == "static"
    private = replace(a, run_id="private-peer", config=replace(
        a.config, workload=replace(a.config.workload, privacy="private"),
    ))
    for override in (False, True):
        with pytest.raises(ValueError, match="public and private"):
            comparison_rows([a, private], allow_mismatch=override)


def test_source_batch_must_match_declared_fingerprint(observed_case):
    workspace, manifest, _, run = observed_case
    stream = ConditionedStream(manifest, workspace, (), 1.0, 7)

    def inconsistent(index):
        item = stream.batch(index)
        return StreamItem(item.batch * 0, item.label, item.observation)

    with pytest.raises(ValueError, match="fingerprint"):
        run(source_override=inconsistent)


def test_replay_verification_and_asset_independent_reads(observed_case):
    workspace, manifest, _, run = observed_case
    result, _ = run((Condition("gaussian_noise", 7, {"sigma": 0.03}),))
    reports = {key: b"generated fixture" for key in (
        "report.md", "report.csv", "comparison.json",
        "plots/quality_vs_latency.png", "plots/quality_vs_energy.png",
    )}
    store = ResultStore(workspace)
    path = store.write(result, reports=reports)
    assert verify_condition_inputs(workspace, path) == 2
    with pytest.raises(FileExistsError):
        store.write(result, reports=reports)
    (workspace / manifest.samples[0].path).unlink()
    assert store.read(path) == result
    with pytest.raises(FileNotFoundError):
        verify_condition_inputs(workspace, path)


def test_logical_time_continues_across_manifest_passes(observed_case):
    _, _, _, run = observed_case
    condition = Condition("brightness", 7, {"factor": 1}, ((2.0, {"factor": 0.5}),))
    result, _ = run((condition,), repetitions=2)
    frames = result.adaptive.frames
    assert [f.observation.logical_time_s for f in frames] == [0, 1, 2, 3]
    assert [f.observation.conditions[0].value for f in frames] == [1, 1, 0.5, 0.5]
    assert frames[0].sample_sha256 == frames[2].sample_sha256
    assert frames[0].observation.tensor_sha256 != frames[2].observation.tensor_sha256


def test_disagreement_without_large_execution_is_rejected(observed_case):
    _, _, _, run = observed_case
    result, _ = run(policy="static")
    raw = to_dict(result)
    raw["adaptive"]["frames"][0]["signals"].update(disagreement=False, unavailable_reason=None)
    with pytest.raises(ValueError, match="executed outputs"):
        from_dict(RunRecord, raw)


def test_false_input_fingerprint_fails_explicit_replay(observed_case):
    workspace, _, _, run = observed_case
    record, _ = run()
    first, *others = record.adaptive.frames
    first = replace(first, observation=replace(first.observation, tensor_sha256="a" * 64))
    original = record
    record = replace(record, run_id="altered-input",
                     adaptive=replace(record.adaptive, frames=(first, *others)))
    with pytest.raises(ValueError, match="observed_inputs"):
        comparison_rows([original, record])
    reports = {key: b"generated fixture" for key in (
        "report.md", "report.csv", "comparison.json",
        "plots/quality_vs_latency.png", "plots/quality_vs_energy.png",
    )}
    path = ResultStore(workspace).write(record, reports=reports)
    with pytest.raises(ValueError, match="fingerprint"):
        verify_condition_inputs(workspace, path)
