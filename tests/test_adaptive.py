"""Analytic fake-clock lifecycle checks; fixtures are not real model measurements."""

import json
from dataclasses import fields, replace

import pytest

from edge_ai.config import ExecutionSettings, PowerSettings
from edge_ai.controllers.base import Context, Feedback, Scores
from edge_ai.controllers.baselines import ThresholdController
from edge_ai.controllers.spec import AdaptiveSpec, VariantBinding
from edge_ai.datasets.manifest import DatasetManifest, ImageSample
from edge_ai.datasets.preprocessing import PreprocessingSpec
from edge_ai.profiling.adaptive import profile_adaptive
from edge_ai.profiling.protocol import ProfilingProtocol
from edge_ai.records.schema import RunRecord
from edge_ai.records.store import ResultStore
from edge_ai.reporting.adaptive import offline_oracle, read_oracle_report, write_oracle_report
from edge_ai.reporting.comparison import baseline_changes, comparison_rows
from edge_ai.runtimes.base import MemoryReport
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.serialization import from_dict, to_dict


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, amount):
        self.now += amount


class Runtime:
    def __init__(self, clock, large=False, fail=None):
        self.clock, self.large, self.fail = clock, large, fail
        self.loaded = False
        self.calls = 0

    def load(self, model):
        assert not self.loaded
        self.loaded = True
        self.clock.advance(0.05)
        if self.fail == "load":
            raise RuntimeError("failed load")

    def prepare_batch(self, batch):
        assert self.loaded
        self.clock.advance(0.001)
        return batch

    def bind_batch(self, batch):
        assert self.loaded

    def warmup(self, count):
        self.clock.advance(0.01 * count)

    def synchronize(self):
        assert self.loaded

    def infer(self, batch):
        self.clock.advance(0.006 if self.large else 0.003)
        self.calls += 1
        if self.fail == "infer":
            raise RuntimeError("failed inference")
        return Scores((0.0, 4.0)) if self.large else (
            Scores((0.0, 0.0)) if batch == 0 else Scores((10.0, 0.0))
        )

    def release(self):
        self.clock.advance(0.02)
        self.loaded = False
        if self.fail == "release":
            raise RuntimeError("failed release")


class Sampler:
    def __init__(self):
        self.running = False

    def start(self):
        self.running = True

    def stop(self, size=None):
        self.running = False
        return MemoryReport(method="synthetic fixture", model_file_bytes=size)


@pytest.fixture
def adaptive_case(record):
    preprocessing = PreprocessingSpec(resize_short_edge=8, crop=(8, 8))
    manifest = DatasetManifest(
        "imagenette2-160", "val", record.config.seed,
        tuple(ImageSample(f"image{i}.JPEG", str(i + 1) * 64, 0, "n01440764") for i in range(2)),
        preprocessing, "fixture:generated", "c" * 64, 100,
    )
    small = replace(record.config.model, id="small", precision="fp32")
    large = replace(small, id="large", weights_digest="fixture-large")
    spec = AdaptiveSpec((VariantBinding(small), VariantBinding(large)),
                        "small", "large", "threshold", "one")
    config = replace(
        record.config, model=small, adaptive=spec,
        workload=replace(record.config.workload, source="dataset", source_id="manifest.json",
                         split="val", preprocessing=preprocessing,
                         manifest_sha256=manifest.digest()),
        execution=ExecutionSettings(), power=PowerSettings(), protocol=ProfilingProtocol(2, 2, 1),
    )

    def run(policy="threshold", residency="one", static_id=None, fail=None):
        chosen = replace(spec, policy=policy, residency=residency, static_id=static_id)
        clock, sampler = Clock(), Sampler()
        runtimes = {"small": Runtime(clock, fail=fail), "large": Runtime(clock, large=True)}
        result = profile_adaptive(
            replace(config, adaptive=chosen), manifest, runtimes, lambda i: (i, 0),
            provenance=record.provenance, device=record.device, clock=clock, pause=clock.advance,
            sampler=sampler, measured=False,
        )
        assert not sampler.running and not any(r.loaded for r in runtimes.values())
        return result

    return config, manifest, run


def test_current_input_threshold_and_stable_confidence():
    controller = ThresholdController("small", "large", 0.8)
    assert not controller.select(Context(0)).final
    assert controller.select(Context(0, scout_confidence=0.8)).variant_id == "small"
    assert controller.select(Context(1, scout_confidence=0.799)).variant_id == "large"
    assert controller.select(Context(2)).variant_id == "small"
    assert Scores((10000.0, 10000.0)).confidence == 0.5
    assert Scores((-10000.0, 10000.0)).confidence == 1
    assert "label" not in {f.name for f in fields(Context)} | {f.name for f in fields(Feedback)}
    with pytest.raises(ValueError):
        Scores((float("nan"),))


def test_cascade_costs_residency_and_quality_reconstruct(adaptive_case):
    _, _, run = adaptive_case
    result = run()
    assert result.schema_version == 5
    assert result.quality == 0.5  # Large is wrong here; fallback is not magically more accurate.
    assert result.timings.durations_s == pytest.approx((0.009, 0.003))
    assert [s.variant_id for f in result.adaptive.frames for s in f.inferences] == [
        "small", "large", "small",
    ]
    summary = result.adaptive.summary()
    assert summary["loads"] == 3 and summary["active_loads"] == 2
    assert summary["warmup_calls"] == 6
    assert summary["active_load_release_warmup_s"] == pytest.approx(0.18)
    assert sum(result.end_to_end_timings.durations_s) > sum(result.timings.durations_s) + 0.18
    assert result.adaptive.cold_energy.energy_estimate_j > result.energy.energy_estimate_j
    assert result.energy.energy_j is None
    assert from_dict(RunRecord, to_dict(result)) == result
    resident = run(residency="all")
    assert resident.adaptive.summary()["loads"] == 2
    assert resident.adaptive.summary()["active_loads"] == 0
    assert resident.quality == result.quality


@pytest.mark.parametrize("corruption", [
    "quality", "order", "decision", "timing", "residents", "warmup", "scout", "count",
])
def test_invalid_aggregate_or_execution_is_rejected(adaptive_case, corruption):
    _, _, run = adaptive_case
    record = run()
    raw = to_dict(record)
    if corruption == "quality":
        raw["quality"] = 1.0
    elif corruption == "order":
        raw["adaptive"]["frames"][0]["sample_sha256"] = "a" * 64
    elif corruption == "decision":
        raw["config"]["adaptive"]["threshold"] = 0.0
    elif corruption == "timing":
        raw["timings"]["durations_s"][0] *= 0.5
    elif corruption == "residents":
        raw["adaptive"]["frames"][0]["stages"][0]["residents"] = []
    elif corruption == "warmup":
        raw["adaptive"]["startup"] = [s for s in raw["adaptive"]["startup"]
                                      if s["kind"] != "warmup"]
    elif corruption == "scout":
        raw["adaptive"]["frames"][0]["stages"] = [
            s for s in raw["adaptive"]["frames"][0]["stages"]
            if not (s["kind"] == "infer" and s["variant_id"] == "small")
        ]
    else:
        raw["timings"]["starts_s"].pop()
        raw["timings"]["durations_s"].pop()
    with pytest.raises(ValueError):
        from_dict(RunRecord, raw)


@pytest.mark.parametrize("fail", ["load", "infer", "release"])
def test_cleanup_after_failure(adaptive_case, record, fail):
    config, manifest, _ = adaptive_case
    clock, sampler = Clock(), Sampler()
    runtimes = {"small": Runtime(clock, fail=fail), "large": Runtime(clock, large=True)}
    with pytest.raises(RuntimeError, match="failed"):
        profile_adaptive(
            config, manifest, runtimes, lambda i: (i, 0), provenance=record.provenance,
            device=record.device, clock=clock, pause=clock.advance, sampler=sampler, measured=False,
        )
    assert not sampler.running and not any(r.loaded for r in runtimes.values())


def test_private_catalog_entry_routes_the_whole_run(adaptive_case, tmp_path):
    _, _, run = adaptive_case
    result = run()
    bindings = result.config.adaptive.catalog
    private_binding = replace(
        bindings[1], model=replace(bindings[1].model, weights_digest="a" * 64),
        artifact=ArtifactIdentity("private/weights.pt", "a" * 64, "checkpoint", "a" * 64),
    )
    spec = replace(result.config.adaptive, catalog=(bindings[0], private_binding))
    result = replace(result, config=replace(result.config, adaptive=spec))
    reports = {key: b"generated fixture" for key in (
        "report.md", "report.csv", "comparison.json",
        "plots/quality_vs_latency.png", "plots/quality_vs_energy.png",
    )}
    store = ResultStore(tmp_path)
    with pytest.raises(ValueError, match="private source"):
        store.write(result, reports=reports)
    assert not (tmp_path / "results").exists()
    private = replace(result, config=replace(
        result.config, workload=replace(result.config.workload, privacy="private"),
    ))
    path = store.write(private, reports=reports)
    assert path.is_relative_to(tmp_path / "private/results")
    assert store.read(path) == private


def test_cold_estimate_cannot_be_promoted_to_measurement(adaptive_case):
    _, _, run = adaptive_case
    raw = to_dict(run())
    cold = raw["adaptive"]
    cold["cold_power"]["metadata"].update(source="external", measured=True)
    energy = cold["cold_energy"]
    energy["energy_j"], energy["energy_estimate_j"] = energy["energy_estimate_j"], None
    energy["per_inference_j"] = energy["per_inference_estimate_j"]
    energy["per_inference_estimate_j"] = None
    energy["integration_method"], energy["estimate_method"] = "trapezoidal", None
    with pytest.raises(ValueError, match="synthetic power|estimated"):
        from_dict(RunRecord, raw)


def test_baseline_changes_and_oracle_are_isolated(adaptive_case):
    _, _, run = adaptive_case
    small = run(policy="static", static_id="small")
    large = run(policy="static", static_id="large")
    adaptive = run()
    assert baseline_changes(small, adaptive) == {"controller"}
    assert baseline_changes(adaptive, run(residency="all")) == {"runtime"}
    rows = comparison_rows([small, adaptive])
    assert rows[1]["parameters"] is None and rows[1]["catalog"]
    with pytest.raises(ValueError, match="residency"):
        comparison_rows([adaptive, run(residency="all")])
    oracle = offline_oracle(small, large)
    assert oracle["measured"] is False and oracle["quality"] == 1.0
    assert oracle["kind"] == "offline_oracle" and "estimate" in str(oracle)
    with pytest.raises(ValueError, match="static"):
        offline_oracle(small, adaptive)


def test_adaptive_store_is_immutable_and_checks_raw_trace(adaptive_case, tmp_path):
    pytest.importorskip("matplotlib")
    from edge_ai.reporting.render import render_reports

    _, _, run = adaptive_case
    record = run()
    reports = render_reports([record])
    store = ResultStore(tmp_path)
    path = store.write(record, reports=reports)
    assert store.read(path) == record
    assert b"anchor" in reports["report.md"]
    with pytest.raises(FileExistsError):
        store.write(record, reports=reports)
    trace = path / "traces/adaptive.json"
    raw = json.loads(trace.read_text())
    raw["frames"][0]["label"] = 1
    trace.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="stored adaptive trace"):
        store.read(path)


def test_stream_order_content_checks_and_private_gate(adaptive_case, tmp_path, monkeypatch):
    import edge_ai.datasets.stream as stream_module

    _, manifest, _ = adaptive_case
    samples = []
    for index in range(2):
        path = tmp_path / "private" / f"image{index}.JPEG"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(bytes([index]))
        samples.append(replace(manifest.samples[index], path=path.relative_to(tmp_path).as_posix(),
                               sha256=sha256_file(path)))
    manifest = replace(manifest, samples=tuple(samples))
    with pytest.raises(ValueError, match="private"):
        stream_module.ManifestStream(manifest, tmp_path)
    monkeypatch.setattr(stream_module, "preprocess_image", lambda path, _: path.name)
    a = stream_module.ManifestStream(manifest, tmp_path, private=True)
    b = stream_module.ManifestStream(manifest, tmp_path, private=True)
    assert [a.batch(i) for i in range(4)] == [b.batch(i) for i in range(4)]
    assert a.batch(2) == ("image0.JPEG", 0)
    (tmp_path / samples[0].path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        a.batch(0)


def test_oracle_hashes_and_recomputed_decisions(adaptive_case, tmp_path, monkeypatch):
    import edge_ai.reporting.adaptive as reporting_module

    _, _, run = adaptive_case
    small = run(policy="static", static_id="small")
    large = run(policy="static", static_id="large")
    monkeypatch.setattr(reporting_module, "capture_provenance", lambda _: small.provenance)
    reports = {key: b"generated fixture" for key in (
        "report.md", "report.csv", "comparison.json",
        "plots/quality_vs_latency.png", "plots/quality_vs_energy.png",
    )}
    store = ResultStore(tmp_path)
    paths = [store.write(record, reports=reports) for record in (small, large)]
    destination = write_oracle_report(tmp_path, *paths)
    assert read_oracle_report(tmp_path, destination)["analysis"]["quality"] == 1.0
    data = json.loads((destination / "oracle.json").read_text())
    data["analysis"]["quality"] = 0.0
    (destination / "oracle.json").write_text(json.dumps(data))
    marker = json.loads((destination / "complete.json").read_text())
    marker["sha256"] = sha256_file(destination / "oracle.json")
    (destination / "complete.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="differs"):
        read_oracle_report(tmp_path, destination)


def test_schema_and_catalog_guards(adaptive_case):
    config, _, run = adaptive_case
    raw = to_dict(run())
    raw["schema_version"] = 4
    with pytest.raises(ValueError, match="requires schema version 5"):
        from_dict(RunRecord, raw)
    with pytest.raises(ValueError, match="unknown fields"):
        from_dict(Context, {"index": 0, "label": 1})
    with pytest.raises(ValueError, match="unique"):
        replace(config.adaptive, catalog=(config.adaptive.catalog[0],) * 2)
    with pytest.raises(ValueError, match="matching runtime, resolution"):
        replace(config.adaptive, catalog=(config.adaptive.catalog[0], replace(
            config.adaptive.catalog[1], model=replace(config.adaptive.catalog[1].model,
                                                    resolution=(16, 16)),
        )))
