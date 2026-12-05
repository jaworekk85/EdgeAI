"""Quality policy, evidence guards and reporting without optional runtime imports."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from edge_ai.compression import quality as quality_module
from edge_ai.compression.quality import (
    QualityAssessment,
    QualityPolicy,
    assess_compression,
    assess_quality,
    read_quality_report,
    write_quality_report,
)
from edge_ai.compression.recipe import CompressionDetails, CompressionRecipe
from edge_ai.compression.reference import CompressionReferenceConfig, load_matrix
from edge_ai.compression.spec import CompressionSpec
from edge_ai.config import ExecutionSettings, PowerSettings
from edge_ai.datasets.manifest import DatasetManifest, ImageSample
from edge_ai.datasets.preprocessing import PreprocessingSpec
from edge_ai.records.store import ResultStore
from edge_ai.runtimes.base import MemoryReport
from edge_ai.utils.artifacts import ArtifactIdentity
from edge_ai.utils.serialization import from_dict, to_dict


@pytest.fixture
def quality_pair(record):
    """Explicit generated descriptors, not measurements or model-quality evidence."""
    preprocessing = PreprocessingSpec(resize_short_edge=8, crop=(8, 8))
    manifest = DatasetManifest(
        "imagenette2-160", "val", record.config.seed,
        (ImageSample("image.JPEG", "b" * 64, 0, "n01440764"),),
        preprocessing, "fixture:generated", "c" * 64, 100,
    )
    source = ArtifactIdentity("source.onnx", "d" * 64, "onnx", "e" * 64, {"fixture": True})
    nominal = CompressionSpec(
        parameters=100, flops=200, counting_method="fixture",
        counting_input_shape=(1, 3, 8, 8),
    )
    model = replace(
        record.config.model, runtime="onnxruntime", precision="fp32",
        compression=nominal, weights_digest="e" * 64,
    )
    config = replace(
        record.config, model=model, artifact=source,
        execution=ExecutionSettings(), power=PowerSettings(),
        workload=replace(record.config.workload, source="dataset", source_id="manifest.json",
                         preprocessing=preprocessing, manifest_sha256=manifest.digest(),
                         split="val"),
    )
    power = replace(record.power_trace, metadata=replace(record.power_trace.metadata,
                                                       clock="monotonic"))
    timing = replace(record.timings, measured=True, clock="monotonic")
    baseline = replace(
        record, config=config, schema_version=2, quality_metric="top1_accuracy", quality=0.8,
        provenance=replace(record.provenance, runtime_versions={"onnxruntime": "fixture"}),
        timings=timing, end_to_end_timings=replace(timing, scope="end_to_end"),
        power_trace=power, idle_power_trace=power, energy=replace(record.energy, idle_power_w=5),
        dataset_manifest=to_dict(manifest),
        memory=MemoryReport(100, 1000, measured=True, method="generated fixture",
                            sample_times_s=(0.0,), rss_bytes=(1000,)),
    )
    details = CompressionDetails(
        CompressionRecipe("channel", "channel", amount=0.1), source, ("weight",), 100, 100,
        "dense masked weights; no graph compaction", {"fixture": "1"},
        zeros_before=0, zeros_after=10, masked_elements=10,
    )
    spec = replace(
        nominal, method="structured_pruning", sparsity_pattern="channel", sparsity_level=0.1,
        kernel_support=False, kernel_support_method="dense fixture", details=details,
    )
    artifact = ArtifactIdentity(
        "derived.onnx", "f" * 64, "onnx", "e" * 64,
        {"compression_details": to_dict(details)},
    )
    variant = replace(
        baseline, run_id="variant", schema_version=4, quality=0.78,
        config=replace(config, model=replace(model, id="channel", compression=spec),
                       artifact=artifact, baseline_id=baseline.run_id,
                       changed_components=("compression",)),
    )
    return baseline, variant


@pytest.mark.parametrize("value,passed,drop", [
    (0.78, True, 2), (0.779999999999, False, 2.0000000001),
    (0.79, True, 1), (0.81, True, -1), (0, False, 80),
])
def test_policy_threshold_and_negative_drops(quality_pair, value, passed, drop):
    baseline, variant = quality_pair
    result = assess_quality(baseline, replace(variant, quality=value), QualityPolicy(2))
    assert result.passed is passed
    assert result.drop_pp == pytest.approx(drop)
    assert from_dict(QualityAssessment, to_dict(result)) == result


@pytest.mark.parametrize("kwargs", [
    {"max_drop_pp": -1}, {"max_drop_pp": 101}, {"max_drop_pp": float("nan")},
    {"max_drop_pp": True}, {"max_drop_pp": 2, "metric": "unknown"},
    {"max_drop_pp": 2, "evaluation_role": "unknown"},
])
def test_invalid_policies_fail(kwargs):
    with pytest.raises(ValueError):
        QualityPolicy(**kwargs)


@pytest.mark.parametrize("change", [
    "baseline_id", "lineage", "protocol", "runtime_version", "privacy", "power", "missing_size",
])
def test_incompatible_evidence_fails(quality_pair, change):
    baseline, variant = quality_pair
    if change == "baseline_id":
        variant = replace(variant, config=replace(variant.config, baseline_id="other"))
    elif change == "lineage":
        artifact = replace(baseline.config.artifact, sha256="a" * 64)
        baseline = replace(baseline, config=replace(baseline.config, artifact=artifact))
    elif change == "protocol":
        variant = replace(variant, config=replace(variant.config,
                          execution=replace(variant.config.execution, intra_op_threads=2)))
    elif change == "runtime_version":
        variant = replace(variant, provenance=replace(variant.provenance,
                          runtime_versions={"onnxruntime": "other"}))
    elif change == "privacy":
        variant = replace(variant, config=replace(variant.config,
                          workload=replace(variant.config.workload, privacy="private")))
    elif change == "power":
        variant = replace(variant, config=replace(variant.config,
                          power=replace(variant.config.power, assumed_watts=10)))
    else:
        variant = replace(variant, memory=replace(variant.memory, model_file_bytes=None))
    with pytest.raises(ValueError):
        assess_quality(baseline, variant, QualityPolicy(2))


def test_groups_require_complete_unique_baselines(quality_pair):
    baseline, variant = quality_pair
    for records in ([], [baseline], [variant], [baseline, variant, variant],
                    [baseline, replace(baseline, run_id="other"), variant]):
        with pytest.raises(ValueError):
            assess_compression(records, QualityPolicy(2))
    row, = assess_compression([variant, baseline], QualityPolicy(2))
    assert row["quality_passed"] is True
    assert row["file_bytes_saved"] == 0
    assert row["kernel_support"] is False
    assert row["energy_j"] is None and row["energy_estimate_j"] == 5
    assert "without kernel support" in row["sparsity_label"]


@pytest.fixture
def stored_quality_pair(tmp_path, quality_pair, monkeypatch):
    baseline, variant = quality_pair
    monkeypatch.setattr(quality_module, "capture_provenance", lambda _: baseline.provenance)
    # Storage validation is exercised with real records. These report bytes are
    # fixtures; rendering itself is covered by the existing CPU/reporting suite.
    reports = {name: b"fixture" for name in (
        "report.md", "report.csv", "comparison.json",
        "plots/quality_vs_latency.png", "plots/quality_vs_energy.png",
    )}

    def store_pair(privacy="public"):
        store = ResultStore(tmp_path)
        paths = []
        for record in (baseline, variant):
            record = replace(record, config=replace(record.config,
                             workload=replace(record.config.workload, privacy=privacy)))
            paths.append(store.write(record, reports=reports))
        return paths

    return tmp_path, store_pair


@pytest.mark.parametrize("privacy", ["public", "private"])
def test_reports_route_and_remain_immutable(stored_quality_pair, privacy, monkeypatch):
    workspace, store_pair = stored_quality_pair
    paths = store_pair(privacy)
    before = [(path / "metrics.json").read_bytes() for path in paths]
    monkeypatch.setattr(quality_module, "new_run_id", lambda _: "assessment")
    result = write_quality_report(workspace, paths, QualityPolicy(2))
    data = read_quality_report(workspace, result)
    assert data["rows"][0]["quality_passed"] is True
    expected_root = workspace / ("private/results" if privacy == "private" else "results")
    assert result.is_relative_to(expected_root)
    assert "no channels are physically removed" in (result / "report.md").read_text()
    with pytest.raises(FileExistsError):
        write_quality_report(workspace, paths, QualityPolicy(2))
    assert before == [(path / "metrics.json").read_bytes() for path in paths]
    if privacy == "private":
        assert not (workspace / "results").exists()


@pytest.mark.parametrize("tamper", ["source", "decision", "incomplete", "report"])
def test_read_rechecks_sources_and_decisions(stored_quality_pair, tamper):
    workspace, store_pair = stored_quality_pair
    paths = store_pair()
    result = write_quality_report(workspace, paths, QualityPolicy(2))
    if tamper == "source":
        path = paths[1] / "metrics.json"
        data = json.loads(path.read_text())
        data["quality"] = 0.1
        path.write_text(json.dumps(data))
    elif tamper == "decision":
        path = result / "assessment.json"
        data = json.loads(path.read_text())
        data["rows"][0]["quality_passed"] = False
        path.write_text(json.dumps(data))
        marker = result / "complete.json"
        metadata = json.loads(marker.read_text())
        metadata["assessment_sha256"] = quality_module.sha256_file(path)
        marker.write_text(json.dumps(metadata))
    elif tamper == "report":
        (result / "report.md").write_text("altered")
    else:
        (result / "complete.json").write_text('{"status":"incomplete"}')
    with pytest.raises(ValueError):
        read_quality_report(workspace, result)


def test_renderer_updates_preserve_existing_reports(stored_quality_pair, monkeypatch):
    workspace, store_pair = stored_quality_pair
    result = write_quality_report(workspace, store_pair(), QualityPolicy(2))
    before = (result / "report.md").read_bytes()
    monkeypatch.setattr(quality_module, "_markdown", lambda *_: "new presentation")
    assert read_quality_report(workspace, result)["rows"][0]["quality_passed"] is True
    assert (result / "report.md").read_bytes() == before


def test_old_matrix_roundtrip_and_fixed_closure_scope():
    workspace = Path(__file__).resolve().parents[1]
    old = load_matrix(Path("configs/compression/reference_cpu.yaml"), workspace)
    assert old.quality_policy is None
    raw = to_dict(old)
    raw.pop("quality_policy")
    assert from_dict(CompressionReferenceConfig, raw) == old
    new = load_matrix(Path("configs/compression/closure_cpu.yaml"), workspace)
    assert new.quality_policy == QualityPolicy(2)
    assert len(new.recipes) == 7
