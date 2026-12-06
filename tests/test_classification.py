import json
from dataclasses import replace

import pytest

from edge_ai.compression.spec import CompressionSpec
from edge_ai.config import ExecutionSettings, ExperimentConfig, PowerSettings
from edge_ai.datasets.classification import ClassificationManifest, ImageTransform, LabeledImage
from edge_ai.datasets.workload import Workload
from edge_ai.devices.profile import capture_device_profile
from edge_ai.models.variant import ModelVariant
from edge_ai.profiling.protocol import ProfilingProtocol
from edge_ai.records.classification import ClassificationTrace
from edge_ai.records.schema import RunRecord, TimingTrace
from edge_ai.records.store import ResultStore
from edge_ai.reporting.render import render_reports
from edge_ai.runtimes.base import MemoryReport
from edge_ai.utils.artifacts import ArtifactIdentity, sha256_file
from edge_ai.utils.provenance import Provenance
from edge_ai.utils.serialization import to_dict


@pytest.fixture
def classified(tmp_path):
    (tmp_path / "source.json").write_text("{}")
    (tmp_path / "model.onnx").write_bytes(b"generated fixture, not an executable model")
    manifest = ClassificationManifest(
        "generated", "test", 7, ("free", "occupied"),
        (LabeledImage("a.png", "a" * 64, 0), LabeledImage("b.png", "b" * 64, 1)),
        ImageTransform((8, 8)), "source.json", sha256_file(tmp_path / "source.json"),
    )
    artifact = ArtifactIdentity("model.onnx", sha256_file(tmp_path / "model.onnx"),
                                "onnx", "c" * 64, {"fixture": True})
    variant = ModelVariant(
        "generated", "fixture", "classification", "generated", "c" * 64, "fp32",
        CompressionSpec(), (8, 8), "onnxruntime", "generated",
    )
    config = ExperimentConfig(
        "classification_fixture", 7, variant,
        Workload("classification", "dataset", "source.json", (8, 8), 1, split="test",
                 manifest_sha256=manifest.digest()),
        protocol=ProfilingProtocol(0, 2), artifact=artifact, execution=ExecutionSettings(),
    )
    record = RunRecord(
        "20261206T000000000000Z_1234567890", config,
        Provenance("d" * 40, False, "2026-12-06T00:00:00+00:00", {"onnxruntime": "fixture"}),
        capture_device_profile(), TimingTrace((1.0, 2.0), (0.01, 0.01), 0),
        MemoryReport(peak_ram_bytes=100, measured=True, method="generated fixture",
                     sample_times_s=(1.0,), rss_bytes=(100,)),
        3.0, end_to_end_timings=TimingTrace((0.9, 1.9), (0.2, 0.2), 0, scope="end_to_end"),
        quality_metric="top1_accuracy", quality=1.0, schema_version=7,
        dataset_manifest=to_dict(manifest),
        classification=ClassificationTrace(((2.0, 0.0), (0.0, 2.0))),
    )
    return tmp_path, record


def test_classification_record_rejects_quality_or_evidence_forgery(classified):
    _, record = classified
    with pytest.raises(ValueError, match="quality disagrees"):
        replace(record, quality=0.5)
    with pytest.raises(ValueError, match="sizes differ"):
        replace(record, classification=ClassificationTrace(((1.0, 0.0),)))
    with pytest.raises(ValueError, match="requires CPU classification"):
        replace(record, classification=None)
    with pytest.raises(ValueError, match="power/energy unavailable"):
        replace(record, config=replace(record.config, power=PowerSettings()))
    with pytest.raises(ValueError):
        ClassificationTrace(((float("nan"), 0.0),))


def test_classification_store_roundtrip_and_private_guard(classified):
    pytest.importorskip("matplotlib")
    root, record = classified
    reports = render_reports([record])
    assert b"ImageNet" not in reports["report.md"]
    assert b"power/energy unavailable" in reports["report.md"]
    store = ResultStore(root)
    run = store.write(record, reports=reports)
    assert store.read(run) == record
    with pytest.raises(FileExistsError):
        store.write(record, reports=reports)
    changed = json.loads(json.dumps(record.dataset_manifest))
    changed["source_manifest_path"] = "private/source.json"
    from edge_ai.utils.serialization import from_dict

    manifest = from_dict(ClassificationManifest, changed)
    config = replace(record.config, workload=replace(
        record.config.workload, source_id=manifest.source_manifest_path,
        manifest_sha256=manifest.digest(),
    ))
    private = replace(record, run_id="another_run", config=config, dataset_manifest=changed)
    with pytest.raises(ValueError, match="private source"):
        store.write(private, reports=reports)


def test_letterbox_preserves_whole_input_and_input_hashes(tmp_path):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    source = tmp_path / "source.json"
    source.write_text("{}")
    path = tmp_path / "wide.png"
    Image.new("RGB", (24, 8), (255, 0, 0)).save(path)
    manifest = ClassificationManifest(
        "generated", "train", 7, ("a", "b"),
        (LabeledImage("wide.png", sha256_file(path), 0),), ImageTransform((8, 8)),
        "source.json", sha256_file(source),
    )
    manifest.verify(tmp_path)
    pixels, label = manifest.batch(tmp_path, 0)
    assert pixels.shape == (1, 3, 8, 8) and pixels.dtype == np.float32 and label == 0
    assert (pixels[0, :, 0, :] == -1).all()
    assert (pixels[0, 0, 3, :] == 1).all()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        manifest.verify(tmp_path)
