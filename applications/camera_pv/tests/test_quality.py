import json
from dataclasses import replace

import pytest

from applications.camera_pv import pklot, train
from edge_ai.utils.serialization import to_dict


def test_polygon_mask_and_checkpoint_target_do_not_rely_on_argmax_accuracy():
    Image = pytest.importorskip("PIL.Image")
    image = Image.new("RGB", (6, 6), (255, 100, 50))
    polygon = ((0, 0), (5, 0), (0, 5))
    masked = pklot.crop_slot(image, (0, 0, 6, 6), polygon, "polygon_mask")
    assert masked.getpixel((1, 1)) == (255, 100, 50)
    assert masked.getpixel((5, 5)) == (0, 0, 0)
    assert pklot.crop_slot(image, (0, 0, 6, 6), polygon, "box").getpixel((5, 5)) != (0, 0, 0)
    a = {"balanced_accuracy": 0.99, "operating_point": {"metrics": None}}
    b = {"balanced_accuracy": 0.8, "operating_point": {"metrics": {
        "recall_free": 0.6, "error_fraction_among_predicted_free": 0.0,
    }}}
    assert train.checkpoint_key(b, 1, "free_recall_at_risk") > train.checkpoint_key(
        a, 0.1, "free_recall_at_risk",
    )


def test_masked_int8_pipeline_separates_checkpoint_threshold_and_test(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("matplotlib")
    Image = pytest.importorskip("PIL.Image")
    from applications.camera_pv import benchmark, quality
    from applications.camera_pv.model import WIDE_ARCHITECTURE
    from edge_ai.records.store import ResultStore
    from edge_ai.utils.provenance import Provenance

    fake = Provenance("a" * 40, True, "2026-12-06T00:00:00+00:00",
                      {"fixture": "1", "onnxruntime": __import__("onnxruntime").__version__})
    for module in (pklot, train, benchmark, quality):
        monkeypatch.setattr(module, "capture_provenance", lambda *a, **k: fake)
    root = tmp_path / "data/raw"
    for index in range(1, 6):
        day = f"2014-01-{index:02d}"
        directory = root / "UFPR05/Sunny" / day
        directory.mkdir(parents=True)
        path = directory / f"{day}_10_00_00.png"
        image = Image.new("RGB", (16, 8), (index, 0, 255))
        image.paste((255, index, 0), (8, 0, 16, 8))
        image.save(path)
        xml = '<parking id="ufpr05">'
        for slot in (1, 2):
            left = (slot - 1) * 8
            xml += f'<space id="{slot}" occupied="{slot - 1}"><contour>'
            for x, y in ((left, 0), (left + 6, 0), (left, 6)):
                xml += f'<point x="{x}" y="{y}"/>'
            xml += '</contour></space>'
        path.with_suffix(".xml").write_text(xml + "</parking>", encoding="utf-8")
    old_selection = pklot.Selection("UFPR05", (1, 2), {
        "2014-01-01": "train", "2014-01-02": "validation", "2014-01-03": "test",
    }, 1)
    old_data = pklot.prepare_subset(tmp_path, root, old_selection, source_description="fixture")
    baseline = train.train(tmp_path, old_data, train.TrainingSpec(epochs=1, training_threads=1))
    development = replace(old_selection, day_splits={
        "2014-01-01": "train", "2014-01-02": "validation", "2014-01-03": "calibration",
    }, purpose="development_only", crop_mode="polygon_mask")
    fresh = replace(development, day_splits={"2014-01-04": "test"}, purpose="evaluation_only")
    spec = train.TrainingSpec(epochs=1, training_threads=1, architecture=WIDE_ARCHITECTURE,
                              checkpoint_rule="free_recall_at_risk")
    plan = {"baseline_trained": baseline.relative_to(tmp_path).as_posix(),
            "baseline_decision": "old_decision.json", "development_selection": "dev.json",
            "fresh_selection": "fresh.json", "training_config": "config.json",
            "threshold_rule": {"max_error_among_predicted_free": 0.01, "min_recall_free": 0.5,
                               "min_predicted_free": 50, "minimum_threshold": 0.5},
            "quantization": {"calibration_samples": 2, "max_accuracy_drop_pp": 1.0}}
    for name, value in (("dev.json", development), ("fresh.json", fresh), ("config.json", spec),
                        ("plan.json", plan), ("old_decision.json", {"threshold": 0.5})):
        train.write_json(tmp_path / name, value)
    (tmp_path / "applications/camera_pv").mkdir(parents=True)
    for name in ("official_selection.json", "fresh_selection.json", "sample_selection.json"):
        train.write_json(tmp_path / "applications/camera_pv" / name, {"day_splits": {}})
    protocol = quality.freeze(tmp_path, tmp_path / "plan.json")
    data = pklot.prepare_subset(tmp_path, root, development, source_description="fixture")
    assert pklot.verify_subset(tmp_path, data).schema_version == 3
    trained = quality.train_frozen(tmp_path, protocol, data)
    assets = train.load_trained(tmp_path, trained)
    assert set(assets["manifests"]) == {"train", "validation", "calibration"}
    compressed = quality.quantize(tmp_path, protocol, trained)
    quantized_assets = train.load_trained(tmp_path, compressed)
    assert quantized_assets["precision"] == "int8"
    assert quantized_assets["nominal"]["details"]["kernel_evidence"]["operator_counts"]
    decisions = [quality.decide(tmp_path, protocol, p) for p in (trained, compressed)]
    evaluation = quality.prepare_fresh(tmp_path, protocol, root)
    old_run = benchmark.benchmark(tmp_path, baseline, evaluation=evaluation / "box.json")
    new_run = benchmark.benchmark(tmp_path, trained, evaluation=evaluation / "masked.json")
    int8_run = benchmark.benchmark(tmp_path, compressed, evaluation=evaluation / "masked.json",
                                    baseline=new_run)
    record = ResultStore(tmp_path).read(int8_run)
    assert record.schema_version == 7 and record.config.model.precision == "int8"
    assert record.energy is None and set(record.config.changed_components) == {"compression"}
    with pytest.raises(ValueError, match="parameter budget"):
        train.train(tmp_path, data, replace(spec, max_parameters=1))
    evidence = record.config.model.compression.details.kernel_evidence
    forged_details = replace(record.config.model.compression.details,
                             kernel_evidence=replace(evidence, runtime_version="forged"))
    with pytest.raises(ValueError, match="lineage"):
        replace(record, config=replace(record.config, model=replace(
            record.config.model, compression=replace(record.config.model.compression,
                                                     details=forged_details),
        )))
    result = quality.assess(tmp_path, protocol, decisions, [old_run, new_run, int8_run])
    report = json.loads((result / "assessment.json").read_text())
    assert set(report["rows"]) == {n + s for n in ("old_box", "new_fp32", "new_int8")
                                  for s in ("_argmax", "_threshold")}
    # Calibration evidence cannot be swapped for fitting data with identical transforms.
    from edge_ai.compression.recipe import CompressionDetails
    from edge_ai.datasets.classification import ClassificationManifest
    from edge_ai.utils.serialization import from_dict

    details = from_dict(CompressionDetails, quantized_assets["nominal"]["details"])
    calibration = details.calibration_manifest
    with pytest.raises(ValueError, match="overlaps"):
        details.validate_evaluation(replace(calibration, split="test"))
    modified = to_dict(record.dataset_manifest)
    modified["transform"]["size"] = [32, 32]
    with pytest.raises(ValueError, match="transforms or classes"):
        details.validate_evaluation(from_dict(ClassificationManifest, modified))
