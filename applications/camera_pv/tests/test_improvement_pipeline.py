import json
from dataclasses import replace

import pytest


def test_frozen_protocol_validation_threshold_and_fresh_matched_evaluation(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("matplotlib")
    Image = pytest.importorskip("PIL.Image")
    from applications.camera_pv import benchmark, improvement, pklot, train
    from applications.camera_pv.model import WIDE_ARCHITECTURE
    from edge_ai.records.store import ResultStore
    from edge_ai.utils.provenance import Provenance

    fake = Provenance("a" * 40, True, "2026-12-06T00:00:00+00:00",
                      {"fixture": "1", "onnxruntime": "fixture"})
    for module in (pklot, train, benchmark, improvement):
        monkeypatch.setattr(module, "capture_provenance", lambda *a, **k: fake)
    days = {"2013-01-01": "train", "2013-01-02": "validation", "2013-01-03": "test"}
    root = tmp_path / "data/raw"
    for index, day in enumerate((*days, "2013-01-04")):
        directory = root / "UFPR05/Sunny" / day
        directory.mkdir(parents=True)
        path = directory / f"{day}_10_00_00.png"
        image = Image.new("RGB", (16, 8), (index, 0, 255))
        image.paste((255, 0, 0), (8, 0, 16, 8))
        image.save(path)
        xml = '<parking id="ufpr05">'
        for slot in (1, 2):
            left = (slot - 1) * 8
            xml += f'<space id="{slot}" occupied="{slot - 1}"><contour>'
            for x, y in ((left, 0), (left + 6, 0), (left + 6, 6), (left, 6)):
                xml += f'<point x="{x}" y="{y}"/>'
            xml += '</contour></space>'
        path.with_suffix(".xml").write_text(xml + "</parking>", encoding="utf-8")
    data = pklot.prepare_subset(tmp_path, root, pklot.Selection("UFPR05", (1, 2), days, 1),
                                source_description="generated development fixture")
    tiny = train.train(tmp_path, data, train.TrainingSpec(epochs=1, training_threads=1))
    spec = train.TrainingSpec(epochs=1, training_threads=1, architecture=WIDE_ARCHITECTURE)
    selection = pklot.Selection("UFPR05", (1, 2), {"2013-01-04": "test"}, 1,
                                purpose="evaluation_only")
    train.write_json(tmp_path / "config.json", spec)
    train.write_json(tmp_path / "selection.json", selection)
    train.write_json(tmp_path / "plan.json", {
        "baseline_trained": tiny.relative_to(tmp_path).as_posix(),
        "development_data": data.relative_to(tmp_path).as_posix(),
        "training_config": "config.json", "fresh_selection": "selection.json",
        "threshold_rule": {"max_error_among_predicted_free": 0.01, "min_recall_free": 0.5,
                           "min_predicted_free": 1, "minimum_threshold": 0.5},
    })
    protocol = improvement.freeze(tmp_path, tmp_path / "plan.json")
    wide = train.train(tmp_path, data, spec)
    validation = benchmark.benchmark(tmp_path, wide, split="validation")
    decision = improvement.calibrate(tmp_path, protocol, validation)
    fresh = pklot.prepare_subset(tmp_path, root, selection,
                                 source_description="generated fresh fixture")
    evaluation = improvement.prepare_evaluation(tmp_path, protocol, fresh)
    tiny_run = benchmark.benchmark(tmp_path, tiny, evaluation=evaluation)
    wide_run = benchmark.benchmark(tmp_path, wide, evaluation=evaluation, baseline=tiny_run)
    output = improvement.assess(tmp_path, protocol, decision, tiny_run, wide_run)
    report, private = improvement.read_document(tmp_path, output, "assessment.json")
    assert not private and report["fresh_days"] == ["2013-01-04"]
    assert set(report["rows"]) == {"tiny_argmax", "wide_argmax", "wide_threshold"}
    assert report["rows"]["wide_argmax"]["count"] == 2
    assert type(report["fresh_constraints_met"]) is bool
    record = ResultStore(tmp_path).read(wide_run)
    assert record.config.baseline_id == ResultStore(tmp_path).read(tiny_run).run_id
    assert set(record.config.changed_components) == {"model"}
    # A test manifest from development cannot be relabeled as the fresh holdout.
    with pytest.raises(ValueError, match="selection differs"):
        improvement.prepare_evaluation(tmp_path, protocol, data)
    manifest = json.loads(evaluation.read_text())
    manifest["samples"][0]["path"] = manifest["samples"][0]["path"].replace(
        "2013-01-04", "2013-01-01",
    )
    train.write_json(tmp_path / "leaked.json", manifest)
    with pytest.raises(ValueError, match="overlap training/validation"):
        benchmark.benchmark(tmp_path, tiny, evaluation=tmp_path / "leaked.json")
    # Matching architecture alone cannot authorize a different training recipe.
    frozen, _ = improvement.read_document(tmp_path, protocol, "protocol.json")
    frozen["training_config"]["epochs"] += 1
    mismatched = improvement.reserve(tmp_path, "camera_pv_protocol", False)
    train.write_json(mismatched / "protocol.json", frozen)
    improvement.finish(mismatched, ("protocol.json",))
    with pytest.raises(ValueError, match="training recipe/checkpoint"):
        improvement.calibrate(tmp_path, mismatched, validation)
    # Assessment must retain the exact model used to select the threshold.
    original_read = ResultStore.read

    def swapped_weights(store, path):
        value = original_read(store, path)
        if path == wide_run:
            value = replace(value, config=replace(value.config, model=replace(
                value.config.model, weights_digest="f" * 64,
            )))
        return value

    monkeypatch.setattr(ResultStore, "read", swapped_weights)
    with pytest.raises(ValueError):
        improvement.assess(tmp_path, protocol, decision, tiny_run, wide_run)
