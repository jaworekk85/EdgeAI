import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from applications.camera_pv import improvement, pklot

RULE = {"max_error_among_predicted_free": 0.0, "min_recall_free": 0.5,
        "min_predicted_free": 1, "minimum_threshold": 0.5}


def test_threshold_preserves_recall_subject_to_risk_and_support():
    result = improvement.select_threshold([0, 0, 1, 1], [0.9, 0.8, 0.85, 0.1], RULE)
    assert result["threshold"] == 0.9
    assert result["metrics"]["recall_free"] == 0.5
    assert result["metrics"]["false_free_count"] == 0
    # Identical predictions at several thresholds: choose the lower threshold.
    relaxed = {**RULE, "max_error_among_predicted_free": 0.34}
    result = improvement.select_threshold([0, 0, 1, 1], [0.9, 0.8, 0.85, 0.1], relaxed)
    assert result["threshold"] == 0.5 and result["metrics"]["recall_free"] == 1


def test_threshold_cannot_pass_by_predicting_always_occupied_or_ignoring_support():
    for scores, rule in (([0.2, 0.1, 0.9, 0.8], RULE),
                         ([0.9, 0.8, 0.85, 0.1], {**RULE, "min_predicted_free": 2})):
        result = improvement.select_threshold([0, 0, 1, 1], scores, rule)
        assert result == {"status": "no_feasible_threshold", "threshold": None, "metrics": None}


@pytest.mark.parametrize("labels,scores", [([0], [0.5]), ([0, 1], [0.5]),
                                        ([0, 1], [float("nan"), 0.5]),
                                        ([0, 1], [1.01, 0.5])])
def test_threshold_rejects_missing_classes_and_invalid_scores(labels, scores):
    with pytest.raises(ValueError):
        improvement.select_threshold(labels, scores, RULE)


def test_evaluation_only_selection_is_explicit_and_never_used_for_training():
    selection = pklot.Selection("UFPR05", (1,), {"2013-04-11": "test"}, 1,
                                purpose="evaluation_only")
    with pytest.raises(ValueError):
        replace(selection, purpose="development")
    with pytest.raises(ValueError):
        replace(selection, day_splits={"2013-04-11": "test", "2013-04-12": "train"})


def test_document_integrity_and_exclusive_output(tmp_path):
    output = improvement.reserve(tmp_path, "camera_pv_protocol", False)
    improvement.write_json(output / "protocol.json", {"test": 1})
    improvement.finish(output, ("protocol.json",))
    assert improvement.read_document(tmp_path, output, "protocol.json") == ({"test": 1}, False)
    with pytest.raises(FileExistsError):
        improvement.write_json(output / "protocol.json", {})
    (output / "protocol.json").write_text(json.dumps({"test": 2}))
    with pytest.raises(ValueError, match="hash/path"):
        improvement.read_document(tmp_path, output, "protocol.json")


def test_calibration_and_diagnostics_never_fit_on_test(tmp_path, monkeypatch):
    record = SimpleNamespace(config=SimpleNamespace(workload=SimpleNamespace(split="test")))
    monkeypatch.setattr(improvement, "read_document", lambda *a: ({}, False))
    monkeypatch.setattr(improvement.ResultStore, "read", lambda *a: record)
    with pytest.raises(ValueError, match="validation, never test"):
        improvement.calibrate(tmp_path, Path("protocol"), Path("run"))
    with pytest.raises(ValueError, match="validation only"):
        improvement.audit(tmp_path, Path("run"))
