"""Checkpoint restart, exclusive ownership, stale control and stress validity tests."""

import os

import pytest

from applications.camera_pv.esp32_checkpoints import (
    Journal,
    controls,
    durable_json,
    pause_requested,
    process_case,
    request_pause,
    worker,
)
from applications.camera_pv.esp32_conditions import summary, transform, usable


def test_pause_flushes_partial_chunk_and_resume_does_not_repeat_examples(tmp_path):
    journal = Journal(tmp_path, tmp_path / "case", "a" * 64, "one")
    calls = []

    def compute(i):
        calls.append(i)
        return {"index": i, "result": 10 + i}

    assert not process_case(journal, 10, compute, lambda: len(calls) == 3, lambda: None)
    assert [r["index"] for r in journal.read()] == [0, 1, 2]
    committed = {p: p.read_bytes() for p in (tmp_path / "case").rglob("*") if p.is_file()}
    assert process_case(journal, 10, compute, lambda: False, lambda: None)
    assert calls == list(range(10))
    assert [r["result"] for r in journal.read()] == list(range(10, 20))
    assert all(p.read_bytes() == value for p, value in committed.items())
    assert process_case(journal, 10, compute, lambda: False, lambda: None)
    assert calls == list(range(10))


def test_corrupt_checkpoint_rejected_before_computation_and_unsealed_write_preserved(tmp_path):
    journal = Journal(tmp_path, tmp_path / "case", "a" * 64, "one")
    journal.append([{"index": 0}])
    interrupted = tmp_path / "case/interrupted"
    interrupted.mkdir()
    (interrupted / "rows.json").write_text("partial")
    assert journal.read() == [{"index": 0}]
    path = next(p for p in (tmp_path / "case").glob("*/rows.json") if p.parent != interrupted)
    path.write_text("corrupt")
    calls = []
    with pytest.raises(ValueError, match="hash"):
        process_case(journal, 3, lambda i: calls.append(i), lambda: False, lambda: None)
    assert not calls
    assert (interrupted / "rows.json").read_text() == "partial"


def test_checkpoint_overlap_and_other_protocol_rejected(tmp_path):
    journal = Journal(tmp_path, tmp_path / "case", "a" * 64, "one")
    journal.append([{"index": 0}])
    with pytest.raises(ValueError, match="protocol"):
        Journal(tmp_path, journal.path, "b" * 64, "one").read()
    journal.append([{"index": 0}])
    with pytest.raises(ValueError, match="overlap"):
        journal.read()


def test_worker_exclusive_pause_is_session_scoped_and_completion_immutable(tmp_path):
    pytest.importorskip("psutil")
    study = tmp_path / "artifacts/camera_pv_esp32_conditions/run"
    study.mkdir(parents=True)
    with worker(study) as (first, root):
        with pytest.raises(RuntimeError, match="active worker"):
            with worker(study):
                pass
        assert request_pause(study)["status"] == "pause_requested"
        assert pause_requested(root, first)
    with worker(study) as (second, root):
        assert second != first and not pause_requested(root, second)
    (study / "complete.json").write_text("{}")
    before = {p: p.read_bytes() for p in study.rglob("*") if p.is_file()}
    assert request_pause(study)["status"] == "complete"
    with pytest.raises(FileExistsError, match="completed"):
        with worker(study):
            pass
    assert all(p.read_bytes() == content for p, content in before.items())


def test_abandoned_worker_marker_preserved_on_resume(tmp_path):
    pytest.importorskip("psutil")
    study = tmp_path / "artifacts/camera_pv_esp32_conditions/run"
    study.mkdir(parents=True)
    root = controls(study)
    root.mkdir(parents=True)
    durable_json(root / "worker.lock", {"pid": os.getpid(), "created": 0, "session": "old"})
    with worker(study):
        assert len(list(root.glob("abandoned_lock_*.json"))) == 1
    assert not (root / "worker.lock").exists()


def condition(**changes):
    return {"brightness": 10, "contrast": 10, "dx": 0, "dy": 0, "degrees": 0, **changes}


def test_light_transform_identity_clipping_contrast_and_signed_motion():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    source = np.zeros((720, 1280, 3), dtype=np.uint8)
    source[100, 100] = [200, 255, 0]
    clean, valid = transform(source, condition())
    np.testing.assert_array_equal(clean, source)
    assert valid.all()
    brighter, _ = transform(source, condition(brightness=13))
    assert brighter[100, 100].tolist() == [255, 255, 0]
    contrast, _ = transform(source, condition(contrast=7))
    assert contrast[100, 100, 1] == 217 and contrast[100, 100, 2] == 38
    moved, valid = transform(source, condition(dx=4, dy=-4))
    np.testing.assert_array_equal(moved[96, 104], source[100, 100])
    assert not valid[:, :4].any() and not valid[-4:].any()
    assert not usable(valid, [0, 50, 20, 70], (1280, 720))
    assert usable(valid, [50, 50, 70, 70], (1280, 720))
    assert not usable(valid, [-1, 50, 20, 70], (1280, 720))


def test_unknown_is_not_occupied_and_cannot_inflate_free_recall():
    rows = [
        {
            "camera": "PUCPR",
            "timestamp": "one",
            "weather": "Cloudy",
            "label": label,
            "free_score": score,
            "argmax": None if score is None else 0,
        }
        for label, score in [(0, 0.9), (0, None), (1, 0.9)]
    ]
    result = summary(
        rows,
        0.7,
        {"min_predicted_free": 1, "max_error_among_predicted_free": 0.6, "min_recall_free": 0.8},
    )["pooled"]
    assert result["unknown"] == 1 and result["classified"] == 2
    assert result["conditional"]["threshold"]["recall_free"] == 1
    assert result["recall_free_all_targets"] == 0.5
    assert not result["passes_original_rule"]
