"""A pause cannot become consent to start the next queued stage."""

import json

import pytest

from applications.camera_pv.esp32_checkpoints import controls
from applications.camera_pv.esp32_recovery_queue import active, note, wait_stage


def test_pause_after_completion_is_still_pause_before_next_stage(tmp_path, monkeypatch):
    import applications.camera_pv.esp32_recovery_queue as queue

    (tmp_path / "complete.json").write_text("{}")
    requested = []
    monkeypatch.setattr(queue, "request_pause", lambda path: requested.append(path))
    assert wait_stage(tmp_path, lambda: True) == "paused"
    assert requested == [tmp_path]


def test_failed_or_unstarted_stage_does_not_count_as_complete(tmp_path):
    assert wait_stage(tmp_path, lambda: False) == "incomplete"


def test_stale_worker_pid_is_not_waited_forever(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    root = controls(tmp_path)
    root.mkdir(parents=True)
    (root / "worker.lock").write_text(json.dumps({"pid": 999999, "created": 0}))

    def missing(pid):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(psutil, "Process", missing)
    assert not active(tmp_path)
    assert wait_stage(tmp_path, lambda: False) == "incomplete"


def test_status_updates_replace_only_one_small_progress_block(tmp_path):
    path = tmp_path / "STATUS.md"
    path.write_text("# Current status\n\n## Limits and next work\n\nHistorical evidence stays.\n")
    note(tmp_path, "running")
    note(tmp_path, "complete")
    result = path.read_text()
    assert "Historical evidence stays." in result
    assert "running" not in result and result.count("complete") == 1
    assert result.count("<!-- esp32-recovery-progress -->") == 1
