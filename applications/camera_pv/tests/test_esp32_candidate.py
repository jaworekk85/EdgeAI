"""Native replay probes must reject numerical drift and preserve completed studies."""

import json

import pytest

from applications.camera_pv.esp32_candidate import build_candidate, collect
from applications.camera_pv.improvement import reference
from edge_ai.utils.artifacts import sha256_file


def test_candidate_build_refuses_completed_or_outside_workspace_before_sdk(tmp_path):
    completed = tmp_path / "done"
    completed.mkdir()
    (completed / "complete.json").write_text("{}")
    for path in (completed, tmp_path.parent / "outside"):
        with pytest.raises(ValueError, match="cannot be built"):
            build_candidate(tmp_path, path)


@pytest.mark.parametrize("corrupt", ["input", "output", "self", "completion", "capture"])
def test_candidate_collect_rejects_bad_native_evidence(tmp_path, corrupt):
    out = tmp_path / "probe"
    attempt = out / "system_attempt_1"
    (attempt / "web").mkdir(parents=True)
    (out / "project/build").mkdir(parents=True)
    for path in (attempt / "web/firmware.bin", out / "project/build/merged-binary.bin"):
        path.write_bytes(b"same firmware")
    model = tmp_path / "model.bin"
    model.write_bytes(b"unchanged")
    p = {
        "code": [],
        "project_files": [],
        "libraries": [],
        "model": reference(tmp_path, model),
        "graph": reference(tmp_path, model),
        "cases": [
            {
                "index": 0,
                "frame_crc": 123,
                "input_crc": 456,
                "expected_codes": [10, -5],
                "free_decision": 1,
            }
        ],
    }
    (out / "protocol.json").write_text(json.dumps(p))
    (out / "protocol.complete.json").write_text(
        json.dumps({"sha256": sha256_file(out / "protocol.json")})
    )
    text = "SYS_SELF_TEST 0\nSYS_INPUT 0 123 456\nSYS_RESULT 0 10 -5 1\nSYS_DONE 2 0\n"
    if corrupt == "input":
        text = text.replace("123 456", "123 457")
    if corrupt == "output":
        text = text.replace("10 -5", "11 -5")
    if corrupt == "self":
        text = text.replace("SYS_SELF_TEST 0", "SYS_SELF_TEST 1")
    if corrupt == "completion":
        text = text.replace("SYS_DONE 2 0", "SYS_DONE 2 1")
    (attempt / "uart.log").write_text(text)
    (attempt / "browser_result.json").write_text(
        json.dumps({"status": "done", "camera_capture": corrupt == "capture"})
    )
    match = {
        "input": "CRC",
        "output": "output",
        "self": "self-test",
        "completion": "completion",
        "capture": "replay",
    }[corrupt]
    with pytest.raises(ValueError, match=match):
        collect(tmp_path, out)
    assert not (out / "complete.json").exists()
