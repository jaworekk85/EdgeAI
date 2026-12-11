"""Selection gate, chained-warp support and relative-motion accounting."""

import json

import pytest

from applications.camera_pv.alignment import AlignmentResult, AlignmentSpec, CameraAligner
from applications.camera_pv.esp32_recovery_followup import (
    collect_identities,
    consistency,
    freeze,
    load,
    motion_matrix,
    rectify_supported,
)


def test_unselected_or_unsealed_parent_cannot_freeze_test_followup(tmp_path):
    parent = tmp_path / "artifacts/camera_pv_esp32_recovery/pending"
    parent.mkdir(parents=True)
    protocol = parent / "protocol.json"
    protocol.write_text("{}")
    from edge_ai.utils.artifacts import sha256_file

    (parent / "protocol.complete.json").write_text(json.dumps({"sha256": sha256_file(protocol)}))
    with pytest.raises(FileNotFoundError):
        freeze(tmp_path, parent)
    assert not (tmp_path / "artifacts/camera_pv_esp32_recovery_followup").exists()


def test_followup_refuses_changed_protocol(tmp_path):
    out = tmp_path / "artifacts/camera_pv_esp32_recovery_followup/prepared"
    out.mkdir(parents=True)
    (out / "protocol.json").write_text("{}")
    (out / "protocol.complete.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="protocol changed"):
        load(tmp_path, out)


def test_prior_identity_collection_includes_both_input_preparations_and_full_frames():
    inputs, frames = set(), set()
    collect_identities(
        {
            "rows": [
                {"input_sha256": "a"},
                {"input_sha256": ["b", "c"]},
                {"paired_input_sha256": ["d", "e"]},
            ],
            "frame": {"camera": "PUCPR", "timestamp": "2012-01-01", "image": {"sha256": "f"}},
        },
        inputs,
        frames,
    )
    assert inputs == {"a", "b", "c", "d", "e"}
    assert frames == {"f"}


def test_rectification_never_restores_missing_acquisition_pixels():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = np.full((80, 120, 3), 180, np.uint8)
    mask = np.full((80, 120), 255, np.uint8)
    aligner = CameraAligner(image, mask, AlignmentSpec())
    truth = np.float64([[1, 0, 4], [0, 1, -3]])
    moved = cv2.warpAffine(image, truth, (120, 80))
    valid = cv2.warpAffine(np.ones((80, 120), np.float32), truth, (120, 80)) >= 1
    valid[40, 50] = False  # Interior acquisition failure must survive inverse warping too.
    result = AlignmentResult(True, "accepted", tuple(map(tuple, truth)))
    _, support = rectify_supported(aligner, moved, valid, result)
    assert not support[43, 46]
    assert not support.all()
    assert support[30, 30]


def test_relative_consistency_composes_motion_in_current_coordinates():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    condition = {"degrees": 1.0, "dx": -4, "dy": 4}
    clean_matrix = np.float64([[1, 0, 2], [0, 1, -1]])
    clean = {"accepted": True, "reference_to_current": clean_matrix.tolist()}
    truth = (
        np.vstack([motion_matrix(condition), [0, 0, 1]]) @ np.vstack([clean_matrix, [0, 0, 1]])
    )[:2]
    moved = {"accepted": True, "reference_to_current": truth.tolist()}
    errors = consistency(clean, moved, condition, [[20, 20], [1100, 600]])
    assert errors["max_pixels"] < 1e-10
    assert consistency({"accepted": False}, moved, condition, [[20, 20]]) is None
