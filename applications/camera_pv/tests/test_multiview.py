"""Guard whole-day isolation, per-camera gates and pre-test decision binding."""

import copy
import hashlib

import pytest

from applications.camera_pv import multiview, multiview_data
from applications.camera_pv.improvement import finish, read_document, reference
from applications.camera_pv.train import write_json


def test_split_is_deterministic_disjoint_and_blocks_old_test_dates():
    catalog = {"days": {f"2013-01-{i:02d}": {"frames": 30} for i in range(1, 21)}}
    catalog["days"]["2013-01-21"] = {"frames": 1}
    plan = {
        "min_frames_in_day": 24,
        "test_days_per_camera": 6,
        "validation_days_per_camera": 3,
        "calibration_days_per_camera": 3,
        "frames_per_train_day": 12,
        "frames_per_other_day": 24,
    }
    blocked = {f"2013-01-{i:02d}" for i in range(1, 10)}
    roles = multiview_data.split_days(catalog, blocked, plan)
    assert roles == multiview_data.split_days(catalog, blocked, plan)
    assert len(roles) == 20
    assert sum(r == "test" for r in roles.values()) == 6
    assert all(roles[d] != "test" for d in blocked)
    assert sum(r == "train" for r in roles.values()) == 8
    with pytest.raises(ValueError, match="held-out"):
        multiview_data.split_days(catalog, set(catalog["days"]), plan)
    with pytest.raises(ValueError, match="development"):
        multiview_data.split_days(catalog, blocked, {**plan, "validation_days_per_camera": 20})


@pytest.mark.parametrize("point_tag", ["point", "Point"])
def test_cache_opens_only_requested_role_skips_unlabeled_and_masks(tmp_path, point_tag):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("torch")
    from applications.camera_pv.pklot import crop_slot
    from edge_ai.datasets.classification import ImageTransform

    path = tmp_path / "frame.png"
    image.new("RGB", (20, 20), (200, 100, 50)).save(path)
    xml = tmp_path / "frame.xml"
    slots = "".join(
        (f'<space id="{i}" occupied="{label}">' if label else f'<space id="{i}">') + "<contour>"
        '<point x="2" y="2"/><point x="12" y="2"/>'
        '<point x="2" y="12"/></contour></space>'
        for i, label in ((1, "0"), (2, "1"), (3, ""))
    )
    xml.write_text(
        ('<parking id="ufpr05">' + slots + "</parking>").replace("<point ", f"<{point_tag} ")
    )
    frame = {
        "camera": "UFPR05",
        "timestamp": "2013-01-01T10:00:00",
        "role": "train",
        "image": reference(tmp_path, path),
        "annotation": reference(tmp_path, xml),
    }
    bad_test = {**frame, "role": "test", "image": {"path": "missing.png", "sha256": "a" * 64}}
    tensors, labels, cameras, rows = multiview_data.cache(
        tmp_path,
        {"frames": [frame, bad_test]},
        "train",
        private=False,
    )
    assert tensors.shape == (2, 3, 64, 64)
    assert labels.tolist() == [0, 1] and cameras == ["UFPR05"] * 2
    expected = ImageTransform().apply_image(
        crop_slot(
            image.open(path),
            (2, 2, 13, 13),
            ((2, 2), (12, 2), (2, 12)),
            "polygon_mask",
        )
    )[0]
    assert rows[0]["input_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    with pytest.raises(FileNotFoundError):
        multiview_data.cache(tmp_path, {"frames": [bad_test]}, "test", private=False)


def calibration_rows(camera, free, occupied, score):
    return [
        {"camera": camera, "label": label, "free_score": score}
        for label, count in ((0, free), (1, occupied))
        for _ in range(count)
    ]


RULE = {
    "minimum_threshold": 0.5,
    "max_error_among_predicted_free": 0.01,
    "min_recall_free": 0.5,
    "min_predicted_free": 50,
}


def test_global_threshold_preserves_score_ties_and_checks_every_camera():
    rows = (
        calibration_rows("a", 100, 0, 0.99)
        + calibration_rows("b", 80, 0, 0.98)
        + calibration_rows("a", 0, 20, 0.8)
        + calibration_rows("b", 20, 20, 0.7)
    )
    selected = multiview.select_threshold(rows, RULE)
    assert selected["threshold"] == 0.98
    assert selected["per_camera"]["b"]["recall_free"] == 0.8
    # A large easy camera cannot hide failure of the smaller camera.
    failed = calibration_rows("a", 1000, 1, 0.99) + calibration_rows("b", 10, 10, 0.99)
    assert multiview.select_threshold(failed, RULE)["threshold"] is None
    # Always occupied cannot pass; few high-confidence examples cannot pass either.
    assert (
        multiview.select_threshold(
            calibration_rows("a", 100, 100, 0.1),
            RULE,
        )["status"]
        == "no_feasible_threshold"
    )


def test_checkpoint_uses_worst_camera_before_mean():
    def key(a, b):
        return multiview.selection_key(
            {c: {"loss": 0.1, "metrics": {"balanced_accuracy": v}} for c, v in (("a", a), ("b", b))}
        )

    assert key(0.9, 0.9) > key(1.0, 0.85)


def test_assessment_rejects_mismatched_decision_before_loading_test(tmp_path, monkeypatch):
    trained_dir = tmp_path / "trained"
    trained_dir.mkdir()
    trained = {"data": {"path": "manifest.json", "sha256": "a" * 64}, "onnx": {"sha256": "b" * 64}}
    write_json(trained_dir / "trained.json", trained)
    data = {"plan": {"threshold_rule": RULE}}
    monkeypatch.setattr(multiview, "load_assets", lambda *a: (data, trained, False))

    def forbidden(*args, **kwargs):
        pytest.fail("test loading reached before decision identity gate")

    monkeypatch.setattr(multiview, "cache", forbidden)
    decision_dir = tmp_path / "decision"
    decision_dir.mkdir()
    decision = {
        "trained": reference(tmp_path, trained_dir / "trained.json"),
        "data": copy.deepcopy(trained["data"]),
        "onnx_sha256": "c" * 64,
        "rule": RULE,
    }
    write_json(decision_dir / "decision.json", decision)
    finish(decision_dir, ("decision.json",))
    with pytest.raises(ValueError, match="identity"):
        multiview.assess(tmp_path, tmp_path / "data", trained_dir, decision_dir)


def test_frozen_source_and_code_changes_are_rejected(tmp_path):
    code = tmp_path / "code.py"
    code.write_text("original")
    ref = reference(tmp_path, code)
    multiview.check_refs(tmp_path, [ref], False)
    code.write_text("changed")
    with pytest.raises(ValueError, match="identity"):
        multiview.check_refs(tmp_path, [ref], False)


@pytest.mark.parametrize("private", [False, True])
def test_reader_revision_preserves_selection_and_sources_without_overwrite(
    tmp_path, private, monkeypatch
):
    monkeypatch.setattr(multiview_data, "capture_provenance", lambda *_: {"fixture": True})
    code = tmp_path / "reader.py"
    code.write_text("old reader")
    old_dir = tmp_path / ("private/data" if private else "data")
    old_dir.mkdir(parents=True)
    (old_dir / "raw.xml").write_text("source unchanged")
    source = reference(tmp_path, old_dir / "raw.xml", private=private)
    data = {
        "roles": {"UFPR05": {"2013-01-01": "train"}},
        "frames": [{"annotation": source}],
        "plan": {"seed": 7},
        "inputs": {"raw": source},
        "code": [reference(tmp_path, code)],
    }
    write_json(old_dir / "manifest.json", data)
    write_json(old_dir / "selection.json", {"roles": data["roles"]})
    finish(old_dir, ("manifest.json", "selection.json", "raw.xml"))
    old_identity = reference(tmp_path, old_dir / "manifest.json", private=private)
    code.write_text("corrected reader")
    new_dir = multiview_data.rebind_reader(tmp_path, old_dir)
    revised, is_private = read_document(tmp_path, new_dir, "manifest.json")
    assert is_private is private
    assert revised["frames"] == data["frames"] and revised["roles"] == data["roles"]
    assert revised["plan"] == data["plan"]
    assert revised["code"] == [reference(tmp_path, code)]
    assert revised["inputs"]["source_preparation"] == old_identity
    assert reference(tmp_path, old_dir / "manifest.json", private=private) == old_identity
