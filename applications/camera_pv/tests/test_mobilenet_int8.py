"""INT8 role boundaries, exact calibration tensors and fixed paired evaluation."""

import hashlib

import pytest

from applications.camera_pv.mobilenet_int8 import (
    export_manifest,
    require_decision,
    require_paired,
    training_indices,
)
from applications.camera_pv.multiview import select_threshold
from applications.camera_pv.train import write_json


def test_scale_selection_preserves_train_roles_and_uniform_camera_class_support():
    rows = [
        dict(camera=c, label=y, role="train")
        for c in ("UFPR05", "CNR01")
        for y in (0, 1)
        for _ in range(5)
    ]
    selected = training_indices(rows, 3)
    assert len(selected) == len(set(selected)) == 12
    for camera in ("UFPR05", "CNR01"):
        for label in (0, 1):
            assert (
                sum(rows[i]["camera"] == camera and rows[i]["label"] == label for i in selected)
                == 3
            )
    with pytest.raises(ValueError, match="TRAIN"):
        training_indices([{**r, "role": "calibration"} for r in rows], 3)
    with pytest.raises(ValueError, match="insufficient"):
        training_indices(rows, 6)


def test_png_adapter_preserves_every_normalized_input_byte_and_source_role(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from applications.camera_pv.transfer_data import Bank, normalize

    pixels = np.random.default_rng(7).integers(0, 256, (2, 3, 96, 96), dtype=np.uint8)
    rows = [
        dict(
            camera="UFPR05",
            timestamp=str(i),
            slot_id=1,
            label=i,
            role="train",
            input_sha256=hashlib.sha256(normalize(pixels[i : i + 1]).numpy().tobytes()).hexdigest(),
        )
        for i in range(2)
    ]
    source = tmp_path / "source"
    source.mkdir()
    write_json(source / "bank.json", {"rows": rows})
    bank = Bank(pixels, rows, source)
    output = tmp_path / "adapter"
    output.mkdir()
    manifest, saved = export_manifest(tmp_path, bank, [0, 1], "train", output)
    manifest.verify(tmp_path)
    assert manifest.split == "train" and [r["bank_index"] for r in saved] == [0, 1]
    for i, row in enumerate(rows):
        value, label = manifest.batch(tmp_path, i)
        assert label == i
        assert hashlib.sha256(value.tobytes()).hexdigest() == row["input_sha256"]
    with pytest.raises(ValueError, match="relabel"):
        export_manifest(tmp_path, bank, [0], "validation", output)


def test_quantized_threshold_requires_matching_model_and_calibration_only_evidence():
    rule = dict(
        minimum_threshold=0.5,
        max_error_among_predicted_free=0.01,
        min_recall_free=0.5,
        min_predicted_free=1,
    )
    rows = [
        dict(camera="A", label=0, free_score=0.95, role="calibration"),
        dict(camera="A", label=1, free_score=0.05, role="calibration"),
    ]
    decision = {
        **select_threshold(rows, rule),
        "predictions": rows,
        "rule": rule,
        "prepared": {"path": "model", "sha256": "a" * 64},
    }
    require_decision(decision, decision["prepared"], rule)
    with pytest.raises(ValueError, match="another model"):
        require_decision(decision, {"path": "other"}, rule)
    with pytest.raises(ValueError, match="differs"):
        require_decision({**decision, "threshold": 0.99}, decision["prepared"], rule)
    bad = [{**r, "role": "test"} for r in rows]
    with pytest.raises(ValueError, match="calibration sources"):
        require_decision({**decision, "predictions": bad}, decision["prepared"], rule)


def test_precision_comparison_rejects_pixel_changes_and_reordered_targets():
    rows = [
        dict(camera="UFPR05", timestamp=str(i), slot_id=1, label=i, input_sha256="a" * 64)
        for i in range(2)
    ]
    require_paired(rows, rows)
    with pytest.raises(ValueError, match="identical ordered"):
        require_paired(rows, rows[::-1])
    with pytest.raises(ValueError, match="model-input bytes"):
        require_paired(rows, [{**r, "input_sha256": "b" * 64} for r in rows])
