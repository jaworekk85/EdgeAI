"""Deterministic augmentation, TRAIN-only guards and VAL-only selection floors."""

import copy
import json
from types import SimpleNamespace

import pytest

from applications.camera_pv.esp32_recovery import eligible, selection_key
from applications.camera_pv.esp32_recovery_data import RecoveryData, augment_frame, augmentation


def test_augmentation_is_epoch_example_deterministic_and_bounded():
    values = [augmentation(7, 1, i) for i in range(50)]
    assert values == [augmentation(7, 1, i) for i in range(50)]
    assert len({json.dumps(v, sort_keys=True) for v in values}) > 10
    assert any(v["mode"] == "clean" for v in values)
    assert values != [augmentation(7, 2, i) for i in range(50)]
    assert all(
        0.65 <= v["brightness"] <= 1.35
        and 0.65 <= v["contrast"] <= 1.25
        and v["dx"] == 0
        and v["dy"] == 0
        and abs(v["degrees"]) <= 1
        for v in values
    )


def test_full_frame_photometric_order_and_identity_do_not_mutate_source():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    pixels = np.full((16, 16, 3), 200, dtype=np.uint8)
    before = pixels.copy()
    spec = {"brightness": 0.7, "contrast": 0.7, "dx": 0, "dy": 0, "degrees": 0}
    result, valid = augment_frame(pixels, spec)
    assert (result == 136).all() and valid.all()
    np.testing.assert_array_equal(pixels, before)
    result, _ = augment_frame(pixels, {**spec, "brightness": 1.0, "contrast": 1.0})
    np.testing.assert_array_equal(result, pixels)


def test_nontrain_rows_and_early_test_decoding_refused():
    obj = object.__new__(RecoveryData)
    obj.training = SimpleNamespace(rows=[{"role": "test", "camera": "PUCPR"}])
    with pytest.raises(ValueError, match="non-TRAIN"):
        obj.train(0, 1)
    obj.test_enabled = False
    with pytest.raises(ValueError, match="gate"):
        obj.pixels({"role": "test"}, "test")


def metric(ba=0.99, recall=0.98, risk=0.005):
    return {
        "balanced_accuracy": ba,
        "loss": 0.1,
        "summary": {
            "pooled": {
                "recall_free_all_targets": recall,
                "conditional": {"threshold": {"error_fraction_among_predicted_free": risk}},
            }
        },
    }


def test_clean_floors_and_worst_condition_selection():
    source = {"clean": metric(), "darker": metric(0.8)}
    assert eligible(source, source, 0.01)
    candidate = {"clean": metric(), "darker": metric(0.9)}
    assert eligible(candidate, source, 0.01)
    assert selection_key(candidate) > selection_key(source)
    for changed in [metric(0.97), metric(recall=0.95), metric(risk=0.02)]:
        bad = copy.deepcopy(candidate)
        bad["clean"] = changed
        assert not eligible(bad, source, 0.01)


def test_bank_without_weather_uses_bound_raw_metadata(tmp_path, monkeypatch):
    import applications.camera_pv.esp32_recovery as recovery

    torch = pytest.importorskip("torch")
    (tmp_path / "protocol.json").write_text("{}")
    rows = [
        {
            "role": "validation",
            "camera": "PUCPR",
            "timestamp": "2012-09-19T10:28:28",
            "slot_id": i + 1,
            "label": i,
        }
        for i in range(2)
    ]
    data = SimpleNamespace(
        frames={("PUCPR", rows[0]["timestamp"]): {"weather": "Sunny"}},
        gs={"1": {"box": [0, 0, 2, 2]}, "2": {"box": [0, 0, 2, 2]}},
        evaluated=lambda row, condition, role: (torch.tensor([[2.0, 0.0]]), "a" * 64),
    )
    monkeypatch.setattr(
        recovery, "native_executor", lambda graph: SimpleNamespace(forward=lambda x: [x])
    )
    monkeypatch.setattr(recovery, "parameters_digest", lambda graph: "b" * 64)
    monkeypatch.setattr(recovery, "grid_digest", lambda graph: "c" * 64)
    p = {
        "conditions": [{"name": "clean"}],
        "threshold": 0.67,
        "rule": {
            "max_error_among_predicted_free": 0.01,
            "min_predicted_free": 1,
            "min_recall_free": 0.9,
        },
    }
    result = recovery.evaluated(
        tmp_path, tmp_path, p, None, data, rows, "validation", 0, lambda: False
    )
    assert result["clean"]["summary"]["by_weather"]["Sunny"]["total"] == 2
    assert result["clean"]["balanced_accuracy"] == 0.5
