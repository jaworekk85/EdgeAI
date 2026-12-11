"""Bounded histogram correction, provenance cache parity and frozen VAL gates."""

import copy
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from applications.camera_pv.contrast_normalization import ContrastSpec, normalize_contrast
from applications.camera_pv.esp32_contrast import FrameInputs, cases, nomination, prediction
from applications.camera_pv.esp32_system import expand565, rgb565


def test_contrast_tools_import_without_optional_vision_runtime():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import applications.camera_pv.esp32_contrast; "
            "assert not any(k in sys.modules for k in ('torch','numpy','cv2','PIL'))",
        ],
        check=True,
    )


def test_flat_noisy_or_already_wide_frame_stays_identical():
    np = pytest.importorskip("numpy")
    for ramp in (np.full(256, 127), np.arange(256) % 8 + 120, np.arange(256)):
        pixels = np.tile(ramp.astype(np.uint8)[None, :, None], (8, 1, 3))
        before = pixels.copy()
        corrected, info = normalize_contrast(
            pixels, np.ones((8, 256), bool), [0, 0, 256, 8], ContrastSpec(sample_stride=1)
        )
        assert info["gain"] == 1
        np.testing.assert_array_equal(corrected, before)
        np.testing.assert_array_equal(pixels, before)
        np.testing.assert_array_equal(rgb565(expand565(rgb565(pixels))), rgb565(pixels))


def test_limited_shared_lut_monotonic_half_up_and_valid_only_statistics():
    np = pytest.importorskip("numpy")
    pixels = np.tile(np.arange(100, 151, dtype=np.uint8)[None, :, None], (8, 1, 3))
    pixels[0] = 0
    pixels[1] = 255
    valid = np.ones(pixels.shape[:2], bool)
    valid[:2] = False
    before = pixels.copy()
    spec = ContrastSpec(sample_stride=1)
    corrected, info = normalize_contrast(pixels, valid, [0, 0, 51, 8], spec)
    assert info["gain"] == 1.5 and info["sample_count"] == 306
    assert 100 <= info["low"] < info["high"] <= 150
    assert (np.diff(corrected[2, :, 0].astype(int)) >= 0).all()
    assert corrected[2, 0, 0] == 86  # half-up(1.5 * (100-127.5) + 127.5)
    assert (corrected[..., 0] == corrected[..., 1]).all()
    assert (corrected[0] == 0).all() and (corrected[1] == 255).all()
    np.testing.assert_array_equal(pixels, before)
    again, repeated = normalize_contrast(pixels, valid, [0, 0, 51, 8], spec)
    np.testing.assert_array_equal(corrected, again)
    assert info == repeated


def test_empty_source_support_does_not_invent_statistics():
    np = pytest.importorskip("numpy")
    pixels = np.full((16, 16, 3), 140, np.uint8)
    corrected, info = normalize_contrast(
        pixels, np.zeros((16, 16), bool), [0, 0, 16, 16], ContrastSpec()
    )
    assert info["sample_count"] == 0 and info["span"] is None and info["gain"] == 1
    np.testing.assert_array_equal(corrected, pixels)


@pytest.mark.parametrize(
    "change",
    [
        {"maximum_gain": 3.0},
        {"maximum_gain": float("nan")},
        {"minimum_span": 0},
        {"low_percentile": 95},
        {"target_span": 256},
        {"sample_stride": True},
        {"pivot": 0.0},
    ],
)
def test_outside_bounded_scope_refused(change):
    with pytest.raises((ValueError, TypeError)):
        ContrastSpec(**change)


def metric(ba=0.99, recall=0.98, risk=0.005):
    return {
        "balanced_accuracy": ba,
        "summary": {
            "pooled": {
                "recall_free_all_targets": recall,
                "conditional": {"threshold": {"error_fraction_among_predicted_free": risk}},
            }
        },
    }


def test_improving_contrast_cannot_hide_clean_or_brightness_regression():
    metrics = {
        name: {"baseline": metric(), "corrected": metric()}
        for name in ("clean", "darker", "brighter", "low_contrast")
    }
    metrics["low_contrast"] = {"baseline": metric(risk=0.2), "corrected": metric(risk=0.1)}
    assert nomination(metrics)["nominated_on_val"]
    for condition, change in [
        ("clean", metric(ba=0.98)),
        ("clean", metric(recall=0.96)),
        ("clean", metric(risk=0.02)),
        ("darker", metric(ba=0.97)),
        ("low_contrast", metric(recall=0.95, risk=0.1)),
        ("low_contrast", metric(risk=None)),
    ]:
        failed = copy.deepcopy(metrics)
        failed[condition]["corrected"] = change
        assert not nomination(failed)["nominated_on_val"]


def test_identity_correction_reuses_only_numerically_verified_baseline_and_resumes(
    tmp_path, monkeypatch
):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    import applications.camera_pv.esp32_contrast as module

    (tmp_path / "protocol.json").write_text(json.dumps({"contrast": "frozen"}))
    rows = [
        {
            "camera": "PUCPR",
            "timestamp": "2012-09-19T10:28:28",
            "slot_id": i + 1,
            "label": i,
            "role": "validation",
        }
        for i in range(2)
    ]
    calls = []

    def forward(x):
        calls.append(1)
        return [x]

    executor = SimpleNamespace(forward=forward)

    def encode(pixels, valid, row):
        value = torch.tensor([[2.0, 0.0]]) if row["slot_id"] == 1 else torch.tensor([[0.0, 2.0]])
        return value, hashlib.sha256(value.numpy().tobytes()).hexdigest()

    data = SimpleNamespace(
        gs={"1": {"box": [0, 0, 8, 8]}, "2": {"box": [0, 0, 8, 8]}},
        pixels=lambda row, role: np.full((16, 16, 3), 128, np.uint8),
        encode=encode,
        frames={("PUCPR", rows[0]["timestamp"]): {"weather": "Sunny"}},
    )
    old = []
    for i, row in enumerate(rows):
        value, digest = encode(None, None, row)
        old.append({**prediction(executor, value, row, i, digest), "weather": "Sunny"})
    monkeypatch.setattr(module, "baseline", lambda *args: old)
    calls.clear()
    condition = {"name": "clean", "brightness": 10, "contrast": 10, "dx": 0, "dy": 0, "degrees": 0}
    p = {
        "plan": {"conditions": ["clean"]},
        "threshold": 0.67,
        "rule": {
            "min_predicted_free": 1,
            "max_error_among_predicted_free": 0.01,
            "min_recall_free": 0.9,
        },
    }
    frame_inputs = FrameInputs(data, ContrastSpec())
    result = cases(
        tmp_path,
        tmp_path,
        p,
        {"conditions": [condition]},
        frame_inputs,
        executor,
        "validation",
        rows,
        lambda: False,
        lambda: None,
    )
    assert result["clean"]["prediction_sources"] == {"verified_baseline_input_cache": 2}
    assert len(calls) == 2  # Probes; cached rows require no extra inference.
    assert (
        cases(
            tmp_path,
            tmp_path,
            p,
            {"conditions": [condition]},
            frame_inputs,
            executor,
            "validation",
            rows,
            lambda: False,
            lambda: None,
        )
        == result
    )
    assert len(calls) == 2
    # A bad numerical control must stop cache reuse before any classified rows are written.
    broken = tmp_path / "bad"
    broken.mkdir()
    (broken / "protocol.json").write_text("{}")
    old[0]["logits"] = [99.0, -99.0]
    with pytest.raises(ValueError, match="parity probe"):
        cases(
            tmp_path,
            broken,
            p,
            {"conditions": [condition]},
            frame_inputs,
            executor,
            "validation",
            rows,
            lambda: False,
            lambda: None,
        )
    assert not (broken / "cases/validation_clean").exists()
