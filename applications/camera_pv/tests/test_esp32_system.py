"""Camera byte-order/calibration and upload acceptance checks without hardware."""

import io
import json
from pathlib import Path

import pytest

from applications.camera_pv.esp32_system import (
    expand565,
    normalization_lut,
    rgb565,
    sample_roi,
)
from applications.camera_pv.esp32_system_browser import browser_html, image_receipt
from applications.camera_pv.esp32_system_results import summarize_system


def test_rgb565_wire_order_and_channel_expansion():
    np = pytest.importorskip("numpy")
    pixels = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], dtype=np.uint8)
    wire = rgb565(pixels)
    assert wire.tobytes() == bytes.fromhex("00f8e0071f001084")
    assert expand565(wire).tolist() == [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [132, 130, 132]]]


def test_crop_sampling_and_mask_use_normalized_black():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    lut = normalization_lut(-13)
    # Non-square offset ROI, so swapped axes or top-left sampling is observable.
    frame = np.zeros((7, 9, 3), dtype=np.uint8)
    frame[2:6, 3:8] = [255, 128, 0]
    frame[5, 7] = [0, 0, 255]
    mask = np.ones((96, 96), dtype=np.uint8)
    mask[0, 0] = 0
    got = sample_roi(rgb565(frame), [3, 2, 8, 6], mask, lut)
    assert got[0, 0].tolist() == lut[:, 0].tolist()
    assert got[0, 1].tolist() == [int(lut[0, 255]), int(lut[1, 130]), int(lut[2, 0])]
    assert got[-1, -1].tolist() == [int(lut[0, 0]), int(lut[1, 0]), int(lut[2, 255])]
    with pytest.raises(ValueError, match="outside"):
        sample_roi(rgb565(frame), [3, 2, 10, 6], mask, lut)


def test_uploaded_photo_requires_complete_jpeg_and_declared_dimensions():
    Image = pytest.importorskip("PIL.Image")
    output = io.BytesIO()
    Image.new("RGB", (640, 360), "red").save(output, format="JPEG")
    data = output.getvalue()
    assert image_receipt(data, 1)["bytes"] == len(data)
    with pytest.raises(OSError):
        image_receipt(data[:100], 1)
    wrong = io.BytesIO()
    Image.new("RGB", (640, 360)).save(wrong, format="PNG")
    with pytest.raises(ValueError, match="format"):
        image_receipt(wrong.getvalue(), 0)


def test_browser_camera_handshake_keeps_javascript_escapes():
    page = browser_html("ws://127.0.0.1:1234/?token=task")
    assert "RELAY_URL" not in page
    assert "encode('g\\n')" in page
    assert "out.split(/\\r?\\n/)" in page
    assert "net_set_relay" in page and "video_in" in page


def test_recorded_native_system_trace_and_retried_image():
    fixture = json.loads((Path(__file__).parent / "fixtures/esp32_system.json").read_text())
    result = summarize_system(fixture["uart"], fixture["protocol"], fixture["receipts"])
    assert result["maximum_output_code_difference"] == 0
    assert result["psram_peak_bytes"] == 2959148
    assert result["jpeg_bytes"] == [23341, 48476]
    assert result["retry_verified"]
    assert result["energy_j"] is None and not result["physical_rf_verified"]


@pytest.mark.parametrize("corruption", ["camera", "model", "retry", "heap", "receipt"])
def test_corrupt_native_or_gateway_evidence_is_rejected(corruption):
    fixture = json.loads((Path(__file__).parent / "fixtures/esp32_system.json").read_text())
    if corruption == "camera":
        fixture["uart"] = fixture["uart"].replace("3271430053", "2966768197")
    elif corruption == "model":
        fixture["uart"] = fixture["uart"].replace("SYS_RESULT 0 3253", "SYS_RESULT 0 3256")
    elif corruption == "retry":
        fixture["receipts"]["attempts"][2]["sha256"] = "0" * 64
    elif corruption == "heap":
        fixture["uart"] = fixture["uart"].replace("SYS_MEMORY released", "MISSING released")
    else:
        fixture["receipts"]["received"]["image"]["1"]["crc"] += 1
    with pytest.raises(ValueError):
        summarize_system(fixture["uart"], fixture["protocol"], fixture["receipts"])
