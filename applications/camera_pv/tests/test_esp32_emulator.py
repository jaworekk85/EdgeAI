"""Layout/rounding and native completion cannot silently claim board evidence."""

import pytest

from applications.camera_pv.esp32_emulator import input_codes
from applications.camera_pv.esp32_emulator_results import inspect_uart, summarize_uart


def test_native_input_uses_half_up_rounding_and_nhwc_channel_order():
    np = pytest.importorskip("numpy")
    value = np.zeros((1, 3, 96, 96), dtype=np.float32)
    value[0, :, 0, 0] = [-1.5, 0.5, 1.5]
    codes = input_codes(value, 0)
    assert codes.shape == (1, 96, 96, 3) and codes.dtype == np.dtype("<i2")
    assert codes[0, 0, 0].tolist() == [-1, 1, 2]


def test_native_input_refuses_clipping_or_nonfinite_values():
    np = pytest.importorskip("numpy")
    for x in (40000.0, float("nan")):
        with pytest.raises(ValueError, match="requires|exceeds"):
            input_codes(np.full((1, 3, 96, 96), x, dtype=np.float32), 0)


def test_equal_decisions_do_not_hide_numerical_mismatches():
    p = {
        "plan": {"probe_count": 1, "psram_bytes": 8388608, "maximum_output_code_difference": 1},
        "threshold": 0.6,
        "output_exponent": -4,
        "cases": [{"expected_codes": [8, 0], "argmax": 0, "free_decision": 1}],
    }
    text = (
        "EDGEAI_PSRAM 8388608\nEDGEAI_SELF_TEST 0\nEDGEAI_RESULT 0 12 0 4 0 1 0\nEDGEAI_DONE 1 1\n"
    )
    for stage in ("before_model", "model_loaded", "after_probes", "after_release"):
        for cap in (1024, 2052):
            text += f"EDGEAI_MEMORY {stage} {cap} 1000 800 700 600\n"
    result = summarize_uart(text, p)
    assert result["all_decisions_match"] and not result["strict_numerical_check_passed"]
    with pytest.raises(ValueError, match="numerical parity"):
        inspect_uart(text, p)
    with pytest.raises(ValueError, match="recomputation"):
        summarize_uart(text.replace("4 0 1 0", "4 0 1 1"), p)
    with pytest.raises(ValueError, match="incomplete"):
        summarize_uart(text.replace("EDGEAI_RESULT", "MISSING_RESULT"), p)
