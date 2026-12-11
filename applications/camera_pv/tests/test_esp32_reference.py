"""Wide bias codes must not change when0.5 is added in float32."""

import pytest

from applications.camera_pv.esp32_reference import promote_bias


def test_large_signed_integer_bias_codes_match_mathematical_half_up():
    torch = pytest.importorskip("torch")
    values = torch.tensor([8388609.0, -8388609.0, 16052403.0, -15372349.0])
    baseline = torch.floor(values + 0.5)
    actual = torch.floor(promote_bias(values, 40) + 0.5)
    assert torch.equal(actual, values.double())
    assert not torch.equal(baseline.double(), actual)
    assert torch.equal(values, torch.tensor([8388609.0, -8388609.0, 16052403.0, -15372349.0]))


def test_int16_and_existing_double_values_are_preserved():
    torch = pytest.importorskip("torch")
    values = torch.tensor([0.5, 1.5, -1.5])
    assert promote_bias(values, 16) is values
    double = values.double()
    assert promote_bias(double, 40) is double
    assert promote_bias(None, 40) is None
