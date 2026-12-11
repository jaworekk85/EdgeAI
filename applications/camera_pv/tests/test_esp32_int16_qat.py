"""Fine-tuning must not introduce clipping in fixed native parameter ranges."""

from types import SimpleNamespace

import pytest

from applications.camera_pv.esp32_int16_qat import (
    enforce_ranges,
    representable_bounds,
    require_validation_rows,
)


def test_float32_bias_upper_bound_rounds_inward_for_native40_bits():
    torch = pytest.importorskip("torch")
    cfg = SimpleNamespace(scale=2**-38, offset=0, quant_min=-(2**39), quant_max=2**39 - 1)
    low, high = representable_bounds(torch.zeros(1, dtype=torch.float32), cfg)
    assert low == -2
    assert high < 2 and high <= cfg.quant_max * cfg.scale
    assert high == float(torch.nextafter(torch.tensor(2.0), torch.tensor(0.0)))
    value = torch.tensor([-3.0, 0.25, 2.0], requires_grad=True)
    limits = [("bias", value, low, high)]
    with pytest.raises(ValueError, match="exceeds"):
        enforce_ranges(limits, project=False)
    assert enforce_ranges(limits, project=True) == 2
    assert value[0] == -2 and value[1] == 0.25 and value[2] == high
    assert enforce_ranges(limits, project=False) == 0


@pytest.mark.parametrize("scale,offset", [(0, 0), (float("nan"), 0), (1, 1)])
def test_invalid_fixed_grid_cannot_silently_change_training(scale, offset):
    torch = pytest.importorskip("torch")
    cfg = SimpleNamespace(scale=scale, offset=offset, quant_min=-32768, quant_max=32767)
    with pytest.raises(ValueError, match="finite symmetric"):
        representable_bounds(torch.zeros(1), cfg)


def test_projection_rejects_nonfinite_training_parameters():
    torch = pytest.importorskip("torch")
    value = torch.tensor([float("inf")])
    with pytest.raises(ValueError, match="nonfinite"):
        enforce_ranges([("weight", value, -1, 1)], project=True)


def test_source_parity_view_accepts_only_the399_validation_rows():
    require_validation_rows([{"role": "validation"}] * 399)
    for rows in (
        [{"role": "validation"}] * 398,
        [{"role": "validation"}] * 398 + [{"role": "test"}],
        [{"role": "validation"}] * 400,
    ):
        with pytest.raises(ValueError, match="VAL-only"):
            require_validation_rows(rows)
