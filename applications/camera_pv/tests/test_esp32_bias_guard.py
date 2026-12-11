"""Range correction is deterministic and propagates through shared native grids."""

import math
from types import SimpleNamespace

import pytest

from applications.camera_pv.esp32_bias_guard import (
    guard_bias_ranges,
    parameters_digest,
    required_factor,
)


def test_native_observed_overflow_needs_exactly_2048_scale_enlargement():
    factor = required_factor(-1.138244390487671, 1.3587232828140259, 2**-49, -(2**39), 2**39 - 1)
    assert factor == 2048
    assert required_factor(-1.138244390487671, 1.3587232828140259, 2**-38, -(2**39), 2**39 - 1) == 1
    assert required_factor(-128, 127, 1, -128, 127) == 1
    assert required_factor(-128, 127.001, 1, -128, 127) == 2


@pytest.mark.parametrize(
    "minimum,maximum,scale", [(math.nan, 1, 1), (-1, math.inf, 1), (-1, 1, 0), (2, 1, 1)]
)
def test_invalid_ranges_cannot_silently_change_native_grids(minimum, maximum, scale):
    with pytest.raises(ValueError, match="invalid"):
        required_factor(minimum, maximum, scale, -128, 127)


def test_repair_updates_all_shared_bias_products_and_preserves_every_parameter():
    torch = pytest.importorskip("torch")

    class Config:
        def __init__(self, scale, bits=16, root=None):
            self.root = root or self
            self._scale = torch.tensor(scale)
            self.offset = torch.tensor(0.0)
            self.num_of_bits = bits
            self.quant_min, self.quant_max = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
            self.policy = SimpleNamespace(to_dict=lambda: {"symmetric": True, "power_of_two": True})
            self.rounding = SimpleNamespace(name="ROUND_HALF_UP")
            self.state = SimpleNamespace(name="ACTIVATED" if bits == 16 else "PASSIVE")

        @property
        def dominated_by(self):
            return self.root

        @property
        def scale(self):
            return self.root._scale

        @scale.setter
        def scale(self, value):
            self.root._scale = value

    variables, operations = {}, {}
    shared = Config(2**-26)
    for i, (weight_scale, bias_value) in enumerate(((2**-23, 1.35), (2**-4, 0.0001))):
        name = f"conv{i}"
        weight = SimpleNamespace(
            name=name + "_w", value=torch.tensor([[[[0.25]]]]), is_parameter=True
        )
        bias = SimpleNamespace(
            name=name + "_b", value=torch.tensor([bias_value]), is_parameter=True
        )
        variables.update({weight.name: weight, bias.name: bias})
        configs = [
            Config(2**-26, root=shared),
            Config(weight_scale),
            Config(2**-26 * weight_scale, 40),
        ]
        op = SimpleNamespace(
            name=name,
            type="Conv",
            inputs=[SimpleNamespace(name="x"), weight, bias],
            input_quant_config=configs,
            output_quant_config=[Config(0.25)],
            config=True,
        )
        operations[name] = op
    graph = SimpleNamespace(variables=variables, operations=operations)
    before = parameters_digest(graph)
    evidence = guard_bias_ranges(graph)
    assert evidence["repairs"][0]["factor"] == 2048 and len(evidence["repairs"]) == 1
    assert float(shared.scale) == 2**-15
    assert parameters_digest(graph) == before
    for op in operations.values():
        ci, cw, cb = op.input_quant_config
        assert torch.equal(cb.scale, ci.scale * cw.scale)
    assert guard_bias_ranges(graph)["repairs"] == []
