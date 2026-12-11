"""Deployment diagnostics must retain precision facts and qualify RAM estimates."""

import pytest

from applications.camera_pv.esp32_compatibility import graph_facts, tensor_estimate
from applications.camera_pv.tests.test_mixed_precision import prepared as prepared


def test_real_qdq_graph_exposes_float_prefix_and_non_native_scales(prepared):
    _, model, _, path, _ = prepared
    before = path.read_bytes()
    facts = graph_facts(model)
    assert facts["direct_fp32_convolutions"] == ["stem"]
    assert facts["operators"]["DequantizeLinear"] > 0
    assert facts["per_channel_scale_tensors"] > 0
    assert facts["non_power_of_two_scale_tensors"] > 0
    assert facts["initializer_total_bytes"] == sum(facts["initializer_bytes_by_dtype"].values())
    assert path.read_bytes() == before


@pytest.mark.parametrize("dynamic", [False, True])
def test_tensor_budget_keeps_shared_branch_inputs_and_refuses_unknown_dimensions(dynamic):
    pytest.importorskip("onnx")
    from onnx import TensorProto as t
    from onnx import helper as h

    shape = ["N" if dynamic else 1, 4]
    model = h.make_model(
        h.make_graph(
            [
                h.make_node("Relu", ["x"], ["a"]),
                h.make_node("Neg", ["x"], ["b"]),
                h.make_node("Add", ["a", "b"], ["y"]),
            ],
            "branch",
            [h.make_tensor_value_info("x", t.FLOAT, shape)],
            [h.make_tensor_value_info("y", t.FLOAT, shape)],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    result = tensor_estimate(model)
    # x must survive until Neg; Add needs a, b and y simultaneously (3*16B).
    assert result["sequential_unfused_tensors_bytes"] == (None if dynamic else 48)
    assert bool(result["unknown_values"]) == dynamic
    assert result["compiled_mcu_peak_bytes"] is None
