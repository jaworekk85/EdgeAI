"""Independent numerical references and isolation of diagnostic roles/patches."""

import copy
import hashlib

import pytest

from applications.camera_pv.quantization_diagnostic import (
    batches,
    catalog,
    evaluate,
    grid_errors,
    intervene,
    select_interventions,
)


@pytest.fixture
def graphs():
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto as t
    from onnx import helper as h
    from onnx import numpy_helper as nh

    arrays = {
        "w": np.array([[0.12, -0.16], [0.21, 0.31]], np.float32),
        "b": np.array([0.07, -0.12], np.float32),
    }
    grids = {
        "w_quantized": np.array([[1, -2], [1, 2]], np.int8),
        "ws": np.array([0.1, 0.2], np.float32),
        "wz": np.zeros(2, np.int8),
        "b_quantized": np.array([1, -1], np.int32),
        "bs": np.array([0.05, 0.1], np.float32),
        "bz": np.zeros(2, np.int32),
        "xs": np.array(0.5, np.float32),
        "xz": np.array(-3, np.int8),
        "ys": np.array(0.25, np.float32),
        "yz": np.array(0, np.int8),
    }
    float_nodes = [h.make_node("Gemm", ["images", "w", "b"], ["logits"], name="head", transB=1)]
    qnodes = [
        h.make_node("QuantizeLinear", ["images", "xs", "xz"], ["xq"], name="input_Q"),
        h.make_node("DequantizeLinear", ["xq", "xs", "xz"], ["xdq"]),
        h.make_node("DequantizeLinear", ["w_quantized", "ws", "wz"], ["wdq"], name="W_DQ", axis=0),
        h.make_node("DequantizeLinear", ["b_quantized", "bs", "bz"], ["bdq"], name="B_DQ", axis=0),
        h.make_node(
            "Gemm", ["xdq", "wdq", "bdq"], ["logits_QuantizeLinear_Input"], name="head", transB=1
        ),
        h.make_node(
            "QuantizeLinear", ["logits_QuantizeLinear_Input", "ys", "yz"], ["yq"], name="output_Q"
        ),
        h.make_node("DequantizeLinear", ["yq", "ys", "yz"], ["logits"]),
    ]
    models = []
    for nodes, values in ((float_nodes, arrays), (qnodes, grids)):
        g = h.make_graph(
            nodes,
            "tiny",
            [h.make_tensor_value_info("images", t.FLOAT, [1, 2])],
            [h.make_tensor_value_info("logits", t.FLOAT, [1, 2])],
            [nh.from_array(a, n) for n, a in values.items()],
        )
        models.append(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10))
    return (*models, arrays, grids)


def logits(model, x):
    return evaluate(model.SerializeToString(), (x,), [dict(label=0, camera="A")])["logits"]


def test_activation_intervention_preserves_constants_and_handles_output_alias(graphs):
    import numpy as np

    f, q, values, _ = graphs
    before = f.SerializeToString(), q.SerializeToString()
    sites, groups = catalog(f, q)
    assert [s["name"] for s in sites] == ["images", "logits"] and len(groups) == 1
    x = np.array([[0.22, -0.77]], np.float32)
    actual = logits(intervene(f, q, sites[0]), x)
    expected = (np.rint(x / 0.5) * 0.5) @ values["w"].T + values["b"]
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    output = intervene(f, q, sites[1])
    np.testing.assert_allclose(
        logits(output, x), np.rint((x @ values["w"].T + values["b"]) / 0.25) * 0.25
    )
    assert [v.SerializeToString() for v in output.graph.initializer[:2]] == [
        v.SerializeToString() for v in f.graph.initializer
    ]
    assert before == (f.SerializeToString(), q.SerializeToString())


def test_parameter_intervention_uses_correct_channel_axis_without_activation_rounding(graphs):
    import numpy as np

    f, q, _, grids = graphs
    _, groups = catalog(f, q)
    x = np.array([[0.22, -0.77]], np.float32)
    expected_w = grids["w_quantized"].astype(np.float32) * grids["ws"][:, None]
    expected_b = grids["b_quantized"].astype(np.float32) * grids["bs"]
    np.testing.assert_allclose(
        logits(intervene(f, q, groups[0]), x), x @ expected_w.T + expected_b, atol=1e-6
    )


def test_grid_clipping_is_counted_after_rounding_with_signed_zero_point(graphs):
    import numpy as np

    f, q, _, _ = graphs
    sites, _ = catalog(f, q)
    report = grid_errors(f, q, sites, (np.array([[70, -80]], np.float32),))
    assert report[0]["count"] == 2 and report[0]["clamped_count"] == 2
    assert report[0]["clamped_fraction"] == 1.0 and report[0]["relative_l2"] > 0


def test_diagnostic_probe_roles_pixels_and_unique_source_targets_are_enforced():
    import numpy as np
    import torch

    from applications.camera_pv.transfer_data import Bank

    torch.set_num_threads(1)
    rows = [dict(role="train", camera="A", label=i, timestamp=str(i), slot_id=1) for i in range(2)]
    bank = Bank(np.zeros((2, 3, 2, 2), np.uint8), rows, None)
    for i, row in enumerate(rows):
        row["input_sha256"] = hashlib.sha256(bank.gather([i]).numpy().tobytes()).hexdigest()
    sources = [{**r, "bank_index": i} for i, r in enumerate(rows)]
    assert len(batches(bank, sources, "train")) == 2
    with pytest.raises(ValueError, match="duplicate"):
        batches(bank, [sources[0], sources[0]], "train")
    changed = copy.deepcopy(sources)
    changed[0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="identity/role"):
        batches(bank, changed, "train")
    with pytest.raises(ValueError, match="TRAIN/VAL"):
        batches(bank, sources, "calibration")
    bank.images[0, 0, 0, 0] = 255
    with pytest.raises(ValueError, match="pixels changed"):
        batches(bank, sources, "train")


def test_confirmation_sites_are_ranked_only_on_train_not_validation():
    candidates = [
        {
            "spec": dict(kind="activation", name=name),
            "probe_results": {
                "train": dict(loss_increase=train, lost_correct=0),
                "validation": dict(loss_increase=validation, lost_correct=0),
            },
        }
        for name, train, validation in (("A", 0.1, 100), ("B", 0.2, -100))
    ]
    assert select_interventions(candidates, {"activation": 1}) == [
        dict(kind="activation", name="B")
    ]


def test_alias_mapping_tolerates_repeated_operator_names_but_refuses_shared_constants(graphs):
    from onnx import helper

    f, q, _, _ = graphs
    f.graph.node.extend(
        [
            helper.make_node("Identity", ["images"], ["unused_a"], name="head"),
            helper.make_node("Identity", ["images"], ["unused_b"], name="head"),
        ]
    )
    sites, _ = catalog(f, q)
    assert [s["name"] for s in sites] == ["images", "logits"]
    f.graph.node.append(helper.make_node("Mul", ["w", "w"], ["shared_weights"]))
    with pytest.raises(ValueError, match="unshared constants"):
        catalog(f, q)
