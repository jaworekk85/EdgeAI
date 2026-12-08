"""Actual small-graph quantization and protected-prefix/source-role invariants."""

import copy

import pytest

from applications.camera_pv.mixed_precision import (
    prefix_convolutions,
    quantize_graph,
    require_inputs,
    verify_prefix,
)


@pytest.fixture
def prepared(tmp_path):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto as t
    from onnx import helper as h
    from onnx import numpy_helper as nh
    from onnxruntime.quantization import CalibrationDataReader

    values = {
        "stem_w": np.array([[[[0.75]]]], np.float32),
        "head_w": np.array([[[[0.25]]], [[[-0.5]]]], np.float32),
        "head_b": np.array([0.05, -0.1], np.float32),
        "axes": np.array([2, 3], np.int64),
    }
    graph = h.make_graph(
        [
            h.make_node("Conv", ["images", "stem_w"], ["stem_out"], name="stem"),
            h.make_node("Relu", ["stem_out"], ["relu"], name="activation"),
            h.make_node("Conv", ["relu", "head_w", "head_b"], ["scores"], name="head"),
            h.make_node("ReduceMean", ["scores", "axes"], ["logits"], keepdims=0),
        ],
        "toy",
        [h.make_tensor_value_info("images", t.FLOAT, [1, 1, 2, 2])],
        [h.make_tensor_value_info("logits", t.FLOAT, [1, 2])],
        [nh.from_array(a, n) for n, a in values.items()],
    )
    source = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    path = tmp_path / "source.onnx"
    onnx.save(source, path)
    batch = np.array([[[[-0.2, 0.4], [0.7, 1.0]]]], np.float32)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.index = 0

        def get_next(self):
            self.index += 1
            return {"images": batch * self.index / 4} if self.index <= 4 else None

    before = path.read_bytes()
    mixed = tmp_path / "mixed.onnx"
    quantize_graph(path, mixed, Reader(), ["stem"])
    assert path.read_bytes() == before
    return source, onnx.load(mixed), path, mixed, Reader


def test_real_quantizer_preserves_prefix_and_quantizes_the_remaining_weights(prepared):
    import numpy as np
    import onnxruntime as ort

    source, mixed, _, path, _ = prepared
    assert prefix_convolutions(source, ["stem_out"]) == ["stem"]
    evidence = verify_prefix(source, mixed, ["stem_out"], ["stem"])
    assert evidence["fp32_weight_elements"] == 1 and evidence["int8_weight_elements"] == 2
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    assert np.isfinite(runtime.run(None, {"images": np.ones((1, 1, 2, 2), np.float32)})[0]).all()


def test_prefix_trace_excludes_unrelated_branch_and_rejects_unknown_sites(prepared):
    from onnx import helper

    source, *_ = prepared
    source.graph.node.append(helper.make_node("Conv", ["images", "stem_w"], ["side"], name="side"))
    assert prefix_convolutions(source, ["stem_out"]) == ["stem"]
    with pytest.raises(ValueError, match="unknown protected"):
        prefix_convolutions(source, ["unknown"])


def test_prefix_guard_rejects_changed_float_weights_and_rounding_at_boundary(prepared):
    import numpy as np
    from onnx import helper, numpy_helper

    source, mixed, *_ = prepared
    changed = copy.deepcopy(mixed)
    for tensor in changed.graph.initializer:
        if tensor.name == "stem_w":
            tensor.CopyFrom(numpy_helper.from_array(np.ones((1, 1, 1, 1), np.float32), "stem_w"))
    with pytest.raises(ValueError, match="constants changed"):
        verify_prefix(source, changed, ["stem_out"], ["stem"])
    changed = copy.deepcopy(mixed)
    changed.graph.node.append(
        helper.make_node("QuantizeLinear", ["stem_out", "scale", "zero"], ["q"])
    )
    with pytest.raises(ValueError, match="protected activation"):
        verify_prefix(source, changed, ["stem_out"], ["stem"])


def test_quantizer_refuses_overwriting_either_source_or_existing_output(prepared):
    _, _, source, mixed, reader = prepared
    for destination in (source, mixed):
        before = destination.read_bytes()
        with pytest.raises(ValueError, match="already exists"):
            quantize_graph(source, destination, reader(), ["stem"])
        assert destination.read_bytes() == before


def test_scale_source_role_or_parent_cannot_be_changed():
    parent = {"path": "parent.json", "sha256": "a" * 64}
    protocol = {"inputs": {"parent_int8_protocol": parent}}
    with pytest.raises(ValueError, match="another parent"):
        require_inputs({"protocol": {**parent, "sha256": "b" * 64}}, protocol)
    assets = {"protocol": parent, "scale_sources": [{"role": "train"} for _ in range(1056)]}
    assets["scale_sources"][0]["role"] = "calibration"
    with pytest.raises(ValueError, match="1056 TRAIN"):
        require_inputs(assets, protocol)
