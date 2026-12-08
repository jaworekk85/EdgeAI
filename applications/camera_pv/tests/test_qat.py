"""Fixed-grid QAT changes weights, preserves integer grids and data roles."""

import hashlib
from types import SimpleNamespace

import pytest

from applications.camera_pv.qat_model import build_model, grid_hashes, parameter_hashes
from applications.camera_pv.qat_study import exported_validation, training_sources


def small_qat(tmp_path):
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    np = pytest.importorskip("numpy")
    from onnx import TensorProto as t
    from onnx import helper as h
    from onnx import numpy_helper as nh

    torch.set_num_threads(1)
    torch.manual_seed(7)
    values = {
        "sx": np.array(0.05, np.float32),
        "zx": np.array(0, np.int8),
        "w": np.random.default_rng(7).integers(-100, 100, (2, 3, 3, 3), dtype=np.int8),
        "sw": np.array([0.01, 0.02], np.float32),
        "zw": np.zeros(2, np.int8),
        "b": np.array([7, -13], np.int32),
        "sb": np.array([0.0005, 0.001], np.float32),
        "zb": np.zeros(2, np.int32),
        "axes": np.array([2, 3], np.int64),
        "shape": np.array([1, 2], np.int64),
    }
    nodes = [
        h.make_node("QuantizeLinear", ["images", "sx", "zx"], ["qx"]),
        h.make_node("DequantizeLinear", ["qx", "sx", "zx"], ["dx"]),
        h.make_node("DequantizeLinear", ["w", "sw", "zw"], ["dw"], axis=0),
        h.make_node("DequantizeLinear", ["b", "sb", "zb"], ["db"], axis=0),
        h.make_node("Conv", ["dx", "dw", "db"], ["conv"], pads=[1, 1, 1, 1]),
        h.make_node("ReduceMean", ["conv", "axes"], ["mean"], keepdims=1),
        h.make_node("Reshape", ["mean", "shape"], ["logits"]),
    ]
    graph = h.make_graph(
        nodes,
        "tiny",
        [h.make_tensor_value_info("images", t.FLOAT, [1, 3, 16, 16])],
        [h.make_tensor_value_info("logits", t.FLOAT, [1, 2])],
        [nh.from_array(a, name=n) for n, a in values.items()],
    )
    source = tmp_path / "source.onnx"
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    onnx.save(m, source)
    artifact = dict(path="source.onnx", sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return torch, build_model(tmp_path, artifact), torch.randn(4, 3, 16, 16)


def test_qat_learns_without_changing_grids(tmp_path):
    torch, model, batch = small_qat(tmp_path)
    before, grids = parameter_hashes(model), grid_hashes(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    torch.nn.functional.cross_entropy(model(batch), torch.tensor([0, 1, 0, 1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert parameter_hashes(model) != before and grid_hashes(model) == grids
    target = tmp_path / "learned.onnx"
    assert not model.export(target)
    from applications.camera_pv.qat_model import integer_payload

    assert integer_payload(target)["int8_weight_elements"] == 54


def test_initial_codes_and_forward_match_source_and_batch_lifting(tmp_path):
    torch, model, batch = small_qat(tmp_path)
    ort = pytest.importorskip("onnxruntime")
    np = pytest.importorskip("numpy")
    assert model.export(tmp_path / "initial.onnx")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(tmp_path / "initial.onnx"), opts)
    with torch.no_grad():
        singles = torch.cat([model(x[None]) for x in batch])
        np.testing.assert_allclose(model(batch).numpy(), singles.numpy(), atol=1e-6)
        np.testing.assert_allclose(
            singles[0:1].numpy(), session.run(None, {"images": batch[:1].numpy()})[0], atol=1e-6
        )


def test_export_validation_protects_grids_and_roles(tmp_path):
    _, model, _ = small_qat(tmp_path)
    np = pytest.importorskip("numpy")
    from applications.camera_pv.transfer_data import Bank

    bank = Bank(
        np.random.default_rng(7).integers(0, 256, (4, 3, 16, 16), dtype=np.uint8),
        [
            dict(role="validation", camera="A", label=i % 2, timestamp=str(i), slot_id=1)
            for i in range(4)
        ],
        None,
    )
    for i, r in enumerate(bank.rows):
        r["input_sha256"] = hashlib.sha256(bank.gather([i]).numpy().tobytes()).hexdigest()
    before = grid_hashes(model)
    metrics, _ = exported_validation(
        tmp_path, model, bank, (bank.gather([0]).numpy(),), tmp_path / "export"
    )
    assert metrics["A"]["metrics"]["count"] == 4 and grid_hashes(model) == before
    bank.rows[0]["role"] = "train"
    with pytest.raises(ValueError, match="validation sources"):
        exported_validation(tmp_path, model, bank, (), tmp_path / "invalid")


def test_grid_sources_must_be_unchanged_train_inputs():
    row = dict(camera="A", timestamp="t", slot_id=1, label=0, role="train", input_sha256="a" * 64)
    bank = SimpleNamespace(rows=[row])
    assert training_sources(bank, [{**row, "bank_index": 0}]) == [0]
    with pytest.raises(ValueError, match="identity/role"):
        training_sources(bank, [{**row, "bank_index": 0, "input_sha256": "b" * 64}])
    with pytest.raises(ValueError, match="TRAIN sources"):
        training_sources(SimpleNamespace(rows=[{**row, "role": "validation"}]), [])


def test_initial_export_preserves_extreme_int32_bias_codes(tmp_path):
    small_qat(tmp_path)
    import numpy as np
    import onnx
    from onnx import numpy_helper

    source = tmp_path / "source.onnx"
    graph = onnx.load(str(source))
    for tensor in graph.graph.initializer:
        if tensor.name == "b":
            value = np.array([2**31 - 1, -(2**31)], np.int32)
            tensor.CopyFrom(numpy_helper.from_array(value, "b"))
    onnx.save(graph, source)
    model = build_model(
        tmp_path, {"path": "source.onnx", "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    )
    assert model.export(tmp_path / "extreme.onnx")


def test_output_rounding_guard_allows_one_step_but_rejects_larger_or_changed_decision():
    from applications.camera_pv.qat_export import rounding_guard

    rounding_guard(0.133054256, 0.13305427, True)
    with pytest.raises(ValueError, match="one output step"):
        rounding_guard(0.26610854, 0.13305427, True)
    with pytest.raises(ValueError, match="changes a probe"):
        rounding_guard(0, 0.13305427, False)


def test_recovery_rejects_changed_grids_and_accepts_only_learned_integer_changes(tmp_path):
    _, model, _ = small_qat(tmp_path)
    import onnx
    from onnx import numpy_helper

    from applications.camera_pv.improvement import reference
    from applications.camera_pv.qat_resume import same_graph

    source = reference(tmp_path, tmp_path / "source.onnx")
    model.export(tmp_path / "copy.onnx")
    assert same_graph(tmp_path, source, reference(tmp_path, tmp_path / "copy.onnx")) == []
    graph = onnx.load(str(tmp_path / "copy.onnx"))
    for t in graph.graph.initializer:
        if t.name == "sx":
            value = numpy_helper.to_array(t).copy() * 2
            t.CopyFrom(numpy_helper.from_array(value, t.name))
    onnx.save(graph, tmp_path / "changed.onnx")
    with pytest.raises(ValueError, match="fixed scales/constants"):
        same_graph(tmp_path, source, reference(tmp_path, tmp_path / "changed.onnx"))
