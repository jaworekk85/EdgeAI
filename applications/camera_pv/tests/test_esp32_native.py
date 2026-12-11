"""Native migration preserves actual trained masters and explicit prefix ancestry."""

import pytest

from applications.camera_pv.esp32_native_model import ancestors, restore_float
from applications.camera_pv.improvement import reference
from applications.camera_pv.qat_model import build_model
from applications.camera_pv.tests.test_mixed_precision import prepared as prepared


def test_native_float_restore_uses_true_masters_and_bit_exact_frozen_prefix(prepared, tmp_path):
    import numpy as np
    import onnx
    import torch
    from onnx import numpy_helper

    _, _, original, mixed, _ = prepared
    warm = build_model(tmp_path, reference(tmp_path, mixed))
    with torch.no_grad():
        next(p for p in warm.parameters() if p.ndim > 1).add_(0.013)
    checkpoint = tmp_path / "actual.pt"
    torch.save(warm.state_dict(), checkpoint)
    source = tmp_path / "published.onnx"
    warm.export(source)
    before = source.read_bytes()
    restored, evidence = restore_float(
        tmp_path,
        reference(tmp_path, source),
        reference(tmp_path, checkpoint),
        reference(tmp_path, original),
        tmp_path / "float_master.onnx",
    )
    a = {t.name: numpy_helper.to_array(t) for t in restored.graph.initializer}
    old = {t.name: numpy_helper.to_array(t) for t in onnx.load(original).graph.initializer}
    assert np.array_equal(a["stem_w"], old["stem_w"])
    weight = next(p for p in warm.parameters() if p.ndim > 1).detach().numpy()
    assert np.array_equal(a["head_w"], weight)
    assert "head_w" in evidence["master_parameters"]
    assert not any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in restored.graph.node)
    assert (tmp_path / "source_roundtrip.onnx").read_bytes() == before == source.read_bytes()


def test_int16_prefix_uses_all_ancestor_operations_and_refuses_unknown_outputs(prepared):
    original, _, _, _, _ = prepared
    assert ancestors(original, ["stem_out"]) == ["stem"]
    assert ancestors(original, ["scores"]) == ["stem", "activation", "head"]
    with pytest.raises(ValueError, match="unresolved"):
        ancestors(original, ["missing"])
