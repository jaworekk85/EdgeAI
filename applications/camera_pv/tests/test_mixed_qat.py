"""Mixed QAT preserves all float-prefix/grid buffers while integer masters learn."""

import hashlib
import json
import subprocess
import sys

import pytest

from applications.camera_pv.mixed_precision import verify_prefix
from applications.camera_pv.mixed_qat import augment
from applications.camera_pv.qat_model import build_model, grid_hashes, parameter_hashes
from applications.camera_pv.qat_resume import same_graph
from applications.camera_pv.tests.test_mixed_precision import prepared as prepared


def reference(path):
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_training_changes_integer_masters_but_not_float_prefix_or_grids(prepared, tmp_path):
    import onnx
    import torch

    original, _, _, mixed_path, _ = prepared
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = build_model(tmp_path, reference(mixed_path))
    before, buffers = parameter_hashes(model), grid_hashes(model)
    assert sum(p.numel() for p in model.parameters()) == 4  # excludes stem's FP32 weight
    x = torch.rand(4, 1, 2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 1, 0, 1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert parameter_hashes(model) != before and grid_hashes(model) == buffers
    target = tmp_path / "trained.onnx"
    model.export(target)
    assert same_graph(tmp_path, reference(mixed_path), reference(target))
    assert verify_prefix(original, onnx.load(target), ["stem_out"], ["stem"])[
        "fp32_prefix_verified"
    ]


def test_actual_master_checkpoint_reproduces_its_integer_export(prepared, tmp_path):
    import torch

    _, _, _, mixed_path, _ = prepared
    model = build_model(tmp_path, reference(mixed_path))
    with torch.no_grad():
        next(model.parameters()).add_(0.01)
    checkpoint = tmp_path / "master.pt"
    torch.save(model.state_dict(), checkpoint)
    model.export(tmp_path / "first.onnx")
    restored = build_model(tmp_path, reference(mixed_path))
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    restored.export(tmp_path / "second.onnx")
    assert (tmp_path / "first.onnx").read_bytes() == (tmp_path / "second.onnx").read_bytes()


def test_augmentation_is_seeded_and_stays_inside_rgb_range():
    import torch

    from applications.camera_pv.transfer_data import MEAN, STD

    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    original = (torch.linspace(0, 1, 4 * 3 * 8 * 8).reshape(4, 3, 8, 8) - mean) / std
    a = augment(original.clone(), torch.Generator().manual_seed(7), 0.15)
    b = augment(original.clone(), torch.Generator().manual_seed(7), 0.15)
    assert torch.equal(a, b) and a.shape == original.shape
    rgb = a * std + mean
    assert rgb.min() >= -1e-6 and rgb.max() <= 1 + 1e-6


def test_cpu_limits_apply_in_a_separate_process_without_modifying_test_runner():
    pytest.importorskip("torch")
    command = """
import json
from applications.camera_pv.mixed_qat import configure_cpu
from edge_ai.utils.serialization import to_dict
print(json.dumps(to_dict(configure_cpu(dict(minimum_available_gib=0, training_threads=2,
                                    seed=7, preferred_cpu_affinity=[4,6])))))
"""
    result = subprocess.run(
        [sys.executable, "-c", command], capture_output=True, text=True, check=True
    )
    resource = json.loads(result.stdout)
    assert resource["threads"] == 2 and len(resource["affinity"]) <= 2
    assert resource["tensor_device"] == "cpu" and resource["cuda_model_allocations"] == 0


def test_export_guard_verifies_actual_codes_and_detects_a_tampered_weight(prepared, tmp_path):
    import numpy as np
    import onnx
    import torch
    from onnx import numpy_helper

    from applications.camera_pv.mixed_qat_export import export_integer, verify_master_codes

    _, _, _, mixed_path, _ = prepared
    model = build_model(tmp_path, reference(mixed_path))
    target = tmp_path / "verified.onnx"
    result = export_integer(
        tmp_path, model, (np.ones((1, 1, 2, 2), np.float32),), target, reference(mixed_path)
    )
    assert result["master_integer_codes_exact"] and result["initial_integer_codes_equal"]
    exported = onnx.load(target)
    name = next(iter(model.specs))
    for tensor in exported.graph.initializer:
        if tensor.name == name:
            value = numpy_helper.to_array(tensor).copy()
            value.flat[0] = 0 if value.flat[0] else 1
            tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
    with pytest.raises(ValueError, match="actual QAT masters"):
        verify_master_codes(model, exported)
    assert all(p.device == torch.device("cpu") for p in model.parameters())
