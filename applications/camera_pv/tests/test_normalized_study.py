"""Normalization, decay groups and success/failure of the train-only gate."""

from dataclasses import replace

import pytest


def test_normalized_architecture_and_bn_can_fold_for_inference():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from applications.camera_pv.normalized_study import build_model

    torch.manual_seed(7)
    model = build_model().eval()
    assert sum(p.numel() for p in model.parameters()) == 115074
    convs = [x for x in model if isinstance(x, nn.Conv2d)]
    assert len(convs) == 7 and all(x.bias is None for x in convs)
    for i, layer in enumerate(model):
        if isinstance(layer, nn.Conv2d):
            assert isinstance(model[i + 1], nn.BatchNorm2d)
    images = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        assert model(images).shape == (2, 2)
        fused = torch.nn.utils.fusion.fuse_conv_bn_eval(model[0], model[1])
        torch.testing.assert_close(fused(images), model[1](model[0](images)))


def test_decay_groups_exclude_norm_vectors_and_biases_and_cover_each_parameter():
    pytest.importorskip("torch")
    from applications.camera_pv.normalized_study import NormalizedSpec, build_model, optimizer_for

    model = build_model()
    optimizer = optimizer_for(model, NormalizedSpec())
    decayed, exempt = optimizer.param_groups
    assert decayed["weight_decay"] == 1e-4 and exempt["weight_decay"] == 0
    assert all(p.ndim > 1 for p in decayed["params"])
    assert all(p.ndim == 1 for p in exempt["params"])
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(set(ids)) == len(ids) == len(list(model.parameters()))


def test_gate_requires_repeatable_eval_success_and_rejects_unlearnable_labels():
    torch = pytest.importorskip("torch")
    from applications.camera_pv.normalized_study import NormalizedSpec, learnability

    torch.set_num_threads(1)
    spec = replace(NormalizedSpec(), learning_rate=0.2)
    rule = dict(
        max_steps=60, check_every=10, min_accuracy=1.0, max_eval_loss=0.1, consecutive_checks=2
    )
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    result = learnability(
        model, torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]), spec, rule
    )
    assert result["passed"] and result["history"][-1]["consecutive"] == 2
    assert len(result["history"]) >= 2
    impossible = learnability(
        torch.nn.Linear(2, 2),
        torch.zeros(2, 2),
        torch.tensor([0, 1]),
        spec,
        {**rule, "max_steps": 20},
    )
    assert not impossible["passed"] and impossible["history"][-1]["step"] == 20
