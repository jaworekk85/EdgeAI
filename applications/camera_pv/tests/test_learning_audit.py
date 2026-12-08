"""Distinguish blocked ReLU gradients without updating model parameters."""

import pytest

from applications.camera_pv.learning_audit import probe


def test_dead_relu_has_zero_upstream_task_gradient_without_parameter_updates():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2, 2)
    )
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.fill_(-1)
    result = probe(model, torch.ones(4, 3, 4, 4), torch.tensor([0, 0, 0, 1]))
    assert result["parameters_unchanged"]
    assert result["layers"][1]["dead_channels"] == 2
    assert result["layers"][0]["weight_gradient_rms"] == 0
    assert result["layers"][-1]["bias_gradient_rms"] > 0
    assert all(p.grad is None for p in model.parameters())


def test_live_features_have_between_image_variation_and_nonzero_gradient():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2, 2)
    )
    with torch.no_grad():
        model[0].weight.fill_(0.1)
        model[0].bias.zero_()
        model[-1].weight.copy_(torch.tensor([[0.2, 0.1], [-0.1, -0.2]]))
        model[-1].bias.zero_()
    images = torch.arange(1, 5).float().view(4, 1, 1, 1).expand(4, 3, 4, 4)
    result = probe(model, images, torch.tensor([0, 0, 0, 1]))
    assert result["parameters_unchanged"]
    assert result["layers"][1]["dead_channels"] == 0
    assert result["layers"][1]["between_images_rms"] > 0
    assert result["layers"][0]["weight_gradient_rms"] > 0
