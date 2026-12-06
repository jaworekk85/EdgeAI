"""Two fixed widths of a depthwise-separable classifier; Torch is optional and lazy."""

ARCHITECTURE = "parking_ds_cnn_v1"
WIDE_ARCHITECTURE = "parking_ds_cnn_wide_v1"


def build_model(architecture=ARCHITECTURE):
    import torch.nn as nn

    if architecture == ARCHITECTURE:
        first, second, third = 16, 32, 64
    elif architecture == WIDE_ARCHITECTURE:
        first, second, third = 32, 64, 128
    else:
        raise ValueError("unsupported parking architecture")

    def separable(inputs, outputs):
        return nn.Sequential(
            nn.Conv2d(inputs, inputs, 3, stride=2, padding=1, groups=inputs), nn.ReLU(),
            nn.Conv2d(inputs, outputs, 1), nn.ReLU(),
        )

    return nn.Sequential(
        nn.Conv2d(3, first, 3, stride=2, padding=1), nn.ReLU(),
        separable(first, second), separable(second, third), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(third, 2),
    )


def load_model(variant, path):
    import torch

    if variant.architecture not in (ARCHITECTURE, WIDE_ARCHITECTURE) or variant.precision != "fp32":
        raise ValueError("unsupported parking model identity")
    model = build_model(variant.architecture)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()
