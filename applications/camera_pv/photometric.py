"""Seeded CPU training photometry; black ROI/letterbox pixels remain black."""

from __future__ import annotations

from dataclasses import dataclass

from edge_ai.utils.serialization import validate_types


@dataclass(frozen=True)
class PhotometricSpec:
    probability: float = 0.8
    brightness: tuple[float, float] = (0.65, 1.35)
    contrast: tuple[float, float] = (0.7, 1.3)
    gamma: tuple[float, float] = (0.7, 1.5)
    shadow_probability: float = 0.35
    shadow_depth: tuple[float, float] = (0.15, 0.5)
    shadow_softness: float = 0.15

    def __post_init__(self) -> None:
        validate_types(self)
        for value in (self.probability, self.shadow_probability):
            if not 0 <= value <= 1:
                raise ValueError("photometric probability outside [0,1]")
        for bounds in (self.brightness, self.contrast, self.gamma):
            if len(bounds) != 2 or not 0 < bounds[0] <= bounds[1] <= 2:
                raise ValueError("photometric factors require positive ordered bounded ranges")
        if (
            len(self.shadow_depth) != 2
            or not 0 <= self.shadow_depth[0] <= self.shadow_depth[1] <= 0.8
            or not 0 < self.shadow_softness <= 1
        ):
            raise ValueError("invalid bounded soft-shadow recipe")


def augment(images, coverage, spec: PhotometricSpec, generator):
    """RGB is recovered from coverage at 64px, modified, then masked again.

    Coverage is geometric and independent of image darkness. This is post-resize
    photometry, not a sensor/exposure simulator. One draw per image, shared by RGB.
    """
    import torch

    if (
        images.ndim != 4
        or images.shape[1] != 3
        or coverage.shape != (len(images), 1, *images.shape[-2:])
        or images.device.type != "cpu"
        or coverage.device.type != "cpu"
    ):
        raise ValueError("photometry requires matching CPU RGB images and geometric coverage")
    with torch.no_grad():
        count = len(images)

        def draw(bounds):
            return bounds[0] + torch.rand((count, 1, 1, 1), generator=generator) * (
                bounds[1] - bounds[0]
            )

        enabled = torch.rand((count, 1, 1, 1), generator=generator) < spec.probability
        color = (((images + 1) / 2) / coverage.clamp_min(1e-6)).clamp(0, 1)
        color = color * draw(spec.brightness)
        luminance = (color * color.new_tensor((0.2989, 0.5870, 0.1140))[None, :, None, None]).sum(
            1,
            keepdim=True,
        )
        mean = (luminance * coverage).sum((2, 3), keepdim=True) / coverage.sum(
            (2, 3),
            keepdim=True,
        ).clamp_min(1e-6)
        color = ((color - mean) * draw(spec.contrast) + mean).clamp(0, 1).pow(draw(spec.gamma))
        shadow = torch.rand((count, 1, 1, 1), generator=generator) < spec.shadow_probability
        angle = draw((0.0, 2 * torch.pi))
        offset = draw((-0.6, 0.6))
        depth = draw(spec.shadow_depth)
        y = torch.linspace(-1, 1, images.shape[-2])[None, None, :, None]
        x = torch.linspace(-1, 1, images.shape[-1])[None, None, None, :]
        dark_side = torch.sigmoid(
            (x * angle.cos() + y * angle.sin() - offset) / spec.shadow_softness
        )
        color = color * (1 - shadow * depth * dark_side)
        transformed = (color.clamp(0, 1) * coverage) * 2 - 1
        return torch.where(enabled, transformed, images)
