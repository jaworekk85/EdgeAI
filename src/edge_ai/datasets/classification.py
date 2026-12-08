"""Task-independent labeled image manifests; no application or runtime imports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from edge_ai.utils.artifacts import sha256_file, validate_digest, workspace_file
from edge_ai.utils.serialization import positive, resolution, to_dict, validate_types


@dataclass(frozen=True)
class ImageTransform:
    size: tuple[int, int] = (64, 64)
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    method: Literal["rgb_bilinear_letterbox_black"] = "rgb_bilinear_letterbox_black"

    def __post_init__(self) -> None:
        validate_types(self)
        resolution(self.size)
        for value in self.std:
            positive(value, "normalization std")

    def apply(self, path: Path):
        from PIL import Image

        with Image.open(path) as source:
            return self.apply_image(source)

    def apply_image(self, source):
        """The same preprocessing for an in-memory image, including a rectified ROI."""
        import numpy as np
        from PIL import Image

        image = source.convert("RGB")
        height, width = self.size
        scale = min(width / image.width, height / image.height)
        resized = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(resized, resample=Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        canvas.paste(image, ((width - resized[0]) // 2, (height - resized[1]) // 2))
        pixels = np.asarray(canvas, dtype=np.float32) / np.float32(255)
        pixels = (pixels - np.asarray(self.mean, dtype=np.float32)) / np.asarray(
            self.std, dtype=np.float32,
        )
        return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32)


@dataclass(frozen=True)
class LabeledImage:
    path: str
    sha256: str
    label: int

    def __post_init__(self) -> None:
        validate_types(self)
        if not self.path or Path(self.path).is_absolute() or ".." in Path(self.path).parts:
            raise ValueError("sample path must be confined and relative")
        validate_digest(self.sha256)
        positive(self.label, "class label", zero=True)


@dataclass(frozen=True)
class ClassificationManifest:
    dataset: str
    split: str
    seed: int
    class_names: tuple[str, ...]
    samples: tuple[LabeledImage, ...]
    transform: ImageTransform
    source_manifest_path: str
    source_manifest_sha256: str

    def __post_init__(self) -> None:
        validate_types(self)
        positive(self.seed, "dataset seed", zero=True)
        if not self.dataset.strip() or not self.split.strip() or not self.samples:
            raise ValueError("classification requires dataset, split and nonempty samples")
        if len(set(self.class_names)) != len(self.class_names) or len(self.class_names) < 2:
            raise ValueError("classification requires at least two unique class names")
        if any(not name.strip() for name in self.class_names):
            raise ValueError("class names must be nonempty")
        if any(sample.label >= len(self.class_names) for sample in self.samples):
            raise ValueError("label outside classifier output")
        if len({s.path for s in self.samples}) != len(self.samples):
            raise ValueError("duplicate classification input path")
        LabeledImage(self.source_manifest_path, self.source_manifest_sha256, 0)

    def digest(self) -> str:
        encoded = json.dumps(to_dict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def verify(self, workspace: Path, *, private: bool = False) -> None:
        for path, digest in [(self.source_manifest_path, self.source_manifest_sha256), *(
            (s.path, s.sha256) for s in self.samples
        )]:
            if sha256_file(workspace_file(workspace, path, private=private)) != digest:
                raise ValueError("classification source/input SHA-256 mismatch")

    def batch(self, workspace: Path, index: int, *, private: bool = False):
        sample = self.samples[index]
        path = workspace_file(workspace, sample.path, private=private)
        return self.transform.apply(path), sample.label

    def require_disjoint(self, other: ClassificationManifest) -> None:
        if not isinstance(other, ClassificationManifest):
            raise ValueError("classification requires matching manifest types")
        if ({s.path for s in self.samples} & {s.path for s in other.samples}
                or {s.sha256 for s in self.samples} & {s.sha256 for s in other.samples}):
            raise ValueError("dataset overlaps another manifest by path or image digest")
        if self.transform != other.transform or self.class_names != other.class_names:
            raise ValueError("classification calibration/evaluation transforms or classes differ")
