"""Bounded, unpaced saved-image replay with a stable manifest order."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edge_ai.conditions.observations import InputObservation
from edge_ai.conditions.schedule import resolve_conditions, validate_conditions
from edge_ai.datasets.manifest import DatasetManifest
from edge_ai.datasets.preprocessing import load_rgb_crop, normalize_rgb, preprocess_image
from edge_ai.utils.artifacts import sha256_file, workspace_file


class ManifestStream:
    def __init__(self, manifest: DatasetManifest, workspace: Path, *, private: bool = False):
        self.manifest, self.workspace, self.private = manifest, workspace, private
        self.paths = []
        for sample in manifest.samples:
            path = workspace_file(workspace, sample.path, private=private)
            if sha256_file(path) != sample.sha256:
                raise ValueError("stream input SHA-256 differs from manifest")
            self.paths.append(path)

    def batch(self, index: int):
        sample = self.manifest.samples[index % len(self.manifest.samples)]
        path = self.paths[index % len(self.paths)]
        # Recheck at use as well: replay must not silently consume changed files.
        if sha256_file(path) != sample.sha256:
            raise ValueError("stream input changed during replay")
        return preprocess_image(path, self.manifest.preprocessing), sample.label


@dataclass(frozen=True)
class StreamItem:
    batch: Any
    label: int
    observation: InputObservation


class ConditionedStream:
    def __init__(self, manifest, workspace, conditions, frame_rate, seed, *, private=False):
        validate_conditions(conditions, frame_rate)
        self.source = ManifestStream(manifest, workspace, private=private)
        self.conditions, self.frame_rate, self.seed = conditions, frame_rate, seed

    def batch(self, index: int) -> StreamItem:
        import numpy as np

        from edge_ai.conditions.transforms import apply_conditions, pixel_statistics, tensor_digest

        manifest = self.source.manifest
        sample = manifest.samples[index % len(manifest.samples)]
        path = self.source.paths[index % len(manifest.samples)]
        if sha256_file(path) != sample.sha256:
            raise ValueError("conditioned stream input changed during replay")
        time_s, resolved = resolve_conditions(self.conditions, self.frame_rate, self.seed,
                                             sample.sha256, index)
        pixels = apply_conditions(load_rgb_crop(path, manifest.preprocessing), resolved)
        batch = normalize_rgb(pixels, manifest.preprocessing)
        observation = InputObservation(index, time_s, resolved, tensor_digest(batch),
                                       pixel_statistics(pixels), np.__version__)
        return StreamItem(batch, sample.label, observation)
