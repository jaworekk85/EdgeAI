import json
from pathlib import Path

import torch

from applications.camera_pv.parking_augmented_train import photometry


def test_photometry_is_seeded_bounded_and_does_not_mutate_source_geometry():
    with torch.random.fork_rng():
        source = torch.linspace(0, 1, 3 * 32 * 32).reshape(1, 3, 32, 32).repeat(4, 1, 1, 1)
        original = source.clone()
        torch.manual_seed(7)
        first = photometry(source)
        torch.manual_seed(7)
        second = photometry(source)
        assert torch.equal(first, second)
        assert torch.equal(source, original)
        assert first.shape == source.shape and first.dtype == source.dtype
        assert torch.isfinite(first).all()
        assert first.min() >= 0 and first.max() <= 1
        assert not torch.equal(first, source)


def test_training_plan_separates_public_slot_proxy_from_physical_gap_claim():
    p = json.loads((Path(__file__).parents[1] / "parking_augmented_plan.json").read_text())
    assert p["epochs"] == 6
    assert "TRAIN only" in p["online_photometry"]
    assert "Original80-class" in p["geometry"]
    assert "not metric unmarked-gap fit" in p["test"]


def test_pinned_polygon_transform_keeps_image_and_mask_coordinates_aligned(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import pytest
    from pycocotools import mask as coco

    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics"))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    pytest.importorskip("ultralytics")
    from ultralytics.data.augment import RandomPerspective

    transform = RandomPerspective(perspective=0)
    transform.size = (64, 64)
    polygon = np.array([[[10, 10], [20, 10], [20, 20], [10, 20]]], dtype=np.float32)
    matrix = np.array([[1, 0, 3], [0, 1, 4], [0, 0, 1]], dtype=np.float32)
    boxes, segments = transform.apply_segments(polygon.copy(), matrix)
    assert np.array_equal(boxes, np.array([[13, 14, 23, 24]], dtype=np.float32))
    original = coco.decode(coco.merge(coco.frPyObjects([polygon.reshape(-1).tolist()], 64, 64)))
    expected = cv2.warpAffine(original, matrix[:2], (64, 64), flags=cv2.INTER_NEAREST)
    actual = coco.decode(coco.merge(coco.frPyObjects([segments.reshape(-1).tolist()], 64, 64)))
    assert np.array_equal(actual, expected)
