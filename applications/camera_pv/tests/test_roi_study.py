"""Photometry physics/masks, spatial identity, source coverage and ordered trials."""

import copy
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from applications.camera_pv import roi_inputs, roi_study
from applications.camera_pv.improvement import reference
from applications.camera_pv.photometric import PhotometricSpec, augment


def tensors():
    torch = pytest.importorskip("torch")
    images = torch.full((2, 3, 16, 16), 0.4)
    masks = torch.ones((2, 1, 16, 16))
    masks[:, :, :3] = 0
    images[:, :, :3] = -1
    return torch, images, masks


def test_seeded_photometry_preserves_masks_inputs_and_range():
    torch, images, masks = tensors()
    original = images.clone()
    first = augment(
        images, masks, PhotometricSpec(probability=1.0), torch.Generator().manual_seed(7)
    )
    second = augment(
        images, masks, PhotometricSpec(probability=1.0), torch.Generator().manual_seed(7)
    )
    assert torch.equal(first, second) and torch.equal(images, original)
    assert torch.equal(first[:, :, :3], original[:, :, :3])
    assert not torch.equal(first[0], first[1])
    assert first.min() >= -1 and first.max() <= 1
    identity = augment(
        images, masks, PhotometricSpec(probability=0.0), torch.Generator().manual_seed(1)
    )
    assert torch.equal(identity, original)


def test_brightness_has_known_magnitude_and_shadow_is_spatial():
    torch, images, masks = tensors()
    base = PhotometricSpec(
        probability=1.0,
        brightness=(0.5, 0.5),
        contrast=(1.0, 1.0),
        gamma=(1.0, 1.0),
        shadow_probability=0.0,
    )
    transformed = augment(images, masks, base, torch.Generator().manual_seed(3))
    torch.testing.assert_close(transformed[:, :, 4:], torch.full((2, 3, 12, 16), -0.3))
    shadow = augment(
        images,
        masks,
        replace(base, brightness=(1.0, 1.0), shadow_probability=1.0, shadow_depth=(0.5, 0.5)),
        torch.Generator().manual_seed(3),
    )
    assert shadow[0, :, 4:].max() - shadow[0, :, 4:].min() > 0.1
    assert shadow[:, :, 4:].max() <= images[:, :, 4:].max()


def test_geometry_mask_distinguishes_dark_image_pixels_from_black_background():
    torch, images, masks = tensors()
    images[:, :, 8, 8] = -1
    spec = PhotometricSpec(
        probability=1.0,
        brightness=(1.0, 1.0),
        contrast=(0.5, 0.5),
        gamma=(1.0, 1.0),
        shadow_probability=0.0,
    )
    result = augment(images, masks, spec, torch.Generator().manual_seed(2))
    assert (result[:, :, 8, 8] > -1).all()
    assert (result[:, :, :3] == -1).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"probability": 1.1},
        {"gamma": (0.0, 1.0)},
        {"brightness": (2.0, 1.0)},
        {"shadow_depth": (0.0, 0.9)},
    ],
)
def test_unbounded_augmentation_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PhotometricSpec(**kwargs)


def test_context_retains_body_above_ground_polygon_and_zero_margin_is_exact():
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    import numpy as np

    from applications.camera_pv.pklot import crop_slot

    source = image.new("RGB", (50, 50), (20, 80, 40))
    draw.Draw(source).rectangle((18, 7, 22, 9), fill=(255, 0, 0))
    polygon = ((10, 10), (30, 10), (30, 30), (10, 30))
    box = (10, 10, 31, 31)
    tight, _, _, _ = roi_inputs.crop_with_coverage(source, polygon, box, 0.0)
    wider, mask, expanded, _ = roi_inputs.crop_with_coverage(source, polygon, box, 0.2)
    assert tight.tobytes() == crop_slot(source, box, polygon, "polygon_mask").tobytes()
    assert expanded == (6, 6, 35, 35)
    assert ((np.asarray(wider) == (255, 0, 0)).all(axis=2)).any()
    assert mask.size == wider.size
    _, _, clipped, _ = roi_inputs.crop_with_coverage(
        source, ((0, 0), (10, 0), (10, 10), (0, 10)), (0, 0, 11, 11), 0.2
    )
    assert clipped[:2] == (0, 0)


def test_role_cache_binds_exact_input_and_preserves_exclusion_reasons(tmp_path):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("torch")
    from applications.camera_pv.pklot import crop_slot
    from edge_ai.datasets.classification import ImageTransform

    source = image.new("RGB", (30, 30), (150, 100, 50))
    path = tmp_path / "frame.png"
    source.save(path)
    xml = tmp_path / "frame.xml"
    good = '<contour><point x="2" y="2"/><point x="12" y="2"/><point x="2" y="12"/></contour>'
    slots = "".join(
        f'<space id="{i}" occupied="{label}">{good}</space>' for i, label in ((1, 0), (2, 1))
    )
    slots += f'<space id="3">{good}</space>'
    slots += '<space id="4" occupied="1"><contour><point x="-1" y="2"/></contour></space>'
    slots += '<space id="5" occupied="0">' + good.replace('x="12"', 'x="40"') + "</space>"
    xml.write_text('<parking id="pucpr">' + slots + "</parking>")
    frame = {
        "camera": "PUCPR",
        "timestamp": "2012-01-01T10:00:00",
        "role": "train",
        "image": reference(tmp_path, path),
        "annotation": reference(tmp_path, xml),
    }
    invalid_test = {**frame, "role": "test", "image": {"path": "missing.png", "sha256": "a" * 64}}
    data = {"frames": [frame, invalid_test]}
    tight = roi_inputs.cache(tmp_path, data, "train", 0.0, private=False)
    wide = roi_inputs.cache(tmp_path, data, "train", 0.2, private=False)
    assert tight[0].shape == (2, 3, 64, 64) and tight[4].shape == (2, 1, 64, 64)
    expected = ImageTransform().apply_image(
        crop_slot(source, (2, 2, 13, 13), ((2, 2), (12, 2), (2, 12)), "polygon_mask")
    )
    assert tight[3][0]["input_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert {r["slot_id"] for r in tight[5]} == {3, 4, 5}
    roi_inputs.require_same_targets(tight[3], wide[3])
    with pytest.raises(ValueError, match="matching"):
        roi_inputs.require_same_targets(tight[3], wide[3], exact_inputs=True)
    with pytest.raises(FileNotFoundError):
        roi_inputs.cache(tmp_path, data, "test", 0.0, private=False)
    xml.write_text(xml.read_text().replace('occupied="1"', 'occupied="garbage"'))
    with pytest.raises(ValueError, match="occupancy"):
        roi_inputs.read_slots(xml, "PUCPR")


def test_different_labels_cannot_be_compared_as_spatial_variants():
    rows = [
        {"camera": "PUCPR", "timestamp": "t", "slot_id": 1, "label": 0, "input_sha256": "a" * 64}
    ]
    other = copy.deepcopy(rows)
    other[0]["label"] = 1
    with pytest.raises(ValueError, match="matching"):
        roi_inputs.require_same_targets(rows, other)


def test_second_trial_cannot_start_without_first_complete(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(roi_study, "load_protocol", lambda *_: ({}, {}, False))

    def forbidden(*args, **kwargs):
        pytest.fail("image cache reached before previous-trial gate")

    monkeypatch.setattr(roi_study, "cache", forbidden)
    with pytest.raises(FileNotFoundError):
        roi_study.run(tmp_path, Path("protocol/id"), "augmentation_context")
    assert not (tmp_path / "artifacts/camera_pv_roi_trials/id/augmentation_context").exists()
