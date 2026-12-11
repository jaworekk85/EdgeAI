import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from applications.camera_pv import segmentation as seg
from applications.camera_pv import segmentation_pilot as pilot
from applications.camera_pv.improvement import finish, read_document, reference
from applications.camera_pv.train import write_json


@pytest.mark.parametrize("size", [(1280, 720), (123, 842), (320, 320), (321, 321)])
def test_tile_grid_covers_every_pixel_without_redundant_origins(size):
    width, height = size
    boxes = seg.tile_boxes(width, height, seg.SegmentationSpec())
    coverage = np.zeros((height, width), dtype=np.int16)
    assert len(set(boxes)) == len(boxes)
    for x0, y0, x1, y1 in boxes:
        assert 0 < x1 - x0 <= 320 and 0 < y1 - y0 <= 320
        coverage[y0:y1, x0:x1] += 1
    assert coverage.min() >= 1
    if size == (1280, 720):
        assert len(boxes) == 28 and coverage.max() > 1


@pytest.mark.parametrize("kwargs", [
    {"tile_size": 96}, {"overlap": 320}, {"overlap": 0}, {"threads": 4},
    {"confidence": float("nan")}, {"confidence": 0}, {"seed": -1},
])
def test_bounded_spec(kwargs):
    with pytest.raises(ValueError):
        seg.SegmentationSpec(**kwargs)


def test_exact_reprojection_preserves_disconnected_pixels_and_frame_edge():
    mask = np.zeros((20, 30), dtype=np.bool_)
    mask[0:3, 5:10] = True
    mask[7, 11] = True
    instance = seg.reproject_mask(mask, "car", 0.9, (100, 0, 130, 20), (200, 200), 3)
    assert instance.box == (105, 0, 112, 8)
    assert not instance.touches_internal_tile_edge  # top is the physical image edge
    reconstructed = seg.visible_union([instance], (200, 200))
    assert reconstructed.sum() == mask.sum() == 16
    assert reconstructed[7, 111] and reconstructed[0, 105]
    mask[0:3, 5:10] = False
    assert instance.mask.sum() == 16  # no retained reference to the temporary tile


def test_internal_seam_is_flagged_and_invalid_scale_is_rejected():
    mask = np.ones((20, 30), dtype=np.bool_)
    instance = seg.reproject_mask(mask, "car", 0.8, (10, 10, 40, 30), (200, 200), 0)
    assert instance.touches_internal_tile_edge
    with pytest.raises(ValueError, match="native-resolution"):
        seg.reproject_mask(mask[:10], "car", 0.8, (10, 10, 40, 30), (200, 200), 0)
    assert seg.reproject_mask(mask & False, "car", 0.8, (0, 0, 30, 20), (200, 200), 0) is None


def vehicle(box, call, *, score=0.8, clipped=False):
    x0, y0, x1, y1 = box
    return seg.VehicleMask(
        "car", score, box, np.ones((y1 - y0, x1 - x0), dtype=np.bool_), call, clipped,
    )


def test_cross_tile_duplicate_grouping_preserves_all_union_pixels():
    # A truncated second prediction protrudes a little; a representative-only map loses pixels.
    whole = vehicle((10, 10, 40, 40), 0, score=0.7)
    clipped = vehicle((20, 10, 42, 40), 1, score=0.99, clipped=True)
    adjacent = vehicle((45, 10, 70, 40), 1)
    items = [whole, clipped, adjacent]
    groups = seg.duplicate_groups(items, 0.65)
    assert sorted(groups) == [[0, 1], [2]]
    union = seg.visible_union(items, (100, 100))
    assert union[15, 41] and not union[15, 43]
    assert union.sum() == 32 * 30 + 25 * 30


def test_same_call_instances_cannot_be_collapsed_through_another_tile():
    a = vehicle((10, 10, 40, 40), 0, score=0.95)
    b = vehicle((10, 10, 40, 40), 0, score=0.7)
    c = vehicle((10, 10, 40, 40), 1, score=0.8)
    assert seg.duplicate_groups([a, b, c], 0.65) == [[0, 2], [1]]


def test_saved_masks_are_exact_and_missing_detection_is_not_vacancy(tmp_path):
    item = vehicle((10, 10, 40, 40), 0)
    result = pilot.save_variant(
        tmp_path, "example", np.zeros((60, 80, 3), dtype=np.uint8), [item], [],
        seg.SegmentationSpec(),
    )
    with np.load(tmp_path / "example_masks.npz", allow_pickle=False) as arrays:
        assert np.array_equal(arrays["mask_0000"], item.mask)
        assert arrays["visible_vehicle_union"].sum() == 900
    assert result["raw_instances"][0]["mask_sha256"] == hashlib.sha256(
        item.mask.tobytes(),
    ).hexdigest()
    empty = pilot.save_variant(
        tmp_path, "empty", np.zeros((60, 80, 3), dtype=np.uint8), [], [],
        seg.SegmentationSpec(),
    )
    assert empty["group_count"] == 0
    assert not any("free" in key or "vacan" in key or "usable" in key for key in empty)


def test_protocol_freezes_public_source_weights_code_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "capture_provenance", lambda *a, **k: {})
    monkeypatch.setattr(pilot, "version", lambda _: pilot.PACKAGE_VERSION)
    for name in pilot.CODE_PATHS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source fixture", encoding="utf-8")
    source = tmp_path / "artifacts/source"
    source.mkdir(parents=True)
    cases = []
    for index in range(5):
        path = source / f"frame_{index}.png"
        path.write_bytes(bytes([index]))
        cases.append({"source": {"split": "train", "image": reference(tmp_path, path),
                                 "timestamp": f"2013-01-0{index + 1}T12:00:00"},
                      "image_size": [1280, 720], "weather": "Cloudy"})
    write_json(source / "protocol.json", {"cases": cases})
    finish(source, ("protocol.json",))
    weights = tmp_path / "artifacts/weights"
    weights.mkdir()
    (weights / "model.pt").write_bytes(b"not executed")
    write_json(weights / "source.json", {
        "url": pilot.WEIGHTS_URL, "weights": reference(tmp_path, weights / "model.pt"),
    })
    finish(weights, ("source.json", "model.pt"))
    plan = json.loads((Path(__file__).parents[1] / "segmentation_plan.json").read_text())
    plan["source_protocol"] = "artifacts/source"
    write_json(tmp_path / "plan.json", plan)
    first = pilot.freeze(tmp_path, Path("plan.json"), Path("artifacts/weights"))
    second = pilot.freeze(tmp_path, Path("plan.json"), Path("artifacts/weights"))
    assert first != second
    protocol, private = read_document(tmp_path, first, "protocol.json")
    assert not private and len(protocol["frames"]) == 5
    pilot.verify(tmp_path, protocol)
    (weights / "model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        pilot.verify(tmp_path, protocol)


def test_segmentation_imports_keep_heavy_dependencies_lazy():
    code = (
        "import sys; import applications.camera_pv.segmentation_pilot; "
        "assert not ({'torch','torchvision','numpy','cv2','ultralytics'} & set(sys.modules))"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=30)
