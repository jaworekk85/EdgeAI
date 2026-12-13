import numpy as np
import pytest

from applications.camera_pv.box_mask_pilot import parse_boxes, screen


def test_carpk_boxes_preserve_annotation_order_and_reject_invalid_geometry():
    boxes = parse_boxes("1 2 10 15 0\n\n20 25 40 50 0", 80, 60)
    assert boxes[0].box == (1, 2, 10, 15)
    assert boxes[1].identifier == "2"
    for bad in (
        "",
        "1 2 nan 4 0",
        "1.5 2 10 15 0",
        "-1 0 4 4 0",
        "1 2 100 15 0",
        "1 2 1 4 0",
        "1 2 3",
    ):
        with pytest.raises(ValueError):
            parse_boxes(bad, 80, 60)


def test_screen_rejects_empty_mask_and_low_teacher_score():
    empty = np.zeros((30, 30), dtype=bool)
    assert not screen(empty, (5, 5, 25, 25), 0.99)["screen_passed"]
    mask = empty.copy()
    mask[8:22, 8:22] = True
    assert screen(mask, (5, 5, 25, 25), 0.9)["screen_passed"]
    assert not screen(mask, (5, 5, 25, 25), 0.7)["screen_passed"]
    assert "not_ground_truth" in screen(mask, (5, 5, 25, 25), 0.9)["status"]


def test_screen_catches_mask_spill_and_fragmentation_without_reference_truth():
    mask = np.zeros((40, 40), dtype=bool)
    mask[0:20, 0:20] = True
    assert not screen(mask, (10, 10, 30, 30), 0.99)["checks"]["containment"]
    mask[:] = False
    mask[5:13, 5:13] = True
    mask[17:25, 17:25] = True
    assert not screen(mask, (4, 4, 26, 26), 0.99)["checks"]["largest_component"]
