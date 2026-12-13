import subprocess
import sys

import numpy as np
import pytest

from applications.camera_pv.metapklot import canonical_image_path, quantiles
from applications.camera_pv.segmentation import SegmentationSpec, VehicleMask
from applications.camera_pv.segmentation_quality import (
    aggregate,
    clip,
    grouped,
    match,
    region,
    truth,
)


def item(box, call=0, score=0.9):
    x, y, right, bottom = box
    return VehicleMask("car", score, box, np.ones((bottom-y, right-x), dtype=bool), call, False)


def test_upstream_prefix_and_metadata_selection():
    name = "UFPR04/Sunny/2012-12-17/2012-12-17_15_30_12.jpg"
    assert canonical_image_path("PKLot/" + name) == canonical_image_path(name)
    assert quantiles(list(range(12)), 2) == [4, 8]
    with pytest.raises(ValueError):
        canonical_image_path("../" + name)


def test_matching_penalizes_duplicate_predictions_and_missed_truth():
    gt = [item((0, 0, 5, 5)), item((10, 10, 15, 15))]
    pred = [item((0, 0, 5, 5)), item((0, 0, 5, 5), score=0.8)]
    for boxes in (False, True):
        m = match(gt, pred, boxes=boxes)
        assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
        assert m["matches"][0]["prediction"] == 0
    assert match(gt, [])["fn"] == 2
    assert match([], pred)["fp"] == 2


def test_complete_region_excludes_unknown_pixels_and_empty_masks():
    roi = region({"width": 20, "height": 20, "annotationsRectangle": [0, 10, 20, 10]})
    assert roi.sum() == 200
    mask = np.ones((20, 20), dtype=bool)
    assert clip(mask, roi).box == (0, 10, 20, 20)
    assert clip(~roi, roi) is None
    with pytest.raises(ValueError):
        region({"width": 20, "height": 20, "annotationsRectangle": [0, 10, 20, 11]})


def test_coco_polygon_rasterization_and_clipping():
    pytest.importorskip("pycocotools")
    roi = np.ones((20, 20), dtype=bool)
    frame = {"annotations": [{"segmentation": [[0, 0, 5, 0, 5, 5, 0, 5]]}]}
    gt = truth(frame, roi)
    assert len(gt) == 1 and gt[0].mask.sum() == 25
    assert gt[0].box == (0, 0, 5, 5)


def test_group_union_retains_pixels_and_clips_before_scoring():
    roi = np.ones((20, 20), dtype=bool)
    pred = grouped([item((0, 0, 5, 5)), item((1, 0, 6, 5), call=1)],
                   roi, SegmentationSpec())
    assert len(pred) == 1 and pred[0].mask.sum() == 30


def test_pooled_metrics_use_counts_not_mean_of_frame_percentages():
    rows = [{k: {"tp": 1, "fp": 1, "fn": 0} for k in ("mask", "box", "pixel")},
            {k: {"tp": 9, "fp": 0, "fn": 10} for k in ("mask", "box", "pixel")}]
    assert aggregate(rows)["mask"]["precision"] == pytest.approx(10/11)
    assert aggregate(rows)["mask"]["recall"] == 0.5


def test_imports_are_lazy():
    subprocess.run([sys.executable, "-c", "import sys; "
                    "import applications.camera_pv.segmentation_quality; "
                    "assert not "
                    "({'torch','numpy','pycocotools','ultralytics'} & set(sys.modules))"],
                   check=True, capture_output=True, timeout=30)
