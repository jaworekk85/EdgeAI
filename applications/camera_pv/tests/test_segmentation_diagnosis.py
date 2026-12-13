import numpy as np

from applications.camera_pv.segmentation import VehicleMask
from applications.camera_pv.segmentation_diagnosis import categorize, pair_facts
from applications.camera_pv.segmentation_quality import match


def mask(box, score=0.9):
    x, y, right, bottom = box
    return VehicleMask("car", score, box, np.ones((bottom-y, right-x), dtype=bool), 0, False)


def test_duplicate_fragment_outline_and_no_annotation_overlap_are_distinct():
    gt = [mask((10, 10, 30, 30))]
    pred = [mask((10, 10, 30, 30)), mask((10, 10, 30, 30), 0.8),
            mask((10, 10, 18, 18), 0.7), mask((20, 10, 45, 30), 0.6),
            mask((60, 60, 65, 65), 0.5)]
    fp, fn = categorize(gt, pred, match(gt, pred)["matches"])
    assert not fn
    assert [r["category"] for r in fp] == ["duplicate_at_match_iou",
        "fragment_of_already_matched_car", "overlaps_car_but_bad_outline",
        "no_overlap_with_annotated_car"]
    assert len(fp) == 4


def test_missing_prediction_is_distinct_from_inaccurate_outline():
    gt = [mask((10, 10, 30, 30)), mask((60, 60, 80, 80))]
    pred = [mask((20, 10, 45, 30))]
    _, fn = categorize(gt, pred, match(gt, pred)["matches"])
    assert [r["category"] for r in fn] == ["outline_below_match_iou", "no_prediction_with_iou_0_1"]


def test_partial_containment_is_not_a_good_instance_match():
    facts = pair_facts(mask((10, 10, 15, 15)), mask((10, 10, 30, 30)))
    assert facts["prediction_inside_truth"] == 1
    assert facts["truth_covered"] == facts["iou"] == 25/400


def test_one_prediction_covering_two_truths_cannot_recall_both():
    gt = [mask((0, 0, 10, 10)), mask((5, 0, 15, 10))]
    pred = [mask((0, 0, 15, 10))]
    fp, fn = categorize(gt, pred, match(gt, pred)["matches"])
    assert not fp and len(fn) == 1
    assert fn[0]["category"] == "shared_prediction_or_assignment"
