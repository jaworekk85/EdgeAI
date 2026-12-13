import numpy as np

from applications.camera_pv.parking_decision import choose_threshold, decide, summarize


def test_unknown_overrides_empty_and_occupied_evidence():
    empty = np.zeros((20, 20), dtype=bool)
    known = ~empty
    unknown = empty.copy()
    unknown[5, 5] = True
    poly = [(2, 2), (10, 2), (10, 10), (2, 10)]
    for mask in (empty, ~empty):
        assert decide(1, poly, mask, known, unknown, 0.05).prediction == "unknown"


def test_proxy_overlap_and_outside_frame():
    vehicle = np.zeros((20, 20), dtype=bool)
    vehicle[2:11, 2:11] = True
    known = np.ones_like(vehicle)
    unknown = ~known
    assert (
        decide(1, [(2, 2), (10, 2), (10, 10), (2, 10)], vehicle, known, unknown, 0.05).prediction
        == "occupied"
    )
    assert (
        decide(
            1, [(12, 12), (18, 12), (18, 18), (12, 18)], vehicle, known, unknown, 0.05
        ).prediction
        == "free"
    )
    assert (
        decide(1, [(-1, 2), (10, 2), (10, 10)], vehicle, known, unknown, 0.05).prediction
        == "unknown"
    )


def test_unknown_free_slots_stay_in_recall_denominator_and_missing_truth_is_not_free():
    rows = [
        {"truth": 0, "prediction": "free"},
        {"truth": 0, "prediction": "unknown"},
        {"truth": 1, "prediction": "free"},
        {"truth": None, "prediction": "free"},
    ]
    m = summarize(rows)
    assert m["false_free"] == 1 and m["error_among_predicted_free"] == 0.5
    assert m["free_recall_full_population"] == 0.5
    assert m["labeled"] == 3 and m["unlabeled"] == 1


def test_failed_calibration_never_reports_operating_goal_met():
    rows = [{"truth": 1, "prediction": "free"}] * 20
    result = choose_threshold([(0.02, summarize(rows)), (0.05, summarize(rows))])
    assert not result["calibration_passed"]
