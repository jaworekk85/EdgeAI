"""Training-only sampling, bounded duplicates, class quotas and role boundaries."""

import copy
from collections import Counter
from dataclasses import replace

import pytest

from applications.camera_pv.targeted_sampling import SamplingSpec, build_bank
from applications.camera_pv.targeted_study import tag_training


def pool():
    groups = {"UFPR05": (38, 39, 40), "UFPR04": (28,)}
    rows = []
    for camera, slots in groups.items():
        for slot in slots:
            for label in (0, 1):
                rows.extend(
                    {
                        "camera": camera,
                        "timestamp": f"t{label}_{i}",
                        "slot_id": slot,
                        "label": label,
                        "priority": i < 10,
                        "role": "train",
                    }
                    for i in range(20)
                )
    rows.extend(
        {
            "camera": "UFPR05",
            "timestamp": f"b{i}",
            "slot_id": 1,
            "label": i % 2,
            "priority": False,
            "role": "train",
        }
        for i in range(1000)
    )
    return rows, SamplingSpec(groups)


def test_bank_keeps_all_unique_sources_and_balances_extra_draws():
    rows, spec = pool()
    original = copy.deepcopy(rows)
    indices, report = build_bank(rows, spec)
    assert rows == original and indices[: len(rows)] == list(range(len(rows)))
    assert report["effective_focused_share"] >= 0.2
    assert max(Counter(indices).values()) <= spec.max_extra_repeats + 1
    quotas = [r["boost"] for r in report["buckets"]]
    assert max(quotas) - min(quotas) <= 1
    assert build_bank(rows, spec)[0] == indices
    assert build_bank(rows, replace(spec, seed=8))[0] != indices


def test_priority_falls_back_to_full_group_when_diversity_is_insufficient():
    rows, spec = pool()
    for row in rows:
        row["priority"] = False
    _, report = build_bank(rows, spec)
    assert not any(b["used_priority"] for b in report["buckets"])


def test_nontraining_duplicates_and_missing_class_are_rejected():
    rows, spec = pool()
    bad = copy.deepcopy(rows)
    bad[0]["role"] = "test"
    with pytest.raises(ValueError, match="training"):
        build_bank(bad, spec)
    with pytest.raises(ValueError, match="duplicate"):
        build_bank([*rows, rows[0]], spec)
    missing = [r for r in rows if not (r["camera"] == "UFPR04" and r["label"] == 0)]
    with pytest.raises(ValueError, match="diversity"):
        build_bank(missing, spec)


def test_source_roles_cannot_be_overwritten_by_training_tags():
    rows = [
        {
            "camera": "UFPR05",
            "timestamp": "2013-01-01T07:00:00",
            "slot_id": 38,
            "label": 1,
            "argmax": 0,
        }
    ]
    key = rows[0]["camera"], rows[0]["timestamp"]
    for role in ("test", "calibration", "validation"):
        with pytest.raises(ValueError, match="roles"):
            tag_training(rows, {key: {"role": role, "weather": "Sunny"}}, "supplement")
    result = tag_training(rows, {key: {"role": "train", "weather": "Sunny"}}, "supplement")
    assert result[0]["priority"] and result[0]["role"] == "train"
