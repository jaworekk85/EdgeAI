"""Unused-date selection must remain metadata-only and preserve weather coverage."""

import copy

import pytest

from applications.camera_pv.esp32_fresh import referenced_days, select


def test_recursive_day_exclusions_include_nested_old_roles():
    value = {
        "excluded_prior_days": ["2012-01-01"],
        "frames": [
            {"camera": "PUCPR", "timestamp": "2012-01-02T10:00:00"},
            {"camera": "UFPR04", "timestamp": "2012-01-03T10:00:00"},
        ],
        "bank": {"rows": [{"camera": "PUCPR", "timestamp": "2012-01-04T10:00:00"}]},
    }
    assert referenced_days(value) == {"2012-01-01", "2012-01-02", "2012-01-04"}


def test_select_excludes_prior_days_weekends_and_short_groups_without_reading_labels():
    catalog = {"frames": [], "days": {}}
    for day, weather in [
        ("2012-10-01", "Sunny"),
        ("2012-10-02", "Sunny"),
        ("2012-10-03", "Rainy"),
        ("2012-10-04", "Cloudy"),
        ("2012-10-06", "Sunny"),
    ]:
        catalog["days"][day] = {"frames": 10}
        catalog["frames"].extend(
            {"day": day, "weather": weather, "timestamp": day + f"T08:{i:02d}:00"}
            for i in range(10)
        )
    plan = {"frames_per_weather": 8, "start_hour": 8, "end_hour": 16}
    frames = select(catalog, {"2012-10-01"}, plan)
    assert len(frames) == 24
    assert {f["day"] for f in frames} == {"2012-10-02", "2012-10-03", "2012-10-04"}
    other = copy.deepcopy(catalog)
    for row in other["frames"]:
        row["label"] = "must not affect selection"
    assert [(r["timestamp"], r["weather"]) for r in select(other, {"2012-10-01"}, plan)] == [
        (r["timestamp"], r["weather"]) for r in frames
    ]
    with pytest.raises(ValueError, match="Rainy"):
        select(catalog, {"2012-10-03"}, plan)
