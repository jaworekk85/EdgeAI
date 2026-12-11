"""Weather/daytime selection and unchanged-policy evaluation guards."""

import copy
from datetime import date, timedelta

import pytest

from applications.camera_pv.local_coverage import (
    WEATHERS,
    class_coverage,
    require_frozen_policies,
    select_frames,
)


def catalog():
    frames, days = [], {}
    for i in range(35):
        day = (date(2020, 1, 1) + timedelta(days=i)).isoformat()
        weather = WEATHERS[i % 3]
        days[day] = {"frames": 24, "weather": {weather: 24}}
        frames.extend(
            dict(day=day, timestamp=f"{day}T{h:02d}:00:00", weather=weather) for h in range(24)
        )
    return {"frames": frames, "days": days}


def test_selection_is_label_blind_future_weekdays_and_strictly_daytime():
    data = catalog()
    plan = dict(start_hour=10, end_hour=16, days_per_weather=2, frames_per_day=4)
    excluded = {"2020-01-03", "2020-01-06"}
    rows = select_frames(data, excluded, "2020-01-02", plan)
    assert len(rows) == 24
    days = {r["day"] for r in rows}
    assert len(days) == 6 and not days & excluded
    assert all(
        r["role"] == "test"
        and r["day"] > "2020-01-02"
        and date.fromisoformat(r["day"]).weekday() < 5
        and 10 <= int(r["timestamp"][11:13]) < 16
        for r in rows
    )
    for weather in WEATHERS:
        assert len({r["day"] for r in rows if r["weather"] == weather}) == 2
    # Inject extreme labels/scores: they cannot change the ordered selected times.
    changed = copy.deepcopy(data)
    for i, frame in enumerate(changed["frames"]):
        frame.update(label=i % 2, free_score=float(i % 2))
    assert [r["timestamp"] for r in select_frames(changed, excluded, "2020-01-02", plan)] == [
        r["timestamp"] for r in rows
    ]
    # The first eligible dates, rather than a favorable later subset, are required.
    assert min(r["day"] for r in rows if r["weather"] == "Cloudy") == "2020-01-09"


def test_missing_weather_or_short_days_cannot_silently_change_the_sampling_rule():
    data = catalog()
    plan = dict(start_hour=10, end_hour=16, days_per_weather=2, frames_per_day=7)
    with pytest.raises(ValueError, match="insufficient"):
        select_frames(data, set(), "2020-01-02", plan)
    plan["frames_per_day"] = 4
    with pytest.raises(ValueError, match="Cloudy"):
        select_frames(
            data,
            {d for d in data["days"] if data["days"][d]["weather"] == {"Cloudy": 24}},
            "2020-01-02",
            plan,
        )


def test_actual_coverage_reports_missing_or_empty_weather_groups_as_failures():
    plan = dict(minimum_class_targets_per_weather=2, minimum_occupied_fraction_per_weather=0.2)
    rows = [dict(weather="Sunny", label=label) for label in (0, 0, 1, 1)]
    rows += [dict(weather="Rainy", label=0) for _ in range(4)]
    result = class_coverage(rows, plan)
    assert result["Sunny"]["adequate"]
    assert not result["Rainy"]["adequate"] and not result["Cloudy"]["adequate"]
    assert result["Cloudy"]["occupied"] == result["Cloudy"]["free"] == 0


def test_coverage_cannot_refit_a_cut_change_a_model_or_relax_the_rule():
    parent = {"rule": {"max_error": 0.01}}
    trained, source = {"onnx": "adapted"}, {"onnx": "parent"}
    decision = dict(
        parent_global_cut=0.99, parent_local={"threshold": 0.7}, adapted_local={"threshold": 0.6}
    )
    protocol = {
        "models": {"parent": "parent", "adapted": "adapted"},
        "rule": parent["rule"],
        "policies": {
            "parent_global": {"model": "parent", "cut": 0.99},
            "parent_local": {"model": "parent", "cut": 0.7},
            "adapted_local": {"model": "adapted", "cut": 0.6},
        },
    }
    require_frozen_policies(protocol, parent, trained, decision, source)
    for key in ("models", "rule", "policies"):
        changed = copy.deepcopy(protocol)
        changed[key] = {}
        with pytest.raises(ValueError, match="frozen models, cuts and rule"):
            require_frozen_policies(changed, parent, trained, decision, source)
