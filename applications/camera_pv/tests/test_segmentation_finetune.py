import json
from pathlib import Path

import pytest

from applications.camera_pv.segmentation_finetune import split_days


def test_training_roles_are_whole_disjoint_days_and_exclude_prior_evaluation():
    days = [f"2013-01-{i:02}" for i in range(1, 21)]
    excluded = days[4:8]
    roles = split_days(days, excluded)
    assert {key: len(value) for key, value in roles.items()} == {"train": 2, "val": 1, "test": 1}
    flattened = sum(roles.values(), [])
    assert len(set(flattened)) == 4
    assert not set(flattened) & set(excluded)


def test_insufficient_dates_do_not_fall_back_to_random_tile_split():
    with pytest.raises(ValueError):
        split_days(["day1", "day2", "day3"], [])


def test_recipe_keeps_input_and_architecture_bounded():
    plan = json.loads((Path(__file__).parents[1]/"segmentation_finetune_plan.json").read_text())
    assert plan["training"]["imgsz"] == 320
    assert plan["training"]["epochs"] == 3
    assert plan["training"]["device"] == "cpu"
    assert plan["tiles_per_frame"] == 6
    assert "original80" in plan["architecture"]


def test_assessment_replaces_cross_weather_validation_day_before_inference(tmp_path, monkeypatch):
    from applications.camera_pv import segmentation_finetune_assess as assess

    frames = [{"camera": "UFPR04", "weather": "Rainy", "day": f"day{i}", "role": "test"}
              for i in range(16)]
    frames += [{"camera": "UFPR05", "weather": "Sunny", "day": "2013-04-12", "role": "test"}
               for _ in range(2)]
    frames += [{"camera": "UFPR05", "weather": "Rainy", "day": "2013-04-12", "role": "val"}]
    training = {"plan": {"source_quality": "prior"}, "frames": frames}

    def document(w, path, name):
        if str(path) == "prior":
            return {"frames": [], "plan": {"model_protocol": "pilot"}}, False
        if str(path) == "pilot":
            return {"frames": []}, False
        return {"sources": [{"camera": "UFPR05", "archive": {"path": "archive"}}]}, False

    images = [{"id": i, "file_name": f"PKLot/UFPR05/Sunny/2013-04-16/2013-04-16_{i:02}_00_00.jpg"}
              for i in range(4)]
    monkeypatch.setattr(assess, "read_document", document)
    monkeypatch.setattr(assess, "read_annotations", lambda _: {"images": images, "annotations": []})
    monkeypatch.setattr(assess, "local_index", lambda _: {
        row["file_name"].removeprefix("PKLot/"): [Path("fixture.jpg")] for row in images})
    monkeypatch.setattr(assess, "reference", lambda w, p: {"path": str(p), "sha256": "fixture"})
    selected, removed = assess.clean_holdout(tmp_path, training)
    assert len(selected) == 18 and len(removed) == 2
    assert not any(row["day"] == "2013-04-12" for row in selected)
    assert len([row for row in selected if row["day"] == "2013-04-16"]) == 2
