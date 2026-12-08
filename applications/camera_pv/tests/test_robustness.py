import json
import subprocess
import sys
from pathlib import Path

import pytest

from applications.camera_pv import robustness_pilot, usability
from applications.camera_pv.generalization import select_new_view, uniform


def test_uniform_metadata_selection_and_unseen_view_day_rule():
    assert uniform(list(range(101)), 3) == [0, 50, 100]
    assert uniform([1, 2], 20) == [1, 2]
    days = [f"2013-01-{i:02d}" for i in range(1, 10)]
    frames = [
        {"day": day, "weather": "Sunny", "timestamp": f"{day}T{h:02d}:00:00"}
        for day in days
        for h in range(6, 18)
    ]
    catalog = {"days": dict.fromkeys(days), "frames": frames, "date_conflicts": [], "unpaired": []}
    selected = select_new_view(catalog, 3)
    assert len(selected) == 6
    assert sorted({r["day"] for r in selected}) == ["2013-01-03", "2013-01-06"]
    assert selected[0]["timestamp"].endswith("06:00:00")
    assert selected[2]["timestamp"].endswith("17:00:00")
    # Labels, when present in external metadata, cannot affect image selection.
    for frame in frames:
        frame["occupied"] = 1
    assert [r["timestamp"] for r in select_new_view(catalog, 3)] == [
        r["timestamp"] for r in selected
    ]


@pytest.fixture
def study_source(tmp_path, monkeypatch):
    from edge_ai.utils.provenance import Provenance

    fake = Provenance("a" * 40, True, "2026-12-07T00:00:00+00:00", {"fixture": "1"})
    monkeypatch.setattr(robustness_pilot, "capture_provenance", lambda *a, **k: fake)
    plan = json.loads((Path(__file__).parents[1] / "robustness_plan.json").read_text())
    base = json.loads((Path(__file__).parents[1] / "energy_plan.json").read_text())
    plan.update(base_energy_plan="base_plan.json", base_replay="base")
    usability.write_json(tmp_path / "plan.json", plan)
    usability.write_json(tmp_path / "base_plan.json", base)
    previous = tmp_path / "previous"
    previous.mkdir()
    usability.write_json(previous / "protocol.json", {"plan": base})
    usability.finish(previous, ("protocol.json",))
    replay_dir = tmp_path / "base"
    replay_dir.mkdir()
    usability.write_json(
        replay_dir / "report.json",
        {"protocol": usability.reference(tmp_path, previous / "protocol.json")},
    )
    usability.write_json(replay_dir / "predictions.json", {"frames": []})
    usability.finish(replay_dir, ("report.json", "predictions.json"))
    pv = tmp_path / "pv"
    pv.mkdir()
    (pv / "hourly.csv").write_text(
        "timestamp_utc,modeled_w_per_wp\n2023-01-01T00:10:00+00:00,0\n"
        "2023-01-01T01:10:00+00:00,0\n",
        encoding="utf-8",
    )
    usability.write_json(
        pv / "source.json",
        {"request": plan["pv_request"], "hourly": usability.reference(tmp_path, pv / "hourly.csv")},
    )
    usability.finish(pv, ("source.json", "hourly.csv"))
    (tmp_path / "source.py").write_text("# frozen study fixture\n")
    monkeypatch.setattr(robustness_pilot, "CODE_PATHS", ("source.py",))
    return tmp_path, pv, plan


def test_study_order_immutable_results_and_frozen_code(study_source):
    root, pv, _ = study_source
    protocol = robustness_pilot.freeze(root, Path("plan.json"), pv)
    with pytest.raises(ValueError, match="previous completed stage"):
        robustness_pilot.run(root, protocol, "sensitivity")
    profile = robustness_pilot.run(root, protocol, "profile")
    second = robustness_pilot.run(root, protocol, "profile")
    assert profile != second
    result, private = usability.read_document(root, profile, "report.json")
    assert not private and result["energy_j"] is None and len(result["cases"]) == 4
    with pytest.raises(ValueError, match="same protocol in order"):
        robustness_pilot.run(root, protocol, "schedules", profile)
    sensitivity = robustness_pilot.run(root, protocol, "sensitivity", profile)
    result, _ = usability.read_document(root, sensitivity, "report.json")
    assert len(result["cases"]) == 16
    (root / "source.py").write_text("# modified implementation\n")
    with pytest.raises(ValueError, match="input/code hash mismatch"):
        robustness_pilot.run(root, protocol, "profile")


def test_private_study_plan_routes_results_privately(study_source):
    root, pv, plan = study_source
    (root / "private").mkdir()
    usability.write_json(root / "private/plan.json", plan)
    protocol = robustness_pilot.freeze(root, Path("private/plan.json"), pv)
    output = robustness_pilot.run(root, protocol, "profile")
    assert output.is_relative_to(root / "private/artifacts")


def test_new_study_modules_import_lazily():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import applications.camera_pv.generalization; "
                "import applications.camera_pv.robustness_pilot; "
                "assert not any(x in sys.modules for x in "
                "('torch','numpy','onnxruntime','PIL','cv2'))"
            ),
        ],
        check=True,
    )
