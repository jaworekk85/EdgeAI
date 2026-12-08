import json
from pathlib import Path

import pytest

from applications.camera_pv import energy_pilot, usability
from applications.camera_pv.tests.test_usability import pilot_source  # noqa: F401


@pytest.fixture
def energy_source(pilot_source, monkeypatch):  # noqa: F811 -- injected pytest fixture
    workspace, data = pilot_source
    source = usability.reference(workspace, data / "manifest.json")
    (workspace / "trained.json").write_text("{}")
    (workspace / "record.json").write_text("{}")
    assets = {
        "privacy": "public",
        "onnx": {"sha256": "a" * 64},
        "checkpoint": {"sha256": "b" * 64},
        "manifests": {
            "train": {
                "source_manifest_sha256": source["sha256"],
                "class_names": ["free", "occupied"],
                "transform": {},
            }
        },
    }
    monkeypatch.setattr(energy_pilot, "load_trained", lambda *a, **k: assets)
    decision = workspace / "decision"
    decision.mkdir()
    usability.write_json(
        decision / "decision.json",
        {
            "threshold": 0.99,
            "trained": usability.reference(workspace, Path("trained.json")),
            "record": usability.reference(workspace, Path("record.json")),
            "onnx_sha256": "a" * 64,
            "checkpoint_sha256": "b" * 64,
        },
    )
    usability.finish(decision, ("decision.json",))
    plan = json.loads((Path(__file__).parents[1] / "energy_plan.json").read_text())
    plan.update(
        source_manifest=source["path"],
        trained="trained.json",
        decision="decision",
        start="2013-01-01T00:00:00",
        days=2,
        battery_capacities_wh=[1.0],
        panel_powers_w=[0.0],
        profiles=[
            {"name": "dark", "sunrise_hour": 6.0, "sunset_hour": 18.0, "daily_factors": [0.0, 0.0]}
        ],
    )
    plan["node"]["slots"] = 2
    usability.write_json(workspace / "plan.json", plan)
    (workspace / "source.py").write_text("# frozen energy fixture\n")
    monkeypatch.setattr(energy_pilot, "CODE_PATHS", ("source.py",))
    monkeypatch.setattr(energy_pilot, "capture_provenance", usability.capture_provenance)

    def fake_predict(root, protocol, private):
        return [
            {
                "time_s": f["time_s"],
                "timestamp": f["timestamp"],
                "image": f["samples"][0]["image"],
                "slots": [
                    {"label": s["occupied"], "prediction": s["occupied"], "crop": s["crop"]}
                    for s in f["samples"]
                ],
            }
            for f in protocol["frames"]
        ]

    def fake_plot(rows, output):
        (output / "battery.png").write_bytes(b"fixture plot")
        (output / "battery.svg").write_text("<svg/>")

    monkeypatch.setattr(energy_pilot, "predict", fake_predict)
    monkeypatch.setattr(energy_pilot, "plot", fake_plot)
    return workspace, data, plan


def test_frozen_energy_pilot_is_train_only_immutable_and_preserves_no_measurement(energy_source):
    workspace, _, _ = energy_source
    protocol = energy_pilot.freeze(workspace, Path("plan.json"))
    frozen, _ = energy_pilot.read_document(workspace, protocol, "protocol.json")
    assert len(frozen["frames"]) == 4
    assert {s["split"] for f in frozen["frames"] for s in f["samples"]} == {"train"}
    one = energy_pilot.run(workspace, protocol)
    two = energy_pilot.run(workspace, protocol)
    assert one != two
    report, private = energy_pilot.read_document(workspace, one, "report.json")
    assert not private and report["energy_j"] is None
    assert report["source_frames"] == 4
    summary = report["scenarios"][0]["energy"]
    assert summary["planned_cycles"] == 576
    assert abs(summary["balance_error_estimate_j"]) < 1e-6
    original = json.loads((workspace / "plan.json").read_text())
    original["node"]["capture_j"] = 999
    (workspace / "plan.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="input/code hash mismatch"):
        energy_pilot.run(workspace, protocol)


def test_private_plan_routes_all_energy_results_privately(energy_source):
    workspace, _, plan = energy_source
    (workspace / "private").mkdir()
    usability.write_json(workspace / "private/plan.json", plan)
    protocol = energy_pilot.freeze(workspace, Path("private/plan.json"))
    output = energy_pilot.run(workspace, protocol)
    assert output.is_relative_to(workspace / "private/artifacts")


def test_model_threshold_source_lineage_mismatch_rejected(energy_source, monkeypatch):
    workspace, _, _ = energy_source
    original = energy_pilot.load_trained(workspace, Path("trained.json"))
    original["onnx"]["sha256"] = "c" * 64
    with pytest.raises(ValueError, match="matched frozen FP32"):
        energy_pilot.freeze(workspace, Path("plan.json"))


def test_matrix_size_and_profile_horizon_are_bounded(energy_source):
    _, _, plan = energy_source
    plan["profiles"][0]["daily_factors"] = [0.0]
    with pytest.raises(ValueError, match="full simulation horizon"):
        energy_pilot.scenarios(plan)
