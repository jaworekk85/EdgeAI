import json
from pathlib import Path

import pytest

from applications.camera_pv import alignment_pilot, usability
from applications.camera_pv.tests.test_usability import (
    make_pilot,
    pilot_source,  # noqa: F401 -- generated source fixture
)


@pytest.fixture
def protocol_source(pilot_source, monkeypatch):  # noqa: F811 -- injected pytest fixture
    workspace, pilot, manifest, _ = make_pilot(pilot_source)
    plan = json.loads((Path(__file__).parents[1] / "alignment_plan.json").read_text())
    plan.update(
        pilot=pilot.relative_to(workspace).as_posix(),
        trained="dummy_trained.json",
        alignment_config="alignment_config.json",
    )
    # Freeze binds files; execution separately validates the model preparation and its lineage.
    usability.write_json(workspace / "dummy_trained.json", {"fixture": "not an executable model"})
    config = json.loads((Path(__file__).parents[1] / "alignment_config.json").read_text())
    usability.write_json(workspace / "alignment_config.json", config)
    (workspace / "source.py").write_text("# fixture alignment implementation\n")
    monkeypatch.setattr(alignment_pilot, "CODE_PATHS", ("source.py",))
    monkeypatch.setattr(alignment_pilot, "capture_provenance", usability.capture_provenance)
    usability.write_json(workspace / "plan.json", plan)
    return workspace, pilot, manifest, plan


def test_frozen_protocol_is_immutable_train_only_and_binds_code(protocol_source):
    workspace, _, _, _ = protocol_source
    first = alignment_pilot.freeze(workspace, Path("plan.json"))
    original = (first / "protocol.json").read_bytes()
    second = alignment_pilot.freeze(workspace, Path("plan.json"))
    assert first != second and (first / "protocol.json").read_bytes() == original
    value, private = alignment_pilot.read_document(workspace, first, "protocol.json")
    assert not private and len(value["pairs"]) == 2
    for pair in value["pairs"]:
        assert pair["anchor"]["split"] == pair["reference"]["split"] == "train"
        assert pair["anchor"]["timestamp"][:10] == pair["reference"]["timestamp"][:10]
        assert pair["reference"]["timestamp"] <= pair["anchor"]["timestamp"]
    assert value["code"][0]["path"] == "source.py"
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    (workspace / "source.py").write_text("# changed implementation\n")
    with pytest.raises(ValueError, match="frozen alignment input/code hash mismatch"):
        alignment_pilot.run(workspace, first)


def test_private_plan_routes_protocol_privately(protocol_source):
    workspace, _, _, plan = protocol_source
    (workspace / "private").mkdir()
    usability.write_json(workspace / "private/plan.json", plan)
    output = alignment_pilot.freeze(workspace, Path("private/plan.json"))
    assert output.is_relative_to(workspace / "private/artifacts")
    _, private = alignment_pilot.read_document(workspace, output, "protocol.json")
    assert private


def test_changed_xml_cannot_be_frozen(protocol_source):
    workspace, _, manifest, _ = protocol_source
    source = manifest["cases"][0]["source"]["annotation"]["path"]
    (workspace / source).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        alignment_pilot.freeze(workspace, Path("plan.json"))
