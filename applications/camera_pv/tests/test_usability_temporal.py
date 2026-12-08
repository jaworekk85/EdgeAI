import json
import subprocess
import sys

import pytest

from applications.camera_pv import usability
from applications.camera_pv import usability_temporal as temporal
from applications.camera_pv.tests.test_usability import (
    make_pilot,
    pilot_source,  # noqa: F401 -- shared generated-data fixture
    review_value,
)
from edge_ai.utils.artifacts import sha256_file


def row(stamp, occupied=0, neighbors=(0, 0)):
    return {"timestamp": stamp, "occupied": occupied, "neighbors_occupied": neighbors}


def test_selection_uses_actual_gaps_changes_and_same_day_without_interpolation():
    anchor = "2013-01-02T00:10:00"
    rows = [
        row("2013-01-01T23:59:00", 1, (1, 0)),
        row("2013-01-02T00:05:00"),
        row(anchor),
        row("2013-01-02T00:16:30", None, (None, 0)),
        row("2013-01-02T00:31:00", 1),
        row("2013-01-02T00:40:00", 0, (1, 0)),
        row("2013-01-02T04:00:00", 1),
    ]
    chosen = temporal.select_sequence(rows, anchor, temporal.TemporalSpec())
    assert len(chosen) == 5
    assert chosen[0]["offset_minutes"] == -5
    assert chosen[2]["offset_minutes"] == 6.5
    assert chosen[2]["roles"] == ["after"]
    assert chosen[3]["roles"] == ["target_change_after"]
    assert chosen[4]["roles"] == ["reference_after", "neighbor_change_after"]
    assert len({r["timestamp"] for r in chosen}) == len(chosen)


def test_selection_requires_unique_anchor_and_deduplicates_roles():
    anchor = "2013-01-02T10:00:00"
    with pytest.raises(ValueError, match="exactly one anchor"):
        temporal.select_sequence([], anchor, temporal.TemporalSpec())
    with pytest.raises(ValueError, match="exactly one anchor"):
        temporal.select_sequence([row(anchor), row(anchor)], anchor, temporal.TemporalSpec())
    chosen = temporal.select_sequence(
        [row(anchor), row("2013-01-02T10:05:00", 1, (1, 0))],
        anchor,
        temporal.TemporalSpec(),
    )
    assert len(chosen) == 2
    assert len(chosen[1]["roles"]) == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_minutes": 361},
        {"reference_minutes": 0},
        {"max_minutes": 20, "reference_minutes": 30},
        {"neighbor_count": 9},
    ],
)
def test_window_is_bounded(kwargs):
    with pytest.raises(ValueError):
        temporal.TemporalSpec(**kwargs)


def test_neighbors_are_pixel_heuristic_with_deterministic_ties():
    annotations = {
        i: (0, (), box)
        for i, box in (
            (1, (0, 0, 2, 2)),
            (9, (2, 0, 4, 2)),
            (3, (0, 2, 2, 4)),
            (5, (20, 20, 22, 22)),
        )
    }
    assert temporal.neighboring_slots(annotations, 1, 2) == (3, 9)


@pytest.fixture
def temporal_shortlist(pilot_source, monkeypatch):  # noqa: F811 -- injected pytest fixture
    workspace, pilot, manifest, _ = make_pilot(pilot_source)
    monkeypatch.setattr(temporal, "capture_provenance", usability.capture_provenance)
    value = review_value(workspace, pilot, manifest, review_kind="assistant_visual")
    for label in value["labels"]:
        label.update(label="unknown", note="fixture uncertainty")
    review = workspace / "review.json"
    usability.write_json(review, value)
    shortlist = usability.shortlist(
        workspace,
        pilot,
        review,
        [manifest["cases"][0]["id"]],
    )
    return workspace, shortlist, pilot


def test_preparation_preserves_pixels_train_scope_hashes_and_review(temporal_shortlist):
    Image = pytest.importorskip("PIL.Image")
    workspace, shortlist, pilot = temporal_shortlist
    original = (pilot / "manifest.json").read_bytes()
    output = temporal.prepare(workspace, shortlist, temporal.TemporalSpec())
    manifest, private = temporal.read_document(workspace, output, "manifest.json")
    assert not private and not manifest["training_ready"]
    case = manifest["cases"][0]
    assert len(case["inventory"]) == len(case["frames"]) == 2
    for frame in case["frames"]:
        assert frame["timestamp"][:10] == case["anchor"][:10]
        assert frame["geometry_matches_anchor"]
        assert frame["frame_copy"]["sha256"] == frame["image"]["sha256"]
        with Image.open(workspace / frame["image"]["path"]) as image:
            with Image.open(workspace / frame["context"]["path"]) as context:
                assert context.tobytes() == image.crop(case["context_box"]).tobytes()
    assert (pilot / "manifest.json").read_bytes() == original
    assert all(c["label"] == "pending" for c in json.loads(original)["cases"])
    page = (output / "sequences.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in page and "Wstępna ocena" in page
    assert "http://" not in page and "fetch(" not in page
    marker = json.loads((output / "complete.json").read_text())
    for name, digest in marker["files"].items():
        assert sha256_file(output / name) == digest


def test_private_config_routes_sequences_privately(temporal_shortlist):
    workspace, shortlist, _ = temporal_shortlist
    output = temporal.prepare(workspace, shortlist, temporal.TemporalSpec(), private_config=True)
    assert output.is_relative_to(workspace / "private/artifacts")


def test_changed_source_xml_rejected(temporal_shortlist):
    workspace, shortlist, pilot = temporal_shortlist
    manifest = json.loads((pilot / "manifest.json").read_text())
    source = manifest["cases"][0]["source"]["annotation"]["path"]
    (workspace / source).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        temporal.prepare(workspace, shortlist, temporal.TemporalSpec())


def test_temporal_import_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import applications.camera_pv.usability_temporal; "
                "assert not any(x in sys.modules for x in ('PIL','numpy','torch','onnxruntime'))"
            ),
        ],
        check=True,
    )
