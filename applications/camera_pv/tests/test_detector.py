import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from applications.camera_pv import detector, detector_pilot, usability
from applications.camera_pv.tests.test_usability import (
    make_pilot,
    pilot_source,  # noqa: F401 -- generated local fixture
    review_value,
)
from edge_ai.runtimes.base import MemoryReport
from edge_ai.utils.artifacts import sha256_file


def test_polygon_box_intersection_handles_slanted_concave_and_touching_contours():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert detector.intersection_area(square, (5, 0, 15, 10)) == 50
    assert detector.intersection_area(square, (10, 0, 15, 10)) == 0
    assert detector.intersection_area(square, (-5, -5, 15, 15)) == 100
    assert detector.intersection_area([(0, 0), (10, 0), (0, 10)], (0, 0, 5, 10)) == 37.5
    concave = [(0, 0), (10, 0), (10, 3), (3, 3), (3, 10), (0, 10)]
    assert detector.polygon_area(concave) == 51
    assert detector.intersection_area(concave, (0, 0, 5, 5)) == 21
    assert detector.intersection_area(list(reversed(concave)), (0, 0, 5, 5)) == 21


def test_overlap_uses_target_area_and_never_treats_no_detection_as_vacancy():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    box = detector.VehicleBox("car", 0.9, (9.0, 0.0, 20.0, 10.0))
    result = detector.overlaps(square, [box], 0.05)
    assert result["intersections"][0]["slot_area_fraction"] == 0.1
    assert result["overlap_signal"]
    assert not detector.overlaps(square, [box], 0.2)["overlap_signal"]
    empty = detector.overlaps(square, [], 0.05)
    assert empty["max_single_box_fraction"] == 0 and not empty["overlap_signal"]
    assert "vacant" not in empty and "usable" not in empty
    with pytest.raises(ValueError):
        detector.overlaps([(float("nan"), 0), (1, 0), (1, 1)], [], 0.05)


def test_vehicle_filter_threshold_and_original_coordinates():
    boxes = [[0, 0, 10, 10]] * 5
    result = detector.decode_boxes(
        boxes, [3, 6, 8, 1, 3], [0.35, 0.7, 0.8, 0.9, 0.34], (40, 30), detector.DetectorSpec()
    )
    assert [r.label for r in result] == ["car", "bus", "truck"]
    with pytest.raises(ValueError, match="original image"):
        detector.decode_boxes([[0, 0, 50, 20]], [3], [0.9], (40, 30), detector.DetectorSpec())
    with pytest.raises(ValueError, match="arrays differ"):
        detector.decode_boxes([], [3], [], (40, 30), detector.DetectorSpec())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"score_threshold": float("nan")},
        {"threads": 4},
        {"repetitions": 0},
        {"warmup": 0},
        {"slot_overlap_threshold": 0},
        {"rss_interval_s": 1},
    ],
)
def test_bounded_detector_config(kwargs):
    with pytest.raises(ValueError):
        detector.DetectorSpec(**kwargs)


def test_explicit_download_is_bounded_pinned_and_immutable(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def geturl(self):
            return detector.WEIGHTS_URL

    content = b"test checkpoint bytes"
    monkeypatch.setattr(detector, "WEIGHTS_PREFIX", hashlib.sha256(content).hexdigest()[:8])
    monkeypatch.setattr(detector, "capture_provenance", lambda *a, **k: {})
    first = detector.fetch_weights(tmp_path, opener=lambda *a, **k: Response(content))
    second = detector.fetch_weights(tmp_path, opener=lambda *a, **k: Response(content))
    assert first != second
    value, _ = detector_pilot.read_document(tmp_path, first, "source.json")
    assert value["weights"]["sha256"] == hashlib.sha256(content).hexdigest()
    with pytest.raises(ValueError, match="prefix mismatch"):
        detector.fetch_weights(tmp_path, opener=lambda *a, **k: Response(b"changed weights"))
    monkeypatch.setattr(detector, "MAX_WEIGHT_BYTES", 4)
    with pytest.raises(ValueError, match="bounded size"):
        detector.fetch_weights(tmp_path, opener=lambda *a, **k: Response(content))


@pytest.fixture
def detector_source(pilot_source, monkeypatch):  # noqa: F811 -- injected pytest fixture
    workspace, pilot, manifest, _ = make_pilot(pilot_source)
    value = review_value(workspace, pilot, manifest, review_kind="assistant_visual")
    for row in value["labels"]:
        row.update(label="unknown", note="fixture uncertainty")
    review = workspace / "review.json"
    usability.write_json(review, value)
    shortlist = usability.shortlist(workspace, pilot, review, [c["id"] for c in manifest["cases"]])
    weights = usability.reserve(workspace, "weights", False)
    (weights / "weights.pth").write_bytes(b"not an executable checkpoint; freeze fixture")
    prefix = sha256_file(weights / "weights.pth")[:8]
    monkeypatch.setattr(detector_pilot, "WEIGHTS_PREFIX", prefix)
    usability.write_json(
        weights / "source.json",
        {
            "url": detector.WEIGHTS_URL,
            "publisher_sha256_prefix": prefix,
            "weights": usability.reference(workspace, weights / "weights.pth"),
        },
    )
    usability.finish(weights, ("source.json", "weights.pth"))
    plan = json.loads((Path(__file__).parents[1] / "detector_plan.json").read_text())
    plan["shortlist"] = shortlist.relative_to(workspace).as_posix()
    usability.write_json(workspace / "plan.json", plan)
    (workspace / "source.py").write_text("# fixture detector implementation\n")
    monkeypatch.setattr(detector_pilot, "CODE_PATHS", ("source.py",))
    monkeypatch.setattr(detector_pilot, "capture_provenance", usability.capture_provenance)

    def fake_infer(root, protocol, private):
        images = {c["source"]["image"]["path"]: c for c in protocol["cases"]}
        frames = [
            {
                "image": c["source"]["image"],
                "image_size": c["image_size"],
                "detections": [{"label": "car", "score": 0.8, "xyxy": [0.0, 0.0, 10.0, 10.0]}],
                "inference_seconds": [0.001] * 5,
            }
            for c in images.values()
        ]
        return frames, MemoryReport(model_file_bytes=1, method="test fixture"), 10, 0.0

    monkeypatch.setattr(detector_pilot, "infer_frames", fake_infer)
    return workspace, weights, pilot


def test_frozen_sources_dedup_frames_and_preserve_provisional_labels(detector_source):
    workspace, weights, pilot = detector_source
    original = (pilot / "manifest.json").read_bytes()
    protocol = detector_pilot.freeze(workspace, Path("plan.json"), weights)
    first = detector_pilot.run(workspace, protocol)
    second = detector_pilot.run(workspace, protocol)
    assert first != second
    result, private = detector_pilot.read_document(workspace, first, "report.json")
    assert not private and result["summary"]["cases"] == 4
    assert result["summary"]["unique_frames"] == 2
    assert result["formal_quality_metrics"] is None and not result["training_ready"]
    assert result["energy_j"] is None
    assert (pilot / "manifest.json").read_bytes() == original
    page = (first / "examples.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in page and "No detection" in page
    assert "fetch(" not in page and "https://" not in page
    (workspace / "source.py").write_text("# modified implementation\n")
    with pytest.raises(ValueError, match="input/code hash mismatch"):
        detector_pilot.run(workspace, protocol)


def test_private_plan_routes_protocol_and_result_privately(detector_source):
    workspace, weights, _ = detector_source
    (workspace / "private").mkdir()
    plan = json.loads((workspace / "plan.json").read_text())
    usability.write_json(workspace / "private/plan.json", plan)
    protocol = detector_pilot.freeze(workspace, Path("private/plan.json"), weights)
    assert protocol.is_relative_to(workspace / "private/artifacts")
    result = detector_pilot.run(workspace, protocol)
    assert result.is_relative_to(workspace / "private/artifacts")


def test_changed_annotation_cannot_enter_protocol(detector_source):
    workspace, weights, pilot = detector_source
    manifest = json.loads((pilot / "manifest.json").read_text())
    (workspace / manifest["cases"][0]["source"]["annotation"]["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        detector_pilot.freeze(workspace, Path("plan.json"), weights)


def test_detector_modules_import_without_heavy_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import applications.camera_pv.detector_pilot; "
                "assert not any(x in sys.modules for x in "
                "('torch','torchvision','numpy','PIL','cv2','psutil'))"
            ),
        ],
        check=True,
    )
