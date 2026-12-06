import hashlib
import io
import json
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest

from applications.camera_pv import fetch_sample, pklot
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import Provenance


@pytest.fixture
def source(tmp_path, monkeypatch):
    image = pytest.importorskip("PIL.Image")
    fake = Provenance("a" * 40, True, "2026-12-06T00:00:00+00:00", {"fixture": "1"})
    monkeypatch.setattr(pklot, "capture_provenance", lambda *a, **k: fake)
    monkeypatch.setattr(fetch_sample, "capture_provenance", lambda *a, **k: fake)
    root = tmp_path / "data/raw"
    days = {"2013-04-12": "test", "2013-02-22": "train", "2013-03-19": "validation"}
    for index, day in enumerate(days):
        for minute in (5, 0):
            directory = root / "UFPR05/Sunny" / day
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{day}_10_{minute:02d}_00.png"
            image.new("RGB", (40, 30), (index * 50, minute * 10, 100)).save(path)
            slots = "".join(
                f'<space id="{slot}" occupied="{(index + slot + minute) % 2}">'
                '<contour><point x="2" y="3"/><point x="12" y="3"/>'
                '<point x="12" y="13"/><point x="2" y="13"/></contour></space>'
                for slot in (1, 2)
            )
            path.with_suffix(".xml").write_text(
                '<parking id="ufpr05">' + slots + "</parking>", encoding="utf-8",
            )
    return tmp_path, root, pklot.Selection("UFPR05", (1, 2), days, 2)


def prepare(source, **kwargs):
    workspace, root, selection = source
    return pklot.prepare_subset(workspace, root, selection, source_description="fixture", **kwargs)


def rewrite_manifest(prepared, edit):
    path = prepared / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    edit(value)
    path.write_text(json.dumps(value), encoding="utf-8")
    (prepared / "complete.json").write_text(
        json.dumps({"manifest_sha256": sha256_file(path)}), encoding="utf-8",
    )


def test_round_trip_order_days_geometry_and_reproducibility(source):
    workspace, _, _ = source
    first, second = prepare(source), prepare(source)
    a = pklot.verify_subset(workspace, first)
    b = pklot.verify_subset(workspace, second)
    assert first != second
    assert len(a.samples) == 12
    assert [(s.timestamp, s.slot_id) for s in a.samples] == sorted(
        (s.timestamp, s.slot_id) for s in a.samples
    )
    assert {s.split for s in a.samples} == {"train", "validation", "test"}
    assert [s.crop.sha256 for s in a.samples] == [s.crop.sha256 for s in b.samples]
    assert a.samples[0].box == (2, 3, 13, 14)
    assert a.timestamp_basis == "source-local; timezone unspecified"


def test_frame_limit_selects_earliest_per_day(source):
    workspace, root, selection = source
    output = prepare((workspace, root, replace(selection, max_frames_per_day=1)))
    manifest = pklot.verify_subset(workspace, output)
    assert len(manifest.samples) == 6
    assert all("T10:00:00" in s.timestamp for s in manifest.samples)


@pytest.mark.parametrize("kwargs", [
    {"slot_ids": (2, 1)}, {"slot_ids": (1, 1)}, {"slot_ids": ()},
    {"slot_ids": (0,)}, {"max_frames_per_day": True}, {"max_frames_per_day": 0},
    {"day_splits": {"2013-02-22": "train"}},
    {"day_splits": {"20130222": "train", "2013-04-12": "test"}},
])
def test_selection_rejects_invalid_protocol(source, kwargs):
    with pytest.raises(ValueError):
        replace(source[2], **kwargs)


@pytest.mark.parametrize("mutation, message", [
    (lambda s: s.replace('id="ufpr05"', 'id="ufpr04"'), "camera"),
    (lambda s: s.replace(' occupied="0"', "").replace(' occupied="1"', ""), "occupancy"),
    (lambda s: s.replace('occupied="0"', 'occupied="2"'), "occupancy"),
    (lambda s: s.replace('id="2"', 'id="1"'), "duplicate slot"),
    (lambda s: s.replace('x="12"', 'x="80"'), "outside"),
    (lambda s: s.replace('y="13"', 'y="3"'), "contour"),
    (lambda s: '<!DOCTYPE parking [<!ENTITY x "a">]>' + s, "DTD"),
])
def test_bad_annotation_never_completes_preparation(source, mutation, message):
    workspace, root, _ = source
    path = next(root.rglob("*.xml"))
    path.write_text(mutation(path.read_text()), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        prepare(source)
    assert not list((workspace / "data/camera_pv").rglob("complete.json"))


def test_missing_slot_and_day_are_errors(source):
    workspace, root, selection = source
    with pytest.raises(ValueError, match="missing requested slot"):
        prepare((workspace, root, replace(selection, slot_ids=(99,))))
    with pytest.raises(ValueError, match="no source images"):
        prepare((workspace, root, replace(selection, day_splits={
            "2013-02-22": "train", "2015-01-01": "test",
        })))


def test_existing_destination_is_unchanged(source):
    workspace, _, _ = source
    output = prepare(source)
    before = sha256_file(output / "complete.json")
    with pytest.raises(FileExistsError):
        prepare(source, destination=output)
    assert sha256_file(output / "complete.json") == before
    pklot.verify_subset(workspace, output)
    with pytest.raises(ValueError, match="routed"):
        prepare(source, destination=workspace / "unexpected")


def test_source_and_manifest_tampering_are_detected(source):
    workspace, _, _ = source
    output = prepare(source)
    manifest = pklot.verify_subset(workspace, output)
    image = workspace / manifest.samples[0].image.path
    with image.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        pklot.verify_subset(workspace, output)
    with (output / "manifest.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="completion hash"):
        pklot.verify_subset(workspace, output)


def test_rehashed_wrong_labels_are_rejected_against_xml(source):
    workspace, _, _ = source
    output = prepare(source)

    def edit(value):
        value["samples"][0]["occupied"] ^= 1

    rewrite_manifest(output, edit)
    with pytest.raises(ValueError, match="disagrees with source annotation"):
        pklot.verify_subset(workspace, output)


def test_rehashed_wrong_crop_pixels_are_rejected(source):
    image = pytest.importorskip("PIL.Image")
    workspace, _, _ = source
    output = prepare(source)
    sample = pklot.verify_subset(workspace, output).samples[0]
    path = workspace / sample.crop.path
    with image.open(path) as old:
        size = old.size
    image.new("RGB", size, (0, 0, 0)).save(path)

    def edit(value):
        value["samples"][0]["crop"]["sha256"] = sha256_file(path)

    rewrite_manifest(output, edit)
    with pytest.raises(ValueError, match="crop pixels"):
        pklot.verify_subset(workspace, output)


def test_duplicate_content_across_days_is_rejected(source):
    _, root, _ = source
    images = sorted(root.rglob("*.png"))
    shutil.copyfile(images[0], images[-1])
    with pytest.raises(ValueError, match="duplicate source image content"):
        prepare(source)


def test_duplicate_timestamps_are_rejected(source):
    _, root, _ = source
    path = next(root.rglob("*.png"))
    duplicate = root / "UFPR05/Other" / path.name
    duplicate.parent.mkdir()
    shutil.copyfile(path, duplicate)
    with pytest.raises(ValueError, match="duplicate source timestamp"):
        prepare(source)


def test_private_sources_route_privately_and_public_copy_is_rejected(source):
    workspace, root, selection = source
    private = workspace / "private/raw"
    shutil.copytree(root, private)
    output = prepare((workspace, private, selection))
    assert output.is_relative_to(workspace / "private/data/camera_pv")
    pklot.verify_subset(workspace, output)
    public = workspace / "data/public_copy"
    shutil.copytree(output, public)
    with pytest.raises(ValueError, match="private"):
        pklot.verify_subset(workspace, public)
    with pytest.raises(ValueError, match="routed"):
        prepare((workspace, private, selection), destination=workspace / "data/camera_pv/leak")


def test_download_provenance_is_checked(source):
    _, root, _ = source
    (root / "source.json").write_text('{"downloaded_files": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="download provenance"):
        prepare(source)
    assert not list(root.parent.rglob("complete.json"))


def test_bounded_sample_fetch_and_corruption(source):
    workspace, _, _ = source
    commit = "b" * 40
    payload = b"fixture download"
    blob = b"blob " + str(len(payload)).encode() + b"\0" + payload
    spec = {"mirror_commit": commit, "files": [{
        "path": "UFPR05/2013-02-22/2013-02-22_10_00_00.png",
        "url": f"https://raw.githubusercontent.com/zincalex/POLO-CV/{commit}/ParkingLot_dataset/a",
        "bytes": len(payload), "git_blob_sha1": hashlib.sha1(blob).hexdigest(),
    }]}
    path = workspace / fetch_sample.SOURCES
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(spec), encoding="utf-8")
    output = fetch_sample.fetch_sample(workspace, opener=lambda *a, **k: io.BytesIO(payload))
    metadata = json.loads((output / "source.json").read_text())
    assert metadata["downloaded_files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
    with pytest.raises(ValueError, match="pinned Git blob"):
        fetch_sample.fetch_sample(workspace, opener=lambda *a, **k: io.BytesIO(b"x" * len(payload)))
    with pytest.raises(ValueError, match="length"):
        fetch_sample.fetch_sample(workspace, opener=lambda *a, **k: io.BytesIO(payload + b"x"))
    assert len(list(output.parent.rglob("source.json"))) == 1
    original = spec["files"][0]
    for edit in (
        {"path": "../escape.png"}, {"url": "https://example.com/unpinned"},
        {"bytes": fetch_sample.MAX_FILE_BYTES + 1},
    ):
        spec["files"] = [{**original, **edit}]
        path.write_text(json.dumps(spec), encoding="utf-8")
        with pytest.raises(ValueError):
            fetch_sample.fetch_sample(workspace, opener=lambda *a, **k: pytest.fail("network"))


def test_imports_are_light_and_cli_is_available():
    code = (
        "import sys; import applications.camera_pv.pklot; "
        "import applications.camera_pv.fetch_sample; import applications.camera_pv.official_data; "
        "assert not any(x in sys.modules for x in ('PIL', 'numpy', 'torch'))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    subprocess.run(
        [sys.executable, "-m", "applications.camera_pv.pklot", "--help"],
        check=True, capture_output=True,
    )


def test_unlabeled_occupancy_is_preserved_only_with_explicit_policy(source):
    workspace, root, selection = source
    path = next(root.rglob("*.xml"))
    path.write_text(
        path.read_text().replace(' occupied="0"', "").replace(' occupied="1"', ""),
        encoding="utf-8",
    )
    output = prepare((workspace, root, replace(selection, unlabeled_policy="preserve")))
    manifest = pklot.verify_subset(workspace, output)
    assert manifest.schema_version == 2
    unknown = [s for s in manifest.samples if s.occupied is None]
    assert len(unknown) == 2
    assert all(s.occupancy_unavailable_reason for s in unknown)
    assert len(manifest.samples) == 12

    def edit(value):
        entry = next(s for s in value["samples"] if s["occupied"] is None)
        entry["occupied"] = 0
        entry["occupancy_unavailable_reason"] = None

    rewrite_manifest(output, edit)
    with pytest.raises(ValueError, match="disagrees with source annotation"):
        pklot.verify_subset(workspace, output)


def test_legacy_manifest_still_reads(source):
    workspace, _, _ = source
    output = prepare(source)

    def edit(value):
        value["schema_version"] = 1
        value["selection"].pop("unlabeled_policy")
        for sample in value["samples"]:
            sample.pop("occupancy_unavailable_reason")

    rewrite_manifest(output, edit)
    assert pklot.verify_subset(workspace, output).schema_version == 1
