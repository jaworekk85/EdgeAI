import io
import json
import tarfile
from datetime import date, timedelta

import pytest

from applications.camera_pv import official_data as official
from applications.camera_pv.pklot import Selection
from edge_ai.utils.artifacts import sha256_file
from edge_ai.utils.provenance import Provenance


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    fake = Provenance("a" * 40, True, "2026-12-06T00:00:00+00:00", {"fixture": "1"})
    monkeypatch.setattr(official, "capture_provenance", lambda *a, **k: fake)
    return tmp_path


class Response(io.BytesIO):
    def __init__(self, payload, headers, status=200):
        super().__init__(payload)
        self.headers = headers
        self.status = status


def test_official_fetch_resume_cache_and_hash(workspace, monkeypatch):
    payload = b"abcdef012345"
    monkeypatch.setattr(official, "ARCHIVE_BYTES", len(payload))
    root = official.archive_root(workspace)
    root.mkdir(parents=True)
    headers = {"Content-Length": str(len(payload)), "ETag": '"fixture"'}
    official.write_json(root / "request.json", {
        "url": official.ARCHIVE_URL, "bytes": len(payload), "etag": '"fixture"',
        "last_modified": None,
    })
    (root / "PKLot.tar.gz").write_bytes(payload[:4])

    def opener(request, **kwargs):
        if request.get_method() == "HEAD":
            return Response(b"", headers)
        assert request.get_header("Range") == "bytes=4-"
        return Response(payload[4:], {**headers, "Content-Range": "bytes 4-11/12"}, 206)

    archive = official.fetch_archive(workspace, opener=opener)
    assert archive.read_bytes() == payload
    cached = official.fetch_archive(workspace, opener=lambda *a, **k: pytest.fail("network"))
    assert cached == archive
    assert json.loads((root / "complete.json").read_text())["sha256"] == sha256_file(archive)
    archive.write_bytes(b"corrupt!!!!!")
    with pytest.raises(ValueError, match="identity mismatch"):
        official.verify_archive(workspace)


def test_official_short_download_is_incomplete_and_range_must_be_honored(workspace, monkeypatch):
    monkeypatch.setattr(official, "ARCHIVE_BYTES", 8)
    headers = {"Content-Length": "8", "ETag": '"fixture"'}

    def short(request, **kwargs):
        return Response(b"" if request.get_method() == "HEAD" else b"abcd", headers)

    with pytest.raises(ValueError, match="incomplete archive"):
        official.fetch_archive(workspace, opener=short)
    root = official.archive_root(workspace)
    assert not (root / "complete.json").exists()
    with pytest.raises(ValueError, match="resume range"):
        official.fetch_archive(workspace, opener=short)
    assert (root / "PKLot.tar.gz").read_bytes() == b"abcd"

    def changed(request, **kwargs):
        return Response(b"", {**headers, "ETag": '"changed"'})

    with pytest.raises(ValueError, match="identity changed"):
        official.fetch_archive(workspace, opener=changed)
    assert (root / "PKLot.tar.gz").read_bytes() == b"abcd"


def make_archive(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def test_catalog_and_selective_extraction_preserve_member_bytes(workspace, monkeypatch):
    archive = workspace / "fixture.tar.gz"
    members = [("PKLot/PKLotSegmented/UFPR05/irrelevant.jpg", b"segmented")]
    days = {"2013-01-01": "train", "2013-01-02": "test"}
    for day in days:
        for suffix in ("jpg", "xml"):
            name = f"PKLot/PKLot/UFPR05/Sunny/{day}/{day}_10_00_00.{suffix}"
            members.append((name, (day + suffix).encode()))
    make_archive(archive, list(reversed(members)))
    identity = {"sha256": sha256_file(archive), "url": "fixture", "bytes": archive.stat().st_size}
    monkeypatch.setattr(official, "verify_archive", lambda *a: (archive, identity))
    catalog = {**official.scan_catalog(archive, "UFPR05"), "archive": identity}
    catalog_path = workspace / "catalog.json"
    official.write_json(catalog_path, catalog)
    assert len(catalog["frames"]) == 2
    assert catalog["days"]["2013-01-01"]["weather"] == {"Sunny": 1}
    selection = Selection("UFPR05", (1,), days, 1)
    output = official.extract_selection(workspace, catalog_path, selection)
    metadata = json.loads((output / "source.json").read_text())
    assert len(metadata["downloaded_files"]) == 4
    assert not (output / "PKLotSegmented").exists()
    original = dict(members)
    for entry in metadata["downloaded_files"]:
        assert (output / entry["path"]).read_bytes() == original[entry["archive_member"]]
        assert sha256_file(output / entry["path"]) == entry["sha256"]


@pytest.mark.parametrize("name", ["../escape.jpg", "/absolute.jpg", "PKLot\\escape.jpg"])
def test_unsafe_archive_paths_are_rejected(workspace, name):
    archive = workspace / "bad.tar.gz"
    make_archive(archive, [(name, b"x")])
    with pytest.raises(ValueError, match="unsafe archive member"):
        official.scan_catalog(archive, "UFPR05")
    assert not (workspace.parent / "escape.jpg").exists()


def test_archive_links_and_duplicate_members_are_rejected(workspace):
    archive = workspace / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as source:
        member = tarfile.TarInfo("link")
        member.type = tarfile.SYMTYPE
        member.linkname = "../outside"
        source.addfile(member)
    with pytest.raises(ValueError, match="member type"):
        official.scan_catalog(archive, "UFPR05")
    name = "PKLot/PKLot/UFPR05/Sunny/2013-01-01/2013-01-01_10_00_00.jpg"
    make_archive(archive, [(name, b"a"), (name, b"a")])
    with pytest.raises(ValueError, match="duplicate original"):
        official.scan_catalog(archive, "UFPR05")


def test_unpaired_annotations_are_reported(workspace):
    archive = workspace / "unpaired.tar.gz"
    base = "PKLot/PKLot/UFPR05/Sunny/2013-01-01/2013-01-01_10_00_00"
    missing = "PKLot/PKLot/UFPR05/Sunny/2013-01-01/2013-01-01_10_05_00.xml"
    make_archive(archive, [(base + ".jpg", b"a"), (base + ".xml", b"b"), (missing, b"c")])
    catalog = official.scan_catalog(archive, "UFPR05")
    assert len(catalog["frames"]) == len(catalog["unpaired"]) == 1


def test_day_plan_uses_dates_without_occupancy_labels():
    days = {(date(2013, 1, 1) + timedelta(days=i)).isoformat(): {"frames": 100} for i in range(30)}
    selection = official.plan_selection({"camera": "UFPR05", "days": days})
    assert len(selection.day_splits) == 15
    splits = list(selection.day_splits.values())
    assert splits == ["train"] * 9 + ["validation"] * 3 + ["test"] * 3
    assert selection.slot_ids == (1, 2, 3, 4, 5)
    assert selection.max_frames_per_day == 100
    with pytest.raises(ValueError, match="15 source days"):
        official.plan_selection({"camera": "UFPR05", "days": dict(list(days.items())[:14])})


def test_date_conflicts_are_reported_and_both_days_are_excluded(workspace):
    archive = workspace / "conflict.tar.gz"
    base = "PKLot/PKLot/UFPR05/Sunny/2013-01-01/2013-01-01_10_00_00"
    wrong = "PKLot/PKLot/UFPR05/Sunny/2013-01-02/2013-01-01_10_05_00.xml"
    make_archive(archive, [(base + ".jpg", b"a"), (base + ".xml", b"b"), (wrong, b"c")])
    catalog = official.scan_catalog(archive, "UFPR05")
    assert catalog["date_conflicts"] == [{
        "member": wrong, "capture_day": "2013-01-01", "directory_day": "2013-01-02",
    }]
    assert official.eligible_days(catalog) == []
