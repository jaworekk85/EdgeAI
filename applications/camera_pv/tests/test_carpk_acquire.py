import io
import re
import zipfile

import pytest

from applications.camera_pv.carpk_acquire import RemoteZip, checked_range, safe_member


def test_remote_ranges_reject_wrong_offsets_size_and_unbounded_archive():
    assert checked_range("bytes 4-7/8", 4, 12) == 8
    for header in ("", "bytes 0-3/8", "bytes 4-7/9", "bytes 4-7/9999999999"):
        with pytest.raises(ValueError):
            checked_range(header, 4, 7, 8)


def test_archive_members_cannot_escape_destination():
    assert str(safe_member("datasets/CARPK_devkit/data/ImageSets/train.txt"))
    for name in ("../x", "/x", "dir/../../x", "C:/x", "dir\\x"):
        with pytest.raises(ValueError):
            safe_member(name)


def test_zip_directory_and_selected_member_can_be_read_without_full_archive(tmp_path, monkeypatch):
    import requests

    payload = b"car annotation\n" * 100
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("unselected.bin", b"x" * (4 * 1024**2))
        z.writestr("selected.txt", payload)
    content = buffer.getvalue()
    calls = []

    class Response:
        status_code = 206

        def __init__(self, start, end):
            self.content = content[start : end + 1]
            self.headers = {"Content-Range": f"bytes {start}-{end}/{len(content)}", "ETag": "fixed"}

    class Session:
        def get(self, url, *, params, headers, timeout):
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"]).groups())
            end = min(end, len(content) - 1)
            calls.append((start, end))
            return Response(start, end)

        def close(self):
            pass

    monkeypatch.setattr(requests, "Session", Session)
    with RemoteZip(tmp_path) as remote, zipfile.ZipFile(remote) as z:
        assert z.read("selected.txt") == payload
    assert sum(end - start + 1 for start, end in calls) < len(content) // 2
    assert list(tmp_path.glob("range_*.bin"))
