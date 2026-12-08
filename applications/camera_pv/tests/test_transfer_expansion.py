"""Day-boundary and test-isolation checks for the public-data expansion."""

import io
import zipfile

import pytest

from applications.camera_pv.transfer_expansion import (
    checked_zip,
    patch_identity,
    patch_pixels,
    selection,
)


def archive(entries):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as stream:
        for key, value in entries.items():
            stream.writestr(key, value)
    raw.seek(0)
    return zipfile.ZipFile(raw)


def test_official_day_roles_and_label_blind_quota_selection():
    lines = [
        f"SUNNY/2015-11-12/camera{camera}/S_2015-11-12_12.26_C0{camera}_{slot}.jpg {slot % 2}"
        for camera in (1, 2)
        for slot in range(10)
    ]
    with archive({"splits/CNRPark-EXT/train.txt": "\n".join(lines)}) as stream:
        selected = selection(stream, "train", ["2015-11-12"], 6)
        assert len(selected) == 6
        assert [r["camera"] for r in selected].count("CNR01") == 3
        assert all(r["role"] == "train" for r in selected)
        with pytest.raises(ValueError, match="test labels"):
            selection(stream, "test", [], 4)
        with pytest.raises(ValueError, match="boundary"):
            selection(stream, "train", ["2015-11-13"], 6)
    altered = [line.rsplit(" ", 1)[0] + " 1" for line in lines]
    with archive({"splits/CNRPark-EXT/train.txt": "\n".join(altered)}) as stream:
        second = selection(stream, "train", ["2015-11-12"], 6)
    assert [r["patch"] for r in selected] == [r["patch"] for r in second]


@pytest.mark.parametrize(
    "name",
    ["../escape.jpg", "/absolute.jpg", "C:/drive.jpg", "PATCHES/../escape.jpg", "..\\escape.jpg"],
)
def test_dataset_zip_rejects_unsafe_directory_before_reading_any_image(tmp_path, name):
    path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(path, "w") as stream:
        info = zipfile.ZipInfo("fixture")
        info.filename = name  # Bypass Windows ZipInfo slash normalization.
        stream.writestr(info, b"unread")
    with pytest.raises(ValueError, match="unsafe"):
        checked_zip(path)


def test_patch_path_capture_identity_must_agree():
    with pytest.raises(ValueError, match="disagree"):
        patch_identity("SUNNY/2015-11-12/camera1/S_2015-11-12_12.26_C02_1.jpg")


def test_author_border_patches_keep_aspect_ratio_and_letterbox():
    image = pytest.importorskip("PIL.Image")
    for dimensions in ((150, 150), (138, 150), (150, 142)):
        raw = io.BytesIO()
        image.new("RGB", dimensions, "white").save(raw, format="PNG")
        values, size = patch_pixels(raw.getvalue())
        assert size == dimensions and values.shape == (3, 96, 96)
        assert values.max() == 255
        if dimensions != (150, 150):
            assert values.min() == 0
