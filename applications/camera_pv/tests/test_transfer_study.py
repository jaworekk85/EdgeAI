"""Transfer preprocessing/provenance and pretrained feature preservation."""

import hashlib

import pytest

from applications.camera_pv.improvement import read_document, reference
from applications.camera_pv.transfer_data import load_bank, pklot_bank


def fixture(tmp_path):
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / "frame.png"
    image.new("RGB", (20, 20), (200, 100, 50)).save(path)
    xml = tmp_path / "frame.xml"
    spaces = "".join(
        f'<space id="{i}"' + (f' occupied="{label}"' if label else "") + "><contour>"
        '<point x="2" y="2"/><point x="12" y="2"/><point x="2" y="12"/>'
        "</contour></space>"
        for i, label in ((1, "0"), (2, "1"), (3, ""))
    )
    xml.write_text('<parking id="ufpr05">' + spaces + "</parking>")
    return dict(
        camera="UFPR05",
        timestamp="2013-01-01T10:00:00",
        role="train",
        image=reference(tmp_path, path),
        annotation=reference(tmp_path, xml),
    )


def test_native_roi_bank_preserves_roles_and_actual_normalized_input_hashes(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(
        "applications.camera_pv.transfer_data.capture_provenance",
        lambda *args, **kwargs: {"fixture": True},
    )
    frame = fixture(tmp_path)
    bad_test = {**frame, "role": "test", "image": {"path": "missing.png", "sha256": "a" * 64}}
    output = pklot_bank(tmp_path, [frame, bad_test], "train", {})
    bank = load_bank(tmp_path, output)
    document, _ = read_document(tmp_path, output, "bank.json")
    assert len(bank.rows) == 2 and bank.images.shape == (2, 3, 96, 96)
    assert len(document["exclusions"]) == 1 and document["exclusions"][0]["reason"] == "unlabeled"
    values = bank.gather([0, 1]).numpy()
    for row, value in zip(bank.rows, values):
        assert row["role"] == "train"
        assert row["input_sha256"] == hashlib.sha256(value[None].tobytes()).hexdigest()
    with pytest.raises(ValueError, match="nonempty"):
        pklot_bank(tmp_path, [frame], "calibration", {})


def test_selected_source_bank_rejects_nontraining_targets_and_wrong_original_pixels(tmp_path):
    pytest.importorskip("torch")
    frame = fixture(tmp_path)
    row = dict(
        camera=frame["camera"],
        timestamp=frame["timestamp"],
        slot_id=1,
        label=0,
        role="test",
        input_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="training"):
        pklot_bank(tmp_path, [frame], "train", {}, selected_rows=[row])
    row["role"] = "train"
    with pytest.raises(ValueError, match="original RGB64"):
        pklot_bank(tmp_path, [frame], "train", {}, selected_rows=[row])


def test_mobile_builder_preserves_checkpoint_features_and_replaces_entire_head(tmp_path):
    torch = pytest.importorskip("torch")
    from torchvision.models import mobilenet_v3_small

    from applications.camera_pv.transfer_study import build_intermediate, build_mobile

    original = mobilenet_v3_small(weights=None)
    path = tmp_path / "source.pth"
    torch.save(original.state_dict(), path)
    model = build_mobile(tmp_path, reference(tmp_path, path))
    assert sum(p.numel() for p in model.parameters()) == 928162
    for key, value in original.features.state_dict().items():
        torch.testing.assert_close(value, model.features.state_dict()[key], rtol=0, atol=0)
    assert model.classifier.out_features == 2
    assert sum(p.numel() for p in build_intermediate().parameters()) == 30914
