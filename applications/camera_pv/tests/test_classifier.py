import json
import subprocess
import sys

import pytest

from applications.camera_pv.metrics import occupancy_metrics


def test_occupancy_metrics_have_explicit_asymmetric_error_denominators():
    metrics = occupancy_metrics([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
    assert metrics["confusion_true_rows_predicted_columns"] == [[1, 1], [1, 2]]
    assert metrics["balanced_accuracy"] == pytest.approx(7 / 12)
    assert metrics["false_free_rate_on_occupied"] == pytest.approx(1 / 3)
    assert metrics["error_fraction_among_predicted_free"] == pytest.approx(1 / 2)
    baseline = occupancy_metrics([0, 1], [1, 1])
    assert baseline["error_fraction_among_predicted_free"] is None
    assert baseline["recall_free"] == 0
    with pytest.raises(ValueError, match="exclude unlabeled"):
        occupancy_metrics([None], [0])


def test_one_depthwise_model_contract_and_learning():
    torch = pytest.importorskip("torch")
    from applications.camera_pv.model import build_model
    from applications.camera_pv.train import TrainingSpec, fit, validate_model

    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = build_model()
    assert sum(p.numel() for p in model.parameters()) == 3714
    convolutions = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    assert [m.groups for m in convolutions] == [1, 16, 1, 32, 1]
    assert model(torch.zeros(3, 3, 64, 64)).shape == (3, 2)
    from applications.camera_pv.model import WIDE_ARCHITECTURE

    wide = build_model(WIDE_ARCHITECTURE)
    assert sum(p.numel() for p in wide.parameters()) == 12546
    convolutions = [m for m in wide.modules() if isinstance(m, torch.nn.Conv2d)]
    assert [m.groups for m in convolutions] == [1, 32, 1, 64, 1]
    assert wide(torch.zeros(3, 3, 64, 64)).shape == (3, 2)
    with pytest.raises(ValueError, match="architecture"):
        build_model("unknown")
    images = torch.cat((-torch.ones(8, 3, 64, 64), torch.ones(8, 3, 64, 64)))
    labels = torch.tensor([0] * 8 + [1] * 8)
    initial, _ = validate_model(model, images, labels, 8)
    model, history, epoch = fit(
        model, (images, labels), (images, labels),
        TrainingSpec(epochs=8, patience=8, batch_size=8, learning_rate=0.01,
                     brightness_delta=0, horizontal_flip=False),
    )
    final, _ = validate_model(model, images, labels, 8)
    assert final < initial
    assert epoch in [h["epoch"] for h in history]


def test_training_export_and_frozen_test_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("matplotlib")
    Image = pytest.importorskip("PIL.Image")
    from applications.camera_pv import benchmark, pklot, train
    from edge_ai.records.store import ResultStore
    from edge_ai.utils.provenance import Provenance

    fake = Provenance("a" * 40, True, "2026-12-06T00:00:00+00:00",
                      {"fixture": "1", "onnxruntime": "fixture"})
    for module in (pklot, train, benchmark):
        monkeypatch.setattr(module, "capture_provenance", lambda *a, **k: fake)
    days = {"2013-01-01": "train", "2013-01-02": "validation", "2013-01-03": "test"}
    root = tmp_path / "data/raw"
    for index, day in enumerate(days):
        directory = root / "UFPR05/Sunny" / day
        directory.mkdir(parents=True)
        path = directory / f"{day}_10_00_00.png"
        image = Image.new("RGB", (24, 8), (index, 0, 255))
        image.paste((255, index, 0), (8, 0, 16, 8))
        image.save(path)
        xml = '<parking id="ufpr05">'
        for slot in (1, 2, 3):
            left = (slot - 1) * 8
            label = f' occupied="{slot - 1}"' if slot < 3 else ""
            xml += f'<space id="{slot}"{label}><contour>'
            for x, y in ((left, 0), (left + 6, 0), (left + 6, 6), (left, 6)):
                xml += f'<point x="{x}" y="{y}"/>'
            xml += '</contour></space>'
        path.with_suffix(".xml").write_text(xml + "</parking>", encoding="utf-8")
    data = pklot.prepare_subset(
        tmp_path, root, pklot.Selection("UFPR05", (1, 2, 3), days, 1, "preserve"),
        source_description="generated fixture",
    )
    cache = train.cache_split
    used = []

    def traced_cache(workspace, manifest, **kwargs):
        used.append(manifest.split)
        return cache(workspace, manifest, **kwargs)

    monkeypatch.setattr(train, "cache_split", traced_cache)
    output = train.train(tmp_path, data, train.TrainingSpec(epochs=1, training_threads=1))
    assert used == ["train", "validation"]
    assets = train.load_trained(tmp_path, output)
    metadata = json.loads((tmp_path / assets["training"]["path"]).read_text())
    assert metadata["missing_labels_excluded"] == 3
    run = benchmark.benchmark(tmp_path, output)
    record = ResultStore(tmp_path).read(run)
    assert record.schema_version == 7 and len(record.classification.logits) == 2
    assert record.energy is record.power_trace is None
    with (tmp_path / assets["training"]["path"]).open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="metadata hash"):
        train.load_trained(tmp_path, output)


def test_classifier_imports_are_lazy():
    subprocess.run([sys.executable, "-c", (
        "import sys; import applications.camera_pv.train; import applications.camera_pv.benchmark; "
        "assert not any(x in sys.modules for x in ('torch', 'numpy', 'PIL', 'onnxruntime'))"
    )], check=True)
