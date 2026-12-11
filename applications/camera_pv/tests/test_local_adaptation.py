"""Chronology, replay and sealed-test/calibration invariants for local adaptation."""

import copy
from datetime import date, timedelta

import pytest

from applications.camera_pv.local_adaptation import require_local_decision
from applications.camera_pv.local_adaptation_data import (
    filtered_bank,
    later_bank,
    replay_indices,
    select_days,
)
from applications.camera_pv.multiview import select_threshold
from applications.camera_pv.tests.test_mixed_precision import prepared as prepared


def test_day_roles_are_future_ordered_disjoint_and_exclude_history():
    days = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(20)]
    catalog = {
        "days": {
            d: {"frames": 20, "weather": {("Sunny", "Rainy", "Cloudy")[i % 3]: 20}}
            for i, d in enumerate(days)
        },
        "unpaired": [],
        "date_conflicts": [],
    }
    roles = select_days(catalog, {days[0], days[4]})
    previous = ""
    for role in ("train", "validation", "calibration", "test"):
        assert min(roles[role]) > previous
        assert not set(roles[role]) & {days[0], days[4]}
        previous = max(roles[role])
    assert len({d for dates in roles.values() for d in dates}) == 10
    with pytest.raises(ValueError, match="insufficient"):
        select_days(catalog, set(days[:-4]))


def test_replay_is_unique_balanced_and_cannot_relabel_target_or_validation_data():
    rows = [
        dict(camera=c, label=y, role="train") for c in ("A", "B") for y in (0, 1) for _ in range(8)
    ]
    indices = replay_indices(rows, 12)
    assert len(indices) == len(set(indices)) == 12
    for c in ("A", "B"):
        for y in (0, 1):
            assert sum(rows[i]["camera"] == c and rows[i]["label"] == y for i in indices) == 3
    with pytest.raises(ValueError, match="TRAIN only"):
        replay_indices([{**r, "role": "validation"} for r in rows], 12)
    with pytest.raises(ValueError, match="TRAIN only"):
        replay_indices([{**r, "camera": "PUCPR"} for r in rows], 12)


def test_test_gate_refuses_to_touch_data_without_completed_decisions(tmp_path):
    with pytest.raises(ValueError, match="completed local decisions"):
        later_bank(tmp_path, {}, tmp_path / "absent", "test", tmp_path / "absent")


def test_warm_start_uses_immutable_bytes_not_buffer_baseline(prepared, tmp_path):
    import torch

    from applications.camera_pv.improvement import reference
    from applications.camera_pv.qat_model import build_model

    _, _, _, mixed_path, _ = prepared
    model = build_model(tmp_path, reference(tmp_path, mixed_path))
    with torch.no_grad():
        next(p for p in model.parameters() if p.ndim > 1).add_(0.05)
    checkpoint = tmp_path / "true_masters.pt"
    torch.save(model.state_dict(), checkpoint)
    source = tmp_path / "trained.onnx"
    model.export(source)
    assert source.read_bytes() != mixed_path.read_bytes()
    resumed = build_model(tmp_path, reference(tmp_path, source))
    resumed.load_state_dict(torch.load(checkpoint, weights_only=True))
    target = tmp_path / "warm_start.onnx"
    # Original code buffers are restored with the masters; the file still exactly
    # reproduces the trained source, which is the actual warm-start requirement.
    assert not resumed.export(target)
    assert target.read_bytes() == source.read_bytes()


def test_cross_role_pixel_duplicates_are_quarantined_without_changing_labels(tmp_path, monkeypatch):
    import numpy as np
    import torch

    import applications.camera_pv.local_adaptation_data as module
    from applications.camera_pv.transfer_data import load_bank, save_bank

    torch.set_num_threads(1)
    monkeypatch.setattr(
        "applications.camera_pv.transfer_data.capture_provenance",
        lambda *args, **kwargs: {"scope": "synthetic unit fixture"},
    )
    rows = [
        dict(
            camera="PUCPR",
            timestamp=f"2020-01-0{i + 1}T12:00:00",
            slot_id=1,
            label=i,
            role="validation",
        )
        for i in range(2)
    ]
    images = [np.full((3, 96, 96), 50 + i, np.uint8) for i in range(2)]
    raw = save_bank(tmp_path, rows, lambda: iter(zip(rows, images)), "raw", {})
    before = load_bank(tmp_path, raw)
    monkeypatch.setattr(module, "pklot_bank", lambda *args, **kwargs: raw)
    result = filtered_bank(
        tmp_path, {"frames": []}, "validation", {}, {before.rows[0]["input_sha256"]}
    )
    after = load_bank(tmp_path, result)
    assert len(after.rows) == 1 and after.rows[0]["label"] == 1
    assert after.rows[0]["input_sha256"] == before.rows[1]["input_sha256"]
    assert len(load_bank(tmp_path, raw).rows) == 2


def test_local_policies_are_bound_to_source_models_roles_and_calibration_scores():
    rule = dict(
        minimum_threshold=0.5,
        max_error_among_predicted_free=0.01,
        min_recall_free=0.5,
        min_predicted_free=1,
    )
    rows = [
        dict(
            camera="PUCPR",
            timestamp=str(i),
            slot_id=1,
            label=i,
            input_sha256=str(i) * 64,
            free_score=score,
            role="calibration",
        )
        for i, score in enumerate((0.98, 0.02))
    ]
    ref = {"path": "x", "sha256": "a" * 64}
    protocol = {"inputs": {"source_prepared": ref}, "original_cut": 0.99, "rule": rule}
    decision = {
        "protocol": ref,
        "trained": ref,
        "banks": ref,
        "source_prepared": ref,
        "parent_global_cut": 0.99,
        "rule": rule,
        "predictions": {"parent": rows, "adapted": copy.deepcopy(rows)},
        "parent_local": select_threshold(rows, rule),
        "adapted_local": select_threshold(rows, rule),
    }
    require_local_decision(decision, protocol, ref, ref, ref)
    wrong = copy.deepcopy(decision)
    wrong["parent_global_cut"] = 0.9
    with pytest.raises(ValueError, match="lineage changed"):
        require_local_decision(wrong, protocol, ref, ref, ref)
    wrong = copy.deepcopy(decision)
    for role in ("parent", "adapted"):
        wrong["predictions"][role][0]["role"] = "test"
    with pytest.raises(ValueError, match="CAL only"):
        require_local_decision(wrong, protocol, ref, ref, ref)
    wrong = copy.deepcopy(decision)
    wrong["adapted_local"]["threshold"] = 0.9
    with pytest.raises(ValueError, match="frozen calibration"):
        require_local_decision(wrong, protocol, ref, ref, ref)
