"""Final test remains gated on three matching models and immutable decisions."""

import copy

import pytest

from applications.camera_pv.transfer_assessment import STAGES, require_lineage, require_packet


def documents():
    refs = {s: {"path": s, "sha256": "a" * 64} for s in STAGES}
    parent = {"path": "parent", "sha256": "b" * 64}
    models = {s: {"stage": s, "protocol": parent, "banks": "expanded"} for s in STAGES}
    models[STAGES[0]]["banks"] = "original"
    decisions = {s: {"stage": s, "protocol": parent, "trained": refs[s]} for s in STAGES}
    return models, decisions, parent, refs


def test_common_test_rejects_missing_stage_and_mismatched_training_inputs():
    models, decisions, parent, refs = documents()
    require_lineage(models, decisions, parent, refs)
    missing = {s: models[s] for s in STAGES[:2]}
    with pytest.raises(ValueError, match="all three"):
        require_lineage(missing, decisions, parent, refs)
    changed = copy.deepcopy(models)
    changed[STAGES[2]]["banks"] = "other data"
    with pytest.raises(ValueError, match="share training inputs"):
        require_lineage(changed, decisions, parent, refs)


def test_common_test_rejects_threshold_bound_to_another_model():
    models, decisions, parent, refs = documents()
    decisions[STAGES[1]]["trained"] = refs[STAGES[0]]
    with pytest.raises(ValueError, match="lineage"):
        require_lineage(models, decisions, parent, refs)


def test_raw_packet_keeps_exact_frozen_selection_and_roles():
    frame = dict(camera="PUCPR", timestamp="2012-09-14T10:00:00", role="test", slot_ids=None)
    packet = dict(frames=[{**frame, "image": {"sha256": "c" * 64}}], archive={"sha256": "a" * 64})
    require_packet(packet, [frame], packet["archive"])
    changed = {**packet, "frames": [{**frame, "role": "train"}]}
    with pytest.raises(ValueError, match="test selection"):
        require_packet(changed, [frame], packet["archive"])
    with pytest.raises(ValueError, match="test selection"):
        require_packet(packet, [frame], {"sha256": "b" * 64})
    with pytest.raises(ValueError, match="source bytes overlap"):
        require_packet(packet, [frame], packet["archive"], ["c" * 64])
