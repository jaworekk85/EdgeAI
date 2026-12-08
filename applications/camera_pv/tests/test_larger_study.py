"""Architecture and frozen-data boundaries for the single larger candidate."""

import copy

import pytest

from applications.camera_pv.larger_study import require_fresh_frames, reusable_bank
from applications.camera_pv.targeted_sampling import SamplingSpec, build_bank
from edge_ai.utils.serialization import to_dict


def test_architecture_budget_and_receptive_field():
    torch = pytest.importorskip("torch")
    from applications.camera_pv.larger_study import LargerSpec, build_model

    model = build_model()
    assert sum(p.numel() for p in model.parameters()) == 113922 < LargerSpec().max_parameters
    jump, field = 1, 1
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            field += (m.kernel_size[0] - 1) * jump
            jump *= m.stride[0]
    assert field == 31
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 2)


def test_bank_rejects_reordering_changed_pixels_and_nontraining_sources():
    rows = [
        dict(
            camera="UFPR05",
            timestamp=f"t{i}",
            slot_id=38,
            label=i % 2,
            input_sha256=str(i),
            role="train",
            priority=False,
        )
        for i in range(24)
    ]
    spec = SamplingSpec({"UFPR05": (38,)})
    bank, summary = build_bank(rows, spec)
    saved = dict(source_pool=rows, epoch_bank_indices=bank, summary=summary)
    assert reusable_bank(saved, rows, to_dict(spec)) == bank
    with pytest.raises(ValueError, match="ordering"):
        reusable_bank(saved, rows[::-1], to_dict(spec))
    bad = copy.deepcopy(rows)
    bad[0]["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="matching"):
        reusable_bank(saved, bad, to_dict(spec))
    bad = copy.deepcopy(saved)
    bad["source_pool"][0]["role"] = "test"
    with pytest.raises(ValueError, match="training"):
        reusable_bank(bad, rows, to_dict(spec))
    bad = copy.deepcopy(saved)
    bad["epoch_bank_indices"][0] = 1
    with pytest.raises(ValueError, match="reconstructed"):
        reusable_bank(bad, rows, to_dict(spec))


def test_freshness_rejects_prior_bytes_or_non_test_roles():
    frame = dict(
        camera="PUCPR", timestamp="2012-09-13T10:00:00", role="test", image={"sha256": "new"}
    )
    protocol = {"fresh_days": ["2012-09-13"]}
    require_fresh_frames(protocol, {"frames": [frame]}, [{"frames": []}])
    with pytest.raises(ValueError, match="overlap"):
        require_fresh_frames(protocol, {"frames": [frame]}, [{"frames": [frame]}])
    with pytest.raises(ValueError, match="overlap"):
        require_fresh_frames(protocol, {"frames": [{**frame, "role": "train"}]}, [])
