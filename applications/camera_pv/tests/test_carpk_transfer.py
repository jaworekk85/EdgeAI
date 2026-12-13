from applications.camera_pv.carpk_transfer_data import selected_roles, tile_is_safe
from applications.camera_pv.carpk_transfer_eval import BoxReference, pooled
from applications.camera_pv.segmentation_quality import match


def test_split_holds_out_entire_gf2_location_before_pixels():
    names = [
        f"{date}_{scene}_{i:05d}"
        for date, scene in (
            ("20160331", "NTU"),
            ("20161029", "NTU"),
            ("20160524", "GF1"),
            ("20161030", "GF1"),
            ("20160524", "GF2"),
            ("20161030", "GF2"),
        )
        for i in range(1, 21)
    ]
    rows = selected_roles(names)
    train = [r for r in rows if r["role"] == "train"]
    test = [r for r in rows if r["role"] == "test"]
    assert len(train) == 24 and len(test) == 6
    assert {r["location"] for r in train} == {"NTU", "GF1"}
    assert {r["location"] for r in test} == {"GF2"}
    assert not {r["identifier"] for r in train} & {r["identifier"] for r in test}


def test_rejected_car_or_mask_spill_excludes_entire_tile():
    tile = (0, 0, 320, 320)
    accepted = {"box": (20, 20, 100, 100), "mask_box": (21, 21, 99, 99), "accepted": True}
    rejected = {"box": (310, 310, 350, 350), "mask_box": (310, 310, 350, 350), "accepted": False}
    assert tile_is_safe(tile, [accepted])
    assert not tile_is_safe(tile, [accepted, rejected])
    rejected["box"] = (321, 321, 350, 350)
    rejected["mask_box"] = (315, 315, 350, 350)
    assert not tile_is_safe(tile, [rejected])
    rejected["mask_box"] = (321, 321, 350, 350)
    assert tile_is_safe(tile, [rejected])


def test_human_box_matching_does_not_need_pseudo_masks_and_counts_duplicates():
    truth = [BoxReference((0, 0, 10, 10))]
    predictions = [BoxReference((0, 0, 10, 10), 0.9), BoxReference((0, 0, 10, 10), 0.8)]
    first = match(truth, predictions, boxes=True)
    assert (first["tp"], first["fp"], first["fn"]) == (1, 1, 0)
    total = pooled([first, {"tp": 0, "fp": 0, "fn": 1}])
    assert total["precision"] == total["recall"] == total["f1"] == 0.5
