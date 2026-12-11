"""An all-INT16 claim must cover the final head as well as native Conv layers."""

import copy

import pytest

from applications.camera_pv.esp32_int16 import require_int16


def inventory():
    return {
        "weighted_operations": {
            "conv": {"bits": [16, 16, 16], "platform": "ESPDL_S3_INT16"},
            "head": {"bits": [16, 16, 16], "platform": "ESPDL_S3_H_PRE_INT16"},
        }
    }


def test_native_int16_and_high_precision_reference_are_accepted():
    require_int16(inventory())


@pytest.mark.parametrize(
    "bits,platform",
    [
        ([16, 8, 16], "ESPDL_S3_INT16"),
        ([16, 16, 8], "ESPDL_S3_INT16"),
        ([16, 16, 16], "FP32"),
    ],
)
def test_partial_or_mislabeled_final_head_cannot_be_called_full_int16(bits, platform):
    value = copy.deepcopy(inventory())
    value["weighted_operations"]["head"] = {"bits": bits, "platform": platform}
    with pytest.raises(ValueError, match="non-native or lower-precision"):
        require_int16(value)


def test_empty_graph_cannot_claim_full_int16():
    with pytest.raises(ValueError, match="non-native or lower-precision"):
        require_int16({"weighted_operations": {}})
