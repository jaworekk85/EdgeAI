import numpy as np
import pytest

from applications.camera_pv.yolo_precision import tensor_from_bgr
from applications.camera_pv.yolo_precision_ledger import allocation_ledger
from applications.camera_pv.yolo_precision_raw import decode


def test_preparation_color_range_and_source_ownership():
    image = np.zeros((320, 320, 3), dtype=np.uint8)
    image[0, 0] = [255, 128, 0]
    value = tensor_from_bgr(image)
    assert tuple(value.shape) == (1, 3, 320, 320)
    np.testing.assert_allclose(value[0, :, 0, 0], [0, 128 / 255, 1])
    value[0, 0, 0, 0] = 1
    assert image[0, 0].tolist() == [255, 128, 0]
    with pytest.raises(ValueError):
        tensor_from_bgr(image[:100])


def test_uniform_dfl_known_geometry_probabilities_and_passthrough():
    torch = pytest.importorskip("torch")
    regression = torch.zeros(1, 64, 2100)
    scores = torch.zeros(1, 80, 2100)
    coefficients = torch.randn(1, 32, 2100)
    prototypes = torch.randn(1, 32, 80, 80)
    boxes, proto = decode(regression, scores, coefficients, prototypes)
    # Uniform distances over 0..15 have mean 7.5: first 8px cell =>120px box.
    torch.testing.assert_close(boxes[0, :4, 0], torch.tensor([4., 4., 120., 120.]))
    torch.testing.assert_close(boxes[0, :4, 1600], torch.tensor([8., 8., 240., 240.]))
    assert torch.all(boxes[:, 4:84] == 0.5)
    torch.testing.assert_close(boxes[:, 84:], coefficients)
    assert proto is prototypes
    with pytest.raises(ValueError):
        decode(regression[:, :, :10], scores, coefficients, prototypes)


def test_browser_done_or_partial_model_load_is_not_both_modes_success():
    assert not allocation_ledger("done")["both_modes_completed"]
    uart = ("EDGEAI_MODE param_copy=0\nEDGEAI_MODEL_OK 0 1 4\n"
            "EDGEAI_MODE param_copy=1\nEDGEAI_FAIL allocation 2744448 1049600 allocator\n")
    ledger = allocation_ledger(uart)
    assert ledger["modes"]["0"]["loaded"]
    assert not ledger["modes"]["1"]["loaded"]
    assert ledger["modes"]["1"]["failure"]
    assert not ledger["both_modes_completed"]
    assert not ledger["inference_tested"]


def test_allocation_confirms_modes_and_memory_but_not_inference():
    uart = ("EDGEAI_MODE param_copy=0\nEDGEAI_MEMORY flash_loaded 1024 8388608 5500000 "
            "5500000 5400000\nEDGEAI_MODEL_OK 0 1 4\nEDGEAI_MODE param_copy=1\n"
            "EDGEAI_MODEL_OK 1 1 4\nEDGEAI_DONE 0 0\n")
    ledger = allocation_ledger(uart)
    assert ledger["both_modes_completed"]
    assert ledger["memory"][0]["free"] == 5500000
    assert not ledger["inference_tested"]
    with pytest.raises(ValueError):
        allocation_ledger("EDGEAI_MODE param_copy=0\nEDGEAI_MODEL_OK 1 1 4\n")
