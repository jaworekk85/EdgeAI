import subprocess
import sys

import pytest

from applications.camera_pv import alignment, alignment_pilot
from edge_ai.datasets.classification import ImageTransform


@pytest.fixture
def scene():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    image = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), (3, 3), 0)
    mask = alignment.static_mask(
        (640, 480),
        [((0, 0), (639, 0), (639, 479), (0, 479))],
        [((200, 150), (440, 150), (440, 330), (200, 330))],
        16,
    )
    cv2.setNumThreads(1)
    return image, mask


@pytest.mark.parametrize("angle,dx,dy", [(0, 11, -7), (1.5, 0, 0), (-1.5, -8, 6)])
def test_recovers_direction_and_ignores_changed_parking_pixels(scene, angle, dx, dy):
    import cv2
    import numpy as np

    image, mask = scene
    aligner = alignment.CameraAligner(image, mask, alignment.AlignmentSpec())
    changed = image.copy()
    changed[150:330, 200:440] = [255, 0, 0]
    truth = cv2.getRotationMatrix2D((319.5, 239.5), angle, 1)
    truth[:, 2] += [dx, dy]
    current = cv2.warpAffine(changed, truth, (640, 480))
    result = aligner.estimate(current)
    assert result.accepted, result
    points = [[50, 50], [590, 50], [590, 430], [50, 430]]
    error = np.linalg.norm(
        alignment.transform_points(points, result.reference_to_current)
        - alignment.transform_points(points, truth),
        axis=1,
    )
    assert max(error) < 1
    corrected, valid = aligner.rectify(current, result)
    assert corrected.shape == image.shape and valid.dtype == bool
    assert not valid.all()  # borders cannot silently become valid black pixels
    assert corrected[240, 320, 0] > 240 and corrected[240, 320, 1] < 15


def test_unknown_on_blank_unrelated_large_motion_and_size_change(scene):
    import cv2
    import numpy as np

    image, mask = scene
    aligner = alignment.CameraAligner(image, mask, alignment.AlignmentSpec())
    large = cv2.warpAffine(image, np.float64([[1, 0, 85], [0, 1, 0]]), (640, 480))
    unrelated = np.random.default_rng(99).integers(0, 256, image.shape, dtype=np.uint8)
    for current in (np.zeros_like(image), unrelated, large, image[:-1]):
        result = aligner.estimate(current)
        assert not result.accepted and result.reference_to_current is None
        with pytest.raises(ValueError, match="unknown alignment"):
            aligner.rectify(image, result)


def test_local_features_are_rejected_even_with_good_residual(scene):
    import numpy as np

    image, _ = scene
    mask = np.zeros((480, 640), np.uint8)
    mask[180:300, 240:400] = 255
    aligner = alignment.CameraAligner(image, mask, alignment.AlignmentSpec())
    result = aligner.estimate(image)
    assert not result.accepted and result.reason == "localized_features"


def test_mask_excludes_parking_and_descriptor_neighborhood(scene):
    _, mask = scene
    assert not mask[135:345, 185:455].any()
    assert mask[100, 100] == 255
    with pytest.raises(ValueError, match="outside reference"):
        alignment.static_mask((640, 480), [[(0, 0), (640, 10), (100, 100)]], [], 16)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ratio": float("nan")},
        {"min_inliers": 2},
        {"min_span_fraction": 0},
        {"max_scale_change": 0.3},
        {"features": True},
        {"max_angle_degrees": 90},
    ],
)
def test_invalid_scope_rejected(kwargs):
    with pytest.raises(ValueError):
        alignment.AlignmentSpec(**kwargs)


def test_crops_preserve_mask_and_reject_missing_pixels(scene, tmp_path):
    import numpy as np
    from PIL import Image

    image, _ = scene
    polygon = ((200, 150), (440, 150), (420, 330), (200, 300))
    valid = np.ones((480, 640), bool)
    crop = alignment.slot_crop(image, valid, polygon)
    assert crop is not None
    # In-memory preprocessing must stay byte-identical to the established file path.
    path = tmp_path / "crop.png"
    crop.save(path)
    transform = ImageTransform()
    assert np.array_equal(transform.apply_image(crop), transform.apply(path))
    assert np.asarray(crop)[-1, 0].tolist() == [0, 0, 0]
    valid[200, 300] = False
    assert alignment.slot_crop(image, valid, polygon) is None
    assert alignment.slot_crop(image, np.ones_like(valid), [(-1, 0), (10, 0), (10, 10)]) is None
    # Palette/grayscale source conversion follows the same RGB path.
    gray = Image.fromarray(image[:, :, 0])
    gray.save(path)
    assert np.array_equal(transform.apply_image(gray), transform.apply(path))


def test_failure_coverage_is_not_hidden_by_conditional_accuracy():
    pytest.importorskip("numpy")
    targets = [{"slot_id": 1, "label": 1, "prediction": 0}]
    good = [{"slot_id": 1, "label": 1, "prediction": 1}]
    unknown = [{"slot_id": 1, "label": 1, "prediction": None}]
    base = {
        "expected": "accept",
        "alignment": {"accepted": True, "reason": "accepted"},
        "geometry_before_mean_pixels": 10.0,
        "geometry_after_mean_pixels": 0.1,
        "uncorrected": targets,
        "corrected": good,
    }
    rejected = {
        **base,
        "alignment": {"accepted": False, "reason": "insufficient_matches"},
        "geometry_after_mean_pixels": None,
        "corrected": unknown,
    }
    result = alignment_pilot.summarize(
        [base, rejected],
        {
            "min_nominal_acceptance": 0.8,
            "max_accepted_geometry_p95_pixels": 2,
            "max_bad_accepts": 0,
            "max_common_accuracy_drop_pp": 0,
        },
    )
    assert result["common_corrected"]["accuracy"] == 1
    assert result["classification_coverage"] == 0.5
    assert not result["passed"] and not result["criteria"]["nominal_acceptance"]


def test_imports_remain_optional_and_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import applications.camera_pv.alignment_pilot; "
                "assert not any(x in sys.modules for x in "
                "('cv2','numpy','PIL','torch','onnxruntime'))"
            ),
        ],
        check=True,
    )
