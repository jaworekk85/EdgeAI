"""Distributed tracking, occlusion refusal and map/reference coordinate composition."""

import subprocess
import sys

import pytest

from applications.camera_pv.alignment import transform_points
from applications.camera_pv.landmark_alignment import LandmarkAligner, LandmarkSpec
from applications.camera_pv.landmark_trial import map_transform


@pytest.fixture
def landmarks():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    cv2.setNumThreads(1)
    image = cv2.GaussianBlur(
        np.random.default_rng(42).integers(0, 256, (480, 640, 3), dtype=np.uint8), (3, 3), 0
    )
    polygons = [
        [(20, 20), (180, 20), (180, 160), (20, 160)],
        [(460, 20), (620, 20), (620, 160), (460, 160)],
        [(20, 320), (180, 320), (180, 460), (20, 460)],
        [(460, 320), (620, 320), (620, 460), (460, 460)],
    ]
    return image, polygons


@pytest.mark.parametrize("angle,dx,dy", [(0, 4, -4), (1, 0, 0), (-1, -4, 4)])
def test_recovers_small_motion_with_changed_parking_pixels(landmarks, angle, dx, dy):
    import cv2
    import numpy as np

    image, polygons = landmarks
    aligner = LandmarkAligner(image, polygons, [], LandmarkSpec())
    current = image.copy()
    current[170:310, 200:440] = [220, 30, 180]
    truth = cv2.getRotationMatrix2D((319.5, 239.5), angle, 1)
    truth[:, 2] += [dx, dy]
    current = cv2.warpAffine(current, truth, (640, 480))
    result = aligner.estimate(current)
    assert result.accepted, result
    points = [[50, 50], [590, 50], [590, 430], [50, 430]]
    assert (
        np.linalg.norm(
            transform_points(points, result.reference_to_current) - transform_points(points, truth),
            axis=1,
        ).max()
        < 1
    )
    _, valid = aligner.rectify(current, result)
    assert valid.dtype == bool and not valid.all()


def test_brightness_change_and_blank_unrelated_occluded_large_rejections(landmarks):
    import cv2
    import numpy as np

    image, polygons = landmarks
    aligner = LandmarkAligner(image, polygons, [], LandmarkSpec())
    darker = np.floor(image.astype(float) * 0.7 + 0.5).astype(np.uint8)
    assert aligner.estimate(darker).accepted
    occluded = image.copy()
    occluded[cv2.dilate(aligner.mask, np.ones((61, 61), np.uint8)) > 0] = 127
    large = cv2.warpAffine(image, cv2.getRotationMatrix2D((319.5, 239.5), 6, 1), (640, 480))
    unrelated = np.random.default_rng(91).integers(0, 256, image.shape, dtype=np.uint8)
    for bad in (np.full_like(image, 127), unrelated, occluded, large, image[:-1]):
        result = aligner.estimate(bad)
        assert not result.accepted and result.reference_to_current is None
        with pytest.raises(ValueError, match="unknown alignment"):
            aligner.rectify(image, result)


def test_no_stale_points_and_distributed_support_required(landmarks):
    image, polygons = landmarks
    aligner = LandmarkAligner(image, [polygons[0]], [], LandmarkSpec())
    result = aligner.estimate(image)
    assert not result.accepted and result.reason in ("localized_features", "insufficient_regions")


def test_map_bridge_is_composed_in_correct_direction():
    np = pytest.importorskip("numpy")
    calibration = np.float64([[1, 0, 3], [0, 1, -2]])
    current = np.float64([[1, 0, -4], [0, 1, 7]])
    points = np.float64([[10, 10], [200, 100]])
    original_reference_points = points - [3, -2]
    actual = transform_points(points, map_transform(current, calibration))
    np.testing.assert_allclose(actual, transform_points(original_reference_points, current))
    np.testing.assert_allclose(map_transform(calibration, calibration), [[1, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize(
    "change",
    [
        {"window": 20},
        {"pyramid_levels": 8},
        {"forward_backward_pixels": 3.0},
        {"quality": float("nan")},
        {"min_regions": 2},
        {"features": True},
    ],
)
def test_invalid_tracking_scope_rejected(change):
    with pytest.raises((ValueError, TypeError)):
        LandmarkSpec(**change)


def test_tools_remain_optional_and_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys;import applications.camera_pv.landmark_trial;"
            "assert not any(k in sys.modules for k in ('torch','numpy','cv2','PIL'))",
        ],
        check=True,
    )
