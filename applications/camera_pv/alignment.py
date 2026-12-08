"""CPU reference-map alignment for small image-plane motions; optional OpenCV."""

from __future__ import annotations

import math
from dataclasses import dataclass

from edge_ai.utils.serialization import positive, validate_types


@dataclass(frozen=True)
class AlignmentSpec:
    seed: int = 7
    features: int = 1500
    ratio: float = 0.75
    min_matches: int = 16
    min_inliers: int = 12
    min_inlier_fraction: float = 0.6
    ransac_pixels: float = 2.5
    max_median_error_pixels: float = 1.5
    min_span_fraction: float = 0.25
    max_angle_degrees: float = 3.0
    max_scale_change: float = 0.02
    max_corner_motion_pixels: float = 60.0
    min_static_correlation: float = 0.55
    min_static_overlap: float = 0.85
    descriptor_margin_pixels: int = 16

    def __post_init__(self):
        validate_types(self)
        positive(self.seed, "seed", zero=True)
        for key in (
            "features",
            "min_matches",
            "min_inliers",
            "ransac_pixels",
            "max_median_error_pixels",
            "max_angle_degrees",
            "max_scale_change",
            "max_corner_motion_pixels",
            "descriptor_margin_pixels",
        ):
            positive(getattr(self, key), key)
        for key in (
            "ratio",
            "min_inlier_fraction",
            "min_span_fraction",
            "min_static_overlap",
            "min_static_correlation",
        ):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in (0,1]")
        if (
            not 3 <= self.min_inliers <= self.min_matches <= self.features <= 10000
            or self.max_angle_degrees > 10
            or self.max_scale_change > 0.1
            or self.max_corner_motion_pixels > 200
            or self.seed > 2**31 - 1
        ):
            raise ValueError("alignment exceeds bounded small-motion scope")


@dataclass(frozen=True)
class AlignmentResult:
    accepted: bool
    reason: str
    reference_to_current: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    matches: int = 0
    inliers: int = 0
    median_error_pixels: float | None = None
    static_correlation: float | None = None
    static_overlap: float | None = None


def transform_points(points, matrix):
    import numpy as np

    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or matrix.shape != (2, 3)
        or not np.isfinite(points).all()
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("finite 2D points and 2x3 matrix required")
    return points @ matrix[:, :2].T + matrix[:, 2]


def static_mask(size, static_polygons, parking_polygons, margin):
    """Explicit static regions, eroded to keep descriptors outside parking/ROI edges."""
    import cv2
    import numpy as np

    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in static_polygons:
        points = np.asarray(polygon, dtype=np.int32)
        if (
            len(points) < 3
            or (points < 0).any()
            or (points[:, 0] >= width).any()
            or (points[:, 1] >= height).any()
        ):
            raise ValueError("static region outside reference image")
        cv2.fillPoly(mask, [points], 255)
    for polygon in parking_polygons:
        cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 0)
    return cv2.erode(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))


def rgb_array(image):
    import numpy as np

    value = np.asarray(image)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("RGB uint8 image required")
    return np.ascontiguousarray(value)


class CameraAligner:
    """Caches only the static reference features; current image gets no truth matrix."""

    def __init__(self, reference, mask, spec: AlignmentSpec):
        import cv2
        import numpy as np

        self.spec = spec
        self.reference = rgb_array(reference).copy()
        self.gray = cv2.cvtColor(self.reference, cv2.COLOR_RGB2GRAY)
        self.mask = np.asarray(mask, dtype=np.uint8).copy()
        if self.mask.shape != self.gray.shape or np.count_nonzero(self.mask) < 1000:
            raise ValueError("reference requires a nontrivial matching static mask")
        self.orb = cv2.ORB_create(nfeatures=spec.features)
        self.keypoints, self.descriptors = self.orb.detectAndCompute(self.gray, self.mask)
        radius = math.ceil(spec.max_corner_motion_pixels)
        self.search_mask = cv2.dilate(self.mask, np.ones((2 * radius + 1,) * 2, np.uint8))

    def estimate(self, current) -> AlignmentResult:
        import cv2
        import numpy as np

        image = rgb_array(current)
        if image.shape != self.reference.shape:
            return AlignmentResult(False, "image_size_changed", None)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        points, descriptors = self.orb.detectAndCompute(gray, self.search_mask)
        if self.descriptors is None or descriptors is None or len(descriptors) < 2:
            return AlignmentResult(False, "insufficient_features", None)
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors, descriptors, k=2)
        good = [
            p[0] for p in pairs if len(p) == 2 and p[0].distance < self.spec.ratio * p[1].distance
        ]
        # A current feature cannot provide independent evidence for multiple reference points.
        unique = {}
        for match in sorted(good, key=lambda m: (m.distance, m.queryIdx, m.trainIdx)):
            unique.setdefault(match.trainIdx, match)
        good = list(unique.values())
        if len(good) < self.spec.min_matches:
            return AlignmentResult(False, "insufficient_matches", None, len(good))
        source = np.float32([self.keypoints[m.queryIdx].pt for m in good])
        target = np.float32([points[m.trainIdx].pt for m in good])
        cv2.setRNGSeed(self.spec.seed)
        matrix, flags = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.spec.ransac_pixels,
            maxIters=2000,
            confidence=0.99,
            refineIters=10,
        )
        if matrix is None or not np.isfinite(matrix).all():
            return AlignmentResult(False, "estimation_failed", None, len(good))
        selected = flags.ravel().astype(bool)
        count = int(selected.sum())
        residual = float(
            np.median(
                np.linalg.norm(
                    transform_points(source[selected], matrix) - target[selected],
                    axis=1,
                )
            )
        )
        height, width = gray.shape
        span = np.ptp(source[selected], axis=0) / [width, height]
        scale = float(np.linalg.norm(matrix[:, 0]))
        angle = abs(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
        corners = np.float64([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        motion = float(np.linalg.norm(transform_points(corners, matrix) - corners, axis=1).max())
        reason = None
        if count < self.spec.min_inliers or count / len(good) < self.spec.min_inlier_fraction:
            reason = "insufficient_inliers"
        elif residual > self.spec.max_median_error_pixels:
            reason = "reprojection_error"
        elif (span < self.spec.min_span_fraction).any():
            reason = "localized_features"
        elif (
            angle > self.spec.max_angle_degrees
            or abs(scale - 1) > self.spec.max_scale_change
            or motion > self.spec.max_corner_motion_pixels
        ):
            reason = "motion_out_of_scope"
        if reason:
            return AlignmentResult(False, reason, None, len(good), count, residual)
        warped = cv2.warpAffine(
            gray, matrix, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        valid = cv2.warpAffine(
            np.ones(gray.shape, np.uint8),
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        )
        usable = (self.mask > 0) & (valid > 0)
        overlap = float(usable.sum() / (self.mask > 0).sum())
        if usable.sum() < 1000 or overlap < self.spec.min_static_overlap:
            return AlignmentResult(
                False,
                "insufficient_static_overlap",
                None,
                len(good),
                count,
                residual,
                None,
                overlap,
            )
        a = self.gray[usable].astype(np.float64)
        b = warped[usable].astype(np.float64)
        a -= a.mean()
        b -= b.mean()
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        correlation = float(np.dot(a, b) / denominator) if denominator else 0.0
        if correlation < self.spec.min_static_correlation:
            reason = "static_appearance_mismatch"
        return AlignmentResult(
            not reason,
            reason or "accepted",
            tuple(tuple(float(x) for x in row) for row in matrix) if not reason else None,
            len(good),
            count,
            residual,
            correlation,
            overlap,
        )

    def rectify(self, current, result: AlignmentResult):
        """Return reference-coordinate RGB and valid pixels, never stale/black-filled crops."""
        import cv2
        import numpy as np

        image = rgb_array(current)
        if not result.accepted or result.reference_to_current is None:
            raise ValueError("unknown alignment cannot produce classified crops")
        if image.shape != self.reference.shape:
            raise ValueError("image dimensions differ from reference")
        height, width = self.gray.shape
        matrix = np.asarray(result.reference_to_current, np.float64)
        corrected = cv2.warpAffine(
            image, matrix, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        # Linear interpolation needs all source contributors to lie inside the image.
        valid = (
            cv2.warpAffine(
                np.ones(self.gray.shape, np.float32),
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            >= 1.0
        )
        return corrected, valid


def slot_crop(image, valid, polygon):
    """None means unknown: the entire target polygon must have real source pixels."""
    import numpy as np
    from PIL import Image, ImageDraw

    from applications.camera_pv.pklot import contour_box, crop_slot

    image = rgb_array(image)
    height, width = image.shape[:2]
    polygon = tuple(tuple(round(v) for v in point) for point in polygon)
    if np.asarray(valid).shape != (height, width) or any(
        not 0 <= x < width or not 0 <= y < height for x, y in polygon
    ):
        return None
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    if not np.asarray(valid, dtype=bool)[np.asarray(mask) > 0].all():
        return None
    return crop_slot(Image.fromarray(image), contour_box(polygon), polygon, "polygon_mask")
