"""Bounded forward/backward static-landmark tracking; no learned model required."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from applications.camera_pv.alignment import (
    AlignmentResult,
    rgb_array,
    static_mask,
    transform_points,
)
from edge_ai.utils.serialization import positive, validate_types


@dataclass(frozen=True)
class LandmarkSpec:
    seed: int = 7
    features: int = 256
    quality: float = 0.01
    min_distance: int = 6
    window: int = 25
    pyramid_levels: int = 1
    iterations: int = 40
    epsilon: float = 0.01
    forward_backward_pixels: float = 1.0
    min_matches: int = 16
    min_inliers: int = 12
    min_inlier_fraction: float = 0.6
    ransac_pixels: float = 2.0
    max_median_error_pixels: float = 1.0
    min_span_x: float = 0.4
    min_span_y: float = 0.25
    min_regions: int = 3
    mask_margin: int = 10
    max_angle_degrees: float = 3.0
    max_scale_change: float = 0.02
    max_corner_motion_pixels: float = 60.0
    min_static_correlation: float = 0.55
    min_static_overlap: float = 0.85
    normalization_sigma: float = 7.0
    normalization_scale: float = 32.0
    normalization_floor: float = 8.0

    def __post_init__(self):
        validate_types(self)
        for key in self.__dataclass_fields__:
            positive(getattr(self, key), key, zero=key == "seed")
        if not (12 <= self.min_inliers <= self.min_matches <= self.features <= 1000):
            raise ValueError("invalid landmark support counts")
        if not 0 < self.quality <= 1:
            raise ValueError("corner quality must be in(0,1]")
        if any(
            not 0 < getattr(self, k) <= 1
            for k in (
                "min_inlier_fraction",
                "min_span_x",
                "min_span_y",
                "min_static_correlation",
                "min_static_overlap",
            )
        ):
            raise ValueError("invalid normalized support gate")
        if (
            self.window % 2 != 1
            or not 9 <= self.window <= 41
            or not 1 <= self.pyramid_levels <= 4
            or self.iterations > 100
            or self.forward_backward_pixels > 2
            or self.min_regions < 3
            or self.max_angle_degrees > 5
            or self.max_scale_change > 0.05
            or self.max_corner_motion_pixels > 80
            or self.normalization_sigma > 15
        ):
            raise ValueError("landmark alignment exceeds bounded scope")


class LandmarkAligner:
    def __init__(self, reference, polygons, parking_polygons, spec: LandmarkSpec):
        import cv2
        import numpy as np

        self.spec = spec
        self.reference = rgb_array(reference).copy()
        self.height, self.width = self.reference.shape[:2]
        self.mask = static_mask(
            (self.width, self.height), polygons, parking_polygons, spec.mask_margin
        )
        if np.count_nonzero(self.mask) < 1000:
            raise ValueError("nontrivial eroded static landmarks required")
        self.labels = np.zeros(self.mask.shape, np.uint8)
        for i, poly in enumerate(polygons):
            cv2.fillPoly(self.labels, [np.asarray(poly, np.int32)], i + 1)
        self.labels[self.mask == 0] = 0
        self.gray = self.enhance(self.reference)
        self.points = cv2.goodFeaturesToTrack(
            self.gray, spec.features, spec.quality, spec.min_distance, mask=self.mask, blockSize=7
        )
        self.points = np.zeros((0, 1, 2), np.float32) if self.points is None else self.points
        xy = np.rint(self.points.reshape(-1, 2)).astype(int)
        self.regions = self.labels[xy[:, 1], xy[:, 0]] if len(xy) else np.zeros(0, np.uint8)
        self.last = {}

    def enhance(self, pixels):
        import cv2
        import numpy as np

        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mean = cv2.GaussianBlur(gray, (0, 0), self.spec.normalization_sigma)
        second = cv2.GaussianBlur(gray * gray, (0, 0), self.spec.normalization_sigma)
        deviation = np.sqrt(np.maximum(second - mean * mean, self.spec.normalization_floor**2))
        return np.clip(
            np.floor(128 + self.spec.normalization_scale * (gray - mean) / deviation + 0.5), 0, 255
        ).astype(np.uint8)

    def estimate(self, current) -> AlignmentResult:
        import cv2
        import numpy as np

        image = rgb_array(current)
        self.last = {"reference_features": len(self.points)}
        if image.shape != self.reference.shape:
            return AlignmentResult(False, "image_size_changed", None)
        if len(self.points) < self.spec.min_matches:
            return AlignmentResult(False, "insufficient_reference_landmarks", None)
        gray = self.enhance(image)
        options = dict(
            winSize=(self.spec.window,) * 2,
            maxLevel=self.spec.pyramid_levels,
            criteria=(
                cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                self.spec.iterations,
                self.spec.epsilon,
            ),
        )
        target, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **options)
        if target is None:
            return AlignmentResult(False, "tracking_failed", None)
        backward, status_back, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.gray, target, None, **options
        )
        if backward is None:
            return AlignmentResult(False, "backward_tracking_failed", None)
        p0, p1, back = self.points.reshape(-1, 2), target.reshape(-1, 2), backward.reshape(-1, 2)
        fb = np.linalg.norm(back - p0, axis=1)
        keep = (status.ravel() > 0) & (status_back.ravel() > 0)
        keep &= np.isfinite(p1).all(axis=1) & np.isfinite(back).all(axis=1)
        keep &= (
            (p1[:, 0] >= 0) & (p1[:, 0] < self.width) & (p1[:, 1] >= 0) & (p1[:, 1] < self.height)
        )
        keep &= fb <= self.spec.forward_backward_pixels
        source, target, regions = p0[keep], p1[keep], self.regions[keep]
        n = len(source)
        self.last.update(
            forward_backward_survivors=n,
            source_points=source.tolist(),
            target_points=target.tolist(),
            region_ids=regions.tolist(),
        )
        if n < self.spec.min_matches:
            return AlignmentResult(False, "insufficient_tracks", None, n)
        cv2.setRNGSeed(self.spec.seed)
        matrix, flags = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.spec.ransac_pixels,
            maxIters=2000,
            confidence=0.999,
            refineIters=10,
        )
        if matrix is None or not np.isfinite(matrix).all():
            return AlignmentResult(False, "estimation_failed", None, n)
        inliers = flags.ravel().astype(bool)
        count = int(inliers.sum())
        self.last["inlier_mask"] = inliers.tolist()
        if count < self.spec.min_inliers or count / n < self.spec.min_inlier_fraction:
            return AlignmentResult(False, "insufficient_inliers", None, n, count)
        residual = float(
            np.median(
                np.linalg.norm(transform_points(source[inliers], matrix) - target[inliers], axis=1)
            )
        )
        span = np.ptp(source[inliers], axis=0) / [self.width, self.height]
        supported = [k for k, v in Counter(regions[inliers].tolist()).items() if v >= 3]
        corners = np.float64(
            [[0, 0], [self.width - 1, 0], [self.width - 1, self.height - 1], [0, self.height - 1]]
        )
        scale = float(np.linalg.norm(matrix[:, 0]))
        angle = abs(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
        motion = float(np.linalg.norm(transform_points(corners, matrix) - corners, axis=1).max())
        reason = None
        if residual > self.spec.max_median_error_pixels:
            reason = "reprojection_error"
        elif span[0] < self.spec.min_span_x or span[1] < self.spec.min_span_y:
            reason = "localized_features"
        elif len(supported) < self.spec.min_regions:
            reason = "insufficient_regions"
        elif (
            angle > self.spec.max_angle_degrees
            or abs(scale - 1) > self.spec.max_scale_change
            or motion > self.spec.max_corner_motion_pixels
        ):
            reason = "motion_out_of_scope"
        if reason:
            return AlignmentResult(False, reason, None, n, count, residual)
        warped = cv2.warpAffine(
            gray, matrix, (self.width, self.height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )
        valid = (
            cv2.warpAffine(
                np.ones(gray.shape, np.float32),
                matrix,
                (self.width, self.height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            >= 1
        )
        overlap = float(((self.mask > 0) & valid).sum() / (self.mask > 0).sum())
        correlations = {}
        for region in supported:
            selected = (self.labels == region) & valid
            a, b = self.gray[selected].astype(np.float64), warped[selected].astype(np.float64)
            a -= a.mean()
            b -= b.mean()
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            correlations[str(region)] = float(np.dot(a, b) / denom) if denom else 0.0
        good = [v for v in correlations.values() if v >= self.spec.min_static_correlation]
        corr = float(np.median(list(correlations.values())))
        self.last.update(
            region_correlations=correlations,
            supported_regions=supported,
            well_correlated_regions=len(good),
        )
        if overlap < self.spec.min_static_overlap:
            reason = "insufficient_static_overlap"
        elif len(good) < self.spec.min_regions:
            reason = "static_appearance_mismatch"
        return AlignmentResult(
            not reason,
            reason or "accepted",
            tuple(tuple(float(x) for x in row) for row in matrix) if not reason else None,
            n,
            count,
            residual,
            corr,
            overlap,
        )

    def rectify(self, current, result):
        import cv2
        import numpy as np

        image = rgb_array(current)
        if not result.accepted or result.reference_to_current is None:
            raise ValueError("unknown alignment cannot produce classified crops")
        if image.shape != self.reference.shape:
            raise ValueError("image dimensions differ from reference")
        matrix = np.asarray(result.reference_to_current, np.float64)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        corrected = cv2.warpAffine(image, matrix, (self.width, self.height), flags=flags)
        valid = (
            cv2.warpAffine(
                np.ones(self.gray.shape, np.float32), matrix, (self.width, self.height), flags=flags
            )
            >= 1
        )
        return corrected, valid
