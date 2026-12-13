"""Conservative image evidence map; unconfirmed pixels never assert parkable space."""
from __future__ import annotations

from applications.camera_pv.segmentation import visible_union
from applications.camera_pv.segmentation_refinements import monitoring_masks

OUTSIDE = 0
UNKNOWN = 1
VEHICLE_EVIDENCE = 2
UNCONFIRMED = 3


def evidence_map(raw_masks, metadata, calibration):
    """Keep ALL predicted vehicle pixels despite instance duplicate suppression.

    Canopy unknown overrides predictions. This is a CPU reference, not a measured
    MCU buffer budget or a metric free-space/vehicle-footprint reconstruction.
    """
    import numpy as np

    known, unknown, _ = monitoring_masks(metadata, calibration)
    result = np.full(known.shape, OUTSIDE, dtype=np.uint8)
    occupied = visible_union(raw_masks, (metadata["width"], metadata["height"]))
    result[known] = UNCONFIRMED
    result[known & occupied] = VEHICLE_EVIDENCE
    result[unknown] = UNKNOWN
    return result
