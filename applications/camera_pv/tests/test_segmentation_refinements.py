import numpy as np
import pytest

from applications.camera_pv.segmentation import SegmentationSpec, VehicleMask
from applications.camera_pv.segmentation_refinements import monitoring_masks, refine
from applications.camera_pv.segmentation_visibility import (
    OUTSIDE,
    UNCONFIRMED,
    UNKNOWN,
    VEHICLE_EVIDENCE,
    evidence_map,
)


def item(box, call, score=0.9, seam=False):
    x,y,r,b=box
    return VehicleMask("car",score,box,np.ones((b-y,r-x),dtype=bool),call,seam)


def test_whole_mask_suppression_keeps_neighboring_objects_and_removes_seam_duplicate():
    raw=[item((2,2,12,12),0),item((13,2,23,12),0),
         item((2,2,8,12),1,score=0.99,seam=True)]
    pred=refine(raw,np.ones((30,30),dtype=bool),SegmentationSpec(),"whole_mask_nms")
    assert len(pred)==2
    assert [p.box for p in pred]==[(2,2,12,12),(13,2,23,12)]


def test_suppression_does_not_union_distinct_silhouettes():
    raw=[item((2,2,12,12),0),item((4,2,14,12),1,score=0.8)]
    pred=refine(raw,np.ones((30,30),dtype=bool),SegmentationSpec(),"whole_mask_nms")
    assert len(pred)==1 and pred[0].box==raw[0].box
    assert pred[0].mask.sum()==100


def test_unknown_overrides_raw_detections_and_unconfirmed_never_means_free():
    meta={"width":30,"height":30,"annotationsRectangle":[0,0,30,30]}
    calibration={"parking":[[0,0],[20,0],[20,20],[0,20]],
                 "unknown":[[[0,0],[5,0],[5,5],[0,5]]]}
    result=evidence_map([item((0,0,10,10),0)],meta,calibration)
    assert result[2,2]==UNKNOWN
    assert result[8,8]==VEHICLE_EVIDENCE
    assert result[15,15]==UNCONFIRMED
    assert result[25,25]==OUTSIDE
    assert result.dtype==np.uint8


def test_evidence_map_keeps_pixels_dropped_from_instance_representatives():
    meta={"width":30,"height":30,"annotationsRectangle":[0,0,30,30]}
    calibration={"parking":[[0,0],[30,0],[30,30],[0,30]],"unknown":[]}
    raw=[item((2,2,12,12),0),item((4,2,14,12),1,score=0.8)]
    assert evidence_map(raw,meta,calibration)[5,13]==VEHICLE_EVIDENCE


def test_calibration_rejects_points_outside_image():
    with pytest.raises(ValueError):
        monitoring_masks({"width":30,"height":30,"annotationsRectangle":[0,0,30,30]},
                         {"parking":[[0,0],[40,0],[0,30]],"unknown":[]})
