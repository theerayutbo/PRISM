import numpy as np
import pytest
from prism.pose_join import associate, coil_transforms

def pose(t):
    a=np.eye(4); a[0,3]=t/1000
    return {"schema_version":"1.0","clock_id":"experiment","calibration_id":"mock","layout_id":"mock",
            "frame_id":"table","child_frame_id":"probe","backend":"mock","session_id":"session",
            "timestamp_ns":t,"read_start_ns":t-1,"read_end_ns":t+1,
            "quality":{"reprojection_rms_px":0},"T_table_probe":a.tolist()}

def capture(t):
    return {"capture_id":"c1","timestamp_ns":t,"clock_id":"experiment","mode":"mock"}

def join(c,**kwargs):
    return associate([c],[pose(10),pose(30)],clock_id="experiment",calibration_id="mock",
                     layout_id="mock",max_gap_ns=8,allow_mock=True,**kwargs)

def test_nearest():
    r=join(capture(14))[0]
    assert r["pose"]["timestamp_ns"]==10
    assert r["association"]["gap_ns"]==4
    assert not r["association"]["physical_validation_claimed"]

def test_rejection():
    with pytest.raises(ValueError): join(capture(20))
    with pytest.raises(ValueError): join(capture(3))
    with pytest.raises(ValueError): join(dict(capture(14),clock_id="other"))
    with pytest.raises(ValueError): join(capture(14),timing_uncertainty_ns=5)

def test_coil_offsets():
    a=np.eye(4); a[0,3]=.1
    b=np.eye(4); b[2,3]=.02
    tx,rx=coil_transforms(a,b,np.eye(4))
    assert np.allclose(tx[:3,3],[.1,0,.02])
    assert np.allclose(rx[:3,3],[.1,0,0])
