import numpy as np
import pytest
from prism.continuous_fusion import window_pose, background_at, settings_key

def pose(ts,x=0.):
    t=np.eye(4);t[0,3]=x
    return {"clock_id":"c","backend":"mock","calibration_id":"mock","layout_id":"mock",
            "schema_version":"1.0","frame_id":"table","child_frame_id":"probe",
            "session_id":"p","timestamp_ns":ts,"read_start_ns":ts-1,"read_end_ns":ts+1,
            "quality":{"reprojection_rms_px":0},"T_table_probe":t.tolist()}

def meta():
    return {"mode":"mock","clock_id":"c","timestamp_source":"synthetic_host_window_not_adc",
            "synthetic_start_ns":12,"synthetic_end_ns":18,"frequency_hz":1000000,
            "sample_rate_hz":125000000,"decimation":1,"units":"VOLTS","gain1":"LV","gain2":"LV",
            "requested_amplitude_vpk":.01,"averaging":True,"burst_cycles":100}

def test_bracket_and_motion():
    lim={"max_frame_gap_ns":20,"max_translation_m":.001,"max_angle_deg":1,
         "max_reprojection_px":1.5}
    t,p=window_pose(meta(),[pose(10),pose(20)],**lim)
    assert p["bracket_ns"]==[10,20]
    with pytest.raises(ValueError,match="motion"):
        window_pose(meta(),[pose(10),pose(20,.002)],**lim)
    with pytest.raises(ValueError,match="bracketed"):
        window_pose(meta(),[pose(13),pose(20)],**lim)
    with pytest.raises(ValueError,match="hardware"):
        window_pose(dict(meta(),mode="live"),[pose(10),pose(20)],**lim)

def test_background_match():
    m=meta()
    entry={"mode":"mock","clock_id":"c","settings":list(settings_key(m)),
           "timestamp_ns":11,"T_table_probe":np.eye(4).tolist(),"ratio":[.1,.2],"capture_id":"air"}
    limits={"max_distance_m":.001,"max_angle_deg":1,"max_age_ns":100}
    assert background_at(np.eye(4),m,[entry],**limits)==(.1+.2j,"air")
    p=np.eye(4);p[0,3]=.002
    with pytest.raises(ValueError,match="no matched"):
        background_at(p,m,[entry],**limits)
    with pytest.raises(ValueError,match="no matched"):
        background_at(np.eye(4),dict(m,gain1="HV"),[entry],**limits)
