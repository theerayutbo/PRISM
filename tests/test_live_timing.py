import numpy as np
import pytest
from prism.live_timing import bounded_pose

def fixtures():
    m={"mode":"live","timestamp_source":"host_command_and_poll_not_hardware_timestamp",
       "clock_id":"c","trigger":"AWG_PE","trigger_host_bracket_ns":[20000000,21000000],
       "sample_rate_hz":125e6,"samples_per_channel":4096}
    cfg={"validation_id":"synthetic-contract-test","clock_id":"c","calibration_id":"a","layout_id":"l",
         "pose_session_id":"s","adc_early_bound_ns":100000,"adc_late_bound_ns":100000,
         "camera_uncertainty_ns":100000,"camera_offset_ns":0,"max_frame_gap_ns":20000000,
         "max_window_ns":5000000,"max_reprojection_px":1.5,"max_speed_m_s":.01,
         "max_angular_speed_deg_s":1,"position_error_m":.0001,"orientation_error_deg":.1,
         "max_translation_m":.001,"max_angle_deg":1}
    poses=[{"schema_version":"1.0","clock_id":"c","calibration_id":"a","layout_id":"l",
        "session_id":"s","backend":"aruco_4x4_50","frame_id":"table","child_frame_id":"probe",
        "timestamp_source":"host_read_midpoint_not_exposure","timestamp_ns":t,
        "read_start_ns":t-1000,"read_end_ns":t+1000,"quality":{"reprojection_rms_px":.1},
        "T_table_probe":np.eye(4).tolist()} for t in [10000000,20000000,30000000]]
    return m,poses,cfg

def test_bounded_pose():
    m,p,c=fixtures()
    _,e=bounded_pose(m,p,c)
    assert not e["physical_accuracy_validated"]
    assert e["possible_window_ns"][0]<m["trigger_host_bracket_ns"][0]
    assert e["translation_bound_m"]<c["max_translation_m"]

def test_reject_uncertain_or_moving():
    m,p,c=fixtures()
    with pytest.raises(ValueError,match="wide"):
        bounded_pose(m,p,dict(c,max_window_ns=10))
    with pytest.raises(ValueError,match="motion"):
        bounded_pose(m,p,dict(c,max_speed_m_s=1))
    with pytest.raises(ValueError,match="coverage"):
        bounded_pose(m,p[1:],c)
