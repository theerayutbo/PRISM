import json
import numpy as np
import pytest
from prism.live_replay import air_entry,fuse_recorded
from prism.live_timing import bounded_pose
from prism.continuous_fusion import settings_key
from prism.physics import MU0


def test_recorded_live_fusion_contract(tmp_path):
    f=1000000
    fs=125e6/4
    n=4096
    t=np.arange(n)/fs
    pose=np.eye(4);pose[2,3]=.04
    def make(role,base,ratio):
        meta={"schema_version":"1.0","capture_id":role,"sweep_id":role,
              "clock_id":"clock","mode":"live","units":"VOLTS","gain1":"LV","gain2":"LV",
              "frequency_hz":f,"sample_rate_hz":fs,"decimation":4,"samples_per_channel":n,
              "requested_amplitude_vpk":.01,"averaging":True,"burst_cycles":300,
              "trigger":"AWG_PE","timestamp_source":"host_command_and_poll_not_hardware_timestamp",
              "trigger_host_bracket_ns":[base+20000000,base+21000000],
              "completed_host_ns":base+22000000}
        path=tmp_path/(role+".npz")
        tone=.02*np.exp(2j*np.pi*f*t)
        np.savez_compressed(path,in1=np.real(ratio*tone),in2=tone.real,metadata=json.dumps(meta))
        poses=[{"schema_version":"1.0","clock_id":"clock","calibration_id":"cam",
                "layout_id":"layout","session_id":role,"backend":"aruco_4x4_50",
                "frame_id":"table","child_frame_id":"probe",
                "timestamp_source":"host_read_midpoint_not_exposure",
                "timestamp_ns":base+i,"read_start_ns":base+i-1,"read_end_ns":base+i+1,
                "quality":{"reprojection_rms_px":.1},"T_table_probe":pose.tolist()}
                for i in (10000000,20000000,30000000)]
        timing={"validation_id":"synthetic-test","clock_id":"clock","calibration_id":"cam",
                "layout_id":"layout","pose_session_id":role,"adc_early_bound_ns":100000,
                "adc_late_bound_ns":100000,"camera_uncertainty_ns":100000,"camera_offset_ns":0,
                "max_frame_gap_ns":20000000,"max_window_ns":5000000,"max_reprojection_px":1.5,
                "max_speed_m_s":.001,"max_angular_speed_deg_s":1,"position_error_m":.00001,
                "orientation_error_deg":.01,"max_translation_m":.001,"max_angle_deg":1}
        return path,poses,timing,meta
    a,ap,at,_=make("air",0,.1+.02j)
    s,sp,st,meta=make("sample",100000000,.2+.04j)
    config={k:"synthetic-test" for k in ("fixture_id","bench_validation_id","spatial_validation_id",
        "field_model_validation_id","dipole_domain_validation_id","calibration_id","background_validation_id")}
    config.update(mode="recorded_live",signal_quality={"input1_limit_v":.5,"input2_limit_v":.5},
        background_limits={"max_distance_m":.001,"max_angle_deg":1,"max_age_ns":200000000},
        geometry={"T_probe_tx":np.eye(4).tolist(),"T_probe_rx":np.eye(4).tolist(),
                  "tx_loop":{"radius_m":.01},"rx_loop":{"radius_m":.01},"specimen_center_table_m":[0,0,0]},
        spatial_bin_m=.001,calibration_by_hz={str(f):{"calibration_id":"synthetic-test",
        "phasor":"exp(+jwt)","settings":list(settings_key(meta)),"provenance":"synthetic-test",
        "reference_v_per_a":[1,0],"rx_correction":[1,0],"complex_factor":[1,0],"component_noise_ohm":1e-6}})
    bank=[air_entry(a,ap,config,at)]
    row=fuse_recorded(s,sp,bank,config,st)
    assert row["mode"]=="replay"
    assert row["provenance"]["physical_accuracy_validated"] is False
    assert complex(*row["observation"])==pytest.approx((.1+.02j)/(-2j*np.pi*f*MU0))
    with pytest.raises(ValueError,match="matching air"):
        fuse_recorded(s,sp,[],config,st)
    with pytest.raises(ValueError,match="evidence"):
        fuse_recorded(s,sp,bank,dict(config,bench_validation_id=""),st)
