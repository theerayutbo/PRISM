import json
import numpy as np
import pytest
from prism.physics import MU0
from prism.spatial_mpt import _field_row, invert_scan, stationary_pose

def pose_record(t,i):
    return {"schema_version":"1.0","frame_id":"table","child_frame_id":"probe",
            "calibration_id":"mock","layout_id":"mock","backend":"mock","clock_id":"clock",
            "session_id":"s","timestamp_ns":i,"quality":{"reprojection_rms_px":.1},
            "T_table_probe":t.tolist()}

def test_pose_movement():
    t=np.eye(4); u=t.copy(); u[0,3]=.003
    with pytest.raises(ValueError,match="moved"):
        stationary_pose([pose_record(t,0),pose_record(t,1),pose_record(u,2)],mode="mock",
                        calibration_id="mock",layout_id="mock",max_translation_m=.0005,
                        max_angle_deg=1,max_reprojection_px=1.5)

def test_synthetic_end_to_end(tmp_path):
    cfg={"mode":"mock","specimen_id":"s","fixture_id":"f","emi_calibration_id":"c",
         "spatial_calibration_id":"mock","layout_id":"mock",
         "stationary_acquisition_confirmed":True,
         "pose_quality":{"max_translation_m":.0005,"max_angle_deg":1,"max_reprojection_px":1.5},
         "T_probe_tx":np.eye(4).tolist(),"T_probe_rx":np.eye(4).tolist(),
         "tx_loop":{"radius_m":.01},"rx_loop":{"radius_m":.01},
         "specimen_center_table_m":[0,0,0],
         "tensor_calibration_by_hz":{"1000000":{"complex_factor":[1,0],"component_noise_ohm":1e-8}},
         "poses":[]}
    m=np.array([2,3,4,.1,.2,.3])*1e-6*(1+.1j)
    rng=np.random.default_rng(17)
    for i in range(16):
        t=np.eye(4)
        t[:3,3]=rng.uniform(-.04,.04,3)
        t[2,3]=.05
        a=_field_row(t,cfg)
        z=-2j*np.pi*1e6*MU0*(a@m)
        sp={"mode":"mock","specimen_id":"s","fixture_id":"f","calibration_id":"c",
            "session_id":str(i),"spectrum":[{"frequency_hz":1000000,"units":"ohm","response":[z.real,z.imag]}]}
        (tmp_path/f"s{i}.json").write_text(json.dumps(sp))
        (tmp_path/f"p{i}.jsonl").write_text("\n".join(json.dumps(pose_record(t,j)) for j in range(3)))
        cfg["poses"].append({"pose_id":str(i),"spectrum":f"s{i}.json","pose_log":f"p{i}.jsonl",
                             "fixed_during_air_and_sample_confirmed":True})
    r=invert_scan(cfg,base_dir=tmp_path)["spectrum"][0]
    assert r["quality"]["status"]=="INVERSION_CONSISTENT"
    assert np.allclose(np.diag(np.array(r["real"])+1j*np.array(r["imag"])),m[:3])
    assert r["reference"]["status"]=="REFERENCE_UNAVAILABLE"
