import json
import numpy as np
import pytest
from prism.acquisition import load_capture,estimate_ratio
from prism.measurement import process_manifest
from prism.experiment import validate_plan

def write_capture(path,*,capture_id,timestamp,ratio,frequency=1000000,mode="mock",gain="LV"):
    fs=125e6/4
    t=np.arange(4096)/fs
    carrier=np.exp(2j*np.pi*frequency*t)
    m={"schema_version":"1.0","capture_id":capture_id,"sweep_id":capture_id,
       "clock_id":"clock","mode":mode,"units":"VOLTS","gain1":gain,"gain2":"LV",
       "samples_per_channel":4096,"frequency_hz":frequency,"sample_rate_hz":fs,
       "decimation":4,"completed_host_ns":timestamp,"requested_amplitude_vpk":.01,
       "averaging":True,"burst_cycles":300}
    np.savez_compressed(path,in1=np.real(.01*ratio*carrier),in2=np.real(.01*carrier),
                       metadata=json.dumps(m))

def setup_manifest(tmp_path):
    records={}
    for role,ratios in {"air_before":[.1+.1j],"sample":[.3+.05j,.3+.05j],"air_after":[.1+.1j]}.items():
        records[role]=[]
        for i,z in enumerate(ratios):
            path=tmp_path/f"{role}-{i}.npz"
            write_capture(path,capture_id=path.stem,timestamp=len(list(tmp_path.glob("*.npz")))+1,ratio=z)
            records[role].append(path.name)
    return {"mode":"mock","session_id":"s","fixture_id":"fixture","specimen_id":"metal",
            "stationary_fixture_confirmed":True,"captures":records,"max_air_drift_ratio":.01,
            "quality":{"input1_limit_v":.5,"input2_limit_v":.5}}

def test_voltage_ratio_and_calibration(tmp_path):
    m=setup_manifest(tmp_path)
    result=process_manifest(m,base_dir=tmp_path)
    r=result["spectrum"][0]
    assert r["units"]=="dimensionless_voltage_ratio"
    assert complex(*r["response"])==pytest.approx(.2-.05j)
    assert r["repeat_complex_rms"]==pytest.approx(0,abs=1e-10)
    assert not result["mpt_computed"]
    m["calibration"]={"calibration_id":"cal","fixture_id":"fixture","mode":"mock",
                      "provenance":"synthetic test","phasor":"exp(+jwt)",
                      "frequencies_hz":{"1000000":{"reference_v_per_a":[2,0],"rx_correction":[0,1]}}}
    r=process_manifest(m,base_dir=tmp_path)["spectrum"][0]
    assert r["units"]=="ohm"
    assert complex(*r["response"])==pytest.approx(.1+.4j)

def test_mismatched_background(tmp_path):
    m=setup_manifest(tmp_path)
    write_capture(tmp_path/m["captures"]["air_after"][0],capture_id="air-new",timestamp=10,ratio=.5)
    with pytest.raises(ValueError,match="drift"):
        process_manifest(m,base_dir=tmp_path)
    write_capture(tmp_path/m["captures"]["air_after"][0],capture_id="air-new",timestamp=10,ratio=.1+.1j,gain="HV")
    with pytest.raises(ValueError,match="settings"):
        process_manifest(m,base_dir=tmp_path)

def test_invalid_capture(tmp_path):
    p=tmp_path/"one.npz"
    write_capture(p,capture_id="a",timestamp=1,ratio=.5)
    c=load_capture(p)
    assert not c.in1.flags.writeable
    with pytest.raises(ValueError,match="headroom"):
        estimate_ratio(c,input1_limit_v=.001,input2_limit_v=.5)
    with pytest.raises(ValueError,match="reference"):
        estimate_ratio(c,input1_limit_v=.5,input2_limit_v=.5,min_reference_vpk=.02)

def test_plan_rejects_live_without_evidence():
    with pytest.raises(ValueError):
        validate_plan({"mode":"live","fixture_id":"f","specimen_id":"s",
                       "stationary_fixture_confirmed":True},True)
