import json
import numpy as np
from prism.raw_mock_source import RawMockSource
from prism.adaptive_session import run_session
from prism.scan_monitor import ScanMonitor
from prism.adaptive_frequency import FrequencyScheduler

def test_raw_mock_path(tmp_path):
    f=[100000,1000000,13560000]
    root=tmp_path/"raw-scan"
    source=RawMockSource(f,root)
    decision=run_session(source,ScanMonitor(f),FrequencyScheduler(f,120),root)
    assert decision["action"]=="STOP_NUMERICAL_PASS"
    assert source.closed
    state=json.loads((root/"state.json").read_text())
    assert state["terminal"] and state["frequency_pass_count"]==3
    report=json.loads((root/"tensor-report.json").read_text())
    for r in report["spectrum"]:
        m=np.array(r["real"])+1j*np.array(r["imag"])
        truth=np.array([[2,.1,.2],[.1,3,.3],[.2,.3,4]])*1e-6*(1+.2j)*(1+.1*np.log10(r["frequency_hz"]/min(f)))
        assert np.linalg.norm(m-truth)/np.linalg.norm(truth)<.05
    assert len(list((root/"raw").glob("*.npz")))==2*sum(source.counts.values())
