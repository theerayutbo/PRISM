import json
import numpy as np
from prism.adaptive_session import SyntheticSource,run_session
from prism.scan_monitor import ScanMonitor
from prism.adaptive_frequency import FrequencyScheduler

def test_closed_loop_green(tmp_path):
    freqs=[100000,1000000,13560000]
    s=SyntheticSource(freqs)
    root=tmp_path/"scan"
    d=run_session(s,ScanMonitor(freqs),FrequencyScheduler(freqs),root)
    assert d["action"]=="STOP_NUMERICAL_PASS"
    assert s.closed
    report=json.loads((root/"tensor-report.json").read_text())
    assert len(report["spectrum"])==3
    assert not report["physical_accuracy_validated"]
    for r in report["spectrum"]:
        m=np.array(r["real"])+1j*np.array(r["imag"])
        assert np.allclose(m,m.T)
        assert r["quality"]["status"]=="NUMERICAL_PASS"

def test_budget_and_operator_stop(tmp_path):
    f=[100000]
    s=SyntheticSource(f,fault="rank")
    d=run_session(s,ScanMonitor(f),FrequencyScheduler(f,10),tmp_path/"bad")
    assert d["action"]=="STOP_BUDGET" and s.counts[f[0]]==10 and s.closed
    s=SyntheticSource(f)
    d=run_session(s,ScanMonitor(f),FrequencyScheduler(f),tmp_path/"stop",stop_requested=lambda:True)
    assert d["action"]=="STOP_OPERATOR" and s.counts[f[0]]==0 and s.closed
