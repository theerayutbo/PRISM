from prism.scan_monitor import ScanMonitor
from prism.scan_dashboard import demo_rows

def test_demo_passes_all_frequencies():
    freqs=[100000,1000000,13560000]
    m=ScanMonitor(freqs)
    for row in demo_rows(freqs):
        m.ingest(row)
        if m.snapshot()["status"]=="NUMERICAL_PASS":
            break
    s=m.snapshot()
    assert s["status"]=="NUMERICAL_PASS"
    assert s["frequency_pass_count"]==3
    assert s["physical_accuracy_validated"] is False
    assert s["hardware_stop_commanded"] is False

def test_reject_bad_data_and_duplicates():
    m=ScanMonitor([100000])
    row=next(demo_rows([100000]))
    assert not m.ingest(dict(row,signal_ok=False))
    assert not m.ingest(row)
    assert m.snapshot()["accepted"]==0
    assert m.snapshot()["rejected"]==2
    assert m.snapshot()["status"]=="KEEP_SCANNING"

def test_one_direction_never_green():
    m=ScanMonitor([100000])
    for row in demo_rows([100000]):
        m.ingest(dict(row,design_row=[1,0,0,0,0,0]))
    assert m.snapshot()["status"]=="KEEP_SCANNING"
    assert m.snapshot()["frequencies"][0]["rank"]==1

def test_missing_frequency_never_green():
    m=ScanMonitor([100000,1000000])
    for row in demo_rows([100000]):
        m.ingest(row)
    assert m.snapshot()["status"]=="KEEP_SCANNING"

def test_group_overlap_rejected():
    m=ScanMonitor([100000])
    row=next(demo_rows([100000]))
    assert m.ingest(row)
    assert not m.ingest(dict(row,observation_id="other",role="fit"))
