import asyncio
from prism.hardware_session import StopController,run_windows,MCPWindowAdapter
from prism.adaptive_session import SyntheticSource
from prism.scan_monitor import ScanMonitor
from prism.adaptive_frequency import FrequencyScheduler
import pytest

class Adapter:
    mode="mock"
    def __init__(self):
        self.source=SyntheticSource([100000])
        self.stop_calls=0
        self.attempts=0
    async def check(self): pass
    async def acquire(self,f):
        self.attempts+=1
        return self.source.acquire(f)
    async def stop(self):
        self.stop_calls+=1
        return {"mode":"mock","status":"MOCK_STOPPED","stop_latched":True,"output_off_confirmed":True}

async def identity(row): return row

def test_adaptive_boundary_stop(tmp_path):
    a=Adapter()
    d=asyncio.run(run_windows(a,identity,ScanMonitor([100000]),FrequencyScheduler([100000]),tmp_path/"scan"))
    assert d["action"]=="STOP_NUMERICAL_PASS"
    assert a.stop_calls==1 and a.attempts<120

def test_operator_and_failure_stop(tmp_path):
    a=Adapter()
    d=asyncio.run(run_windows(a,identity,ScanMonitor([100000]),FrequencyScheduler([100000]),tmp_path/"stop",stop_requested=lambda:True))
    assert d["action"]=="STOP_OPERATOR" and a.attempts==0 and a.stop_calls==1
    async def bad(row): raise RuntimeError("failure")
    a=Adapter()
    with pytest.raises(RuntimeError):
        asyncio.run(run_windows(a,bad,ScanMonitor([100000]),FrequencyScheduler([100000]),tmp_path/"error"))
    assert a.stop_calls==1

def test_stop_latch_and_mock_readback():
    async def run():
        a=Adapter();s=StopController(a)
        x=await s.stop();y=await s.stop()
        assert x==y and a.stop_calls==1 and x["output_off_confirmed"] is False
    asyncio.run(run())
    with pytest.raises(PermissionError):
        MCPWindowAdapter(None,root=".",clock_id="c",mode="live")
