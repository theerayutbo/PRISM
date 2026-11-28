"""Hardware-facing adaptive acquisition contracts and bounded commissioning loop.

The supplied MCP adapter is intentionally mock-only until real board release.
The loop owns scheduling and stop, independent of browser/LLM. Timeouts
bound client waits, NOT underlying RF, camera, or server execution.
"""
import asyncio
import json
from pathlib import Path
import time

from .acquisition import load_capture
from .adaptive_session import _atomic_json, tensor_report
from .experiment import read_tool_result


LIVE_CONTINUOUS_RELEASED = False  # change only after documented bench acceptance


class MCPWindowAdapter:
    def __init__(self, client, *, root, clock_id, mode="mock", timeout_s=15):
        if mode != "mock":
            raise PermissionError("Live continuous excitation not commissioned")
        if not 0 < timeout_s <= 60 or not clock_id:
            raise ValueError("invalid acquisition contract")
        self.client=client
        self.root=Path(root).resolve()
        self.clock_id=clock_id
        self.mode=mode
        self.timeout_s=timeout_s
        self.stopped=False

    async def call(self, tool, args):
        return read_tool_result(await asyncio.wait_for(
            self.client.call_tool(tool,args),timeout=self.timeout_s))

    async def check(self):
        status=await self.call("rp_acquisition_status",{})
        if (status.get("mode")!=self.mode or status.get("clock_id")!=self.clock_id
                or status.get("busy") or status.get("stop_latched")
                or status.get("allow_tx") or status.get("live_scpi_enabled")):
            raise RuntimeError("mock instrument identity or permissions mismatch")

    async def acquire(self,frequency_hz):
        if self.stopped:
            raise RuntimeError("stop is latched")
        result=await self.call("rp_scan_windows",{
            "frequencies_hz":[frequency_hz],"max_windows":1,"interval_s":.05})
        if result.get("mode")!=self.mode or result.get("complete") is not True or len(result.get("records",[]))!=1:
            raise RuntimeError("incomplete finite window")
        rec=result["records"][0]
        path=Path(rec["path"]).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise RuntimeError("capture path outside session")
        capture=load_capture(path)
        if (capture.metadata!=rec["metadata"] or capture.metadata.get("clock_id")!=self.clock_id
                or capture.metadata.get("frequency_hz")!=frequency_hz
                or capture.metadata.get("mode")!=self.mode):
            raise RuntimeError("capture identity mismatch")
        return path

    async def stop(self):
        self.stopped=True
        result=await self.call("rp_instrument_stop",{})
        if result.get("mode")!="mock" or result.get("stop_latched") is not True:
            raise RuntimeError("stop acknowledgement missing")
        return result


class LiveFiniteWindowAdapter(MCPWindowAdapter):
    """Prepared finite SCPI adapter. Not exposed to live execution in this release.

    A future hardware-qualified release must additionally validate the physical
    stop, timing, operator load and independent output watchdog. Evidence IDs
    are provenance, never a substitute for that acceptance.
    """
    def __init__(self, client, *, root, clock_id, profile, timeout_s=15):
        if not LIVE_CONTINUOUS_RELEASED:
            raise PermissionError("Live continuous release gate is closed")
        super().__init__(client,root=root,clock_id=clock_id,timeout_s=timeout_s)
        self.mode="live"
        self.profile=profile
        for key in ("bench_validation_id","timing_validation_id","independent_stop_validation_id"):
            if not isinstance(profile.get(key),str) or not profile[key]:
                raise ValueError("missing independent commissioning evidence")
        self.allowed=set(profile["qualified_frequencies_hz"])
        self.remaining_airtime=float(profile["max_total_burst_seconds"])
        self.amplitude=float(profile["amplitude_vpk"])
        if not self.allowed or not 0<self.remaining_airtime<=10 or not 0<self.amplitude<=.05:
            raise ValueError("invalid operator limits")
        if profile.get("operator_present") is not True or profile.get("exclusive_scpi_confirmed") is not True:
            raise PermissionError("operator and exclusive SCPI ownership required")
        self.ready=False

    async def check(self):
        status=await self.call("rp_acquisition_status",{})
        if (status.get("mode")!="live" or status.get("clock_id")!=self.clock_id
                or status.get("busy") or status.get("stop_latched")
                or not status.get("allow_tx") or not status.get("allow_rx")
                or not status.get("live_scpi_enabled")):
            raise RuntimeError("live instrument identity or permissions mismatch")
        self.ready=True

    async def acquire(self,frequency_hz):
        if not LIVE_CONTINUOUS_RELEASED or not self.ready or self.stopped or frequency_hz not in self.allowed:
            raise PermissionError("unqualified or stopped live acquisition")
        plan=await self.call("rp_frequency_sweep_plan",{"frequencies_hz":[frequency_hz]})
        steps=plan["steps"]
        if len(steps)!=1 or steps[0]["frequency_hz"]!=frequency_hz:
            raise RuntimeError("invalid finite burst plan")
        airtime=float(steps[0]["burst_duration_s"])
        if not 0<airtime<=self.remaining_airtime:
            raise ValueError("session burst airtime exhausted")
        # Reserve even if transport fails. Never retry automatically.
        self.remaining_airtime-=airtime
        result=await self.call("rp_frequency_sweep",{"frequencies_hz":[frequency_hz],
            "amplitude_vpk":self.amplitude,"units":"VOLTS","gain1":self.profile["gain1"],
            "gain2":self.profile["gain2"],"acknowledge_exclusive_scope_and_inputs":True,
            "acknowledge_rf_output":True})
        if result.get("complete") is not True or len(result.get("records",[]))!=1:
            raise RuntimeError("incomplete live capture")
        rec=result["records"][0]
        path=Path(rec["path"]).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise RuntimeError("live capture path outside session")
        c=load_capture(path)
        if (c.metadata!=rec["metadata"] or c.metadata.get("mode")!="live"
                or c.metadata.get("clock_id")!=self.clock_id
                or c.metadata.get("frequency_hz")!=frequency_hz):
            raise RuntimeError("live capture identity mismatch")
        return path

    async def stop(self):
        self.stopped=True
        if not LIVE_CONTINUOUS_RELEASED or not self.ready:
            raise PermissionError("live stop path not qualified or identity not checked")
        return await self.call("rp_instrument_stop",{"acknowledge_exclusive_scope_and_inputs":True})


class StopController:
    """Single owner: latch first, bounded request, never infer OFF from timeout."""
    def __init__(self, adapter):
        self.adapter=adapter
        self.latched=False
        self.evidence={"status":"NOT_REQUESTED","output_off_confirmed":False}

    async def stop(self):
        if self.latched:
            return self.evidence
        self.latched=True
        try:
            reply=await self.adapter.stop()
            if reply.get("stop_latched") is not True or reply.get("status") not in {"MOCK_STOPPED","SCPI_OFF_READBACK"}:
                raise RuntimeError("stop incomplete; physical inspection required")
            self.evidence={"status":reply["status"],"stop_latched":reply.get("stop_latched") is True,
                "output_off_confirmed":reply.get("mode")=="live" and reply.get("output_off_confirmed") is True
                    and reply.get("status")=="SCPI_OFF_READBACK",
                "physical_rf_absence_verified":False}
        except Exception as exc:
            self.evidence={"status":"STOP_UNCONFIRMED","output_off_confirmed":False,
                "physical_rf_absence_verified":False,"error_type":type(exc).__name__}
        return self.evidence


async def run_windows(adapter, fuse, monitor, scheduler, directory, *,
                      stop_requested=lambda:False, max_seconds=120, max_rejected=12,
                      fusion_timeout_s=5):
    """Run one finite window per scheduling decision; fuse before requesting next.

    fuse(path) is an async callback: return qualified observation or raise
    ValueError for a rejected window. Hardware source/pose release is separate.
    """
    if adapter.mode=="live":
        if not LIVE_CONTINUOUS_RELEASED or monitor.mode!="replay":
            raise PermissionError("live commissioning gate closed")
    elif adapter.mode!="mock" or monitor.mode!="mock":
        raise PermissionError("only mock commissioning enabled")
    if not 0<max_seconds<=300 or not 0<fusion_timeout_s<=30 or type(max_rejected) is not int or max_rejected<1:
        raise ValueError("invalid session budget")
    root=Path(directory)
    root.mkdir(parents=True,exist_ok=False)
    controller=StopController(adapter)
    start=time.monotonic()
    decision={"action":"STOP_ERROR","reason":"not_started"}
    try:
        await adapter.check()
        with (root/"observations.jsonl").open("x") as observations, (root/"attempts.jsonl").open("x") as journal:
            while True:
                if stop_requested():
                    decision={"action":"STOP_OPERATOR"};break
                if time.monotonic()-start>=max_seconds or monitor.rejected>=max_rejected:
                    decision={"action":"STOP_BUDGET","reason":"time_or_rejection_budget"};break
                decision=scheduler.recommend(monitor.snapshot())
                if decision["action"]!="MEASURE":break
                f=decision["frequency_hz"]
                scheduler.record_attempt(f)
                journal.write(json.dumps({"event":"attempt","frequency_hz":f})+"\n");journal.flush()
                path=await adapter.acquire(f)
                if stop_requested():
                    decision={"action":"STOP_OPERATOR"};break
                try:
                    row=await asyncio.wait_for(fuse(path),timeout=fusion_timeout_s)
                    if row.get("frequency_hz")!=f:
                        raise RuntimeError("fusion frequency mismatch")
                    observations.write(json.dumps(row,allow_nan=False)+"\n");observations.flush()
                    monitor.ingest(row)
                except (ValueError,TimeoutError) as exc:
                    monitor.reject("fusion_rejected")
                    journal.write(json.dumps({"event":"rejected","frequency_hz":f,"reason":str(exc)})+"\n");journal.flush()
                _atomic_json(root/"state.json",dict(monitor.snapshot(),terminal=False,
                    next_action=scheduler.recommend(monitor.snapshot()),attempts=scheduler.attempts))
    except BaseException:
        decision={"action":"STOP_ERROR","reason":"acquisition_or_processing_failure"}
        raise
    finally:
        evidence=await controller.stop()
        if evidence["status"]=="STOP_UNCONFIRMED" or (adapter.mode=="live" and not evidence["output_off_confirmed"]):
            decision={"action":"STOP_UNCONFIRMED","reason":"inspect_instrument"}
        _atomic_json(root/"state.json",dict(monitor.snapshot(),terminal=True,next_action=decision,
                    stop=evidence,attempts=scheduler.attempts))
        _atomic_json(root/"tensor-report.json",tensor_report(monitor,decision))
    return decision
