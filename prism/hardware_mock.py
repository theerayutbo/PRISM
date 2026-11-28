"""Run actual MCP mock transport with incremental fusion and adaptive stopping.

No RF or camera access. The air phase uses a bounded batch; the specimen
phase consumes pose frames while measuring one window per decision.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import uuid

from .continuous_fusion import build_background,read_poses
from .experiment import read_tool_result
from .hardware_session import MCPWindowAdapter,run_windows
from .stream_fusion import PoseLog,OnlineMockFusion
from .scan_monitor import ScanMonitor
from .adaptive_frequency import FrequencyScheduler


async def run(config,root,core_python,spatial_python):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    if config.get("mode")!="mock":
        raise PermissionError("live release gate closed")
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=False)
    raw=root/"raw";raw.mkdir()
    poses=root/"poses";poses.mkdir()
    clock=uuid.uuid4().hex
    freqs=config["frequencies_hz"]
    windows=config.get("windows",24)
    if type(windows) is not int or not 2<=windows<=60:
        raise ValueError("air windows must be 2–60")
    core_env=dict(os.environ,RP_MODE="mock",RP_ALLOW_TX="false",RP_ALLOW_RX="false",
        RP_ALLOW_SCPI="false",RP_INSTRUMENT_OUTPUT_DIR=str(raw),RP_INSTRUMENT_CLOCK_ID=clock)
    pose_env=dict(os.environ,SPATIAL_MODE="mock",SPATIAL_ALLOW_CAMERA="false",
        SPATIAL_OUTPUT_DIR=str(poses),SPATIAL_CLOCK_ID=clock)
    core=StdioServerParameters(command=str(core_python),args=["-m","redpitayacore_mcp.instrument_server"],env=core_env)
    spatial=StdioServerParameters(command=str(spatial_python),args=["-m","spatial_tracking_mcp.server"],env=pose_env)

    async def pose_call(client,sid,duration):
        return read_tool_result(await client.call_tool("spatial_capture",{"session_id":sid,
            "duration_s":duration,"fps_limit":25,"acknowledge_camera":False}))

    async def wait_pose(path):
        for _ in range(100):
            if path.is_file() and path.stat().st_size>0:return
            await asyncio.sleep(.05)
        raise RuntimeError("pose log failed to start")

    async with stdio_client(core) as (cr,cw), stdio_client(spatial) as (sr,sw):
        async with ClientSession(cr,cw) as rp,ClientSession(sr,sw) as cam:
            await rp.initialize();await cam.initialize()
            adapter=MCPWindowAdapter(rp,root=raw,clock_id=clock)
            await adapter.check()
            status=read_tool_result(await cam.call_tool("spatial_status",{}))
            if status.get("mode")!="mock" or status.get("clock_id")!=clock or status.get("camera_permission_enabled"):
                raise RuntimeError("spatial mock identity mismatch")
            try:
                air_id=uuid.uuid4().hex
                air_log=poses/(air_id+".jsonl")
                async def air_adc():
                    await wait_pose(air_log)
                    return await adapter.call("rp_scan_windows",{"frequencies_hz":freqs,
                        "max_windows":windows,"interval_s":.12})
                async with asyncio.TaskGroup() as group:
                    a=group.create_task(air_adc())
                    p=group.create_task(pose_call(cam,air_id,min(30.,windows*.3+4)))
                air=a.result()
                if air.get("complete") is not True or p.result().get("clock_id")!=clock or Path(p.result()["path"]).resolve()!=air_log:
                    raise RuntimeError("air scan incomplete")
                paths=[]
                for record in air["records"]:
                    path=Path(record["path"]).resolve()
                    if not path.is_relative_to(raw):raise RuntimeError("air path outside session")
                    paths.append(path)
                bank,rejected=build_background(paths,read_poses(air_log),config)
                (root/"background.json").write_text(json.dumps(bank,indent=2,allow_nan=False))
                (root/"air-rejected.json").write_text(json.dumps(rejected,indent=2))
                if not bank:raise RuntimeError("no eligible mock background")
                sid=uuid.uuid4().hex
                pose_path=poses/(sid+".jsonl")
                session=root/"session"
                async def measurement():
                    await wait_pose(pose_path)
                    return await run_windows(adapter,OnlineMockFusion(PoseLog(pose_path),bank,config),
                        ScanMonitor(freqs),FrequencyScheduler(freqs,12),session,
                        max_seconds=15,max_rejected=12,
                        stop_requested=lambda:(root/"STOP").exists())
                async with asyncio.TaskGroup() as group:
                    pose_result=group.create_task(pose_call(cam,sid,20.))
                    m=group.create_task(measurement())
                if pose_result.result().get("clock_id")!=clock or Path(pose_result.result()["path"]).resolve()!=pose_path:
                    raise RuntimeError("sample pose session identity mismatch")
                final=await adapter.call("rp_acquisition_status",{})
                if final.get("stop_latched") is not True or final.get("busy"):
                    raise RuntimeError("mock stop latch not confirmed")
                before=len(list(raw.glob("*.npz")))
                denied=await adapter.call("rp_scan_windows",{"frequencies_hz":[freqs[0]],"max_windows":1})
                if denied.get("complete") is not False or denied.get("status")!="STOP_LATCHED" or len(list(raw.glob("*.npz")))!=before:
                    raise RuntimeError("mock acquisition proceeded after stop")
                return m.result()
            finally:
                # If failure happens before run_windows owns stop, latch here.
                if not adapter.stopped:
                    from .hardware_session import StopController
                    await StopController(adapter).stop()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--core-python",required=True)
    p.add_argument("--spatial-python",required=True)
    a=p.parse_args()
    print(asyncio.run(run(json.loads(Path(a.config).read_text()),a.output_dir,a.core_python,a.spatial_python)))

if __name__=="__main__":main()
