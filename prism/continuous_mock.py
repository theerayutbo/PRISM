"""End-to-end concurrent mock MCP acquisition and offline fusion.

Runs two local MCP processes; never opens a camera or emits RF. The existing
instrument mock has identical air/sample signals, so green is not expected.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import uuid

from .experiment import read_tool_result
from .continuous_fusion import build_background, fuse_capture, read_poses
from .scan_monitor import ScanMonitor


async def run(config, output_dir, core_python, spatial_python):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    if config.get("mode")!="mock":
        raise ValueError("only mock integration is supported")
    root=Path(output_dir).resolve()
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    raw=root/"raw"; raw.mkdir()
    pose_dir=root/"poses"; pose_dir.mkdir()
    clock=uuid.uuid4().hex
    freqs=config["frequencies_hz"]
    windows=config.get("windows",24)
    if type(windows) is not int or not 1<=windows<=60:
        raise ValueError("mock windows must be 1–60")
    monitor=ScanMonitor(freqs)
    env=dict(os.environ)
    env.update(RP_MODE="mock",RP_ALLOW_TX="false",RP_ALLOW_RX="false",
               RP_ALLOW_SCPI="false",RP_INSTRUMENT_OUTPUT_DIR=str(raw),
               RP_INSTRUMENT_CLOCK_ID=clock)
    spatial_env=dict(os.environ)
    spatial_env.update(SPATIAL_MODE="mock",SPATIAL_ALLOW_CAMERA="false",
                       SPATIAL_OUTPUT_DIR=str(pose_dir),SPATIAL_CLOCK_ID=clock)
    core=StdioServerParameters(command=str(core_python),
        args=["-m","redpitayacore_mcp.instrument_server"],env=env)
    spatial=StdioServerParameters(command=str(spatial_python),
        args=["-m","spatial_tracking_mcp.server"],env=spatial_env)

    async def phase(rp,cam):
        sid=uuid.uuid4().hex
        pose_path=pose_dir/(sid+".jsonl")
        async def capture_pose():
            return read_tool_result(await cam.call_tool("spatial_capture",{
                "duration_s":min(30.,windows*.3+4),"fps_limit":25,
                "session_id":sid,"acknowledge_camera":False}))
        async def capture_adc():
            for _ in range(100):
                if pose_path.is_file() and pose_path.stat().st_size>0:
                    break
                await asyncio.sleep(.05)
            else:
                raise RuntimeError("pose stream did not start")
            return read_tool_result(await rp.call_tool("rp_scan_windows",{
                "frequencies_hz":freqs,"max_windows":windows,"interval_s":.12}))
        # TaskGroup keeps both calls inside their owning session lifetimes.
        async with asyncio.TaskGroup() as tasks:
            p=tasks.create_task(capture_pose())
            a=tasks.create_task(capture_adc())
        pp,aa=p.result(),a.result()
        if pp.get("mode")!="mock" or pp.get("clock_id")!=clock or aa.get("mode")!="mock" or aa.get("complete") is not True:
            raise RuntimeError("unexpected session result")
        if Path(pp["path"]).resolve()!=pose_path:
            raise RuntimeError("pose output path mismatch")
        paths=[]
        for record in aa["records"]:
            path=Path(record["path"]).resolve()
            if not path.is_relative_to(raw) or not path.is_file():
                raise RuntimeError("invalid capture path")
            paths.append(path)
        return paths,read_poses(pose_path)

    async with stdio_client(core) as (cr,cw), stdio_client(spatial) as (sr,sw):
        async with ClientSession(cr,cw) as rp, ClientSession(sr,sw) as cam:
            await rp.initialize()
            await cam.initialize()
            for client,tool in ((rp,"rp_acquisition_status"),(cam,"spatial_status")):
                status=read_tool_result(await client.call_tool(tool,{}))
                if status.get("mode")!="mock" or status.get("clock_id")!=clock:
                    raise RuntimeError("mock clock/mode mismatch")
            air,air_poses=await phase(rp,cam)
            sample,sample_poses=await phase(rp,cam)
    background,rejected=build_background(air,air_poses,config)
    (root/"background.json").write_text(json.dumps(background,indent=2,allow_nan=False))
    with (root/"observations.jsonl").open("x",encoding="utf8") as out:
        for path in sample:
            try:
                row=fuse_capture(path,sample_poses,background,config)
                out.write(json.dumps(row,allow_nan=False)+"\n")
                monitor.ingest(row)
            except (ValueError,KeyError,TypeError,OSError) as exc:
                rejected.append({"path":str(path),"reason":str(exc)})
                monitor.reject("fusion_quality")
    (root/"rejected.json").write_text(json.dumps(rejected,indent=2))
    state=monitor.snapshot()
    (root/"scan-state.json").write_text(json.dumps(state,indent=2,allow_nan=False))
    print(f"Mock integration: {state['status']}; accepted {state['accepted']}; rejected {state['rejected']}")
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--core-python",required=True)
    p.add_argument("--spatial-python",required=True)
    a=p.parse_args()
    asyncio.run(run(json.loads(Path(a.config).read_text()),a.output_dir,a.core_python,a.spatial_python))


if __name__=="__main__":
    main()
