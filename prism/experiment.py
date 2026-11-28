"""Operator-supervised fixed-pose experiment using RedPitayaCore MCP.

No direct instrument commands. The default forces mock mode. A live session
requires explicit CLI opt-in, external bench acceptance and per-sweep human
confirmation. Optical synchronization is intentionally not attempted here.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import uuid

from .measurement import process_file


def read_tool_result(response):
    if response.isError:
        raise RuntimeError("Instrument MCP call failed; inspect local logs and board state")
    data = getattr(response, "structuredContent", None)
    if data is None:
        blocks = [c.text for c in response.content if c.type == "text"]
        if len(blocks) != 1:
            raise RuntimeError("unexpected MCP response")
        data = json.loads(blocks[0])
    if not isinstance(data, dict):
        raise RuntimeError("expected MCP object")
    if set(data) == {"result"} and isinstance(data["result"], dict):
        data = data["result"]
    return data


def validate_plan(config, live):
    expected = "live" if live else "mock"
    if config.get("mode") != expected:
        raise ValueError("configuration mode must match CLI opt-in")
    for name in ("fixture_id", "specimen_id"):
        if not isinstance(config.get(name), str) or not config[name]:
            raise ValueError(f"missing {name}")
    if config.get("stationary_fixture_confirmed") is not True:
        raise ValueError("fixed fixture confirmation required")
    if live and not config.get("bench_validation_id"):
        raise ValueError("live requires independently qualified bench validation ID")
    freqs = config["frequencies_hz"]
    if not isinstance(freqs, list) or not 1 <= len(freqs) <= 32 or any(
        type(f) is not int or not 100 <= f <= 20_000_000 for f in freqs
    ) or len(set(freqs)) != len(freqs):
        raise ValueError("1 to 32 distinct frequencies, 100 Hz to 20 MHz")
    for key in ("sample_repeats", "air_repeats"):
        if type(config[key]) is not int or not 1 <= config[key] <= 10:
            raise ValueError("repeat counts must be 1–10")
    if not 0 < float(config["amplitude_vpk"]) <= 0.1:
        raise ValueError("invalid requested peak voltage")
    if any(config.get(k) not in {"LV","HV"} for k in ("gain1","gain2")):
        raise ValueError("input gains must be LV or HV")
    return expected


async def run_experiment(config, output_dir, core_python, *, live=False):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    mode = validate_plan(config, live)
    root = Path(output_dir).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    capture_root = root / "raw"
    capture_root.mkdir(mode=0o700)
    session_id = uuid.uuid4().hex
    env = dict(os.environ)
    env.update(RP_MODE=mode, RP_INSTRUMENT_OUTPUT_DIR=str(capture_root),
               RP_INSTRUMENT_CLOCK_ID=session_id)
    if not live:
        env.update(RP_ALLOW_SCPI="false", RP_ALLOW_TX="false", RP_ALLOW_RX="false")
    elif any(env.get(k) != "true" for k in ("RP_ALLOW_SCPI","RP_ALLOW_TX","RP_ALLOW_RX")):
        raise PermissionError("operator-local SCPI/RX/TX opt-in required")
    server = StdioServerParameters(command=str(core_python),
        args=["-m","redpitayacore_mcp.instrument_server"], env=env)
    manifest = {k:v for k,v in config.items() if k not in {
        "frequencies_hz","sample_repeats","air_repeats","amplitude_vpk","gain1","gain2"
    }}
    manifest.update(session_id=session_id,captures={k:[] for k in ("air_before","sample","air_after")})
    # Journal completed sweeps even if a later sweep fails or user aborts.
    with (root/"journal.jsonl").open("x",encoding="utf8") as journal:
        async with stdio_client(server) as (read,write):
            async with ClientSession(read,write) as client:
                await client.initialize()
                status=read_tool_result(await client.call_tool("rp_acquisition_status",{}))
                if status.get("mode")!=mode or status.get("clock_id")!=session_id:
                    raise RuntimeError("MCP mode or clock identity mismatch")
                plan=read_tool_result(await client.call_tool("rp_frequency_sweep_plan",{
                    "frequencies_hz":config["frequencies_hz"]}))
                (root/"plan.json").write_text(json.dumps(plan,indent=2))
                for role in ("air_before","sample","air_after"):
                    repeats=config["sample_repeats"] if role=="sample" else config["air_repeats"]
                    for repeat in range(repeats):
                        if live:
                            placement="Place specimen in fixed fixture" if role=="sample" else "Remove specimen; retain fixture"
                            print(f"{role}, repeat {repeat+1}: {placement}.")
                            print("Confirm exclusive SCPI ownership, qualified OUT1 load, input protection and gain.")
                            if input("Type CONFIRM to authorize this finite sweep: ").strip()!="CONFIRM":
                                raise RuntimeError("operator aborted before sweep")
                        result=read_tool_result(await client.call_tool("rp_frequency_sweep",{
                            "frequencies_hz":config["frequencies_hz"],
                            "amplitude_vpk":config["amplitude_vpk"],"units":"VOLTS",
                            "gain1":config["gain1"],"gain2":config["gain2"],
                            "acknowledge_exclusive_scope_and_inputs":live,
                            "acknowledge_rf_output":live}))
                        if result.get("complete") is not True:
                            raise RuntimeError("incomplete sweep")
                        records=result["records"]
                        if sorted(r["metadata"]["frequency_hz"] for r in records)!=sorted(config["frequencies_hz"]):
                            raise RuntimeError("sweep frequency coverage mismatch")
                        for record in records:
                            path=Path(record["path"]).resolve()
                            if not path.is_relative_to(capture_root) or not path.is_file():
                                raise RuntimeError("capture is not in the local session directory")
                            manifest["captures"][role].append(str(path.relative_to(root)))
                        journal.write(json.dumps({"role":role,"repeat":repeat+1,"result":result})+"\n")
                        journal.flush()
    path=root/"manifest.json"
    with path.open("x",encoding="utf8") as f:
        json.dump(manifest,f,indent=2,allow_nan=False)
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    run=sub.add_parser("capture")
    run.add_argument("--config",required=True)
    run.add_argument("--output-dir",required=True)
    run.add_argument("--core-python",default=sys.executable)
    run.add_argument("--live",action="store_true")
    process=sub.add_parser("process")
    process.add_argument("--manifest",required=True)
    process.add_argument("--output",required=True)
    args=parser.parse_args()
    if args.action=="capture":
        cfg=json.loads(Path(args.config).read_text())
        path=asyncio.run(run_experiment(cfg,args.output_dir,args.core_python,live=args.live))
        print(f"Completed capture manifest: {path}")
    else:
        data=process_file(args.manifest,args.output)
        print(f"Processed {len(data['spectrum'])} frequencies; MPT not computed")


if __name__=="__main__":
    main()
