"""Cross-process mock integration of the unified platform.

Real stdio MCP transport to two servers: Spatial-Tracking-MCP in mock mode (its own
code) and the PRISM mock waveform instrument. Air and sample phases, pose association,
reconstruction, stop latch. No RF, camera or board is touched.

  python -m prism.unified_integration --output-dir captures/unified-mcp \
      --spatial-python /path/to/python
"""
import argparse
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np

from .continuous_fusion import angle_deg, read_poses
from .experiment import read_tool_result
from .mock_waveform_server import mock_object
from .multisine import design
from .simulate import Bench, Front
from .spatial_adapter import associate_window, coverage
from .unified import Excitation, PoseCapture, compare, from_truth, ideal_calibration, process
from .unified_benchmark import FORWARD, INVERSE, PAIR, POSITION, object_prior
from .waveform_contracts import WaveformClient, stop_controller

FS = 125e6/128
METHODS = ("MS-MPT", "TD-MPT")


def excitation(method):
    if method == "MS-MPT":
        return Excitation(method, design(np.geomspace(2e3, 9e4, 8), sample_rate_hz=FS, samples=16384, seed=1)), 4
    return Excitation(method, {"current": "measured", "half_samples": 2048, "gates": (8e-6, 5e-4, 14), "holdoff_s": 3e-6,
                               "rx_pole_hz": 4e5, "width_s": 2e-4, "drive_v": 1.5, "sample_rate_hz": 125e6/64}), 24


BACKGROUND_TOLERANCE = (.01, 2.0)      # metres, degrees
MAX_AIR_AGE_NS = 60_000_000_000


def match_air(pose, window_ns, air, *, tolerance=BACKGROUND_TOLERANCE, max_age_ns=MAX_AIR_AGE_NS):
    """Nearest earlier air record inside explicit limits; its own pose is kept.

    The air pose is never overwritten. The engine is told the tolerance and reports the
    gap it used. Valid only where the background varies slowly, which the mock bench
    guarantees and a real bench has to demonstrate with a background map.
    """
    best = None
    for p, rec in air:
        end = rec.metadata["window_ns"][1]
        if end >= window_ns[0] or window_ns[0]-end > max_age_ns:
            continue
        d, a = float(np.linalg.norm(p[:3, 3]-pose[:3, 3])), angle_deg(p, pose)
        if d <= tolerance[0] and a <= tolerance[1] and (best is None or d < best[0]):
            best = (d, replace(rec.record, pose=p))
    if best is None:
        raise ValueError("no matched air background")
    return best


CHILD_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP", "SYSTEMROOT", "VIRTUAL_ENV", "PYTHONPATH",
             "PYTHONDONTWRITEBYTECODE", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")


def child_env(**forced):
    """Minimal environment for mock children: operator settings and secrets stay out."""
    env = {k: os.environ[k] for k in CHILD_ENV if k in os.environ}
    env.update(RP_MODE="mock", RP_ALLOW_TX="false", RP_ALLOW_RX="false", RP_ALLOW_SCPI="false", SPATIAL_MODE="mock",
               SPATIAL_ALLOW_CAMERA="false")
    env.update(forced)
    return env


async def run(output_dir, spatial_python, *, windows=14, interval_s=.35, methods=METHODS):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    raw, poses_dir = root/"raw", root/"poses"
    raw.mkdir()
    poses_dir.mkdir()
    clock = uuid.uuid4().hex
    env = child_env(PRISM_MOCK_OUTPUT_DIR=str(raw), PRISM_MOCK_CLOCK_ID=clock, PRISM_MOCK_POSE_DIR=str(poses_dir))
    spatial_env = child_env(SPATIAL_OUTPUT_DIR=str(poses_dir), SPATIAL_CLOCK_ID=clock)
    wave = StdioServerParameters(command=sys.executable, args=["-m", "prism.mock_waveform_server"], env=env)
    spatial = StdioServerParameters(command=str(spatial_python), args=["-m", "spatial_tracking_mcp.server"], env=spatial_env)
    report = {"schema": "prism.unified-integration/1.0", "synthetic_only": True, "physical_accuracy_validated": False,
              "clock_id": clock, "methods": {}}
    async with stdio_client(wave) as (wr, ww), stdio_client(spatial) as (sr, sw):
        async with ClientSession(wr, ww) as inst, ClientSession(sr, sw) as cam:
            await inst.initialize()
            await cam.initialize()
            status = read_tool_result(await cam.call_tool("spatial_status", {}))
            if status.get("mode") != "mock" or status.get("clock_id") != clock or status.get("camera_permission_enabled"):
                raise RuntimeError("spatial mock identity mismatch")
            client = WaveformClient(inst, root=raw, clock_id=clock)
            await client.check()

            async def phase(ex, periods, specimen):
                await inst.call_tool("mock_set_specimen", {"present": specimen})
                sid = uuid.uuid4().hex
                log = poses_dir/(sid+".jsonl")

                async def track():
                    length = min(30., 3.+windows*(interval_s+.5))
                    return read_tool_result(await cam.call_tool("spatial_capture", {
                        "session_id": sid, "duration_s": length, "fps_limit": 30, "acknowledge_camera": False}))

                async def acquire():
                    for _ in range(100):
                        if log.is_file() and log.stat().st_size > 0:
                            break
                        await asyncio.sleep(.05)
                    else:
                        raise RuntimeError("pose stream did not start")
                    out = []
                    for _ in range(windows):
                        out.append((await client.capture(ex, periods=periods))[0])
                        await asyncio.sleep(interval_s)
                    return out
                async with asyncio.TaskGroup() as group:
                    p = group.create_task(track())
                    a = group.create_task(acquire())
                if p.result().get("clock_id") != clock or Path(p.result()["path"]).resolve() != log:
                    raise RuntimeError("pose session identity mismatch")
                rows, kept, rejected = read_poses(log), [], []
                for rec in a.result():
                    try:
                        pose, proof = associate_window(rec.metadata["window_ns"], rows, clock_id=clock,
                                                       max_translation_m=.006, max_angle_deg=1.0, max_gap_ns=200_000_000)
                        kept.append((pose, rec, proof))
                    except ValueError as exc:
                        rejected.append(str(exc))
                return kept, rejected

            for m in methods:
                ex, periods = excitation(m)
                air, bad_air = await phase(ex, periods, False)
                sample, bad_sample = await phase(ex, periods, True)
                if not all(not r.metadata["specimen_present"] for _, r, _ in air) or not all(
                        r.metadata["specimen_present"] for _, r, _ in sample):
                    raise RuntimeError("specimen state mismatch")
                bank = [(p, r) for p, r, _ in air]
                scan, dist = [], []
                for pose, rec, _ in sample:
                    try:
                        d, b = match_air(pose, rec.metadata["window_ns"], bank)
                    except ValueError as exc:
                        bad_sample.append(str(exc))
                        continue
                    dist.append(d)
                    scan.append(PoseCapture(pose, replace(rec.record, pose=pose), b))
                report["methods"][m] = reconstruct(m, ex, scan, dist, bad_air+bad_sample)
            stop = await stop_controller(client).stop()
            before = len(list(raw.glob("*.npz")))
            denied = False
            try:
                await client.capture(excitation("MS-MPT")[0], periods=4)
            except RuntimeError:
                denied = True
            direct = read_tool_result(await inst.call_tool("capture_synchronised", {
                "waveform": _first_spec(), "periods": 4, "request_id": uuid.uuid4().hex}))
            report["stop"] = {**stop, "client_refuses_after_stop": denied,
                              "server_refuses_after_stop": direct.get("status") == "STOP_LATCHED",
                              "files_unchanged": len(list(raw.glob("*.npz"))) == before}
    (root/"unified-integration.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def _first_spec():
    from .waveform_contracts import waveform_specs
    return waveform_specs(excitation("MS-MPT")[0])[0]


def reconstruct(method, ex, scan, distances, rejected):
    out = {"accepted": len(scan), "rejected": len(rejected), "rejection_reasons": sorted(set(rejected))}
    if len(scan) < 7:
        return dict(out, status="INSUFFICIENT")
    out["background_distance_m"] = {"median": float(np.median(distances)), "max": float(np.max(distances))}
    out["coverage"] = coverage([c.pose for c in scan], INVERSE, POSITION)
    cal = None
    if method != "TD-MPT":
        b = Bench(FORWARD, Front(sample_rate_hz=FS, rx_bandwidth_hz=4e5), PAIR, (0.,))
        cal = ideal_calibration(b, ex.design.frequency_hz)
    r = process(scan, ex, INVERSE, position_m=POSITION, calibration=cal, dc_limit=0, saturation_v=.99, max_condition=1e4,
                background_tolerance=BACKGROUND_TOLERANCE, object_prior=object_prior("synthetic_anisotropic"))
    f = np.geomspace(3e3, 1.5e4, 10)
    from .unified import MPTResult, to_fd
    q = r.quality["identifiability"]
    out["identifiability"] = {"status": q["status"], "observable_rad_s": q["ranges"]["observable"],
                              "unobservable_slow_rad_s": q["ranges"]["unobservable_slow"],
                              "assumption": r.quality["assumption"]}
    try:
        m, ok = to_fd(r, f)
        why = None if ok.all() else "part of the requested axis is not identified"
    except ValueError as exc:
        why = str(exc)
    if why is not None and r.domain == "td":
        # Mock motion leaves residuals above noise, which widens the intervals. The pulse is
        # then judged on the decay it measured, not on a spectrum it cannot support.
        t = r.axis[r.axis < 1.5e-4]
        ref = mock_object().td(t)
        e = np.linalg.norm(r.tensors[:len(t)]-ref, axis=(1, 2))/np.linalg.norm(ref, axis=(1, 2))
        return dict(out, status="DECAY_ONLY", reason=why, condition=float(np.max(np.asarray(r.quality["condition"], float))),
                    median_relative_tensor_error=float(np.median(e)), current=r.calibration.get("current", "measured"),
                    note="no absolute spectrum reported; error is of the step-off decay")
    if why is not None:
        return dict(out, status="CONVERSION_REFUSED", reason=why)
    c = compare(MPTResult(r.method, "fd", f, m, None, "table"), from_truth(mock_object(), f), domain="fd")
    return dict(out, status="RECONSTRUCTED", condition=float(np.max(np.asarray(r.quality["condition"], float))),
                median_relative_tensor_error=c["median_relative_tensor_error"],
                current=r.calibration.get("current", "measured"),
                note="error is dominated by uncompensated mock motion between frames")


def check(report):
    """Software acceptance of the mock run."""
    for m, r in report["methods"].items():
        good = {"RECONSTRUCTED", "DECAY_ONLY"} if m == "TD-MPT" else {"RECONSTRUCTED"}
        if r["status"] not in good or r["accepted"] < 8 or r["coverage"]["rank"] != 6:
            raise AssertionError(f"{m}: insufficient usable data {r}")
        if not r["median_relative_tensor_error"] < .25:
            raise AssertionError(f"{m}: reconstruction failed {r['median_relative_tensor_error']}")
    s = report["stop"]
    if s["status"] != "MOCK_STOPPED" or s["output_off_confirmed"] or not (
            s["client_refuses_after_stop"] and s["server_refuses_after_stop"] and s["files_unchanged"]):
        raise AssertionError("stop latch failed")
    if report["physical_accuracy_validated"]:
        raise AssertionError("mock run must not claim physical accuracy")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--spatial-python", required=True)
    p.add_argument("--windows", type=int, default=14)
    a = p.parse_args()
    report = asyncio.run(run(a.output_dir, a.spatial_python, windows=a.windows))
    check(report)
    print(json.dumps({m: {k: r[k] for k in ("status", "accepted", "rejected", "median_relative_tensor_error")}
                      for m, r in report["methods"].items()}, indent=2))


if __name__ == "__main__":
    main()
