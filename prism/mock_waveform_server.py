"""Mock MCP instrument for the waveform contract. Synthetic physics only.

Runs in its own process over stdio, so PRISM's transport, schemas and failure paths are
exercised for real. It opens no network socket or device. The simulated probe position
is read from a Spatial-Tracking-MCP mock pose log, standing in for nature.
"""
import json
import os
from pathlib import Path
import threading
import time
import uuid

import numpy as np

from .analytic import synthetic_object
from .simulate import Bench, Front, bipolar_pulse_current
from .unified_benchmark import FORWARD, PAIR, POSITION
from .waveform_contracts import (SCHEMA, WAVEFORM_TYPES, check_spec, commanded_pulse_current, samples_of, save_record,
                                 waveform_hash)

MAX_VPK = {"sine": 1.0, "multisine": 1.0, "chirp": 1.0, "bipolar_pulse": 5.0}


def mock_object():
    """Synthetic specimen used by the mock instrument and by the integration check."""
    rotation = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
    return synthetic_object(scale_m=.008, conductivity_s_m=2e7, rotation=rotation).fd


class MockInstrument:
    def __init__(self, root, clock_id, *, pose_dir=None, seed=0):
        self.root, self.clock = Path(root), clock_id
        self.pose_dir = None if pose_dir is None else Path(pose_dir)
        self.rng = np.random.default_rng(seed)
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.specimen = False
        self.obj = mock_object()

    def capabilities(self):
        return {"schema": SCHEMA, "mode": "mock", "live_enabled": False, "waveforms": list(WAVEFORM_TYPES),
                "modes": {"finite_periodic": True, "continuous": False, "burst": True},
                "channels": {"rx": ["IN1"], "current": "IN2"}, "dac": {"bits": 14, "sample_rate_hz": 125e6},
                "adc": {"bits": 14, "max_samples": 65536}, "max_vpk": MAX_VPK,
                "timestamps": "synthetic_host_window_not_adc", "trigger": "synthetic_generator_start",
                "hardware_validated": False}

    def status(self):
        return {"clock_id": self.clock, "mode": "mock", "busy": self.lock.locked(), "stop_latched": self.stop.is_set(),
                "output_enabled": False, "specimen_present": self.specimen}

    def validate(self, waveform, periods):
        reasons = []
        digest = None
        try:
            check_spec(waveform)
            digest = waveform_hash(waveform)
            x = samples_of(waveform)
            if np.max(np.abs(x)) > MAX_VPK[waveform["type"]]*(1+1e-9):
                reasons.append("amplitude above ceiling")
            if type(periods) is not int or not 3 <= periods <= 256:
                reasons.append("periods must be 3 to 256")
        except (ValueError, KeyError, TypeError) as exc:
            reasons.append(str(exc))
        return {"accepted": not reasons, "reasons": reasons, "waveform_sha256": digest, "rounded": False}

    def preview(self, waveform):
        x = samples_of(waveform)
        rms = float(np.sqrt(np.mean(x**2)))
        return {"samples": len(x), "peak_v": float(np.max(np.abs(x))), "rms_v": rms, "dc_v": float(np.mean(x)),
                "crest_factor": float(np.max(np.abs(x))/rms), "period_s": len(x)/waveform["sample_rate_hz"],
                "units": "commanded volts, not coil current"}

    def _pose(self):
        pose = np.eye(4)
        pose[:3, 3] = [0, 0, .035]
        if self.pose_dir is None:
            return pose
        logs = sorted(self.pose_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not logs:
            raise RuntimeError("no mock pose log")
        lines = [q for q in logs[-1].read_bytes().split(b"\n")[:-1] if q]
        if not lines:
            raise RuntimeError("empty mock pose log")
        return np.asarray(json.loads(lines[-1])["T_table_probe"], float)

    def capture(self, waveform, periods, request_id):
        v = self.validate(waveform, periods)
        if not v["accepted"]:
            raise ValueError("; ".join(v["reasons"]))
        if not isinstance(request_id, str) or len(request_id) != 32:
            raise ValueError("request_id must be 32 characters")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("instrument busy")
        try:
            if self.stop.is_set():
                return {"complete": False, "mode": "mock", "status": "STOP_LATCHED"}
            start = time.monotonic_ns()
            duration = waveform["samples"]/waveform["sample_rate_hz"]*periods
            time.sleep(duration/2)
            pose = self._pose()
            time.sleep(duration/2)
            end = time.monotonic_ns()
            pulse = waveform["type"] == "bipolar_pulse"
            gain = 20. if pulse else 50.
            bench = Bench(FORWARD, Front(sample_rate_hz=waveform["sample_rate_hz"], rx_gain=gain,
                                         rx_bandwidth_hz=4e5, noise_v_per_rthz=5e-9, current_noise_a=1e-6,
                                         oversample=8 if pulse else 2), None if pulse else PAIR, (3e-7,))
            if pulse:
                one = commanded_pulse_current(waveform, resistance_ohm=2.5, inductance_h=150e-6, clamp_v=100.)
                source, _ = bipolar_pulse_current(sample_rate_hz=waveform["sample_rate_hz"], samples=waveform["samples"],
                                                  pulse=one)
                kind = "current"
            else:
                source, kind = samples_of(waveform), "voltage"
            rec = bench.acquire(source, pose, self.obj if self.specimen else None, POSITION, periods=periods,
                                rng=self.rng, kind=kind)
            cid = uuid.uuid4().hex
            meta = {"schema": SCHEMA, "capture_id": cid, "request_id": request_id, "clock_id": self.clock, "mode": "mock",
                    "waveform": waveform, "waveform_sha256": v["waveform_sha256"],
                    "sample_rate_hz": waveform["sample_rate_hz"], "samples_per_period": waveform["samples"],
                    "periods": periods, "units": {"rx": "V", "current": "A"}, "rx_gain": gain,
                    "current_sense": {"measured": True, "calibration_id": "mock-ideal-sense"},
                    "trigger": "synthetic_generator_start", "timestamp_source": "synthetic_host_window_not_adc",
                    "window_ns": [start, end], "adc_full_scale_v": 1.0, "specimen_present": self.specimen,
                    "hardware_validated": False}
            self.root.mkdir(parents=True, exist_ok=True)
            path = self.root/(cid+".npz")
            save_record(path, rec, meta)
            return {"complete": True, "mode": "mock", "path": str(path), "metadata": meta}
        finally:
            self.lock.release()

    def stop_now(self):
        self.stop.set()
        return {"mode": "mock", "stop_latched": True, "output_off_confirmed": False, "status": "MOCK_STOPPED"}


def build_server(instrument):
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("prism_mock_waveform", instructions="Synthetic waveform instrument. No hardware.")

    @mcp.tool()
    def get_waveform_capabilities() -> dict:
        """Static mock capabilities."""
        return instrument.capabilities()

    @mcp.tool()
    def get_generation_status() -> dict:
        """Mock state only."""
        return instrument.status()

    @mcp.tool()
    def validate_waveform(waveform: dict, periods: int) -> dict:
        """Check a specification without acquiring."""
        return instrument.validate(waveform, periods)

    @mcp.tool()
    def preview_waveform(waveform: dict) -> dict:
        """Numerical summary of the commanded period."""
        return instrument.preview(waveform)

    @mcp.tool()
    def capture_synchronised(waveform: dict, periods: int, request_id: str) -> dict:
        """Synthetic synchronous RX and current capture."""
        return instrument.capture(waveform, periods, request_id)

    @mcp.tool()
    def stop_generation() -> dict:
        """Latch stop for this server lifetime."""
        return instrument.stop_now()

    @mcp.tool()
    def mock_set_specimen(present: bool) -> dict:
        """Mock-only: put the synthetic specimen in place or remove it."""
        instrument.specimen = bool(present)
        return {"specimen_present": instrument.specimen, "mode": "mock"}

    return mcp


def main():
    root = os.environ["PRISM_MOCK_OUTPUT_DIR"]
    clock = os.environ["PRISM_MOCK_CLOCK_ID"]
    build_server(MockInstrument(root, clock, pose_dir=os.environ.get("PRISM_MOCK_POSE_DIR"))).run(transport="stdio")


if __name__ == "__main__":
    main()
