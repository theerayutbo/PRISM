"""Instrument contract for the four excitation methods, with mock and replay adapters.

PRISM contains no instrument driver. These adapters speak to an MCP server that
implements the contract below. Tool names follow the proposed RedPitayaCore-MCP
"Universal Waveform Engine" brief (Core commit c9d9637, status: proposed). Core does
not implement them yet, so only the PRISM mock server and recorded replay exist.

Live use is refused in code: LIVE_WAVEFORM_RELEASED is False and must be changed only
after documented bench acceptance.
"""
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import uuid
import zipfile

import numpy as np

from .chirp import ChirpDesign
from .experiment import read_tool_result
from .hardware_session import StopController
from .multisine import MultisineDesign
from .pulse import clamped_pulse_current
from .simulate import RawRecord
from .stepped_sine import Tone
from .unified import Excitation

LIVE_WAVEFORM_RELEASED = False  # change only after documented bench acceptance

TOOLS = {"capabilities": "get_waveform_capabilities", "validate": "validate_waveform",
         "preview": "preview_waveform", "capture": "capture_synchronised",
         "status": "get_generation_status", "stop": "stop_generation"}

SCHEMA = "prism.waveform/1.0"
MAX_FILE_BYTES = 64_000_000
WAVEFORM_TYPES = ("sine", "multisine", "chirp", "bipolar_pulse")
REQUIRED_METADATA = ("schema", "capture_id", "request_id", "clock_id", "mode", "waveform", "waveform_sha256",
                     "sample_rate_hz", "samples_per_period", "periods", "units", "rx_gain", "current_sense",
                     "trigger", "timestamp_source", "window_ns", "adc_full_scale_v", "specimen_present")


# ---------------------------------------------------------------- specifications

def waveform_specs(ex, *, amplitude_v=None):
    """JSON waveform specifications for an Excitation. One per record.

    Parameters, never raw samples: the contract keeps arbitrary sample upload out of the
    live path. Frequencies are exact bins so nothing is rounded by the instrument.
    """
    if not isinstance(ex, Excitation):
        raise ValueError("Excitation required")
    if ex.method == "FD-MPT":
        return [{"type": "sine", "cycles": t.cycles, "samples": t.samples, "sample_rate_hz": t.sample_rate_hz,
                 "amplitude_v": t.amplitude_v, "frequency_hz": t.frequency_hz} for t in ex.design]
    if ex.method == "MS-MPT":
        d = ex.design
        return [{"type": "multisine", "bins": [int(b) for b in d.bins], "amplitude_v": [float(a) for a in d.amplitude_v],
                 "phase_rad": [float(p) for p in d.phase_rad], "samples": d.samples, "sample_rate_hz": d.sample_rate_hz}]
    if ex.method == "CH-MPT":
        d = ex.design
        return [{"type": "chirp", "f_start_hz": d.f_start_hz, "f_stop_hz": d.f_stop_hz, "duration_s": d.duration_s,
                 "samples": d.samples, "sample_rate_hz": d.sample_rate_hz, "amplitude_v": d.peak_v, "kind": d.kind,
                 "taper": d.taper, "window": d.window}]
    d = ex.design
    for key in ("width_s", "drive_v"):
        if key not in d:
            raise ValueError("pulse specification needs width_s and drive_v")
    return [{"type": "bipolar_pulse", "width_s": float(d["width_s"]), "amplitude_v": float(d["drive_v"]),
             "samples": 2*int(d["half_samples"]), "sample_rate_hz": float(d["sample_rate_hz"])}]


def check_spec(spec):
    """Structural validation shared by client and mock server. Raises on anything unclear."""
    if not isinstance(spec, dict) or spec.get("type") not in WAVEFORM_TYPES:
        raise ValueError("unsupported waveform type")
    n, fs = spec.get("samples"), spec.get("sample_rate_hz")
    if type(n) is not int or not 64 <= n <= 65536 or n % 2:
        raise ValueError("samples must be an even integer, 64 to 65536")
    if not isinstance(fs, (int, float)) or not np.isfinite(fs) or not 1e3 <= fs <= 125e6:
        raise ValueError("invalid sample rate")
    ratio = 125e6/fs
    if not np.isclose(ratio, round(ratio), rtol=1e-9) or int(round(ratio)) & (int(round(ratio))-1):
        raise ValueError("sample rate must be 125 MHz over a power of two")
    return spec


def design_of(spec):
    """The PRISM design object a specification describes."""
    check_spec(spec)
    if spec["type"] == "sine":
        return Tone(int(spec["cycles"]), spec["samples"], float(spec["sample_rate_hz"]), float(spec["amplitude_v"]))
    if spec["type"] == "multisine":
        return MultisineDesign(np.asarray(spec["bins"], int), np.asarray(spec["amplitude_v"], float),
                               np.asarray(spec["phase_rad"], float), spec["samples"], float(spec["sample_rate_hz"]))
    if spec["type"] == "chirp":
        return ChirpDesign(float(spec["f_start_hz"]), float(spec["f_stop_hz"]), float(spec["duration_s"]),
                           spec["samples"], float(spec["sample_rate_hz"]), float(spec["amplitude_v"]), spec["kind"],
                           float(spec["taper"]), spec["window"])
    return None


def samples_of(spec):
    """One commanded period in volts. Pulses are commanded as a +/- rectangular pair."""
    check_spec(spec)
    if spec["type"] == "bipolar_pulse":
        n, fs = spec["samples"], float(spec["sample_rate_hz"])
        w = int(round(float(spec["width_s"])*fs))
        if not 2 <= w < n//4:
            raise ValueError("pulse does not fit the period")
        x = np.zeros(n)
        x[4:4+w] = spec["amplitude_v"]
        x[n//2+4:n//2+4+w] = -spec["amplitude_v"]
        return x
    return np.asarray(design_of(spec).waveform(), float)


def waveform_hash(spec):
    """SHA-256 of the commanded period on a 2^-20 V grid.

    Both sides compute it. A different synthesis is then a visible error rather than a
    silently different excitation.
    """
    grid = np.round(samples_of(spec)*2**20).astype("<i4")
    return hashlib.sha256(grid.tobytes()).hexdigest()


# ---------------------------------------------------------------- records

def save_record(path, rec, metadata):
    missing = [k for k in REQUIRED_METADATA if k not in metadata]
    if missing:
        raise ValueError(f"missing metadata: {missing}")
    with Path(path).open("xb") as f:
        np.savez_compressed(f, rx_v=rec.rx_v.astype(np.float64), current_a=rec.current_a.astype(np.float64),
                            metadata=json.dumps(metadata, allow_nan=False))


@dataclass(frozen=True)
class LoadedRecord:
    record: RawRecord
    metadata: dict
    sha256: str


def load_record(path, *, pose=None):
    """Bounded, pickle-free read with full structural checks. Pose is attached later."""
    path = Path(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("capture file too large")
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
        if ({e.filename for e in entries} != {"rx_v.npy", "current_a.npy", "metadata.npy"} or len(entries) != 3
                or sum(e.file_size for e in entries) > MAX_FILE_BYTES):
            raise ValueError("unexpected capture content")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["metadata"].item()))
        rx, cur = np.array(d["rx_v"]), np.array(d["current_a"])
    missing = [k for k in REQUIRED_METADATA if k not in meta]
    if missing or meta["schema"] != SCHEMA:
        raise ValueError(f"unsupported capture schema or missing metadata {missing}")
    if meta["mode"] not in {"mock", "recorded_live"}:
        raise ValueError("invalid capture mode")
    for k in ("capture_id", "request_id", "clock_id", "timestamp_source", "trigger"):
        if not isinstance(meta[k], str) or not meta[k]:
            raise ValueError(f"missing {k}")
    check_spec(meta["waveform"])
    if meta["waveform_sha256"] != waveform_hash(meta["waveform"]):
        raise ValueError("waveform hash does not match the specification")
    n, p = meta["samples_per_period"], meta["periods"]
    if rx.ndim != 3 or rx.shape[1:] != (p, n) or cur.shape != (p, n) or n != meta["waveform"]["samples"]:
        raise ValueError("record shape does not match metadata")
    if not (np.isfinite(rx).all() and np.isfinite(cur).all()):
        raise ValueError("nonfinite samples")
    if meta["units"] != {"rx": "V", "current": "A"}:
        raise ValueError("rx in volts and current in amperes required")
    s = meta["current_sense"]
    if not isinstance(s, dict) or not s.get("calibration_id") or s.get("measured") is not True:
        raise ValueError("measured, calibrated current channel required")
    if not np.isclose(meta["sample_rate_hz"], meta["waveform"]["sample_rate_hz"], rtol=1e-12):
        raise ValueError("sample rate mismatch")
    a, b = meta["window_ns"]
    if type(a) is not int or type(b) is not int or a >= b:
        raise ValueError("invalid capture window")
    if meta["mode"] == "mock" and meta["timestamp_source"] != "synthetic_host_window_not_adc":
        raise ValueError("mock timestamp source mismatch")
    if not np.isfinite(meta["rx_gain"]) or meta["rx_gain"] <= 0:
        raise ValueError("invalid receiver gain")
    rec = RawRecord(np.arange(n)/meta["sample_rate_hz"], rx, cur, float(meta["sample_rate_hz"]), float(meta["rx_gain"]),
                    np.eye(4) if pose is None else np.asarray(pose, float),
                    {"mode": meta["mode"], "synthetic": meta["mode"] == "mock", "capture_id": meta["capture_id"],
                     "adc_full_scale_v": meta["adc_full_scale_v"]})
    return LoadedRecord(rec, meta, digest)


# ---------------------------------------------------------------- adapters

class WaveformClient:
    """Async client for the contract. `client` is an MCP ClientSession or compatible."""

    def __init__(self, client, *, root, clock_id, mode="mock", timeout_s=20):
        if mode != "mock":
            if not LIVE_WAVEFORM_RELEASED:
                raise PermissionError("live waveform release gate is closed")
            raise PermissionError("live waveform adapter is not implemented")
        if not clock_id or not 0 < timeout_s <= 120:
            raise ValueError("invalid adapter contract")
        self.client, self.root, self.clock_id = client, Path(root).resolve(), clock_id
        self.mode, self.timeout_s = mode, timeout_s
        self.stopped = False
        self.capabilities = None

    async def call(self, name, args):
        return read_tool_result(await asyncio.wait_for(self.client.call_tool(TOOLS[name], args), self.timeout_s))

    async def check(self):
        c = await self.call("capabilities", {})
        s = await self.call("status", {})
        if (c.get("schema") != SCHEMA or c.get("mode") != "mock" or c.get("live_enabled") is not False
                or s.get("clock_id") != self.clock_id or s.get("stop_latched") or s.get("busy")
                or s.get("output_enabled") is not False):
            raise RuntimeError("instrument identity, mode or permission mismatch")
        if not set(WAVEFORM_TYPES) <= set(c.get("waveforms", [])) or "current" not in c.get("channels", {}):
            raise RuntimeError("instrument lacks a required capability")
        self.capabilities = c
        return c

    async def capture(self, ex, *, periods):
        """All records of one excitation at one pose, in design order."""
        if self.stopped:
            raise RuntimeError("stop is latched")
        if self.capabilities is None:
            raise RuntimeError("check() must run before capture")
        out = []
        for spec in waveform_specs(ex):
            v = await self.call("validate", {"waveform": spec, "periods": periods})
            if v.get("accepted") is not True or v.get("waveform_sha256") != waveform_hash(spec):
                raise RuntimeError(f"instrument rejected or altered the waveform: {v.get('reasons')}")
            request = uuid.uuid4().hex
            r = await self.call("capture", {"waveform": spec, "periods": periods, "request_id": request})
            if r.get("complete") is not True or r.get("mode") != "mock":
                raise RuntimeError("incomplete capture")
            path = Path(r["path"]).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise RuntimeError("capture path outside session")
            rec = load_record(path)
            if (rec.metadata["request_id"] != request or rec.metadata["clock_id"] != self.clock_id
                    or rec.metadata["waveform"] != spec or rec.metadata["periods"] != periods):
                raise RuntimeError("capture does not answer the request")
            out.append(rec)
        return out

    async def stop(self):
        self.stopped = True
        r = await self.call("stop", {})
        if r.get("stop_latched") is not True:
            raise RuntimeError("stop acknowledgement missing")
        return r


class ReplaySource:
    """Recorded captures in a directory, mock or recorded live. Never commands anything."""

    def __init__(self, directory, *, evidence=None):
        self.paths = sorted(Path(directory).glob("*.npz"))
        if not self.paths:
            raise ValueError("no recorded captures")
        self.evidence = dict(evidence or {})

    def load(self):
        out, seen = [], set()
        for p in self.paths:
            r = load_record(p)
            if r.metadata["capture_id"] in seen:
                raise ValueError("duplicate capture")
            seen.add(r.metadata["capture_id"])
            if r.metadata["mode"] == "recorded_live":
                for k in ("bench_validation_id", "timing_validation_id", "current_calibration_id"):
                    if not isinstance(self.evidence.get(k), str) or not self.evidence[k]:
                        raise ValueError(f"recorded live data needs independent {k}")
            out.append(r)
        if len({r.metadata["clock_id"] for r in out}) != 1:
            raise ValueError("captures from different clocks")
        return out


def stop_controller(client):
    """Reuse the v0.1 latched stop semantics: no OFF claim without confirmation."""
    return StopController(client)


def commanded_pulse_current(spec, *, resistance_ohm, inductance_h, clamp_v):
    """Illustration only: what an ideal clamped driver would do with this command."""
    return clamped_pulse_current(width_s=spec["width_s"], drive_v=spec["amplitude_v"], resistance_ohm=resistance_ohm,
                                 inductance_h=inductance_h, clamp_v=clamp_v)[0]
