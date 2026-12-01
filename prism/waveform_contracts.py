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
                     "trigger", "timestamp_source", "window_ns", "adc_full_scale_v", "adc_bits", "specimen_present")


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


def _number(v, name, lo, hi):
    """Real finite number (not bool, not str) within [lo, hi]."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"invalid {name}")
    return float(v)


def _integer(v, name, lo, hi):
    if type(v) is not int or not lo <= v <= hi:
        raise ValueError(f"invalid {name}")
    return v


def check_spec(spec):
    """Full validation shared by client and mock server. Raises on anything unclear."""
    if not isinstance(spec, dict) or spec.get("type") not in WAVEFORM_TYPES:
        raise ValueError("unsupported waveform type")
    n = _integer(spec.get("samples"), "samples", 64, 65536)
    if n % 2:
        raise ValueError("samples must be even")
    fs = _number(spec.get("sample_rate_hz"), "sample rate", 1e3, 125e6)
    ratio = 125e6/fs
    if not np.isclose(ratio, round(ratio), rtol=1e-9) or int(round(ratio)) & (int(round(ratio))-1):
        raise ValueError("sample rate must be 125 MHz over a power of two")
    kind = spec["type"]
    if kind == "sine":
        _integer(spec.get("cycles"), "cycles", 1, n//2-1)
        _number(spec.get("amplitude_v"), "amplitude", 1e-6, 10.0)
    elif kind == "multisine":
        bins, amp, phase = (spec.get(k) for k in ("bins", "amplitude_v", "phase_rad"))
        if not all(isinstance(x, list) and x for x in (bins, amp, phase)) or not len(bins) == len(amp) == len(phase) <= 256:
            raise ValueError("invalid multisine lists")
        for b in bins:
            _integer(b, "bin", 1, n//2-1)
        if any(y <= x for x, y in zip(bins, bins[1:])):
            raise ValueError("bins must increase")
        for x in amp:
            _number(x, "amplitude", 1e-9, 10.0)
        for x in phase:
            _number(x, "phase", -1e4, 1e4)
    elif kind == "chirp":
        for k, lo, hi in (("f_start_hz", 1.0, fs), ("f_stop_hz", 1.0, .4*fs), ("duration_s", 1e-6, n/fs*(1+1e-9)),
                          ("amplitude_v", 1e-6, 10.0), ("taper", 0.0, 1.0)):
            _number(spec.get(k), k, lo, hi)
        if spec.get("kind") not in {"linear", "log"} or spec.get("window") not in {"tukey", "hann", "none"}:
            raise ValueError("invalid chirp kind or window")
    else:
        _number(spec.get("width_s"), "width", 2/fs, n/fs/4)
        _number(spec.get("amplitude_v"), "amplitude", 1e-6, 50.0)
    return spec


def current_matches(spec, current):
    """Whether the measured current can have come from this command.

    Checks where the energy sits, not its size: line waveforms on their bins, a chirp
    inside its band, a bipolar pulse antisymmetric and off for most of the period.
    """
    rows = np.asarray(current, float)
    rows = rows-rows.mean(axis=1, keepdims=True)
    x = rows.mean(0)
    size = np.linalg.norm(x)
    if size == 0 or np.max(np.abs(rows)) > MAX_CURRENT_A:
        return False
    # Every period has to be the same current, not only their average.
    if np.any(rows@x < .9*np.linalg.norm(rows, axis=1)*size) or np.any(np.abs(rows@x/size**2-1) > .2):
        return False
    p = np.abs(np.fft.rfft(x))**2
    total = p[1:].sum()
    if spec["type"] == "sine":
        return bool(p[spec["cycles"]] >= .9*total)
    if spec["type"] == "multisine":
        lines = p[spec["bins"]]
        return bool(lines.sum() >= .9*total and lines.min() > 1e-6*lines.max())
    if spec["type"] == "chirp":
        f = np.arange(len(p))*spec["sample_rate_hz"]/spec["samples"]
        band = (f >= .5*spec["f_start_hz"]) & (f <= 1.5*spec["f_stop_hz"])
        # A sweep fills its band; a few lines do not.
        inside = p[band]
        return bool(inside.sum() >= .9*total and np.sum(inside > 1e-3*inside.max()) > .2*band.sum()*.1+20)
    half = spec["samples"]//2
    odd = np.linalg.norm(x[:half]+x[half:]) <= .2*np.linalg.norm(x)
    busy = np.mean(np.abs(x) > .05*np.abs(x).max())
    return bool(odd and busy < min(.9, 6*spec["width_s"]*spec["sample_rate_hz"]/spec["samples"]+.05))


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


LIVE_TIMESTAMPS = ("host_command_and_poll_not_hardware_timestamp", "hardware_trigger_timestamp")
MOCK_LABELS = {"timestamp_source": "synthetic_host_window_not_adc", "trigger": "synthetic_generator_start"}
MOCK_SENSE = "mock-ideal-sense"
MAX_CURRENT_A = 100.0


def _check_source(meta):
    """Mode must agree with every other source label, in both directions.

    This catches a relabelled file. It is consistency, not authentication: files carry
    no signature.
    """
    s = meta["current_sense"]
    if not isinstance(s, dict) or s.get("measured") is not True or not isinstance(s.get("calibration_id"), str):
        raise ValueError("measured, calibrated current channel required")
    sense = s["calibration_id"].strip()
    if meta["mode"] == "mock":
        if (any(meta[k] != v for k, v in MOCK_LABELS.items()) or sense != MOCK_SENSE
                or meta.get("hardware_validated", False) is not False):
            raise ValueError("mock record carries non-mock source labels")
    elif meta["mode"] == "recorded_live":
        if (meta["timestamp_source"] not in LIVE_TIMESTAMPS or "synthetic" in meta["trigger"].lower()
                or "mock" in meta["trigger"].lower() or not sense or "mock" in sense.lower()
                or "synthetic" in sense.lower()):
            raise ValueError("recorded live data carry synthetic source labels")
    else:
        raise ValueError("invalid capture mode")


def _check_window(window, excitation_s):
    if not isinstance(window, (list, tuple)) or len(window) != 2 or any(type(v) is not int for v in window):
        raise ValueError("invalid capture window")
    a, b = window
    if not 0 <= a < b:
        raise ValueError("invalid capture window")
    span = (b-a)/1e9
    # The bracket must contain the excitation and must not be so wide that a pose
    # association against it would mean nothing.
    if span < .95*excitation_s or span > 4*excitation_s+1.0:
        raise ValueError("capture window is inconsistent with the excitation length")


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
    if not isinstance(meta, dict) or missing or meta["schema"] != SCHEMA:
        raise ValueError(f"unsupported capture schema or missing metadata {missing}")
    for k in ("capture_id", "request_id", "clock_id", "timestamp_source", "trigger"):
        if not isinstance(meta[k], str) or not meta[k].strip():
            raise ValueError(f"missing {k}")
    _check_source(meta)
    spec = check_spec(meta["waveform"])
    if meta["waveform_sha256"] != waveform_hash(spec):
        raise ValueError("waveform hash does not match the specification")
    n = _integer(meta["samples_per_period"], "samples per period", 64, 65536)
    p = _integer(meta["periods"], "periods", 1, 4096)
    if rx.dtype.kind != "f" or cur.dtype.kind != "f":
        raise ValueError("floating-point volts and amperes required")
    if (rx.ndim != 3 or not 1 <= rx.shape[0] <= 8 or rx.shape[1:] != (p, n) or cur.shape != (p, n)
            or n != spec["samples"]):
        raise ValueError("record shape does not match metadata")
    if not (np.isfinite(rx).all() and np.isfinite(cur).all()):
        raise ValueError("nonfinite samples")
    if meta["units"] != {"rx": "V", "current": "A"}:
        raise ValueError("rx in volts and current in amperes required")
    full = _number(meta["adc_full_scale_v"], "ADC full scale", 1e-3, 100.0)
    if np.max(np.abs(rx)) > full*(1+1e-6):
        raise ValueError("samples exceed the ADC full scale")
    bits = _integer(meta["adc_bits"], "ADC bits", 4, 24)
    _number(meta["rx_gain"], "receiver gain", 1e-3, 1e6)
    if type(meta["specimen_present"]) is not bool:
        raise ValueError("specimen_present must be true or false")
    if not np.isclose(_number(meta["sample_rate_hz"], "sample rate", 1e3, 125e6), spec["sample_rate_hz"], rtol=1e-12):
        raise ValueError("sample rate mismatch")
    if np.max(np.abs(cur)) <= 0 or not current_matches(spec, cur):
        raise ValueError("measured current does not belong to the stated waveform")
    _check_window(meta["window_ns"], n/spec["sample_rate_hz"]*p)
    rec = RawRecord(np.arange(n)/meta["sample_rate_hz"], rx, cur, float(meta["sample_rate_hz"]), float(meta["rx_gain"]),
                    np.eye(4) if pose is None else np.asarray(pose, float),
                    {"mode": meta["mode"], "synthetic": meta["mode"] == "mock", "capture_id": meta["capture_id"],
                     "adc_full_scale_v": full, "adc_lsb_v": 2*full/2**bits})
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
                or s.get("clock_id") != self.clock_id or s.get("stop_latched") is not False
                or s.get("busy") is not False or s.get("output_enabled") is not False):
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
            if rec.metadata["mode"] != "mock":
                raise RuntimeError("mock client received a non-mock record")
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
        out, ids, requests, contents = [], set(), set(), set()
        for p in self.paths:
            r = load_record(p)
            m = r.metadata
            body = hashlib.sha256(r.record.rx_v.tobytes()).hexdigest()
            if m["capture_id"] in ids or m["request_id"] in requests or body in contents:
                raise ValueError("duplicate capture")
            ids.add(m["capture_id"])
            requests.add(m["request_id"])
            contents.add(body)
            if m["mode"] == "recorded_live":
                for k in ("bench_validation_id", "timing_validation_id", "current_calibration_id"):
                    if not isinstance(self.evidence.get(k), str) or not self.evidence[k].strip():
                        raise ValueError(f"recorded live data needs independent {k}")
                if self.evidence["current_calibration_id"].strip() != m["current_sense"]["calibration_id"].strip():
                    raise ValueError("current calibration does not match the record")
            out.append(r)
        if len({r.metadata["mode"] for r in out}) != 1:
            raise ValueError("mock and recorded live captures cannot be mixed")
        if len({r.metadata["clock_id"] for r in out}) != 1:
            raise ValueError("captures from different clocks")
        spans = sorted(tuple(r.metadata["window_ns"]) for r in out)
        if any(b[0] < a[1] for a, b in zip(spans, spans[1:])):
            raise ValueError("capture windows overlap")
        return out


def stop_controller(client):
    """Reuse the v0.1 latched stop semantics: no OFF claim without confirmation."""
    return StopController(client)


def commanded_pulse_current(spec, *, resistance_ohm, inductance_h, clamp_v):
    """Illustration only: what an ideal clamped driver would do with this command."""
    return clamped_pulse_current(width_s=spec["width_s"], drive_v=spec["amplitude_v"], resistance_ohm=resistance_ohm,
                                 inductance_h=inductance_h, clamp_v=clamp_v)[0]
