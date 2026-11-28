"""Read RedPitayaCore instrument NPZ files without changing raw data."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import zipfile

import numpy as np

from .signal import phasor


@dataclass(frozen=True)
class Capture:
    metadata: dict
    in1: np.ndarray
    in2: np.ndarray
    sha256: str


def load_capture(path):
    path = Path(path)
    # Bound both compressed and expanded input; never unpickle.
    if path.stat().st_size > 2_000_000:
        raise ValueError("capture file too large")
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
        if len(entries) != 3 or {e.filename for e in entries} != {
            "in1.npy", "in2.npy", "metadata.npy"
        } or sum(e.file_size for e in entries) > 2_000_000:
            raise ValueError("unexpected NPZ content")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"].item()))
        a, b = data["in1"], data["in2"]
    if meta.get("schema_version") != "1.0":
        raise ValueError("unsupported instrument schema")
    if meta.get("mode") not in {"mock", "live"}:
        raise ValueError("invalid capture mode")
    for key in ("capture_id", "sweep_id", "clock_id"):
        if not isinstance(meta.get(key), str) or not meta[key]:
            raise ValueError(f"missing {key}")
    if meta.get("units") != "VOLTS":
        raise ValueError("VOLTS capture required; RAW conversion is not assumed")
    if meta.get("gain1") not in {"LV", "HV"} or meta.get("gain2") not in {"LV", "HV"}:
        raise ValueError("invalid input gain")
    n = meta["samples_per_channel"]
    if type(n) is not int or n != 4096:
        raise ValueError("unsupported sample count")
    for x in (a,b):
        if x.shape != (n,) or x.dtype.kind not in "fi" or not np.isfinite(x).all():
            raise ValueError("invalid capture samples")
    f, fs, dec = meta["frequency_hz"], meta["sample_rate_hz"], meta["decimation"]
    if (type(f) is not int or not 100 <= f <= 20_000_000
            or type(dec) is not int or dec not in {2**i for i in range(17)}
            or not np.isclose(fs, 125e6/dec, rtol=1e-9, atol=0)
            or fs/f < 6):
        raise ValueError("inconsistent stepped-sine metadata")
    if type(meta.get("completed_host_ns")) is not int:
        raise ValueError("missing completion time")
    if meta["mode"] == "live":
        if meta.get("trigger") != "AWG_PE":
            raise ValueError("unexpected live trigger")
        if meta.get("timestamp_source") != "host_command_and_poll_not_hardware_timestamp":
            raise ValueError("unknown live timestamp convention")
    for x in (a,b):
        x.setflags(write=False)
    return Capture(meta, a, b, digest)


def _fit(t,x,f):
    z = phasor(t,x,f)
    residual = x - x.mean()  # use fitted offset rather than sample mean below
    wave = np.real(z*np.exp(2j*np.pi*f*t))
    residual = residual - (wave-wave.mean())
    rms = float(np.sqrt(np.mean(residual**2)))
    return z, rms


def estimate_ratio(capture, *, start=512, stop=3584, min_reference_vpk=1e-4,
                   max_relative_residual=0.2, max_split_disagreement=0.1,
                   input1_limit_v, input2_limit_v):
    """IN1/IN2 complex voltage ratio (dimensionless), not yet V/A or MPT.

    Windows and thresholds are explicit experiment settings. The split-window
    check is a settling diagnostic, not a proof of stationarity or calibration.
    """
    m = capture.metadata
    f, fs = m["frequency_hz"], m["sample_rate_hz"]
    if not (type(start) is int and type(stop) is int and 0 <= start < stop <= len(capture.in1)):
        raise ValueError("invalid fit window")
    limits = [min_reference_vpk,max_relative_residual,max_split_disagreement,
              input1_limit_v,input2_limit_v]
    if not all(np.isfinite(x) and x>0 for x in limits):
        raise ValueError("positive quality thresholds required")
    if (stop-start)//2*f/fs < 8:
        raise ValueError("need eight cycles per split window")
    if np.max(abs(capture.in1)) >= input1_limit_v or np.max(abs(capture.in2)) >= input2_limit_v:
        raise ValueError("input exceeds configured headroom; inspect clipping")
    def fit(i,j):
        t = np.arange(i,j)/fs
        a,ea = _fit(t,capture.in1[i:j],f)
        b,eb = _fit(t,capture.in2[i:j],f)
        if abs(b)<min_reference_vpk:
            raise ValueError("reference below minimum amplitude")
        # Normalize by reference to avoid rejecting legitimate near-zero RX.
        if eb/abs(b)>max_relative_residual or ea/abs(b)>max_relative_residual:
            raise ValueError("poor sinusoidal fit")
        return a/b,a,b,ea,eb
    mid=(start+stop)//2
    z,a,b,ea,eb=fit(start,stop)
    z1,*_=fit(start,mid)
    z2,*_=fit(mid,stop)
    # Absolute floor prevents instability for negligible RX response.
    disagreement=abs(z1-z2)/max(abs(z), min_reference_vpk/abs(b))
    if disagreement>max_split_disagreement:
        raise ValueError("split windows disagree; inspect settling/phase")
    return {"ratio":z,"rx_vpk":abs(a),"reference_vpk":abs(b),
            "rx_fit_rms_v":ea,"reference_fit_rms_v":eb,
            "split_disagreement":float(disagreement),"window":[start,stop],
            "capture_id":m["capture_id"],"sha256":capture.sha256}
