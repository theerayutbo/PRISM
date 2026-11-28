"""Fixed-pose complex EMI processing with explicitly matched air references."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .acquisition import estimate_ratio, load_capture


def _complex(pair):
    if not isinstance(pair,list) or len(pair)!=2:
        raise ValueError("complex values must be [real, imag]")
    z=complex(*pair)
    if not np.isfinite(z):
        raise ValueError("nonfinite calibration coefficient")
    return z


def process_manifest(manifest, *, base_dir="."):
    """Process one fixed fixture, one specimen, air-before and air-after.

    Use exact frequency matches, same settings and same clock/session. Current
    conversion uses an independently measured complex reference V/A and RX
    correction (true RX V / recorded RX V). Without them return only voltage
    ratio, never label the result ohms or MPT.
    """
    mode=manifest["mode"]
    if mode not in {"mock","live"}:
        raise ValueError("invalid manifest mode")
    for key in ("session_id","fixture_id","specimen_id"):
        if not isinstance(manifest.get(key),str) or not manifest[key]:
            raise ValueError(f"missing {key}")
    if manifest.get("stationary_fixture_confirmed") is not True:
        raise ValueError("fixed fixture must be confirmed")
    q=manifest["quality"]
    if mode=="live" and not manifest.get("bench_validation_id"):
        raise ValueError("live processing requires external bench validation ID")
    calibration=manifest.get("calibration")
    if calibration is not None:
        if (not calibration.get("calibration_id") or not calibration.get("provenance")
                or calibration.get("fixture_id")!=manifest["fixture_id"]
                or calibration.get("mode")!=mode):
            raise ValueError("calibration identity mismatch")
        if calibration.get("phasor")!="exp(+jwt)":
            raise ValueError("calibration phase convention mismatch")
    groups={}
    seen=set()
    for role in ("air_before","sample","air_after"):
        rows={}
        for rel in manifest["captures"][role]:
            c=load_capture(Path(base_dir)/rel)
            m=c.metadata
            if m["mode"]!=mode or m["capture_id"] in seen:
                raise ValueError("mixed mode or duplicate capture")
            seen.add(m["capture_id"])
            e=estimate_ratio(c,**q)
            rows.setdefault(m["frequency_hz"],[]).append((m,e))
        if not rows:
            raise ValueError(f"missing {role}")
        groups[role]=rows
    freqs=set(groups["sample"])
    if any(set(v)!=freqs for v in groups.values()):
        raise ValueError("frequency coverage mismatch")
    clock_ids={m["clock_id"] for g in groups.values() for rows in g.values() for m,_ in rows}
    if len(clock_ids)!=1:
        raise ValueError("clock mismatch; record one session")
    max_drift=float(manifest["max_air_drift_ratio"])
    if not np.isfinite(max_drift) or max_drift<=0:
        raise ValueError("positive absolute air drift threshold required")
    result=[]
    def pair(z): return [float(z.real),float(z.imag)]
    for f in sorted(freqs):
        before,sample,after=(groups[k][f] for k in ("air_before","sample","air_after"))
        allrows=before+sample+after
        settings=("decimation","sample_rate_hz","units","gain1","gain2",
                  "requested_amplitude_vpk","averaging","burst_cycles")
        if any(key not in m for m,_ in allrows for key in settings):
            raise ValueError("missing instrument settings")
        signature=lambda m: tuple(m[k] for k in settings)
        if len({signature(m) for m,_ in allrows})!=1:
            raise ValueError("unmatched instrument settings")
        ts=lambda rows:[m["completed_host_ns"] for m,_ in rows]
        if not max(ts(before))<min(ts(sample)) or not max(ts(sample))<min(ts(after)):
            raise ValueError("air references do not bracket sample")
        b=np.mean([e["ratio"] for _,e in before])
        a=np.mean([e["ratio"] for _,e in after])
        drift=float(abs(a-b))
        if drift>max_drift:
            raise ValueError(f"air drift exceeds budget at {f} Hz; repeat background")
        # Completion time is only used as a drift interpolation proxy for fixed pose.
        tb,ta=np.mean(ts(before)),np.mean(ts(after))
        corrected=[]
        for m,e in sample:
            w=(m["completed_host_ns"]-tb)/(ta-tb)
            corrected.append(e["ratio"]-((1-w)*b+w*a))
        scale=1+0j
        units="dimensionless_voltage_ratio"
        if calibration is not None:
            c=calibration["frequencies_hz"].get(str(f))
            if c is None:
                raise ValueError(f"missing calibration at {f} Hz")
            # Require recorded calibration settings to match the actual instrument
            # in live mode; a mock fixture may omit them for synthetic tests.
            cal_settings=c.get("instrument_settings")
            if mode=="live" or cal_settings is not None:
                if not isinstance(cal_settings,dict) or any(
                    cal_settings.get(k)!=allrows[0][0][k] for k in settings
                ):
                    raise ValueError(f"calibration instrument settings mismatch at {f} Hz")
            sense=_complex(c["reference_v_per_a"])
            rx=_complex(c["rx_correction"])
            if abs(sense)==0 or abs(rx)==0:
                raise ValueError("zero calibration coefficient")
            scale=sense*rx
            units="ohm"
        corrected=np.asarray(corrected)*scale
        z=complex(np.mean(corrected))
        repeat=float(np.sqrt(np.sum(abs(corrected-z)**2)/(len(corrected)-1))) if len(corrected)>1 else None
        result.append({"frequency_hz":f,"response":pair(z),"amplitude":abs(z),
                       "phase_deg":float(np.angle(z,deg=True)) if abs(z)>0 else None,
                       "air_before_ratio":pair(b),"air_after_ratio":pair(a),
                       "air_drift_ratio":drift,"repeat_complex_rms":repeat,
                       "n_repeats":len(corrected),"units":units,
                       "capture_quality":[{k:v for k,v in e.items() if k!="ratio"}
                                          for _,e in allrows]})
    return {"schema_version":"1.0","mode":mode,"session_id":manifest["session_id"],
            "fixture_id":manifest["fixture_id"],"specimen_id":manifest["specimen_id"],
            "calibration_id":calibration["calibration_id"] if calibration else None,
            "physical_accuracy_validated":False,"mpt_computed":False,"spectrum":result}


def process_file(manifest_path,output_path):
    path=Path(manifest_path)
    data=process_manifest(json.loads(path.read_text()),base_dir=path.parent)
    with Path(output_path).open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
    return data
