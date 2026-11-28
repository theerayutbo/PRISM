"""Conservative offline fusion of short measurement windows and pose logs.

Mock only. Live ADC trigger/optical exposure timing and physical field model
are not yet qualified. No hardware commands. Output is eligible for replay
only after the respective quality checks; synthetic data stays synthetic.
"""
from bisect import bisect_left, bisect_right
import hashlib
import json
from pathlib import Path

import numpy as np

from .acquisition import load_capture, estimate_ratio
from .pose_join import _transform
from .physics import MU0
from .spatial_mpt import _field_row


def _positive(v):
    if not np.isfinite(v) or v <= 0:
        raise ValueError("positive finite limit required")
    return float(v)


def angle_deg(a,b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))))


def window_pose(meta, poses, *, max_frame_gap_ns, max_translation_m, max_angle_deg,
                max_reprojection_px):
    """Bracket the entire nominal mock window; reject gaps and motion.
    Nearest pose to midpoint is used, not an exposure-time estimate.
    Sampled motion does not bound unobserved motion between frames.
    """
    if meta.get("mode")!="mock" or meta.get("timestamp_source")!="synthetic_host_window_not_adc":
        raise ValueError("real hardware timing is not qualified")
    gap=_positive(max_frame_gap_ns)
    movement=_positive(max_translation_m)
    rotation=_positive(max_angle_deg)
    error_limit=_positive(max_reprojection_px)
    start,end=meta["synthetic_start_ns"],meta["synthetic_end_ns"]
    if type(start) is not int or type(end) is not int or start>=end:
        raise ValueError("invalid window timing")
    timestamps=[]
    ts=[]
    sessions=set()
    for p in poses:
        if (p.get("clock_id")!=meta["clock_id"] or p.get("backend")!="mock"
                or p.get("calibration_id")!="mock" or p.get("layout_id")!="mock"
                or p.get("schema_version")!="1.0" or p.get("frame_id")!="table"
                or p.get("child_frame_id")!="probe" or not p.get("session_id")):
            raise ValueError("pose identity mismatch")
        t=p["timestamp_ns"]
        if type(t) is not int or not p["read_start_ns"]<=t<=p["read_end_ns"]:
            raise ValueError("invalid pose timing")
        if timestamps and t<=timestamps[-1]:
            raise ValueError("pose log must be strictly increasing")
        timestamps.append(t)
        sessions.add(p["session_id"])
        e=p["quality"]["reprojection_rms_px"]
        ts.append(_transform(p["T_table_probe"]) if np.isfinite(e) and 0<=e<=error_limit else None)
    if len(sessions)!=1:
        raise ValueError("one pose session required")
    i=bisect_right(timestamps,start)-1
    j=bisect_left(timestamps,end)
    if i<0 or j>=len(ts):
        raise ValueError("window not bracketed by poses")
    if any(b-a>gap for a,b in zip(timestamps[i:j],timestamps[i+1:j+1])):
        raise ValueError("tracking gap too large")
    selected=ts[i:j+1]
    if any(t is None for t in selected):
        raise ValueError("pose quality rejected")
    # Pairwise bounds across sampled bracketing poses.
    for k,a in enumerate(selected):
        for b in selected[k+1:]:
            if np.linalg.norm(a[:3,3]-b[:3,3])>movement or angle_deg(a,b)>rotation:
                raise ValueError("motion exceeds window budget")
    idx=min(range(i,j+1),key=lambda k:abs(timestamps[k]-(start+end)//2))
    return ts[idx],{"pose_session_id":next(iter(sessions)),"pose_timestamp_ns":timestamps[idx],
                    "window_ns":[start,end],"bracket_ns":[timestamps[i],timestamps[j]]}


def settings_key(meta):
    return tuple(meta[k] for k in ("frequency_hz","sample_rate_hz","decimation",
        "units","gain1","gain2","requested_amplitude_vpk","averaging","burst_cycles"))


def background_at(pose,meta,entries,*,max_distance_m,max_angle_deg,max_age_ns):
    """Nearest measured air pose, no extrapolation beyond explicit limits."""
    dist=_positive(max_distance_m)
    ang=_positive(max_angle_deg)
    age=_positive(max_age_ns)
    eligible=[]
    for e in entries:
        if e["mode"]!="mock" or e["clock_id"]!=meta["clock_id"] or tuple(e["settings"])!=settings_key(meta):
            continue
        if abs(e["timestamp_ns"]-meta["synthetic_start_ns"])>age:
            continue
        t=_transform(e["T_table_probe"])
        d=float(np.linalg.norm(pose[:3,3]-t[:3,3]))
        a=angle_deg(pose,t)
        if d<=dist and a<=ang:
            eligible.append((d/dist+a/ang,e))
    if not eligible:
        raise ValueError("no matched air background")
    _,e=min(eligible,key=lambda x:x[0])
    z=complex(*e["ratio"])
    if not np.isfinite(z):
        raise ValueError("invalid air ratio")
    return z,e["capture_id"]


def build_background(paths,poses,config):
    entries=[]
    rejected=[]
    for path in paths:
        try:
            c=load_capture(path)
            t,_=window_pose(c.metadata,poses,**config["timing"])
            e=estimate_ratio(c,**config["signal_quality"])
            entries.append({"mode":"mock","clock_id":c.metadata["clock_id"],
                "settings":list(settings_key(c.metadata)),"T_table_probe":t.tolist(),
                "timestamp_ns":c.metadata["synthetic_start_ns"],"capture_id":c.metadata["capture_id"],
                "sha256":c.sha256,"ratio":[e["ratio"].real,e["ratio"].imag]})
        except (ValueError,KeyError,TypeError,OSError) as exc:
            rejected.append({"path":str(path),"reason":str(exc)})
    return entries,rejected


def fuse_capture(path, poses, background, config):
    c=load_capture(path)
    m=c.metadata
    if config.get("mode")!="mock" or m.get("mode")!="mock":
        raise ValueError("continuous live fusion is blocked pending validation")
    t,provenance=window_pose(m,poses,**config["timing"])
    e=estimate_ratio(c,**config["signal_quality"])
    air,air_id=background_at(t,m,background,**config["background_limits"])
    f=m["frequency_hz"]
    cal=config["synthetic_calibration"][str(f)]
    if not cal.get("provenance"):
        raise ValueError("synthetic calibration provenance required")
    sense=complex(*cal["reference_v_per_a"])
    rx=complex(*cal["rx_correction"])
    factor=complex(*cal["complex_factor"])
    if any(not np.isfinite(z) or abs(z)==0 for z in (sense,rx,factor)):
        raise ValueError("invalid calibration")
    divisor=-2j*np.pi*f*MU0*factor
    y=(e["ratio"]-air)*sense*rx/divisor
    sigma=_positive(cal["component_noise_ohm"])/abs(divisor)
    a=_field_row(t,config["geometry"])
    # Fixed spatial groups before fitting. Nearby bin boundaries can still
    # correlate; real independence requires empirical validation.
    cell=_positive(config["spatial_bin_m"])
    group=":".join(str(int(v)) for v in np.floor(t[:3,3]/cell))
    role="holdout" if int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%4==0 else "fit"
    return {"schema_version":"1.0","mode":"mock","observation_id":m["capture_id"],
            "frequency_hz":f,"spatial_group":group,"role":role,"design_row":a.tolist(),
            "observation":[float(y.real),float(y.imag)],"component_sigma":float(sigma),
            "position_table_m":t[:3,3].tolist(),
            **{k:True for k in ("signal_ok","pose_ok","timing_ok","background_ok","calibration_ok","field_model_ok")},
            "provenance":{**provenance,"air_capture_id":air_id,"raw_sha256":c.sha256,
                           "calibration":cal["provenance"],"synthetic_only":True}}


def read_poses(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
