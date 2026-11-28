"""Offline, fail-closed association of captures and Spatial Tracking MCP pose logs.
Nearest pose is a baseline, not exposure-time synchronization or interpolation.
"""
from bisect import bisect_left
import numpy as np

def _ns(x):
    if isinstance(x,bool) or not isinstance(x,int):
        raise ValueError("timestamp must be integer nanoseconds")
    return x

def _transform(x):
    t=np.asarray(x,float)
    if t.shape!=(4,4) or not np.isfinite(t).all():
        raise ValueError("invalid rigid transform")
    r=t[:3,:3]
    if not np.allclose(t[3],[0,0,0,1],atol=1e-8) or not np.allclose(r.T@r,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1,atol=1e-6):
        raise ValueError("invalid rigid transform")
    return t

def associate(captures, poses, *, clock_id, calibration_id, layout_id,
              max_gap_ns, pose_offset_ns=0, timing_uncertainty_ns=0,
              validation_id=None, allow_mock=False, max_reprojection_px=1.5):
    """Join within one validated clock domain; offset maps pose time to capture time.
    Timing uncertainty counts against the allowed gap. Validation ID is external
    provenance, not proof by this function. Capture timestamps must be acquisition
    event times in that same domain, not RPC return times.
    """
    gap=_ns(max_gap_ns)
    offset=_ns(pose_offset_ns)
    uncertainty=_ns(timing_uncertainty_ns)
    if gap<=0 or uncertainty<0 or uncertainty>=gap:
        raise ValueError("invalid timing budget")
    if not all(isinstance(x,str) and x for x in (clock_id,calibration_id,layout_id)):
        raise ValueError("missing identity")
    if not np.isfinite(max_reprojection_px) or max_reprojection_px<=0:
        raise ValueError("invalid quality budget")
    if not allow_mock and (not validation_id or uncertainty==0):
        raise ValueError("physical join requires external validation and nonzero timing uncertainty")
    rows=[]
    mode="mock" if allow_mock else "live"
    sessions=set()
    for p in poses:
        if p.get("schema_version")!="1.0" or p.get("clock_id")!=clock_id or p.get("calibration_id")!=calibration_id or p.get("layout_id")!=layout_id:
            raise ValueError("pose identity mismatch")
        if p.get("frame_id")!="table" or p.get("child_frame_id")!="probe":
            raise ValueError("pose frame mismatch")
        if (p.get("backend")=="mock")!=allow_mock:
            raise ValueError("mixed or forbidden mock poses")
        if not p.get("session_id"):
            raise ValueError("pose session missing")
        sessions.add(p["session_id"])
        ts=_ns(p["timestamp_ns"])
        start,end=_ns(p["read_start_ns"]),_ns(p["read_end_ns"])
        if not start<=ts<=end:
            raise ValueError("invalid read bracket")
        error=p["quality"]["reprojection_rms_px"]
        if not np.isfinite(error) or not 0<=error<=max_reprojection_px:
            continue
        transform=_transform(p["T_table_probe"])
        rows.append((ts+offset, p, transform))
    if len(sessions)!=1 or not rows:
        raise ValueError("exactly one usable pose session required")
    rows.sort(key=lambda r:r[0])
    times=[r[0] for r in rows]
    if len(set(times))!=len(times):
        raise ValueError("duplicate pose timestamp")
    result=[]
    seen=set()
    for c in captures:
        if c.get("clock_id")!=clock_id or c.get("mode")!=mode:
            raise ValueError("capture clock or mode mismatch")
        cid=c.get("capture_id")
        if not isinstance(cid,str) or not cid or cid in seen:
            raise ValueError("missing or duplicate capture ID")
        seen.add(cid)
        ts=_ns(c["timestamp_ns"])
        if ts<times[0] or ts>times[-1]:
            raise ValueError("capture outside pose coverage")
        i=bisect_left(times,ts)
        choices=[j for j in (i-1,i) if 0<=j<len(rows)]
        j=min(choices,key=lambda k:abs(times[k]-ts))
        dt=abs(times[j]-ts)
        if dt+uncertainty>gap:
            raise ValueError("pose exceeds timing budget")
        _,p,t=rows[j]
        result.append({"capture":dict(c),"pose":dict(p),"T_table_probe":t.tolist(),
                       "association":{"method":"nearest","gap_ns":dt,
                        "pose_offset_ns":offset,"timing_uncertainty_ns":uncertainty,
                        "validation_id":validation_id,"physical_validation_claimed":False}})
    return result

def coil_transforms(T_table_probe,T_probe_tx,T_probe_rx):
    """Compute separate TX/RX transforms; all offsets must be measured."""
    p=_transform(T_table_probe)
    return p@_transform(T_probe_tx),p@_transform(T_probe_rx)
