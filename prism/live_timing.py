"""Conservative event-time interval fusion for recorded live commissioning data.

A trigger command/poll bracket is not an ADC timestamp. This module requires
an independently measured timing envelope, and does not authorize excitation
or certify the resulting tensor. Host clock identity must be qualified.
"""
from bisect import bisect_left,bisect_right
import numpy as np

from .pose_join import _transform
from .continuous_fusion import angle_deg


def ns(v):
    if type(v) is not int:
        raise ValueError("integer nanoseconds required")
    return v


def possible_window(meta, timing):
    if meta.get("mode")!="live" or meta.get("timestamp_source")!="host_command_and_poll_not_hardware_timestamp":
        raise ValueError("expected recorded live SCPI bracket")
    for key in ("validation_id","clock_id","calibration_id","layout_id","pose_session_id"):
        if not isinstance(timing.get(key),str) or not timing[key]:
            raise ValueError("missing independently qualified timing identity")
    if meta.get("clock_id")!=timing["clock_id"] or meta.get("trigger")!="AWG_PE":
        raise ValueError("capture clock/trigger mismatch")
    a,b=map(ns,meta["trigger_host_bracket_ns"])
    pre=ns(timing["adc_early_bound_ns"])
    post=ns(timing["adc_late_bound_ns"])
    u=ns(timing["camera_uncertainty_ns"])
    offset=ns(timing["camera_offset_ns"])
    gap=ns(timing["max_frame_gap_ns"])
    max_window=ns(timing["max_window_ns"])
    if a>b or min(pre,post,u,gap,max_window)<=0:
        raise ValueError("invalid timing bounds")
    fs=float(meta["sample_rate_hz"])
    n=ns(meta["samples_per_channel"])
    if not np.isfinite(fs) or fs<=0 or n<=0:
        raise ValueError("invalid ADC window")
    # Cover every possible sample time including measured trigger latency.
    start=a-pre-u
    end=b+post+u+int(np.ceil(n/fs*1e9))
    if end-start>max_window:
        raise ValueError("ADC timing envelope too wide")
    return start,end


def bounded_pose(meta, poses, timing):
    start,end=possible_window(meta,timing)
    u=ns(timing["camera_uncertainty_ns"])
    offset=ns(timing["camera_offset_ns"])
    gap=ns(timing["max_frame_gap_ns"])
    times=[]; transforms=[]
    for p in poses:
        if (p.get("schema_version")!="1.0" or p.get("clock_id")!=timing["clock_id"]
                or p.get("calibration_id")!=timing["calibration_id"]
                or p.get("layout_id")!=timing["layout_id"]
                or p.get("session_id")!=timing["pose_session_id"]
                or p.get("backend") not in {"aruco_4x4_50","aruco_5x5_100","apriltag_36h11"}
                or p.get("frame_id")!="table" or p.get("child_frame_id")!="probe"
                or p.get("timestamp_source")!="host_read_midpoint_not_exposure"):
            raise ValueError("pose identity mismatch")
        t=ns(p["timestamp_ns"])
        if not ns(p["read_start_ns"])<=t<=ns(p["read_end_ns"]):
            raise ValueError("pose read bracket mismatch")
        t+=offset
        if times and t<=times[-1]:
            raise ValueError("pose times not strictly increasing")
        times.append(t)
        e=float(p["quality"]["reprojection_rms_px"])
        transforms.append(_transform(p["T_table_probe"]) if np.isfinite(e) and 0<=e<=timing["max_reprojection_px"] else None)
    i=bisect_right(times,start)-1;j=bisect_left(times,end)
    if i<0 or j>=len(times):
        raise ValueError("pose coverage missing")
    intervals=[y-x for x,y in zip(times[i:j],times[i+1:j+1])]
    if not intervals or max(intervals)>gap:
        raise ValueError("pose gap exceeds budget")
    selected=transforms[i:j+1]
    if any(t is None for t in selected):
        raise ValueError("tracking quality rejected")
    # These upper speed bounds must be independently enforced/measured,
    # not inferred solely from sampled pose displacements.
    speed=float(timing["max_speed_m_s"])
    angular=float(timing["max_angular_speed_deg_s"])
    position_error=float(timing["position_error_m"])
    angle_error=float(timing["orientation_error_deg"])
    translation=float(timing["max_translation_m"])
    rotation=float(timing["max_angle_deg"])
    values=[speed,angular,position_error,angle_error,translation,rotation,float(timing["max_reprojection_px"])]
    if not all(np.isfinite(v) and v>0 for v in values):
        raise ValueError("positive physical error budgets required")
    span=max(np.linalg.norm(x[:3,3]-y[:3,3]) for x in selected for y in selected)
    angle=max(angle_deg(x,y) for x in selected for y in selected)
    # Conservative bound for sampled error and between-frame excursions.
    slack=(max(intervals)+2*u)/1e9
    bound=float(span+2*position_error+speed*slack)
    angle_bound=float(angle+2*angle_error+angular*slack)
    if bound>translation or angle_bound>rotation:
        raise ValueError("motion/pose uncertainty exceeds budget")
    k=min(range(i,j+1),key=lambda k:abs(times[k]-(start+end)//2))
    return transforms[k],{"timing_validation_id":timing["validation_id"],
            "possible_window_ns":[start,end],"pose_bracket_ns":[times[i],times[j]],
            "translation_bound_m":bound,"orientation_bound_deg":angle_bound,
            "physical_accuracy_validated":False}
