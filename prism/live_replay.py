"""Replay calibrated recorded SCPI windows with conservative pose bounds.

Not an acquisition or physical acceptance service. All output is provisional.
"""
import hashlib
import numpy as np
from .acquisition import load_capture, estimate_ratio
from .live_timing import bounded_pose
from .continuous_fusion import settings_key, angle_deg
from .pose_join import _transform
from .spatial_mpt import _field_row
from .physics import MU0


def _identity(config):
    keys=("fixture_id","bench_validation_id","spatial_validation_id",
          "field_model_validation_id","dipole_domain_validation_id","calibration_id",
          "background_validation_id")
    if config.get("mode")!="recorded_live" or any(
        not isinstance(config.get(k),str) or not config[k] for k in keys
    ):
        raise ValueError("independent commissioning evidence required")
    return {k:config[k] for k in keys}


def _measure(path,poses,config,timing):
    identity=_identity(config)
    c=load_capture(path)
    t,proof=bounded_pose(c.metadata,poses,timing)
    e=estimate_ratio(c,**config["signal_quality"])
    return c,t,proof,e,identity


def air_entry(path,poses,config,timing):
    c,t,proof,e,identity=_measure(path,poses,config,timing)
    return {"identity":identity,"clock_id":c.metadata["clock_id"],
            "settings":list(settings_key(c.metadata)),
            "capture_id":c.metadata["capture_id"],"sha256":c.sha256,
            "T_table_probe":t.tolist(),"window_ns":proof["possible_window_ns"],
            "translation_bound_m":proof["translation_bound_m"],
            "orientation_bound_deg":proof["orientation_bound_deg"],
            "ratio":[e["ratio"].real,e["ratio"].imag],
            "timing_validation_id":proof["timing_validation_id"]}


def fuse_recorded(path,poses,background,config,timing):
    c,t,proof,e,identity=_measure(path,poses,config,timing)
    m=c.metadata
    f=m["frequency_hz"]
    limits=config["background_limits"]
    dist,angle,age=(float(limits[k]) for k in ("max_distance_m","max_angle_deg","max_age_ns"))
    if not all(np.isfinite(v) and v>0 for v in (dist,angle,age)):
        raise ValueError("invalid background budgets")
    eligible=[]
    for r in background:
        if (r["identity"]!=identity or r["clock_id"]!=m["clock_id"]
                or tuple(r["settings"])!=settings_key(m)
                or r["timing_validation_id"]!=proof["timing_validation_id"]
                or r["capture_id"]==m["capture_id"]):
            continue
        # Air reference must precede sample and remain within drift budget.
        if r["window_ns"][1]>=proof["possible_window_ns"][0] or proof["possible_window_ns"][1]-r["window_ns"][0]>age:
            continue
        p=_transform(r["T_table_probe"])
        d=np.linalg.norm(t[:3,3]-p[:3,3])+r["translation_bound_m"]+proof["translation_bound_m"]
        a=angle_deg(t,p)+r["orientation_bound_deg"]+proof["orientation_bound_deg"]
        if d<=dist and a<=angle:
            eligible.append((d/dist+a/angle,r))
    if not eligible:raise ValueError("no qualified matching air reference")
    _,air=min(eligible,key=lambda item:item[0])
    cal=config["calibration_by_hz"][str(f)]
    if (cal.get("calibration_id")!=identity["calibration_id"]
            or cal.get("phasor")!="exp(+jwt)" or tuple(cal["settings"])!=settings_key(m)
            or not cal.get("provenance")):
        raise ValueError("calibration mismatch")
    sense,rx,factor=(complex(*cal[k]) for k in ("reference_v_per_a","rx_correction","complex_factor"))
    sigma=float(cal["component_noise_ohm"])
    air_ratio=complex(*air["ratio"])
    if not np.isfinite(air_ratio) or not all(np.isfinite(v) and abs(v)>0 for v in (sense,rx,factor)) or not np.isfinite(sigma) or sigma<=0:
        raise ValueError("invalid complex calibration or air ratio")
    divisor=-2j*np.pi*f*MU0*factor
    y=(e["ratio"]-air_ratio)*sense*rx/divisor
    a=_field_row(t,config["geometry"])
    cell=float(config["spatial_bin_m"])
    if not np.isfinite(cell) or cell<=0:raise ValueError("invalid spatial bin")
    group=":".join(str(int(v)) for v in np.floor(t[:3,3]/cell))
    role="holdout" if int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%4==0 else "fit"
    return {"schema_version":"1.0","mode":"replay","observation_id":m["capture_id"],
        "frequency_hz":f,"spatial_group":group,"role":role,"design_row":a.tolist(),
        "observation":[float(y.real),float(y.imag)],"component_sigma":sigma/abs(divisor),
        "position_table_m":t[:3,3].tolist(),
        **{k:True for k in ("signal_ok","pose_ok","timing_ok","background_ok","calibration_ok","field_model_ok")},
        "provenance":{**proof,**identity,"source_mode":"live_recorded","raw_sha256":c.sha256,
                      "air_capture_id":air["capture_id"],"air_sha256":air["sha256"],
                      "physical_accuracy_validated":False}}
