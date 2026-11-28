"""Offline stationary-pose FD inversion from calibrated fixed-pose spectra.

No instrument or camera access. Each pose requires its own matched air
background. A known, fixed specimen centre and measured TX/RX offsets are
required. Continuous moving acquisition is deliberately unsupported.
"""
import json
from pathlib import Path
import argparse
import numpy as np

from .physics import MU0
from .pose_join import _transform, coil_transforms
from .coil_field import checked_field
from .mpt import design_matrix
from .physics_validator import quality, compare_reference, recommend_pose


def _pair(x):
    if not isinstance(x,list) or len(x)!=2:
        raise ValueError("complex pair required")
    z=complex(*x)
    if not np.isfinite(z):
        raise ValueError("nonfinite complex value")
    return z


def stationary_pose(records, *, mode, calibration_id, layout_id,
                    max_translation_m, max_angle_deg, max_reprojection_px):
    """Use first accepted pose, reject nonstationary or inconsistent records.
    This checks sampled poses only; the operator must establish stationarity
    throughout the entire EMI acquisition including unobserved intervals.
    """
    limits=(max_translation_m,max_angle_deg,max_reprojection_px)
    if not all(np.isfinite(v) and v>0 for v in limits):
        raise ValueError("positive pose thresholds required")
    if len(records)<3 or mode not in {"mock","live"}:
        raise ValueError("at least three pose records required")
    transforms=[]
    identities=set()
    for r in records:
        if (r.get("schema_version")!="1.0" or r.get("frame_id")!="table"
                or r.get("child_frame_id")!="probe" or r.get("calibration_id")!=calibration_id
                or r.get("layout_id")!=layout_id or (r.get("backend")=="mock")!=(mode=="mock")):
            raise ValueError("pose metadata mismatch")
        e=r["quality"]["reprojection_rms_px"]
        if not np.isfinite(e) or not 0<=e<=max_reprojection_px:
            raise ValueError("pose quality rejected")
        if not r.get("clock_id") or not r.get("session_id"):
            raise ValueError("pose provenance missing")
        identities.add((r["clock_id"],r["session_id"],r["timestamp_ns"]))
        transforms.append(_transform(r["T_table_probe"]))
    if len(identities)!=len(records):
        raise ValueError("duplicate pose record")
    ref=transforms[0]
    for t in transforms[1:]:
        angle=np.degrees(np.arccos(np.clip((np.trace(ref[:3,:3].T@t[:3,:3])-1)/2,-1,1)))
        if np.linalg.norm(t[:3,3]-ref[:3,3])>max_translation_m or angle>max_angle_deg:
            raise ValueError("pose moved outside stationary budget")
    return ref


def _field_row(pose,config):
    tx,rx=coil_transforms(pose,config["T_probe_tx"],config["T_probe_rx"])
    center=config["specimen_center_table_m"]
    htx=checked_field(center,tx,config["tx_loop"])
    hrx=checked_field(center,rx,config["rx_loop"])
    return design_matrix(htx[None,:],hrx[None,:])[0]


def invert_scan(config, *, base_dir="."):
    mode=config["mode"]
    if mode not in {"mock","live"}:
        raise ValueError("unknown mode")
    if config.get("stationary_acquisition_confirmed") is not True:
        raise ValueError("stationary step-and-measure confirmation required")
    for key in ("specimen_id","spatial_calibration_id","layout_id","fixture_id","emi_calibration_id"):
        if not config.get(key):
            raise ValueError(f"missing {key}")
    if mode=="live":
        for key in ("bench_validation_id","spatial_validation_id","field_model_validation_id",
                    "dipole_domain_validation_id","reference_calibration_id"):
            if not config.get(key):
                raise ValueError(f"missing physical validation provenance: {key}")
    poses=config["poses"]
    if len(poses)<7:
        raise ValueError("at least seven stationary poses required for redundancy")
    base=Path(base_dir)
    rows=[]
    seen=set()
    pose_ids=set()
    for p in poses:
        if not p.get("pose_id") or p["pose_id"] in pose_ids:
            raise ValueError("missing or duplicate pose ID")
        pose_ids.add(p["pose_id"])
        if p.get("fixed_during_air_and_sample_confirmed") is not True:
            raise ValueError("matched per-pose background required")
        spectrum=json.loads((base/p["spectrum"]).read_text())
        sid=spectrum.get("session_id")
        if not sid or sid in seen:
            raise ValueError("missing or repeated spectrum session")
        seen.add(sid)
        if (spectrum.get("mode")!=mode or spectrum.get("specimen_id")!=config["specimen_id"]
                or spectrum.get("fixture_id")!=config["fixture_id"]
                or spectrum.get("calibration_id")!=config["emi_calibration_id"]):
            raise ValueError("spectrum identity mismatch")
        pose_records=[json.loads(line) for line in (base/p["pose_log"]).read_text().splitlines() if line.strip()]
        t=stationary_pose(pose_records,mode=mode,calibration_id=config["spatial_calibration_id"],
                          layout_id=config["layout_id"],**config["pose_quality"])
        a=_field_row(t,config)
        byf={}
        for r in spectrum["spectrum"]:
            f=r["frequency_hz"]
            if type(f) is not int or f<=0 or f in byf or r["units"]!="ohm":
                raise ValueError("unique calibrated transfer impedance frequencies required")
            byf[f]=_pair(r["response"])
        rows.append((a,byf))
    freqs=set(rows[0][1])
    if not freqs or any(set(r[1])!=freqs for r in rows):
        raise ValueError("every pose must cover the same frequencies")
    a=np.stack([r[0] for r in rows])
    results=[]
    for f in sorted(freqs):
        cal=config["tensor_calibration_by_hz"][str(f)]
        # exp(+jwt): V_oc/I = -j omega mu0 h_rx^T M h_tx, for
        # positive winding convention. Independently calibrated complex
        # factor accounts for residual receive/load/winding response.
        factor=_pair(cal["complex_factor"])
        sigma_ohm=float(cal["component_noise_ohm"])
        if abs(factor)==0 or not np.isfinite(sigma_ohm) or sigma_ohm<=0:
            raise ValueError("invalid tensor calibration or noise")
        divisor=-2j*np.pi*f*MU0*factor
        y=np.array([r[1][f] for r in rows])/divisor
        q=quality(a,y,sigma_ohm/abs(divisor),**config.get("inversion_quality",{}))
        m=q.pop("tensor")
        for k,v in list(q.items()):
            if isinstance(v,np.ndarray):
                q[k]=v.tolist()
        ref=None
        if m is not None:
            ref=compare_reference(m,config.get("reference_bank",[]),frequency_hz=f,frame_id="table")
        results.append({"frequency_hz":f,"units":"m^3","frame_id":"table","phasor":"exp(+jwt)",
                        "real":None if m is None else m.real.tolist(),
                        "imag":None if m is None else m.imag.tolist(),"quality":q,"reference":ref})
    return {"schema_version":"1.0","mode":mode,"specimen_id":config["specimen_id"],
            "physical_accuracy_validated":False,"model":"circular_filament_dipole",
            "pose_count":len(rows),"spectrum":results}


def rank_candidate_poses(config, existing_poses, candidate_poses, sigma=1.0):
    """Offline geometric guidance; candidate positions must be safe/reachable."""
    a=np.array([_field_row(p,config) for p in existing_poses]).reshape(-1,6)
    b=np.array([_field_row(p,config) for p in candidate_poses]).reshape(-1,6)
    return recommend_pose(a,sigma,b,sigma)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    path=Path(args.config)
    result=invert_scan(json.loads(path.read_text()),base_dir=path.parent)
    with Path(args.output).open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
