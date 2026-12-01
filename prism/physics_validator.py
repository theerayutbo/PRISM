"""Offline FD-MPT quality and reference comparison, no hardware or FEM execution.

All observations are calibrated to y = A @ m in one common frame. Components:
xx, yy, zz, xy, xz, yz; SI m^3; exp(+j omega t). Noise sigma is the
standard deviation of each real/imaginary observation component, assumed
independent in this initial diagnostic. Thresholds are engineering settings,
not calibrated probabilities.
"""
import numpy as np

def _matrix(a):
    a=np.asarray(a)
    if np.iscomplexobj(a) or a.ndim!=2 or a.shape[1]!=6 or not np.isfinite(a).all():
        raise ValueError("expected finite real (n,6) design")
    return a.astype(float)

def _noise(sigma,n):
    s=np.broadcast_to(np.asarray(sigma,float),(n,))
    if not np.all(np.isfinite(s)&(s>0)):
        raise ValueError("positive finite component noise required")
    return s

def _tensor(m):
    xx,yy,zz,xy,xz,yz=m
    return np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])

def _components(m):
    m=np.asarray(m,complex)
    if m.shape!=(3,3) or not np.isfinite(m).all() or not np.allclose(m,m.T,rtol=1e-8,atol=0):
        raise ValueError("expected finite complex symmetric tensor")
    return m[[0,1,2,0,0,1],[0,1,2,1,2,2]]

def quality(a,y,sigma,*,max_condition=1e4,max_normalized_rms=2.0):
    """Weighted unconstrained inversion; no simulation prior.
    Returns descriptive diagnostics. Does not establish physical accuracy.
    """
    a=_matrix(a)
    y=np.asarray(y,complex)
    if y.shape!=(len(a),) or not np.isfinite(y).all():
        raise ValueError("invalid observations")
    if not np.isfinite(max_condition) or max_condition<1 or not np.isfinite(max_normalized_rms) or max_normalized_rms<=0:
        raise ValueError("invalid thresholds")
    w=_noise(sigma,len(a))
    b=a/w[:,None]
    rank=int(np.linalg.matrix_rank(b)) if len(b) else 0
    cond=float(np.linalg.cond(b)) if len(b)>=6 and rank==6 else None
    out={"rank":rank,"condition":cond,"n_observations":len(a),
         "tensor":None,"normalized_residual_rms":None,"component_std_noise_only":None}
    if rank<6 or cond is None or cond>max_condition:
        return dict(out,status="REMEASURE_GEOMETRY")
    m=np.linalg.lstsq(b,y/w,rcond=None)[0]
    # SVD-based inverse information avoids squaring conditioning numerically.
    _,s,vh=np.linalg.svd(b,full_matrices=False)
    std=np.sqrt(np.sum((vh.T/s)**2,axis=1))
    out.update(tensor=_tensor(m),component_std_noise_only=std)
    if len(a)<=6:
        return dict(out,status="ADD_REDUNDANCY")
    rms=float(np.linalg.norm((a@m-y)/w)/np.sqrt(2*(len(a)-6)))
    out["normalized_residual_rms"]=rms
    return dict(out,status="CHECK_MEASUREMENT" if rms>max_normalized_rms else "INVERSION_CONSISTENT")

def compare_reference(measured,references,*,frequency_hz,frame_id,
                      reference_relative_tolerance=0.15):
    """Compare against independently prepared matched reference candidates.
    Input records must use exact matching frequency, common physical frame,
    SI units and phasor convention. Relative distance is descriptive, not
    likelihood; tolerance is provisional. References outside validated
    frequency/mesh domain are not eligible. Do not fit the reference on the
    same data and then call this independent validation.
    """
    m=_tensor(_components(measured))
    if not np.isfinite(frequency_hz) or frequency_hz<=0 or not frame_id:
        raise ValueError("frequency and frame required")
    if not np.isfinite(reference_relative_tolerance) or reference_relative_tolerance<=0:
        raise ValueError("positive tolerance required")
    distances=[]
    for ref in references:
        if (ref.get("frequency_hz")!=frequency_hz or ref.get("frame_id")!=frame_id
            or ref.get("units")!="m^3" or ref.get("phasor")!="exp(+jwt)"
            or ref.get("mesh_converged") is not True or ref.get("model_domain_valid") is not True
            or not ref.get("reference_id") or not ref.get("provenance")):
            continue
        r=_tensor(_components(np.asarray(ref["real"])+1j*np.asarray(ref["imag"])))
        norm=float(np.linalg.norm(r))
        if norm==0:
            continue
        d=float(np.linalg.norm(m-r)/norm)
        distances.append({"reference_id":ref["reference_id"],"relative_frobenius_error":d})
    distances.sort(key=lambda x:x["relative_frobenius_error"])
    if not distances:
        return {"status":"REFERENCE_UNAVAILABLE","candidates":[]}
    return {"status":"REFERENCE_CONSISTENT" if distances[0]["relative_frobenius_error"]<=reference_relative_tolerance
            else "INVESTIGATE_MODEL_OR_MEASUREMENT","candidates":distances}

def recommend_pose(a,sigma,candidate_rows,candidate_sigma):
    """Rank candidates by rank then smallest singular value (E-optimal).
    Candidate field rows must come from a validated coil field model and
    reachable safe poses. No physical position or motion is commanded.
    """
    a=_matrix(a)
    b=_matrix(candidate_rows)
    if not len(b):
        raise ValueError("candidate rows required")
    w=_noise(sigma,len(a)); v=_noise(candidate_sigma,len(b))
    scores=[]
    for i,row in enumerate(b):
        aug=np.vstack([a/w[:,None],row/v[i]])
        s=np.linalg.svd(aug,compute_uv=False)
        rank=int(np.linalg.matrix_rank(aug))
        scores.append({"candidate_index":i,"rank":rank,
                       "weakest_observable_singular_value":float(s[rank-1]) if rank else 0.0})
    return sorted(scores,key=lambda x:(x["rank"],x["weakest_observable_singular_value"]),reverse=True)


# ---------------------------------------------------------------- relaxation physics

RELAXATION_FLAGS = {
    "IDENTIFIABILITY_NOT_ASSESSED": "no identifiability assessment is attached to the result",
    "UNBOUNDED_SLOW_RELAXATION": "pulse data without a physics bound: slower relaxations cannot be excluded",
    "PRIOR_CONTRADICTED": "the data need relaxations slower or larger than the stated object allows",
    "UNOBSERVABLE_SLOW_RANGE": "physically possible relaxations would not have been seen",
    "DATA_SETS_CONTRADICT": "jointly assessed data sets cannot come from one object",
    "RELAXATION_MODEL_MISFIT": "the relaxation model does not describe the data",
    "PERMEABILITY_NOT_TESTED": "a pulse cannot test that the object is nonmagnetic; mu_r 1.1 costs about 10 percent, 1.3 about 25",
    "DC_LIMIT_ASSUMED": "the DC limit is an assumption that the stated object does not imply",
    "DC_LIMIT_CONTRADICTED": "the spectrum does not allow the assumed DC limit",
    "PART_OF_BAND_IDENTIFIED": "the absolute spectrum is identified in part of the band only",
    "AXIS_NOT_IDENTIFIED": "at least one principal value is not identified against its own size",
    "STEP_DECAY_CONDITIONAL": "the step-off decay is conditional at some times",
    "SLOWEST_MODE_UNSEEN": "the slowest mode of the stated object lies below the observable range",
    "ABSOLUTE_SPECTRUM_UNIDENTIFIED": "the absolute spectrum is not identified in any part of the band",
    "AMPLITUDE_ABOVE_BOUND": "a fitted principal amplitude exceeds that of the enclosing sphere",
    "TERMS_OUTSIDE_PHYSICS": "fitted terms are slower than the physics bound allows",
    "TERMS_NOT_RECONSTRUCTED": "the model holds terms outside the observable range; they are not measurements",
    "FEM_BANK_BELOW_BOUND": "a reference object relaxes slower than its own enclosing sphere: check geometry or sweep",
    "FEM_BANK_DISAGREES": "the FEM bank and the stated inner sphere do not overlap",
}
RELAXATION_BLOCKING = {"IDENTIFIABILITY_NOT_ASSESSED", "DATA_SETS_CONTRADICT", "RELAXATION_MODEL_MISFIT",
                       "DC_LIMIT_CONTRADICTED", "UNBOUNDED_SLOW_RELAXATION", "PRIOR_CONTRADICTED",
                       "ABSOLUTE_SPECTRUM_UNIDENTIFIED", "AMPLITUDE_ABOVE_BOUND", "TERMS_OUTSIDE_PHYSICS"}


def _dc_fits(result):
    """Whether an assumed DC limit lies inside what the spectrum itself allows."""
    from .identifiability import fit_profile
    if result.evidence is None:
        return True
    q=result.quality["identifiability"]
    u=np.asarray(q["frame"])
    low=q["ranges"]["excluded_slow_below"] or q["window"][0]/1000
    for i,k in enumerate(("p1","p2","p3")):
        d=result.evidence[k]
        if not d.offset.shape[1]:
            continue
        p=fit_profile(d,low_rate=low,delta_chi2=9.0)
        lo,_,hi=p.functional(np.zeros(p.k),offset=1.0)
        want=float(u[:,i]@result.dc_limit@u[:,i])
        slack=.03*d.scale
        if want<lo-slack or want>hi+slack:
            return False
    return True


def validate_relaxation(result,*,amplitude_margin=0.05,significant=0.02):
    """Check a unified result against the physics of eddy-current relaxations.

    Reports flags, the observable and unobservable ranges and what to measure next.
    `passed` means no blocking flag: the reported absolute quantities are identified
    under the stated assumptions. It does not certify physical accuracy.
    """
    q=result.quality.get("identifiability")
    if q is None:
        return {"passed":False,"flags":["IDENTIFIABILITY_NOT_ASSESSED"],"blocking":["IDENTIFIABILITY_NOT_ASSESSED"],
                "meaning":{"IDENTIFIABILITY_NOT_ASSESSED":RELAXATION_FLAGS["IDENTIFIABILITY_NOT_ASSESSED"]},
                "reason":result.quality.get("identifiability_error"),"ranges":None,"recommendations":[],"physical_accuracy_validated":False}
    r,b=q["ranges"],q["bounds"]
    flags=[]
    if result.domain=="td" and r["excluded_slow_below"] is None:
        flags.append("UNBOUNDED_SLOW_RELAXATION")
    tests=q.get("tests") or {}
    if (tests.get("prior") or {}).get("contradicted"):
        flags.append("PRIOR_CONTRADICTED")
    if (tests.get("consistency") or {}).get("inconsistent"):
        flags.append("DATA_SETS_CONTRADICT")
    if (result.quality.get("relaxation") or {"ok":True}).get("ok") is not True:
        flags.append("RELAXATION_MODEL_MISFIT")
    nonmagnetic=b is not None and b["dc_max_m3"]<=.02*b["amplitude_max_m3"]
    if result.domain=="td" and nonmagnetic:
        flags.append("PERMEABILITY_NOT_TESTED")
    if result.dc_limit is not None and not nonmagnetic:
        flags.append("DC_LIMIT_ASSUMED")
    if result.domain=="fd" and result.dc_limit is not None and not _dc_fits(result):
        flags.append("DC_LIMIT_CONTRADICTED")
    if q["status"].get("absolute")!="identified" and result.quality.get("absolute_identified"):
        flags.append("PART_OF_BAND_IDENTIFIED")
    if any(v.get(k,"identified")!="identified" for v in (q.get("principal") or {}).values()
           for k in ("absolute_real","imaginary")):
        flags.append("AXIS_NOT_IDENTIFIED")
    if q["status"].get("step_decay") not in (None,"identified"):
        flags.append("STEP_DECAY_CONDITIONAL")
    if r["unobservable_slow"] is not None:
        flags.append("UNOBSERVABLE_SLOW_RANGE")
    if b is not None and b["upper_hard"] is not None and r["observable"] is not None and b["upper_hard"]<r["observable"][0]:
        flags.append("SLOWEST_MODE_UNSEEN")
    if not result.quality.get("absolute_identified"):
        flags.append("ABSOLUTE_SPECTRUM_UNIDENTIFIED")
    if result.model is not None:
        c=np.asarray(result.model.C)
        z=np.asarray(result.model.zeta)
        size=np.linalg.norm(c,axis=(1,2))
        total=max(float(size.sum()),1e-300)
        # Without a bound in force the sum over a grid fit means little on the slow side.
        if b is not None and r["excluded_slow_below"] is not None:
            top=float(np.linalg.eigvalsh(c.sum(0))[-1])
            # Noise and scale errors are allowed for by the margin and the stated std.
            if result.domain=="fd" and result.component_std is not None:
                top-=3*float(np.max(result.component_std))
            if top>b["amplitude_max_m3"]*(1+amplitude_margin):
                flags.append("AMPLITUDE_ABOVE_BOUND")
            slow=z<b["lower"]*.95
            if r["excluded_slow_below"] is not None and size[slow].sum()>significant*total and result.domain=="td":
                flags.append("TERMS_OUTSIDE_PHYSICS")
        if r["observable"] is not None:
            out=(z<r["observable"][0]*.999)|(z>r["observable"][1]*1.001)
        else:
            out=np.ones(len(z),bool)
        if size[out].sum()>significant*total:
            flags.append("TERMS_NOT_RECONSTRUCTED")
    if b is not None:
        fem=b.get("fem") or {}
        if any(x["status"]=="USED" and not x["respects_physics_bound"] for x in fem.get("cases",[])):
            flags.append("FEM_BANK_BELOW_BOUND")
        env=(b.get("plausible_slowest") or {})
        if env.get("fem_note"):
            flags.append("FEM_BANK_DISAGREES")
    block=[f for f in flags if f in RELAXATION_BLOCKING]
    return {"passed":not block,"flags":flags,"blocking":block,"meaning":{f:RELAXATION_FLAGS[f] for f in flags},
            "ranges":{k:r[k] for k in ("observable","unobservable_slow","unobservable_fast","excluded_slow_below")},
            "recommendations":q["recommendations"],"physical_accuracy_validated":False}
