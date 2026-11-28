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
