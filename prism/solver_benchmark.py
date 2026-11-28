"""Independent nonmagnetic conducting sphere benchmark and mesh comparison.

Magnetoquasistatic, exp(+jwt), SI units. Analytic reference is not FEM.
The benchmark evaluates errors; it never grants mesh/domain evidence.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .physics import MU0


def sphere_tensor(frequency_hz, radius_m, conductivity_s_m):
    """Homogeneous mu_r=1 sphere, dipole convention m=M H."""
    f=np.asarray(frequency_hz,float)
    if not np.isfinite(f).all() or np.any(f<=0):
        raise ValueError("positive frequencies required")
    if not np.isfinite(radius_m) or radius_m<=0 or not np.isfinite(conductivity_s_m) or conductivity_s_m<=0:
        raise ValueError("positive radius and conductivity required")
    x=radius_m*np.sqrt(2j*np.pi*f*MU0*conductivity_s_m)
    # Stable small-argument series avoids cancellation.
    v=np.empty_like(x,dtype=complex)
    small=abs(x)<.05
    z=x[small]
    v[small]=-z*z/15+2*z**4/315-z**6/1575
    z=x[~small]
    v[~small]=3/(z*np.tanh(z))-3/z**2-1
    return (2*np.pi*radius_m**3*v)[...,None,None]*np.eye(3)


def read_native(data_dir, *, native_phasor, native_units):
    p=Path(data_dir)
    omega=np.loadtxt(p/"Frequencies.csv",delimiter=",",ndmin=1)
    m=np.loadtxt(p/"Tensors.csv",delimiter=",",dtype=complex,ndmin=2)
    if (m.shape!=(len(omega),9) or not np.isfinite(m).all() or not np.isfinite(omega).all()
            or np.any(omega<=0) or np.any(np.diff(omega)<=0)):
        raise ValueError("invalid native arrays")
    if native_phasor not in {"exp(+jwt)","exp(-jwt)"} or native_units not in {"m^3","mm^3"}:
        raise ValueError("explicit native conventions required")
    m=m.reshape(-1,3,3)
    if native_phasor=="exp(-jwt)":
        m=m.conj()
    if native_units=="mm^3":
        m=m*1e-9
    return omega/(2*np.pi),m


def errors(candidate,reference):
    a,b=np.asarray(candidate,complex),np.asarray(reference,complex)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=(3,3) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("matching finite tensor spectra required")
    denom=np.linalg.norm(b,axis=(1,2))
    if np.any(denom==0):
        raise ValueError("zero reference norm")
    return (np.linalg.norm(a-b,axis=(1,2))/denom).tolist()


def benchmark(config):
    f,m=read_native(config["candidate_dir"],native_phasor=config["native_phasor"],native_units=config["native_units"])
    out={"frequencies_hz":f.tolist(),"status":"NUMERICAL_DIAGNOSTICS_ONLY",
         "mesh_converged":False,"model_domain_valid":False}
    if config.get("sphere"):
        s=config["sphere"]
        out["analytic_sphere_relative_error"]=errors(m,sphere_tensor(f,s["radius_m"],s["conductivity_s_m"]))
    if config.get("comparison_dir"):
        g,n=read_native(config["comparison_dir"],native_phasor=config["native_phasor"],native_units=config["native_units"])
        if g.shape!=f.shape or not np.allclose(g,f,rtol=1e-9,atol=0):
            raise ValueError("comparison frequency mismatch")
        out["comparison_relative_error"]=errors(m,n)
    if len(out)==4:
        raise ValueError("provide sphere parameters or a comparison run")
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    result=benchmark(json.loads(Path(a.config).read_text()))
    with Path(a.output).open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
