"""Import MPT-Calculator full/POD sweep CSVs without running FEM.

Upstream format reviewed: FullSave.py, PODSave.py, TensorPlotter.py.
Native Frequencies.csv is angular frequency (rad/s); Tensors.csv is N x 9
complex row-major tensor coefficients. Explicit units, phasor and orientation
are required from the operator's simulation manifest.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {name}")
    return float(value)


def import_sweep(data_dir, metadata, target_frequencies_hz):
    """Convert only matched frequency rows, never interpolate/extrapolate.

    Missing/invalid frequency coverage aborts import. All mesh/domain flags
    are externally documented evidence, not verified by this function.
    """
    base=Path(data_dir)
    fp,tp=base/"Frequencies.csv",base/"Tensors.csv"
    if metadata.get("solver")!="MPT-Calculator":
        raise ValueError("solver identity required")
    for key in ("reference_id","geometry_id","mesh_sha256","solver_commit",
                "convergence_evidence","domain_evidence","provenance"):
        if not isinstance(metadata.get(key),str) or not metadata[key]:
            raise ValueError(f"missing {key}")
    if not re.fullmatch(r"[0-9a-f]{40}",metadata["solver_commit"]) or not re.fullmatch(
        r"[0-9a-f]{64}",metadata["mesh_sha256"]
    ):
        raise ValueError("full solver commit and mesh SHA-256 required")
    if metadata.get("mesh_converged") is not True or metadata.get("model_domain_valid") is not True:
        raise ValueError("independent mesh and model-domain evidence required")
    if metadata.get("native_tensor_units") not in {"m^3","mm^3"}:
        raise ValueError("explicit tensor units required")
    phase=metadata.get("native_phasor")
    if phase not in {"exp(+jwt)","exp(-jwt)"}:
        raise ValueError("explicit native phasor required")
    rotation=np.asarray(metadata["R_table_object"],float)
    if (rotation.shape!=(3,3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-7)
            or not np.isclose(np.linalg.det(rotation),1,atol=1e-7)):
        raise ValueError("proper object-to-table rotation required")
    _positive(metadata["conductivity_s_m"],"conductivity")
    _positive(metadata["relative_permeability"],"permeability")
    max_omega=_positive(metadata["validated_max_omega_rad_s"],"validated angular frequency")
    # The optional upstream breakdown marker can only tighten the supplied limit.
    marker=base/"Eddy-current_breakdown.txt"
    if marker.exists():
        match=re.fullmatch(r"\s*omega\s*=\s*([0-9.eE+-]+)\s*",marker.read_text())
        if not match:
            raise ValueError("unrecognized eddy-current domain marker")
        max_omega=min(max_omega,_positive(float(match[1]),"breakdown frequency"))
    omega=np.loadtxt(fp,delimiter=",",ndmin=1)
    raw=np.loadtxt(tp,delimiter=",",dtype=complex,ndmin=2)
    if (omega.ndim!=1 or raw.shape!=(len(omega),9) or not len(omega)
            or not np.isfinite(omega).all() or np.any(omega<=0)
            or np.any(np.diff(omega)<=0) or not np.isfinite(raw).all()):
        raise ValueError("invalid native sweep arrays")
    targets=list(target_frequencies_hz)
    if not targets or any(type(f) is not int or f<=0 for f in targets) or len(set(targets))!=len(targets):
        raise ValueError("positive unique integer target frequencies required")
    hashes={"Frequencies.csv":_hash(fp),"Tensors.csv":_hash(tp)}
    if marker.exists():
        hashes[marker.name]=_hash(marker)
    result=[]
    for f in sorted(targets):
        w=2*np.pi*f
        if w>max_omega:
            raise ValueError(f"{f} Hz exceeds validated model domain")
        indices=np.flatnonzero(np.isclose(omega,w,rtol=1e-9,atol=0))
        if len(indices)!=1:
            raise ValueError(f"no unique exact angular-frequency row for {f} Hz")
        m=raw[indices[0]].reshape(3,3)
        scale=max(float(np.linalg.norm(m)),1e-300)
        if np.linalg.norm(m-m.T)>1e-8*scale:
            raise ValueError("native tensor is not symmetric")
        m=(m+m.T)/2
        if phase=="exp(-jwt)":
            m=m.conj()
        if metadata["native_tensor_units"]=="mm^3":
            m=m*1e-9
        m=rotation@m@rotation.T
        m=(m+m.T)/2
        result.append({"reference_id":metadata["reference_id"],"frequency_hz":f,
            "frame_id":"table","units":"m^3","phasor":"exp(+jwt)",
            "real":m.real.tolist(),"imag":m.imag.tolist(),"mesh_converged":True,
            "model_domain_valid":True,"provenance":metadata["provenance"],
            "native_omega_rad_s":float(omega[indices[0]]),"source_hashes":hashes,
            "simulation_metadata":dict(metadata)})
    return result


def load_bank(path):
    bank=json.loads(Path(path).read_text())
    if not isinstance(bank,list) or not bank:
        raise ValueError("nonempty reference list required")
    seen=set()
    for r in bank:
        key=(r["reference_id"],r["frequency_hz"],r["frame_id"])
        if key in seen:
            raise ValueError("duplicate reference/frequency/frame")
        seen.add(key)
    return bank


def build_bank(manifest, *, base_dir="."):
    """Build a multi-case bank from previously computed FEM sweeps."""
    base=Path(base_dir)
    targets=manifest["frequencies_hz"]
    runs=manifest["runs"]
    if not isinstance(runs,list) or not runs:
        raise ValueError("at least one simulation run required")
    records=[]
    seen=set()
    for run in runs:
        meta=json.loads((base/run["metadata"]).read_text())
        rows=import_sweep(base/run["data_dir"],meta,targets)
        for r in rows:
            key=(r["reference_id"],r["frequency_hz"],r["frame_id"])
            if key in seen:
                raise ValueError("duplicate reference/frequency/frame")
            seen.add(key)
            records.append(r)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir")
    p.add_argument("--metadata")
    p.add_argument("--frequencies",nargs="+",type=int)
    p.add_argument("--manifest",help="Multi-run reference bank manifest")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if a.manifest:
        if a.data_dir or a.metadata or a.frequencies:
            p.error("--manifest cannot be combined with single-sweep options")
        m=Path(a.manifest)
        rows=build_bank(json.loads(m.read_text()),base_dir=m.parent)
    else:
        if not (a.data_dir and a.metadata and a.frequencies):
            p.error("--data-dir, --metadata and --frequencies required")
        rows=import_sweep(a.data_dir,json.loads(Path(a.metadata).read_text()),a.frequencies)
    with Path(a.output).open("x",encoding="utf8") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
    print(f"Imported {len(rows)} reference tensors; FEM not executed")


if __name__=="__main__":
    main()
