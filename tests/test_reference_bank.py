import numpy as np
import pytest
from prism.reference_bank import import_sweep

def fixture(tmp_path):
    m=np.array([[1+2j,.2,0],[.2,3+4j,0],[0,0,5+6j]])
    np.savetxt(tmp_path/"Frequencies.csv",2*np.pi*np.array([100000,1000000]),delimiter=",")
    np.savetxt(tmp_path/"Tensors.csv",np.stack([m.ravel(),2*m.ravel()]),delimiter=",")
    meta={"solver":"MPT-Calculator","reference_id":"r","geometry_id":"g",
          "mesh_sha256":"a"*64,"solver_commit":"b"*40,"convergence_evidence":"synthetic",
          "domain_evidence":"synthetic","provenance":"synthetic test only","mesh_converged":True,
          "model_domain_valid":True,"native_tensor_units":"mm^3","native_phasor":"exp(-jwt)",
          "R_table_object":[[0,-1,0],[1,0,0],[0,0,1]],"conductivity_s_m":15e6,
          "relative_permeability":1,"validated_max_omega_rad_s":1e7}
    return meta,m

def test_native_conversion(tmp_path):
    meta,m=fixture(tmp_path)
    r=import_sweep(tmp_path,meta,[100000])[0]
    R=np.array(meta["R_table_object"])
    assert np.allclose(np.array(r["real"])+1j*np.array(r["imag"]),1e-9*R@m.conj()@R.T,atol=1e-20)
    assert r["frequency_hz"]==100000 and len(r["source_hashes"])==2

def test_refuses_missing_and_domain(tmp_path):
    meta,_=fixture(tmp_path)
    with pytest.raises(ValueError,match="unique exact"):
        import_sweep(tmp_path,meta,[200000])
    (tmp_path/"Eddy-current_breakdown.txt").write_text("omega = 1000000")
    with pytest.raises(ValueError,match="domain"):
        import_sweep(tmp_path,meta,[1000000])
    with pytest.raises(ValueError,match="mesh"):
        import_sweep(tmp_path,dict(meta,mesh_converged=False),[100000])
