import numpy as np
import pytest
from prism.physics_validator import quality,compare_reference,recommend_pose

def test_geometry_and_redundancy():
    assert quality(np.eye(6)[:5],np.ones(5),.01)["status"]=="REMEASURE_GEOMETRY"
    assert quality(np.eye(6),np.ones(6),.01)["status"]=="ADD_REDUNDANCY"
    scores=recommend_pose(np.eye(6)[:5],.01,np.eye(6),.01)
    assert scores[0]["candidate_index"]==5 and scores[0]["rank"]==6

def test_quality_and_reference():
    a=np.vstack([np.eye(6),np.eye(6)])
    m=np.array([1+.2j,2+.3j,3+.4j,.1,.2,.3])*1e-6
    result=quality(a,a@m,1e-8)
    assert result["status"]=="INVERSION_CONSISTENT"
    assert np.allclose(result["tensor"].diagonal(),m[:3])
    r=result["tensor"]
    ref={"frequency_hz":1e6,"frame_id":"table","units":"m^3","phasor":"exp(+jwt)",
         "mesh_converged":True,"model_domain_valid":True,"reference_id":"synthetic",
         "provenance":"unit test, not FEM","real":r.real.tolist(),"imag":r.imag.tolist()}
    def compare(refs):
        return compare_reference(r,refs,frequency_hz=1e6,frame_id="table")["status"]
    assert compare([ref])=="REFERENCE_CONSISTENT"
    assert compare([dict(ref,frequency_hz=2e6)])=="REFERENCE_UNAVAILABLE"
    assert compare([dict(ref,mesh_converged=False)])=="REFERENCE_UNAVAILABLE"
    assert compare([dict(ref,real=(r.real*2).tolist())])=="INVESTIGATE_MODEL_OR_MEASUREMENT"
    y=a@m; y[0]+=1e-5
    assert quality(a,y,1e-8)["status"]=="CHECK_MEASUREMENT"

def test_invalid_noise():
    with pytest.raises(ValueError):
        quality(np.eye(6),np.ones(6),0)
