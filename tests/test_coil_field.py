import numpy as np
import pytest
from prism.coil_field import circular_field, checked_field

def test_axis_field():
    r,z=.02,.04
    h=circular_field([0,0,z],np.eye(4),radius_m=r,turns=3)
    expected=3*r*r/(2*(r*r+z*z)**1.5)
    assert np.allclose(h,[0,0,expected],atol=1e-12)

def test_rotation_and_translation():
    t=np.eye(4)
    t[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
    t[:3,3]=[.1,.2,.3]
    h=checked_field([.14,.2,.3],t,{"radius_m":.02})
    assert h[0]>0 and np.linalg.norm(h[1:])<1e-10

def test_near_wire_rejected():
    with pytest.raises(ValueError):
        circular_field([.02,0,0],np.eye(4),radius_m=.02)
