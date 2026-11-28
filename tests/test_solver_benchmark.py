import numpy as np
from prism.physics import MU0
from prism.solver_benchmark import sphere_tensor,errors

def test_low_frequency_limit():
    a=.001; sigma=1e6; f=1.
    m=sphere_tensor(f,a,sigma)
    expected=-2j*np.pi*a**5*(2*np.pi*f)*MU0*sigma/15
    assert np.allclose(m,expected*np.eye(3),rtol=1e-5,atol=1e-30)

def test_perfect_conductor_limit():
    a=.01
    m=sphere_tensor(1e12,a,58e6)
    # Mathematical limit only; not a claim of eddy-current model validity at 1 THz.
    assert np.allclose(m,-2*np.pi*a**3*np.eye(3),rtol=.001,atol=1e-10)

def test_spectral_error():
    m=sphere_tensor([100000,1000000],.01,15e6)
    assert np.allclose(errors(1.1*m,m),[.1,.1])
