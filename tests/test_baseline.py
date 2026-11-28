import numpy as np
import pytest
from prism.physics import skin_depth, screening_frequency, field_at_depth
from prism.signal import phasor, transfer_response, subtract_background
from prism.mpt import design_matrix, invert

def test_skin_depth():
    assert skin_depth(1e6,58e6) == pytest.approx(66.1e-6, rel=.01)
    assert skin_depth(4e6,58e6) == pytest.approx(skin_depth(1e6,58e6)/2)
    f = screening_frequency(.0005,15e6)
    assert skin_depth(f,15e6) == pytest.approx(.0005/3)
    assert abs(field_at_depth(.0005,f,15e6)) == pytest.approx(np.exp(-3))
    with pytest.raises(ValueError):
        skin_depth(0,58e6)

def test_phasor_and_transfer():
    t = np.arange(2048)/125e6
    f = 1.123e6
    carrier = np.exp(2j*np.pi*f*t)
    current = .02*np.exp(.3j)
    h = .5-.2j
    i = np.real(current*carrier)+.001
    v = np.real(h*current*carrier)-.01
    assert phasor(t,i,f) == pytest.approx(current)
    assert transfer_response(t,v,i,f,min_current_a=.001) == pytest.approx(h)
    assert subtract_background(h,.1j) == pytest.approx(.5-.3j)
    with pytest.raises(ValueError):
        transfer_response(t,v,np.zeros_like(i),f,min_current_a=.001)

def test_tensor():
    rng = np.random.default_rng(7)
    tx,rx = rng.normal(size=(49,3)),rng.normal(size=(49,3))
    truth = np.array([[1+.2j,.1,.2],[.1,2-.1j,.4],[.2,.4,3+.5j]])
    y = np.einsum("ni,ij,nj->n",rx,truth,tx)
    tensor,d = invert(design_matrix(tx,rx),y)
    assert np.allclose(tensor,truth)
    assert d["rank"] == 6 and d["residual_norm"] < 1e-10

def test_reject_fixed_tx():
    rng = np.random.default_rng(1)
    tx = np.tile([0,0,1.],(20,1))
    a = design_matrix(tx,rng.normal(size=(20,3)))
    with pytest.raises(ValueError):
        invert(a,np.zeros(20))
