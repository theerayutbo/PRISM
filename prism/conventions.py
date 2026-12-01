"""Shared conventions for every PRISM MPT engine.

* time dependence exp(+jwt); w is angular frequency (rad/s), f is in Hz
* relaxation rates zeta are angular (rad/s = 1/s); tau = 1/zeta
* tensors are the dipole convention m = M H, unit m^3, real symmetric parts
* component order (xx, yy, zz, xy, xz, yz), the order of prism.mpt.design_matrix
* open-circuit RX voltage per TX ampere: -j w mu0 h_rx^T M(w) h_tx

A spectrum with relaxations c_k >= 0 is written
    lambda(w) = c0 + sum_k c_k / (1 + j w / zeta_k)
so lambda(0) = c0 + sum c_k and lambda(inf) = c0. A nonmagnetic object has
lambda(0) = 0 and therefore a negative c0.
"""
import numpy as np

PHASOR = "exp(+jwt)"
UNITS = "m^3"
COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
_ROW = np.array([0, 1, 2, 0, 0, 1])
_COL = np.array([0, 1, 2, 1, 2, 2])


def pack(tensor):
    """(..., 3, 3) symmetric tensor to (..., 6) components."""
    m = np.asarray(tensor)
    if m.shape[-2:] != (3, 3):
        raise ValueError("expected (..., 3, 3) tensor")
    scale = np.max(np.abs(m)) if m.size else 0.0
    if not np.allclose(m, np.swapaxes(m, -1, -2), rtol=1e-8, atol=1e-8*scale):
        raise ValueError("tensor is not symmetric")
    return m[..., _ROW, _COL]


def unpack(components):
    """(..., 6) components to (..., 3, 3) symmetric tensor."""
    v = np.asarray(components)
    if v.shape[-1:] != (6,):
        raise ValueError("expected (..., 6) components")
    out = np.empty(v.shape[:-1]+(3, 3), dtype=v.dtype)
    for i in range(6):
        out[..., _ROW[i], _COL[i]] = v[..., i]
        out[..., _COL[i], _ROW[i]] = v[..., i]
    return out


def axis(values, name, *, increasing=True):
    """Finite, positive, 1-D, strictly increasing axis."""
    a = np.asarray(values, float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"{name} must be a nonempty positive finite 1-D array")
    if increasing and np.any(np.diff(a) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return a


def positive(value, name):
    v = float(value)
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return v


def rotation_angle_deg(a, b):
    """Geodesic angle between two proper rotations."""
    c = (np.trace(np.asarray(a).T@np.asarray(b))-1)/2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def nrmse_percent(measured, reference, *, threshold=0.01):
    """Simic et al. (2023) eigenvalue metric.

    RMSE over the retained gates divided by the mean reference over those gates.
    Gates below `threshold` of the reference maximum are dropped.
    """
    m, r = np.asarray(measured), np.asarray(reference)
    if m.shape != r.shape or m.ndim != 1 or m.size == 0:
        raise ValueError("matching 1-D curves required")
    if not (np.isfinite(m).all() and np.isfinite(r).all()) or not 0 <= threshold < 1:
        raise ValueError("invalid NRMSE input")
    peak = np.max(np.abs(r))
    if peak == 0:
        raise ValueError("zero reference")
    keep = np.abs(r) >= threshold*peak
    mean = np.mean(np.abs(r[keep]))
    return float(100*np.sqrt(np.mean(np.abs(m[keep]-r[keep])**2))/mean)
