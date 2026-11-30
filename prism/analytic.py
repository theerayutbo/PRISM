"""Analytic conducting-sphere references. Not FEM and not measurement.

The permeable-sphere spectrum is the classical magnetoquasistatic solution
(Wait 1951). Its poles give an exact discrete relaxation spectrum, which is
what the DSRF code is validated against.
"""
from dataclasses import dataclass

import numpy as np

from .conventions import axis, positive
from .physics import MU0


def sphere_spectrum(omega, radius_m, conductivity_s_m, mu_r=1.0):
    """Scalar lambda(w) in m^3 with exp(+jwt) for a homogeneous sphere."""
    w = np.asarray(omega, float)
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("positive angular frequency required")
    a = positive(radius_m, "radius")
    s = positive(conductivity_s_m, "conductivity")
    m = positive(mu_r, "relative permeability")
    x = a*np.sqrt(1j*w*MU0*m*s)
    # x*coth(x); tanh saturates to 1 long before overflow matters.
    xc = np.empty_like(x)
    small = np.abs(x) < 0.05
    z = x[small]
    xc[small] = 1+z**2/3-z**4/45+2*z**6/945
    xc[~small] = x[~small]/np.tanh(x[~small])
    if np.isclose(m, 1.0, rtol=0, atol=1e-12):
        v = np.empty_like(x)
        v[small] = -z**2/15+2*z**4/315-z**6/1575
        big = x[~small]
        v[~small] = 3*xc[~small]/big**2-3/big**2-1
        return 2*np.pi*a**3*v
    num = (2*m+1)*xc-(1+x**2)-2*m
    den = (m-1)*xc+(1+x**2)-m
    return 2*np.pi*a**3*num/den


def sphere_relaxations(radius_m, conductivity_s_m, mu_r=1.0, n=400):
    """Exact first n poles: (zeta rad/s, c m^3, c0 m^3)."""
    from scipy.optimize import brentq
    a = positive(radius_m, "radius")
    s = positive(conductivity_s_m, "conductivity")
    m = positive(mu_r, "relative permeability")
    if type(n) is not int or n < 1:
        raise ValueError("positive pole count required")
    tau = MU0*m*s*a*a
    if np.isclose(m, 1.0, rtol=0, atol=1e-12):
        y = np.pi*np.arange(1, n+1)
    else:
        def d(q):
            return (m-1)*q*np.cos(q)+(1-q*q-m)*np.sin(q)
        roots = []
        k = 0
        while len(roots) < n and k < 4*n+40:
            # Sample each half period finely enough to isolate one root.
            lo, hi = max(1e-6, k*np.pi/2), (k+1)*np.pi/2
            grid = np.linspace(lo, hi, 9)
            values = np.array([d(q) for q in grid])
            for i in range(8):
                if values[i]*values[i+1] < 0:
                    roots.append(brentq(d, grid[i], grid[i+1], xtol=1e-13, rtol=8.9e-16))
            k += 1
        # q = 0 is a removable double root, not a pole.
        y = np.array([q for q in roots if q > 1e-3][:n])
    num = (2*m+1)*y*np.cos(y)-(1-y*y+2*m)*np.sin(y)
    dden = (m-1)*(np.cos(y)-y*np.sin(y))-2*y*np.sin(y)+(1-y*y-m)*np.cos(y)
    zeta = y*y/tau
    residue = 2*np.pi*a**3*num*(-2*y)/(tau*dden)
    return zeta, residue/zeta, -2*np.pi*a**3


def sphere_dc(radius_m, mu_r=1.0):
    """Magnetostatic limit lambda(0)."""
    return 4*np.pi*positive(radius_m, "radius")**3*(mu_r-1)/(mu_r+2)


@dataclass(frozen=True)
class RelaxationTensor:
    """Ground-truth tensor M(w) = C0 + sum C_k / (1 + j w / zeta_k)."""
    zeta: np.ndarray
    C: np.ndarray
    C0: np.ndarray

    def __post_init__(self):
        z = axis(self.zeta, "zeta")
        c, c0 = np.asarray(self.C, float), np.asarray(self.C0, float)
        if c.shape != (len(z), 3, 3) or c0.shape != (3, 3):
            raise ValueError("tensor relaxation shape mismatch")
        if not np.allclose(c, c.swapaxes(1, 2)) or not np.allclose(c0, c0.T):
            raise ValueError("relaxation tensors must be symmetric")

    def fd(self, omega):
        w = np.asarray(omega, float)
        g = 1/(1+1j*w[:, None]/self.zeta[None, :])
        return self.C0[None]+np.einsum("wk,kij->wij", g, self.C)

    def td(self, t_s, weight=None):
        t = np.asarray(t_s, float)
        if np.any(t <= 0):
            raise ValueError("time-domain tensor is defined for t > 0")
        g = self.zeta[None]*np.exp(-t[:, None]*self.zeta[None])
        if weight is not None:
            g = g*np.asarray(weight, float)[None]
        return np.einsum("tk,kij->tij", g, self.C)


def synthetic_object(*, scale_m=.01, conductivity_s_m=3e7, aspect=(1., .7, .45),
                     n_poles=6, rotation=None, twist_deg=0.0, dc=None):
    """Anisotropic synthetic truth built from scaled sphere poles.

    Not a solution of Maxwell's equations for any real body. `twist_deg` rotates
    the eigenframe of successive poles, which breaks the common-eigenvector
    assumption on purpose.
    """
    r = np.eye(3) if rotation is None else np.asarray(rotation, float)
    if r.shape != (3, 3) or not np.allclose(r.T@r, np.eye(3), atol=1e-9):
        raise ValueError("proper rotation required")
    base, amp, _ = sphere_relaxations(scale_m, conductivity_s_m, 1.0, n_poles)
    aspect = np.asarray(aspect, float)
    zeta, tensors = [], []
    for j in range(3):
        for k in range(n_poles):
            th = np.radians(twist_deg)*k
            q = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
            v = r@q[:, j]
            zeta.append(base[k]/aspect[j]**2)
            tensors.append(amp[k]*aspect[j]**3*np.outer(v, v))
    order = np.argsort(zeta, kind="stable")
    zeta = np.asarray(zeta)[order]
    tensors = np.asarray(tensors)[order]
    # Coincident rates are merged so the axis stays strictly increasing.
    keep_z, keep_c = [zeta[0]], [tensors[0]]
    for z, c in zip(zeta[1:], tensors[1:]):
        if z-keep_z[-1] <= 1e-9*z:
            keep_c[-1] = keep_c[-1]+c
        else:
            keep_z.append(z)
            keep_c.append(c)
    c = np.asarray(keep_c)
    dc = np.zeros((3, 3)) if dc is None else np.asarray(dc, float)
    return RelaxationTensor(np.asarray(keep_z), c, dc-c.sum(0))


@dataclass(frozen=True)
class ClosedFormObject:
    """Anisotropic test body: one closed-form sphere response per principal axis.

    Not a solution for a real ellipsoid. Its spectrum is the coth expression, i.e. an
    infinite relaxation series, so it is not a member of any finite DSRF family. Parts
    with different rotations make the principal axes turn with frequency.
    """
    parts: tuple                     # ((radii (3,), conductivity, rotation (3,3)), ...)
    poles: int = 1500

    def fd(self, omega):
        w = np.asarray(omega, float)
        out = np.zeros((len(w), 3, 3), complex)
        for radii, sigma, rot in self.parts:
            lam = np.stack([sphere_spectrum(w, a, sigma) for a in radii], axis=1)
            out += np.einsum("ij,wj,kj->wik", rot, lam, rot)
        return (out+out.swapaxes(1, 2))/2

    def td(self, t_s):
        t = np.asarray(t_s, float)
        if np.any(t <= 0):
            raise ValueError("time-domain tensor is defined for t > 0")
        out = np.zeros((len(t), 3, 3))
        for radii, sigma, rot in self.parts:
            lam = np.empty((len(t), 3))
            for j, a in enumerate(radii):
                z, c, _ = sphere_relaxations(a, sigma, 1.0, self.poles)
                lam[:, j] = (c*z*np.exp(-np.minimum(t[:, None]*z, 700))).sum(1)
            out += np.einsum("ij,tj,kj->tik", rot, lam, rot)
        return (out+out.swapaxes(1, 2))/2
