"""Exact circular-loop and multi-turn coil fields (elliptic integrals).

Independent of prism.coil_field, which sums filament segments. Used for fast batch
evaluation and as a deliberately different forward model in validation. Multi-turn
superposition follows the approach of Ambrus et al. (2021). Air core, uniform
current, no shields, ferrite or winding skin effect.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe, ellipk

from .conventions import positive
from .pose_join import _transform


def loop_field_local(points, radius_m):
    """H per ampere (1/m) at (N,3) local points; current CCW about +z."""
    p = np.atleast_2d(np.asarray(points, float))
    r = float(radius_m)
    rho = np.hypot(p[:, 0], p[:, 1])
    z = p[:, 2]
    q = (r+rho)**2+z**2
    d = (r-rho)**2+z**2
    if np.any(d < (1e-4*r)**2):
        raise ValueError("point on the filament")
    m = 4*r*rho/q
    k, e = ellipk(m), ellipe(m)
    hz = (k+(r*r-rho*rho-z*z)/d*e)/(2*np.pi*np.sqrt(q))
    near = rho < 1e-4*r
    safe = np.where(near, 1.0, rho)
    hr = z/(2*np.pi*safe*np.sqrt(q))*(-k+(r*r+rho*rho+z*z)/d*e)
    hr = np.where(near, 0.75*r*r*z*rho/(r*r+z*z)**2.5, hr)
    out = np.zeros_like(p)
    out[:, 0] = hr*np.where(near, 0, p[:, 0])/safe
    out[:, 1] = hr*np.where(near, 0, p[:, 1])/safe
    # Near the axis use the linear direction to stay continuous.
    if near.any():
        s = 0.75*r*r*z[near]/(r*r+z[near]**2)**2.5
        out[near, 0] = s*p[near, 0]
        out[near, 1] = s*p[near, 1]
    out[:, 2] = hz
    return out


@dataclass(frozen=True)
class CoilGeometry:
    """Winding as a list of (radius_m, axial_offset_m, turns)."""
    loops: tuple

    def __post_init__(self):
        if not self.loops:
            raise ValueError("at least one loop required")
        for r, z, n in self.loops:
            positive(r, "loop radius")
            if not np.isfinite(z) or not np.isfinite(n) or n == 0:
                raise ValueError("invalid loop")

    @classmethod
    def filament(cls, radius_m, turns=1):
        return cls(((float(radius_m), 0.0, float(turns)),))

    @classmethod
    def rectangular_section(cls, inner_radius_m, outer_radius_m, height_m, *, radial=4, axial=4,
                            turns=1):
        """Uniformly filled winding cross-section, total `turns`."""
        a, b = positive(inner_radius_m, "inner radius"), positive(outer_radius_m, "outer radius")
        h = positive(height_m, "height")
        if b <= a or type(radial) is not int or type(axial) is not int or min(radial, axial) < 1:
            raise ValueError("invalid winding section")
        rs = a+(np.arange(radial)+.5)*(b-a)/radial
        zs = (np.arange(axial)+.5)*h/axial-h/2
        n = turns/(radial*axial)
        return cls(tuple((float(r), float(z), float(n)) for r in rs for z in zs))

    @property
    def mean_radius_m(self):
        n = np.array([abs(v[2]) for v in self.loops])
        return float(np.sum(n*np.array([v[0] for v in self.loops]))/n.sum())

    def field_local(self, points):
        p = np.atleast_2d(np.asarray(points, float))
        out = np.zeros_like(p)
        for r, z, n in self.loops:
            out += n*loop_field_local(p-np.array([0, 0, z]), r)
        return out

    def field(self, point_table_m, transforms):
        """H/I (P,3) in the table frame at one point for (P,4,4) coil poses."""
        p = np.asarray(point_table_m, float)
        t = np.asarray(transforms, float)
        if t.ndim == 2:
            t = t[None]
        if p.shape != (3,) or t.shape[1:] != (4, 4):
            raise ValueError("one 3-vector and (P,4,4) transforms required")
        local = np.einsum("pji,pj->pi", t[:, :3, :3], p[None]-t[:, :3, 3])
        return np.einsum("pij,pj->pi", t[:, :3, :3], self.field_local(local))


@dataclass(frozen=True)
class ProbeGeometry:
    """Rigid probe: one TX and one or more RX coils.

    `mono` means the TX coil is also the receiver (pulse-induction detector
    style); otherwise `rx` lists separate receive coils with their own transforms.
    """
    tx: CoilGeometry
    rx: tuple = ()
    T_probe_tx: np.ndarray = None
    T_probe_rx: tuple = ()
    mono: bool = False

    def __post_init__(self):
        object.__setattr__(self, "T_probe_tx", _transform(np.eye(4) if self.T_probe_tx is None else self.T_probe_tx))
        if self.mono:
            if self.rx or self.T_probe_rx:
                raise ValueError("mono-coil probe has no separate RX")
        elif not self.rx or len(self.rx) != len(self.T_probe_rx):
            raise ValueError("each RX coil needs a transform")
        object.__setattr__(self, "T_probe_rx", tuple(_transform(t) for t in self.T_probe_rx))

    @property
    def channels(self):
        return 1 if self.mono else len(self.rx)

    def fields(self, point_table_m, poses):
        """h_tx (P,3) and h_rx (P,C,3) at the object centre, per ampere."""
        p = np.asarray(poses, float)
        if p.ndim != 3 or p.shape[1:] != (4, 4) or not len(p):
            raise ValueError("(P,4,4) poses required")
        htx = self.tx.field(point_table_m, p@self.T_probe_tx)
        if self.mono:
            return htx, htx[:, None, :]
        hrx = np.stack([c.field(point_table_m, p@t) for c, t in zip(self.rx, self.T_probe_rx)], axis=1)
        return htx, hrx

    def design(self, point_table_m, poses):
        """(P*C, 6) rows, channel fastest, columns xx yy zz xy xz yz."""
        htx, hrx = self.fields(point_table_m, poses)
        c = hrx.shape[1]
        a = np.repeat(htx, c, axis=0)
        b = hrx.reshape(-1, 3)
        x, y, z = a.T
        u, v, w = b.T
        return np.column_stack((x*u, y*v, z*w, x*v+y*u, x*w+z*u, y*w+z*v))


def triaxial_rx(radius_m, turns, *, offset_m=(0., 0., 0.)):
    """Three orthogonal small receive coils at one point (Kim et al. 2025 style)."""
    rx, tf = [], []
    for axis_index in range(3):
        t = np.eye(4)
        r = np.eye(3)
        if axis_index == 0:
            r = np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]])
        elif axis_index == 1:
            r = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
        t[:3, :3] = r
        t[:3, 3] = offset_m
        rx.append(CoilGeometry.filament(radius_m, turns))
        tf.append(t)
    return tuple(rx), tuple(tf)


def mqs_domain(frequency_hz, object_size_m, distance_m, *, medium_conductivity_s_m=0.0):
    """Coarse validity flags for the quasi-static dipole model.

    Flags only, not proof. Near-field requires distance << wavelength/(2 pi).
    """
    f, d = positive(frequency_hz, "frequency"), positive(distance_m, "distance")
    a = positive(object_size_m, "object size")
    k = 2*np.pi*f/299792458.0
    skin = np.inf
    if medium_conductivity_s_m > 0:
        skin = 1/np.sqrt(np.pi*f*4e-7*np.pi*medium_conductivity_s_m)
    return {"near_field": bool(k*d < 0.1), "kd": float(k*d),
            "dipole_small_object": bool(a < 0.3*d), "size_over_distance": float(a/d),
            "medium_transparent": bool(d < 0.1*skin)}
