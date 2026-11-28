"""Air-core circular-loop magnetostatic model in SI units.

H per ampere in 1/m. Model thin filament loops, not PCB traces,
ferrite, shields, cable currents, or high-frequency parasitics.
"""
import numpy as np
from .pose_join import _transform


def circular_field(point_table_m, T_table_coil, *, radius_m, turns=1, segments=256,
                   min_wire_clearance_m=0.001):
    """Biot-Savart H/I at a point; positive current is CCW about local +z."""
    p=np.asarray(point_table_m,float)
    t=_transform(T_table_coil)
    if p.shape!=(3,) or not np.isfinite(p).all():
        raise ValueError("point must be finite 3-vector")
    if not np.isfinite(radius_m) or radius_m<=0 or type(turns) is not int or turns<1:
        raise ValueError("invalid loop geometry")
    if type(segments) is not int or not 32<=segments<=8192:
        raise ValueError("invalid quadrature resolution")
    if not np.isfinite(min_wire_clearance_m) or min_wire_clearance_m<=0:
        raise ValueError("positive wire clearance required")
    local=t[:3,:3].T@(p-t[:3,3])
    clearance=np.hypot(np.hypot(*local[:2])-radius_m,local[2])
    if clearance<min_wire_clearance_m:
        raise ValueError("point too close to filament")
    theta=(np.arange(segments)+.5)*2*np.pi/segments
    r=radius_m*np.column_stack((np.cos(theta),np.sin(theta),np.zeros(segments)))
    dl=radius_m*(2*np.pi/segments)*np.column_stack((-np.sin(theta),np.cos(theta),np.zeros(segments)))
    delta=local-r
    h=turns/(4*np.pi)*np.sum(np.cross(dl,delta)/np.linalg.norm(delta,axis=1)[:,None]**3,axis=0)
    return t[:3,:3]@h


def checked_field(point, transform, coil, *, relative_tolerance=1e-4):
    """Check quadrature convergence only, not physical model validity."""
    if not np.isfinite(relative_tolerance) or relative_tolerance<=0:
        raise ValueError("invalid tolerance")
    a=circular_field(point,transform,segments=256,**coil)
    b=circular_field(point,transform,segments=512,**coil)
    error=np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-15)
    if error>relative_tolerance:
        raise ValueError("loop quadrature not converged")
    return b
