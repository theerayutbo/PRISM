"""Calibrated dipole-model tensor inversion; not a coil field solver."""
import numpy as np

def design_matrix(h_tx, h_rx):
    """Columns: xx, yy, zz, xy, xz, yz. Fields per ampere, in A/m/A.
    Real quasi-static fields only; known voltage/instrument factors must
    have been removed from observations before inversion.
    """
    a, b = np.asarray(h_tx), np.asarray(h_rx)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        raise ValueError("complex field model is outside this baseline")
    a, b = a.astype(float), b.astype(float)
    if a.ndim != 2 or a.shape[1] != 3 or b.shape != a.shape:
        raise ValueError("expected matching (n, 3) field arrays")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("nonfinite field values")
    x,y,z = a.T
    u,v,w = b.T
    return np.column_stack((x*u,y*v,z*w,x*v+y*u,x*w+z*u,y*w+z*v))

def invert(a, observations, *, max_condition=1e4):
    """One frequency/time gate; return symmetric tensor and diagnostics.
    Threshold is an engineering guard, not an uncertainty guarantee.
    """
    a = np.asarray(a, float)
    y = np.asarray(observations)
    if a.ndim != 2 or a.shape[1] != 6 or y.shape != (len(a),):
        raise ValueError("expected (n,6) design and (n,) observations")
    if len(a) < 6 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(y)):
        raise ValueError("insufficient or invalid data")
    if not np.isfinite(max_condition) or max_condition < 1:
        raise ValueError("invalid condition limit")
    s = np.linalg.svd(a, compute_uv=False)
    rank = np.linalg.matrix_rank(a)
    cond = float(s[0]/s[-1]) if s[-1] > 0 else np.inf
    if rank < 6 or cond > max_condition:
        raise ValueError(f"unobservable or ill-conditioned tensor: rank={rank}, condition={cond}")
    m = np.linalg.lstsq(a, y, rcond=None)[0]
    xx,yy,zz,xy,xz,yz = m
    tensor = np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
    return tensor, {"rank": int(rank), "condition": cond,
                    "singular_values": s, "residual_norm": float(np.linalg.norm(a@m-y))}
