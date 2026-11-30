"""Time-domain MPT inversion: gates x poses -> M(t), position, orientation, eigenvalues.

Model per gate and pose:  u = mu0 I_ref h_rx^T M_eff(t) h_tx,  M_eff in m^3/s.
M_eff includes the finite-pulse factor and the RX chain; convert with
`relaxation_model`, never by relabelling it as the ideal step response.

Two nonlinear solvers:
  "tensor"  variable projection. Only the position is nonlinear; every gate keeps a
            free symmetric tensor, so no common-eigenvector assumption is made.
  "frame"   Simic et al. (2023): position and one orientation are nonlinear and the
            eigenvalues are solved per gate with lambda >= 0.

Mono-coil data constrain depth weakly. Diagnostics say when the position is not
identifiable; a returned number without that flag is not a localisation claim.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.spatial.transform import Rotation

from .coil_models import ProbeGeometry
from .conventions import pack, positive, unpack
from .dsrf import eigen_report, fit_tensor_td, tensor_draws
from .physics import MU0


@dataclass(frozen=True)
class TDData:
    """Gated voltages at the RX coil. v, sigma: (G, P, C)."""
    center_s: np.ndarray
    edges_s: np.ndarray
    v: np.ndarray
    sigma: np.ndarray
    poses: np.ndarray
    reference_a: np.ndarray          # (P,)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        v, s = np.asarray(self.v, float), np.asarray(self.sigma, float)
        g, p, c = v.shape
        if s.shape != v.shape or not np.isfinite(v).all() or not np.all(np.isfinite(s) & (s > 0)):
            raise ValueError("finite data with positive sigma required")
        if np.asarray(self.center_s).shape != (g,) or np.asarray(self.edges_s).shape != (g, 2):
            raise ValueError("gate axis mismatch")
        if np.asarray(self.poses).shape != (p, 4, 4) or np.asarray(self.reference_a).shape != (p,):
            raise ValueError("pose axis mismatch")
        if np.any(np.asarray(self.reference_a) <= 0):
            raise ValueError("positive reference current required")

    def scaled(self):
        """y = u/(mu0 I_ref), (G, P*C), and its sigma."""
        k = (MU0*np.asarray(self.reference_a))[None, :, None]
        g = self.v.shape[0]
        return (self.v/k).reshape(g, -1), (self.sigma/k).reshape(g, -1)


def assemble(gate_list, poses, reference_a, *, meta=None, pool_sigma=True):
    """Combine per-pose prism.td_signal.Gates. Gates missing at any pose are dropped."""
    if len(gate_list) != len(poses) or not gate_list:
        raise ValueError("one gate set per pose")
    # Time zero differs by a sub-sample per pose, so match gates by nominal centre.
    ref = min(gate_list, key=lambda g: len(g.center))
    picks = []
    for g in gate_list:
        j = [int(np.argmin(np.abs(np.log(g.center/c)))) for c in ref.center]
        if any(abs(np.log(g.center[q]/c)) > .05 for q, c in zip(j, ref.center)):
            raise ValueError("gate layouts are not compatible across poses")
        picks.append(j)
    v = np.stack([g.v[:, j].T for g, j in zip(gate_list, picks)], axis=1)
    s = np.stack([g.sigma[:, j].T for g, j in zip(gate_list, picks)], axis=1)
    if pool_sigma:
        # A per-pose sigma from few repeats is noisy: lift it to the median over poses.
        s = np.maximum(s, np.median(s, axis=1, keepdims=True))
    center = np.mean([g.center[j] for g, j in zip(gate_list, picks)], axis=0)
    edges = np.mean([g.edges[j] for g, j in zip(gate_list, picks)], axis=0)
    return TDData(center, edges, v, s, np.asarray(poses, float), np.asarray(reference_a, float),
                  dict(meta or {}))


# ---------------------------------------------------------------- linear part

def design_quality(a):
    s = np.linalg.svd(a, compute_uv=False)
    rank = int(np.sum(s > s[0]*max(a.shape)*np.finfo(float).eps)) if s[0] > 0 else 0
    return {"rank": rank, "condition": float(s[0]/s[-1]) if rank == a.shape[1] else None,
            "singular_values": s}


def solve_linear(data, probe, position_m, *, max_condition=1e4, nonnegative=False):
    """Weighted tensor per gate at a known object position.

    nonnegative=True additionally projects each tensor to PSD (TD responses decay
    from nonnegative relaxations); the unconstrained covariance is still reported.
    Raises when the geometry is rank deficient instead of returning a minimum-norm
    tensor that looks plausible.
    """
    a = probe.design(position_m, data.poses)
    y, s = data.scaled()
    q = design_quality(a)
    if q["rank"] < 6 or q["condition"] is None or q["condition"] > max_condition:
        raise ValueError(f"tensor not observable: rank={q['rank']}, condition={q['condition']}")
    m, std, cov, rms, noise = [], [], [], [], []
    n = len(a)
    for k in range(len(y)):
        b = a/s[k][:, None]
        x, *_ = np.linalg.lstsq(b, y[k]/s[k], rcond=None)
        _, sv, vh = np.linalg.svd(b, full_matrices=False)
        r = np.sqrt(np.sum((b@x-y[k]/s[k])**2)/max(n-6, 1))
        c = (vh.T/sv**2)@vh
        noise.append(np.sqrt(np.diag(c)))
        # Birge scaling: a residual above the noise widens the stated uncertainty.
        c = c*max(1.0, r)**2
        cov.append(c)
        std.append(np.sqrt(np.diag(c)))
        rms.append(r)
        m.append(x)
    tensors = unpack(np.asarray(m))
    if nonnegative:
        w, v = np.linalg.eigh(tensors)
        tensors = (v*np.maximum(w, 0)[:, None, :])@np.swapaxes(v, 1, 2)
    return {"tensors": tensors, "component_std": np.asarray(std), "noise_std": np.asarray(noise), "covariance": np.asarray(cov),
            "normalized_rms": np.asarray(rms), "rank": q["rank"], "condition": q["condition"],
            "singular_values": q["singular_values"], "position_m": np.asarray(position_m, float),
            "observations": n, "nonnegative_projection": bool(nonnegative)}


def _compress(y, s, modes):
    """Whiten by gate and keep the leading spatial modes. Exact if sigma = g(t) p(x)."""
    gate = np.sqrt(np.mean(s**2, axis=1))
    pos = np.sqrt(np.mean((s/gate[:, None])**2, axis=0))
    w = y/gate[:, None]/pos[None]
    u, sv, _ = np.linalg.svd(w.T, full_matrices=False)
    k = min(modes, len(sv))
    return u[:, :k]*sv[:k], pos, float(np.sum(sv[k:]**2)), gate


# ---------------------------------------------------------------- nonlinear part

def initial_positions(data, bounds, *, depths=6):
    """Horizontal start at the strongest response, several depths inside the bounds."""
    y, _ = data.scaled()
    g = data.v.shape[1]
    strength = np.sum(np.abs(y), axis=0).reshape(g, -1).max(1)
    w = strength**2
    xy = (w[:, None]*data.poses[:, :2, 3]).sum(0)/w.sum()
    lo, hi = np.asarray(bounds, float)
    xy = np.clip(xy, lo[:2]+1e-6, hi[:2]-1e-6)
    z = np.linspace(lo[2], hi[2], depths+2)[1:-1]
    return [np.array([xy[0], xy[1], q]) for q in z]


def solve_position(data, probe, bounds, *, modes=4, starts=None, max_std_m=.005, max_condition=1e4):
    """Variable-projection position estimate with identifiability diagnostics.

    bounds: ((xmin,ymin,zmin),(xmax,ymax,zmax)) table frame, the operator's prior.
    """
    lo, hi = (np.asarray(v, float) for v in bounds)
    if lo.shape != (3,) or hi.shape != (3,) or np.any(hi <= lo):
        raise ValueError("invalid position bounds")
    y, s = data.scaled()
    u, pos, dropped, gate = _compress(y, s, modes)
    n = u.shape[0]
    if n < 10:
        raise ValueError("too few observations for position and tensor")

    def residual(r):
        a = probe.design(r, data.poses)/pos[:, None]
        nc = np.linalg.norm(a, axis=0)
        # An unexcited component has a zero column; SVD keeps the basis finite.
        q, sv, _ = np.linalg.svd(a/np.where(nc > 0, nc, 1.0), full_matrices=False)
        q = q[:, sv > sv[0]*1e-10]
        return (u-q@(q.T@u)).ravel()

    scale = (hi-lo)/10
    runs = []
    for x0 in (starts if starts is not None else initial_positions(data, bounds)):
        x0 = np.clip(np.asarray(x0, float), lo+1e-9, hi-1e-9)
        try:
            sol = least_squares(residual, x0, bounds=(lo, hi), x_scale=scale, xtol=1e-12, ftol=1e-12)
        except ValueError:
            continue
        runs.append(sol)
    if not runs:
        raise ValueError("no position start converged")
    runs.sort(key=lambda v: v.cost)
    best = runs[0]
    k = u.shape[1]
    dof = max(n*k-6*k-3, 1)
    chi2 = 2*best.cost/dof
    jtj = best.jac.T@best.jac
    sv = np.linalg.svd(best.jac/1.0, compute_uv=False)
    if sv[-1] <= sv[0]*1e-10:
        cov = np.full((3, 3), np.inf)
    else:
        cov = np.linalg.inv(jtj)*max(chi2, 1.0)
    std = np.sqrt(np.diag(cov))
    on_bound = bool(np.any(best.x-lo < 1e-6*(hi-lo)) or np.any(hi-best.x < 1e-6*(hi-lo)))
    # A second, distant minimum with nearly the same cost means ambiguity.
    ambiguous = any(np.linalg.norm(r.x-best.x) > max(3*np.nanmax(std), 1e-3)
                    and r.cost < best.cost+2*max(chi2, 1.0) for r in runs[1:])
    a = probe.design(best.x, data.poses)
    q = design_quality(a)
    ok = (np.isfinite(std).all() and std.max() <= positive(max_std_m, "max_std_m") and not on_bound
          and not ambiguous and q["condition"] is not None and q["condition"] <= max_condition)
    return {"position_m": best.x, "covariance_m2": cov, "std_m": std, "reduced_chi2": float(chi2),
            "on_bound": on_bound, "ambiguous": bool(ambiguous), "identifiable": bool(ok),
            "rank": q["rank"], "condition": q["condition"], "starts": len(runs),
            "jacobian_condition": float(sv[0]/sv[-1]) if sv[-1] > 0 else np.inf,
            "discarded_mode_energy": dropped}


def _frame_columns(probe, r, rot, poses):
    htx, hrx = probe.fields(r, poses)
    c = hrx.shape[1]
    return (np.repeat(htx, c, axis=0)@rot)*(hrx.reshape(-1, 3)@rot)


def solve_frame(data, probe, bounds, *, start_position, start_rotation=None, max_nfev=200):
    """Common-eigenvector NLS with nonnegative eigenvalues per gate."""
    lo, hi = (np.asarray(v, float) for v in bounds)
    y, s = data.scaled()
    r0 = np.eye(3) if start_rotation is None else np.asarray(start_rotation, float)
    v0 = Rotation.from_matrix(r0).as_rotvec()
    x0 = np.r_[np.clip(start_position, lo+1e-9, hi-1e-9), np.zeros(3)]

    def inner(x):
        rot = Rotation.from_rotvec(x[3:]).as_matrix()@Rotation.from_rotvec(v0).as_matrix()
        a = _frame_columns(probe, x[:3], rot, data.poses)
        lam = np.empty((len(y), 3))
        res = np.empty_like(y)
        for k in range(len(y)):
            b = a/s[k][:, None]
            nc = np.linalg.norm(b, axis=0)
            q, _ = nnls(b/nc, y[k]/s[k])
            lam[k] = q/nc
            res[k] = b@lam[k]-y[k]/s[k]
        return lam, res, rot

    limit = np.radians(60)
    sol = least_squares(lambda x: inner(x)[1].ravel(), x0,
                        bounds=(np.r_[lo, [-limit]*3], np.r_[hi, [limit]*3]),
                        x_scale=np.r_[(hi-lo)/10, [.2]*3], max_nfev=max_nfev)
    lam, res, rot = inner(sol.x)
    dof = max(res.size-3*len(y)-6, 1)
    chi2 = 2*sol.cost/dof
    sv = np.linalg.svd(sol.jac, compute_uv=False)
    if sv[-1] > sv[0]*1e-9:
        cov = np.linalg.inv(sol.jac.T@sol.jac)*max(chi2, 1.0)
        std = np.sqrt(np.diag(cov))
    else:
        std = np.full(6, np.inf)
    # Axes whose eigenvalues coincide have no defined orientation.
    order = np.argsort(-lam.sum(0), kind="stable")
    lam, rot = lam[:, order], rot[:, order]
    if np.linalg.det(rot) < 0:
        rot = rot*np.array([1, 1, -1])
    total = np.linalg.norm(lam, axis=0)
    gaps = [float(np.linalg.norm(lam[:, i]-lam[:, i+1])/max(total[i], 1e-300)) for i in (0, 1)]
    return {"position_m": sol.x[:3], "position_std_m": std[:3], "orientation_std_rad": std[3:],
            "rotation_table_object": rot, "eigenvalues": lam, "reduced_chi2": float(chi2),
            "relative_gaps": gaps, "orientation_identifiable": bool(min(gaps) > .05 and np.all(np.isfinite(std[3:]))
                                                                    and np.max(std[3:]) < .2),
            "evaluations": int(sol.nfev)}


def position_uncertainty(data, probe, position, covariance, *, draws=40, seed=0):
    """Tensor spread caused by position uncertainty alone (Monte Carlo)."""
    if not np.isfinite(covariance).all():
        raise ValueError("finite position covariance required")
    rng = np.random.default_rng(seed)
    out = []
    for r in rng.multivariate_normal(position, covariance, size=draws):
        try:
            out.append(solve_linear(data, probe, r, max_condition=1e8)["tensors"])
        except ValueError:
            continue
    if len(out) < draws//2:
        raise ValueError("position draws are mostly unobservable")
    return np.std(pack(np.asarray(out)), axis=0, ddof=1)


def pose_uncertainty(data, probe, position, *, position_std_m, angle_std_deg, draws=40, seed=0):
    """Tensor spread caused by independent pose errors of the stated size.

    The caller must supply measured tracking uncertainty. Spatial-Tracking-MCP
    returns no covariance until it is validated.
    """
    from dataclasses import replace
    from .simulate import perturb_poses
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        p = perturb_poses(data.poses, position_std_m=position_std_m, angle_std_deg=angle_std_deg, rng=rng)
        try:
            out.append(solve_linear(replace(data, poses=p), probe, position, max_condition=1e8)["tensors"])
        except ValueError:
            continue
    if len(out) < draws//2:
        raise ValueError("pose draws are mostly unobservable")
    return np.std(pack(np.asarray(out)), axis=0, ddof=1)


def rx_pole_factor(zeta, pole_hz, order=2):
    """Gain of `order` coincident real RX poles on exp(-zeta t), after their own decay.

    Valid for zeta well below the pole; faster terms are inseparable from the
    receiver and are rejected.
    """
    z = np.asarray(zeta, float)
    wc = 2*np.pi*positive(pole_hz, "RX pole")
    x = z/wc
    if np.any(x >= 0.9):
        raise ValueError("relaxation is not separable from the receiver pole")
    return (1-x)**(-float(order))


def _relaxation_setup(center_s, factor, rx_pole_hz, rx_order, per_decade, min_rate=None):
    from .dsrf import time_grid_to_zeta

    def grid(slow):
        z = time_grid_to_zeta(center_s, per_decade=per_decade, extend_slow=slow)
        if min_rate is not None and min_rate > z[0]:
            # A stated lower bound replaces the candidates below it.
            z = np.r_[min_rate, z[z > min_rate*1.02]]
        z = z if rx_pole_hz is None else z[z < 0.5*2*np.pi*rx_pole_hz]
        if len(z) < 4:
            raise ValueError("fewer than four candidate rates between the stated bound and the first gate or the receiver: "
                             "the object decays too fast for these gates")
        return z

    def weight(q):
        f = np.asarray(factor(q), float)
        return f if rx_pole_hz is None else f*rx_pole_factor(q, rx_pole_hz, rx_order)
    return grid, weight


def relaxation_model(center_s, edges_s, tensors, *, factor, sigma=None, rx_pole_hz=None,
                     rx_order=2, dc_limit=None, per_decade=8, iterations=6000, min_rate=None):
    """Tensor DSRF of gated M_eff(t), undoing the pulse factor and the RX poles.

    factor: callable zeta -> finite-pulse factor from measured current.
    Returns a TensorDSRF whose td() is the ideal step-off response.
    """
    grid, weight = _relaxation_setup(center_s, factor, rx_pole_hz, rx_order, per_decade, min_rate)
    return fit_tensor_td(center_s, tensors, zeta=grid(0.0), sigma=sigma, weight=weight, edges=edges_s,
                         dc_limit=dc_limit, iterations=iterations)


def relaxation_draws(center_s, edges_s, tensors, component_std, *, factor, sigma, slow_decades=0.3,
                     rx_pole_hz=None, rx_order=2, per_decade=8, iterations=6000, n=16, min_rate=None):
    """(zeta, C draws) of a bootstrap that lets relaxations slower than the last gate back in.

    The data cannot exclude such terms, so the spread and the offset of these draws from
    the point fit belong to the uncertainty.
    """
    grid, weight = _relaxation_setup(center_s, factor, rx_pole_hz, rx_order, per_decade, min_rate)
    wide = fit_tensor_td(center_s, tensors, zeta=grid(slow_decades), sigma=sigma, weight=weight, edges=edges_s,
                         iterations=iterations)
    c, _ = tensor_draws(wide, center_s, tensors, component_std, domain="td", weight=weight, edges=edges_s, n=n)
    return wide.zeta, c


def invert(data, probe, *, position_m=None, bounds=None, method="tensor", max_condition=1e4,
           max_position_std_m=.005, seed=0):
    """End-to-end TD inversion. Known position is linear; otherwise `bounds` is required."""
    if not isinstance(probe, ProbeGeometry):
        raise ValueError("ProbeGeometry required")
    if method not in {"tensor", "frame"}:
        raise ValueError("method must be tensor or frame")
    loc = frame = None
    if position_m is None:
        if bounds is None:
            raise ValueError("bounds required when the position is unknown")
        loc = solve_position(data, probe, bounds, max_std_m=max_position_std_m, max_condition=max_condition)
        position = loc["position_m"]
    else:
        position = np.asarray(position_m, float)
    lin = solve_linear(data, probe, position, max_condition=max_condition)
    rep = eigen_report(lin["tensors"])
    if method == "frame":
        box = bounds if bounds is not None else (position-1e-6, position+1e-6)
        frame = solve_frame(data, probe, box, start_position=position, start_rotation=rep["frame"])
        position = frame["position_m"]
        lin = solve_linear(data, probe, position, max_condition=max_condition)
        rep = eigen_report(lin["tensors"])
    var = lin["component_std"]**2
    if loc is not None and np.isfinite(loc["covariance_m2"]).all():
        var = var+position_uncertainty(data, probe, position, loc["covariance_m2"], seed=seed)**2
    return {"center_s": data.center_s, "edges_s": data.edges_s, "tensors": lin["tensors"],
            "component_std": np.sqrt(var), "linear": lin, "location": loc, "frame": frame, "eigen": rep,
            "position_m": position, "position_known": position_m is not None,
            "units": "m^3/s", "quantity": "effective step-off response including pulse factor and RX chain",
            "physical_accuracy_validated": False}
