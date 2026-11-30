"""Discrete spectrum of relaxation frequencies (DSRF) and FD/TD transformation.

Method after Simic, Ambrus and Bilas (2023), DOI 10.1109/TIM.2023.3293556, with
additions that are not in that paper: regularisation choice, uncertainty,
identifiability limits, and a tensor-valued fit with positive semidefinite terms.

    lambda(w) = c0 + sum_k c_k / (1 + j w / zeta_k),   c_k >= 0
    lambda(t) = sum_k c_k zeta_k exp(-zeta_k t),       t > 0

The c0 term becomes c0*delta(t). It never appears in off-time data, so no TD
fit can recover it without outside information (`dc_limit`).

A dense relaxation grid is an ill-posed basis. Individual (c_k, zeta_k) pairs are
not unique under noise. Curves inside the observed band are the supported output.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls

from .conventions import axis, pack, positive, unpack


# ---------------------------------------------------------------- grids

def relaxation_grid(omega, *, per_decade=12, extend_decades=0.5, extend_slow=2.5, mode="log"):
    """Candidate zeta (rad/s).

    mode="sweep" uses the sweep frequencies themselves (K = N, as in the paper).
    mode="log" is a log grid: `per_decade` inside the sweep and `extend_decades` above it,
    4 per decade for `extend_slow` decades below it. The slow extension is essential: a
    relaxation slower than the sweep adds a constant to Re(lambda), and without a slow
    candidate a fixed DC limit would force that constant onto in-band terms.
    """
    w = axis(omega, "omega")
    if mode == "sweep":
        return w.copy()
    if mode != "log":
        raise ValueError("grid mode must be 'log' or 'sweep'")
    per = positive(per_decade, "per_decade")
    for v in (extend_decades, extend_slow):
        if not np.isfinite(v) or not 0 <= v <= 4:
            raise ValueError("extension must be within 0 to 4 decades")
    lo, hi = np.log10(w[0]), np.log10(w[-1])+extend_decades
    main = np.linspace(lo, hi, max(2, int(np.ceil((hi-lo)*per))+1))
    slow = lo-np.arange(int(np.ceil(extend_slow*4)), 0, -1)/4 if extend_slow > 0 else np.empty(0)
    return 10**np.r_[slow, main]


def refine_grid(zeta, c, *, points=6):
    """Add `points` log-spaced candidates on each side of every active term.

    A fixed grid cannot represent a pole that falls between two nodes; the error
    shows up at late gates where that pole dominates. Only inserts inside the
    existing range, and keeps all previous candidates.
    """
    z = axis(zeta, "zeta")
    c = np.asarray(c, float)
    if c.shape != z.shape or type(points) is not int or points < 1:
        raise ValueError("matching coefficients and a positive point count required")
    peak = np.max(np.abs(c))
    if peak == 0:
        return z
    lz = np.log(z)
    extra = []
    for i in np.flatnonzero(np.abs(c) > 1e-7*peak):
        lo = lz[max(i-1, 0)]
        hi = lz[min(i+1, len(z)-1)]
        extra.append(np.linspace(lo, lz[i], points+2)[1:-1])
        extra.append(np.linspace(lz[i], hi, points+2)[1:-1])
    merged = np.unique(np.concatenate([lz]+extra))
    keep = np.r_[True, np.diff(merged) > 1e-6]
    return np.exp(merged[keep])


def time_grid_to_zeta(t_s, *, per_decade=12, extend_decades=0.3, extend_slow=0.0):
    """Candidate zeta visible in gates t: from 1/t_last to a little beyond 1/t_first.

    Relaxations slower than 1/t_last look like an offset in the decay and add an almost
    constant real part to the spectrum. They are excluded from point estimates by
    default; `extend_slow` adds them back for conservative uncertainty.
    """
    t = axis(t_s, "t")
    if t.size < 2:
        raise ValueError("at least two gates required")
    lo, hi = -np.log10(t[-1])-extend_slow, -np.log10(t[0])+extend_decades
    return np.logspace(lo, hi, max(2, int(np.ceil((hi-lo)*per_decade))+1))


def fd_kernel(omega, zeta):
    """N x K complex kernel 1/(1 + j w / zeta)."""
    w, z = axis(omega, "omega"), axis(zeta, "zeta")
    return 1/(1+1j*w[:, None]/z[None])


def td_kernel(t_s, zeta, weight=None, edges=None):
    """T x K real kernel w_k zeta exp(-zeta t), no overflow, underflow is zero.

    With `edges` (T,2), the kernel is averaged over each gate instead of being
    sampled at t, so wide gates carry no centre-time bias.
    """
    t, z = axis(t_s, "t"), axis(zeta, "zeta")
    if edges is None:
        g = z[None]*np.exp(-np.minimum(t[:, None]*z[None], 745.0))
    else:
        e = np.asarray(edges, float)
        if e.shape != (len(t), 2) or not np.isfinite(e).all() or np.any(e[:, 0] < 0) or np.any(e[:, 1] <= e[:, 0]):
            raise ValueError("gate edges must be (T,2) with 0 <= start < stop")
        a, width = e[:, :1], (e[:, 1]-e[:, 0])[:, None]
        g = np.exp(-np.minimum(a*z[None], 745.0))*(-np.expm1(-width*z[None]))/width
    if weight is not None:
        v = np.asarray(weight, float)
        if v.shape != z.shape or not np.isfinite(v).all():
            raise ValueError("pulse weight must match zeta")
        g = g*v[None]
    return g


# ---------------------------------------------------------------- results

@dataclass(frozen=True)
class DSRF:
    """Scalar relaxation model. c0 is None when the data cannot identify it."""
    zeta: np.ndarray
    c: np.ndarray
    c0: float | None
    band_rad_s: tuple
    source: str
    diagnostics: dict = field(default_factory=dict)

    @property
    def active(self):
        peak = np.max(np.abs(self.c)) if self.c.size else 0.0
        return np.abs(self.c) > 1e-9*peak if peak > 0 else np.zeros(self.c.shape, bool)

    def fd(self, omega, *, include_c0=True):
        w = np.atleast_1d(np.asarray(omega, float))
        out = (self.c[None]/(1+1j*w[:, None]/self.zeta[None])).sum(1)
        if include_c0:
            if self.c0 is None:
                raise ValueError("c0 is not identifiable from these data")
            out = out+self.c0
        return out

    def fd_minus_dc(self, omega):
        """lambda(w) - lambda(0): identifiable without c0."""
        w = np.atleast_1d(np.asarray(omega, float))
        x = 1j*w[:, None]/self.zeta[None]
        return -(self.c[None]*x/(1+x)).sum(1)

    def td(self, t_s, weight=None):
        return td_kernel(t_s, self.zeta, weight)@self.c

    def merged(self, *, gap_decades=0.15):
        """Collapse neighbouring active terms into (zeta, c) clusters."""
        idx = np.flatnonzero(self.active)
        if not len(idx):
            return np.empty(0), np.empty(0)
        groups = [[idx[0]]]
        for i in idx[1:]:
            if np.log10(self.zeta[i]/self.zeta[groups[-1][-1]]) <= gap_decades:
                groups[-1].append(i)
            else:
                groups.append([i])
        z, c = [], []
        for g in groups:
            total = self.c[g].sum()
            z.append(np.exp((self.c[g]*np.log(self.zeta[g])).sum()/total))
            c.append(total)
        return np.array(z), np.array(c)


@dataclass(frozen=True)
class TensorDSRF:
    """M(w) = C0 + sum C_k/(1+jw/zeta_k), each C_k symmetric PSD."""
    zeta: np.ndarray
    C: np.ndarray
    C0: np.ndarray | None
    band_rad_s: tuple
    source: str
    diagnostics: dict = field(default_factory=dict)

    def fd(self, omega, *, include_c0=True):
        w = np.atleast_1d(np.asarray(omega, float))
        g = 1/(1+1j*w[:, None]/self.zeta[None])
        out = np.einsum("wk,kij->wij", g, self.C)
        if include_c0:
            if self.C0 is None:
                raise ValueError("C0 is not identifiable from these data")
            out = out+self.C0[None]
        return out

    def fd_minus_dc(self, omega):
        w = np.atleast_1d(np.asarray(omega, float))
        x = 1j*w[:, None]/self.zeta[None]
        return -np.einsum("wk,kij->wij", x/(1+x), self.C)

    def td(self, t_s, weight=None):
        return np.einsum("tk,kij->tij", td_kernel(t_s, self.zeta, weight), self.C)


# ---------------------------------------------------------------- NNLS core

def _solve(a, b, ridge, signed):
    """min |a x - b|^2 + ridge d^2 |x|^2, x >= 0 except the columns in `signed`.

    d is the largest column norm, so `ridge` is dimensionless and the penalty acts on
    the physical coefficients. Barely visible relaxations (small columns) are then
    held small instead of growing to fit noise. A signed column is split into +/-.
    """
    norm = np.linalg.norm(a, axis=0)
    ok = norm > 1e-12*np.max(norm)
    x = np.zeros(a.shape[1])
    if not ok.any():
        raise ValueError("no observable relaxation column")
    g = a[:, ok]/norm[ok]
    sg = signed[ok]
    cols = [g, -g[:, sg]]
    big = np.hstack(cols)
    if ridge > 0:
        n = g.shape[1]
        eye = np.diag(np.max(norm)/norm[ok])
        pen = np.sqrt(ridge)*np.hstack([eye, -eye[:, sg]])
        big = np.vstack([big, pen])
        rhs = np.r_[b, np.zeros(n)]
    else:
        rhs = b
    y, _ = nnls(big, rhs, maxiter=60*big.shape[1])
    n = g.shape[1]
    sol = y[:n].copy()
    sol[sg] -= y[n:]
    x[ok] = sol/norm[ok]
    return x, ok


def _dof(a, x, ridge):
    """Effective parameters of the active set under the ridge."""
    act = np.abs(x) > 0
    if not act.any():
        return 0.0
    g = a[:, act]/np.max(np.linalg.norm(a, axis=0))
    s = np.linalg.svd(g, compute_uv=False)
    return float(np.sum(s**2/(s**2+ridge))) if ridge > 0 else float(np.sum(s > s[0]*1e-12))


def _choose_ridge(a, b, signed, ridge, sigma_known):
    if ridge is None:
        return 0.0, "none"
    if isinstance(ridge, (int, float)) and not isinstance(ridge, bool):
        if not np.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be nonnegative")
        return float(ridge), "fixed"
    grid = np.logspace(-12, 0, 25)
    n = len(b)
    if ridge == "gcv":
        best = None
        for r in grid:
            x, _ = _solve(a, b, r, signed)
            rss = float(np.sum((a@x-b)**2))
            den = n-_dof(a, x, r)
            if den <= 0:
                continue
            score = n*rss/den**2
            if best is None or score < best[0]*(1-1e-9):
                best = (score, r)
        if best is None:
            raise ValueError("GCV could not select a ridge")
        return best[1], "gcv"
    if ridge == "discrepancy":
        if not sigma_known:
            raise ValueError("discrepancy principle requires sigma")
        chosen = grid[0]
        for r in grid:
            x, _ = _solve(a, b, r, signed)
            if np.sum((a@x-b)**2) <= n:
                chosen = r
        return float(chosen), "discrepancy"
    raise ValueError("ridge must be None, a number, 'gcv' or 'discrepancy'")


def identifiability(kernel, sigma=None):
    """Singular spectrum of a (row-weighted) kernel.

    `numerical_rank` counts directions above 1e-10 of the largest. If `sigma` is
    given the kernel is first divided by it, and `modes_above_noise` counts
    directions in which a unit coefficient changes the data by more than one
    standard deviation.
    """
    k = np.asarray(kernel)
    if np.iscomplexobj(k):
        k = np.vstack([k.real, k.imag])
    if sigma is not None:
        k = k/np.broadcast_to(np.asarray(sigma, float), (k.shape[0],))[:, None]
    s = np.linalg.svd(k, compute_uv=False)
    out = {"singular_values": s, "numerical_rank": int(np.sum(s > 1e-10*s[0])),
           "parameters": int(k.shape[1]),
           "condition": float(s[0]/s[-1]) if s[-1] > 0 else np.inf}
    if sigma is not None:
        out["modes_above_noise"] = int(np.sum(s > 1))
    return out


# ---------------------------------------------------------------- scalar fits

def _component_sigma(sigma, n, scale):
    if sigma is None:
        return None
    s = np.broadcast_to(np.asarray(sigma, float), (n,))
    if not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("positive finite sigma required")
    return s/scale


def _refined(once, zeta, refine):
    if type(refine) is not int or not 0 <= refine <= 8:
        raise ValueError("refine must be 0 to 8")
    fit = once(zeta)
    # A ridge solution is spread over the grid, so there is no pole to zoom into.
    for _ in range(refine if fit.diagnostics["ridge"] == 0 else 0):
        new = once(refine_grid(fit.zeta, fit.c))
        if new.diagnostics["relative_residual"] > fit.diagnostics["relative_residual"]*1.001:
            break
        fit = new
    return fit


def fit_fd(omega, values, *, zeta=None, sigma=None, ridge=None, dc_limit=None,
           allow_negative=False, refine=3):
    """NNLS fit of a complex spectrum. `sigma` is per real/imag component.

    `refine` adds candidates around active terms, up to that many passes, and
    stops if the residual grows. 0 keeps the supplied grid exactly.

    dc_limit fixes lambda(0) (0 for a nonmagnetic object). Otherwise c0 is a free
    signed parameter, equivalent to the paper's "add a real constant" step.
    """
    w = axis(omega, "omega")
    y = np.asarray(values, complex)
    if y.shape != w.shape or not np.isfinite(y).all():
        raise ValueError("matching finite spectrum required")
    z = relaxation_grid(w) if zeta is None else axis(zeta, "zeta")
    return _refined(lambda q: _fit_fd_once(w, y, q, sigma, ridge, dc_limit, allow_negative), z, refine)


def _fit_fd_once(w, y, z, sigma, ridge, dc_limit, allow_negative):
    scale = float(np.max(np.abs(y)))
    if scale == 0:
        raise ValueError("zero spectrum")
    k = fd_kernel(w, z)
    target = y/scale
    if dc_limit is None:
        a = np.hstack([np.ones((len(w), 1)), k])
        signed = np.r_[True, np.full(len(z), bool(allow_negative))]
    else:
        if not np.isfinite(dc_limit):
            raise ValueError("finite dc_limit required")
        target = target-float(dc_limit)/scale
        a = k-1
        signed = np.full(len(z), bool(allow_negative))
    ar = np.vstack([a.real, a.imag])
    br = np.r_[target.real, target.imag]
    s = _component_sigma(sigma, len(w), scale)
    if s is not None:
        row = np.r_[s, s]
        ar, br = ar/row[:, None], br/row
    bn = np.linalg.norm(br)
    r, rule = _choose_ridge(ar, br, signed, ridge, s is not None)
    x, ok = _solve(ar, br, r, signed)
    if dc_limit is None:
        c0, c = x[0]*scale, x[1:]*scale
    else:
        c = x*scale
        c0 = float(dc_limit)-float(c.sum())
    res = ar@x-br
    dof = _dof(ar, x, r)
    diag = {"relative_residual": float(np.linalg.norm(res)/bn) if bn > 0 else 0.0,
            "reduced_chi2": float(np.sum(res**2)/max(len(br)-dof, 1)) if s is not None else None,
            "effective_parameters": dof, "ridge": r, "ridge_rule": rule,
            "active_terms": int(np.sum(np.abs(c) > 0)), "excluded_columns": int(np.sum(~ok)),
            "dc_limit": dc_limit, "sign_constraint": "none" if allow_negative else "c>=0"}
    return DSRF(z, c, float(c0), (float(w[0]), float(w[-1])), "fd", diag)


def fit_td(t_s, values, *, zeta=None, sigma=None, ridge=None, weight=None,
           dc_limit=None, allow_negative=False, refine=3, edges=None):
    """NNLS fit of an off-time decay lambda(t).

    `weight` is a callable zeta -> finite-pulse factor (see prism.pulse). When it
    is given, the returned c are already step-response coefficients. Terms whose
    factor is too small to be visible are dropped, not amplified.
    """
    t = axis(t_s, "t")
    y = np.asarray(values, float)
    if y.shape != t.shape or not np.isfinite(y).all():
        raise ValueError("matching finite decay required")
    z = time_grid_to_zeta(t) if zeta is None else axis(zeta, "zeta")
    return _refined(lambda q: _fit_td_once(t, y, q, sigma, ridge, weight, dc_limit, allow_negative,
                                             edges), z, refine)


def _fit_td_once(t, y, z, sigma, ridge, weight, dc_limit, allow_negative, edges):
    v = np.ones_like(z) if weight is None else np.asarray(weight(z), float)
    scale = float(np.max(np.abs(y)))
    if scale == 0:
        raise ValueError("zero decay")
    a = td_kernel(t, z, v, edges)
    b = y/scale
    s = _component_sigma(sigma, len(t), scale)
    if s is not None:
        a, b = a/s[:, None], b/s
    bn = np.linalg.norm(b)
    signed = np.full(len(z), bool(allow_negative))
    # Columns differ by many decades. Scale before solving, undo afterwards.
    r, rule = _choose_ridge(a, b, signed, ridge, s is not None)
    x, ok = _solve(a, b, r, signed)
    c = x*scale
    res = a@x-b
    dof = _dof(a, x, r)
    c0 = None if dc_limit is None else float(dc_limit)-float(c.sum())
    diag = {"relative_residual": float(np.linalg.norm(res)/bn),
            "reduced_chi2": float(np.sum(res**2)/max(len(b)-dof, 1)) if s is not None else None,
            "effective_parameters": dof, "ridge": r, "ridge_rule": rule,
            "active_terms": int(np.sum(np.abs(c) > 0)), "excluded_columns": int(np.sum(~ok)),
            "dc_limit": dc_limit, "c0_identified_by_data": False,
            "pulse_weighted": weight is not None}
    return DSRF(z, c, c0, (float(1/t[-1]), float(1/t[0])), "td", diag)


# ---------------------------------------------------------------- transforms

def fd_to_td(omega, values, t_s, **kw):
    """FD spectrum to step-off decay. Returns (decay, fit, supported-gate mask)."""
    t = axis(t_s, "t")
    fit = fit_fd(omega, values, **kw)
    lo, hi = fit.band_rad_s
    return fit.td(t), fit, (t >= 1/hi) & (t <= 1/lo)


def late_rate(t_s, values, *, sigma=None, points=3):
    """Local decay rate -d ln(lambda)/dt at the end of the record, and its std.

    Uses the last gates that stand above three sigma (or above 1e-6 of the peak).
    """
    t, y = axis(t_s, "t"), np.abs(np.asarray(values, float))
    s = None if sigma is None else np.broadcast_to(np.asarray(sigma, float), y.shape)
    floor = 1e-6*y.max() if s is None else 3*s
    good = np.flatnonzero(y > floor)
    if len(good) < 3:
        return 0.0, np.inf, float(t[-1])
    idx = good[-points:]
    w = np.ones(len(idx)) if s is None else y[idx]/s[idx]
    a = np.column_stack([np.ones(len(idx)), -t[idx]])*w[:, None]
    c = np.linalg.pinv(a)
    coef = c@(np.log(y[idx])*w)
    std = np.sqrt(np.sum(c[1]**2)) if s is not None else 0.0
    return float(coef[1]), float(std), float(t[idx[-1]])


COMPLETE_DECAY = 2.0


def decay_complete(t_s, values, *, sigma=None):
    """Whether the gates reach far enough to exclude slower relaxations in practice.

    The absolute spectrum of a decay needs the assumption that nothing slower than
    1/t_last exists: such a term would be almost invisible in the gates and yet shift
    Re(lambda) by its whole amplitude. The assumption is accepted only if the decay has
    become steep at its last visible gate: rate * t >= 2, less two standard deviations.
    """
    rate, std, last = late_rate(t_s, values, sigma=sigma)
    value = (rate-2*std)*last if np.isfinite(std) else 0.0
    return bool(value >= COMPLETE_DECAY), {"rate_rad_s": rate, "rate_std_rad_s": std, "last_visible_s": last,
                                           "rate_times_t": float(rate*last)}


def slow_limit(t_s, values, sigma, zeta_slow, *, zeta=None, weight=None, edges=None, delta_chi2=4.0):
    """Largest amplitude of one relaxation at `zeta_slow` that the decay still allows.

    Profile likelihood: all other terms are refitted (NNLS) and the misfit may rise by
    `delta_chi2` (4 is about two sigma). A bootstrap cannot give this, because at the
    c >= 0 boundary it returns zero again and again. The limit grows without bound as
    zeta_slow falls, so any absolute spectrum rests on an assumed slowest rate.
    """
    t = axis(t_s, "t")
    y, s = np.asarray(values, float), np.broadcast_to(np.asarray(sigma, float), t.shape)
    if y.shape != t.shape or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("decay with positive sigma required")
    z = time_grid_to_zeta(t) if zeta is None else axis(zeta, "zeta")
    q = np.array([positive(zeta_slow, "slow rate")])

    def w(v):
        return None if weight is None else np.asarray(weight(v), float)
    a = td_kernel(t, z, w(z), edges)/s[:, None]
    col = td_kernel(t, q, w(q), edges)[:, 0]/s
    b = y/s
    na = np.linalg.norm(a, axis=0)
    a = a[:, na > 0]/na[na > 0]
    nc = np.linalg.norm(col)
    if nc == 0:
        return np.inf

    def chi(c):
        return nnls(a, b-c*col/nc, maxiter=60*a.shape[1])[1]**2
    sol, _ = nnls(np.column_stack([a, col/nc]), b, maxiter=60*(a.shape[1]+1))
    best, start = chi(sol[-1]), float(sol[-1])
    lo, hi = start, start+2.0
    while chi(hi) < best+delta_chi2 and hi < 1e12:
        lo, hi = hi, 2*hi+1
    for _ in range(40):
        mid = (lo+hi)/2
        lo, hi = (mid, hi) if chi(mid) < best+delta_chi2 else (lo, mid)
    return float(hi/nc)


def td_to_fd(t_s, values, omega, *, fast_amplitude_bound=None, **kw):
    """Decay to spectrum, with the limits stated explicitly.

    Returned keys:
      difference       lambda(w) - lambda(0) from the visible relaxations only
      absolute         only with dc_limit and a complete decay, else None
      supported        1/t_last <= w <= 1/t_first, and the decay is complete
      supported_imag   the band alone: slow terms hardly change the imaginary part
      decay_complete   see `decay_complete`
      missing_bound    |error| bound from relaxations faster than 1/t_first, only if the
                       caller bounds their total amplitude
      not_identifiable plain-language list of what the data cannot give
    """
    w = axis(omega, "omega")
    fit = fit_td(t_s, values, **kw)
    lo, hi = fit.band_rad_s
    done, detail = decay_complete(t_s, values, sigma=kw.get("sigma"))
    diff = fit.fd_minus_dc(w)
    bound = None
    if fast_amplitude_bound is not None:
        b = positive(fast_amplitude_bound, "fast amplitude bound")
        x = w/hi
        bound = b*x/np.sqrt(1+x*x)
    limits = [f"relaxations faster than {hi:.6g} rad/s decay before the first gate",
              f"relaxations slower than {lo:.6g} rad/s: they shift Re(lambda) by their whole amplitude",
              "the instantaneous term c0*delta(t), hence lambda(inf)"]
    if kw.get("dc_limit") is None:
        limits.append("the DC limit lambda(0); only lambda(w)-lambda(0) is returned")
    if not done:
        limits.append("the real part at all frequencies, because the decay is not complete at the last gate")
    band = (w >= lo) & (w <= hi)
    return {"omega_rad_s": w, "difference": diff, "absolute": fit.fd(w) if fit.c0 is not None and done else None,
            "supported": band & done, "supported_imag": band, "decay_complete": done, "decay": detail,
            "missing_bound": bound, "band_rad_s": (lo, hi), "not_identifiable": limits, "fit": fit}


def bootstrap(evaluate, data, sigma, *, n=100, seed=0):
    """Parametric bootstrap of `evaluate(data) -> array`.

    Adds independent Gaussian noise of the stated per-component sigma to `data`.
    Covers noise propagation through the nonlinear NNLS step. It does not cover
    model error, grid choice or calibration error.
    """
    if type(n) is not int or not 10 <= n <= 5000:
        raise ValueError("10 to 5000 bootstrap draws")
    rng = np.random.default_rng(seed)
    y = np.asarray(data)
    s = np.broadcast_to(np.asarray(sigma, float), y.shape)
    if not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("positive sigma required")
    draws = []
    for _ in range(n):
        e = rng.normal(size=y.shape)*s
        if np.iscomplexobj(y):
            e = e+1j*rng.normal(size=y.shape)*s
        draws.append(np.asarray(evaluate(y+e)))
    d = np.asarray(draws)
    if np.iscomplexobj(d):
        std = d.real.std(0, ddof=1)+1j*d.imag.std(0, ddof=1)
        lo = np.percentile(d.real, 2.5, axis=0)+1j*np.percentile(d.imag, 2.5, axis=0)
        hi = np.percentile(d.real, 97.5, axis=0)+1j*np.percentile(d.imag, 97.5, axis=0)
    else:
        std = d.std(0, ddof=1)
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    return {"mean": d.mean(0), "std": std, "low": lo, "high": hi, "n": n,
            "covers": "stated Gaussian noise only"}


# ---------------------------------------------------------------- tensor fit

def _psd(c):
    v, q = np.linalg.eigh(c)
    return (q*np.maximum(v, 0)[..., None, :])@np.swapaxes(q, -1, -2)


def _fit_tensor(kernels, target, *, free_column, iterations, tolerance, penalty, start=None):
    """FISTA for min sum_r |sum_k A_rk C_k - Y_r|_F^2 + sum penalty_k |C_k|_F^2, C_k PSD.

    Columns are normalised together with their penalty, the diagonal preconditioner.
    """
    norm = np.linalg.norm(kernels, axis=0)
    ok = norm > 1e-12*norm.max()
    a = kernels[:, ok]
    g = a.T@a+np.diag(np.asarray(penalty, float)[ok]+1e-13*norm[ok]**2)
    scale = np.sqrt(np.diag(g))
    g = g/scale[:, None]/scale[None]
    free = free_column[ok]
    h = np.einsum("rk,rij->kij", a, target)/scale[:, None, None]
    step = 1/np.linalg.eigvalsh(g)[-1]
    x = np.zeros((a.shape[1], 3, 3)) if start is None else start[ok]*scale[:, None, None]
    y, tk = x, 1.0
    it = 0
    for it in range(1, iterations+1):
        grad = np.einsum("kl,lij->kij", g, y)-h
        cand = y-step*grad
        new = np.where(free[:, None, None], cand, _psd(cand))
        t2 = (1+np.sqrt(1+4*tk*tk))/2
        move = new-x
        # Adaptive restart keeps the ill-conditioned problem monotone.
        if np.sum((y-new)*move) > 0:
            t2, y2 = 1.0, new
        else:
            y2 = new+(tk-1)/t2*move
        done = np.linalg.norm(move) <= tolerance*max(np.linalg.norm(new), 1e-30)
        x, y, tk = new, y2, t2
        if done and it > 20:
            break
    out = np.zeros((kernels.shape[1], 3, 3))
    out[ok] = x/scale[:, None, None]
    return out, it, ok


def skin_effect_penalty(zeta, C, band, *, kappa=3.0):
    """Ridge weights from the physical fall-off of fast relaxations.

    Conducting bodies approach their high-frequency limit as 1/sqrt(w), so the
    relaxation amplitude per log interval falls as zeta^(-1/2) (exactly so for a
    sphere). Each term gets a zero-mean Gaussian prior of kappa times that profile,
    whose level is set by the terms inside the observed band. Returned in units of
    1/C^2, to be used with rows whitened by sigma.
    """
    z = axis(zeta, "zeta")
    size = np.linalg.norm(np.asarray(C, float), axis=(1, 2))
    shape = z**-0.5*np.gradient(np.log(z))
    inside = (z >= band[0]) & (z <= band[1])
    if not inside.any():
        inside = np.ones(len(z), bool)
    level = size[inside].sum()/shape[inside].sum()
    if level <= 0:
        raise ValueError("no in-band relaxation amplitude")
    return 1/(kappa*level*shape)**2


def _run_tensor(ar, yr, free, ridge, sigma, iterations, tolerance, zeta, band, penalty):
    """ridge: None, "prior" or a dimensionless number; penalty overrides it."""
    kw = dict(free_column=free, tolerance=tolerance)
    top = np.max(np.linalg.norm(ar, axis=0))
    if penalty is not None:
        x, its, ok = _fit_tensor(ar, yr, penalty=penalty, iterations=iterations, **kw)
        return x, its, ok, "fixed_penalty", np.asarray(penalty, float)
    if ridge is None:
        ridge = "prior" if sigma is not None else 1e-12
    if ridge != "prior":
        r = float(ridge)
        if not np.isfinite(r) or r < 0:
            raise ValueError("ridge must be nonnegative")
        pen = np.where(free, 0.0, r*top**2)
        x, its, ok = _fit_tensor(ar, yr, penalty=pen, iterations=iterations, **kw)
        return x, its, ok, r, pen
    if sigma is None:
        raise ValueError("the skin-effect prior needs sigma")
    pen = np.where(free, 0.0, 1e-5*top**2)
    x = None
    for k in range(3):
        x, its, ok = _fit_tensor(ar, yr, penalty=pen, iterations=800 if k < 2 else iterations, start=x, **kw)
        if k < 2:
            pen = np.zeros(len(free))
            pen[~free] = skin_effect_penalty(zeta, x[~free], band)
    return x, its, ok, "prior", pen


def fit_tensor_fd(omega, tensors, *, zeta=None, sigma=None, ridge=None, dc_limit=None,
                  iterations=6000, tolerance=1e-8, penalty=None):
    """Joint tensor DSRF. No common-eigenvector assumption is made.

    dc_limit: None (C0 free symmetric), 0, or a 3x3 magnetostatic tensor.
    sigma: scalar or per-frequency component sigma. ridge: None picks the skin-effect
    prior when sigma is known and a negligible value otherwise.
    """
    w = axis(omega, "omega")
    m = np.asarray(tensors, complex)
    if m.shape != (len(w), 3, 3) or not np.isfinite(m).all():
        raise ValueError("expected (N,3,3) spectrum")
    pack(m)
    m = (m+m.swapaxes(1, 2))/2
    z = relaxation_grid(w) if zeta is None else axis(zeta, "zeta")
    scale = float(np.max(np.abs(m)))
    if scale == 0:
        raise ValueError("zero tensor spectrum")
    k = fd_kernel(w, z)
    y = m/scale
    if dc_limit is None:
        a = np.hstack([np.ones((len(w), 1)), k])
        free = np.r_[True, np.zeros(len(z), bool)]
    else:
        dc = np.zeros((3, 3)) if np.isscalar(dc_limit) and dc_limit == 0 else np.asarray(dc_limit, float)
        if dc.shape != (3, 3) or not np.allclose(dc, dc.T):
            raise ValueError("dc_limit must be 0 or a symmetric 3x3 tensor")
        y = y-dc/scale
        a = k-1
        free = np.zeros(len(z), bool)
    ar = np.vstack([a.real, a.imag])
    yr = np.concatenate([y.real, y.imag])
    if sigma is not None:
        s = np.broadcast_to(np.asarray(sigma, float), (len(w),))/scale
        if not np.all(np.isfinite(s) & (s > 0)):
            raise ValueError("positive sigma required")
        row = np.r_[s, s]
        ar, yr = ar/row[:, None], yr/row[:, None, None]
    x, its, ok, used, pen = _run_tensor(ar, yr, free, ridge, sigma, iterations, tolerance, z, (w[0], w[-1]), penalty)
    if dc_limit is None:
        c0, c = x[0]*scale, x[1:]*scale
    else:
        c = x*scale
        c0 = dc-c.sum(0)
    res = np.einsum("rk,kij->rij", ar, x)-yr
    diag = {"relative_residual": float(np.linalg.norm(res)/np.linalg.norm(yr)),
            "iterations": its, "converged": its < iterations, "ridge": used,
            "penalty": pen,
            "excluded_columns": int(np.sum(~ok)),
            "chi2_per_row": float(np.sum(res**2)/(6*len(res))) if sigma is not None else None,
            "active_terms": int(np.sum(np.trace(c, axis1=1, axis2=2) > 1e-9*scale))}
    return TensorDSRF(z, c, c0, (float(w[0]), float(w[-1])), "fd", diag)


def fit_tensor_td(t_s, tensors, *, zeta=None, sigma=None, ridge=None, weight=None,
                  dc_limit=None, iterations=6000, tolerance=1e-8, edges=None, penalty=None):
    """Joint tensor DSRF of off-time data M(t), optional finite-pulse weight."""
    t = axis(t_s, "t")
    m = np.asarray(tensors, float)
    if m.shape != (len(t), 3, 3) or not np.isfinite(m).all():
        raise ValueError("expected (T,3,3) decay")
    pack(m)
    z = time_grid_to_zeta(t) if zeta is None else axis(zeta, "zeta")
    v = np.ones_like(z) if weight is None else np.asarray(weight(z), float)
    scale = float(np.max(np.abs(m)))
    if scale == 0:
        raise ValueError("zero tensor decay")
    a, y = td_kernel(t, z, v, edges), m/scale
    if sigma is not None:
        s = np.broadcast_to(np.asarray(sigma, float), (len(t),))/scale
        if not np.all(np.isfinite(s) & (s > 0)):
            raise ValueError("positive sigma required")
        a, y = a/s[:, None], y/s[:, None, None]
    x, its, ok, used, pen = _run_tensor(a, y, np.zeros(len(z), bool), ridge, sigma, iterations, tolerance, z,
                                        (1/t[-1], 1/t[0]), penalty)
    c = x*scale
    c0 = None
    if dc_limit is not None:
        dc = np.zeros((3, 3)) if np.isscalar(dc_limit) and dc_limit == 0 else np.asarray(dc_limit, float)
        c0 = dc-c.sum(0)
    res = np.einsum("rk,kij->rij", a, x)-y
    diag = {"relative_residual": float(np.linalg.norm(res)/np.linalg.norm(y)),
            "iterations": its, "converged": its < iterations, "ridge": used,
            "penalty": pen,
            "excluded_columns": int(np.sum(~ok)), "c0_identified_by_data": False,
            "chi2_per_row": float(np.sum(res**2)/(6*len(res))) if sigma is not None else None}
    return TensorDSRF(z, c, c0, (float(1/t[-1]), float(1/t[0])), "td", diag)


def tensor_draws(fit, axis_values, tensors, component_std, *, domain, dc_limit=None, weight=None,
                 edges=None, n=16, seed=0):
    """Bootstrap copies of a tensor DSRF: same grid, same ridge, perturbed data.

    Each draw adds Gaussian noise of the stated component std. Returns C draws
    (n, K, 3, 3) and C0 draws (n, 3, 3) or None. Covers noise only.
    """
    if fit.diagnostics.get("route") == "common_frame":
        raise ValueError("draws are defined for the tensor route")
    rng = np.random.default_rng(seed)
    m = np.asarray(tensors)
    s = np.asarray(component_std, float)
    sig = s.mean(1)
    pen, ref = fit.diagnostics["penalty"], np.max(np.abs(m))
    out, out0 = [], []
    for _ in range(n):
        e = rng.normal(size=s.shape)*s
        if np.iscomplexobj(m):
            e = e+1j*rng.normal(size=s.shape)*s
        # Penalties are stored in units of the fit's internal data scale.
        new = np.max(np.abs(m+unpack(e)))
        kw = dict(zeta=fit.zeta, sigma=sig, penalty=pen*(new/ref)**2, dc_limit=dc_limit, iterations=800,
                  tolerance=1e-5)
        if domain == "fd":
            q = fit_tensor_fd(axis_values, m+unpack(e), **kw)
        else:
            q = fit_tensor_td(axis_values, m+unpack(e), weight=weight, edges=edges, **kw)
        out.append(q.C)
        if q.C0 is not None:
            out0.append(q.C0)
    return np.asarray(out), (np.asarray(out0) if out0 else None)


# ---------------------------------------------------------------- eigen checks

def joint_diagonalise(matrices, *, weights=None, sweeps=100, tolerance=1e-13):
    """Orthogonal D that best diagonalises D^T A_i D for real symmetric A_i.

    Jacobi rotations (Cardoso and Souloumiac angle). Returns a proper rotation.
    """
    a = np.array(matrices, float)
    if a.ndim != 3 or a.shape[1:] != (3, 3) or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected (N,3,3) real matrices")
    a = (a+a.swapaxes(1, 2))/2
    peak = np.max(np.abs(a))
    if peak == 0:
        return np.eye(3)
    a = a/peak
    if weights is not None:
        a = a*np.asarray(weights, float)[:, None, None]
    d = np.eye(3)
    for _ in range(sweeps):
        moved = 0.0
        for p, q in ((0, 1), (0, 2), (1, 2)):
            h = np.vstack([a[:, p, p]-a[:, q, q], 2*a[:, p, q]])
            g = h@h.T
            ton, toff = g[0, 0]-g[1, 1], 2*g[0, 1]
            th = 0.5*np.arctan2(toff, ton+np.sqrt(ton*ton+toff*toff))
            if abs(th) < tolerance or (ton == 0 and toff == 0):
                continue
            moved = max(moved, abs(th))
            c, s = np.cos(th), np.sin(th)
            r = np.eye(3)
            r[[p, p, q, q], [p, q, p, q]] = [c, -s, s, c]
            a = r.T@a@r
            d = d@r
        if moved < tolerance:
            break
    if np.linalg.det(d) < 0:
        d[:, 2] *= -1
    return d


def eigen_report(tensors, *, degenerate_ratio=0.05, component_std=None):
    """Check the common-eigenvector assumption behind eigenvalue spectra.

    For complex input, the real and imaginary parts are treated as separate real
    symmetric matrices that share a frame only if the assumption holds.

    leakage: rms off-diagonal energy in the best common frame, relative to the
    anisotropic (traceless) energy, over the whole stack. worst_row_leakage is the
    off-diagonal norm over the full tensor norm for the worst single row (rows under
    1 percent of the peak are ignored). That is the error made by quoting only the
    eigenvalue curves; the assumption is accepted if it is at most 2 percent.
    Isotropic objects report 0 and `isotropic`.

    component_std (N,6) raises the tolerance to what noise alone would produce:
    2 percent plus three times the relative noise of that row.
    """
    m = np.asarray(tensors)
    pack(m)
    parts = np.concatenate([m.real, m.imag]) if np.iscomplexobj(m) else m
    parts = (parts+parts.swapaxes(1, 2))/2
    trace = np.trace(parts, axis1=1, axis2=2)/3
    dev = parts-trace[:, None, None]*np.eye(3)
    total = np.sum(parts**2)
    aniso = np.sum(dev**2)
    isotropic = bool(total == 0 or aniso <= (1e-4)**2*total)
    d = np.eye(3) if isotropic else joint_diagonalise(dev)
    rot = np.swapaxes(d, 0, 1)[None]@m@d[None]
    diag = np.diagonal(rot, axis1=1, axis2=2).copy()
    rd = d.T[None]@dev@d[None]
    off = np.sum(rd**2)-np.sum(np.diagonal(rd, axis1=1, axis2=2)**2)
    leakage = 0.0 if isotropic else float(np.sqrt(max(off, 0)/aniso))
    worst = 0.0
    supported = True
    if not isotropic:
        row = np.sum(parts**2, axis=(1, 2))
        tol = np.full(len(parts), 0.02)
        if component_std is not None:
            cs = np.asarray(component_std, float)
            if cs.shape != (len(m), 6):
                raise ValueError("component_std must be (N,6)")
            off_noise = np.sqrt(2*np.sum(cs[:, 3:]**2, axis=1))
            off_noise = np.tile(off_noise, len(parts)//len(m))
            tol = tol+3*off_noise/np.sqrt(np.maximum(row, 1e-300))
        roff = np.sum(rd**2, axis=(1, 2))-np.sum(np.diagonal(rd, axis1=1, axis2=2)**2, axis=1)
        keep = row >= (0.01**2)*row.max()
        ratio = np.sqrt(np.maximum(roff[keep], 0)/row[keep])
        worst = float(np.max(ratio))
        supported = bool(np.all(ratio <= tol[keep]))
    # Stable order: by mean magnitude, largest first.
    order = np.argsort(-np.mean(np.abs(diag), axis=0), kind="stable")
    d = d[:, order]
    if np.linalg.det(d) < 0:
        d = d*np.array([1, 1, -1])
    diag = diag[:, order]
    gaps = []
    for i, j in ((0, 1), (1, 2)):
        num = np.linalg.norm(diag[:, i]-diag[:, j])
        gaps.append(float(num/max(np.linalg.norm(diag[:, i]), 1e-300)))
    return {"frame": d, "eigenvalues": diag, "leakage": leakage, "worst_row_leakage": worst,
            "isotropic": isotropic,
            "degenerate_pairs": [g < degenerate_ratio for g in gaps], "relative_gaps": gaps,
            "common_frame_supported": bool(isotropic or supported)}


def fit_common_frame_fd(omega, tensors, *, dc_limit=None, sigma=None, ridge=None, refine=3):
    """Tensor DSRF through the principal values (the paper's route), with refinement.

    Only valid if `eigen_report` supports a common frame; raises otherwise. More
    accurate than the fixed-grid tensor fit at late times.
    """
    rep = eigen_report(tensors)
    if not rep["common_frame_supported"]:
        raise ValueError("eigenvectors change with frequency; use fit_tensor_fd")
    d = rep["frame"]
    dc = None
    if dc_limit is not None:
        dc = np.zeros((3, 3)) if np.isscalar(dc_limit) and dc_limit == 0 else np.asarray(dc_limit, float)
    fits = []
    for j in range(3):
        lim = None if dc is None else float(d[:, j]@dc@d[:, j])
        fits.append(fit_fd(omega, rep["eigenvalues"][:, j], dc_limit=lim, sigma=sigma, ridge=ridge, refine=refine))
    z = np.unique(np.concatenate([f.zeta for f in fits]))
    c = np.zeros((len(z), 3, 3))
    c0 = np.zeros((3, 3))
    for j, f in enumerate(fits):
        o = np.outer(d[:, j], d[:, j])
        np.add.at(c, np.searchsorted(z, f.zeta), f.c[:, None, None]*o)
        c0 += f.c0*o
    res = max(f.diagnostics["relative_residual"] for f in fits)
    return TensorDSRF(z, c, c0, fits[0].band_rad_s, "fd",
                      {"relative_residual": res, "route": "common_frame", "converged": True,
                       "leakage": rep["worst_row_leakage"]})


def rotate_frame(tensors, frame):
    """D^T M D for a stack of tensors."""
    d = np.asarray(frame, float)
    return d.T[None]@np.asarray(tensors)@d[None]


__all__ = ["DSRF", "TensorDSRF", "relaxation_grid", "refine_grid", "time_grid_to_zeta", "fd_kernel", "td_kernel",
           "fit_fd", "fit_td", "fd_to_td", "td_to_fd", "late_rate", "decay_complete", "slow_limit", "bootstrap", "identifiability",
           "fit_tensor_fd", "fit_tensor_td", "tensor_draws", "fit_common_frame_fd", "joint_diagonalise", "eigen_report", "rotate_frame",
           "pack", "unpack"]
