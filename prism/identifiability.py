"""What a data set can and cannot say about the relaxations of an object.

Three questions are kept apart:
  possible     which relaxation rates the physics allows (prism.relaxation_bounds)
  observable   at which rates a hidden term would have shown up in these data
  identified   which reported numbers do not depend on terms the data cannot see

Unobservable is never read as absent. A rate range may be dropped only if the physics
bound excludes it. Reported numbers are profile-likelihood intervals over all nonnegative
relaxation spectra on the possible range, so hidden terms widen them by themselves.
"""
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import nnls

from .conventions import axis, positive
from .dsrf import td_kernel
from .relaxation_bounds import ObjectPrior, RateBounds, rate_bounds

IDENTIFIED = "identified"
PARTIAL = "partially_identified"
UNIDENTIFIED = "unidentified"


# ---------------------------------------------------------------- scalar data blocks

@dataclass(frozen=True)
class ScalarData:
    """Whitened real data b = A(zeta) c + noise(1), one principal or isotropic value.

    Any number of blocks: decays (with their pulse weights) and spectra (real and
    imaginary parts). `kernel` maps candidate rates to the whitened design. `offset` is
    either (n, 0) or one column for an unknown DC limit. `dc` is the known DC limit, or
    None when it is unknown or does not appear in the data.
    """
    b: np.ndarray
    kernel: object
    offset: np.ndarray
    window: tuple
    scale: float
    dc: float | None = None
    domains: tuple = ()

    def design(self, zeta):
        return self.kernel(np.asarray(zeta, float))


def decay_block(t_s, values, sigma, *, weight=None, edges=None, dc_limit=None):
    t = axis(t_s, "t")
    y, s = np.asarray(values, float), np.broadcast_to(np.asarray(sigma, float), t.shape)
    if y.shape != t.shape or not np.isfinite(y).all() or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("decay with positive sigma required")

    def kernel(z):
        w = None if weight is None else np.asarray(weight(z), float)
        return td_kernel(t, z, w, edges)/s[:, None]
    return ScalarData(y/s, kernel, np.zeros((len(t), 0)), (1/t[-1], 1/t[0]), float(np.max(np.abs(y))),
                      None if dc_limit is None else float(dc_limit), ("td",))


def spectrum_block(frequency_hz, values, sigma, *, dc_limit=None):
    """lambda(w) = dc - sum c x/(1+x), x = jw/zeta. dc_limit None leaves dc free."""
    w = 2*np.pi*axis(frequency_hz, "frequency")
    y, s = np.asarray(values, complex), np.broadcast_to(np.asarray(sigma, float), w.shape)
    if y.shape != w.shape or not np.isfinite(y).all() or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("spectrum with positive sigma required")
    shifted = y-(0.0 if dc_limit is None else float(dc_limit))

    def kernel(z):
        x = 1j*w[:, None]/z[None]
        k = -x/(1+x)/s[:, None]
        return np.vstack([k.real, k.imag])
    off = np.zeros((2*len(w), 0)) if dc_limit is not None else np.r_[1/s, np.zeros(len(w))][:, None]
    return ScalarData(np.r_[shifted.real/s, shifted.imag/s], kernel, off, (w[0], w[-1]), float(np.max(np.abs(y))),
                      None if dc_limit is None else float(dc_limit), ("fd",))


def join(blocks):
    """Stack blocks of the same object value. An unknown DC limit is one shared unknown."""
    blocks = list(blocks)
    if not blocks:
        raise ValueError("no data")
    known = {b.dc for b in blocks if b.dc is not None}
    free = [b.offset.shape[1] > 0 for b in blocks]
    if len(known) > 1 or (known and any(free)):
        raise ValueError("blocks disagree about the DC limit")
    off = np.zeros((sum(len(b.b) for b in blocks), 1 if any(free) else 0))
    if any(free):
        off[:, 0] = np.concatenate([b.offset[:, 0] if f else np.zeros(len(b.b)) for b, f in zip(blocks, free)])
    return ScalarData(np.concatenate([b.b for b in blocks]), lambda z: np.vstack([b.kernel(z) for b in blocks]), off,
                      (min(b.window[0] for b in blocks), max(b.window[1] for b in blocks)), max(b.scale for b in blocks),
                      known.pop() if known else None, tuple(sorted({d for b in blocks for d in b.domains})))


# ---------------------------------------------------------------- profile likelihood

def candidate_rates(low, high, *, per_decade=16):
    lo, hi = positive(low, "low rate"), positive(high, "high rate")
    if hi <= lo:
        raise ValueError("invalid rate range")
    n = max(6, int(np.ceil(np.log10(hi/lo)*per_decade))+1)
    return np.geomspace(lo, hi, n)


CAP_WEIGHT = 1e5


class Profile:
    """Nonnegative relaxation spectra on fixed candidate rates, fitted to ScalarData.

    Finds the range of any linear functional f.c over all spectra whose misfit is within
    `delta_chi2` of the best one (4 is about two sigma for one functional). No smoothness
    or sparsity is assumed. `cap` limits the total amplitude sum(c).
    """

    def __init__(self, data, zeta, *, delta_chi2=4.0, cap=None):
        self.z = axis(zeta, "zeta")
        a = data.design(self.z)
        norm = np.linalg.norm(a, axis=0)
        # Rates without signal in these data say nothing about their amplitude. They are
        # taken out of the fit and bounded by the amplitude cap alone (or not at all).
        self.seen = norm > 1e-6*norm.max()
        if not self.seen.any():
            raise ValueError("no candidate rate is visible in these data")
        a = a*self.seen
        self.cap = None if cap is None else positive(cap, "amplitude cap")
        self.norm = np.where(self.seen, norm, 1.0 if self.cap is None else 1/self.cap)
        off = data.offset
        on = np.linalg.norm(off, axis=0)
        self.on = np.where(on > 0, on, 1.0)
        self.a = np.hstack([a/self.norm, off/self.on, -off/self.on])
        self.k, self.b, self.delta = len(self.z), data.b, positive(delta_chi2, "delta chi2")
        # sum(c) + slack = cap, as a heavily weighted row with a nonnegative slack.
        self.row = None
        if self.cap is not None:
            self.row = np.zeros(self.a.shape[1]+1)
            self.row[:self.k] = 1/self.norm/self.cap
            self.row[-1] = 1.0
        self.x, r = self._solve(None, None)
        self.best = r**2
        # Residuals above the stated noise widen every interval, they never narrow it.
        dof = len(self.b)-int(np.sum(self.x > 0))
        self.birge = max(1.0, self.best/dof) if dof >= 3 else 1.0
        self.delta = self.delta*self.birge
        # Many spectra fit equally well; take the one with the least amplitude as the
        # reference point, so that an invisible slow term cannot blow up the scale.
        self.x = self._least_total(self.best+.01*self.delta)
        self.c = self.x[:self.k]/self.norm

    def _solve(self, f, target, rho=1e4):
        """NNLS with the cap as a stiff row and an optional row rho*(f.x - target)."""
        a, b = self.a, self.b
        extra, rhs = [], []
        if self.row is not None:
            a = np.hstack([a, np.zeros((len(a), 1))])
            extra.append(CAP_WEIGHT*self.row)
            rhs.append(CAP_WEIGHT)
        if f is not None:
            scale = max(np.max(np.abs(f)), 1e-300)
            g = np.r_[f, 0.0] if self.row is not None else f
            extra.append(rho*g/scale)
            rhs.append(rho*target/scale)
        if extra:
            a, b = np.vstack([a]+extra), np.r_[b, rhs]
        x, _ = nnls(a, b, maxiter=80*a.shape[1])
        x = x[:self.a.shape[1]]
        return x, float(np.linalg.norm(self.a@x-self.b))

    def _least_total(self, limit):
        """Solution of least total amplitude with misfit at most `limit` (convex path)."""
        f = np.zeros(self.a.shape[1])
        f[:self.k] = 1/self.norm*(self.seen if self.cap is None else 1.0)
        scale = f.max()
        best, lo, hi = self.x, -8.0, 8.0
        for _ in range(26):
            mid = (lo+hi)/2
            x, r = self._solve(f, 0.0, rho=10.0**mid*max(1.0, scale))
            if r**2 <= limit:
                best, lo = x, mid
            else:
                hi = mid
        return best

    def least_total(self):
        """Smallest total amplitude the data allow."""
        x = self._least_total(self.best+self.delta)
        return float(np.sum(x[:self.k]/self.norm))

    def _allowed(self, x, r):
        if r**2 > self.best+self.delta:
            return False
        return self.cap is None or np.sum(x[:self.k]/self.norm) <= self.cap*1.001

    def functional(self, weights, *, offset=0.0):
        """(low, best, high) of sum(weights * c) + offset * dc. Infinite if not bounded."""
        w = np.asarray(weights, float)
        if w.shape != (self.k,) or not np.isfinite(w).all():
            raise ValueError("one finite weight per candidate rate required")
        f = np.zeros(self.a.shape[1])
        f[:self.k] = w/self.norm
        if offset:
            if not len(self.on):
                raise ValueError("these data hold no DC unknown")
            f[self.k], f[self.k+1] = offset/self.on[0], -offset/self.on[0]
        centre = float(f@self.x)
        hidden = w*~self.seen
        if self.cap is None:
            f[:self.k] = np.where(self.seen, f[:self.k], 0.0)
        centre = float(f@self.x)
        hidden = w*~self.seen
        f[:self.k] = np.where(self.seen, f[:self.k], 0.0)
        centre = float(f@self.x)
        unit = max(abs(centre), np.max(np.abs(w))*max(self.c.max(), 1e-300), abs(offset)*self._dc_scale(), 1e-300)

        def reach(sign):
            # Pull towards a far target with growing weight: the solutions trace the convex
            # frontier between misfit and f.x. Every accepted value belongs to a spectrum
            # that fits, so nothing depends on how exactly a target is met.
            far = 1e4*unit
            target = centre+sign*far
            gain, lo, hi = 0.0, -14.0, 8.0
            try:
                # A solver that cannot even stay at the best fit proves nothing: no bound.
                if not self._allowed(*self._solve(f, target, rho=10.0**lo)):
                    return np.inf
            except RuntimeError:
                return np.inf
            for _ in range(34):
                mid = (lo+hi)/2
                try:
                    x, r = self._solve(f, target, rho=10.0**mid)
                except RuntimeError:
                    return np.inf
                if self._allowed(x, r):
                    gain, lo = max(gain, sign*(float(f@x)-centre)), mid
                    if gain > .5*far:
                        return np.inf
                else:
                    hi = mid
                if hi-lo < 1e-4:
                    break
            return gain
        up, down = reach(1.0), reach(-1.0)
        high, low = centre+up, centre-down
        if self.cap is None:
            # Nothing limits terms that leave no trace in the data.
            high = np.inf if np.any(hidden > 0) else high
            low = -np.inf if np.any(hidden < 0) else low
        return float(low), centre, float(high)

    def _dc_scale(self):
        return 0.0 if not len(self.on) else abs(self.x[self.k]-self.x[self.k+1])/self.on[0]

    def misfit_without(self, index, extra, decades):
        """Misfit (chi2, noise free) left when a term of amplitude `extra` is added to the
        fit at one rate and must be explained by rates at least `decades` away."""
        b = self.a@self.x
        b = b+self.a[:, index]*self.norm[index]*extra
        keep = np.ones(self.a.shape[1], bool)
        keep[:self.k] = np.abs(np.log10(self.z/self.z[index])) > decades
        a = self.a[:, keep]
        if self.row is not None:
            a = np.vstack([np.hstack([a, np.zeros((len(a), 1))]), CAP_WEIGHT*np.r_[self.row[:-1][keep], 1.0][None]])
            # The added term may lift the total above the cap; that alone must not count.
            total = float(np.sum(self.c)+extra)
            b = np.r_[b, CAP_WEIGHT*max(1.0, total/self.cap)]
        x, r = nnls(a, b, maxiter=80*a.shape[1])
        return float(r**2)

    def amplitude_limit(self, index):
        """Largest amplitude at one candidate rate that the data still allow."""
        w = np.zeros(self.k)
        w[index] = 1.0
        return self.functional(w)[2]


# ---------------------------------------------------------------- observable ranges

@dataclass(frozen=True)
class RateRanges:
    """Rates in rad/s. None means that side has no such range. limit_m3: approximate
    smallest amplitude at each grid rate that would be noticed."""
    observable: tuple | None
    unobservable_slow: tuple | None
    unobservable_fast: tuple | None
    excluded_slow_below: float | None
    grid: np.ndarray
    limit_m3: np.ndarray
    threshold_m3: float
    criterion: str

    def to_dict(self):
        d = asdict(self)
        d["grid"], d["limit_m3"] = self.grid.tolist(), [None if not np.isfinite(v) else float(v) for v in self.limit_m3]
        return d


def observable_rates(data, *, low, high=None, excluded_below=None, threshold=None, fraction=0.2, cap=None, per_decade=16,
                     delta_chi2=4.0, detect=9.0):
    """Rates at which a relaxation above the threshold could not go unnoticed.

    For each rate: add a term of the threshold amplitude to the fit, then try to explain
    the result with terms at least a quarter decade away. If that leaves a misfit above
    `detect` (9, three sigma), the rate is observable. Otherwise such a term could be
    there, or not, or sit elsewhere, and the data would look the same.
    The threshold defaults to `fraction` of the smallest total amplitude that fits, so an
    unseen slow term cannot raise its own threshold.
    """
    hi = data.window[1]*10 if high is None else float(high)
    fine = candidate_rates(low, hi, per_decade=per_decade)
    p = Profile(data, fine, delta_chi2=delta_chi2, cap=cap)
    total = p.least_total() if threshold is None else None
    thr = fraction*total if threshold is None else positive(threshold, "threshold")
    pick = np.unique(np.linspace(0, len(fine)-1, max(8, int(np.ceil(np.log10(hi/low)*8))+1)).round().astype(int))
    grid = fine[pick]
    chi = np.array([p.misfit_without(int(i), thr, .25) if thr > 0 else 0.0 for i in pick])/p.birge
    # Approximate smallest amplitude that would be noticed; the misfit is quadratic in it.
    lim = thr*np.sqrt(detect/np.maximum(chi, 1e-300))
    ok = chi >= detect
    if ok.any():
        idx = np.flatnonzero(ok)
        # Largest contiguous run; a gap inside would not be a usable range.
        run = max(np.split(idx, np.flatnonzero(np.diff(idx) > 1)+1), key=len)
        obs = (float(grid[run[0]]), float(grid[run[-1]]))
        slow = None if run[0] == 0 else (float(grid[0]), obs[0])
        fast = (obs[1], np.inf)
    else:
        obs, slow, fast = None, (float(grid[0]), float(data.window[0])), (float(data.window[1]), np.inf)
    what = f"{100*fraction:g} percent of the smallest total the data allow" if threshold is None else "stated threshold"
    return RateRanges(obs, slow, fast, excluded_below, grid, lim, float(thr),
                      f"a relaxation of {thr:.3g} m^3 ({what}) could not be explained by terms a quarter decade away")


# ---------------------------------------------------------------- reported quantities

def spectrum_weights(zeta, omega):
    """Functionals giving Re and Im of lambda(w) - lambda(0)."""
    x = 1j*omega/zeta
    k = -x/(1+x)
    return k.real, k.imag


@dataclass(frozen=True)
class IntervalCurve:
    """Values with profile intervals. status is per point. ratio is the half width over
    the size that the tolerance refers to."""
    axis: np.ndarray
    low: np.ndarray
    best: np.ndarray
    high: np.ndarray
    status: tuple
    ratio: np.ndarray

    @property
    def half_width(self):
        return (self.high-self.low)/2

    def to_dict(self):
        f = lambda v: [None if not np.isfinite(q) else float(q) for q in v]     # noqa: E731
        return {"axis": self.axis.tolist(), "low": f(self.low), "best": f(self.best), "high": f(self.high),
                "status": list(self.status)}


def _status(low, high, size, tolerance, possible=True):
    if not possible or not (np.isfinite(low) and np.isfinite(high)):
        return UNIDENTIFIED
    return IDENTIFIED if (high-low)/2 <= tolerance*size else PARTIAL


def _curve(ax, rows, size, tolerance, possible=True):
    lo, mid, hi = np.asarray(rows, float).T
    with np.errstate(invalid="ignore"):
        ratio = np.where(np.isfinite(lo) & np.isfinite(hi), (hi-lo)/2/np.maximum(size, 1e-300), np.inf)
    ratio = ratio if possible else np.full(len(ratio), np.inf)
    return IntervalCurve(ax, lo, mid, hi, tuple(_status(p, q, s, tolerance, possible) for p, q, s in zip(lo, hi, size)), ratio)


def _run(ax, ratio, tolerance):
    """Ends of the longest stretch with ratio <= tolerance, or None. Ends are interpolated
    between the sampled points, log-log, never extrapolated."""
    idx = np.flatnonzero(ratio <= tolerance)
    if not len(idx):
        return None
    run = max(np.split(idx, np.flatnonzero(np.diff(idx) > 1)+1), key=len)

    def edge(inside, outside):
        if not 0 <= outside < len(ax) or not np.isfinite(ratio[outside]):
            return float(ax[inside])
        r0, r1 = max(ratio[inside], 1e-12), ratio[outside]
        f = np.log(tolerance/r0)/np.log(r1/r0)
        return float(ax[inside]*(ax[outside]/ax[inside])**np.clip(f, 0, 1))
    return edge(run[0], run[0]-1), edge(run[-1], run[-1]+1)


def _overall(status):
    if all(v == IDENTIFIED for v in status):
        return IDENTIFIED
    return UNIDENTIFIED if all(v == UNIDENTIFIED for v in status) else PARTIAL


def fit_profile(data, *, low_rate, high_rate=None, cap=None, per_decade=16, delta_chi2=4.0):
    # With an amplitude cap the fast side can be left open too; without one it is cut
    # ten times above the window, which is then an assumption.
    hi = data.window[1]*(10 if cap is None else 100) if high_rate is None else float(high_rate)
    return Profile(data, candidate_rates(min(low_rate, data.window[1]/2), hi, per_decade=per_decade),
                   delta_chi2=delta_chi2, cap=cap)


def quantity_intervals(data, *, low_rate, high_rate=None, omega=None, t_s=None, tolerance=0.1, cap=None, bounded=True,
                       per_decade=16, delta_chi2=4.0):
    """Profile intervals of the absolute spectrum and of the ideal step-off decay.

    `low_rate` is the slowest candidate. With a physics bound this is that bound. Without
    one (`bounded=False`) candidates only reach three decades below the window; the real
    part is then identified only if the data contain a spectrum, whose DC unknown absorbs
    anything slower. Real parts need a DC limit, known (`data.dc`) or fitted.
    """
    p = fit_profile(data, low_rate=low_rate, high_rate=high_rate, cap=cap, per_decade=per_decade, delta_chi2=delta_chi2)
    free = data.offset.shape[1] > 0
    out = {"fit": {"zeta": p.z, "c": p.c, "chi2": p.best, "rows": len(data.b), "birge": p.birge}}
    if omega is not None:
        w = axis(omega, "omega")
        re, im = [], []
        for q in w:
            kr, ki = spectrum_weights(p.z, q)
            re.append(p.functional(kr, offset=1.0 if free else 0.0))
            im.append(p.functional(ki))
        re, im = np.array(re), np.array(im)
        known = free or data.dc is not None
        if not free and data.dc is not None:
            re = re+data.dc
        size = np.hypot(re[:, 1], im[:, 1])
        # Spectral data measure the real part; pulse data only infer it.
        direct = bounded or "fd" in data.domains
        out["real"] = _curve(w, re, size, tolerance, known and direct)
        out["imag"] = _curve(w, im, size, tolerance)
    if t_s is not None:
        t = axis(t_s, "t")
        rows = np.array([p.functional(td_kernel(np.array([q]), p.z)[0]) for q in t])
        out["decay"] = _curve(t, rows, np.abs(rows[:, 1]), tolerance)
    return out


def prior_test(data, bounds, *, limit=9.0, per_decade=16):
    """Do the data contradict the stated object?

    Compares the best fit allowed by the bound (rates and amplitude) with the best fit
    without it. A large improvement means the object is larger, more conductive or more
    magnetic than stated, or that something else (drift, background) decays slowly.
    """
    con = fit_profile(data, low_rate=bounds.lower, cap=bounds.amplitude_max_m3, per_decade=per_decade)
    lo = min(con.z[0], data.window[0])/1000
    extra = candidate_rates(lo, con.z[0], per_decade=per_decade)[:-1]
    free = Profile(data, np.concatenate([extra, con.z]))
    gain = max(con.best-free.best, 0.0)/free.birge
    return {"delta_chi2": float(gain), "limit": float(limit), "contradicted": bool(gain > limit)}


# ---------------------------------------------------------------- assessment

@dataclass(frozen=True)
class Assessment:
    ranges: RateRanges
    bounds: RateBounds | None
    status: dict
    bands: dict
    reasons: tuple
    assumptions: tuple
    missing_decades: float
    prior_test: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)

    @property
    def identified(self):
        return self.status.get("absolute_real") == IDENTIFIED and self.status.get("step_decay") == IDENTIFIED

    def to_dict(self):
        return {"ranges": self.ranges.to_dict(), "bounds": None if self.bounds is None else self.bounds.to_dict(),
                "status": dict(self.status), "bands": dict(self.bands), "reasons": list(self.reasons),
                "assumptions": list(self.assumptions), "missing_decades": self.missing_decades,
                "prior_test": dict(self.prior_test),
                "intervals": {k: {n: c.to_dict() for n, c in v.items()} for k, v in self.curves.items()},
                "interval_meaning": "profile likelihood, delta chi2 = 4, noise only; scaled up by residuals above noise"}


def assess(blocks, *, prior=None, bounds=None, omega=None, t_s=None, tolerance=0.1, fraction=0.2, test_prior=True):
    """Full assessment of one data set.

    blocks: ScalarData, or a dict of ScalarData such as mean/xx/yy/zz. Every diagonal of
    a positive semidefinite relaxation tensor is a nonnegative spectrum, so the scalar
    profile applies to each. Ranges come from the first block, statuses from the worst.
    prior: ObjectPrior, or bounds: RateBounds. Without either nothing limits how slow a
    relaxation may be, and whatever depends on slow terms is `unidentified`.
    """
    if isinstance(blocks, ScalarData):
        blocks = {"mean": blocks}
    if not blocks:
        raise ValueError("no data")
    if prior is not None and not isinstance(prior, ObjectPrior):
        raise ValueError("ObjectPrior required")
    b = bounds if bounds is not None else (None if prior is None else rate_bounds(prior))
    main = next(iter(blocks.values()))
    edge = main.window[0]
    test = prior_test(main, b) if b is not None and test_prior else {}
    bounded = b is not None and not test.get("contradicted", False)
    floor = b.lower if bounded else edge/1000
    cap = b.amplitude_max_m3 if bounded else None
    low = min(floor, main.window[1]/2)
    reasons, curves, status, bands = [], {}, {}, {}
    if test.get("contradicted"):
        reasons.append(f"the data contradict the stated object (delta chi2 {test['delta_chi2']:.3g}); its bound is not used")
    try:
        r = observable_rates(main, low=low, cap=cap, fraction=fraction)
    except ValueError as exc:
        reasons.append(str(exc))
        r = RateRanges(None, (low, edge), (main.window[1], np.inf), None, np.array([low]), np.array([np.inf]), 0.0, "")
    possible = floor if bounded else 0.0
    obs = r.observable
    if obs is not None:
        obs = (max(obs[0], possible), obs[1])
        obs = obs if obs[1] > obs[0] else None
    top = obs[0] if obs is not None else max(edge, low*1.001)
    slow = (float(possible), float(top)) if top > possible*(1+1e-6) else None
    fast = r.unobservable_fast if obs is not None else (float(top), np.inf)
    r = RateRanges(obs, slow, fast, float(b.lower) if bounded else None, r.grid, r.limit_m3, r.threshold_m3, r.criterion)
    for name, d in blocks.items():
        q = quantity_intervals(d, low_rate=floor, omega=omega, t_s=t_s, tolerance=tolerance, cap=cap, bounded=bounded)
        curves[name] = {k: q[k] for k in ("real", "imag", "decay") if k in q}
    for key, name in (("real", "absolute_real"), ("imag", "imaginary"), ("decay", "step_decay")):
        have = [c[key] for c in curves.values() if key in c]
        if not have:
            continue
        worst = [UNIDENTIFIED if UNIDENTIFIED in q else PARTIAL if PARTIAL in q else IDENTIFIED
                 for q in zip(*(c.status for c in have))]
        status[name] = _overall(worst)
        bands[name] = _run(have[0].axis, np.max([c.ratio for c in have], axis=0), tolerance)
    pulse_only = set(main.domains) == {"td"}
    missing = 0.0
    if not bounded:
        missing = np.inf
        if b is None:
            reasons.append("no object prior: nothing bounds how slow a relaxation may be")
    elif slow is not None:
        missing = float(np.log10(slow[1]/slow[0]))
        reasons.append(f"relaxations between {slow[0]:.4g} and {slow[1]:.4g} rad/s are physically possible and "
                       "would not be seen")
    if bounded and b.upper_hard is not None and obs is not None and b.upper_hard < obs[0]:
        reasons.append(f"the slowest mode of this object is slower than {b.upper_hard:.4g} rad/s and lies outside the "
                       "observable range")
    if obs is None:
        reasons.append("no rate range is observable at the stated threshold")
    if status.get("absolute_real") not in (None, IDENTIFIED):
        if main.dc is None and not main.offset.shape[1]:
            reasons.append("the DC limit is unknown")
        reasons.append("pulse-only data are insufficient for the absolute spectrum over the whole band" if pulse_only
                       else "the absolute spectrum is not identified over the whole band")
    if status.get("step_decay") not in (None, IDENTIFIED):
        reasons.append("the step-off decay depends on relaxations these data barely excite")
    return Assessment(r, b, status, bands, tuple(reasons), b.assumptions if bounded else (), missing, test, curves)


def term_flags(zeta, ranges):
    """`ranges`: RateRanges or its dict. Per reported relaxation term: 'observable', 'unobservable_slow', 'unobservable_fast'
    or 'excluded_by_physics'. Only observable terms may be shown as reconstructed."""
    z = np.asarray(zeta, float)
    r = ranges if isinstance(ranges, dict) else ranges.to_dict()
    out = np.full(len(z), "unobservable_fast", dtype=object)
    if r["observable"] is not None:
        out[(z >= r["observable"][0]*.999) & (z <= r["observable"][1]*1.001)] = "observable"
        out[z < r["observable"][0]*.999] = "unobservable_slow"
    else:
        out[z < r["unobservable_fast"][0]] = "unobservable_slow"
    if r["excluded_slow_below"] is not None:
        out[z < r["excluded_slow_below"]*.999] = "excluded_by_physics"
    return [str(v) for v in out]


# ---------------------------------------------------------------- recommendations

@dataclass(frozen=True)
class Limits:
    """What the instrument and the coil allow for an additional measurement."""
    f_min_hz: float = 100.0
    max_window_s: float = 0.05
    max_pulse_s: float = 5e-3
    max_duty: float = 0.2

    def __post_init__(self):
        for v in (self.f_min_hz, self.max_window_s, self.max_pulse_s, self.max_duty):
            positive(v, "instrument limit")


def recommend(assessment, limits=Limits(), *, coil_tau_s=None):
    """Additional measurements that could resolve what is not identified.

    Rule based. `prism.waveform_model.predicted_assessment` predicts what each of them
    would achieve on a given bench. `feasible` is judged against `limits`; a setting
    outside them is still listed with what blocks it.
    """
    r, b = assessment.ranges, assessment.bounds
    if assessment.identified and r.unobservable_slow is None:
        return []
    bounded = r.excluded_slow_below is not None
    edge = r.observable[0] if r.observable is not None else r.unobservable_slow[1]
    out = []
    if not bounded:
        why = ("state size, permeability and conductivity limits: without them no pulse measurement can exclude slower "
               "relaxations" if b is None else
               "re-check the stated size, conductivity and permeability: the data contradict them")
        out.append({"kind": "object_prior", "target_rad_s": None, "settings": {}, "feasible": True, "blocked_by": [],
                    "why": why})
        target = edge/10
    else:
        target = b.lower
        edge = max(edge, target*3)
    likely = None if b is None else (b.fem.get("envelope_rad_s") or [None])[0]
    window, width = 1/target, 0.7/target
    blocked = []
    if window > limits.max_window_s:
        blocked.append(f"window {window:.3g} s exceeds {limits.max_window_s:.3g} s")
    half = 1.2*window
    out.append({"kind": "extended_window", "target_rad_s": float(target), "settings": {
        "last_gate_s": float(window), "half_period_s": float(half)}, "feasible": not blocked, "blocked_by": list(blocked),
        "why": "gates reach the slowest physically possible relaxation" if bounded else
               "gates reach a decade below the present window; this narrows but does not close the range"})
    half = width+1.2*window
    if width > limits.max_pulse_s:
        blocked.append(f"pulse {width:.3g} s exceeds {limits.max_pulse_s:.3g} s")
    half = max(half, width/limits.max_duty)
    if half > 2*limits.max_window_s:
        blocked.append(f"duty limit needs a half period of {half:.3g} s")
    note = "a longer pulse excites the slow modes that a short one suppresses"
    if coil_tau_s is not None and width < coil_tau_s:
        note += "; the coil current does not settle within this pulse"
    out.append({"kind": "longer_pulse", "target_rad_s": float(target), "settings": {
        "width_s": float(width), "last_gate_s": float(window), "half_period_s": float(half)}, "feasible": not blocked,
        "blocked_by": blocked, "why": note})
    f_lo, f_hi = .3*target/(2*np.pi), 2*edge/(2*np.pi)
    f = np.geomspace(f_lo, max(f_hi, f_lo*3), 6)
    blocked = [f"needs {f_lo:.3g} Hz, below the {limits.f_min_hz:.3g} Hz limit"] if f_lo < limits.f_min_hz else []
    useful = [float(q) for q in f if q >= limits.f_min_hz]
    if blocked and useful and useful[0] > limits.f_min_hz*1.2:
        useful = [float(limits.f_min_hz)]+useful
    for kind, why in (("low_frequency_stepped_sine", "measures the real part directly, best signal per tone"),
                      ("low_frequency_multisine", "measures the real part directly, all tones in one record")):
        out.append({"kind": kind, "target_rad_s": float(target), "settings": {"frequencies_hz": [float(q) for q in f]},
                    "feasible": not blocked, "partially_useful": bool(blocked and len(useful) >= 2),
                    "feasible_frequencies_hz": useful, "blocked_by": list(blocked), "why": why})
    for q in out:
        q["fem_likely_slowest_rad_s"] = likely
    return sorted(out, key=lambda q: (not q["feasible"], not q.get("partially_useful", False)))
