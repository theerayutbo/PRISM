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
from .relaxation_bounds import ObjectPrior, RateBounds, checked_bounds, rate_bounds

IDENTIFIED = "identified"
PARTIAL = "partially_identified"
UNIDENTIFIED = "unidentified"


# ---------------------------------------------------------------- scalar data blocks

@dataclass(frozen=True)
class ScalarData:
    """Whitened real data b = A(zeta) c + noise(1), one principal or isotropic value.

    Any number of blocks: decays (with their pulse weights) and spectra (real and
    imaginary parts). `kernel` maps candidate rates to the whitened design. `offset` is
    either (n, 0) or one column for an unknown DC limit. `dc` is (low, value, high) when
    the DC limit is known or bounded from outside, else None.
    """
    b: np.ndarray
    kernel: object
    offset: np.ndarray
    window: tuple
    scale: float
    dc: tuple | None = None
    domains: tuple = ()

    def design(self, zeta):
        return self.kernel(np.asarray(zeta, float))


def _dc_triple(dc_limit, dc_range):
    if dc_limit is None and dc_range is None:
        return None
    lo, hi = (dc_limit, dc_limit) if dc_range is None else (float(v) for v in dc_range)
    if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
        raise ValueError("invalid DC range")
    mid = (lo+hi)/2 if dc_limit is None else float(dc_limit)
    if not lo <= mid <= hi:
        raise ValueError("DC limit outside its own range")
    return float(lo), float(mid), float(hi)


def decay_block(t_s, values, sigma, *, weight=None, edges=None, dc_limit=None, dc_range=None):
    """A decay holds no DC limit. `dc_limit` is an outside value, `dc_range` its bounds."""
    t = axis(t_s, "t")
    y, s = np.asarray(values, float), np.broadcast_to(np.asarray(sigma, float), t.shape)
    if y.shape != t.shape or not np.isfinite(y).all() or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError("decay with positive sigma required")

    def kernel(z):
        w = None if weight is None else np.asarray(weight(z), float)
        return td_kernel(t, z, w, edges)/s[:, None]
    return ScalarData(y/s, kernel, np.zeros((len(t), 0)), (1/t[-1], 1/t[0]), float(np.max(np.abs(y))),
                      _dc_triple(dc_limit, dc_range), ("td",))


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
                      _dc_triple(dc_limit, None), ("fd",))


def join(blocks):
    """Stack blocks of the same object value. An unknown DC limit is one shared unknown.

    A spectrum with a fixed DC limit cannot be joined with one that leaves it free. What
    a decay states about the DC limit is dropped as soon as a spectrum is present.
    """
    blocks = list(blocks)
    if not blocks:
        raise ValueError("no data")
    free = [b.offset.shape[1] > 0 for b in blocks]
    fixed = {b.dc for b in blocks if "fd" in b.domains and b.dc is not None}
    if len(fixed) > 1 or (fixed and any(free)):
        raise ValueError("blocks disagree about the DC limit")
    off = np.zeros((sum(len(b.b) for b in blocks), 1 if any(free) else 0))
    if any(free):
        off[:, 0] = np.concatenate([b.offset[:, 0] if f else np.zeros(len(b.b)) for b, f in zip(blocks, free)])
    dc = fixed.pop() if fixed else None
    if not any("fd" in b.domains for b in blocks):
        ranges = [b.dc for b in blocks if b.dc is not None]
        if len(ranges) == len(blocks):
            lo, hi = max(r[0] for r in ranges), min(r[2] for r in ranges)
            if lo > hi:
                raise ValueError("blocks disagree about the DC limit")
            dc = (lo, float(np.clip(np.mean([r[1] for r in ranges]), lo, hi)), hi)
    return ScalarData(np.concatenate([b.b for b in blocks]), lambda z: np.vstack([b.kernel(z) for b in blocks]), off,
                      (min(b.window[0] for b in blocks), max(b.window[1] for b in blocks)), max(b.scale for b in blocks),
                      dc, tuple(sorted({d for b in blocks for d in b.domains})))


# ---------------------------------------------------------------- profile likelihood

# Few-pole objects at high signal need a dense grid: with 16 per decade their misfit on the
# grid exceeds the noise and the intervals come out too narrow. 64 and 160 agree.
PER_DECADE = 64


def candidate_rates(low, high, *, per_decade=PER_DECADE):
    lo, hi = positive(low, "low rate"), positive(high, "high rate")
    if hi <= lo:
        raise ValueError("invalid rate range")
    n = max(6, int(np.ceil(np.log10(hi/lo)*per_decade))+1)
    return np.geomspace(lo, hi, n)


CAP_WEIGHT = 1e4


def _columns_nnls(a, b, start):
    """NNLS by column generation. Same optimum as the full problem.

    Successive solves along a frontier share most of their support, so starting from the
    last one is several times faster than scanning every candidate rate again.
    """
    n = a.shape[1]
    use = np.zeros(n, bool)
    use[start] = True
    if not use.any():
        use[int(np.argmax(a.T@b))] = True
    for _ in range(200):
        idx = np.flatnonzero(use)
        x, _ = nnls(a[:, idx], b, maxiter=200*len(idx))
        # Neighbouring rates are nearly collinear, so a tiny gradient can still hide a long
        # way to the optimum. The limit sits just above the rounding noise of the cap row.
        g = a.T@(b-a[:, idx]@x)
        g[idx] = 0
        bad = np.flatnonzero(g > 1e-6)
        if not len(bad):
            full = np.zeros(n)
            full[idx] = x
            return full
        use[bad[np.argsort(-g[bad])[:6]]] = True
    return nnls(a, b, maxiter=80*n)[0]


class Profile:
    """Nonnegative relaxation spectra on fixed candidate rates, fitted to ScalarData.

    Finds the range of any linear functional f.c over all spectra whose misfit is within
    `delta_chi2` of the best one (4 is about two sigma for one functional). No smoothness
    or sparsity is assumed. `cap` limits the total amplitude sum(c).
    """

    def __init__(self, data, zeta, *, delta_chi2=4.0, cap=None):
        self.z, self.last = axis(zeta, "zeta"), None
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
        x = _columns_nnls(a, b, self.last if self.last is not None else [])
        self.last = np.flatnonzero(x)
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
        # Rates without any trace in the data stay in the problem under the cap; without a
        # cap nothing limits them and the functional is unbounded if it depends on them.
        hidden = w*~self.seen
        if self.cap is None:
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


def observable_rates(data, *, low, high=None, excluded_below=None, threshold=None, fraction=0.2, cap=None, per_decade=32,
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
    """Values with profile intervals. `size` is what the tolerance refers to, `ratio` the
    half width over it, `status` per point."""
    axis: np.ndarray
    low: np.ndarray
    best: np.ndarray
    high: np.ndarray
    size: np.ndarray
    ratio: np.ndarray
    status: tuple

    @property
    def half_width(self):
        return (self.high-self.low)/2

    def to_dict(self):
        f = lambda v: [None if not np.isfinite(q) else float(q) for q in v]     # noqa: E731
        return {"axis": self.axis.tolist(), "low": f(self.low), "best": f(self.best), "high": f(self.high),
                "status": list(self.status)}


def _grade(ratio, tolerance):
    return tuple(UNIDENTIFIED if not np.isfinite(r) else IDENTIFIED if r <= tolerance else PARTIAL for r in ratio)


def _curve(ax, rows, size, tolerance, possible=True):
    lo, mid, hi = np.asarray(rows, float).T
    size = np.maximum(np.asarray(size, float), 1e-300)
    with np.errstate(invalid="ignore"):
        ratio = np.where(np.isfinite(lo) & np.isfinite(hi), (hi-lo)/2/size, np.inf)
    ratio = np.where(np.broadcast_to(possible, ratio.shape), ratio, np.inf)
    return IntervalCurve(ax, lo, mid, hi, size, ratio, _grade(ratio, tolerance))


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


def _overlap(*bands):
    if any(b is None for b in bands):
        return None
    lo, hi = max(b[0] for b in bands), min(b[1] for b in bands)
    return (lo, hi) if hi > lo*(1+1e-9) else None


def narrowed(assessment, name, bad, tolerance):
    """Assessment with some sampled points of one quantity withdrawn."""
    from dataclasses import replace
    if not np.any(bad):
        return assessment
    ratio = np.where(bad, np.inf, assessment.ratios[name])
    key = "decay" if name == "step_decay" else "real"
    ax = getattr(next(iter(assessment.curves.values()))[key], "axis")
    return replace(assessment, ratios=dict(assessment.ratios, **{name: ratio}),
                   status=dict(assessment.status, **{name: _overall(_grade(ratio, tolerance))}),
                   bands=dict(assessment.bands, **{name: _run(ax, ratio, tolerance)}),
                   reasons=assessment.reasons+(f"the relaxation fit leaves its own interval ({name.replace('_', ' ')})",))


def covers(band, wanted):
    """Whether an identified band holds the whole wanted range."""
    return bool(band is not None and band[0] <= wanted[0]*(1+1e-6) and band[1] >= wanted[1]*(1-1e-6))


def fit_profile(data, *, low_rate, high_rate=None, cap=None, per_decade=PER_DECADE, delta_chi2=4.0):
    # With an amplitude cap the fast side can be left open too; without one it is cut
    # ten times above the window, which is then an assumption.
    hi = data.window[1]*(10 if cap is None else 1000) if high_rate is None else float(high_rate)
    low = min(low_rate, data.window[1]/2)
    z = candidate_rates(low, max(hi, 100*low), per_decade=per_decade)
    p = Profile(data, z, delta_chi2=delta_chi2, cap=cap)
    if per_decade < PER_DECADE:
        return p
    # A few sharp poles at high signal fall between the grid points. Add candidates around
    # whatever the fit uses, so that a pole can sit where it is.
    for _ in range(2):
        used = np.flatnonzero(p.x[:p.k] > 0)
        near = [np.geomspace(p.z[max(i-1, 0)], p.z[min(i+1, p.k-1)], 13)[1:-1] for i in used]
        if not near:
            break
        extra = np.concatenate(near)
        z = np.unique(np.concatenate([p.z, extra]))
        z = z[np.r_[True, np.diff(np.log(z)) > 1e-7]]
        p = Profile(data, z, delta_chi2=delta_chi2, cap=cap)
    return p


def quantity_intervals(data, *, low_rate, high_rate=None, omega=None, t_s=None, tolerance=0.1, cap=None, bounded=True,
                       per_decade=PER_DECADE, delta_chi2=4.0, fast_from=None):
    """Profile intervals of the absolute spectrum and of the ideal step-off decay.

    `low_rate` is the slowest candidate. With a physics bound this is that bound. Without
    one (`bounded=False`) candidates only reach three decades below the window; the real
    part is then identified only if the data contain a spectrum, whose DC unknown absorbs
    anything slower. Real parts need a DC limit: fitted from a spectrum, or bounded from
    outside (`data.dc`), in which case its whole range belongs to the interval.
    `fast_from` (with a cap): also give, per point, the most that relaxations at or above
    this rate can move each value ("fast_reach"), so that their share of a width is known.
    """
    p = fit_profile(data, low_rate=low_rate, high_rate=high_rate, cap=cap, per_decade=per_decade, delta_chi2=delta_chi2)
    free = data.offset.shape[1] > 0
    out = {"fit": {"zeta": p.z, "c": p.c, "chi2": p.best, "rows": len(data.b), "birge": p.birge}}
    fast = amp = None
    if fast_from is not None and cap is not None:
        # Largest total amplitude the data allow there. Times the largest weight there, it
        # bounds what those terms add to a value, for every spectrum that fits.
        fast = p.z >= float(fast_from)*(1-1e-9)
        amp = p.functional(fast.astype(float))[2] if fast.any() else 0.0
        out["fast_reach"] = {}

    def reach(weights):
        return amp*float(np.max(np.abs(weights[fast]), initial=0.0))
    if omega is not None:
        w = axis(omega, "omega")
        re, im = [], []
        for q in w:
            kr, ki = spectrum_weights(p.z, q)
            re.append(p.functional(kr, offset=1.0 if free else 0.0))
            im.append(p.functional(ki))
            if fast is not None:
                out["fast_reach"].setdefault("real", []).append(reach(kr))
                out["fast_reach"].setdefault("imag", []).append(reach(ki))
        re, im = np.array(re), np.array(im)
        known = free or data.dc is not None
        if not free and data.dc is not None:
            re = re+np.asarray(data.dc)
        size = np.hypot(re[:, 1], im[:, 1])
        # Spectral data measure the real part; pulse data only infer it. Outside the window
        # of the data nothing is identified, whatever the interval says.
        direct = bounded or "fd" in data.domains
        inside = (w >= data.window[0]*(1-1e-9)) & (w <= data.window[1]*(1+1e-9))
        out["real"] = _curve(w, re, size, tolerance, inside & bool(known and direct))
        out["imag"] = _curve(w, im, size, tolerance, inside)
    if t_s is not None:
        t = axis(t_s, "t")
        rows = np.array([p.functional(td_kernel(np.array([q]), p.z)[0]) for q in t])
        inside = (t >= 1/data.window[1]*(1-1e-9)) & (t <= 1/data.window[0]*(1+1e-9))
        out["decay"] = _curve(t, rows, np.abs(rows[:, 1]), tolerance, inside)
        if fast is not None:
            out["fast_reach"]["decay"] = [reach(td_kernel(np.array([q]), p.z)[0]) for q in t]
    if fast is not None:
        out["fast_reach"] = {k: np.asarray(v, float) for k, v in out["fast_reach"].items()}
    return out


# ---------------------------------------------------------------- tests of the statement

# Sum over the principal directions. When the bound is exactly true, with no margin, about
# 7 percent of synthetic scans exceed it. A false alarm costs a measurement, a missed
# contradiction a wrong spectrum.
PRIOR_LIMIT = 4.0


def prior_test(blocks, bounds, *, per_decade=PER_DECADE):
    """Do the data contradict the stated object?

    For every value (principal directions, not their mean: a mean hides what one direction
    shows) the best fit allowed by the bound is compared with the best fit without it. A
    large improvement means the object is larger, more conductive or more magnetic than
    stated, or that something else (drift, background) decays slowly. A fitted DC limit
    must be possible for the stated permeability.
    """
    if isinstance(blocks, ScalarData):
        blocks = {"value": blocks}
    gains, dc = {}, {}
    for name, data in blocks.items():
        con = fit_profile(data, low_rate=bounds.lower, cap=bounds.amplitude_max_m3, per_decade=per_decade, delta_chi2=9.0)
        lo = min(con.z[0], data.window[0])/1000
        extra = candidate_rates(lo, con.z[0], per_decade=16)[:-1]
        free = Profile(data, np.concatenate([extra, con.z]))
        gains[name] = float(max(con.best-free.best, 0.0)/free.birge)
        if data.offset.shape[1]:
            low, value, high = con.functional(np.zeros(con.k), offset=1.0)
            slack = .03*data.scale
            dc[name] = {"dc_m3": [float(low), float(value), float(high)],
                        "contradicted": bool(high < -slack or low > bounds.dc_max_m3+slack)}
    total = float(sum(gains.values()))
    bad = total > PRIOR_LIMIT or any(d["contradicted"] for d in dc.values())
    return {"delta_chi2": gains, "sum": total, "limit": PRIOR_LIMIT, "dc": dc, "contradicted": bool(bad)}


def consistency_test(parts, *, low_rate, cap=None, limit=16.0):
    """Can one object explain several data sets? parts: list of {name: ScalarData}.

    Joint misfit against the separate misfits, per value, on the same candidate rates.
    """
    out = {}
    for name in parts[0]:
        each = [q[name] for q in parts]
        hi = max(d.window[1] for d in each)*(10 if cap is None else 100)
        z = candidate_rates(min(low_rate, min(d.window[1] for d in each)/2), hi)
        alone = [Profile(d, z, cap=cap) for d in each]
        both = Profile(join(each), z, cap=cap)
        out[name] = float(max(both.best-sum(p.best for p in alone), 0.0)/max(p.birge for p in alone))
    return {"delta_chi2": out, "limit": limit, "inconsistent": any(v > limit for v in out.values())}


# ---------------------------------------------------------------- assessment

@dataclass(frozen=True)
class Assessment:
    ranges: RateRanges
    bounds: RateBounds | None
    status: dict
    bands: dict
    principal: dict
    reasons: tuple
    assumptions: tuple
    missing_decades: float
    window: tuple
    domains: tuple
    tests: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    ratios: dict = field(default_factory=dict)      # tensor level, per point; not serialised
    fast_limited: bool = False                      # the fast side can account for a width; not serialised

    @property
    def bounded(self):
        return self.ranges.excluded_slow_below is not None

    @property
    def open_dc(self):
        """The DC limit is the reason why the real part is not identified."""
        return bool(self.bounds is not None and not self.bounds.nonmagnetic
                    and self.status.get("absolute_real", IDENTIFIED) != IDENTIFIED)

    @property
    def identified(self):
        return self.status.get("absolute") == IDENTIFIED and self.status.get("step_decay") == IDENTIFIED

    def to_dict(self):
        return {"ranges": self.ranges.to_dict(), "bounds": None if self.bounds is None else self.bounds.to_dict(),
                "status": dict(self.status), "bands": dict(self.bands), "principal": dict(self.principal),
                "reasons": list(self.reasons), "assumptions": list(self.assumptions),
                "missing_decades": self.missing_decades, "window": list(self.window), "domains": list(self.domains),
                "tests": dict(self.tests),
                "intervals": {k: {n: c.to_dict() for n, c in v.items()} for k, v in self.curves.items()},
                "interval_meaning": "profile likelihood, delta chi2 = 4, noise only; scaled up by residuals above noise; "
                                    "conditional on the stated object"}


def assess(blocks, *, prior=None, bounds=None, omega=None, t_s=None, tolerance=0.1, fraction=0.2, test_prior=True, parts=None):
    """Full assessment of one data set.

    blocks: ScalarData, or a dict of them. With several values, "mean" gives the rate
    ranges and the others (principal directions) decide. The tensor-level status refers
    the widest interval to the largest principal value at that point; `principal` holds
    the status of each value against its own size, so a weak axis cannot hide behind a
    strong one. prior: ObjectPrior, or bounds: RateBounds that still follow from their prior
    (`checked_bounds`). Without either nothing limits how slow a relaxation may be, and
    whatever depends on slow terms is `unidentified`.
    parts: the data sets behind joined blocks, tested for being the same object.
    test_prior: True, False, or the result of a `prior_test` on these very blocks.
    """
    if isinstance(blocks, ScalarData):
        blocks = {"mean": blocks}
    if not blocks:
        raise ValueError("no data")
    if prior is not None and not isinstance(prior, ObjectPrior):
        raise ValueError("ObjectPrior required")
    b = checked_bounds(bounds) if bounds is not None else (None if prior is None else rate_bounds(prior))
    main = blocks.get("mean", next(iter(blocks.values())))
    values = {k: v for k, v in blocks.items() if k != "mean"} or {"mean": main}
    edge = main.window[0]
    tests = {}
    if b is not None and test_prior:
        tests["prior"] = test_prior if isinstance(test_prior, dict) else prior_test(values, b)
    refuted = tests.get("prior", {}).get("contradicted", False)
    bounded = b is not None and not refuted
    floor = b.lower if bounded else edge/1000
    cap = b.amplitude_max_m3 if bounded else None
    low = min(floor, main.window[1]/2)
    reasons, curves = [], {}
    if refuted:
        why = tests["prior"].get("reason")
        reasons.append("the data contradict the stated object; its bound is not used" if why is None else
                       f"the stated object cannot be tested on these data ({why}); its bound is not used")
    mixed = False
    if parts is not None:
        tests["consistency"] = consistency_test(parts, low_rate=floor, cap=cap)
        mixed = tests["consistency"]["inconsistent"]
        if mixed:
            reasons.append("the data sets contradict each other: not one object, or a systematic error between them")
    try:
        r = observable_rates(main, low=low, cap=cap, fraction=fraction)
    except ValueError as exc:
        reasons.append(str(exc))
        r = RateRanges(None, (low, edge), (main.window[1], np.inf), None, np.array([low]), np.array([np.inf]), 0.0, "")
    possible = floor if bounded else 0.0
    obs = r.observable
    if obs is not None:
        obs = (max(obs[0], possible), obs[1])
        obs = obs if obs[1] > obs[0]*(1+1e-9) else None
    top = obs[0] if obs is not None else max(edge, low*1.001)
    slow = (float(possible), float(top)) if top > possible*(1+1e-6) else None
    # What the physics excludes is not also "unobservable".
    fast = (float(max(obs[1] if obs is not None else top, possible)), np.inf)
    r = RateRanges(obs, slow, fast, float(b.lower) if bounded else None, r.grid, r.limit_m3, r.threshold_m3, r.criterion)
    reach = {}
    for name, d in values.items():
        q = quantity_intervals(d, low_rate=floor, omega=omega, t_s=t_s, tolerance=tolerance, cap=cap, bounded=bounded,
                               fast_from=fast[0] if bounded else None)
        curves[name] = {k: q[k] for k in ("real", "imag", "decay") if k in q}
        reach[name] = q.get("fast_reach", {})
    status, bands, ratios, principal = {}, {}, {}, {}
    for key, name in (("real", "absolute_real"), ("imag", "imaginary"), ("decay", "step_decay")):
        have = {k: c[key] for k, c in curves.items() if key in c}
        if not have:
            continue
        size = np.max([c.size for c in have.values()], axis=0)
        ratio = np.max([np.where(np.isfinite(c.ratio), c.half_width/size, np.inf) for c in have.values()], axis=0)
        ratios[name] = np.full(len(ratio), np.inf) if mixed else ratio
        ax = next(iter(have.values())).axis
        status[name], bands[name] = _overall(_grade(ratios[name], tolerance)), _run(ax, ratios[name], tolerance)
        for k, c in have.items():
            principal.setdefault(k, {})[name] = _overall(_grade(np.full(len(ax), np.inf) if mixed else c.ratio, tolerance))
    if "absolute_real" in ratios:
        both = np.maximum(ratios["absolute_real"], ratios["imaginary"])
        w = next(iter(curves.values()))["real"].axis
        ratios["absolute"] = both
        status["absolute"], bands["absolute"] = _overall(_grade(both, tolerance)), _run(w, both, tolerance)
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
    if bounded and b.lower > main.window[1]:
        reasons.append(f"every relaxation of this object is faster than {b.lower:.4g} rad/s, above the window")
    if obs is None:
        reasons.append("no rate range is observable at the stated threshold")
    if status.get("absolute") not in (None, IDENTIFIED):
        if main.dc is None and not main.offset.shape[1]:
            reasons.append("the DC limit is unknown")
        elif main.dc is not None and main.dc[2] > main.dc[0] and not (b is not None and b.nonmagnetic):
            reasons.append(f"the object may be magnetic: the DC limit lies anywhere between {main.dc[0]:.3g} and "
                           f"{main.dc[2]:.3g} m^3")
        reasons.append("pulse-only data are insufficient for the absolute spectrum over the whole band" if pulse_only
                       else "the absolute spectrum is not identified over the whole band")
    if status.get("step_decay") not in (None, IDENTIFIED):
        reasons.append("the step-off decay is not identified at every time")
    # The fast side is a cause only where taking away the most that its terms can add would
    # bring a point that is too wide within the tolerance. Elsewhere the rest of the width is
    # too large on its own.
    limited = False
    for key in ("real", "imag", "decay") if bounded else ():
        have = {k: c[key] for k, c in curves.items() if key in c}
        if not have:
            continue
        size = np.max([c.size for c in have.values()], axis=0)
        for k, c in have.items():
            wide = np.isfinite(c.ratio) & (c.half_width > tolerance*size)
            limited = limited or bool(np.any(wide & (c.half_width-reach[k][key] <= tolerance*size)))
    if bounded and slow is None and limited:
        reasons.append(f"relaxations faster than {fast[0]:.4g} rad/s leave little trace; only the amplitude bound limits them")
    weak = [k for k, v in principal.items() if v.get("absolute_real", IDENTIFIED) != IDENTIFIED
            or v.get("imaginary", IDENTIFIED) != IDENTIFIED]
    if weak and len(principal) > 1:
        reasons.append("not identified on their own: "+", ".join(sorted(weak)))
    return Assessment(r, b, status, bands, principal, tuple(reasons), _assumed(b if bounded else None, main), missing,
                      tuple(float(v) for v in main.window), main.domains, tests, curves, ratios, limited)


def _assumed(bounds, data):
    if bounds is not None:
        return tuple(bounds.assumptions)
    return (f"relaxations faster than {10*data.window[1]:.3g} rad/s act like ones at that rate",)


def term_flags(zeta, ranges):
    """`ranges`: RateRanges or its dict. Per reported relaxation term: 'observable',
    'unobservable_slow', 'unobservable_fast' or 'excluded_by_physics'.

    'observable' is a statement about the rate range. A single term of a grid fit is not
    identified individually; only quantities that sum over terms can be.
    """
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
    f_max_hz: float = 1e5
    first_gate_s: float = 8e-6
    max_window_s: float = 0.05
    max_pulse_s: float = 5e-3
    max_duty: float = 0.2

    def __post_init__(self):
        for v in (self.f_min_hz, self.f_max_hz, self.first_gate_s, self.max_window_s, self.max_pulse_s, self.max_duty):
            positive(v, "instrument limit")


def recommend(assessment, limits=Limits(), *, coil_tau_s=None):
    """Additional measurements that could resolve what is not identified.

    Rule based. `prism.waveform_model.predicted_assessment` predicts what each of them
    would achieve on a given bench. `feasible` is judged against `limits`; a setting
    outside them is still listed with what blocks it.
    """
    a = assessment
    r, b = a.ranges, a.bounds
    complete = all(a.status.get(k, IDENTIFIED) == IDENTIFIED for k in ("absolute", "absolute_real", "imaginary", "step_decay"))
    if complete and r.unobservable_slow is None:
        return []
    out = []

    def add(kind, why, *, target=None, settings=None, blocked=(), **extra):
        out.append({"kind": kind, "target_rad_s": None if target is None else float(target), "settings": settings or {},
                    "feasible": not blocked, "blocked_by": list(blocked), "why": why, **extra})
    if a.tests.get("consistency", {}).get("inconsistent"):
        add("repeat_on_one_object", "the data sets contradict each other: check that object, pose and calibration are the same")
    if not a.bounded:
        add("object_prior", "state size, permeability and conductivity limits: without them no pulse measurement can exclude "
            "slower relaxations" if b is None else
            "re-check the stated size, conductivity and permeability: the data contradict them")
    lo, hi = a.window
    target = b.lower if a.bounded else (r.observable[0] if r.observable else lo)/10
    slow_side = r.unobservable_slow is not None or not a.bounded or target < lo
    # M(0) is open: no pulse and no averaging can settle it, a spectrum can.
    open_dc = a.open_dc and "fd" not in a.domains
    if a.bounded and b.lower > hi:
        # Everything this object does happens before the first gate or above the band.
        gate, f = .3/b.lower, b.lower/(2*np.pi)
        add("earlier_gates", "the object decays before the first gate", target=b.lower, settings={"first_gate_s": float(gate)},
            blocked=[f"needs {gate:.3g} s, below {limits.first_gate_s:.3g} s"] if gate < limits.first_gate_s else [])
        add("higher_frequency", "the object responds above the measured band", target=b.lower,
            settings={"frequencies_hz": [float(q) for q in np.geomspace(.2*f, 3*f, 6)]},
            blocked=[f"needs {3*f:.3g} Hz, above {limits.f_max_hz:.3g} Hz"] if 3*f > limits.f_max_hz else [])
        slow_side = False
    if open_dc and not slow_side:
        f = np.geomspace(max(limits.f_min_hz, .3*min(target, lo)/(2*np.pi)), min(limits.f_max_hz, 2*hi/(2*np.pi)), 8)
        for kind in ("low_frequency_stepped_sine", "low_frequency_multisine"):
            add(kind, "the object may be magnetic: a pulse holds no DC information, a spectrum measures the real part "
                "directly", target=target, settings={"frequencies_hz": [float(q) for q in f]}, partially_useful=False,
                feasible_frequencies_hz=[float(q) for q in f])
        add("object_prior", "or show that the object is nonmagnetic, e.g. with a magnet, and state it", target=None)
    likely = None if b is None else (b.fem.get("envelope_rad_s") or [None])[0]
    if slow_side:
        top = max(r.observable[0] if r.observable else lo, target*3)
        window, width = 1/target, 0.7/target
        blocked = [f"window {window:.3g} s exceeds {limits.max_window_s:.3g} s"] if window > limits.max_window_s else []
        if window > 1.05/lo or "td" not in a.domains:
            add("extended_window", "gates reach the slowest physically possible relaxation" if a.bounded else
                "gates reach a decade below the present window; this narrows but does not close the range", target=target,
                settings={"last_gate_s": float(window), "half_period_s": float(1.2*window)}, blocked=list(blocked))
        half = max(width+1.2*window, width/limits.max_duty)
        if width > limits.max_pulse_s:
            blocked.append(f"pulse {width:.3g} s exceeds {limits.max_pulse_s:.3g} s")
        if half > 2*limits.max_window_s:
            blocked.append(f"duty limit needs a half period of {half:.3g} s")
        note = "a longer pulse excites the slow modes that a short one suppresses"
        if coil_tau_s is not None and width < coil_tau_s:
            note += "; the coil current does not settle within this pulse"
        add("longer_pulse", note, target=target, settings={"width_s": float(width), "last_gate_s": float(max(window, 1/lo)),
                                                           "half_period_s": float(half)}, blocked=blocked)
        f_lo = .3*target/(2*np.pi)
        f = np.geomspace(f_lo, max(2*top/(2*np.pi), 3*f_lo), 6)
        blocked = [f"needs {f_lo:.3g} Hz, below the {limits.f_min_hz:.3g} Hz limit"] if f_lo < limits.f_min_hz else []
        useful = [float(q) for q in f if q >= limits.f_min_hz]
        if blocked and useful and useful[0] > limits.f_min_hz*1.2:
            useful = [float(limits.f_min_hz)]+useful
        for kind, why in (("low_frequency_stepped_sine", "measures the real part directly, best signal per tone"),
                          ("low_frequency_multisine", "measures the real part directly, all tones in one record")):
            add(kind, why, target=target, settings={"frequencies_hz": [float(q) for q in f]}, blocked=blocked,
                partially_useful=bool(blocked and len(useful) >= 2), feasible_frequencies_hz=useful)
    if not complete and a.bounded and b.lower <= hi and not slow_side and not open_dc:
        # Nothing is missing on the slow side: noise, or the fast end where the intervals show
        # that it can account for the width. Earlier gates only for pulse data.
        add("more_signal", "the present data are too noisy for the stated tolerance: average longer, add poses or raise the "
            "drive inside its limit")
        gate, f = .3/hi, hi/(2*np.pi)
        if a.fast_limited and "td" in a.domains:
            add("earlier_gates", "fast relaxations leave little trace; only the amplitude bound limits them", target=hi,
                settings={"first_gate_s": float(gate)},
                blocked=[f"needs {gate:.3g} s, below {limits.first_gate_s:.3g} s"] if gate < limits.first_gate_s else [])
        if a.fast_limited:
            add("higher_frequency", "fast relaxations leave little trace; only the amplitude bound limits them", target=hi,
                settings={"frequencies_hz": [float(q) for q in np.geomspace(f, 10*f, 6)]},
                blocked=[f"needs {10*f:.3g} Hz, above {limits.f_max_hz:.3g} Hz"] if 10*f > limits.f_max_hz else [])
    for q in out:
        q["fem_likely_slowest_rad_s"] = likely
    return sorted(out, key=lambda q: (not q["feasible"], not q.get("partially_useful", False)))
