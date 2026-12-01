"""Multisine (MS-MPT) engine: simultaneous coherent tones.

Tones sit exactly on FFT bins of one period. By default only odd bins are used, so
every second-order product falls on an even (empty) bin and is measurable instead
of hidden. Unexcited bins are used to detect distortion and leakage.
"""
from dataclasses import dataclass, field

import numpy as np

from .conventions import axis, positive
from .fd_inversion import ratio_statistics, with_quantisation


# ---------------------------------------------------------------- tone selection

def third_order_hits(bins, max_bin=None):
    """Excited bins that coincide with a third-order product of other excited bins.

    Products of the form a+b-c with c != a, b are counted; a+a-a is the tone itself.
    """
    b = np.array(sorted(set(int(v) for v in bins)))
    n = len(b)
    if n < 2:
        return []
    top = int(b[-1])
    present = np.zeros(top+1, bool)
    present[b] = True
    i, j = np.triu_indices(n)
    pair = b[i]+b[j]
    hit = np.zeros(top+1, bool)
    for q in range(n):
        k = np.abs(pair-b[q])[(i != q) & (j != q)]
        k = k[k <= top]
        hit[k[present[k]]] = True
        k = pair+b[q]
        k = k[k <= top]
        hit[k[present[k]]] = True
    return [int(v) for v in np.flatnonzero(hit)]


def second_order_hits(bins):
    b = sorted(set(int(v) for v in bins))
    s = set(b)
    hit = set()
    for i, x in enumerate(b):
        for y in b[i:]:
            for k in (x+y, abs(x-y)):
                if k in s and k != 0:
                    hit.add(k)
    return sorted(hit)


def select_bins(targets_hz, *, sample_rate_hz, samples, odd_only=True, relative_tolerance=.08,
                avoid_collisions=True, min_hz=0.0):
    """Snap target frequencies to distinct bins, preferring few third-order hits.

    Returns (bins, relative snapping error). Frequencies below one bin or above
    40 percent of the sample rate are refused.
    """
    f = axis(targets_hz, "frequency")
    fs = positive(sample_rate_hz, "sample rate")
    f0 = fs/samples
    if f[-1] > .4*fs:
        raise ValueError("highest tone is too close to Nyquist")
    first = max(1, int(np.ceil(min_hz/f0*(1-1e-9))))
    chosen, err = [], []
    for t in f:
        ideal = t/f0
        lo, hi = ideal*(1-relative_tolerance), ideal*(1+relative_tolerance)
        cand = [k for k in range(max(first, int(np.floor(lo))), int(np.ceil(hi))+1)
                if (k % 2 == 1 or not odd_only) and k not in chosen]
        near = [k for k in cand if lo <= k <= hi]
        if not near:
            # Coarse bins at low frequency: take the closest allowed one, up to a
            # factor of two away. Beyond that the request cannot be honoured.
            wide = [k for k in range(first, int(2*ideal)+2)
                    if (k % 2 == 1 or not odd_only) and k not in chosen and k < samples*.4]
            if not wide:
                raise ValueError("too many tones for the available bins")
            near = [min(wide, key=lambda k: abs(k-ideal))]

        def cost(k):
            hits = len(third_order_hits(chosen+[k])) if avoid_collisions and len(chosen) > 1 else 0
            return (hits, abs(k/ideal-1))
        # Only the closest candidates are worth a collision check.
        near = sorted(near, key=lambda k: abs(k/ideal-1))[:24]
        best = min(near, key=cost)
        chosen.append(best)
        err.append(best*f0/t-1)
    order = np.argsort(chosen)
    return np.asarray(chosen)[order], np.asarray(err)[order]


def frequency_targets(f_min, f_max, count, spacing="log", custom=None):
    if spacing == "custom":
        return axis(custom, "custom frequencies")
    a, b = positive(f_min, "f_min"), positive(f_max, "f_max")
    if b <= a or type(count) is not int or count < 2:
        raise ValueError("invalid frequency range")
    if spacing == "log":
        return np.geomspace(a, b, count)
    if spacing == "linear":
        return np.linspace(a, b, count)
    raise ValueError("spacing must be log, linear or custom")


# ---------------------------------------------------------------- phases

def synthesize(bins, amplitudes, phases, samples):
    spec = np.zeros(samples//2+1, complex)
    spec[np.asarray(bins)] = np.asarray(amplitudes)*np.exp(1j*np.asarray(phases))*samples/2
    return np.fft.irfft(spec, samples)


def crest_factor(x):
    rms = np.sqrt(np.mean(np.square(x)))
    if rms == 0:
        raise ValueError("zero waveform")
    return float(np.max(np.abs(x))/rms)


def schroeder_phases(amplitudes):
    """Schroeder (1970) phases for an arbitrary power spectrum."""
    p = np.square(np.asarray(amplitudes, float))
    p = p/p.sum()
    n = len(p)
    return np.array([-2*np.pi*np.sum((k-np.arange(k))*p[:k]) for k in range(n)])


def _polish(b, a, phi, n):
    """Descend the p-norm with growing p; the peak is the p -> infinity limit."""
    from scipy.optimize import minimize
    rms = np.sqrt(np.sum(a*a)/2)

    def objective(q, p):
        x = synthesize(b, a, q, n)/rms
        m = np.max(np.abs(x))
        y = np.abs(x/m)
        total = np.mean(y**p)
        value = np.log(m)+np.log(total)/p
        # d(value)/dx, then project on each tone derivative.
        g = np.sign(x)*y**(p-1)/(n*total*m*rms)
        spec = np.fft.rfft(g)[b]
        return value, -a*np.imag(np.exp(1j*q)*np.conj(spec))

    for p in (4, 8, 16, 32, 64):
        phi = minimize(objective, phi, args=(p,), jac=True, method="L-BFGS-B", options={"maxiter": 60}).x
    return phi


def minimise_crest(bins, amplitudes, samples, *, iterations=120, restarts=4, seed=0):
    """Iterative clipping from Schroeder, Newman and random starts, then p-norm descent.

    A local search: the result is the best found, not a proven optimum.
    """
    b, a = np.asarray(bins, int), np.asarray(amplitudes, float)
    n = int(max(1024, 6*b.max()))
    if n % 2:
        n += 1
    rng = np.random.default_rng(seed)
    starts = [schroeder_phases(a), -np.pi*np.arange(len(b))**2/len(b)]
    starts += [rng.uniform(-np.pi, np.pi, len(b)) for _ in range(restarts)]
    found = []
    for phi in starts:
        phi = np.array(phi, float)
        best = (np.inf, None)
        for it in range(iterations):
            x = synthesize(b, a, phi, n)
            c = crest_factor(x)
            if c < best[0]:
                best = (c, phi.copy())
            level = np.max(np.abs(x))*(0.75+0.2*it/iterations)
            phi = np.angle(np.fft.rfft(np.clip(x, -level, level))[b])
        found.append(best)
    found.sort(key=lambda v: v[0])
    for c0, phi in list(found[:2]):
        q = _polish(b, a, phi, n)
        c = crest_factor(synthesize(b, a, q, n))
        if c < c0:
            found.append((c, q))
    c, phi = min(found, key=lambda v: v[0])
    return phi, float(c)


@dataclass(frozen=True)
class MultisineDesign:
    bins: np.ndarray
    amplitude_v: np.ndarray
    phase_rad: np.ndarray
    samples: int
    sample_rate_hz: float
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        b = np.asarray(self.bins, int)
        if (b.ndim != 1 or not len(b) or np.any(np.diff(b) <= 0) or b[0] < 1
                or b[-1] >= self.samples/2 or np.asarray(self.amplitude_v).shape != b.shape
                or np.asarray(self.phase_rad).shape != b.shape):
            raise ValueError("invalid multisine design")
        if not np.all(np.isfinite(self.amplitude_v) & (np.asarray(self.amplitude_v) > 0)):
            raise ValueError("positive tone amplitudes required")

    @property
    def frequency_hz(self):
        return np.asarray(self.bins)*self.sample_rate_hz/self.samples

    @property
    def period_s(self):
        return self.samples/self.sample_rate_hz

    def waveform(self):
        return synthesize(self.bins, self.amplitude_v, self.phase_rad, self.samples)

    @property
    def peak_v(self):
        return float(np.max(np.abs(self.waveform())))

    @property
    def crest(self):
        return crest_factor(self.waveform())


def design(targets_hz, *, sample_rate_hz=125e6/128, samples=16384, peak_v=1.0, relative_amplitude=None,
           phases="minimise", odd_only=True, avoid_collisions=True, seed=0):
    """Multisine scaled to a peak voltage, not to an RMS that could overrange the DAC."""
    bins, err = select_bins(targets_hz, sample_rate_hz=sample_rate_hz, samples=samples,
                            odd_only=odd_only, avoid_collisions=avoid_collisions)
    n = len(bins)
    rel = np.ones(n) if relative_amplitude is None else np.asarray(relative_amplitude, float)
    if rel.shape != (n,) or not np.all(np.isfinite(rel) & (rel > 0)):
        raise ValueError("one positive relative amplitude per tone")
    if isinstance(phases, str):
        if phases == "minimise":
            phi, _ = minimise_crest(bins, rel, samples, seed=seed)
        elif phases == "schroeder":
            phi = schroeder_phases(rel)
        elif phases == "zero":
            phi = np.zeros(n)
        elif phases == "random":
            phi = np.random.default_rng(seed).uniform(-np.pi, np.pi, n)
        else:
            raise ValueError("unknown phase rule")
    else:
        phi = np.asarray(phases, float)
        if phi.shape != (n,) or not np.isfinite(phi).all():
            raise ValueError("one finite phase per tone")
    x = synthesize(bins, rel, phi, samples)
    amp = rel*positive(peak_v, "peak voltage")/np.max(np.abs(x))
    return MultisineDesign(bins, amp, phi, int(samples), float(sample_rate_hz),
                           {"snap_error": err, "third_order_contaminated": third_order_hits(bins),
                            "second_order_contaminated": second_order_hits(bins),
                            "odd_only": bool(odd_only)})


# ---------------------------------------------------------------- analysis

def spectra(record, settle_periods):
    if settle_periods < 0 or record.rx_v.shape[1]-settle_periods < 3:
        raise ValueError("at least three settled periods required")
    n = record.rx_v.shape[2]
    k = 2/n
    return (np.fft.rfft(record.rx_v[:, settle_periods:], axis=-1)*k/record.rx_gain,
            np.fft.rfft(record.current_a[settle_periods:], axis=-1)*k)


def distortion(mean_spectrum, sem, bins):
    """Energy on unexcited bins of one averaged channel.

    Ratios are amplitudes relative to the rms excited line. `snr` values compare the
    detection lines with the repeat noise on the same lines.
    """
    n = len(mean_spectrum)
    exc = np.zeros(n, bool)
    exc[bins] = True
    top = min(n-2, 3*int(bins[-1]))
    idx = np.arange(1, top+1)
    ref = np.sqrt(np.mean(np.abs(mean_spectrum[bins])**2))
    out = {}
    for name, m in (("even", (idx % 2 == 0) & ~exc[idx]), ("odd", (idx % 2 == 1) & ~exc[idx])):
        lines = idx[m]
        if not len(lines):
            out[name] = {"ratio": None, "snr": None, "worst_bin": None, "worst_ratio": None}
            continue
        p = np.abs(mean_spectrum[lines])
        noise = np.sqrt(np.mean(sem[lines]**2))
        j = int(np.argmax(p))
        out[name] = {"ratio": float(np.sqrt(np.mean(p**2))/ref),
                     "snr": float(np.sqrt(np.mean(p**2))/noise) if noise > 0 else np.inf,
                     "worst_bin": int(lines[j]), "worst_ratio": float(p[j]/ref),
                     "worst_snr": float(p[j]/max(sem[lines[j]], 1e-300))}
    return out


def leakage(spectrum_periods, bins):
    """Coherence check: lines next to a tone and period-to-period phase drift.

    An exactly coherent periodic signal has the same phase in every period and no
    skirt. A clock error e advances the phase of bin k by 2*pi*k*e per period.
    """
    mean = spectrum_periods.mean(0)
    n = len(mean)
    exc = set(int(b) for b in bins)
    skirt, floor = [], []
    for b in bins:
        for d in (-2, -1, 1, 2):
            k = int(b)+d
            if 0 < k < n and k not in exc:
                skirt.append(abs(mean[k])/abs(mean[b]))
    far = [k for k in range(1, n) if k not in exc and min(abs(k-b) for b in exc) > 4]
    if far:
        floor = np.abs(mean[np.asarray(far[:4000])])
    ph = np.unwrap(np.angle(spectrum_periods[:, bins]/spectrum_periods[0, bins]), axis=0)
    p = np.arange(len(ph))
    slope = np.polyfit(p, ph, 1)[0] if len(ph) > 1 else np.zeros(len(bins))
    w = np.abs(mean[bins])**2
    k = np.asarray(bins, float)
    e = float(np.sum(w*slope*k)/np.sum(w*k*k)/(2*np.pi))
    resid = ph-np.outer(p, 2*np.pi*k*e)
    return {"skirt_max": float(max(skirt)) if skirt else None,
            "skirt_rms": float(np.sqrt(np.mean(np.square(skirt)))) if skirt else None,
            "floor_median": float(np.median(floor)) if len(floor) else None,
            "clock_error_ppm": e*1e6,
            "phase_drift_rad_per_period": float(np.max(np.abs(slope))),
            "residual_phase_rms_rad": float(np.sqrt(np.mean(resid**2)))}


def analyse(record, design, *, settle_periods=1, saturation_v=None, min_current_a=1e-9,
            max_skirt=1e-2, max_phase_drift=1e-2, max_distortion=3e-3):
    """Current-normalised impedance per tone with noise, distortion and leakage evidence.

    `quality_ok` requires no saturation, coherence inside the limits, and no
    statistically significant distortion line above `max_distortion` (amplitude ratio
    to the rms tone). Third-order products that land on excited tones are not visible.
    """
    if len(record.t_s) != design.samples or not np.isclose(record.sample_rate_hz, design.sample_rate_hz, rtol=1e-9):
        raise ValueError("record does not match the design; coherent sampling is lost")
    if saturation_v is not None and np.max(np.abs(record.rx_v)) >= saturation_v:
        raise ValueError("receiver saturation")
    v, i = spectra(record, settle_periods)
    b = np.asarray(design.bins)
    if np.any(np.abs(i[:, b].mean(0)) < min_current_a):
        raise ValueError("tone current below quality threshold")
    p = i.shape[0]
    z = np.empty((len(b), v.shape[0]), complex)
    s = np.empty((len(b), v.shape[0]))
    for j, k in enumerate(b):
        z[j], s[j] = ratio_statistics(v[:, :, k], i[:, k])
    s = with_quantisation(s, record, np.abs(i[:, b].mean(0))[:, None], design.samples)
    sem_i = i.std(0, ddof=1)/np.sqrt(p)
    sem_v = v.std(1, ddof=1)/np.sqrt(p)
    leak = leakage(i, b)
    dist_i = distortion(i.mean(0), sem_i, b)
    dist_v = [distortion(v[c].mean(0), sem_v[c], b) for c in range(v.shape[0])]
    reasons = []
    if leak["skirt_max"] is not None and leak["skirt_max"] > max_skirt:
        reasons.append("spectral_leakage")
    if leak["phase_drift_rad_per_period"] > max_phase_drift:
        reasons.append("clock_drift")
    for name, d in [("current", dist_i)]+[(f"rx{c}", d) for c, d in enumerate(dist_v)]:
        for order in ("even", "odd"):
            q = d[order]
            if q["worst_ratio"] is not None and q["worst_ratio"] > max_distortion and q["worst_snr"] > 6:
                reasons.append(f"{order}_order_distortion_{name}")
    return {"frequency_hz": design.frequency_hz, "z_ohm": z, "sigma_ohm": s, "pose": record.pose,
            "current_a": np.abs(i[:, b].mean(0)), "snr": np.abs(z)/np.maximum(s*np.sqrt(2), 1e-300),
            "distortion": {"current": dist_i, "rx": dist_v}, "leakage": leak,
            "contaminated_third_order": design.meta.get("third_order_contaminated", []),
            "quality_ok": not reasons, "reasons": reasons}


def duration_s(design, periods):
    return float(design.period_s*periods)
