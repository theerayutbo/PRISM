"""Chirp (CH-MPT) engine: swept excitation, current-normalised deconvolution.

One period holds the tapered sweep and a quiet tail. Repeating the period makes the
record periodic, so every FFT bin is exact and no window is applied to the data.
Each bin gives an impedance with its own variance from repeats; bins are then
combined around each analysis frequency by a local fit, not by a global model.

    Z(k) = <V I*> / (<|I|^2> + reg)          bias factor = <|I|^2>/(<|I|^2> + reg)
"""
from dataclasses import dataclass, field

import numpy as np

from .conventions import axis, positive
from .fd_inversion import with_quantisation


def tukey(n, fraction):
    """Raised-cosine taper on each end; fraction is the total tapered share."""
    if not 0 <= fraction <= 1 or n < 2:
        raise ValueError("taper fraction must be within 0 to 1")
    w = np.ones(n)
    m = int(np.floor(fraction*n/2))
    if m > 0:
        e = 0.5*(1-np.cos(np.pi*(np.arange(m)+.5)/m))
        w[:m], w[-m:] = e, e[::-1]
    return w


@dataclass(frozen=True)
class ChirpDesign:
    f_start_hz: float
    f_stop_hz: float
    duration_s: float
    samples: int
    sample_rate_hz: float
    peak_v: float = 1.0
    kind: str = "log"
    taper: float = 0.1
    window: str = "tukey"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        a, b = positive(self.f_start_hz, "start"), positive(self.f_stop_hz, "stop")
        fs = positive(self.sample_rate_hz, "sample rate")
        positive(self.peak_v, "peak")
        if b <= a or b > 0.4*fs:
            raise ValueError("need f_start < f_stop <= 0.4 sample rate")
        if self.kind not in {"linear", "log"} or self.window not in {"tukey", "hann", "none"}:
            raise ValueError("unknown chirp kind or window")
        if type(self.samples) is not int or self.samples < 64:
            raise ValueError("invalid record length")
        n = int(round(positive(self.duration_s, "duration")*fs))
        if n > self.samples:
            raise ValueError("sweep longer than the period")
        if a*self.duration_s < 1:
            raise ValueError("less than one cycle at the start frequency")

    @property
    def sweep_samples(self):
        return int(round(self.duration_s*self.sample_rate_hz))

    @property
    def period_s(self):
        return self.samples/self.sample_rate_hz

    def instantaneous_frequency(self, t):
        x = np.asarray(t, float)/self.duration_s
        if self.kind == "linear":
            return self.f_start_hz+(self.f_stop_hz-self.f_start_hz)*x
        return self.f_start_hz*(self.f_stop_hz/self.f_start_hz)**x

    def waveform(self):
        n = self.sweep_samples
        t = np.arange(n)/self.sample_rate_hz
        a, b, d = self.f_start_hz, self.f_stop_hz, self.duration_s
        if self.kind == "linear":
            phase = 2*np.pi*(a*t+(b-a)*t*t/(2*d))
        else:
            r = np.log(b/a)
            phase = 2*np.pi*a*d/r*(np.exp(r*t/d)-1)
        w = {"tukey": lambda: tukey(n, self.taper), "hann": lambda: tukey(n, 1.0),
             "none": lambda: np.ones(n)}[self.window]()
        out = np.zeros(self.samples)
        out[:n] = np.sin(phase)*w
        return out*self.peak_v/np.max(np.abs(out))


def deconvolve(v, i, *, regularisation=1e-6):
    """Per-bin impedance from settled periods.

    v: (C,P,K) and i: (P,K) spectra. Returns z, component sigma, bias factor and
    magnitude-squared coherence, all per (C,K) except the bias factor (K,).
    """
    if not np.isfinite(regularisation) or regularisation < 0:
        raise ValueError("nonnegative regularisation required")
    p = i.shape[0]
    power = np.mean(np.abs(i)**2, axis=0)
    reg = regularisation*power.max()
    bias = power/(power+reg) if reg > 0 else np.ones_like(power)
    safe = np.where(np.abs(i.mean(0)) > 0, i, 1e-300)
    z = np.empty(v.shape[::2], complex)
    s = np.empty(v.shape[::2])
    coh = np.empty(v.shape[::2])
    for c in range(v.shape[0]):
        z[c], s[c] = _ratio_bins(v[c], safe)
        cross = np.mean(v[c]*np.conj(i), axis=0)
        den = power*np.mean(np.abs(v[c])**2, axis=0)
        coh[c] = np.where(den > 0, np.abs(cross)**2/np.where(den > 0, den, 1), 0)
    # Averaged coherence is biased up by 1/P for pure noise; remove that floor.
    coh = np.clip((coh-1/p)/(1-1/p), 0, 1)
    return z*bias, s*bias, bias, coh


def _ratio_bins(v, i):
    p = v.shape[0]
    if p < 3:
        raise ValueError("at least three repeated periods required")
    vm, im = v.mean(0), i.mean(0)
    z = vm/im
    e = (v-vm)-z*(i-im)
    var = np.sum(np.abs(e)**2, axis=0)/(p-1)/p/np.abs(im)**2
    return z, np.sqrt(var/2)


def _local_fit(f, y, s, f0, order):
    """Weighted polynomial in log frequency; value and sigma at f0."""
    x = np.log(f/f0)
    span = max(np.max(np.abs(x)), 1e-9)
    a = np.vander(x/span, order+1, increasing=True)
    b = a/s[:, None]
    c = np.linalg.pinv(b)
    w = c[0]/s
    value = np.sum(w*y)
    sigma = np.sqrt(np.sum((w*s)**2))
    dof = 2*(len(f)-(order+1))
    chi2 = np.sum(np.abs((a@(c@(y/s)))-y)**2/s**2)/dof if dof > 0 else np.nan
    return value, sigma, chi2


def analyse(record, design, analysis_hz, *, settle_periods=1, saturation_v=None, regularisation=1e-6,
            half_width_decades=0.06, order=2, min_bias=0.9, min_bins=3):
    """Impedance at the analysis frequencies with confidence and uncertainty.

    A target is unsupported (NaN) when it lies outside the sweep or when too few bins
    in its neighbourhood carry enough current. Nothing is extrapolated.
    """
    if len(record.t_s) != design.samples or not np.isclose(record.sample_rate_hz, design.sample_rate_hz, rtol=1e-9):
        raise ValueError("record does not match the design")
    if saturation_v is not None and np.max(np.abs(record.rx_v)) >= saturation_v:
        raise ValueError("receiver saturation")
    if record.rx_v.shape[1]-settle_periods < 3:
        raise ValueError("at least three settled periods required")
    targets = axis(analysis_hz, "analysis frequency")
    n = design.samples
    v = np.fft.rfft(record.rx_v[:, settle_periods:], axis=-1)[..., 1:n//2]*2/n/record.rx_gain
    i = np.fft.rfft(record.current_a[settle_periods:], axis=-1)[..., 1:n//2]*2/n
    f = np.arange(1, n//2)*design.sample_rate_hz/n
    z, s, bias, coh = deconvolve(v, i, regularisation=regularisation)
    s = with_quantisation(s, record, np.maximum(np.abs(i.mean(0)), 1e-300)[None], n)
    c = z.shape[0]
    out = np.full((len(targets), c), np.nan+0j)
    sig = np.full((len(targets), c), np.nan)
    conf = np.zeros(len(targets))
    chi = np.full((len(targets), c), np.nan)
    used = np.zeros(len(targets), int)
    w = 2*np.pi*f
    for k, ft in enumerate(targets):
        if not design.f_start_hz <= ft <= design.f_stop_hz:
            continue
        half = half_width_decades
        good = bias >= min_bias
        for _ in range(4):
            m = good & (np.abs(np.log10(f/ft)) <= half)
            # Sparse low-frequency bins need a wider neighbourhood, inside limits.
            if m.sum() >= max(min_bins, order+2):
                break
            half *= 1.5
        if m.sum() < min_bins:
            continue
        o = min(order, m.sum()-1)
        inside = f[m].min() <= ft <= f[m].max()
        if not inside:
            continue
        used[k] = m.sum()
        for ch in range(c):
            # Remove the bias per bin, and the j w trend, before fitting.
            y = z[ch, m]/bias[m]/(1j*w[m])
            sy = s[ch, m]/bias[m]/w[m]
            sy = np.where(sy > 0, sy, np.max(sy)+1e-300)
            val, sg, chi[k, ch] = _local_fit(f[m], y, sy, ft, o)
            out[k, ch] = val*1j*2*np.pi*ft
            sig[k, ch] = sg*2*np.pi*ft*max(1.0, np.sqrt(chi[k, ch]) if np.isfinite(chi[k, ch]) else 1.0)
        conf[k] = float(np.min(np.median(coh[:, m], axis=1))*np.median(bias[m]))
    tail = record.rx_v[:, settle_periods:, int(.98*n):]
    head = np.sqrt(np.mean(record.rx_v[:, settle_periods:]**2))
    tail_ratio = float(np.sqrt(np.mean((tail-tail.mean(-1, keepdims=True))**2))/head) if head > 0 else 0.0
    supported = np.isfinite(out).all(1)
    return {"frequency_hz": targets, "z_ohm": out, "sigma_ohm": sig, "pose": record.pose,
            "confidence": conf, "supported": supported, "bins_used": used, "local_chi2": chi,
            "tail_ratio": tail_ratio, "single_shot_safe": bool(tail_ratio < 0.02),
            "bins": {"frequency_hz": f, "bias": bias, "coherence": coh, "current_a": np.abs(i.mean(0))}}


def duration_s(design, periods):
    return float(design.period_s*periods)


def crest(design):
    x = design.waveform()[:design.sweep_samples]
    return float(np.max(np.abs(x))/np.sqrt(np.mean(x**2)))
