"""Per-record signal evidence for every excitation method.

Each function returns {"reasons": [...], "untested": [...], ...}. A reason blocks the
green indicator. `untested` lists failure types the method cannot see in one record; the
gate and the dashboard show that list next to an empty reason list.
"""
import numpy as np

from .td_signal import fold, time_zero

MAX_PHASE_DRIFT = 1e-2        # rad per period
MAX_DISTORTION = 3e-3         # amplitude ratio
MIN_SNR = 6.0
MAX_TIME_DRIFT_SAMPLES = 0.1  # over the whole record
MAX_GAIN_DRIFT = 0.01         # over the whole record
BELOW = f"distortion below {100*MAX_DISTORTION:g} percent"


def _phase_drift(lines):
    """Largest |phase slope| (rad/period) of (P, K) complex lines, and its scatter."""
    ph = np.unwrap(np.angle(lines/lines[0]), axis=0)
    slope = np.polyfit(np.arange(len(ph)), ph, 1)[0]
    return float(np.max(np.abs(slope)))


def _exceeds(amplitude, noise, reference):
    return bool(amplitude > MAX_DISTORTION*reference and amplitude > MIN_SNR*noise)


def receiver_health(rx, reference):
    """Dead channel or gain drift over the record. rx: (C,P,N), reference: (P,N)."""
    reasons = []
    ref = reference-reference.mean(-1, keepdims=True)
    for c, x in enumerate(rx):
        if np.ptp(x) == 0 or not np.isfinite(x).all():
            reasons.append(f"receiver_dead_rx{c}")
            continue
        # Per-period gain against the mean record, normalised by the period's own current.
        y = x-x.mean(-1, keepdims=True)
        m = y.mean(0)
        g = (y@m)/(m@m)
        gi = (ref@ref.mean(0))/(ref.mean(0)@ref.mean(0))
        g = g/gi
        p = np.arange(len(g))
        if len(g) < 4:
            continue
        fit = np.polyfit(p, g, 1)
        resid = g-np.polyval(fit, p)
        se = np.sqrt(np.sum(resid**2)/(len(g)-2)/np.sum((p-p.mean())**2))
        # Noise in y biases g by a common factor only, so the trend stays meaningful.
        if abs(fit[0])*len(g) > MAX_GAIN_DRIFT*abs(g.mean()) and abs(fit[0]) > MIN_SNR*se:
            reasons.append(f"gain_drift_rx{c}")
    return reasons


def stepped_sine(record, tone, *, settle_periods=1):
    cur, rx = record.current_a[settle_periods:], record.rx_v[:, settle_periods:]/record.rx_gain
    n = tone.samples
    i = np.fft.rfft(cur, axis=-1)*2/n
    reasons = receiver_health(rx, cur)
    drift = _phase_drift(i[:, [tone.cycles]])
    if drift > MAX_PHASE_DRIFT:
        reasons.append("clock_drift")
    for name, spec in [("current", i)]+[(f"rx{c}", np.fft.rfft(rx[c], axis=-1)*2/n) for c in range(len(rx))]:
        mean, sem = spec.mean(0), spec.std(0, ddof=1)/np.sqrt(len(spec))
        for h in (2, 3, 4, 5):
            k = h*tone.cycles
            if k < n//2 and _exceeds(abs(mean[k]), sem[k], abs(mean[tone.cycles])):
                reasons.append(f"{'even' if h % 2 == 0 else 'odd'}_order_distortion_{name}")
    return {"reasons": sorted(set(reasons)), "untested": [BELOW], "phase_drift_rad_per_period": drift}


def chirp(record, design, *, settle_periods=1):
    cur, rx = record.current_a[settle_periods:], record.rx_v[:, settle_periods:]/record.rx_gain
    n = design.samples
    f = np.arange(n//2+1)*design.sample_rate_hz/n
    i = np.fft.rfft(cur, axis=-1)*2/n
    amp = np.abs(i.mean(0))
    band = (f >= 1.2*design.f_start_hz) & (f <= .8*design.f_stop_hz)
    strong = np.flatnonzero(band & (amp > .2*amp[band].max()))
    reasons = receiver_health(rx, cur)
    drift = _phase_drift(i[:, strong])
    # The lowest strong lines drift least per period and therefore do not wrap.
    low = _phase_drift(i[:, strong[:max(4, len(strong)//20)]])
    if max(drift, low) > MAX_PHASE_DRIFT:
        reasons.append("clock_drift")
    top = min(3*design.f_stop_hz, .45*design.sample_rate_hz)
    out = (f > 1.3*design.f_stop_hz) & (f < top)
    edge = np.flatnonzero(band)[-8:]
    if out.any():
        for c in range(-1, len(rx)):
            spec = i if c < 0 else np.fft.rfft(rx[c], axis=-1)*2/n
            mean, sem = spec.mean(0), spec.std(0, ddof=1)/np.sqrt(len(spec))
            level = np.sqrt(np.mean(np.abs(mean[out])**2))
            noise = np.sqrt(np.mean(sem[out]**2))
            ref = np.sqrt(np.mean(np.abs(mean[band])**2))
            # Taper leakage of the drive is linear: subtract what Z times I explains.
            explained = 0.0
            if c >= 0:
                slope = np.median(np.abs(mean[edge])/amp[edge]/f[edge])
                explained = 3*np.sqrt(np.mean((slope*f[out]*amp[out])**2))
            else:
                w = np.abs(np.fft.rfft(design.waveform()))*2/n
                explained = 3*np.sqrt(np.mean((w[out]*np.median(amp[edge]/np.maximum(w[edge], 1e-300)))**2))
            if _exceeds(max(level-explained, 0.0), noise, ref):
                reasons.append("out_of_band_distortion_"+("current" if c < 0 else f"rx{c}"))
    return {"reasons": sorted(set(reasons)), "phase_drift_rad_per_period": max(drift, low),
            "untested": ["in-band distortion of any order", BELOW]}


def pulse(record, *, half_samples, time_zero_s=None, gate_start_s=None):
    folded, _ = fold(record.current_a, half_samples)
    t = record.t_s[:half_samples]
    dt = t[1]-t[0]
    t0 = []
    for row in folded:
        t0.append(time_zero(t, row)[0])
    reasons = receiver_health(record.rx_v, record.current_a)
    slope = np.polyfit(np.arange(len(t0)), t0, 1)[0] if len(t0) > 2 else 0.0
    drift = float(abs(slope)*len(t0)/dt)
    spread = float(np.std(t0, ddof=1)/dt) if len(t0) > 1 else 0.0
    if drift > max(MAX_TIME_DRIFT_SAMPLES, 4*spread/np.sqrt(max(len(t0), 1))) and drift > MAX_TIME_DRIFT_SAMPLES:
        reasons.append("clock_drift")
    start = (np.mean(t0) if time_zero_s is None else time_zero_s)
    off = t > start+20*dt
    full = record.meta.get("adc_full_scale_v")
    if gate_start_s is not None and full is not None:
        clipped = np.any(np.abs(record.rx_v) >= .99*full, axis=(0, 1))
        clipped = clipped[:half_samples] | clipped[half_samples:]
        if np.any(clipped & (t > start+gate_start_s)):
            reasons.append("receiver_clipped_inside_gates")
    for c, x in enumerate(record.rx_v/record.rx_gain):
        d, s = fold(x, half_samples)
        # A linear steady state is antisymmetric: the half-sum is an offset plus noise.
        common = s[:, off]-s[:, off].mean(-1, keepdims=True)
        mean = common.mean(0)
        # Blocks of 16 samples; their scatter over periods covers coloured noise as well.
        m = len(mean)//16*16
        blocks = common[:, :m].reshape(len(common), -1, 16).mean(2)
        level = float(np.max(np.abs(blocks.mean(0))))
        noise = float(np.max(blocks.std(0, ddof=1))/np.sqrt(len(blocks)))
        if _exceeds(level, noise, float(np.max(np.abs(d.mean(0)[off])))):
            reasons.append(f"even_order_distortion_rx{c}")
    return {"reasons": sorted(set(reasons)), "time_drift_samples": drift,
            "untested": ["odd-order distortion", BELOW]}
