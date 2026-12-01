"""Off-time transient extraction for pulse-induction records.

Order: polarity fold -> saturation and recovery check -> background subtraction
-> time zero from the measured current -> gating with per-gate noise.
Nothing is smoothed or extrapolated across a saturated or recovering interval.
"""
from dataclasses import dataclass, field

import numpy as np

from .conventions import positive


@dataclass(frozen=True)
class Transient:
    """Folded decay at the RX coil terminals, volts. t_s is relative to time zero."""
    t_s: np.ndarray
    v: np.ndarray                    # (C, N)
    sem: np.ndarray                  # (C, N) standard error from repeats
    current_a: np.ndarray            # (N,) folded measured current
    time_zero_s: float
    time_zero_std_s: float
    first_usable_s: float
    reference_a: float
    diagnostics: dict = field(default_factory=dict)


def fold(values, half_samples):
    """(..., P, N) bipolar periods to (..., P, N/2): (first half - second half)/2.

    Removes offset and mains-like drift that is common to both halves. Also returns
    the common-mode half sum as a health indicator.
    """
    v = np.asarray(values, float)
    n = v.shape[-1]
    if type(half_samples) is not int or 2*half_samples != n:
        raise ValueError("period must contain exactly two halves")
    a, b = v[..., :half_samples], v[..., half_samples:]
    return (a-b)/2, (a+b)/2


def time_zero(t_s, current_a, *, search_start_s=0.0, high=0.8, low=0.2):
    """Turn-off end from the falling current edge.

    A line is fitted through the samples between `high` and `low` of the peak and
    extrapolated to zero when at least two samples lie inside the edge. Otherwise the
    middle of the last current-carrying sample interval is used, known to one sample;
    `extract` reports that resolution. Returns (t0, fall_time, peak).
    """
    t, i = np.asarray(t_s, float), np.asarray(current_a, float)
    if t.shape != i.shape or t.ndim != 1:
        raise ValueError("matching current record required")
    ok = t >= search_start_s
    sign = np.sign(i[ok][np.argmax(np.abs(i[ok]))])
    y = i*sign
    peak = float(y[ok].max())
    if peak <= 0:
        raise ValueError("no excitation current")
    above = np.flatnonzero(ok & (y >= high*peak))
    last = above[-1]
    below = np.flatnonzero((np.arange(len(y)) > last) & (y <= low*peak))
    if not len(below):
        raise ValueError("current does not turn off inside the record")
    inside = np.arange(last+1, below[0])
    if len(inside) >= 2:
        slope, icpt = np.polyfit(t[inside], y[inside], 1)
        if slope >= 0:
            raise ValueError("invalid turn-off edge")
        return float(-icpt/slope), float(-peak/slope), peak
    # The edge is not resolved: the current reaches zero between the last sample that
    # still carries current and the next one. The middle of that interval is unbiased.
    on = np.flatnonzero((np.arange(len(y)) >= last) & (y > .02*peak))
    k = min(int(on[-1]), len(t)-2)
    return float((t[k]+t[k+1])/2), float(t[1]-t[0]), peak


def quantisation_v(record):
    """Extra per-sample error in volts at the coil that repeats cannot show.

    Identical repeats carry identical rounding errors. If the single-shot scatter is
    below half an LSB the converter is not dithered and LSB/sqrt(12) is returned;
    otherwise the rounding error is already part of the scatter and 0 is returned.
    """
    lsb = record.meta.get("adc_lsb_v")
    if lsb is None or record.rx_v.shape[1] < 2:
        return 0.0
    # Low percentile: part of the record may be dithered by signal slope, the rest not.
    scatter = float(np.percentile(np.std(record.rx_v, axis=1, ddof=1), 10))
    return float(lsb/np.sqrt(12)/record.rx_gain) if scatter < .5*lsb else 0.0


def extract(record, *, half_samples, saturation_v, holdoff_s, air=None, air_after=None,
            max_air_drift=None, time_zero_s=None, min_repeats=2, pose_tolerance=(1e-9, 1e-5)):
    """Transient from a RawRecord of bipolar periods, optionally minus matched air.

    saturation_v: ADC volts treated as clipped. `holdoff_s` is added after the last
    clipped sample before any gate may open.
    air / air_after: RawRecords at the same pose with identical settings. With both
    given, their change must stay under `max_air_drift` volts at the coil.
    """
    limit = positive(saturation_v, "saturation limit")
    if not np.isfinite(holdoff_s) or holdoff_s < 0:
        raise ValueError("nonnegative holdoff required")
    repeats = record.rx_v.shape[1]
    if repeats < min_repeats:
        raise ValueError("not enough repeated periods for a noise estimate")

    def reduce(rec):
        if (rec.rx_v.shape[0] != record.rx_v.shape[0] or rec.rx_v.shape[2] != record.rx_v.shape[2]
                or rec.sample_rate_hz != record.sample_rate_hz or rec.rx_gain != record.rx_gain):
            raise ValueError("air record settings differ")
        d, common = fold(rec.rx_v/rec.rx_gain, half_samples)
        n = d.shape[1]
        return d.mean(1), d.std(1, ddof=1)/np.sqrt(n), common.mean(1)

    folded_i, _ = fold(record.current_a, half_samples)
    current = folded_i.mean(0)
    t = record.t_s[:half_samples]
    if time_zero_s is None:
        each = []
        for row in folded_i:
            each.append(time_zero(t, row)[0])
        t0 = float(np.mean(each))
        t0_std = float(np.std(each, ddof=1)/np.sqrt(len(each))) if len(each) > 1 else np.nan
    else:
        t0, t0_std = float(time_zero_s), 0.0
    peak = float(np.max(np.abs(current)))
    v, sem, common = reduce(record)
    clipped = np.any(np.abs(record.rx_v) >= limit, axis=(0, 1))
    clipped = clipped[:half_samples] | clipped[half_samples:]
    drift = None
    for other in (air, air_after):
        if other is not None:
            c = np.any(np.abs(other.rx_v) >= limit, axis=(0, 1))
            clipped |= c[:half_samples] | c[half_samples:]
    if air is not None:
        from .fd_inversion import check_background_pose
        check_background_pose(record.pose, air.pose, pose_tolerance)
        b, bs, _ = reduce(air)
        if air_after is not None:
            a, as_, _ = reduce(air_after)
            off = t > t0+holdoff_s
            drift = float(np.max(np.abs((a-b)[:, off & ~clipped]))) if np.any(off & ~clipped) else np.inf
            if max_air_drift is None or not np.isfinite(max_air_drift) or not drift <= max_air_drift:
                raise ValueError("background drift exceeds budget; repeat air")
            b, bs = (a+b)/2, np.sqrt(as_**2+bs**2)/2
        v, sem = v-b, np.sqrt(sem**2+bs**2)
    quant = np.sqrt(sum(quantisation_v(r)**2 for r in (record, air, air_after) if r is not None))
    # Samples strictly inside the falling edge decide how well time zero is known.
    dt = float(t[1]-t[0])
    level = np.abs(current)/peak
    end = int(np.searchsorted(t, t0))
    inside = int(np.sum((level[:end+1] > .2) & (level[:end+1] < .8) & (t[:end+1] > t0-10*dt)))
    resolution = dt/np.sqrt(12)/(inside if inside >= 2 else 1)
    off_clipped = np.flatnonzero(clipped & (t > t0))
    recovery = (t[off_clipped[-1]]-t0) if len(off_clipped) else 0.0
    # Every on-time sample is unusable; the last clipped sample sets recovery.
    first = max(recovery, 0.0)+holdoff_s
    return Transient(t-t0, v, sem, current, t0, t0_std, float(first), peak,
                     {"repeats": repeats, "clipped_off_time_samples": int(len(off_clipped)),
                      "recovery_s": float(max(recovery, 0.0)), "air_drift_v": drift,
                      "common_mode_rms_v": float(np.sqrt(np.mean(common**2))),
                      "background_subtracted": air is not None, "quantisation_v": float(quant),
                      "edge_samples": inside, "time_zero_resolution_s": float(np.hypot(resolution, t0_std if np.isfinite(t0_std) else 0.0))})


def measured_pulse(transients, *, floor=5e-3):
    """Coil current pulse from folded current records, for the pulse-width correction.

    Averages the records, keeps the samples above `floor` of the peak, and closes the
    pulse at the fitted time zero. This is what "measured current" means downstream:
    nothing is taken from the commanded voltage. Returns a SampledCurrent ending at 0.
    """
    from .pulse import SampledCurrent
    tr = list(transients)
    if not tr:
        raise ValueError("at least one transient required")
    ref = tr[0].t_s
    i = np.mean([np.interp(ref, x.t_s, x.current_a) for x in tr], axis=0)
    i = i*np.sign(i[np.argmax(np.abs(i))])
    peak = i.max()
    on = np.flatnonzero((ref < 0) & (i > floor*peak))
    if len(on) < 4:
        raise ValueError("current pulse is not resolved")
    a, b = on[0], on[-1]
    if np.any(np.diff(on) > 1) and np.max(np.diff(on)) > 3:
        raise ValueError("current pulse is not a single burst")
    dt = ref[1]-ref[0]
    t = np.r_[ref[a]-dt, ref[a:b+1], 0.0]
    y = np.r_[0.0, i[a:b+1], 0.0]
    keep = np.r_[True, np.diff(t) > 1e-3*dt]
    keep[-1] = True
    if t[-1]-t[-2] <= 1e-3*dt:
        t, y = np.delete(t, -2), np.delete(y, -2)
        keep = np.ones(len(t), bool)
    return SampledCurrent(t[keep], y[keep])


@dataclass(frozen=True)
class Gates:
    edges: np.ndarray            # (G,2) seconds after time zero
    center: np.ndarray
    v: np.ndarray                # (C,G)
    sigma: np.ndarray            # (C,G)
    counts: np.ndarray


def log_gates(start_s, stop_s, count):
    a, b = positive(start_s, "gate start"), positive(stop_s, "gate stop")
    if b <= a or type(count) is not int or count < 2:
        raise ValueError("invalid gate layout")
    e = np.geomspace(a, b, count+1)
    return np.column_stack([e[:-1], e[1:]])


def apply_gates(tr, edges, *, min_samples=1):
    """Average samples into gates. Gates that are early, empty or past the record are dropped.

    sigma combines the repeat standard error with averaging over samples, assuming
    independent samples. Correlated (band-limited) noise makes it optimistic, so the
    per-gate value is floored by the standard error of the gate mean across samples
    of the repeat noise estimate divided by sqrt(independent samples), where
    independence is taken from the lag-one autocorrelation of the late residual.
    """
    e = np.asarray(edges, float)
    keep, rows_v, rows_s, counts, used = [], [], [], [], []
    late = tr.t_s > 0.6*tr.t_s[-1]
    rho = 0.0
    if late.sum() > 16:
        r = np.concatenate([x-np.polyval(np.polyfit(tr.t_s[late], x, 2), tr.t_s[late]) for x in tr.v[:, late]])
        den = np.sum(r*r)
        rho = float(np.clip(np.sum(r[1:]*r[:-1])/den, 0, .95)) if den > 0 else 0.0
    inflate = np.sqrt((1+rho)/(1-rho))
    for a, b in e:
        m = (tr.t_s >= a) & (tr.t_s < b)
        n = int(m.sum())
        if a < tr.first_usable_s or n < min_samples or b > tr.t_s[-1]:
            continue
        rows_v.append(tr.v[:, m].mean(1))
        rows_s.append(np.sqrt((tr.sem[:, m]**2).mean(1)/n)*(inflate if n > 1 else 1.0))
        counts.append(n)
        # The samples actually averaged define the interval, not the nominal edges.
        dt = tr.t_s[1]-tr.t_s[0]
        times = tr.t_s[m]
        used.append([max(times[0]-dt/2, 1e-12), times[-1]+dt/2])
        keep.append((a, b))
    if not keep:
        raise ValueError("no usable gate after recovery and holdoff")
    u = np.asarray(used)
    v, s = np.asarray(rows_v).T, np.asarray(rows_s).T
    # Undithered rounding does not average down over repeats or over a slow decay.
    s = np.sqrt(s**2+tr.diagnostics.get("quantisation_v", 0.0)**2)
    if np.any(s <= 0):
        # A gate with no visible scatter is not a perfect gate: give it the worst sigma.
        s = np.where(s > 0, s, np.max(s) if np.max(s) > 0 else np.max(np.abs(v))*1e-9+1e-300)
    return Gates(u, u.mean(1), v, s, np.asarray(counts))
