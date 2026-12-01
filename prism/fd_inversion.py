"""Per-frequency tensor inversion shared by stepped-sine, multisine and chirp engines.

Input: calibrated open-circuit transfer impedance change, ohm, exp(+jwt).
    dZ = -j w mu0 h_rx^T M(w) h_tx
Uses prism.physics_validator.quality for every frequency, so rank, condition and
residual gates are identical for all excitation methods.
"""
from dataclasses import dataclass, field

import numpy as np

from .coil_models import ProbeGeometry
from .conventions import axis
from .dsrf import eigen_report
from .physics import MU0
from .physics_validator import quality


@dataclass(frozen=True)
class SpectrumSet:
    """Background-subtracted impedance, (F, P, C), with component sigma."""
    frequency_hz: np.ndarray
    z_ohm: np.ndarray
    sigma_ohm: np.ndarray
    poses: np.ndarray
    confidence: np.ndarray | None = None      # (F,) 0..1, descriptive
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        f = axis(self.frequency_hz, "frequency")
        z, s = np.asarray(self.z_ohm, complex), np.asarray(self.sigma_ohm, float)
        if z.ndim != 3 or z.shape[0] != len(f) or s.shape != z.shape:
            raise ValueError("expected (F,P,C) impedance and sigma")
        if not np.isfinite(z).all() or not np.all(np.isfinite(s) & (s > 0)):
            raise ValueError("finite impedance and positive sigma required")
        if np.asarray(self.poses).shape != (z.shape[1], 4, 4):
            raise ValueError("pose axis mismatch")

    def select(self, mask):
        m = np.asarray(mask, bool)
        return SpectrumSet(self.frequency_hz[m], self.z_ohm[m], self.sigma_ohm[m], self.poses,
                           None if self.confidence is None else self.confidence[m], dict(self.meta))


def apply_calibration(spectrum, factors):
    """Divide by a complex receive calibration factor per frequency.

    `factors` maps frequency (Hz) to complex. Every frequency must be present;
    calibration is never interpolated or extrapolated.
    """
    values = []
    table = {float(k): complex(v) for k, v in factors.items()}
    for f in spectrum.frequency_hz:
        match = [v for k, v in table.items() if np.isclose(k, f, rtol=1e-9, atol=0)]
        if len(match) != 1:
            raise ValueError(f"no calibration at {f:g} Hz")
        if not np.isfinite(match[0]) or abs(match[0]) == 0:
            raise ValueError("invalid calibration factor")
        values.append(match[0])
    c = np.asarray(values)[:, None, None]
    return SpectrumSet(spectrum.frequency_hz, spectrum.z_ohm/c, spectrum.sigma_ohm/abs(c),
                       spectrum.poses, spectrum.confidence, dict(spectrum.meta, calibrated=True))


class _RealData:
    """Adapter so that the TD position solver can use real and imaginary parts."""
    def __init__(self, y, s, poses, channels):
        self._y, self._s = y, s
        self.poses = np.asarray(poses, float)
        self.v = np.empty((len(y), len(poses), channels))

    def scaled(self):
        return self._y, self._s


def scaled_observations(spectrum):
    w = 2*np.pi*spectrum.frequency_hz
    k = (-1j*w*MU0)[:, None, None]
    f = len(w)
    return ((spectrum.z_ohm/k).reshape(f, -1), (spectrum.sigma_ohm/np.abs(k)).reshape(f, -1))


def locate(spectrum, probe, bounds, **kw):
    """Position from all frequencies jointly (no tensor model across frequency)."""
    from .td_mpt import solve_position
    y, s = scaled_observations(spectrum)
    real = np.vstack([y.real, y.imag])
    sig = np.vstack([s, s])
    return solve_position(_RealData(real, sig, spectrum.poses, spectrum.z_ohm.shape[2]), probe, bounds, **kw)


def invert_spectrum(spectrum, probe, *, position_m=None, bounds=None, max_condition=1e4,
                    max_normalized_rms=2.0, max_position_std_m=.005, seed=0):
    """Complex symmetric tensor per frequency. Failed frequencies stay NaN, never filled."""
    if not isinstance(probe, ProbeGeometry):
        raise ValueError("ProbeGeometry required")
    loc = None
    if position_m is None:
        if bounds is None:
            raise ValueError("position or bounds required")
        loc = locate(spectrum, probe, bounds, max_std_m=max_position_std_m, max_condition=max_condition)
        position = loc["position_m"]
    else:
        position = np.asarray(position_m, float)
    a = probe.design(position, spectrum.poses)
    y, s = scaled_observations(spectrum)
    nf = len(y)
    tensors = np.full((nf, 3, 3), np.nan+0j)
    std = np.full((nf, 6), np.nan)
    noise_std = np.full((nf, 6), np.nan)
    cov = np.full((nf, 6, 6), np.nan)
    status, rms, cond, rank = [], [], [], []
    for k in range(nf):
        q = quality(a, y[k], s[k], max_condition=max_condition, max_normalized_rms=max_normalized_rms)
        status.append(q["status"])
        rms.append(q["normalized_residual_rms"])
        cond.append(q["condition"])
        rank.append(q["rank"])
        if q["tensor"] is not None:
            tensors[k] = q["tensor"]
            # Birge scaling: a residual above the noise widens the stated uncertainty.
            birge = max(1.0, q["normalized_residual_rms"] or 1.0)
            noise_std[k] = q["component_std_noise_only"]
            std[k] = noise_std[k]*birge
            _, sv, vh = np.linalg.svd(a/s[k][:, None], full_matrices=False)
            cov[k] = (vh.T/sv**2)@vh*birge**2
    solved = np.isfinite(std).all(axis=1)
    if loc is not None and solved.any():
        if np.isfinite(loc["covariance_m2"]).all():
            rng = np.random.default_rng(seed)
            draws = []
            for r in rng.multivariate_normal(position, loc["covariance_m2"], size=30):
                x, *_ = np.linalg.lstsq(probe.design(r, spectrum.poses), y.T, rcond=None)
                draws.append(x.T)
            d = np.asarray(draws)
            spread = np.sqrt((d.real.var(0, ddof=1)+d.imag.var(0, ddof=1))/2)
            std[solved] = np.sqrt(std[solved]**2+spread[solved]**2)
        else:
            # Unknown position error: no tensor component is known to better than itself.
            size = np.linalg.norm(tensors[solved], axis=(1, 2))[:, None]
            std[solved] = np.maximum(std[solved], size)
    good = np.isfinite(tensors).all(axis=(1, 2))
    return {"frequency_hz": spectrum.frequency_hz, "tensors": tensors, "component_std": std, "noise_std": noise_std,
            "covariance": cov, "status": status, "normalized_rms": rms, "condition": cond, "rank": rank,
            "solved": good, "position_m": position, "position_known": position_m is not None,
            "location": loc, "eigen": eigen_report(tensors[good]) if good.sum() else None,
            "units": "m^3", "phasor": "exp(+jwt)", "physical_accuracy_validated": False,
            "confidence": spectrum.confidence}


def pose_gap(a, b):
    """(metres, degrees) between two poses."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = (np.trace(a[:3, :3].T@b[:3, :3])-1)/2
    return float(np.linalg.norm(a[:3, 3]-b[:3, 3])), float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def check_background_pose(sample_pose, air_pose, tolerance):
    """Raise unless the air pose is within (metres, degrees) of the sample pose."""
    if len(tolerance) != 2 or not all(np.isfinite(t) and t >= 0 for t in tolerance):
        raise ValueError("finite background tolerance required")
    d, a = pose_gap(sample_pose, air_pose)
    if not (d <= tolerance[0] and a <= tolerance[1]):
        raise ValueError("background pose does not match")
    return d, a


STRICT_POSE = (1e-9, 1e-5)


def subtract(sample, air_before, air_after=None, *, max_drift_ohm=None, pose_tolerance=STRICT_POSE):
    """Matched-pose background subtraction of per-pose spectra dictionaries.

    Each argument is dict(frequency_hz, z_ohm (F,C), sigma_ohm, pose). Drift between
    the two air references is checked against an absolute budget. A nonzero
    `pose_tolerance` (metres, degrees) must come from a measured background map.
    """
    for other in (air_before, air_after):
        if other is None:
            continue
        if not np.allclose(other["frequency_hz"], sample["frequency_hz"], rtol=1e-12):
            raise ValueError("background frequencies do not match")
        check_background_pose(sample["pose"], other["pose"], pose_tolerance)
    b, bs = air_before["z_ohm"], air_before["sigma_ohm"]
    if air_after is not None:
        drift = float(np.max(np.abs(air_after["z_ohm"]-b)))
        if max_drift_ohm is None or not np.isfinite(max_drift_ohm) or not drift <= max_drift_ohm:
            raise ValueError("background drift exceeds budget; repeat air")
        b = (b+air_after["z_ohm"])/2
        bs = np.sqrt(bs**2+air_after["sigma_ohm"]**2)/2
    return sample["z_ohm"]-b, np.sqrt(sample["sigma_ohm"]**2+bs**2)


def stack(per_pose, *, confidence=None, meta=None, pool_sigma=True):
    """List of (frequency_hz, dz (F,C), sigma (F,C), pose) to SpectrumSet.

    pool_sigma lifts each sigma to at least the median over poses. A sigma from a few
    periods is itself noisy, and weighting by a small one would favour that pose and
    understate the final uncertainty. A pose that really is noisier keeps its own sigma.
    """
    f = per_pose[0][0]
    if any(len(p[0]) != len(f) or not np.allclose(p[0], f, rtol=1e-12) for p in per_pose):
        raise ValueError("every pose must cover the same frequencies")
    sigma = np.stack([p[2] for p in per_pose], axis=1)
    if pool_sigma:
        sigma = np.maximum(sigma, np.median(sigma, axis=1, keepdims=True))
    return SpectrumSet(np.asarray(f, float), np.stack([p[1] for p in per_pose], axis=1), sigma,
                       np.stack([p[3] for p in per_pose]), confidence, dict(meta or {}))


def ratio_statistics(num, den):
    """Mean ratio of synchronous phasors and its component sigma.

    num: (..., P), den: (P,) complex. Uses the ratio of means and the delta method
    with the sample covariance, so noise common to both channels cancels.
    """
    p = den.shape[-1]
    if p < 3:
        raise ValueError("at least three repeated periods required")
    nm, dm = num.mean(-1), den.mean(-1)
    if np.any(np.abs(dm) == 0):
        raise ValueError("zero current reference")
    z = nm/dm
    e = (num-nm[..., None])-z[..., None]*(den-dm)
    var = np.sum(np.abs(e)**2, axis=-1)/(p-1)/p/np.abs(dm)**2
    return z, np.sqrt(var/2)


def with_quantisation(sigma, record, current_a, samples):
    """Add undithered rounding error to a phasor sigma. It does not fall with repeats."""
    from .td_signal import quantisation_v
    q = quantisation_v(record)
    if q == 0.0:
        return sigma
    return np.sqrt(np.asarray(sigma)**2+(q*np.sqrt(2/samples)/np.asarray(current_a))**2)
