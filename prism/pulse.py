"""Finite pulse width and measured-current correction of relaxation responses.

Closed form after Eq. 22 of Simic, Ambrus and Bilas (2023): a rectangular pulse
of width dt scales each relaxation by 1 - exp(-zeta*dt). Generalised here to
pulse trains and to arbitrary measured coil current.

State of one relaxation driven by current i(t):  x' = zeta (i - x).
Off-time RX signal: u(t) = mu0 h_rx^T [ C0 b0(t) + sum C_k b_k(t) ] h_tx with
    b_k(t) = zeta_k (x_k(t) - i(t)),    b0(t) = -di/dt.          (A/s)
For an ideal step-off of I0, b_k = I0 zeta exp(-zeta t).

The current is the current in the coil. A commanded voltage is not a current;
see prism.coil_circuit for the difference.
"""
from dataclasses import dataclass

import numpy as np

from .conventions import axis, positive
from .dsrf import DSRF, TensorDSRF, fit_td, td_kernel, time_grid_to_zeta


def rect_factor(zeta, width_s):
    """1 - exp(-zeta*width), accurate for small and large arguments."""
    z = axis(zeta, "zeta")
    return -np.expm1(-z*positive(width_s, "pulse width"))


def train_factor(zeta, width_s, *, period_s=None, polarity="unipolar", n_pulses=None):
    """Factor after the last pulse of a train, relative to its own amplitude.

    period_s is the spacing of consecutive pulses. For "bipolar" consecutive
    pulses alternate sign. n_pulses=None is the periodic steady state. Residual
    decay from earlier pulses is included.
    """
    z = axis(zeta, "zeta")
    base = rect_factor(z, width_s)
    if polarity not in {"unipolar", "bipolar"}:
        raise ValueError("polarity must be unipolar or bipolar")
    if period_s is None:
        if n_pulses not in (None, 1):
            raise ValueError("a pulse count needs a period")
        return base
    p = positive(period_s, "period")
    if p <= width_s:
        raise ValueError("period must exceed the pulse width")
    q = np.exp(-np.minimum(z*p, 745.0))
    if n_pulses is None:
        series = 1/(-np.expm1(-z*p)) if polarity == "unipolar" else 1/(1+q)
    else:
        if type(n_pulses) is not int or n_pulses < 1:
            raise ValueError("positive pulse count required")
        if polarity == "unipolar":
            series = np.expm1(-n_pulses*z*p)/np.expm1(-z*p)
        else:
            series = (1-(-q)**n_pulses)/(1+q)
    return base*series


def _phi(a):
    """phi = (1-exp(-a))/a and the two linear-segment weights, stable for all a >= 0."""
    a = np.asarray(a, float)
    small = a < 1e-3
    safe = np.where(small, 1.0, a)
    phi = -np.expm1(-a)/safe
    e = np.exp(-np.minimum(a, 745.0))
    w0 = np.where(small, a/2-a**2/3+a**3/8, phi-e)
    w1 = np.where(small, a/2-a**2/6+a**3/24, 1-phi)
    return e, w0, w1


@dataclass(frozen=True)
class SampledCurrent:
    """Piecewise-linear coil current in amperes. Outside the samples it is zero
    unless `periodic`, in which case the record is exactly one period and the
    last sample must equal the first."""
    t_s: np.ndarray
    i_a: np.ndarray
    periodic: bool = False

    def __post_init__(self):
        t, i = np.asarray(self.t_s, float), np.asarray(self.i_a, float)
        if t.ndim != 1 or t.shape != i.shape or t.size < 2:
            raise ValueError("matching 1-D current record required")
        if not (np.isfinite(t).all() and np.isfinite(i).all()) or np.any(np.diff(t) <= 0):
            raise ValueError("finite current on a strictly increasing axis required")
        peak = np.max(np.abs(i))
        if peak == 0:
            raise ValueError("zero current record")
        if self.periodic and abs(i[0]-i[-1]) > 1e-9*peak:
            raise ValueError("periodic record must close on itself")
        if not self.periodic and (abs(i[0]) > 1e-3*peak or abs(i[-1]) > 1e-3*peak):
            raise ValueError("non-periodic current must start and end at zero")
        if not self.periodic:
            # A tolerated nonzero end would be a hidden step; close the record exactly.
            i = i.copy()
            i[[0, -1]] = 0.0
        object.__setattr__(self, "t_s", t)
        object.__setattr__(self, "i_a", i)

    @property
    def peak_a(self):
        return float(np.max(np.abs(self.i_a)))

    def value(self, t):
        q = np.asarray(t, float)
        if self.periodic:
            q = self.t_s[0]+np.mod(q-self.t_s[0], self.t_s[-1]-self.t_s[0])
        return np.interp(q, self.t_s, self.i_a, left=0., right=0.)

    def slope(self, t):
        """Right-hand derivative."""
        q = np.asarray(t, float)
        if self.periodic:
            q = self.t_s[0]+np.mod(q-self.t_s[0], self.t_s[-1]-self.t_s[0])
        d = np.diff(self.i_a)/np.diff(self.t_s)
        k = np.searchsorted(self.t_s, q, side="right")-1
        out = np.zeros_like(q)
        ok = (k >= 0) & (k < len(d))
        out[ok] = d[k[ok]]
        return out

    def states(self, zeta, t_obs):
        """x_k(t) at each t_obs: exact for the piecewise-linear current. (T, K), A."""
        z = axis(zeta, "zeta")
        t = np.asarray(t_obs, float)
        if t.ndim != 1 or not np.isfinite(t).all():
            raise ValueError("finite 1-D observation times required")
        span = self.t_s[-1]-self.t_s[0]
        q = self.t_s[0]+np.mod(t-self.t_s[0], span) if self.periodic else t
        nodes = np.unique(np.concatenate([self.t_s, q[q >= self.t_s[0]]]))
        i = self.value(nodes) if not self.periodic else np.interp(nodes, self.t_s, self.i_a)

        def sweep(x0):
            x = np.empty((len(nodes), len(z)))
            x[0] = x0
            for n in range(1, len(nodes)):
                e, w0, w1 = _phi(z*(nodes[n]-nodes[n-1]))
                x[n] = e*x[n-1]+w0*i[n-1]+w1*i[n]
            return x

        if self.periodic:
            end = sweep(np.zeros(len(z)))[-1]
            x = sweep(end/(-np.expm1(-z*span)))
        else:
            x = sweep(np.zeros(len(z)))
        index = np.searchsorted(nodes, q)
        out = np.zeros((len(t), len(z)))
        ok = (q >= self.t_s[0])
        out[ok] = x[np.minimum(index[ok], len(nodes)-1)]
        return out

    def response_matrix(self, zeta, t_obs):
        """b_k(t) for each relaxation, (T, K), and b0(t), (T,). Units A/s."""
        z = axis(zeta, "zeta")
        t = np.asarray(t_obs, float)
        x = self.states(z, t)
        return z[None]*(x-self.value(t)[:, None]), -self.slope(t)

    def factor(self, zeta, *, t_zero_s, reference_a=None):
        """x(t_zero)/reference: the general replacement for 1 - exp(-zeta*width).

        Valid for gates after t_zero only if the current is zero from t_zero on.
        """
        ref = self.peak_a if reference_a is None else positive(reference_a, "reference current")
        tail = np.linspace(t_zero_s, max(self.t_s[-1], t_zero_s), 257)
        if not self.periodic and np.max(np.abs(self.value(tail))) > 1e-3*self.peak_a:
            raise ValueError("current is not off after t_zero; use response_matrix")
        return self.states(zeta, np.array([float(t_zero_s)]))[0]/ref


def rectangular_current(width_s, amplitude_a=1.0, *, edge_s, ends_at=0.0):
    """Trapezoid approximating a rectangular pulse that reaches zero at `ends_at`."""
    w, e = positive(width_s, "width"), positive(edge_s, "edge")
    if 2*e >= w or not np.isfinite(amplitude_a) or amplitude_a == 0:
        raise ValueError("invalid trapezoid")
    t = ends_at+np.array([-w, -w+e, -e, 0.])
    return SampledCurrent(t, np.array([0., amplitude_a, amplitude_a, 0.]))


def clamped_pulse_current(*, width_s, drive_v, resistance_ohm, inductance_h, clamp_v,
                          samples=400):
    """Switched-coil pulse: L/R rise, then flyback clamp to zero at t = 0.

    Returns the current and the exact turn-off duration. This is an idealised
    driver, not a model of a specific instrument.
    """
    w = positive(width_s, "width")
    v, r = positive(drive_v, "drive"), positive(resistance_ohm, "resistance")
    ind, vc = positive(inductance_h, "inductance"), positive(clamp_v, "clamp")
    tau = ind/r
    peak = v/r*(-np.expm1(-w/tau))
    off = tau*np.log1p(peak*r/vc)
    rise = np.linspace(-w-off, -off, samples)
    fall = np.linspace(-off, 0., samples)
    a = v/r*(-np.expm1(-(rise-rise[0])/tau))
    b = (peak+vc/r)*np.exp(-(fall-fall[0])/tau)-vc/r
    b[-1] = 0.
    return SampledCurrent(np.r_[rise, fall[1:]], np.r_[a, b[1:]]), float(off)


# ---------------------------------------------------------------- corrections

def forward_correct(model, t_s, factor):
    """Pulse response of a scalar or tensor DSRF. `factor` is per model.zeta."""
    if not isinstance(model, (DSRF, TensorDSRF)):
        raise ValueError("DSRF or TensorDSRF required")
    return model.td(t_s, weight=factor)


def inverse_correct(t_s, measured, factor, *, sigma=None, zeta=None, ridge="gcv",
                    min_factor=0.02, max_amplification=5.0):
    """Regularised estimate of the step response from a finite-pulse decay.

    factor: callable zeta -> finite-pulse factor. Relaxations with a factor below
    `min_factor` of the best one are barely excited; they are removed from the
    basis instead of being amplified, and the result says so.

    The paper prefers correcting the simulation forward, because this direction
    needs an extra relaxation fit. Use it for display or for data exchange. Prefer
    `forward_correct` for validation.
    """
    t = axis(t_s, "t")
    z = time_grid_to_zeta(t) if zeta is None else axis(zeta, "zeta")
    if not 0 < min_factor < 1 or not np.isfinite(max_amplification) or max_amplification <= 1:
        raise ValueError("invalid correction limits")
    f = np.asarray(factor(z), float)
    if f.shape != z.shape or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError("pulse factor must be positive for every candidate")
    keep = f >= min_factor*f.max()
    if keep.sum() < 2:
        raise ValueError("pulse excites too few relaxations")
    fit = fit_td(t, measured, zeta=z[keep], sigma=sigma, ridge=ridge, weight=factor)
    step = fit.td(t)
    pulse = fit.td(t, weight=np.asarray(factor(fit.zeta), float))
    amp = np.divide(step, pulse, out=np.full_like(step, np.inf), where=pulse > 0)
    return {"t_s": t, "step": step, "amplification": amp,
            "identifiable": amp <= max_amplification,
            "dropped_zeta": z[~keep], "min_factor": float(min_factor), "fit": fit,
            "refit_residual": fit.diagnostics["relative_residual"],
            "note": "slow relaxations below the factor floor are not recovered"}


__all__ = ["rect_factor", "train_factor", "SampledCurrent", "rectangular_current",
           "clamped_pulse_current", "forward_correct", "inverse_correct", "td_kernel"]
