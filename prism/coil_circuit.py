"""Voltage-driven TX/RX coil pair with target feedback.

Reason this module exists: commanded voltage is not coil current. The coil, its
source resistance and the object itself shape the current (Desjardins, Krause and
Clapham 2015 treat the object as a complex self and mutual inductance). Engines in
PRISM must use measured current; this model supplies realistic synthetic current.

Lumped, linear, magnetoquasistatic. No skin effect in the winding and no
distributed capacitance beyond one shunt capacitor per coil.
"""
from dataclasses import dataclass

import numpy as np

from .physics import MU0


def _nonnegative(v, name):
    v = float(v)
    if not np.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be nonnegative and finite")
    return v


@dataclass(frozen=True)
class Coil:
    resistance_ohm: float
    inductance_h: float
    capacitance_f: float = 0.0

    def __post_init__(self):
        if _nonnegative(self.resistance_ohm, "resistance") == 0 and self.inductance_h == 0:
            raise ValueError("coil needs resistance or inductance")
        if _nonnegative(self.inductance_h, "inductance") == 0:
            raise ValueError("positive inductance required")
        _nonnegative(self.capacitance_f, "capacitance")

    @property
    def self_resonance_hz(self):
        if self.capacitance_f == 0:
            return np.inf
        return 1/(2*np.pi*np.sqrt(self.inductance_h*self.capacitance_f))


def coupling(h_a, h_b, tensor):
    """mu0 h_a^T M h_b in henry, per frequency. tensor: (N,3,3)."""
    m = np.asarray(tensor, complex)
    return MU0*np.einsum("i,nij,j->n", np.asarray(h_a, float), m, np.asarray(h_b, float))


@dataclass(frozen=True)
class CoilPair:
    tx: Coil
    rx: Coil
    mutual_h: float = 0.0
    source_ohm: float = 0.0
    load_ohm: float = 1e6
    load_f: float = 0.0

    def __post_init__(self):
        _nonnegative(self.source_ohm, "source resistance")
        _nonnegative(self.load_f, "load capacitance")
        if not np.isfinite(self.load_ohm) or self.load_ohm <= 0:
            raise ValueError("positive load required")
        if not np.isfinite(self.mutual_h) or self.mutual_h**2 > self.tx.inductance_h*self.rx.inductance_h:
            raise ValueError("mutual inductance exceeds the physical limit")

    def solve(self, omega, *, d_tx=0.0, d_mutual=0.0, d_rx=0.0):
        """Complex transfer per source volt: coil current and loaded RX voltage.

        d_* are complex inductance changes from the object (henry).
        Returns dict(current_a_per_v, rx_v_per_v, rx_v_per_a).
        """
        w = np.asarray(omega, float)
        if np.any(~np.isfinite(w)) or np.any(w < 0):
            raise ValueError("nonnegative angular frequency required")
        s = 1j*w
        l1 = self.tx.inductance_h+d_tx
        l2 = self.rx.inductance_h+d_rx
        m = self.mutual_h+d_mutual
        zl = 1/(1/self.load_ohm+s*(self.load_f+self.rx.capacitance_f))
        z2 = self.rx.resistance_ohm+s*l2+zl
        # RX back-reaction on TX, then TX shunt capacitor and source resistance.
        z1 = self.tx.resistance_ohm+s*l1-(s*m)**2/z2
        denom = z1+self.source_ohm*(1+s*self.tx.capacitance_f*z1)
        if np.any(denom == 0):
            raise ValueError("undamped TX circuit at DC")
        current = 1/denom
        per_a = -s*m*zl/z2
        return {"current_a_per_v": current, "rx_v_per_v": per_a*current, "rx_v_per_a": per_a}

    def receive_transfer(self, omega):
        """Loaded over open-circuit RX voltage without object: the RX calibration factor."""
        s = 1j*np.asarray(omega, float)
        zl = 1/(1/self.load_ohm+s*(self.load_f+self.rx.capacitance_f))
        return zl/(self.rx.resistance_ohm+s*self.rx.inductance_h+zl)


def periodic_response(source_v, sample_rate_hz, pair, *, d_tx=None, d_mutual=None, d_rx=None):
    """Steady-state coil current and RX voltage for one period of source voltage.

    The d_* arguments are callables omega -> complex henry or None. DC is handled
    through the same transfer function.
    """
    v = np.asarray(source_v, float)
    if v.ndim != 1 or len(v) < 8 or not np.isfinite(v).all():
        raise ValueError("finite 1-D source period required")
    n = len(v)
    w = 2*np.pi*np.fft.rfftfreq(n, 1/sample_rate_hz)

    def get(fn):
        return 0.0 if fn is None else np.asarray(fn(w), complex)
    h = pair.solve(w, d_tx=get(d_tx), d_mutual=get(d_mutual), d_rx=get(d_rx))
    spectrum = np.fft.rfft(v)
    if n % 2 == 0:
        # The Nyquist line of a real record carries no phase information.
        spectrum = spectrum.copy()
        spectrum[-1] = 0
    return (np.fft.irfft(spectrum*h["current_a_per_v"], n),
            np.fft.irfft(spectrum*h["rx_v_per_v"], n))
