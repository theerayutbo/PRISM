"""Phase-coherent stepped sine processing."""
import numpy as np

def phasor(t_s, signal, f_hz):
    """Fit Re{z exp(j omega t)} + offset by least squares.
    Return complex amplitude (peak, not RMS).
    """
    t = np.asarray(t_s, dtype=float)
    x = np.asarray(signal, dtype=float)
    if t.ndim != 1 or x.shape != t.shape or t.size < 4:
        raise ValueError("matching 1D arrays with at least four samples required")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)):
        raise ValueError("nonfinite samples")
    if not np.isfinite(f_hz) or f_hz <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("invalid frequency or time axis")
    if f_hz >= .5 / np.max(np.diff(t)):
        raise ValueError("frequency too high for sample spacing")
    w = 2 * np.pi * f_hz * t
    a = np.column_stack((np.cos(w), -np.sin(w), np.ones_like(w)))
    p, _, rank, s = np.linalg.lstsq(a, x, rcond=None)
    if rank != 3 or s[0]/s[-1] > 1e6:
        raise ValueError("ill-conditioned phasor fit")
    return complex(p[0], p[1])

def transfer_response(t_s, rx_v, tx_a, f_hz, *, min_current_a):
    """RX voltage / actual measured TX current in ohms."""
    if not np.isfinite(min_current_a) or min_current_a <= 0:
        raise ValueError("positive current quality threshold required")
    i = phasor(t_s, tx_a, f_hz)
    if abs(i) < min_current_a:
        raise ValueError("TX current below quality threshold")
    return phasor(t_s, rx_v, f_hz) / i

def subtract_background(sample_ohm, air_ohm):
    """Subtract matched, current-normalized complex responses."""
    return np.asarray(sample_ohm, complex) - np.asarray(air_ohm, complex)
