"""SI units; planar good-conductor approximations, not a 3D MPT solver."""
import numpy as np

MU0 = 4 * np.pi * 1e-7

def _positive(value, name):
    a = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(f"{name} must be positive and finite")
    return a

def skin_depth(f_hz, conductivity_s_m, mu_r=1.0):
    """Return planar skin depth in metres."""
    f = _positive(f_hz, "frequency")
    sigma = _positive(conductivity_s_m, "conductivity")
    mu = MU0 * _positive(mu_r, "relative permeability")
    return 1 / np.sqrt(np.pi * f * mu * sigma)

def screening_frequency(thickness_m, conductivity_s_m, n_depths=3, mu_r=1):
    """Frequency where wall thickness equals n_depths skin depths."""
    d = _positive(thickness_m, "thickness")
    n = _positive(n_depths, "n_depths")
    return n**2 / (np.pi * MU0 * _positive(mu_r, "mu_r")
                    * _positive(conductivity_s_m, "conductivity") * d**2)

def field_at_depth(depth_m, f_hz, conductivity_s_m, mu_r=1):
    """Complex field ratio in a planar half-space, exp(+j omega t)."""
    d = np.asarray(depth_m, dtype=float)
    if not np.all(np.isfinite(d) & (d >= 0)):
        raise ValueError("depth must be nonnegative and finite")
    return np.exp(-(1+1j) * d / skin_depth(f_hz, conductivity_s_m, mu_r))

def surface_impedance(f_hz, conductivity_s_m, mu_r=1):
    """Half-space surface impedance in ohms, exp(+j omega t)."""
    sigma = _positive(conductivity_s_m, "conductivity")
    return (1+1j) / (sigma * skin_depth(f_hz, sigma, mu_r))
