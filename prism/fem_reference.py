"""Whole-sweep reader for MPT-Calculator output, for DSRF and FD-to-TD use.

Complements prism.reference_bank, which imports exact frequency rows only.
Nothing is solved here. Reading never interpolates. `interpolator` is an explicit helper
for forward simulation; its low-frequency continuation and the optional `hold_above` are
extrapolations and are documented there. Upstream
MPT-Calculator is GPL-3.0: point this reader at a separate checkout. PRISM
stores neither its code nor its data.

Reading a sweep does not certify mesh convergence or the eddy-current limit.
"""
from dataclasses import dataclass, field, replace
import hashlib
from pathlib import Path
import re

import numpy as np

from .conventions import pack, positive
from .solver_benchmark import read_native


@dataclass(frozen=True)
class FEMSweep:
    """exp(+jwt), m^3, ascending angular frequency."""
    omega: np.ndarray
    tensors: np.ndarray
    n0: np.ndarray | None
    case_id: str
    parameters: dict = field(default_factory=dict)
    source_hashes: dict = field(default_factory=dict)
    derived: tuple = ()
    mesh_converged: bool = False
    model_domain_valid: bool = False

    @property
    def frequency_hz(self):
        return self.omega/(2*np.pi)


def check_passivity(tensors, *, tolerance=1e-3):
    """exp(+jwt) with m = M H dissipates power only if Im M is negative semidefinite."""
    m = np.asarray(tensors, complex)
    worst = np.linalg.eigvalsh(m.imag)[:, -1].max()
    return bool(worst <= tolerance*np.max(np.abs(m)))


def read_sweep(data_dir, *, case_id, native_phasor="exp(-jwt)", native_units="m^3", parameters=None):
    """Read Frequencies.csv, Tensors.csv and the optional N0.csv.

    The declared phasor is checked against passivity. A wrong declaration raises
    instead of silently producing a time-reversed object.
    """
    base = Path(data_dir)
    f, m = read_native(base, native_phasor=native_phasor, native_units=native_units)
    scale = np.max(np.abs(m))
    if np.linalg.norm(m-m.swapaxes(1, 2)) > 1e-8*np.linalg.norm(m):
        raise ValueError("native tensor is not symmetric")
    m = (m+m.swapaxes(1, 2))/2
    if scale == 0 or not check_passivity(m):
        raise ValueError("sweep is not passive under the declared phasor convention")
    if np.max(np.abs(m.imag)) < 1e-6*scale:
        raise ValueError("sweep carries no loss; a conducting object cannot have a purely real tensor")
    alpha = (parameters or {}).get("alpha_m")
    if alpha is not None and not 1e-3 < scale/positive(alpha, "alpha_m")**3 < 1e7:
        raise ValueError("tensor size does not fit the object scale; check the declared units")
    n0 = None
    names = ["Frequencies.csv", "Tensors.csv"]
    if (base/"N0.csv").is_file():
        raw = np.loadtxt(base/"N0.csv", delimiter=",", dtype=complex).reshape(3, 3)
        if np.max(np.abs(raw.imag)) > 1e-12*max(np.max(np.abs(raw)), 1e-300):
            raise ValueError("N0 must be real")
        n0 = raw.real*(1e-9 if native_units == "mm^3" else 1.0)
        if (not np.isfinite(n0).all() or np.linalg.norm(n0-n0.T) > 1e-6*max(np.linalg.norm(n0), 1e-300)
                or np.linalg.norm(n0) > 100*scale):
            raise ValueError("N0 is not a finite symmetric tensor of plausible size")
        n0 = (n0+n0.T)/2
        names.append("N0.csv")
    hashes = {n: hashlib.sha256((base/n).read_bytes()).hexdigest() for n in names}
    return FEMSweep(2*np.pi*f, m, n0, str(case_id), dict(parameters or {}), hashes)


_FOLDER = re.compile(r"al_([0-9.eE+-]+)_mu_([0-9.eE+,-]+)_sig_([0-9.eE+,-]+)")


def upstream_validation_sweeps(root):
    """Read every sweep under Tests/Validation_Standards of an MPT-Calculator checkout."""
    base = Path(root)/"Tests"/"Validation_Standards"
    out = {}
    for tensors in sorted(base.glob("*/*/*/Data/Tensors.csv")):
        data = tensors.parent
        geometry, material = tensors.parts[-5], tensors.parts[-4]
        match = _FOLDER.fullmatch(material)
        if not match:
            continue
        params = {"geometry": geometry, "alpha_m": float(match[1]),
                  "mu_r": [float(v) for v in match[2].split(",")],
                  "conductivity_s_m": [float(v) for v in match[3].split(",")]}
        out[geometry] = read_sweep(data, case_id=geometry, parameters=params)
    return out


def scale_sweep(sweep, *, size=1.0, conductivity=1.0):
    """Exact eddy-current scaling, no new solve.

    M depends on frequency only through w*sigma*alpha^2 and scales with alpha^3,
    so tensors at (size*alpha, conductivity*sigma) sit at w/(conductivity*size^2).
    Valid only inside the eddy-current model.
    """
    s = positive(size, "size factor")
    c = positive(conductivity, "conductivity factor")
    p = dict(sweep.parameters)
    if "alpha_m" in p:
        p["alpha_m"] = p["alpha_m"]*s
    if "conductivity_s_m" in p:
        p["conductivity_s_m"] = [v*c for v in p["conductivity_s_m"]]
    return replace(sweep, omega=sweep.omega/(c*s*s), tensors=sweep.tensors*s**3,
                   n0=None if sweep.n0 is None else sweep.n0*s**3, parameters=p,
                   derived=sweep.derived+(f"scaled size={s:g} conductivity={c:g}",))


def interpolator(sweep, *, allow_low_frequency=True, hold_above=False):
    """Shape-preserving log-frequency interpolation of M(w).

    Deliberately independent of DSRF, so a forward simulation built on it does not
    share the inverse model. Below the sweep the first row is continued with
    Re constant and Im proportional to w, the eddy-current low-frequency limit.
    Above the sweep it raises. hold_above=True instead repeats the last row: only for
    wide-band forward simulation in which the receiver already suppresses that range.
    """
    from scipy.interpolate import PchipInterpolator
    x = np.log(sweep.omega)
    v = pack(sweep.tensors)
    fr, fi = PchipInterpolator(x, v.real, axis=0), PchipInterpolator(x, v.imag, axis=0)
    w0, w1 = sweep.omega[0], sweep.omega[-1]
    dc = v[0].real if sweep.n0 is None else pack(sweep.n0)

    def evaluate(omega):
        w = np.asarray(omega, float)
        if np.any(~np.isfinite(w)) or np.any(w < 0):
            raise ValueError("nonnegative angular frequency required")
        if not hold_above and np.any(w > w1*(1+1e-9)):
            raise ValueError("frequency above the FEM sweep; extrapolation refused")
        low = w < w0
        if low.any() and not allow_low_frequency:
            raise ValueError("frequency below the FEM sweep")
        out = np.empty(w.shape+(6,), complex)
        inside = np.clip(w[~low], w0, w1)
        out[~low] = fr(np.log(inside))+1j*fi(np.log(inside))
        out[low] = dc+1j*v[0].imag*(w[low]/w0)[:, None]
        from .conventions import unpack
        return unpack(out)
    return evaluate
