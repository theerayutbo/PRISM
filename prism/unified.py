"""Unified MPT calculator: one result type and one entry point for every method.

  FD-MPT stepped sine | TD-MPT pulse induction | MS-MPT multisine | CH-MPT chirp
  FEM-MPT numerical reference read from a solver sweep with file hashes
  REF-MPT closed-form or synthetic reference; never labelled FEM

All results share units (m^3, or m^3/s for decays), exp(+jwt), component order, a
named frame, uncertainty, calibration metadata and provenance. Comparisons are made
only where both sides are supported; nothing is extrapolated to fill a plot.
"""
from dataclasses import dataclass, field, replace
import json
import re

import numpy as np

from . import chirp, multisine, signal_evidence, stepped_sine
from .coil_models import ProbeGeometry
from .conventions import COMPONENTS, PHASOR, axis, nrmse_percent, pack
from .dsrf import (TensorDSRF, eigen_report, fit_common_frame_fd, fit_tensor_fd, late_rate, relaxation_grid, rotate_frame,
                   tensor_draws)
from .fd_inversion import STRICT_POSE, apply_calibration, invert_spectrum, pose_gap, stack, subtract
from .fem_reference import FEMSweep
from .identifiability import (IDENTIFIED, Limits, assess, decay_block, join, narrowed, prior_test, quantity_intervals,
                              recommend, spectrum_block, term_flags)
from .relaxation_bounds import RateBounds, checked_bounds
from .simulate import Bench, bipolar_pulse_current
from .td_mpt import assemble, invert, relaxation_draws, relaxation_model, rx_pole_factor
from .td_signal import apply_gates, extract, log_gates, measured_pulse

METHODS = ("FD-MPT", "TD-MPT", "MS-MPT", "CH-MPT", "FEM-MPT", "REF-MPT")


@dataclass(frozen=True)
class MPTResult:
    """domain "fd": axis in Hz, complex m^3. domain "td": axis in s, real m^3/s step-off
    response (already corrected for pulse width and receiver)."""
    method: str
    domain: str
    axis: np.ndarray
    tensors: np.ndarray
    component_std: np.ndarray | None
    frame_id: str
    calibration: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    model: TensorDSRF | None = None
    dc_limit: np.ndarray | None = None
    draws: tuple | None = None               # bootstrap (zeta, C copies), noise only
    # What the identifiability assessment rests on (not serialised).
    evidence: dict | None = field(default=None, repr=False, compare=False)
    raw: object = field(default=None, repr=False, compare=False)
    bounds: RateBounds | None = field(default=None, repr=False, compare=False)
    physical_accuracy_validated: bool = False

    def __post_init__(self):
        if self.method not in METHODS or self.domain not in {"fd", "td"}:
            raise ValueError("unknown method or domain")
        a = axis(self.axis, "result axis")
        m = np.asarray(self.tensors)
        if m.shape != (len(a), 3, 3) or not np.isfinite(m).all():
            raise ValueError("finite (N,3,3) tensors required")
        if self.domain == "td" and np.iscomplexobj(m):
            raise ValueError("time-domain tensors are real")
        pack(m)
        if self.component_std is not None:
            s = np.asarray(self.component_std, float)
            if s.shape != (len(a), 6) or not np.all(np.isfinite(s) & (s >= 0)):
                raise ValueError("component_std must be (N,6)")
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise ValueError("frame required")
        if self.physical_accuracy_validated:
            raise ValueError("software cannot certify physical accuracy")
        if self.method == "FEM-MPT":
            h = self.provenance.get("source_hashes") or {}
            if not re.fullmatch(r"[0-9a-f]{64}", str(h.get("Tensors.csv", ""))):
                raise ValueError("FEM-MPT needs solver file hashes; use REF-MPT for other references")
            if self.provenance.get("synthetic") is not False:
                raise ValueError("FEM-MPT cannot be marked synthetic")
        if self.method == "REF-MPT" and self.provenance.get("synthetic") is not True:
            raise ValueError("a closed-form or synthetic reference must be marked synthetic")

    @property
    def units(self):
        return "m^3" if self.domain == "fd" else "m^3/s"

    @property
    def band(self):
        """Supported angular-frequency band (rad/s)."""
        if self.domain == "fd":
            return 2*np.pi*self.axis[0], 2*np.pi*self.axis[-1]
        return 1/self.axis[-1], 1/self.axis[0]

    def eigen(self):
        s = self.component_std
        return eigen_report(self.tensors, component_std=s if s is not None and np.any(s > 0) else None)

    def to_json(self):
        m = np.asarray(self.tensors)
        rep = self.eigen()
        pair = {"real": m.real.tolist()}
        if np.iscomplexobj(m):
            pair["imag"] = m.imag.tolist()
        ev = rep["eigenvalues"]
        return {"schema_version": "2.0", "method": self.method, "domain": self.domain,
                "axis": np.asarray(self.axis).tolist(), "axis_unit": "Hz" if self.domain == "fd" else "s",
                "units": self.units, "phasor": PHASOR if self.domain == "fd" else None,
                "frame_id": self.frame_id, "tensor": pair,
                "component_order": ["xx", "yy", "zz", "xy", "xz", "yz"],
                "component_std": None if self.component_std is None else np.asarray(self.component_std).tolist(),
                "axis_status": axis_status(self),
                "principal_values": {"real": np.real(ev).tolist(), "imag": np.imag(ev).tolist(),
                                     "frame": rep["frame"].tolist(), "worst_row_leakage": rep["worst_row_leakage"],
                                     "common_frame_supported": rep["common_frame_supported"],
                                     "isotropic": rep["isotropic"],
                                     "identifiability": (self.quality.get("identifiability") or {}).get("principal")},
                "dsrf": None if self.model is None else {
                    "zeta_rad_s": self.model.zeta.tolist(), "C_m3": self.model.C.tolist(),
                    "C0_m3": None if self.model.C0 is None else self.model.C0.tolist(),
                    "band_rad_s": list(self.model.band_rad_s), **term_report(self)},
                "draws": None if self.draws is None else {"zeta_rad_s": np.asarray(self.draws[0]).tolist(),
                                                          "C_m3": np.asarray(self.draws[1]).tolist()},
                "dc_limit": None if self.dc_limit is None else np.asarray(self.dc_limit).tolist(),
                "calibration": self.calibration, "provenance": self.provenance, "quality": _plain(self.quality),
                "physical_accuracy_validated": False}

    @classmethod
    def from_json(cls, data):
        """Validated load. Consistency is checked; authenticity cannot be.

        Mesh and domain flags are never trusted from a file: a loaded record is not a
        qualified reference until the sweep itself is read again.
        """
        if data.get("schema_version") != "2.0" or data.get("physical_accuracy_validated") is not False:
            raise ValueError("unsupported or over-claiming record")
        if data.get("domain") not in {"fd", "td"}:
            raise ValueError("unknown domain")
        want = ("Hz", "m^3", PHASOR) if data["domain"] == "fd" else ("s", "m^3/s", None)
        if (data.get("axis_unit"), data.get("units"), data.get("phasor")) != want:
            raise ValueError("unit or phasor mismatch")
        if data.get("component_order") != list(COMPONENTS):
            raise ValueError("component order mismatch")
        prov, quality = data.get("provenance"), data.get("quality")
        if not isinstance(prov, dict) or type(prov.get("synthetic")) is not bool or not isinstance(quality, dict):
            raise ValueError("provenance with an explicit synthetic flag required")
        re_ = np.asarray(data["tensor"]["real"], float)
        if re_.ndim != 3 or re_.shape[1:] != (3, 3):
            raise ValueError("tensor shape mismatch")
        m = re_
        if data["domain"] == "fd":
            im = np.asarray(data["tensor"].get("imag"), float)
            if im.shape != re_.shape:
                raise ValueError("imaginary part shape mismatch")
            m = re_+1j*im
        elif "imag" in data["tensor"]:
            raise ValueError("time-domain tensors are real")
        dc = None if data.get("dc_limit") is None else np.asarray(data["dc_limit"], float)
        if dc is not None and (dc.shape != (3, 3) or not np.isfinite(dc).all() or not np.allclose(dc, dc.T)):
            raise ValueError("invalid dc_limit")
        model = draws = None
        if data.get("dsrf") is not None:
            model = _load_model(data["dsrf"], data["domain"])
        if data.get("draws") is not None:
            if model is None:
                raise ValueError("draws without a relaxation model")
            z, c = _relaxation_arrays(data["draws"], ndim=4)
            draws = (z, c)
        out = cls(data["method"], data["domain"], np.asarray(data["axis"], float), m,
                  None if data.get("component_std") is None else np.asarray(data["component_std"], float),
                  data["frame_id"], data["calibration"], dict(prov, loaded_from_file=True),
                  dict(quality, mesh_converged=False, model_domain_valid=False), model, dc, draws)
        stated = data.get("principal_values", {})
        rep = out.eigen()
        ev = np.asarray(stated.get("real"), float)+1j*np.asarray(stated.get("imag"), float)
        if ev.shape != rep["eigenvalues"].shape or not np.allclose(ev, rep["eigenvalues"], rtol=1e-6,
                                                                   atol=1e-9*np.max(np.abs(m))):
            raise ValueError("principal values contradict the tensor")
        if out.method in METHODS[:4]:
            if out.component_std is None or np.any(out.component_std <= 0):
                raise ValueError("a measured result needs a positive uncertainty")
            if not out.quality.get("signal_evidence"):
                out.quality["signal_evidence_missing"] = True
        if model is not None:
            # Judge the model on the data in the file, never on flags in the file.
            off, chi = _model_mismatch(out, model)
            if off > .25:
                raise ValueError("relaxation model contradicts the tensor")
            out.quality["relaxation"] = {"relative_residual": off, "chi2_per_row": chi, "recomputed": True,
                                         "ok": _model_ok({"relative_residual": off, "chi2_per_row": chi})}
        if draws is not None and (len(draws[1]) < 2 or not np.max(np.std(draws[1], axis=0)) > 0):
            raise ValueError("bootstrap draws carry no spread")
        # Whether the data identify anything cannot be judged from a pulse file: the gates and
        # the pulse response are not in it. A spectrum can be judged again.
        return _reassess(out, quality)


def _model_mismatch(result, model):
    """Relative residual and chi2 per row of a relaxation model against the tensors.

    Scaled by the data only. Without C0 a constant real tensor is free.
    """
    m = result.tensors
    if result.domain == "td":
        d = model.td(result.axis)-m
    elif model.C0 is not None:
        d = model.fd(2*np.pi*result.axis)-m
    else:
        # Without C0 a constant is free, so only the variation can be judged.
        d = model.fd_minus_dc(2*np.pi*result.axis)-m
        d = d-np.mean(d.real, axis=0)
        m = m-np.mean(m.real, axis=0)
    chi = None
    if result.component_std is not None and np.all(result.component_std > 0):
        z = np.abs(pack((d+d.swapaxes(1, 2))/2))/result.component_std
        chi = float(np.mean(z**2)/(2 if np.iscomplexobj(m) else 1))
    return float(np.linalg.norm(d)/np.linalg.norm(m)), chi


def _relaxation_arrays(d, *, ndim):
    z = axis(np.asarray(d["zeta_rad_s"], float), "zeta")
    c = np.asarray(d["C_m3"], float)
    if c.ndim != ndim or c.shape[-3:] != (len(z), 3, 3) or not np.isfinite(c).all():
        raise ValueError("invalid relaxation terms")
    if not np.allclose(c, np.swapaxes(c, -1, -2), atol=1e-9*max(np.max(np.abs(c)), 1e-300)):
        raise ValueError("relaxation terms must be symmetric")
    if np.linalg.eigvalsh(c).min() < -1e-6*max(np.max(np.abs(c)), 1e-300):
        raise ValueError("relaxation terms must be positive semidefinite")
    return z, c


def _load_model(d, domain):
    z, c = _relaxation_arrays(d, ndim=3)
    c0 = None if d.get("C0_m3") is None else np.asarray(d["C0_m3"], float)
    if c0 is not None and (c0.shape != (3, 3) or not np.isfinite(c0).all() or not np.allclose(c0, c0.T)):
        raise ValueError("invalid C0")
    lo, hi = (float(v) for v in d["band_rad_s"])
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi and z[0] >= lo/2000 and z[-1] <= hi*100):
        raise ValueError("invalid relaxation band")
    return TensorDSRF(z, c, c0, (lo, hi), domain)


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return _plain(x.item())
    if isinstance(x, complex):
        return [_plain(x.real), _plain(x.imag)]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def dumps(result):
    return json.dumps(result.to_json(), allow_nan=False)


# ---------------------------------------------------------------- scans

@dataclass(frozen=True)
class PoseCapture:
    """sample/air: one RawRecord, or a list of them for stepped sine."""
    pose: np.ndarray
    sample: object
    air: object
    air_after: object = None


@dataclass(frozen=True)
class Excitation:
    """What was played. `design` is method specific.

    FD-MPT: list of stepped_sine.Tone. MS-MPT: MultisineDesign. CH-MPT: ChirpDesign
    plus analysis_hz. TD-MPT: dict(current=SampledCurrent single pulse ending at 0, or
    "measured" to take it from the recorded current channel, half_samples, gates (start, stop, count), holdoff_s, rx_pole_hz, rx_order).
    """
    method: str
    design: object
    analysis_hz: np.ndarray | None = None

    def __post_init__(self):
        if self.method not in METHODS[:4]:
            raise ValueError("unknown excitation method")


def _records(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _is_synthetic(scan):
    """Fail closed: unlabelled means synthetic, and mixed sources are refused."""
    labels = set()
    for c in scan:
        for x in (c.sample, c.air, c.air_after):
            for r in ([] if x is None else _records(x)):
                labels.add(r.meta.get("synthetic", True) is not False)
    if len(labels) != 1:
        raise ValueError("synthetic and measured records cannot be mixed in one scan")
    return labels.pop()


def record_evidence(ex, rec, *, settle_periods=1, analysed=None):
    """Signal evidence of one capture (sample or air) for any method."""
    if ex.method == "FD-MPT":
        rows = [signal_evidence.stepped_sine(r, t, settle_periods=settle_periods)
                for r, t in zip(_records(rec), ex.design, strict=True)]
        return {"reasons": sorted({w for r in rows for w in r["reasons"]}), "untested": sorted({w for r in rows for w in r["untested"]})}
    if ex.method == "MS-MPT":
        a = analysed if analysed is not None else multisine.analyse(rec, ex.design, settle_periods=settle_periods)
        health = signal_evidence.receiver_health(rec.rx_v[:, settle_periods:], rec.current_a[settle_periods:])
        return {"reasons": sorted(set(a["reasons"]) | set(health)), "clock_error_ppm": a["leakage"]["clock_error_ppm"],
                "untested": ["third-order products on excited tones", signal_evidence.BELOW]}
    if ex.method == "CH-MPT":
        return signal_evidence.chirp(rec, ex.design, settle_periods=settle_periods)
    return signal_evidence.pulse(rec, half_samples=int(ex.design["half_samples"]), gate_start_s=ex.design["gates"][0])


def _fd_rows(scan, ex, settle, saturation_v, pose_tolerance, max_air_drift=None):
    rows, evidence, conf, gaps = [], [], [], []
    for cap in scan:
        def one(rec):
            if ex.method == "FD-MPT":
                return stepped_sine.combine([stepped_sine.analyse(r, t, settle_periods=settle, saturation_v=saturation_v)
                                             for r, t in zip(rec, ex.design, strict=True)])
            if ex.method == "MS-MPT":
                return multisine.analyse(rec, ex.design, settle_periods=settle, saturation_v=saturation_v)
            return chirp.analyse(rec, ex.design, ex.analysis_hz, settle_periods=settle, saturation_v=saturation_v)
        if cap.air is None:
            raise ValueError("every pose needs a matched air record")
        s, a = one(cap.sample), one(cap.air)
        for rec, analysed in ((cap.sample, s), (cap.air, a)):
            evidence.append(record_evidence(ex, rec, settle_periods=settle, analysed=analysed))
        if ex.method == "CH-MPT":
            ok = s["supported"] & a["supported"]
            for d in (s, a):
                for key in ("frequency_hz", "z_ohm", "sigma_ohm"):
                    d[key] = d[key][ok]
            conf.append((np.asarray(ex.analysis_hz)[ok], np.minimum(s["confidence"], a["confidence"])[ok]))
        b = None if cap.air_after is None else one(cap.air_after)
        dz, sig = subtract(s, a, b, max_drift_ohm=max_air_drift, pose_tolerance=pose_tolerance)
        gaps.append(pose_gap(s["pose"], a["pose"]))
        rows.append((s["frequency_hz"], dz, sig, s["pose"]))
    c = None
    if conf:
        f = rows[0][0]
        c = np.min([x[1] for x in conf if len(x[0]) == len(f)], axis=0)
    return rows, evidence, c, gaps


def _dc_tensor(dc_limit):
    if dc_limit is None:
        return None
    if np.isscalar(dc_limit):
        if dc_limit != 0:
            raise ValueError("dc_limit must be 0 or a symmetric 3x3 tensor")
        return np.zeros((3, 3))
    dc = np.asarray(dc_limit, float)
    if dc.shape != (3, 3) or not np.isfinite(dc).all() or not np.allclose(dc, dc.T):
        raise ValueError("dc_limit must be 0 or a symmetric 3x3 tensor")
    return dc


def process(scan, ex, probe, *, position_m=None, bounds=None, calibration=None, dc_limit=None,
            settle_periods=1, saturation_v=None, frame_id="table", provenance=None, max_condition=1e4,
            method="tensor", fit_relaxations=True, bootstrap=16, background_tolerance=STRICT_POSE, max_air_drift=None,
            object_prior=None, limits=Limits(), tolerance=0.1, identifiability=True):
    """Raw captures to MPTResult. `calibration` maps Hz to complex RX factor (FD family).

    object_prior: ObjectPrior or RateBounds, what is known about the object before the
    measurement. It is the only thing that can exclude relaxations too slow to be seen.
    Without it a pulse result reports no absolute spectrum. `limits` describe what the
    instrument allows for the recommended additional measurements; `tolerance` is the
    relative half width up to which a quantity counts as identified. identifiability=False
    skips the assessment, which costs a second or two; nothing then counts as identified.

    dc_limit (0 for nonmagnetic, or a 3x3 tensor) is an assumption supplied by the
    caller. It is used for the point estimate only. What counts as identified follows from
    `object_prior`: a nonmagnetic object has M(0) = 0, any other object has M(0) anywhere
    up to the DC response of its enclosing sphere. `bootstrap` is the number
    of noise draws behind converted uncertainties. `background_tolerance` (metres,
    degrees) relaxes the matched-air-pose rule; the gaps used are reported.
    `max_air_drift` (ohm, or volts at the coil for TD-MPT) is required as soon as an
    `air_after` record is supplied.
    """
    if not isinstance(probe, ProbeGeometry) or not scan:
        raise ValueError("probe and at least one capture required")
    bound = checked_bounds(object_prior)
    if isinstance(ex.design, dict) and "slowest_rate_rad_s" in ex.design:
        raise ValueError("slowest_rate_rad_s was removed: pass object_prior, so that the bound has a stated basis")
    prov = dict(provenance or {}, poses=len(scan), synthetic=_is_synthetic(scan))
    dc = _dc_tensor(dc_limit)
    if bound is not None:
        dc = _dc_allowed(dc, bound)
    if any(c.air_after is not None for c in scan) and max_air_drift is None:
        raise ValueError("air_after records need an explicit max_air_drift")
    if ex.method == "TD-MPT":
        if calibration is not None:
            raise ValueError("TD-MPT takes rx_pole_hz in its design, not a per-frequency calibration")
        return _process_td(scan, ex, probe, position_m, bounds, dc, saturation_v, frame_id, prov, max_condition,
                           method, bootstrap, background_tolerance, max_air_drift, bound, limits, tolerance, identifiability)
    rows, evidence, conf, gaps = _fd_rows(scan, ex, settle_periods, saturation_v, background_tolerance, max_air_drift)
    spec = stack(rows, confidence=conf)
    spec = apply_calibration(spec, calibration) if calibration is not None else spec
    out = invert_spectrum(spec, probe, position_m=position_m, bounds=bounds, max_condition=max_condition)
    ok = out["solved"]
    if not ok.any():
        raise ValueError(f"tensor not observable at any frequency: {sorted(set(out['status']))}")
    model = draws = None
    relaxation = {"ok": False, "reason": "not fitted"}
    w, m, cs = 2*np.pi*out["frequency_hz"][ok], out["tensors"][ok], out["component_std"][ok]
    raw = RawData("fd", out["frequency_hz"][ok], m, cs, _full_covariance(out["covariance"][ok], cs))
    tested = _test_prior(raw, bound)
    if fit_relaxations and ok.sum() >= 4:
        grid = None
        if bound is not None and not tested["contradicted"]:
            # Rates that the stated object cannot have do not belong in its model.
            z = relaxation_grid(w)
            grid = np.r_[bound.lower, z[z > bound.lower*1.02]] if bound.lower > z[0] else z
        model = fit_tensor_fd(w, m, zeta=grid, dc_limit=dc, sigma=out["noise_std"][ok].mean(1))
        relaxation = {"relative_residual": model.diagnostics["relative_residual"],
                      "chi2_per_row": model.diagnostics["chi2_per_row"],
                      "ok": _model_ok(model.diagnostics)}
        draws = (model.zeta, tensor_draws(model, w, m, cs, domain="fd", dc_limit=dc, n=bootstrap)[0])
    r = MPTResult(ex.method, "fd", out["frequency_hz"][ok], out["tensors"][ok], out["component_std"][ok],
                     frame_id, {"rx_calibrated": calibration is not None},
                     prov, {"status": list(np.array(out["status"])), "rank": out["rank"], "condition": out["condition"],
                            "normalized_rms": out["normalized_rms"], "unsolved_hz": out["frequency_hz"][~ok],
                            "position_m": out["position_m"], "position_known": out["position_known"],
                            "position_identifiable": None if out["location"] is None else out["location"]["identifiable"],
                            "signal_evidence": evidence, "confidence": out["confidence"], "relaxation": relaxation,
                            "background_gap": {"max_m": max(g[0] for g in gaps), "max_deg": max(g[1] for g in gaps)}},
                     model, dc, draws)
    return _assessed(r, raw, bound, limits, tolerance, tested=tested, skip=not identifiability)


def _test_prior(raw, bound):
    """prior_test on the principal directions. What cannot be tested may not shape a fit."""
    if bound is None:
        return None
    try:
        blocks = raw.blocks(raw.frame(), bound)
        return prior_test({k: blocks[k] for k in PRINCIPAL}, bound)
    except ValueError as exc:
        # What cannot be tested may not shape a fit either.
        return {"contradicted": True, "reason": str(exc), "delta_chi2": {}, "dc": {}}


def _dc_allowed(dc, bound):
    """DC limit consistent with the stated object, or an error."""
    if dc is None:
        return np.zeros((3, 3)) if bound.nonmagnetic else None
    w = np.linalg.eigvalsh(dc)
    if np.max(np.abs(w)) > 0:
        slack = 1e-9*max(bound.dc_max_m3, 1e-30)
        if w[0] < -slack or w[-1] > bound.dc_max_m3+slack:
            raise ValueError(f"dc_limit is impossible for the stated object (0 to {bound.dc_max_m3:.3g} m^3 per axis)")
    return dc


DIAGONAL = ("xx", "yy", "zz")
PRINCIPAL = ("p1", "p2", "p3")


@dataclass(frozen=True)
class RawData:
    """Tensors as inverted, before any relaxation fit, with what is needed to assess them.

    The assessment works on scalar values: the mean, the principal directions and the
    diagonal. It decides on the principal directions, so it does not depend on the frame
    the tensor is written in. Uncertainty comes from the full covariance when there is one,
    otherwise (a loaded file) from a worst-case sum of the component stds.
    """
    domain: str
    axis: np.ndarray
    tensors: np.ndarray
    std: np.ndarray
    covariance: np.ndarray | None = None
    weight: object = None
    edges: np.ndarray | None = None
    dc: np.ndarray | None = None

    def frame(self):
        return eigen_report(self.tensors, component_std=self.std if np.all(self.std > 0) else None)["frame"]

    def blocks(self, frame, bound):
        out, m = {}, pack(self.tensors)
        coef = {"mean": np.array([1, 1, 1, 0, 0, 0])/3}
        for name, (x, y, z) in list(zip(PRINCIPAL, np.asarray(frame).T))+list(zip(DIAGONAL, np.eye(3))):
            coef[name] = np.array([x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z])
        for name, c in coef.items():
            s = (np.abs(c)@self.std.T if self.covariance is None
                 else np.sqrt(np.einsum("i,kij,j->k", c, self.covariance, c)))
            s = np.maximum(s, 1e-300)
            if self.domain == "fd":
                # The DC limit stays unknown: a spectrum has to show its own.
                out[name] = spectrum_block(self.axis, m@c, s)
            else:
                rng = None if bound is None else (0.0, bound.dc_max_m3)
                point = None if self.dc is None else float(pack(self.dc[None])[0]@c)
                out[name] = decay_block(self.axis, m@c, s, weight=self.weight, edges=self.edges, dc_limit=point, dc_range=rng)
        return out


def _full_covariance(covariance, std, extra=None):
    """Covariance whose diagonal is std^2; what `covariance` does not hold is uncorrelated."""
    c = np.array(covariance) if extra is None else np.array(covariance)+extra
    k = np.arange(6)
    c[:, k, k] += np.maximum(std**2-c[:, k, k], 0)
    return c


DECIDING = ("mean",)+PRINCIPAL


def _assessed(result, raw, bound, limits, tolerance=0.1, *, omega=None, t_s=None, tested=None, skip=False):
    """Attach the identifiability assessment. Reports, never repairs. An assessment that
    cannot be made leaves everything unidentified."""
    lo, hi = result.band
    omega = np.geomspace(lo, hi, 9) if omega is None else omega
    if t_s is None:
        t_s = np.geomspace(1/hi, 1/lo, 7)
    q = dict(result.quality)
    try:
        if skip:
            raise ValueError("not requested for this result")
        frame = raw.frame()
        blocks = raw.blocks(frame, bound)
        a = assess({k: blocks[k] for k in DECIDING}, bounds=bound, omega=omega, t_s=t_s, tolerance=tolerance,
                   test_prior=True if tested is None else tested)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        q.update(identifiability=None, identifiability_error=str(exc), absolute_identified=False, absolute_band_rad_s=None,
                 step_band_s=None, step_response_identifiable=False, assumption="not assessed: "+str(exc))
        return replace(result, quality=q, evidence=None, raw=raw, bounds=bound)
    a = _fit_inside(a, result, frame, tolerance)
    q["identifiability"] = dict(a.to_dict(), recommendations=recommend(a, limits), tolerance=tolerance, frame=frame)
    q["absolute_band_rad_s"] = a.bands.get("absolute")
    q["absolute_identified"] = a.bands.get("absolute") is not None
    q["step_band_s"] = a.bands.get("step_decay")
    q["step_response_identifiable"] = a.status.get("step_decay") == IDENTIFIED
    q["assumption"] = ("none about slow relaxations: they are not bounded" if not a.bounded else
                       f"no relaxation slower than {a.ranges.excluded_slow_below:.4g} rad/s: "+"; ".join(a.assumptions))
    return replace(result, quality=q, evidence=blocks, raw=raw, bounds=bound)


def _fit_inside(a, result, frame, tolerance):
    """Withdraw points where the fitted relaxation model leaves the profile interval: the
    number that would be reported is then not the one the interval is about."""
    m = result.model
    if m is None or not a.curves:
        return a
    u = np.asarray(frame)
    first = next(iter(a.curves.values()))

    def outside(values, key):
        bad = np.zeros(len(values), bool)
        size = np.max([c[key].size for c in a.curves.values()], axis=0)
        for i, k in enumerate(PRINCIPAL):
            c = a.curves[k][key]
            v = np.einsum("a,kab,b->k", u[:, i], values, u[:, i])
            slack = .02*size
            bad |= (v < c.low-slack) | (v > c.high+slack)
        return bad
    if result.domain == "td" and m.C0 is not None:
        fd = m.fd(first["real"].axis)
        a = narrowed(a, "absolute", outside(fd.real, "real") | outside(fd.imag, "imag"), tolerance)
    return narrowed(a, "step_decay", outside(m.td(first["decay"].axis), "decay"), tolerance)


def _ranges(result):
    return (result.quality.get("identifiability") or {}).get("ranges")


def term_report(result):
    """Rate-range class of every relaxation term in the model. No term is identified on its
    own: many grids fit equally well. Only sums over the observable range are constrained."""
    r = _ranges(result)
    if result.model is None or r is None:
        return {"term_status": None, "individually_identified": None, "dc_limit_identified": False,
                "dc_limit_interval_m3": None}
    flags = term_flags(result.model.zeta, r)
    # The stated object puts M(0) of every principal value in [0, dc_max]. That is a bound, not
    # a measurement: any value inside it has a half width of at least half its size, so by the
    # rule used everywhere else (half width within the tolerance of the size) it is never
    # identified, nonmagnetic or not.
    b = result.bounds if r["excluded_slow_below"] is not None else None
    return {"term_status": flags, "individually_identified": [False]*len(flags), "dc_limit_identified": False,
            "dc_limit_interval_m3": None if b is None else [0.0, float(b.dc_max_m3)],
            "note": "terms of a grid fit; only sums over the observable range are constrained"}


def axis_status(result):
    """Per axis point: 'measured' for a spectrum, 'identified' or 'conditional' for a
    step-off decay. A conditional value rests on slow relaxations nobody has seen."""
    if result.domain == "fd":
        return ["measured" if result.method in METHODS[:4] else "reference"]*len(result.axis)
    if result.method not in METHODS[:4]:
        return ["reference"]*len(result.axis)
    band = result.quality.get("step_band_s")
    return ["identified" if band is not None and band[0]*(1-1e-9) <= t <= band[1]*(1+1e-9) else "conditional"
            for t in result.axis]


def _reassess(result, quality):
    """Assessment of a loaded record. Nothing in the file is trusted for this."""
    q = dict(result.quality)
    q["identifiability_stated_in_file"] = quality.get("identifiability")
    for k in ("identifiability", "absolute_band_rad_s", "step_band_s"):
        q[k] = None
    q.update(absolute_identified=False, step_response_identifiable=False,
             assumption="not assessed: the raw data are not part of a saved record")
    out = replace(result, quality=q)
    if result.method not in METHODS[:4] or result.domain == "td" or result.component_std is None or not np.all(result.component_std > 0):
        return out
    # No prior is taken from the file, so only what the spectrum itself shows remains.
    return _assessed(out, RawData("fd", out.axis, out.tensors, out.component_std), None, Limits())


def _model_ok(diagnostics):
    """A relaxation model may be used for conversion only if it describes the data:
    1 percent relative residual, or a residual the noise (without Birge scaling) explains."""
    chi = diagnostics.get("chi2_per_row")
    return bool(diagnostics["relative_residual"] <= .01 or (chi is not None and chi <= 9))


def _process_td(scan, ex, probe, position_m, bounds, dc, saturation_v, frame_id, prov, max_condition, method,
                bootstrap, pose_tolerance, max_air_drift, bound, limits, tolerance, assess_it=True):
    d = ex.design
    if saturation_v is None:
        full = scan[0].sample.meta.get("adc_full_scale_v")
        if full is None:
            raise ValueError("saturation_v or a recorded ADC full scale is required for TD-MPT")
        saturation_v = .99*float(full)
    half = int(d["half_samples"])
    start, stop, count = d["gates"]
    gates, ref, diag, trs, evidence, gaps = [], [], [], [], [], []
    for cap in scan:
        if cap.air is None:
            raise ValueError("every pose needs a matched air record")
        evidence += [record_evidence(ex, cap.sample), record_evidence(ex, cap.air)]
        gaps.append(pose_gap(cap.sample.pose, cap.air.pose))
        tr = extract(cap.sample, half_samples=half, saturation_v=saturation_v,
                     holdoff_s=d["holdoff_s"], air=cap.air, air_after=cap.air_after,
                     max_air_drift=max_air_drift, pose_tolerance=pose_tolerance)
        gates.append(apply_gates(tr, log_gates(start, stop, count)))
        ref.append(tr.reference_a)
        diag.append(tr.diagnostics)
        trs.append(tr)
    data = assemble(gates, [c.pose for c in scan], ref)
    if len(data.center_s) < 4:
        raise ValueError("fewer than four gates hold signal: the object decays before the first gate, or is too weak")
    out = invert(data, probe, position_m=position_m, bounds=bounds, max_condition=max_condition, method=method)
    # A time-zero error is common to all poses, so it does not average out: add its
    # effect on M(t) to the stated uncertainty. Every fit downstream sees it.
    t0_std = max(tr.diagnostics["time_zero_resolution_s"] for tr in trs)
    slope = pack(np.gradient(out["tensors"], data.center_s, axis=0)) if len(data.center_s) > 2 else 0.0
    out["component_std"] = np.sqrt(out["component_std"]**2+(slope*t0_std)**2)
    measured = isinstance(d["current"], str) and d["current"] == "measured"
    pulse = measured_pulse(trs) if measured else d["current"]
    period = 2*half/scan[0].sample.sample_rate_hz

    def factor(q):
        return pulse.factor(q, t_zero_s=0.)/(1+np.exp(-np.minimum(q*period/2, 700)))
    rx_pole = d.get("rx_pole_hz")
    sig = np.sqrt(out["linear"]["noise_std"]**2+(slope*t0_std)**2).mean(1)
    edge = 1/data.center_s[-1]

    def weight(z):
        # Rates at the receiver pole are hidden by it: no signal, so they count as unseen.
        f = np.zeros(len(z))
        ok = np.ones(len(z), bool) if rx_pole is None else z < .5*2*np.pi*rx_pole
        f[ok] = factor(z[ok])*(rx_pole_factor(z[ok], rx_pole, d.get("rx_order", 2)) if rx_pole else 1)
        return f
    extra = slope[:, :, None]*slope[:, None, :]*t0_std**2 if np.ndim(slope) else None
    rawdata = RawData("td", data.center_s, out["tensors"], out["component_std"],
                      _full_covariance(out["linear"]["covariance"], out["component_std"], extra), weight, data.edges_s, dc)
    # A prior that the data contradict must not shape the reconstruction either.
    tested = _test_prior(rawdata, bound)
    refuted = tested is not None and tested["contradicted"]
    known = None if bound is None or refuted else bound.lower
    chain = {"factor": factor, "rx_pole_hz": rx_pole, "rx_order": d.get("rx_order", 2), "sigma": sig, "min_rate": known}
    try:
        model = relaxation_model(data.center_s, data.edges_s, out["tensors"], **chain)
    except ValueError as exc:
        if known is not None and known > .2/data.center_s[0]:
            raise ValueError("the stated object is faster than these gates: use earlier gates or higher frequencies") from exc
        raise
    if dc is not None:
        model = replace(model, C0=dc-model.C.sum(0))
    step = model.td(data.center_s)
    w = factor(model.zeta)*(rx_pole_factor(model.zeta, rx_pole, d.get("rx_order", 2)) if rx_pole else 1)
    pulsed = model.td(data.center_s, weight=w)
    amp = np.linalg.norm(step, axis=(1, 2))/np.maximum(np.linalg.norm(pulsed, axis=(1, 2)), 1e-300)
    loc = out["location"]
    # The gates say little about slow relaxations: the finite pulse suppresses them and the
    # data often fit equally well with and without. The draws let them back in down to the
    # physics bound (or 1.5 decades below the last gate); the late slope is reported only
    # as evidence that slow terms are present, never that they are absent.
    reach = 1.5 if known is None else float(np.clip(np.log10(edge/known), 0.0, 1.5))
    draws = relaxation_draws(data.center_s, data.edges_s, out["tensors"], out["component_std"],
                             slow_decades=reach, n=bootstrap, **chain)
    raw = np.trace(out["tensors"], axis1=1, axis2=2)/3
    raw_std = np.sqrt(np.sum(out["component_std"][:, :3]**2, axis=1))/3
    late = late_rate(data.center_s, raw, sigma=raw_std)
    amount = np.trace(draws[1], axis1=2, axis2=3)
    share = amount[:, draws[0] < .999*edge].sum(1)/np.maximum(amount.sum(1), 1e-300)
    late = {"late_rate_rad_s": late[0], "late_rate_std": late[1], "at_s": late[2], "slow_share_of_wide_fit": float(share.mean()),
            "slow_share_std": float(share.std(ddof=1)), "use": "evidence of presence only"}
    copies = np.array([pack(replace(model, zeta=draws[0], C=c).td(data.center_s)) for c in draws[1]])
    std = np.maximum(np.sqrt(copies.var(0, ddof=1)+(copies.mean(0)-pack(step))**2), 1e-30)
    r = MPTResult("TD-MPT", "td", data.center_s, step, std, frame_id,
                  {"rx_calibrated": rx_pole is not None, "current": "measured" if measured else "supplied coil current"},
                  prov, {"rank": out["linear"]["rank"], "condition": out["linear"]["condition"],
                         "normalized_rms": out["linear"]["normalized_rms"], "position_m": out["position_m"],
                         "position_known": out["position_known"],
                         "position_identifiable": None if loc is None else loc["identifiable"],
                         "pulse_amplification": amp, "transient": diag, "signal_evidence": evidence,
                         "background_gap": {"max_m": max(g[0] for g in gaps), "max_deg": max(g[1] for g in gaps)},
                         "relaxation": {"relative_residual": model.diagnostics["relative_residual"],
                                        "chi2_per_row": model.diagnostics["chi2_per_row"],
                                        "ok": _model_ok(model.diagnostics)},
                         "late_decay": late, "time_zero_std_s": t0_std,
                         "ridge": model.diagnostics["ridge"], "chi2_per_row": model.diagnostics["chi2_per_row"],
                         "std_note": "bootstrap of gate noise through the pulse-corrected fit, widened to the "
                                     "identifiability interval where that is finite; model error excluded"},
                  model, dc, draws)
    r = _assessed(r, rawdata, bound, limits, tolerance, t_s=np.geomspace(data.center_s[0], data.center_s[-1], 8),
                  tested=tested, skip=not assess_it)
    return replace(r, component_std=_widened(r))


def _widened(r):
    """Component std not smaller than half the identifiability interval where that is
    finite. Where it is not, `axis_status` says conditional and the std is noise only."""
    q = r.quality.get("identifiability")
    if q is None:
        return r.component_std
    extra = np.zeros((len(r.axis), 3))
    for i, k in enumerate(PRINCIPAL):
        c = q["intervals"][k]["decay"]
        lo, hi = (np.array([np.nan if v is None else v for v in c[n]], float) for n in ("low", "high"))
        half = (hi-lo)/4
        ok = np.isfinite(half) & (half > 0)
        if ok.sum() >= 2:
            extra[:, i] = np.exp(np.interp(np.log(r.axis), np.log(np.asarray(c["axis"])[ok]), np.log(half[ok])))
    # Worst case over the principal directions, in every component.
    u = np.asarray(q["frame"])
    w = np.einsum("ap,bp,kp->kab", np.abs(u), np.abs(u), extra)
    return np.maximum(r.component_std, pack(w))


def _reference_model(omega, tensors, n0):
    if eigen_report(tensors)["worst_row_leakage"] <= 1e-3:
        return fit_common_frame_fd(omega, tensors, dc_limit=n0)
    return fit_tensor_fd(omega, tensors, dc_limit=n0)


def from_fem(sweep, *, frame_id="object"):
    """FEM-MPT from a solver sweep. Needs file hashes; anything else is not FEM."""
    if not isinstance(sweep, FEMSweep):
        raise ValueError("FEMSweep required")
    model = _reference_model(sweep.omega, sweep.tensors, sweep.n0)
    return MPTResult("FEM-MPT", "fd", sweep.frequency_hz, sweep.tensors, None, frame_id, {},
                     {"case_id": sweep.case_id, "parameters": sweep.parameters, "source_hashes": sweep.source_hashes,
                      "derived": list(sweep.derived), "synthetic": False},
                     {"mesh_converged": sweep.mesh_converged, "model_domain_valid": sweep.model_domain_valid,
                      "relaxation_fit_residual": model.diagnostics["relative_residual"]}, model, sweep.n0)


def from_reference(omega, tensors, *, case_id, source, frame_id="table", dc_limit=None, fit=True):
    """REF-MPT: closed-form or synthetic reference spectrum. Always marked synthetic."""
    w = axis(omega, "omega")
    dc = None if dc_limit is None else (np.zeros((3, 3)) if np.isscalar(dc_limit) else np.asarray(dc_limit, float))
    model = _reference_model(w, tensors, dc) if fit else None
    return MPTResult("REF-MPT", "fd", w/(2*np.pi), tensors, None, frame_id, {},
                     {"case_id": case_id, "source": source, "synthetic": True, "reference": True}, {}, model, dc)


def rotate_result(result, rotation, frame_id):
    """Same result expressed in another frame: M -> R M R^T, recorded in provenance."""
    r = np.asarray(rotation, float)
    if r.shape != (3, 3) or not np.allclose(r.T@r, np.eye(3), atol=1e-9):
        raise ValueError("orthogonal rotation required")

    def turn(m):
        x = r@np.asarray(m)@r.T
        return (x+np.swapaxes(x, -1, -2))/2
    model = result.model
    if model is not None:
        model = replace(model, C=turn(model.C), C0=None if model.C0 is None else turn(model.C0))
    prov = dict(result.provenance, derived=list(result.provenance.get("derived", []))+["rotated to "+frame_id])
    return replace(result, tensors=turn(result.tensors), model=model, frame_id=frame_id, provenance=prov,
                   component_std=None, draws=None, evidence=None, raw=None,
                   quality={**result.quality, "identifiability": _turned(result, r)},
                   dc_limit=None if result.dc_limit is None else turn(result.dc_limit))


def _turned(result, r):
    """Principal directions turn with the tensor; the verdict on them does not change."""
    q = result.quality.get("identifiability")
    return None if q is None else dict(q, frame=(r@np.asarray(q["frame"])).tolist())


def from_truth(obj, frequency_hz, *, label="analytic"):
    """Reference from a closed-form tensor callable, without a relaxation fit."""
    f = axis(frequency_hz, "frequency")
    return from_reference(2*np.pi*f, obj(2*np.pi*f), case_id=label, source=label, fit=False)


# ---------------------------------------------------------------- conversion

def _model(result):
    relaxation = result.quality.get("relaxation")
    if relaxation is not None and relaxation.get("ok") is not True:
        raise ValueError("the relaxation model does not describe the data; conversion refused")
    if result.model is not None:
        return result.model
    if result.domain == "fd":
        return fit_tensor_fd(2*np.pi*result.axis, result.tensors, dc_limit=result.dc_limit)
    raise ValueError("time-domain result carries no relaxation model")


def to_fd(result, frequency_hz):
    """Spectrum at the requested frequencies, with a support mask."""
    f = axis(frequency_hz, "frequency")
    w = 2*np.pi*f
    lo, hi = result.band
    ok = (w >= lo*(1-1e-9)) & (w <= hi*(1+1e-9))
    if result.domain == "fd" and len(f) == len(result.axis) and np.allclose(f, result.axis, rtol=1e-9):
        return result.tensors, ok
    m = _model(result)
    if m.C0 is None:
        raise ValueError("absolute spectrum is not identifiable: supply dc_limit")
    if result.domain == "td":
        band = result.quality.get("absolute_band_rad_s")
        if not result.quality.get("absolute_identified") or band is None:
            why = (result.quality.get("identifiability") or {}).get("reasons") or [result.quality.get("assumption", "")]
            raise ValueError("absolute spectrum is not identifiable: "+"; ".join(why))
        ok = ok & (w >= band[0]*(1-1e-9)) & (w <= band[1]*(1+1e-9))
    return m.fd(w), ok


def to_fd_interval(result, frequency_hz, *, tolerance=0.1):
    """Profile intervals of the diagonal of M(w): {"xx": {"real", "imag"}, ...}.

    Available for any result that still holds its data. Intervals include every
    relaxation the physics bound allows; without a bound they are infinite where hidden
    slow terms matter. Noise only.
    """
    if result.evidence is None:
        raise ValueError("result holds no data for an interval: process the raw captures")
    w = 2*np.pi*axis(frequency_hz, "frequency")
    bounded = bool(_ranges(result) and _ranges(result)["excluded_slow_below"] is not None)
    out = {}
    for k in DIAGONAL+PRINCIPAL:
        d = result.evidence[k]
        q = quantity_intervals(d, low_rate=result.bounds.lower if bounded else d.window[0]/1000, omega=w,
                               cap=result.bounds.amplitude_max_m3 if bounded else None, bounded=bounded,
                               tolerance=tolerance)
        out[k] = {"real": q["real"], "imag": q["imag"]}
    return out


def combined_assessment(results, *, object_prior=None, omega=None, t_s=None, limits=Limits(), tolerance=0.1):
    """Joint assessment of several results of one object in one frame, e.g. a pulse scan
    plus a low-frequency multisine. The data are fitted together; nothing is averaged.

    Data sets that contradict each other identify nothing. The same data given twice is an
    error, because repeats would narrow every interval.
    """
    results = list(results)
    if len(results) < 2 or any(r.evidence is None or r.raw is None for r in results):
        raise ValueError("at least two results with their data required")
    if len({r.frame_id for r in results}) != 1:
        raise ValueError("results must share one frame")
    for i, r in enumerate(results):
        for other in results[:i]:
            if other.raw.tensors.shape == r.raw.tensors.shape and np.array_equal(other.raw.tensors, r.raw.tensors):
                raise ValueError("the same data set was given twice")
    bound = checked_bounds(object_prior)
    # One set of directions for all: those of the data set with the best signal.
    best = max(results, key=lambda r: float(np.median(np.linalg.norm(r.raw.tensors, axis=(1, 2))
                                                      / np.linalg.norm(r.raw.std, axis=1))))
    frame = np.asarray(best.quality["identifiability"]["frame"])
    parts = [r.raw.blocks(frame, bound) for r in results]
    blocks = {k: join([q[k] for q in parts]) for k in DECIDING}
    lo, hi = min(r.band[0] for r in results), max(r.band[1] for r in results)
    a = assess(blocks, bounds=bound, omega=np.geomspace(lo, hi, 11) if omega is None else omega,
               t_s=np.geomspace(1/hi, 1/lo, 8) if t_s is None else t_s, tolerance=tolerance,
               parts=[{k: q[k] for k in PRINCIPAL} for q in parts])
    return a, recommend(a, limits)


def imaginary_from_decay(result, frequency_hz):
    """Im M(w) of a TD result: (values, component std or None, support mask).

    Needs no DC limit. The mask is False where the data do not identify it; slow
    relaxations matter less here than for the real part, but they do matter. The std
    comes from the bootstrap draws.
    """
    f = axis(frequency_hz, "frequency")
    if result.domain != "td":
        raise ValueError("time-domain result required")
    w = 2*np.pi*f
    lo, hi = result.band
    model = _model(result)
    im = model.fd_minus_dc(w).imag
    std = None
    if result.draws is not None:
        z, copies = result.draws
        d = np.array([pack(replace(model, zeta=z, C=c).fd_minus_dc(w).imag) for c in copies])
        std = np.sqrt(d.var(0, ddof=1)+(d.mean(0)-pack(im))**2)
    band = ((result.quality.get("identifiability") or {}).get("bands") or {}).get("imaginary")
    if band is None:
        return im, std, np.zeros(len(w), bool)
    lo, hi = max(lo, band[0]), min(hi, band[1])
    return im, std, (w >= lo*(1-1e-9)) & (w <= hi*(1+1e-9))


def _step_mask(result, t):
    """Times at which the step-off decay is identified. References are exact by definition."""
    if result.method not in METHODS[:4]:
        # A reference is exact by definition, but a file that says so is only a file, whatever
        # its domain: a relabelled spectrum would otherwise pass as an exact decay.
        return np.full(len(t), not result.provenance.get("loaded_from_file", False))
    band = result.quality.get("step_band_s")
    if band is None:
        return np.zeros(len(t), bool)
    return (t >= band[0]*(1-1e-9)) & (t <= band[1]*(1+1e-9))


def to_td(result, t_s, *, factor=None):
    """Step-off decay (or pulse response when a factor is given) with a support mask. The
    mask is False where the decay rests on relaxations nobody has seen."""
    t = axis(t_s, "t")
    lo, hi = result.band
    ok = (t >= 1/hi*(1-1e-9)) & (t <= 1/lo*(1+1e-9))
    if result.domain == "td" and factor is None and len(t) == len(result.axis) and np.allclose(t, result.axis, rtol=1e-9):
        return result.tensors, ok & _step_mask(result, t)
    m = _model(result)
    weight = None if factor is None else np.asarray(factor(m.zeta), float)
    return m.td(t, weight), ok & _step_mask(result, t)


def converted_std(result, ax, *, domain):
    """Noise-only component std after conversion, from the bootstrap draws. None if absent."""
    if result.draws is None or result.model is None:
        return None
    ax = axis(ax, "axis")
    rows = []
    z, copies = result.draws
    point = None
    if result.domain == "td":
        # Offset of the wide draws from the point fit is part of the uncertainty.
        point = pack(result.model.td(ax) if domain == "td" else result.model.fd_minus_dc(2*np.pi*ax)
                     + (0 if result.dc_limit is None else result.dc_limit))
    for c in copies:
        if domain == "td":
            rows.append(pack(replace(result.model, zeta=z, C=c).td(ax)))
        else:
            if result.dc_limit is None:
                return None
            rows.append(pack(replace(result.model, zeta=z, C=c, C0=result.dc_limit-c.sum(0)).fd(2*np.pi*ax)))
    d = np.asarray(rows)
    off = 0.0 if point is None else np.abs(d.mean(0)-point)**2
    if np.iscomplexobj(d):
        return np.sqrt((d.real.var(0, ddof=1)+d.imag.var(0, ddof=1)+off)/2)
    return np.sqrt(d.var(0, ddof=1)+off)


def compare(measured, reference, *, domain, points=24, align="none", threshold=.01, identified_only=True):
    """Direct comparison on the common supported axis.

    Decays are compared where both sides are identified. identified_only=False compares the
    conditional values too; that is for evaluating the method, not for reporting a result.

    align="none" needs equal frames. align="principal" compares principal values after
    each side is rotated to its own common frame, and reports whether that is supported.
    """
    if domain not in {"fd", "td"} or align not in {"none", "principal"}:
        raise ValueError("unknown comparison request")
    if align == "none" and measured.frame_id != reference.frame_id:
        raise ValueError("frames differ; use align='principal'")
    lo = max(measured.band[0], reference.band[0])
    hi = min(measured.band[1], reference.band[1])
    if hi <= lo*1.05:
        raise ValueError("no common supported band")
    if domain == "fd":
        if measured.domain == "fd":
            ax = measured.axis[(2*np.pi*measured.axis >= lo*(1-1e-9)) & (2*np.pi*measured.axis <= hi*(1+1e-9))]
        else:
            ax = np.geomspace(lo, hi, points)/(2*np.pi)
        a, keep = to_fd(measured, ax)
        if not keep.all() and measured.domain == "td":
            ax = np.geomspace(*measured.quality["absolute_band_rad_s"], points)/(2*np.pi)
            ax = ax[(2*np.pi*ax >= lo) & (2*np.pi*ax <= hi)]
            if len(ax) < 2:
                raise ValueError("common band holds too few identified points")
            a, _ = to_fd(measured, ax)
        b, _ = to_fd(reference, ax)
    else:
        if measured.domain == "td":
            ax = measured.axis[(measured.axis >= 1/hi*(1-1e-9)) & (measured.axis <= 1/lo*(1+1e-9))]
        else:
            ax = np.geomspace(1/hi, 1/lo, points)
        _, ka = to_td(measured, ax)
        _, kb = to_td(reference, ax)
        if identified_only:
            ax = ax[ka & kb]
            if len(ax) < 2:
                raise ValueError("the decay is identified at too few common times")
        # A subset of the native gates keeps the native values.
        keep = np.isin(measured.axis, ax) if measured.domain == "td" else None
        a = measured.tensors[keep] if keep is not None and keep.sum() == len(ax) else to_td(measured, ax)[0]
        b, _ = to_td(reference, ax)
    if len(ax) < 2:
        raise ValueError("common band holds too few points")
    out = {"domain": domain, "axis": ax, "points": len(ax), "align": align,
           "methods": [measured.method, reference.method]}
    if align == "none":
        e = np.linalg.norm(a-b, axis=(1, 2))/np.linalg.norm(b, axis=(1, 2))
        out["relative_tensor_error"] = e
        out["median_relative_tensor_error"] = float(np.median(e))
        out["max_relative_tensor_error"] = float(e.max())
        frame = eigen_report(b)["frame"]
        la, lb = (np.diagonal(rotate_frame(m, frame), axis1=1, axis2=2) for m in (a, b))
        out["common_frame_supported"] = bool(eigen_report(b)["common_frame_supported"])
    else:
        same = measured.component_std is not None and measured.domain == domain and len(ax) == len(measured.axis)
        ra = eigen_report(a, component_std=measured.component_std if same else None)
        rb = eigen_report(b)
        la, lb = ra["eigenvalues"], rb["eigenvalues"]
        out["common_frame_supported"] = bool(ra["common_frame_supported"] and rb["common_frame_supported"])
    out["eigenvalue_nrmse_percent"] = [nrmse_percent(la[:, j], lb[:, j], threshold=threshold) for j in range(3)]
    out["principal_values"] = {"measured": la, "reference": lb}
    if (align == "none" and measured.component_std is not None and measured.domain == domain
            and len(ax) == len(measured.axis) and np.all(measured.component_std > 0)):
        d = pack(a-b)/measured.component_std
        n = d.size*(2 if np.iscomplexobj(d) else 1)
        out["normalized_error_rms"] = float(np.sqrt(np.sum(np.abs(d)**2)/n))
    return out


# ---------------------------------------------------------------- reference bank

def match_references(result, bank, *, frequency_hz=None, allow_scale=False):
    """Rank numerical references by principal-value distance. Descriptive, not a probability.

    bank: list of FD MPTResult. allow_scale fits one real positive amplitude, which
    removes absolute size information; it is off unless requested.
    """
    rows = []
    for ref in bank:
        lo, hi = max(result.band[0], ref.band[0]), min(result.band[1], ref.band[1])
        if hi <= lo*1.2:
            rows.append({"case": ref.provenance.get("case_id"), "status": "NO_COMMON_BAND", "distance": None})
            continue
        f = np.geomspace(lo, hi, 24)/(2*np.pi) if frequency_hz is None else axis(frequency_hz, "frequency")
        a, oka = to_fd(result, f)
        b, okb = to_fd(ref, f)
        if not (oka & okb).all():
            rows.append({"case": ref.provenance.get("case_id"), "status": "OUTSIDE_SUPPORTED_BAND", "distance": None})
            continue
        va = np.concatenate([np.linalg.eigvalsh(a.real), np.linalg.eigvalsh(a.imag)], 1)
        vb = np.concatenate([np.linalg.eigvalsh(b.real), np.linalg.eigvalsh(b.imag)], 1)
        s = 1.0
        if allow_scale:
            s = max(float(np.sum(va*vb)/np.sum(vb*vb)), 0.0)
        rows.append({"case": ref.provenance.get("case_id"), "status": "COMPARED", "scale": s,
                     "distance": float(np.linalg.norm(va-s*vb)/np.linalg.norm(va)),
                     "reference_qualified": bool(
                         ref.method == "FEM-MPT" and ref.quality.get("mesh_converged") is True
                         and ref.quality.get("model_domain_valid") is True
                         and not ref.provenance.get("loaded_from_file"))})
    return sorted(rows, key=lambda r: np.inf if r["distance"] is None else r["distance"])


# ---------------------------------------------------------------- synthetic scans

def simulate_scan(bench, ex, obj, position_m, poses, *, periods, seed=0, true_poses=None, air=True):
    """Raw captures for any method. `true_poses` lets the recorded pose differ from truth."""
    if not isinstance(bench, Bench):
        raise ValueError("Bench required")
    rng = np.random.default_rng(seed)
    out = []
    actual = poses if true_poses is None else true_poses
    for p, q in zip(poses, actual):
        def shot(target):
            def acquire(source, kind):
                rec = bench.acquire(source, q, target, position_m, periods=periods, rng=rng, kind=kind)
                return replace(rec, pose=np.asarray(p, float))
            if ex.method == "FD-MPT":
                recs = []
                for tone in ex.design:
                    b = replace(bench, front=replace(bench.front, sample_rate_hz=tone.sample_rate_hz))
                    r = b.acquire(tone.waveform(), q, target, position_m, periods=periods, rng=rng, kind="voltage")
                    recs.append(replace(r, pose=np.asarray(p, float)))
                return recs
            if ex.method == "TD-MPT":
                d = ex.design
                cur, _ = bipolar_pulse_current(sample_rate_hz=bench.front.sample_rate_hz,
                                               samples=2*int(d["half_samples"]), pulse=d["current"])
                return acquire(cur, "current")
            return acquire(ex.design.waveform(), "voltage")
        out.append(PoseCapture(np.asarray(p, float), shot(obj), shot(None) if air else None))
    return out


def acquisition_time(ex, periods, *, sample_rate_hz=None):
    """Excitation time per record, seconds, all periods included."""
    if ex.method == "FD-MPT":
        return stepped_sine.duration_s(ex.design, periods)
    if ex.method == "MS-MPT":
        return multisine.duration_s(ex.design, periods)
    if ex.method == "CH-MPT":
        return chirp.duration_s(ex.design, periods)
    return 2*int(ex.design["half_samples"])/float(sample_rate_hz)*periods


def ideal_calibration(bench, frequency_hz):
    """What a perfect independent RX calibration would report. Synthetic use only."""
    f = np.asarray(frequency_hz, float)
    w = 2*np.pi*f
    g = bench.front.rx_filter(w)
    if bench.pair is not None:
        g = g*bench.pair.receive_transfer(w)
    return dict(zip(f, g))
