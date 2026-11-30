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
from .dsrf import (TensorDSRF, decay_complete, eigen_report, fit_common_frame_fd, fit_tensor_fd, rotate_frame,
                   slow_limit, tensor_draws)
from .fd_inversion import STRICT_POSE, apply_calibration, invert_spectrum, pose_gap, stack, subtract
from .fem_reference import FEMSweep
from .simulate import Bench, bipolar_pulse_current
from .td_mpt import assemble, invert, relaxation_draws, relaxation_model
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
                "principal_values": {"real": np.real(ev).tolist(), "imag": np.imag(ev).tolist(),
                                     "frame": rep["frame"].tolist(), "worst_row_leakage": rep["worst_row_leakage"],
                                     "common_frame_supported": rep["common_frame_supported"],
                                     "isotropic": rep["isotropic"]},
                "dsrf": None if self.model is None else {
                    "zeta_rad_s": self.model.zeta.tolist(), "C_m3": self.model.C.tolist(),
                    "C0_m3": None if self.model.C0 is None else self.model.C0.tolist(),
                    "band_rad_s": list(self.model.band_rad_s)},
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
            if out.domain == "td":
                # The gates themselves are not in the file, so only the draws can be
                # re-judged; without them a loaded decay has no absolute spectrum.
                done = quality.get("decay_complete") is True and draws is not None
                if done:
                    amount = np.trace(draws[1], axis1=2, axis2=3)
                    share = amount[:, draws[0] < .999/out.axis[-1]].sum(1)/np.maximum(amount.sum(1), 1e-300)
                    done = bool(share.mean()+share.std(ddof=1) <= MAX_SLOW_SHARE)
                out.quality["decay_complete"] = done
                out.quality["step_response_identifiable"] = done
        if draws is not None and (len(draws[1]) < 2 or not np.max(np.std(draws[1], axis=0)) > 0):
            raise ValueError("bootstrap draws carry no spread")
        return out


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
    "measured" to take it from the recorded current channel, optional slowest_rate_rad_s
    (a physical lower bound on the relaxation rates, e.g. from a size limit), half_samples, gates (start, stop, count), holdoff_s, rx_pole_hz, rx_order).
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
            method="tensor", fit_relaxations=True, bootstrap=16, background_tolerance=STRICT_POSE, max_air_drift=None):
    """Raw captures to MPTResult. `calibration` maps Hz to complex RX factor (FD family).

    dc_limit (0 for nonmagnetic, or a 3x3 tensor) is an assumption supplied by the
    caller. Without it a TD result has no absolute spectrum. `bootstrap` is the number
    of noise draws behind converted uncertainties. `background_tolerance` (metres,
    degrees) relaxes the matched-air-pose rule; the gaps used are reported.
    `max_air_drift` (ohm, or volts at the coil for TD-MPT) is required as soon as an
    `air_after` record is supplied.
    """
    if not isinstance(probe, ProbeGeometry) or not scan:
        raise ValueError("probe and at least one capture required")
    prov = dict(provenance or {}, poses=len(scan), synthetic=_is_synthetic(scan))
    dc = _dc_tensor(dc_limit)
    if any(c.air_after is not None for c in scan) and max_air_drift is None:
        raise ValueError("air_after records need an explicit max_air_drift")
    if ex.method == "TD-MPT":
        if calibration is not None:
            raise ValueError("TD-MPT takes rx_pole_hz in its design, not a per-frequency calibration")
        return _process_td(scan, ex, probe, position_m, bounds, dc, saturation_v, frame_id, prov, max_condition,
                           method, bootstrap, background_tolerance, max_air_drift)
    rows, evidence, conf, gaps = _fd_rows(scan, ex, settle_periods, saturation_v, background_tolerance, max_air_drift)
    spec = stack(rows, confidence=conf)
    spec = apply_calibration(spec, calibration) if calibration is not None else spec
    out = invert_spectrum(spec, probe, position_m=position_m, bounds=bounds, max_condition=max_condition)
    ok = out["solved"]
    if not ok.any():
        raise ValueError(f"tensor not observable at any frequency: {sorted(set(out['status']))}")
    model = draws = None
    relaxation = {"ok": False, "reason": "not fitted"}
    if fit_relaxations and ok.sum() >= 4:
        w, m, cs = 2*np.pi*out["frequency_hz"][ok], out["tensors"][ok], out["component_std"][ok]
        model = fit_tensor_fd(w, m, dc_limit=dc_limit, sigma=out["noise_std"][ok].mean(1))
        relaxation = {"relative_residual": model.diagnostics["relative_residual"],
                      "chi2_per_row": model.diagnostics["chi2_per_row"],
                      "ok": _model_ok(model.diagnostics)}
        draws = (model.zeta, tensor_draws(model, w, m, cs, domain="fd", dc_limit=dc_limit, n=bootstrap)[0])
    return MPTResult(ex.method, "fd", out["frequency_hz"][ok], out["tensors"][ok], out["component_std"][ok],
                     frame_id, {"rx_calibrated": calibration is not None},
                     prov, {"status": list(np.array(out["status"])), "rank": out["rank"], "condition": out["condition"],
                            "normalized_rms": out["normalized_rms"], "unsolved_hz": out["frequency_hz"][~ok],
                            "position_m": out["position_m"], "position_known": out["position_known"],
                            "position_identifiable": None if out["location"] is None else out["location"]["identifiable"],
                            "signal_evidence": evidence, "confidence": out["confidence"], "relaxation": relaxation,
                            "background_gap": {"max_m": max(g[0] for g in gaps), "max_deg": max(g[1] for g in gaps)}},
                     model, dc, draws)


def _model_ok(diagnostics):
    """A relaxation model may be used for conversion only if it describes the data:
    1 percent relative residual, or a residual the noise (without Birge scaling) explains."""
    chi = diagnostics.get("chi2_per_row")
    return bool(diagnostics["relative_residual"] <= .01 or (chi is not None and chi <= 9))


MAX_SLOW_SHARE = 0.25


def _process_td(scan, ex, probe, position_m, bounds, dc, saturation_v, frame_id, prov, max_condition, method,
                bootstrap, pose_tolerance, max_air_drift):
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
    known = d.get("slowest_rate_rad_s")
    if known is not None and not (np.isfinite(known) and known > 0):
        raise ValueError("slowest_rate_rad_s must be positive")
    chain = {"factor": factor, "rx_pole_hz": rx_pole, "rx_order": d.get("rx_order", 2), "sigma": sig, "min_rate": known}
    model = relaxation_model(data.center_s, data.edges_s, out["tensors"], **chain)
    if dc is not None:
        model = replace(model, C0=dc-model.C.sum(0))
    step = model.td(data.center_s)
    from .td_mpt import rx_pole_factor
    w = factor(model.zeta)*(rx_pole_factor(model.zeta, rx_pole, d.get("rx_order", 2)) if rx_pole else 1)
    pulsed = model.td(data.center_s, weight=w)
    amp = np.linalg.norm(step, axis=(1, 2))/np.maximum(np.linalg.norm(pulsed, axis=(1, 2)), 1e-300)
    loc = out["location"]
    # What the gates can say about slow relaxations is limited: the finite pulse
    # suppresses them and the data often fit equally well with and without. Two checks,
    # both on the gates: the late slope, and the share a wide fit (1.5 decades below the
    # last gate, skin-effect prior) gives to them. An operator may instead state a
    # physical lower bound on the rates.
    reach = 1.5 if known is None else float(np.clip(np.log10(edge/known), 0.0, 1.5))

    def make_draws(decades):
        return relaxation_draws(data.center_s, data.edges_s, out["tensors"], out["component_std"],
                                slow_decades=decades, n=bootstrap, **chain)
    draws = make_draws(reach)
    raw = np.trace(out["tensors"], axis1=1, axis2=2)/3
    raw_std = np.sqrt(np.sum(out["component_std"][:, :3]**2, axis=1))/3
    steep, late = decay_complete(data.center_s, raw, sigma=raw_std)
    amount = np.trace(draws[1], axis1=2, axis2=3)
    share = amount[:, draws[0] < .999*edge].sum(1)/np.maximum(amount.sum(1), 1e-300)
    late["slow_share"], late["slow_share_std"] = float(share.mean()), float(share.std(ddof=1))
    if known is not None and known >= edge:
        done, slow_rate = True, float(known)
    else:
        done = bool(steep and share.mean()+share.std(ddof=1) <= MAX_SLOW_SHARE)
        slow_rate = edge/2 if known is None else float(known)
    if done and known is None:
        # Statistical spread under the stated assumption; the bound below covers the rest.
        draws = make_draws(np.log10(2))
    slow_max = slow_limit(data.center_s, raw, raw_std, edge/3, zeta=model.zeta, edges=data.edges_s,
                          weight=lambda z: factor(z)*(rx_pole_factor(z, rx_pole, d.get("rx_order", 2)) if rx_pole else 1))
    copies = np.array([pack(replace(model, zeta=draws[0], C=c).td(data.center_s)) for c in draws[1]])
    std = np.maximum(np.sqrt(copies.var(0, ddof=1)+(copies.mean(0)-pack(step))**2), 1e-30)
    return MPTResult("TD-MPT", "td", data.center_s, step, std, frame_id,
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
                            "decay_complete": done, "step_response_identifiable": done, "late_decay": late, "time_zero_std_s": t0_std,
                            "slow_limit_m3": slow_max, "slow_limit_rate_rad_s": edge/3,
                            "assumption": f"no relaxation slower than {slow_rate:.4g} rad/s"
                                          + ("" if known is None else " (stated by the operator)"),
                            "ridge": model.diagnostics["ridge"], "chi2_per_row": model.diagnostics["chi2_per_row"],
                      "std_note": "bootstrap of gate noise through the pulse-corrected fit; model error excluded"},
                     model, dc, draws)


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
                   component_std=None, draws=None,
                   dc_limit=None if result.dc_limit is None else turn(result.dc_limit))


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
    if result.domain == "td" and result.quality.get("decay_complete") is not True:
        raise ValueError("absolute spectrum is not identifiable: the decay is not complete at the last gate")
    return m.fd(w), ok


def imaginary_from_decay(result, frequency_hz):
    """Im M(w) of a TD result: (values, component std or None, support mask).

    Needs no DC limit and is insensitive to slow relaxations. The std comes from the
    bootstrap draws and can be large at the band edges.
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
    return im, std, (w >= lo*(1-1e-9)) & (w <= hi*(1+1e-9))


def to_td(result, t_s, *, factor=None):
    """Step-off decay (or pulse response when a factor is given) with a support mask."""
    t = axis(t_s, "t")
    lo, hi = result.band
    ok = (t >= 1/hi*(1-1e-9)) & (t <= 1/lo*(1+1e-9))
    if result.domain == "td" and factor is None and len(t) == len(result.axis) and np.allclose(t, result.axis, rtol=1e-9):
        return result.tensors, ok
    m = _model(result)
    weight = None if factor is None else np.asarray(factor(m.zeta), float)
    return m.td(t, weight), ok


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


def slow_shift_bound(result, frequency_hz):
    """Two-sigma bound, per frequency, on the shift of each diagonal component that one
    relaxation three times slower than the last gate could cause without being seen.

    This is not part of `component_std`: it is what the stated assumption protects from.
    Slower terms could shift the real part by more.
    """
    f = axis(frequency_hz, "frequency")
    limit = result.quality.get("slow_limit_m3")
    if result.domain != "td" or limit is None:
        return None
    x = 1j*2*np.pi*f/result.quality["slow_limit_rate_rad_s"]
    return limit*np.abs(x/(1+x))


def compare(measured, reference, *, domain, points=24, align="none", threshold=.01):
    """Direct comparison on the common supported axis.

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
        a, _ = to_fd(measured, ax)
        b, _ = to_fd(reference, ax)
    else:
        if measured.domain == "td":
            ax = measured.axis[(measured.axis >= 1/hi*(1-1e-9)) & (measured.axis <= 1/lo*(1+1e-9))]
        else:
            ax = np.geomspace(1/hi, 1/lo, points)
        a, _ = to_td(measured, ax)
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
