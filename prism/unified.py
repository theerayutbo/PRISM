"""Unified MPT calculator: one result type and one entry point for every method.

  FD-MPT stepped sine | TD-MPT pulse induction | MS-MPT multisine | CH-MPT chirp
  FEM-MPT numerical reference

All results share units (m^3, or m^3/s for decays), exp(+jwt), component order, a
named frame, uncertainty, calibration metadata and provenance. Comparisons are made
only where both sides are supported; nothing is extrapolated to fill a plot.
"""
from dataclasses import dataclass, field, replace
import json

import numpy as np

from . import chirp, multisine, stepped_sine
from .coil_models import ProbeGeometry
from .conventions import PHASOR, axis, nrmse_percent, pack
from .dsrf import TensorDSRF, eigen_report, fit_common_frame_fd, fit_tensor_fd, rotate_frame, tensor_draws
from .fd_inversion import apply_calibration, invert_spectrum, stack, subtract
from .fem_reference import FEMSweep
from .simulate import Bench, bipolar_pulse_current
from .td_mpt import assemble, invert, relaxation_model
from .td_signal import apply_gates, extract, log_gates, measured_pulse

METHODS = ("FD-MPT", "TD-MPT", "MS-MPT", "CH-MPT", "FEM-MPT")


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
        if not self.frame_id:
            raise ValueError("frame required")
        if self.physical_accuracy_validated:
            raise ValueError("software cannot certify physical accuracy")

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
                "dc_limit": None if self.dc_limit is None else np.asarray(self.dc_limit).tolist(),
                "calibration": self.calibration, "provenance": self.provenance, "quality": _plain(self.quality),
                "physical_accuracy_validated": False}

    @classmethod
    def from_json(cls, data):
        if data.get("schema_version") != "2.0" or data.get("physical_accuracy_validated") is not False:
            raise ValueError("unsupported or over-claiming record")
        want = ("Hz", "m^3", PHASOR) if data["domain"] == "fd" else ("s", "m^3/s", None)
        if (data["axis_unit"], data["units"], data["phasor"]) != want:
            raise ValueError("unit or phasor mismatch")
        m = np.asarray(data["tensor"]["real"], float)
        if "imag" in data["tensor"]:
            m = m+1j*np.asarray(data["tensor"]["imag"], float)
        d = data.get("dsrf")
        model = None
        if d is not None:
            model = TensorDSRF(np.asarray(d["zeta_rad_s"]), np.asarray(d["C_m3"]),
                               None if d["C0_m3"] is None else np.asarray(d["C0_m3"]), tuple(d["band_rad_s"]),
                               data["domain"])
        return cls(data["method"], data["domain"], np.asarray(data["axis"], float), m,
                   None if data["component_std"] is None else np.asarray(data["component_std"], float),
                   data["frame_id"], data["calibration"], data["provenance"], data["quality"], model,
                   None if data.get("dc_limit") is None else np.asarray(data["dc_limit"], float))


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


def _fd_rows(scan, ex, settle, saturation_v):
    rows, evidence, conf = [], [], []
    for cap in scan:
        def one(rec):
            if ex.method == "FD-MPT":
                return stepped_sine.combine([stepped_sine.analyse(r, t, settle_periods=settle, saturation_v=saturation_v)
                                             for r, t in zip(rec, ex.design, strict=True)])
            if ex.method == "MS-MPT":
                return multisine.analyse(rec, ex.design, settle_periods=settle, saturation_v=saturation_v)
            return chirp.analyse(rec, ex.design, ex.analysis_hz, settle_periods=settle, saturation_v=saturation_v)
        s, a = one(cap.sample), one(cap.air)
        if ex.method == "CH-MPT":
            ok = s["supported"] & a["supported"]
            for d in (s, a):
                for key in ("frequency_hz", "z_ohm", "sigma_ohm"):
                    d[key] = d[key][ok]
            conf.append((np.asarray(ex.analysis_hz)[ok], np.minimum(s["confidence"], a["confidence"])[ok]))
        b = None if cap.air_after is None else one(cap.air_after)
        dz, sig = subtract(s, a, b, max_drift_ohm=None if b is None else np.inf)
        rows.append((s["frequency_hz"], dz, sig, s["pose"]))
        if ex.method == "MS-MPT":
            evidence.append({"reasons": s["reasons"], "clock_error_ppm": s["leakage"]["clock_error_ppm"]})
    c = None
    if conf:
        f = rows[0][0]
        c = np.min([x[1] for x in conf if len(x[0]) == len(f)], axis=0)
    return rows, evidence, c


def process(scan, ex, probe, *, position_m=None, bounds=None, calibration=None, dc_limit=None,
            settle_periods=1, saturation_v=None, frame_id="table", provenance=None, max_condition=1e4,
            method="tensor", fit_relaxations=True, bootstrap=16):
    """Raw captures to MPTResult. `calibration` maps Hz to complex RX factor (FD family).

    dc_limit (0 for nonmagnetic, or a 3x3 tensor) is an assumption supplied by the
    caller. Without it a TD result has no absolute spectrum. `bootstrap` is the number
    of noise draws behind converted uncertainties.
    """
    if not isinstance(probe, ProbeGeometry) or not scan:
        raise ValueError("probe and at least one capture required")
    prov = dict(provenance or {}, poses=len(scan), synthetic=all(
        (c.sample[0] if isinstance(c.sample, (list, tuple)) else c.sample).meta.get("synthetic", False) for c in scan))
    dc = None if dc_limit is None else (np.zeros((3, 3)) if np.isscalar(dc_limit) else np.asarray(dc_limit, float))
    if ex.method == "TD-MPT":
        return _process_td(scan, ex, probe, position_m, bounds, dc, saturation_v, frame_id, prov, max_condition,
                           method, calibration, bootstrap)
    rows, evidence, conf = _fd_rows(scan, ex, settle_periods, saturation_v)
    spec = stack(rows, confidence=conf)
    spec = apply_calibration(spec, calibration) if calibration is not None else spec
    out = invert_spectrum(spec, probe, position_m=position_m, bounds=bounds, max_condition=max_condition)
    ok = out["solved"]
    if not ok.any():
        raise ValueError(f"tensor not observable at any frequency: {sorted(set(out['status']))}")
    model = draws = None
    if fit_relaxations and ok.sum() >= 4:
        w, m, cs = 2*np.pi*out["frequency_hz"][ok], out["tensors"][ok], out["component_std"][ok]
        model = fit_tensor_fd(w, m, dc_limit=dc_limit, sigma=cs.mean(1))
        draws = (model.zeta, tensor_draws(model, w, m, cs, domain="fd", dc_limit=dc_limit, n=bootstrap)[0])
    return MPTResult(ex.method, "fd", out["frequency_hz"][ok], out["tensors"][ok], out["component_std"][ok],
                     frame_id, {"rx_calibrated": calibration is not None},
                     prov, {"status": list(np.array(out["status"])), "rank": out["rank"], "condition": out["condition"],
                            "normalized_rms": out["normalized_rms"], "unsolved_hz": out["frequency_hz"][~ok],
                            "position_m": out["position_m"], "position_known": out["position_known"],
                            "position_identifiable": None if out["location"] is None else out["location"]["identifiable"],
                            "signal_evidence": evidence, "confidence": out["confidence"]}, model, dc, draws)


def _process_td(scan, ex, probe, position_m, bounds, dc, saturation_v, frame_id, prov, max_condition, method, calibration,
                bootstrap):
    d = ex.design
    half = int(d["half_samples"])
    start, stop, count = d["gates"]
    gates, ref, diag, trs = [], [], [], []
    for cap in scan:
        tr = extract(cap.sample, half_samples=half, saturation_v=np.inf if saturation_v is None else saturation_v,
                     holdoff_s=d["holdoff_s"], air=cap.air, air_after=cap.air_after,
                     max_air_drift=np.inf if cap.air_after is not None else None)
        gates.append(apply_gates(tr, log_gates(start, stop, count)))
        ref.append(tr.reference_a)
        diag.append(tr.diagnostics)
        trs.append(tr)
    data = assemble(gates, [c.pose for c in scan], ref)
    out = invert(data, probe, position_m=position_m, bounds=bounds, max_condition=max_condition, method=method)
    measured = isinstance(d["current"], str) and d["current"] == "measured"
    pulse = measured_pulse(trs) if measured else d["current"]
    period = 2*half/scan[0].sample.sample_rate_hz

    def factor(q):
        return pulse.factor(q, t_zero_s=0.)/(1+np.exp(-np.minimum(q*period/2, 700)))
    rx_pole = d.get("rx_pole_hz")
    model, draws = relaxation_model(data.center_s, data.edges_s, out["tensors"], factor=factor, rx_pole_hz=rx_pole,
                                    rx_order=d.get("rx_order", 2), sigma=out["component_std"].mean(1),
                                    component_std=out["component_std"], draws=bootstrap)
    if dc is not None:
        model = replace(model, C0=dc-model.C.sum(0))
    step = model.td(data.center_s)
    from .td_mpt import rx_pole_factor
    w = factor(model.zeta)*(rx_pole_factor(model.zeta, rx_pole, d.get("rx_order", 2)) if rx_pole else 1)
    pulsed = model.td(data.center_s, weight=w)
    amp = np.linalg.norm(step, axis=(1, 2))/np.maximum(np.linalg.norm(pulsed, axis=(1, 2)), 1e-300)
    loc = out["location"]
    spread = np.array([pack(replace(model, zeta=draws[0], C=c).td(data.center_s)) for c in draws[1]])
    std = np.maximum(spread.std(0, ddof=1), 1e-30)
    return MPTResult("TD-MPT", "td", data.center_s, step, std, frame_id,
                     {"rx_calibrated": calibration is not None or rx_pole is not None,
                      "current": "measured" if measured else "supplied coil current"},
                     prov, {"rank": out["linear"]["rank"], "condition": out["linear"]["condition"],
                            "normalized_rms": out["linear"]["normalized_rms"], "position_m": out["position_m"],
                            "position_known": out["position_known"],
                            "position_identifiable": None if loc is None else loc["identifiable"],
                            "pulse_amplification": amp, "transient": diag,
                            "relaxation_fit_residual": model.diagnostics["relative_residual"],
                            "ridge": model.diagnostics["ridge"], "chi2_per_row": model.diagnostics["chi2_per_row"],
                      "std_note": "bootstrap of gate noise through the pulse-corrected fit; model error excluded"},
                     model, dc, draws)


def from_fem(sweep, *, frame_id="object"):
    if not isinstance(sweep, FEMSweep):
        raise ValueError("FEMSweep required")
    n0 = sweep.n0
    if eigen_report(sweep.tensors)["worst_row_leakage"] <= 1e-3:
        model = fit_common_frame_fd(sweep.omega, sweep.tensors, dc_limit=n0)
    else:
        model = fit_tensor_fd(sweep.omega, sweep.tensors, dc_limit=n0)
    return MPTResult("FEM-MPT", "fd", sweep.frequency_hz, sweep.tensors, None, frame_id, {},
                     {"case_id": sweep.case_id, "parameters": sweep.parameters, "source_hashes": sweep.source_hashes,
                      "derived": list(sweep.derived), "synthetic": False},
                     {"mesh_converged": sweep.mesh_converged, "model_domain_valid": sweep.model_domain_valid,
                      "relaxation_fit_residual": model.diagnostics["relative_residual"]}, model, n0)


def from_truth(obj, frequency_hz, *, label="analytic"):
    """Reference from a closed-form tensor callable; labelled FEM-MPT is refused."""
    f = axis(frequency_hz, "frequency")
    m = obj(2*np.pi*f)
    return MPTResult("FD-MPT", "fd", f, m, np.zeros((len(f), 6)), "table", {},
                     {"source": label, "synthetic": True, "reference": True}, {})


# ---------------------------------------------------------------- conversion

def _model(result):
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
    return m.fd(w), ok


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
    for c in copies:
        if domain == "td":
            rows.append(pack(replace(result.model, zeta=z, C=c).td(ax)))
        else:
            if result.dc_limit is None:
                return None
            rows.append(pack(replace(result.model, zeta=z, C=c, C0=result.dc_limit-c.sum(0)).fd(2*np.pi*ax)))
    d = np.asarray(rows)
    if np.iscomplexobj(d):
        return np.sqrt((d.real.var(0, ddof=1)+d.imag.var(0, ddof=1))/2)
    return d.std(0, ddof=1)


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
        a, b = to_fd(result, f)[0], to_fd(ref, f)[0]
        va = np.concatenate([np.linalg.eigvalsh(a.real), np.linalg.eigvalsh(a.imag)], 1)
        vb = np.concatenate([np.linalg.eigvalsh(b.real), np.linalg.eigvalsh(b.imag)], 1)
        s = 1.0
        if allow_scale:
            s = max(float(np.sum(va*vb)/np.sum(vb*vb)), 0.0)
        rows.append({"case": ref.provenance.get("case_id"), "status": "COMPARED", "scale": s,
                     "distance": float(np.linalg.norm(va-s*vb)/np.linalg.norm(va)),
                     "reference_qualified": bool(ref.quality.get("mesh_converged") and ref.quality.get("model_domain_valid"))})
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
