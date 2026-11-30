"""Automated physics validation of all excitation methods on synthetic raw data.

What the forward model does not share with the inverse:
  object response   closed-form (coth) or FEM-interpolated M(w); the inverse uses DSRF
  coil field        multi-turn winding section, exact loops; the inverse uses filaments
  drive             voltage source through a loaded circuit; the inverse sees current
  receiver          poles, quantisation, clipping and noise on raw samples
What they share in `baseline`, on purpose: the dipole model, exact receive calibration and
RX pole, exact poses and object position. The scenarios perturb
these one at a time. `matched_model` also gives the inverse the true coil geometry and is
the inverse-crime control.

Nothing here is a hardware measurement. Numbers depend on the stated noise, coil and
object assumptions and do not rank methods in general.

  python -m prism.unified_benchmark --output-dir captures/benchmark [--quick]
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.spatial.transform import Rotation

from . import __version__
from .analytic import ClosedFormObject, sphere_relaxations, sphere_spectrum
from .chirp import ChirpDesign
from .coil_circuit import Coil, CoilPair
from .coil_models import CoilGeometry, ProbeGeometry
from .conventions import pack
from .fem_reference import interpolator, scale_sweep, upstream_validation_sweeps
from .multisine import design
from .pulse import clamped_pulse_current
from .relaxation_bounds import NONMAGNETIC, ObjectPrior, Quantity
from .simulate import Bench, Front, isotropic, perturb_poses, scan_poses
from .stepped_sine import Tone
from .unified import (DIAGONAL, PRINCIPAL, Excitation, METHODS, MPTResult, acquisition_time, combined_assessment, compare, from_fem,
                      ideal_calibration, process, rotate_result, simulate_scan, to_fd, to_fd_interval, to_td)

FS = 125e6/128
NS = 16384
POSITION = np.array([.004, -.006, -.012])
TX = CoilGeometry.rectangular_section(.028, .034, .008, turns=40)
RX = CoilGeometry.rectangular_section(.020, .024, .006, turns=60)
FORWARD = ProbeGeometry(TX, (RX,), None, (np.eye(4),))
INVERSE = ProbeGeometry(CoilGeometry.filament(TX.mean_radius_m, 40),
                        (CoilGeometry.filament(RX.mean_radius_m, 60),), None, (np.eye(4),))
PAIR = CoilPair(Coil(2., 150e-6, 100e-12), Coil(8., 400e-6, 100e-12), source_ohm=10., load_ohm=1e6, load_f=30e-12)
EXCITED = METHODS[:4]
FD_EVAL = np.geomspace(2.2e3, 1.6e4, 12)            # Hz, inside every method's band
TD_EVAL = np.geomspace(1.2e-5, 7.5e-5, 14)          # s


class Truth:
    """Reference response. TD comes from closed-form series when they exist; only the FEM
    object uses a relaxation fit of its own full-band sweep. `fem` is the rotated
    FEM-MPT result with file hashes, or None."""

    def __init__(self, fd, td, source, fem=None):
        self.fd, self._td, self.source, self.fem, self._cache = fd, td, source, fem, {}

    def __call__(self, omega):
        return self.fd(omega)

    def td(self, t):
        key = np.asarray(t).tobytes()
        if key not in self._cache:
            self._cache[key] = self._td(np.asarray(t))
        return self._cache[key]


def sphere_truth(radius, sigma):
    z, c, _ = sphere_relaxations(radius, sigma, 1.0, 1500)
    return Truth(isotropic(lambda w: sphere_spectrum(w, radius, sigma)),
                 lambda t: (c*z*np.exp(-np.minimum(t[:, None]*z, 700))).sum(1)[:, None, None]*np.eye(3),
                 "closed-form sphere")


def objects(fem_root=None):
    rot = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
    rot = rot*np.sign(np.linalg.det(rot))
    turn = Rotation.from_rotvec([.3, -.5, .6]).as_matrix()@rot
    aniso = ClosedFormObject((((.008, .0056, .0036), 2e7, rot),))
    twisted = ClosedFormObject((((.0075, .005, .003), 2e7, rot), ((.005, .0025, .0042), 2e7, turn)))
    out = {"analytic_sphere": sphere_truth(.007, 3e7),
           "synthetic_anisotropic": Truth(aniso.fd, aniso.td, "closed-form per axis"),
           "synthetic_rotating_axes": Truth(twisted.fd, twisted.td, "two closed-form parts"),
           "slow_copper_sphere": sphere_truth(.014, 5.8e7)}
    if fem_root is not None:
        sw = upstream_validation_sweeps(fem_root)
        sweep = scale_sweep(sw["OCC_dualbar"], size=8., conductivity=.125)
        fem = interpolator(sweep, hold_above=True)
        result = rotate_result(from_fem(sweep), rot, "table")
        out["fem_dualbar"] = Truth(lambda w: rot@fem(w)@rot.T, result.model.td,
                                   "MPT-Calculator sweep, scaled and rotated, last row held above 2 MHz", result)
    return out


# Enclosing radius (m) and conductivity (S/m) an operator could state for each object. The
# closed-form per-axis objects are not bodies; their radii enclose the slowest axis and the
# total amplitude, which is what the bound needs.
STATED = {"analytic_sphere": (.007, 3e7), "synthetic_anisotropic": (.008, 2e7), "synthetic_rotating_axes": (.0092, 2e7),
          "slow_copper_sphere": (.014, 5.8e7), "fem_dualbar": (.00985, 1.25e7)}


def object_prior(name, *, size_scale=1.0, conductivity=True, conductivity_scale=1.0):
    """Prior with 5 percent size and 10 percent conductivity uncertainty, nonmagnetic."""
    a, s = STATED[name]
    return ObjectPrior(Quantity.around(a*size_scale, .05, "calliper, synthetic"), NONMAGNETIC,
                       Quantity.around(s*conductivity_scale, .10, "eddy-current meter, synthetic") if conductivity else None,
                       shape=name)


def pulse_current(width_s=200e-6, drive_v=1.25):
    return clamped_pulse_current(width_s=width_s, drive_v=drive_v, resistance_ohm=2.5, inductance_h=150e-6,
                                 clamp_v=100.)[0]


def excitation(method, *, amplitude=1.0, pulse_width_s=200e-6):
    """Designs that take about 0.2 s per record for every method."""
    targets = np.geomspace(2e3, 9e4, 10)
    if method == "FD-MPT":
        f0 = FS/4096
        cycles = np.unique(np.round(targets/f0).astype(int))
        return Excitation("FD-MPT", [Tone(int(c), 4096, FS, amplitude) for c in cycles]), 5
    if method == "MS-MPT":
        return Excitation("MS-MPT", design(targets, sample_rate_hz=FS, samples=NS, peak_v=amplitude, seed=1)), 12
    if method == "CH-MPT":
        return Excitation("CH-MPT", ChirpDesign(800., 1.1e5, .0155, NS, FS, amplitude), targets), 12
    return Excitation("TD-MPT", {"current": pulse_current(pulse_width_s, 1.25*amplitude), "half_samples": 2048,
                                 "gates": (8e-6, 5e-4, 18), "holdoff_s": 3e-6, "rx_pole_hz": 4e5}), 96


TD_RX_COIL = CoilPair(Coil(2., 150e-6, 100e-12), Coil(8., 400e-6, 100e-12), load_ohm=877., load_f=30e-12)


def make_bench(method, *, noise=5e-9, rx_bandwidth=4e5, gain_error=1.0, skew=0.0, clock_ppm=0.0, corner=0.0,
               td_rx_coil=False):
    td = method == "TD-MPT"
    fr = Front(sample_rate_hz=125e6/64 if td else FS, rx_bandwidth_hz=rx_bandwidth, rx_gain=20. if td else 50.,
               noise_v_per_rthz=noise, noise_corner_hz=corner, current_noise_a=1e-6, gain_error=gain_error,
               channel_skew_s=skew, clock_ppm=clock_ppm, oversample=8 if td or clock_ppm else 2)
    return Bench(FORWARD, fr, (TD_RX_COIL if td_rx_coil else None) if td else PAIR, (3e-7,))


def energy_j(scan, resistance=2.0):
    """Coil copper loss of the sample records, averaged per pose."""
    total = 0.0
    for c in scan:
        for r in (c.sample if isinstance(c.sample, list) else [c.sample]):
            total += np.sum(r.current_a**2)/r.sample_rate_hz*resistance
    return float(total/len(scan))


SCENARIOS = {
    "baseline": {},
    "matched_model": {"inverse": "forward"},
    "noise_x10": {"bench": {"noise": 5e-8}},
    "low_frequency_noise": {"bench": {"corner": 5e3}},
    "phase_error_2deg": {"bench": {"gain_error": np.exp(1j*np.radians(2))}},
    "channel_skew_200ns": {"bench": {"skew": 2e-7}},
    "calibration_gain_3pct": {"bench": {"gain_error": 1.03}},
    "assumed_position_off_2mm": {"position_offset": (.002, 0, 0)},
    "unknown_position": {"unknown_position": True},
    "pose_error_1mm_0p3deg": {"pose_error": (.001, .3)},
    "pose_error_3mm_0p5deg": {"pose_error": (.003, .5)},
    "coil_bandwidth_150khz_uncalibrated": {"bench": {"rx_bandwidth": 1.5e5}, "calibrate_as": 4e5},
    "clock_error_100ppm": {"bench": {"clock_ppm": 100.}},
    "extended_object_6mm": {"extended": .006},
    "pulse_width_25us": {"pulse_width_s": 25e-6, "only": "TD-MPT"},
    "pulse_width_100us": {"pulse_width_s": 100e-6, "only": "TD-MPT"},
    "pulse_width_400us": {"pulse_width_s": 400e-6, "only": "TD-MPT"},
    "pulse_width_uncorrected": {"uncorrected": True, "only": "TD-MPT"},
    "td_object_prior": {"prior": {}, "only": "TD-MPT"},
    "td_object_prior_matched_model": {"prior": {}, "inverse": "forward", "only": "TD-MPT"},
    "td_prior_size_only": {"prior": {"conductivity": False}, "only": "TD-MPT"},
    "td_prior_half_size": {"prior": {"size_scale": .5}, "only": "TD-MPT"},
    "td_prior_conductivity_third": {"prior": {"conductivity_scale": .35}, "only": "TD-MPT"},
    "td_unmodelled_rx_coil": {"bench": {"td_rx_coil": True}, "only": "TD-MPT"},
    "rank_deficient_line_scan": {"poses": "line", "expect": "refusal"},
}


def scenario_poses(name, n, seed):
    if name == "line":
        p = np.tile(np.eye(4), (n, 1, 1))
        p[:, 0, 3] = np.linspace(-.04, .04, n)
        p[:, 2, 3] = .035
        return p
    return scan_poses(n, seed=100+seed)


def run_case(method, obj, scenario, *, seed=0, n_poses=14, amplitude=1.0, name="synthetic_anisotropic"):
    """One simulated measurement. Returns metrics or {"refused": reason}."""
    cfg = SCENARIOS[scenario]
    ex, periods = excitation(method, amplitude=amplitude, pulse_width_s=cfg.get("pulse_width_s", 200e-6))
    bench = make_bench(method, **cfg.get("bench", {}))
    poses = scenario_poses(cfg.get("poses", "scan"), n_poses, seed)
    rng = np.random.default_rng(1000+seed)
    true = None
    if "pose_error" in cfg:
        true = perturb_poses(poses, position_std_m=cfg["pose_error"][0], angle_std_deg=cfg["pose_error"][1], rng=rng)
    r_obj = POSITION
    if "extended" in cfg:
        d = cfg["extended"]/2
        r_obj = POSITION+d*np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.]])
    scan = simulate_scan(bench, ex, obj, r_obj, poses, periods=periods, seed=seed, true_poses=true)
    probe = FORWARD if cfg.get("inverse") == "forward" else INVERSE
    cal = None
    if method != "TD-MPT":
        f = [t.frequency_hz for t in ex.design] if method == "FD-MPT" else (
            ex.design.frequency_hz if method == "MS-MPT" else ex.analysis_hz)
        known = replace(bench, front=replace(bench.front, gain_error=1.0,
                                             rx_bandwidth_hz=cfg.get("calibrate_as", bench.front.rx_bandwidth_hz)))
        cal = ideal_calibration(known, f)
    else:
        # The inverse takes the pulse from the recorded current channel.
        d = dict(ex.design, current="measured", rx_pole_hz=cfg.get("calibrate_as", bench.front.rx_bandwidth_hz))
        if cfg.get("uncorrected"):
            # What a user gets by treating the pulse as an ideal step-off.
            d["current"] = pulse_current(5e-3, 1.25*amplitude)
        ex = Excitation("TD-MPT", d)
    kw = {"position_m": POSITION+np.array(cfg.get("position_offset", (0, 0, 0)))}
    if cfg.get("unknown_position"):
        kw = {"bounds": ((-.03, -.03, -.05), (.03, .03, .005))}
    if "prior" in cfg:
        kw["object_prior"] = object_prior(name, **cfg["prior"])
    t0 = time.perf_counter()
    try:
        r = process(scan, ex, probe, calibration=cal, dc_limit=0, saturation_v=.99, max_condition=500., **kw)
    except ValueError as exc:
        return {"refused": str(exc)}
    compute = time.perf_counter()-t0
    out = {"condition": float(np.max(np.asarray(r.quality["condition"], float))),
           "acquisition_s": acquisition_time(ex, periods, sample_rate_hz=bench.front.sample_rate_hz),
           "compute_s": compute, "energy_j": energy_j(scan)}
    own = compare(r, reference(obj, r.domain, r.axis), domain=r.domain, identified_only=False)
    out["native_tensor_error"] = own["median_relative_tensor_error"]
    out["native_eigen_nrmse_pct"] = float(np.max(own["eigenvalue_nrmse_percent"]))
    refused = []
    for tag, ax in (("fd", FD_EVAL), ("td", TD_EVAL)):
        try:
            c = compare(resample(r, tag, ax), reference(obj, tag, ax), domain=tag)
        except ValueError as exc:
            # Conversion refused: band lost, decay incomplete, or model misfit.
            refused.append(f"{tag}: {exc}")
            continue
        out[f"{tag}_tensor_error"] = c["median_relative_tensor_error"]
        out[f"{tag}_eigen_nrmse_pct"] = float(np.max(c["eigenvalue_nrmse_percent"]))
    out["conversion_refused"] = refused
    out.update(identifiability(r, obj))
    if r.domain == "td":
        from .unified import imaginary_from_decay
        ref = obj(2*np.pi*FD_EVAL)
        try:
            im, _, ok = imaginary_from_decay(r, FD_EVAL)
        except ValueError:
            ok = np.zeros(1, bool)
        if ok.all():
            out["fd_imag_error"] = float(np.median(np.linalg.norm(im-ref.imag, axis=(1, 2))
                                                   / np.linalg.norm(ref, axis=(1, 2))))
    if "normalized_error_rms" in own:
        out["error_over_stated_std"] = own["normalized_error_rms"]
    norm = np.linalg.norm(r.tensors, axis=(1, 2))
    out["stated_relative_std"] = float(np.median(np.linalg.norm(r.component_std, axis=1)/norm))
    if cfg.get("unknown_position"):
        out["position_error_mm"] = float(1e3*np.linalg.norm(r.quality["position_m"]-POSITION))
        out["position_identifiable"] = bool(r.quality["position_identifiable"])
    reasons = sorted({x for e in r.quality.get("signal_evidence", []) for x in e["reasons"]})
    out["signal_warnings"] = reasons
    out["max_normalized_rms"] = float(np.max([x for x in np.atleast_1d(np.asarray(
        r.quality["normalized_rms"], float))]))
    if not any(x.startswith("fd") for x in refused):
        out["tensor_fd"] = to_vector(r)
    return out


def identifiability(r, obj):
    """What the result claims, and whether the truth lies inside its intervals."""
    q = r.quality.get("identifiability")
    if q is None:
        return {}
    rg = q["ranges"]
    w = 2*np.pi*FD_EVAL[::4]
    iv, ref = to_fd_interval(r, FD_EVAL[::4]), obj(w)
    inside, width = [], []
    for i, k in enumerate(DIAGONAL):
        c, v = iv[k]["real"], ref[:, i, i].real
        inside += list((c.low <= v) & (v <= c.high))
        width += list(c.half_width/np.abs(ref[:, i, i]))
    extra = {}
    if r.domain == "td":
        try:
            m, ok = to_fd(r, FD_EVAL)
            full = obj(2*np.pi*FD_EVAL)
            extra["identified_fd_fraction"] = float(ok.mean())
            if ok.any():
                extra["identified_fd_error"] = float(np.median(
                    (np.linalg.norm(m-full, axis=(1, 2))/np.linalg.norm(full, axis=(1, 2)))[ok]))
        except ValueError:
            extra["identified_fd_fraction"] = 0.0
    if r.domain == "td":
        t = r.axis
        _, known = to_td(r, t)
        extra["identified_decay_fraction"] = float(known.mean())
        if known.any():
            m = obj.td(t)
            e = np.linalg.norm(r.tensors-m, axis=(1, 2))/np.linalg.norm(m, axis=(1, 2))
            extra["identified_decay_error"] = float(np.median(e[known]))
    return {**extra, "absolute_status": q["status"].get("absolute"), "prior_contradicted": bool((q["tests"].get("prior") or {}).get("contradicted")),
            "observable_low_rad_s": None if rg["observable"] is None else rg["observable"][0],
            "unobservable_slow": rg["unobservable_slow"], "interval_covers_truth": float(np.mean(inside)),
            "interval_relative_half_width": float(np.median(width)) if np.isfinite(width).all() else None}


def low_frequency_design(tones=6, lo=110., hi=1800.):
    """Multisine below the pulse window; a slower clock keeps the tones distinct."""
    return Excitation("MS-MPT", design(np.geomspace(lo, hi, tones), sample_rate_hz=FS/8, samples=NS, peak_v=1.0, seed=2)), 4


def followup_case(obj, name, *, seed=0, n_poses=14):
    """Pulse scan plus the recommended low-frequency multisine, fitted jointly."""
    ex, periods = excitation("TD-MPT")
    poses = scan_poses(n_poses, seed=100+seed)
    td = process(simulate_scan(make_bench("TD-MPT"), ex, obj, POSITION, poses, periods=periods, seed=seed),
                 Excitation("TD-MPT", dict(ex.design, current="measured")), FORWARD, position_m=POSITION, dc_limit=0,
                 saturation_v=.99, object_prior=object_prior(name))
    ex2, per2 = low_frequency_design()
    b = make_bench("MS-MPT")
    b = replace(b, front=replace(b.front, sample_rate_hz=FS/8))
    ms = process(simulate_scan(b, ex2, obj, POSITION, poses, periods=per2, seed=seed+1), ex2, FORWARD, position_m=POSITION,
                 calibration=ideal_calibration(b, ex2.design.frequency_hz), saturation_v=.99)
    out = {"recommended": [x["kind"] for x in td.quality["identifiability"]["recommendations"]],
           "pulse_only_absolute": td.quality["absolute_identified"],
           "pulse_only_slow_range": td.quality["identifiability"]["ranges"]["unobservable_slow"]}
    w = np.geomspace(2*np.pi*150, 2*np.pi*1.6e4, 9)
    for tag, prior in (("joint_no_prior", None), ("joint_with_prior", object_prior(name))):
        a, _ = combined_assessment([td, ms], object_prior=prior, omega=w)
        ref = obj(w)
        cov, err = [], []
        u = np.asarray(max((td, ms), key=lambda r: np.median(np.linalg.norm(r.raw.tensors, axis=(1, 2))
                                                             / np.linalg.norm(r.raw.std, axis=1)))
                       .quality["identifiability"]["frame"])
        for i, k in enumerate(PRINCIPAL):
            c, v = a.curves[k]["real"], np.einsum("a,kab,b->k", u[:, i], ref, u[:, i])
            cov += list((c.low <= v.real) & (v.real <= c.high))
            err += list(np.abs(c.best-v.real)/np.abs(v))
        out[tag] = {"status": a.status.get("absolute"), "band_rad_s": a.bands.get("absolute"),
                    "consistent": not a.tests["consistency"]["inconsistent"],
                    "observable_rad_s": a.ranges.observable, "unobservable_slow": a.ranges.unobservable_slow,
                    "median_real_error": float(np.median(err)), "interval_covers_truth": float(np.mean(cov))}
    return out


def to_vector(r):
    m = pack(to_fd(r, FD_EVAL)[0])
    return np.concatenate([m.real.ravel(), m.imag.ravel()])


def reference(obj, domain, ax):
    m = obj(2*np.pi*ax) if domain == "fd" else obj.td(ax)
    return MPTResult("REF-MPT", domain, ax, m, None, "table",
                     provenance={"reference": True, "source": obj.source, "synthetic": True})


def resample(r, domain, ax):
    """Re-express a result on the evaluation axis through its own relaxation model.

    For evaluation only: a decay is evaluated wherever the band reaches, also where it is
    conditional. What a result claims as identified is reported by `identifiability`.
    """
    m, ok = to_fd(r, ax) if domain == "fd" else to_td(r, ax)
    lo, hi = r.band
    if domain == "td":
        ok = (ax >= 1/hi*(1-1e-9)) & (ax <= 1/lo*(1+1e-9))
    if not ok.all():
        band = r.quality.get("absolute_band_rad_s") if domain == "fd" and r.domain == "td" else None
        raise ValueError(f"evaluation axis outside the supported band {lo:.4g} to {hi:.4g} rad/s"
                         + ("" if band is None else f" (identified {band[0]:.4g} to {band[1]:.4g})"))
    return MPTResult("REF-MPT", domain, ax, m, None, r.frame_id, model=r.model, dc_limit=r.dc_limit,
                     provenance={"synthetic": True, "resampled_from": r.method})


def repeatability(rows):
    """RMS spread of the reconstructed spectrum over seeds, relative to its mean norm."""
    v = np.array([r["tensor_fd"] for r in rows if "tensor_fd" in r])
    if len(v) < 2:
        return None
    mean = v.mean(0)
    return float(np.sqrt(np.mean(np.sum((v-mean)**2, axis=1))*len(v)/(len(v)-1))/np.linalg.norm(mean))


RESIDUAL_LIMIT = 2.0        # same limit as the sufficiency gate

NUMERIC = ("fd_tensor_error", "td_tensor_error", "native_tensor_error", "fd_eigen_nrmse_pct", "td_eigen_nrmse_pct",
           "native_eigen_nrmse_pct", "condition", "stated_relative_std", "error_over_stated_std", "acquisition_s",
           "compute_s", "energy_j", "position_error_mm", "max_normalized_rms",
           "fd_imag_error", "interval_covers_truth", "interval_relative_half_width", "observable_low_rad_s",
           "identified_fd_fraction", "identified_fd_error", "identified_decay_fraction", "identified_decay_error")


def summarise(rows):
    ok = [r for r in rows if "refused" not in r]
    out = {"runs": len(rows), "refused": len(rows)-len(ok),
           "refusal_reasons": sorted({r["refused"] for r in rows if "refused" in r})}
    out["residual_flagged"] = int(sum(r["max_normalized_rms"] > RESIDUAL_LIMIT for r in ok))
    for k in NUMERIC:
        v = [r[k] for r in ok if r.get(k) is not None]
        if v:
            out[k] = float(np.median(v))
    st = [r["absolute_status"] for r in ok if "absolute_status" in r]
    if st:
        out["absolute_status"] = {k: st.count(k) for k in sorted(set(filter(None, st)))}
        out["prior_contradicted"] = int(sum(r["prior_contradicted"] for r in ok if "absolute_status" in r))
    out["signal_warnings"] = sorted({w for r in ok for w in r["signal_warnings"]})
    out["conversion_refused"] = int(sum(bool(r["conversion_refused"]) for r in ok))
    out["conversion_reasons"] = sorted({w for r in ok for w in r["conversion_refused"]})
    if any("position_identifiable" in r for r in ok):
        out["position_identifiable_runs"] = int(sum(r.get("position_identifiable", False) for r in ok))
    rep = repeatability(ok)
    if rep is not None:
        out["repeatability"] = rep
    return out


def matched_energy(obj, *, seeds, n_poses, target_j):
    """Same poses, time and evaluation band; drive scaled so copper loss matches."""
    out = {}
    for m in EXCITED:
        e = run_case(m, obj, "baseline", seed=0, n_poses=4)
        if "refused" in e:
            e = run_case(m, obj, "baseline", seed=0, n_poses=n_poses)
        scale = float(np.sqrt(target_j/e["energy_j"]))
        rows = [run_case(m, obj, "baseline", seed=s, n_poses=n_poses, amplitude=scale) for s in seeds]
        out[m] = dict(summarise(rows), drive_scale=scale)
    return out


def classification(*, per_class=8, n_poses=10, noise=5e-9, seed=0):
    """Synthetic spheres of unknown size; leave-one-specimen-out on material.

    Features come from each method's own reconstruction. Evaluates the pipeline, not
    real alloys.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import LeaveOneOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    specimens = []
    for name, sigma in (("aluminium", 35e6), ("brass", 15e6), ("copper", 58e6)):
        for _ in range(per_class):
            specimens.append((name, rng.uniform(.005, .008), sigma*rng.uniform(.92, 1.08)))
    labels = np.array([s[0] for s in specimens])
    out = {}
    for m in EXCITED:
        x, dropped = [], 0
        for k, (_, a, s) in enumerate(specimens):
            r = run_case_features(m, sphere_truth(a, s), seed=k, n_poses=n_poses,
                                  noise=noise)
            if r is None:
                dropped += 1
                r = np.full(len(TD_EVAL) if m == "TD-MPT" else 2*len(FD_EVAL), np.nan)
            x.append(r)
        x = np.asarray(x)
        good = np.isfinite(x).all(1)
        classes = sorted(set(labels))
        if len(set(labels[good])) < len(classes) or min(np.sum(labels[good] == c) for c in classes) < 2:
            # Nothing to classify: the method refused the conversion for these specimens.
            out[m] = {"balanced_accuracy": None, "macro_f1": None, "confusion": None, "classes": classes,
                      "specimens": len(labels), "dropped": dropped}
            continue
        pred = np.empty(len(labels), dtype=labels.dtype)
        pred[:] = "refused"
        for tr, te in LeaveOneOut().split(x[good]):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=100.))
            model.fit(x[good][tr], labels[good][tr])
            idx = np.flatnonzero(good)[te]
            pred[idx] = model.predict(x[good][te])
        out[m] = {"balanced_accuracy": float(balanced_accuracy_score(labels[good], pred[good])),
                  "macro_f1": float(f1_score(labels[good], pred[good], average="macro")),
                  "confusion": confusion_matrix(labels[good], pred[good], labels=classes).tolist(),
                  "classes": classes, "specimens": len(labels), "dropped": dropped}
    return {"split": "leave one specimen out; size is a hidden nuisance", "synthetic": True, "methods": out}


def run_case_features(method, obj, *, seed, n_poses, noise):
    """Log features of the isotropic part: spectrum for the FD family, decay for TD-MPT.

    The pulse method is judged on what it measures. Its absolute spectrum is often
    refused, and that refusal says nothing about its ability to separate materials.
    """
    ex, periods = excitation(method)
    bench = make_bench(method, noise=noise)
    scan = simulate_scan(bench, ex, obj, POSITION, scan_poses(n_poses, seed=500+seed), periods=periods, seed=seed)
    cal = None
    if method != "TD-MPT":
        f = [t.frequency_hz for t in ex.design] if method == "FD-MPT" else (
            ex.design.frequency_hz if method == "MS-MPT" else ex.analysis_hz)
        cal = ideal_calibration(bench, f)
    try:
        r = process(scan, ex, INVERSE, calibration=cal, dc_limit=0, saturation_v=.99, position_m=POSITION,
                    identifiability=False)
        if method == "TD-MPT":
            # A feature may be a conditional value; nothing is reported from it.
            m, _ = to_td(r, TD_EVAL)
            if TD_EVAL[0] < 1/r.band[1] or TD_EVAL[-1] > 1/r.band[0]:
                return None
            return np.log(np.maximum(np.trace(m, axis1=1, axis2=2)/3, 1e-9))
        m, ok = to_fd(r, FD_EVAL)
        if not ok.all():
            return None
        m = np.trace(m, axis1=1, axis2=2)/3
    except ValueError:
        return None
    return np.concatenate([np.log(np.maximum(-m.real, 1e-12)), np.log(np.maximum(-m.imag, 1e-12))])


# ---------------------------------------------------------------- report

def run(*, quick=False, fem_root=None, progress=lambda m: print(m, flush=True)):
    seeds = (0, 1) if quick else (0, 1, 2, 3)
    n = 14
    objs = objects(fem_root)
    if quick:
        objs = {k: v for k, v in objs.items() if k in {"synthetic_anisotropic", "slow_copper_sphere"}}
    scen = ["baseline", "matched_model", "noise_x10", "phase_error_2deg", "unknown_position", "pulse_width_uncorrected",
            "td_object_prior", "td_object_prior_matched_model", "td_prior_half_size", "rank_deficient_line_scan"] if quick else list(SCENARIOS)
    t0 = time.time()
    table = {}
    for oname, obj in objs.items():
        table[oname] = {}
        names = scen if oname == "synthetic_anisotropic" else [
            s for s in ("baseline", "td_object_prior") + (() if quick else ("matched_model", "td_object_prior_matched_model"))
            if s in scen]
        for s in names:
            table[oname][s] = {}
            for m in EXCITED:
                if SCENARIOS[s].get("only", m) != m:
                    continue
                table[oname][s][m] = summarise([run_case(m, obj, s, seed=q, n_poses=n, name=oname) for q in seeds])
        progress(f"{oname}: {time.time()-t0:.0f} s")
    main_obj = objs["synthetic_anisotropic"]
    out = {"schema_version": "1.0", "prism_version": __version__, "synthetic_only": True,
           "physical_accuracy_validated": False, "quick": quick, "seeds": list(seeds), "poses": n,
           "environment": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine()},
           "evaluation": {"fd_hz": [FD_EVAL[0], FD_EVAL[-1]], "td_s": [TD_EVAL[0], TD_EVAL[-1]]},
           "assumptions": {"noise_v_per_rthz": 5e-9, "drive_peak_v": 1.0, "pulse_drive_v": 1.25,
                           "position_m": POSITION.tolist(), "time_per_record_s": 0.2},
           "scenarios": table}
    out["followup"] = [followup_case(objs["slow_copper_sphere"], "slow_copper_sphere", seed=q, n_poses=n)
                       for q in seeds[:1 if quick else None]]
    progress(f"follow-up: {time.time()-t0:.0f} s")
    out["matched_time_and_energy"] = matched_energy(main_obj, seeds=seeds, n_poses=n, target_j=2e-4)
    progress(f"matched energy: {time.time()-t0:.0f} s")
    try:
        out["classification"] = classification(per_class=3 if quick else 10, n_poses=8 if quick else 10)
        if not quick:
            out["classification_noise_x20"] = classification(per_class=10, n_poses=10, noise=1e-7)
    except ImportError:
        out["classification"] = {"skipped": "scikit-learn not installed"}
    progress(f"classification: {time.time()-t0:.0f} s")
    out["gates"] = gates(out)
    out["benchmark_wall_s"] = time.time()-t0
    return out


def gates(out):
    """Software acceptance gates on the benchmark itself, not on hardware."""
    rows = out["scenarios"]["synthetic_anisotropic"]
    g = {}
    for m in EXCITED:
        # The pulse case has less signal at equal time; its limit is wider, and its
        # stated uncertainty must explain the error.
        limit = .08 if m == "TD-MPT" else .05
        g[f"baseline_{m}_tensor_error_below_{int(100*limit)}pct"] = (
            rows["baseline"][m].get("native_tensor_error", 1) < limit)
        line = rows["rank_deficient_line_scan"][m]
        g[f"line_scan_{m}_refused"] = line["refused"] == line["runs"]
        g[f"noise_{m}_increases_error"] = (rows["noise_x10"][m].get("native_tensor_error", 1)
                                           > rows["baseline"][m]["native_tensor_error"])
    g["matched_model_uncertainty_is_not_understated"] = all(
        rows["matched_model"][m].get("error_over_stated_std", 9) < 1.6 for m in EXCITED)
    g["uncorrected_pulse_is_worse"] = (rows["pulse_width_uncorrected"]["TD-MPT"]["native_tensor_error"]
                                       > 3*rows["baseline"]["TD-MPT"]["native_tensor_error"])
    if "slow_copper_sphere" in out["scenarios"]:
        slow = out["scenarios"]["slow_copper_sphere"]["baseline"]
        ran = slow["TD-MPT"]["runs"]-slow["TD-MPT"]["refused"]
        g["slow_object_td_absolute_spectrum_refused"] = (
            ran > 0 and slow["TD-MPT"]["conversion_refused"] == ran
            and all(x.startswith("fd: ") for x in slow["TD-MPT"]["conversion_reasons"]))
        g["slow_object_fd_to_td_is_accurate"] = all(slow[m].get("td_tensor_error", 1) < .05
                                                    for m in ("FD-MPT", "MS-MPT", "CH-MPT"))
    g["pulse_without_prior_reports_no_absolute_spectrum"] = all(
        scen["baseline"]["TD-MPT"].get("identified_fd_fraction", 1) == 0 for scen in out["scenarios"].values())
    with_prior = rows["td_object_prior_matched_model"]["TD-MPT"]
    g["pulse_with_prior_identified_part_below_8pct"] = (with_prior.get("identified_fd_fraction", 0) >= .5
                                                        and with_prior.get("identified_fd_error", 1) < .08)
    g["pulse_with_prior_interval_covers_truth"] = with_prior.get("interval_covers_truth", 0) >= .8
    wrong = rows["td_prior_half_size"]["TD-MPT"]
    g["wrong_prior_is_contradicted_and_refused"] = (wrong.get("prior_contradicted") == wrong["runs"]
                                                    and wrong.get("identified_fd_fraction", 1) == 0)
    if "slow_copper_sphere" in out["scenarios"]:
        g["slow_object_with_prior_still_refused"] = (
            out["scenarios"]["slow_copper_sphere"]["td_object_prior"]["TD-MPT"].get("identified_fd_fraction", 1) == 0)
    g["low_frequency_followup_resolves_slow_object"] = all(
        not x["pulse_only_absolute"] and "low_frequency_multisine" in x["recommended"]
        and x["joint_no_prior"]["band_rad_s"] is not None and x["joint_no_prior"]["median_real_error"] < .03
        for x in out["followup"])
    g["phase_error_hurts_fd_family"] = all(rows["phase_error_2deg"][m]["native_tensor_error"]
                                           > rows["baseline"][m]["native_tensor_error"] for m in EXCITED[:1]+EXCITED[2:])
    return {k: bool(v) for k, v in g.items()}


def _fmt(v, pct=False):
    if v is None:
        return "–"
    return f"{100*v:.2f}" if pct else f"{v:.3g}"


def markdown(out):
    """Human-readable report. Every table states that the data are synthetic."""
    lines = ["# Unified physics benchmark", "",
             "Synthetic raw data only. No hardware was used and no physical accuracy is claimed.", "",
             f"PRISM {out['prism_version']}, {len(out['seeds'])} seeds, {out['poses']} poses per scan, "
             f"{out['assumptions']['time_per_record_s']} s excitation per record, "
             f"noise {out['assumptions']['noise_v_per_rthz']:.0e} V/rtHz at the RX coil.", "",
             "Error columns are medians over seeds. `FD %` and `TD %` are relative tensor errors on axes supported by "
             f"all methods ({out['evaluation']['fd_hz'][0]:.0f}-{out['evaluation']['fd_hz'][1]:.0f} Hz and "
             f"{out['evaluation']['td_s'][0]*1e6:.0f}-{out['evaluation']['td_s'][1]*1e6:.0f} us). "
             "`NRMSE %` is the worst principal value on the method's own axis. "
             "`err/std` compares the true error with the stated noise-only uncertainty; above 1 the remaining error is "
             "systematic (field model, pose, calibration). `residual gate tripped` means the fit residual alone already "
             "blocks the green indicator.", ""]
    for oname, scen in out["scenarios"].items():
        lines += [f"## Object: {oname}", ""]
        for s, rows in scen.items():
            lines += [f"### {s}", "", "| Method | FD % | TD % | native % | NRMSE % | err/std | condition | repeatability % "
                      "| acquisition s | compute s | energy J | refused | notes |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for m, r in rows.items():
                note = ", ".join(r["signal_warnings"])
                if r.get("residual_flagged"):
                    note = (note+"; " if note else "")+f"residual gate tripped {r['residual_flagged']}/{r['runs']}"
                if r.get("conversion_refused"):
                    note = (note+"; " if note else "")+(f"conversion refused {r['conversion_refused']}/{r['runs']} "
                                                        f"({r['conversion_reasons'][0][:70]})")
                if "fd_imag_error" in r:
                    note = (note+"; " if note else "")+f"Im-only FD error {100*r['fd_imag_error']:.2f} %"
                if r.get("absolute_status") and m == "TD-MPT":
                    note = (note+"; " if note else "")+"absolute spectrum " + ", ".join(
                        f"{k.replace('_', ' ')} {n}/{r['runs']}" for k, n in r["absolute_status"].items())
                    if r.get("identified_fd_error") is not None:
                        note += (f", identified part of the band {100*r['identified_fd_fraction']:.0f} %, error there "
                                 f"{100*r['identified_fd_error']:.2f} %")
                    if r.get("prior_contradicted"):
                        note += f", prior contradicted {r['prior_contradicted']}/{r['runs']}"
                    if r.get("interval_relative_half_width") is not None:
                        note += (f", Re interval ±{100*r['interval_relative_half_width']:.1f} % covers truth "
                                 f"{100*r['interval_covers_truth']:.0f} %")
                if "position_error_mm" in r:
                    note = (note+"; " if note else "")+(f"position error {r['position_error_mm']:.2f} mm, "
                                                        f"identifiable {r['position_identifiable_runs']}/{r['runs']}")
                if r["refused"] and r["refusal_reasons"]:
                    note = r["refusal_reasons"][0][:60]
                lines.append("| "+" | ".join([m, _fmt(r.get("fd_tensor_error"), True), _fmt(r.get("td_tensor_error"), True),
                             _fmt(r.get("native_tensor_error"), True), _fmt(r.get("native_eigen_nrmse_pct")),
                             _fmt(r.get("error_over_stated_std")), _fmt(r.get("condition")),
                             _fmt(r.get("repeatability"), True), _fmt(r.get("acquisition_s")), _fmt(r.get("compute_s")),
                             _fmt(r.get("energy_j")), f"{r['refused']}/{r['runs']}", note])+" |")
            lines.append("")
    lines += ["## Identifiability: follow-up measurement", "", "Slow copper sphere (slowest rate "
              "below the pulse window). Pulse alone, then pulse and a low-frequency multisine fitted jointly. Ranges in "
              "rad/s. `covers` is the fraction of true Re values inside the interval; it can fall below 95 % where pose and "
              "field errors, which the intervals exclude, are larger than noise.", "",
              "| Seed | pulse alone, possible but unobservable | joint, prior | status | band | observable | Re error % | covers % |",
              "|---|---|---|---|---|---|---|---|"]
    for q, x in enumerate(out.get("followup", [])):
        for tag in ("joint_no_prior", "joint_with_prior"):
            j = x[tag]
            span = lambda v: "none" if v is None else " to ".join(_fmt(i) if i is not None and np.isfinite(i) else "inf" for i in v)     # noqa: E731
            lines.append(f"| {q} | {span(x['pulse_only_slow_range'])} | {'stated' if 'with' in tag else 'none'} | "
                         f"{(j['status'] or '–').replace('_', ' ')} | {span(j['band_rad_s'])} | {span(j['observable_rad_s'])} | "
                         f"{_fmt(j['median_real_error'], True)} | {100*j['interval_covers_truth']:.0f} |")
    lines.append("")
    lines += ["## Matched time and matched copper loss", "", "Drive scaled so that every method dissipates the same energy "
              "in the coil per pose. Geometry, poses and evaluation band are identical.", "",
              "| Method | drive scale | FD % | TD % | NRMSE % | energy J | acquisition s |", "|---|---|---|---|---|---|---|"]
    for m, r in out["matched_time_and_energy"].items():
        lines.append(f"| {m} | {r['drive_scale']:.3g} | {_fmt(r.get('fd_tensor_error'), True)} | "
                     f"{_fmt(r.get('td_tensor_error'), True)} | {_fmt(r.get('native_eigen_nrmse_pct'))} | "
                     f"{_fmt(r.get('energy_j'))} | {_fmt(r.get('acquisition_s'))} |")
    for key in ("classification", "classification_noise_x20"):
        c = out.get(key)
        if not c or "methods" not in c:
            continue
        lines += ["", f"## Material classification ({key})", "", f"Synthetic spheres. {c['split']}. FD family: spectrum features; TD-MPT: "
                  "decay features. `dropped` counts refused specimens; accuracy is over the rest.", "",
                  "| Method | balanced accuracy | macro F1 | specimens | dropped |", "|---|---|---|---|---|"]
        for m, r in c["methods"].items():
            lines.append(f"| {m} | {_fmt(r['balanced_accuracy'])} | {_fmt(r['macro_f1'])} | {r['specimens']} | {r['dropped']} |")
    if "optimiser" in out:
        o = out["optimiser"]
        lines += ["", "## Waveform optimiser at matched evaluations", "",
                  f"{o['budget']} utility evaluations, {len(o['seeds'])} seeds. Scope: {o['evidence_scope']}.", "",
                  "| Method | mean utility | std | min | max | compute s |", "|---|---|---|---|---|---|"]
        for m, r in o["summary"].items():
            lines.append(f"| {m} | {r['mean']:.3f} | {r['std']:.3f} | {r['min']:.3f} | {r['max']:.3f} | "
                         f"{np.mean(o['compute_s'][m]):.2f} |")
        lines += ["", f"Bayesian optimisation beat random search in {o['bo_wins_vs_random']}/{len(o['seeds'])} seeds and the "
                  f"deterministic baseline in {o['bo_wins_vs_baseline']}/{len(o['seeds'])} seeds."]
    if "optimiser_identifiability" in out:
        o = out["optimiser_identifiability"]
        lines += ["", "## Pulse design with and without an object prior", "", f"14 mm copper sphere. Scope: {o['scope']}. "
                  "`half width` is the relative half width of Re M for the slowest object the prior allows.", "",
                  "| Design | width ms | samples | half width % | possible but unobservable rad/s | status | s per pose |",
                  "|---|---|---|---|---|---|---|"]
        for tag in ("without_prior", "with_prior"):
            r = o[tag]
            sl = r["unobservable_slow_rad_s"]
            lines.append(f"| {tag.replace('_', ' ')} | {1e3*r['params']['width_s']:.3g} | {r['params']['samples']:.0f} | "
                         f"{100*r['predicted_half_width']:.1f} | {'none' if sl is None else ' to '.join(_fmt(v) for v in sl)} | "
                         f"{(r['status'] or '–').replace('_', ' ')} | {r['time_s_per_pose']:.2g} |")
    base = out["scenarios"]["synthetic_anisotropic"]["baseline"] if "synthetic_anisotropic" in out["scenarios"] else {}
    lines += ["", "## Reported, not gated", "",
              "Baseline error over stated noise-only std: "
              + ", ".join(f"{m} {_fmt(r.get('error_over_stated_std'))}" for m, r in base.items())+". "
              "Values above 1 are systematic error from the filament coil model that the stated uncertainty does not "
              "contain. An earlier gate asked the pulse method to stay below 1.6 in this case; it failed and was "
              "removed, because noise-only uncertainty cannot meet it. Only the matched-model case is gated."]
    lines += ["", "## Software gates", ""]+[f"- {'PASS' if v else 'FAIL'}: {k}" for k, v in out["gates"].items()]
    return "\n".join(lines)+"\n"


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def optimiser_benchmark(*, budget, seeds):
    from .waveform_model import Constraints, Scene, entry_from_spectrum
    from .waveform_optimizer import benchmark
    zeta = np.logspace(2.5, 6.5, 13)
    w = np.geomspace(1e2, 1e7, 80)
    lib = tuple(entry_from_spectrum(m, m, w, sphere_spectrum(w, .007, s)[:, None, None]*np.eye(3), zeta)
                for m, s in (("copper", 58e6), ("aluminium", 35e6), ("brass", 15e6)))
    scene = Scene(INVERSE, PAIR, scan_poses(12), POSITION, zeta, lib, constraints=Constraints(max_drive_v=1.))
    return benchmark(scene, budget=budget, seeds=seeds)


def optimiser_identifiability(*, budget):
    """Pulse design with and without an object prior, judged by the same predicted half width."""
    from .waveform_model import Constraints, Scene, absolute_half_width, entry_from_spectrum, predict, predicted_assessment
    from .waveform_optimizer import deterministic_baseline
    zeta = np.logspace(2.0, 6.5, 14)
    w = np.geomspace(1e2, 1e7, 80)
    lib = tuple(entry_from_spectrum(m, m, w, sphere_spectrum(w, .014, s)[:, None, None]*np.eye(3), zeta)
                for m, s in (("copper", 58e6), ("aluminium", 35e6), ("brass", 15e6)))
    scene = Scene(INVERSE, PAIR, scan_poses(8), POSITION, zeta, lib, constraints=Constraints(max_drive_v=1.))
    stated = replace(scene, object_prior=object_prior("slow_copper_sphere"))
    out = {}
    for tag, sc in (("without_prior", scene), ("with_prior", stated)):
        r = deterministic_baseline(sc, kinds=("pulse",), budget=budget)
        p = predict(stated, r["candidate"])
        a = predicted_assessment(stated, [(p, stated.poses)])
        out[tag] = {"params": {k: float(v) for k, v in r["candidate"].params.items()},
                    "predicted_half_width": absolute_half_width(stated, [(p, stated.poses)]),
                    "unobservable_slow_rad_s": a.ranges.unobservable_slow, "status": a.status.get("absolute"),
                    "time_s_per_pose": p.time_s}
    out["scope"] = "predicted on the physics model, best case"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--mpt-calculator", help="MPT-Calculator checkout for the FEM object")
    a = p.parse_args()
    root = Path(a.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    out = run(quick=a.quick, fem_root=a.mpt_calculator)
    out["optimiser"] = optimiser_benchmark(budget=40 if a.quick else 120, seeds=(0, 1) if a.quick else (0, 1, 2, 3, 4))
    out["optimiser_identifiability"] = optimiser_identifiability(budget=30 if a.quick else 80)
    (root/"unified-benchmark.json").write_text(json.dumps(clean(out), indent=1, allow_nan=False))
    (root/"unified-benchmark.md").write_text(markdown(out))
    bad = [k for k, v in out["gates"].items() if not v]
    print(f"gates: {len(out['gates'])-len(bad)} passed, {len(bad)} failed {bad}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
