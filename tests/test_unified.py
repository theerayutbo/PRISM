import json
from dataclasses import replace

import numpy as np
import pytest

from prism import stepped_sine
from prism.analytic import sphere_relaxations, sphere_spectrum
from prism.chirp import ChirpDesign
from prism.fem_reference import FEMSweep, interpolator, scale_sweep, upstream_validation_sweeps
from prism.multisine import design, frequency_targets
from prism.pulse import rect_factor
from prism.simulate import Bench, Front, isotropic, scan_poses
from prism.unified import (Excitation, MPTResult, acquisition_time, compare, dumps, from_fem, from_truth,
                           ideal_calibration, match_references, process, simulate_scan, to_fd, to_td)
from .fd_case import PAIR, bench
from .fem_data import ROOT, requires_fem
from .td_case import FORWARD, FS, INVERSE, N, POS, pulse, truth

NS, FS2 = 16384, 125e6/128
POSES = scan_poses(14)
OBJ = truth()
TARGETS = np.geomspace(2e3, 9e4, 10)


def excitations():
    ms = design(TARGETS, sample_rate_hz=FS2, samples=NS, seed=1)
    tones = [stepped_sine.Tone(int(b), NS, FS2, 1.) for b in ms.bins]
    ch = ChirpDesign(800., 1.1e5, .015, NS, FS2)
    td = {"current": pulse(), "half_samples": N//2, "gates": (8e-6, 6e-4, 18), "holdoff_s": 3e-6,
          "rx_pole_hz": 5e5}
    return {"FD-MPT": Excitation("FD-MPT", tones), "MS-MPT": Excitation("MS-MPT", ms),
            "CH-MPT": Excitation("CH-MPT", ch, ms.frequency_hz), "TD-MPT": Excitation("TD-MPT", td)}


def run(method, obj=None, **kw):
    ex = excitations()[method]
    obj = OBJ.fd if obj is None else obj
    if method == "TD-MPT":
        b = Bench(FORWARD, Front(noise_v_per_rthz=5e-9, rx_gain=20.), None, (3e-6,))
        cal = None
    else:
        b = bench()
        f = [t.frequency_hz for t in ex.design] if method == "FD-MPT" else (
            ex.design.frequency_hz if method == "MS-MPT" else ex.analysis_hz)
        cal = ideal_calibration(b, f)
    scan = simulate_scan(b, ex, obj, POS, POSES, periods=10 if method != "TD-MPT" else 32, seed=3)
    kw.setdefault("position_m", POS)
    return process(scan, ex, INVERSE, calibration=cal, dc_limit=0, saturation_v=.99, **kw)


@pytest.fixture(scope="module")
def results():
    return {m: run(m) for m in ("FD-MPT", "MS-MPT", "CH-MPT", "TD-MPT")}


def test_every_method_returns_the_same_result_type(results):
    for m, r in results.items():
        assert isinstance(r, MPTResult) and r.method == m and r.frame_id == "table"
        assert r.component_std.shape == (len(r.axis), 6) and r.provenance["synthetic"]
        assert r.units == ("m^3/s" if m == "TD-MPT" else "m^3")
        assert r.physical_accuracy_validated is False
        assert r.quality["condition"] is not None


@pytest.mark.parametrize("m", ["FD-MPT", "MS-MPT", "CH-MPT", "TD-MPT"])
def test_each_method_matches_truth_in_frequency_domain(results, m):
    ref = from_truth(OBJ.fd, np.geomspace(300, 2e5, 80))
    c = compare(results[m], ref, domain="fd")
    assert c["median_relative_tensor_error"] < .05, c["relative_tensor_error"]
    assert max(c["eigenvalue_nrmse_percent"]) < 8


@pytest.mark.parametrize("m", ["FD-MPT", "MS-MPT", "CH-MPT"])
def test_fd_family_agrees_with_pulse_in_time_domain(results, m):
    c = compare(results["TD-MPT"], results[m], domain="td")
    assert c["median_relative_tensor_error"] < .1


def test_json_roundtrip_is_exact_and_refuses_over_claims(results):
    for r in results.values():
        data = json.loads(dumps(r))
        back = MPTResult.from_json(data)
        assert np.array_equal(back.tensors, r.tensors) and np.array_equal(back.axis, r.axis)
        assert np.allclose(back.model.C, r.model.C)
    with pytest.raises(ValueError):
        MPTResult.from_json(dict(data, physical_accuracy_validated=True))
    with pytest.raises(ValueError):
        MPTResult.from_json(dict(data, units="mm^3"))


def test_result_validation():
    f = np.array([1e3, 2e3])
    m = np.zeros((2, 3, 3), complex)
    for kw in ({"method": "XX"}, {"domain": "zz"}, {"frame_id": ""}, {"physical_accuracy_validated": True},
               {"component_std": np.zeros((2, 5))}, {"domain": "td"}, {"tensors": m*np.nan}):
        base = dict(method="FD-MPT", domain="fd", axis=f, tensors=m, component_std=None, frame_id="table")
        with pytest.raises(ValueError):
            MPTResult(**{**base, **kw})


def test_td_without_dc_assumption_has_no_absolute_spectrum(results):
    r = results["TD-MPT"]
    free = replace(r, model=replace(r.model, C0=None), dc_limit=None)
    with pytest.raises(ValueError, match="not identifiable"):
        to_fd(free, np.array([1e4]))
    assert to_td(free, r.axis)[0].shape == r.tensors.shape


def test_support_masks_and_band_limits(results):
    _, ok = to_fd(results["MS-MPT"], np.array([1., 1e4, 1e7]))
    assert list(ok) == [False, True, False]
    far = from_truth(OBJ.fd, np.geomspace(1e6, 1e7, 5))
    with pytest.raises(ValueError, match="common"):
        compare(results["MS-MPT"], far, domain="fd")


def test_frames_must_match_or_be_aligned(results):
    ref = replace(from_truth(OBJ.fd, np.geomspace(300, 2e5, 60)), frame_id="object")
    with pytest.raises(ValueError, match="frames"):
        compare(results["MS-MPT"], ref, domain="fd")
    c = compare(results["MS-MPT"], ref, domain="fd", align="principal")
    assert max(c["eigenvalue_nrmse_percent"]) < 5 and c["common_frame_supported"]


def test_reported_uncertainty_is_consistent_when_field_model_is_exact():
    ex = excitations()["MS-MPT"]
    b = bench()
    scan = simulate_scan(b, ex, OBJ.fd, POS, POSES, periods=10, seed=5)
    r = process(scan, ex, FORWARD, position_m=POS, calibration=ideal_calibration(b, ex.design.frequency_hz), dc_limit=0)
    ref = from_truth(OBJ.fd, r.axis)
    c = compare(r, ref, domain="fd")
    assert .6 < c["normalized_error_rms"] < 1.8


def test_measured_current_replaces_supplied_pulse(results):
    ex = excitations()["TD-MPT"]
    b = Bench(FORWARD, Front(noise_v_per_rthz=5e-9, rx_gain=20., current_noise_a=1e-3), None, (3e-6,))
    scan = simulate_scan(b, ex, OBJ.fd, POS, POSES, periods=32, seed=3)
    meas = Excitation("TD-MPT", dict(ex.design, current="measured"))
    r = process(scan, meas, INVERSE, position_m=POS, dc_limit=0, saturation_v=.99)
    c = compare(r, results["TD-MPT"], domain="td")
    assert r.calibration["current"] == "measured" and c["median_relative_tensor_error"] < .02


def test_unknown_position_route(results):
    r = run("MS-MPT", position_m=None, bounds=((-.03, -.03, -.05), (.03, .03, .005)))
    assert r.quality["position_identifiable"] and np.linalg.norm(r.quality["position_m"]-POS) < 1e-3


def test_rank_deficient_scan_raises():
    ex = excitations()["MS-MPT"]
    b = bench()
    scan = simulate_scan(b, ex, OBJ.fd, POS, np.repeat(POSES[:1], 8, axis=0), periods=6)
    with pytest.raises(ValueError, match="not observable"):
        process(scan, ex, INVERSE, position_m=POS, calibration=ideal_calibration(b, ex.design.frequency_hz))


def test_wrong_recorded_pose_degrades_result():
    from prism.simulate import perturb_poses
    ex = excitations()["MS-MPT"]
    b = bench()
    bad = perturb_poses(POSES, position_std_m=.004, angle_std_deg=1., rng=np.random.default_rng(0))
    cal = ideal_calibration(b, ex.design.frequency_hz)
    ref = from_truth(OBJ.fd, np.geomspace(300, 2e5, 60))
    errs = []
    for true in (None, bad):
        scan = simulate_scan(b, ex, OBJ.fd, POS, POSES, periods=6, true_poses=true)
        errs.append(compare(process(scan, ex, INVERSE, position_m=POS, calibration=cal, dc_limit=0), ref,
                            domain="fd")["median_relative_tensor_error"])
    assert errs[1] > 3*errs[0]


def test_acquisition_time_ordering():
    ex = excitations()
    fd, ms = (acquisition_time(ex[m], 10) for m in ("FD-MPT", "MS-MPT"))
    assert np.isclose(fd, 10*ms)
    assert acquisition_time(ex["TD-MPT"], 32, sample_rate_hz=FS) == pytest.approx(32*N/FS)


def test_bank_matching_ranks_truth_first_and_gives_no_probability(results):
    w = np.geomspace(1e3, 2e6, 60)
    bank = []
    for name, s, a in (("match", 2e7, .008), ("other", 5e6, .008), ("small", 2e7, .004)):
        m = sphere_spectrum(w, a, s)[:, None, None]*np.eye(3)
        bank.append(from_fem(FEMSweep(w, m, np.zeros((3, 3)), name)))
    sphere = run("MS-MPT", obj=isotropic(lambda q: sphere_spectrum(q, .008, 2e7)))
    rows = match_references(sphere, bank)
    assert rows[0]["case"] == "match" and rows[0]["distance"] < .05 and rows[1]["distance"] > .3
    assert not rows[0]["reference_qualified"] and "probability" not in rows[0]
    scaled = match_references(sphere, bank, allow_scale=True)
    assert scaled[0]["case"] == "match" and np.isclose(scaled[0]["scale"], 1, atol=.05)


# ------------------------------------------------------------ FEM

def test_fem_to_td_with_pulse_width_matches_exact_poles():
    w = np.geomspace(1e1, 1e7, 120)
    r = from_fem(FEMSweep(w, sphere_spectrum(w, .005, 3e7)[:, None, None]*np.eye(3), np.zeros((3, 3)), "s"))
    t = np.geomspace(2e-6, 5e-4, 30)
    z, c, _ = sphere_relaxations(.005, 3e7, 1., 3000)
    for width in (None, 50e-6):
        f = None if width is None else (lambda q: rect_factor(q, width))
        got, ok = to_td(r, t, factor=f)
        weight = 1 if width is None else rect_factor(z, width)
        want = (c*weight*z*np.exp(-t[:, None]*z)).sum(1)
        assert ok.all() and np.max(abs(got[:, 0, 0]/want-1)) < .02


@requires_fem
def test_measure_a_real_fem_object_and_match_it_in_the_bank():
    """Forward data from FEM by PCHIP interpolation; inverse knows nothing about it."""
    sweeps = upstream_validation_sweeps(ROOT)
    target = scale_sweep(sweeps["OCC_dualbar"], size=8., conductivity=.125)
    r = run("MS-MPT", obj=interpolator(target))
    c = compare(r, replace(from_fem(target), frame_id="table"), domain="fd")
    assert c["median_relative_tensor_error"] < .05
    bank = [from_fem(scale_sweep(s, size=8., conductivity=.125)) for s in sweeps.values()]
    assert match_references(r, bank)[0]["case"] == "OCC_dualbar"
    assert PAIR is not None and len(frequency_targets(1e3, 1e4, 3)) == 3
