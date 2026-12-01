import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prism import stepped_sine
from prism.analytic import sphere_relaxations, sphere_spectrum
from prism.chirp import ChirpDesign
from prism.conventions import pack
from prism.fem_reference import FEMSweep, interpolator, scale_sweep, upstream_validation_sweeps
from prism.multisine import design, frequency_targets
from prism.pulse import rect_factor
from prism.simulate import Bench, Front, isotropic, scan_poses
from prism.unified import (Excitation, MPTResult, acquisition_time, compare, dumps, from_fem, from_reference, from_truth,
                           combined_assessment, imaginary_from_decay, to_fd_interval,
                           ideal_calibration, match_references, process, rotate_result, simulate_scan, to_fd, to_td)
from .fd_case import PAIR, bench
from .fem_data import ROOT, requires_fem
from .td_case import FORWARD, FS, INVERSE, N, POS, PRIOR, pulse, sphere_prior, truth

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
    return process(scan, ex, INVERSE, calibration=cal, saturation_v=.99, **{"dc_limit": 0, **kw})


@pytest.fixture(scope="module")
def results():
    return {m: run(m, object_prior=PRIOR) for m in ("FD-MPT", "MS-MPT", "CH-MPT", "TD-MPT")}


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
        flags = data["dsrf"]["term_status"]
        assert len(flags) == len(r.model.zeta) and not any(data["dsrf"]["individually_identified"])
        assert len(data["axis_status"]) == len(r.axis)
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
    c = compare(r, results["TD-MPT"], domain="td", identified_only=False)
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
        bank.append(from_reference(w, m, case_id=name, source="closed form", dc_limit=0))
    sphere = run("MS-MPT", obj=isotropic(lambda q: sphere_spectrum(q, .008, 2e7)))
    rows = match_references(sphere, bank)
    assert rows[0]["case"] == "match" and rows[0]["distance"] < .05 and rows[1]["distance"] > .3
    assert not rows[0]["reference_qualified"] and "probability" not in rows[0]
    scaled = match_references(sphere, bank, allow_scale=True)
    assert scaled[0]["case"] == "match" and np.isclose(scaled[0]["scale"], 1, atol=.05)


# ------------------------------------------------------------ review regressions

SLOW = isotropic(lambda w: sphere_spectrum(w, .014, 5.8e7))


@pytest.mark.parametrize("prior", [None, sphere_prior(.014, 5.8e7)])
def test_slow_object_absolute_td_spectrum_is_refused_and_ranges_are_separate(prior):
    r = run("TD-MPT", obj=SLOW, object_prior=prior)
    assert not r.quality["absolute_identified"] and not r.quality["step_response_identifiable"]
    f = np.geomspace(3e3, 1.4e4, 6)
    with pytest.raises(ValueError, match="not identifiable"):
        to_fd(r, f)
    q = r.quality["identifiability"]
    obs, slow, fast = (q["ranges"][k] for k in ("observable", "unobservable_slow", "unobservable_fast"))
    assert slow[1] == obs[0] < obs[1] == fast[0]
    if prior is None:
        assert slow[0] == 0 and q["ranges"]["excluded_slow_below"] is None and q["bounds"] is None
        assert "not bounded" in r.quality["assumption"] and np.isinf(q["missing_decades"])
        assert not imaginary_from_decay(r, f)[2].any()
        assert q["recommendations"][0]["kind"] in {"object_prior", "extended_window"}
    else:
        true = np.pi**2/(4e-7*np.pi*5.8e7*.014**2)
        assert q["ranges"]["excluded_slow_below"] < true and slow[0] < true < slow[1]
        kinds = {x["kind"] for x in q["recommendations"]}
        assert kinds == {"extended_window", "longer_pulse", "low_frequency_stepped_sine", "low_frequency_multisine"}
        assert "enclos" in " ".join(q["bounds"]["plausible_slowest"]["basis"])
    flags = json.loads(dumps(r))["dsrf"]["term_status"]
    assert all((z >= obs[0]*.99) == (k in {"observable", "unobservable_fast"}) for z, k in zip(r.model.zeta, flags))


def test_interval_covers_a_hidden_slow_part_whatever_the_gates_look_like():
    """Thin fast shell plus a slow core: the fitted grid looks steep, the gates do not."""
    z0 = 1/25e-6

    def obj(w):
        shell = 5e-5*(-(1j*w/z0)/(1+1j*w/z0))
        return (sphere_spectrum(w, .012, 5.8e7)+shell)[:, None, None]*np.eye(3)
    ex = excitations()["TD-MPT"]
    f = np.geomspace(3e3, 1.4e4, 4)
    # Radius that encloses the amplitude of core and shell: 2 pi a^3 = 2 pi .012^3 + 5e-5.
    prior = sphere_prior(.0215, 5.8e7)
    for gain in (10., 2.):
        b = Bench(FORWARD, Front(noise_v_per_rthz=5e-9, rx_gain=gain, current_noise_a=1e-6), None, (3e-6,))
        scan = simulate_scan(b, ex, obj, POS, POSES, periods=32, seed=2)
        r = process(scan, ex, FORWARD, position_m=POS, dc_limit=0, object_prior=prior)
        assert not r.quality["absolute_identified"]
        with pytest.raises(ValueError, match="not identifiable"):
            to_fd(r, f)
        truth_ = obj(2*np.pi*f)[:, 0, 0].real
        for k in ("xx", "yy", "zz"):
            c = to_fd_interval(r, f)[k]["real"]
            assert np.all((c.low <= truth_) & (truth_ <= c.high))
            assert np.all(c.half_width > .05*abs(truth_))


def test_prior_makes_the_spectrum_identifiable_and_a_wrong_one_is_refused(results):
    r = results["TD-MPT"]
    f = np.geomspace(3e3, 1.4e4, 4)
    q = r.quality["identifiability"]
    assert r.quality["absolute_identified"] and not q["tests"]["prior"]["contradicted"]
    assert "no relaxation slower" in r.quality["assumption"] and "calliper" in " ".join(q["bounds"]["sources"])
    from prism.unified import converted_std
    assert np.all(converted_std(r, f, domain="fd")[:, 0] > 0)
    # An object stated half as large as it is: the data say no, and the bound is dropped.
    wrong = run("TD-MPT", object_prior=sphere_prior(.004, 2e7))
    assert wrong.quality["identifiability"]["tests"]["prior"]["contradicted"] and not wrong.quality["absolute_identified"]
    assert wrong.quality["identifiability"]["ranges"]["excluded_slow_below"] is None
    with pytest.raises(ValueError, match="contradict"):
        to_fd(wrong, f)
    # Its decay is fitted without the refuted bound.
    assert np.allclose(wrong.tensors, run("TD-MPT").tensors, rtol=.05, atol=1e-3*np.abs(wrong.tensors).max())
    with pytest.raises(ValueError, match="identified at too few"):
        compare(wrong, run("TD-MPT"), domain="td")
    ex = excitations()["TD-MPT"]
    with pytest.raises(ValueError, match="slowest_rate_rad_s was removed"):
        process([1], Excitation("TD-MPT", dict(ex.design, slowest_rate_rad_s=5000.)), INVERSE, position_m=POS, dc_limit=0)
    with pytest.raises(ValueError, match="object_prior"):
        run("TD-MPT", object_prior={"size": 1})


def test_low_frequency_followup_resolves_what_the_pulse_cannot():
    td = run("TD-MPT", obj=SLOW)
    ms = run("MS-MPT", obj=SLOW, dc_limit=None)
    a, rec = combined_assessment([td, ms], omega=2*np.pi*np.geomspace(2.2e3, 1.4e4, 4))
    ref = sphere_spectrum(2*np.pi*np.geomspace(2.2e3, 1.4e4, 4), .014, 5.8e7).real
    assert a.status["absolute"] == "identified" and not a.tests["consistency"]["inconsistent"]
    assert np.max(abs(a.curves["p1"]["real"].best/ref-1)) < .05
    # Slower terms stay unobserved and are still listed; the DC limit is not claimed.
    assert a.ranges.unobservable_slow[0] == 0 and any(x["kind"] == "object_prior" for x in rec)
    with pytest.raises(ValueError, match="two results"):
        combined_assessment([td])
    with pytest.raises(ValueError, match="frame"):
        combined_assessment([td, replace(ms, frame_id="object")])
    with pytest.raises(ValueError, match="twice"):
        combined_assessment([ms, replace(ms)])
    # A pulse of another object: the sets contradict each other and nothing is identified.
    other = run("TD-MPT", obj=isotropic(lambda w: sphere_spectrum(w, .007, 3e7)))
    b, rec = combined_assessment([other, ms])
    assert b.tests["consistency"]["inconsistent"] and b.bands["absolute"] is None
    assert any(x["kind"] == "repeat_on_one_object" for x in rec)


# ------------------------------------------------------------ second review regressions

def magnetic(a, s, mu):
    z, c, _ = sphere_relaxations(a, s, mu, 1500)
    dc = 4*np.pi*a**3*(mu-1)/(mu+2)
    return lambda w: (dc-((1j*w[:, None]/z)/(1+1j*w[:, None]/z)*c).sum(1))[:, None, None]*np.eye(3)


def test_magnetic_object_with_an_assumed_dc_limit_is_not_identified_by_a_pulse():
    from prism.physics_validator import validate_relaxation
    from prism.relaxation_bounds import Quantity
    honest = replace(sphere_prior(.007, 1e7), relative_permeability=Quantity(2., 4., "grade", "assumed", 1.))
    r = run("TD-MPT", obj=magnetic(.007, 1e7, 3.), object_prior=honest)
    assert not r.quality["absolute_identified"] and not validate_relaxation(r)["passed"]
    assert any("magnetic" in x for x in r.quality["identifiability"]["reasons"])
    assert not json.loads(dumps(r))["dsrf"]["dc_limit_identified"]
    # The same object stated nonmagnetic is refuted, by the pulse and by the spectrum.
    for m in ("TD-MPT", "MS-MPT"):
        w = run(m, obj=magnetic(.007, 1e7, 3.), object_prior=sphere_prior(.007, 1e7))
        assert w.quality["identifiability"]["tests"]["prior"]["contradicted"] and not validate_relaxation(w)["passed"]


def test_assumed_dc_limit_must_agree_with_the_stated_object_and_with_the_spectrum():
    from prism.physics_validator import validate_relaxation
    for bad in (np.eye(3)*1e-4, np.eye(3)*-1e-6):
        with pytest.raises(ValueError, match="impossible"):
            run("TD-MPT", obj=SLOW, object_prior=sphere_prior(.014, 5.8e7), dc_limit=bad)
    from prism.relaxation_bounds import Quantity
    mag = replace(sphere_prior(.007, 1e7), relative_permeability=Quantity(2., 4., "grade", "assumed", 1.))
    with pytest.raises(ValueError, match="impossible"):
        run("TD-MPT", obj=SLOW, object_prior=mag, dc_limit=np.eye(3)*1e-4)
    # No prior: the spectrum itself refuses a zero DC limit.
    r = run("MS-MPT", obj=magnetic(.007, 1e7, 3.), dc_limit=0)
    assert "DC_LIMIT_CONTRADICTED" in validate_relaxation(r)["blocking"]
    assert "DC_LIMIT_CONTRADICTED" not in validate_relaxation(run("MS-MPT", dc_limit=0))["blocking"]


@pytest.mark.parametrize("a,s,pa,ps", [(.009, 5.8e7, .009, 2.0e7), (.007, 5.8e7, .007, 2.9e7), (.007, 5.8e7, .0063, 3.5e7)])
def test_priors_with_a_wrong_conductivity_are_refuted_in_some_direction(a, s, pa, ps):
    from prism.physics_validator import validate_relaxation
    r = run("TD-MPT", obj=isotropic(lambda w: sphere_spectrum(w, a, s)), object_prior=sphere_prior(pa, ps))
    assert r.quality["identifiability"]["tests"]["prior"]["contradicted"] and not r.quality["absolute_identified"]
    assert not validate_relaxation(r)["passed"]


def test_stripped_or_borrowed_records_lose_their_verdict(results):
    data = json.loads(dumps(results["TD-MPT"]))
    data["dsrf"] = data["draws"] = None
    q = MPTResult.from_json(data).quality
    assert q["absolute_identified"] is False and q["absolute_band_rad_s"] is None and q["identifiability"] is None
    slow = json.loads(dumps(run("TD-MPT", obj=SLOW)))
    slow["quality"] = json.loads(dumps(results["TD-MPT"]))["quality"]
    assert MPTResult.from_json(slow).quality["absolute_identified"] is False


def test_relabelled_records_lose_their_verdict_too(results):
    from prism.physics_validator import validate_relaxation
    for source in (results["TD-MPT"], results["MS-MPT"]):
        data = json.loads(dumps(source))
        data["method"] = "REF-MPT"
        data["provenance"]["synthetic"] = True
        back = MPTResult.from_json(data)
        assert back.quality["identifiability"] is None and back.quality["absolute_identified"] is False
        assert not validate_relaxation(back)["passed"]
        # Neither a relabelled decay nor a relabelled spectrum passes as an exact decay.
        assert not to_td(back, np.array([2e-5, 4e-5]))[1].any()
        with pytest.raises(ValueError, match="too few"):
            compare(results["TD-MPT"], back, domain="td")
        if source.domain == "td":
            with pytest.raises(ValueError, match="not identifiable"):
                to_fd(back, np.array([5e3]))


def test_dc_limit_of_the_stated_object_is_a_bound_not_an_identified_value(results):
    """Nonmagnetic puts M(0) in [0, dc_max] with the point estimate at 0: not identified."""
    for m in ("TD-MPT", "MS-MPT"):
        r = results[m]
        assert r.bounds.nonmagnetic and np.allclose(r.dc_limit, 0) and r.quality["identifiability"]["bounds"] is not None
        d = json.loads(dumps(r))["dsrf"]
        assert d["dc_limit_identified"] is False and d["dc_limit_interval_m3"] == [0.0, r.bounds.dc_max_m3]


def test_stated_nonmagnetic_is_an_assumption_that_a_pulse_cannot_test(results):
    """Documents the sensitivity: the statement is flagged, the error is not found."""
    from prism.physics_validator import validate_relaxation
    assert "PERMEABILITY_NOT_TESTED" in validate_relaxation(results["TD-MPT"])["flags"]
    f = np.geomspace(3e3, 1.4e4, 4)
    obj = magnetic(.0075, 2e7, 1.1)
    r = run("TD-MPT", obj=obj, object_prior=sphere_prior(.0075, 2.2e7))
    if r.quality["absolute_identified"]:
        m, ok = to_fd(r, f)
        e = np.linalg.norm(m-obj(2*np.pi*f), axis=(1, 2))/np.linalg.norm(obj(2*np.pi*f), axis=(1, 2))
        assert np.max(e[ok]) < .25
    from prism.relaxation_bounds import WEAKLY_MAGNETIC
    honest = replace(sphere_prior(.0075, 2.2e7), relative_permeability=WEAKLY_MAGNETIC)
    w = run("TD-MPT", obj=obj, object_prior=honest)
    for k in ("xx", "yy", "zz"):
        c = to_fd_interval(w, f)[k]["real"]
        assert np.all((c.low <= obj(2*np.pi*f)[:, 0, 0].real) & (obj(2*np.pi*f)[:, 0, 0].real <= c.high))


def test_step_decay_is_masked_where_nobody_has_seen_the_slow_part(results):
    t = np.geomspace(1e-5, 5e-4, 8)
    r = run("TD-MPT", obj=SLOW)
    assert not to_td(r, t)[1].any() and set(json.loads(dumps(r))["axis_status"]) == {"conditional"}
    good = results["TD-MPT"]
    ok = to_td(good, t)[1]
    assert ok.any() and good.quality["step_band_s"] is not None


def test_verdict_does_not_depend_on_the_frame():
    from prism.analytic import ClosedFormObject
    axes = (.008, .0056, .0034)
    out = []
    for rot in (np.eye(3), Rotation.from_euler("zyx", [40, 25, -30], degrees=True).as_matrix()):
        obj = ClosedFormObject(((axes, 2e7, rot),))
        r = run("TD-MPT", obj=obj.fd, object_prior=sphere_prior(.0085, 2e7))
        q = r.quality["identifiability"]
        out.append((r.quality["absolute_identified"], sorted(v["absolute_real"] for v in q["principal"].values())))
        turned = rotate_result(r, rot.T, "object")
        assert turned.quality["absolute_band_rad_s"] == r.quality["absolute_band_rad_s"]
        assert np.allclose(turned.quality["identifiability"]["frame"], rot.T@np.asarray(q["frame"]))
        with pytest.raises(ValueError, match="no data"):
            to_fd_interval(turned, np.array([5e3]))
    assert out[0][0] == out[1][0]


def test_absolute_spectrum_needs_the_imaginary_part_too():
    r = run("TD-MPT", obj=isotropic(lambda w: sphere_spectrum(w, .004, 8e6)), object_prior=sphere_prior(.004, 8e6))
    q = r.quality["identifiability"]
    b = q["bands"]
    if r.quality["absolute_identified"]:
        assert b["imaginary"] is not None and b["absolute"][0] >= b["imaginary"][0]*(1-1e-9)
    else:
        assert b["absolute"] is None and q["recommendations"]


@pytest.mark.parametrize("a", [.002, .0012, .0005])
def test_tiny_objects_end_in_a_clear_refusal(a):
    try:
        r = run("TD-MPT", obj=isotropic(lambda w: sphere_spectrum(w, a, 1e7)), object_prior=sphere_prior(a, 1e7))
    except ValueError as exc:
        assert "fewer than four" in str(exc) or "faster than these gates" in str(exc)
    else:
        assert not r.quality["absolute_identified"]


def test_skipped_assessment_identifies_nothing():
    from prism.physics_validator import validate_relaxation
    r = run("TD-MPT", object_prior=PRIOR, identifiability=False)
    assert not r.quality["absolute_identified"] and r.quality["identifiability"] is None
    assert validate_relaxation(r)["blocking"] == ["IDENTIFIABILITY_NOT_ASSESSED"]


def test_noisy_pose_keeps_its_low_weight():
    from prism.fd_inversion import stack
    rng = np.random.default_rng(0)
    f = np.array([1e3, 2e3])
    rows = [(f, np.ones((2, 1))+0j, np.full((2, 1), 1e-3*(30 if k == 4 else rng.uniform(.6, 1.4))), POSES[k])
            for k in range(9)]
    s = stack(rows).sigma_ohm[:, :, 0]
    assert np.all(s[:, 4] == 30e-3) and np.all(s >= np.median([r[2][0, 0] for r in rows])-1e-15)


def test_model_gate_refuses_small_residuals_that_noise_cannot_explain():
    from prism.unified import _model_ok
    for res, chi in ((.0218, 36000.), (.0148, 1881.), (.03, None)):
        assert not _model_ok({"relative_residual": res, "chi2_per_row": chi})
    for res, chi in ((.005, 500.), (.3, 1.2)):
        assert _model_ok({"relative_residual": res, "chi2_per_row": chi})


def test_slow_object_fd_to_td_is_accurate_with_a_dc_limit():
    slow = isotropic(lambda w: sphere_spectrum(w, .02, 5.8e7))
    r = run("MS-MPT", obj=slow)
    z, c, _ = sphere_relaxations(.02, 5.8e7, 1., 1500)
    t = np.geomspace(1e-5, 7e-5, 8)
    got, ok = to_td(r, t)
    want = (c*z*np.exp(-t[:, None]*z)).sum(1)
    assert ok.all() and np.max(abs(got[:, 0, 0]/want-1)) < .06 and r.quality["relaxation"]["ok"]


def test_model_that_does_not_fit_cannot_be_used_for_conversion(results):
    r = results["MS-MPT"]
    bad = replace(r, quality=dict(r.quality, relaxation={"ok": False}))
    with pytest.raises(ValueError, match="does not describe"):
        to_td(bad, np.array([3e-5]))
    with pytest.raises(ValueError, match="does not describe"):
        to_fd(bad, np.array([5e3, 6e3]))


def test_synthetic_label_fails_closed():
    from dataclasses import replace as rep
    ex = excitations()["MS-MPT"]
    b = bench()
    scan = simulate_scan(b, ex, OBJ.fd, POS, POSES, periods=5)
    cal = ideal_calibration(b, ex.design.frequency_hz)
    kw = dict(position_m=POS, calibration=cal, dc_limit=0, bootstrap=2)
    unlabelled = [rep(c, sample=rep(c.sample, meta={}), air=rep(c.air, meta={})) for c in scan]
    assert process(unlabelled, ex, INVERSE, **kw).provenance["synthetic"] is True
    live = [rep(c, sample=rep(c.sample, meta=dict(c.sample.meta, synthetic=False))) for c in scan]
    with pytest.raises(ValueError, match="mixed"):
        process(live, ex, INVERSE, **kw)
    with pytest.raises(ValueError, match="air record"):
        process([rep(c, air=None) for c in scan], ex, INVERSE, **kw)


def test_fem_label_needs_hashes_and_references_stay_synthetic(results):
    w = np.geomspace(1e3, 1e6, 30)
    m = OBJ.fd(w)
    with pytest.raises(ValueError, match="hashes"):
        from_fem(FEMSweep(w, m, None, "x"))
    r = from_reference(w, m, case_id="x", source="closed form")
    assert r.method == "REF-MPT" and r.provenance["synthetic"] is True
    with pytest.raises(ValueError):
        replace(r, method="FEM-MPT")
    with pytest.raises(ValueError):
        replace(r, provenance={"synthetic": False})


@pytest.mark.parametrize("change", [
    {"component_order": ["xx", "yy", "zz", "yz", "xz", "xy"]}, {"provenance": {"poses": 3}}, {"quality": None},
    {"method": "FEM-MPT"}, {"domain": "zz"}, {"principal_values": {"real": [[0, 0, 0]], "imag": [[0, 0, 0]]}},
    {"dc_limit": [[1, 2], [3, 4]]}])
def test_tampered_json_is_rejected(results, change):
    data = json.loads(dumps(results["MS-MPT"]))
    with pytest.raises((ValueError, TypeError)):
        MPTResult.from_json({**data, **change})


@pytest.mark.parametrize("path,value", [("zeta_rad_s", "nan"), ("C_m3", "negative"), ("band_rad_s", [0, 1e30]),
                                        ("C_m3", "huge"), ("C_m3", "short")])
def test_tampered_relaxation_model_is_rejected(results, path, value):
    data = json.loads(dumps(results["TD-MPT"]))
    d = data["dsrf"]
    c = np.array(d["C_m3"])
    d[path] = {"nan": [float("nan")]*len(d["zeta_rad_s"]), "negative": (-c).tolist(), "huge": (1e6*c).tolist(),
               "short": c[:-1].tolist()}.get(value, value) if isinstance(value, str) else value
    with pytest.raises(ValueError):
        MPTResult.from_json(data)


@pytest.mark.parametrize("factor", [.4, 2.0, 2.5, 1e6])
@pytest.mark.parametrize("drop_c0", [False, True])
def test_scaled_relaxation_model_is_rejected(results, factor, drop_c0):
    for m in ("MS-MPT", "TD-MPT"):
        data = json.loads(dumps(results[m]))
        data["dsrf"]["C_m3"] = (factor*np.array(data["dsrf"]["C_m3"])).tolist()
        data["dsrf"]["C0_m3"] = None if drop_c0 else (factor*np.array(data["dsrf"]["C0_m3"])).tolist()
        with pytest.raises(ValueError, match="contradicts"):
            MPTResult.from_json(data)


def test_flags_in_a_file_do_not_unlock_conversion(results):
    data = json.loads(dumps(results["TD-MPT"]))
    data["quality"]["relaxation"] = {"ok": True}
    data["quality"]["signal_evidence"] = []
    back = MPTResult.from_json(data)
    assert back.quality["relaxation"]["recomputed"] and back.quality["signal_evidence_missing"]
    slow = run("TD-MPT", obj=isotropic(lambda w: sphere_spectrum(w, .014, 5.8e7)))
    forged = json.loads(dumps(slow))
    forged["quality"].update(absolute_identified=True, absolute_band_rad_s=[1., 1e6], step_response_identifiable=True)
    for data_ in (forged, json.loads(dumps(results["TD-MPT"]))):
        loaded = MPTResult.from_json(data_)
        assert loaded.quality["absolute_identified"] is False and loaded.quality["identifiability"] is None
        with pytest.raises(ValueError, match="not identifiable"):
            to_fd(loaded, np.array([5e3, 6e3]))
    # A spectrum is judged again, without the prior the file claims.
    fd = json.loads(dumps(results["MS-MPT"]))
    fd["quality"]["identifiability"]["ranges"]["observable"] = [1e-3, 1e9]
    again = MPTResult.from_json(fd).quality["identifiability"]
    assert again["ranges"]["observable"][0] > 100 and again["bounds"] is None
    for change in ({"component_std": np.zeros_like(results["TD-MPT"].component_std).tolist()}, {"frame_id": 7}):
        with pytest.raises(ValueError):
            MPTResult.from_json({**json.loads(dumps(results["TD-MPT"])), **change})
    data = json.loads(dumps(results["TD-MPT"]))
    data["draws"]["C_m3"] = [data["dsrf"]["C_m3"][:len(data["draws"]["zeta_rad_s"])]]*4
    data["draws"]["zeta_rad_s"] = data["dsrf"]["zeta_rad_s"][:len(data["draws"]["C_m3"][0])]
    with pytest.raises(ValueError, match="spread"):
        MPTResult.from_json(data)


def test_loaded_records_are_never_qualified_references_and_keep_uncertainty(results):
    from prism.unified import converted_std
    r = results["MS-MPT"]
    data = json.loads(dumps(r))
    data["quality"]["mesh_converged"] = data["quality"]["model_domain_valid"] = True
    back = MPTResult.from_json(data)
    assert back.quality["mesh_converged"] is False and back.provenance["loaded_from_file"]
    t = np.geomspace(1e-5, 6e-5, 5)
    assert np.allclose(converted_std(back, t, domain="td"), converted_std(r, t, domain="td"))


def test_reference_matching_does_not_extrapolate(results):
    w = np.geomspace(1e3, 2e6, 60)
    bank = [from_reference(w, OBJ.fd(w), case_id="x", source="truth", dc_limit=0)]
    rows = match_references(results["MS-MPT"], bank, frequency_hz=np.geomspace(1e6, 1e7, 5))
    assert rows[0]["status"] == "OUTSIDE_SUPPORTED_BAND" and rows[0]["distance"] is None


def test_td_rejects_settings_it_would_ignore():
    with pytest.raises(ValueError, match="rx_pole_hz"):
        ex = excitations()["TD-MPT"]
        b = Bench(FORWARD, Front(noise_v_per_rthz=5e-9, rx_gain=20.), None, (3e-6,))
        process(simulate_scan(b, ex, OBJ.fd, POS, POSES[:8], periods=4), ex, INVERSE, position_m=POS, calibration={1e3: .5})
    with pytest.raises(ValueError, match="dc_limit"):
        run("TD-MPT", dc_limit=2e-6)


def test_air_after_needs_an_explicit_budget_and_drift_is_enforced():
    from dataclasses import replace as rep
    ex = excitations()["MS-MPT"]
    b = bench()
    scan = simulate_scan(b, ex, OBJ.fd, POS, POSES, periods=5)
    cal = ideal_calibration(b, ex.design.frequency_hz)
    drifted = [rep(c, air_after=rep(c.air, rx_v=c.air.rx_v*1.05)) for c in scan]
    kw = dict(position_m=POS, calibration=cal, dc_limit=0, bootstrap=2)
    with pytest.raises(ValueError, match="max_air_drift"):
        process(drifted, ex, INVERSE, **kw)
    for limit in (1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="drift"):
            process(drifted, ex, INVERSE, max_air_drift=limit, **kw)
    with pytest.raises(ValueError, match="tolerance"):
        process(scan, ex, INVERSE, background_tolerance=(float("nan"), 1.), **kw)


def test_quantisation_is_part_of_the_stated_uncertainty():
    """A quieter preamplifier must not make the reported result more confident and wrong."""
    ex = excitations()["TD-MPT"]
    out = []
    for noise in (5e-9, 5e-10):
        b = Bench(FORWARD, Front(noise_v_per_rthz=noise, rx_gain=20., current_noise_a=1e-6), None, (3e-6,))
        scan = simulate_scan(b, ex, OBJ.fd, POS, POSES, periods=32, seed=1)
        r = process(scan, ex, FORWARD, position_m=POS, dc_limit=0)
        want = OBJ.td(r.axis)
        out.append(np.sqrt(np.mean((np.linalg.norm(r.tensors-want, axis=(1, 2))
                                    / np.linalg.norm(r.component_std*np.sqrt([1, 1, 1, 2, 2, 2]), axis=1))**2)))
    assert out[1] < 2.0


def test_one_unsolved_frequency_does_not_remove_position_uncertainty():
    from prism.fd_inversion import SpectrumSet, invert_spectrum
    from prism.unified import _fd_rows
    from prism.fd_inversion import STRICT_POSE, apply_calibration, stack
    ex = excitations()["MS-MPT"]
    b = bench()
    scan = simulate_scan(b, ex, OBJ.fd, POS, POSES, periods=5)
    spec = apply_calibration(stack(_fd_rows(scan, ex, 1, .99, STRICT_POSE)[0]), ideal_calibration(b, ex.design.frequency_hz))
    box = ((-.03, -.03, -.05), (.03, .03, .005))
    full = invert_spectrum(spec, INVERSE, bounds=box)
    sigma = spec.sigma_ohm.copy()
    sigma[0, :-3] *= 1e9                      # leaves three usable poses at the first tone
    part = invert_spectrum(SpectrumSet(spec.frequency_hz, spec.z_ohm, sigma, spec.poses), INVERSE, bounds=box)
    assert not part["solved"][0] and part["solved"][1:].all()
    assert np.median(part["component_std"][5]) > .5*np.median(full["component_std"][5])


def test_rotated_result_keeps_provenance_and_physics():
    w = np.geomspace(1e3, 1e6, 40)
    r = from_reference(w, OBJ.fd(w), case_id="x", source="truth", dc_limit=0)
    q = Rotation.from_rotvec([.3, .1, -.4]).as_matrix()
    t = rotate_result(r, q, "bench")
    assert t.frame_id == "bench" and "rotated to bench" in t.provenance["derived"]
    assert np.allclose(t.model.fd(w), q@r.model.fd(w)@q.T)


# ------------------------------------------------------------ FEM

def test_fem_to_td_with_pulse_width_matches_exact_poles():
    w = np.geomspace(1e1, 1e7, 120)
    r = from_reference(w, sphere_spectrum(w, .005, 3e7)[:, None, None]*np.eye(3), case_id="s", source="closed form",
                       dc_limit=0)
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
