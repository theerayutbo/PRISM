"""Identifiability inside the waveform engine and the physics validator."""
import json
from dataclasses import replace

import numpy as np
import pytest

from prism.dsrf import TensorDSRF
from prism.identifiability import assess, recommend
from prism.physics_validator import RELAXATION_BLOCKING, RELAXATION_FLAGS, validate_relaxation
from prism.relaxation_bounds import Quantity, rate_bounds
from prism.simulate import scan_poses
from prism.unified import MPTResult
from prism.waveform_model import (Candidate, absolute_half_width, predict, predicted_assessment, predicted_block, prior_covariance,
                                  slowest_allowed)
from prism.waveform_optimizer import (AdaptivePlanner, StopRule, bayesian_optimise, decode, deterministic_baseline,
                                      followup_candidate, score)
from .td_case import sphere_prior
from .test_identifiability import sphere
from .wave_case import scene

BIG, SMALL = sphere_prior(.014, 5.8e7), sphere_prior(.007, 3e7)
NONE = scene()
PULSE = Candidate("pulse", {"width_s": 2e-4, "drive_v": 1.2, "periods": 96})
LONG = Candidate("pulse", {"width_s": 9e-4, "drive_v": 1.0, "periods": 96, "samples": 32768})
MS = Candidate("multisine", {"frequencies_hz": np.geomspace(2e3, 9e4, 10), "periods": 12, "amplitude_v": 1.})
LOW = Candidate("multisine", {"frequencies_hz": np.geomspace(120, 1.5e3, 5), "periods": 4, "amplitude_v": 1.})
EASY = StopRule(max_relative_error=10., min_material_distance=0., min_poses=4)


def planner(prior, *cands, shortlist=(PULSE, MS)):
    p = AdaptivePlanner(scene(object_prior=prior), list(shortlist), stop=EASY)
    for c in cands:
        for q in scan_poses(8, seed=4):
            p.update(c, q)
    return p


def test_predicted_data_equal_the_forward_model():
    s = scene(object_prior=BIG)
    p = predict(s, PULSE)
    z, c = slowest_allowed(BIG)
    d = predicted_block(s, p, s.poses, (z, c), dc_range=(0., 0.))
    a = s.probe.design(s.position_m, s.poses)[:, :3].sum(1)
    want = predict(replace(s, zeta=z, library=()), PULSE).rows[:, 1:]@c
    assert np.allclose(d.b, want*np.linalg.norm(a)) and d.domains == ("td",) and d.offset.shape[1] == 0
    f = predicted_block(s, predict(s, MS), s.poses, (z, c))
    assert f.offset.shape[1] == 1
    assert np.allclose(f.kernel(np.array([1e-6]))[:, 0], -f.offset[:, 0], atol=1e-9*np.abs(f.offset).max())
    assert np.isclose(z.min(), rate_bounds(BIG).lower_hard, rtol=1e-9)
    assert np.isclose(slowest_allowed(replace(BIG, conductivity_s_m=None))[0].min(),
                      rate_bounds(replace(BIG, conductivity_s_m=None)).lower_hard, rtol=1e-9)


def test_pulse_without_prior_never_stops_as_sufficient():
    st = planner(None, PULSE).status()
    assert st["action"] == "ADD_MEASUREMENT" and st["pending"] == ["identifiability"]
    assert st["identifiability"]["unobservable_slow_rad_s"][0] == 0 and not st["identifiability"]["object_prior_stated"]
    assert planner(SMALL, PULSE).status()["action"] == "STOP_SUFFICIENT"
    assert planner(BIG, PULSE).status()["action"] == "ADD_MEASUREMENT"
    assert planner(BIG, MS).status()["action"] == "STOP_SUFFICIENT"
    assert AdaptivePlanner(NONE, [MS]).status()["identifiability"] is None


def test_followups_cover_every_kind_and_are_evaluated():
    p = planner(BIG, PULSE)
    rows = {r["kind"]: r for r in p.followups()}
    assert set(rows) == {"extended_window", "longer_pulse", "low_frequency_stepped_sine", "low_frequency_multisine"}
    before = p.identifiability()["unobservable_slow_rad_s"]
    for r in rows.values():
        assert r["candidate"]["kind"] in {"pulse", "sine", "multisine"} and r["bench_violations"] == []
        after = r["predicted"]["unobservable_slow_rad_s"]
        assert after is None or after[1] < before[1]
    assert any(r["predicted"]["resolves"] for r in rows.values())
    json.dumps(list(rows.values()), allow_nan=True)
    # Measuring one of them changes the verdict.
    p = planner(BIG, PULSE, LOW)
    assert p.status()["action"] == "STOP_SUFFICIENT"
    assert AdaptivePlanner(NONE, [MS]).followups() == []


def test_a_fragment_of_the_band_is_not_sufficient():
    p = planner(SMALL, PULSE)
    assert p.status()["action"] == "STOP_SUFFICIENT"
    wide = AdaptivePlanner(replace(p.scene, report_band_hz=(20., 9e4)), [PULSE, MS], stop=EASY)
    for q in scan_poses(8, seed=4):
        wide.update(PULSE, q)
    st = wide.status()
    assert st["action"] == "ADD_MEASUREMENT" and st["identifiability"]["bands_rad_s"]["absolute"] is not None


def test_possibly_magnetic_object_needs_more_than_a_pulse():
    mag = replace(SMALL, relative_permeability=Quantity(1., 4., "grade unknown", "assumed", 1.))
    assert planner(mag, PULSE).status()["action"] == "ADD_MEASUREMENT"
    assert planner(mag, PULSE, MS).status()["action"] == "STOP_SUFFICIENT"


def test_a_weaker_object_is_harder_than_the_planning_sphere():
    s = scene(object_prior=SMALL)
    seg = [(predict(s, PULSE), s.poses)]
    full, faint = predicted_assessment(s, seg), predicted_assessment(s, seg, amplitude_scale=.002)
    assert full.bands["absolute"] is not None and faint.status["absolute"] != full.status["absolute"]


def test_infeasible_followups_are_listed_not_hidden():
    c = replace(NONE.constraints, f_min_hz=5e3, max_time_s=1e-3, max_energy_j=1e-9)
    p = AdaptivePlanner(scene(object_prior=BIG, constraints=replace(c, max_time_s=2., max_energy_j=1.)), [PULSE], stop=EASY)
    for q in scan_poses(8, seed=4):
        p.update(PULSE, q)
    p.scene = replace(p.scene, constraints=c)
    rows = p.followups()
    assert {r["kind"] for r in rows} >= {"longer_pulse", "low_frequency_multisine"}
    assert not any(r.get("predicted", {}).get("resolves") for r in rows)
    low = next(r for r in rows if r["kind"] == "low_frequency_multisine")
    assert low["blocked_by"] and "5e+03 Hz" in low["blocked_by"][0]


def test_followup_candidates_respect_the_bench():
    s = scene(object_prior=BIG)
    x = assess(sphere(.014, 5.8e7), prior=BIG, omega=np.array([1e4, 5e4]))
    for r in recommend(x):
        c = followup_candidate(s, r)
        p = predict(s, c)
        assert p.feasible, (r["kind"], p.violations)
        assert p.peak_a <= s.constraints.max_current_a
    assert followup_candidate(s, {"kind": "object_prior", "settings": {}}) is None
    huge = {"kind": "extended_window", "settings": {"half_period_s": 10.}}
    assert followup_candidate(s, huge) is None


def test_score_term_exists_only_with_a_prior_and_prefers_resolving_waveforms():
    cov = prior_covariance(NONE.library)
    plain = score(NONE, PULSE, cov)
    assert "identifiability" not in plain.metrics["terms"] and plain.metrics["absolute_relative_half_width"] is None
    s = scene(object_prior=BIG)
    a, b = score(s, PULSE, cov), score(s, LONG, cov)
    assert a.metrics["terms"]["identifiability"] < b.metrics["terms"]["identifiability"] <= 0
    assert np.isclose(a.utility-a.metrics["terms"]["identifiability"], plain.utility)
    off = score(s, PULSE, cov, weights={"identifiability": 0.})
    assert np.isclose(off.utility, plain.utility)
    assert absolute_half_width(NONE, [(predict(NONE, PULSE), NONE.poses)]) == 1.0


def test_search_space_grows_only_with_a_prior():
    top = [1., 1., .5, .999]
    assert decode(NONE, "pulse", top).params["samples"] == 8192 and decode(NONE, "pulse", top).params["width_s"] <= 3.01e-4
    s = scene(object_prior=BIG)
    assert decode(s, "pulse", top).params["samples"] == 65536 and decode(s, "pulse", top).params["width_s"] > 4e-3


@pytest.mark.parametrize("search", [deterministic_baseline, bayesian_optimise])
def test_search_finds_a_resolving_pulse_when_told_about_the_object(search):
    s = scene(object_prior=BIG)
    r = search(s, kinds=("pulse",), budget=30)
    p = predict(s, r["candidate"])
    assert r["score"].feasible
    assert absolute_half_width(s, [(p, s.poses)]) < absolute_half_width(s, [(predict(s, PULSE), s.poses)])


def test_prediction_agrees_with_a_real_assessment_of_the_same_kind_of_data():
    s = scene(object_prior=BIG)
    a = predicted_assessment(s, [(predict(s, PULSE), s.poses)])
    assert a.bands["absolute_real"] is None and a.ranges.unobservable_slow is not None
    with pytest.raises(ValueError):
        predicted_assessment(s, [])


# ------------------------------------------------------------ validator

T = np.geomspace(9e-6, 5e-4, 18)


def result(assessment, *, zeta=(5e3, 5e4), c=(1e-6, 1e-6), domain="td", identified=True, dc=None):
    m = TensorDSRF(np.array(zeta), np.array(c)[:, None, None]*np.eye(3), np.zeros((3, 3)), (2e3, 1e5), domain)
    q = {} if assessment is None else {
        "identifiability": dict(assessment.to_dict(), recommendations=recommend(assessment)), "absolute_identified": identified}
    return MPTResult("TD-MPT", "td", T, m.td(T), np.full((18, 6), 1e-9), "table", quality=q, model=m, dc_limit=dc)


def fine():
    return assess(sphere(.007, 3e7), prior=SMALL, omega=np.array([1e4, 5e4]))


def test_validator_passes_a_clean_result_and_blocks_an_unassessed_one():
    v = validate_relaxation(result(fine()))
    assert v["passed"] and v["blocking"] == [] and v["ranges"]["observable"][0] > 0 and not v["physical_accuracy_validated"]
    none = validate_relaxation(result(None))
    assert not none["passed"] and none["flags"] == ["IDENTIFIABILITY_NOT_ASSESSED"]


def test_validator_flags_every_unsafe_state():
    w = np.array([1e4, 5e4])
    slow = assess(sphere(.014, 5.8e7), prior=BIG, omega=w)
    v = validate_relaxation(result(slow, identified=False))
    assert {"UNOBSERVABLE_SLOW_RANGE", "ABSOLUTE_SPECTRUM_UNIDENTIFIED"} <= set(v["flags"]) and not v["passed"]
    assert len(v["recommendations"]) >= 4
    free = validate_relaxation(result(assess(sphere(.007, 3e7), omega=w), identified=False))
    assert "UNBOUNDED_SLOW_RELAXATION" in free["blocking"]
    wrong = assess(sphere(.009, 5.8e7), prior=sphere_prior(.004, 5.8e7), omega=w)
    assert "PRIOR_CONTRADICTED" in validate_relaxation(result(wrong, identified=False))["blocking"]
    big = validate_relaxation(result(fine(), c=(1e-5, 1e-5)))
    assert "AMPLITUDE_ABOVE_BOUND" in big["blocking"]
    outside = validate_relaxation(result(fine(), zeta=(1e3, 5e4)))
    assert {"TERMS_OUTSIDE_PHYSICS", "TERMS_NOT_RECONSTRUCTED"} <= set(outside["flags"])
    fast = validate_relaxation(result(fine(), zeta=(5e4, 5e7)))
    assert "TERMS_NOT_RECONSTRUCTED" in fast["flags"] and fast["passed"]
    hidden = replace(slow, bounds=replace(slow.bounds, upper_hard=1e3))
    assert "SLOWEST_MODE_UNSEEN" in validate_relaxation(result(hidden))["flags"]
    assert all(f in RELAXATION_FLAGS for f in RELAXATION_BLOCKING)
    mix = replace(fine(), tests={"consistency": {"inconsistent": True}})
    assert "DATA_SETS_CONTRADICT" in validate_relaxation(result(mix))["blocking"]
    misfit = result(fine())
    misfit.quality["relaxation"] = {"ok": False}
    assert "RELAXATION_MODEL_MISFIT" in validate_relaxation(misfit)["blocking"]
    part = replace(fine(), status=dict(fine().status, absolute="partially_identified"))
    assert "PART_OF_BAND_IDENTIFIED" in validate_relaxation(result(part))["flags"]
    magnetic = replace(fine(), bounds=replace(fine().bounds, dc_max_m3=1e-7))
    assert "DC_LIMIT_ASSUMED" in validate_relaxation(result(magnetic, dc=np.zeros((3, 3))))["flags"]
    assert "DC_LIMIT_ASSUMED" not in validate_relaxation(result(fine(), dc=np.zeros((3, 3))))["flags"]


def test_validator_checks_the_fem_bank():
    x = fine()
    bad = {"cases": [{"status": "USED", "respects_physics_bound": False}], "envelope_rad_s": [1e3, 2e3],
           "qualified_envelope_rad_s": None}
    y = replace(x, bounds=replace(x.bounds, fem=bad, upper_hard=5e3))
    flags = validate_relaxation(result(y))["flags"]
    assert {"FEM_BANK_BELOW_BOUND", "FEM_BANK_DISAGREES"} <= set(flags)
    assert y.bounds.plausible_slowest()["fem_rad_s"] is None
