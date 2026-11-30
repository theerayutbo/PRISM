from dataclasses import replace

import numpy as np
import pytest

from prism.analytic import sphere_spectrum
from prism.multisine import analyse
from prism.simulate import scan_poses
from prism.waveform_model import (Candidate, Constraints, discriminability, entry_from_spectrum,
                                  information, predict, prior_covariance)
from prism.waveform_optimizer import (AdaptivePlanner, StopRule, bayesian_optimise, benchmark, decode,
                                      deterministic_baseline, DIMENSIONS, greedy_frequencies,
                                      random_search, rank_poses, realise_multisine, score)
from .fd_case import POS, bench, truth
from .wave_case import ZETA, library, scene

SC = scene()
PRIOR = prior_covariance(SC.library)
MS = Candidate("multisine", {"frequencies_hz": np.geomspace(500, 9e4, 8), "periods": 8, "amplitude_v": 1.})
SINE = Candidate("sine", {"frequencies_hz": np.geomspace(500, 9e4, 8), "periods": 8, "amplitude_v": 1.})
CHIRP = Candidate("chirp", {"f_start_hz": 400, "f_stop_hz": 9e4, "duration_s": .014, "periods": 8, "amplitude_v": 1.})
PULSE = Candidate("pulse", {"width_s": 8e-5, "drive_v": 1., "periods": 64})


# ------------------------------------------------------------ model

def test_library_projection_reproduces_sphere_spectra():
    w = np.geomspace(1e3, 1e6, 20)
    e = library()[1]
    x = 1j*w[:, None]/ZETA
    got = np.hstack([np.ones((20, 1)), -x/(1+x)])@e.theta[:, 0]
    want = sphere_spectrum(w, .007, 35e6)
    assert np.max(abs(got-want)) < .02*np.max(abs(want))


def test_predicted_sigma_matches_engine_noise():
    """Model noise against the real multisine engine on simulated raw records."""
    sc = scene(background=False)
    d = realise_multisine(sc, MS)
    b = bench()
    p = scan_poses(1)[0]
    s = []
    for k in range(12):
        rec = b.acquire(d.waveform(), p, truth().fd, POS, periods=9, rng=np.random.default_rng(k), kind="voltage")
        s.append(analyse(rec, d)["sigma_ohm"][:, 0])
    measured = np.sqrt(np.mean(np.square(s), axis=0))
    cal = np.abs(b.pair.receive_transfer(2*np.pi*d.frequency_hz)*b.front.rx_filter(2*np.pi*d.frequency_hz))
    measured = measured/cal
    pred = predict(sc, MS)
    # The prediction uses Schroeder phases (higher crest), so it may be pessimistic.
    ratio = pred.sigma/measured
    assert np.all((ratio > .6) & (ratio < 2.2))


def test_longer_averaging_and_more_drive_help():
    def err(**kw):
        return information(SC, predict(SC, Candidate("multisine", {**MS.params, **kw})), PRIOR)["expected_relative_error"]
    assert err(periods=32) < err(periods=8) < err(periods=3)
    assert err(amplitude_v=1.) < err(amplitude_v=.1)


def test_information_gain_increases_with_poses_and_rank_is_reported():
    a = information(SC, predict(SC, MS), PRIOR, poses=scan_poses(3))
    b = information(SC, predict(SC, MS), PRIOR, poses=scan_poses(12))
    assert b["information_gain_nats"] > a["information_gain_nats"] and a["pose_rank"] == 3 and b["pose_rank"] == 6


def test_pulse_cannot_see_static_tensor():
    p = predict(SC, PULSE)
    assert p.domain == "td" and np.all(p.rows[:, 0] == 0)


def test_size_nuisance_reduces_discriminability():
    p = predict(SC, MS)
    d = discriminability(SC, p)
    raw = []
    from prism.waveform_model import responses
    y = [responses(SC, p, e.theta) for e in SC.library]
    for i in range(3):
        for j in range(i):
            raw.append(np.linalg.norm(y[i]-y[j]))
    assert 0 < d["min_distance"] < min(raw) and d["pairs"] == 3


def test_identical_materials_are_not_separable():
    same = replace(SC, library=(SC.library[0], replace(SC.library[0], material="other")))
    assert discriminability(same, predict(same, MS))["min_distance"] < 1e-6*discriminability(SC, predict(SC, MS))["min_distance"]


@pytest.mark.parametrize("cand,violation", [
    (Candidate("multisine", {**MS.params, "amplitude_v": 2.}), "drive_voltage"),
    (Candidate("multisine", {**MS.params, "frequencies_hz": [50., 1e4]}), "frequency_range"),
    (Candidate("sine", {**SINE.params, "periods": 2000}), "time"),
    (Candidate("pulse", {"width_s": 8e-5, "drive_v": 5., "periods": 8}), "current"),
    (Candidate("pulse", {"width_s": 9e-4, "drive_v": .1, "periods": 8}), "pulse_too_long_for_period"),
    (Candidate("multisine", {**MS.params, "periods": 1}), "at_least_three_periods")])
def test_constraints_are_enforced(cand, violation):
    p = predict(SC, cand)
    assert violation in p.violations and not p.feasible
    assert not score(SC, cand, PRIOR).feasible


def test_receiver_headroom_and_energy_and_crest_limits():
    hot = replace(SC, mutual_h=1e-4)
    assert "receiver_headroom" in predict(hot, MS).violations
    tight = replace(SC, constraints=replace(SC.constraints, max_energy_j=1e-9, max_crest=1.1))
    v = predict(tight, MS).violations
    assert "energy" in v and "crest" in v


def test_invalid_candidate_kind_and_bad_chirp():
    with pytest.raises(ValueError):
        Candidate("noise", {})
    assert not predict(SC, Candidate("chirp", {"f_start_hz": 10., "f_stop_hz": 5., "duration_s": .01})).feasible


# ------------------------------------------------------------ search

def test_decode_stays_inside_limits():
    rng = np.random.default_rng(0)
    for kind, n in DIMENSIONS.items():
        for _ in range(30):
            c = decode(SC, kind, rng.random(n))
            p = predict(SC, c)
            assert "drive_voltage" not in p.violations and "pulse_drive" not in p.violations
            assert "frequency_range" not in p.violations, (kind, c.params)


def test_deterministic_baseline_is_reproducible_and_beats_its_own_rules():
    a = deterministic_baseline(SC, prior=PRIOR, budget=60)
    b = deterministic_baseline(SC, prior=PRIOR, budget=60)
    assert a["score"].utility == b["score"].utility and a["evaluations"] == 60
    assert a["score"].utility >= max(a["curve"][:12]) and a["score"].feasible
    assert not a["trained_model"] and set(a["per_kind"]) == {"sine", "pulse", "multisine", "chirp"}


def test_searches_use_exactly_the_matched_budget():
    for fn in (random_search, bayesian_optimise):
        r = fn(SC, prior=PRIOR, budget=40, seed=1)
        assert r["evaluations"] == 40 and len(r["curve"]) == 40 and np.all(np.diff(r["curve"]) >= 0)
        assert not r["trained_model"]
        again = fn(SC, prior=PRIOR, budget=40, seed=1)
        assert again["score"].utility == r["score"].utility


def test_benchmark_reports_all_methods_without_a_verdict():
    out = benchmark(SC, budget=30, seeds=(0, 1))
    assert set(out["summary"]) == {"deterministic_baseline", "random_search", "bayesian_optimisation"}
    assert 0 <= out["bo_wins_vs_random"] <= 2 and "physics model" in out["evidence_scope"]


def test_weights_change_the_choice():
    fast = deterministic_baseline(SC, prior=PRIOR, budget=60, weights={"time": 50.})
    slow = deterministic_baseline(SC, prior=PRIOR, budget=60, weights={"time": 0.})
    assert fast["score"].metrics["time_s"] < slow["score"].metrics["time_s"]
    with pytest.raises(ValueError):
        score(SC, MS, PRIOR, weights={"time": -1.})


def test_greedy_tone_selection_exposes_amplitude_sharing():
    f, g = greedy_frequencies(SC, 4, prior=PRIOR, pool=20)
    assert len(f) == 4 and len(set(f)) == 4
    best = int(np.argmax(g))+1
    assert best > 1                     # one tone cannot describe a relaxation spectrum
    weak = replace(SC, noise_v_per_rthz=1e-9, mutual_h=0.)
    assert greedy_frequencies(weak, 4, prior=PRIOR, pool=20)[1].max() > g.max()


def test_impossible_tone_count_is_reported():
    c = Candidate("multisine", {"frequencies_hz": np.linspace(100, 200, 16), "periods": 8, "amplitude_v": 1.})
    assert "tones_not_distinct" in predict(SC, c).violations


# ------------------------------------------------------------ sequential

def test_pose_ranking_prefers_new_directions():
    planner = AdaptivePlanner(SC, [MS])
    pose = scan_poses(6)
    for _ in range(3):
        planner.update(MS, pose[0])
    r = rank_poses(SC, MS, pose, planner.info)
    assert r[0]["candidate_index"] != 0
    assert next(v for v in r if v["candidate_index"] == 0)["information_gain_nats"] < r[0]["information_gain_nats"]


def test_planner_reaches_sufficiency_and_reports_no_probability():
    planner = AdaptivePlanner(SC, [MS, CHIRP], stop=StopRule(max_relative_error=.05, min_poses=6))
    pool = scan_poses(30, seed=4)
    assert planner.status()["action"] == "MEASURE" and "poses" in planner.status()["pending"]
    for _ in range(40):
        st = planner.status()
        if st["action"] != "MEASURE":
            break
        rec = planner.recommend(pool)
        assert rec["advisory_only"] and not rec["hardware_commanded"]
        planner.update(rec["candidate"], pool[rec["pose_index"]])
    st = planner.status()
    assert st["action"] == "STOP_SUFFICIENT" and st["probability_of_correct_material"] is None
    assert st["poses"] >= 6


def test_planner_stops_on_budget_when_goal_is_unreachable():
    planner = AdaptivePlanner(SC, [MS], stop=StopRule(max_relative_error=1e-12, max_time_s=.5))
    pool = scan_poses(4)
    for _ in range(20):
        if planner.status()["action"] != "MEASURE":
            break
        rec = planner.recommend(pool)
        planner.update(rec["candidate"], pool[rec["pose_index"]])
    assert planner.status()["action"] == "STOP_BUDGET"


def test_adaptive_poses_beat_repeating_one_pose():
    pool = scan_poses(20, seed=2)
    a, b = AdaptivePlanner(SC, [MS]), AdaptivePlanner(SC, [MS])
    for _ in range(8):
        r = a.recommend(pool)
        a.update(r["candidate"], pool[r["pose_index"]])
        b.update(MS, pool[0])
    assert a.status()["expected_relative_error"] < .5*b.status()["expected_relative_error"]


def test_planner_counts_only_waveforms_that_were_used():
    """Strong candidates on the shortlist must not vouch for weak data."""
    weak = Candidate("sine", {"frequencies_hz": [8e4, 9e4], "periods": 3, "amplitude_v": .001})
    planner = AdaptivePlanner(SC, [weak, MS, SINE], stop=StopRule(max_relative_error=10., min_poses=8))
    for p in scan_poses(20, seed=3):
        planner.update(weak, p)
    st = planner.status()
    assert st["min_material_distance"] < 5 and st["action"] != "STOP_SUFFICIENT"


def test_pulse_has_to_let_the_receiver_recover():
    assert "receiver_recovery" not in predict(SC, PULSE).violations
    slow = replace(SC, mutual_h=3e-5, rx_bandwidth_hz=1e5)
    p = predict(slow, PULSE)
    assert "receiver_recovery" in p.violations and p.rx_peak_v > 1 and p.detail["recovery_s"] > 8e-6
    # At extreme gain the object response alone overloads the converter at the first gate.
    for cand in (PULSE, MS, SINE, CHIRP):
        assert "receiver_headroom" in predict(replace(SC, rx_gain=50000., mutual_h=0.), cand).violations


def test_chirp_prediction_does_not_reuse_bins():
    def total(points):
        p = predict(SC, Candidate("chirp", {**CHIRP.params, "analysis_points": points}))
        return np.trace(p.spectral_information)
    assert total(60) < 1.4*total(20)


def test_snapped_tones_stay_inside_the_band():
    p = predict(SC, Candidate("multisine", {"frequencies_hz": [100., 1e3, 1e4], "periods": 8, "amplitude_v": 1.}))
    assert p.axis[0] >= SC.constraints.f_min_hz


def test_no_feasible_waveform_is_an_error():
    planner = AdaptivePlanner(replace(SC, constraints=Constraints(max_drive_v=1e-6)), [MS])
    with pytest.raises(ValueError):
        planner.recommend(scan_poses(2))


def test_realised_multisine_keeps_peak_voltage():
    d = realise_multisine(SC, MS)
    assert np.isclose(d.peak_v, 1.) and d.crest < 4
    with pytest.raises(ValueError):
        realise_multisine(SC, CHIRP)


def test_entry_projection_works_for_permeable_objects():
    w = np.geomspace(1e2, 1e7, 80)
    e = entry_from_spectrum("steel", "steel", w, sphere_spectrum(w, .005, 5e6, 50.)[:, None, None]*np.eye(3), ZETA)
    assert e.theta[0, 0] > 0 and np.isclose(e.theta[0, 0], sphere_spectrum(np.array([1.]), .005, 5e6, 50.)[0].real, rtol=.02)
