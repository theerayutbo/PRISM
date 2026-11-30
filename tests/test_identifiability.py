import json
from dataclasses import replace

import numpy as np
import pytest

from prism.analytic import sphere_relaxations, sphere_spectrum
from prism.identifiability import (IDENTIFIED, PARTIAL, UNIDENTIFIED, Limits, Profile, assess, candidate_rates, decay_block,
                                   fit_profile, join, observable_rates, prior_test, quantity_intervals, recommend,
                                   spectrum_block, spectrum_weights, term_flags)
from prism.pulse import rect_factor
from prism.relaxation_bounds import rate_bounds
from .td_case import sphere_prior

T = np.geomspace(9e-6, 5e-4, 18)
W = np.geomspace(2.5e3, 1e5, 5)


def weight(z):
    return rect_factor(z, 2e-4)/(1+np.exp(-np.minimum(z*1.05e-3, 700)))


def sphere(a, s, *, sigma=1e-5, seed=0, t=T, w=weight, dc=0.0):
    z, c, _ = sphere_relaxations(a, s, 1., 1500)
    y = (c*w(z)*z*np.exp(-np.minimum(t[:, None]*z, 700))).sum(1)
    return decay_block(t, y+sigma*np.random.default_rng(seed).normal(size=len(t)), np.full(len(t), sigma), weight=w,
                       dc_limit=dc)


def truth_decay(a, s, t):
    z, c, _ = sphere_relaxations(a, s, 1., 1500)
    return (c*z*np.exp(-t[:, None]*z)).sum(1)


def spectrum(a, s, f, sigma=2e-8, seed=1, dc=None):
    rng = np.random.default_rng(seed)
    y = sphere_spectrum(2*np.pi*f, a, s)+sigma*(rng.normal(size=len(f))+1j*rng.normal(size=len(f)))
    return spectrum_block(f, y, sigma, dc_limit=dc)


# ------------------------------------------------------------ intervals

@pytest.mark.parametrize("a,s,sigma", [(.005, 3e7, 1e-4), (.007, 3e7, 1e-5), (.009, 5.8e7, 1e-5)])
def test_intervals_cover_the_truth_at_their_level(a, s, sigma):
    b = rate_bounds(sphere_prior(a, s))
    ref, dec, t = sphere_spectrum(W, a, s), truth_decay(a, s, T[[2, 8, 13]]), T[[2, 8, 13]]
    hits = []
    for k in range(25):
        q = quantity_intervals(sphere(a, s, sigma=sigma, seed=k), low_rate=b.lower, omega=W, t_s=t, cap=b.amplitude_max_m3)
        for name, v in (("real", ref.real), ("imag", ref.imag), ("decay", dec)):
            hits.append((q[name].low <= v) & (v <= q[name].high))
    assert np.mean(np.concatenate(hits)) > .92


def test_intervals_do_not_depend_on_the_candidate_density():
    b = rate_bounds(sphere_prior(.007, 3e7))
    d = sphere(.007, 3e7)
    h = [quantity_intervals(d, low_rate=b.lower, omega=W, cap=b.amplitude_max_m3, per_decade=n)["real"].half_width
         for n in (16, 32)]
    assert np.allclose(h[0], h[1], rtol=.15)


def test_residuals_above_noise_widen_and_never_narrow():
    b = rate_bounds(sphere_prior(.007, 3e7))
    d = sphere(.007, 3e7)
    bent = replace(d, b=d.b+np.random.default_rng(0).normal(size=len(d.b))*8)
    p, q = (fit_profile(x, low_rate=b.lower, cap=b.amplitude_max_m3) for x in (d, bent))
    assert p.birge < 4 and q.birge > 10
    w = spectrum_weights(p.z, 2e4)[0]
    assert np.diff(q.functional(w)[::2]) > 3*np.diff(p.functional(w)[::2])
    quiet = replace(d, b=p.a[:, :p.k]@p.x[:p.k])
    assert Profile(quiet, p.z, cap=b.amplitude_max_m3).birge == 1.0


def test_cap_is_an_exact_constraint_and_unseen_rates_are_unbounded_without_it():
    d = sphere(.014, 5.8e7)
    z = candidate_rates(1., 1e7)
    free, capped = Profile(d, z), Profile(d, z, cap=1e-4)
    assert np.isinf(free.functional(np.ones(len(z)))[2])
    assert capped.functional(np.ones(len(z)))[2] <= 1.01e-4 and capped.c.sum() <= 1.01e-4
    with pytest.raises(ValueError):
        free.functional(np.ones(3))
    with pytest.raises(ValueError, match="DC"):
        free.functional(np.ones(len(z)), offset=1.0)


def test_a_failing_solver_gives_no_bound_instead_of_a_tight_one(monkeypatch):
    b = rate_bounds(sphere_prior(.007, 3e7))
    p = fit_profile(sphere(.007, 3e7), low_rate=b.lower, cap=b.amplitude_max_m3)
    w = spectrum_weights(p.z, 2e4)[0]
    lo, c, hi = p.functional(w)
    assert lo < c < hi and np.isfinite(hi-lo)
    monkeypatch.setattr(p, "_allowed", lambda x, r: False)
    assert np.isinf(p.functional(w)[0]) and np.isinf(p.functional(w)[2])
    monkeypatch.undo()

    def stuck(*a, **k):
        raise RuntimeError("maximum iterations")
    monkeypatch.setattr(p, "_solve", stuck)
    assert np.isinf(p.functional(w)[2])


def test_interval_agrees_with_an_independent_solver():
    """Same convex problem through SLSQP: maximise and minimise Re at one frequency."""
    from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize
    b = rate_bounds(sphere_prior(.007, 3e7))
    p = fit_profile(sphere(.007, 3e7, sigma=1e-4), low_rate=b.lower, high_rate=2e6, cap=b.amplitude_max_m3, per_decade=4)
    w = spectrum_weights(p.z, 2e4)[0]
    lo, c, hi = p.functional(w)
    k, scale = len(w), np.abs(w).max()*b.amplitude_max_m3
    # Amplitudes in units of the cap; chi2 and cap as constraints.
    kern = p.a*p.norm*b.amplitude_max_m3
    x0 = p.x/p.norm/b.amplitude_max_m3
    chi = NonlinearConstraint(lambda x: np.sum((kern@x-p.b)**2), 0, p.best+p.delta, jac=lambda x: 2*(kern@x-p.b)@kern)
    cap = LinearConstraint(np.ones(k), -np.inf, 1.0)
    for sign, want in ((1, lo), (-1, hi)):
        r = minimize(lambda x: sign*w@x*b.amplitude_max_m3/scale, x0, jac=lambda x: sign*w*b.amplitude_max_m3/scale,
                     bounds=[(0, None)]*k, constraints=[chi, cap], method="SLSQP", options={"maxiter": 2000, "ftol": 1e-12})
        got = w@r.x*b.amplitude_max_m3
        assert np.sum((kern@r.x-p.b)**2) <= (p.best+p.delta)*1.001
        # SLSQP may stop early, so it can only be inside; ours must not be narrower.
        assert sign*(got-want) >= -.02*(hi-lo)


# ------------------------------------------------------------ assessment

def test_without_prior_slow_terms_are_never_treated_as_absent():
    """Even a small fast object, whose decay looks complete, gets no absolute spectrum."""
    for a, s in ((.004, 1e7), (.007, 3e7), (.014, 5.8e7)):
        x = assess(sphere(a, s), omega=W, t_s=T[[2, 8]])
        assert x.status["absolute_real"] == UNIDENTIFIED and x.bands["absolute_real"] is None
        assert x.ranges.unobservable_slow[0] == 0 and x.ranges.excluded_slow_below is None
        assert np.isinf(x.missing_decades) and any("no object prior" in r for r in x.reasons)
        # The observable range does not reach far below the window, whatever the fit says.
        assert x.ranges.observable[0] > .5/T[-1]


def test_ranges_are_reported_separately_and_do_not_overlap():
    x = assess(sphere(.014, 5.8e7), prior=sphere_prior(.014, 5.8e7), omega=W, t_s=T[[2, 8]])
    r = x.ranges
    true = np.pi**2/(4e-7*np.pi*5.8e7*.014**2)
    assert r.excluded_slow_below == r.unobservable_slow[0] < true < r.unobservable_slow[1]
    assert r.unobservable_slow[1] == r.observable[0] < r.observable[1] == r.unobservable_fast[0]
    assert np.isinf(r.unobservable_fast[1])
    assert x.status["absolute_real"] == PARTIAL and x.missing_decades > .3 and not x.identified
    flags = term_flags([100., 1e3, 5e4, 1e8], r)
    assert flags == ["excluded_by_physics", "unobservable_slow", "observable", "unobservable_fast"]
    assert term_flags([1e3], r.to_dict()) == ["unobservable_slow"]
    json.dumps(x.ranges.to_dict()["limit_m3"], allow_nan=False)


def test_hidden_mode_in_the_unobservable_range_really_is_hidden():
    """Physics check of the claim: add a mode there, the fit stays as good; add one in the
    observable range above the threshold, it does not."""
    a, s = .014, 5.8e7
    x = assess(sphere(a, s), prior=sphere_prior(a, s), omega=W)
    b = rate_bounds(sphere_prior(a, s))
    z = candidate_rates(b.lower, 1e7)
    p = Profile(sphere(a, s), z, cap=3*b.amplitude_max_m3)
    for rate, seen in ((1.2*b.lower, False), (5e4, True)):
        i = int(np.argmin(abs(np.log(z/rate))))
        # Data with the extra term, fitted with and without candidates near it.
        extra = replace(sphere(a, s), b=sphere(a, s).b+p.a[:, i]*p.norm[i]*x.ranges.threshold_m3)
        near = np.abs(np.log10(z/z[i])) <= .25
        gain = Profile(extra, z[~near], cap=3*b.amplitude_max_m3).best-Profile(extra, z, cap=3*b.amplitude_max_m3).best
        assert (gain > 6) == seen, (rate, gain)
        assert (x.ranges.observable[0] <= rate <= x.ranges.observable[1]) == seen


def test_prior_identifies_a_small_object_and_shrinks_the_slow_range():
    none = assess(sphere(.007, 3e7), omega=W)
    x = assess(sphere(.007, 3e7), prior=sphere_prior(.007, 3e7), omega=W, t_s=T[[2, 6]])
    assert x.identified and x.ranges.unobservable_slow is None and x.missing_decades == 0
    assert x.assumptions and recommend(x) == []
    ref = sphere_spectrum(W, .007, 3e7).real
    c = x.curves["mean"]["real"]
    assert np.all((c.low <= ref) & (ref <= c.high)) and np.max(c.half_width/abs(sphere_spectrum(W, .007, 3e7))) < .1
    assert none.status["absolute_real"] == UNIDENTIFIED


@pytest.mark.parametrize("scale", [.3, .5, .7])
def test_a_prior_that_the_data_refute_is_dropped(scale):
    x = assess(sphere(.009, 5.8e7), prior=sphere_prior(.009*scale, 5.8e7), omega=W)
    assert x.prior_test["contradicted"] and x.status["absolute_real"] == UNIDENTIFIED
    assert x.ranges.excluded_slow_below is None and x.assumptions == ()
    rec = recommend(x)
    assert next(r for r in rec if r["kind"] == "object_prior")["why"].startswith("re-check")


def test_true_priors_are_not_refuted_by_noise():
    b = rate_bounds(sphere_prior(.007, 3e7))
    assert not any(prior_test(sphere(.007, 3e7, seed=k), b)["contradicted"] for k in range(20))


def test_a_spectrum_measures_the_real_part_without_a_prior():
    f = np.geomspace(2e3, 9e4, 10)
    x = assess(spectrum(.014, 5.8e7, f), omega=2*np.pi*f[[0, 4, 9]])
    assert x.status["absolute_real"] == IDENTIFIED
    assert x.ranges.unobservable_slow[0] == 0          # slower terms are still not excluded
    c = x.curves["mean"]["real"]
    ref = sphere_spectrum(2*np.pi*f[[0, 4, 9]], .014, 5.8e7).real
    assert np.all((c.low <= ref) & (ref <= c.high))


@pytest.mark.parametrize("a,s", [(.009, 5.8e7), (.014, 5.8e7)])
def test_low_frequency_data_resolve_the_pulse(a, s):
    f = np.geomspace(100, 2e3, 6)
    td = sphere(a, s, dc=None)
    both = assess(join([td, spectrum(a, s, f)]), omega=W)
    assert both.status["absolute_real"] == IDENTIFIED
    ref = sphere_spectrum(W, a, s).real
    c = both.curves["mean"]["real"]
    assert np.max(abs(c.best/ref-1)) < .02
    assert both.ranges.unobservable_slow[1] < assess(td, omega=W).ranges.unobservable_slow[1]/3


def test_dc_limit_is_required_for_an_absolute_pulse_spectrum():
    x = assess(sphere(.007, 3e7, dc=None), prior=sphere_prior(.007, 3e7), omega=W)
    assert x.status["absolute_real"] == UNIDENTIFIED and x.status["imaginary"] != UNIDENTIFIED
    assert any("DC limit" in r for r in x.reasons)


def test_join_shares_one_dc_unknown_and_refuses_contradictions():
    f = np.geomspace(100, 2e3, 4)
    a, b = spectrum(.01, 2e7, f), spectrum(.01, 2e7, f*3)
    assert join([a, b]).offset.shape[1] == 1 and join([a, sphere(.01, 2e7, dc=None)]).domains == ("fd", "td")
    with pytest.raises(ValueError, match="DC"):
        join([a, spectrum(.01, 2e7, f, dc=0.0)])
    with pytest.raises(ValueError, match="DC"):
        join([spectrum(.01, 2e7, f, dc=0.0), spectrum(.01, 2e7, f, dc=1e-6)])
    with pytest.raises(ValueError):
        join([])


def test_worst_component_decides():
    good, bad = sphere(.007, 3e7), sphere(.007, 3e7, sigma=3e-3)
    b = rate_bounds(sphere_prior(.007, 3e7))
    x = assess({"mean": good, "xx": good, "yy": bad}, bounds=b, omega=W)
    assert x.status["absolute_real"] != IDENTIFIED
    assert assess({"mean": good, "xx": good}, bounds=b, omega=W).status["absolute_real"] == IDENTIFIED


# ------------------------------------------------------------ recommendations

def case(a=.014, s=5.8e7, prior=True):
    return assess(sphere(a, s), prior=sphere_prior(a, s) if prior else None, omega=W, t_s=T[[2, 8]])


def test_recommendations_target_the_physics_bound():
    x = case()
    rows = {r["kind"]: r for r in recommend(x)}
    assert set(rows) == {"extended_window", "longer_pulse", "low_frequency_stepped_sine", "low_frequency_multisine"}
    low = x.bounds.lower
    assert np.isclose(rows["extended_window"]["settings"]["last_gate_s"], 1/low)
    assert rows["longer_pulse"]["settings"]["width_s"] > 5e-4
    f = rows["low_frequency_multisine"]["settings"]["frequencies_hz"]
    assert f[0] < low/(2*np.pi) < f[-1]
    assert not rows["low_frequency_multisine"]["feasible"] and "100 Hz" in rows["low_frequency_multisine"]["blocked_by"][0]
    assert rows["low_frequency_multisine"]["partially_useful"]
    assert all(q >= 100 for q in rows["low_frequency_multisine"]["feasible_frequencies_hz"])


def test_infeasible_recommendations_stay_visible_with_their_reason():
    rows = {r["kind"]: r for r in recommend(case(), Limits(max_window_s=5e-4, max_pulse_s=1e-4, f_min_hz=1e3))}
    assert len(rows) == 4 and not any(r["feasible"] for r in rows.values())
    assert all(r["blocked_by"] for r in rows.values())
    assert recommend(case(), coil_tau_s=1.0)[1]["why"]
    with pytest.raises(ValueError):
        Limits(f_min_hz=0)


def test_partial_status_alone_triggers_recommendations():
    """No named slow range, yet the real part is too uncertain: measure more anyway."""
    x = case(.007, 3e7)
    assert recommend(x) == []
    y = replace(x, status=dict(x.status, absolute_real=PARTIAL))
    assert {"extended_window", "longer_pulse"} <= {r["kind"] for r in recommend(y)}


def test_no_prior_asks_for_one_first_or_for_low_frequencies():
    rows = recommend(case(prior=False))
    assert {"object_prior", "low_frequency_multisine", "longer_pulse"} <= {r["kind"] for r in rows}
    assert next(r for r in rows if r["kind"] == "extended_window")["why"].endswith("does not close the range")


def test_band_edges_are_interpolated_inside_the_sampled_axis():
    from prism.identifiability import _run
    ax = np.array([1., 10., 100., 1000.])
    lo, hi = _run(ax, np.array([np.inf, .01, .01, 1.]), .1)
    assert lo == 10. and np.isclose(hi, 100*10**.5)
    assert _run(ax, np.full(4, np.inf), .1) is None and _run(ax, np.full(4, .05), .1) == (1., 1000.)


# ------------------------------------------------------------ input checks

def test_invalid_inputs():
    f = np.array([1e3, 2e3])
    for bad in (lambda: decay_block(T, np.ones(3), 1.), lambda: decay_block(T, np.ones(18), 0.),
                lambda: spectrum_block(f, np.ones(3), 1.), lambda: spectrum_block(f, np.ones(2)*np.nan, 1.),
                lambda: candidate_rates(5, 1), lambda: assess({}), lambda: assess(sphere(.007, 3e7), prior=3000.),
                lambda: observable_rates(sphere(.007, 3e7), low=1e3, threshold=-1)):
        with pytest.raises(ValueError):
            bad()
