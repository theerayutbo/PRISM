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
    wp, wq = (spectrum_weights(v.z, 2e4)[0] for v in (p, q))
    assert np.diff(q.functional(wq)[::2]) > 3*np.diff(p.functional(wp)[::2])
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


def test_possible_magnetism_keeps_the_real_part_open():
    """dc_limit = 0 is an assumption. If the stated object may be magnetic, M(0) may be
    anything up to the sphere's, and a pulse cannot tell."""
    from prism.relaxation_bounds import Quantity
    p = replace(sphere_prior(.007, 3e7), relative_permeability=Quantity(1., 1.5, "grade", "assumed", 1.))
    b = rate_bounds(p)
    d = replace(sphere(.007, 3e7), dc=(0., 0., b.dc_max_m3))
    x = assess(d, bounds=b, omega=W, t_s=T[[2, 6]])
    assert x.status["absolute_real"] != IDENTIFIED and x.bands["absolute"] is None
    c = x.curves["mean"]["real"]
    assert np.all(c.high-c.low > b.dc_max_m3) and any("magnetic" in r for r in x.reasons)
    with pytest.raises(ValueError, match="range"):
        decay_block(T, np.ones(18), 1., dc_limit=1., dc_range=(0., .5))


def test_prior_is_tested_on_every_value_not_on_their_mean():
    """One direction refutes the prior; averaged with two quiet ones it would not."""
    b = rate_bounds(sphere_prior(.009, 2e7))
    loud, quiet = sphere(.009, 5.8e7), sphere(.009, 2e7, sigma=.3)
    assert prior_test({"p1": loud, "p2": quiet, "p3": quiet}, b)["contradicted"]
    assert not prior_test({"p1": quiet, "p2": quiet, "p3": quiet}, b)["contradicted"]
    many = {f"p{i}": sphere(.0075, 3e7, seed=i, sigma=2e-3) for i in range(3)}
    t = prior_test(many, b)
    assert t["sum"] >= max(t["delta_chi2"].values())


def test_spectrum_with_an_impossible_dc_limit_refutes_a_nonmagnetic_prior():
    f = np.geomspace(100, 9e4, 14)
    z, c, _ = sphere_relaxations(.007, 1e7, 3., 1500)
    dc = 4*np.pi*.007**3*2/5
    x = 1j*2*np.pi*f[:, None]/z
    y = dc-((x/(1+x))*c).sum(1)
    d = spectrum_block(f, y+2e-9*np.random.default_rng(0).normal(size=14), 2e-9)
    t = prior_test(d, rate_bounds(sphere_prior(.007, 1e7)))
    assert t["contradicted"]


def test_data_sets_of_two_objects_identify_nothing():
    f = np.geomspace(200, 9e4, 10)
    td, other, same = sphere(.007, 3e7, dc=None), spectrum(.014, 5.8e7, f), spectrum(.007, 3e7, f)
    good = assess(join([td, same]), omega=W, t_s=T[[2, 8]], parts=[{"mean": td}, {"mean": same}])
    assert not good.tests["consistency"]["inconsistent"] and good.status["absolute"] == IDENTIFIED
    bad = assess(join([td, other]), omega=W, t_s=T[[2, 8]], parts=[{"mean": td}, {"mean": other}])
    assert bad.tests["consistency"]["inconsistent"] and bad.bands["absolute"] is None
    assert bad.status["absolute"] == UNIDENTIFIED and bad.status["step_decay"] == UNIDENTIFIED
    assert any(r["kind"] == "repeat_on_one_object" for r in recommend(bad))


@pytest.mark.parametrize("sigma", [1e-3, 1e-4, 1e-5])
def test_single_pole_objects_are_covered_too(sigma):
    """Few-pole spectra fall between coarse grid points; spheres would not show that."""
    z0, c0 = 8.1e3, 2*np.pi*.0095**3
    b = rate_bounds(sphere_prior(.0105, 5.8e7))
    ref = -c0*(1j*W/z0)/(1+1j*W/z0)
    hit = []
    for k in range(15):
        y = c0*weight(np.array([z0]))[0]*z0*np.exp(-T*z0)+sigma*np.random.default_rng(k).normal(size=18)
        q = quantity_intervals(decay_block(T, y, np.full(18, sigma), weight=weight, dc_limit=0.), low_rate=b.lower, omega=W,
                               cap=b.amplitude_max_m3)
        hit.append((q["real"].low <= ref.real) & (ref.real <= q["real"].high))
        hit.append((q["imag"].low <= ref.imag) & (ref.imag <= q["imag"].high))
    assert np.mean(hit) > .88


def test_imaginary_part_belongs_to_the_absolute_spectrum():
    x = case(.007, 3e7)
    assert x.bands["absolute"][0] >= max(x.bands["absolute_real"][0], x.bands["imaginary"][0])*(1-1e-9)
    assert x.bands["absolute"][1] <= min(x.bands["absolute_real"][1], x.bands["imaginary"][1])*(1+1e-9)


def test_weak_axis_is_reported_on_its_own():
    """Tensor-level identification refers to the strongest value; the weak one is flagged."""
    strong, weak = sphere(.007, 3e7), sphere(.0028, 3e7, sigma=3e-3)
    b = rate_bounds(sphere_prior(.007, 3e7))
    x = assess({"mean": strong, "p1": strong, "p2": strong, "p3": weak}, bounds=b, omega=W, t_s=T[[2, 6]])
    assert x.principal["p1"]["absolute_real"] == IDENTIFIED and x.principal["p3"]["absolute_real"] != IDENTIFIED
    assert any("p3" in r for r in x.reasons)


def beyond_the_receiver(sigma):
    """8 mm sphere at 4e6 S/m plus a term at 6e5 rad/s that the receiver (pole 1e5 Hz) does
    not pass, stated as an 8.5 mm sphere. The total stays below the cap, so the prior holds."""
    pole = 2*np.pi*1e5

    def w(z):
        return np.where(z < .5*pole, weight(z), 0.0)
    slow_z, slow_c, _ = sphere_relaxations(.008, 4e6, 1., 200)
    zz, cc = np.r_[slow_z, 6e5], np.r_[slow_c, 1.2e-6]
    zz, cc = zz[np.argsort(zz)], cc[np.argsort(zz)]
    t = np.geomspace(2e-5, 5e-4, 16)
    y = (cc*w(zz)*zz*np.exp(-np.minimum(t[:, None]*zz, 700))).sum(1)
    b = rate_bounds(sphere_prior(.0085, 4e6))
    assert cc.sum() < b.amplitude_max_m3
    om = np.geomspace(5e3, 4.5e4, 4)
    ref = -(cc*(1j*om[:, None]/zz)/(1+1j*om[:, None]/zz)).sum(1)
    d = decay_block(t, y+sigma*np.random.default_rng(0).normal(size=16), np.full(16, sigma), weight=w, dc_limit=0.)
    return d, b, om, ref


def test_rates_beyond_the_receiver_stay_in_the_interval():
    """Relaxations that leave no trace in the gates are limited by the cap, not by nothing.
    Dropped from the intervals, they let Im look identified with the truth outside."""
    d, b, om, ref = beyond_the_receiver(1e-5)
    x = assess(d, bounds=b, omega=om)
    assert not x.tests["prior"]["contradicted"]
    c = x.curves["mean"]
    for n, v in (("real", ref.real), ("imag", ref.imag)):
        assert np.all((c[n].low <= v) & (v <= c[n].high)), n
    # No solver involved: the fit of least amplitude plus all that the cap leaves, put on a
    # rate without trace, fits exactly as well. The interval has to reach that spectrum.
    p = fit_profile(d, low_rate=b.lower, cap=b.amplitude_max_m3)
    hidden = np.flatnonzero(~p.seen)
    for i, q in enumerate(om):
        k = spectrum_weights(p.z, q)[1]
        c_max = p.c.copy()
        c_max[hidden[np.argmax(np.abs(k[hidden]))]] += b.amplitude_max_m3-p.c.sum()
        assert np.sum((d.design(p.z)@c_max-d.b)**2) <= p.best+p.delta
        low, high = c["imag"].low[i], c["imag"].high[i]
        assert low-.02*(high-low) <= k@c_max <= high


def test_nothing_is_identified_outside_the_measured_window():
    f = np.geomspace(2e3, 9e4, 10)
    d = spectrum(.007, 3e7, f)
    w = 2*np.pi*np.array([500., 2e4, 3e5, 1e6])
    x = assess(d, omega=w, t_s=np.array([1e-8, 1e-5, 1e-2]))
    c = x.curves["mean"]
    for n in ("real", "imag"):
        assert [v == UNIDENTIFIED for v in c[n].status] == [True, False, True, True]
    assert c["decay"].status[0] == c["decay"].status[2] == UNIDENTIFIED
    assert any("faster than" in a for a in x.assumptions)


def test_open_dc_limit_asks_for_a_spectrum_not_for_averaging():
    from prism.relaxation_bounds import Quantity
    p = replace(sphere_prior(.007, 3e7), relative_permeability=Quantity(1., 1.5, "grade", "assumed", 1.))
    b = rate_bounds(p)
    x = assess(replace(sphere(.007, 3e7), dc=(0., 0., b.dc_max_m3)), bounds=b, omega=W, t_s=T[[2, 6]])
    kinds = {r["kind"] for r in recommend(x)}
    assert {"low_frequency_stepped_sine", "low_frequency_multisine", "object_prior"} <= kinds and "more_signal" not in kinds


def test_fast_side_is_named_only_where_it_can_account_for_the_width():
    """A noisy axis is too wide on its own: averaging, not earlier gates. Behind the receiver
    at high noise the fast side can account for the width: both, for pulse data."""
    good, bad = sphere(.007, 3e7), sphere(.007, 3e7, sigma=3e-3)
    noisy = assess({"mean": good, "xx": good, "yy": bad}, bounds=rate_bounds(sphere_prior(.007, 3e7)), omega=W)
    assert noisy.ranges.unobservable_slow is None and noisy.status["absolute"] != IDENTIFIED
    assert not any("faster than" in r for r in noisy.reasons)
    assert [r["kind"] for r in recommend(noisy)] == ["more_signal"]
    d, b, om, _ = beyond_the_receiver(1e-3)
    fast = assess(d, bounds=b, omega=om)
    assert fast.ranges.unobservable_slow is None and fast.status["absolute"] != IDENTIFIED
    assert any("faster than" in r for r in fast.reasons)
    assert {r["kind"] for r in recommend(fast)} == {"more_signal", "earlier_gates", "higher_frequency"}


def test_spectra_are_not_asked_for_earlier_gates():
    """A spectrum whose real part is limited by the fast side gets higher frequencies only."""
    x = assess(spectrum(.007, 3e7, np.geomspace(100, 2e4, 12)), bounds=rate_bounds(sphere_prior(.007, 3e7)),
               omega=2*np.pi*np.array([100, 1e3, 2e4]))
    assert x.ranges.unobservable_slow is None and x.status["absolute_real"] != IDENTIFIED
    assert any("faster than" in r for r in x.reasons)
    assert {r["kind"] for r in recommend(x)} == {"more_signal", "higher_frequency"}


def test_bounds_that_do_not_follow_from_their_prior_are_refused():
    b = rate_bounds(sphere_prior(.007, 3e7))
    for bad in (replace(b, lower_hard=2*b.lower_hard), replace(b, fem={"envelope_rad_s": [1e3, 2e3]})):
        with pytest.raises(ValueError):
            assess(sphere(.007, 3e7), bounds=bad, omega=W)


def test_untestable_prior_is_not_called_contradicted_by_data():
    x = assess(sphere(.007, 3e7), bounds=rate_bounds(sphere_prior(.007, 3e7)), omega=W,
               test_prior={"contradicted": True, "reason": "no signal", "delta_chi2": {}, "dc": {}})
    assert any("cannot be tested" in r for r in x.reasons) and not any("contradict" in r for r in x.reasons)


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
    assert x.tests["prior"]["contradicted"] and x.status["absolute_real"] == UNIDENTIFIED
    assert x.ranges.excluded_slow_below is None and not any("sphere" in q for q in x.assumptions)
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
    assert both.ranges.unobservable_slow[1] < assess(td, omega=W).ranges.unobservable_slow[1]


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


def test_widest_interval_decides():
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
    """No named slow range, yet something is too uncertain: something is recommended."""
    x = case(.007, 3e7)
    assert recommend(x) == []
    for key in ("absolute", "absolute_real", "imaginary", "step_decay"):
        assert recommend(replace(x, status=dict(x.status, **{key: PARTIAL})))


@pytest.mark.parametrize("a,s", [(.004, 2e6), (.0015, 3e6), (.0008, 5e6)])
def test_fast_objects_get_advice_on_the_fast_side(a, s):
    """The bound lies above the window: no longer pulses, and no crash."""
    z, c, _ = sphere_relaxations(a, s, 1., 400)
    d = decay_block(T, 1e-4*np.random.default_rng(0).normal(size=18)+(c*weight(z)*z*np.exp(-np.minimum(T[:, None]*z, 700))).sum(1),
                    np.full(18, 1e-4), weight=weight, dc_limit=0.)
    x = assess(d, prior=sphere_prior(a, s), omega=W, t_s=T[[2, 8]])
    rows = recommend(x)
    if x.bounds.lower > d.window[1]:
        assert {"earlier_gates", "higher_frequency"} <= {r["kind"] for r in rows}
        assert not {"extended_window", "longer_pulse"} & {r["kind"] for r in rows}
        assert any("above the window" in r for r in x.reasons)
    else:
        assert rows
    r = x.ranges
    assert r.unobservable_fast[0] >= (r.excluded_slow_below or 0)
    assert r.unobservable_slow is None or r.unobservable_slow[0] >= r.excluded_slow_below


def test_window_is_only_extended_when_that_reaches_further():
    for r in recommend(case()):
        if r["kind"] == "extended_window":
            assert r["settings"]["last_gate_s"] > T[-1]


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
