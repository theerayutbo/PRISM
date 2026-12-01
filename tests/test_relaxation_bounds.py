import json
from dataclasses import replace
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from prism.analytic import sphere_relaxations
from prism.fem_reference import upstream_validation_sweeps
from prism.relaxation_bounds import (NONMAGNETIC, UNIVERSAL_CONDUCTIVITY, WEAKLY_MAGNETIC, ObjectPrior, Quantity, bounds_with_fem, checked_bounds,
                                     fem_constraints, fem_mesh_path, mesh_outer_radius, rate_bounds, slowest_significant,
                                     sphere_slowest)
from .fem_data import ROOT, requires_mesh

MU0 = 4e-7*np.pi
EXACT = Quantity(1., 1., "exactly nonmagnetic", "assumed", 1.0)


def prior(a=.007, s=3e7, mu=EXACT, **kw):
    return ObjectPrior(Quantity.around(a, .02, "calliper"), mu, None if s is None else Quantity.around(s, .03, "meter"), **kw)


def exact(a, s, mu=1.0):
    """Hard values, no uncertainty."""
    q = lambda v: Quantity(v, v, "exact", "assumed", 1.0)     # noqa: E731
    return ObjectPrior(q(a), q(mu), q(s), q(a))


@pytest.mark.parametrize("mu", [1.0, 2.0, 20.0, 150.0])
def test_sphere_bound_is_exact_for_the_sphere_itself(mu):
    a, s = .006, 1.5e7
    b = rate_bounds(exact(a, s, mu))
    z, c, _ = sphere_relaxations(a, s, mu, 400)
    assert np.isclose(b.lower_hard, z.min(), rtol=1e-9) and np.isclose(b.upper_hard, z.min(), rtol=1e-9)
    assert z.min() > b.lower_hard*(1-1e-9)
    # y1 lies in [pi, 4.4934).
    y = np.sqrt(b.lower_hard*MU0*mu*s*a*a)
    assert np.pi*(1-1e-9) <= y < 4.4935
    assert c.sum() <= b.amplitude_max_m3*(1+1e-9)
    if mu == 1.0:
        assert np.isclose(b.amplitude_max_m3, 2*np.pi*a**3)


def test_bound_is_monotone_in_every_input():
    base = rate_bounds(prior()).lower_hard
    assert rate_bounds(prior(a=.009)).lower_hard < base
    assert rate_bounds(prior(s=5e7)).lower_hard < base
    assert rate_bounds(prior(mu=Quantity(1, 3, "assumed", "assumed", 1.))).lower_hard < base
    assert np.isclose(rate_bounds(prior(a=.014)).lower_hard, base/4, rtol=1e-6)
    # Wider uncertainty can only loosen the hard bound.
    wide = ObjectPrior(Quantity.around(.007, .1, "eye"), NONMAGNETIC, Quantity.around(3e7, .03, "meter"))
    assert rate_bounds(wide).lower_hard < base


@pytest.mark.parametrize("shape", ["spheroid", "cylinder", "two_balls"])
def test_smaller_bodies_inside_the_sphere_are_never_slower(shape):
    """A ball inside, or several balls that do not touch, relax at their own larger rates."""
    a, s = .01, 2e7
    b = rate_bounds(exact(a, s))
    radii = {"spheroid": [.0045], "cylinder": [.007], "two_balls": [.005, .003]}[shape]
    for r in radii:
        z, c, _ = sphere_relaxations(r, s, 1.0, 50)
        assert z.min() >= b.lower_hard and c.sum() <= b.amplitude_max_m3


def test_percentiles_describe_the_bound_and_the_weakest_input_is_named():
    b = rate_bounds(prior())
    assert b.lower_hard < b.lower_percentiles["p5"] < b.lower_percentiles["p50"] < b.lower_percentiles["p95"]
    assert "radius" in b.weakest_input and b.upper_hard is None
    assert any("calliper" in x and "coverage 0.95" in x for x in b.sources)
    assert any("linear isotropic" in x for x in b.assumptions) and any("constant temperature" in x for x in b.assumptions)
    mu = rate_bounds(prior(mu=Quantity(50, 400, "grade unknown", "assumed", 1.)))
    assert mu.weakest_input == "permeability" and mu.lower_percentiles["p50"] > mu.lower_hard
    json.dumps(b.to_dict(), allow_nan=False)


def test_bound_states_its_confidence_and_dc_range():
    b = rate_bounds(prior())
    assert np.isclose(b.confidence, 1-.05/2-.05/2) and b.dc_max_m3 == 0 and b.nonmagnetic
    std = rate_bounds(prior(mu=NONMAGNETIC))
    assert 0 < std.dc_max_m3 < .004*std.amplitude_max_m3 and std.nonmagnetic and std.confidence < b.confidence
    assert not rate_bounds(prior(mu=WEAKLY_MAGNETIC)).nonmagnetic
    m = rate_bounds(prior(mu=Quantity(1, 3, "x", "assumed", 1.)))
    a = m.prior.outer_radius_m.high
    assert np.isclose(m.dc_max_m3, 4*np.pi*a**3*2/5) and not m.nonmagnetic
    assert np.isclose(m.amplitude_max_m3, 2*np.pi*a**3+m.dc_max_m3)
    # Permeability percentiles are not clamped to the interval.
    q = Quantity(50, 400, "x", "assumed", .9)
    wide = rate_bounds(prior(mu=q))
    rng = np.random.default_rng(1)
    mc = [sphere_slowest(1., 1., v) for v in np.maximum(q.sample(rng, 400), 1)]
    s = np.array(mc)/(Quantity.around(3e7, .03, "m").sample(rng, 400)*Quantity.around(.007, .02, "c").sample(rng, 400)**2)
    assert np.allclose([wide.lower_percentiles["p5"], wide.lower_percentiles["p95"]], np.percentile(s, [5, 95]), rtol=.3)


def test_bounds_cannot_be_handed_over_without_their_prior():
    b = rate_bounds(prior())
    assert checked_bounds(b) is b and checked_bounds(None) is None and checked_bounds(prior()).lower == b.lower
    for bad in (replace(b, prior=None), replace(b, lower_hard=b.lower_hard*3), replace(b, assumptions=()), 3000.,
                replace(b, confidence=1.0), replace(b, sources=()), replace(b, upper_hard=1e9), replace(b, weakest_input="")):
        with pytest.raises(ValueError):
            checked_bounds(bad)
    # FEM rates rest on sweeps the bounds do not carry: only those of bounds_with_fem pass.
    g = bounds_with_fem(prior(), {})
    assert checked_bounds(g) is g
    for bad in (replace(g, fem=dict(g.fem, envelope_rad_s=[1e3, 2e3])), replace(b, fem=dict(g.fem)),
                replace(b, fem={"envelope_rad_s": [1e3, 2e3], "qualified_envelope_rad_s": [1e3, 2e3]})):
        with pytest.raises(ValueError, match="FEM"):
            checked_bounds(bad)
    g.fem["qualified_envelope_rad_s"] = [1e3, 2e3]
    with pytest.raises(ValueError, match="FEM"):
        checked_bounds(g)


def test_unknown_conductivity_uses_the_universal_limit_and_says_so():
    b = rate_bounds(prior(s=None))
    assert np.isclose(b.lower_hard, np.pi**2/(MU0*UNIVERSAL_CONDUCTIVITY*prior().outer_radius_m.high**2), rtol=1e-9)
    assert "universal" in b.weakest_input and any("superconducting" in x for x in b.assumptions) and b.upper_hard is None
    assert b.lower_hard < rate_bounds(prior(s=5.8e7)).lower_hard


def test_dimensions_give_outer_and_inner_spheres():
    p = ObjectPrior.from_dimensions([.02, .01, .006], 1e-4, relative_permeability=NONMAGNETIC, solid=True, convex_shape="box",
                                    conductivity_s_m=Quantity.around(2e7, .05, "meter"))
    half = np.linalg.norm([.02, .01, .006])/2
    assert p.outer_radius_m.low < half < p.outer_radius_m.high and p.inner_radius_m.low < .003 < p.inner_radius_m.high
    b = rate_bounds(p)
    assert b.lower_hard < b.upper_hard and any("solid sphere" in x for x in b.assumptions)
    assert ObjectPrior.from_dimensions([.02]*3, 1e-4, relative_permeability=NONMAGNETIC).inner_radius_m is None
    with pytest.raises(ValueError, match="solid"):
        ObjectPrior.from_dimensions([.02]*3, 1e-4, relative_permeability=NONMAGNETIC, solid=True)
    back = ObjectPrior.from_dict(json.loads(json.dumps(p.to_dict())))
    assert back == p


@pytest.mark.parametrize("bad", [lambda: Quantity(0, 1, "x"), lambda: Quantity(2, 1, "x"), lambda: Quantity(1, 2, " "),
                                 lambda: Quantity(1, 2, "x", "guess"), lambda: Quantity(1, 2, "x", "assumed", .2),
                                 lambda: prior(mu=Quantity(1, 2, "x", "assumed", .6)),
                                 lambda: prior(mu=Quantity(.5, 1, "x")), lambda: rate_bounds({"a": 1}),
                                 lambda: prior(inner_radius_m=Quantity(.02, .03, "x")),
                                 lambda: ObjectPrior.from_dimensions([1, 2], .1, relative_permeability=NONMAGNETIC)])
def test_invalid_priors_are_refused(bad):
    with pytest.raises(ValueError):
        bad()


def test_sampling_matches_the_stated_coverage():
    rng = np.random.default_rng(0)
    q = Quantity.around(2.0, .1, "x")
    x = q.sample(rng, 20000)
    assert abs(np.mean((x >= q.low) & (x <= q.high))-.95) < .01
    h = Quantity(1, 4, "x", "assumed", 1.0).sample(rng, 5000)
    assert h.min() >= 1 and h.max() <= 4


# ------------------------------------------------------------ FEM bank

VOL = """mesh3d
surfaceelements
0
volumeelements
2
1 4 1 2 3 4
2 4 5 6 7 8
materials
2
1 air
2 metal
points
8
0 0 0
9 0 0
0 9 0
0 0 9
1 0 0
-1 0 0
0 1 0
0 0 0.5
"""


def test_mesh_radius_uses_conducting_nodes_only(tmp_path):
    p = tmp_path/"a.vol"
    p.write_text(VOL)
    assert 1.0 <= mesh_outer_radius(p) < 1.02
    z = tmp_path/"a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("x/a.vol", VOL)
    assert np.isclose(mesh_outer_radius(z), mesh_outer_radius(p))
    (tmp_path/"b.vol").write_text(VOL.replace("2 metal", "2 air"))
    (tmp_path/"c.vol").write_text("points\n0\n")
    for n in ("b.vol", "c.vol"):
        with pytest.raises(ValueError):
            mesh_outer_radius(tmp_path/n)
    with zipfile.ZipFile(tmp_path/"two.zip", "w") as f:
        f.writestr("a.vol", VOL)
        f.writestr("b.vol", VOL)
    with pytest.raises(ValueError, match="one bounded"):
        mesh_outer_radius(tmp_path/"two.zip")


@pytest.fixture(scope="module")
def bank():
    sw = upstream_validation_sweeps(ROOT)
    return sw, {k: mesh_outer_radius(fem_mesh_path(ROOT, k)) for k in sw}


@requires_mesh
def test_every_fem_reference_respects_its_own_sphere_bound(bank):
    sw, radii = bank
    p = ObjectPrior(Quantity.around(.007, .02, "x"), Quantity(1, 200, "x", "assumed", 1.), Quantity.around(2e7, .05, "x"))
    f = fem_constraints(p, sw, outer_radius_alpha=radii)
    assert f["used"] == len(sw) >= 6
    for r in f["cases"]:
        assert r["respects_physics_bound"] and r["ratio_to_sphere_bound"] > .97, r
    ball = next(r for r in f["cases"] if "sphere" in r["case"])
    assert np.isclose(ball["ratio_to_sphere_bound"], 1, atol=.03)
    assert f["qualified_envelope_rad_s"] is None and f["envelope_rad_s"][0] > 0


@requires_mesh
def test_fem_scaling_follows_size_and_conductivity(bank):
    sw, radii = bank
    one = {"OCC_dualbar": sw["OCC_dualbar"]}

    def span(a, s):
        return fem_constraints(prior(a, s), one, outer_radius_alpha=radii)["envelope_rad_s"]
    x, y, z = span(.007, 2e7), span(.014, 2e7), span(.007, 4e7)
    assert np.allclose(np.array(y)*4, x, rtol=1e-6) and np.allclose(np.array(z)*2, x, rtol=1e-6)


@requires_mesh
def test_fem_constrains_what_is_plausible_and_never_moves_the_bound(bank):
    sw, radii = bank
    b = bounds_with_fem(prior(), sw, outer_radius_alpha=radii)
    assert b.lower == b.lower_hard and b.plausible_slowest()["fem_status"] == "advisory"
    assert {r["case"] for r in b.fem["cases"] if r["status"] == "UNUSABLE"} >= {"OCC_key_4", "OCC_thin_disc_magnetic_32"}
    # Even a qualified sweep of the stated shape only changes the label (software check:
    # the sweep is not really qualified). A cube of another permeability can be slower.
    good = {"OCC_sphere_prism_32": replace(sw["OCC_sphere_prism_32"], mesh_converged=True, model_domain_valid=True)}
    wide = prior(mu=Quantity(1, 200, "unknown grade", "assumed", 1.), shape="OCC_sphere_prism_32")
    q = bounds_with_fem(wide, good, outer_radius_alpha=radii)
    assert q.plausible_slowest()["fem_status"] == "qualified" and q.lower == rate_bounds(wide).lower_hard
    lo, hi = b.plausible_slowest()["fem_rad_s"]
    assert b.lower <= lo <= hi


@requires_mesh
def test_fem_needs_radius_and_conductivity(bank):
    sw, _ = bank
    f = fem_constraints(prior(), sw)
    assert f["used"] == 0 and all("radius" in r["reason"] for r in f["cases"])
    assert "cannot be scaled" in fem_constraints(prior(s=None), sw)["note"]
    with pytest.raises(ValueError):
        fem_constraints(prior(), {"x": object()})
    assert fem_mesh_path(ROOT, "no_such_case") is None


def test_slowest_significant_reads_the_cumulative_amplitude():
    z = np.array([1e2, 1e3, 1e4])
    m = SimpleNamespace(zeta=z, C=np.array([.005, .2, 1.])[:, None, None]*np.eye(3))
    assert slowest_significant(m, fraction=.01) == 1e3 and slowest_significant(m, fraction=.001) == 1e2
    with pytest.raises(ValueError):
        slowest_significant(SimpleNamespace(zeta=z, C=m.C*0))
    assert np.isclose(sphere_slowest(.01, 1e6), np.pi**2/(MU0*1e6*1e-4))
