from dataclasses import replace

import numpy as np
import pytest

from prism.analytic import (RelaxationTensor, sphere_dc, sphere_relaxations, sphere_spectrum,
                            synthetic_object)
from prism.conventions import nrmse_percent, pack, unpack
from prism.dsrf import (bootstrap, eigen_report, fd_kernel, fd_to_td, fit_fd, fit_td,
                        fit_tensor_fd, fit_tensor_td, identifiability, joint_diagonalise,
                        refine_grid, relaxation_grid, td_kernel, td_to_fd)
from prism.relaxation_bounds import Quantity, rate_bounds
from prism.solver_benchmark import sphere_tensor
from .td_case import sphere_prior

W = np.logspace(1, 7, 200)
T = np.logspace(-6, -3, 60)


def truth(mu, t=T, n=4000):
    z, c, c0 = sphere_relaxations(.004, 35e6, mu, n)
    return z, c, c0, (c*z*np.exp(-t[:, None]*z)).sum(1)


def random_rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q*np.sign(np.linalg.det(q))


def test_analytic_spectrum_matches_existing_nonmagnetic_reference():
    f = np.logspace(1, 6, 40)
    old = sphere_tensor(f, .005, 35e6)[:, 0, 0]
    assert np.allclose(sphere_spectrum(2*np.pi*f, .005, 35e6), old, rtol=1e-9, atol=1e-22)


@pytest.mark.parametrize("mu", [1., 5., 100.])
def test_pole_series_matches_closed_form(mu):
    z, c, c0 = sphere_relaxations(.01, 1e6, mu, 3000)
    assert len(z) == 3000 and np.all(np.diff(z) > 0) and np.all(c > 0)
    w = np.logspace(1, 6, 25)
    series = c0+(c/(1+1j*w[:, None]/z)).sum(1)
    series = series+(sphere_dc(.01, mu)-(c0+c.sum()))   # truncated fast tail is constant in band
    ref = sphere_spectrum(w, .01, 1e6, mu)
    assert np.max(abs(series-ref)) < 1e-5*np.max(abs(ref))


def test_sphere_limits_have_the_right_signs():
    lam = sphere_spectrum(np.array([1e-2, 1e12]), .01, 1e6, 1.)
    assert abs(lam[0]) < 1e-4*abs(lam[1])
    assert np.isclose(lam[1].real, -2*np.pi*1e-6, rtol=1e-3)
    assert np.all(sphere_spectrum(W, .004, 35e6, 50.).imag < 0)   # dissipative for exp(+jwt)


@pytest.mark.parametrize("mu", [1., 50.])
@pytest.mark.parametrize("dc", [False, True])
def test_fd_to_td_against_exact_sphere_decay(mu, dc):
    _, _, c0, want = truth(mu)
    got, fit, mask = fd_to_td(W, sphere_spectrum(W, .004, 35e6, mu), T,
                              dc_limit=sphere_dc(.004, mu) if dc else None)
    assert mask.all() and np.all(fit.c >= 0)
    assert np.max(abs(got-want)/want) < 1e-3
    assert nrmse_percent(got, want) < 0.05
    assert fit.c0 < 0


def test_paper_grid_k_equals_n_is_supported_without_refinement():
    lam = sphere_spectrum(W, .004, 35e6)
    fit = fit_fd(W, lam, zeta=relaxation_grid(W, mode="sweep"), refine=0)
    assert np.array_equal(fit.zeta, W)
    assert nrmse_percent(fit.td(T), truth(1.)[3]) < 1.0


def test_refinement_recovers_pole_between_grid_nodes():
    z0 = 12345.0
    lam = -1e-6+1e-6/(1+1j*W/z0)
    coarse = fit_fd(W, lam, zeta=relaxation_grid(W, per_decade=4), refine=0)
    fine = fit_fd(W, lam, zeta=relaxation_grid(W, per_decade=4), refine=6)
    zc, cc = fine.merged()
    assert fine.diagnostics["relative_residual"] < 1e-3*coarse.diagnostics["relative_residual"]
    assert len(zc) == 1 and np.isclose(zc[0], z0, rtol=1e-3) and np.isclose(cc[0], 1e-6, rtol=1e-3)


def test_scale_does_not_change_the_solution():
    lam = sphere_spectrum(W, .004, 35e6)
    a, b = fit_fd(W, lam), fit_fd(W, lam*1e12)
    assert np.allclose(a.fd(W)*1e12, b.fd(W), rtol=1e-6)


def test_negative_c0_needs_no_offset_trick():
    lam = sphere_spectrum(W, .004, 35e6)
    shifted = fit_fd(W, lam+5e-6)
    assert np.allclose(shifted.fd(W)-5e-6, fit_fd(W, lam).fd(W), atol=1e-3*abs(lam).max())


def test_td_to_fd_states_what_is_not_identifiable():
    z, c, c0, _ = truth(1.)
    t = np.logspace(-6, -2.5, 97)
    lam = (c*z*np.exp(-t[:, None]*z)).sum(1)
    w = np.logspace(2, 6.5, 40)
    free = td_to_fd(t, lam, w)
    assert free["absolute"] is None and free["missing_bound"] is None and len(free["not_identifiable"]) == 5
    # A complete-looking, noise-free decay is still no proof that nothing slower exists.
    assert not td_to_fd(t, lam, w, dc_limit=0.)["supported"].any()
    assert td_to_fd(t, lam, w, dc_limit=0.)["absolute"] is None
    with pytest.raises(ValueError):
        free["fit"].fd(w)
    b = rate_bounds(sphere_prior(.004, 35e6))
    r = td_to_fd(t, lam, w, dc_limit=0., fast_amplitude_bound=.1*abs(c0), bounds=b)
    ref = sphere_spectrum(w, .004, 35e6)
    err = abs(r["absolute"]-ref)/abs(c0)
    ok = r["supported"]
    assert ok.sum() > 20 and not ok[0] and not ok[-1]
    assert err[ok].max() < 3e-3
    assert np.all(err[ok] <= r["missing_bound"][ok]/abs(c0)+1e-3)
    # The unidentified fast terms are real: past the band the error must grow.
    assert err[-1] > err[ok].max()
    # Difference form needs no DC limit and agrees because the true DC limit is 0.
    assert np.allclose(free["difference"], r["difference"])


def test_wrong_dc_limit_shifts_absolute_but_not_difference():
    z, c, c0, lam = truth(1.)
    w = np.logspace(4, 5, 5)
    known = rate_bounds(sphere_prior(.004, 35e6))
    a = td_to_fd(T, lam, w, dc_limit=0., bounds=known)
    with pytest.raises(ValueError, match="impossible"):
        td_to_fd(T, lam, w, dc_limit=1e-7, bounds=known)
    loose = rate_bounds(replace(sphere_prior(.004, 35e6), relative_permeability=Quantity(1., 1.001, "grade", "assumed", 1.)))
    b = td_to_fd(T, lam, w, dc_limit=1e-10, bounds=loose)
    assert not b["supported"].all() or np.isclose(loose.dc_max_m3, 0, atol=1e-9)
    wrong = td_to_fd(T, lam, w, dc_limit=0., bounds=rate_bounds(sphere_prior(.001, 35e6)))
    assert not wrong["supported"].any() and "contradict" in wrong["not_identifiable"][-1]
    assert np.allclose(a["difference"], b["difference"])
    assert np.allclose(b["absolute"]-a["absolute"], 1e-10, atol=1e-13)


def test_td_to_fd_refuses_bounds_that_do_not_follow_from_their_prior():
    """Twice the slowest rate of the stated 14 mm sphere would make all of its slow,
    unidentified spectrum look supported."""
    t, w = np.geomspace(9e-6, 5e-4, 18), np.geomspace(2.5e3, 1e5, 5)
    z, c, _ = sphere_relaxations(.014, 5.8e7, 1., 1500)
    y = (c*z*np.exp(-np.minimum(t[:, None]*z, 700))).sum(1)+1e-6*np.random.default_rng(0).normal(size=len(t))
    honest = rate_bounds(sphere_prior(.014, 5.8e7))
    assert not td_to_fd(t, y, w, bounds=honest, sigma=np.full(len(t), 1e-6), dc_limit=0.)["supported"].any()
    with pytest.raises(ValueError, match="do not follow"):
        td_to_fd(t, y, w, bounds=replace(honest, lower_hard=2*honest.lower_hard), sigma=np.full(len(t), 1e-6), dc_limit=0.)


def test_noise_regularisation_and_uncertainty_cover_truth():
    rng = np.random.default_rng(3)
    lam = sphere_spectrum(W[::4], .004, 35e6)
    w = W[::4]
    sigma = 3e-3*abs(lam).max()
    y = lam+sigma*(rng.normal(size=len(w))+1j*rng.normal(size=len(w)))
    t = np.logspace(-5, -3.6, 12)
    want = truth(1., t)[3]
    fit = fit_fd(w, y, sigma=sigma, ridge="gcv", dc_limit=0.)
    assert 0.6 < fit.diagnostics["reduced_chi2"] < 1.5
    assert nrmse_percent(fit.td(t), want) < 10
    # Single pass: bootstrap must reach the same curve family it reports on.
    out = bootstrap(lambda d: fit_fd(w, d, sigma=sigma, dc_limit=0.).td(t), lam, sigma, n=60, seed=1)
    assert np.mean((out["low"] <= want) & (want <= out["high"])) > .8
    assert np.all(out["std"] > 0)


def test_discrepancy_rule_requires_sigma():
    lam = sphere_spectrum(W, .004, 35e6)
    with pytest.raises(ValueError):
        fit_fd(W, lam, ridge="discrepancy")
    with pytest.raises(ValueError):
        fit_fd(W, lam, ridge=-1.)


def test_identifiability_of_dense_grid_is_poor_and_reported():
    z = relaxation_grid(W)
    d = identifiability(fd_kernel(W, z))
    assert d["numerical_rank"] < d["parameters"] and d["condition"] > 1e10
    few = identifiability(td_kernel(T, np.logspace(3, 6, 10)), sigma=1e3)
    assert 0 < few["modes_above_noise"] <= 10


@pytest.mark.parametrize("bad", [[0, 1.], [-1., 1.], [2., 1.], [np.nan, 1.]])
def test_bad_axes_are_rejected(bad):
    with pytest.raises(ValueError):
        fit_fd(bad, [1, 1])
    with pytest.raises(ValueError):
        td_kernel(bad, [1., 2.])


def test_zero_and_nonfinite_data_rejected():
    with pytest.raises(ValueError):
        fit_fd(W, np.zeros(len(W)))
    with pytest.raises(ValueError):
        fit_td(T, np.full(len(T), np.inf))


def test_td_kernel_does_not_overflow():
    k = td_kernel([1e-6, 1.], [1., 1e9])
    assert np.isfinite(k).all() and k[1, 1] < 1e-300


def test_refine_grid_keeps_existing_nodes():
    z = np.logspace(2, 4, 9)
    c = np.zeros(9)
    c[4] = 1
    g = refine_grid(z, c, points=3)
    assert len(g) == 9+6 and np.all(np.min(abs(g[:, None]-z), axis=0) < 1e-9*z)


def test_pack_unpack_roundtrip_and_symmetry_guard():
    m = np.arange(9.).reshape(3, 3)
    with pytest.raises(ValueError):
        pack(m)
    s = m+m.T
    assert np.array_equal(unpack(pack(s)), s)


# ------------------------------------------------------------ tensors

def test_tensor_fit_is_psd_rotated_and_accurate():
    r = random_rotation(5)
    obj = synthetic_object(rotation=r, twist_deg=25.)
    w = np.logspace(2, 6, 60)
    fit = fit_tensor_fd(w, obj.fd(w), dc_limit=0)
    assert np.linalg.eigvalsh(fit.C).min() >= -1e-15
    assert fit.diagnostics["relative_residual"] < 2e-3
    t = np.logspace(-5.5, -3.5, 25)
    want = obj.td(t)
    err = np.linalg.norm(fit.td(t)-want, axis=(1, 2))/np.linalg.norm(want, axis=(1, 2))
    assert err.max() < .03


def test_tensor_fit_is_rotation_equivariant():
    w = np.logspace(2, 6, 30)
    obj = synthetic_object(twist_deg=10.)
    r = random_rotation(9)
    a = fit_tensor_fd(w, obj.fd(w), dc_limit=0, iterations=3000)
    b = fit_tensor_fd(w, r@obj.fd(w)@r.T, dc_limit=0, iterations=3000)
    assert np.allclose(r@a.fd(w)@r.T, b.fd(w), atol=2e-3*np.max(abs(obj.fd(w))))


def test_tensor_td_fit_leaves_c0_unidentified():
    obj = synthetic_object()
    t = np.logspace(-6, -3, 40)
    fit = fit_tensor_td(t, obj.td(t))
    assert fit.C0 is None
    with pytest.raises(ValueError):
        fit.fd([1e4])
    w = np.logspace(3.2, 5, 10)
    assert np.allclose(fit.fd_minus_dc(w), obj.fd(w), atol=.02*np.max(abs(obj.fd(w))))


def test_eigen_report_accepts_common_frame_and_flags_twist():
    w = np.logspace(2, 6, 40)
    r = random_rotation(2)
    good = eigen_report(synthetic_object(rotation=r).fd(w))
    assert good["common_frame_supported"] and good["leakage"] < 1e-6
    d = good["frame"]
    assert np.isclose(np.linalg.det(d), 1)
    assert np.allclose(np.abs(d.T@r).max(axis=0), 1, atol=1e-6)     # axes recovered up to order/sign
    bad = eigen_report(synthetic_object(rotation=r, twist_deg=40.).fd(w))
    assert not bad["common_frame_supported"] and bad["worst_row_leakage"] > .02


def test_eigen_report_handles_isotropic_and_axisymmetric_objects():
    w = np.logspace(2, 6, 20)
    iso = eigen_report(sphere_tensor(w/(2*np.pi), .004, 35e6))
    assert iso["isotropic"] and iso["common_frame_supported"] and iso["leakage"] == 0
    axi = eigen_report(synthetic_object(aspect=(1., 1., .4)).fd(w))
    assert axi["common_frame_supported"] and axi["degenerate_pairs"][0]


def test_eigen_spectrum_route_equals_tensor_route_when_assumption_holds():
    w = np.logspace(2, 6, 60)
    t = np.logspace(-5, -3.5, 15)
    r = random_rotation(7)
    obj = synthetic_object(rotation=r)
    rep = eigen_report(obj.fd(w))
    lam_t = np.stack([fit_fd(w, rep["eigenvalues"][:, j], dc_limit=0.).td(t) for j in range(3)], 1)
    d = rep["frame"]
    rebuilt = np.einsum("ij,tj,kj->tik", d, lam_t, d)
    want = obj.td(t)
    assert np.linalg.norm(rebuilt-want)/np.linalg.norm(want) < 5e-3


def test_joint_diagonaliser_recovers_random_frame():
    rng = np.random.default_rng(1)
    r = random_rotation(3)
    ms = np.stack([r@np.diag(rng.normal(size=3))@r.T for _ in range(8)])
    d = joint_diagonalise(ms)
    inner = d.T@ms@d
    off = inner-np.einsum("nii->ni", inner)[:, :, None]*np.eye(3)
    assert np.max(abs(off)) < 1e-10 and np.isclose(np.linalg.det(d), 1)


def test_relaxation_tensor_validation():
    with pytest.raises(ValueError):
        RelaxationTensor(np.array([1., 2.]), np.zeros((1, 3, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        synthetic_object().td([0.])
