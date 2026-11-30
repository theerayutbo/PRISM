import numpy as np
import pytest

from prism.analytic import sphere_spectrum, synthetic_object
from prism.dsrf import eigen_report, fit_fd, fit_tensor_fd
from prism.fem_reference import (check_passivity, interpolator, read_sweep, scale_sweep,
                                 upstream_validation_sweeps)
from .fem_data import ROOT, requires_fem


def write(path, w, m, n0=None):
    path.mkdir(parents=True, exist_ok=True)
    np.savetxt(path/"Frequencies.csv", w, delimiter=",")
    np.savetxt(path/"Tensors.csv", m.reshape(-1, 9), delimiter=",")
    if n0 is not None:
        np.savetxt(path/"N0.csv", n0, delimiter=",")


def test_reader_conjugates_and_rejects_wrong_phasor(tmp_path):
    w = np.logspace(2, 6, 20)
    m = synthetic_object().fd(w)
    write(tmp_path/"a", w, m.conj(), np.zeros((3, 3)))
    s = read_sweep(tmp_path/"a", case_id="synthetic")
    assert np.allclose(s.tensors, m) and s.n0 is not None and not s.mesh_converged
    with pytest.raises(ValueError, match="passive"):
        read_sweep(tmp_path/"a", case_id="synthetic", native_phasor="exp(+jwt)")


def test_wrong_units_lossless_and_bad_n0_are_refused(tmp_path):
    w = np.logspace(2, 6, 20)
    m = sphere_spectrum(w, .004, 35e6)[:, None, None]*np.eye(3)
    write(tmp_path/"mm", w, m.conj()*1e9)
    with pytest.raises(ValueError, match="units"):
        read_sweep(tmp_path/"mm", case_id="x", parameters={"alpha_m": .004})
    write(tmp_path/"re", w, m.real+0j)
    with pytest.raises(ValueError, match="loss"):
        read_sweep(tmp_path/"re", case_id="x")
    for k, n0 in enumerate((np.full((3, 3), np.nan), np.eye(3)*5, np.triu(np.ones((3, 3)))*1e-8)):
        write(tmp_path/f"n{k}", w, m.conj(), n0)
        with pytest.raises(ValueError):
            read_sweep(tmp_path/f"n{k}", case_id="x")


def test_scaling_matches_direct_evaluation(tmp_path):
    w = np.logspace(2, 6, 20)
    m = sphere_spectrum(w, .004, 35e6)[:, None, None]*np.eye(3)
    write(tmp_path/"a", w, m.conj())
    s = scale_sweep(read_sweep(tmp_path/"a", case_id="x"), size=2., conductivity=.5)
    want = sphere_spectrum(s.omega, .008, 17.5e6)
    assert np.allclose(s.tensors[:, 0, 0], want, rtol=1e-9)
    assert s.derived


def test_interpolator_refuses_extrapolation_and_continues_low_frequency(tmp_path):
    w = np.logspace(2, 6, 80)
    m = sphere_spectrum(w, .004, 35e6)[:, None, None]*np.eye(3)
    write(tmp_path/"a", w, m.conj())
    f = interpolator(read_sweep(tmp_path/"a", case_id="x"))
    q = np.array([1234., 56789., 5e5])
    assert np.allclose(f(q)[:, 0, 0], sphere_spectrum(q, .004, 35e6), rtol=2e-3)
    with pytest.raises(ValueError):
        f(np.array([2e6]))
    held = interpolator(read_sweep(tmp_path/"a", case_id="x"), hold_above=True)(np.array([2e6]))[0]
    assert np.allclose(held, m[-1])
    low = f(np.array([0., 10.]))[:, 0, 0]
    assert low[0].imag == 0 and np.isclose(low[1].imag, m[0, 0, 0].imag*.1)


@requires_fem
def test_real_fem_sphere_matches_analytic_sphere():
    s = upstream_validation_sweeps(ROOT)["OCC_sphere_prism_32"]
    p = s.parameters
    ref = sphere_spectrum(s.omega, p["alpha_m"], p["conductivity_s_m"][0], p["mu_r"][0])
    got = s.tensors[:, [0, 1, 2], [0, 1, 2]]
    rel = np.abs(got-ref[:, None]).max(1)/np.abs(ref)
    assert check_passivity(s.tensors)
    assert np.median(rel) < 1e-3 and rel.max() < .05


@requires_fem
def test_dsrf_reproduces_every_real_fem_sweep():
    sweeps = upstream_validation_sweeps(ROOT)
    assert len(sweeps) == 6
    for name, s in sweeps.items():
        rep = eigen_report(s.tensors)
        for j in range(3):
            y = rep["eigenvalues"][:, j]
            fit = fit_fd(s.omega, y)
            assert fit.diagnostics["relative_residual"] < .01, (name, j)
            # Fitted magnetostatic limit against the FEM N0 tensor, an independent solve.
            n0 = np.diagonal(rep["frame"].T@s.n0@rep["frame"])[j]
            assert abs((fit.c0+fit.c.sum())-n0) < .02*np.max(abs(y)), (name, j)


@requires_fem
def test_tensor_dsrf_on_real_asymmetric_fem_object():
    s = upstream_validation_sweeps(ROOT)["OCC_step_tetra_z5"]
    fit = fit_tensor_fd(s.omega, s.tensors, dc_limit=s.n0)
    assert fit.diagnostics["relative_residual"] < .01
    assert np.linalg.eigvalsh(fit.C).min() >= -1e-12*np.max(abs(fit.C))
