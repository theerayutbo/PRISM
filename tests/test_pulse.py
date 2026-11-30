import numpy as np
import pytest

from prism.analytic import sphere_relaxations, synthetic_object
from prism.coil_circuit import Coil, CoilPair, coupling, periodic_response
from prism.conventions import nrmse_percent
from prism.dsrf import DSRF, fit_tensor_fd, time_grid_to_zeta
from prism.physics import MU0
from prism.pulse import (SampledCurrent, clamped_pulse_current, forward_correct, inverse_correct,
                         rect_factor, rectangular_current, train_factor)

Z = np.logspace(0, 8, 33)


def test_equation_22_form_and_limits():
    dt = 50e-6
    f = rect_factor(Z, dt)
    assert np.allclose(f[Z*dt < .1], 1-np.exp(-Z[Z*dt < .1]*dt), rtol=1e-10)
    assert np.isclose(rect_factor([1e-9], 1e-6)[0], 1e-15, rtol=1e-12)   # no cancellation
    assert rect_factor([1e9], 1e-3)[0] == 1.0
    assert np.all(np.diff(f) >= 0)


def test_lower_relaxation_rates_lose_more_amplitude():
    f = rect_factor([1e3, 1e4, 1e5], 50e-6)
    assert f[0] < f[1] < f[2]


@pytest.mark.parametrize("polarity,sign", [("unipolar", 1), ("bipolar", -1)])
@pytest.mark.parametrize("n", [1, 2, 7])
def test_train_matches_explicit_superposition(polarity, sign, n):
    dt, per = 50e-6, 956e-6
    want = sum(sign**k*np.exp(-np.minimum(Z*k*per, 700)) for k in range(n))*rect_factor(Z, dt)
    assert np.allclose(train_factor(Z, dt, period_s=per, polarity=polarity, n_pulses=n), want, rtol=1e-9)


def test_train_steady_state_limits():
    dt, per = 50e-6, 1e-3
    for pol in ("unipolar", "bipolar"):
        # 20000 pulses = 20 s, long compared with the slowest rate used here.
        a = train_factor(Z[8:], dt, period_s=per, polarity=pol)
        b = train_factor(Z[8:], dt, period_s=per, polarity=pol, n_pulses=20000)
        assert np.allclose(a, b, rtol=1e-6)
    slow = np.array([.01])
    assert np.isclose(train_factor(slow, dt, period_s=per)[0], dt/per, rtol=1e-4)
    assert np.isclose(train_factor(slow, dt, period_s=per, polarity="bipolar")[0], slow[0]*dt/2, rtol=1e-3)


def test_invalid_trains_rejected():
    for kw in ({"period_s": 1e-6}, {"n_pulses": 3}, {"period_s": 1e-3, "polarity": "x"},
               {"period_s": 1e-3, "n_pulses": 0}):
        with pytest.raises(ValueError):
            train_factor(Z, 50e-6, **kw)


def test_sampled_current_reproduces_rectangle():
    # A trapezoid of vanishing edge converges to the closed form.
    # Leading edge error is edge/width + zeta*edge/2, 4.8 percent here at edge 1 us.
    for edge, tol in ((1e-6, 4.9e-2), (1e-8, 4.9e-4)):
        cur = rectangular_current(50e-6, 2., edge_s=edge)
        f = cur.factor(Z[:20], t_zero_s=0.)
        assert np.allclose(f, rect_factor(Z[:20], 50e-6), rtol=tol)


def test_integrator_matches_dense_ode_reference():
    rng = np.random.default_rng(0)
    t = np.r_[0, np.cumsum(rng.uniform(1e-6, 2e-5, 14))]
    i = rng.normal(size=15)
    i[[0, -1]] = 0
    cur = SampledCurrent(t, i)
    z = np.array([5e2, 2e4, 3e5])
    from scipy.integrate import solve_ivp
    obs = np.array([t[5], t[9]+1e-7, t[-1], t[-1]+4e-5])
    got = cur.states(z, obs)
    for j, zz in enumerate(z):
        x, last = 0., t[0]
        for k, to in enumerate(obs):
            nodes = np.unique(np.r_[last, t[(t > last) & (t < to)], to])
            for a, b in zip(nodes[:-1], nodes[1:]):
                sol = solve_ivp(lambda q, y: zz*(np.interp(q, t, i, right=0.)-y), (a, b), [x],
                                rtol=1e-10, atol=1e-13, method="Radau")
                x = sol.y[0, -1]
            last = to
            assert np.isclose(got[k, j], x, rtol=1e-6, atol=1e-9)


def test_integrator_is_stable_for_stiff_and_tiny_arguments():
    cur = rectangular_current(50e-6, 1., edge_s=1e-7)
    x = cur.states(np.array([1e-12, 1e14]), np.array([-1e-7, 0., 1e-6]))
    assert np.isfinite(x).all() and np.isclose(x[0, 1], 1., rtol=1e-6)
    assert np.allclose(x[:, 0], x[-1, 0], rtol=1e-2) and x[2, 1] == 0


def test_periodic_state_equals_bipolar_train():
    per, w = 1e-3, 50e-6
    e = 1e-8
    t = np.array([0, e, w-e, w, per, per+e, per+w-e, per+w, 2*per])
    i = np.array([0, 1, 1, 0, 0, -1, -1, 0, 0.])
    cur = SampledCurrent(t, i, periodic=True)
    z = np.logspace(2, 6, 12)
    f = cur.states(z, np.array([w]))[0]
    want = train_factor(z, w, period_s=per, polarity="bipolar")
    assert np.allclose(f, want, rtol=2e-2)
    # second pulse is the negative image
    assert np.allclose(cur.states(z, np.array([per+w]))[0], -f, rtol=1e-9)


def test_off_time_signal_matches_dsrf_kernel_times_factor():
    cur, _ = clamped_pulse_current(width_s=50e-6, drive_v=12, resistance_ohm=2., inductance_h=300e-6, clamp_v=200.)
    z = np.logspace(3, 6, 9)
    t = np.logspace(-6, -4, 11)
    b, b0 = cur.response_matrix(z, t)
    f = cur.factor(z, t_zero_s=0.)
    want = cur.peak_a*f*z*np.exp(-t[:, None]*z)
    assert np.allclose(b, want, rtol=1e-9, atol=1e-30) and np.all(b0 == 0)


def test_current_tail_is_not_silently_ignored():
    t = np.array([0, 1e-6, 5e-5, 6e-5, 9e-5])
    cur = SampledCurrent(t, np.array([0, 1, 1, .1, 0.]))
    with pytest.raises(ValueError, match="not off"):
        cur.factor(Z[:5], t_zero_s=6e-5)
    b, b0 = cur.response_matrix(Z[:5], np.array([7e-5]))
    assert b0[0] > 0 and np.isfinite(b).all()


def test_commanded_rectangle_is_wrong_for_inductive_coil():
    """Using the commanded pulse instead of the coil current biases the factor."""
    cur, off = clamped_pulse_current(width_s=50e-6, drive_v=12, resistance_ohm=2., inductance_h=300e-6, clamp_v=200.)
    z = np.array([2e3, 2e4, 2e5])
    true = cur.factor(z, t_zero_s=0.)
    naive = rect_factor(z, 50e-6)
    err = np.abs(naive-true)/true
    assert err.max() > .2
    assert 0 < off < 10e-6 and cur.peak_a < 12/2.


def test_forward_correction_matches_direct_tensor_truth():
    obj = synthetic_object(twist_deg=15.)
    w = np.logspace(2, 6, 80)
    fit = fit_tensor_fd(w, obj.fd(w), dc_limit=0)
    t = np.logspace(-5.3, -3.6, 20)
    got = forward_correct(fit, t, rect_factor(fit.zeta, 50e-6))
    want = obj.td(t, weight=rect_factor(obj.zeta, 50e-6))
    assert np.linalg.norm(got-want)/np.linalg.norm(want) < .01
    uncorrected = fit.td(t)
    assert np.linalg.norm(uncorrected-want)/np.linalg.norm(want) > .3


def test_inverse_correction_recovers_step_where_identifiable():
    z, c, _ = sphere_relaxations(.004, 35e6, 1., 2000)
    t = np.logspace(-5.5, -3.6, 60)
    width = 200e-6
    pulse = (c*rect_factor(z, width)*z*np.exp(-t[:, None]*z)).sum(1)
    step = (c*z*np.exp(-t[:, None]*z)).sum(1)
    sigma = 1e-3*pulse.max()
    noisy = pulse+np.random.default_rng(2).normal(size=len(t))*sigma
    r = inverse_correct(t, noisy, lambda q: rect_factor(q, width), sigma=sigma)
    assert r["identifiable"].all()
    assert nrmse_percent(r["step"], step) < 3
    assert nrmse_percent(r["step"], step) < nrmse_percent(pulse, step)


def test_inverse_correction_flags_unrecoverable_slow_relaxations():
    t = np.logspace(-5, -3, 40)
    pulse_width = 1e-6
    z = np.array([1e3])
    data = (1e-6*rect_factor(z, pulse_width)*z*np.exp(-t[:, None]*z)).sum(1)
    r = inverse_correct(t, data, lambda q: rect_factor(q, pulse_width), sigma=1e-3*data.max(),
                        max_amplification=20., min_factor=.001)
    assert not r["identifiable"].any()          # factor is about 1e-3: amplified 1000 times
    r2 = inverse_correct(t, data, lambda q: rect_factor(q, pulse_width), sigma=1e-3*data.max(), min_factor=.5)
    assert len(r2["dropped_zeta"]) > 0


def test_inverse_correction_rejects_bad_limits():
    t = np.logspace(-5, -3, 10)
    for kw in ({"min_factor": 0.}, {"max_amplification": 1.}):
        with pytest.raises(ValueError):
            inverse_correct(t, np.ones(10), lambda q: rect_factor(q, 1e-5), **kw)
    with pytest.raises(ValueError):
        inverse_correct(t, np.ones(10), lambda q: np.zeros_like(q))


# ------------------------------------------------------------ circuit

PAIR = CoilPair(Coil(2., 300e-6, 100e-12), Coil(5., 500e-6, 100e-12), mutual_h=2e-6,
                source_ohm=50., load_ohm=1e6, load_f=50e-12)


def test_circuit_low_frequency_and_open_circuit_limits():
    h = PAIR.solve(np.array([0., 1e3]))
    assert np.isclose(h["current_a_per_v"][0], 1/52)
    assert h["rx_v_per_a"][0] == 0
    assert np.isclose(h["rx_v_per_a"][1], -1j*1e3*2e-6, rtol=1e-3)


def test_object_loads_the_drive_current_as_complex_inductance():
    w = np.array([2*np.pi*1e4])
    h = np.array([0, 0, 2000.])
    m = np.array([np.eye(3)*(-1e-6-2e-7j)])
    d = coupling(h, h, m)
    assert np.isclose(d[0], MU0*4e6*(-1e-6-2e-7j))
    air = PAIR.solve(w)["current_a_per_v"][0]
    obj = PAIR.solve(w, d_tx=d)["current_a_per_v"][0]
    assert obj != air
    # Im(M) < 0 adds loss: effective series resistance rises.
    assert (1/obj).real > (1/air).real


def test_circuit_energy_is_passive():
    w = np.logspace(2, 6.5, 50)
    m = -1e-7-1e-7j
    h = PAIR.solve(w, d_tx=MU0*1e6*m, d_mutual=MU0*1e6*m, d_rx=MU0*1e6*m)
    assert np.all((1/h["current_a_per_v"]).real > 0)


def test_periodic_response_matches_transfer_function_and_current_shape():
    fs, n = 1e6, 1000
    t = np.arange(n)/fs
    i, v = periodic_response(np.cos(2*np.pi*5e3*t), fs, PAIR)
    h = PAIR.solve(np.array([2*np.pi*5e3]))
    assert np.allclose(i, np.real(h["current_a_per_v"][0]*np.exp(2j*np.pi*5e3*t)), atol=1e-9)
    assert np.allclose(v, np.real(h["rx_v_per_v"][0]*np.exp(2j*np.pi*5e3*t)), atol=1e-9)


def test_invalid_circuits_rejected():
    with pytest.raises(ValueError):
        Coil(1., 0.)
    with pytest.raises(ValueError):
        CoilPair(Coil(1., 1e-6), Coil(1., 1e-6), mutual_h=2e-6)
    with pytest.raises(ValueError):
        CoilPair(Coil(1., 1e-6), Coil(1., 1e-6), load_ohm=0)


def test_time_grid_is_used_by_default():
    t = np.logspace(-5, -3, 10)
    z = time_grid_to_zeta(t)
    assert np.isclose(z[0], 1/t[-1]) and z[-1] > 1/t[0]
    assert time_grid_to_zeta(t, extend_slow=.3)[0] < .6/t[-1]
    assert isinstance(DSRF(z, np.zeros_like(z), None, (1, 2), "td"), DSRF)
