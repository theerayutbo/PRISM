from dataclasses import replace

import numpy as np
import pytest

from prism.analytic import sphere_spectrum
from prism.coil_field import circular_field
from prism.coil_models import CoilGeometry, ProbeGeometry, loop_field_local, mqs_domain, triaxial_rx
from prism.conventions import nrmse_percent, rotation_angle_deg
from prism.mpt import design_matrix
from prism.simulate import Front, isotropic, scan_poses
from prism.td_mpt import (TDData, invert, pose_uncertainty, relaxation_model, rx_pole_factor,
                          solve_frame, solve_linear, solve_position)
from prism.td_signal import apply_gates, extract, fold, log_gates, time_zero
from .td_case import (BOUNDS, FORWARD, FS, INVERSE, MONO_F, MONO_I, N, POS, R_OBJ, dataset, effective,
                      factor, records, truth)


# ------------------------------------------------------------ coil models

def test_elliptic_loop_agrees_with_independent_quadrature():
    rng = np.random.default_rng(0)
    for _ in range(6):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        t = np.eye(4)
        t[:3, :3] = q*np.sign(np.linalg.det(q))
        t[:3, 3] = rng.normal(size=3)*.02
        a = CoilGeometry.filament(.02, 3).field([.01, .03, -.05], t[None])[0]
        b = circular_field([.01, .03, -.05], t, radius_m=.02, turns=3, segments=2048)
        assert np.allclose(a, b, rtol=1e-10)


def test_loop_field_is_continuous_at_the_axis_and_guards_the_wire():
    vals = [loop_field_local([[x, 0, .03]], .02)[0, 0]/x for x in (1e-9, 1.9e-6, 2.1e-6, 1e-5)]
    assert np.ptp(vals) < 1e-6*vals[0]
    with pytest.raises(ValueError):
        loop_field_local([[.02, 0, 0]], .02)


def test_winding_section_differs_from_filament_but_converges_far_away():
    g = CoilGeometry.rectangular_section(.028, .034, .008, turns=40)
    f = CoilGeometry.filament(g.mean_radius_m, 40)
    near, far = np.array([[0, 0, .01]]), np.array([[0, 0, 1.]])
    assert abs(g.field_local(near)[0, 2]/f.field_local(near)[0, 2]-1) > 1e-3
    assert abs(g.field_local(far)[0, 2]/f.field_local(far)[0, 2]-1) < .01


def test_probe_design_matches_existing_design_matrix():
    poses = scan_poses(5)
    htx, hrx = INVERSE.fields(POS, poses)
    assert np.allclose(INVERSE.design(POS, poses), design_matrix(htx, hrx[:, 0]))


def test_triaxial_receiver_axes_are_orthogonal():
    rx, tf = triaxial_rx(.005, 100)
    axes = np.stack([t[:3, 2] for t in tf])
    assert np.allclose(axes@axes.T, np.eye(3))
    p = ProbeGeometry(CoilGeometry.filament(.03, 40), rx, None, tf)
    assert p.design(POS, scan_poses(4)).shape == (12, 6)


def test_probe_validation():
    with pytest.raises(ValueError):
        ProbeGeometry(CoilGeometry.filament(.03))
    with pytest.raises(ValueError):
        ProbeGeometry(CoilGeometry.filament(.03), (CoilGeometry.filament(.02),), None, (np.eye(4),), mono=True)
    with pytest.raises(ValueError):
        CoilGeometry(())


def test_domain_flags():
    ok = mqs_domain(1e5, .005, .04)
    assert ok["near_field"] and ok["dipole_small_object"] and ok["medium_transparent"]
    assert not mqs_domain(1e5, .03, .04)["dipole_small_object"]
    assert not mqs_domain(1e5, .005, .5, medium_conductivity_s_m=5.)["medium_transparent"]
    assert not mqs_domain(1e9, .005, .5)["near_field"]


# ------------------------------------------------------------ transient extraction

def test_fold_removes_offset_and_keeps_signal():
    s = np.random.default_rng(0).normal(size=(2, 3, 8))
    d, c = fold(np.concatenate([s+5, -s+5], axis=-1), 8)
    assert np.allclose(d, s) and np.allclose(c, 5)
    with pytest.raises(ValueError):
        fold(np.zeros(7), 4)


def test_time_zero_is_sub_sample_and_uses_measured_current():
    recs, ends = records(poses=scan_poses(1), obj=truth().fd)
    tr = extract(recs[0][0], half_samples=N//2, saturation_v=.99, holdoff_s=3e-6, air=recs[0][1])
    # About one sample lies inside this edge, so time zero is known to about a sample.
    assert abs(tr.time_zero_s-ends[0]) < 3*tr.diagnostics["time_zero_resolution_s"]
    assert tr.diagnostics["time_zero_resolution_s"] <= 1/FS/np.sqrt(12)+1e-12
    assert tr.reference_a < 5/1.5          # inductive rise: below V/R


def test_time_zero_refuses_unresolved_or_missing_edge():
    t = np.arange(50)*1e-6
    with pytest.raises(ValueError):
        time_zero(t, np.where(t < 2e-5, 1., 1.))
    with pytest.raises(ValueError):
        time_zero(t, np.zeros(50))


def test_resolved_edge_is_located_by_the_line_fit():
    t = np.arange(400)*1e-7
    i = np.clip((2e-5+1e-6-t)/1e-6, 0, 1)
    t0, fall, peak = time_zero(t, i)
    assert np.isclose(t0, 2.1e-5, atol=1e-9) and np.isclose(fall, 1e-6, rtol=.01) and peak == 1


def test_unresolved_edge_is_unbiased_over_sampling_phase():
    err = []
    for phase in np.linspace(0, 1, 21, endpoint=False):
        t = (np.arange(200)+phase)*1e-6
        err.append(time_zero(t, np.where(t < 1e-4, 1., 0.))[0]-1e-4)
    assert abs(np.mean(err)) < .05e-6 and np.max(np.abs(err)) <= .5e-6+1e-12


def test_unresolved_edge_is_reported_as_timing_uncertainty():
    slow, _ = records(poses=scan_poses(1), obj=truth().fd)
    tr = extract(slow[0][0], half_samples=N//2, saturation_v=.99, holdoff_s=3e-6, air=slow[0][1])
    assert 0 < tr.diagnostics["time_zero_resolution_s"] < 1/FS
    assert tr.diagnostics["edge_samples"] >= 0


def test_receiver_saturation_moves_first_usable_gate():
    lo, _ = records(poses=scan_poses(1), obj=truth().fd, gain=5.)
    hi, _ = records(poses=scan_poses(1), obj=truth().fd, gain=200.)
    f = [extract(r[0][0], half_samples=N//2, saturation_v=.99, holdoff_s=3e-6, air=r[0][1]) for r in (lo, hi)]
    assert f[1].diagnostics["clipped_off_time_samples"] > f[0].diagnostics["clipped_off_time_samples"]
    assert f[1].first_usable_s > f[0].first_usable_s
    g = apply_gates(f[1], log_gates(1e-6, 6e-4, 30))
    assert g.edges[:, 0].min() >= f[1].first_usable_s-1/FS


def test_background_mismatch_and_drift_are_rejected():
    recs, _ = records(poses=scan_poses(2), obj=truth().fd)
    kw = dict(half_samples=N//2, saturation_v=.99, holdoff_s=3e-6)
    with pytest.raises(ValueError, match="pose"):
        extract(recs[0][0], air=recs[1][1], **kw)
    shifted = replace(recs[0][1], rx_v=recs[0][1].rx_v*1.2)
    with pytest.raises(ValueError, match="drift"):
        extract(recs[0][0], air=recs[0][1], air_after=shifted, max_air_drift=1e-9, **kw)
    with pytest.raises(ValueError, match="settings"):
        extract(recs[0][0], air=replace(recs[0][1], rx_gain=1.), **kw)
    one = replace(recs[0][0], rx_v=recs[0][0].rx_v[:, :1], current_a=recs[0][0].current_a[:1])
    with pytest.raises(ValueError, match="repeated"):
        extract(one, **kw)


def test_background_is_needed_when_direct_coupling_is_large():
    recs, _ = records(poses=scan_poses(1), obj=truth().fd, mutual=(3e-6,),
                      front=Front(noise_v_per_rthz=0, rx_gain=2., rx_bandwidth_hz=6e4))
    kw = dict(half_samples=N//2, saturation_v=.99, holdoff_s=3e-6)
    with_bg = extract(recs[0][0], air=recs[0][1], **kw)
    without = extract(recs[0][0], **kw)
    early = (with_bg.t_s > 4e-6) & (with_bg.t_s < 1e-5)
    assert np.max(abs(without.v[:, early]-with_bg.v[:, early])) > .1*np.max(abs(with_bg.v[:, early]))


def test_gate_noise_matches_empirical_scatter():
    poses = np.repeat(scan_poses(1), 24, axis=0)
    recs, _ = records(poses=poses, obj=None, periods=16, seed=5)
    gates = []
    for rec, _ in recs:
        tr = extract(rec, half_samples=N//2, saturation_v=.99, holdoff_s=3e-6)
        gates.append(apply_gates(tr, log_gates(2e-5, 6e-4, 8)))
    v = np.stack([g.v[0] for g in gates])
    ratio = v.std(0, ddof=1)/np.mean([g.sigma[0] for g in gates], axis=0)
    assert np.all((ratio > .5) & (ratio < 1.7)) and .75 < np.median(ratio) < 1.35


# ------------------------------------------------------------ inversion

@pytest.fixture(scope="module")
def separate():
    return dataset(obj=truth().fd)


@pytest.mark.parametrize("probe_f,probe_i", [(FORWARD, INVERSE), (MONO_F, MONO_I)])
def test_known_position_tensor_recovery(probe_f, probe_i):
    obj = truth()
    d = dataset(probe_f, obj.fd)
    out = invert(d, probe_i, position_m=POS)
    want = effective(obj, d.center_s)
    err = np.linalg.norm(out["tensors"]-want, axis=(1, 2))/np.linalg.norm(want, axis=(1, 2))
    assert out["linear"]["rank"] == 6 and out["linear"]["condition"] < 50
    assert err[:15].max() < .04
    assert not out["physical_accuracy_validated"]


@pytest.mark.parametrize("probe_f,probe_i", [(FORWARD, INVERSE), (MONO_F, MONO_I)])
def test_unknown_position_is_located_with_honest_flag(probe_f, probe_i):
    d = dataset(probe_f, truth().fd)
    out = invert(d, probe_i, bounds=BOUNDS)
    assert out["location"]["identifiable"]
    assert np.linalg.norm(out["position_m"]-POS) < 5e-4
    want = effective(truth(), d.center_s)
    err = np.linalg.norm(out["tensors"]-want, axis=(1, 2))/np.linalg.norm(want, axis=(1, 2))
    assert err[:15].max() < .04


def test_frame_method_recovers_orientation_and_nonnegative_eigenvalues(separate):
    out = invert(separate, INVERSE, bounds=BOUNDS, method="frame")
    fr = out["frame"]
    assert np.all(fr["eigenvalues"] >= 0) and fr["orientation_identifiable"]
    # Axes are defined up to sign.
    inner = np.abs(fr["rotation_table_object"].T@R_OBJ)
    assert np.allclose(inner.max(0), 1, atol=2e-3)
    want = effective(truth(), separate.center_s)
    lam = np.diagonal(R_OBJ.T@want@R_OBJ, axis1=1, axis2=2)
    for j in range(3):
        k = int(np.argmax(inner[:, j]))
        assert nrmse_percent(fr["eigenvalues"][:, k], lam[:, j], threshold=.05) < 6


def test_frame_method_bias_is_visible_for_rotating_eigenvectors():
    d = dataset(obj=truth(twist_deg=45.).fd)
    out = invert(d, INVERSE, position_m=POS)
    assert not out["eigen"]["common_frame_supported"]
    fr = solve_frame(d, INVERSE, BOUNDS, start_position=POS, start_rotation=out["eigen"]["frame"])
    assert fr["reduced_chi2"] > 3*np.mean(out["linear"]["normalized_rms"]**2)


def test_step_response_after_pulse_and_receiver_correction(separate):
    out = invert(separate, INVERSE, position_m=POS)
    model = relaxation_model(separate.center_s, separate.edges_s, out["tensors"], factor=factor,
                             rx_pole_hz=5e5, sigma=out["component_std"].mean(1))
    t = np.logspace(-4.9, -3.6, 15)
    want = truth().td(t)
    err = np.linalg.norm(model.td(t)-want, axis=(1, 2))/np.linalg.norm(want, axis=(1, 2))
    assert np.median(err) < .03
    raw = np.linalg.norm(effective(truth(), t)-want, axis=(1, 2))/np.linalg.norm(want, axis=(1, 2))
    assert np.median(raw) > 5*np.median(err)          # correction matters
    assert model.C0 is None


def test_sphere_gives_isotropic_tensor():
    d = dataset(obj=isotropic(lambda w: sphere_spectrum(w, .007, 3e7)))
    out = invert(d, INVERSE, position_m=POS)
    m = out["tensors"][:12]
    dev = m-np.trace(m, axis1=1, axis2=2)[:, None, None]/3*np.eye(3)
    assert np.linalg.norm(dev)/np.linalg.norm(m) < .02
    assert out["frame"] is None


def test_rank_deficient_scan_is_refused(separate):
    same = replace(separate, poses=np.repeat(separate.poses[:1], len(separate.poses), axis=0))
    with pytest.raises(ValueError, match="not observable"):
        solve_linear(same, INVERSE, POS)


def test_straight_line_scan_is_flagged_not_trusted():
    """Level probe on one line: the cross-track direction is never excited."""
    poses = np.tile(np.eye(4), (24, 1, 1))
    poses[:, 0, 3] = np.linspace(-.04, .04, 24)
    poses[:, 2, 3] = .035
    recs, _ = records(obj=truth().fd, poses=poses)
    from prism.td_mpt import assemble
    gates, ref = [], []
    for rec, air in recs:
        tr = extract(rec, half_samples=N//2, saturation_v=.99, holdoff_s=3e-6, air=air)
        gates.append(apply_gates(tr, log_gates(8e-6, 6e-4, 12)))
        ref.append(tr.reference_a)
    d = assemble(gates, poses, ref)
    loc = solve_position(d, INVERSE, BOUNDS, max_condition=200.)
    assert not loc["identifiable"]


def test_position_bounds_are_respected_and_flagged(separate):
    box = ((-.03, -.03, -.05), (.03, .03, -.02))      # truth is at -0.012
    loc = solve_position(separate, INVERSE, box)
    assert loc["on_bound"] and not loc["identifiable"]


def test_position_std_covers_error_over_seeds():
    z = []
    for seed in range(4):
        d = dataset(obj=truth().fd, seed=seed, noise=2e-8)
        loc = solve_position(d, FORWARD, BOUNDS)          # matched field model: noise only
        z.append(np.abs(loc["position_m"]-POS)/loc["std_m"])
    assert np.mean(np.asarray(z) < 3) >= .9


def test_pose_error_propagation_grows_with_stated_error(separate):
    a = pose_uncertainty(separate, INVERSE, POS, position_std_m=5e-4, angle_std_deg=.1, draws=12)
    b = pose_uncertainty(separate, INVERSE, POS, position_std_m=2e-3, angle_std_deg=.5, draws=12)
    assert np.median(b/a) > 2


def test_rx_pole_factor_guard():
    assert np.isclose(rx_pole_factor([0.], 1e5)[0], 1)
    with pytest.raises(ValueError):
        rx_pole_factor([1e6], 1e5)


def test_tddata_validation(separate):
    with pytest.raises(ValueError):
        replace(separate, sigma=np.zeros_like(separate.sigma))
    with pytest.raises(ValueError):
        replace(separate, reference_a=-separate.reference_a)
    assert isinstance(separate, TDData)
    with pytest.raises(ValueError):
        invert(separate, INVERSE)
