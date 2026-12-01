from dataclasses import replace

import numpy as np
import pytest

from prism import stepped_sine
from prism.conventions import pack
from prism.fd_inversion import (SpectrumSet, apply_calibration, invert_spectrum, ratio_statistics,
                                stack, subtract)
from prism.multisine import (MultisineDesign, analyse, crest_factor, design, frequency_targets,
                             minimise_crest, schroeder_phases, second_order_hits, select_bins,
                             synthesize, third_order_hits)
from prism.simulate import scan_poses
from .fd_case import FORWARD, INVERSE, POS, bench, receive_calibration, truth

FS, NS = 125e6/128, 16384


def small_design(**kw):
    kw.setdefault("seed", 1)
    return design(frequency_targets(300, 1e5, 10), sample_rate_hz=FS, samples=NS, **kw)


# ------------------------------------------------------------ design

def test_range_100_hz_to_100_khz_is_supported_on_exact_bins():
    d = design(frequency_targets(100, 1e5, 16), sample_rate_hz=125e6/256, samples=32768)
    assert d.frequency_hz[0] < 110 and d.frequency_hz[-1] > 9e4
    assert np.allclose(d.frequency_hz*d.samples/d.sample_rate_hz, d.bins)
    assert np.max(abs(d.meta["snap_error"])) < .25


def test_odd_bins_avoid_second_order_contamination():
    d = small_design()
    assert np.all(d.bins % 2 == 1) and second_order_hits(d.bins) == []
    assert second_order_hits([1, 2, 3]) == [1, 2, 3]


def test_third_order_hits_are_enumerated_correctly():
    assert third_order_hits([1, 3, 9]) == [1, 3, 9]      # 1+1-3=-1, 1+1+1, 3+3+3
    assert third_order_hits([5, 7, 9]) == [5, 7, 9]      # 2*7-9=5, 5+9-7=7, 2*7-5=9
    assert third_order_hits([5, 100]) == []


def test_collision_avoidance_reduces_hits():
    t = frequency_targets(1e3, 1e5, 12, "linear")
    a, _ = select_bins(t, sample_rate_hz=FS, samples=NS, avoid_collisions=False)
    b, _ = select_bins(t, sample_rate_hz=FS, samples=NS, avoid_collisions=True)
    assert len(third_order_hits(b)) < len(third_order_hits(a))


def test_custom_spacing_and_bad_requests():
    assert np.array_equal(frequency_targets(1, 2, 2, "custom", [10., 20.]), [10., 20.])
    with pytest.raises(ValueError):
        select_bins([FS*.45], sample_rate_hz=FS, samples=NS)
    with pytest.raises(ValueError):
        frequency_targets(10, 1, 5)
    with pytest.raises(ValueError):
        design([1e3, 2e3], relative_amplitude=[1.])


def test_crest_factor_minimisation_beats_zero_and_schroeder():
    d = small_design()
    a = np.ones(len(d.bins))
    phi, c = minimise_crest(d.bins, a, NS, seed=1)
    zero = crest_factor(synthesize(d.bins, a, np.zeros_like(a), NS))
    sch = crest_factor(synthesize(d.bins, a, schroeder_phases(a), NS))
    assert c < sch < zero
    # Widely log-spaced tones cannot approach the dense-multisine limit.
    assert c < .95*sch and c < 2.9
    assert np.isclose(crest_factor(synthesize(d.bins, a, phi, 4*NS)), c, rtol=.02)


def test_design_respects_peak_voltage_and_independent_controls():
    rel = np.linspace(1, 3, 10)
    phi = np.linspace(0, 1, 10)
    d = small_design(relative_amplitude=rel, phases=phi, peak_v=.08)
    assert np.isclose(d.peak_v, .08) and np.allclose(d.amplitude_v/d.amplitude_v[0], rel)
    assert np.array_equal(d.phase_rad, phi)


def test_invalid_designs_rejected():
    with pytest.raises(ValueError):
        MultisineDesign(np.array([3, 1]), np.ones(2), np.zeros(2), 64, 1.)
    with pytest.raises(ValueError):
        MultisineDesign(np.array([40]), np.ones(1), np.zeros(1), 64, 1.)


# ------------------------------------------------------------ analysis

def acquire(b, d, pose, obj, periods=8, seed=0):
    return b.acquire(d.waveform(), pose, obj, POS, periods=periods, rng=np.random.default_rng(seed), kind="voltage")


def test_impedance_is_current_normalised_not_voltage_normalised():
    b, d, p = bench(noise_v_per_rthz=0, current_noise_a=0, adc_bits=24), small_design(), scan_poses(1)[0]
    r = analyse(acquire(b, d, p, None), d)
    w = 2*np.pi*d.frequency_hz
    want = -1j*w*3e-7*np.array(list(receive_calibration(b, d.frequency_hz).values()))
    assert np.allclose(r["z_ohm"][:, 0], want, rtol=2e-3)
    # The inductive coil makes the current strongly frequency dependent.
    assert r["current_a"][-1]/r["current_a"][0] < .5*d.amplitude_v[-1]/d.amplitude_v[0]


def test_sigma_is_calibrated_against_repeats():
    b, d, p = bench(), small_design(), scan_poses(1)[0]
    z, s = [], []
    for k in range(30):
        r = analyse(acquire(b, d, p, truth().fd, seed=k), d)
        z.append(r["z_ohm"][:, 0])
        s.append(r["sigma_ohm"][:, 0])
    z = np.asarray(z)
    emp = np.sqrt((z.real.var(0, ddof=1)+z.imag.var(0, ddof=1))/2)
    ratio = emp/np.sqrt(np.mean(np.square(s), axis=0))
    assert .8 < np.median(ratio) < 1.25 and ratio.max() < 1.6


def test_clean_record_passes_quality():
    b, d = bench(), small_design()
    r = analyse(acquire(b, d, scan_poses(1)[0], truth().fd), d, saturation_v=.99)
    assert r["quality_ok"], r["reasons"]
    assert abs(r["leakage"]["clock_error_ppm"]) < 5


def test_clock_error_is_detected_and_estimated():
    b, d = bench(clock_ppm=400., oversample=8), small_design()
    r = analyse(acquire(b, d, scan_poses(1)[0], None), d)
    assert "clock_drift" in r["reasons"]
    assert np.isclose(r["leakage"]["clock_error_ppm"], 400, rtol=.05)


def test_noncoherent_tone_is_reported_as_leakage():
    b, d, p = bench(current_noise_a=0), small_design(), scan_poses(1)[0]
    rec = acquire(b, d, p, None)
    t = np.arange(rec.current_a.size)/FS
    spur = .5*np.max(abs(rec.current_a))*np.cos(2*np.pi*(d.bins[4]+.5)*FS/NS*t).reshape(rec.current_a.shape)
    r = analyse(replace(rec, current_a=rec.current_a+spur), d)
    assert "spectral_leakage" in r["reasons"]


@pytest.mark.parametrize("order,name", [(2, "even"), (3, "odd")])
def test_nonlinearity_is_detected_on_the_right_lines(order, name):
    b, d, p = bench(), small_design(), scan_poses(1)[0]
    rec = acquire(b, d, p, truth().fd)
    x = rec.current_a/np.max(abs(rec.current_a))
    bad = replace(rec, current_a=rec.current_a+.15*np.max(abs(rec.current_a))*x**order)
    r = analyse(bad, d)
    assert f"{name}_order_distortion_current" in r["reasons"]
    other = "odd" if name == "even" else "even"
    assert f"{other}_order_distortion_current" not in r["reasons"]


def test_saturation_mismatch_and_short_records_are_refused():
    b, d, p = bench(), small_design(), scan_poses(1)[0]
    rec = acquire(b, d, p, None)
    with pytest.raises(ValueError, match="saturation"):
        analyse(replace(rec, rx_v=rec.rx_v*0+1.), d, saturation_v=.99)
    with pytest.raises(ValueError, match="coherent"):
        analyse(rec, replace(d, samples=NS*2))
    with pytest.raises(ValueError, match="three settled"):
        analyse(acquire(b, d, p, None, periods=3), d)
    with pytest.raises(ValueError, match="current"):
        analyse(replace(rec, current_a=rec.current_a*0), d)


# ------------------------------------------------------------ inversion

def multisine_set(b, d, obj, poses, seed=0):
    rows = []
    for k, p in enumerate(poses):
        s = analyse(acquire(b, d, p, obj, seed=seed+2*k), d)
        a = analyse(acquire(b, d, p, None, seed=seed+2*k+1), d)
        dz, sig = subtract(s, a)
        rows.append((d.frequency_hz, dz, sig, p))
    return apply_calibration(stack(rows), receive_calibration(b, d.frequency_hz))


def test_multisine_tensor_spectrum_against_truth():
    b, d, obj = bench(), small_design(), truth()
    s = multisine_set(b, d, obj.fd, scan_poses(16))
    out = invert_spectrum(s, INVERSE, position_m=POS)
    want = obj.fd(2*np.pi*d.frequency_hz)
    err = np.linalg.norm(out["tensors"]-want, axis=(1, 2))/np.linalg.norm(want, axis=(1, 2))
    assert out["solved"].all() and set(out["rank"]) == {6}
    assert err[4:].max() < .02
    # Below about 2 kHz the RX signal falls with frequency; the error stays inside
    # the reported uncertainty instead of inside a fixed percentage.
    dev = pack(out["tensors"]-want)
    z = np.concatenate([dev.real, dev.imag])/np.concatenate([out["component_std"]]*2)
    assert np.sqrt(np.mean(z[:3]**2)) < 2.5


def test_position_from_all_tones_jointly():
    b, d, obj = bench(), small_design(), truth()
    s = multisine_set(b, d, obj.fd, scan_poses(16))
    out = invert_spectrum(s, INVERSE, bounds=((-.03, -.03, -.05), (.03, .03, .005)))
    assert out["location"]["identifiable"] and np.linalg.norm(out["position_m"]-POS) < 5e-4


def test_multisine_agrees_with_stepped_sine_reference():
    b, obj, p = bench(), truth(), scan_poses(1)[0]
    d = small_design()
    ms = analyse(acquire(b, d, p, obj.fd, periods=16), d)
    rows = []
    for k, f in enumerate(d.frequency_hz):
        tone = stepped_sine.Tone(int(d.bins[k]), NS, FS, float(d.amplitude_v[k]))
        rec = b.acquire(tone.waveform(), p, obj.fd, POS, periods=16, rng=np.random.default_rng(99+k), kind="voltage")
        rows.append(stepped_sine.analyse(rec, tone, saturation_v=.99))
    fd = stepped_sine.combine(rows)
    assert np.allclose(fd["frequency_hz"], ms["frequency_hz"])
    diff = np.abs(fd["z_ohm"]-ms["z_ohm"])[:, 0]
    tol = 5*np.sqrt(2)*np.sqrt(fd["sigma_ohm"][:, 0]**2+ms["sigma_ohm"][:, 0]**2)+2e-4*np.abs(ms["z_ohm"][:, 0])
    assert np.all(diff < tol)
    assert stepped_sine.duration_s([stepped_sine.Tone(int(q), NS, FS, 1.) for q in d.bins], 16) > 9*16*d.period_s


def test_unrealisable_tone_is_refused():
    with pytest.raises(ValueError):
        stepped_sine.plan([.01])


def test_stepped_sine_plan_is_coherent():
    tones = stepped_sine.plan([100., 1234., 1e5])
    for t, f in zip(tones, [100., 1234., 1e5]):
        assert np.isclose(t.cycles, t.frequency_hz*t.samples/t.sample_rate_hz)
        assert abs(t.frequency_hz/f-1) < .05 and t.sample_rate_hz/t.frequency_hz >= 4


def test_rank_deficient_geometry_leaves_frequency_unsolved():
    b, d, obj = bench(), small_design(), truth()
    s = multisine_set(b, d, obj.fd, np.repeat(scan_poses(1), 8, axis=0))
    out = invert_spectrum(s, INVERSE, position_m=POS)
    assert not out["solved"].any() and np.isnan(out["tensors"]).all() and out["eigen"] is None
    assert set(out["status"]) == {"REMEASURE_GEOMETRY"}


def test_calibration_must_cover_every_frequency():
    b, d, obj = bench(), small_design(), truth()
    s = multisine_set(b, d, obj.fd, scan_poses(8))
    table = receive_calibration(b, d.frequency_hz)
    table.pop(d.frequency_hz[3])
    with pytest.raises(ValueError, match="no calibration"):
        apply_calibration(s, table)


def test_uncalibrated_receiver_biases_the_tensor():
    b, d, obj = bench(), small_design(), truth()
    poses = scan_poses(12)
    good = multisine_set(b, d, obj.fd, poses)
    raw = apply_calibration(good, {f: 1/c for f, c in receive_calibration(b, d.frequency_hz).items()})
    want = obj.fd(2*np.pi*d.frequency_hz)
    e = [np.linalg.norm(invert_spectrum(q, INVERSE, position_m=POS)["tensors"][-1]-want[-1])/np.linalg.norm(want[-1])
         for q in (good, raw)]
    assert e[1] > 10*e[0]


def test_background_mismatch_rejected():
    b, d, p = bench(), small_design(), scan_poses(2)
    s = analyse(acquire(b, d, p[0], truth().fd), d)
    a = analyse(acquire(b, d, p[1], None), d)
    with pytest.raises(ValueError, match="pose"):
        subtract(s, a)
    a2 = dict(s, z_ohm=s["z_ohm"]*1.5)
    with pytest.raises(ValueError, match="drift"):
        subtract(s, s, a2, max_drift_ohm=1e-9)


def test_ratio_statistics_cancels_common_noise():
    rng = np.random.default_rng(0)
    g = 1+.2*(rng.normal(size=50)+1j*rng.normal(size=50))
    z, s = ratio_statistics(3j*g[None], g)
    assert np.isclose(z[0], 3j) and s[0] < 1e-12
    with pytest.raises(ValueError):
        ratio_statistics(np.ones((1, 2), complex), np.ones(2, complex))


def test_spectrum_set_validation():
    with pytest.raises(ValueError):
        SpectrumSet(np.array([1., 2.]), np.zeros((2, 1, 1)), np.zeros((2, 1, 1)), np.eye(4)[None])
    assert FORWARD.channels == 1


def test_gain_drift_and_dead_receiver_are_reported():
    from prism.signal_evidence import receiver_health
    b, d = bench(), small_design()
    rec = acquire(b, d, scan_poses(1)[0], truth().fd, periods=10)
    assert receiver_health(rec.rx_v, rec.current_a) == []
    ramp = np.linspace(.95, 1.05, 10)[None, :, None]
    assert receiver_health(rec.rx_v*ramp, rec.current_a) == ["gain_drift_rx0"]
    # The same drift in both channels is a source change, not a receiver fault.
    assert receiver_health(rec.rx_v*ramp, rec.current_a*ramp[0]) == []
    assert receiver_health(rec.rx_v*0, rec.current_a) == ["receiver_dead_rx0"]
