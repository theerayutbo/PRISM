from dataclasses import replace

import numpy as np
import pytest

from prism import chirp, stepped_sine
from prism.chirp import ChirpDesign, analyse, deconvolve, tukey
from prism.fd_inversion import apply_calibration, invert_spectrum, stack, subtract
from prism.simulate import scan_poses
from .fd_case import INVERSE, POS, bench, receive_calibration, truth

FS, NS = 125e6/128, 16384
TARGETS = np.geomspace(1.5e3, 9e4, 10)


def sweep(**kw):
    kw.setdefault("f_start_hz", 500.)
    kw.setdefault("f_stop_hz", 1.2e5)
    kw.setdefault("duration_s", .014)
    return ChirpDesign(samples=NS, sample_rate_hz=FS, **kw)


def acquire(b, d, pose, obj, periods=12, seed=0):
    return b.acquire(d.waveform(), pose, obj, POS, periods=periods, rng=np.random.default_rng(seed), kind="voltage")


@pytest.mark.parametrize("kind", ["linear", "log"])
def test_instantaneous_frequency_matches_waveform_phase(kind):
    d = sweep(kind=kind, window="none")
    x = d.waveform()[:d.sweep_samples]
    up = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    frac = -x[up]/(x[up+1]-x[up])
    t = (up+frac)/FS
    f = 1/np.diff(t)
    mid = (t[:-1]+t[1:])/2
    sel = (mid > .002) & (mid < .012)
    # Linear interpolation of crossings limits accuracy at high frequency.
    assert np.median(np.abs(f[sel]/d.instantaneous_frequency(mid[sel])-1)) < .02
    assert np.isclose(d.instantaneous_frequency(0), 500) and np.isclose(d.instantaneous_frequency(.014), 1.2e5)


def test_log_sweep_gives_equal_time_per_octave():
    d = sweep(kind="log")
    t = np.linspace(0, d.duration_s, 5)
    assert np.allclose(np.diff(np.log(d.instantaneous_frequency(t))), np.log(240)/4)


def test_taper_and_peak():
    d = sweep(peak_v=.08)
    x = d.waveform()
    assert np.isclose(np.max(abs(x)), .08) and np.all(x[d.sweep_samples:] == 0)
    assert abs(x[0]) < 1e-3*.08
    assert tukey(100, 0).min() == 1 and tukey(100, 1)[0] < .01


@pytest.mark.parametrize("kw", [{"f_stop_hz": 400.}, {"f_stop_hz": FS*.45}, {"duration_s": 1.},
                                {"duration_s": 1e-3}, {"kind": "x"}, {"window": "x"}])
def test_invalid_sweeps_rejected(kw):
    with pytest.raises(ValueError):
        sweep(**kw)


def test_deconvolution_bias_and_noise_floor():
    rng = np.random.default_rng(0)
    i = np.ones((8, 3))*np.array([1., 1e-1, 1e-5])+0j
    v = (2j*i)[None]+1e-9*(rng.normal(size=(1, 8, 3)))
    z, s, bias, coh = deconvolve(v, i, regularisation=1e-6)
    assert np.allclose(z[0, :2], 2j, rtol=2e-4) and bias[2] < 1e-3 and abs(z[0, 2]) < .01
    assert coh[0, 0] > .99
    noise = rng.normal(size=(1, 400, 3))+1j*rng.normal(size=(1, 400, 3))
    ref = rng.normal(size=(400, 3))+1j*rng.normal(size=(400, 3))
    assert deconvolve(noise, ref)[3].max() < .02


@pytest.mark.parametrize("kind", ["linear", "log"])
def test_impedance_matches_stepped_sine_baseline(kind):
    b, obj, p = bench(), truth(), scan_poses(1)[0]
    d = sweep(kind=kind)
    f0 = FS/NS
    cycles = np.unique(np.round(TARGETS/f0).astype(int))
    r = analyse(acquire(b, d, p, obj.fd, periods=24), d, cycles*f0)
    rows = []
    for c in cycles:
        tone = stepped_sine.Tone(int(c), NS, FS, .3)
        rec = b.acquire(tone.waveform(), p, obj.fd, POS, periods=24, rng=np.random.default_rng(int(c)), kind="voltage")
        rows.append(stepped_sine.analyse(rec, tone))
    ref = stepped_sine.combine(rows)
    assert r["supported"].all()
    err = np.abs(r["z_ohm"]-ref["z_ohm"])[:, 0]
    tol = 6*np.sqrt(2)*np.sqrt(r["sigma_ohm"][:, 0]**2+ref["sigma_ohm"][:, 0]**2)+3e-3*np.abs(ref["z_ohm"][:, 0])
    assert np.all(err < tol)


def test_reported_sigma_tracks_scatter():
    b, d, p = bench(), sweep(), scan_poses(1)[0]
    z, s = [], []
    for k in range(25):
        r = analyse(acquire(b, d, p, truth().fd, seed=k), d, TARGETS)
        z.append(r["z_ohm"][:, 0])
        s.append(r["sigma_ohm"][:, 0])
    z = np.asarray(z)
    emp = np.sqrt((z.real.var(0, ddof=1)+z.imag.var(0, ddof=1))/2)
    ratio = emp/np.sqrt(np.mean(np.square(s), axis=0))
    assert .6 < np.median(ratio) < 1.4


def test_confidence_falls_with_noise_and_out_of_band_is_nan():
    d, p = sweep(), scan_poses(1)[0]
    targets = np.r_[100., TARGETS, 2e5]
    quiet = analyse(acquire(bench(), d, p, truth().fd), d, targets)
    loud = analyse(acquire(bench(noise_v_per_rthz=1e-6), d, p, truth().fd), d, targets)
    assert np.isnan(quiet["z_ohm"][[0, -1]]).all() and not quiet["supported"][[0, -1]].any()
    assert quiet["confidence"][[0, -1]].max() == 0
    assert np.median(quiet["confidence"][1:-1]) > np.median(loud["confidence"][1:-1])
    assert np.all(loud["sigma_ohm"][1:-1] > 10*quiet["sigma_ohm"][1:-1])


def test_bins_without_current_are_not_used():
    b, p = bench(), scan_poses(1)[0]
    d = sweep(f_start_hz=5e3, f_stop_hz=2e4)
    r = analyse(acquire(b, d, p, truth().fd), d, [1e4])
    assert r["supported"].all()
    out = r["bins"]["bias"][(r["bins"]["frequency_hz"] > 6e4)]
    assert np.median(out) < .9


def test_tail_warning_for_single_shot_use():
    p = scan_poses(1)[0]
    full = ChirpDesign(500., 1.2e5, NS/FS, NS, FS, window="none")
    padded = sweep()
    a = analyse(acquire(bench(), full, p, truth().fd), full, TARGETS)
    b = analyse(acquire(bench(), padded, p, truth().fd), padded, TARGETS)
    assert not a["single_shot_safe"] and b["tail_ratio"] < a["tail_ratio"]


def chirp_set(b, d, obj, poses, seed=0):
    rows = []
    for k, p in enumerate(poses):
        s = analyse(acquire(b, d, p, obj, seed=seed+2*k), d, TARGETS)
        a = analyse(acquire(b, d, p, None, seed=seed+2*k+1), d, TARGETS)
        dz, sig = subtract(s, a)
        rows.append((TARGETS, dz, sig, p))
    return apply_calibration(stack(rows), receive_calibration(b, TARGETS))


@pytest.mark.parametrize("kind", ["linear", "log"])
def test_chirp_tensor_spectrum_against_truth(kind):
    b, obj = bench(), truth()
    out = invert_spectrum(chirp_set(b, sweep(kind=kind), obj.fd, scan_poses(16)), INVERSE, position_m=POS)
    want = obj.fd(2*np.pi*TARGETS)
    err = np.linalg.norm(out["tensors"]-want, axis=(1, 2))/np.linalg.norm(want, axis=(1, 2))
    assert out["solved"].all() and np.median(err) < .03 and err[4:].max() < .05


def test_record_design_mismatch_and_saturation():
    b, d, p = bench(), sweep(), scan_poses(1)[0]
    rec = acquire(b, d, p, None)
    with pytest.raises(ValueError, match="match"):
        analyse(rec, replace(d, samples=NS*2), TARGETS)
    with pytest.raises(ValueError, match="saturation"):
        analyse(replace(rec, rx_v=rec.rx_v+2), d, TARGETS, saturation_v=.99)
    with pytest.raises(ValueError, match="three settled"):
        analyse(acquire(b, d, p, None, periods=3), d, TARGETS)


def test_crest_is_low_by_construction():
    assert 1.4 < chirp.crest(sweep()) < 1.7
    assert chirp.duration_s(sweep(), 4) == pytest.approx(4*NS/FS)
