"""Physics-based prediction of what a waveform would tell us, before measuring.

Linear-Gaussian model on a fixed relaxation grid. Parameters theta are the six
components of each relaxation tensor plus one static (DC-limit) tensor. The same
parameters predict FD and TD data, so different excitation types are compared in
one currency: information about the object.

No trained model and no measured data are used here. Predictions inherit every
assumption of the coil, noise and dipole models.
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .chirp import ChirpDesign
from .coil_circuit import CoilPair, periodic_response
from .coil_models import ProbeGeometry
from .conventions import axis, pack, positive
from .dsrf import TensorDSRF, fit_tensor_fd, td_kernel
from .identifiability import ScalarData, assess, join, quantity_intervals
from .multisine import crest_factor, schroeder_phases, select_bins, synthesize
from .physics import MU0
from .pulse import clamped_pulse_current
from .relaxation_bounds import ObjectPrior, rate_bounds


KINDS = ("sine", "pulse", "multisine", "chirp")


@dataclass(frozen=True)
class Constraints:
    """Instrument and coil limits. Defaults follow the RedPitayaCore-MCP ceilings."""
    max_drive_v: float = 0.1
    max_current_a: float = 0.5
    f_min_hz: float = 100.0
    f_max_hz: float = 1e5
    max_time_s: float = 2.0
    max_energy_j: float = 1.0
    max_crest: float = 4.5
    max_duty: float = 0.2
    sample_rate_hz: float = 125e6/128
    samples: int = 16384
    clock_hz: float = 125e6
    clamp_v: float = 100.0
    pulse_drive_v: float = 5.0
    pulse_source_ohm: float = 0.5
    td_holdoff_s: float = 8e-6
    rx_headroom: float = 0.9
    tone_switch_s: float = 1e-3          # idle time per stepped-sine tone


@dataclass(frozen=True)
class LibraryEntry:
    name: str
    material: str
    theta: np.ndarray             # (K+1, 6); row 0 is the static tensor


@dataclass(frozen=True)
class Scene:
    probe: ProbeGeometry
    pair: CoilPair
    poses: np.ndarray
    position_m: np.ndarray
    zeta: np.ndarray
    library: tuple
    noise_v_per_rthz: float = 5e-9
    noise_corner_hz: float = 0.0
    current_noise_a: float = 1e-6
    rx_bandwidth_hz: float = 4e5
    rx_gain: float = 50.0
    adc_bits: int = 14
    adc_full_scale_v: float = 1.0
    mutual_h: float = 3e-7
    background: bool = True
    constraints: Constraints = field(default_factory=Constraints)
    object_prior: ObjectPrior | None = None
    report_band_hz: tuple = (3e3, 1.2e4)      # where an absolute spectrum is wanted

    def pose_information(self, poses=None):
        a = self.probe.design(self.position_m, self.poses if poses is None else poses)
        return a.T@a


def entry_from_spectrum(name, material, omega, tensors, zeta):
    """Project a reference spectrum (analytic or FEM) on the shared grid."""
    fit = fit_tensor_fd(omega, tensors, zeta=zeta, iterations=6000)
    return LibraryEntry(name, material, np.vstack([pack(fit.C0+fit.C.sum(0))[None], pack(fit.C)]))


def entry_from_model(name, material, model: TensorDSRF, zeta):
    w = np.geomspace(zeta[0]/3, zeta[-1]*3, 80)
    return entry_from_spectrum(name, material, w, model.fd(w), zeta)


def prior_covariance(library, *, rotations=12, ridge=1e-3, seed=0):
    """Covariance of theta over the library with unknown orientation. ((K+1)*6)^2.

    Ordering: spectral index slow, tensor component fast.
    """
    from scipy.spatial.transform import Rotation
    from .conventions import unpack
    rng = np.random.default_rng(seed)
    rows = []
    for e in library:
        t = unpack(e.theta)
        for r in Rotation.random(rotations, random_state=rng).as_matrix():
            rows.append(pack(r@t@r.T).ravel())
    x = np.asarray(rows)
    c = x.T@x/len(x)               # second moment: absence of the object is the null
    return c+ridge*np.trace(c)/len(c)*np.eye(len(c))


@dataclass(frozen=True)
class Candidate:
    kind: str
    params: dict

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("unknown excitation kind")


@dataclass(frozen=True)
class Prediction:
    """rows: whitened real spectral sensitivity, (J, K+1), one pose of unit field."""
    candidate: Candidate
    domain: str
    axis: np.ndarray
    rows: np.ndarray
    time_s: float
    energy_j: float
    crest: float
    peak_v: float
    peak_a: float
    rx_peak_v: float
    violations: tuple
    sigma: np.ndarray
    detail: dict = field(default_factory=dict)

    @property
    def feasible(self):
        return not self.violations

    @property
    def spectral_information(self):
        return self.rows.T@self.rows


def _fd_kernel(w, zeta):
    x = 1j*w[:, None]/zeta[None]
    return np.hstack([np.ones((len(w), 1)), -x/(1+x)])


def _noise_density(scene, f, fs):
    e2 = scene.noise_v_per_rthz**2*(1+scene.noise_corner_hz/np.maximum(f, 1e-12))
    lsb = 2*scene.adc_full_scale_v/2**scene.adc_bits
    return np.sqrt(e2+(lsb/np.sqrt(12)/scene.rx_gain)**2*2/fs)


def _chain(scene, w):
    return scene.pair.receive_transfer(w)/(1+1j*w/(2*np.pi*scene.rx_bandwidth_hz))**2


def _fd_prediction(scene, cand, f, current, t_int, n_tot, fs, extra):
    """current: peak phasor amplitude per f; t_int: averaging time per f."""
    w = 2*np.pi*f
    g = np.abs(_chain(scene, w))
    e = _noise_density(scene, f, fs)
    sv = e/np.sqrt(t_int)/g
    si = scene.current_noise_a*np.sqrt(2/n_tot)*w*scene.mutual_h
    sz = np.sqrt(sv**2+si**2)/current*(np.sqrt(2) if scene.background else 1)
    k = (-1j*w*MU0)[:, None]*_fd_kernel(w, scene.zeta)/sz[:, None]
    return np.vstack([k.real, k.imag]), sz


def _integral(pulse):
    """Integral of i^2 dt, trapezoid rule."""
    q = pulse.i_a**2
    return float(np.sum((q[1:]+q[:-1])/2*np.diff(pulse.t_s)))


def _library_volts(scene, rows):
    """Largest |response| over library entries and poses, per row of an unwhitened kernel."""
    a = scene.probe.design(scene.position_m, scene.poses)
    out = np.zeros(len(rows))
    for e in scene.library:
        out = np.maximum(out, np.max(np.abs(rows@e.theta@a.T), axis=1))
    return out


def _recovery_time(peak_v, limit_v, bandwidth_hz):
    """Time for a two-pole receiver to fall from an overload step to `limit_v`."""
    if peak_v <= limit_v:
        return 0.0
    x = 0.0
    for _ in range(60):                     # (1+x) exp(-x) = limit/peak
        x = np.log(peak_v/limit_v*(1+x))
    return float(x/(2*np.pi*bandwidth_hz))


def _drive_current(scene, wave, fs):
    i, v = periodic_response(wave, fs, scene.pair)
    rx = np.max(np.abs(np.diff(i)))*fs*scene.mutual_h*scene.rx_gain
    return i, rx


@lru_cache(maxsize=512)
def _multisine_bins(targets, fs, samples, min_hz):
    return select_bins(np.array(targets), sample_rate_hz=fs, samples=samples, avoid_collisions=False, min_hz=min_hz)[0]


def predict(scene, cand):
    """Prediction for one candidate. Infeasible settings return violations, not errors."""
    c, p = scene.constraints, cand.params
    v = []
    repeats = int(p.get("periods", 4))
    if repeats < 3:
        v.append("at_least_three_periods")
        repeats = 3
    r = scene.pair.tx.resistance_ohm
    if cand.kind == "pulse":
        fs = c.clock_hz/64
        n = int(p.get("samples", 4096))
        width = float(p["width_s"])
        period = n/fs
        drive = float(p.get("drive_v", c.pulse_drive_v))
        pulse, off = clamped_pulse_current(width_s=width, drive_v=drive,
                                           resistance_ohm=r+c.pulse_source_ohm,
                                           inductance_h=scene.pair.tx.inductance_h, clamp_v=c.clamp_v)
        half = period/2
        if width+off > .4*half:
            v.append("pulse_too_long_for_period")
        duty = 2*width/period
        if duty > c.max_duty:
            v.append("duty")
        if pulse.peak_a > c.max_current_a:
            v.append("current")
        if drive > c.pulse_drive_v:
            v.append("pulse_drive")
        z = scene.zeta
        fac = pulse.factor(z, t_zero_s=0.)/(1+np.exp(-np.minimum(z*half, 700)))
        stop = max(half-width-off-20e-6, 4*c.td_holdoff_s)
        edges = np.geomspace(c.td_holdoff_s, stop, 17)
        e = np.column_stack([edges[:-1], edges[1:]])
        t = e.mean(1)
        wg = np.diff(edges)
        dens = _noise_density(scene, np.array([1/(2*np.pi*q) for q in t]), fs)
        sv = dens*np.sqrt(1/(2*np.maximum(wg, 1/(2*scene.rx_bandwidth_hz))))/np.sqrt(2*repeats)
        sv = sv*(np.sqrt(2) if scene.background else 1)
        k = MU0*pulse.peak_a*td_kernel(t, z, fac, e)
        rows = np.hstack([np.zeros((len(t), 1)), k])/sv[:, None]
        time = period*(repeats+1)
        energy = 2*(repeats+1)*(_integral(pulse)*r
                                + .5*scene.pair.tx.inductance_h*pulse.peak_a**2)
        rms = np.sqrt(2*_integral(pulse)/period)
        # The object's own decay must fit the converter at the first gate.
        unit = np.hstack([np.zeros((len(t), 1)), k])
        target = _library_volts(scene, unit)[0]*scene.rx_gain
        if target > c.rx_headroom*scene.adc_full_scale_v:
            v.append("receiver_headroom")
        # The turn-off EMF may overload the receiver; it must recover before the first gate.
        emf = scene.mutual_h*pulse.peak_a/off*scene.rx_gain
        recovery = _recovery_time(emf, c.rx_headroom*scene.adc_full_scale_v, scene.rx_bandwidth_hz)
        if recovery > c.td_holdoff_s:
            v.append("receiver_recovery")
        return _finish(scene, cand, "td", t, rows, time, energy, pulse.peak_a/rms, drive, pulse.peak_a, emf, v,
                       sv, {"reference_a": pulse.peak_a, "turn_off_s": off, "edges_s": e, "recovery_s": recovery}, crest_limit=False)
    fs, n = c.sample_rate_hz, c.samples
    amp = float(p.get("amplitude_v", c.max_drive_v))
    if amp > c.max_drive_v*(1+1e-9):
        v.append("drive_voltage")
    if cand.kind in {"sine", "multisine"}:
        f_req = axis(np.sort(np.asarray(p["frequencies_hz"], float)), "frequency")
        if f_req[0] < c.f_min_hz*(1-1e-9) or f_req[-1] > c.f_max_hz*(1+1e-9):
            v.append("frequency_range")
        if f_req[-1] > .4*fs:
            return _empty(scene, cand, ["frequency_range"])
    if cand.kind == "sine":
        # One coherent record per tone at a decimation matched to the tone.
        t_int, n_tot, cur, rxp, pk, energy, fr, fss = [], [], [], [], [], 0.0, [], []
        for f in f_req:
            dec = max(1, int(2**np.floor(np.log2(max(c.clock_hz/(2*8*f), 1)))))
            dec = min(dec, 65536)
            fst = c.clock_hz/dec
            ns = min(n, int(np.ceil(fst/f*8/64)*64))
            if "samples" in p:                      # fixed record, as a concrete plan uses
                fst, ns = fs, int(p["samples"])
            cyc = max(1, round(f*ns/fst))
            f_act = cyc*fst/ns
            w = 2*np.pi*f_act
            i = amp*np.abs(scene.pair.solve(np.array([w]))["current_a_per_v"][0])
            tt = ns/fst*repeats
            t_int.append(tt)
            n_tot.append(ns*repeats)
            cur.append(i)
            pk.append(i)
            rxp.append(w*scene.mutual_h*i*scene.rx_gain)
            energy += .5*i*i*r*ns/fst*(repeats+1)
            fr.append(f_act)
            fss.append(fst)
        order = np.argsort(fr)
        f = np.asarray(fr)[order]
        rows, sz = _fd_prediction(scene, cand, f, np.asarray(cur)[order], np.asarray(t_int)[order],
                                  np.asarray(n_tot)[order], np.asarray(fss)[order], None)
        time = float(np.sum(t_int)/repeats*(repeats+1)+c.tone_switch_s*len(f_req))
        j = len(f)
        volts = _library_volts(scene, (rows[:j]+1j*rows[j:])*sz[:, None])*np.asarray(cur)[order]
        rxp = [x+float(scene.rx_gain*q) for x, q in zip(np.asarray(rxp)[order], volts)]
        return _finish(scene, cand, "fd", f, rows, time, energy, np.sqrt(2), amp, max(pk), max(rxp), v, sz, {})
    if cand.kind == "multisine":
        try:
            bins = _multisine_bins(tuple(float(q) for q in f_req), fs, n, c.f_min_hz)
        except ValueError:
            return _empty(scene, cand, v+["tones_not_distinct"])
        rel = (bins/bins[0])**float(p.get("tilt", 0.0))
        x = synthesize(bins, rel, schroeder_phases(rel), n)
        wave = x*amp/np.max(np.abs(x))
        crest = crest_factor(wave)
    else:
        try:
            d = ChirpDesign(float(p["f_start_hz"]), float(p["f_stop_hz"]), float(p["duration_s"]), n, fs,
                            amp, p.get("chirp_kind", "log"), float(p.get("taper", .1)))
        except ValueError as exc:
            return _empty(scene, cand, [f"invalid_chirp: {exc}"])
        if d.f_start_hz < c.f_min_hz*(1-1e-9) or d.f_stop_hz > c.f_max_hz*(1+1e-9):
            v.append("frequency_range")
        wave = d.waveform()
        crest = crest_factor(wave[:d.sweep_samples])
    i, rxp = _drive_current(scene, wave, fs)
    spec = np.abs(np.fft.rfft(i))*2/n
    tt, nt = n/fs*repeats, n*repeats
    if cand.kind == "multisine":
        f = bins*fs/n
        cur = spec[bins]
        detail = {"bins": bins}
    else:
        f = np.geomspace(d.f_start_hz*1.1, d.f_stop_hz*.9, int(p.get("analysis_points", 12)))
        fb = np.arange(len(spec))*fs/n
        # Equivalent current of the local quadratic fit (variance inflation 9/4). Windows
        # must not overlap, or the same bins would be counted as new information.
        half = min(.06, .5*np.log10(f[1]/f[0])) if len(f) > 1 else .06
        cur = np.array([np.sqrt(np.sum(spec[np.abs(np.log10(np.maximum(fb, 1e-9)/q)) < half]**2)/2.25) for q in f])
        ok = cur > 1e-3*max(cur.max(), 1e-300)
        f, cur = f[ok], cur[ok]
        detail = {}
    if not len(f) or np.any(cur <= 0):
        return _empty(scene, cand, ["no_current"])
    rows, sz = _fd_prediction(scene, cand, f, cur, tt, nt, fs, None)
    # Worst case: all object lines add in phase on top of the direct coupling.
    j = len(f)
    volts = _library_volts(scene, (rows[:j]+1j*rows[j:])*sz[:, None])*cur
    rxp += float(scene.rx_gain*(volts.sum() if cand.kind == "multisine" else volts.max()))
    energy = float(np.mean(i**2)*r*n/fs*(repeats+1))
    return _finish(scene, cand, "fd", f, rows, n/fs*(repeats+1), energy, crest, amp,
                   float(np.max(np.abs(i))), float(rxp), v, sz, detail)


def _empty(scene, cand, why):
    k = len(scene.zeta)+1
    return Prediction(cand, "none", np.zeros(0), np.zeros((0, k)), np.inf, np.inf, np.inf, 0., 0., 0.,
                      tuple(why), np.zeros(0))


def _finish(scene, cand, domain, ax, rows, time, energy, crest, pv, pa, rxp, v, sigma, detail, crest_limit=True):
    c = scene.constraints
    v = list(v)
    if time > c.max_time_s:
        v.append("time")
    if energy > c.max_energy_j:
        v.append("energy")
    if crest_limit and crest > c.max_crest:
        v.append("crest")
    if pa > c.max_current_a and "current" not in v:
        v.append("current")
    if domain == "fd" and rxp > c.rx_headroom*scene.adc_full_scale_v:
        v.append("receiver_headroom")
    return Prediction(cand, domain, np.asarray(ax), rows, float(time), float(energy), float(crest), float(pv),
                      float(pa), float(rxp), tuple(v), np.asarray(sigma), detail)


def _whitened(scene, candidate, rows, poses, theta, log_size):
    from dataclasses import replace
    if log_size:
        rows = predict(replace(scene, zeta=scene.zeta*np.exp(-2*log_size)), candidate).rows
    a = scene.probe.design(scene.position_m, poses)
    return (rows@(np.asarray(theta)*np.exp(3*log_size))@a.T).ravel()


def responses(scene, pred, theta, *, log_size=0.0):
    """Whitened noiseless data for a library entry, optionally rescaled in size.

    Exact eddy-current size scaling: amplitude exp(3s), rates exp(-2s).
    """
    return _whitened(scene, pred.candidate, pred.rows, scene.poses, theta, log_size)


def discriminability_of(scene, segments, *, step=1e-3):
    """Pairwise material distance for data actually taken: [(Prediction, poses), ...].

    Smallest and mean distance in noise sigmas. The unknown object size is projected
    out, because size and conductivity trade against each other. Orientation is taken
    as known, so this is optimistic.
    """
    segments = [(p, np.asarray(q, float)) for p, q in segments if p.rows.shape[0] and len(q)]
    if not segments:
        return {"min_distance": 0.0, "mean_distance": 0.0, "pairs": 0}

    def all_data(theta, log_size):
        return np.concatenate([_whitened(scene, p.candidate, p.rows, q, theta, log_size) for p, q in segments])
    data = []
    for e in scene.library:
        n = (all_data(e.theta, step)-all_data(e.theta, -step))/(2*step)
        data.append((e.material, all_data(e.theta, 0.0), n))
    d = []
    for i in range(len(data)):
        for j in range(i+1, len(data)):
            if data[i][0] == data[j][0]:
                continue
            delta = data[i][1]-data[j][1]
            q, _ = np.linalg.qr(np.column_stack([data[i][2], data[j][2]]))
            d.append(np.linalg.norm(delta-q@(q.T@delta)))
    if not d:
        raise ValueError("library needs at least two materials")
    return {"min_distance": float(min(d)), "mean_distance": float(np.mean(d)), "pairs": len(d)}


def discriminability(scene, pred, *, step=1e-3):
    """`discriminability_of` with one waveform at every scene pose."""
    return discriminability_of(scene, [(pred, scene.poses)], step=step)


def information(scene, pred, prior, *, information=None, poses=None):
    """Posterior summary after this waveform at every scene pose.

    Returns information gain (nats), expected relative tensor error over the band,
    the number of constrained directions and the updated information matrix.
    """
    s = pred.spectral_information
    a = scene.pose_information(poses)
    j = np.kron(s, a)
    base = np.linalg.inv(prior) if information is None else information
    post = base+j
    sign0, l0 = np.linalg.slogdet(base)
    sign1, l1 = np.linalg.slogdet(post)
    if sign0 <= 0 or sign1 <= 0:
        raise ValueError("information matrix is not positive definite")
    cov = np.linalg.inv(post)
    # Expected error of M(w) over the requested band, in tensor components.
    w = 2*np.pi*np.geomspace(scene.constraints.f_min_hz, scene.constraints.f_max_hz, 16)
    k = _fd_kernel(w, scene.zeta)
    num = den = 0.0
    frob = np.array([1, 1, 1, 2, 2, 2.])
    for part in (k.real, k.imag):
        for row in part:
            h = np.kron(row[None], np.eye(6))
            num += np.sum(frob*np.diag(h@cov@h.T))
            den += np.sum(frob*np.diag(h@prior@h.T))
    ev = np.linalg.eigvalsh(np.linalg.solve(base, j))
    return {"information_gain_nats": float((l1-l0)/2), "expected_relative_error": float(np.sqrt(num/den)),
            "constrained_directions": int(np.sum(ev.real > 1)), "information": post,
            "pose_rank": int(np.linalg.matrix_rank(a))}


# ---------------------------------------------------------------- identifiability

def slowest_allowed(prior):
    """(zeta, amplitude) of the sphere that the prior allows at its slow end. A planning
    case, not the worst one: an object with less amplitude is harder to see."""
    from .analytic import sphere_relaxations
    z, c, _ = sphere_relaxations(prior.outer_radius_m.high, 1.0 if prior.conductivity_s_m is None
                                 else prior.conductivity_s_m.high, prior.relative_permeability.high, 400)
    if prior.conductivity_s_m is None:
        from .relaxation_bounds import UNIVERSAL_CONDUCTIVITY
        z = z/UNIVERSAL_CONDUCTIVITY
    return z, c


def predicted_block(scene, pred, poses, relaxations, *, dc_range=None):
    """Noise-free ScalarData of an isotropic object for one waveform at `poses`.

    Whitened with the predicted noise, so profile intervals are what the waveform could
    achieve at best. A spectrum leaves its DC limit unknown; a pulse takes `dc_range`.
    """
    from dataclasses import replace
    a = scene.probe.design(scene.position_m, np.asarray(poses, float))
    gain = float(np.sqrt(np.sum(a[:, :3].sum(1)**2)))
    # Pulse recovery and headroom do not depend on the grid, only the kernel is used.
    wide = replace(scene, library=())

    def rows(z):
        return predict(replace(wide, zeta=np.asarray(z, float)), pred.candidate).rows*gain
    z0, c0 = relaxations
    k = rows(z0)
    static = k[:, :1]
    b = k[:, 1:]@np.asarray(c0)
    fd = pred.domain == "fd"
    window = (2*np.pi*pred.axis[0], 2*np.pi*pred.axis[-1]) if fd else (1/pred.axis[-1], 1/pred.axis[0])
    dc = None if fd or dc_range is None else (float(dc_range[0]), float(dc_range[0]), float(dc_range[1]))
    return ScalarData(b, lambda z: rows(z)[:, 1:], static if fd else np.zeros((len(b), 0)), window,
                      float(np.max(np.abs(b))), dc, (pred.domain,))


def _joined(scene, segments, bounds, scale=1.0):
    if scene.object_prior is not None:
        z, c = slowest_allowed(scene.object_prior)
    else:
        # Nothing is known: plan on the library mean, the bound stays absent.
        z = scene.zeta
        c = np.maximum(np.mean([e.theta[1:, :3].mean(1) for e in scene.library], axis=0), 0)
    rng = None if bounds is None else (0.0, bounds.dc_max_m3)
    return join([predicted_block(scene, p, q, (z, c*scale), dc_range=rng) for p, q in segments])


def predicted_assessment(scene, segments, *, tolerance=0.1, omega=None, amplitude_scale=1.0):
    """Identifiability that the waveforms in `segments` [(Prediction, poses), ...] would
    give at best: prediction noise only, perfect poses, dipole model, the slowest sphere
    the prior allows (times `amplitude_scale`). A failing prediction is reliable; a passing
    one is a necessary condition."""
    segments = [(p, np.asarray(q, float)) for p, q in segments if p.rows.shape[0] and len(q)]
    if not segments:
        raise ValueError("no waveform to assess")
    b = None if scene.object_prior is None else rate_bounds(scene.object_prior)
    d = _joined(scene, segments, b, amplitude_scale)
    lo, hi = d.window
    return assess(d, bounds=b, omega=np.geomspace(lo, hi, 9) if omega is None else omega, t_s=np.geomspace(1/hi, 1/lo, 6),
                  tolerance=tolerance, test_prior=False)


def absolute_half_width(scene, segments, *, omega=None):
    """Cheap score: median relative half width of Re M over the reporting band, for the
    slowest object the prior allows. 1.0 or more means nothing useful is known."""
    segments = [(p, np.asarray(q, float)) for p, q in segments if p.rows.shape[0] and len(q)]
    if not segments or scene.object_prior is None:
        return 1.0
    b = rate_bounds(scene.object_prior, draws=200)
    w = 2*np.pi*np.geomspace(*scene.report_band_hz, 3) if omega is None else axis(omega, "omega")
    try:
        q = quantity_intervals(_joined(scene, segments, b), low_rate=b.lower, omega=w, cap=b.amplitude_max_m3,
                               per_decade=8)
    except ValueError:
        return 1.0
    h = np.median(q["real"].ratio)
    return float(min(h, 1.0)) if np.isfinite(h) else 1.0


def positive_weights(weights):
    out = {k: float(x) for k, x in weights.items()}
    if any(not np.isfinite(x) or x < 0 for x in out.values()) or sum(out.values()) <= 0:
        raise ValueError("weights must be nonnegative with a positive sum")
    return out


__all__ = ["KINDS", "Constraints", "LibraryEntry", "Scene", "Candidate", "Prediction", "predict",
           "entry_from_spectrum", "entry_from_model", "prior_covariance", "responses", "discriminability",
           "information", "positive_weights", "positive", "slowest_allowed", "predicted_block", "predicted_assessment",
           "absolute_half_width"]
