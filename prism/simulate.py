"""Synthetic raw-record generator shared by every excitation method.

Purpose: test data with known ground truth from a forward model that the inverse
engines do not share. Differences built in on purpose:
  * object response from a callable M(w) supplied by the caller. The benchmark supplies
    closed forms and FEM interpolation; unit tests also use finite pole sums
  * multi-turn winding section instead of one filament
  * voltage drive through a loaded coil circuit, so current is not the command
  * RX bandwidth, ADC quantisation and clipping, noise, clock and timing errors
Everything it returns is labelled synthetic. It is not evidence of hardware accuracy.
"""
from dataclasses import dataclass, field

import numpy as np

from .coil_circuit import CoilPair, coupling
from .coil_models import ProbeGeometry
from .conventions import positive
from .physics import MU0
from .pulse import SampledCurrent


@dataclass(frozen=True)
class Front:
    """Receiver and digitiser errors. Defaults are near ideal."""
    sample_rate_hz: float = 125e6/64
    rx_bandwidth_hz: float = 5e5
    rx_gain: float = 100.0
    adc_full_scale_v: float = 1.0
    adc_bits: int = 14
    noise_v_per_rthz: float = 0.0          # referred to the RX coil terminals
    noise_corner_hz: float = 0.0           # 1/f corner of that noise
    current_noise_a: float = 0.0
    channel_skew_s: float = 0.0            # RX late relative to the current channel
    clock_ppm: float = 0.0                 # ADC clock relative to generator clock
    gain_error: complex = 1.0              # unknown complex RX gain error
    oversample: int = 8

    def __post_init__(self):
        positive(self.sample_rate_hz, "sample rate")
        positive(self.rx_bandwidth_hz, "RX bandwidth")
        positive(self.rx_gain, "RX gain")
        positive(self.adc_full_scale_v, "ADC full scale")
        if type(self.adc_bits) is not int or not 4 <= self.adc_bits <= 24:
            raise ValueError("ADC bits must be 4 to 24")
        if type(self.oversample) is not int or not 1 <= self.oversample <= 64:
            raise ValueError("oversample must be 1 to 64")
        for v in (self.noise_v_per_rthz, self.noise_corner_hz, self.current_noise_a):
            if not np.isfinite(v) or v < 0:
                raise ValueError("noise must be nonnegative")

    def rx_filter(self, omega):
        """Two coincident real poles."""
        return 1/(1+1j*np.asarray(omega)/(2*np.pi*self.rx_bandwidth_hz))**2


@dataclass(frozen=True)
class RawRecord:
    """Repeated periods of one excitation at one pose, SI units at the ADC input.

    rx_v: (C, P, N) ADC volts after gain. current_a: (P, N) measured coil current.
    """
    t_s: np.ndarray
    rx_v: np.ndarray
    current_a: np.ndarray
    sample_rate_hz: float
    rx_gain: float
    pose: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def period_s(self):
        return len(self.t_s)/self.sample_rate_hz


def _noise(rng, shape, fs, density, corner):
    if density == 0:
        return np.zeros(shape)
    n = shape[-1]
    white = rng.normal(size=shape)
    if corner > 0:
        f = np.fft.rfftfreq(n, 1/fs)
        f[0] = f[1]
        white = np.fft.irfft(np.fft.rfft(white, axis=-1)*np.sqrt(1+corner/f), n, axis=-1)
    return white*density*np.sqrt(fs/2)


@dataclass(frozen=True)
class Bench:
    probe: ProbeGeometry
    front: Front = Front()
    pair: CoilPair | None = None
    mutual_h: tuple = (0.0,)               # direct TX-RX coupling per channel
    pose_coupling_h_per_m: float = 0.0     # spatial background slope along table x

    def __post_init__(self):
        if len(self.mutual_h) != self.probe.channels:
            raise ValueError("one mutual inductance per RX channel")

    def acquire(self, source, pose, obj, r_obj, *, periods, rng, kind):
        """One pose.

        kind "voltage": `source` is one period of generator volts at the ADC rate
        (band-limited), driven through `pair` with object loading.
        kind "current": `source` is a periodic SampledCurrent covering one period.
        obj: callable omega -> (N,3,3) tensor in the table frame, or None for air.
        r_obj: (3,) centre, or (Q,3) equally weighted points. Several points emulate an
        extended object in a non-uniform field, which the dipole inverse cannot know.
        """
        f = self.front
        fs = f.sample_rate_hz
        if type(periods) is not int or periods < 1:
            raise ValueError("positive period count required")
        pose = np.asarray(pose, float)
        if kind == "voltage":
            v = np.asarray(source, float)
            n = len(v)
        elif kind == "current":
            n = int(round((source.t_s[-1]-source.t_s[0])*fs))
            if not source.periodic or not np.isclose(n/fs, source.t_s[-1]-source.t_s[0], rtol=1e-9):
                raise ValueError("periodic current must span an integer number of samples")
        else:
            raise ValueError("kind must be voltage or current")
        os = f.oversample
        m = n*os
        w = 2*np.pi*np.fft.rfftfreq(m, 1/(fs*os))
        points = np.atleast_2d(np.asarray(r_obj, float))
        fields = [self.probe.fields(r, pose[None]) for r in points]
        htx = np.stack([v[0][0] for v in fields])          # (Q,3)
        hrx = np.stack([v[1][0] for v in fields])          # (Q,C,3)
        q_weight = 1/len(points)

        def couple(a, b):
            return sum(coupling(x, y, tensor) for x, y in zip(a, b))*q_weight
        tensor = np.zeros((len(w), 3, 3), complex)
        if obj is not None:
            # DC is irrelevant: the RX signal is proportional to j w M.
            tensor[1:] = obj(w[1:])
        if kind == "voltage":
            if self.pair is None:
                raise ValueError("voltage drive needs a coil circuit")
            spec = np.zeros(len(w), complex)
            base = np.fft.rfft(v)*os
            if n % 2 == 0:
                base[-1] = 0
            spec[:len(base)] = base
            current = spec*self.pair.solve(w, d_tx=couple(htx, htx))["current_a_per_v"]
            cur = np.fft.irfft(current, m)
        else:
            grid = source.t_s[0]+np.arange(m)/(fs*os)
            cur = source.value(grid)
            current = np.fft.rfft(cur)
        load = np.ones(len(w), complex) if self.pair is None else self.pair.receive_transfer(w)
        chain = load*f.rx_filter(w)*f.gain_error*np.exp(-1j*w*f.channel_skew_s)
        if m % 2 == 0:
            chain = chain.copy()
            chain[-1] = 0
        air_shift = self.pose_coupling_h_per_m*pose[0, 3]
        rx = []
        for c in range(self.probe.channels):
            z = -1j*w*(self.mutual_h[c]+air_shift+couple(hrx[:, c], htx))
            rx.append(np.fft.irfft(z*chain*current, m))
        # Sampling: optional clock error is applied by resampling a periodic record.
        idx = np.arange(periods*n, dtype=float)*os*(1+f.clock_ppm*1e-6)
        rx_s = np.empty((len(rx), periods, n))
        if f.clock_ppm == 0:
            for c, y in enumerate(rx):
                rx_s[c] = np.tile(y[::os], periods).reshape(periods, n)
            cur_s = np.tile(cur[::os], periods).reshape(periods, n)
        else:
            # Band-limited shift evaluated per period through the spectrum.
            k0 = idx.reshape(periods, n)
            for c, y in enumerate(rx):
                rx_s[c] = _periodic_interp(y, k0)
            cur_s = _periodic_interp(cur, k0)
        rx_s = rx_s+_noise(rng, rx_s.shape, fs, f.noise_v_per_rthz, f.noise_corner_hz)
        rx_s = rx_s*f.rx_gain
        lsb = 2*f.adc_full_scale_v/2**f.adc_bits
        rx_s = np.clip(np.round(rx_s/lsb)*lsb, -f.adc_full_scale_v, f.adc_full_scale_v-lsb)
        if f.current_noise_a > 0:
            cur_s = cur_s+rng.normal(size=cur_s.shape)*f.current_noise_a
        t = np.arange(n)/fs
        return RawRecord(t, rx_s, cur_s, fs, f.rx_gain, pose,
                         {"mode": "mock", "synthetic": True, "kind": kind,
                          "object_present": obj is not None,
                          "adc_full_scale_v": f.adc_full_scale_v, "adc_lsb_v": lsb})


def _periodic_interp(y, k):
    n = len(y)
    q = np.mod(k, n)
    i = np.floor(q).astype(int)
    frac = q-i
    # Cubic Lagrange on the oversampled record.
    a, b, c, d = (y[(i+j) % n] for j in (-1, 0, 1, 2))
    return (-frac*(frac-1)*(frac-2)/6*a+(frac+1)*(frac-1)*(frac-2)/2*b
            - (frac+1)*frac*(frac-2)/2*c+(frac+1)*frac*(frac-1)/6*d)


def bipolar_pulse_current(*, sample_rate_hz, samples, pulse: SampledCurrent, start_s=None):
    """Periodic +/- pair built from one pulse that ends at t = 0.

    Both pulses sit on the sample grid, half a period apart. Returns the periodic
    current and the two nominal turn-off end times inside the period.
    """
    period = samples/sample_rate_hz
    half = period/2
    width = -pulse.t_s[0]
    if samples % 2:
        raise ValueError("even sample count required for a symmetric bipolar period")
    lead = 4/sample_rate_hz if start_s is None else float(start_s)
    if lead+width >= half:
        raise ValueError("pulse does not fit in half a period")
    a = pulse.t_s-pulse.t_s[0]+lead
    t = np.r_[0., a, a+half, period]
    i = np.r_[0., pulse.i_a, -pulse.i_a, 0.]
    keep = np.r_[True, np.diff(t) > 0]
    return SampledCurrent(t[keep], i[keep], periodic=True), (lead+width, lead+width+half)


def rotated(obj, rotation):
    """Object response expressed in the table frame."""
    r = np.asarray(rotation, float)
    return lambda w: r@obj(w)@r.T


def isotropic(scalar):
    """Wrap a scalar lambda(w) callable as a tensor callable."""
    return lambda w: np.asarray(scalar(w))[:, None, None]*np.eye(3)


def scan_poses(n, *, span_m=.04, height_m=.03, height_jitter_m=.01, tilt_deg=15., seed=0):
    """Seeded freehand-like scan over a table origin, with tilt for rank."""
    rng = np.random.default_rng(seed)
    out = np.tile(np.eye(4), (n, 1, 1))
    golden = np.pi*(3-np.sqrt(5))
    for k in range(n):
        r = span_m*np.sqrt((k+.5)/n)
        a, b = np.radians(rng.uniform(-tilt_deg, tilt_deg, 2))
        rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        out[k, :3, :3] = ry@rx
        out[k, :3, 3] = [r*np.cos(k*golden), r*np.sin(k*golden),
                         height_m+rng.uniform(0, height_jitter_m)]
    return out


def perturb_poses(poses, *, position_std_m, angle_std_deg, rng):
    """Independent Gaussian pose errors. The caller states the size; nothing is assumed."""
    p = np.array(poses, float)
    for t in p:
        v = rng.normal(size=3)*np.radians(angle_std_deg)
        a = np.linalg.norm(v)
        k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        r = np.eye(3)+(np.sin(a)/a*k+(1-np.cos(a))/a**2*k@k if a > 0 else 0)
        t[:3, :3] = r@t[:3, :3]
        t[:3, 3] += rng.normal(size=3)*position_std_m
    return p


__all__ = ["Front", "RawRecord", "Bench", "bipolar_pulse_current", "rotated", "isotropic",
           "scan_poses", "perturb_poses", "MU0"]
