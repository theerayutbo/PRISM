"""Stepped-sine (FD-MPT) engine: the reference method.

One coherent tone at a time. Uses prism.signal, the v0.1 phasor fit.
"""
from dataclasses import dataclass

import numpy as np

from .conventions import axis, positive
from .fd_inversion import ratio_statistics, with_quantisation
from .signal import phasor


@dataclass(frozen=True)
class Tone:
    """`cycles` whole cycles in `samples` at `sample_rate_hz`; exactly coherent."""
    cycles: int
    samples: int
    sample_rate_hz: float
    amplitude_v: float

    @property
    def frequency_hz(self):
        return self.cycles*self.sample_rate_hz/self.samples

    def waveform(self):
        n = np.arange(self.samples)
        return self.amplitude_v*np.cos(2*np.pi*self.cycles*n/self.samples)


def plan(frequencies_hz, *, clock_hz=125e6, max_samples=16384, amplitude_v=1.0, min_cycles=2,
         samples_per_cycle=16):
    """Power-of-two decimation and a coherent record per requested frequency.

    The realised frequency is the nearest coherent bin; it is what the physics uses.
    """
    out = []
    for f in axis(frequencies_hz, "frequency"):
        dec = 1
        while dec < 65536 and clock_hz/(2*dec)/f >= samples_per_cycle:
            dec *= 2
        fs = clock_hz/dec
        n = max_samples
        cycles = max(min_cycles, int(round(f*n/fs)))
        if n/cycles < 4 or abs(cycles*fs/n/f-1) > .3:
            raise ValueError(f"{f:g} Hz cannot be realised as a coherent tone")
        out.append(Tone(cycles, n, fs, positive(amplitude_v, "amplitude")))
    return out


def analyse(record, tone, *, settle_periods=1, saturation_v=None, min_current_a=1e-9):
    """RX/current impedance from one RawRecord of repeated coherent periods."""
    rx, cur = record.rx_v[:, settle_periods:], record.current_a[settle_periods:]
    if saturation_v is not None and np.max(np.abs(record.rx_v)) >= saturation_v:
        raise ValueError("receiver saturation")
    f = tone.frequency_hz
    i = np.array([phasor(record.t_s, row, f) for row in cur])
    v = np.array([[phasor(record.t_s, row, f) for row in ch] for ch in rx])/record.rx_gain
    if abs(i.mean()) < min_current_a:
        raise ValueError("current below quality threshold")
    z, s = ratio_statistics(v, i)
    s = with_quantisation(s, record, abs(i.mean()), tone.samples)
    return {"frequency_hz": np.array([f]), "z_ohm": z[None], "sigma_ohm": s[None], "pose": record.pose,
            "current_a": np.array([abs(i.mean())])}


def combine(rows):
    """Merge single-tone results at one pose into a spectrum dictionary."""
    rows = sorted(rows, key=lambda r: r["frequency_hz"][0])
    if any(not np.allclose(r["pose"], rows[0]["pose"], atol=1e-9) for r in rows):
        raise ValueError("tones belong to different poses")
    return {"frequency_hz": np.concatenate([r["frequency_hz"] for r in rows]),
            "z_ohm": np.concatenate([r["z_ohm"] for r in rows]),
            "sigma_ohm": np.concatenate([r["sigma_ohm"] for r in rows]), "pose": rows[0]["pose"]}


def duration_s(tones, periods):
    return float(sum(t.samples/t.sample_rate_hz for t in tones)*periods)
