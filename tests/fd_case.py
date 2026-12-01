"""Voltage-driven bench with a loaded coil circuit, shared by FD, MS and CH tests."""
import numpy as np
from prism.coil_circuit import Coil, CoilPair
from prism.simulate import Bench, Front
from .td_case import FORWARD, INVERSE, POS, truth  # noqa: F401

PAIR = CoilPair(Coil(2., 150e-6, 100e-12), Coil(8., 400e-6, 100e-12), mutual_h=0., source_ohm=10.,
                load_ohm=1e6, load_f=30e-12)


def bench(**kw):
    kw.setdefault("noise_v_per_rthz", 5e-9)
    kw.setdefault("rx_gain", 50.)
    kw.setdefault("current_noise_a", 1e-6)
    kw.setdefault("sample_rate_hz", 125e6/128)
    kw.setdefault("rx_bandwidth_hz", 4e5)
    kw.setdefault("oversample", 2)
    return Bench(FORWARD, Front(**kw), PAIR, (3e-7,))


def receive_calibration(b, f):
    """What an ideal independent receive calibration would report."""
    w = 2*np.pi*np.asarray(f)
    return dict(zip(np.asarray(f), b.pair.receive_transfer(w)*b.front.rx_filter(w)))
