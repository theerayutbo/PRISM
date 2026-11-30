"""Shared synthetic TD case: multi-turn forward model, filament inverse model."""
import numpy as np
from scipy.spatial.transform import Rotation

from prism.analytic import synthetic_object
from prism.coil_models import CoilGeometry, ProbeGeometry
from prism.pulse import clamped_pulse_current
from prism.relaxation_bounds import NONMAGNETIC, ObjectPrior, Quantity
from prism.simulate import Bench, Front, bipolar_pulse_current, scan_poses
from prism.td_mpt import assemble, rx_pole_factor
from prism.td_signal import apply_gates, extract, log_gates

N = 4096
FS = 125e6/64
TX = CoilGeometry.rectangular_section(.028, .034, .008, turns=40)
RX = CoilGeometry.rectangular_section(.020, .024, .006, turns=60)
FORWARD = ProbeGeometry(TX, (RX,), None, (np.eye(4),))
INVERSE = ProbeGeometry(CoilGeometry.filament(TX.mean_radius_m, 40),
                        (CoilGeometry.filament(RX.mean_radius_m, 60),), None, (np.eye(4),))
MONO_F = ProbeGeometry(TX, mono=True)
MONO_I = ProbeGeometry(CoilGeometry.filament(TX.mean_radius_m, 40), mono=True)
BOUNDS = ((-.03, -.03, -.05), (.03, .03, .005))
R_OBJ = Rotation.from_euler("zyx", [30, 20, -40], degrees=True).as_matrix()
POS = np.array([.004, -.006, -.012])


def sphere_prior(radius, sigma, **kw):
    return ObjectPrior(Quantity.around(radius, .03, "calliper"), NONMAGNETIC, Quantity.around(sigma, .05, "meter"), **kw)


# The synthetic specimen: the bound has to hold for its slowest rate and its amplitude.
PRIOR = sphere_prior(.0085, 2e7)


def truth(**kw):
    return synthetic_object(scale_m=.008, conductivity_s_m=2e7, rotation=R_OBJ, **kw)


def pulse():
    return clamped_pulse_current(width_s=100e-6, drive_v=5, resistance_ohm=1.5,
                                 inductance_h=150e-6, clamp_v=150)[0]


def factor(q):
    return pulse().factor(q, t_zero_s=0.)/(1+np.exp(-np.minimum(q*N/FS/2, 700)))


def effective(obj, t):
    return obj.td(t, weight=factor(obj.zeta)*rx_pole_factor(obj.zeta, 5e5))


def records(probe=FORWARD, obj=None, poses=None, *, periods=32, seed=0, noise=5e-9, gain=20.,
            mutual=(3e-6,), front=None):
    fr = front or Front(noise_v_per_rthz=noise, rx_gain=gain)
    bench = Bench(probe, fr, None, mutual)
    cur, ends = bipolar_pulse_current(sample_rate_hz=FS, samples=N, pulse=pulse())
    rng = np.random.default_rng(seed)
    out = []
    for p in poses:
        out.append((bench.acquire(cur, p, obj, POS, periods=periods, rng=rng, kind="current"),
                    bench.acquire(cur, p, None, POS, periods=periods, rng=rng, kind="current")))
    return out, ends


def dataset(probe=FORWARD, obj=None, n=24, seed=0, **kw):
    poses = scan_poses(n, seed=seed)
    recs, _ = records(probe, obj, poses, seed=seed, **kw)
    gates, ref = [], []
    for rec, air in recs:
        tr = extract(rec, half_samples=N//2, saturation_v=.99, holdoff_s=3e-6, air=air)
        gates.append(apply_gates(tr, log_gates(8e-6, 6e-4, 20)))
        ref.append(tr.reference_a)
    return assemble(gates, poses, ref)
