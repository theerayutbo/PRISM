"""Golden values recorded from PRISM v0.1.0 (e106ddd) before the unified platform work.

These lock existing behaviour. They are software regressions, not physical evidence.
"""
import numpy as np

from prism.coil_field import circular_field
from prism.physics import screening_frequency, skin_depth, surface_impedance
from prism.scan_dashboard import demo_rows
from prism.scan_monitor import ScanMonitor
from prism.solver_benchmark import sphere_tensor


def test_sphere_spectrum_is_unchanged():
    got = sphere_tensor([100, 1e4, 1e6], .005, 35e6)[:, 0, 0]
    want = [-2.3687336743864713e-09-3.601035003310639e-08j,
            -5.849477818968488e-07-1.6634118408749424e-07j,
            -7.653535702540165e-07-1.9703546836806344e-08j]
    assert np.allclose(got, want, rtol=1e-12, atol=0)


def test_planar_physics_is_unchanged():
    assert np.allclose(skin_depth([1e5, 1e6], 35e6), [2.69020955e-04, 8.50718955e-05], rtol=1e-8)
    assert np.isclose(screening_frequency(.0005, 35e6), 260540.1865088686, rtol=1e-12)
    assert np.isclose(surface_impedance(1e6, 35e6), .00033585038167254275*(1+1j), rtol=1e-12)


def test_coil_field_is_unchanged():
    t = np.eye(4)
    t[:3, 3] = [.01, .02, .03]
    want = [2.674807396605789, 5.349614793211571, 5.8032230871511175]
    assert np.allclose(circular_field([0, 0, 0], t, radius_m=.02, turns=3), want, rtol=1e-12)


def test_scan_monitor_green_gate_is_unchanged():
    m = ScanMonitor([100000, 1000000])
    for row in demo_rows([100000, 1000000]):
        m.ingest(row)
    s = m.snapshot()
    assert (s["status"], s["accepted"], s["rejected"]) == ("NUMERICAL_PASS", 160, 0)
    assert [d["rank"] for d in s["frequencies"]] == [6, 6]
    assert np.allclose([d["condition"] for d in s["frequencies"]], 4.809195, rtol=1e-6)
    assert np.allclose([d["fit_rms"] for d in s["frequencies"]], [.965985211, .919448216], rtol=1e-7)
