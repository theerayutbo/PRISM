import json

import numpy as np
import pytest

from prism import unified_benchmark as ub
from prism.dsrf import fit_common_frame_fd, skin_effect_penalty
from prism.unified import converted_std, process, simulate_scan
from .fem_data import ROOT, requires_fem

OBJ = ub.objects()


def test_reference_time_domain_is_independent_of_dsrf():
    t = ub.TD_EVAL
    for name in ("analytic_sphere", "synthetic_anisotropic"):
        o = OBJ[name]
        w = np.geomspace(10, 1e8, 400)
        fit = fit_common_frame_fd(w, o(w), dc_limit=0)
        assert np.linalg.norm(fit.td(t)-o.td(t))/np.linalg.norm(o.td(t)) < 2e-3
        assert "fit" not in o.source


@pytest.mark.parametrize("method", ["MS-MPT", "TD-MPT"])
def test_baseline_case_metrics(method):
    # The absolute pulse spectrum needs a stated object.
    r = ub.run_case(method, OBJ["synthetic_anisotropic"], "td_object_prior" if method == "TD-MPT" else "baseline",
                    n_poses=12)
    assert r["native_tensor_error"] < .08 and r["condition"] < 50
    for k in ub.NUMERIC:
        if k not in {"position_error_mm", "error_over_stated_std", "fd_imag_error"} and not (
                method == "TD-MPT" and k.startswith("fd_") or method != "TD-MPT" and k.startswith("identified_")):
            assert np.isfinite(r[k]), k
    if method == "TD-MPT":
        assert r["absolute_status"] != "unidentified" and not r["prior_contradicted"]
        assert r["identified_fd_fraction"] > .3 and r["identified_fd_error"] < .08


def test_matched_model_shows_inverse_crime_gap():
    a = ub.run_case("MS-MPT", OBJ["synthetic_anisotropic"], "baseline", n_poses=12)
    b = ub.run_case("MS-MPT", OBJ["synthetic_anisotropic"], "matched_model", n_poses=12)
    assert b["native_tensor_error"] < a["native_tensor_error"]
    assert b["error_over_stated_std"] < 1.6 < a["error_over_stated_std"]


def test_rank_deficient_scan_is_refused_by_every_method():
    for m in ub.EXCITED:
        assert "refused" in ub.run_case(m, OBJ["synthetic_anisotropic"], "rank_deficient_line_scan", n_poses=8)


def test_uncorrected_pulse_is_clearly_worse():
    a = ub.run_case("TD-MPT", OBJ["synthetic_anisotropic"], "baseline", n_poses=10)
    b = ub.run_case("TD-MPT", OBJ["synthetic_anisotropic"], "pulse_width_uncorrected", n_poses=10)
    assert b["native_tensor_error"] > 3*a["native_tensor_error"]


def test_channel_skew_acts_like_a_phase_error():
    a = ub.run_case("CH-MPT", OBJ["synthetic_anisotropic"], "channel_skew_200ns", n_poses=10)
    b = ub.run_case("CH-MPT", OBJ["synthetic_anisotropic"], "baseline", n_poses=10)
    assert a["native_tensor_error"] > 2*b["native_tensor_error"]


def test_repeatability_and_summary():
    rows = [ub.run_case("MS-MPT", OBJ["analytic_sphere"], "baseline", seed=s, n_poses=8) for s in range(2)]
    s = ub.summarise(rows+[{"refused": "x"}])
    assert s["runs"] == 3 and s["refused"] == 1 and 0 < s["repeatability"] < .05
    assert ub.repeatability(rows[:1]) is None


def test_td_spectrum_is_either_refused_or_honest():
    """Without an object prior the absolute spectrum is refused, always. With one the
    interval has to cover the truth and the stated uncertainty the error."""
    from prism.unified import Excitation, converted_std, to_fd, to_fd_interval
    ex, per = ub.excitation("TD-MPT")
    o = OBJ["synthetic_anisotropic"]
    truth = o(2*np.pi*ub.FD_EVAL)
    z, inside = [], []
    for k in range(4):
        scan = simulate_scan(ub.make_bench("TD-MPT"), ex, o, ub.POSITION, ub.scan_poses(14, seed=k), periods=per, seed=k)
        for prior in (None, ub.object_prior("synthetic_anisotropic")):
            r = process(scan, Excitation("TD-MPT", dict(ex.design, current="measured")), ub.FORWARD, position_m=ub.POSITION,
                        dc_limit=0, object_prior=prior)
            if prior is None:
                with pytest.raises(ValueError, match="not identifiable"):
                    to_fd(r, ub.FD_EVAL)
                continue
            m, ok = to_fd(r, ub.FD_EVAL)
            d = np.abs(ub.pack(m-truth))/converted_std(r, ub.FD_EVAL, domain="fd")
            z.append(np.sqrt(np.mean(d[ok]**2)/2))
            iv = to_fd_interval(r, ub.FD_EVAL)
            for i, key in enumerate(ub.DIAGONAL):
                c, v = iv[key]["real"], truth[:, i, i].real
                inside.append(np.mean((c.low <= v) & (v <= c.high)))
    assert len(z) == 4 and np.mean(z) < 1.8
    assert np.mean(inside) > .85


def test_followup_and_optimiser_report_what_was_gained():
    x = ub.followup_case(OBJ["slow_copper_sphere"], "slow_copper_sphere", n_poses=10)
    assert not x["pulse_only_absolute"] and x["joint_no_prior"]["median_real_error"] < .03
    assert x["joint_with_prior"]["unobservable_slow"] is None or (
        x["joint_with_prior"]["unobservable_slow"][1] < x["pulse_only_slow_range"][1]/2)
    o = ub.optimiser_identifiability(budget=24)
    assert o["with_prior"]["predicted_half_width"] < o["without_prior"]["predicted_half_width"]
    assert "best case" in o["scope"]


def test_skin_effect_prior_profile():
    z = np.logspace(3, 6, 25)
    c = np.ones((25, 1, 1))*np.eye(3)
    p = skin_effect_penalty(z, c, (1e3, 1e6))
    assert np.allclose(np.polyfit(np.log(z[1:-1]), np.log(p[1:-1]), 1)[0], 1.0, atol=.05)
    with pytest.raises(ValueError):
        skin_effect_penalty(z, c*0, (1e3, 1e6))


def test_report_states_synthetic_and_is_json_safe(tmp_path):
    rows = {m: ub.summarise([ub.run_case(m, OBJ["analytic_sphere"], "rank_deficient_line_scan", n_poses=8)])
            for m in ub.EXCITED}
    out = {"prism_version": "x", "seeds": [0], "poses": 8, "assumptions": {"time_per_record_s": .2, "noise_v_per_rthz": 1.},
           "evaluation": {"fd_hz": [1., 2.], "td_s": [1., 2.]}, "scenarios": {"a": {"rank_deficient_line_scan": rows}},
           "matched_time_and_energy": {}, "gates": {"g": True}}
    text = ub.markdown(out)
    assert "Synthetic raw data only" in text and "1/1" in text and "PASS: g" in text
    json.dumps(ub.clean(out), allow_nan=False)


@requires_fem
def test_fem_object_goes_through_the_benchmark():
    o = ub.objects(ROOT)["fem_dualbar"]
    for m, limit in (("CH-MPT", .08), ("TD-MPT", .25)):
        r = ub.run_case(m, o, "baseline", n_poses=12)
        assert r["native_tensor_error"] < limit, m
