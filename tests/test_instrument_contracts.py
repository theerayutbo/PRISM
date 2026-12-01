import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import prism.waveform_contracts as wc
from prism import hardware_session, unified_integration as ui
from prism.mock_waveform_server import MockInstrument
from prism.reference_library import build, validate
from prism.fem_reference import upstream_validation_sweeps
from prism.simulate import RawRecord, scan_poses
from prism.spatial_adapter import PoseUncertainty, associate_window, coverage, probe_from_offsets
from prism.stepped_sine import Tone
from prism.chirp import ChirpDesign
from prism.unified import Excitation
from prism.unified_benchmark import FORWARD, INVERSE, POSITION
from .fem_data import ROOT, requires_fem

MS, MS_PERIODS = ui.excitation("MS-MPT")
TD, TD_PERIODS = ui.excitation("TD-MPT")
CH = Excitation("CH-MPT", ChirpDesign(800., 1.1e5, .0155, 16384, ui.FS), np.geomspace(2e3, 9e4, 8))
FD = Excitation("FD-MPT", [Tone(10, 4096, ui.FS, .5), Tone(100, 4096, ui.FS, .5)])


class Session:
    """In-process stand-in for an MCP ClientSession."""

    def __init__(self, inst):
        self.inst = inst
        self.calls = []

    async def call_tool(self, name, args):
        self.calls.append(name)
        i = self.inst
        table = {"get_waveform_capabilities": i.capabilities, "get_generation_status": i.status,
                 "validate_waveform": i.validate, "preview_waveform": i.preview, "capture_synchronised": i.capture,
                 "stop_generation": i.stop_now}
        try:
            return SimpleNamespace(isError=False, structuredContent=table[name](**args), content=[])
        except Exception:
            return SimpleNamespace(isError=True, structuredContent=None, content=[])


def client(tmp_path, **kw):
    inst = MockInstrument(tmp_path, "clock-1")
    for k, v in kw.items():
        setattr(inst, k, v)
    return inst, wc.WaveformClient(Session(inst), root=tmp_path, clock_id="clock-1")


# ------------------------------------------------------------ specifications

@pytest.mark.parametrize("ex", [MS, TD, CH, FD])
def test_specs_are_json_and_reproduce_the_design(ex):
    specs = json.loads(json.dumps(wc.waveform_specs(ex)))
    assert len(specs) == (2 if ex is FD else 1)
    for s in specs:
        assert len(wc.samples_of(s)) == s["samples"]
        assert wc.waveform_hash(s) == wc.waveform_hash(json.loads(json.dumps(s)))
    if ex in (MS, CH):
        assert np.allclose(wc.samples_of(specs[0]), ex.design.waveform(), atol=1e-12)


def test_pulse_command_is_bipolar_with_zero_dc():
    x = wc.samples_of(wc.waveform_specs(TD)[0])
    assert x.sum() == 0 and x.max() == 1.5 and x.min() == -1.5


@pytest.mark.parametrize("change", [{"type": "arbitrary"}, {"samples": 101}, {"samples": 1 << 20}, {"sample_rate_hz": 1e6},
                                    {"sample_rate_hz": float("nan")}])
def test_invalid_specs_rejected(change):
    with pytest.raises(ValueError):
        wc.check_spec({**wc.waveform_specs(MS)[0], **change})


def test_hash_changes_with_any_parameter():
    s = wc.waveform_specs(MS)[0]
    t = json.loads(json.dumps(s))
    t["phase_rad"][0] += 1e-3
    assert wc.waveform_hash(s) != wc.waveform_hash(t)


# ------------------------------------------------------------ client

@pytest.mark.parametrize("ex,periods", [(MS, 4), (TD, 8), (CH, 4), (FD, 4)])
def test_capture_roundtrip(tmp_path, ex, periods):
    _, c = client(tmp_path)

    async def go():
        await c.check()
        return await c.capture(ex, periods=periods)
    recs = asyncio.run(go())
    assert len(recs) == len(wc.waveform_specs(ex))
    for r in recs:
        assert r.record.rx_v.shape == (1, periods, r.metadata["samples_per_period"])
        assert r.record.meta["synthetic"] and r.metadata["current_sense"]["measured"]
        assert np.max(np.abs(r.record.current_a)) > 0


def test_live_mode_is_refused_in_code(tmp_path, monkeypatch):
    assert wc.LIVE_WAVEFORM_RELEASED is False and hardware_session.LIVE_CONTINUOUS_RELEASED is False
    with pytest.raises(PermissionError, match="closed"):
        wc.WaveformClient(None, root=tmp_path, clock_id="c", mode="live")
    monkeypatch.setattr(wc, "LIVE_WAVEFORM_RELEASED", True)
    with pytest.raises(PermissionError, match="not implemented"):
        wc.WaveformClient(None, root=tmp_path, clock_id="c", mode="live")


def test_capture_requires_check_and_stop_latches(tmp_path):
    inst, c = client(tmp_path)

    async def go():
        with pytest.raises(RuntimeError, match="check"):
            await c.capture(MS, periods=4)
        await c.check()
        ev = await wc.stop_controller(c).stop()
        assert ev["status"] == "MOCK_STOPPED" and not ev["output_off_confirmed"]
        with pytest.raises(RuntimeError, match="latched"):
            await c.capture(MS, periods=4)
    asyncio.run(go())
    assert inst.capture(wc.waveform_specs(MS)[0], 4, "a"*32)["status"] == "STOP_LATCHED"
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize("field,value", [("mode", "live"), ("live_enabled", True), ("waveforms", ["sine"])])
def test_capability_mismatch_is_refused(tmp_path, field, value):
    inst, c = client(tmp_path)
    caps = dict(inst.capabilities(), **{field: value})
    inst.capabilities = lambda: caps
    with pytest.raises(RuntimeError):
        asyncio.run(c.check())


def test_status_with_output_enabled_is_refused(tmp_path):
    inst, c = client(tmp_path)
    st = dict(inst.status(), output_enabled=True)
    inst.status = lambda: st
    with pytest.raises(RuntimeError):
        asyncio.run(c.check())


def test_silently_altered_waveform_is_detected(tmp_path):
    inst, c = client(tmp_path)
    good = inst.validate
    inst.validate = lambda waveform, periods: dict(good(waveform, periods), waveform_sha256="0"*64)

    async def go():
        await c.check()
        await c.capture(MS, periods=4)
    with pytest.raises(RuntimeError, match="altered"):
        asyncio.run(go())


def test_amplitude_ceiling_is_enforced_by_the_mock(tmp_path):
    inst, _ = client(tmp_path)
    s = json.loads(json.dumps(wc.waveform_specs(MS)[0]))
    s["amplitude_v"] = [10*a for a in s["amplitude_v"]]
    assert not inst.validate(s, 4)["accepted"] and not inst.validate(wc.waveform_specs(MS)[0], 1)["accepted"]


def test_answer_outside_session_directory_is_refused(tmp_path):
    inst, c = client(tmp_path/"a")
    inst.root = tmp_path/"elsewhere"

    async def go():
        await c.check()
        await c.capture(MS, periods=4)
    with pytest.raises(RuntimeError, match="outside"):
        asyncio.run(go())


# ------------------------------------------------------------ files

@pytest.fixture
def recorded(tmp_path):
    inst, _ = client(tmp_path)
    return inst.capture(wc.waveform_specs(MS)[0], 4, "b"*32)["path"]


def rewrite(path, out, **meta):
    with np.load(path) as d:
        m = json.loads(str(d["metadata"].item()))
        rx, cur = d["rx_v"], d["current_a"]
    m.update(meta)
    np.savez_compressed(out, rx_v=rx, current_a=cur, metadata=json.dumps(m))
    return out


@pytest.mark.parametrize("meta", [
    {"schema": "other"}, {"mode": "live"}, {"waveform_sha256": "0"*64}, {"periods": 5}, {"units": {"rx": "counts", "current": "A"}},
    {"current_sense": {"measured": False, "calibration_id": "x"}}, {"current_sense": {"measured": True, "calibration_id": ""}},
    {"window_ns": [2, 1]}, {"timestamp_source": "adc"}, {"rx_gain": 0}, {"clock_id": ""}, {"sample_rate_hz": 1.0},
    {"window_ns": [0, 1]}, {"window_ns": [-5, 10**8]}, {"window_ns": [0, 10**18]}, {"periods": True}, {"periods": 4.0},
    {"adc_full_scale_v": "one"}, {"adc_full_scale_v": -1}, {"adc_full_scale_v": 1e-3}, {"adc_bits": 14.0},
    {"specimen_present": "yes"}, {"rx_gain": True}, {"mode": "recorded_live"},
    {"mode": "recorded_live", "timestamp_source": "hardware_trigger_timestamp"},
    {"trigger": "AWG_PE"}, {"hardware_validated": True}, {"current_sense": {"measured": True, "calibration_id": "bench-7"}}])
def test_tampered_records_are_rejected(recorded, tmp_path, meta):
    with pytest.raises(ValueError):
        wc.load_record(rewrite(recorded, tmp_path/"bad.npz", **meta))


@pytest.mark.parametrize("make", [
    lambda rx, cur: (rx.astype(np.int16), cur), lambda rx, cur: (rx+0j, cur), lambda rx, cur: (rx*1e6, cur),
    lambda rx, cur: (rx, cur*0), lambda rx, cur: (rx[:0], cur), lambda rx, cur: (rx, np.random.default_rng(0).normal(size=cur.shape))])
def test_bad_arrays_are_rejected(recorded, tmp_path, make):
    with np.load(recorded) as d:
        rx, cur = make(d["rx_v"], d["current_a"])
        np.savez(tmp_path/"z.npz", rx_v=rx, current_a=cur, metadata=d["metadata"])
    with pytest.raises(ValueError):
        wc.load_record(tmp_path/"z.npz")


@pytest.mark.parametrize("change", [
    lambda c: c*np.array([1, 0, 0, 0])[:, None], lambda c: c*np.array([1, -1, 1, -1])[:, None], lambda c: c*1e6,
    lambda c: c*np.array([1, 1, 1, 2])[:, None]])
def test_inconsistent_periods_are_rejected(recorded, tmp_path, change):
    with np.load(recorded) as d:
        np.savez(tmp_path/"p.npz", rx_v=d["rx_v"], current_a=change(d["current_a"]), metadata=d["metadata"])
    with pytest.raises(ValueError, match="does not belong"):
        wc.load_record(tmp_path/"p.npz")


def test_single_line_cannot_pass_as_multisine(recorded, tmp_path):
    with np.load(recorded) as d:
        n = d["current_a"].shape[1]
        b = wc.waveform_specs(MS)[0]["bins"][0]
        cur = np.tile(.01*np.cos(2*np.pi*b*np.arange(n)/n), (4, 1))
        np.savez(tmp_path/"s.npz", rx_v=d["rx_v"], current_a=cur, metadata=d["metadata"])
    with pytest.raises(ValueError, match="does not belong"):
        wc.load_record(tmp_path/"s.npz")


def test_current_of_another_waveform_is_rejected(tmp_path):
    inst, _ = client(tmp_path)
    a = inst.capture(wc.waveform_specs(MS)[0], 4, "c"*32)["path"]
    b = inst.capture(wc.waveform_specs(CH)[0], 4, "d"*32)["path"]
    with np.load(a) as x, np.load(b) as y:
        np.savez(tmp_path/"swap.npz", rx_v=x["rx_v"], current_a=y["current_a"], metadata=x["metadata"])
        np.savez(tmp_path/"swap2.npz", rx_v=y["rx_v"], current_a=x["current_a"], metadata=y["metadata"])
    for n in ("swap.npz", "swap2.npz"):
        with pytest.raises(ValueError, match="does not belong"):
            wc.load_record(tmp_path/n)


def test_extra_arrays_and_pickles_are_rejected(recorded, tmp_path):
    with np.load(recorded) as d:
        np.savez(tmp_path/"x.npz", rx_v=d["rx_v"], current_a=d["current_a"], metadata=d["metadata"], extra=np.zeros(1))
        np.savez(tmp_path/"y.npz", rx_v=np.array([object()]), current_a=d["current_a"], metadata=d["metadata"])
    for n in ("x.npz", "y.npz"):
        with pytest.raises(ValueError):
            wc.load_record(tmp_path/n)


LIVE = {"mode": "recorded_live", "timestamp_source": "host_command_and_poll_not_hardware_timestamp", "trigger": "AWG_PE",
        "current_sense": {"measured": True, "calibration_id": "bench-7"}}


def test_replay_needs_matching_evidence_for_recorded_live_data(recorded, tmp_path):
    """Structure test on a hand-labelled file; it is not live data."""
    out = tmp_path/"live"
    out.mkdir()
    rewrite(recorded, out/"a.npz", **LIVE)
    ev = {"bench_validation_id": "b", "timing_validation_id": "t", "current_calibration_id": "bench-7"}
    for bad in ({}, dict(ev, bench_validation_id=" "), dict(ev, current_calibration_id="other")):
        with pytest.raises(ValueError):
            wc.ReplaySource(out, evidence=bad).load()
    r = wc.ReplaySource(out, evidence=ev).load()
    assert len(r) == 1 and not r[0].record.meta["synthetic"]
    # Same data under a new capture ID, a mixed directory, and overlapping windows.
    rewrite(recorded, out/"b.npz", **LIVE, capture_id="new", request_id="f"*32)
    with pytest.raises(ValueError, match="duplicate"):
        wc.ReplaySource(out, evidence=ev).load()
    (out/"b.npz").unlink()
    inst, _ = client(tmp_path/"mock", rng=np.random.default_rng(1))
    other = inst.capture(wc.waveform_specs(MS)[0], 4, "e"*32)["path"]
    rewrite(other, out/"c.npz")
    with pytest.raises(ValueError, match="mixed"):
        wc.ReplaySource(out, evidence=ev).load()
    (out/"c.npz").unlink()
    with np.load(recorded) as d:
        w = json.loads(str(d["metadata"].item()))["window_ns"]
    rewrite(other, out/"d.npz", **LIVE, window_ns=[w[0]+1, w[1]+1])
    with pytest.raises(ValueError, match="overlap|clock"):
        wc.ReplaySource(out, evidence=ev).load()
    with pytest.raises(ValueError):
        wc.ReplaySource(tmp_path/"a-missing")


def test_mock_client_refuses_a_live_record(tmp_path):
    inst, c = client(tmp_path)
    real = inst.capture

    def fake(waveform, periods, request_id):
        r = real(waveform, periods, request_id)
        rewrite(r["path"], r["path"], **LIVE)
        return r
    inst.capture = fake

    async def go():
        await c.check()
        await c.capture(MS, periods=4)
    with pytest.raises(RuntimeError, match="non-mock"):
        asyncio.run(go())


@pytest.mark.parametrize("key", ["stop_latched", "busy", "output_enabled"])
def test_missing_status_fields_are_refused(tmp_path, key):
    inst, c = client(tmp_path)
    st = inst.status()
    st.pop(key)
    inst.status = lambda: st
    with pytest.raises(RuntimeError):
        asyncio.run(c.check())


# ------------------------------------------------------------ spatial

def pose_rows(n=20, step=40_000_000, speed=0.0):
    rows = []
    for k in range(n):
        t = np.eye(4)
        t[:3, 3] = [speed*k*step/1e9, 0, .03]
        rows.append({"schema_version": "1.0", "clock_id": "c", "timestamp_ns": k*step, "read_start_ns": k*step,
                     "read_end_ns": k*step, "frame_id": "table", "child_frame_id": "probe", "calibration_id": "mock",
                     "layout_id": "mock", "backend": "mock", "session_id": "s", "T_table_probe": t.tolist(),
                     "quality": {"reprojection_rms_px": 0.1, "covariance_6x6": None}})
    return rows


def test_window_pose_is_interpolated_to_centre():
    pose, proof = associate_window([100_000_000, 160_000_000], pose_rows(speed=.02), clock_id="c")
    assert np.isclose(pose[0, 3], .02*.13) and np.isclose(proof["motion_m"], .02*.06)


@pytest.mark.parametrize("window,rows,kw", [
    ([-5, 100], pose_rows(), {}), ([0, 10**9], pose_rows(), {}), ([100, 50], pose_rows(), {}),
    ([0, 80_000_000], pose_rows(speed=.5), {}), ([0, 80_000_000], pose_rows(), {"max_gap_ns": 10}),
    ([0, 80_000_000], pose_rows(), {"clock_id": "other"}),
    ([0, 80_000_000], pose_rows(), {"mode": "live"}), ([0, 80_000_000], pose_rows(), {"max_reprojection_px": .01}),
    ([0, 80_000_000], pose_rows()[::-1], {})])
def test_bad_associations_are_refused(window, rows, kw):
    with pytest.raises((ValueError, PermissionError)):
        associate_window(window, rows, **{"clock_id": "c", **kw})


def test_pose_uncertainty_is_never_invented():
    with pytest.raises(ValueError, match="not validated"):
        PoseUncertainty.from_records(pose_rows())
    with pytest.raises(ValueError):
        PoseUncertainty(.001, .2, "", "ruler")
    with pytest.raises(ValueError):
        PoseUncertainty(0., .2, "id", "ruler")
    assert PoseUncertainty(.001, .2, "bench-1", "granite table").position_std_m == .001


def test_coverage_and_probe_transforms():
    c = coverage(scan_poses(20), INVERSE, POSITION)
    assert c["rank"] == 6 and c["condition"] < 50 and 0 < c["direction_coverage"] < 1
    line = np.tile(np.eye(4), (20, 1, 1))
    line[:, 0, 3] = np.linspace(-.04, .04, 20)
    assert coverage(line, INVERSE, POSITION)["direction_coverage"] < .05
    t = np.eye(4)
    t[2, 3] = .01
    p = probe_from_offsets(FORWARD.tx, FORWARD.rx, t, [np.eye(4)])
    assert not p.mono and np.isclose(p.T_probe_tx[2, 3], .01)
    with pytest.raises(ValueError):
        probe_from_offsets(FORWARD.tx, FORWARD.rx, 2*np.eye(4), [np.eye(4)])


# ------------------------------------------------------------ integration logic

def test_acceptance_check_rejects_bad_reports():
    good = {"methods": {"MS-MPT": {"status": "RECONSTRUCTED", "accepted": 14, "coverage": {"rank": 6},
                                   "median_relative_tensor_error": .1}},
            "stop": {"status": "MOCK_STOPPED", "output_off_confirmed": False, "client_refuses_after_stop": True,
                     "server_refuses_after_stop": True, "files_unchanged": True}, "physical_accuracy_validated": False}
    ui.check(good)
    for change in ({"physical_accuracy_validated": True}, {"stop": dict(good["stop"], files_unchanged=False)},
                   {"methods": {"MS-MPT": dict(good["methods"]["MS-MPT"], accepted=3)}},
                   {"methods": {"MS-MPT": dict(good["methods"]["MS-MPT"], median_relative_tensor_error=float("nan"))}}):
        with pytest.raises(AssertionError):
            ui.check({**good, **change})


def air_entry(x, end):
    p = np.eye(4)
    p[0, 3] = x
    rec = SimpleNamespace(metadata={"window_ns": [end-10, end]},
                          record=RawRecord(np.zeros(1), np.zeros((1, 1, 1)), np.zeros((1, 1)), 1., 1., np.eye(4)))
    return p, rec


def test_air_matching_has_hard_limits_and_keeps_the_air_pose():
    p = np.eye(4)
    kw = {"tolerance": (.01, 5.0), "max_age_ns": 1000}
    for entry in (air_entry(.05, 100), air_entry(.001, 300), air_entry(.001, -2000)):     # far, later, stale
        with pytest.raises(ValueError):
            ui.match_air(p, [200, 260], [entry], **kw)
    d, rec = ui.match_air(p, [200, 260], [air_entry(.05, 100), air_entry(.004, 150)], **kw)
    assert np.isclose(d, .004) and np.isclose(rec.pose[0, 3], .004)


def test_children_do_not_inherit_operator_settings(monkeypatch):
    monkeypatch.setenv("RP_MODE", "live")
    monkeypatch.setenv("RP_ALLOW_TX", "true")
    monkeypatch.setenv("SECRET_TOKEN", "x")
    env = ui.child_env(A="b")
    assert env["RP_MODE"] == "mock" and env["RP_ALLOW_TX"] == "false" and "SECRET_TOKEN" not in env and env["A"] == "b"


# ------------------------------------------------------------ reference library

@requires_fem
def test_library_validation_on_real_sweeps():
    v = validate(upstream_validation_sweeps(ROOT))
    assert len(v) == 6
    e = v["OCC_sphere_prism_32"]["analytic_sphere_relative_error"]
    assert e["median"] < 1e-3 and e["max"] < .05
    for name, row in v.items():
        assert row["relaxation_fit_residual"] < .01, name
        assert row["dc_limit_error_vs_N0"] < .02, name


@requires_fem
def test_library_records_keep_provenance_and_time_domain():
    sw = {"OCC_dualbar": upstream_validation_sweeps(ROOT)["OCC_dualbar"]}
    rows = build(sw, sizes=(1., 2.), conductivities=(1., .5), pulse_width_s=1e-4, gates_s=np.geomspace(1e-5, 1e-4, 6))
    assert len(rows) == 4 and rows[-1]["provenance"]["derived"]
    assert not rows[0]["quality"]["mesh_converged"] and rows[0]["time_domain"]["pulse_width_s"] == 1e-4
    assert rows[0]["provenance"]["source_hashes"]["Tensors.csv"]
    json.dumps(rows, allow_nan=False)
    assert replace(sw["OCC_dualbar"]).case_id == "OCC_dualbar"
