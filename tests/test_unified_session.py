import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from prism.simulate import scan_poses
from prism.sufficiency import CRITERIA, SufficiencyGate, direction_coverage
from prism.unified_page import HTML
from prism.unified_session import SELECTIONS, SessionRunner, UnifiedSession
from .td_case import INVERSE, POS


def data(n, seed=0, noise=1e-3, axis=3):
    rng = np.random.default_rng(seed)
    a = INVERSE.design(POS, scan_poses(n))
    m = rng.normal(size=(axis, 6))+1j*rng.normal(size=(axis, 6))
    y = m@a.T
    s = np.full(y.shape, noise*np.abs(y).max())
    return a, y+s*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape)), s


# ------------------------------------------------------------ sufficiency

def feed(gate, a, y, s, start=7, **kw):
    out = None
    for n in range(start, len(a)+1):
        out = gate.evaluate(y[:, :n], s[:, :n], a[:n], 1, **kw)
    return out


def test_green_requires_every_criterion():
    a, y, s = data(30)
    out = feed(SufficiencyGate(), a, y, s)
    assert out["sufficient"] and set(out["criteria"]) == set(CRITERIA) and out["passed"] == out["total"] == len(CRITERIA)
    assert out["probability_of_correct_material"] is None and not out["physical_accuracy_validated"]


@pytest.mark.parametrize("name,kw,change", [
    ("poses", {"min_poses": 40}, None), ("condition", {"max_condition": 1.0}, None),
    ("uncertainty", {"max_relative_noise": 1e-9}, None), ("coverage", {"min_coverage": .99}, None),
    ("residual", {}, "outlier"), ("holdout", {}, "outlier"), ("signal", {}, "warning")])
def test_each_criterion_can_block_green(name, kw, change):
    a, y, s = data(30)
    if change == "outlier":
        y[:, 3::4] += 50*s[:, 3::4]
    out = feed(SufficiencyGate(**kw), a, y, s, warnings=["even_order_distortion_current"] if change == "warning" else [])
    assert not out["sufficient"] and not out["criteria"][name]["pass"]


def test_stability_needs_new_data_not_repeated_calls():
    a, y, s = data(30)
    g = SufficiencyGate()
    for _ in range(10):
        out = g.evaluate(y, s, a, 1)
    assert not out["criteria"]["stability"]["pass"]


def test_rank_loss_resets_stability():
    a, y, s = data(30)
    g = SufficiencyGate()
    assert feed(g, a, y, s)["sufficient"]
    bad = np.repeat(a[:1], 30, axis=0)
    assert g.evaluate(y, s, bad, 1)["criteria"]["rank"]["value"] == 1 and g._streak == 0


def test_direction_coverage_limits():
    iso = np.eye(6)*np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    assert np.isclose(direction_coverage(iso), 1)
    line = np.tile(np.eye(4), (20, 1, 1))
    line[:, 0, 3] = np.linspace(-.04, .04, 20)
    line[:, 2, 3] = .035
    assert direction_coverage(INVERSE.design(POS, line)) < .01 and direction_coverage(iso[:3]) == 0
    assert direction_coverage(INVERSE.design(POS, scan_poses(30))) > .35


def test_invalid_gate_settings():
    for kw in ({"min_poses": 3}, {"max_condition": 0}, {"min_coverage": 2}, {"holdout_every": 1}):
        with pytest.raises(ValueError):
            SufficiencyGate(**kw)


# ------------------------------------------------------------ session

@pytest.mark.parametrize("waveform", ["multisine", "pulse"])
def test_session_reaches_sufficiency_and_fills_every_panel(waveform):
    s = UnifiedSession(waveform=waveform)
    first = s.snapshot()
    assert first["sufficiency"] is None and first["recommendation"]["advisory_only"]
    while s.step():
        pass
    st = s.snapshot()
    assert st["decision"]["action"] == "STOP_SUFFICIENT" and st["sufficiency"]["sufficient"] and st["terminal"]
    assert {"tx", "rx", "spectrum", "mpt", "decay", "dsrf", "reference", "uncertainty"} <= set(st["panels"])
    assert st["panels"]["reference"]["median_relative_error"] < .1
    assert "not an FEM run" in st["panels"]["reference"]["label"]
    assert not st["hardware_stop_commanded"] and not st["physical_accuracy_validated"]
    json.dumps(st, allow_nan=False)
    assert s.step() is False


def test_auto_selects_a_waveform_and_recommends_unused_poses():
    s = UnifiedSession(waveform="auto")
    seen = set()
    for _ in range(4):
        r = s.recommend()
        assert r["pose_index"] not in seen
        s.step()
        seen.add(s.log[-1]["pose_index"])
    assert s.snapshot()["active_waveform"] in {"sine", "pulse", "multisine", "chirp"}


def test_budget_stop_is_not_reported_as_sufficient():
    s = UnifiedSession(waveform="chirp", max_poses=3)
    while s.step():
        pass
    st = s.snapshot()
    assert st["decision"]["action"] == "STOP_BUDGET" and not st["sufficiency"]["sufficient"]


def test_invalid_selection_rejected():
    with pytest.raises(ValueError):
        UnifiedSession(waveform="noise")
    with pytest.raises(ValueError):
        UnifiedSession(object_name="unknown")


def test_runner_restarts_on_selection_and_writes_state(tmp_path):
    r = SessionRunner(waveform="chirp", interval_s=.01, directory=tmp_path, max_poses=3).start()
    try:
        deadline = time.time()+60
        while not r.state()["terminal"] and time.time() < deadline:
            time.sleep(.1)
        assert r.state()["decision"]["action"] == "STOP_BUDGET"
        assert json.loads((tmp_path/"unified-state.json").read_text())["mode"] == "mock"
        r.select("multisine")
        assert r.state()["selection"] == "multisine"
        with pytest.raises(ValueError):
            r.select("bad")
    finally:
        r.close()


def test_runner_reports_errors_instead_of_hanging(monkeypatch):
    r = SessionRunner(waveform="chirp", interval_s=.01, max_poses=3)
    monkeypatch.setattr(r._session, "step", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    r.start()
    try:
        deadline = time.time()+20
        while r.state()["decision"]["action"] != "STOP_ERROR" and time.time() < deadline:
            time.sleep(.05)
        assert r.state()["decision"] == {"action": "STOP_ERROR", "reason": "RuntimeError"} and r.state()["terminal"]
    finally:
        r.close()


# ------------------------------------------------------------ dashboard

def test_page_declares_meaning_of_green_and_has_no_external_resources():
    assert "not a probability" in HTML and "No hardware is contacted" in HTML
    assert "http://" not in HTML.replace("http://www.w3.org/2000/svg", "") and "https://" not in HTML
    assert "innerHTML" not in HTML
    for word in ("TX waveform", "RX waveform", "spectrum", "decay", "DSRF", "Spatial coverage", "Recommended next",
                 "uncertainty"):
        assert word in HTML


@pytest.fixture(scope="module")
def server():
    with socket.socket() as q:
        q.bind(("127.0.0.1", 0))
        port = q.getsockname()[1]
    root = Path(__file__).resolve().parents[1]
    p = subprocess.Popen([sys.executable, "-m", "prism.scan_dashboard", "--unified", "--unified-waveform", "multisine",
                          "--port", str(port)], cwd=root, env=dict(os.environ, PYTHONUNBUFFERED="1"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(150):
        try:
            urllib.request.urlopen(base+"/unified", timeout=2).read()
            break
        except (urllib.error.URLError, ConnectionError):
            time.sleep(.2)
    yield base
    p.terminate()
    p.wait(timeout=10)


def get(url, **kw):
    return urllib.request.urlopen(urllib.request.Request(url, **kw), timeout=10)


def test_existing_and_new_views_are_both_served(server):
    assert b"AI-AMPT" in get(server+"/").read()
    old = json.loads(get(server+"/state").read())
    assert old["mode"] == "mock" and "frequency_pass_count" in old
    new = json.loads(get(server+"/unified/state").read())
    assert new["schema_version"] == "2.0" and new["selections"] == list(SELECTIONS)


def test_waveform_selection_needs_header_and_valid_value(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server+"/unified/select?waveform=chirp", method="POST")
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server+"/unified/select?waveform=evil", method="POST", headers={"X-PRISM": "1"})
    assert e.value.code == 400
    assert get(server+"/unified/select?waveform=chirp", method="POST", headers={"X-PRISM": "1"}).status == 204
    assert json.loads(get(server+"/unified/state").read())["selection"] == "chirp"
