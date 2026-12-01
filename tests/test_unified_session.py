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
from prism.unified_benchmark import object_prior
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


def test_replayed_or_repeated_data_cannot_turn_green():
    a, y, s = data(30)
    idx = np.r_[0:7, 0:5]
    out = feed(SufficiencyGate(), a[idx], y[:, idx], s[:, idx])
    assert not out["sufficient"] and out["criteria"]["poses"]["value"] == 7
    assert out["criteria"]["signal"]["value"] == ["repeated_observation"]
    # Same poses measured again with fresh noise: distinct data, but not new poses.
    rng = np.random.default_rng(9)
    fresh = y[:, idx]+s[:, idx]*rng.normal(size=(3, 12))
    out = feed(SufficiencyGate(), a[idx], fresh, s[:, idx])
    assert out["criteria"]["poses"]["value"] == 7 and not out["sufficient"]


@pytest.mark.parametrize("pose_jitter,data_jitter", [(1e-8, 1e-12), (5e-5, None)])
def test_parked_probe_is_not_many_poses(pose_jitter, data_jitter):
    """Near-copies of seven poses: exact replay with float noise, and tracker jitter."""
    rng = np.random.default_rng(3)
    base = scan_poses(7)
    poses = np.repeat(base, 4, axis=0).copy()
    poses[:, :3, 3] += rng.normal(size=(28, 3))*pose_jitter
    a = INVERSE.design(POS, poses)
    m = rng.normal(size=(3, 6))+1j*rng.normal(size=(3, 6))
    clean = m@a.T
    s = np.full(clean.shape, 1e-3*np.abs(clean).max())
    noise = s*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
    if data_jitter is not None:
        noise = np.repeat(noise[:, ::4], 4, axis=1)*(1+data_jitter*rng.normal(size=s.shape))
        clean = np.repeat(clean[:, ::4], 4, axis=1)
    out = feed(SufficiencyGate(), a, clean+noise, s)
    assert out["criteria"]["poses"]["value"] == 7 and not out["sufficient"]
    assert (out["criteria"]["signal"]["value"] == ["repeated_observation"]) == (data_jitter is not None)


def test_green_is_withdrawn_when_data_change_or_a_criterion_fails():
    a, y, s = data(30)
    _, other, _ = data(30, seed=5)
    g = SufficiencyGate()
    assert feed(g, a, y, s)["sufficient"]
    assert not g.evaluate(other, s, a, 1)["sufficient"]                    # same pose count, other object
    g = SufficiencyGate()
    assert feed(g, a, y, s)["sufficient"]
    assert not g.evaluate(y[:, :20], s[:, :20], a[:20], 1)["sufficient"]   # fewer poses
    g = SufficiencyGate()
    assert feed(g, a, y, s, start=7)["sufficient"]
    bad = y.copy()
    bad[:, 3::4] += 50*s[:, 3::4]
    assert not g.evaluate(bad, s, a, 1)["sufficient"]
    assert not g.evaluate(y, s, a, 1)["sufficient"]                        # streak restarts


def test_every_axis_point_has_to_pass():
    a, y, s = data(30, axis=10)
    y[6:] *= 1e-4
    out = feed(SufficiencyGate(), a, y, s)
    assert not out["sufficient"] and not out["criteria"]["uncertainty"]["pass"]


def test_invalid_gate_input_raises():
    a, y, s = data(12)
    for yy, ss, aa in ((y[:0], s[:0], a), (y[:1], s[:1], a), (y*np.nan, s, a), (y, s*0, a), (y[:, :5], s[:, :5], a)):
        with pytest.raises(ValueError):
            SufficiencyGate().evaluate(yy, ss, aa, 1)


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
    s = UnifiedSession(waveform=waveform, object_prior=object_prior("synthetic_anisotropic"))
    first = s.snapshot()
    assert first["sufficiency"] is None and first["recommendation"]["advisory_only"]
    while s.step():
        pass
    st = s.snapshot()
    assert st["decision"]["action"] == "STOP_SUFFICIENT" and st["sufficiency"]["sufficient"] and st["terminal"]
    assert {"tx", "rx", "spectrum", "mpt", "decay", "dsrf", "reference", "uncertainty", "identifiability"} <= set(st["panels"])
    ident = st["panels"]["identifiability"]
    assert ident["validator"]["passed"] and ident["excluded_below_rad_s"] > 0 and ident["observable_rad_s"]
    assert len(st["panels"]["dsrf"]["status"]) == len(st["panels"]["dsrf"]["zeta"])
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
        time.sleep(.3)
        assert json.loads((tmp_path/"unified-state.json").read_text())["decision"]["action"] == "STOP_BUDGET"
        r.select("multisine")
        assert r.state()["selection"] == "multisine"
        with pytest.raises(ValueError):
            r.select("bad")
    finally:
        r.close()


@pytest.mark.parametrize("broken", ["step", "snapshot", "recommend"])
def test_runner_reports_errors_instead_of_hanging(monkeypatch, broken):
    r = SessionRunner(waveform="chirp", interval_s=.01, max_poses=3)
    monkeypatch.setattr(r._session, broken, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    r.start()
    try:
        deadline = time.time()+20
        while r.state()["decision"]["action"] != "STOP_ERROR" and time.time() < deadline:
            time.sleep(.05)
        st = r.state()
        assert st["decision"] == {"action": "STOP_ERROR", "reason": "RuntimeError"} and st["terminal"]
        # The state stays complete, so the page can draw it, but carries no verdict.
        assert st["sufficiency"] is None and {"points", "panels", "poses", "selections"} <= set(st)
        assert r._thread.is_alive()
        r.select("multisine")
        assert r.state()["decision"]["action"] == "MEASURE"
    finally:
        r.close()


def test_failed_reconstruction_is_not_sufficient(monkeypatch):
    import prism.unified_session as us

    def fail(*a, **k):
        raise ValueError("no tensor")
    monkeypatch.setattr(us, "process", fail)
    s = UnifiedSession(waveform="chirp")
    while s.step():
        pass
    assert s.decision["action"] != "STOP_SUFFICIENT"


def test_pulse_view_states_its_assumption_and_interval():
    s = UnifiedSession(waveform="pulse", object_prior=object_prior("synthetic_anisotropic"), max_poses=12)
    while s.step():
        pass
    p = s.snapshot()["panels"]          # the twelfth pose is an assessed one
    assert "calliper" not in p["result"]["assumption"] and "no relaxation slower" in p["result"]["assumption"]
    assert p["mpt"]["interval_half_width_pct"] > 0
    with pytest.raises(ValueError):
        UnifiedSession(object_prior=3000.)


@pytest.mark.parametrize("prior", [None, object_prior("slow_copper_sphere")])
def test_unidentifiable_pulse_scan_is_reviewed_with_recommendations(prior):
    s = UnifiedSession(waveform="pulse", object_name="slow_copper_sphere", object_prior=prior)
    while s.step():
        pass
    st = s.snapshot()
    assert st["decision"] == {"action": "REVIEW", "reason": "not_identifiable_add_recommended_measurement"}
    assert not st["sufficiency"]["sufficient"] and not st["sufficiency"]["criteria"]["identifiability"]["pass"]
    assert "mpt" not in st["panels"] and "not identifiable" in st["panels"]["mpt_refused"]
    ident = st["panels"]["identifiability"]
    assert ident["unobservable_slow_rad_s"][1] == ident["observable_rad_s"][0] and not ident["validator"]["passed"]
    kinds = {f["kind"] for f in st["followups"]}
    assert {"extended_window", "longer_pulse", "low_frequency_stepped_sine", "low_frequency_multisine"} <= kinds
    assert ("object_prior" in kinds) == (prior is None)
    assert any(f.get("predicted", {}).get("resolves") for f in st["followups"])
    json.dumps(st, allow_nan=False)


def test_spectral_session_is_not_green_when_the_physics_check_blocks():
    """Multisine on a 14 mm copper sphere that is stated as 5 mm."""
    from prism.relaxation_bounds import NONMAGNETIC, ObjectPrior, Quantity
    wrong = ObjectPrior(Quantity.around(.005, .02, "calliper"), NONMAGNETIC, Quantity.around(5.8e7, .05, "meter"))
    s = UnifiedSession(waveform="multisine", object_name="slow_copper_sphere", object_prior=wrong)
    while s.step():
        pass
    st = s.snapshot()
    assert st["decision"]["action"] == "REVIEW" and "physics_check" in st["decision"]["reason"]
    assert not st["sufficiency"]["sufficient"]


def test_last_view_is_assessed_and_stale_panels_say_so():
    s = UnifiedSession(waveform="pulse", object_prior=object_prior("synthetic_anisotropic"), max_poses=14)
    seen = []
    while s.step():
        st = s.snapshot()
        p = st["panels"].get("identifiability")
        seen.append((len(s.log), None if p is None else (p["poses"], p["stale"])))
        if st["panels"].get("dsrf") and (p is None or p["stale"]):
            assert st["panels"]["dsrf"]["status"] is None and not st["sufficiency"]["criteria"]["identifiability"]["pass"]
    last = s.snapshot()
    assert last["terminal"] and last["panels"]["identifiability"]["stale"] is False
    assert last["panels"]["identifiability"]["poses"] == 14
    # Pose 12 is assessed and pose 13 is not: its view keeps the panel of pose 12 and says so.
    assert (12, (12, False)) in seen and (13, (12, True)) in seen


def test_failed_assessment_is_shown_as_failed(monkeypatch, tmp_path):
    import re
    import shutil
    import prism.unified as u

    def fail(*a, **k):
        raise RuntimeError("Maximum number of iterations reached.")       # what scipy nnls raises
    monkeypatch.setattr(u, "assess", fail)
    s = UnifiedSession(waveform="pulse", object_prior=object_prior("synthetic_anisotropic"), max_poses=9)
    while s.step():
        pass
    st = s.snapshot()
    p = st["panels"]["identifiability"]
    assert p["failed"] is True and "iterations" in p["error"] and p["poses"] == 9
    assert not st["sufficiency"]["criteria"]["identifiability"]["pass"] and not st["sufficiency"]["sufficient"]
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is needed to run the page script")
    (tmp_path/"state.json").write_text(json.dumps(st, allow_nan=False))
    (tmp_path/"page.js").write_text(re.search(r"<script>(.*)</script>", HTML, re.S).group(1))
    (tmp_path/"render.js").write_text(RENDER)
    out = subprocess.run([node, str(tmp_path/"render.js"), str(tmp_path/"state.json"), str(tmp_path/"page.js")],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout+out.stderr
    text = json.loads(out.stdout)
    assert "assessment failed" in text["idnote"] and "Nothing is identified" in text["idnote"]
    assert "failed" in text["decaynote"] and text["lamp"] == "lamp"


# Runs render() of the page on a state, with a stand-in for the DOM. Prints the text and class
# of a few elements, or fails with the exception the browser would have shown.
RENDER = r"""
const fs=require('fs'),state=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),script=fs.readFileSync(process.argv[3],'utf8');
const seen={};
function fake(id){const store={};return new Proxy(function(){},{
  get(t,k){if(k in store)return store[k];if(k===Symbol.toPrimitive)return()=>'';if(k==='length')return 0;
    if(k==='textContent'||k==='className'||k==='value')return '';return fake(id+'.'+String(k))},
  set(t,k,v){store[k]=v;if(k==='textContent'||k==='className')seen[id]=v;return true},
  apply(){return fake(id+'()')}})}
const els={};
global.document={getElementById:i=>els[i]||(els[i]=fake(i)),createElement:()=>fake('new'),createElementNS:()=>fake('svg'),
  querySelectorAll:()=>[]};
global.innerWidth=1000;global.innerHeight=800;global.setInterval=()=>0;
global.fetch=()=>new Promise(()=>{});global.AbortSignal={timeout:()=>null};
eval(script+';global.render=render');
for(const k in seen)delete seen[k];
render(state);
process.stdout.write(JSON.stringify({idnote:seen.idnote,decaynote:seen.decaynote,lamp:seen.lamp}));
"""


def test_green_needs_the_whole_reporting_band():
    s = UnifiedSession(waveform="pulse", object_prior=object_prior("synthetic_anisotropic"), report_band_hz=(100., 9e4))
    while s.step():
        pass
    st = s.snapshot()
    assert st["decision"]["action"] == "REVIEW" and not st["sufficiency"]["sufficient"]
    m = st["panels"]["mpt"]
    band = st["panels"]["identifiability"]["bands_rad_s"]["absolute"]
    assert min(m["x"]) >= band[0]/(2*np.pi)*.999 and max(m["x"]) <= band[1]/(2*np.pi)*1.001
    assert len(m["axis_status"]) == 3


def test_decay_gate_needs_an_identifiability_statement():
    a, y, s = data(30)
    y, yes = y.real, {"identified": True, "value": {"absolute_real": "identified"}}
    for claim in (None, {}, {"identified": 1}, {"identified": False}):
        no = feed(SufficiencyGate(), a, y, s, identifiability=claim)
        assert not no["sufficient"] and [k for k, c in no["criteria"].items() if not c["pass"]] == ["identifiability"]
    assert feed(SufficiencyGate(), a, y, s, identifiability=yes)["sufficient"]


@pytest.mark.parametrize("waveform", ["sine", "chirp", "pulse", "multisine"])
def test_clock_error_is_seen_by_every_method(waveform, monkeypatch):
    import prism.unified_session as us
    real = us.make_bench
    monkeypatch.setattr(us, "make_bench", lambda m, **k: real(m, clock_ppm=300., **k))
    s = UnifiedSession(waveform=waveform, max_poses=3)
    while s.step():
        pass
    assert s.decision["action"] in {"REVIEW", "STOP_ERROR"}
    assert "clock_drift" in s.snapshot()["sufficiency"]["criteria"]["signal"]["value"]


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


def test_foreign_host_header_is_refused(server):
    for path, method in (("/unified/state", "GET"), ("/unified", "GET"), ("/unified/select?waveform=chirp", "POST")):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(server+path, method=method, headers={"Host": "evil.example", "X-PRISM": "1"})
        assert e.value.code == 403


def test_page_withdraws_green_when_the_server_is_lost():
    assert "el('lamp').className='lamp bad'" in HTML and "last=''" in HTML and "AbortSignal.timeout" in HTML


def test_slow_client_does_not_block_the_server(server):
    host, port = server.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as idle:
        idle.sendall(b"GET /unified HT")
        t0 = time.time()
        assert get(server+"/unified/state").status == 200 and time.time()-t0 < 5


def test_state_directory_failure_is_visible_and_not_fatal(tmp_path):
    (tmp_path/"unified-state.tmp").mkdir()
    r = SessionRunner(waveform="chirp", interval_s=.01, directory=tmp_path, max_poses=2).start()
    try:
        deadline = time.time()+30
        while not r.state()["terminal"] and time.time() < deadline:
            time.sleep(.1)
        assert r.state()["terminal"] and r._thread.is_alive() and "persist_error" in r.state()
    finally:
        r.close()


def test_waveform_selection_needs_header_and_valid_value(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server+"/unified/select?waveform=chirp", method="POST")
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server+"/unified/select?waveform=evil", method="POST", headers={"X-PRISM": "1"})
    assert e.value.code == 400
    assert get(server+"/unified/select?waveform=chirp", method="POST", headers={"X-PRISM": "1"}).status == 204
    assert json.loads(get(server+"/unified/state").read())["selection"] == "chirp"
