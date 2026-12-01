"""Synthetic adaptive session behind the unified dashboard.

One pose per step: choose waveform and pose, simulate raw records, reconstruct, judge
sufficiency, recommend what to do next. No hardware, camera or network access. The
producer owns the stop decision; a browser only displays it.
"""
import json
from pathlib import Path
import threading

import numpy as np

from .conventions import pack
from .fd_inversion import apply_calibration, stack
from .physics_validator import validate_relaxation
from .identifiability import covers
from .relaxation_bounds import ObjectPrior, bounds_with_fem, fem_mesh_path, mesh_outer_radius, rate_bounds
from .simulate import scan_poses
from .sufficiency import SufficiencyGate, direction_coverage
from .fd_inversion import STRICT_POSE
from .unified import (MPTResult, _fd_rows, _plain, converted_std, from_reference, ideal_calibration, process,
                      record_evidence, simulate_scan, term_report, to_fd, to_fd_interval, to_td)
from .unified_benchmark import (EXCITED, INVERSE, PAIR, POSITION, excitation, make_bench, objects,
                                sphere_truth)
from .waveform_model import Candidate, Constraints, Scene, entry_from_spectrum
from .waveform_optimizer import AdaptivePlanner, StopRule

SLOW_FLAGS = {"UNBOUNDED_SLOW_RELAXATION", "ABSOLUTE_SPECTRUM_UNIDENTIFIED"}
WAVEFORMS = {"sine": "FD-MPT", "pulse": "TD-MPT", "multisine": "MS-MPT", "chirp": "CH-MPT"}
SELECTIONS = tuple(WAVEFORMS)+("auto",)


def shortlist():
    f = np.geomspace(2e3, 9e4, 10)
    return {"sine": Candidate("sine", {"frequencies_hz": f, "periods": 4, "amplitude_v": 1., "samples": 4096}),
            "pulse": Candidate("pulse", {"width_s": 2e-4, "drive_v": 1.2, "periods": 96}),
            "multisine": Candidate("multisine", {"frequencies_hz": f, "periods": 12, "amplitude_v": 1.}),
            "chirp": Candidate("chirp", {"f_start_hz": 800., "f_stop_hz": 1e5, "duration_s": .0155, "periods": 12,
                                         "amplitude_v": 1.})}


def demo_library():
    zeta = np.logspace(2.5, 6.5, 13)
    w = np.geomspace(1e2, 1e7, 80)
    return zeta, tuple(entry_from_spectrum(m, m, w, sphere_truth(.007, s)(w), zeta)
                       for m, s in (("copper", 58e6), ("aluminium", 35e6), ("brass", 15e6)))


def _envelope(t, y, n=260):
    """Min/max per bucket so that a dense waveform is not aliased by plotting."""
    t, y = np.asarray(t), np.asarray(y)
    if len(t) <= 2*n:
        return {"t": t.tolist(), "y": y.tolist()}
    e = np.linspace(0, len(t), n+1).astype(int)
    tt, yy = [], []
    for a, b in zip(e[:-1], e[1:]):
        k = np.sort([a+int(np.argmin(y[a:b])), a+int(np.argmax(y[a:b]))])
        tt.extend(t[k])
        yy.extend(y[k])
    return {"t": np.asarray(tt, float).tolist(), "y": np.asarray(yy, float).tolist()}


class UnifiedSession:
    """Deterministic for a given seed and sequence of selections."""

    def __init__(self, *, waveform="auto", object_name="synthetic_anisotropic", seed=0, max_poses=30,
                 reference=True, fem_root=None, object_prior=None, report_band_hz=(3e3, 1.2e4)):
        if waveform not in SELECTIONS:
            raise ValueError("unknown waveform selection")
        objs = objects(fem_root)
        if object_name not in objs:
            raise ValueError("unknown synthetic object")
        self.selection, self.object_name, self.seed, self.max_poses = waveform, object_name, seed, max_poses
        self.obj = objs[object_name]
        if object_prior is not None and not isinstance(object_prior, ObjectPrior):
            raise ValueError("object_prior must be an ObjectPrior")
        self.object_prior, self.report_band_hz = object_prior, tuple(float(f) for f in report_band_hz)
        self.bounds = None if object_prior is None else session_bounds(object_prior, fem_root)
        self.pool = scan_poses(60, seed=seed+1)
        self.order = list(range(60))
        zeta, lib = demo_library()
        self.candidates = shortlist()
        scene = Scene(INVERSE, PAIR, scan_poses(2), POSITION, zeta, lib, constraints=Constraints(max_drive_v=1.),
                      rx_gain=50., object_prior=object_prior, report_band_hz=self.report_band_hz)
        self.planner = AdaptivePlanner(scene, list(self.candidates.values()),
                                       stop=StopRule(max_relative_error=.05, min_poses=8, max_time_s=60., max_energy_j=5.))
        self.gates = {m: SufficiencyGate() for m in EXCITED}
        self.scans = {m: [] for m in EXCITED}
        self.active = None
        self.decision = {"action": "MEASURE", "reason": "session_started"}
        self.log = []
        self.reference = None
        if reference:
            w = np.geomspace(2e3, 1.2e6, 80)
            self.reference = self.obj.fem if self.obj.fem is not None else from_reference(
                w, self.obj(w), case_id=object_name, source=self.obj.source, dc_limit=0)
            self.reference_label = (f"FEM reference: {self.obj.source}" if self.reference.method == "FEM-MPT"
                                    else f"Reference: {self.obj.source} (not an FEM run)")
        self._result = self._validation = self._panel = None
        self._assessed = False
        self._last = None
        self._warnings = {m: [] for m in EXCITED}
        self._gate_state = None

    # ------------------------------------------------------------ choices
    def recommend(self):
        free = [k for k in self.order if k not in [e["pose_index"] for e in self.log]]
        if not free:
            return None
        rec = self.planner.recommend(self.pool[free])
        return {"waveform": rec["candidate"].kind, "pose_index": int(free[rec["pose_index"]]),
                "position_m": self.pool[free[rec["pose_index"]]][:3, 3].tolist(),
                "information_gain_nats": rec["information_gain_nats"], "gain_per_second": rec["gain_per_second"],
                "time_s": rec["time_s"], "advisory_only": True, "hardware_commanded": False}

    def step(self):
        """Acquire one pose. Returns False once the session has stopped."""
        if self.decision["action"] != "MEASURE":
            return False
        rec = self.recommend()
        if rec is None or len(self.log) >= self.max_poses:
            self.decision = {"action": "STOP_BUDGET", "reason": "pose_budget"}
            return False
        # Auto keeps one method per reconstruction: mixing methods would mix noise models.
        kind = self.selection if self.selection != "auto" else (self.active or rec["waveform"])
        self.active = kind
        method = WAVEFORMS[kind]
        ex, periods = excitation(method)
        bench = make_bench(method)
        pose = self.pool[rec["pose_index"]]
        scan = simulate_scan(bench, ex, self.obj, POSITION, pose[None], periods=periods,
                             seed=self.seed*1000+len(self.log))
        self.scans[method].extend(scan)
        cand = self.candidates[kind]
        self.planner.update(cand, pose)
        self.log.append({"pose_index": rec["pose_index"], "waveform": kind, "position_m": pose[:3, 3].tolist()})
        self._last = (method, ex, bench, scan[0])
        self._reconstruct(method, ex, bench)
        self._decide(method)
        if self.decision["action"] != "MEASURE" or len(self.log) >= self.max_poses:
            self._final()
        return True

    def _final(self):
        """The last view must not show an assessment of fewer poses."""
        if self._last is not None and not self._assessed and len(self.scans[self._last[0]]) >= 7:
            before = dict(self.decision)
            self._reconstruct(*self._last[:3], final=True)
            if before["action"] == "MEASURE":
                self._decide(self._last[0])
            else:
                self.decision = before

    def _reconstruct(self, method, ex, bench, *, final=False):
        scan = self.scans[method]
        cal = None
        if method != "TD-MPT":
            f = [t.frequency_hz for t in ex.design] if method == "FD-MPT" else (
                ex.design.frequency_hz if method == "MS-MPT" else ex.analysis_hz)
            cal = ideal_calibration(bench, f)
        def tensor(assess):
            if len(scan) < 7:
                return None
            try:
                return process(scan, ex, INVERSE, position_m=POSITION, calibration=cal, saturation_v=.99, bootstrap=8,
                               object_prior=self.bounds, identifiability=assess)
            except ValueError as exc:
                self.log[-1]["note"] = str(exc)
                return None
        if method == "TD-MPT":
            seen = [record_evidence(ex, r) for c in scan for r in (c.sample, c.air)]
            warnings = sorted({w for e in seen for w in e["reasons"]})
            state = self._td_gate(ex, warnings, sorted({w for e in seen for w in e["untested"]}))
        else:
            rows, evidence, conf, _ = _fd_rows(scan, ex, 1, .99, STRICT_POSE)
            warnings = sorted({w for e in evidence for w in e["reasons"]})
            untested = sorted({w for e in evidence for w in e["untested"]})
            spec = apply_calibration(stack(rows, confidence=conf), cal)
            state = self.gates[method].evaluate_spectrum(spec, INVERSE, POSITION, warnings=warnings, untested=untested)
        # The assessment is slow, so it runs now and then, and always before a verdict.
        failed = {k for k, c in state["criteria"].items() if not c["pass"]}
        assess = final or failed <= {"identifiability"} or len(scan) % 6 == 0
        self._assessed = assess
        self._result, self._validation = tensor(assess), None
        if self._result is not None and assess:
            self._validation = validate_relaxation(self._result)
            # An assessment that was asked for and failed is shown as failed, not as an empty panel.
            panel = self._identifiability_panel() or {
                "failed": True, "error": self._result.quality.get("identifiability_error") or "no assessment"}
            self._panel = dict(panel, poses=len(scan))
        claim = self._claim() if assess else {"identified": False, "value": "not assessed at this pose"}
        state["criteria"]["identifiability"].update(value=claim["value"])
        state["criteria"]["identifiability"]["pass"] = claim["identified"]
        self._gate_state = SufficiencyGate.finish(state["criteria"])
        self._warnings[method] = warnings

    def _td_gate(self, ex, warnings, untested):
        from .td_mpt import assemble
        from .td_signal import apply_gates, extract, log_gates
        d = ex.design
        gates, ref = [], []
        for c in self.scans["TD-MPT"]:
            tr = extract(c.sample, half_samples=d["half_samples"], saturation_v=.99, holdoff_s=d["holdoff_s"], air=c.air)
            gates.append(apply_gates(tr, log_gates(*d["gates"])))
            ref.append(tr.reference_a)
        data = assemble(gates, [c.pose for c in self.scans["TD-MPT"]], ref)
        y, s = data.scaled()
        return self.gates["TD-MPT"].evaluate(y, s, INVERSE.design(POSITION, data.poses), 1, warnings=warnings,
                                             untested=untested)

    def _claim(self):
        """What the calculator and the validator allow the gate to say."""
        r = self._result
        if r is None:
            return {"identified": False, "value": None}
        q = r.quality.get("identifiability")
        band, wanted = r.quality.get("absolute_band_rad_s"), [2*np.pi*f for f in self.report_band_hz]
        return {"identified": bool(covers(band, wanted) and self._validation["passed"]),
                "value": {"absolute": None if q is None else q["status"].get("absolute"),
                          "blocking": self._validation["blocking"]}}

    def _decide(self, method):
        plan = self.planner.status()
        failed = [k for k, c in self._gate_state["criteria"].items() if not c["pass"]]
        if failed == ["identifiability"] and self._result is None:
            # Data look sufficient but no tensor came out of them: that is a fault.
            self.decision = {"action": "REVIEW", "reason": "reconstruction_failed"}
        elif failed == ["identifiability"]:
            # More poses cannot help: the data do not reach the slow relaxations.
            blocking = self._validation["blocking"]
            why = "not_identifiable_add_recommended_measurement" if not blocking or set(blocking) <= SLOW_FLAGS else (
                "physics_check_"+blocking[0].lower())
            self.decision = {"action": "REVIEW", "reason": why}
        elif self._gate_state["sufficient"] and self._result is not None:
            self.decision = {"action": "STOP_SUFFICIENT", "reason": "all_sufficiency_criteria_passed"}
        elif self._warnings[method]:
            self.decision = {"action": "REVIEW", "reason": "signal_warning"}
        elif plan["action"] == "STOP_BUDGET":
            self.decision = {"action": "STOP_BUDGET", "reason": "time_or_energy_budget"}
        self._plan = plan

    # ------------------------------------------------------------ views
    def snapshot(self):
        s = {"schema_version": "2.0", "mode": "mock", "synthetic_only": True, "physical_accuracy_validated": False, "object_source": self.obj.source,
             "hardware_stop_commanded": False, "object": self.object_name, "selection": self.selection,
             "selections": list(SELECTIONS), "active_waveform": self.active,
             "method": None if self.active is None else WAVEFORMS[self.active], "decision": self.decision,
             "terminal": self.decision["action"] != "MEASURE", "poses": len(self.log),
             "points": [{"position_m": e["position_m"], "waveform": e["waveform"]} for e in self.log],
             "sufficiency": self._gate_state, "recommendation": None, "plan": None,
             "panels": {}}
        if self.decision["action"] == "MEASURE":
            s["recommendation"] = self.recommend()
        if self.log:
            s["plan"] = {("model_action" if k == "action" else k): v for k, v in self._plan.items()}
            if s["terminal"] and self.decision["reason"] == "not_identifiable_add_recommended_measurement":
                s["followups"] = self.planner.followups()
            p = np.array([self.pool[e["pose_index"]] for e in self.log])
            s["coverage"] = {"direction": direction_coverage(INVERSE.design(POSITION, p)),
                             "span_mm": (1e3*np.ptp(p[:, :3, 3], axis=0)).tolist(), "poses": len(p)}
        if self._last is not None:
            s["panels"].update(self._waveform_panels())
        if self._result is not None:
            s["panels"].update(self._result_panels())
        return _plain(s)

    def _waveform_panels(self):
        method, ex, _, cap = self._last
        rec = cap.sample[0] if isinstance(cap.sample, list) else cap.sample
        cur, rx = rec.current_a[-1], rec.rx_v[0, -1]/rec.rx_gain
        t = rec.t_s
        out = {}
        if method == "FD-MPT":
            out["tone_shown_hz"] = ex.design[0].frequency_hz
        out["tx"] = dict(_envelope(t*1e3, cur*1e3), x_unit="ms", y_unit="mA", label="Measured TX current")
        out["rx"] = dict(_envelope(t*1e3, rx*1e6), x_unit="ms", y_unit="uV", label="RX at coil terminals")
        f, ci, cr = [], [], []
        if method == "FD-MPT":
            for tone, r in zip(ex.design, cap.sample):
                n = tone.samples
                f.append(tone.frequency_hz)
                ci.append(abs(np.fft.rfft(r.current_a[-1])[tone.cycles])*2/n)
                cr.append(abs(np.fft.rfft(r.rx_v[0, -1])[tone.cycles])*2/n/r.rx_gain)
        else:
            n = len(t)
            F = np.fft.rfftfreq(n, 1/rec.sample_rate_hz)
            I, V = (np.abs(np.fft.rfft(x))*2/n for x in (cur, rx))
            if method == "MS-MPT":
                k = np.asarray(ex.design.bins)
            else:
                # A bipolar period has odd harmonics only, so every bucket spans a bin pair.
                edges = 2*np.unique(np.round(np.geomspace(1, (len(F)-1)//2, 160)).astype(int))-1
                k = np.array([a+int(np.argmax(I[a:b])) for a, b in zip(edges[:-1], edges[1:])])
            f, ci, cr = F[k], I[k], V[k]
        out["spectrum"] = {"x": np.asarray(f, float).tolist(), "current_a": np.asarray(ci, float).tolist(),
                           "rx_v": np.asarray(cr, float).tolist(), "lines": method in {"FD-MPT", "MS-MPT"}}
        return out

    def _result_panels(self):
        r = self._result
        out = {"result": {"method": r.method, "condition": r.quality["condition"],
                          "relaxation": r.quality.get("relaxation"), "absolute_identified": r.quality.get("absolute_identified"),
                          "assumption": r.quality.get("assumption")},
               "identifiability": None if self._panel is None else dict(
                   self._panel, stale=self._panel["poses"] != len(self.scans[self._last[0]]))}
        f = np.geomspace(max(r.band[0], 2*np.pi*400), r.band[1], 40)/(2*np.pi)
        d = r.eigen()["frame"]

        def principal(x):
            return np.diagonal(d.T[None]@x@d[None], axis1=1, axis2=2)
        try:
            band = r.quality.get("absolute_band_rad_s")
            if r.domain == "td" and band is not None:
                f = np.geomspace(*band, 40)/(2*np.pi)
            m, ok = to_fd(r, f)
            f, m = f[ok], m[ok]
            std = converted_std(r, f, domain="fd")
            rep = r.eigen() if r.domain == "fd" else MPTResult(r.method, "fd", f, m, std, "table").eigen()
            lam = principal(m)
            band = None if std is None else np.sqrt(np.sum(std**2, axis=1)/6)
            out["mpt"] = {"x": f.tolist(), "re": (lam.real*1e6).T.tolist(), "im": (lam.imag*1e6).T.tolist(),
                          "unit": "cm^3", "std": None if band is None else (band*1e6).tolist(), "domain": r.domain,
                          "points_x": r.axis.tolist() if r.domain == "fd" else [],
                          "points_re": (principal(r.tensors).real*1e6).T.tolist() if r.domain == "fd" else [],
                          "points_im": (principal(r.tensors).imag*1e6).T.tolist() if r.domain == "fd" else [],
                          "common_frame_supported": rep["common_frame_supported"],
                          "axis_status": self._axis_status()}
            out["mpt"]["interval_half_width_pct"] = self._interval_pct(f)
            if self.reference is not None:
                g, _ = to_fd(self.reference, f)
                q = principal(g)
                out["reference"] = {"label": self.reference_label, "re": (q.real*1e6).T.tolist(),
                                    "im": (q.imag*1e6).T.tolist(), "method": self.reference.method,
                                    "median_relative_error": float(np.median(
                                        np.linalg.norm(m-g, axis=(1, 2))/np.linalg.norm(g, axis=(1, 2))))}
        except ValueError as exc:
            out["mpt_refused"] = str(exc)
        t = np.geomspace(1/r.band[1], 1/r.band[0], 40)
        try:
            decay, _ = to_td(r, t)
        except ValueError as exc:
            out["decay_refused"] = str(exc)
            return out
        ts = converted_std(r, t, domain="td")
        out["decay"] = {"x": (t*1e6).tolist(), "y": (principal(decay)*1e6).T.tolist(), "unit": "cm^3/s",
                        "std": None if ts is None else (np.sqrt(np.sum(ts**2, axis=1)/6)*1e6).tolist(),
                        "measured": r.domain == "td"}
        if r.model is not None:
            amp = np.trace(r.model.C, axis1=1, axis2=2)/3*1e6
            out["dsrf"] = {"zeta": r.model.zeta.tolist(), "amplitude": amp.tolist(), "unit": "cm^3",
                           "band": list(r.band), "note": "isotropic part; individual terms are not unique",
                           "status": term_report(r)["term_status"]}
        rel = np.linalg.norm(r.component_std, axis=1)/np.linalg.norm(pack(r.tensors), axis=1)
        out["uncertainty"] = {"x": (r.axis if r.domain == "fd" else r.axis*1e6).tolist(), "relative_pct": (100*rel).tolist(),
                              "axis": "Hz" if r.domain == "fd" else "us", "covers": "stated noise only" if r.domain == "fd" else
                              "stated noise, widened by hidden relaxations where the bound makes that finite"}
        return out


    def _axis_status(self):
        """Identified or not, per plotted principal value, against its own size."""
        q = self._result.quality.get("identifiability")
        if q is None:
            return None
        return [("identified" if all(q["principal"].get(k, {}).get(n) == "identified" for n in ("absolute_real", "imaginary"))
                 else "not identified on its own") for k in ("p1", "p2", "p3")]

    def _interval_pct(self, f):
        """Largest relative half width of the diagonal over the plotted axis, percent."""
        r = self._result
        try:
            iv = to_fd_interval(r, f[[0, len(f)//2, -1]])
        except ValueError:
            return None
        own = [iv[k] for k in ("p1", "p2", "p3")]
        size = np.max([np.hypot(c["real"].best, c["imag"].best) for c in own], axis=0)
        h = max(float(np.max(c[p].half_width/np.maximum(size, 1e-300))) for c in own for p in ("real", "imag"))
        return 100*h if np.isfinite(h) else None

    def _identifiability_panel(self):
        q = self._result.quality.get("identifiability")
        if q is None:
            return None
        r = q["ranges"]
        b = q["bounds"]
        return {"status": q["status"], "bands_rad_s": q["bands"], "observable_rad_s": r["observable"],
                "unobservable_slow_rad_s": r["unobservable_slow"], "unobservable_fast_rad_s": r["unobservable_fast"],
                "excluded_below_rad_s": r["excluded_slow_below"], "reasons": q["reasons"], "assumptions": q["assumptions"],
                "physics_bound": None if b is None else {k: b[k] for k in (
                    "lower_hard", "lower_percentiles", "upper_hard", "weakest_input", "sources", "plausible_slowest", "confidence",
                    "dc_max_m3")},
                "principal": q["principal"], "tests": q["tests"],
                "recommendations": q["recommendations"], "validator": self._validation,
                "meaning": "profile likelihood, noise only; unobservable is not absent"}


def session_bounds(prior, fem_root=None):
    """Physics bound, with the FEM bank as an advisory constraint when it is available."""
    if fem_root is None:
        return rate_bounds(prior)
    from .fem_reference import upstream_validation_sweeps
    sweeps = upstream_validation_sweeps(fem_root)
    radii = {}
    for name in sweeps:
        path = fem_mesh_path(fem_root, name)
        if path is not None:
            radii[name] = mesh_outer_radius(path)
    return bounds_with_fem(prior, sweeps, outer_radius_alpha=radii)


class SessionRunner:
    """Background producer with a thread-safe snapshot and a selectable waveform."""

    def __init__(self, *, interval_s=.4, directory=None, **kw):
        self.kw, self.interval_s = kw, interval_s
        self.directory = None if directory is None else Path(directory)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._generation = 0
        self._session = UnifiedSession(**kw)
        self._state = self._session.snapshot()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=20)

    def select(self, waveform):
        if waveform not in SELECTIONS:
            raise ValueError("unknown waveform selection")
        session = UnifiedSession(**{**self.kw, "waveform": waveform})
        state = session.snapshot()
        with self._lock:
            self._session, self._state = session, state
            self._generation += 1

    def state(self):
        with self._lock:
            return self._state

    def _run(self):
        while not self._stop.is_set():
            with self._lock:
                session, gen = self._session, self._generation
            if getattr(session, "failed", None) is not None:
                self._stop.wait(.5)
                continue
            try:
                moved = session.step()
                state = session.snapshot()
            except Exception as exc:                      # fail closed and visible
                # Keep the last complete view, withdraw its verdict and advice.
                with self._lock:
                    state = dict(self._state)
                state.update(terminal=True, sufficiency=None, recommendation=None,
                             decision={"action": "STOP_ERROR", "reason": type(exc).__name__})
                session.decision = state["decision"]
                session.failed = state
                moved = False
            with self._lock:
                current = gen == self._generation
                if current:
                    self._state = state
            # Disk follows memory, including stops and errors.
            if self.directory is not None and current:
                try:
                    self._persist(state)
                except OSError as exc:
                    with self._lock:
                        self._state = dict(self._state, persist_error=type(exc).__name__)
            self._stop.wait(self.interval_s if moved else .5)

    def _persist(self, state):
        text = json.dumps(state, allow_nan=False)
        if text == getattr(self, "_written", None):
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.directory/"unified-state.tmp"
        tmp.write_text(text)
        tmp.replace(self.directory/"unified-state.json")
        self._written = text
