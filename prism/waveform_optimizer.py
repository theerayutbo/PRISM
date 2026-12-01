"""Choose the next waveform and pose from physics, then optionally search adaptively.

Three layers, kept separate on purpose:
  1. deterministic_baseline   rules plus pattern search on the physics model
  2. random_search, BayesianOptimiser   adaptive search; the GP is a surrogate fitted
     during the run, not a trained machine-learning model
  3. AdaptivePlanner   sequential measurement with explicit stop criteria

No claim that layer 2 beats layer 1 is made here. `benchmark` measures it at matched
numbers of evaluations and reports whatever it finds.
"""
from dataclasses import dataclass, field
import time as _time

import numpy as np
from scipy.stats import norm

from .identifiability import Limits, covers, recommend as recommend_measurements
from .multisine import design as multisine_design
from .waveform_model import (Candidate, KINDS, Scene, absolute_half_width, discriminability, discriminability_of,
                             information, positive_weights, predict, predicted_assessment, prior_covariance)

DEFAULT_WEIGHTS = {"information": 1.0, "accuracy": 1.0, "discriminability": 1.0, "time": 0.5,
                   "energy": 0.25, "crest": 0.1, "identifiability": 1.0}
IDENTIFIABILITY_TARGET = 0.1


@dataclass(frozen=True)
class Score:
    utility: float
    feasible: bool
    violations: tuple
    metrics: dict


def score(scene, candidate, prior, *, weights=None, info=None):
    """Scalar utility with every term reported separately.

    utility = wi*IG/100 - wa*log10(err/0.01) + wd*log10(1+d/5) - wt*t/tmax - we*E/Emax - wc*crest/cmax
              - wh*log10(max(h/0.1, 1))   only if the scene states an object prior
    h is the relative half width of Re M for the slowest object the prior allows, so a
    waveform that leaves slow relaxations unresolved is penalised by what that costs.
    The scales are fixed constants so that utilities are comparable across calls.
    Infeasible candidates get -10 - (number of violations).
    """
    w = positive_weights({**DEFAULT_WEIGHTS, **(weights or {})})
    p = predict(scene, candidate)
    if not p.feasible:
        return Score(-10.0-len(p.violations), False, p.violations, {"time_s": p.time_s})
    i = information(scene, p, prior, information=info)
    d = discriminability(scene, p)
    c = scene.constraints
    terms = {"information": w["information"]*i["information_gain_nats"]/100,
             "accuracy": -w["accuracy"]*np.log10(max(i["expected_relative_error"], 1e-12)/0.01),
             "discriminability": w["discriminability"]*np.log10(1+d["min_distance"]/5),
             "time": -w["time"]*p.time_s/c.max_time_s, "energy": -w["energy"]*p.energy_j/c.max_energy_j,
             "crest": -w["crest"]*p.crest/c.max_crest if p.domain == "fd" else 0.0}
    half = None
    if scene.object_prior is not None and w["identifiability"] > 0:
        half = absolute_half_width(scene, [(p, scene.poses)])
        terms["identifiability"] = -w["identifiability"]*np.log10(max(half/IDENTIFIABILITY_TARGET, 1.0))
    m = {"absolute_relative_half_width": half, "information_gain_nats": i["information_gain_nats"],
         "expected_relative_error": i["expected_relative_error"],
         "constrained_directions": i["constrained_directions"],
         "min_material_distance": d["min_distance"], "mean_material_distance": d["mean_distance"],
         "time_s": p.time_s, "energy_j": p.energy_j, "crest": p.crest, "peak_a": p.peak_a, "terms": terms}
    return Score(float(sum(terms.values())), True, (), m)


# ---------------------------------------------------------------- search space

DIMENSIONS = {"sine": 5, "multisine": 6, "chirp": 6, "pulse": 4}


def decode(scene, kind, x):
    """Unit-cube vector to a candidate inside the instrument limits."""
    c = scene.constraints
    u = np.clip(np.asarray(x, float), 0, 1)
    if u.shape != (DIMENSIONS[kind],):
        raise ValueError("wrong parameter count")

    def logmap(v, lo, hi):
        return float(lo*(hi/lo)**v)
    if kind in {"sine", "multisine"}:
        lo = logmap(u[0], c.f_min_hz, c.f_max_hz/4)
        hi = logmap(u[1], min(4*lo, c.f_max_hz), c.f_max_hz)
        n = 3+int(round(u[2]*13))
        params = {"frequencies_hz": np.geomspace(lo, max(hi, lo*1.5), n),
                  "amplitude_v": logmap(u[3], c.max_drive_v/30, c.max_drive_v),
                  "periods": int(round(logmap(u[4], 3, 64)))}
        if kind == "multisine":
            params["tilt"] = float(u[5]*2-1)
        return Candidate(kind, params)
    if kind == "chirp":
        tmax = c.samples/c.sample_rate_hz
        dur = logmap(u[2], .1*tmax, .95*tmax)
        lo = max(logmap(u[0], c.f_min_hz, c.f_max_hz/4), 1.05/dur)
        hi = logmap(u[1], min(4*lo, c.f_max_hz), c.f_max_hz)
        return Candidate(kind, {"f_start_hz": lo, "f_stop_hz": max(hi, lo*1.2), "duration_s": dur,
                                "amplitude_v": logmap(u[3], c.max_drive_v/30, c.max_drive_v),
                                "periods": int(round(logmap(u[4], 3, 64))),
                                "chirp_kind": "log" if u[5] < .5 else "linear"})
    # Slow relaxations need longer pulses and windows; only offered when a prior says how slow.
    long = scene.object_prior is not None
    sizes = (2048, 4096, 8192, 16384, 32768, 65536) if long else (2048, 4096, 8192)
    return Candidate(kind, {"width_s": logmap(u[0], 5e-6, 5e-3 if long else 3e-4),
                            "drive_v": logmap(u[1], .1, c.pulse_drive_v),
                            "periods": int(round(logmap(u[2], 3, 256))),
                            "samples": sizes[min(int(u[3]*len(sizes)), len(sizes)-1)]})


class _Evaluator:
    def __init__(self, scene, prior, weights, info, kinds):
        self.scene, self.prior, self.weights, self.info = scene, prior, weights, info
        self.kinds = tuple(kinds)
        if not self.kinds or any(k not in KINDS for k in self.kinds):
            raise ValueError("unknown excitation kind")
        self.history = []

    def __call__(self, kind, x):
        cand = decode(self.scene, kind, x)
        s = score(self.scene, cand, self.prior, weights=self.weights, info=self.info)
        self.history.append((kind, np.array(x, float), s, cand))
        return s

    def best(self, kind=None):
        rows = [h for h in self.history if kind is None or h[0] == kind]
        return max(rows, key=lambda h: h[2].utility) if rows else None

    def curve(self):
        return np.maximum.accumulate([h[2].utility for h in self.history])


def _result(ev, method, seconds, **extra):
    b = ev.best()
    per = {k: None for k in ev.kinds}
    for k in ev.kinds:
        r = ev.best(k)
        if r is not None:
            per[k] = {"utility": r[2].utility, "feasible": r[2].feasible, "params": r[3].params,
                      "metrics": r[2].metrics, "violations": list(r[2].violations)}
    return {"method": method, "candidate": b[3], "score": b[2], "per_kind": per, "curve": ev.curve(),
            "evaluations": len(ev.history), "compute_s": seconds, "trained_model": False, **extra}


# ---------------------------------------------------------------- layer 1

def rule_starts(scene, kind):
    """Physics rules: cover the relaxation band, pulse near the slow time constants."""
    if kind in {"sine", "multisine"}:
        out = [[0, 1, .5, 1, .5], [.2, 1, .3, 1, .5], [.4, 1, .5, 1, .3]]
        return [v+[.5] if kind == "multisine" else v for v in out]
    if kind == "chirp":
        return [[.1, 1, 1, 1, .5, .2], [.3, 1, 1, 1, .5, .8], [.4, 1, .8, 1, .3, .2]]
    return [[.4, .6, .6, .5], [.6, .5, .6, .5], [.8, .4, .8, .9]]


def deterministic_baseline(scene, *, prior=None, weights=None, info=None, kinds=KINDS, budget=120):
    """Rules, then a compass search around the best rule of each kind. Reproducible."""
    t0 = _time.perf_counter()
    prior = prior_covariance(scene.library) if prior is None else prior
    ev = _Evaluator(scene, prior, weights, info, kinds)
    for k in ev.kinds:
        for x in rule_starts(scene, k):
            if len(ev.history) < budget:
                ev(k, x)
    ranked = sorted(ev.kinds, key=lambda k: -ev.best(k)[2].utility)
    share = max((budget-len(ev.history))//len(ranked), 0)
    for n, k in enumerate(ranked):
        _, x, s, _ = ev.best(k)
        x, u, step = x.copy(), s.utility, .25
        left = share if n else budget-len(ev.history)-share*(len(ranked)-1)
        while left > 0 and step > .02:
            improved = False
            for d in range(len(x)):
                for sign in (1, -1):
                    if left <= 0:
                        break
                    y = x.copy()
                    y[d] = np.clip(y[d]+sign*step, 0, 1)
                    if y[d] == x[d]:
                        continue
                    left -= 1
                    q = ev(k, y)
                    if q.utility > u+1e-9:
                        x, u, improved = y, q.utility, True
                        break
            if not improved:
                step /= 2
    return _result(ev, "deterministic_baseline", _time.perf_counter()-t0)


# ---------------------------------------------------------------- layer 2

def random_search(scene, *, prior=None, weights=None, info=None, kinds=KINDS, budget=120, seed=0):
    t0 = _time.perf_counter()
    prior = prior_covariance(scene.library) if prior is None else prior
    ev = _Evaluator(scene, prior, weights, info, kinds)
    rng = np.random.default_rng(seed)
    for n in range(budget):
        k = ev.kinds[n % len(ev.kinds)]
        ev(k, rng.random(DIMENSIONS[k]))
    return _result(ev, "random_search", _time.perf_counter()-t0, seed=seed)


class _GP:
    """Isotropic squared-exponential GP; length scale and nugget by marginal likelihood."""

    def __init__(self, x, y):
        self.x = np.asarray(x, float)
        self.mean, self.std = float(np.mean(y)), float(np.std(y)) or 1.0
        z = (np.asarray(y, float)-self.mean)/self.std
        d = np.sum((self.x[:, None]-self.x[None])**2, axis=2)
        best = None
        for ell in (.1, .2, .35, .6, 1.0):
            for nug in (1e-6, 1e-3, 1e-2):
                k = np.exp(-d/(2*ell*ell))+nug*np.eye(len(z))
                try:
                    c = np.linalg.cholesky(k)
                except np.linalg.LinAlgError:
                    continue
                a = np.linalg.solve(c.T, np.linalg.solve(c, z))
                ll = -.5*z@a-np.sum(np.log(np.diag(c)))
                if best is None or ll > best[0]:
                    best = (ll, ell, c, a)
        _, self.ell, self.c, self.a = best

    def predict(self, q):
        d = np.sum((np.asarray(q)[:, None]-self.x[None])**2, axis=2)
        k = np.exp(-d/(2*self.ell**2))
        v = np.linalg.solve(self.c, k.T)
        return self.mean+self.std*(k@self.a), self.std*np.sqrt(np.maximum(1-np.sum(v*v, axis=0), 1e-12))


def bayesian_optimise(scene, *, prior=None, weights=None, info=None, kinds=KINDS, budget=120, seed=0,
                      initial_per_kind=5, use_rules=True):
    """Expected improvement with one GP per excitation kind.

    Infeasible points are clipped to just below the worst feasible value so that they
    repel the search without dominating the surrogate scale.
    """
    t0 = _time.perf_counter()
    prior = prior_covariance(scene.library) if prior is None else prior
    ev = _Evaluator(scene, prior, weights, info, kinds)
    rng = np.random.default_rng(seed)
    for k in ev.kinds:
        starts = rule_starts(scene, k)[:2] if use_rules else []
        starts = starts+[rng.random(DIMENSIONS[k]) for _ in range(initial_per_kind-len(starts))]
        for x in starts:
            if len(ev.history) < budget:
                ev(k, x)
    while len(ev.history) < budget:
        feas = [h[2].utility for h in ev.history if h[2].feasible]
        floor = (min(feas) if feas else 0.0)-.5
        top = max(feas) if feas else floor
        choice = None
        for k in ev.kinds:
            rows = [h for h in ev.history if h[0] == k]
            x = np.array([h[1] for h in rows])
            y = np.array([h[2].utility if h[2].feasible else floor for h in rows])
            gp = _GP(x, y)
            q = rng.random((256, DIMENSIONS[k]))
            local = np.clip(x[int(np.argmax(y))]+rng.normal(size=(128, DIMENSIONS[k]))*.08, 0, 1)
            q = np.vstack([q, local])
            m, s = gp.predict(q)
            z = (m-top)/s
            ei = (m-top)*norm.cdf(z)+s*norm.pdf(z)
            j = int(np.argmax(ei))
            if choice is None or ei[j] > choice[0]:
                choice = (ei[j], k, q[j])
        ev(choice[1], choice[2])
    return _result(ev, "bayesian_optimisation", _time.perf_counter()-t0, seed=seed,
                   surrogate="Gaussian process, fitted online")


def benchmark(scene, *, budget=120, seeds=(0, 1, 2, 3, 4), weights=None, kinds=KINDS):
    """Matched-evaluation comparison. Returns numbers, not a verdict."""
    prior = prior_covariance(scene.library)
    kw = dict(prior=prior, weights=weights, kinds=kinds, budget=budget)
    base = deterministic_baseline(scene, **kw)
    out = {"budget": budget, "seeds": list(seeds), "utility": {
        "deterministic_baseline": [base["score"].utility]}, "compute_s": {
        "deterministic_baseline": [base["compute_s"]]}, "curves": {
        "deterministic_baseline": [base["curve"].tolist()]}}
    for name, fn in (("random_search", random_search), ("bayesian_optimisation", bayesian_optimise)):
        rows = [fn(scene, seed=s, **kw) for s in seeds]
        out["utility"][name] = [r["score"].utility for r in rows]
        out["compute_s"][name] = [r["compute_s"] for r in rows]
        out["curves"][name] = [r["curve"].tolist() for r in rows]
    out["summary"] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                          "min": float(min(v)), "max": float(max(v))} for k, v in out["utility"].items()}
    bo, rs, db = (np.array(out["utility"][k]) for k in ("bayesian_optimisation", "random_search",
                                                        "deterministic_baseline"))
    out["bo_wins_vs_random"] = int(np.sum(bo > rs))
    out["bo_wins_vs_baseline"] = int(np.sum(bo > db[0]))
    out["evidence_scope"] = "predicted utility on the physics model only"
    return out


# ---------------------------------------------------------------- tones, poses, sequence

def greedy_frequencies(scene, count, *, prior=None, pool=40, amplitude_v=None, periods=8):
    """Pick individual tones one at a time by information gain of a multisine.

    A peak-limited multisine shares its amplitude, so adding a tone can lower the
    total gain. The returned curve shows this; its maximum is the useful tone count.
    """
    c = scene.constraints
    prior = prior_covariance(scene.library) if prior is None else prior
    amp = c.max_drive_v if amplitude_v is None else amplitude_v
    grid = list(np.geomspace(c.f_min_hz*1.1, c.f_max_hz*.95, pool))
    chosen, gains = [], []
    for _ in range(count):
        best = None
        for f in grid:
            if any(abs(np.log(f/g)) < .05 for g in chosen):
                continue
            cand = Candidate("multisine", {"frequencies_hz": np.sort(chosen+[f]), "amplitude_v": amp,
                                           "periods": periods})
            p = predict(scene, cand)
            if "frequency_range" in p.violations or not len(p.rows):
                continue
            g = information(scene, p, prior)["information_gain_nats"]
            if best is None or g > best[0]:
                best = (g, f)
        if best is None:
            break
        chosen.append(best[1])
        gains.append(best[0])
    return np.array(chosen), np.array(gains)


def rank_poses(scene, candidate, pool, info):
    """Information gain of measuring each candidate pose next, with current knowledge.

    Uses the same waveform at every pose. Safe and reachable poses must be supplied
    by the operator; nothing is commanded.
    """
    p = predict(scene, candidate)
    s = p.spectral_information
    _, l0 = np.linalg.slogdet(info)
    out = []
    for k, pose in enumerate(np.asarray(pool, float)):
        j = np.kron(s, scene.pose_information(pose[None]))
        _, l1 = np.linalg.slogdet(info+j)
        out.append({"candidate_index": k, "information_gain_nats": float((l1-l0)/2)})
    return sorted(out, key=lambda r: -r["information_gain_nats"])


@dataclass
class StopRule:
    """Explicit, documented sufficiency limits. All must hold to stop as sufficient."""
    max_relative_error: float = 0.05
    min_material_distance: float = 5.0
    min_poses: int = 8
    max_time_s: float = 30.0
    max_energy_j: float = 5.0


@dataclass
class AdaptivePlanner:
    """Sequential design on the physics model. Advisory: it never drives hardware."""
    scene: Scene
    shortlist: list
    weights: dict | None = None
    stop: StopRule = field(default_factory=StopRule)

    def __post_init__(self):
        if not self.shortlist:
            raise ValueError("at least one candidate waveform required")
        self.prior = prior_covariance(self.scene.library)
        self.info = np.linalg.inv(self.prior)
        self.poses, self.log, self.segments = [], [], []
        self.time_s = self.energy_j = 0.0

    def recommend(self, pose_pool):
        """Best (waveform, pose) by information gain per second."""
        best = None
        for n, cand in enumerate(self.shortlist):
            p = predict(self.scene, cand)
            if not p.feasible:
                continue
            top = rank_poses(self.scene, cand, pose_pool, self.info)[0]
            rate = top["information_gain_nats"]/p.time_s
            if best is None or rate > best["gain_per_second"]:
                best = {"waveform_index": n, "candidate": cand, "pose_index": top["candidate_index"],
                        "information_gain_nats": top["information_gain_nats"], "gain_per_second": rate,
                        "time_s": p.time_s, "energy_j": p.energy_j, "advisory_only": True,
                        "hardware_commanded": False}
        if best is None:
            raise ValueError("no feasible waveform in the shortlist")
        return best

    def update(self, candidate, pose, *, predicted=None):
        p = predict(self.scene, candidate) if predicted is None else predicted
        self.info = self.info+np.kron(p.spectral_information, self.scene.pose_information(np.asarray(pose)[None]))
        self.poses.append(np.asarray(pose))
        for p0, poses in self.segments:
            if p0.candidate is candidate:
                poses.append(np.asarray(pose))
                break
        else:
            self.segments.append((p, [np.asarray(pose)]))
        self.time_s += p.time_s
        self.energy_j += p.energy_j
        self.log.append({"kind": candidate.kind, "time_s": p.time_s})

    def identifiability(self):
        """Predicted at best by the waveforms used so far, or None before the first one."""
        if not self.segments:
            return None
        key = tuple((id(p), len(q)) for p, q in self.segments)
        if getattr(self, "_ident_key", None) != key:
            a = predicted_assessment(self.scene, self.segments)
            self._assessment = a
            # The whole reporting band has to be identified, not a fragment of it.
            ok = covers(a.bands.get("absolute"), [2*np.pi*f for f in self.scene.report_band_hz])
            self._ident = {"identified": bool(ok), "report_band_hz": list(self.scene.report_band_hz), "status": dict(a.status), "bands_rad_s": dict(a.bands),
                           "observable_rad_s": a.ranges.observable, "unobservable_slow_rad_s": a.ranges.unobservable_slow,
                           "unobservable_fast_rad_s": a.ranges.unobservable_fast,
                           "excluded_below_rad_s": a.ranges.excluded_slow_below, "reasons": list(a.reasons),
                           "object_prior_stated": self.scene.object_prior is not None,
                           "basis": "best case predicted by the physics model"}
            self._ident_key = key
        return self._ident

    def followups(self, limits=None):
        """Measurements that could close the gap, each with its predicted effect.

        Longer pulse, extended window, low-frequency stepped sine and multisine at the
        poses used so far. Infeasible ones stay in the list with their reasons.
        """
        if self.identifiability() is None:
            return []
        c = self.scene.constraints
        lim = Limits(f_min_hz=c.f_min_hz, f_max_hz=c.f_max_hz, first_gate_s=c.td_holdoff_s, max_duty=c.max_duty) if limits is None else limits
        coil = self.scene.pair.tx
        rows = recommend_measurements(self._assessment, lim, coil_tau_s=coil.inductance_h/coil.resistance_ohm)
        poses = [q for _, qs in self.segments for q in qs]
        for r in rows:
            cand = followup_candidate(self.scene, r)
            if cand is None:
                continue
            p = predict(self.scene, cand)
            r["candidate"] = {"kind": cand.kind, **{k: (list(map(float, v)) if np.ndim(v) else v)
                                                    for k, v in cand.params.items()}}
            r["bench_violations"] = list(p.violations)
            r["time_s_per_pose"] = p.time_s if np.isfinite(p.time_s) else None
            if p.feasible:
                a = predicted_assessment(self.scene, list(self.segments)+[(p, poses)])
                r["predicted"] = {"status": dict(a.status), "bands_rad_s": dict(a.bands), "resolves": covers(
                    a.bands.get("absolute"), [2*np.pi*f for f in self.scene.report_band_hz]),
                    "observable_rad_s": a.ranges.observable, "unobservable_slow_rad_s": a.ranges.unobservable_slow}
        return sorted(rows, key=lambda r: (not r.get("predicted", {}).get("resolves", False), not r["feasible"]))

    def status(self):
        w = 2*np.pi*np.geomspace(self.scene.constraints.f_min_hz, self.scene.constraints.f_max_hz, 16)
        x = 1j*w[:, None]/self.scene.zeta[None]
        k = np.hstack([np.ones((len(w), 1)), -x/(1+x)])
        cov = np.linalg.inv(self.info)
        frob = np.array([1, 1, 1, 2, 2, 2.])
        num = den = 0.0
        for row in np.vstack([k.real, k.imag]):
            h = np.kron(row[None], np.eye(6))
            num += np.sum(frob*np.diag(h@cov@h.T))
            den += np.sum(frob*np.diag(h@self.prior@h.T))
        err = float(np.sqrt(num/den))
        # Only waveforms that were really used count, each at its own poses.
        dist = discriminability_of(self.scene, self.segments)["min_distance"] if self.segments else 0.0
        reasons = []
        if len(self.poses) < self.stop.min_poses:
            reasons.append("poses")
        if err > self.stop.max_relative_error:
            reasons.append("expected_error")
        if dist < self.stop.min_material_distance:
            reasons.append("material_distance")
        # Slow to predict, and irrelevant while something else is missing.
        ident = None if reasons else self.identifiability()
        if not reasons and (ident is None or not ident["identified"]):
            reasons.append("identifiability")
        if not reasons:
            action = "STOP_SUFFICIENT"
        elif self.time_s >= self.stop.max_time_s or self.energy_j >= self.stop.max_energy_j:
            action = "STOP_BUDGET"
        elif reasons == ["identifiability"]:
            # More poses of the same waveforms cannot help; a different measurement can.
            action = "ADD_MEASUREMENT"
        else:
            action = "MEASURE"
        return {"identifiability": ident, "action": action, "expected_relative_error": err, "min_material_distance": float(dist),
                "poses": len(self.poses), "time_s": self.time_s, "energy_j": self.energy_j,
                "pending": reasons, "basis": "predicted by the physics model, not measured",
                "probability_of_correct_material": None}


def followup_candidate(scene, row):
    """Concrete waveform for a recommendation, inside the generator's record lengths."""
    c, k, q = scene.constraints, row["kind"], row["settings"]
    if k in {"extended_window", "longer_pulse"}:
        fs = c.clock_hz/64
        need = 2*q["half_period_s"]*fs
        n = next((m for m in (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144) if m >= need), None)
        if n is None:
            return None
        half = n/fs/2
        width = min(q.get("width_s", 2e-4), .35*half, c.max_duty*half)
        # Peak current follows from drive and width; keep it inside the limit.
        r = scene.pair.tx.resistance_ohm+c.pulse_source_ohm
        settled = 1-np.exp(-width*r/scene.pair.tx.inductance_h)
        drive = min(c.pulse_drive_v, .95*c.max_current_a*r/max(settled, 1e-9))
        periods = int(np.clip(np.floor(c.max_time_s/(n/fs))-1, 3, 256))
        return Candidate("pulse", {"width_s": float(width), "drive_v": float(drive), "samples": int(n), "periods": periods})
    if k in {"low_frequency_stepped_sine", "low_frequency_multisine", "higher_frequency"}:
        f = [x for x in row.get("feasible_frequencies_hz", q.get("frequencies_hz", [])) if c.f_min_hz <= x <= c.f_max_hz]
        if len(f) < 2:
            return None
        return Candidate("sine" if "stepped" in k else "multisine",
                         {"frequencies_hz": np.asarray(f), "periods": 4, "amplitude_v": c.max_drive_v})
    return None


def realise_multisine(scene, candidate, *, seed=0):
    """Final multisine design with minimised crest for a chosen candidate."""
    if candidate.kind != "multisine":
        raise ValueError("multisine candidate required")
    p = candidate.params
    c = scene.constraints
    f = np.sort(np.asarray(p["frequencies_hz"], float))
    rel = (f/f[0])**float(p.get("tilt", 0.0))
    return multisine_design(f, sample_rate_hz=c.sample_rate_hz, samples=c.samples,
                            peak_v=float(p.get("amplitude_v", c.max_drive_v)), relative_amplitude=rel, seed=seed)
