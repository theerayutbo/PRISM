"""Explicit measurement-sufficiency gate behind the green indicator.

Green means: every criterion below holds for every reported axis point. It is a
statement about the data and the numerical inversion. It is NOT a probability that a
material, shape or physical value is correct, and it never certifies calibration.
"""
from dataclasses import dataclass, field

import numpy as np

from .conventions import pack
from .fd_inversion import scaled_observations
from .physics_validator import quality

CRITERIA = {
    "poses": "at least min_poses distinct poses (poses whose fields differ by less than min_separation count once)",
    "rank": "design matrix has rank 6",
    "condition": "noise-weighted condition number within max_condition at every axis point",
    "residual": "normalised fit residual within max_residual at every axis point",
    "holdout": "distinct poses left out of the fit are predicted within max_residual at every axis point",
    "uncertainty": "stated noise-only uncertainty within max_relative_noise at every axis point",
    "stability": "tensor change within max_relative_change at every axis point, for stable_checks consecutive "
                 "updates with new poses while every other criterion holds",
    "coverage": "field-direction coverage at least min_coverage",
    "identifiability": "the data identify an absolute spectrum over the whole reporting band: measured directly (spectral "
                       "data), or inferred from pulse data under a stated physics bound; no physics check contradicts it",
    "signal": "no signal warning among the failure types this method can see, and no repeated observation",
}


@dataclass
class SufficiencyGate:
    """Same thresholds style as prism.scan_monitor, for any axis (frequency or gate).

    The default limits are engineering settings. They are not calibrated probabilities.
    """
    min_poses: int = 12
    max_condition: float = 200.0
    max_residual: float = 2.0
    max_relative_noise: float = 0.10
    max_relative_change: float = 0.05
    stable_checks: int = 3
    min_coverage: float = 0.35
    holdout_every: int = 4
    min_axis_points: int = 3
    min_separation: float = 0.03
    _previous: np.ndarray | None = field(default=None, repr=False)
    _streak: int = 0
    _count: int = 0

    def __post_init__(self):
        if self.min_poses < 7 or self.stable_checks < 1 or self.holdout_every < 2 or self.min_axis_points < 1:
            raise ValueError("invalid sample requirements")
        for v in (self.max_condition, self.max_residual, self.max_relative_noise, self.max_relative_change):
            if not np.isfinite(v) or v <= 0:
                raise ValueError("positive thresholds required")
        if not 0 <= self.min_coverage <= 1 or not 0 < self.min_separation < 1:
            raise ValueError("coverage and separation must be within 0 to 1")

    def reset(self):
        self._previous, self._streak, self._count = None, 0, 0

    def evaluate(self, observations, sigma, design, channels, *, warnings=(), untested=(), identifiability=None):
        """observations, sigma: (A, P*C) calibrated y = design @ m, real or complex.

        `identifiability`: {"identified": bool, "value": ...} from the calculator and the
        physics validator. Real data are decays: missing means failed. Complex data are
        spectra: missing means measured directly, a failed statement blocks them too.
        """
        y, s = np.asarray(observations), np.asarray(sigma, float)
        a = np.asarray(design, float)
        if type(channels) is not int or channels < 1 or a.ndim != 2 or a.shape[1] != 6 or len(a) % channels:
            raise ValueError("design must be (P*C, 6)")
        if y.ndim != 2 or y.shape != s.shape or y.shape[1] != len(a):
            raise ValueError("observations must be (A, P*C)")
        if len(y) < self.min_axis_points:
            raise ValueError("too few axis points for a sufficiency decision")
        if not (np.isfinite(y).all() and np.isfinite(a).all() and np.all(np.isfinite(s) & (s > 0))):
            raise ValueError("finite data and positive sigma required")
        total = len(a)//channels
        group, repeated = _distinct_poses(a, y, s, channels, self.min_separation)
        poses = int(group.max())+1 if total else 0
        warnings = sorted(set(warnings) | ({"repeated_observation"} if repeated else set()))
        out = {k: {"pass": False, "value": None, "limit": None, "meaning": v} for k, v in CRITERIA.items()}
        out["poses"].update(value=poses, limit=self.min_poses, supplied=total)
        out["signal"].update(value=warnings, limit=[], untested=sorted(set(untested)))
        out["signal"]["pass"] = not warnings
        claim = identifiability or {}
        direct = np.iscomplexobj(y) and identifiability is None
        out["identifiability"].update(value="measured directly" if direct else claim.get("value"), limit=claim.get("limit"))
        out["identifiability"]["pass"] = bool(direct or claim.get("identified") is True)
        cov = direction_coverage(a)
        out["coverage"].update(value=cov, limit=self.min_coverage)
        out["coverage"]["pass"] = cov >= self.min_coverage
        out["poses"]["pass"] = poses >= self.min_poses
        out["rank"]["limit"] = 6
        out["condition"]["limit"] = self.max_condition
        out["residual"]["limit"] = out["holdout"]["limit"] = self.max_residual
        out["uncertainty"]["limit"] = self.max_relative_noise
        out["stability"].update(limit=self.max_relative_change, streak=0, required=self.stable_checks)
        rank = int(np.linalg.matrix_rank(a)) if total else 0
        out["rank"].update(value=rank)
        out["rank"]["pass"] = rank == 6
        if rank < 6:
            self.reset()
            return self.finish(out)
        # Holdout is chosen by distinct pose, so copies can never sit on both sides.
        hold = np.repeat(group % self.holdout_every == self.holdout_every-1, channels)
        tensors, rel, res, held, cond = [], [], [], [], []
        for k in range(len(y)):
            q = quality(a, y[k], s[k], max_condition=1e12, max_normalized_rms=self.max_residual)
            if q["tensor"] is None or q["normalized_residual_rms"] is None:
                self.reset()
                return self.finish(out)
            tensors.append(pack(q["tensor"]))
            rel.append(np.linalg.norm(q["component_std_noise_only"])/max(np.linalg.norm(tensors[-1]), 1e-300))
            res.append(q["normalized_residual_rms"])
            cond.append(q["condition"])
            b = a[~hold]
            if hold.any() and len(b) > 6 and np.linalg.matrix_rank(b) == 6:
                m, *_ = np.linalg.lstsq(b/s[k][~hold][:, None], y[k][~hold]/s[k][~hold], rcond=None)
                # Prediction error includes the training uncertainty.
                _, sv, vh = np.linalg.svd(b/s[k][~hold][:, None], full_matrices=False)
                var = np.sum((a[hold]@(vh.T/sv))**2, axis=1)+s[k][hold]**2
                d = np.abs(a[hold]@m-y[k][hold])**2/var
                held.append(np.sqrt(np.mean(d)/(2 if np.iscomplexobj(y) else 1)))
        for key, values, limit in (("condition", cond, self.max_condition), ("residual", res, self.max_residual),
                                   ("uncertainty", rel, self.max_relative_noise)):
            out[key]["value"] = float(np.max(values))
            out[key]["pass"] = out[key]["value"] <= limit
        if len(held) == len(y):
            out["holdout"]["value"] = float(np.max(held))
            out["holdout"]["pass"] = out["holdout"]["value"] <= self.max_residual
        v = np.asarray(tensors)
        # Identifiability does not depend on more poses, so it does not hold stability back.
        others = all(c["pass"] for k, c in out.items() if k not in {"stability", "identifiability"})
        change = None
        same_axis = self._previous is not None and self._previous.shape == v.shape
        if same_axis:
            change = float(np.max(np.linalg.norm(v-self._previous, axis=1)/np.linalg.norm(v, axis=1)))
        if not same_axis or poses < self._count:
            self._streak = 0
        elif poses == self._count:
            # No new pose: the streak may be kept only if nothing changed at all.
            if change > 1e-9:
                self._streak = 0
        else:
            self._streak = self._streak+1 if change <= self.max_relative_change else 0
        if not others:
            self._streak = 0
        self._previous, self._count = v, poses
        out["stability"].update(value=change, streak=self._streak)
        out["stability"]["pass"] = bool(change is not None and change <= self.max_relative_change
                                        and self._streak >= self.stable_checks)
        return self.finish(out)

    @staticmethod
    def finish(out):
        ok = all(c["pass"] for c in out.values())
        return {"sufficient": bool(ok), "status": "SUFFICIENT" if ok else "KEEP_MEASURING", "criteria": out,
                "passed": int(sum(c["pass"] for c in out.values())), "total": len(out),
                "meaning": "numerical sufficiency of the measurement; not a probability of correct material",
                "probability_of_correct_material": None, "physical_accuracy_validated": False}

    def evaluate_spectrum(self, spectrum, probe, position_m, *, warnings=(), untested=(), identifiability=None):
        y, s = scaled_observations(spectrum)
        return self.evaluate(y, s, probe.design(position_m, spectrum.poses), spectrum.z_ohm.shape[2], warnings=warnings,
                             untested=untested, identifiability=identifiability)


def _distinct_poses(design, observations, sigma, channels, separation):
    """Group index per pose and a repeated-data flag.

    Two poses belong to one group when their field products differ by less than
    `separation` relative to the larger one, so tracker jitter at a parked probe does not
    create poses. The flag is set when two poses of a group agree far better than their
    noise allows, which independent measurements do not.
    """
    total = len(design)//channels
    blocks = design.reshape(total, -1)
    size = np.linalg.norm(blocks, axis=1)
    data = np.swapaxes((observations/sigma).reshape(len(observations), total, channels), 0, 1).reshape(total, -1)
    group = np.empty(total, int)
    leaders, repeated = [], False
    for k in range(total):
        group[k] = len(leaders)
        for g, lead in enumerate(leaders):
            if np.linalg.norm(blocks[k]-blocks[lead]) <= separation*max(size[k], size[lead]):
                group[k] = g
                break
        else:
            leaders.append(k)
        for j in np.flatnonzero(group[:k] == group[k]):
            # Scatter expected from independent noise is sqrt(2) per real component.
            if np.sqrt(np.mean(np.abs(data[k]-data[j])**2)) < 0.05:
                repeated = True
    return group, repeated


def direction_coverage(design):
    """0 to 1: how evenly the scan excites all six tensor components.

    Ratio of the geometric to the arithmetic mean of the eigenvalues of the normalised
    information matrix. 1 for an ideal isotropic scan, 0 when any direction is missing.
    """
    a = np.asarray(design, float)
    if len(a) < 6:
        return 0.0
    w = np.array([1, 1, 1, 1/np.sqrt(2), 1/np.sqrt(2), 1/np.sqrt(2)])
    b = a*w
    ev = np.linalg.eigvalsh(b.T@b)
    if ev[0] <= ev[-1]*1e-12:
        return 0.0
    return float(np.exp(np.mean(np.log(ev)))/np.mean(ev))
