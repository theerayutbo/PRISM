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
    "poses": "at least min_poses accepted poses",
    "rank": "design matrix has rank 6",
    "condition": "noise-weighted condition number within max_condition",
    "residual": "normalised fit residual within max_residual at every axis point",
    "holdout": "poses left out of the fit are predicted within max_residual",
    "uncertainty": "median stated noise-only uncertainty within max_relative_noise",
    "stability": "tensor change within max_relative_change for stable_checks consecutive updates",
    "coverage": "field-direction coverage within min_coverage",
    "signal": "no unresolved signal warning (saturation, distortion, leakage, clock)",
}


@dataclass
class SufficiencyGate:
    min_poses: int = 12
    max_condition: float = 200.0
    max_residual: float = 2.0
    max_relative_noise: float = 0.10
    max_relative_change: float = 0.05
    stable_checks: int = 3
    min_coverage: float = 0.35
    holdout_every: int = 4
    _previous: np.ndarray | None = field(default=None, repr=False)
    _streak: int = 0
    _count: int = 0

    def __post_init__(self):
        if self.min_poses < 7 or self.stable_checks < 1 or self.holdout_every < 2:
            raise ValueError("invalid sample requirements")
        for v in (self.max_condition, self.max_residual, self.max_relative_noise, self.max_relative_change):
            if not np.isfinite(v) or v <= 0:
                raise ValueError("positive thresholds required")
        if not 0 <= self.min_coverage <= 1:
            raise ValueError("coverage must be within 0 to 1")

    def evaluate(self, observations, sigma, design, channels, *, warnings=()):
        """observations, sigma: (A, P*C) calibrated y = design @ m, real or complex.

        Holdout uses every `holdout_every`-th pose, fixed by order of arrival.
        """
        y, s = np.asarray(observations), np.asarray(sigma, float)
        a = np.asarray(design, float)
        poses = len(a)//channels
        out = {k: {"pass": False, "value": None, "limit": None, "meaning": v} for k, v in CRITERIA.items()}
        out["poses"].update(value=poses, limit=self.min_poses)
        out["signal"].update(value=sorted(set(warnings)), limit=[])
        out["signal"]["pass"] = not warnings
        cov = direction_coverage(a)
        out["coverage"].update(value=cov, limit=self.min_coverage)
        out["coverage"]["pass"] = cov >= self.min_coverage
        out["poses"]["pass"] = poses >= self.min_poses
        out["rank"]["limit"] = 6
        out["condition"]["limit"] = self.max_condition
        out["residual"]["limit"] = out["holdout"]["limit"] = self.max_residual
        out["uncertainty"]["limit"] = self.max_relative_noise
        out["stability"]["limit"] = self.max_relative_change
        rank = int(np.linalg.matrix_rank(a)) if len(a) else 0
        out["rank"].update(value=rank)
        out["rank"]["pass"] = rank == 6
        if rank < 6:
            self._streak = 0
            return self._finish(out)
        pose_of = np.repeat(np.arange(poses), channels)
        hold = pose_of % self.holdout_every == self.holdout_every-1
        tensors, rel, res, held, cond = [], [], [], [], []
        for k in range(len(y)):
            q = quality(a, y[k], s[k], max_condition=1e12, max_normalized_rms=self.max_residual)
            if q["tensor"] is None:
                self._streak = 0
                return self._finish(out)
            tensors.append(q["tensor"])
            rel.append(np.linalg.norm(q["component_std_noise_only"])/max(np.linalg.norm(pack(q["tensor"])), 1e-300))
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
        worst = lambda v: float(np.max(v)) if len(v) and all(x is not None for x in v) else None   # noqa: E731
        out["condition"].update(value=worst(cond))
        out["condition"]["pass"] = worst(cond) is not None and worst(cond) <= self.max_condition
        out["residual"].update(value=worst(res))
        out["residual"]["pass"] = worst(res) is not None and worst(res) <= self.max_residual
        out["holdout"].update(value=worst(held))
        out["holdout"]["pass"] = len(held) == len(y) and worst(held) <= self.max_residual
        out["uncertainty"].update(value=float(np.median(rel)))
        out["uncertainty"]["pass"] = float(np.median(rel)) <= self.max_relative_noise
        v = np.concatenate([np.atleast_1d(pack(t)) for t in tensors])
        change = None
        if self._previous is not None and self._previous.shape == v.shape and poses > self._count:
            change = float(np.linalg.norm(v-self._previous)/np.linalg.norm(v))
            self._streak = self._streak+1 if change <= self.max_relative_change else 0
        elif self._previous is not None and poses == self._count:
            change = 0.0        # same data again never counts as a new stable check
        self._previous, self._count = v, poses
        out["stability"].update(value=change, streak=self._streak, required=self.stable_checks)
        out["stability"]["pass"] = self._streak >= self.stable_checks
        return self._finish(out)

    @staticmethod
    def _finish(out):
        ok = all(c["pass"] for c in out.values())
        return {"sufficient": bool(ok), "status": "SUFFICIENT" if ok else "KEEP_MEASURING", "criteria": out,
                "passed": int(sum(c["pass"] for c in out.values())), "total": len(out),
                "meaning": "numerical sufficiency of the measurement; not a probability of correct material",
                "probability_of_correct_material": None, "physical_accuracy_validated": False}

    def evaluate_spectrum(self, spectrum, probe, position_m, *, warnings=()):
        y, s = scaled_observations(spectrum)
        return self.evaluate(y, s, probe.design(position_m, spectrum.poses), spectrum.z_ohm.shape[2], warnings=warnings)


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
