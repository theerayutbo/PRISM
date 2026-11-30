"""Spatial-Tracking-MCP adapter: poses, association, coverage, pose uncertainty.

Reuses the pose schema and checks of prism.pose_join and prism.continuous_fusion. No
camera code. Spatial-Tracking-MCP returns covariance null, so uncertainty must come
from an independent, identified calibration supplied by the caller.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from .continuous_fusion import angle_deg
from .coil_models import ProbeGeometry
from .pose_join import _transform, coil_transforms
from .sufficiency import direction_coverage


@dataclass(frozen=True)
class PoseUncertainty:
    """Stated 1-sigma pose error with provenance. There is no default value."""
    position_std_m: float
    angle_std_deg: float
    validation_id: str
    method: str

    def __post_init__(self):
        for v in (self.position_std_m, self.angle_std_deg):
            if not np.isfinite(v) or v <= 0:
                raise ValueError("positive pose uncertainty required")
        if not self.validation_id or not self.method:
            raise ValueError("pose uncertainty needs a validation identity and method")

    @classmethod
    def from_records(cls, records):
        """Refuses: the tracker's own covariance is null until validated."""
        cov = {str(r.get("quality", {}).get("covariance_6x6")) for r in records}
        raise ValueError(f"tracker covariance is not validated ({sorted(cov)}); supply measured uncertainty")


def check_pose(row, *, clock_id, mode, calibration_id, layout_id, max_reprojection_px):
    """Schema, identity and quality of one pose record; returns the transform."""
    if (row.get("schema_version") != "1.0" or row.get("clock_id") != clock_id or row.get("frame_id") != "table"
            or row.get("child_frame_id") != "probe" or row.get("calibration_id") != calibration_id
            or row.get("layout_id") != layout_id or (row.get("backend") == "mock") != (mode == "mock")
            or not row.get("session_id")):
        raise ValueError("pose identity mismatch")
    t = row["timestamp_ns"]
    if type(t) is not int or not row["read_start_ns"] <= t <= row["read_end_ns"]:
        raise ValueError("invalid pose timing")
    e = row["quality"]["reprojection_rms_px"]
    if not np.isfinite(e) or not 0 <= e <= max_reprojection_px:
        raise ValueError("tracking quality rejected")
    return _transform(row["T_table_probe"])


def associate_window(window_ns, rows, *, clock_id, mode="mock", calibration_id="mock", layout_id="mock",
                     max_gap_ns=100_000_000, max_translation_m=.002, max_angle_deg=1.0, max_reprojection_px=1.5):
    """Pose for a capture window, bracketed on both sides, or an error.

    Uses the pose interpolated to the window centre between the two nearest frames
    (translation linear, rotation geodesic). Sampled motion inside the window must stay
    in budget; motion between frames is not bounded by this check.
    """
    from scipy.spatial.transform import Rotation, Slerp
    a, b = window_ns
    if type(a) is not int or type(b) is not int or a >= b:
        raise ValueError("invalid window")
    if mode != "mock":
        raise PermissionError("live timing needs prism.live_timing with a qualified envelope")
    times = [r["timestamp_ns"] for r in rows]
    if any(y <= x for x, y in zip(times, times[1:])):
        raise ValueError("pose log must be strictly increasing")
    if len({r.get("session_id") for r in rows}) != 1:
        raise ValueError("one pose session required")
    i, j = bisect_right(times, a)-1, bisect_left(times, b)
    if i < 0 or j >= len(times):
        raise ValueError("window not bracketed by poses")
    sel = rows[i:j+1]
    if any(y-x > max_gap_ns for x, y in zip(times[i:j], times[i+1:j+1])):
        raise ValueError("tracking gap too large")
    ts = [check_pose(r, clock_id=clock_id, mode=mode, calibration_id=calibration_id, layout_id=layout_id,
                     max_reprojection_px=max_reprojection_px) for r in sel]
    # Motion inside the window itself, with the bracketing frames interpolated to its edges.
    def at(t):
        k = min(max(bisect_right(times, t)-1, i), j-1)-i
        u = (t-times[i+k])/(times[i+k+1]-times[i+k])
        p, q = ts[k], ts[k+1]
        out = np.eye(4)
        out[:3, 3] = (1-u)*p[:3, 3]+u*q[:3, 3]
        out[:3, :3] = Slerp([0, 1], Rotation.from_matrix([p[:3, :3], q[:3, :3]]))(u).as_matrix()
        return out
    probe = [at(t) for t in (a, (a+b)//2, b)]
    span = max(np.linalg.norm(x[:3, 3]-y[:3, 3]) for x in probe for y in probe)
    turn = max(angle_deg(x, y) for x in probe for y in probe)
    if span > max_translation_m or turn > max_angle_deg:
        raise ValueError("motion exceeds window budget")
    return probe[1], {"bracket_ns": [times[i], times[j]], "motion_m": float(span), "motion_deg": float(turn),
                      "method": "interpolated_to_window_centre", "physical_validation_claimed": False}


def probe_from_offsets(tx, rx, T_probe_tx, T_probe_rx):
    """ProbeGeometry from measured coil offsets, checked by the v0.1 transform code."""
    coil_transforms(np.eye(4), T_probe_tx, T_probe_rx[0] if rx else T_probe_tx)
    return ProbeGeometry(tx, tuple(rx), T_probe_tx, tuple(T_probe_rx), mono=not rx)


def coverage(poses, probe, position_m):
    p = np.asarray(poses, float)
    a = probe.design(position_m, p)
    s = np.linalg.svd(a, compute_uv=False)
    rank = int(np.linalg.matrix_rank(a))
    tilt = np.degrees(np.arccos(np.clip(p[:, 2, 2], -1, 1)))
    return {"poses": len(p), "span_m": np.ptp(p[:, :3, 3], axis=0).tolist(), "max_tilt_deg": float(tilt.max()),
            "rank": rank, "condition": float(s[0]/s[-1]) if rank == 6 else None,
            "direction_coverage": direction_coverage(a)}
