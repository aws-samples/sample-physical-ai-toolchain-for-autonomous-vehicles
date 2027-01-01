"""wsm_scene.py: the maths that puts a PhysicalAI-AV NCore clip on the times and poses of the WSM inputs (RDS-HQ).

Only numpy and scripts/annotation/overlay.py (no ncore, no GPU), so unit tests cover it. The RDS-HQ world is the rig
pose of frame 0, the cameras keep the NCore axes, and the map gets no transform estimation (docs/design/cosmos3.md D6).
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "annotation"))  # the same layout as scripts/
import overlay  # noqa: E402

FPS = 30
WSM_FRAMES = 297  # frames of a camera control video (one Transfer-Auto chunk)
POSES = WSM_FRAMES + 1  # the last LiDAR sweep also needs its end pose
LIDAR_EVERY = 3  # LiDAR at 10 Hz = one sweep every 3 frames
LIDAR_SWEEPS = WSM_FRAMES // LIDAR_EVERY
CLIP_SECONDS = 20  # the length of a PhysicalAI-AV clip
MAX_START_S = int(CLIP_SECONDS - POSES / FPS)  # the cap of NCORE_START_S (POSES times fit in the clip)
REF_CAMERA = "camera_front_wide_120fov"  # the time origin (the same rule as run_transfer.sh MULTIVIEW=1)
# Estimates: the trajectory offset cap, and how far clip times may lie outside the USDZ trajectory
# (docs/design/cosmos3.md). 0.5 m is also the local-frame tolerance of bin/usdz-graft-map.py.
MAP_ALIGN_MAX_M = 0.5
TIME_TOL_US = 50_000
FTHETA_COEFFS = 6  # the polynomial coefficients of the RDS-HQ ftheta_intrinsic
# Keyed by the overlay.NCORE_TO_LABEL display names. RDS-HQ asks to leave out static road props.
DROPPED = ("barrier", "traffic_cone")
RDS_CLASS = {
    "Car": "Car",
    "Truck": "Truck",
    "Bus": "Truck",
    "Pedestrian": "Pedestrian",
    "Cyclist": "Cyclist",
    "Animal": "Others",
    "Misc": "Others",
}


class AlignError(ValueError):
    """The map cannot be put at frame 0. report: the map-alignment.json content so far."""

    def __init__(self, msg: str, report: Optional[dict] = None):
        super().__init__(msg)
        self.report = report or {}


# --- Poses ------------------------------------------------------------------------------------------------------
def relative_to_first(poses: np.ndarray) -> np.ndarray:
    """(N, 4, 4) poses relative to the first ([0] = identity)."""
    p = np.asarray(poses, dtype=np.float64)
    return np.linalg.inv(p[0]) @ p


def camera_to_frame0(rig0_world: np.ndarray, camera_world: np.ndarray) -> np.ndarray:
    """Camera -> world poses (N, 4, 4) -> camera -> rig of frame 0."""
    return np.linalg.inv(np.asarray(rig0_world, dtype=np.float64)) @ np.asarray(camera_world, dtype=np.float64)


def _quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def _rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, f: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:  # the shorter arc
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + f * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - f) * th) * q0 + math.sin(f * th) * q1) / math.sin(th)


def interp_pose(times_us: Sequence[int], poses: np.ndarray, t_us: int) -> np.ndarray:
    """Linear position, slerp rotation. Outside the range, the end pose: the caller checks the range."""
    ts = np.asarray(times_us, dtype=np.int64)
    p = np.asarray(poses, dtype=np.float64)
    if t_us <= ts[0]:
        return p[0].copy()
    if t_us >= ts[-1]:
        return p[-1].copy()
    j = int(np.searchsorted(ts, t_us, side="right")) - 1
    f = (t_us - ts[j]) / (ts[j + 1] - ts[j])
    out = np.eye(4)
    out[:3, :3] = _rot(_slerp(_quat(p[j, :3, :3]), _quat(p[j + 1, :3, :3]), f))
    out[:3, 3] = p[j, :3, 3] + f * (p[j + 1, :3, 3] - p[j, :3, 3])
    return out


# --- Cameras ------------------------------------------------------------------------------------------------------
def pack_ftheta(
    principal_point: Sequence[float],
    resolution: Sequence[int],
    poly: Sequence[float],
    is_bw_poly: bool,
    linear_cde: Optional[Sequence[float]] = None,
) -> list[float]:
    """NCore f-theta -> RDS-HQ ftheta_intrinsic [cx, cy, w, h, p0..p5, is_bw_poly(, c, d, e)].
    Lowest order first, padded with 0. A longer polynomial raises: it is never cut."""
    p = [float(v) for v in poly]
    if len(p) > FTHETA_COEFFS:
        raise ValueError(f"f-theta polynomial with {len(p)} coefficients; RDS-HQ takes up to {FTHETA_COEFFS}")
    out = [
        float(principal_point[0]),
        float(principal_point[1]),
        float(resolution[0]),
        float(resolution[1]),
        *p,
        *[0.0] * (FTHETA_COEFFS - len(p)),
        1.0 if is_bw_poly else 0.0,
    ]
    if linear_cde is not None:
        cde = [float(v) for v in linear_cde]
        if len(cde) != 3:
            raise ValueError(f"linear_cde has {len(cde)} values, expected 3 (c, d, e)")
        out += cde
    return out


# --- Objects ------------------------------------------------------------------------------------------------------
def rds_class(label: str) -> Optional[str]:
    """NCore class_id -> RDS-HQ class, or None (no object) for a DROPPED prop or an unknown class."""
    if label in DROPPED:
        return None
    return RDS_CLASS.get(overlay.NCORE_TO_LABEL.get(label, ""))


def class_summary(labels: Sequence[str]) -> dict:
    """The counts per RDS-HQ class, dropped prop and unmapped class (summary.json)."""
    counts, dropped, unmapped = Counter(), Counter(), Counter()
    for label in labels:
        c = rds_class(label)
        if c:
            counts[c] += 1
        elif label in DROPPED:
            dropped[label] += 1
        else:
            unmapped[label] += 1
    return {
        "counts": dict(sorted(counts.items())),
        "dropped": dict(sorted(dropped.items())),
        "unmapped": dict(sorted(unmapped.items())),
    }


def _wrap(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def interpolate_track(
    times_us: Sequence[int], boxes: Sequence[Sequence[float]], grid_us: Sequence[int]
) -> list[tuple[int, list[float]]]:
    """One track -> [(frame index, box)] for the grid_us frames inside its observed span. Yaw takes the shorter arc.
    For a repeated time, the first observation wins."""
    order = np.argsort(np.asarray(times_us, dtype=np.int64), kind="stable")
    t = np.asarray(times_us, dtype=np.int64)[order]
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, b = t[keep], b[keep]
    out = []
    for i, g in enumerate(grid_us):
        if g < t[0] or g > t[-1]:
            continue
        j = int(np.searchsorted(t, g, side="right")) - 1
        if t[j] == g:
            out.append((i, b[j].tolist()))
            continue
        f = (g - t[j]) / (t[j + 1] - t[j])
        box = b[j] + f * (b[j + 1] - b[j])
        box[6] = _wrap(b[j, 6] + f * _wrap(b[j + 1, 6] - b[j, 6]))
        out.append((i, box.tolist()))
    return out


# --- Map alignment (no estimation) -------------------------------------------------------------------------------
def _stats(v: np.ndarray) -> dict:
    return {"max": float(v.max()), "mean": float(v.mean())}


def anchor(
    clip_times_us: Sequence[int],
    clip_rig_world: np.ndarray,
    map_times_us: Sequence[int],
    map_rig_world: np.ndarray,
    max_m: float = MAP_ALIGN_MAX_M,
    tol_us: int = TIME_TOL_US,
) -> dict:
    """The transform from NVIDIA's USDZ world (the map) to frame 0 of the clip, and its check (map-alignment.json).

    Raises AlignError if the ego trajectories, each relative to its own frame 0, differ by more than max_m, or if the
    clip times lie outside the USDZ trajectory (± tol_us). Some maps carry recording times: a map that starts after the
    whole clip window counts from its first pose."""
    ct = np.asarray(clip_times_us, dtype=np.int64)
    mt = np.asarray(map_times_us, dtype=np.int64)
    report = {"max_m": max_m, "time_tol_us": tol_us, "t0_us": int(ct[0]), "frames": int(ct.size)}
    if mt.size < 2 or np.any(np.diff(mt) <= 0):
        raise AlignError("the USDZ rig trajectory needs two or more poses with increasing timestamps", report)
    report["map_time_range_us"] = [int(mt[0]), int(mt[-1])]
    report["map_time_offset_us"] = int(mt[0]) if ct[-1] < mt[0] else 0
    mt = mt - report["map_time_offset_us"]
    for what, t in (("starts", ct[0]), ("ends", ct[-1])):
        if not mt[0] - tol_us <= t <= mt[-1] + tol_us:
            raise AlignError(
                f"the clip window {what} at {int(t)} us, outside the USDZ rig trajectory "
                f"[{int(mt[0])}, {int(mt[-1])}] us (minus the map's first time {report['map_time_offset_us']} us): "
                "another drive or another time base",
                report,
            )
    clip = np.asarray(clip_rig_world, dtype=np.float64)
    usdz = np.stack([interp_pose(mt, map_rig_world, int(t)) for t in ct])
    res = np.linalg.norm(relative_to_first(clip)[:, :3, 3] - relative_to_first(usdz)[:, :3, 3], axis=1)
    report.update(
        world_to_frame0=np.linalg.inv(usdz[0]).tolist(),
        anchor_residual_m=_stats(res),
        identity_residual_m=_stats(np.linalg.norm(clip[:, :3, 3] - usdz[:, :3, 3], axis=1)),
    )
    if res.max() > max_m:
        raise AlignError(
            f"the two ego trajectories differ by up to {res.max():.2f} m (MAP_ALIGN_MAX_M={max_m:g}): "
            "another drive, time base or scale",
            report,
        )
    return report
