"""cuboid_tracks.py: CenterPoint 3D detections -> tracks in the NCore CuboidsComponent format (numpy only).

No GPU, OpenPCDet or ncore, so unit tests cover it. It tracks in world (ego motion removed) when the input has it, else
in the point-cloud frame. The output boxes stay in the detection frame (docs/autolabel.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from params import CENTERPOINT_CLASSES, check_class_map  # noqa: F401  (params.py owns both)

# Model class -> NCore class_id, in the PhysicalAI-AV ground-truth names. None = no output (no matching class).
# CLASS_MAP='{"barrier":"barrier"}' overrides it at run time (not a -c gate).
DEFAULT_CLASS_MAP: Dict[str, Optional[str]] = {
    "car": "automobile",
    "truck": "heavy_truck",
    "construction_vehicle": "heavy_truck",
    "bus": "bus",
    "trailer": "heavy_truck",
    "motorcycle": "rider",
    "bicycle": "rider",
    "pedestrian": "person",
    "barrier": None,
    "traffic_cone": None,
}

# Match distance cap [m], from NUSCENE_CLS_VELOCITY_ERROR of the CenterPoint nuScenes tracker (1 to 4 m for the
# classes it lacks). Another label gets 2 m.
DEFAULT_MAX_DIST: Dict[str, float] = {
    "car": 4.0,
    "truck": 4.0,
    "construction_vehicle": 4.0,
    "bus": 5.5,
    "trailer": 3.0,
    "motorcycle": 13.0,
    "bicycle": 3.0,
    "pedestrian": 1.0,
    "barrier": 1.0,
    "traffic_cone": 1.0,
}


def wrap_angle(a: float) -> float:
    """Normalise to [-pi, pi)."""
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def merge_class_map(override: Optional[Dict[str, Optional[str]]]) -> Dict[str, Optional[str]]:
    m = dict(DEFAULT_CLASS_MAP)
    if override is not None:
        m.update(check_class_map(override))
    return m


@dataclass
class Detection:
    """One detection: box [x,y,z,dx,dy,dz,yaw] in the detection frame (reference_frame_id)."""

    box: np.ndarray  # (7,) float
    velocity: np.ndarray  # (2,) float, m/s, xy in the detection frame
    score: float
    label: str  # a name in CENTERPOINT_CLASSES
    track_center: np.ndarray  # (2,) xy in the tracking frame (world or the detection frame)
    track_velocity: np.ndarray  # (2,) velocity in the same frame
    track_id: Optional[str] = None


@dataclass
class _Track:
    track_id: str
    label: str
    center: np.ndarray
    velocity: np.ndarray
    last_ts_us: int
    misses: int = 0


@dataclass
class GreedyTracker:
    """CenterPoint-style greedy tracker. Call step() in time order."""

    max_dist: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MAX_DIST))
    max_misses: int = 3  # end a track after more than this many frames in a row without a match
    id_prefix: str = "al"
    _tracks: List[_Track] = field(default_factory=list)
    _next_id: int = 0
    _last_ts_us: Optional[int] = None

    def _new_id(self) -> str:
        self._next_id += 1
        return f"{self.id_prefix}-{self._next_id:06d}"

    def step(self, timestamp_us: int, dets: Sequence[Detection]) -> None:
        """Sets the track_id of each detection in place."""
        if self._last_ts_us is not None and timestamp_us <= self._last_ts_us:
            raise ValueError(f"frames must be strictly increasing in time ({timestamp_us} <= {self._last_ts_us})")
        self._last_ts_us = timestamp_us

        n, m = len(dets), len(self._tracks)
        cost = np.full((n, m), np.inf)
        if n and m:
            # Only same-class pairs within max_dist of the predicted centre can match
            dt = np.array([(timestamp_us - t.last_ts_us) * 1e-6 for t in self._tracks])
            pred = (
                np.stack([t.center for t in self._tracks]) + np.stack([t.velocity for t in self._tracks]) * dt[:, None]
            )
            centers = np.stack([d.track_center for d in dets])
            dist = np.linalg.norm(centers[:, None, :] - pred[None, :, :], axis=2)
            same = np.array([d.label for d in dets])[:, None] == np.array([t.label for t in self._tracks])[None, :]
            limit = np.array([self.max_dist.get(d.label, 2.0) for d in dets])[:, None]
            ok = same & (dist <= limit)
            cost[ok] = dist[ok]

        matched_det, matched_trk = set(), set()
        if n and m:
            # Nearest pairs first. A tie goes in index order, so the result is deterministic.
            for flat in np.argsort(cost, axis=None, kind="stable"):
                i, j = divmod(int(flat), m)
                if not np.isfinite(cost[i, j]):
                    break
                if i in matched_det or j in matched_trk:
                    continue
                matched_det.add(i)
                matched_trk.add(j)
                t = self._tracks[j]
                d = dets[i]
                d.track_id = t.track_id
                t.center = d.track_center.copy()
                t.velocity = d.track_velocity.copy()
                t.last_ts_us = timestamp_us
                t.misses = 0

        survivors = []
        for j, t in enumerate(self._tracks):
            if j not in matched_trk:
                t.misses += 1
                if t.misses > self.max_misses:
                    continue
            survivors.append(t)
        for i, d in enumerate(dets):
            if i in matched_det:
                continue
            d.track_id = self._new_id()
            survivors.append(_Track(d.track_id, d.label, d.track_center.copy(), d.track_velocity.copy(), timestamp_us))
        self._tracks = survivors


def to_observation(
    det: Detection, class_id: str, timestamp_us: int, reference_frame_id: str, source_version: str
) -> dict:
    """The NCore CuboidTrackObservation.to_dict() shape, which CuboidsComponent.Writer.store_observations accepts."""
    x, y, z, dx, dy, dz, yaw = (float(v) for v in det.box[:7])
    return {
        "track_id": det.track_id,
        "class_id": class_id,
        "timestamp_us": int(timestamp_us),
        "reference_frame_id": reference_frame_id,
        "reference_frame_timestamp_us": int(timestamp_us),
        "bbox3": {
            "centroid": [round(x, 4), round(y, 4), round(z, 4)],
            "dim": [round(dx, 4), round(dy, 4), round(dz, 4)],  # (length, width, height)
            "rot": [0.0, 0.0, round(wrap_angle(yaw), 6)],  # XYZ Euler: yaw only (CenterPoint gives no roll/pitch)
        },
        "source": "AUTOLABEL",
        "source_version": source_version,
    }


def build_outputs(
    frames: Iterable[tuple], class_map: Dict[str, Optional[str]], source_version: str, min_track_len: int = 1
) -> tuple[list, list]:
    """Tracked (timestamp_us, reference_frame_id, [Detection]) frames -> (observations, tracks).
    Leaves out a track with fewer than min_track_len observations."""
    frames = list(frames)
    counts: Dict[str, int] = {}
    for _, _, dets in frames:
        for d in dets:
            counts[d.track_id] = counts.get(d.track_id, 0) + 1

    observations: list = []
    summary: Dict[str, dict] = {}
    for ts, ref, dets in frames:
        for d in dets:
            cid = class_map.get(d.label)
            if cid is None or counts[d.track_id] < min_track_len:
                continue
            observations.append(to_observation(d, cid, ts, ref, source_version))
            s = summary.setdefault(
                d.track_id,
                {
                    "track_id": d.track_id,
                    "class_id": cid,
                    "model_class": d.label,
                    "n_observations": 0,
                    "first_timestamp_us": ts,
                    "last_timestamp_us": ts,
                    "score_sum": 0.0,
                    "max_score": 0.0,
                },
            )
            s["n_observations"] += 1
            s["last_timestamp_us"] = ts
            s["score_sum"] += d.score
            s["max_score"] = max(s["max_score"], d.score)
    tracks = []
    for s in summary.values():
        s["mean_score"] = round(s.pop("score_sum") / s["n_observations"], 4)
        s["max_score"] = round(s["max_score"], 4)
        tracks.append(s)
    return observations, tracks


def to_tracking_frame(box: np.ndarray, vel: np.ndarray, T_ref_world: Optional[np.ndarray]) -> tuple:
    """Centre xy and velocity xy in the tracking frame (world, if T_ref_world is given)."""
    c = np.asarray(box[:3], dtype=np.float64)
    v = np.array([vel[0], vel[1], 0.0], dtype=np.float64)
    if T_ref_world is None:
        return c[:2].copy(), v[:2].copy()
    R, t = T_ref_world[:3, :3], T_ref_world[:3, 3]
    return (R @ c + t)[:2], (R @ v)[:2]
