#!/usr/bin/env python3
"""ncore_to_openpcdet.py — NCore (V4) lidar frames -> OpenPCDet point clouds ([N, 4] float32 = x y z intensity).

By default the points come from NCoreInput of autolabel_infer.py, so training and inference see the same coordinates
and preprocessing. --points-mode rays uses the static lidar -> rig pose, with no motion compensation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# Identity: the NCore rig is x forward, y left, z up, as OpenPCDet.
COORD_CORRECTION: np.ndarray = np.eye(3, dtype=np.float32)
POINTS_MODES = ("motion-compensated", "rays")


def rays_to_points(
    direction: np.ndarray,
    distance_m: np.ndarray,
    intensity: np.ndarray,
    T_sensor_to_rig: Optional[np.ndarray] = None,
    *,
    min_distance_m: float = 0.1,
    max_distance_m: float = 200.0,
    coord_correction: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Ray bundle (unit directions in sensor coordinates, distances with NaN = no return) -> [M, 4] points.
    Drops the rays with no return or a distance out of [min, max]."""
    direction = np.asarray(direction, dtype=np.float64).reshape(-1, 3)
    distance_m = np.asarray(distance_m, dtype=np.float64).reshape(-1)
    intensity = np.asarray(intensity, dtype=np.float64).reshape(-1)
    if not (len(direction) == len(distance_m) == len(intensity)):
        raise ValueError(f"ray bundle length mismatch: {len(direction)} / {len(distance_m)} / {len(intensity)}")
    valid = np.isfinite(distance_m) & (distance_m >= min_distance_m) & (distance_m <= max_distance_m)
    if not valid.any():
        return np.zeros((0, 4), dtype=np.float32)
    xyz = direction[valid] * distance_m[valid, None]
    if T_sensor_to_rig is not None:
        T = np.asarray(T_sensor_to_rig, dtype=np.float64)
        xyz = xyz @ T[:3, :3].T + T[:3, 3]
    cc = COORD_CORRECTION if coord_correction is None else coord_correction
    if not np.allclose(cc, np.eye(3)):
        xyz = xyz @ np.asarray(cc, dtype=np.float64).T
    inten = np.clip(np.nan_to_num(intensity[valid], nan=0.0), 0.0, 1.0)
    return np.column_stack([xyz, inten]).astype(np.float32)


def filter_points(points: np.ndarray) -> np.ndarray:
    """[N, >=4] -> [M, 4] float32 with finite coordinates and intensity in [0, 1]."""
    p = np.asarray(points, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] < 4:
        raise ValueError(f"expected an (N, >=4) array, got {p.shape}")
    p = p[np.all(np.isfinite(p[:, :3]), axis=1), :4].copy()
    p[:, 3] = np.clip(np.nan_to_num(p[:, 3], nan=0.0), 0.0, 1.0)
    return p


def to_training_points(points: np.ndarray) -> np.ndarray:
    """[N, 4] -> [N, 5]. Column 5, the sweep time offset, is 0 for a single sweep, as in autolabel_infer.infer."""
    p = filter_points(points)
    return np.hstack([p, np.zeros((len(p), 1), dtype=np.float32)])


class NCoreLiDARConverter:
    """The lidar frames of one NCore (V4) sequence as OpenPCDet point clouds.
    A test source replaces the NCore reader: it needs frames(step, max) and sensor.frames_timestamps_us."""

    def __init__(
        self,
        meta_path: Path | str | None = None,
        lidar_id: str = "lidar_top_360fov",
        *,
        mode: str = "motion-compensated",
        intensity_scale: float = 1.0,
        source=None,
        min_distance_m: float = 0.1,
        max_distance_m: float = 200.0,
    ) -> None:
        if mode not in POINTS_MODES:
            raise ValueError(f"mode must be one of {POINTS_MODES}")
        self.mode = mode
        self.min_distance_m, self.max_distance_m = min_distance_m, max_distance_m
        if source is None:
            import autolabel_infer  # needs the ncore and OpenPCDet venv

            source = autolabel_infer.NCoreInput(
                Path(meta_path), lidar_id, motion_comp=(mode == "motion-compensated"), intensity_scale=intensity_scale
            )
        self.source = source
        self.lidar_id = getattr(source, "lidar_id", lidar_id)
        self.sequence_id = getattr(source, "sequence_id", None)
        self.ref_frame = getattr(source, "ref_frame", "rig")

    @property
    def pose_graph(self):
        loader = getattr(self.source, "loader", None)
        return getattr(loader, "pose_graph", None)

    def frames_count(self) -> int:
        return int(self.source.sensor.frames_count)

    def frame_interval(self, frame_idx: int) -> Tuple[int, int]:
        ts = self.source.sensor.frames_timestamps_us
        return int(ts[frame_idx, 0]), int(ts[frame_idx, 1])

    def _ray_frame(self, frame_idx: int) -> np.ndarray:
        s = self.source.sensor
        direction = s.get_frame_ray_bundle_direction(frame_idx)
        distance = s.get_frame_ray_bundle_return_distance_m(frame_idx)
        inten = s.get_frame_ray_bundle_return_intensity(frame_idx)
        T = None
        if self.ref_frame != self.lidar_id and self.pose_graph is not None:
            T = self.pose_graph.evaluate_poses(
                self.lidar_id, self.ref_frame, np.array(self.frame_interval(frame_idx)[1], dtype=np.uint64)
            )
        return rays_to_points(
            direction, distance, inten, T, min_distance_m=self.min_distance_m, max_distance_m=self.max_distance_m
        )

    def iter_frames(
        self, frame_step: int = 1, max_frames: Optional[int] = None
    ) -> Iterator[Tuple[int, np.ndarray, int, int, str]]:
        """(frame_idx, points [N, 4], ts_start_us, ts_end_us, reference_frame_id). source skips unreadable frames."""
        if self.mode == "rays":
            n = self.frames_count()
            idx = list(range(0, n, frame_step))[:max_frames] if max_frames else list(range(0, n, frame_step))
            for i in idx:
                t0, t1 = self.frame_interval(i)
                yield i, self._ray_frame(i), t0, t1, self.ref_frame
            return
        for i, ts_end, ref, pts, _Tw in self.source.frames(frame_step, max_frames):
            t0, t1 = self.frame_interval(i)
            yield i, filter_points(pts), t0, max(t1, int(ts_end)), ref

    def dump_frames(self, output_dir: Path | str, frame_step: int = 1, max_frames: Optional[int] = None) -> list[Path]:
        """Writes each frame to {frame_idx:06d}.bin (4 float32 columns, the OpenPCDet / KITTI format)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, pts, _t0, _t1, _ref in self.iter_frames(frame_step, max_frames):
            p = out / f"{i:06d}.bin"
            pts.astype(np.float32).tofile(p)
            paths.append(p)
        log.info("dumped %d frames to %s", len(paths), out)
        return paths
