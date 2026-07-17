#!/usr/bin/env python3
"""
ncore_to_openpcdet.py — NCore V4 LiDAR → OpenPCDet input format converter.

Converts NCore LiDAR frames (ray bundle: direction + distance_m + intensity)
to OpenPCDet-compatible point clouds: numpy arrays of shape [N, 4] with
columns [x, y, z, intensity].

Coordinate system:
  NCore stores LiDAR rays in sensor frame. We transform to rig frame (vehicle
  center) using the static pose from PosesComponent. The rig frame follows
  the PAI/NCore convention. Check explore_ncore.py output for x/y/z axis
  orientation — apply WAYMO_ROTATION_CORRECTION if needed to align with
  Waymo convention (x=forward, y=left, z=up).

  Waymo OpenPCDet detection range defaults:
    x: [-75.2, 75.2]m
    y: [-75.2, 75.2]m
    z: [-2.0, 4.0]m

Usage:
  from ncore_to_openpcdet import NCoreLiDARConverter
  converter = NCoreLiDARConverter(meta_path)
  for frame_idx, points in converter.iter_frames(sensor_id="lidar_top_360fov"):
      # points: np.ndarray [N, 4] = [x, y, z, intensity]  float32
      ...

  # Or dump all frames to .bin files (OpenPCDet standard)
  converter.dump_frames(output_dir, sensor_id="lidar_top_360fov")
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# ── Coordinate system correction ─────────────────────────────────────────────
# Applied AFTER rig-frame transform. Set to np.eye(3) initially — update based
# on explore_ncore.py output if NCore rig frame ≠ Waymo convention.
#
# Waymo convention: x=forward, y=left, z=up (right-handed)
# NCore rig convention: TBD — check exploration report.
#
# Common correction if NCore uses x=forward, y=RIGHT, z=up:
#   COORD_CORRECTION = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32)
#
COORD_CORRECTION: np.ndarray = np.eye(3, dtype=np.float32)  # identity — update after exploration


class NCoreLiDARConverter:
    """Converts a single NCore V4 sequence's LiDAR frames to OpenPCDet format."""

    def __init__(
        self,
        meta_path: Path | str,
        return_index: int = 0,
        min_distance_m: float = 0.1,
        max_distance_m: float = 200.0,
        coord_correction: Optional[np.ndarray] = None,
    ):
        """
        Args:
            meta_path:         Path to pai_{clip_id}.json sequence metadata file
            return_index:      Which LiDAR return to use (0 = first/strongest)
            min_distance_m:    Filter points closer than this (noise)
            max_distance_m:    Filter points farther than this (spurious long range)
            coord_correction:  3x3 rotation to apply after rig-frame transform
                               (default: global COORD_CORRECTION)
        """
        from ncore.data.v4 import SequenceComponentGroupsReader, LidarSensorComponent, PosesComponent

        self._meta_path = Path(meta_path)
        self._return_index = return_index
        self._min_dist = min_distance_m
        self._max_dist = max_distance_m
        self._coord_correction = coord_correction if coord_correction is not None else COORD_CORRECTION

        log.info(f"Loading NCore sequence: {self._meta_path}")
        self._reader = SequenceComponentGroupsReader([self._meta_path])
        log.info(f"  sequence_id: {self._reader.sequence_id}")

        # Open all LiDAR readers
        self._lidar_readers = self._reader.open_component_readers(LidarSensorComponent.Reader)
        if not self._lidar_readers:
            raise RuntimeError(f"No LiDAR components found in {meta_path}")
        log.info(f"  LiDAR sensors: {list(self._lidar_readers.keys())}")

        # Load static sensor→rig pose for each LiDAR
        # Key: (lidar_frame_id, rig_frame_id) static pose = T_rig_lidar (4x4)
        self._lidar_to_rig: dict[str, np.ndarray] = {}
        poses_readers = self._reader.open_component_readers(PosesComponent.Reader)
        for pose_name, pose_reader in poses_readers.items():
            for (src, tgt), pose in pose_reader.get_static_poses():
                # Store all static poses — we'll look up lidar→rig
                pose_key = f"{src}→{tgt}"
                log.debug(f"  Static pose: {pose_key}")
                # Try to identify LiDAR sensor → rig pose
                for sensor_id in self._lidar_readers:
                    if src == sensor_id and "rig" in tgt.lower():
                        self._lidar_to_rig[sensor_id] = pose.astype(np.float32)
                        log.info(f"  Found pose {sensor_id} → {tgt}")
                    elif tgt == sensor_id and "rig" in src.lower():
                        # Inverse: rig → lidar, invert it
                        self._lidar_to_rig[sensor_id] = np.linalg.inv(pose).astype(np.float32)
                        log.info(f"  Found pose (inverted) {src} → {sensor_id}")

        if not self._lidar_to_rig:
            log.warning("No lidar→rig static pose found — using identity (points stay in sensor frame)")
            for sensor_id in self._lidar_readers:
                self._lidar_to_rig[sensor_id] = np.eye(4, dtype=np.float32)

    @property
    def sequence_id(self) -> str:
        return self._reader.sequence_id

    def sensor_ids(self) -> list[str]:
        return list(self._lidar_readers.keys())

    def frames_count(self, sensor_id: str) -> int:
        return self._lidar_readers[sensor_id].frames_count

    def get_frame_timestamps(self, sensor_id: str) -> np.ndarray:
        """Returns [N_frames, 2] array of [start_us, end_us] timestamps."""
        return self._lidar_readers[sensor_id].frames_timestamps_us

    def get_frame(self, sensor_id: str, frame_idx: int) -> Tuple[np.ndarray, int, int]:
        """
        Read one LiDAR frame and convert to OpenPCDet format.

        Returns:
            points:    np.ndarray [N, 4] float32, columns = [x, y, z, intensity]
                       in rig frame, coord_correction applied
            ts_start:  frame start timestamp (microseconds)
            ts_end:    frame end timestamp (microseconds)
        """
        lidar_reader = self._lidar_readers[sensor_id]
        ts_array = lidar_reader.frames_timestamps_us
        ts_start = int(ts_array[frame_idx, 0])
        ts_end = int(ts_array[frame_idx, 1])

        # ── Read ray bundle ───────────────────────────────────────────────────
        # direction: [N_rays, 3] float32, unit vectors in sensor frame
        direction = lidar_reader.get_frame_ray_bundle_data(ts_end, "direction")

        # distance_m: [N_rays] float32, NaN = no return
        distance_m = lidar_reader.get_frame_ray_bundle_return_data(
            ts_end, "distance_m", return_index=self._return_index
        )

        # intensity: [N_rays] float32, in [0, 1], NaN = no return
        intensity = lidar_reader.get_frame_ray_bundle_return_data(
            ts_end, "intensity", return_index=self._return_index
        )

        # ── Filter valid returns ──────────────────────────────────────────────
        valid = (
            ~np.isnan(distance_m) &
            (distance_m >= self._min_dist) &
            (distance_m <= self._max_dist)
        )
        direction_v = direction[valid]          # [N_valid, 3]
        distance_v = distance_m[valid]          # [N_valid]
        intensity_v = intensity[valid]          # [N_valid]

        if valid.sum() == 0:
            log.warning(f"Frame {frame_idx} (ts={ts_end}): no valid returns")
            return np.zeros((0, 4), dtype=np.float32), ts_start, ts_end

        # ── Reconstruct XYZ in sensor frame ──────────────────────────────────
        xyz_sensor = direction_v * distance_v[:, np.newaxis]  # [N_valid, 3]

        # ── Transform to rig frame ────────────────────────────────────────────
        T = self._lidar_to_rig[sensor_id]  # [4, 4]
        R = T[:3, :3]  # [3, 3]
        t = T[:3, 3]   # [3]
        xyz_rig = (R @ xyz_sensor.T).T + t  # [N_valid, 3]

        # ── Apply coordinate system correction ────────────────────────────────
        if not np.allclose(self._coord_correction, np.eye(3)):
            xyz_rig = (self._coord_correction @ xyz_rig.T).T

        # ── Assemble output ───────────────────────────────────────────────────
        # Clip intensity to [0, 1] and replace any remaining NaN
        intensity_v = np.clip(np.nan_to_num(intensity_v, nan=0.0), 0.0, 1.0)

        points = np.column_stack([
            xyz_rig.astype(np.float32),
            intensity_v.astype(np.float32),
        ])  # [N_valid, 4]

        return points, ts_start, ts_end

    def iter_frames(
        self,
        sensor_id: str = "lidar_top_360fov",
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ) -> Iterator[Tuple[int, np.ndarray, int, int]]:
        """
        Iterate over all (or a range of) frames.

        Yields:
            (frame_idx, points, ts_start, ts_end)
            points: [N, 4] float32 = [x, y, z, intensity]
        """
        if sensor_id not in self._lidar_readers:
            raise ValueError(f"Unknown sensor_id: {sensor_id}. Available: {self.sensor_ids()}")

        n_frames = self.frames_count(sensor_id)
        end_frame = end_frame if end_frame is not None else n_frames

        for frame_idx in range(start_frame, min(end_frame, n_frames)):
            points, ts_start, ts_end = self.get_frame(sensor_id, frame_idx)
            yield frame_idx, points, ts_start, ts_end

    def dump_frames(
        self,
        output_dir: Path | str,
        sensor_id: str = "lidar_top_360fov",
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ) -> list[Path]:
        """
        Dump all frames as .bin files (OpenPCDet standard format).

        File naming: {frame_idx:06d}.bin
        Returns: list of output file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = []
        for frame_idx, points, ts_start, ts_end in self.iter_frames(sensor_id, start_frame, end_frame):
            out_path = output_dir / f"{frame_idx:06d}.bin"
            points.tofile(out_path)
            paths.append(out_path)
            if frame_idx % 50 == 0:
                log.info(f"  Frame {frame_idx}: {len(points)} pts → {out_path.name}")

        log.info(f"Dumped {len(paths)} frames to {output_dir}")
        return paths


if __name__ == "__main__":
    """Quick self-test on one clip."""
    import sys
    logging.basicConfig(level=logging.INFO)
    NCORE_DIR = Path("/data/ncore-v4")
    CLIP_ID = "pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6"
    meta = NCORE_DIR / CLIP_ID / f"{CLIP_ID}.json"

    if not meta.exists():
        print(f"Data not found: {meta}")
        sys.exit(1)

    conv = NCoreLiDARConverter(meta)
    frame_idx, points, ts_start, ts_end = next(
        (fi, pts, ts0, ts1) for fi, pts, ts0, ts1 in conv.iter_frames("lidar_top_360fov")
    )
    print(f"Frame 0: {len(points)} points, shape={points.shape}")
    print(f"  x: [{points[:, 0].min():.2f}, {points[:, 0].max():.2f}]")
    print(f"  y: [{points[:, 1].min():.2f}, {points[:, 1].max():.2f}]")
    print(f"  z: [{points[:, 2].min():.2f}, {points[:, 2].max():.2f}]")
    print(f"  intensity: [{points[:, 3].min():.3f}, {points[:, 3].max():.3f}]")
    print("OK")
