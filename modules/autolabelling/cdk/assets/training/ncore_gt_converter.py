#!/usr/bin/env python3
"""
ncore_gt_converter.py — NCore V4 CuboidsComponent → OpenPCDet evaluation format.

Converts NCore CuboidTrackObservation objects to per-frame dicts compatible
with OpenPCDet's Waymo evaluation protocol.

Class mapping (NCore → Waymo/OpenPCDet):
  automobile      → Vehicle
  heavy_truck     → Vehicle
  bus             → Vehicle
  person          → Pedestrian
  rider           → Cyclist
  animal          → (skip — not in Waymo vocabulary, document gap)
  protruding_obj  → (skip — not in Waymo vocabulary, document gap)

Rotation:
  NCore bbox3.rot = (rx, ry, rz) — XYZ Euler angles in radians
  OpenPCDet Waymo = heading angle (yaw = rz, rotation around Z)
  Ground vehicles are flat → rx ≈ ry ≈ 0, rz = heading. Safe for driving scenes.

Coordinate frame:
  NCore cuboids reference_frame_id specifies their frame (typically "rig").
  LiDAR points (from ncore_to_openpcdet.py) are in rig frame.
  → Both are consistent if reference_frame_id == "rig". Verified in explore_ncore.

Box format:
  OpenPCDet [x, y, z, dx, dy, dz, heading]
    x, y, z  = centroid (m)
    dx, dy   = length, width (m)  [NCore dim = (l, w, h)]
    dz       = height (m)
    heading  = yaw angle (rad)

Usage:
  from ncore_gt_converter import NCoreCuboidConverter
  conv = NCoreCuboidConverter(meta_path)
  frame_data = conv.get_frame_gt(lidar_ts_start, lidar_ts_end)
  # frame_data["boxes_lidar"]  [N, 7] float32
  # frame_data["names"]        [N] str array (Waymo class names)
  # frame_data["track_ids"]    [N] str array
  # frame_data["skipped"]      list of (class_id, count) for unmapped classes
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# ── Class mapping ─────────────────────────────────────────────────────────────
# NCore class_id (str) → OpenPCDet/Waymo class name
# None = skip (not in Waymo vocabulary)
NCORE_TO_WAYMO: dict[str, Optional[str]] = {
    "automobile":       "Vehicle",
    "heavy_truck":      "Vehicle",
    "bus":              "Vehicle",
    "person":           "Pedestrian",
    "rider":            "Cyclist",
    "animal":           None,          # not in Waymo — will be documented as gap
    "protruding_object": None,         # not in Waymo — will be documented as gap
}

# Reverse: OpenPCDet class name → index (for mAP computation)
WAYMO_CLASS_INDEX: dict[str, int] = {
    "Vehicle":    0,
    "Pedestrian": 1,
    "Cyclist":    2,
}


class NCoreCuboidConverter:
    """Loads all cuboid observations from a NCore V4 sequence and provides per-frame GT lookup."""

    def __init__(
        self,
        meta_path: Path | str,
        expected_reference_frame: Optional[str] = None,
    ):
        """
        Args:
            meta_path:                  Path to pai_{clip_id}.json
            expected_reference_frame:   If set, warn when observations use a different frame.
                                        Leave None to auto-detect.
        """
        from ncore.data.v4 import SequenceComponentGroupsReader, CuboidsComponent

        self._meta_path = Path(meta_path)
        log.info(f"Loading cuboids from: {self._meta_path}")

        reader = SequenceComponentGroupsReader([self._meta_path])
        self._sequence_id = reader.sequence_id

        # Load ALL observations up front (small enough — typically <20k per clip)
        cuboid_readers = reader.open_component_readers(CuboidsComponent.Reader)
        self._all_observations: list = []
        for name, cub_reader in cuboid_readers.items():
            obs = list(cub_reader.get_observations())
            self._all_observations.extend(obs)
            log.info(f"  {name}: {len(obs)} observations")

        if not self._all_observations:
            log.warning("No cuboid observations found — GT will be empty")
            return

        # Stats
        class_counts = Counter(o.class_id for o in self._all_observations)
        log.info(f"  Total: {len(self._all_observations)} observations")
        log.info(f"  Classes: {dict(class_counts)}")

        # Reference frame check
        ref_frames = set(o.reference_frame_id for o in self._all_observations)
        log.info(f"  Reference frames: {ref_frames}")

        if expected_reference_frame and ref_frames - {expected_reference_frame}:
            log.warning(
                f"Unexpected reference frames: {ref_frames - {expected_reference_frame}}. "
                f"Expected: {expected_reference_frame}"
            )

        self._ref_frames = ref_frames

        # Build timestamp → [obs] index for fast per-frame lookup
        self._ts_to_obs: dict[int, list] = {}
        for o in self._all_observations:
            self._ts_to_obs.setdefault(o.timestamp_us, []).append(o)

        log.info(f"  Unique timestamps: {len(self._ts_to_obs)}")

    @property
    def sequence_id(self) -> str:
        return self._sequence_id

    @property
    def reference_frames(self) -> set[str]:
        return self._ref_frames

    def get_frame_gt(
        self,
        ts_start_us: int,
        ts_end_us: int,
    ) -> Dict:
        """
        Return ground truth boxes for a LiDAR frame defined by [ts_start, ts_end].

        Cuboid observations whose timestamp_us falls within [ts_start, ts_end]
        are included. Observations with unmapped classes are counted but excluded
        from boxes_lidar/names.

        Returns:
            {
                "boxes_lidar":  np.ndarray [N, 7] float32 [x, y, z, dx, dy, dz, heading]
                "names":        np.ndarray [N] str — Waymo class names
                "class_indices":np.ndarray [N] int — WAYMO_CLASS_INDEX values
                "track_ids":    np.ndarray [N] str
                "skipped":      dict {class_id: count} — unmapped classes
            }
        """
        # Find all observations in this frame's time window
        frame_obs = [
            o for o in self._all_observations
            if ts_start_us <= o.timestamp_us <= ts_end_us
        ]

        if not frame_obs:
            return _empty_frame_gt()

        boxes: list[list[float]] = []
        names: list[str] = []
        track_ids: list[str] = []
        skipped: Counter = Counter()

        for o in frame_obs:
            waymo_class = NCORE_TO_WAYMO.get(o.class_id)
            if waymo_class is None:
                skipped[o.class_id] += 1
                continue

            # Centroid in reference frame
            x, y, z = o.bbox3.centroid
            # Dimensions: NCore (l, w, h) → OpenPCDet (dx, dy, dz) = (length, width, height)
            l, w, h = o.bbox3.dim
            # Rotation: XYZ Euler → yaw (rz)
            _rx, _ry, rz = o.bbox3.rot
            heading = float(rz)

            boxes.append([x, y, z, l, w, h, heading])
            names.append(waymo_class)
            track_ids.append(o.track_id)

        if not boxes:
            return _empty_frame_gt()

        boxes_arr = np.array(boxes, dtype=np.float32)  # [N, 7]
        names_arr = np.array(names, dtype=object)
        class_indices = np.array(
            [WAYMO_CLASS_INDEX[n] for n in names], dtype=np.int32
        )
        track_ids_arr = np.array(track_ids, dtype=object)

        return {
            "boxes_lidar":   boxes_arr,
            "names":         names_arr,
            "class_indices": class_indices,
            "track_ids":     track_ids_arr,
            "skipped":       dict(skipped),
            "n_total_obs":   len(frame_obs),
        }

    def get_all_frames_gt(
        self,
        frame_timestamps: np.ndarray,  # [N_frames, 2] uint64
    ) -> List[Dict]:
        """
        Batch convert all frames given their timestamp pairs.

        Args:
            frame_timestamps: [N_frames, 2] array of [start_us, end_us] from
                              lidar_reader.frames_timestamps_us

        Returns:
            List of per-frame GT dicts (same format as get_frame_gt)
        """
        results = []
        total_skipped: Counter = Counter()

        for i in range(len(frame_timestamps)):
            ts_start = int(frame_timestamps[i, 0])
            ts_end = int(frame_timestamps[i, 1])
            gt = self.get_frame_gt(ts_start, ts_end)
            results.append(gt)
            total_skipped.update(gt.get("skipped", {}))

        if total_skipped:
            log.info(f"Unmapped class observations skipped: {dict(total_skipped)}")

        return results

    def class_distribution(self) -> Dict[str, int]:
        """Return full class distribution for this clip."""
        return dict(Counter(o.class_id for o in self._all_observations))

    def mapped_class_distribution(self) -> Dict[str, int]:
        """Return Waymo-mapped class distribution."""
        mapped = Counter()
        for o in self._all_observations:
            wc = NCORE_TO_WAYMO.get(o.class_id)
            if wc:
                mapped[wc] += 1
        return dict(mapped)


def _empty_frame_gt() -> Dict:
    return {
        "boxes_lidar":   np.zeros((0, 7), dtype=np.float32),
        "names":         np.array([], dtype=object),
        "class_indices": np.array([], dtype=np.int32),
        "track_ids":     np.array([], dtype=object),
        "skipped":       {},
        "n_total_obs":   0,
    }


if __name__ == "__main__":
    """Quick self-test."""
    import sys
    logging.basicConfig(level=logging.INFO)
    NCORE_DIR = Path("/data/ncore-v4")
    CLIP_ID = "pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6"
    meta = NCORE_DIR / CLIP_ID / f"{CLIP_ID}.json"

    if not meta.exists():
        print(f"Data not found: {meta}")
        sys.exit(1)

    conv = NCoreCuboidConverter(meta)
    print(f"Class distribution: {conv.class_distribution()}")
    print(f"Mapped: {conv.mapped_class_distribution()}")

    # Test one frame using time range from first LiDAR frame
    from ncore.data.v4 import SequenceComponentGroupsReader, LidarSensorComponent
    reader = SequenceComponentGroupsReader([meta])
    lidar_readers = reader.open_component_readers(LidarSensorComponent.Reader)
    lidar_reader = next(iter(lidar_readers.values()))
    ts_array = lidar_reader.frames_timestamps_us

    for i in range(min(5, lidar_reader.frames_count)):
        gt = conv.get_frame_gt(int(ts_array[i, 0]), int(ts_array[i, 1]))
        print(f"Frame {i}: {len(gt['boxes_lidar'])} boxes, skipped={gt['skipped']}")
    print("OK")
