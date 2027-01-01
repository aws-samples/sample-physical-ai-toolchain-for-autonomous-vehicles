#!/usr/bin/env python3
"""ncore_gt_converter.py — NCore (V4) CuboidsComponent GT observations -> OpenPCDet boxes per lidar frame.

A track gives at most one box per frame, so the GT has no duplicates. bbox3 rot is XYZ Euler (rad), and an object on
the ground has rx ≈ ry ≈ 0, so the OpenPCDet heading is rz.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional

import numpy as np

log = logging.getLogger(__name__)

# NCore class_id -> CLASS_NAMES of centerpoint_pai_finetune_v3.yaml. None = not used for training
NCORE_TO_NUSCENES: Dict[str, Optional[str]] = {
    "automobile": "car",
    "car": "car",
    "heavy_truck": "truck",
    "truck": "truck",
    "bus": "bus",
    "trailer": "trailer",
    "other_vehicle": "construction_vehicle",
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "motorcycle",
    "motorcycle": "motorcycle",  # no rider in nuScenes: nearest is motorcycle
    "bicycle": "bicycle",
    "animal": None,  # not in nuScenes
    "protruding_object": None,  # not in nuScenes
}

# The evaluation classes (run_eval.py)
BENCH_CLASSES = ["Vehicle", "Pedestrian", "Cyclist"]
NUSCENES_TO_BENCH: Dict[str, int] = {
    "car": 0,
    "truck": 0,
    "construction_vehicle": 0,
    "bus": 0,
    "trailer": 0,
    "barrier": -1,
    "motorcycle": 2,
    "bicycle": 2,
    "pedestrian": 1,
    "traffic_cone": -1,
}

# |rx| or |ry| at or above this counts as not level, where heading = rz does not hold
TILT_WARN_RAD = 0.1


def wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def merge_class_map(
    override: Optional[Mapping[str, Optional[str]]], *, model_classes: Iterable[str]
) -> Dict[str, Optional[str]]:
    """TRAIN_CLASS_MAP ({"<NCore class_id>": "<model class>" | null}) on top of NCORE_TO_NUSCENES."""
    m = dict(NCORE_TO_NUSCENES)
    if override is None:
        return m
    if not isinstance(override, dict):
        raise ValueError(f"TRAIN_CLASS_MAP must be a JSON object, got {type(override).__name__}")
    allowed = set(model_classes)
    for k, v in override.items():
        if not isinstance(k, str) or not k:
            raise ValueError("TRAIN_CLASS_MAP: keys are NCore class_id strings")
        if v is not None and v not in allowed:
            raise ValueError(f"TRAIN_CLASS_MAP: '{k}' -> '{v}' is not a model class ({', '.join(sorted(allowed))})")
        m[k] = v
    return m


def box_of(obs) -> List[float]:
    """CuboidTrackObservation -> [x, y, z, dx, dy, dz, heading]"""
    x, y, z = (float(v) for v in obs.bbox3.centroid)
    dx, dy, dz = (float(v) for v in obs.bbox3.dim)
    _rx, _ry, rz = (float(v) for v in obs.bbox3.rot)
    return [x, y, z, dx, dy, dz, wrap_angle(rz)]


def frame_gt(
    observations: Iterable,
    ts_start_us: int,
    ts_end_us: int,
    *,
    class_map: Mapping[str, Optional[str]],
    target_frame_id: Optional[str] = None,
    transform: Optional[Callable] = None,
) -> Dict:
    """The GT of one frame: per track, the observation in [ts_start, ts_end] nearest to ts_end.

    transform(obs, target, ts_end) moves a box of another frame or time to target_frame_id, and a box that it cannot
    move is dropped. Without transform, a box of another frame stays as it is. Both count in frame_mismatch."""
    best: Dict[str, object] = {}
    n_total = 0
    for o in observations:
        if not ts_start_us <= int(o.timestamp_us) <= ts_end_us:
            continue
        n_total += 1
        prev = best.get(o.track_id)
        if prev is None or abs(int(o.timestamp_us) - ts_end_us) < abs(int(prev.timestamp_us) - ts_end_us):
            best[o.track_id] = o
    boxes, names, classes, tids = [], [], [], []
    skipped: Counter = Counter()
    mismatch = tilted = 0
    for tid in sorted(best):
        o = best[tid]
        name = class_map.get(o.class_id)
        if name is None:
            skipped[o.class_id] += 1
            continue
        if target_frame_id is not None and (
            o.reference_frame_id != target_frame_id or int(o.reference_frame_timestamp_us) != ts_end_us
        ):
            if transform is not None:
                try:
                    o = transform(o, target_frame_id, ts_end_us)
                except (KeyError, ValueError, AssertionError, IndexError):
                    # A box in another frame must not become ground truth
                    mismatch += 1
                    continue
            elif o.reference_frame_id != target_frame_id:
                mismatch += 1  # no pose graph: use it as the same frame (and count it)
        rx, ry = float(o.bbox3.rot[0]), float(o.bbox3.rot[1])
        if abs(rx) >= TILT_WARN_RAD or abs(ry) >= TILT_WARN_RAD:
            tilted += 1
        boxes.append(box_of(o))
        names.append(name)
        classes.append(o.class_id)
        tids.append(o.track_id)
    return {
        "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 7),
        "names": np.array(names, dtype=object),
        "ncore_classes": np.array(classes, dtype=object),
        "track_ids": np.array(tids, dtype=object),
        "skipped": dict(skipped),
        "frame_mismatch": mismatch,
        "tilted": tilted,
        "n_total_obs": n_total,
    }


def ncore_transform(pose_graph) -> Optional[Callable]:
    """NCore CuboidTrackObservation.transform (through world). None without a pose graph"""
    if pose_graph is None:
        return None

    def _t(o, target, ts):
        return o.transform(target, int(ts), pose_graph)

    return _t


class NCoreCuboidConverter:
    """The GT per frame of one sequence. With observations given, it does not read NCore (for tests)."""

    def __init__(
        self,
        meta_path: Path | str | None = None,
        *,
        observations: Optional[list] = None,
        pose_graph=None,
        stores: Optional[list] = None,
        group: Optional[str] = None,
    ) -> None:
        if observations is None:
            from ncore.data.v4 import CuboidsComponent, SequenceComponentGroupsReader

            paths = stores or [
                p for p in SequenceComponentGroupsReader.expand_component_group_paths([Path(meta_path)]) if p.exists()
            ]
            reader = SequenceComponentGroupsReader(paths)
            readers = reader.open_component_readers(CuboidsComponent.Reader)
            # Never train on the auto-label results as GT
            names = [group] if group else [n for n in readers if n != "autolabel"]
            observations = [o for n in names for o in readers[n].get_observations()]
            self.groups = names
        else:
            self.groups = ["<given>"]
        self.observations = list(observations)
        self.pose_graph = pose_graph
        if not self.observations:
            log.warning("no cuboid observations found: the ground truth is empty")
        self.reference_frames = sorted({o.reference_frame_id for o in self.observations})

    def class_distribution(self) -> Dict[str, int]:
        return dict(Counter(o.class_id for o in self.observations))

    def get_frame_gt(
        self,
        ts_start_us: int,
        ts_end_us: int,
        *,
        class_map: Mapping[str, Optional[str]],
        target_frame_id: Optional[str] = None,
    ) -> Dict:
        return frame_gt(
            self.observations,
            ts_start_us,
            ts_end_us,
            class_map=class_map,
            target_frame_id=target_frame_id,
            transform=ncore_transform(self.pose_graph),
        )
