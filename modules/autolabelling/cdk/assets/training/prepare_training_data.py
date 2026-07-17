#!/usr/bin/env python3
"""
prepare_training_data.py — Convert NCore V4 clips to OpenPCDet training format.

Converts downloaded HuggingFace NCore clips to the KITTI-style directory
layout that OpenPCDet expects for training:

    /data/finetune/
    ├── velodyne/           # [frame_id].bin  (N×5 float32: x,y,z,intensity,timestamp)
    ├── label/              # [frame_id].txt  (KITTI-style text labels)
    ├── ImageSets/
    │   ├── train.txt       # frame IDs for training
    │   └── val.txt         # frame IDs for validation
    └── gt_database/        # populated by OpenPCDet create_infos (GT-Aug)

Frame ID convention: {clip_short}_{frame_idx:06d}
  e.g., 000da9de_000042 for clip 000da9de..., frame 42

Reuses NCoreLiDARConverter and NCoreCuboidConverter from Phase 1.

Usage:
    python3 prepare_training_data.py --input /data/ncore-hf --output /data/finetune
    python3 prepare_training_data.py --input /data/ncore-hf --output /data/finetune --dry-run
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

# Monkey-patch numpy for OpenPCDet compatibility
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# Add source dir to path for NCore converters
sys.path.insert(0, str(Path(__file__).parent))
from ncore_to_openpcdet import NCoreLiDARConverter
from ncore_gt_converter import NCoreCuboidConverter, WAYMO_CLASS_INDEX


# ── OpenPCDet class names (must match fine-tune config) ──────────────────────
# We use CenterPoint NuScenes 10-class names for compatibility with pre-trained weights
NUSCENES_CLASS_NAMES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
    'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone',
]

# NCore → NuScenes class mapping
NCORE_TO_NUSCENES = {
    'automobile':       'car',
    'heavy_truck':      'truck',
    'bus':              'bus',
    'person':           'pedestrian',
    'rider':            'motorcycle',   # closest NuScenes equivalent
    'animal':           None,           # not in NuScenes
    'protruding_object': None,          # not in NuScenes
}


def clip_short_id(clip_dir_name: str) -> str:
    """Extract 8-char short ID from a clip directory name.
    
    pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb → 000da9de
    """
    name = clip_dir_name
    if name.startswith("pai_"):
        name = name[4:]
    return name.split("-")[0]


def write_custom_label(
    label_path: Path,
    boxes: np.ndarray,
    ncore_classes: list[str],
) -> int:
    """
    Write one frame's GT labels in OpenPCDet CustomDataset format.
    
    Format per line: x y z dx dy dz heading class_name
    (class name is LAST — matches CustomDataset.get_label())
    
    Returns: number of valid labels written
    """
    count = 0
    with open(label_path, 'w') as f:
        for i in range(len(ncore_classes)):
            if i >= len(boxes):
                break
            ncore_class = ncore_classes[i]
            nuscenes_class = NCORE_TO_NUSCENES.get(ncore_class)
            if nuscenes_class is None:
                continue
            
            x, y, z, dx, dy, dz, heading = boxes[i]
            # Format: x y z dx dy dz heading class_name
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {dx:.4f} {dy:.4f} {dz:.4f} {heading:.4f} {nuscenes_class}\n")
            count += 1
    
    return count


def process_clip(
    clip_dir: Path,
    points_dir: Path,
    labels_dir: Path,
    split: str,
    frame_ids: list[str],
    stats: dict,
    dry_run: bool = False,
) -> list[str]:
    """
    Process one NCore clip: extract LiDAR frames and GT labels.
    
    Returns: list of frame IDs generated
    """
    meta_path = None
    for f in clip_dir.iterdir():
        if f.suffix == '.json' and f.stem.startswith('pai_'):
            meta_path = f
            break
    
    if meta_path is None:
        log.warning(f"  No metadata JSON found in {clip_dir}")
        return []
    
    clip_id = clip_dir.name
    short_id = clip_short_id(clip_id)
    log.info(f"  Processing {clip_id} (short: {short_id})")
    
    # Initialize converters
    try:
        lidar_conv = NCoreLiDARConverter(meta_path)
        cuboid_conv = NCoreCuboidConverter(meta_path)
    except Exception as e:
        log.error(f"  Failed to load clip: {e}")
        return []
    
    sensor_id = "lidar_top_360fov"
    if sensor_id not in lidar_conv.sensor_ids():
        log.warning(f"  No {sensor_id} sensor found")
        return []
    
    n_frames = lidar_conv.frames_count(sensor_id)
    log.info(f"  {n_frames} LiDAR frames, {len(cuboid_conv._all_observations)} cuboid observations")
    
    new_frame_ids = []
    class_counts = Counter()
    
    for frame_idx, points, ts_start, ts_end in lidar_conv.iter_frames(sensor_id):
        frame_id = f"{short_id}_{frame_idx:06d}"
        
        # Get GT for this frame
        gt = cuboid_conv.get_frame_gt(ts_start, ts_end)
        gt_boxes = gt["boxes_lidar"]
        
        # Extract NCore class names for label mapping
        # We need the raw NCore class names, not the Waymo-mapped ones
        # Rebuild from the cuboid observations in the time window
        frame_obs = [
            o for o in cuboid_conv._all_observations
            if ts_start <= o.timestamp_us <= ts_end
        ]
        ncore_classes = [o.class_id for o in frame_obs if o.class_id in NCORE_TO_NUSCENES and NCORE_TO_NUSCENES[o.class_id] is not None]
        
        if not dry_run:
            # Add timestamp column (zeros for single-frame)
            # NuScenes CenterPoint expects [x, y, z, intensity, timestamp]
            timestamps = np.zeros((points.shape[0], 1), dtype=np.float32)
            points_5 = np.hstack([points, timestamps])  # [N, 5]
            
            # Write LiDAR .npy (CustomDataset format)
            npy_path = points_dir / f"{frame_id}.npy"
            np.save(npy_path, points_5)
            
            # Write GT labels (x y z dx dy dz heading class_name)
            txt_path = labels_dir / f"{frame_id}.txt"
            n_labels = write_custom_label(txt_path, gt_boxes, ncore_classes)
        else:
            n_labels = sum(1 for c in ncore_classes if NCORE_TO_NUSCENES.get(c))
        
        new_frame_ids.append(frame_id)
        
        # Track class distribution
        for c in ncore_classes:
            nc = NCORE_TO_NUSCENES.get(c)
            if nc:
                class_counts[nc] += 1
        
        if frame_idx % 50 == 0:
            log.info(f"    frame {frame_idx}/{n_frames}: {len(points)} pts, {n_labels} labels")
    
    stats[clip_id] = {
        "split": split,
        "n_frames": len(new_frame_ids),
        "class_counts": dict(class_counts),
    }
    
    log.info(f"  Done: {len(new_frame_ids)} frames, classes: {dict(class_counts)}")
    return new_frame_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="/data/ncore-hf", help="NCore HF clips directory")
    parser.add_argument("--output", default="/data/finetune", help="OpenPCDet training data output")
    parser.add_argument("--dry-run", action="store_true", help="Scan clips without writing files")
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    # Discover clips
    train_dir = input_dir / "train"
    eval_dir = input_dir / "eval"
    
    train_clips = sorted(train_dir.iterdir()) if train_dir.exists() else []
    eval_clips = sorted(eval_dir.iterdir()) if eval_dir.exists() else []
    
    train_clips = [d for d in train_clips if d.is_dir()]
    eval_clips = [d for d in eval_clips if d.is_dir()]
    
    log.info(f"Train clips: {len(train_clips)}")
    log.info(f"Eval clips: {len(eval_clips)}")
    
    if not train_clips and not eval_clips:
        log.error(f"No clips found in {input_dir}/train/ or {input_dir}/eval/")
        sys.exit(1)
    
    # Create output directories (matching OpenPCDet CustomDataset layout)
    points_dir = output_dir / "points"       # .npy files (CustomDataset.get_lidar)
    labels_dir = output_dir / "labels"       # .txt files (CustomDataset.get_label)
    imagesets_dir = output_dir / "ImageSets"
    
    if not args.dry_run:
        points_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        imagesets_dir.mkdir(parents=True, exist_ok=True)
    
    # Process all clips
    train_frame_ids = []
    eval_frame_ids = []
    stats = {}
    
    log.info("\n=== Processing TRAIN clips ===")
    for clip_dir in train_clips:
        ids = process_clip(clip_dir, points_dir, labels_dir, "train", train_frame_ids, stats, args.dry_run)
        train_frame_ids.extend(ids)
    
    log.info("\n=== Processing EVAL clips ===")
    for clip_dir in eval_clips:
        ids = process_clip(clip_dir, points_dir, labels_dir, "eval", eval_frame_ids, stats, args.dry_run)
        eval_frame_ids.extend(ids)
    
    # Write ImageSets
    if not args.dry_run:
        with open(imagesets_dir / "train.txt", 'w') as f:
            for fid in train_frame_ids:
                f.write(f"{fid}\n")
        
        with open(imagesets_dir / "val.txt", 'w') as f:
            for fid in eval_frame_ids:
                f.write(f"{fid}\n")
    
    # Summary
    log.info("\n" + "=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info(f"Train frames: {len(train_frame_ids)}")
    log.info(f"Eval frames:  {len(eval_frame_ids)}")
    log.info(f"Total frames: {len(train_frame_ids) + len(eval_frame_ids)}")
    
    total_classes = Counter()
    for clip_id, s in stats.items():
        for cls, cnt in s["class_counts"].items():
            total_classes[cls] += cnt
    
    log.info(f"\nClass distribution (train + eval):")
    for cls, cnt in total_classes.most_common():
        log.info(f"  {cls}: {cnt}")
    
    if not args.dry_run:
        log.info(f"\nOutput: {output_dir}")
        log.info(f"  points/: {len(list(points_dir.glob('*.npy')))} files")
        log.info(f"  labels/: {len(list(labels_dir.glob('*.txt')))} files")
        log.info(f"  ImageSets/train.txt: {len(train_frame_ids)} entries")
        log.info(f"  ImageSets/val.txt:   {len(eval_frame_ids)} entries")
    
    # Write stats JSON
    import json
    stats_path = output_dir / "preparation_stats.json" if not args.dry_run else Path("/dev/null")
    if not args.dry_run:
        with open(stats_path, 'w') as f:
            json.dump({
                "train_frames": len(train_frame_ids),
                "eval_frames": len(eval_frame_ids),
                "total_frames": len(train_frame_ids) + len(eval_frame_ids),
                "class_distribution": dict(total_classes),
                "per_clip": stats,
            }, f, indent=2)
        log.info(f"\nStats: {stats_path}")
    
    log.info("\nDone!")


if __name__ == "__main__":
    main()
