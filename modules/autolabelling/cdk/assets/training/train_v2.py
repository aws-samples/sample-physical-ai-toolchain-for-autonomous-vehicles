#!/usr/bin/env python3
"""
train_v2.py — Orchestrate v2 training: download 50 more clips, prepare data, train.

Steps:
  1. Download 50 new HF clips (LiDAR + metadata only)
  2. Convert all clips (v1 + v2) to OpenPCDet format
  3. Generate pickle infos + GT database
  4. Train CenterPoint with class-balanced sampling + cosine LR

Usage:
    source ~/.benchmark_env
    python3 /data/src/train_v2.py download   # Step 1: download clips
    python3 /data/src/train_v2.py prepare    # Step 2-3: convert + generate infos
    python3 /data/src/train_v2.py train      # Step 4: launch training
    python3 /data/src/train_v2.py all        # All steps
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("/data/results/train_v2.log"),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
HF_DIR = Path("/data/ncore-hf")
V2_DATA_DIR = Path("/data/finetune_v2")
RESULTS_DIR = Path("/data/results")
CONFIG_DIR = Path("/data/configs")

# ── V1 clips (already downloaded) ────────────────────────────────────────────
V1_TRAIN = [
    "000da9de-0ee5-465a-9a2d-e7e91d3016bb",
    "12fe4acd-5446-48d3-8dc9-1dac3ff53f34",
    "24f8801c-803b-4e97-a3dd-e6f847f630b5",
    "3764254a-8653-437b-9ad7-667778d0524a",
    "47d0bd9f-109e-4e66-a02c-454f1e4d90cb",
    "5ddcbf67-ce69-44a2-984b-16f73511ab0b",
    "7073ffc7-2602-409b-ac69-fbac0dfed3f1",
    "86a4633d-31f3-4920-9e6a-8227c98293bb",
    "9856961c-c19f-4089-823f-640f7365b6b2",
    "ac73935a-548f-402f-8a6b-16688261b219",
]
V1_EVAL = [
    "c09d422d-19c3-43dc-9c84-107722901493",
    "d078258b-9339-425d-a040-68346ef0d5bc",
    "e59e7852-4176-4ec6-9c09-c875384ca617",
]

# ── V2 new clips (50, evenly spaced from 1,134 available) ────────────────────
V2_NEW_TRAIN = [
    "004c2001-5fc3-43b1-a4d8-bfb0bbb9fdc6",
    "04f43fae-9703-4eb8-874c-d54f47e59ef6",
    "09c56476-2fb3-4967-8fc2-21db0b36e337",
    "0eab7f93-5c52-4086-abd7-b81ce7773a65",
    "14867810-15e8-4cf1-9972-932c966a2683",
    "17dbaae5-6e01-4054-b41d-c439c4ca57a1",
    "1bb33976-0ff9-4a22-9571-5cb417e3fbd2",
    "21d5fe7d-6c55-484d-8c02-57db94d79dfc",
    "263ea4d9-ce41-4dd5-a131-98ac213100cb",
    "2b323e38-eeff-4912-882d-dbe23f1daa9a",
    "2f2ad13f-359b-460b-acab-f4a904840cee",
    "35b8bb0d-5a50-48c6-8eab-7e7fda35e61b",
    "3a317a72-17f3-443a-a37d-7fc9325de9f9",
    "3ee9ef12-7f95-4c47-8775-9bbcb9cecb91",
    "421310f1-9c7e-46c4-999c-49f92ddb30b2",
    "46f96f24-5241-4285-8eb9-bf2b0ddce254",
    "4d46383e-a74b-46ce-a190-ffecd403c856",
    "54cf0fff-d09e-4008-9f44-e4b02fabb329",
    "5aafb2bc-4359-4766-bfb1-472ad83cfa73",
    "5e6ed201-68fa-44ce-9b10-cd8ab98816b6",
    "62c1dc23-fb1d-4f22-b851-91e81c7b38a8",
    "66e95864-06af-4309-b43c-39ff2a38c18a",
    "6baca2c8-6f97-454a-a7ae-233d5de1441c",
    "72eee9cc-5fbe-4247-b673-01770ea83d66",
    "7787db11-65a6-4987-854b-93a9c87ea630",
    "7e2a9ab7-1645-497f-a240-d85e86d88b6e",
    "834e5b2c-6e3c-4e5b-b294-b21737d3de40",
    "89fa8089-955e-4296-9199-620ba4d42e46",
    "8ed2115a-42fd-4502-9791-e526e4fc7ca4",
    "936202ba-6970-43ed-aaec-5cbff5f2349f",
    "98006e5e-4d02-4c37-ac10-fa4a6d24ffc4",
    "9ca45d58-2c17-4fb8-b090-8c5ccfbe1ef9",
    "a26ce3e5-929c-49a0-8fa8-6b2c33db6a0d",
    "a76ac24f-866d-4bdd-be23-86fe43cccdd0",
    "ac961dae-31c7-44d2-bc92-50bf37cf280a",
    "b2a04d54-4726-484d-ae53-2658d77db684",
    "b7ed5f7b-329d-477a-a353-dac1b81bba16",
    "bc8e5100-6fa4-498f-a59e-d425d965f0e9",
    "c20456f9-fff0-494c-8913-630a59f1b28d",
    "c5b14e4d-83ff-4ae1-935b-1a6a3104866e",
    "cab02a48-e228-43ff-a7f2-d5255a1620fa",
    "cecab6bf-31a2-49c5-abe7-2b2052fe35e2",
    "d2f50714-e803-42a0-a90e-8f31f92bac00",
    "d77ad69f-f7ab-4b88-858c-aad27b345b8b",
    "dc401449-4b7b-42da-86a1-76b903e2290d",
    "e23955e2-c601-4138-8b5d-3e54d6535330",
    "ebbdaad0-69e0-4b14-a6b2-d961f5cf8b55",
    "f361d358-6ee2-4f18-a679-7294b81bdeb2",
    "fab8d998-1091-4c54-9bd0-1c8a9a09fb8e",
    "ffb837a5-aa5b-4b7c-a60e-f80fa27cb0ad",
]

REPO_ID = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"
NEEDED_SUFFIXES = [
    ".json",
    ".ncore4.zarr.itar",
    ".ncore4-lidar_top_360fov.zarr.itar",
]


def step_download(clips: list[str], split: str = "train"):
    """Download clips from HuggingFace."""
    from huggingface_hub import hf_hub_download

    log.info(f"Downloading {len(clips)} clips ({split})")
    success = 0
    failed = []

    for i, clip_id in enumerate(clips):
        pai_id = f"pai_{clip_id}"
        clip_dir = HF_DIR / split / pai_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        all_present = all((clip_dir / f"{pai_id}{s}").exists() for s in NEEDED_SUFFIXES)
        if all_present:
            log.info(f"  [{i+1}/{len(clips)}] {clip_id[:8]} — already exists, skip")
            success += 1
            continue

        log.info(f"  [{i+1}/{len(clips)}] {clip_id[:8]} — downloading...")
        ok = True
        for suffix in NEEDED_SUFFIXES:
            filename = f"{pai_id}{suffix}"
            local_path = clip_dir / filename
            if local_path.exists():
                continue
            remote_path = f"clips/{clip_id}/{filename}"
            try:
                downloaded = hf_hub_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    filename=remote_path,
                    local_dir=str(HF_DIR / "_hf_cache"),
                    revision="main",
                )
                shutil.move(downloaded, str(local_path))
                size_mb = local_path.stat().st_size / (1024 * 1024)
                log.info(f"    {suffix}: {size_mb:.0f} MB")
            except Exception as e:
                log.error(f"    {suffix}: FAILED — {e}")
                ok = False

        if ok:
            success += 1
        else:
            failed.append(clip_id)

    log.info(f"Download: {success} OK, {len(failed)} failed")
    if failed:
        log.warning(f"Failed clips: {failed}")
    return failed


def step_prepare():
    """Convert all downloaded clips to OpenPCDet format."""
    sys.path.insert(0, "/data/src")
    from ncore_to_openpcdet import NCoreLiDARConverter
    from ncore_gt_converter import NCoreCuboidConverter

    # NuScenes class mapping
    NCORE_TO_NUSCENES = {
        "automobile": "car", "car": "car",
        "heavy_truck": "truck", "truck": "truck",
        "bus": "bus",
        "trailer": "trailer",
        "other_vehicle": "construction_vehicle",
        "person": "pedestrian", "pedestrian": "pedestrian",
        "rider": "motorcycle",
        "motorcycle": "motorcycle",
        "bicycle": "bicycle",
    }
    NUSCENES_CLASS_TO_IDX = {
        "car": 0, "truck": 1, "construction_vehicle": 2, "bus": 3, "trailer": 4,
        "barrier": 5, "motorcycle": 6, "bicycle": 7, "pedestrian": 8, "traffic_cone": 9,
    }

    points_dir = V2_DATA_DIR / "points"
    labels_dir = V2_DATA_DIR / "labels"
    imagesets_dir = V2_DATA_DIR / "ImageSets"
    for d in [points_dir, labels_dir, imagesets_dir]:
        d.mkdir(parents=True, exist_ok=True)

    train_ids = []
    val_ids = []
    class_counts = {}

    # Process all clips
    for split in ["train", "eval"]:
        split_dir = HF_DIR / split
        if not split_dir.exists():
            continue

        clip_dirs = sorted(split_dir.iterdir())
        log.info(f"Processing {len(clip_dirs)} {split} clips")

        for clip_dir in clip_dirs:
            if not clip_dir.is_dir() or clip_dir.name.startswith("_"):
                continue

            json_files = list(clip_dir.glob("*.json"))
            if not json_files:
                log.warning(f"  Skip {clip_dir.name}: no JSON")
                continue

            short_id = clip_dir.name.split("_")[1][:8]
            json_path = json_files[0]

            try:
                lidar_conv = NCoreLiDARConverter(json_path)
                cuboid_conv = NCoreCuboidConverter(json_path)
            except Exception as e:
                log.warning(f"  Skip {short_id}: {e}")
                continue

            sensor_id = "lidar_top_360fov"
            if sensor_id not in lidar_conv.sensor_ids():
                log.warning(f"  Skip {short_id}: no lidar_top_360fov")
                continue

            n_frames = lidar_conv.frames_count(sensor_id)
            frame_count = 0

            for frame_idx, points, ts_start, ts_end in lidar_conv.iter_frames(sensor_id):
                frame_id = f"{short_id}_{frame_idx:06d}"
                gt = cuboid_conv.get_frame_gt(ts_start, ts_end)
                gt_boxes = gt["boxes_lidar"]  # [M, 7]
                gt_names = gt["names"]        # [M] str

                # Convert names to NuScenes format + build label lines
                lines = []
                for box_idx, name in enumerate(gt_names):
                    # Map Waymo-style name back to NuScenes
                    if name == "Vehicle":
                        nuscenes_name = "car"
                    elif name == "Pedestrian":
                        nuscenes_name = "pedestrian"
                    elif name == "Cyclist":
                        nuscenes_name = "motorcycle"
                    elif name == "Truck":
                        nuscenes_name = "truck"
                    elif name == "Bus":
                        nuscenes_name = "bus"
                    else:
                        continue

                    cls_idx = NUSCENES_CLASS_TO_IDX[nuscenes_name]
                    box = gt_boxes[box_idx]
                    # x y z dx dy dz heading vx vy class_idx
                    line = f"{box[0]:.4f} {box[1]:.4f} {box[2]:.4f} {box[3]:.4f} {box[4]:.4f} {box[5]:.4f} {box[6]:.4f} 0.0 0.0 {cls_idx}"
                    lines.append(line)
                    class_counts[nuscenes_name] = class_counts.get(nuscenes_name, 0) + 1

                # Save points (5-feature)
                timestamps = np.zeros((points.shape[0], 1), dtype=np.float32)
                points_5 = np.hstack([points, timestamps]).astype(np.float32)
                np.save(str(points_dir / f"{frame_id}.npy"), points_5)

                # Save labels
                with open(labels_dir / f"{frame_id}.txt", "w") as f:
                    f.write("\n".join(lines) + "\n" if lines else "")

                if split == "train":
                    train_ids.append(frame_id)
                else:
                    val_ids.append(frame_id)
                frame_count += 1

            log.info(f"  {short_id}: {frame_count} frames, {len(gt_names)} obj last frame")

    # Write ImageSets
    with open(imagesets_dir / "train.txt", "w") as f:
        f.write("\n".join(train_ids) + "\n")
    with open(imagesets_dir / "val.txt", "w") as f:
        f.write("\n".join(val_ids) + "\n")

    log.info(f"\nData prepared: {len(train_ids)} train + {len(val_ids)} val frames")
    log.info(f"Class distribution: {json.dumps(class_counts, indent=2)}")

    # Save stats
    with open(V2_DATA_DIR / "data_stats.json", "w") as f:
        json.dump({
            "train_frames": len(train_ids),
            "val_frames": len(val_ids),
            "class_counts": class_counts,
        }, f, indent=2)

    return len(train_ids), len(val_ids)


def step_create_infos():
    """Generate pickle infos and GT database."""
    log.info("Generating infos + GT database...")
    # list args (shell=False); fully static command (sys.executable + internal paths), no shell
    # and no external input (ARCC BSC1).
    subprocess.run([  # nosec B603  # list args, static command  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        sys.executable, "/data/src/create_infos.py",
        "--data-path", str(V2_DATA_DIR),
        "--save-path", str(V2_DATA_DIR),
    ], check=True)


def step_write_config():
    """Write v2 training config with cosine LR + class-balanced sampling."""
    # Read v1 config as base
    with open(CONFIG_DIR / "centerpoint_pai_finetune.yaml") as f:
        v1_config = f.read()

    # Key changes for v2:
    # 1. Point to v2 data dir
    # 2. Cosine LR scheduler
    # 3. Class-balanced GT sampling (oversample pedestrian, cyclist)
    v2_config = v1_config.replace(
        "DATA_PATH: '/data/finetune'",
        "DATA_PATH: '/data/finetune_v2'"
    )

    # Replace LR scheduler with cosine annealing
    v2_config = v2_config.replace(
        "LR: 0.001",
        "LR: 0.003"
    )

    # Increase pedestrian/cyclist sampling rate (class-balanced)
    # This is done by adjusting sample_groups in the GT sampling config
    # We'll override the sample_groups to oversample minority classes
    v2_config = v2_config.replace(
        "sample_groups: ['car:2', 'truck:3', 'construction_vehicle:7', 'bus:4', 'trailer:6', 'barrier:2', 'motorcycle:6', 'bicycle:6', 'pedestrian:2', 'traffic_cone:2']",
        "sample_groups: ['car:2', 'truck:4', 'construction_vehicle:7', 'bus:5', 'trailer:6', 'barrier:2', 'motorcycle:8', 'bicycle:8', 'pedestrian:6', 'traffic_cone:2']"
    )

    # Add cosine LR schedule
    if "LR_WARMUP" not in v2_config:
        v2_config = v2_config.replace(
            "GRAD_NORM_CLIP: 35",
            "GRAD_NORM_CLIP: 35\n        LR_WARMUP: True\n        WARMUP_EPOCH: 1\n        LR_DECAY: cosine"
        )

    out_path = CONFIG_DIR / "centerpoint_pai_finetune_v2.yaml"
    with open(out_path, "w") as f:
        f.write(v2_config)

    log.info(f"V2 config written to {out_path}")
    return out_path


def step_train(config_path: Path):
    """Launch training."""
    log.info("Launching v2 training...")
    cmd = [
        sys.executable, "/data/openpcdet/tools/train.py",
        "--cfg_file", str(config_path),
        "--batch_size", "4",
        "--epochs", "30",
        "--extra_tag", "pai_finetune_v2",
        "--pretrained_model", "/data/weights/centerpoint_nuscenes.pth",
    ]
    log.info(f"Command: {' '.join(cmd)}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"

    # list args (shell=False); fully static command (sys.executable + internal paths), env is
    # os.environ plus a constant. No shell, no external input (ARCC BSC1).
    proc = subprocess.Popen(  # nosec B603  # list args, static command  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        cwd="/data/openpcdet/tools",
        text=True,
    )

    log_path = RESULTS_DIR / "training_v2.log"
    with open(log_path, "w") as log_file:
        for line in proc.stdout:
            sys.stdout.write(line)
            log_file.write(line)
            log_file.flush()

    proc.wait()
    log.info(f"Training finished with code {proc.returncode}")
    log.info(f"Training log: {log_path}")
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["download", "prepare", "train", "all"])
    args = parser.parse_args()

    V2_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.step in ("download", "all"):
        log.info("=" * 60)
        log.info("STEP 1: Download 50 new clips from HuggingFace")
        log.info("=" * 60)
        failed = step_download(V2_NEW_TRAIN, split="train")
        # Also ensure v1 clips are present
        step_download(V1_TRAIN, split="train")
        step_download(V1_EVAL, split="eval")
        if failed:
            log.warning(f"{len(failed)} clips failed — continuing with what we have")

    if args.step in ("prepare", "all"):
        log.info("=" * 60)
        log.info("STEP 2: Convert to OpenPCDet format")
        log.info("=" * 60)
        n_train, n_val = step_prepare()
        log.info(f"Prepared {n_train} train + {n_val} val frames")

        log.info("=" * 60)
        log.info("STEP 3: Generate pickle infos + GT database")
        log.info("=" * 60)
        step_create_infos()

    if args.step in ("train", "all"):
        log.info("=" * 60)
        log.info("STEP 4: Write v2 config")
        log.info("=" * 60)
        config_path = step_write_config()

        log.info("=" * 60)
        log.info("STEP 5: Train CenterPoint v2")
        log.info("=" * 60)
        step_train(config_path)


if __name__ == "__main__":
    main()
