#!/usr/bin/env python3
"""Download NCore V4 clips from HuggingFace for fine-tuning.

Only downloads LiDAR + metadata (skips cameras) to save bandwidth.
~960 MB per clip (LiDAR ~950MB + metadata ~8MB + json ~4KB).

Usage:
    python3 download_hf_clips.py --output /data/ncore-hf --split all
    python3 download_hf_clips.py --output /data/ncore-hf --split train
    python3 download_hf_clips.py --output /data/ncore-hf --split eval
"""

import argparse
import os
import sys
from pathlib import Path

# 13 clips selected from 1,147 available (evenly spaced by UUID for geographic spread)
TRAIN_CLIPS = [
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

EVAL_CLIPS = [
    "c09d422d-19c3-43dc-9c84-107722901493",
    "d078258b-9339-425d-a040-68346ef0d5bc",
    "e59e7852-4176-4ec6-9c09-c875384ca617",
]

REPO_ID = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"

# Only download what we need for fine-tuning (no cameras)
NEEDED_SUFFIXES = [
    ".json",                           # metadata
    ".ncore4.zarr.itar",               # poses, cuboids, intrinsics
    ".ncore4-lidar_top_360fov.zarr.itar",  # LiDAR point clouds
]


def download_clip(clip_id: str, output_dir: Path, split: str):
    """Download a single clip's needed files."""
    from huggingface_hub import hf_hub_download

    pai_id = f"pai_{clip_id}"
    clip_dir = output_dir / split / pai_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    for suffix in NEEDED_SUFFIXES:
        filename = f"{pai_id}{suffix}"
        remote_path = f"clips/{clip_id}/{filename}"
        local_path = clip_dir / filename

        if local_path.exists():
            print(f"  [skip] {filename} (already exists)")
            continue

        print(f"  [download] {filename}...", end="", flush=True)
        try:
            downloaded = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=remote_path,
                local_dir=str(output_dir / "_hf_cache"),
                revision="main",
            )
            # Move to expected location
            import shutil
            shutil.move(downloaded, str(local_path))
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f" {size_mb:.1f} MB")
        except Exception as e:
            print(f" FAILED: {e}")
            return False

    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="/data/ncore-hf", help="Output directory")
    parser.add_argument("--split", default="all", choices=["all", "train", "eval"],
                        help="Which split to download")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    clips_to_download = []
    if args.split in ("all", "train"):
        clips_to_download += [(c, "train") for c in TRAIN_CLIPS]
    if args.split in ("all", "eval"):
        clips_to_download += [(c, "eval") for c in EVAL_CLIPS]

    print(f"Downloading {len(clips_to_download)} clips to {output_dir}")
    print(f"Files per clip: {NEEDED_SUFFIXES}")
    print(f"Estimated total: ~{len(clips_to_download) * 960 / 1024:.1f} GB\n")

    success = 0
    failed = 0
    for i, (clip_id, split) in enumerate(clips_to_download):
        print(f"[{i+1}/{len(clips_to_download)}] {split}/{clip_id}")
        if download_clip(clip_id, output_dir, split):
            success += 1
        else:
            failed += 1

    print(f"\nDone: {success} OK, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
