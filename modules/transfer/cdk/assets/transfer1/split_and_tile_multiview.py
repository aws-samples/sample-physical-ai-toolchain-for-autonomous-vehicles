#!/usr/bin/env python3
"""
split_and_tile_multiview.py — Split concatenated multiview video into 6 views + composite tile
==============================================================================================

Cosmos Transfer 1 multiview inference outputs a single MP4 with 6 views concatenated
sequentially (front -> front_left -> front_right -> rear -> rear_left -> rear_right),
each with N frames at WxH resolution.

This script:
1. Splits into 6 individual MP4 files (one per camera view)
2. Creates a 3x2 tiled composite video showing all 6 views simultaneously

Layout (3 columns x 2 rows):
    +----------+----------+----------+
    |  front_L |  front   | front_R  |
    +----------+----------+----------+
    |  rear_L  |  rear    |  rear_R  |
    +----------+----------+----------+

Usage:
    python3 split_and_tile_multiview.py <input.mp4> [--output-dir <dir>] [--fps 24] [--prefix <name>]
"""
import argparse
import json
import os
import subprocess
import sys

# View order as output by Cosmos Transfer 1 multiview pipeline
VIEW_ORDER = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]

# Tile layout: (row, col) for each view in 3x2 grid
TILE_LAYOUT = {
    "front":       (0, 1),
    "front_left":  (0, 0),
    "front_right": (0, 2),
    "rear":        (1, 1),
    "rear_left":   (1, 0),
    "rear_right":  (1, 2),
}


def get_video_info(path: str) -> dict:
    """Get video metadata via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,r_frame_rate,codec_name",
        "-of", "json",
        path,
    ]
    # list args (shell=False); ffprobe with a pipeline-provided file path, no shell (ARCC BSC1).
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)  # nosec B603  # list args, pipeline-provided path  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    info = json.loads(result.stdout)["streams"][0]

    # Parse frame rate fraction (e.g., "24/1")
    num, den = info["r_frame_rate"].split("/")
    info["fps"] = int(num) / int(den)
    info["nb_frames"] = int(info["nb_frames"])
    return info


def split_views(input_path: str, output_dir: str, prefix: str, fps: float,
                frames_per_view: int, width: int, height: int) -> list:
    """Split concatenated video into 6 individual view MP4s."""
    output_paths = []

    for i, view_name in enumerate(VIEW_ORDER):
        start_frame = i * frames_per_view
        start_time = start_frame / fps
        duration = frames_per_view / fps

        out_path = os.path.join(output_dir, f"{prefix}_{view_name}.mp4")
        cmd = [
            "ffmpeg", "-y", "-v", "warning",
            "-ss", f"{start_time:.6f}",
            "-i", input_path,
            "-t", f"{duration:.6f}",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuv420p",
            out_path,
        ]
        # list args (shell=False); ffmpeg with pipeline-provided paths, no shell (ARCC BSC1).
        subprocess.run(cmd, check=True)  # nosec B603  # list args, pipeline-provided paths  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        size_kb = os.path.getsize(out_path) / 1024
        print(f"  [{view_name:>12}] {out_path} ({size_kb:.0f} KB, {frames_per_view} frames)")
        output_paths.append(out_path)

    return output_paths


def create_tile_video(view_paths: dict, output_path: str, fps: float,
                      tile_width: int, tile_height: int) -> str:
    """Create 3x2 tiled composite video using ffmpeg filter_complex."""

    # Build input arguments
    inputs = []
    for view_name in ["front_left", "front", "front_right", "rear_left", "rear", "rear_right"]:
        inputs.extend(["-i", view_paths[view_name]])

    # Build filter: scale each to tile size, then arrange in 3x2 grid
    filter_parts = []
    for i in range(6):
        filter_parts.append(f"[{i}:v]scale={tile_width}:{tile_height}:force_original_aspect_ratio=decrease,"
                           f"pad={tile_width}:{tile_height}:(ow-iw)/2:(oh-ih)/2:color=black[v{i}]")

    # xstack for 3x2 grid
    filter_parts.append(
        f"[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout="
        f"0_0|{tile_width}_0|{tile_width*2}_0|"
        f"0_{tile_height}|{tile_width}_{tile_height}|{tile_width*2}_{tile_height}[out]"
    )

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:v", "libx264", "-crf", "18", "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        output_path,
    ]
    # list args (shell=False); ffmpeg with pipeline-provided paths, no shell (ARCC BSC1).
    subprocess.run(cmd, check=True)  # nosec B603  # list args, pipeline-provided paths  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  [tile 3x2] {output_path} ({size_mb:.1f} MB)")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Split multiview video + create 3x2 tile composite")
    parser.add_argument("input", help="Path to concatenated multiview MP4")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: same as input)")
    parser.add_argument("--prefix", default="multiview", help="Output filename prefix")
    parser.add_argument("--fps", type=float, default=None, help="Override FPS (default: auto-detect)")
    parser.add_argument("--n-views", type=int, default=6, help="Number of views (default: 6)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    output_dir = args.output_dir or os.path.dirname(args.input) or "."
    os.makedirs(output_dir, exist_ok=True)

    # Get video info
    info = get_video_info(args.input)
    total_frames = info["nb_frames"]
    width = info["width"]
    height = info["height"]
    fps = args.fps or info["fps"]

    if total_frames % args.n_views != 0:
        print(f"WARNING: {total_frames} frames not evenly divisible by {args.n_views} views")
    frames_per_view = total_frames // args.n_views

    print(f"Input: {args.input}")
    print(f"  Resolution: {width}x{height}")
    print(f"  Total frames: {total_frames} -> {frames_per_view} per view x {args.n_views} views")
    print(f"  FPS: {fps}")
    print()

    # Step 1: Split into individual views
    print("Splitting into individual views...")
    split_views(args.input, output_dir, args.prefix, fps, frames_per_view, width, height)

    # Step 2: Create tile composite
    print("\nCreating 3x2 tile composite...")
    view_paths = {
        view_name: os.path.join(output_dir, f"{args.prefix}_{view_name}.mp4")
        for view_name in VIEW_ORDER
    }
    tile_path = os.path.join(output_dir, f"{args.prefix}_tile_3x2.mp4")
    create_tile_video(view_paths, tile_path, fps, width, height)

    print(f"\nDone! Tile video: {tile_path} ({width*3}x{height*2} @ {fps}fps)")


if __name__ == "__main__":
    main()
