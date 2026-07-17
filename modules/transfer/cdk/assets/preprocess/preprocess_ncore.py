#!/usr/bin/env python3
"""
preprocess_ncore.py — NCore V4 → Transfer 2.5 Input
====================================================

Extracts camera frames from NCore V4 zarr archives and produces a 720p MP4
suitable for Cosmos Transfer 2.5 inference.

Pipeline:
  1. MOUNT   — S3 bucket mounted via mount-s3 (read-only)
  2. LOAD    — NCore SequenceLoaderV4 reads zarr-backed camera data
  3. EXTRACT — Camera frames extracted as numpy arrays
  4. ENCODE  — ffmpeg encodes frames to 720p H.264 MP4
  5. UPLOAD  — Output uploaded to work bucket

Inspired by drive-dreams/scripts/ncore_lidar_render.py

Usage:
    python preprocess_ncore.py <clip-uuid> \\
        --input-bucket <input-bucket> \\
        --work-bucket <work-bucket> \\
        [--camera camera_front_wide_120fov] \\
        [--max-frames 96] \\
        [--fps 24] \\
        [--width 1280] [--height 720]

Dependencies:
    - nvidia-ncore (NCore SDK)
    - numpy, boto3
    - ffmpeg (system)
    - mount-s3 (system)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, List

import numpy as np

# NCore SDK imports
try:
    from ncore.impl.data.v4.components import SequenceComponentGroupsReader
    from ncore.impl.data.v4.compat import SequenceLoaderV4
except ImportError:
    print("ERROR: nvidia-ncore package not installed. Install with: pip install nvidia-ncore")
    sys.exit(1)

import boto3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# S3 Mount helpers
# ---------------------------------------------------------------------------

def ensure_s3_mount(bucket: str, mount_point: Path, region: str) -> Path:
    """Mount S3 bucket read-only via mount-s3. Returns mount point."""
    mount_point.mkdir(parents=True, exist_ok=True)
    
    # Check if already mounted
    result = subprocess.run(["mountpoint", "-q", str(mount_point)], capture_output=True)
    if result.returncode == 0:
        log.info(f"Bucket already mounted at {mount_point}")
        return mount_point
    
    # Mount the bucket
    log.info(f"Mounting s3://{bucket} at {mount_point}")
    cmd = [
        "mount-s3", bucket, str(mount_point),
        "--region", region,
        "--read-only",
    ]
    # list args (shell=False); bucket/region are pipeline config, mount_point is constructed.
    # No shell, no user input (ARCC BSC1).
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603  # list args, pipeline config  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    if result.returncode != 0:
        # Try without allow-other (works on instances without fuse.conf changes)
        log.warning(f"mount-s3 failed, retrying without allow-other: {result.stderr}")
        raise RuntimeError(f"Failed to mount S3 bucket: {result.stderr}")
    
    log.info(f"Mounted: {mount_point}")
    return mount_point


def unmount_s3(mount_point: Path):
    """Unmount S3 bucket."""
    if mount_point.exists():
        subprocess.run(["fusermount", "-u", str(mount_point)], capture_output=True)
        log.info(f"Unmounted: {mount_point}")


# ---------------------------------------------------------------------------
# NCore loading
# ---------------------------------------------------------------------------

def load_ncore_clip(clip_dir: Path) -> SequenceLoaderV4:
    """Load NCore V4 clip from directory containing zarr.itar files."""
    zarr_files = sorted(clip_dir.glob("*.zarr.itar"))
    if not zarr_files:
        raise FileNotFoundError(f"No .zarr.itar files found in {clip_dir}")
    
    log.info(f"Loading {len(zarr_files)} zarr archives from {clip_dir.name}")
    reader = SequenceComponentGroupsReader(zarr_files)
    loader = SequenceLoaderV4(reader)
    
    log.info(f"  Cameras: {loader.camera_ids}")
    log.info(f"  Lidars: {loader.lidar_ids}")
    
    return loader


def extract_camera_frames(
    loader: SequenceLoaderV4,
    camera_id: str,
    max_frames: int,
    chunk: str = "full",
) -> List[np.ndarray]:
    """Extract camera frames as numpy arrays.

    Args:
        chunk: 'full' (all frames), 'first_half', or 'second_half'

    Returns:
        List of (H, W, 3) uint8 RGB arrays.
    """
    if camera_id not in loader.camera_ids:
        available = ", ".join(loader.camera_ids)
        raise ValueError(f"Camera '{camera_id}' not found. Available: {available}")

    cam = loader.get_camera_sensor(camera_id)
    total_frames = cam.frames_count

    # Determine frame range based on chunk
    if chunk == "first_half":
        start_frame = 0
        end_frame = total_frames // 2
    elif chunk == "second_half":
        start_frame = total_frames // 2
        end_frame = total_frames
    else:
        start_frame = 0
        end_frame = total_frames

    chunk_size = end_frame - start_frame

    # Subsample to max_frames evenly spaced frames from the chunk range
    if chunk_size <= max_frames:
        indices = list(range(start_frame, end_frame))
    else:
        indices = np.linspace(start_frame, end_frame - 1, max_frames, dtype=int).tolist()

    log.info(f"Extracting {len(indices)} frames from '{camera_id}' (chunk={chunk}, total={total_frames}, chunk_range={start_frame}..{end_frame})")

    frames = []
    for count, i in enumerate(indices):
        img = cam.get_frame_image_array(i)
        frames.append(img)
        if (count + 1) % 50 == 0:
            log.info(f"  Extracted {count + 1}/{len(indices)} frames")

    log.info(f"  Done: {len(frames)} frames, shape={frames[0].shape}")
    return frames


# ---------------------------------------------------------------------------
# Video encoding
# ---------------------------------------------------------------------------

def encode_video(
    frames: List[np.ndarray],
    output_path: Path,
    width: int,
    height: int,
    fps: int,
) -> Path:
    """Encode frames to H.264 MP4 at target resolution.
    
    Uses ffmpeg pipe input for efficiency (no temp files).
    """
    src_h, src_w = frames[0].shape[:2]
    log.info(f"Encoding {len(frames)} frames: {src_w}x{src_h} → {width}x{height} @ {fps}fps")
    
    # Build ffmpeg command
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{src_w}x{src_h}",
        "-r", str(fps),
        "-i", "-",  # stdin
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ]
    
    # Pipe frames to ffmpeg
    # list args (shell=False); fully static ffmpeg flags + dimensions/paths, no shell (ARCC BSC1).
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # nosec B603  # list args, static command  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    
    try:
        for frame in frames:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg may close early on error
    
    # Wait for ffmpeg to finish (don't use communicate() after closing stdin)
    proc.wait()
    stderr = proc.stderr.read()
    
    if proc.returncode != 0:
        log.error(f"ffmpeg failed: {stderr.decode()}")
        raise RuntimeError(f"ffmpeg encoding failed: {proc.returncode}")
    
    size_mb = output_path.stat().st_size / (1024 * 1024)
    log.info(f"  Output: {output_path.name} ({size_mb:.1f} MB)")
    return output_path


# ---------------------------------------------------------------------------
# S3 upload
# ---------------------------------------------------------------------------

def upload_to_s3(local_path: Path, bucket: str, s3_key: str, region: str) -> str:
    """Upload file to S3 and return the s3:// URI."""
    s3 = boto3.client("s3", region_name=region)
    log.info(f"Uploading to s3://{bucket}/{s3_key}")
    s3.upload_file(str(local_path), bucket, s3_key)
    uri = f"s3://{bucket}/{s3_key}"
    log.info(f"  Uploaded: {uri}")
    return uri


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess NCore V4 clip for Cosmos Transfer 2.5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("clip_uuid", help="NCore clip UUID (e.g., pai_00114ad2-f74c-...)")
    parser.add_argument("--input-bucket", help="NCore S3 bucket name (used with mount-s3)")
    parser.add_argument("--input-dir", help="Local directory containing NCore data (skips mount-s3)")
    parser.add_argument("--work-bucket", required=True, help="Output S3 bucket for preprocessed clips")
    parser.add_argument("--camera", default="camera_front_wide_120fov",
                        help="Camera ID (default: camera_front_wide_120fov)")
    parser.add_argument("--chunk", choices=["full", "first_half", "second_half"], default="full",
                        help="Which chunk to extract (default: full)")
    parser.add_argument("--max-frames", type=int, default=80,
                        help="Max frames to extract (default: 80)")
    parser.add_argument("--fps", type=int, default=16, help="Output FPS (default: 16)")
    parser.add_argument("--width", type=int, default=1280, help="Output width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Output height (default: 720)")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-east-2")),
                        help="AWS region (default: AWS_REGION env var)")
    parser.add_argument("--mount-point", default="/tmp/ncore-mount",
                        help="S3 mount point (default: /tmp/ncore-mount)")
    parser.add_argument("--keep-mount", action="store_true",
                        help="Don't unmount S3 after completion")
    args = parser.parse_args()
    
    # Determine input path: local dir or mount-s3
    use_mount = args.input_dir is None
    if use_mount:
        if not args.input_bucket:
            parser.error("Either --input-dir or --input-bucket is required")
        mount_point = Path(args.mount_point)
        clip_dir = mount_point / "ncore-v4" / args.clip_uuid
    else:
        clip_dir = Path(args.input_dir)
        mount_point = None
    
    try:
        # Step 1: Mount S3 (only if not using local dir)
        if use_mount:
            ensure_s3_mount(args.input_bucket, mount_point, args.region)
        
        # Verify clip exists
        if not clip_dir.exists():
            log.error(f"Clip not found: {clip_dir}")
            log.error(f"Available clips:")
            ncore_dir = mount_point / "ncore-v4"
            if ncore_dir.exists():
                for d in sorted(ncore_dir.iterdir())[:10]:
                    log.error(f"  {d.name}")
            sys.exit(1)
        
        # Step 2: Load NCore clip
        loader = load_ncore_clip(clip_dir)
        
        # Step 3: Extract frames
        frames = extract_camera_frames(
            loader,
            args.camera,
            args.max_frames,
            chunk=args.chunk,
        )
        
        # Step 4: Encode video
        with tempfile.TemporaryDirectory(prefix="r2r-") as tmpdir:
            output_name = f"{args.clip_uuid}_{args.camera}_{args.width}x{args.height}.mp4"
            output_path = Path(tmpdir) / output_name
            
            encode_video(frames, output_path, args.width, args.height, args.fps)
            
            # Step 5: Upload to work bucket
            s3_key = f"preprocessed/{args.clip_uuid}/{args.camera}.mp4"
            uri = upload_to_s3(output_path, args.work_bucket, s3_key, args.region)
        
        print(f"\n✅ Preprocessed clip ready: {uri}")
        print(f"   Frames: {len(frames)}, Duration: {len(frames)/args.fps:.1f}s")
        print(f"   Resolution: {args.width}x{args.height} @ {args.fps}fps")
        
    finally:
        if use_mount and not args.keep_mount:
            unmount_s3(mount_point)


if __name__ == "__main__":
    main()
