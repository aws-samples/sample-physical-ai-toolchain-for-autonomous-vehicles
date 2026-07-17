#!/usr/bin/env python3
"""
ncore_lidar_render.py — NCore V4 -> Cosmos Transfer 1 LiDAR Depth Condition
============================================================================

Renders LiDAR depth condition videos from NCore V4 sensor data using Gaussian
bilinear splatting (matching Drive Dreams' training distribution).

Architecture:
  1. LOAD       — NCore V4 SequenceLoaderV4 reads zarr-backed LiDAR + camera data
  2. ACCUMULATE — +/-N LiDAR frames stacked per camera frame for 5x point density
  3. PROJECT    — World-frame points projected to camera image via CameraModel
  4. SPLAT      — Gaussian bilinear splatting with inverse-log-depth weighting
  5. ENCODE     — Depth map clipped to 75m, mapped to uint8, written as 3-ch MP4

Usage:
    python3 ncore_lidar_render.py \\
        --meta /path/to/clip.json \\
        --output /path/to/output.mp4 \\
        [--camera camera_front_wide_120fov] \\
        [--lidar lidar_top_360fov] \\
        [--width 1024] [--height 576] [--fps 24] [--frames 57]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ncore.impl.common.transformations import se3_inverse, transform_point_cloud
from ncore.impl.data import types
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import SequenceComponentGroupsReader
from ncore.impl.sensors.camera import CameraModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def gaussian_bilinear_splat(
    pos: np.ndarray,
    depths: np.ndarray,
    height: int,
    width: int,
    kernel: int = 4,
    sigma: float = 1.0,
) -> np.ndarray:
    """Splat depth values onto a canvas using Gaussian bilinear splatting.

    Each projected LiDAR point contributes to a kernel x kernel pixel neighborhood.
    Weight = Gaussian spatial weight * inverse-log-depth factor.
    """
    if len(pos) == 0:
        return np.zeros((height, width), dtype=np.float32)

    # Inverse-log-depth weighting
    sat_depth = np.clip(depths, 0, 1000)
    log_depth = np.log1p(sat_depth)
    max_log_depth = log_depth.max() if len(log_depth) > 0 else 1.0
    depth_factor = np.exp(log_depth / (max_log_depth + 1e-7) * 50)
    factor = 1.0 / (depth_factor + 1e-7)

    # Padded canvas
    pad = 1
    padded_h = height + 2 * pad
    padded_w = width + 2 * pad
    accum_depth = np.zeros((padded_h, padded_w), dtype=np.float64)
    accum_weight = np.zeros((padded_h, padded_w), dtype=np.float64)

    pos_padded = pos + pad
    half = kernel // 2
    pos_floor = np.floor(pos_padded).astype(np.int32)

    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            neighbor_cx = pos_floor[:, 0] + dx + 0.5
            neighbor_cy = pos_floor[:, 1] + dy + 0.5

            diff_x = pos_padded[:, 0] - neighbor_cx
            diff_y = pos_padded[:, 1] - neighbor_cy
            gauss_weight = np.exp(-0.5 * (diff_x**2 + diff_y**2) / (sigma**2))

            tx = np.clip(pos_floor[:, 0] + dx, 0, padded_w - 1)
            ty = np.clip(pos_floor[:, 1] + dy, 0, padded_h - 1)

            combined = gauss_weight * factor

            np.add.at(accum_depth, (ty, tx), depths * combined)
            np.add.at(accum_weight, (ty, tx), combined)

    valid = accum_weight > 0
    result = np.zeros_like(accum_depth)
    result[valid] = accum_depth[valid] / accum_weight[valid]

    return result[pad:-pad, pad:-pad].astype(np.float32)


def depth_to_greyscale(
    depth: np.ndarray, max_depth: float = 75.0
) -> np.ndarray:
    """Convert (H, W) float depth map to (H, W, 3) uint8 greyscale."""
    clipped = np.clip(depth, 0, max_depth)
    grey = np.zeros_like(clipped, dtype=np.uint8)
    valid = depth > 0
    grey[valid] = (clipped[valid] / max_depth * 255).astype(np.uint8)
    return np.stack([grey, grey, grey], axis=-1)


def load_and_project_lidar_frame(
    lidar_sensor,
    cam_sensor,
    cam_model: CameraModel,
    lidar_idx: int,
    cam_fi: int,
    scale_u: float,
    scale_v: float,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load one LiDAR frame and project into the camera image plane."""
    try:
        pc = lidar_sensor.get_frame_point_cloud(
            lidar_idx,
            motion_compensation=True,
            with_start_points=False,
            return_index=0,
        ).xyz_m_end
    except Exception:
        return None, None

    if pc is None or len(pc) == 0:
        return None, None

    T_lidar_world = lidar_sensor.get_frames_T_sensor_target(
        "world", lidar_idx, types.FrameTimepoint.END
    )
    pc_world = transform_point_cloud(pc, T_lidar_world)

    T_world_cam_start = se3_inverse(
        cam_sensor.get_frames_T_sensor_target("world", cam_fi, types.FrameTimepoint.START)
    )
    T_world_cam_end = se3_inverse(
        cam_sensor.get_frames_T_sensor_target("world", cam_fi, types.FrameTimepoint.END)
    )

    try:
        result = cam_model.world_points_to_image_points_shutter_pose(
            pc_world, T_world_cam_start, T_world_cam_end,
            return_valid_indices=True,
            return_T_world_sensors=True,
        )
    except Exception:
        return None, None

    image_pts = result.image_points.cpu().numpy()
    valid_idx = result.valid_indices.cpu().numpy()
    trans_mats = result.T_world_sensors.cpu().numpy()

    pc_in_cam = transform_point_cloud(
        pc_world[valid_idx, None, :], trans_mats
    ).squeeze(1)
    depths = np.linalg.norm(pc_in_cam, axis=1)

    finite_mask = np.isfinite(depths) & (depths > 0.1) & (depths < 200)
    pts = image_pts[finite_mask] * np.array([scale_u, scale_v])
    d = depths[finite_mask]

    return pts, d


def render_clip(
    meta_path: Path,
    camera_id: str,
    lidar_id: str,
    target_w: int,
    target_h: int,
    n_frames: int,
    accum_frames: int,
    splat_kernel: int,
    splat_sigma: float,
    max_depth: float,
    chunk: str = "full",
) -> tuple[list[np.ndarray], list[dict]]:
    """Render a full clip of depth condition frames."""
    # Load from zarr.itar files in the same directory as meta_path
    # (SequenceComponentGroupsReader expects .zarr.itar files, not the .json metadata)
    clip_dir = meta_path.parent
    zarr_files = sorted(clip_dir.glob("*.zarr.itar"))
    if not zarr_files:
        raise FileNotFoundError(f"No .zarr.itar files found in {clip_dir}")
    log.info(f"Loading NCore V4 sequence: {len(zarr_files)} zarr archives from {clip_dir.name}")
    reader = SequenceComponentGroupsReader(zarr_files)
    loader = SequenceLoaderV4(reader)

    lidar_sensor = loader.get_lidar_sensor(lidar_id)
    cam_sensor = loader.get_camera_sensor(camera_id)

    n_cam_frames = cam_sensor.frames_count
    n_lidar_frames = lidar_sensor.frames_count

    # Determine camera frame range based on chunk
    if chunk == "first_half":
        cam_start = 0
        cam_end = n_cam_frames // 2
    elif chunk == "second_half":
        cam_start = n_cam_frames // 2
        cam_end = n_cam_frames
    else:
        cam_start = 0
        cam_end = n_cam_frames

    log.info(f"Camera frames: {n_cam_frames}  |  LiDAR frames: {n_lidar_frames}  |  target: {n_frames}  |  chunk: {chunk} ({cam_start}..{cam_end})")

    frame_indices = np.linspace(cam_start, cam_end - 1, n_frames, dtype=int)

    cam_model = CameraModel.from_parameters(cam_sensor.model_parameters, device="cpu")
    native_w, native_h = cam_sensor.model_parameters.resolution
    scale_u = target_w / native_w
    scale_v = target_h / native_h
    log.info(f"Native resolution: {native_w}x{native_h} -> target: {target_w}x{target_h} (scale: {scale_u:.3f}x{scale_v:.3f})")

    frames_rgb: list[np.ndarray] = []
    stats: list[dict] = []

    for i, cam_fi in enumerate(frame_indices):
        cam_fi = int(cam_fi)

        ts_start = cam_sensor.get_frame_timestamp_us(cam_fi, types.FrameTimepoint.START)
        ts_end = cam_sensor.get_frame_timestamp_us(cam_fi, types.FrameTimepoint.END)
        ts_mid = ts_start + (ts_end - ts_start) // 2
        center_lidar_idx = lidar_sensor.get_closest_frame_index(ts_mid, relative_frame_time=0.5)

        all_pts_uv = []
        all_depths = []
        frames_loaded = 0

        for offset in range(-accum_frames, accum_frames + 1):
            lidar_idx = max(0, min(n_lidar_frames - 1, center_lidar_idx + offset))

            pts, d = load_and_project_lidar_frame(
                lidar_sensor, cam_sensor, cam_model,
                lidar_idx, cam_fi, scale_u, scale_v,
            )
            if pts is not None and len(pts) > 0:
                all_pts_uv.append(pts)
                all_depths.append(d)
                frames_loaded += 1

        if len(all_pts_uv) == 0:
            frames_rgb.append(np.zeros((target_h, target_w, 3), dtype=np.uint8))
            stats.append({"frame": i, "cam_fi": cam_fi, "points": 0, "lidar_frames": 0})
            continue

        all_pts_uv = np.concatenate(all_pts_uv, axis=0)
        all_depths = np.concatenate(all_depths, axis=0)

        margin = splat_kernel
        mask = (
            (all_pts_uv[:, 0] >= -margin) & (all_pts_uv[:, 0] < target_w + margin) &
            (all_pts_uv[:, 1] >= -margin) & (all_pts_uv[:, 1] < target_h + margin)
        )
        pts_valid = all_pts_uv[mask]
        depths_valid = all_depths[mask]

        depth_map = gaussian_bilinear_splat(
            pts_valid, depths_valid, target_h, target_w,
            kernel=splat_kernel, sigma=splat_sigma,
        )

        rgb = depth_to_greyscale(depth_map, max_depth=max_depth)
        frames_rgb.append(rgb)

        stat = {
            "frame": i,
            "cam_fi": cam_fi,
            "points": int(len(depths_valid)),
            "lidar_frames": frames_loaded,
        }
        stats.append(stat)

        if i % 20 == 0:
            log.info(
                f"Frame {i:03d}/{n_frames}: {len(depths_valid):,} pts "
                f"(from {frames_loaded} LiDAR sweeps)"
            )

    return frames_rgb, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NCore V4 -> Cosmos Transfer 1 LiDAR depth condition renderer",
    )
    parser.add_argument("--meta", required=True, type=Path,
                        help="Path to NCore V4 clip .json metadata file")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output .mp4 path for the condition video")
    parser.add_argument("--camera", default="camera_front_wide_120fov",
                        help="NCore camera sensor ID")
    parser.add_argument("--lidar", default="lidar_top_360fov",
                        help="NCore LiDAR sensor ID")
    parser.add_argument("--width", type=int, default=1024,
                        help="Output width (default: 1024)")
    parser.add_argument("--height", type=int, default=576,
                        help="Output height (default: 576, divisible by 64 for Transfer 1)")
    parser.add_argument("--fps", type=int, default=24,
                        help="Output video FPS (default: 24)")
    parser.add_argument("--frames", type=int, default=80,
                        help="Number of frames to render (default: 80)")
    parser.add_argument("--chunk", choices=["full", "first_half", "second_half"], default="full",
                        help="Which chunk of camera frames to use (default: full)")
    parser.add_argument("--max-depth", type=float, default=75.0,
                        help="Maximum depth in meters for clipping (default: 75)")
    parser.add_argument("--kernel", type=int, default=4,
                        help="Splatting kernel size (default: 4)")
    parser.add_argument("--sigma", type=float, default=1.0,
                        help="Gaussian kernel sigma (default: 1.0)")
    parser.add_argument("--accum", type=int, default=2,
                        help="LiDAR frame accumulation radius (default: 2 = +/-2 frames)")

    args = parser.parse_args()

    if not args.meta.exists():
        log.error(f"Metadata file not found: {args.meta}")
        sys.exit(1)

    t0 = time.time()
    frames, stats = render_clip(
        meta_path=args.meta,
        camera_id=args.camera,
        lidar_id=args.lidar,
        target_w=args.width,
        target_h=args.height,
        n_frames=args.frames,
        accum_frames=args.accum,
        splat_kernel=args.kernel,
        splat_sigma=args.sigma,
        max_depth=args.max_depth,
        chunk=args.chunk,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Encoding {len(frames)} frames -> {args.output}")
    import mediapy
    mediapy.write_video(str(args.output), frames, fps=args.fps)

    pts_arr = np.array([s["points"] for s in stats])
    elapsed = time.time() - t0

    log.info("=" * 60)
    log.info("NCore -> Transfer 1 LiDAR condition render complete")
    log.info(f"  Output:       {args.output} ({args.output.stat().st_size / 1024:.0f} KB)")
    log.info(f"  Resolution:   {args.width}x{args.height} @ {args.fps}fps")
    log.info(f"  Frames:       {len(frames)}")
    log.info(f"  Points/frame: mean={pts_arr.mean():,.0f}  min={pts_arr.min():,}  max={pts_arr.max():,}")
    log.info(f"  Render time:  {elapsed:.1f}s ({elapsed / len(frames):.2f}s/frame)")


if __name__ == "__main__":
    main()
