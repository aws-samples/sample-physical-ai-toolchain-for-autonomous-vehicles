#!/usr/bin/env python3
"""
explore_ncore.py — Pilot exploration of NCore V4 LiDAR and cuboid data.

Run this FIRST on the benchmark instance to:
  1. Inspect actual LiDAR array fields and shapes
  2. Inspect cuboid fields (reference_frame_id, rotation convention, class_ids)
  3. Verify coordinate system conventions
  4. Confirm per-frame cuboid filtering by timestamp works

Usage on instance:
  source ~/.benchmark_env
  python3 /data/src/explore_ncore.py

Output: /data/results/exploration_report.json + printed summary
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

NCORE_DIR = Path("/data/ncore-v4")
RESULTS_DIR = Path("/data/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Use first available clip
CLIP_IDS = [
    "pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6",
    "pai_198f726f-0f5b-5f4a-8eca-a8039d58dec7",
    "pai_323ae648-2837-5e76-9c4a-4df46211e4cc",
    "pai_55862f60-b3e1-5c0b-aad3-b60566810a44",
    "pai_6843addb-b6ef-5f61-8677-ec2b7df6f1f5",
]


def explore_clip(clip_id: str) -> dict:
    """Fully introspect one NCore clip — return findings dict."""
    log.info(f"\n{'='*60}")
    log.info(f"Exploring: {clip_id}")
    log.info(f"{'='*60}")

    meta_path = NCORE_DIR / clip_id / f"{clip_id}.json"
    if not meta_path.exists():
        log.warning(f"Meta not found: {meta_path}")
        return {"clip_id": clip_id, "error": "meta not found"}

    from ncore.data.v4 import (
        SequenceComponentGroupsReader,
        CuboidsComponent,
        LidarSensorComponent,
        PosesComponent,
    )

    reader = SequenceComponentGroupsReader([meta_path])
    log.info(f"sequence_id: {reader.sequence_id}")
    log.info(f"time range: {reader.sequence_timestamp_interval_us.start} → {reader.sequence_timestamp_interval_us.stop} us")

    report: dict = {
        "clip_id": clip_id,
        "sequence_id": reader.sequence_id,
        "lidar": {},
        "cuboids": {},
        "poses": {},
    }

    # ── LiDAR ────────────────────────────────────────────────────────────────
    log.info("\n--- LiDAR ---")
    lidars = reader.open_component_readers(LidarSensorComponent.Reader)
    for name, lidar_reader in lidars.items():
        log.info(f"  LiDAR sensor: {name}")
        log.info(f"  frames_count: {lidar_reader.frames_count}")

        ts_array = lidar_reader.frames_timestamps_us  # [N, 2]
        log.info(f"  frames_timestamps_us shape: {ts_array.shape}  dtype: {ts_array.dtype}")

        # Inspect first 3 frames
        frame_reports = []
        for frame_idx in range(min(3, lidar_reader.frames_count)):
            ts_end = int(ts_array[frame_idx, 1])
            ts_start = int(ts_array[frame_idx, 0])
            duration_ms = (ts_end - ts_start) / 1000.0

            # Per-ray data
            ray_names = lidar_reader.get_frame_ray_bundle_data_names(ts_end)
            # Per-return data
            ret_names = lidar_reader.get_frame_ray_bundle_return_data_names(ts_end)
            n_rays = lidar_reader.get_frame_ray_bundle_count(ts_end)
            n_returns = lidar_reader.get_frame_ray_bundle_return_count(ts_end)

            log.info(f"\n  Frame {frame_idx}: ts_end={ts_end}  duration={duration_ms:.1f}ms")
            log.info(f"    n_rays={n_rays}  n_returns={n_returns}")
            log.info(f"    ray_bundle_data_names: {ray_names}")
            log.info(f"    ray_bundle_return_data_names: {ret_names}")

            # Read direction and distance for first return
            direction = lidar_reader.get_frame_ray_bundle_data(ts_end, "direction")
            distance_m = lidar_reader.get_frame_ray_bundle_return_data(ts_end, "distance_m", return_index=0)
            intensity = lidar_reader.get_frame_ray_bundle_return_data(ts_end, "intensity", return_index=0)

            log.info(f"    direction: shape={direction.shape}  dtype={direction.dtype}  "
                     f"range=[{direction.min():.3f}, {direction.max():.3f}]")
            log.info(f"    distance_m: shape={distance_m.shape}  dtype={distance_m.dtype}  "
                     f"valid={(~np.isnan(distance_m)).sum()}  "
                     f"range=[{np.nanmin(distance_m):.2f}, {np.nanmax(distance_m):.2f}]m")
            log.info(f"    intensity: shape={intensity.shape}  dtype={intensity.dtype}  "
                     f"range=[{np.nanmin(intensity):.3f}, {np.nanmax(intensity):.3f}]")

            # Reconstruct XYZ in sensor frame
            valid_mask = ~np.isnan(distance_m)
            xyz_sensor = direction[valid_mask] * distance_m[valid_mask, np.newaxis]
            log.info(f"    XYZ sensor frame: n_valid={valid_mask.sum()}  "
                     f"x=[{xyz_sensor[:, 0].min():.1f}, {xyz_sensor[:, 0].max():.1f}]m  "
                     f"y=[{xyz_sensor[:, 1].min():.1f}, {xyz_sensor[:, 1].max():.1f}]m  "
                     f"z=[{xyz_sensor[:, 2].min():.1f}, {xyz_sensor[:, 2].max():.1f}]m")

            # Check model_element if present
            if "model_element" in ray_names:
                model_el = lidar_reader.get_frame_ray_bundle_data(ts_end, "model_element")
                log.info(f"    model_element: shape={model_el.shape}  dtype={model_el.dtype}  "
                         f"rows=[{model_el[:, 0].min()}, {model_el[:, 0].max()}]  "
                         f"cols=[{model_el[:, 1].min()}, {model_el[:, 1].max()}]")

            # Generic frame metadata
            generic_meta = lidar_reader.get_frame_generic_meta_data(ts_end)
            if generic_meta:
                log.info(f"    generic_meta: {generic_meta}")

            frame_reports.append({
                "frame_idx": frame_idx,
                "ts_end": ts_end,
                "ts_start": ts_start,
                "duration_ms": duration_ms,
                "n_rays": n_rays,
                "n_returns": n_returns,
                "ray_bundle_data_names": ray_names,
                "ray_bundle_return_data_names": ret_names,
                "direction_shape": list(direction.shape),
                "direction_dtype": str(direction.dtype),
                "distance_m_valid": int(valid_mask.sum()),
                "distance_m_range": [float(np.nanmin(distance_m)), float(np.nanmax(distance_m))],
                "xyz_sensor_x_range": [float(xyz_sensor[:, 0].min()), float(xyz_sensor[:, 0].max())],
                "xyz_sensor_z_range": [float(xyz_sensor[:, 2].min()), float(xyz_sensor[:, 2].max())],
            })

        report["lidar"][name] = {
            "frames_count": lidar_reader.frames_count,
            "frames_sample": frame_reports,
        }

    # ── Poses ─────────────────────────────────────────────────────────────────
    log.info("\n--- Poses ---")
    poses = reader.open_component_readers(PosesComponent.Reader)
    for name, pose_reader in poses.items():
        static_poses = list(pose_reader.get_static_poses())
        dynamic_poses = list(pose_reader.get_dynamic_poses())
        log.info(f"  Poses component: {name}")
        log.info(f"    static poses: {[(str(k)) for k, _ in static_poses]}")
        log.info(f"    dynamic poses: {[(str(k)) for k, _ in dynamic_poses]}")

        report["poses"][name] = {
            "static_pose_pairs": [str(k) for k, _ in static_poses],
            "dynamic_pose_pairs": [str(k) for k, _ in dynamic_poses],
        }

    # ── Cuboids ───────────────────────────────────────────────────────────────
    log.info("\n--- Cuboids ---")
    cuboids_readers = reader.open_component_readers(CuboidsComponent.Reader)
    for name, cuboid_reader in cuboids_readers.items():
        all_obs = list(cuboid_reader.get_observations())
        log.info(f"  Cuboids component: {name}")
        log.info(f"  Total observations: {len(all_obs)}")

        if all_obs:
            # Class distribution
            class_ids = [o.class_id for o in all_obs]
            from collections import Counter
            class_counts = Counter(class_ids)
            log.info(f"  Classes: {dict(class_counts)}")

            # Reference frames
            ref_frames = set((o.reference_frame_id, o.reference_frame_timestamp_us == o.timestamp_us)
                             for o in all_obs[:100])
            log.info(f"  reference_frame_ids: {set(o.reference_frame_id for o in all_obs)}")

            # Inspect first obs in detail
            o = all_obs[0]
            log.info(f"\n  Sample observation:")
            log.info(f"    track_id: {o.track_id}")
            log.info(f"    class_id: {o.class_id}  (type: {type(o.class_id).__name__})")
            log.info(f"    timestamp_us: {o.timestamp_us}")
            log.info(f"    reference_frame_id: {o.reference_frame_id}")
            log.info(f"    reference_frame_timestamp_us: {o.reference_frame_timestamp_us}")
            log.info(f"    bbox3.centroid: {o.bbox3.centroid}  (type: {type(o.bbox3.centroid).__name__})")
            log.info(f"    bbox3.dim (l,w,h): {o.bbox3.dim}")
            log.info(f"    bbox3.rot (rx,ry,rz): {o.bbox3.rot}  <- XYZ Euler radians")
            log.info(f"    source: {o.source}")

            # Per-frame cuboid count (using LiDAR frame timestamps as reference)
            if lidars:
                first_lidar_name = next(iter(lidars))
                lidar_reader = lidars[first_lidar_name]
                ts_array = lidar_reader.frames_timestamps_us

                cuboid_ts = {o.timestamp_us for o in all_obs}
                per_frame_counts = []
                for i in range(min(10, lidar_reader.frames_count)):
                    ts_start = int(ts_array[i, 0])
                    ts_end = int(ts_array[i, 1])
                    # Cuboid timestamp is the centroid time — match within frame window
                    frame_obs = [o for o in all_obs if ts_start <= o.timestamp_us <= ts_end]
                    per_frame_counts.append(len(frame_obs))

                log.info(f"\n  Per-frame cuboid counts (first 10 frames): {per_frame_counts}")
                log.info(f"  Total unique timestamps in cuboids: {len(cuboid_ts)}")
                log.info(f"  Cuboid timestamps range: {min(cuboid_ts)} → {max(cuboid_ts)}")

                # Check if timestamps align with LiDAR frames
                lidar_ts_ends = set(int(ts_array[i, 1]) for i in range(lidar_reader.frames_count))
                exact_matches = cuboid_ts & lidar_ts_ends
                log.info(f"  Cuboid ts that exactly match LiDAR frame end-ts: {len(exact_matches)}")

                report["cuboids"][name] = {
                    "total_observations": len(all_obs),
                    "class_counts": dict(class_counts),
                    "reference_frame_ids": list(set(o.reference_frame_id for o in all_obs)),
                    "per_frame_counts_sample": per_frame_counts,
                    "sample_rot_xyz_rad": list(o.bbox3.rot),
                    "sample_dim_lwh": list(o.bbox3.dim),
                    "sample_centroid_xyz": list(o.bbox3.centroid),
                }

    return report


def main() -> None:
    report = {"clips": []}

    for clip_id in CLIP_IDS:
        meta_path = NCORE_DIR / clip_id / f"{clip_id}.json"
        if meta_path.exists():
            clip_report = explore_clip(clip_id)
            report["clips"].append(clip_report)
            # Just explore the first available clip for the pilot
            break

    if not report["clips"]:
        log.error("No NCore data found in /data/ncore-v4/ — is the S3 sync complete?")
        log.error("Check: tail -f /data/logs/s3-sync.log")
        sys.exit(1)

    out_path = RESULTS_DIR / "exploration_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    log.info(f"\n{'='*60}")
    log.info(f"Exploration report written to: {out_path}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
