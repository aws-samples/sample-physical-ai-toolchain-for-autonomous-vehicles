"""Bounding box projection endpoint.

Projects 3D cuboid tracks onto the front_wide camera view, returning
per-frame 2D bounding boxes normalized to [0,1].
"""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

import numpy as np
import boto3
from botocore.exceptions import ClientError
from fastapi import APIRouter, HTTPException

from services.scene_service import REGION

log = logging.getLogger(__name__)

router = APIRouter(tags=["scenes"])

USDZ_DIR = Path.home() / "alpasim" / "data" / "nre-artifacts" / "all-usdzs"

# In-memory cache: scene_id -> response dict
_bbox_cache: dict[str, dict] = {}

# Cache for video span lookups
_video_span_cache: dict[str, tuple[float, float]] = {}


def _get_video_span(scene_id: str) -> tuple[float, float]:
    """Get the video time window (start_sec, end_sec) for a scene.

    Reads from INPUT_BUCKET/<scene_id>/video_span.json (written by sync).
    Falls back to (0, total_duration) if not found.
    """
    if scene_id in _video_span_cache:
        return _video_span_cache[scene_id]

    default = (0.0, 10.0)
    try:
        import os
        input_bucket = os.environ.get("INPUT_BUCKET", "")
        if not input_bucket:
            _video_span_cache[scene_id] = default
            return default

        s3 = boto3.client("s3", region_name=REGION)
        resp = s3.get_object(Bucket=input_bucket, Key=f"{scene_id}/video_span.json")
        data = json.loads(resp["Body"].read())
        start = float(data.get("duration_span_start", 0))
        end = float(data.get("duration_span_end", 10))
        result = (start, end)
        _video_span_cache[scene_id] = result
        log.info("Video span for %s: %.1f-%.1fs", scene_id, start, end)
        return result
    except ClientError:
        log.warning("video_span.json not found for %s, using default", scene_id)
    except Exception as e:
        log.warning("Failed to get video span for %s: %s", scene_id, e)

    _video_span_cache[scene_id] = default
    return default


def _read_json_from_usdz(usdz_path: Path, suffix: str) -> dict | None:
    """Read a JSON file from inside a USDZ (zip) archive by filename suffix."""
    try:
        with zipfile.ZipFile(usdz_path, "r") as zf:
            for name in zf.namelist():
                if name.endswith(suffix):
                    return json.loads(zf.read(name))
    except (zipfile.BadZipFile, OSError):
        log.exception("Failed to read %s from %s", suffix, usdz_path)
    return None


def _quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert quaternion [qx,qy,qz,qw] to 3x3 rotation matrix."""
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def _ftheta_project(
    points_cam: np.ndarray,
    fw_poly: list[float],
    principal_point: list[float],
    resolution: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """F-theta camera projection. Returns (pixels Nx2, valid mask N)."""
    X, Y, Z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
    rho = np.sqrt(X ** 2 + Y ** 2)
    theta = np.arctan2(rho, Z)
    # fw_poly coefficients are [a0, a1, a2, ...]; np.polyval expects highest degree first
    r_pix = np.polyval(fw_poly[::-1], theta)
    safe_rho = np.where(rho > 1e-8, rho, 1.0)
    u = principal_point[0] + r_pix * (X / safe_rho)
    v = principal_point[1] + r_pix * (Y / safe_rho)
    on_axis = rho < 1e-8
    u = np.where(on_axis, principal_point[0], u)
    v = np.where(on_axis, principal_point[1], v)
    pixels = np.stack([u, v], axis=-1)
    w, h = resolution
    valid = (Z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return pixels, valid


def _cuboid_corners(length: float, width: float, height: float) -> np.ndarray:
    """Return 8 corners of a cuboid centered at origin. Shape (8, 3)."""
    l2, w2, h2 = length / 2, width / 2, height / 2
    return np.array([
        [-l2, -w2, -h2],
        [-l2, -w2,  h2],
        [-l2,  w2, -h2],
        [-l2,  w2,  h2],
        [ l2, -w2, -h2],
        [ l2, -w2,  h2],
        [ l2,  w2, -h2],
        [ l2,  w2,  h2],
    ])


def _compute_bboxes(scene_id: str) -> dict:
    """Compute all per-frame 2D bounding boxes for a scene."""
    usdz_path = USDZ_DIR / f"{scene_id}.usdz"
    if not usdz_path.is_file():
        raise HTTPException(status_code=404, detail=f"USDZ not found for {scene_id}")

    rig_traj = _read_json_from_usdz(usdz_path, "rig_trajectories.json")
    seq_tracks = _read_json_from_usdz(usdz_path, "sequence_tracks.json")
    if not rig_traj or not seq_tracks:
        raise HTTPException(status_code=404, detail="Missing rig_trajectories.json or sequence_tracks.json")

    # --- Camera calibration ---
    cam_calibs = rig_traj.get("camera_calibrations", {})
    cam_key = None
    for k in cam_calibs:
        if "front_wide" in k:
            cam_key = k
            break
    if cam_key is None:
        raise HTTPException(status_code=404, detail="No front_wide camera calibration found")

    calib = cam_calibs[cam_key]
    # T_sensor_rig in NuRec USDZs transforms FROM sensor TO rig.
    # We need rig -> sensor (camera), so invert it.
    # Verified: inv(T_sensor_rig) produces correct in-frame projections
    # (e.g., Track 30 at u=533-644, v=521-691 at frames 330-390).
    T_rig_to_cam = np.linalg.inv(np.array(calib["T_sensor_rig"], dtype=np.float64))
    cam_model = calib["camera_model"]
    fw_poly = cam_model["parameters"]["angle_to_pixeldist_poly"]
    principal_point = cam_model["parameters"]["principal_point"]
    resolution = cam_model["parameters"]["resolution"]

    # --- world_to_nre transform ---
    # Track poses are in world frame; ego matrices operate in NRE frame.
    # Apply world_to_nre to track positions before ego transform.
    w2n_raw = rig_traj.get("world_to_nre")
    if isinstance(w2n_raw, dict) and "matrix" in w2n_raw:
        T_world_to_nre = np.array(w2n_raw["matrix"], dtype=np.float64)
    elif isinstance(w2n_raw, list):
        T_world_to_nre = np.array(w2n_raw, dtype=np.float64)
    else:
        T_world_to_nre = np.eye(4)

    # --- Ego poses and timestamps ---
    traj_data = rig_traj["rig_trajectories"][0]
    cam_T_rig_worlds = traj_data["cameras_frame_T_rig_worlds"]
    cam_timestamps = traj_data["cameras_frame_timestamps_us"]

    # Find the front_wide camera key in the per-frame data
    frame_cam_key = None
    for k in cam_T_rig_worlds:
        if "front_wide" in k:
            frame_cam_key = k
            break
    if frame_cam_key is None:
        raise HTTPException(status_code=404, detail="No front_wide camera data in rig trajectories")

    ego_matrices = cam_T_rig_worlds[frame_cam_key]  # list of 4x4 matrices
    frame_ts_pairs = cam_timestamps[frame_cam_key]   # list of [start_us, end_us]
    n_frames = len(ego_matrices)

    # Frame mid-timestamps in microseconds
    frame_mid_us = np.array([(p[0] + p[1]) / 2.0 for p in frame_ts_pairs])
    t0 = frame_mid_us[0] if n_frames > 0 else 0
    frame_times_sec = (frame_mid_us - t0) / 1e6

    # Estimate fps
    if n_frames > 1:
        total_sec = frame_times_sec[-1] - frame_times_sec[0]
        fps = (n_frames - 1) / total_sec if total_sec > 0 else 30.0
    else:
        fps = 30.0

    # ── Video-trajectory alignment ──────────────────────────────────────
    # The curate clip covers a SUBSET of the full trajectory. AOSS stores
    # duration_span_start/end (seconds into the source recording). The USDZ
    # trajectory covers the full recording. We only emit bboxes for the
    # window that matches the video, with times rebased to video t=0.
    video_start_sec, video_end_sec = _get_video_span(scene_id)
    frame_start_idx = 0
    frame_end_idx = n_frames
    for fi in range(n_frames):
        if frame_times_sec[fi] >= video_start_sec:
            frame_start_idx = fi
            break
    for fi in range(n_frames - 1, -1, -1):
        if frame_times_sec[fi] <= video_end_sec:
            frame_end_idx = fi + 1
            break

    # --- Parse tracks ---
    tracks_info = {}  # track_id -> {class, dims, poses, timestamps_us}
    for _chunk_id, chunk in seq_tracks.items():
        td = chunk.get("tracks_data", {})
        cd = chunk.get("cuboidtracks_data", {})
        track_ids = td.get("tracks_id", [])
        track_poses = td.get("tracks_poses", [])
        track_ts = td.get("tracks_timestamps_us", [])
        track_labels = td.get("tracks_label_class", [])
        cuboid_dims = cd.get("cuboids_dims", [])

        for i, tid in enumerate(track_ids):
            tid_str = str(tid)
            poses = track_poses[i] if i < len(track_poses) else []
            ts = track_ts[i] if i < len(track_ts) else []
            label = track_labels[i] if i < len(track_labels) else ""
            dims = cuboid_dims[i] if i < len(cuboid_dims) else [2.0, 1.0, 1.5]
            tracks_info[tid_str] = {
                "class": label,
                "dims": [round(d, 3) for d in dims],
                "poses": poses,
                "timestamps_us": ts,
            }

    # Precompute ego transforms as numpy arrays
    # Each frame has a pair [start, end] for rolling shutter; use start pose
    # USDZ convention: cameras_frame_T_rig_worlds stores FROM rig TO world.
    # We need world -> rig, so we INVERT each matrix.
    ego_T = []  # stores inv(T_rig_world) = T_world_to_rig
    for m in ego_matrices:
        if isinstance(m, list) and len(m) >= 1 and isinstance(m[0], list) and len(m[0]) == 4:
            first = m[0]
            if isinstance(first[0], list):
                ego_T.append(np.linalg.inv(np.array(first, dtype=np.float64)))
            else:
                ego_T.append(np.linalg.inv(np.array(m, dtype=np.float64)))
        else:
            ego_T.append(np.linalg.inv(np.array(m, dtype=np.float64)))

    # --- Per-frame bbox computation ---
    frames = []
    video_t_offset = frame_times_sec[frame_start_idx] if frame_start_idx < n_frames else 0
    for fi in range(frame_start_idx, frame_end_idx):
        frame_us = frame_mid_us[fi]
        T_rig_world = ego_T[fi]  # 4x4

        frame_bboxes = {}
        for tid_str, tinfo in tracks_info.items():
            poses = tinfo["poses"]
            ts_us = tinfo["timestamps_us"]
            if not poses or not ts_us:
                continue

            # Find nearest track pose by timestamp
            ts_arr = np.array(ts_us, dtype=np.float64)
            idx = int(np.argmin(np.abs(ts_arr - frame_us)))
            # Skip if too far (more than 200ms)
            if abs(ts_arr[idx] - frame_us) > 200_000:
                continue

            pose = poses[idx]  # [x, y, z, qx, qy, qz, qw]
            x, y, z = pose[0], pose[1], pose[2]
            qx, qy, qz, qw = pose[3], pose[4], pose[5], pose[6]

            R_obj = _quat_to_rotmat(qx, qy, qz, qw)
            corners_local = _cuboid_corners(*tinfo["dims"])  # (8, 3)

            # Object corners in world frame
            corners_world = (R_obj @ corners_local.T).T + np.array([x, y, z])

            # World -> rig (inverted ego pose)
            ones = np.ones((8, 1))
            corners_world_h = np.hstack([corners_world, ones])  # (8, 4)
            corners_rig_h = (T_rig_world @ corners_world_h.T).T  # (8, 4)
            corners_rig = corners_rig_h[:, :3]

            # Rig -> camera (inverted T_sensor_rig)
            corners_rig_h2 = np.hstack([corners_rig, ones])
            corners_cam_h = (T_rig_to_cam @ corners_rig_h2.T).T
            corners_cam = corners_cam_h[:, :3]

            # Project to 2D
            pixels, valid = _ftheta_project(corners_cam, fw_poly, principal_point, resolution)
            if not np.any(valid):
                continue

            vis_pixels = pixels[valid]
            x1 = float(np.min(vis_pixels[:, 0]))
            y1 = float(np.min(vis_pixels[:, 1]))
            x2 = float(np.max(vis_pixels[:, 0]))
            y2 = float(np.max(vis_pixels[:, 1]))

            # Normalize to [0,1]
            w_res, h_res = resolution
            frame_bboxes[tid_str] = [
                round(x1 / w_res, 5),
                round(y1 / h_res, 5),
                round(x2 / w_res, 5),
                round(y2 / h_res, 5),
            ]

        frames.append({
            "t": round(float(frame_times_sec[fi] - video_t_offset), 4),
            "bboxes": frame_bboxes,
        })

    # Build tracks summary
    tracks_summary = {}
    for tid_str, tinfo in tracks_info.items():
        tracks_summary[tid_str] = {
            "class": tinfo["class"],
            "dims": tinfo["dims"],
        }

    return {
        "scene_id": scene_id,
        "camera": "camera_front_wide_120fov",
        "resolution": list(resolution),
        "fps": round(fps, 2),
        "n_frames": frame_end_idx - frame_start_idx,
        "tracks": tracks_summary,
        "frames": frames,
    }


@router.get("/scenes/{scene_id}/bboxes")
async def get_scene_bboxes(scene_id: str):
    """Return per-frame 2D bounding boxes for all tracks projected onto the front_wide camera."""
    if scene_id in _bbox_cache:
        return _bbox_cache[scene_id]

    result = _compute_bboxes(scene_id)
    _bbox_cache[scene_id] = result
    return result
