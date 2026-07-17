#!/usr/bin/env python3
"""
cvat_fetchback.py — Fetch 3D cuboids from CVAT, project to 2D on all cameras.

Pipeline:
  1. Fetch refined cuboid tracks from CVAT REST API
  2. Compute 8 corners per cuboid in rig frame
  3. For each camera: transform rig→camera, project via f-theta model → 2D bbox
  4. Output per-frame detections (3D cuboids + 7× 2D bounding boxes)

Projection math (f-theta forward model):
  Given point P=(X,Y,Z) in camera frame (Z = optical axis forward):
    θ = atan2(sqrt(X²+Y²), Z)        # angle from optical axis
    r = fw_poly(θ)                    # pixel distance from principal point
    u = cx + r · X/sqrt(X²+Y²)       # pixel x
    v = cy + r · Y/sqrt(X²+Y²)       # pixel y

Usage:
  python3 cvat_fetchback.py \\
    --clip-id pai_0f5ecc6b-... \\
    --ncore-dir /opt/fiftyone/s3ncore/ncore-v4 \\
    --cvat-url http://localhost:8181 \\
    --cvat-user admin --cvat-pass <password> \\
    --job-id 1 \\
    --output /tmp/fetchback-results.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import requests

log = logging.getLogger(__name__)

# ── Camera short names ────────────────────────────────────────────────────────
CAM_SHORT = {
    "camera_front_wide_120fov": "front_wide",
    "camera_front_tele_30fov":  "front_tele",
    "camera_cross_left_120fov": "cross_left",
    "camera_cross_right_120fov": "cross_right",
    "camera_rear_left_70fov":   "rear_left",
    "camera_rear_right_70fov":  "rear_right",
    "camera_rear_tele_30fov":   "rear_tele",
}

# ── 3D cuboid corner computation ──────────────────────────────────────────────

def cuboid_corners(cx, cy, cz, l, w, h, rz) -> np.ndarray:
    """Compute 8 corners of a 3D cuboid in rig frame.

    Args:
        cx, cy, cz: center position
        l, w, h: length (x), width (y), height (z) dimensions
        rz: yaw rotation (radians, around Z axis)

    Returns:
        [8, 3] float64 array of corner positions in rig frame
    """
    # Half-dimensions
    dx, dy, dz = l / 2, w / 2, h / 2

    # 8 corners in object-local frame (before rotation)
    corners_local = np.array([
        [ dx,  dy,  dz],
        [ dx, -dy,  dz],
        [-dx, -dy,  dz],
        [-dx,  dy,  dz],
        [ dx,  dy, -dz],
        [ dx, -dy, -dz],
        [-dx, -dy, -dz],
        [-dx,  dy, -dz],
    ])

    # Rotation matrix (yaw only, around Z)
    cos_rz, sin_rz = np.cos(rz), np.sin(rz)
    R = np.array([
        [cos_rz, -sin_rz, 0],
        [sin_rz,  cos_rz, 0],
        [0,       0,       1],
    ])

    # Rotate and translate
    corners_rig = (R @ corners_local.T).T + np.array([cx, cy, cz])
    return corners_rig


# ── f-theta forward projection ────────────────────────────────────────────────

def ftheta_project(points_cam: np.ndarray, fw_poly: np.ndarray,
                   principal_point: np.ndarray, resolution: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points (in camera frame) to 2D pixels using f-theta model.

    Args:
        points_cam: [N, 3] float — points in camera frame (Z forward)
        fw_poly: [D] float — forward polynomial coefficients (angle → pixel distance)
        principal_point: [2] float — (cx, cy) principal point in pixels
        resolution: [2] int — (width, height) image resolution

    Returns:
        pixels: [N, 2] float — (u, v) pixel coordinates
        valid: [N] bool — True if point is in front of camera and within image
    """
    X, Y, Z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]

    # Distance from optical axis in 3D
    rho = np.sqrt(X**2 + Y**2)

    # Angle from optical axis
    theta = np.arctan2(rho, Z)

    # Pixel distance from principal point via forward polynomial
    # r = a0 + a1*θ + a2*θ² + ...
    r_pix = np.polyval(fw_poly[::-1], theta)  # np.polyval expects highest degree first

    # Direction in image plane
    safe_rho = np.where(rho > 1e-8, rho, 1.0)
    u = principal_point[0] + r_pix * (X / safe_rho)
    v = principal_point[1] + r_pix * (Y / safe_rho)

    # Handle points on optical axis
    on_axis = rho < 1e-8
    u = np.where(on_axis, principal_point[0], u)
    v = np.where(on_axis, principal_point[1], v)

    pixels = np.stack([u, v], axis=-1)

    # Valid: in front of camera (Z > 0) and within image bounds
    w, h = resolution
    valid = (Z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    return pixels, valid


def project_cuboid_to_camera(
    corners_rig: np.ndarray,       # [8, 3] in rig frame
    rig_to_cam: np.ndarray,        # [4, 4] transform
    fw_poly: np.ndarray,           # forward polynomial
    principal_point: np.ndarray,   # [cx, cy]
    resolution: np.ndarray,        # [w, h]
) -> Optional[dict]:
    """Project a 3D cuboid's corners onto a camera → 2D bounding box.

    Returns:
        {"bbox": [x1, y1, x2, y2], "corners_2d": [[u,v],...]} or None if not visible
    """
    # Transform corners from rig to camera frame
    ones = np.ones((8, 1))
    corners_homo = np.hstack([corners_rig, ones])  # [8, 4]
    corners_cam = (rig_to_cam @ corners_homo.T).T[:, :3]  # [8, 3]

    # Project to 2D
    pixels, valid = ftheta_project(corners_cam, fw_poly, principal_point, resolution)

    # Need at least 4 valid corners for a reasonable bbox
    if valid.sum() < 4:
        return None

    # Compute tight 2D bounding box from valid projected corners
    valid_pixels = pixels[valid]
    x1, y1 = valid_pixels.min(axis=0)
    x2, y2 = valid_pixels.max(axis=0)

    # Clamp to image bounds
    w, h = resolution
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)

    # Skip tiny boxes
    if (x2 - x1) < 5 or (y2 - y1) < 5:
        return None

    return {
        "bbox": [float(x1), float(y1), float(x2), float(y2)],
        "corners_2d": pixels.tolist(),
        "n_visible_corners": int(valid.sum()),
    }


# ── CVAT fetch ────────────────────────────────────────────────────────────────

def fetch_cvat_annotations(cvat_url: str, auth: tuple, job_id: int) -> list[dict]:
    """Fetch 3D cuboid tracks from CVAT API.

    Returns:
        List of track dicts: {label, track_id, shapes: [{frame, cx,cy,cz, rx,ry,rz, l,w,h}]}
    """
    # Get labels
    resp = requests.get(f"{cvat_url}/api/jobs/{job_id}", auth=auth)
    resp.raise_for_status()
    job = resp.json()
    project_id = job.get("project_id")

    label_map = {}
    if project_id:
        resp = requests.get(f"{cvat_url}/api/labels?project_id={project_id}", auth=auth)
        resp.raise_for_status()
        for l in resp.json()["results"]:
            label_map[l["id"]] = l["name"]

    # Get annotations
    resp = requests.get(f"{cvat_url}/api/jobs/{job_id}/annotations", auth=auth)
    resp.raise_for_status()
    data = resp.json()

    tracks = []
    for t in data.get("tracks", []):
        # Skip model predictions — they are ephemeral (not for fetchback)
        if t.get("source") == "centerpoint_v3":
            continue
        label = label_map.get(t["label_id"], f"label_{t['label_id']}")
        shapes = []
        for s in t.get("shapes", []):
            pts = s["points"]
            # Our format: [cx, cy, cz, rx, ry, rz, l, w, h, 0,0,0,0,0,0,0]
            if len(pts) >= 9:
                shapes.append({
                    "frame": s["frame"],
                    "cx": pts[0], "cy": pts[1], "cz": pts[2],
                    "rx": pts[3], "ry": pts[4], "rz": pts[5],
                    "l": pts[6], "w": pts[7], "h": pts[8],
                    "occluded": s.get("occluded", False),
                    "outside": s.get("outside", False),
                })
        tracks.append({
            "label": label,
            "track_id": str(t.get("id", "")),
            "shapes": shapes,
        })

    log.info(f"Fetched {len(tracks)} tracks from CVAT job {job_id}")
    return tracks


# ── NCore calibration loader ──────────────────────────────────────────────────

def load_calibration(meta_path: Path, ncore_src: Path) -> dict:
    """Load camera calibration (f-theta intrinsics + extrinsics) from NCore V4.

    Returns:
        {cam_id: {"fw_poly", "principal_point", "resolution", "rig_to_cam"}}
    """
    sys.path.insert(0, str(ncore_src))
    from ncore.data.v4 import (
        SequenceComponentGroupsReader, IntrinsicsComponent,
        CameraSensorComponent, PosesComponent,
    )

    reader = SequenceComponentGroupsReader([meta_path])
    intr_readers = reader.open_component_readers(IntrinsicsComponent.Reader)
    cam_readers = reader.open_component_readers(CameraSensorComponent.Reader)
    pose_readers = reader.open_component_readers(PosesComponent.Reader)

    ir = list(intr_readers.values())[0]

    # Load extrinsics (cam_to_rig)
    cam_to_rig = {}
    for pose_name, pose_reader in pose_readers.items():
        for (src, tgt), pose in pose_reader.get_static_poses():
            for cam_id in cam_readers:
                if src == cam_id and "rig" in tgt.lower():
                    cam_to_rig[cam_id] = pose.astype(np.float64)
                elif tgt == cam_id and "rig" in src.lower():
                    cam_to_rig[cam_id] = np.linalg.inv(pose).astype(np.float64)

    # Load intrinsics
    calibration = {}
    for cam_id in cam_readers:
        try:
            params = ir.get_camera_model_parameters(cam_id)
            T_cam_to_rig = cam_to_rig.get(cam_id, np.eye(4))
            T_rig_to_cam = np.linalg.inv(T_cam_to_rig)

            calibration[cam_id] = {
                "fw_poly": np.array(params.fw_poly, dtype=np.float64),
                "principal_point": np.array(params.principal_point, dtype=np.float64),
                "resolution": np.array(params.resolution, dtype=np.int32),
                "rig_to_cam": T_rig_to_cam,
                "max_angle": float(params.max_angle),
            }
            short = CAM_SHORT.get(cam_id, cam_id)
            log.info(f"  {short}: fw_poly degree {len(params.fw_poly)-1}, "
                     f"pp={params.principal_point}, res={params.resolution}")
        except Exception as e:
            log.warning(f"  Could not load calibration for {cam_id}: {e}")

    return calibration


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_fetchback(
    clip_id: str,
    ncore_dir: Path,
    cvat_url: str,
    cvat_auth: tuple,
    job_id: int,
    ncore_src: Path,
    output_path: Path,
) -> dict:
    """Full fetch-back + projection pipeline.

    Returns:
        {
            "clip_id": str,
            "n_frames": int,
            "n_tracks": int,
            "frames": [{
                "frame_idx": int,
                "cuboids_3d": [{cx,cy,cz,l,w,h,rz,label,track_id}],
                "detections_2d": {
                    "front_wide": [{bbox:[x1,y1,x2,y2], label, track_id}],
                    ...
                }
            }]
        }
    """
    # 1. Load calibration from NCore
    log.info("=== Loading calibration ===")
    meta_path = ncore_dir / clip_id / f"{clip_id}.json"
    calibration = load_calibration(meta_path, ncore_src)
    log.info(f"Loaded calibration for {len(calibration)} cameras")

    # 2. Fetch annotations from CVAT
    log.info("=== Fetching CVAT annotations ===")
    tracks = fetch_cvat_annotations(cvat_url, cvat_auth, job_id)

    # 3. Build per-frame cuboid list
    max_frame = 0
    for t in tracks:
        for s in t["shapes"]:
            max_frame = max(max_frame, s["frame"])
    n_frames = max_frame + 1

    # Index: frame → [cuboid_dicts]
    frame_cuboids = [[] for _ in range(n_frames)]
    for t in tracks:
        for s in t["shapes"]:
            if s.get("outside", False):
                continue
            frame_cuboids[s["frame"]].append({
                "cx": s["cx"], "cy": s["cy"], "cz": s["cz"],
                "rz": s["rz"],
                "l": s["l"], "w": s["w"], "h": s["h"],
                "label": t["label"],
                "track_id": t["track_id"],
            })

    # 4. Project each cuboid to all cameras
    log.info("=== Projecting 3D → 2D ===")
    results = {
        "clip_id": clip_id,
        "n_frames": n_frames,
        "n_tracks": len(tracks),
        "total_cuboids_3d": 0,
        "total_detections_2d": 0,
        "frames": [],
    }

    for frame_idx in range(n_frames):
        frame_result = {
            "frame_idx": frame_idx,
            "cuboids_3d": [],
            "detections_2d": {CAM_SHORT.get(cid, cid): [] for cid in calibration},
        }

        for cub in frame_cuboids[frame_idx]:
            # 3D cuboid record
            frame_result["cuboids_3d"].append({
                "cx": cub["cx"], "cy": cub["cy"], "cz": cub["cz"],
                "l": cub["l"], "w": cub["w"], "h": cub["h"],
                "rz": cub["rz"],
                "label": cub["label"],
                "track_id": cub["track_id"],
            })
            results["total_cuboids_3d"] += 1

            # Compute 8 corners in rig frame
            corners = cuboid_corners(
                cub["cx"], cub["cy"], cub["cz"],
                cub["l"], cub["w"], cub["h"],
                cub["rz"],
            )

            # Project to each camera
            for cam_id, cal in calibration.items():
                short = CAM_SHORT.get(cam_id, cam_id)
                proj = project_cuboid_to_camera(
                    corners,
                    cal["rig_to_cam"],
                    cal["fw_poly"],
                    cal["principal_point"],
                    cal["resolution"],
                )
                if proj is not None:
                    frame_result["detections_2d"][short].append({
                        "bbox": proj["bbox"],
                        "label": cub["label"],
                        "track_id": cub["track_id"],
                        "n_visible_corners": proj["n_visible_corners"],
                    })
                    results["total_detections_2d"] += 1

        results["frames"].append(frame_result)

    # 5. Summary
    cam_counts = {}
    for f in results["frames"]:
        for cam, dets in f["detections_2d"].items():
            cam_counts[cam] = cam_counts.get(cam, 0) + len(dets)

    log.info(f"\n=== Fetch-back complete ===")
    log.info(f"  Frames: {n_frames}")
    log.info(f"  Tracks: {len(tracks)}")
    log.info(f"  3D cuboids: {results['total_cuboids_3d']}")
    log.info(f"  2D detections: {results['total_detections_2d']}")
    log.info(f"  Per camera:")
    for cam, count in sorted(cam_counts.items()):
        log.info(f"    {cam}: {count}")

    # 6. Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"  Saved: {output_path}")

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    parser = argparse.ArgumentParser(description="Fetch CVAT cuboids + project to 2D")
    parser.add_argument("--clip-id",    required=True)
    parser.add_argument("--ncore-dir",  default="/opt/fiftyone/s3ncore/ncore-v4")
    parser.add_argument("--cvat-url",   default="http://localhost:8181")
    parser.add_argument("--cvat-user",  default="admin")
    parser.add_argument("--cvat-pass",  required=True)
    parser.add_argument("--job-id",     type=int, required=True)
    parser.add_argument("--ncore-src",  default="/opt/fiftyone/ncore-src")
    parser.add_argument("--output",     default="/tmp/fetchback-results.json")
    args = parser.parse_args()

    results = run_fetchback(
        clip_id=args.clip_id,
        ncore_dir=Path(args.ncore_dir),
        cvat_url=args.cvat_url,
        cvat_auth=(args.cvat_user, args.cvat_pass),
        job_id=args.job_id,
        ncore_src=Path(args.ncore_src),
        output_path=Path(args.output),
    )

    print(f"\nDone: {results['total_cuboids_3d']} cuboids → {results['total_detections_2d']} 2D detections")


if __name__ == "__main__":
    main()
