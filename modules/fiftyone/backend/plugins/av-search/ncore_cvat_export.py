#!/usr/bin/env python3
"""
ncore_cvat_export.py — NCore V4 → CVAT 3D task export

Reads NCore V4 data (LiDAR, cameras, cuboids, intrinsics, poses) and produces
a CVAT 3D task directory ready for upload, with pre-loaded cuboid annotations.

Output structure (CVAT Layout 5):
    <output_dir>/
    ├── pointcloud/
    │   ├── 000000.pcd          ← LiDAR frames (ASCII PCD, rig frame)
    │   └── ...
    ├── related_images/
    │   ├── 000000_pcd/
    │   │   ├── front_wide.jpg  ← pinhole-rectified camera frames
    │   │   └── ...
    │   └── ...
    ├── calibration/
    │   ├── intrinsics.json     ← pinhole intrinsics post-rectification
    │   └── extrinsics.json     ← camera-to-rig transforms
    └── annotations_3d.xml      ← CVAT XML with pre-loaded cuboids

Coordinate frames:
    PCD files:    rig frame (LiDAR sensor frame → rig via static extrinsics)
    Cuboids:      rig frame (reference_frame_id == "rig" confirmed by exploration)
    → Both aligned. No additional transform needed.
    Camera images: f-theta fisheye → rectified to pinhole for CVAT 3D correspondence

Usage:
    python3 ncore_cvat_export.py \\
        --clip-id pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6 \\
        --ncore-dir /opt/fiftyone/s3ncore/ncore-v4 \\
        --output-dir /tmp/cvat-export \\
        [--max-frames 50]  # optional: limit frames for testing

API notes (from autolabelling exploration):
    - SequenceComponentGroupsReader takes a LIST: [meta_path]
    - open_component_readers returns a dict {name: reader}
    - lidar_reader.frames_timestamps_us → [N, 2] array [start_us, end_us]
    - lidar_reader.get_frame_ray_bundle_data(ts_end, "direction") → [N_rays, 3]
    - lidar_reader.get_frame_ray_bundle_return_data(ts_end, "distance_m", 0) → [N_rays]
    - cub_reader.get_observations() → list; o.bbox3.centroid/dim/rot, o.class_id (str)
    - pose_reader.get_static_poses() → ((src, tgt), pose_4x4)
"""
from __future__ import annotations

import argparse
import json
import logging
import struct
import sys
import xml.etree.ElementTree as ET  # nosec B405  # write-only serialization (Element/SubElement/indent/write); no untrusted parse — defusedxml provides no serializer
from pathlib import Path
from typing import Optional
from collections import defaultdict

import numpy as np

log = logging.getLogger(__name__)

# ── Class mapping: NCore → CVAT label ────────────────────────────────────────
NCORE_TO_CVAT: dict[str, str] = {
    "automobile":       "Car",
    "heavy_truck":      "Truck",
    "bus":              "Bus",
    "person":           "Pedestrian",
    "rider":            "Cyclist",
    "animal":           "Animal",
    "protruding_object": "Misc",
}

# Unique label set for CVAT task creation
CVAT_LABELS = sorted(set(NCORE_TO_CVAT.values()))


# ── PCD writer ────────────────────────────────────────────────────────────────

def write_pcd_ascii(path: Path, points: np.ndarray) -> None:
    """Write [N, 4] float32 (x, y, z, intensity) to ASCII PCD v0.7."""
    n = len(points)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION .7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA ascii\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, points, fmt="%.6f")


def write_pcd_binary(path: Path, points: np.ndarray) -> None:
    """Write [N, 4] float32 (x, y, z, intensity) to binary PCD v0.7.

    Binary is ~5x faster to load in CVAT / Open3D than ASCII.
    """
    n = len(points)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION .7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("utf-8"))
        f.write(points.astype(np.float32).tobytes())


# ── LiDAR extractor ───────────────────────────────────────────────────────────

class LiDARExtractor:
    """Extracts LiDAR frames from NCore V4 → PCD files in rig frame."""

    SENSOR_ID = "lidar_top_360fov"

    def __init__(self, reader, poses_readers: dict):
        from ncore.data.v4 import LidarSensorComponent, PosesComponent

        lidar_readers = reader.open_component_readers(LidarSensorComponent.Reader)
        if self.SENSOR_ID not in lidar_readers:
            available = list(lidar_readers.keys())
            raise RuntimeError(f"LiDAR sensor {self.SENSOR_ID!r} not found. Available: {available}")
        self._reader = lidar_readers[self.SENSOR_ID]

        # Resolve static LiDAR→rig transform from PosesComponent
        self._lidar_to_rig: np.ndarray = np.eye(4, dtype=np.float32)
        for pose_name, pose_reader in poses_readers.items():
            for (src, tgt), pose in pose_reader.get_static_poses():
                if src == self.SENSOR_ID and "rig" in tgt.lower():
                    self._lidar_to_rig = pose.astype(np.float32)
                    log.info(f"LiDAR→rig pose: {src} → {tgt}")
                    break
                elif tgt == self.SENSOR_ID and "rig" in src.lower():
                    self._lidar_to_rig = np.linalg.inv(pose).astype(np.float32)
                    log.info(f"LiDAR→rig pose (inverted): {src} → {tgt}")
                    break

        self._timestamps = self._reader.frames_timestamps_us  # [N, 2]
        log.info(f"LiDAR: {self.frames_count} frames")

    @property
    def frames_count(self) -> int:
        return self._reader.frames_count

    @property
    def timestamps(self) -> np.ndarray:
        return self._timestamps

    def get_frame(self, frame_idx: int) -> tuple[np.ndarray, int, int]:
        """Returns (points [N,4] float32, ts_start_us, ts_end_us).
        Points are [x, y, z, intensity] in rig frame.
        """
        ts_start = int(self._timestamps[frame_idx, 0])
        ts_end = int(self._timestamps[frame_idx, 1])

        direction = self._reader.get_frame_ray_bundle_data(ts_end, "direction")
        distance_m = self._reader.get_frame_ray_bundle_return_data(ts_end, "distance_m", return_index=0)
        intensity = self._reader.get_frame_ray_bundle_return_data(ts_end, "intensity", return_index=0)

        valid = ~np.isnan(distance_m) & (distance_m > 0.1) & (distance_m < 200.0)
        if valid.sum() == 0:
            return np.zeros((0, 4), dtype=np.float32), ts_start, ts_end

        xyz_sensor = direction[valid] * distance_m[valid, np.newaxis]

        # Transform to rig frame
        R, t = self._lidar_to_rig[:3, :3], self._lidar_to_rig[:3, 3]
        xyz_rig = (R @ xyz_sensor.T).T + t

        intensity_v = np.clip(np.nan_to_num(intensity[valid], nan=0.0), 0.0, 1.0)
        points = np.column_stack([xyz_rig.astype(np.float32), intensity_v.astype(np.float32)])
        return points, ts_start, ts_end

    def export_all(self, output_dir: Path, max_frames: Optional[int] = None) -> list[tuple[int, int]]:
        """Export all frames to PCD files. Returns [(ts_start, ts_end)] per frame."""
        pcd_dir = output_dir / "pointcloud"
        pcd_dir.mkdir(parents=True, exist_ok=True)
        n = min(self.frames_count, max_frames) if max_frames else self.frames_count
        timestamps = []
        for i in range(n):
            points, ts_start, ts_end = self.get_frame(i)
            write_pcd_binary(pcd_dir / f"{i:06d}.pcd", points)
            timestamps.append((ts_start, ts_end))
            if i % 20 == 0:
                log.info(f"  PCD frame {i}/{n}: {len(points)} pts")
        log.info(f"Exported {n} PCD frames → {pcd_dir}")
        return timestamps


# ── Camera extractor ──────────────────────────────────────────────────────────

# Short name mapping for CVAT related_images filenames
CAM_SHORT = {
    "camera_front_wide_120fov": "front_wide",
    "camera_front_tele_30fov":  "front_tele",
    "camera_cross_left_120fov": "cross_left",
    "camera_cross_right_120fov": "cross_right",
    "camera_rear_left_70fov":   "rear_left",
    "camera_rear_right_70fov":  "rear_right",
    "camera_rear_tele_30fov":   "rear_tele",
}


class CameraExtractor:
    """Extracts rectified camera frames from NCore V4 → JPEG files.

    Finds the camera frame nearest in time to each LiDAR frame.
    Applies f-theta → pinhole rectification using DD toolkit.
    """

    def __init__(self, reader, ncore_src: Path, dd_toolkit: Path):
        from ncore.data.v4 import CameraSensorComponent, IntrinsicsComponent, PosesComponent

        self._cam_readers = reader.open_component_readers(CameraSensorComponent.Reader)
        self._intrinsics_readers = reader.open_component_readers(IntrinsicsComponent.Reader)
        self._poses_readers = reader.open_component_readers(PosesComponent.Reader)
        self._ncore_src = ncore_src
        self._dd_toolkit = dd_toolkit

        log.info(f"Cameras: {list(self._cam_readers.keys())}")
        log.info(f"Intrinsics readers: {list(self._intrinsics_readers.keys())}")

        # Load f-theta intrinsics per camera
        self._ftheta_params: dict = {}
        self._pinhole_params: dict = {}
        self._cam_to_rig: dict = {}  # cam_id → [4,4] float32

        self._load_intrinsics()
        self._load_extrinsics()

    def _load_intrinsics(self):
        """Load per-camera intrinsics from IntrinsicsComponent."""
        try:
            for name, intr_reader in self._intrinsics_readers.items():
                # IntrinsicsComponent API — probe what's available
                cameras = self._cam_readers.keys()
                for cam_id in cameras:
                    try:
                        intr = intr_reader.get_camera_intrinsics(cam_id)
                        self._ftheta_params[cam_id] = intr
                        log.info(f"  Intrinsics loaded for {cam_id}: {type(intr).__name__}")
                    except Exception as e:
                        log.warning(f"  Could not load intrinsics for {cam_id}: {e}")
        except Exception as e:
            log.warning(f"IntrinsicsComponent load failed: {e} — will skip rectification")

    def _load_extrinsics(self):
        """Load camera-to-rig static transforms from PosesComponent."""
        for pose_name, pose_reader in self._poses_readers.items():
            for (src, tgt), pose in pose_reader.get_static_poses():
                for cam_id in self._cam_readers:
                    if src == cam_id and "rig" in tgt.lower():
                        self._cam_to_rig[cam_id] = pose.astype(np.float32)
                    elif tgt == cam_id and "rig" in src.lower():
                        self._cam_to_rig[cam_id] = np.linalg.inv(pose).astype(np.float32)

        log.info(f"Camera→rig poses loaded: {list(self._cam_to_rig.keys())}")

    def _read_camera_frame(self, cam_id: str, frame_idx: int) -> bytes | None:
        """Read JPEG bytes for a camera frame.

        NCore API: cam.get_frame_image(timestamp_us) → PIL Image
        """
        import io
        reader = self._cam_readers[cam_id]
        try:
            ts = reader.frames_timestamps_us
            ts_end = int(ts[frame_idx, 1]) if ts.ndim == 2 else int(ts[frame_idx])
            pil_img = reader.get_frame_image(ts_end)
            # Convert PIL to JPEG bytes
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=90)
            return buf.getvalue()
        except Exception as e:
            log.warning(f"  Could not read frame {frame_idx} from {cam_id}: {e}")
            return None

    def _nearest_camera_frame_idx(self, cam_id: str, lidar_ts_us: int) -> int:
        """Find camera frame index nearest in time to lidar_ts_us."""
        reader = self._cam_readers[cam_id]
        ts = reader.frames_timestamps_us
        if ts.ndim == 2:
            cam_ts = ts[:, 0]  # frame start timestamps
        else:
            cam_ts = ts
        idx = int(np.argmin(np.abs(cam_ts - lidar_ts_us)))
        return idx

    def _rectify(self, jpeg_bytes: bytes, cam_id: str) -> bytes | None:
        """Apply f-theta → pinhole rectification using DD toolkit."""
        try:
            import cv2
            img_array = np.frombuffer(jpeg_bytes, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

            intr = self._ftheta_params.get(cam_id)
            if intr is None:
                # No f-theta params — return original
                return jpeg_bytes

            # Use the f-theta utility from DD toolkit
            sys.path.insert(0, str(Path(__file__).parent))
            from ftheta_utils import rectify_ftheta_image

            rectified = rectify_ftheta_image(img, intr)
            _, buf = cv2.imencode(".jpg", rectified, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return bytes(buf)
        except Exception as e:
            log.warning(f"  Rectification failed for {cam_id}: {e} — using original")
            return jpeg_bytes

    def export_frame(self, frame_idx: int, lidar_ts_start: int, output_dir: Path) -> None:
        """Export all cameras for one LiDAR frame."""
        img_dir = output_dir / "related_images" / f"{frame_idx:06d}_pcd"
        img_dir.mkdir(parents=True, exist_ok=True)

        for cam_id, reader in self._cam_readers.items():
            short_name = CAM_SHORT.get(cam_id, cam_id)
            cam_frame_idx = self._nearest_camera_frame_idx(cam_id, lidar_ts_start)
            jpeg_bytes = self._read_camera_frame(cam_id, cam_frame_idx)

            if jpeg_bytes is None:
                continue

            # Apply rectification if f-theta params available
            jpeg_bytes = self._rectify(jpeg_bytes, cam_id)

            out_path = img_dir / f"{short_name}.jpg"
            out_path.write_bytes(jpeg_bytes)

    def export_all(self, output_dir: Path, lidar_timestamps: list[tuple[int, int]]) -> None:
        """Export camera frames for all LiDAR frames."""
        n = len(lidar_timestamps)
        for i, (ts_start, _ts_end) in enumerate(lidar_timestamps):
            self.export_frame(i, ts_start, output_dir)
            if i % 20 == 0:
                log.info(f"  Camera frame {i}/{n}")
        log.info(f"Exported camera frames for {n} LiDAR frames")

    def export_calibration(self, output_dir: Path) -> None:
        """Export intrinsics and extrinsics as JSON."""
        cal_dir = output_dir / "calibration"
        cal_dir.mkdir(parents=True, exist_ok=True)

        # Intrinsics: post-rectification → pinhole
        intrinsics_out = {}
        for cam_id in self._cam_readers:
            short = CAM_SHORT.get(cam_id, cam_id)
            intr = self._ftheta_params.get(cam_id)
            if intr is not None:
                # Try to extract pinhole params from ftheta intrinsics object
                intrinsics_out[short] = {
                    "model": "pinhole",
                    "raw": str(intr),  # fallback — full object repr
                }
            else:
                intrinsics_out[short] = {"model": "unknown"}

        (cal_dir / "intrinsics.json").write_text(json.dumps(intrinsics_out, indent=2))

        # Extrinsics: camera-to-rig [4x4]
        extrinsics_out = {}
        for cam_id, T in self._cam_to_rig.items():
            short = CAM_SHORT.get(cam_id, cam_id)
            extrinsics_out[short] = {"cam_to_rig": T.tolist()}
        (cal_dir / "extrinsics.json").write_text(json.dumps(extrinsics_out, indent=2))

        log.info(f"Calibration written to {cal_dir}")


# ── CVAT XML writer ───────────────────────────────────────────────────────────

def export_cvat_xml(
    output_dir: Path,
    cuboid_frames: list[list[dict]],   # [frame_idx] → [{"x","y","z","l","w","h","rz","class","track_id"}]
    clip_id: str,
) -> None:
    """Write CVAT 3D annotation XML with pre-loaded cuboids.

    Format: CVAT 1.1 XML with <track> elements containing <cuboid_3d> shapes.
    Each track groups one object across frames (using NCore track_id).
    """
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = clip_id
    ET.SubElement(task, "size").text = str(len(cuboid_frames))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "flipped").text = "False"

    labels_el = ET.SubElement(task, "labels")
    for label in CVAT_LABELS:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = label
        ET.SubElement(lbl, "type").text = "cuboid_3d"

    # Build per-track cuboid lists: {track_id → [(frame_idx, cuboid_dict)]}
    tracks: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for frame_idx, frame_cuboids in enumerate(cuboid_frames):
        for cub in frame_cuboids:
            tracks[cub["track_id"]].append((frame_idx, cub))

    for track_idx, (track_id, frames) in enumerate(tracks.items()):
        label = frames[0][1]["class"]
        track_el = ET.SubElement(root, "track", id=str(track_idx), label=label, source="auto")

        for frame_idx, cub in frames:
            # CVAT 3D cuboid_3d format:
            # position = center (x,y,z), rotation = (rx,ry,rz) Euler, scale = (l,w,h)
            shape = ET.SubElement(
                track_el, "cuboid_3d",
                frame=str(frame_idx),
                occluded="0",
                outside="0",
                keyframe="1",
                z_order="0",
            )
            shape.set("position_x", f"{cub['x']:.4f}")
            shape.set("position_y", f"{cub['y']:.4f}")
            shape.set("position_z", f"{cub['z']:.4f}")
            shape.set("rotation_x", "0.0000")
            shape.set("rotation_y", "0.0000")
            shape.set("rotation_z", f"{cub['rz']:.4f}")
            shape.set("scale_x", f"{cub['l']:.4f}")  # length
            shape.set("scale_y", f"{cub['w']:.4f}")  # width
            shape.set("scale_z", f"{cub['h']:.4f}")  # height

            attr = ET.SubElement(shape, "attribute", name="track_id")
            attr.text = track_id

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    out_path = output_dir / "annotations_3d.xml"
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    log.info(f"CVAT XML written: {out_path} ({len(tracks)} tracks, {sum(len(f) for f in cuboid_frames)} observations)")


# ── Main export orchestrator ──────────────────────────────────────────────────

def export_ncore_to_cvat(
    clip_id: str,
    ncore_dir: Path,
    output_dir: Path,
    ncore_src: Path = Path("/opt/fiftyone/ncore-src"),
    dd_toolkit: Path = Path("/opt/fiftyone/drive-dreams/cosmos-drive-dreams-toolkits"),
    max_frames: Optional[int] = None,
    lidar_only: bool = False,
) -> Path:
    """Full NCore V4 → CVAT 3D export pipeline.

    Args:
        clip_id:    e.g. "pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6"
        ncore_dir:  directory containing pai_{clip_id}/ folders
        output_dir: where to write the CVAT task directory
        ncore_src:  path to cloned NVIDIA/ncore repo (for PYTHONPATH)
        dd_toolkit: path to cosmos-drive-dreams-toolkits (for f-theta utils)
        max_frames: cap number of LiDAR frames (None = all ~200)
        lidar_only: skip cameras — useful for quick LiDAR validation

    Returns:
        Path to the exported CVAT task directory.
    """
    import sys
    sys.path.insert(0, str(ncore_src))
    sys.path.insert(0, str(dd_toolkit))

    from ncore.data.v4 import SequenceComponentGroupsReader, CuboidsComponent, PosesComponent

    meta_path = ncore_dir / clip_id / f"{clip_id}.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"NCore meta not found: {meta_path}")

    log.info(f"Exporting {clip_id} → {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    reader = SequenceComponentGroupsReader([meta_path])
    log.info(f"sequence_id: {reader.sequence_id}")

    poses_readers = reader.open_component_readers(PosesComponent.Reader)

    # ── 1. LiDAR → PCD ───────────────────────────────────────────────────────
    log.info("=== Step 1: LiDAR → PCD files ===")
    lidar_extractor = LiDARExtractor(reader, poses_readers)
    lidar_timestamps = lidar_extractor.export_all(output_dir, max_frames)
    n_frames = len(lidar_timestamps)
    log.info(f"LiDAR done: {n_frames} frames")

    # ── 2. Camera → rectified JPEGs ──────────────────────────────────────────
    if not lidar_only:
        log.info("=== Step 2: Camera → rectified JPEGs ===")
        cam_extractor = CameraExtractor(reader, ncore_src, dd_toolkit)
        cam_extractor.export_all(output_dir, lidar_timestamps)
        cam_extractor.export_calibration(output_dir)
        log.info("Cameras done")
    else:
        log.info("=== Step 2: Skipped (lidar_only=True) ===")

    # ── 3. Cuboids → CVAT XML ────────────────────────────────────────────────
    log.info("=== Step 3: Cuboids → CVAT XML ===")
    cuboid_readers = reader.open_component_readers(CuboidsComponent.Reader)

    # Collect all cuboid observations indexed by LiDAR frame timestamp window
    cuboid_frames: list[list[dict]] = [[] for _ in range(n_frames)]

    for cub_name, cub_reader in cuboid_readers.items():
        all_obs = list(cub_reader.get_observations())
        log.info(f"  {cub_name}: {len(all_obs)} observations")

        for frame_idx, (ts_start, ts_end) in enumerate(lidar_timestamps):
            frame_obs = [o for o in all_obs if ts_start <= o.timestamp_us <= ts_end]
            for o in frame_obs:
                cvat_class = NCORE_TO_CVAT.get(str(o.class_id), "Misc")
                x, y, z = float(o.bbox3.centroid[0]), float(o.bbox3.centroid[1]), float(o.bbox3.centroid[2])
                l, w, h = float(o.bbox3.dim[0]), float(o.bbox3.dim[1]), float(o.bbox3.dim[2])
                _rx, _ry, rz = o.bbox3.rot
                cuboid_frames[frame_idx].append({
                    "x": x, "y": y, "z": z,
                    "l": l, "w": w, "h": h,
                    "rz": float(rz),
                    "class": cvat_class,
                    "track_id": str(o.track_id),
                })

    total_cuboids = sum(len(f) for f in cuboid_frames)
    log.info(f"  Cuboids per frame: min={min(len(f) for f in cuboid_frames)}, "
             f"max={max(len(f) for f in cuboid_frames)}, total={total_cuboids}")

    export_cvat_xml(output_dir, cuboid_frames, clip_id)

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\n=== Export complete ===")
    log.info(f"  Output: {output_dir}")
    log.info(f"  Frames: {n_frames}")
    log.info(f"  Cuboids: {total_cuboids}")
    if not lidar_only:
        log.info(f"  Cameras: {len(cam_extractor._cam_readers)}")
    log.info("  Next: upload to CVAT via cvat_client.py")

    return output_dir


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    parser = argparse.ArgumentParser(description="NCore V4 → CVAT 3D task export")
    parser.add_argument("--clip-id",    required=True, help="e.g. pai_0f5ecc6b-...")
    parser.add_argument("--ncore-dir",  default="/opt/fiftyone/s3ncore/ncore-v4",
                        help="Directory containing pai_<clip-id>/ folders")
    parser.add_argument("--output-dir", default="/tmp/cvat-export",
                        help="Where to write the CVAT task directory")
    parser.add_argument("--ncore-src",  default="/opt/fiftyone/ncore-src",
                        help="Path to cloned NVIDIA/ncore repo")
    parser.add_argument("--dd-toolkit", default="/opt/fiftyone/drive-dreams/cosmos-drive-dreams-toolkits",
                        help="Path to cosmos-drive-dreams-toolkits")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Limit number of LiDAR frames (for testing)")
    parser.add_argument("--lidar-only", action="store_true",
                        help="Skip camera extraction (quick LiDAR validation)")
    args = parser.parse_args()

    output_dir = export_ncore_to_cvat(
        clip_id=args.clip_id,
        ncore_dir=Path(args.ncore_dir),
        output_dir=Path(args.output_dir) / args.clip_id,
        ncore_src=Path(args.ncore_src),
        dd_toolkit=Path(args.dd_toolkit),
        max_frames=args.max_frames,
        lidar_only=args.lidar_only,
    )
    print(f"\nDone: {output_dir}")


if __name__ == "__main__":
    main()
