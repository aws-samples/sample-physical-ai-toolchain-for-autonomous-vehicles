"""ncore_frames.py — read point clouds, camera images, camera models and poses from an NCore (V4) clip
(PhysicalAI-AV or an NCore sequence of operator data).

It uses SequenceLoaderV4 of nvidia-ncore (Apache-2.0). run_annotation.sh installs NCORE_VERSION with pip at run time;
the repository does not bundle it. It reads a clip the same way as NCoreInput in scripts/autolabel/autolabel_infer.py:
it opens only the component stores of the meta JSON that are on disk, and it moves the motion-compensated lidar
points into the reference_frame_id coordinates.
The camera projection uses the NCore camera model (f-theta, OpenCV pinhole or fisheye; camera_model_from_parameters).
If that model is not available, it falls back to the f-theta polynomial in overlay.ftheta_project.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import overlay

log = logging.getLogger("annotation")


def _pick(readers: dict, preferred: str, what: str) -> str:
    if preferred in readers:
        return preferred
    if len(readers) == 1:
        return next(iter(readers))
    raise RuntimeError(f"{what}: '{preferred}' not found, available: {sorted(readers)}")


class Camera:
    """One camera: frame times (END), resolution, projection function and images."""

    def __init__(self, sensor, cam_id: str):
        self.id = cam_id
        self.sensor = sensor
        self.timestamps = np.asarray(sensor.frames_timestamps_us[:, 1], dtype=np.int64)
        params = sensor.model_parameters
        self.resolution = [int(v) for v in np.asarray(params.resolution).reshape(-1)[:2]]
        self._project = self._make_projection(params)

    def _make_projection(self, params):
        try:
            from ncore.sensors import camera_model_from_parameters

            model = camera_model_from_parameters(params, device="cpu")

            def project(points_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                r = model.camera_rays_to_image_points(np.asarray(points_cam, dtype=np.float32))
                return (
                    np.asarray(r.image_points.cpu().numpy(), dtype=np.float64),
                    np.asarray(r.valid_flag.cpu().numpy(), dtype=bool),
                )

            return project
        except Exception as e:  # no NCore camera model (for example no torch): f-theta polynomial only
            poly = getattr(params, "angle_to_pixeldist_poly", None)
            if poly is None:
                raise RuntimeError(f"{self.id}: cannot build a camera model ({type(e).__name__}: {e})") from e
            log.warning("%s: NCore camera model unavailable (%s); using the f-theta polynomial", self.id, e)
            pp, res = np.asarray(params.principal_point, dtype=np.float64), self.resolution
            max_angle = getattr(params, "max_angle", None)
            return lambda pts: overlay.ftheta_project(pts, poly, pp, res, max_angle)

    def project(self, points_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._project(points_cam)

    def nearest_frame(self, t_us: int) -> int:
        return overlay.nearest_index(self.timestamps, t_us)

    def encoded_image(self, j: int) -> Tuple[bytes, str]:
        """The image of frame j, still encoded, and its format (jpeg, png, …)."""
        data = self.sensor.get_frame_handle(j).get_data()
        return data.get_encoded_image_data(), str(data.get_encoded_image_format()).lower()


class Clip:
    """One NCore (V4) sequence. meta = pai_<clip>.json (the meta JSON of the sequence)."""

    def __init__(self, meta: Path, lidar_id: Optional[str] = None):
        from ncore.data.v4 import (
            CuboidsComponent,
            IntrinsicsComponent,
            PosesComponent,
            SequenceComponentGroupsReader,
            SequenceLoaderV4,
        )

        stores = SequenceComponentGroupsReader.expand_component_group_paths([Path(meta)])
        present = [p for p in stores if p.exists()]
        if not present:
            raise RuntimeError(f"none of the component stores referenced by {meta} exist")
        skipped = [p.name for p in stores if not p.exists()]
        if skipped:
            log.info("component stores not downloaded: %s", ", ".join(skipped))
        self.reader = SequenceComponentGroupsReader(present)
        poses = _pick(self.reader.open_component_readers(PosesComponent.Reader), "default", "poses group")
        intr = _pick(self.reader.open_component_readers(IntrinsicsComponent.Reader), "default", "intrinsics group")
        # Ground-truth cuboids ("default" in PhysicalAI-AV). The launch autolabel store ("autolabel") is read from
        # cuboids.json instead.
        cub = self.reader.open_component_readers(CuboidsComponent.Reader)
        self.loader = SequenceLoaderV4(
            self.reader,
            poses_component_group_name=poses,
            intrinsics_component_group_name=intr,
            masks_component_group_name=None,
            cuboids_component_group_name="default" if "default" in cub else None,
        )
        self.sequence_id = self.reader.sequence_id
        self.pose_graph = self.loader.pose_graph
        self.camera_ids: List[str] = list(self.loader.camera_ids)
        ids = list(self.loader.lidar_ids)
        self.lidar_id = None
        if ids:
            self.lidar_id = lidar_id if lidar_id in ids else (ids[0] if len(ids) == 1 or not lidar_id else None)
            if self.lidar_id is None:
                raise RuntimeError(f"LIDAR_ID={lidar_id} not in sequence, available: {ids}")
            self.lidar = self.loader.get_lidar_sensor(self.lidar_id)
            self.lidar_end_ts = np.asarray(self.lidar.frames_timestamps_us[:, 1], dtype=np.int64)
        self._cameras: Dict[str, Camera] = {}

    # --- Poses ---
    def pose(self, src: str, dst: str, t_us: int) -> Optional[np.ndarray]:
        """The 4x4 transform from src to dst at time t_us. None if there is no path or t_us is out of range."""
        try:
            return np.asarray(
                self.pose_graph.evaluate_poses(src, dst, np.array(int(t_us), dtype=np.uint64)), dtype=np.float64
            )
        except (KeyError, ValueError, AssertionError, IndexError):
            return None

    def ref_to_camera(self, ref: str, cam_id: str, t_ref: int, t_cam: int) -> Optional[np.ndarray]:
        """ref coordinates at the lidar frame time -> camera coordinates at the camera frame time.

        If a world frame is available, the transform compensates for the motion of the ego vehicle.
        """
        to_world, from_world = self.pose(ref, "world", t_ref), self.pose("world", cam_id, t_cam)
        if to_world is not None and from_world is not None:
            return from_world @ to_world
        return self.pose(ref, cam_id, t_ref)

    # --- Sensors ---
    def camera(self, cam_id: str) -> Camera:
        if cam_id not in self._cameras:
            self._cameras[cam_id] = Camera(self.loader.get_camera_sensor(cam_id), cam_id)
        return self._cameras[cam_id]

    def available_cameras(self) -> List[str]:
        """The cameras with an image store on disk. A camera in the meta JSON without its store is not usable."""
        out = []
        for c in self.camera_ids:
            try:
                self.camera(c)
                out.append(c)
            except Exception as e:
                log.info("camera %s not usable: %s", c, e)
        return out

    def lidar_points(self, t_us: int, ref: str) -> Optional[np.ndarray]:
        """The points (N, 4) of the frame nearest to t_us (lidar frame END time): x y z intensity, in ref frame."""
        if self.lidar_id is None:
            return None
        i = overlay.nearest_index(self.lidar_end_ts, t_us)
        ts = int(self.lidar_end_ts[i])
        try:
            pc = self.lidar.get_frame_point_cloud(
                i, motion_compensation=self.pose(self.lidar_id, "world", ts) is not None, with_start_points=False
            )
            xyz = np.asarray(pc.xyz_m_end, dtype=np.float64)
            inten = np.asarray(self.lidar.get_frame_ray_bundle_return_intensity(i), dtype=np.float32)
            valid = np.asarray(self.lidar.get_frame_ray_bundle_return_valid_mask(i), dtype=bool)
        except (ValueError, AssertionError, IndexError) as e:
            log.warning("lidar frame %d (ts=%d) skipped: %s", i, ts, e)
            return None
        if ref != self.lidar_id:
            T = self.pose(self.lidar_id, ref, ts)
            if T is None:
                log.warning("no %s -> %s pose at %d; point cloud left in the lidar frame", self.lidar_id, ref, ts)
            else:
                xyz = overlay.apply(T, xyz)
        valid &= np.all(np.isfinite(xyz), axis=1)
        inten = np.clip(np.nan_to_num(inten[valid]), 0.0, 1.0)
        return np.column_stack([xyz[valid], inten]).astype(np.float32)

    def ground_truth(self) -> list:
        """The clip's own ground-truth cuboids (CuboidTrackObservation). Empty if it has none."""
        try:
            return list(self.loader.get_cuboid_track_observations())
        except Exception as e:
            log.info("no ground-truth cuboids: %s", e)
            return []

    def ground_truth_in(self, observations: Sequence, ref: str, t_frame: int) -> List[dict]:
        """Ground-truth observations (each in its own reference_frame_id and time) as boxes in the ref coordinates and
        time of the lidar frame.

        NCore CuboidTrackObservation.transform goes through world, so it compensates for the ego motion.
        """
        out = []
        for o in observations:
            try:
                d = o.transform(ref, int(t_frame), self.pose_graph).to_dict()
            except (KeyError, ValueError, AssertionError, IndexError):
                continue
            out.append(
                {
                    "source": overlay.GROUND_TRUTH,
                    "label": d.get("class_id"),
                    "track_id": d.get("track_id"),
                    "score": None,
                    "model_class": None,
                    "box": overlay.box_of_observation(d),
                }
            )
        return out
