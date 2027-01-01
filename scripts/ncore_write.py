"""ncore_write.py — write one NCore (V4) sequence (operator recordings, monocular COLMAP, Transfer's NCORE_OUT=1).

It only calls the public writer of nvidia-ncore (Apache-2.0) and copies no NCore code. Only numpy is imported at module
level, so camera_arrays and rays work without NCore (docs/design/multi-sensor-ingest.md D8).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# An ideal pinhole (a rectified camera) is an OpenCV pinhole with zero distortion: the same projection
CAMERA_MODELS = {
    "opencv-pinhole": "OpenCVPinholeCameraModelParameters",
    "opencv-fisheye": "OpenCVFisheyeCameraModelParameters",
    "ideal-pinhole": "OpenCVPinholeCameraModelParameters",
}
# The lengths of NCore's OpenCV pinhole coefficients (k1..k6, p1 p2, s1..s4)
OPENCV_PINHOLE_COEFFS = {"radial_coeffs": 6, "tangential_coeffs": 2, "thin_prism_coeffs": 4}


def camera_arrays(intr: dict) -> tuple[str, dict]:
    """One camera's calibration.json intrinsics -> (NCore class name, numpy arguments). shutter_type: a ShutterType."""
    model = intr.get("model")
    if model not in CAMERA_MODELS:
        raise ValueError(f"camera_model:{model}")

    def f32(key: str) -> np.ndarray:
        return np.asarray(intr[key], np.float32)

    kw = {
        "resolution": np.asarray(intr["resolution"], np.uint64),
        "shutter_type": str(intr["shutter_type"]).upper(),
        "principal_point": f32("principal_point"),
        "focal_length": f32("focal_length"),
    }
    if model == "opencv-pinhole":
        kw.update(
            radial_coeffs=f32("radial_coeffs"),
            tangential_coeffs=f32("tangential_coeffs"),
            thin_prism_coeffs=f32("thin_prism_coeffs"),
        )
    elif model == "ideal-pinhole":
        kw.update({k: np.zeros(n, np.float32) for k, n in OPENCV_PINHOLE_COEFFS.items()})
    elif model == "opencv-fisheye":
        kw["radial_coeffs"] = f32("radial_coeffs")
    return CAMERA_MODELS[model], kw


def camera_parameters(intr):
    """intrinsics -> NCore CameraModelParameters (fisheye max_angle as in the COLMAP converter).

    Parameters from the NCore loader pass through: ncore_from_mp4.py writes the original camera model again.
    """
    if not isinstance(intr, dict):
        return intr
    import ncore.data as nd

    name, kw = camera_arrays(intr)
    kw["shutter_type"] = nd.ShutterType[kw["shutter_type"]]
    cls = getattr(nd, name)
    if name == CAMERA_MODELS["opencv-fisheye"]:
        kw["max_angle"] = float(
            cls.compute_max_angle(kw["resolution"], kw["focal_length"], kw["principal_point"], kw["radial_coeffs"])
        )
    return cls(**kw)


def rays(xyz) -> tuple[np.ndarray, np.ndarray]:
    """Points (N, 3) in the sensor frame -> (unit directions float32 (N, 3), distances float32 (N,)).

    The caller must not pass a point at the origin.
    """
    p = np.asarray(xyz, np.float64).reshape(-1, 3)
    d = np.linalg.norm(p, axis=1)
    return (p / d[:, None]).astype(np.float32), d.astype(np.float32)


def lidar_parameters(model: dict):
    """A lidar model dict -> NCore's one lidar model, which NuRec needs to train on the lidar rays.

    spinning_direction cw or ccw, row_elevations_rad descending, column_azimuths_rad in the spin direction."""
    import ncore.data as nd

    rows = np.asarray(model["row_elevations_rad"], np.float32)
    cols = np.asarray(model["column_azimuths_rad"], np.float32)
    return nd.RowOffsetStructuredSpinningLidarModelParameters(
        spinning_frequency_hz=float(model["spinning_frequency_hz"]),
        spinning_direction=str(model["spinning_direction"]),
        n_rows=len(rows),
        n_columns=len(cols),
        row_elevations_rad=rows,
        column_azimuths_rad=cols,
        row_azimuth_offsets_rad=np.asarray(model["row_azimuth_offsets_rad"], np.float32),
    )


def se3(T) -> np.ndarray:
    """A float32 4×4 (…×4×4) whose last row is exactly [0, 0, 0, 1].

    NCore checks that row for equality and refuses the rounding error of an inverse.
    """
    out = np.array(T, np.float32)
    out[..., 3, :] = (0.0, 0.0, 0.0, 1.0)
    return out


def write_sequence(
    out_dir,
    seq_id: str,
    rig_t_us,
    T_rig_world,
    static: dict,
    cameras: dict,
    lidars: dict,
    masks: dict,
    meta: dict,
    T_world_global=None,
    lidar_models: dict | None = None,
) -> dict:
    """Write one sequence to out_dir in the order and layout of the PAI converter.

    rig_t_us uint64 (N,) and T_rig_world (N, 4, 4) set the interval, first to last pose (store_dynamic_pose of the
    pinned nvidia-ncore checks that the poses cover it): frames outside it are counted, not written.
    static {sensor_id: T_sensor_rig}. cameras {id: (intrinsics, iter of (bytes, format, start_us, end_us))}.
    lidars {id: iter of (xyz (N, 3), intensity (N,), t_us (N,), start_us, end_us[, (row, column) uint16 (N, 2)])}.
    lidar_models {lidar id: lidar_parameters dict}. masks {camera_id: PIL image | None}.
    T_world_global: world -> ECEF (None: no edge), float64 for the precision of large coordinates.
    """
    from ncore.data.v4 import (
        CameraSensorComponent,
        CuboidsComponent,
        IntrinsicsComponent,
        LidarSensorComponent,
        MasksComponent,
        PosesComponent,
        SequenceComponentGroupsReader,
        SequenceComponentGroupsWriter,
    )
    from ncore.impl.common.transformations import HalfClosedInterval
    from upath import UPath

    out = Path(out_dir)
    t_us = np.asarray(rig_t_us, np.uint64)
    interval = HalfClosedInterval.from_start_end(int(t_us[0]), int(t_us[-1]))
    writer = SequenceComponentGroupsWriter(UPath(out), seq_id, seq_id, interval, meta, store_type="itar")
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", se3(T_rig_world), t_us)
    if T_world_global is not None:
        T = np.array(T_world_global, np.float64)
        T[3] = (0.0, 0.0, 0.0, 1.0)
        poses.store_static_pose("world", "world_global", T)
    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    mask_writer = writer.register_component_writer(MasksComponent.Writer, "default")
    writer.register_component_writer(CuboidsComponent.Writer, "default").store_observations([])

    counts: dict[str, dict] = {}

    def inside(start: int, end: int) -> bool:
        return start in interval and end in interval

    for cid, (intr, frames) in cameras.items():
        w = writer.register_component_writer(CameraSensorComponent.Writer, cid, group_name=cid)
        n = counts[cid] = {"written": 0, "outside": 0}
        for data, fmt, start, end in frames:
            if not inside(start, end):
                n["outside"] += 1
                continue
            w.store_frame(data, fmt, np.array([start, end], np.uint64), {}, {})
            n["written"] += 1
        intrinsics.store_camera_intrinsics(cid, camera_parameters(intr))
        mask = masks.get(cid)
        mask_writer.store_camera_masks(cid, {"ego": mask} if mask is not None else {})
        poses.store_static_pose(cid, "rig", se3(static[cid]))
    for lid, frames in lidars.items():
        w = writer.register_component_writer(LidarSensorComponent.Writer, lid, group_name=lid)
        n = counts[lid] = {"written": 0, "outside": 0}
        for frame in frames:
            xyz, intensity, ray_t_us, start, end = frame[:5]
            elements = frame[5] if len(frame) > 5 else None
            if not inside(start, end):
                n["outside"] += 1
                continue
            direction, distance = rays(xyz)
            w.store_frame(
                direction,
                np.asarray(ray_t_us, np.uint64),
                None if elements is None else np.asarray(elements, np.uint16),
                distance[None, :],
                np.asarray(intensity, np.float32)[None, :],
                np.array([start, end], np.uint64),
                {},
                {},
            )
            n["written"] += 1
        if (lidar_models or {}).get(lid) is not None:
            intrinsics.store_lidar_intrinsics(lid, lidar_parameters(lidar_models[lid]))
        poses.store_static_pose(lid, "rig", se3(static[lid]))
    paths = writer.finalize()
    doc = SequenceComponentGroupsReader(paths).get_sequence_meta().to_dict()
    (out / f"{seq_id}.json").write_text(json.dumps(doc, indent=1))
    return {"paths": [str(p) for p in paths], "meta": doc, "counts": counts}
