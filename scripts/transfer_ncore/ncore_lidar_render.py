#!/usr/bin/env python3
"""ncore_lidar_render.py — NCore LiDAR -> a depth control video per camera (the depth / multiview control of
Cosmos (Transfer 2.5)).

Written by Amazon. gaussian_bilinear_splat is an independent implementation, written from a description of its
behaviour (NOTICE).
How it works:
  - The frames follow the --timeline of ncore_to_mp4.py (the same time series and frame numbers per camera), so they
    match the input video 1 to 1
  - The default resolution is 1280x720 (the 720p of Cosmos (Transfer 2.5)). A camera of another aspect (a 4:3 one) is
    fitted and padded with black (no LiDAR) as ncore_to_mp4.py pads its video, so the two videos match pixel for pixel
  - --lidar is the clip's only LiDAR by default; a clip with several needs --lidar (NCORE_LIDAR), and a clip with
    none stops (ncore_plan.py pick_lidar, the rule of the plan check too)
  - Depth encoding --encoding inverse (default, near = bright; the same direction as the on-the-fly depth of
    Cosmos (Transfer 2.5), which is the relative disparity of Video Depth Anything) / linear (far = bright, saturates at
    75 m). A pixel without LiDAR is black
  - The encoder is ffmpeg, as in ncore_to_mp4.py, not mediapy (fewer dependencies). The numpy-only functions work
    without an ncore import (tests/test_transfer_ncore.py)
  - It accumulates ±accum sweeps, projects them with the rolling shutter and splats them (kernel 4, σ 1.0)

  python ncore_lidar_render.py --ncore-dir DIR --timeline T.json --camera camera_front_wide_120fov --out OUT.mp4 \
      [--lidar ID] [--encoding inverse|linear] [--max-depth 75] [--accum 2] [--kernel 4] [--sigma 1.0]
WARNING: a video made from PhysicalAI-AV is confidential under the licence of the gated dataset. Keep it in the
artifacts bucket (private) and on the desktop only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import operator
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncore_plan import pick_lidar  # noqa: E402  the rule of the plan check too (bin/lib/ncore_lidars.py)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("ncore_lidar_render")

MIN_DEPTH_M = 1.0  # the near saturation of inverse (a nearer point gets the maximum brightness)


def _base_and_offset(coord):
    """Return the base cell (int64), the shifted position x' and floor(x') (both float64).

    The shift by +1 is done in the dtype of ``coord`` so that its rounding is the same as
    the specified behaviour; all later arithmetic is float64. A bool coordinate is an
    integer here (True + 1 is 2), as in NumPy's own ``bool_array + 1``.
    """
    if coord.dtype == np.bool_:
        coord = coord.astype(np.int64)
    if np.issubdtype(coord.dtype, np.integer):
        shifted = (coord + coord.dtype.type(1)).astype(np.float64)
        floored = shifted
    else:
        shifted_t = coord + coord.dtype.type(1)
        floored = np.floor(shifted_t).astype(np.float64)
        shifted = shifted_t.astype(np.float64)
    base = floored.astype(np.int64) - 1
    return base, shifted, floored


def _clamp(depths):
    """Clamp to [0, 1000] without leaving the dtype of ``depths``.

    For an integer dtype, a bound outside the dtype's range cannot change a value, so it
    is skipped (it could not be converted to that dtype either).
    """
    kind = depths.dtype
    if np.issubdtype(kind, np.integer):
        info = np.iinfo(kind)
        clamped = depths
        if info.min < 0:
            clamped = np.maximum(clamped, kind.type(0))
        if info.max > 1000:
            clamped = np.minimum(clamped, kind.type(1000))
        return clamped
    return np.minimum(np.maximum(depths, kind.type(0)), kind.type(1000))


def _depth_factor(depths):
    """Per-point weight that favours near points: about (1 + s) ** (-50 / L).

    The factor is computed in the float dtype that ``log1p`` gives for the clamped
    depths, with a rounding after every step: float16 for 8-bit integers (and float16),
    float32 for 16-bit integers and float32, float64 for wider integers and float64.
    A float16 factor can overflow in ``exp`` and become 0.
    """
    logs = np.log1p(_clamp(depths))
    t = logs.dtype.type
    top = np.max(logs)
    ratio = logs / (top + t(1e-7))
    return t(1) / (np.exp(ratio * t(50)) + t(1e-7))


def _as_depths(depths, n):
    """Return ``depths`` as a 1-D array of ``n`` values; a single value is repeated."""
    depths = np.asarray(depths)
    if depths.ndim != 1:
        raise TypeError("depths must be a one-dimensional array")
    if depths.shape[0] == 1 and n > 1:
        return np.broadcast_to(depths, (n,))
    if depths.shape[0] != n:
        raise ValueError("pos and depths must have the same number of points")
    return depths


def gaussian_bilinear_splat(pos, depths, height, width, kernel=4, sigma=1.0):
    """Paint each point's depth into a square of pixels and return the weighted mean depth.

    ``pos`` is ``(N, >=2)`` with ``x`` (column) then ``y`` (row) in pixel units; ``depths``
    is ``(N,)``. Each point reaches the ``(2h + 1) x (2h + 1)`` cells around its base cell,
    with ``h = kernel // 2``. A cell gets the weight ``exp(-0.5 * dist**2 / sigma**2)``,
    where ``dist`` is the distance from the point to the cell centre, times a per-point
    factor that gives nearer points (relative to the largest depth of all points) far more
    weight. Contributions that fall outside the ``(height, width)`` image are dropped. Each
    pixel holds ``sum(depth * w) / sum(w)`` as float32, or 0 where the weight sum is not
    positive (no contribution, or NaN).
    """
    if len(pos) == 0:
        # No points: neither depths, kernel nor sigma is used.
        return np.zeros((height, width), dtype=np.float32)

    kernel = operator.index(kernel)
    if not isinstance(pos, np.ndarray):
        raise TypeError("pos must be a NumPy array")
    n = pos.shape[0]
    depths = _as_depths(depths, n)

    out = np.zeros((height, width), dtype=np.float32)
    half = kernel // 2
    if half < 0 or out.size == 0:
        return out

    base_x, shift_x, floor_x = _base_and_offset(pos[:, 0])
    base_y, shift_y, floor_y = _base_and_offset(pos[:, 1])
    raw_depth = depths.astype(np.float64)

    sum_w = np.zeros(out.size, dtype=np.float64)
    sum_d = np.zeros(out.size, dtype=np.float64)

    offsets = range(-half, half + 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        factor = _depth_factor(depths).astype(np.float64)
        # sigma**2 in sigma's own type: a NumPy float32 or float16 sigma rounds there.
        var = sigma**2
        for b in offsets:
            dy = shift_y - (floor_y + b + 0.5)
            rows = base_y + b
            row_ok = (rows >= 0) & (rows < height)
            for a in offsets:
                dx = shift_x - (floor_x + a + 0.5)
                cols = base_x + a
                ok = row_ok & (cols >= 0) & (cols < width)
                if not ok.any():
                    continue
                gauss = np.exp((-0.5 * (dx[ok] ** 2 + dy[ok] ** 2)) / var)
                w = gauss * factor[ok]
                flat = rows[ok] * width + cols[ok]
                np.add.at(sum_w, flat, w)
                np.add.at(sum_d, flat, raw_depth[ok] * w)

        filled = sum_w > 0
        values = sum_d[filled] / sum_w[filled]

    flat_out = out.reshape(-1)
    flat_out[filled] = values.astype(np.float32)
    return out


def depth_to_greyscale(depth: np.ndarray, max_depth: float = 75.0, encoding: str = "inverse") -> np.ndarray:
    """(H, W) depth [m] -> (H, W, 3) uint8. 0 = a pixel without LiDAR (black).

    linear:  depth / max_depth, far = bright
    inverse: the disparity direction (near = bright). Maps 1/d in [1/max_depth, 1/MIN_DEPTH_M] to 0-255. A point
             farther than max_depth gets 1"""
    valid = depth > 0
    grey = np.zeros(depth.shape, dtype=np.uint8)
    if encoding == "linear":
        grey[valid] = (np.clip(depth[valid], 0, max_depth) / max_depth * 255).astype(np.uint8)
    elif encoding == "inverse":
        d = np.clip(depth[valid], MIN_DEPTH_M, max_depth)
        lo, hi = 1.0 / max_depth, 1.0 / MIN_DEPTH_M
        grey[valid] = np.maximum(1, ((1.0 / d - lo) / (hi - lo) * 255)).astype(np.uint8)
    else:
        raise ValueError(f"unknown encoding {encoding!r} (inverse or linear)")
    return np.stack([grey, grey, grey], axis=-1)


def in_view(pts: np.ndarray, width: int, height: int, margin: int) -> np.ndarray:
    return (
        (pts[:, 0] >= -margin) & (pts[:, 0] < width + margin) & (pts[:, 1] >= -margin) & (pts[:, 1] < height + margin)
    )


def fit_size(native_w: int, native_h: int, width: int, height: int) -> tuple[int, int]:
    """The size of the camera image scaled into width x height with its aspect kept: what ncore_to_mp4.py's ffmpeg
    scale (force_original_aspect_ratio=decrease) makes before its pad centres it."""
    s = min(width / native_w, height / native_h)
    return min(width, round(native_w * s)), min(height, round(native_h * s))


def load_and_project_lidar_frame(
    lidar_sensor, cam_sensor, cam_model, lidar_idx: int, cam_fi: int, scale_u: float, scale_v: float
):
    """Project one LiDAR sweep onto the camera image plane (with the poses at the rolling shutter exposure start and
    end)."""
    from ncore.impl.common.transformations import se3_inverse, transform_point_cloud
    from ncore.impl.data import types

    try:
        pc = lidar_sensor.get_frame_point_cloud(
            lidar_idx, motion_compensation=True, with_start_points=False, return_index=0
        ).xyz_m_end
    except Exception:  # skip a missing sweep
        return None, None
    if pc is None or len(pc) == 0:
        return None, None
    pc_world = transform_point_cloud(
        pc, lidar_sensor.get_frames_T_sensor_target("world", lidar_idx, types.FrameTimepoint.END)
    )
    t_start = se3_inverse(cam_sensor.get_frames_T_sensor_target("world", cam_fi, types.FrameTimepoint.START))
    t_end = se3_inverse(cam_sensor.get_frames_T_sensor_target("world", cam_fi, types.FrameTimepoint.END))
    try:
        r = cam_model.world_points_to_image_points_shutter_pose(
            pc_world, t_start, t_end, return_valid_indices=True, return_T_world_sensors=True
        )
    except Exception:
        return None, None
    image_pts = r.image_points.cpu().numpy()
    valid_idx = r.valid_indices.cpu().numpy()
    pc_in_cam = transform_point_cloud(pc_world[valid_idx, None, :], r.T_world_sensors.cpu().numpy()).squeeze(1)
    depths = np.linalg.norm(pc_in_cam, axis=1)
    ok = np.isfinite(depths) & (depths > 0.1) & (depths < 200)
    return image_pts[ok] * np.array([scale_u, scale_v]), depths[ok]


def render(
    ncore_dir: Path,
    timeline: dict,
    camera_id: str,
    lidar_id: str | None,
    *,
    accum: int,
    kernel: int,
    sigma: float,
    max_depth: float,
    encoding: str,
    stats: list[int],
):
    """A generator that yields a depth image for each timeline frame (it appends the point count per frame to stats).
    lidar_id None: pick_lidar's choice. The image has the camera's aspect, fitted into the timeline's size (fit_size);
    encode_frames pads it to that size as it pads the input video."""
    from ncore.impl.data import types
    from ncore.impl.sensors.camera import CameraModel

    from ncore_to_mp4 import load_ncore_clip

    loader = load_ncore_clip(ncore_dir)
    lidar_id = pick_lidar(loader.lidar_ids, lidar_id)
    log.info("lidar %s -> %s", lidar_id, camera_id)
    lidar = loader.get_lidar_sensor(lidar_id)
    cam = loader.get_camera_sensor(camera_id)
    frames = timeline["cameras"][camera_id]
    native_w, native_h = cam.model_parameters.resolution
    w, h = fit_size(native_w, native_h, int(timeline["width"]), int(timeline["height"]))
    cam_model = CameraModel.from_parameters(cam.model_parameters, device="cpu")
    su, sv = w / native_w, h / native_h
    n_lidar = lidar.frames_count
    for i, fi in enumerate(frames):
        ts0 = cam.get_frame_timestamp_us(fi, types.FrameTimepoint.START)
        ts1 = cam.get_frame_timestamp_us(fi, types.FrameTimepoint.END)
        center = lidar.get_closest_frame_index(ts0 + (ts1 - ts0) // 2, relative_frame_time=0.5)
        pts_l, d_l = [], []
        for off in range(-accum, accum + 1):
            pts, d = load_and_project_lidar_frame(
                lidar, cam, cam_model, max(0, min(n_lidar - 1, center + off)), int(fi), su, sv
            )
            if pts is not None and len(pts):
                pts_l.append(pts)
                d_l.append(d)
        if pts_l:
            pts, d = np.concatenate(pts_l), np.concatenate(d_l)
            m = in_view(pts, w, h, kernel)
            depth = gaussian_bilinear_splat(pts[m], d[m], h, w, kernel=kernel, sigma=sigma)
            stats.append(int(m.sum()))
        else:
            depth = np.zeros((h, w), dtype=np.float32)
            stats.append(0)
        if i % 20 == 0:
            log.info("%s frame %d/%d: %d points from %d sweep(s)", camera_id, i, len(frames), stats[-1], len(pts_l))
        yield depth_to_greyscale(depth, max_depth, encoding)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ncore-dir", required=True, type=Path)
    ap.add_argument("--timeline", type=Path)
    ap.add_argument("--camera")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lidar", default=None, help="default: the clip's only LiDAR (NCORE_LIDAR names one of several)")
    ap.add_argument(
        "--pick-lidar", action="store_true", help="print the LiDAR that the render takes and stop (for run.json)"
    )
    ap.add_argument("--encoding", default="inverse", choices=["inverse", "linear"])
    ap.add_argument("--max-depth", type=float, default=75.0)
    ap.add_argument("--accum", type=int, default=2, help="LiDAR sweeps accumulated each side (+/-N)")
    ap.add_argument("--kernel", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=1.0)
    a = ap.parse_args(argv)
    from ncore_to_mp4 import encode_frames, load_ncore_clip

    if a.pick_lidar:  # stdout holds only the LiDAR's name (a runner reads it with $(…)); the log goes to stderr
        handlers = [h for h in logging.getLogger().handlers if isinstance(h, logging.StreamHandler)]
        streams = [h.setStream(sys.stderr) for h in handlers]
        try:
            with contextlib.redirect_stdout(sys.stderr):
                lidar_id = pick_lidar(load_ncore_clip(a.ncore_dir).lidar_ids, a.lidar)
        except ValueError as e:
            log.error("%s", e)
            return 1
        finally:
            for h, s in zip(handlers, streams):
                if s is not None:
                    h.setStream(s)
        print(lidar_id)
        return 0
    missing = [f"--{k}" for k in ("timeline", "camera", "out") if getattr(a, k) is None]
    if missing:
        ap.error(f"the render needs {', '.join(missing)}")

    tl = json.loads(a.timeline.read_text())
    if a.camera not in tl.get("cameras", {}):
        ap.error(f"{a.camera} not in {a.timeline}")
    t0 = time.time()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    stats: list[int] = []
    encode_frames(
        render(
            a.ncore_dir,
            tl,
            a.camera,
            a.lidar,
            accum=a.accum,
            kernel=a.kernel,
            sigma=a.sigma,
            max_depth=a.max_depth,
            encoding=a.encoding,
            stats=stats,
        ),
        float(tl["fps"]),
        int(tl["width"]),
        int(tl["height"]),
        a.out,
    )
    pts = np.array(stats or [0])
    log.info(
        "%s: %d frames, points/frame mean %.0f min %d, %.1fs",
        a.out.name,
        len(pts),
        pts.mean(),
        pts.min(),
        time.time() - t0,
    )
    if not pts.any():
        log.error("no LiDAR points projected into %s (wrong --lidar / calibration?)", a.camera)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
