#!/usr/bin/env python3
"""lidar_points.py: Transfer-Auto LiDAR range maps -> point files for autolabel POINTS_S3 (docs/design/cosmos3.md D7).

  lidar_points.py --interface framework-interface.json --timeline timeline.json --outputs OUT --points PTS --clip-id ID \
      --presets a,b --out points.json

For each preset, the script turns OUT/<preset>/<clip_id>_<preset>_lidar.safetensors (RANGE and INTENSITY, shape
[sweep, ring, column]) into points. It uses the framework's Pandar128 ray directions: lidar_rays of
framework-interface.json names the <module>:<function>, and the script passes the RANGE_PROJECTION config as
range_projection=. The function returns (ring, column, 3) directions in the LiDAR frame (x forward, y left, z up).
NVIDIA uses the same rule to turn a generated range map back into points. Output:
  PTS/<preset>/<clip_id>_<preset>_points/<k:06d>.npy  float32 (N, 4) = x, y, z, intensity (only points with a
                                                       positive, finite range)
  PTS/<preset>/<clip_id>_<preset>_points/timestamps.json  {"<k:06d>.npy": µs} (sweep k = timeline.json times_us[3k].
                                                           times_us is the frame times of the WSM control videos,
                                                           and sweep k starts at frame 3k)
The script only reads OUT (in MODE=auto, root owns it). The runner copies only the files with the expected names from
PTS to OUT/<preset>/ (plan.py auto-points).
The points are in the LiDAR sensor frame. There is no poses.json, because autolabel tracks in the LiDAR frame.
points.json is {preset: {"sweeps": N} or {"error": …}}. Exit code 1 means that a preset failed. Run the script in the
framework venv (numpy and cosmos_framework), without a network. The tensor names and shapes, the ray function and the
projection config come from the pinned commit (the "Upstream interface" table of the design).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan import PlanError, load_interface  # noqa: E402
from wsm_controls import MAX_HEADER  # noqa: E402

RANGE, INTENSITY = "range_m", "intensity"  # upstream tensor names (D7)
LIDAR_EVERY = 3  # as wsm_scene.py LIDAR_EVERY
# The 3600 Pandar128 columns reduced to COLUMNS, the Transfer-Auto output width (V1_TRANSFER_RANGE_PROJECTION
# semantic_width).
RANGE_PROJECTION = "cosmos_framework.model.generator.tokenizers.lidar.range_projection:LidarRangeProjectionConfig"
NATIVE_COLUMNS, COLUMNS = 3600, 1800
_DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}


def load_tensors(path: str, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Reads the floating-point tensors in names from a safetensors file (8-byte length + JSON header + data)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if not 2 <= n <= MAX_HEADER:
            raise ValueError(f"{path}: header length {n}")
        header, base = json.loads(f.read(n)), 8 + n
        out = {}
        for name in names:
            t = header.get(name)
            if not isinstance(t, dict) or t.get("dtype") not in (*_DTYPES, "BF16"):
                raise ValueError(
                    f"{path}: no floating-point tensor {name!r} (has {sorted(k for k in header if k != '__metadata__')})"
                )
            a, b = t["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if t["dtype"] == "BF16":  # the upper 16 bits of a float32
                arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=_DTYPES[t["dtype"]])
            out[name] = arr.reshape(t["shape"])
    return out


def _attr(spec: str):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def load_rays(spec: str, columns: int = COLUMNS, projection: str = RANGE_PROJECTION) -> np.ndarray:
    """Passes a projection with columns columns to <module>:<function> (the framework's ray function).

    Returns (ring, column, 3) unit vectors."""
    config = _attr(projection)(native_width=NATIVE_COLUMNS, semantic_width=columns, model_width=columns)
    rays = np.asarray(_attr(spec)(range_projection=config), dtype=np.float64)
    norm = np.linalg.norm(rays, axis=-1, keepdims=True) if rays.ndim == 3 and rays.shape[-1] == 3 else None
    if norm is None or not np.all(norm > 0):
        raise ValueError(f"{spec} returned {rays.shape}, expected (rings, columns, 3) non-zero directions")
    return rays / norm


def sweep_points(range_m: np.ndarray, intensity: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """One sweep's range map (R, C) and intensity (R, C) -> (N, 4) float32 x, y, z, intensity. Keeps only the points
    with a positive, finite range and a finite intensity."""
    r, i = np.asarray(range_m, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
    ok = np.isfinite(r) & (r > 0) & np.isfinite(i)
    return np.column_stack([rays[ok] * r[ok][:, None], i[ok]]).astype(np.float32)


def convert(lidar: str, rays: np.ndarray, times_us: list[int], out_dir: str) -> int:
    t = load_tensors(lidar, (RANGE, INTENSITY))
    rng, inten = t[RANGE], t[INTENSITY]
    sweeps = len(times_us) // LIDAR_EVERY
    if rng.ndim != 3 or rng.shape != inten.shape or rng.shape[0] != sweeps or rng.shape[1:] != rays.shape[:2]:
        raise ValueError(
            f"{RANGE} {rng.shape} / {INTENSITY} {inten.shape}: expected ({sweeps}, {rays.shape[0]}, "
            f"{rays.shape[1]}) for the timeline and the sensor model"
        )
    os.makedirs(out_dir, exist_ok=True)
    stamps = {}
    for k in range(sweeps):
        name = f"{k:06d}.npy"
        np.save(os.path.join(out_dir, name), sweep_points(rng[k], inten[k], rays))
        stamps[name] = int(times_us[k * LIDAR_EVERY])
    with open(os.path.join(out_dir, "timestamps.json"), "w", encoding="utf-8") as f:
        json.dump(stamps, f)
    return sweeps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("--interface", "--timeline", "--outputs", "--points", "--clip-id", "--presets", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    result, rc = {}, 0
    try:
        with open(a.timeline, encoding="utf-8") as f:
            times = [int(x) for x in json.load(f)["times_us"]]
        rays = load_rays(load_interface(a.interface)["lidar_rays"])
    except (OSError, ValueError, KeyError, TypeError, ImportError, AttributeError, PlanError) as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        result, rc = (
            {p: {"error": f"sensor model or timeline: {type(e).__name__}"} for p in a.presets.split(",") if p},
            1,
        )
    else:
        for p in [x for x in a.presets.split(",") if x]:
            name = f"{a.clip_id}_{p}"
            pts = os.path.join(a.points, p, f"{name}_points")
            try:
                result[p] = {
                    "sweeps": convert(os.path.join(a.outputs, p, f"{name}_lidar.safetensors"), rays, times, pts)
                }
            except (OSError, ValueError, KeyError, TypeError) as e:
                print(f"ERROR: {p}: {type(e).__name__}: {e}", file=sys.stderr)
                shutil.rmtree(pts, ignore_errors=True)  # do not upload a partial point set
                result[p], rc = {"error": f"points: {type(e).__name__}"}, 1
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
