#!/usr/bin/env python3
"""recording_georef.py: the GNSS georeference of a drive window (docs/design/multi-sensor-ingest.md D10)

It fits the odometry world -> ECEF from the GNSS (signals/<gnss>.parquet) and the odometry (the rig's poses) of the
extraction, and computes T_world_world_global: NCore's world (the first rig pose of the window) -> world_global
(ECEF). The NCore job (ncore_convert.py) writes georeference.json, and adds the world -> world_global edge to the pose
graph only if status is ok.

  1. Fixes: status ≥ 0 (STATUS_FIX). A fix with a known covariance type is used only if its horizontal
     σ = √((cov_0 + cov_4) / 2) is at most gnss_max_sigma_m, with weight 1/σ². A fix with no known covariance has
     weight 1.
  2. Antenna position = T_rig_odomworld(t) · p_antenna_rig (the lever arm is the T_sensor_rig of the GNSS), linearly
     interpolated to the fix time. Fixes outside the window, outside the pose range, or in a pose gap longer than
     max_gap_s_poses are not used.
  3. ENU is placed at the first fix used. The odometry world has z up (the height residual checks this), so heading
     (yaw) and translation come from a weighted 2D Procrustes fit, and the height from the difference of the weighted
     means. T_odomworld_ecef = T_enu_ecef · T_odomworld_enu.
  4. T_world_world_global = T_odomworld_ecef · T_rig_odomworld(the first pose of the window). float64.

  python3 -I containers/recording/recording_georef.py <extraction dir> [--start-s S] [--duration-s D] [--gnss ID]
      [--out F]   (dir = the output of recording.py run --out-dir, or a copy of only rig.json, calibration.json and
      signals/ from a run prefix in the data lake. The window is the same as START_S / DURATION_S of data ncore.)
  Exit codes 0 = ok, 1 = not ok (the JSON is written), 2 = an input that cannot be read
georeference.json shows where the drive was (the same kind of data as the GNSS parquet). Do not put it in run.json,
the lineage or tracked files.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find the modules next to this one under python3 -I

import numpy as np  # noqa: E402

from recording_checks import LIMITS  # noqa: E402

SCHEMA = "physical-ai/georeference"
# WGS 84 (the NavSatFix altitude is the height above the ellipsoid)
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)
SIGMA_FLOOR_M = 0.01  # in the weight 1/σ²: a reported covariance of 0 gets a finite weight
LIMIT_KEYS = (
    "gnss_max_sigma_m",
    "max_gap_s_poses",
    "georef_min_fixes",
    "georef_min_baseline_m",
    "georef_max_rms_m",
    "georef_max_z_rms_m",
)
FIX_COLUMNS = ["t_us", "lat_deg", "lon_deg", "alt_m", "status", "cov_0", "cov_4", "cov_type"]
POSE_COLUMNS = ["t_us", "x", "y", "z", "qx", "qy", "qz", "qw"]


def geodetic_to_ecef(lat_deg, lon_deg, h_m) -> np.ndarray:
    """WGS 84 latitude and longitude (degrees) and ellipsoidal height (m) -> ECEF (m). Closed form. Arrays are allowed
    (the last axis is x y z)."""
    lat, lon, h = np.radians(lat_deg), np.radians(lon_deg), np.asarray(h_m, float)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1 - WGS84_E2) + h) * np.sin(lat),
        ],
        axis=-1,
    )


def T_enu_ecef(lat_deg: float, lon_deg: float, h_m: float) -> np.ndarray:
    """ENU (east, north, up) at that point -> ECEF, 4×4."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    T = np.eye(4)
    T[:3, 0] = (-math.sin(lon), math.cos(lon), 0.0)
    T[:3, 1] = (-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat))
    T[:3, 2] = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    T[:3, 3] = geodetic_to_ecef(lat_deg, lon_deg, h_m)
    return T


def rig_poses(odom: dict, T_child_rig) -> np.ndarray:
    """Odometry parquet columns (x y z qx qy qz qw: the pose of child_frame_id) and T_child_rig -> T_rig_odomworld
    (N, 4, 4) float64 = T_child_odomworld · T_child_rig⁻¹ (the odometry frame is child_frame_id: design Q13)."""
    q = np.column_stack([np.asarray(odom[k], float) for k in ("qx", "qy", "qz", "qw")])
    xyz = np.column_stack([np.asarray(odom[k], float) for k in ("x", "y", "z")])
    norm = np.linalg.norm(q, axis=1)
    if not (np.isfinite(xyz).all() and np.isfinite(norm).all() and (norm > 1e-9).all()):
        raise ValueError("odometry pose not finite or with a zero-length quaternion")
    x, y, z, w = (q / norm[:, None]).T
    T = np.zeros((len(q), 4, 4))
    T[:, 0] = np.column_stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), xyz[:, 0]])
    T[:, 1] = np.column_stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), xyz[:, 1]])
    T[:, 2] = np.column_stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), xyz[:, 2]])
    T[:, 3, 3] = 1.0
    return T @ np.linalg.inv(np.asarray(T_child_rig, float))


def window_us(pose_t_us, start_s: int, duration_s: int, base_us: int | None = None) -> tuple[int, int]:
    """The window [start, end) (µs): start_s seconds after the drive's time base (base_us; None: the first rig pose),
    duration_s seconds long. The same rule as the window of the NCore job."""
    t0 = (int(pose_t_us[0]) if base_us is None else int(base_us)) + start_s * 10**6
    return t0, t0 + duration_s * 10**6


def _doc(**fields) -> dict:
    doc = {
        "schema": SCHEMA,
        "schema_version": 1,
        "status": "insufficient",
        "reasons": [],
        "gnss_sensor": None,
        "window_us": None,
        "origin_llh": None,
        "T_odomworld_enu": None,
        "T_odomworld_ecef": None,
        "T_world_world_global": None,
        "fixes_used": 0,
        "sigma_m": None,
        "baseline_m": None,
        "rms_m": None,
        "z_rms_m": None,
        "limits": {k: LIMITS[k] for k in LIMIT_KEYS},
    }
    doc.update(fields)
    return doc


def _se3(T) -> list:
    T = np.array(T, float)
    T[3] = (0.0, 0.0, 0.0, 1.0)
    return T.tolist()


def georeference(fixes: dict, pose_t_us, T_rig_odomworld, p_antenna_rig, window: tuple[int, int]) -> dict:
    """GNSS fixes (the FIX_COLUMNS columns) and the rig trajectory (times and T_rig_odomworld) -> the items of
    georeference.json. status is ok or insufficient (reasons has the reasons). The matrices and origin_llh only if
    ok."""
    t = np.asarray(pose_t_us, np.int64)
    ft = np.asarray(fixes["t_us"], np.int64)
    lat, lon, alt = (np.asarray(fixes[k], float) for k in ("lat_deg", "lon_deg", "alt_m"))
    known = np.asarray(fixes["cov_type"], np.int64) > 0
    var = (np.asarray(fixes["cov_0"], float) + np.asarray(fixes["cov_4"], float)) / 2
    with np.errstate(invalid="ignore"):
        sigma = np.sqrt(np.where(known & (var >= 0), var, np.nan))
        use = (np.asarray(fixes["status"], np.int64) >= 0) & np.isfinite(lat + lon + alt)
        use &= (np.abs(lat) <= 90) & (np.abs(lon) <= 180) & (~known | (sigma <= LIMITS["gnss_max_sigma_m"]))
    use &= (ft >= window[0]) & (ft < window[1])
    out = _doc(window_us=list(window))
    first = int(np.searchsorted(t, window[0])) if len(t) else 0
    if first >= len(t) or t[first] >= window[1]:
        out["reasons"].append("window_outside_poses")
    if len(t) >= 2:
        use &= (ft >= t[0]) & (ft <= t[-1])
        i = np.clip(np.searchsorted(t, ft, "right") - 1, 0, len(t) - 2)
        use &= (t[i + 1] - t[i]) <= LIMITS["max_gap_s_poses"] * 1e6
    else:
        use[:] = False
    idx = np.flatnonzero(use)
    out["fixes_used"] = n = len(idx)
    if n < LIMITS["georef_min_fixes"]:
        out["reasons"].append(f"fixes:{n}<{LIMITS['georef_min_fixes']}")
    if n < 2:
        return out

    T = np.asarray(T_rig_odomworld, float)
    ant = T[:, :3, :3] @ np.asarray(p_antenna_rig, float) + T[:, :3, 3]
    i = i[idx]
    f = ((ft[idx] - t[i]) / (t[i + 1] - t[i]))[:, None]
    a = ant[i] + (ant[i + 1] - ant[i]) * f
    origin = (float(lat[idx[0]]), float(lon[idx[0]]), float(alt[idx[0]]))
    T_enu = T_enu_ecef(*origin)
    b = (geodetic_to_ecef(lat[idx], lon[idx], alt[idx]) - T_enu[:3, 3]) @ T_enu[:3, :3]
    w = np.where(known[idx], 1.0 / np.maximum(sigma[idx], SIGMA_FLOOR_M) ** 2, 1.0)
    ca, cb = (w[:, None] * a).sum(0) / w.sum(), (w[:, None] * b).sum(0) / w.sum()
    da, db = a - ca, b - cb
    yaw = math.atan2(
        float((w * (da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0])).sum()),
        float((w * (da[:, 0] * db[:, 0] + da[:, 1] * db[:, 1])).sum()),
    )
    T_oe = np.eye(4)
    T_oe[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T_oe[:3, 3] = cb - T_oe[:3, :3] @ ca
    res = b - (a @ T_oe[:3, :3].T + T_oe[:3, 3])
    known_sigma = sigma[idx][known[idx]]
    out.update(
        baseline_m=round(float(np.hypot(b[:, 0], b[:, 1]).max()), 3),
        rms_m=round(float(np.sqrt((res[:, 0] ** 2 + res[:, 1] ** 2).mean())), 3),
        z_rms_m=round(float(np.sqrt((res[:, 2] ** 2).mean())), 3),
        sigma_m=round(float(np.median(known_sigma)), 3) if len(known_sigma) else None,
    )
    for key, value, limit, bad in (
        ("baseline", out["baseline_m"], "georef_min_baseline_m", "<"),
        ("rms", out["rms_m"], "georef_max_rms_m", ">"),
        ("z_rms", out["z_rms_m"], "georef_max_z_rms_m", ">"),
    ):
        if (value < LIMITS[limit]) if bad == "<" else (value > LIMITS[limit]):
            out["reasons"].append(f"{key}:{value:g}{bad}{LIMITS[limit]:g}")
    if out["reasons"]:
        return out
    T_oecef = T_enu @ T_oe
    out.update(
        status="ok",
        origin_llh=list(origin),
        T_odomworld_enu=_se3(T_oe),
        T_odomworld_ecef=_se3(T_oecef),
        T_world_world_global=_se3(T_oecef @ T[first]),
    )
    return out


def _table(data: bytes, columns: list[str]) -> dict:
    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(data), columns=columns).to_pydict()


def from_run(
    rig_doc: dict, cal: dict, read, start_s: int, duration_s: int, gnss: str | None = None, base_us: int | None = None
) -> dict:
    """One extraction run -> the content of georeference.json. rig_doc = rig.json, cal = the sensors of
    calibration.json, read(rel) = the bytes of a file in the run prefix (None if missing), base_us the drive's time
    base (window_us). A rig with no GNSS gives no_gnss. More than one GNSS and no gnss argument gives insufficient
    (several_gnss_sensors)."""
    ids = sorted(sid for sid, s in rig_doc["sensors"].items() if s["type"] == "gnss")
    if not ids:
        return _doc(status="no_gnss")
    if gnss is None and len(ids) > 1:
        return _doc(reasons=["several_gnss_sensors"])
    gid = gnss or ids[0]
    poses = rig_doc.get("poses")
    odom = read(f"signals/{poses}.parquet") if poses else None
    if odom is None or (cal.get(poses) or {}).get("T_sensor_rig") is None:
        return _doc(gnss_sensor=gid, reasons=["poses:missing"])
    odom = _table(odom, POSE_COLUMNS)
    if len(odom["t_us"]) < 2:
        return _doc(gnss_sensor=gid, reasons=["poses:missing"])
    T_sensor_rig = (cal.get(gid) or {}).get("T_sensor_rig")
    window = window_us(odom["t_us"], start_s, duration_s, base_us)
    if T_sensor_rig is None:
        return _doc(gnss_sensor=gid, window_us=list(window), reasons=[f"no_T_sensor_rig:{gid}"])
    data = read(f"signals/{gid}.parquet")
    fixes = _table(data, FIX_COLUMNS) if data is not None else {c: [] for c in FIX_COLUMNS}
    out = georeference(
        fixes, odom["t_us"], rig_poses(odom, cal[poses]["T_sensor_rig"]), np.asarray(T_sensor_rig, float)[:3, 3], window
    )
    out["gnss_sensor"] = gid
    return out


def main(argv: list[str] | None = None) -> int:
    from ncore_convert import WINDOW_S  # the default window length is the NCore job's

    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "extraction_dir",
        help="recording.py run --out-dir output, or rig.json, calibration.json and signals/ of a recording run prefix",
    )
    ap.add_argument(
        "--start-s", type=int, default=0, help="window start after the first rig pose (`data ncore --start-s`)"
    )
    ap.add_argument("--duration-s", type=int, default=WINDOW_S, help="window length (`data ncore --duration-s`)")
    ap.add_argument("--gnss", help="the GNSS sensor id, when the rig has several")
    ap.add_argument("--out", help="write georeference.json here (it shows where the drive was: keep it with the data)")
    a = ap.parse_args(argv)
    root = Path(a.extraction_dir)

    def read(rel: str) -> bytes | None:
        return (root / rel).read_bytes() if (root / rel).is_file() else None

    try:
        if not (0 <= a.start_s < LIMITS["max_recording_s"] and 0 < a.duration_s <= LIMITS["max_recording_s"]):
            raise ValueError(f"window {a.start_s} s + {a.duration_s} s")
        rig_doc = json.loads(read("rig.json") or b"null")
        cal = json.loads(read("calibration.json") or b"null")
        if not isinstance(rig_doc, dict) or not isinstance(cal, dict):
            raise ValueError("rig.json or calibration.json missing")
        ids = sorted(sid for sid, s in rig_doc["sensors"].items() if s["type"] == "gnss")
        if (a.gnss is not None and a.gnss not in ids) or (a.gnss is None and len(ids) > 1):
            raise ValueError(f"--gnss must name one of the rig's GNSS sensors {ids}")
        doc = from_run(rig_doc, cal["sensors"], read, a.start_s, a.duration_s, a.gnss)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"recording_georef: {e}", file=sys.stderr)
        return 2
    text = json.dumps(doc, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if doc["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
