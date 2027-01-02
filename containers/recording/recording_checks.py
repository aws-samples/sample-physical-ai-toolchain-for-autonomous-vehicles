"""Checks of the operator's recordings, over numpy arrays (docs/design/multi-sensor-ingest.md D6, D7).

The thresholds are in LIMITS only, and the verdict records them so that drives compare. What only NCore needs goes
into ncore_blockers, not the verdict, and timing problems only warn: a drive with an imperfect clock still gets clips.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

# The design's start values, not tuned on real drives: set them again from measured recordings and clocks.
LIMITS = {
    "coverage_min": 0.95,  # share of the recording's span that the sensor's log times cover
    "rate_tolerance": 0.10,  # relative difference of 1 / median(dt) and rate_hz
    "non_monotonic_max": 0.001,  # share of times that go back
    "gap_factor": 3.0,  # nominal periods: a longer interval is a gap
    "max_gap_s": 1.0,
    "max_gap_s_poses": 0.5,  # for the rig's poses sensor
    "min_stamp_us": 946_684_800 * 10**6,  # 2000-01-01T00:00:00Z: an earlier header.stamp is not possible
    "latency_median_ms": [-5.0, 500.0],  # median of log − stamp
    "latency_spread_ms": 200.0,  # p99 − p1 of log − stamp
    "max_sensor_offset_ms": 50.0,  # spread of the per-sensor medians of log − stamp: warns, blocks NCore
    "max_sensor_offset_fail_ms": 1000.0,  # a FAIL above (GPS time against UTC is about 18 s)
    "unconfirmed_delay_max_ms": 100.0,  # most camera delay taken as readout and encoding without a clock check
    "clock_rate_hz": 10.0,  # most frames per second that the clock check decodes
    "clock_excitation_rad_s": 0.1,  # use only intervals with gyro |ω| above this (no signal when straight)
    "clock_min_excited_s": 10.0,  # less usable rotation is inconclusive
    "clock_search_ms": 500,  # ± range of the lag search
    "clock_min_peak": 0.8,  # a lower cross-correlation peak is weak_peak
    "lag_max_ms": 20.0,  # camera-to-IMU offset limit (never below half a frame period)
    "max_recording_s": 3600,  # a longer recording is not read (split it before the upload)
    # Checks of the extraction outputs: set them again on a real rig.
    "optical_max_deg": 60.0,  # max angle of camera +y to rig −z (NCore optical: z fwd, x right, y down)
    "ground_ring_m": [3.0, 20.0],  # horizontal ring around the car of the ground's LiDAR points
    "ground_percentile": 5.0,  # this percentile of the ring's z is the ground (objects above are outliers)
    "max_ground_offset_m": 0.2,  # rig origin to ground (NCore's rig origin is on the ground)
    "poses_min_rate_hz": 10.0,  # the rig's poses are NCore's trajectory
    "lidar_outside_max": 0.01,  # share of frames with point times outside message time ± 1 period (+ tol.)
    "gnss_min_fix_share": 0.9,  # share of messages with a fix (status ≥ STATUS_FIX)
    "gnss_max_sigma_m": 2.0,  # median horizontal σ (the D10 georeference uses no fix above this)
    # GNSS georeference (recording_georef.py): set them again on real drives (D10).
    "georef_min_fixes": 20,
    "georef_min_baseline_m": 30.0,  # min largest horizontal distance from the first fix (else no heading)
    "georef_max_rms_m": 1.5,  # horizontal RMS residual of the fit
    "georef_max_z_rms_m": 3.0,  # height RMS residual (large if odometry's world z is not up)
    # Pose jitter in the NCore window (pose_quality): NuRec uses the poses as given. At 640 px over 61°, 1° is about
    # 10 px. A p95 above 1° puts one frame in twenty 10 px or more off, and one 5° step breaks the frames around it.
    "pose_step_s": 0.1,  # a pose to the first pose this much later
    "pose_jitter_p95_deg": 1.0,  # per step
    "pose_jitter_max_deg": 5.0,
    # The path of the rig poses (pose_path): AlpaSim builds a scene's route from it when it has no map.
    "pose_speed_window_s": 0.5,  # speed: the distance to the pose this much later
    "pose_accel_max_mps2": 8.0,  # a larger speed change in one window is an odometry jump
    "pose_path_step_m": 2.0,  # the path's points this far apart, as a route's waypoints
    "pose_foldback_deg": 120.0,  # a larger turn between two path steps folds back (AlpaSim refuses 150°)
    "pose_bad_pad_s": 0.5,  # the time around a jump or a fold-back that a clean span leaves out
}
MIN_INLIERS = 20  # points to estimate a rotation
MIN_RATES = 3  # rotation rates of a camera for the clock check


class Finding(NamedTuple):
    """One check result: a warning when any of its sensors is required: false. ncore: it stops only NCore."""

    reason: str
    sensors: tuple[str, ...] = ()
    warn: bool = False
    ncore: bool = False


def _warn_ncore(reason: str, sensors: tuple[str, ...] = ()) -> list[Finding]:
    """A warning of the verdict that also blocks NCore (NCore puts every sensor on one clock)."""
    return [Finding(reason, sensors, warn=True), Finding(reason, sensors, ncore=True)]


def sensor_checks(
    sid: str, log_us, stamp_us, rate_hz: float, time_source: str, span_us: int, max_gap_s: float
) -> tuple[dict, list[Finding]]:
    """One sensor's time series -> (values, findings). Coverage uses the log times, the rest the sensor time (a
    header.stamp before min_stamp_us falls back to log time, as in recording.scan). Coverage, rate, gaps and stamp
    warn, and latency warns and blocks NCore."""
    log_us, stamp_us = np.asarray(log_us, np.int64), np.asarray(stamp_us, np.int64)
    n, out, found = len(log_us), {"count": len(log_us)}, []
    if n == 0:
        return out, [Finding(f"required:{sid}:no_messages", (sid,))]
    coverage = min(1.0, float(log_us.max() - log_us.min()) / span_us) if span_us > 0 else 1.0
    out["coverage"] = round(coverage, 4)
    if coverage < LIMITS["coverage_min"]:
        found.append(Finding(f"coverage:{sid}:{coverage:.2f}<{LIMITS['coverage_min']}", (sid,), warn=True))
    header = time_source == "header"
    valid = stamp_us >= LIMITS["min_stamp_us"]
    if header and not valid.all():
        out["bad_stamps"] = int((~valid).sum())
        found.append(Finding(f"stamp:{sid}:{out['bad_stamps']}:log_time", (sid,), warn=True))
    t = np.where(valid, stamp_us, log_us) if header else log_us
    keep = np.ones(n, bool)
    keep[1:] = t[1:] > np.maximum.accumulate(t)[:-1]
    out["non_monotonic"] = int(n - keep.sum())
    if out["non_monotonic"] / n > LIMITS["non_monotonic_max"]:
        found.append(Finding(f"monotonic:{sid}:{out['non_monotonic'] / n:.4f}", (sid,)))
    dt = np.diff(t[keep]) / 1e6
    if len(dt):
        rate = 1.0 / float(np.median(dt))
        lo, hi = rate_hz * (1 - LIMITS["rate_tolerance"]), rate_hz * (1 + LIMITS["rate_tolerance"])
        out["rate_hz"] = round(rate, 3)
        if rate < lo:
            found.append(Finding(f"rate:{sid}:{rate:.1f}<{lo:.1f}", (sid,), warn=True))
        elif rate > hi:
            found.append(Finding(f"rate:{sid}:{rate:.1f}>{hi:.1f}", (sid,), warn=True))
        gaps = dt[dt > LIMITS["gap_factor"] / rate_hz]
        out["gaps"], out["max_gap_s"] = int(len(gaps)), round(float(gaps.max()), 3) if len(gaps) else 0.0
        if out["max_gap_s"] > max_gap_s:
            found.append(Finding(f"gaps:{sid}:{out['max_gap_s']:.1f}s", (sid,), warn=True))
    if header and valid.any():
        latency = (log_us[valid] - stamp_us[valid]) / 1e3
        p1, median, p99 = (float(x) for x in np.percentile(latency, [1, 50, 99]))
        out["latency_ms"] = {"p1": round(p1, 1), "median": round(median, 1), "p99": round(p99, 1)}
        lo, hi = LIMITS["latency_median_ms"]
        if not lo <= median <= hi:
            found += _warn_ncore(f"latency:{sid}:median:{median:.0f}", (sid,))
        if p99 - p1 > LIMITS["latency_spread_ms"]:
            found += _warn_ncore(f"latency:{sid}:spread:{p99 - p1:.0f}", (sid,))
    return out, found


def lidar_sweep_ms(sensor: dict, t_us, end_us) -> float:
    """The median time from a cloud's stamp to its last point: the sweep when the stamp is its start, about 0 when it
    is its end. From 0 to one period."""
    sweep = np.median(np.asarray(end_us, float) - np.asarray(t_us, float)) / 1e3
    return float(np.clip(sweep, 0.0, 1e3 / sensor["rate_hz"]))


def known_delays(
    medians_ms: dict[str, float], cameras, sweeps_ms: dict[str, float], clock: list, unconfirmed: bool = False
) -> dict[str, float]:
    """{sensor: ms}: the part of log − stamp that is no clock offset.

    - A LiDAR logs a cloud after its sweep, and its stamp is often the start: sweeps_ms (lidar_sweep_ms).
    - A camera logs a frame after its readout and encoding. A camera that passes the clock check has the clock of the
      gyro, so its delay is its log − stamp less the gyro's: an offset that both share stays in. The median of these
      delays is the delay of this recorder's cameras. Another camera counts from there, so one with a clock of its own
      still stands out. With no camera that passes, nothing is known.
    - unconfirmed (a low_turning drive): every camera counts, but only a delay from 0 to unconfirmed_delay_max_ms, which
      readout and encoding explain. Above it, nothing is known, and the offset blocks NCore or fails the drive."""
    passed = [r["pair"] for r in clock if unconfirmed or r["status"] == "ok"]
    delays = [medians_ms[c] - medians_ms.get(g, 0.0) for c, g in passed if c in cameras and c in medians_ms]
    camera = float(np.median(delays)) if delays else 0.0
    if unconfirmed and not 0.0 <= camera <= LIMITS["unconfirmed_delay_max_ms"]:
        camera = 0.0
    return {**dict.fromkeys(cameras, camera), **sweeps_ms}


def turning_s(gyro_t_us, gyro_w) -> float:
    """The seconds of a drive with a rotation above clock_excitation_rad_s."""
    t, w = np.asarray(gyro_t_us, float) / 1e6, np.abs(np.asarray(gyro_w, float))
    return round(float(np.diff(t)[w[:-1] > LIMITS["clock_excitation_rad_s"]].sum()), 1)


def low_turning(cameras, measured: dict) -> float | None:
    """The seconds of rotation of a drive that turns too little to check the clock of any camera, else None. Missing
    data is no low turning: the gyro and each camera must cover the drive without a long gap, and each camera must give
    rotation rates."""
    rows = [r for r in measured["clock"] if r["pair"][0] in cameras]
    seconds = measured.get("turning_s")
    if not rows or seconds is None or seconds >= LIMITS["clock_min_excited_s"]:
        return None
    for r in rows:
        if r["status"] != "inconclusive" or r["rates"] < MIN_RATES:
            return None
        for m in (measured["sensors"][sid] for sid in r["pair"]):
            if m.get("coverage", 0.0) < LIMITS["coverage_min"] or m.get("max_gap_s", 0.0) > LIMITS["max_gap_s"]:
                return None
    return seconds


def sensor_offsets(
    medians_ms: dict[str, float], known_ms: dict[str, float] | None = None
) -> tuple[dict, list[Finding]]:
    """The spread of the per-sensor medians of log − stamp, less known_delays. The reason names the sensor farthest
    from their median. The values given back are the medians as measured."""
    out = {sid: round(float(v), 1) for sid, v in medians_ms.items()}
    medians_ms = {sid: v - (known_ms or {}).get(sid, 0.0) for sid, v in medians_ms.items()}
    spread = max(medians_ms.values()) - min(medians_ms.values()) if len(medians_ms) > 1 else 0.0
    if spread <= LIMITS["max_sensor_offset_ms"]:
        return out, []
    ref = float(np.median(list(medians_ms.values())))
    sid = max(medians_ms, key=lambda k: abs(medians_ms[k] - ref))
    reason = f"sensor_offsets:{sid}:{medians_ms[sid] - ref:.0f}"
    if spread > LIMITS["max_sensor_offset_fail_ms"]:
        return out, [Finding(reason, (sid,))]
    return out, _warn_ncore(reason, (sid,))


def checked_offsets(
    medians_ms: dict[str, float], cameras, sweeps_ms: dict[str, float], clock: list, low: bool
) -> tuple[dict, dict, list[Finding]]:
    """(known_delays, the medians, the findings) of sensor_offsets. low (a low_turning drive): an unconfirmed camera
    delay counts only when it explains offsets above the limit. It never makes a result worse."""
    known = known_delays(medians_ms, cameras, sweeps_ms, clock)
    out, found = sensor_offsets(medians_ms, known)
    if found and low:
        assumed = known_delays(medians_ms, cameras, sweeps_ms, clock, unconfirmed=True)
        if not sensor_offsets(medians_ms, assumed)[1]:
            return assumed, out, []
    return known, out, found


def camera_info_checks(cid: str, info: dict) -> list[Finding]:
    """CameraInfo must stay the same for the whole drive, with binning 0 or 1 and no ROI (or the full image)."""
    found = []
    if info["changed"]:
        found.append(Finding(f"calibration:{cid}:camera_info_changed", (cid,)))
    first = info["first"]
    x, y, h, w = first["roi"]
    if (
        any(b not in (0, 1) for b in first["binning"])
        or x
        or y
        or (h, w) not in ((0, 0), (first["height"], first["width"]))
    ):
        found.append(Finding(f"calibration:{cid}:binning_roi", (cid,)))
    return found


def _normalized(pts, cam: dict) -> np.ndarray:
    import cv2

    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    undistort = cv2.fisheye.undistortPoints if cam["model"] == "fisheye" else cv2.undistortPoints
    return undistort(p, cam["K"], cam["D"]).reshape(-1, 2)


def rotation_angle(pts_a, pts_b, cam: dict) -> float | None:
    """Matched points of 2 images -> the camera rotation angle (rad), or None. A change of frame does not change the
    angle, so it needs no extrinsics."""
    import cv2

    if len(pts_a) < MIN_INLIERS:
        return None
    a, b = _normalized(pts_a, cam), _normalized(pts_b, cam)
    E, mask = cv2.findEssentialMat(
        a, b, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.0 / float(cam["K"][0, 0])
    )
    if E is None or E.shape[0] < 3:
        return None
    inliers, R, _, _ = cv2.recoverPose(E[:3], a, b, np.eye(3), mask=mask)
    if inliers < MIN_INLIERS:
        return None
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def camera_rotation(prev: np.ndarray, cur: np.ndarray, cam: dict) -> float | None:
    """The rotation angle of 2 consecutive grey images (Shi–Tomasi corners, pyramidal Lucas–Kanade)."""
    import cv2

    p0 = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8)
    if p0 is None:
        return None
    p1, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    ok = status.reshape(-1) == 1
    return rotation_angle(p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok], cam)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / den if den > 0 else float("nan")


def clock_lag(t0_us, t1_us, rate, gyro_t_us, gyro_w, period_s: float) -> dict:
    """lag_ms = camera time − IMU time, from the rotation speed of a camera (or odometry) and the gyro |ω| (D7).

    The peak of their normalised cross-correlation over ±clock_search_ms, refined with a parabola. Only the intervals
    near a rotation (|ω| above clock_excitation_rad_s) count."""
    t0, t1 = np.asarray(t0_us, float) / 1e6, np.asarray(t1_us, float) / 1e6
    rate, gt = np.asarray(rate, float), np.asarray(gyro_t_us, float) / 1e6
    gw = np.abs(np.asarray(gyro_w, float))
    out = {"lag_ms": None, "peak": None, "seconds": 0.0, "rates": len(rate), "status": "inconclusive"}
    if len(gt) < 2 or len(rate) < MIN_RATES:
        return out
    search = LIMITS["clock_search_ms"] / 1e3
    mid = (t0 + t1) / 2
    excited = gw > LIMITS["clock_excitation_rad_s"]
    span = (gt >= mid.min()) & (gt <= mid.max())
    out["seconds"] = round(float(np.diff(gt, append=gt[-1])[excited & span].sum()), 1)
    if out["seconds"] < LIMITS["clock_min_excited_s"]:
        return out
    count = np.concatenate([[0], np.cumsum(excited)])  # a subtraction counts the rotation samples of a window
    near = count[np.searchsorted(gt, mid + search, "right")] > count[np.searchsorted(gt, mid - search, "left")]
    use = near & (t0 - search >= gt[0]) & (t1 + search <= gt[-1])
    if use.sum() < MIN_RATES:
        return out
    t0, t1, rate = t0[use], t1[use], rate[use]
    cum = np.concatenate([[0.0], np.cumsum(np.diff(gt) * (gw[1:] + gw[:-1]) / 2)])
    dur = t1 - t0
    taus = np.arange(-search, search + 5e-4, 1e-3)
    ncc = np.empty(len(taus))
    for k, tau in enumerate(taus):
        mean = (np.interp(t1 + tau, gt, cum) - np.interp(t0 + tau, gt, cum)) / np.where(dur > 0, dur, 1.0)
        ncc[k] = _ncc(rate, np.where(dur > 0, mean, np.interp(t0 + tau, gt, gw)))
    if np.isnan(ncc).all():
        return out
    k = int(np.nanargmax(ncc))
    shift = 0.0
    if 0 < k < len(taus) - 1 and not np.isnan(ncc[k - 1 : k + 2]).any():
        den = ncc[k - 1] - 2 * ncc[k] + ncc[k + 1]
        shift = 0.5 * (ncc[k - 1] - ncc[k + 1]) / den if den < 0 else 0.0
    lag_ms = -(taus[k] + shift * 1e-3) * 1e3
    out.update(lag_ms=round(float(lag_ms), 1), peak=round(float(ncc[k]), 3))
    if ncc[k] < LIMITS["clock_min_peak"]:
        out["status"] = "weak_peak"
    elif abs(lag_ms) > max(LIMITS["lag_max_ms"], period_s * 500):
        out["status"] = "fail"
    else:
        out["status"] = "ok"
    return out


def clock_findings(pair: tuple[str, str], result: dict) -> list[Finding]:
    a, b = pair
    if result["status"] == "fail":
        return _warn_ncore(f"clock:{a}/{b}:{result['lag_ms']:.0f}ms", pair)
    if result["status"] in ("inconclusive", "weak_peak"):
        return [Finding(f"clock:{a}/{b}:{result['status']}", pair, warn=True)]
    return []


def verdict(findings: list[Finding], rig: dict | None) -> tuple[str, list[str], list[str]]:
    """(PASS | FAIL, reasons, warnings). A finding that is no warning is a reason when all its sensors (or none) are
    required, else a warning. A finding that stops only NCore is in neither."""
    required = {sid for sid, s in (rig or {}).get("sensors", {}).items() if s["required"]}
    reasons, warnings = [], []
    for f in findings:
        if not f.ncore:
            (warnings if f.warn or not all(s in required for s in f.sensors) else reasons).append(f.reason)
    return ("FAIL" if reasons else "PASS"), reasons, warnings


# --- Checks of the extraction outputs (D6) ------------------------------------------------------------------------
def camera_frame(cid: str, entry: dict) -> tuple[dict, list[Finding]]:
    """One camera of calibration.json -> (values, warnings). ncore_convert leaves out a camera with a warning.
    An NCore camera is optical (y down): a +y above optical_max_deg from the rig's −z is a body frame such as
    camera_link, which the rig's frame or transforms fix."""
    out, found = {"down_angle_deg": None}, []
    if entry.get("intrinsics") is None:
        found.append(Finding(f"no_intrinsics_skipped:{cid}", (cid,), warn=True))
    if entry.get("T_sensor_rig") is None:
        return out, found + [Finding(f"no_T_sensor_rig_skipped:{cid}", (cid,), warn=True)]
    y = np.asarray(entry["T_sensor_rig"], float)[:3, 1]
    angle = math.degrees(math.acos(float(np.clip(-y[2] / np.linalg.norm(y), -1.0, 1.0))))
    out["down_angle_deg"] = round(angle, 1)
    if angle > LIMITS["optical_max_deg"]:
        found.append(Finding(f"camera_frame_not_optical_skipped:{cid}", (cid,), warn=True))
    return out, found


def rig_origin(points_rig) -> tuple[dict, list[Finding]]:
    """LiDAR points in the rig frame (N, 3) -> the ground height. NCore's rig origin is on the ground, so an offset
    (such as a rear-axle origin) warns."""
    p = np.asarray(points_rig, float).reshape(-1, 3)
    r = np.hypot(p[:, 0], p[:, 1])
    lo, hi = LIMITS["ground_ring_m"]
    z = p[(r >= lo) & (r <= hi), 2]
    if not len(z):
        return {"ground_z_m": None, "points": 0}, []
    ground = float(np.percentile(z, LIMITS["ground_percentile"]))
    out = {"ground_z_m": round(ground, 3), "points": int(len(z))}
    if abs(ground) > LIMITS["max_ground_offset_m"]:
        return out, [Finding(f"rig_origin_not_on_ground:{ground:.2f}", warn=True)]
    return out, []


def poses_checks(sid: str | None, measured: dict | None, entry: dict | None) -> list[Finding]:
    """The rig's poses. A finding blocks only NCore: the Stage 3 videos do not need the poses."""
    if sid is None:
        return [Finding("poses:missing", ncore=True)]
    m = measured or {}
    if not m.get("count"):
        return [Finding(f"poses:{sid}:no_messages", (sid,), ncore=True)]
    found = []
    rate = m.get("rate_hz", 0.0)
    if rate < LIMITS["poses_min_rate_hz"]:
        found.append(Finding(f"poses:{sid}:rate:{rate:.1f}<{LIMITS['poses_min_rate_hz']:.0f}", (sid,), ncore=True))
    if m.get("max_gap_s", 0.0) > LIMITS["max_gap_s_poses"]:
        found.append(Finding(f"poses:{sid}:gap:{m['max_gap_s']:.1f}s", (sid,), ncore=True))
    if (entry or {}).get("T_sensor_rig") is None:
        found.append(Finding(f"poses:{sid}:no_T_sensor_rig", (sid,), ncore=True))
    return found


def rotation_vectors(R) -> np.ndarray:
    """Rotation matrices (N, 3, 3) -> rotation vectors (N, 3): the axis times the angle (rad)."""
    R = np.asarray(R, float)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    n = np.linalg.norm(v, axis=1)  # 2 sin(angle)
    angle = np.arctan2(n / 2, (np.trace(R, axis1=1, axis2=2) - 1) / 2)
    k = np.full(len(n), 0.5)  # angle / n near 0
    big = n > 1e-12
    k[big] = angle[big] / n[big]
    return v * k[:, None]


def _deg(x: float) -> str:
    return f"{round(x, 1):g}"


def pose_quality(t_us, T_rig_world, gyro_t_us=None, gyro_w=None) -> tuple[list[str], dict | None]:
    """The jitter of the rig poses that NuRec trains on -> (warnings, checks.json pose_quality, or None).

    A step's jitter is its rotation less the rig's own: the gyro's (gyro_w in rad/s, IMU frame), turned into the rig
    frame by a fit over the window (Wahba's problem) so that a wrong IMU T_sensor_rig does not count. Without a gyro, the mean rotation of the
    step and its two neighbours, so that a turn is no jitter. Warnings only."""
    t = np.asarray(t_us, np.int64)
    R = np.asarray(T_rig_world, float)[:, :3, :3]
    step_us = round(LIMITS["pose_step_s"] * 1e6)
    j = np.searchsorted(t, t + step_us)  # the first pose a step or more later
    i, j = np.flatnonzero(j < len(t)), j[j < len(t)]

    def turn(a, b):  # the rotation from pose a to pose b, in the rig frame at a
        return rotation_vectors(np.swapaxes(R[a], 1, 2) @ R[b])

    step, ref, reference = turn(i, j), None, "smooth"
    if gyro_t_us is not None and len(gyro_t_us) >= 2:
        gt, gw = np.asarray(gyro_t_us, np.int64), np.asarray(gyro_w, float)
        cum = np.vstack([np.zeros(3), np.cumsum((gw[1:] + gw[:-1]) / 2 * (np.diff(gt) / 1e6)[:, None], axis=0)])
        inside = (t[i] >= gt[0]) & (t[j] <= gt[-1])
        if inside.sum() >= 3:
            i, j, step = i[inside], j[inside], step[inside]
            g = np.column_stack([np.interp(t[j], gt, cum[:, k]) - np.interp(t[i], gt, cum[:, k]) for k in range(3)])
            u, _, vt = np.linalg.svd(g.T @ step)
            ref, reference = g @ (u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0]) @ vt), "gyro"
    if ref is None:
        h = np.searchsorted(t, t[i] - step_us, side="right") - 1  # the last pose a step or more before
        k = np.searchsorted(t, t[j] + step_us)  # the first pose a step or more after the step
        ok = (h >= 0) & (k < len(t))
        i, j, h, k, step = i[ok], j[ok], h[ok], k[ok], step[ok]
        ref = turn(h, k) * ((t[j] - t[i]) / (t[k] - t[h]))[:, None]
    if len(i) < 3:
        return [], None
    jitter = np.degrees(np.linalg.norm(step - ref, axis=1)) * step_us / (t[j] - t[i])
    q = {
        "reference": reference,
        "step_s": LIMITS["pose_step_s"],
        "steps": int(len(jitter)),
        "median_deg": round(float(np.median(jitter)), 3),
        "p95_deg": round(float(np.percentile(jitter, 95)), 3),
        "max_deg": round(float(jitter.max()), 3),
        "limits": {"p95_deg": LIMITS["pose_jitter_p95_deg"], "max_deg": LIMITS["pose_jitter_max_deg"]},
    }
    if q["p95_deg"] > LIMITS["pose_jitter_p95_deg"] or q["max_deg"] > LIMITS["pose_jitter_max_deg"]:
        return [f"poses:jitter:p95={_deg(q['p95_deg'])}deg,max={_deg(q['max_deg'])}deg"], q
    return [], q


def _spans(times, pad: float) -> list[list[float]]:
    """Sorted times (s) -> the merged spans [a, b] that cover them, each widened by pad."""
    out: list[list[float]] = []
    for x in sorted(times):
        a, b = x - pad, x + pad
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def pose_path(t_us, T_rig_world) -> tuple[list[str], dict | None]:
    """The path of the rig poses -> (warnings, checks.json pose_path, or None). Warnings only: the drive converts.

    Times are seconds from the first pose, as `launch alpasim --start-offset-us`. AlpaSim refuses a recorded route
    through a fold-back, and its route runs from the rollout start to the last pose: clean is the longest span with no
    jump or fold-back."""
    t = np.asarray(t_us, np.int64)
    if len(t) < 3:
        return [], None
    s = (t - t[0]) / 1e6
    xy = np.asarray(T_rig_world, float)[:, :2, 3]
    win = LIMITS["pose_speed_window_s"]
    j = np.searchsorted(s, s + win)
    ok = j < len(s)
    i, j = np.flatnonzero(ok), j[ok]
    speed = np.linalg.norm(xy[j] - xy[i], axis=1) / np.maximum(s[j] - s[i], 1e-6)
    k = np.searchsorted(s[i], s[i] + win)
    ok2 = k < len(i)
    accel = np.abs(speed[k[ok2]] - speed[ok2]) / np.maximum(s[i][k[ok2]] - s[i][ok2], 1e-6)
    jump_t = s[i][ok2][accel > LIMITS["pose_accel_max_mps2"]]
    keep, last = [0], xy[0]
    for n in range(1, len(xy)):
        if np.linalg.norm(xy[n] - last) >= LIMITS["pose_path_step_m"]:
            keep.append(n)
            last = xy[n]
    fold_t = []
    for m in range(1, len(keep) - 1):
        u, w = xy[keep[m]] - xy[keep[m - 1]], xy[keep[m + 1]] - xy[keep[m]]
        c = float(np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w)))
        if np.degrees(np.arccos(np.clip(c, -1, 1))) > LIMITS["pose_foldback_deg"]:
            fold_t.append(round(float(s[keep[m]]), 1))
    pad = LIMITS["pose_bad_pad_s"] + win
    jumps = _spans(jump_t, win)
    bad = _spans([*jump_t, *fold_t], pad)
    edges, prev = [], 0.0
    for a, b in bad:
        edges.append((prev, max(prev, a)))
        prev = max(prev, b)
    edges.append((prev, float(s[-1])))
    # A fold-back after the rollout start still breaks its route: only spans after the last one are clean
    after = max(fold_t) + pad if fold_t else 0.0
    edges = [(a, b) for a, b in edges if a >= after and b > a]
    start, end = max(edges, key=lambda e: e[1] - e[0]) if edges else (None, None)
    out = {
        "step_m": LIMITS["pose_path_step_m"],
        "limits": {"accel_mps2": LIMITS["pose_accel_max_mps2"], "foldback_deg": LIMITS["pose_foldback_deg"]},
        "jumps": [[round(max(0.0, float(a)), 1), round(min(float(s[-1]), float(b)), 1)] for a, b in jumps],
        "foldbacks": fold_t,
        "clean": {"start_s": round(float(start), 1), "end_s": round(float(end), 1)} if edges else None,
        "start_offset_us": int(round(start, 1) * 1e6) if edges else None,
    }
    warnings = []
    if out["jumps"]:
        warnings.append("poses:jump:" + ",".join(f"{a:g}-{b:g}s" for a, b in out["jumps"][:5]))
    if fold_t:
        warnings.append("poses:foldback:" + ",".join(f"{x:g}s" for x in fold_t[:5]))
    return warnings, out


def lidar_timing(lid: str, sensor: dict, t_us, start_us, end_us) -> tuple[dict, list[Finding]]:
    """The rig's point_time, warnings only. Without it, NCore and NuRec only approximate the motion correction. Too
    many frames outside the message time ± 1 period mean a wrong unit, relative_to or clock."""
    if sensor["point_time"] is None:
        return {"point_time": False}, [Finding(f"lidar_timing_approximate:{lid}", (lid,), warn=True)]
    t, start, end = (np.asarray(x, np.int64) for x in (t_us, start_us, end_us))
    period_us = 1e6 / sensor["rate_hz"] * (1 + LIMITS["rate_tolerance"])
    outside = int(((start < t - period_us) | (end > t + period_us)).sum())
    out = {"point_time": True, "frames": int(len(t)), "outside_frame": outside}
    share = outside / len(t) if len(t) else 0.0
    if share > LIMITS["lidar_outside_max"]:
        return out, [Finding(f"lidar_timing:{lid}:outside_frame:{share:.3f}", (lid,), warn=True)]
    return out, []


def gnss_checks(gid: str, status, cov_e, cov_n, cov_type) -> tuple[dict, list[Finding]]:
    """NavSatFix quality, warnings only: the share of fixes and the median horizontal σ of the fixes with a known
    covariance type (D10)."""
    status, cov_type = np.asarray(status, np.int64), np.asarray(cov_type, np.int64)
    if not len(status):
        return {"messages": 0}, []
    var = (np.asarray(cov_e, float) + np.asarray(cov_n, float)) / 2
    fix = status >= 0
    known = fix & (cov_type > 0) & np.isfinite(var) & (var >= 0)
    out = {
        "messages": int(len(status)),
        "fix_share": round(float(fix.mean()), 4),
        "sigma_m": round(float(np.median(np.sqrt(var[known]))), 3) if known.any() else None,
    }
    found = []
    if out["fix_share"] < LIMITS["gnss_min_fix_share"]:
        found.append(Finding(f"gnss:{gid}:fix_share:{out['fix_share']:.2f}", (gid,), warn=True))
    if out["sigma_m"] is None and fix.any():
        found.append(Finding(f"gnss:{gid}:no_covariance", (gid,), warn=True))
    elif out["sigma_m"] is not None and out["sigma_m"] > LIMITS["gnss_max_sigma_m"]:
        found.append(Finding(f"gnss:{gid}:sigma:{out['sigma_m']:.1f}m", (gid,), warn=True))
    return out, found


def ncore_readiness(verdict_: str, findings: list[Finding]) -> tuple[bool, list[str]]:
    """(ncore_ready, ncore_blockers). Only a passed run is ready."""
    blockers = list(dict.fromkeys(f.reason for f in findings if f.ncore))
    return verdict_ == "PASS" and not blockers, blockers


def ncore_input(doc: dict) -> list[str]:
    """The NCore job's verdict.json -> the reasons to refuse. Only a PASS with ncore_ready goes through, so a RUNNING
    run, also a killed one, is refused."""
    if doc.get("verdict") != "PASS":
        return [f"verdict:{doc.get('verdict')}"]
    if doc.get("ncore_ready") is not True:
        return ["not_ncore_ready", *doc.get("ncore_blockers", [])]
    return []
