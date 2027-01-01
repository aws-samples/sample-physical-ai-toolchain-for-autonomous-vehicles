#!/usr/bin/env python3
"""ego_motion.py: how smoothly a vehicle moved over a time window, from its poses.

Standard library only and loaded by path, for Python 3.10 and newer as on the GPU host. One estimator for recorded
and simulated motion, unweighted and with no absolute threshold: compare two series measured the same way.
"""

from __future__ import annotations

import bisect
import math
import statistics

MEASURES = ("acc_lon_rms_mps2", "acc_lat_rms_mps2", "decel_peak_mps2", "jerk_lon_rms_mps3", "yaw_reversals_per_min")
ACCEL_MEASURES = MEASURES[:4]  # from_acceleration's (no yaw)
GAP_US = 500_000  # a gap above this between two samples splits the series
SMOOTH_S = 0.3  # the centred moving average
JERK_MAX_STEP_US = 100_000  # no jerk from a coarser step (AlpaSim's control step)
STEP_SLACK = 1.05  # the clock drift and jitter of a 10 Hz log on that limit
MIN_SPEED_MPS = 2.0  # yaw reversals only at speed (a turn on the spot is no weave)
YAW_RATE_HYST = 0.02  # rad/s of hysteresis, so noise around 0 is no reversal
MIN_AT_SPEED_S = 2.0  # no reversal rate from less time at speed
MAX_SAMPLES = 200_000  # samples of one series (2 h at 30 Hz)
MAX_US = 10**16


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def clean(samples) -> list[tuple]:
    """(t_us, x, y, yaw) samples sorted by time, the last one per time, with the yaw unwrapped.

    ValueError on another form or more than MAX_SAMPLES."""
    by_t: dict = {}
    for n, s in enumerate(samples, 1):
        if n > MAX_SAMPLES:
            raise ValueError(f"more than {MAX_SAMPLES} samples")
        if not (
            isinstance(s, (tuple, list))
            and len(s) == 4
            and type(s[0]) is int
            and 0 <= s[0] <= MAX_US
            and all(_finite(v) for v in s[1:])
        ):
            raise ValueError("a sample is not (t_us, x, y, yaw) with finite numbers")
        by_t[s[0]] = (float(s[1]), float(s[2]), float(s[3]))
    out: list[tuple] = []
    for t in sorted(by_t):
        x, y, yaw = by_t[t]
        out.append((t, x, y, yaw if not out else out[-1][3] + _wrap(yaw - out[-1][3])))
    return out


def native_step(samples: list[tuple]) -> int | None:
    """The median step of clean samples, gaps left out."""
    gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:]) if b[0] - a[0] <= GAP_US]
    return round(statistics.median(gaps)) if gaps else None


def _at(samples: list[tuple], grid: list[int]) -> list:
    """(x, y, yaw) at each grid time by linear interpolation, None outside the samples or in a gap."""
    ts = [s[0] for s in samples]
    out: list = []
    for g in grid:
        i = bisect.bisect_left(ts, g)
        if i < len(ts) and ts[i] == g:
            out.append(samples[i][1:])
        elif 0 < i < len(ts) and ts[i] - ts[i - 1] <= GAP_US:
            a, b = samples[i - 1], samples[i]
            w = (g - a[0]) / (b[0] - a[0])
            out.append(tuple(p + w * (q - p) for p, q in zip(a[1:], b[1:])))
        else:
            out.append(None)
    return out


def _parts(values: list) -> list[list]:
    """The runs of consecutive grid values without a None."""
    parts, cur = [], []
    for v in values:
        if v is None:
            if cur:
                parts.append(cur)
            cur = []
        else:
            cur.append(v)
    return [*parts, cur] if cur else parts


def _smooth(xs: list[float], h: int) -> list[float]:
    """The centred moving average of 2h + 1 values where the full window fits: a shorter one biases the ends."""
    if h <= 0:
        return list(xs)
    k = 2 * h + 1
    return [sum(xs[i - h : i + h + 1]) / k for i in range(h, len(xs) - h)]


def _diff(xs: list[float], dt: float) -> list[float]:
    """Central differences: one value fewer at each end."""
    return [(xs[i + 1] - xs[i - 1]) / (2 * dt) for i in range(1, len(xs) - 1)]


def _rms(xs: list[float]) -> float | None:
    return round(math.sqrt(sum(x * x for x in xs) / len(xs)), 4) if xs else None


def _jerk_step(step_us: int) -> bool:
    return step_us <= JERK_MAX_STEP_US * STEP_SLACK


def _half_width(step_us: int) -> int:
    return int(SMOOTH_S * 1e6 // (2 * step_us))


def measures(parts: list[list], step_us: int) -> dict:
    """MEASURES, n (acceleration values) and seconds over parts of (x, y, yaw) at consecutive grid steps.

    A measure without enough steps is None."""
    dt, h = step_us / 1e6, _half_width(step_us)
    lon: list[float] = []
    lat: list[float] = []
    jerk: list[float] = []
    reversals, at_speed = 0, 0
    for part in parts:
        xs, ys, ws = (_smooth([p[k] for p in part], h) for k in range(3))
        vx, vy, rate = _diff(xs, dt), _diff(ys, dt), _diff(ws, dt)
        sign = 0
        for i, r in enumerate(rate):
            w = ws[i + 1]
            if abs(vx[i] * math.cos(w) + vy[i] * math.sin(w)) < MIN_SPEED_MPS:
                sign = 0
                continue
            at_speed += 1
            now = 1 if r > YAW_RATE_HYST else -1 if r < -YAW_RATE_HYST else 0
            if now and sign and now != sign:
                reversals += 1
            sign = now or sign
        ax, ay = _diff(vx, dt), _diff(vy, dt)
        heads = ws[2:-2]
        al = [a * math.cos(w) + b * math.sin(w) for a, b, w in zip(ax, ay, heads)]
        lat += [b * math.cos(w) - a * math.sin(w) for a, b, w in zip(ax, ay, heads)]
        lon += al
        jerk += _diff(al, dt)
    minutes = at_speed * dt / 60
    return {
        "n": len(lon),
        "seconds": round(len(lon) * dt, 3),
        "acc_lon_rms_mps2": _rms(lon),
        "acc_lat_rms_mps2": _rms(lat),
        "decel_peak_mps2": round(max(0.0, -min(lon)), 4) if lon else None,
        "jerk_lon_rms_mps3": _rms(jerk) if _jerk_step(step_us) else None,
        "yaw_reversals_per_min": round(reversals / minutes, 3) if at_speed * dt >= MIN_AT_SPEED_S else None,
    }


def _grid(start_us: int, end_us: int, step_us: int) -> list[int]:
    """The grid times of [start_us, end_us]. ValueError above MAX_SAMPLES points."""
    if step_us <= 0 or end_us < start_us:
        return []
    if (end_us - start_us) // step_us >= MAX_SAMPLES:
        raise ValueError(f"a grid of more than {MAX_SAMPLES} steps")
    return list(range(start_us, end_us + 1, step_us))


def _window(series: list[list[tuple]], start_us: int, end_us: int) -> tuple[int, int] | None:
    """The part of [start_us, end_us] that every series covers."""
    if not all(series):
        return None
    lo = max([start_us, *(s[0][0] for s in series)])
    hi = min([end_us, *(s[-1][0] for s in series)])
    return (lo, hi) if hi > lo else None


def window(samples, start_us: int, end_us: int) -> dict | None:
    """The measures of one series of poses over [start_us, end_us] at its native step. None without two samples."""
    s = clean(samples)
    w = _window([s], start_us, end_us)
    step = native_step([x for x in s if w and w[0] <= x[0] <= w[1]]) if w else None
    if not step:
        return None
    parts = _parts(_at(s, _grid(w[0], w[1], step)))
    return {
        "estimator": "poses",
        "rms": "unweighted",
        "step_ms": round(step / 1000, 3),
        "window_us": list(w),
        "parts": len(parts),
        "measures": measures(parts, step),
    }


def pair(driver, log, start_us: int, end_us: int) -> dict | None:
    """Driver and log on the shared points of one grid at the coarser native step: no side is interpolated finer
    than it was sampled. None when they share no two grid points."""
    a, b = clean(driver), clean(log)
    w = _window([a, b], start_us, end_us)
    if not w:
        return None
    steps = [native_step([x for x in s if w[0] <= x[0] <= w[1]]) for s in (a, b)]
    if not all(steps):
        return None
    step = max(steps)
    grid = _grid(w[0], w[1], step)
    va, vb = _at(a, grid), _at(b, grid)
    both = [(x, y) if x is not None and y is not None else None for x, y in zip(va, vb)]
    parts = _parts(both)
    if not parts:
        return None
    return {
        "estimator": "poses",
        "rms": "unweighted",
        "step_ms": round(step / 1000, 3),
        "window_us": list(w),
        "parts": len(parts),
        "driver": measures([[p[0] for p in part] for part in parts], step),
        "log": measures([[p[1] for p in part] for part in parts], step),
    }


def from_acceleration(samples, start_us: int, end_us: int) -> dict | None:
    """ACCEL_MEASURES of measured (t_us, a_lon, a_lat), split and smoothed as the poses.

    For one series alone (a controller state, an IMU, CAN) or a cross-check, never as one side of a pair with poses."""
    s = clean((*x, 0.0) if isinstance(x, (tuple, list)) and len(x) == 3 else None for x in samples)
    s = [x for x in s if start_us <= x[0] <= end_us]
    step = native_step(s)
    if not step:
        return None
    dt, h = step / 1e6, _half_width(step)
    lon: list[float] = []
    lat: list[float] = []
    jerk: list[float] = []
    for part in _parts(_at(s, _grid(s[0][0], s[-1][0], step))):
        al = _smooth([p[0] for p in part], h)
        lon += al
        lat += _smooth([p[1] for p in part], h)
        jerk += _diff(al, dt)
    return {
        "n": len(lon),
        "seconds": round(len(lon) * dt, 3),
        "acc_lon_rms_mps2": _rms(lon),
        "acc_lat_rms_mps2": _rms(lat),
        "decel_peak_mps2": round(max(0.0, -min(lon)), 4) if lon else None,
        "jerk_lon_rms_mps3": _rms(jerk) if _jerk_step(step) else None,
    }


def checked(m, names: tuple = MEASURES) -> dict | None:
    """The measures mapping in its checked form, else None: a measures file is a run's claim."""
    if not (
        isinstance(m, dict)
        and type(m.get("n")) is int
        and m["n"] >= 0
        and _finite(m.get("seconds"))
        and all(m.get(k) is None or _finite(m.get(k)) for k in names)
    ):
        return None
    return {"n": m["n"], "seconds": float(m["seconds"]), **{k: m.get(k) for k in names}}
