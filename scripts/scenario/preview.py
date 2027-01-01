#!/usr/bin/env python3
"""The scenario preview's resolved.xosc, tracks.json and verdict. Standard library and defusedxml only.

With a PhysicalAI-AV scene, every preview file is confidential derived data: keep it in the private artifacts bucket
and on the desktop. A refusal holds no map coordinates: the job's log reaches the operator.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import statistics
import sys
from pathlib import Path

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in (_SCRIPTS, os.path.join(_SCRIPTS, "transfer_ncore")):
    sys.path.insert(0, _d)
import map_check  # noqa: E402  (scripts/, as openscenario.py imports it)
import ncore_plan  # noqa: E402  (standard library only)
import openscenario  # noqa: E402
from openscenario import EGO, Refused  # noqa: E402

# The depth and class videos have the frame rate of a Transfer control video
FPS = ncore_plan.SV_FPS
# spec.py's scenario.length_s limit. The measure grows with the square of the length: at this limit the largest spec
# road (6 lanes, 5 km, 8 actors) ends well within stages.SCENARIO_PREVIEW_MIN on 2 vCPUs
MAX_LENGTH_S = 120.0
MAX_JSON_BYTES = 1 << 20  # limit of scenario.json
MAX_MAP_BYTES = 64 << 20  # limit of map.xodr
# key: (unit, (min, max), meaning). spec.py makes its expect.<key> FIELDS rows from this table, so the spec refuses
# what the verdict refuses.
EXPECT_KEYS = {
    "close_ttc_s": ("s", (0.1, 10.0), "a close call below this time to collision"),
    "close_gap_m": ("m", (0.1, 50.0), "a close call below this gap (the Ego front bumper to the actor)"),
    "corridor_m": ("m", (0.5, 20.0), "the width of the Ego lane corridor, centred on the Ego's own path"),
    "cut_in_gap_m": ("m", (0.0, 500.0), "cut_in: an actor that starts outside the corridor comes into it within this"),
    "lead_gap_m": ("m", (0.0, 500.0), "lead_brake: an actor in the corridor within this gap slows down"),
    "brake_drop_mps": ("m/s", (0.0, 50.0), "lead_brake: the speed drop of that actor"),
    "reach_gap_m": ("m", (0.0, 500.0), "stopped_ahead: an actor in the corridor within this gap is stopped"),
    "stopped_mps": ("m/s", (0.0, 50.0), "stopped_ahead: the speed at or below which that actor counts as stopped"),
}
# The thresholds of each expect.kind, the one table of the scenario builder. A kind takes only its own keys.
_CLOSE = {"close_ttc_s": 1.5, "close_gap_m": 2.0, "corridor_m": 3.5}
EXPECT_DEFAULTS = {
    "cut_in": {**_CLOSE, "cut_in_gap_m": 30.0},
    "lead_brake": {**_CLOSE, "lead_gap_m": 60.0, "brake_drop_mps": 3.0},
    "stopped_ahead": {**_CLOSE, "reach_gap_m": 30.0, "stopped_mps": 0.5},
    "none": dict(_CLOSE),
}


# --- resolved.xosc ------------------------------------------------------------------------------------------------
def _is_number(v) -> bool:
    """A finite int or float (JSON's true, false, NaN and Infinity are not)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _number(v, where: str) -> float:
    if not _is_number(v):
        raise Refused([("SCENARIO_JSON", f"{where} must be a number, got {v!r}")])
    return float(v)


def _positive(dims) -> bool:
    """[length, width, height] of numbers above 0."""
    return isinstance(dims, (list, tuple)) and len(dims) == 3 and all(_is_number(x) and x > 0 for x in dims)


def _read(path: Path, limit: int) -> bytes:
    """An input file of at most limit bytes. A larger one is refused before it is read whole."""
    data = openscenario._read(str(path), limit)
    if len(data) > limit:
        raise Refused([("SIZE", f"{path.name} has more than {limit} bytes")])
    return data


def _dims(doc: dict, agents: list[str]) -> dict[str, list[float]]:
    """{actor: [length, width, height]} from scenario.json, for every agent."""
    dims, fails = {}, []
    for i, a in enumerate(doc.get("actors") or []):
        d = a.get("dims") if isinstance(a, dict) else None
        if _positive(d):
            dims[a.get("name")] = [float(x) for x in d]
        else:
            fails.append(("DIMS", f"scenario.json actors[{i}].dims must be [length, width, height] in m, got {d!r}"))
    fails += [
        ("DIMS", f"scenario.json has no actors[].dims for agent {a} of scenario.xosc") for a in agents if a not in dims
    ]
    if fails:
        raise Refused(fails)
    return dims


def ego_lane(lanes: list, xodr_root, lane_no) -> map_check.Lane:
    """ego.lane's lane: 1 = the rightmost right driving lane (negative ID) of the first road outside a junction."""
    for road in xodr_root.findall("road"):
        if (road.get("junction") or "-1") != "-1":
            continue
        right = sorted(
            (ln for ln in lanes if ln.road == road.get("id") and ln.lid < 0 and ln.type == "driving"),
            key=lambda ln: ln.lid,
        )
        if not right:
            continue
        if isinstance(lane_no, bool) or not isinstance(lane_no, int) or not 1 <= lane_no <= len(right):
            raise Refused(
                [("EGO_LANE", f"ego.lane {lane_no!r}: road {road.get('id')} has driving lanes 1 to {len(right)}")]
            )
        return right[lane_no - 1]
    raise Refused([("EGO_LANE", "ego.lane: the map has no road with a right driving lane outside a junction")])


def _reference_point(road, s: float) -> tuple[float, float, float]:
    """The point of a road's reference line at s."""
    xs, ys, zs, _hs, ss = map_check._reference_line(road, [])
    if not xs or not 0 <= s <= ss[-1]:
        end = ss[-1] if ss else 0.0
        raise Refused([("EGO_START", f"ego.start_m {s:g} is outside road {road.get('id')} (0 to {end:g} m)")])
    i = min(max(bisect.bisect_right(ss, s) - 1, 0), len(ss) - 2)
    f = 0.0 if ss[i + 1] == ss[i] else (s - ss[i]) / (ss[i + 1] - ss[i])
    return tuple(a[i] + (a[i + 1] - a[i]) * f for a in (xs, ys, zs))


def lane_path(lane: map_check.Lane, start: tuple, speed: float, stop_s: float) -> list[tuple]:
    """[(t_us, x, y, z, yaw)] along the lane's centre from start at speed (m/s). Refuses a path that leaves the lane
    before stop_s. One step past stop_s keeps esmini's last logged row on the path."""
    step_us = openscenario.CONTROL_TIMESTEP_US
    pts = [lane.pts[0]]
    for p in lane.pts[1:]:
        if math.dist(p[:2], pts[-1][:2]) > 1e-9:  # map_check repeats the joint point of two geometries
            pts.append(p)
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.dist(a[:2], b[:2]))
    q, bi = map_check.project(pts, start)
    d0 = cum[bi] + math.dist(pts[bi][:2], q[:2])
    if d0 + speed * stop_s > cum[-1] + 1e-6:
        raise Refused(
            [
                (
                    "EGO_PATH",
                    f"ego: from start_m at speed_mps the Ego drives {speed * stop_s:.1f} m in {stop_s:g} s, past the "
                    f"end of {lane} ({cum[-1] - d0:.1f} m left): lower start_m, speed_mps or length_s",
                )
            ]
        )
    path = []
    for k in range(math.ceil(stop_s * 1e6 / step_us - 1e-9) + 2):
        d = d0 + speed * k * step_us / 1e6
        j = min(max(bisect.bisect_right(cum, d) - 1, 0), len(pts) - 2)  # past the end: the last segment, extended
        a, b = pts[j], pts[j + 1]
        f = (d - cum[j]) / (cum[j + 1] - cum[j])
        path.append((k * step_us, *(a[i] + (b[i] - a[i]) * f for i in range(3)), math.atan2(b[1] - a[1], b[0] - a[0])))
    return path


def ego_path(xodr_text: str, ego: dict, stop_s: float) -> list[tuple]:
    """The scene-less Ego's path along ego.lane to stop_s. spec.py runs it too, so a spec that the preview would refuse
    does not compile."""
    lanes, mfails, _warns, _roads = map_check.read_map(xodr_text)
    if mfails:  # the rule only: a rule's text can hold map coordinates
        raise Refused([("MAP", f"map.xodr fails map_check.py {rule}") for rule, _ in mfails])
    root = map_check.parse_xml(xodr_text, "map.xodr")
    lane = ego_lane(lanes, root, ego.get("lane"))
    road = next(r for r in root.findall("road") if r.get("id") == lane.road)
    start = _reference_point(road, _number(ego.get("start_m"), "ego.start_m"))
    speed = _number(ego.get("speed_mps"), "ego.speed_mps")
    if speed < 0:
        raise Refused([("EGO_PATH", f"ego.speed_mps {speed:g} must be 0 or more")])
    return lane_path(lane, start, speed, stop_s)


def resolve_preview(compiled_dir, scene=None, work=None, map_path=None) -> bytes:
    """The compiled folder -> resolved.xosc bytes, through openscenario.resolve(), the one writer of resolved files.
    map_path: the job's copy of a spec's S3 map. With a scene (a NuRec USDZ), openscenario.prepare() writes its files
    to work. Raises Refused before esmini runs, also for an expect that verdict() would refuse."""
    d = Path(compiled_dir)
    xosc = _read(d / "scenario.xosc", openscenario.MAX_XOSC_BYTES)
    doc = json.loads(_read(d / "scenario.json", MAX_JSON_BYTES))
    expect_values(doc.get("expect"))
    fails, info = openscenario.check(xosc)
    if fails:
        raise Refused(fails)
    if info["T_s"] > MAX_LENGTH_S:
        raise Refused([("LENGTH", f"scenario.length_s {info['T_s']:g}: the preview runs at most {MAX_LENGTH_S:g} s")])
    if scene is not None:
        if work is None:
            raise ValueError("resolve_preview: a scene needs a work folder (prepare writes its files there)")
        bind = ",".join(f"{e}:{t}" for e, t in (doc.get("bind") or {}).items())
        openscenario.prepare(str(scene), xosc, bind, None, str(work))
        return (Path(work) / "resolved.xosc").read_bytes()
    xodr = _read(Path(map_path) if map_path else d / "map.xodr", MAX_MAP_BYTES)
    path = ego_path(xodr.decode("utf-8"), doc.get("ego") or {}, info["T_s"])
    ego_box = boxes(xosc).get(EGO)
    if ego_box is None or not _positive(ego_box[1]):
        raise Refused([("DIMS", "scenario.xosc declares no Ego BoundingBox with a length, width and height above 0")])
    box = {"centroid": list(ego_box[0]), "dim": list(ego_box[1])}
    return openscenario.resolve(info["root"], info["stop"], _dims(doc, info["agents"]), box, path, 0, info["T_s"])


# --- preview/tracks.json ------------------------------------------------------------------------------------------
def boxes(xosc: bytes) -> dict[str, tuple[tuple, tuple]]:
    """{entity: ((centre x, y, z), (length, width, height))} of each Vehicle BoundingBox. An entity without a box of
    numbers is left out."""
    root = map_check.parse_xml(xosc.decode("utf-8"), "the scenario file")
    out = {}
    for so in root.findall("Entities/ScenarioObject"):
        c, dm = so.find("Vehicle/BoundingBox/Center"), so.find("Vehicle/BoundingBox/Dimensions")
        try:
            out[so.get("name")] = (
                tuple(float(c.get(k)) for k in "xyz"),
                tuple(float(dm.get(k)) for k in ("length", "width", "height")),
            )
        except (AttributeError, TypeError, ValueError):  # no box, an attribute missing, or a $parameter
            continue
    return out


def tracks_json(esmini_csv_text: str, scenario_json: dict, resolved_xosc: bytes) -> dict:
    """esmini.csv -> esmini's run as preview/tracks.json. t: the times where esmini logged every entity. A pose: the
    box centre x and y, esmini's road height z, the heading (rad, -π to π) and the speed (m/s)."""
    actors = {a["name"]: a for a in scenario_json.get("actors") or []}
    names = [EGO, *actors]
    rows = openscenario.read_csv(esmini_csv_text, set(names))
    box = boxes(resolved_xosc)
    by_t = {n: {r[0]: r for r in rows[n]} for n in names}
    t = sorted(set.intersection(*(set(v) for v in by_t.values())))
    poses = {}
    for n in names:
        (cx, cy, _cz), _ = box[n]
        out = []
        for ti in t:
            _, x, y, z, h, v = by_t[n][ti]
            c, s = math.cos(h), math.sin(h)
            out.append(
                [
                    round(x + c * cx - s * cy, 4),
                    round(y + s * cx + c * cy, 4),
                    round(z, 4),
                    round(map_check.wrap(h), 6),
                    round(v, 4),
                ]
            )
        poses[n] = out
    steps = [b - a for a, b in zip(t, t[1:])]
    return {
        "schema": 1,
        "dt_s": round(statistics.median(steps), 6) if steps else 0.0,
        "entities": {
            n: {
                "type": "car" if n == EGO else str(actors[n].get("type") or "car"),
                "dims": [round(x, 4) for x in box[n][1]],
                "role": "ego" if n == EGO else "actor",
            }
            for n in names
        },
        "t": [round(x, 6) for x in t],
        "poses": poses,
    }


def frame_times(tracks: dict, fps: int = FPS) -> list[float]:
    """The video frame times: every 1 / fps from the first row of tracks to the last."""
    t0, t1 = tracks["t"][0], tracks["t"][-1]
    return [round(t0 + k / fps, 6) for k in range(math.floor((t1 - t0) * fps + 1e-6) + 1)]


def pose_at(tracks: dict, name: str, t: float) -> tuple[float, float, float, float, float]:
    """(x, y, z, yaw, speed) of an entity at t, linear between rows. The heading turns the short way."""
    ts, rows = tracks["t"], tracks["poses"][name]
    if t <= ts[0] or len(ts) == 1:
        return tuple(rows[0])
    if t >= ts[-1]:
        return tuple(rows[-1])
    i = bisect.bisect_right(ts, t) - 1
    a, b = rows[i], rows[i + 1]
    f = (t - ts[i]) / (ts[i + 1] - ts[i])
    return (
        *(a[k] + (b[k] - a[k]) * f for k in range(3)),
        a[3] + map_check.wrap(b[3] - a[3]) * f,
        a[4] + (b[4] - a[4]) * f,
    )


# --- preview/verdict.json -----------------------------------------------------------------------------------------
def expect_values(expect: dict | None) -> tuple[str, dict]:
    """(kind, thresholds): EXPECT_DEFAULTS of expect.kind with the keys that expect sets. Refuses an unknown kind or
    key, or a value outside its EXPECT_KEYS range."""
    expect = dict(expect or {})
    kind = expect.pop("kind", "none")
    if not isinstance(kind, str) or kind not in EXPECT_DEFAULTS:
        raise Refused([("EXPECT", f"expect.kind {kind!r}: one of {', '.join(EXPECT_DEFAULTS)}")])
    values = dict(EXPECT_DEFAULTS[kind])
    for k, v in expect.items():
        if k not in values:
            raise Refused([("EXPECT", f"expect.{k}: kind {kind} takes {', '.join(sorted(values))}")])
        unit, (lo, hi), _ = EXPECT_KEYS[k]
        if not _is_number(v) or not lo <= v <= hi:
            raise Refused([("EXPECT", f"expect.{k} must be a number of {lo:g} to {hi:g} {unit}, got {v!r}")])
        values[k] = float(v)
    return kind, values


def _corners(x: float, y: float, yaw: float, length: float, width: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + c * dx - s * dy, y + s * dx + c * dy)
        for dx, dy in (
            (length / 2, width / 2),
            (-length / 2, width / 2),
            (-length / 2, -width / 2),
            (length / 2, -width / 2),
        )
    ]


def _overlap(a: list, b: list) -> bool:
    """Two rectangles overlap (or touch): no edge normal of either separates them."""
    for poly in (a, b):
        for (px, py), (qx, qy) in zip(poly, poly[1:] + poly[:1]):
            nx, ny = qy - py, px - qx
            pa, pb = [nx * x + ny * y for x, y in a], [nx * x + ny * y for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


# The shortest step of the Ego's path: poses are rounded to 0.1 mm, so a shorter step's direction is noise
PATH_STEP_M = 0.1


class _EgoPath:
    """The Ego's own path, the centre line of the Ego lane corridor. project() gives s along it and d across it (+ =
    left). Its end segments extend past its ends. s[i]: pose i's distance along it."""

    def __init__(self, poses: list):
        self.pts, self.cum, self.s = [], [], []
        for x, y, *_ in poses:
            step = math.hypot(x - self.pts[-1][0], y - self.pts[-1][1]) if self.pts else None
            if step is None or step >= PATH_STEP_M:
                self.cum.append(self.cum[-1] + step if self.pts else 0.0)
                self.pts.append((x, y))
                step = 0.0
            self.s.append(self.cum[-1] + step)
        if len(self.pts) == 1:  # the Ego moves less than PATH_STEP_M: its heading gives the direction
            yaw = poses[0][3]
            self.pts.append((self.pts[0][0] + math.cos(yaw), self.pts[0][1] + math.sin(yaw)))
            self.cum.append(1.0)

    def project(self, p) -> tuple[float, float, float]:
        best, last = None, len(self.pts) - 2
        for k, ((ax, ay), (bx, by)) in enumerate(zip(self.pts, self.pts[1:])):
            dx, dy = bx - ax, by - ay
            seg = math.hypot(dx, dy)
            u = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (seg * seg)
            u = min(u, 1.0) if k < last else u
            u = max(u, 0.0) if k > 0 else u
            dist = math.hypot(p[0] - ax - u * dx, p[1] - ay - u * dy)
            if best is None or dist < best[0]:
                best = (dist, self.cum[k] + u * seg, (dx * (p[1] - ay) - dy * (p[0] - ax)) / seg, math.atan2(dy, dx))
        return best[1:]


MIN_CLOSING_MPS = 1e-3  # a closing speed at or below this gives no TTC


def _place(line: _EgoPath, x: float, y: float, h: float, length: float, width: float) -> tuple:
    """A box on the Ego's path: (s, d, half extents lon and lat along and across it, heading rel to it)."""
    s, d, heading = line.project((x, y))
    rel = map_check.wrap(h - heading)
    lon = abs(length / 2 * math.cos(rel)) + abs(width / 2 * math.sin(rel))
    lat = abs(length / 2 * math.sin(rel)) + abs(width / 2 * math.cos(rel))
    return s, d, lon, lat, rel


def measure(tracks: dict, kind: str, ex: dict, path: list | None = None) -> dict:
    """The verdict's measure of a tracks.json document (Route B uses it too). Gap and TTC go from the Ego's front
    bumper, along its own path, to the actors in the corridor ahead. path: the Ego rows to measure along, when tracks
    holds a part of the run (Route B) or the braking Ego (brake_run)."""
    ents = tracks["entities"]
    ego_name = next(n for n, e in ents.items() if e["role"] == "ego")
    ego, (el, ew, _eh) = tracks["poses"][ego_name], ents[ego_name]["dims"]
    line, half = _EgoPath(ego if path is None else path), ex["corridor_m"] / 2
    actors = [n for n, e in ents.items() if e["role"] == "actor"]
    m = dict.fromkeys(("min_gap_m", "t_min_gap_s", "min_ttc_s", "t_min_ttc_s", "collision", "t_collision_s"))
    m["rule"] = kind == "none"
    outside0, vmax = {}, {}
    for i, t in enumerate(tracks["t"]):
        xe, ye, _ze, he, ve = ego[i]
        se = line.s[i] if path is None else line.project((xe, ye))[0]
        ego_box = _corners(xe, ye, he, el, ew)
        for a in actors:
            x, y, _z, h, v = tracks["poses"][a][i]
            length, width, _ = ents[a]["dims"]
            s, d, lon, lat, rel = _place(line, x, y, h, length, width)
            outside0.setdefault(a, abs(d) >= half)
            if m["collision"] is None and _overlap(ego_box, _corners(x, y, h, length, width)):
                m["collision"], m["t_collision_s"] = a, t
            if abs(d) - lat >= half or s <= se:  # not in the corridor ahead of the Ego
                continue
            gap = max(0.0, s - lon - (se + el / 2))
            if m["min_gap_m"] is None or gap < m["min_gap_m"]:
                m["min_gap_m"], m["t_min_gap_s"] = gap, t
            closing = ve - v * math.cos(rel)
            if closing > MIN_CLOSING_MPS and (m["min_ttc_s"] is None or gap / closing < m["min_ttc_s"]):
                m["min_ttc_s"], m["t_min_ttc_s"] = gap / closing, t
            if kind == "cut_in" and outside0[a] and abs(d) < half and gap <= ex["cut_in_gap_m"]:
                m["rule"] = True
            elif kind == "lead_brake" and gap <= ex["lead_gap_m"]:
                vmax[a] = max(vmax.get(a, v), v)
                m["rule"] = m["rule"] or vmax[a] - v >= ex["brake_drop_mps"]
            elif kind == "stopped_ahead" and gap <= ex["reach_gap_m"] and v <= ex["stopped_mps"]:
                m["rule"] = True
    return m


# The videos' Ego brakes when an actor in the corridor ahead comes within BRAKE_TTC_S (more at speed), or REACTION_S
# after an actor ahead within LEAD_HEADWAY_S slows by more than LEAD_SLOWS_MPS2 over LEAD_WINDOW_S. It then slows at
# BRAKE_MPS2 to BRAKE_TO of the nearest actor's lowest speed and never speeds up again (docs/scenario-builder.md).
BRAKE_TTC_S = 2.0
BRAKE_MPS2 = 6.0
BRAKE_TO = 0.8
LEAD_SLOWS_MPS2 = 2.0
LEAD_WINDOW_S = 0.5
LEAD_HEADWAY_S = 3.0
REACTION_S = 0.75


def _on_path(P: list, S: list, s: float, v: float) -> list:
    """The Ego's pose s metres along rows P (at the distances S), at speed v."""
    j = min(max(bisect.bisect_right(S, s) - 1, 0), len(S) - 2)
    f = 0.0 if S[j + 1] <= S[j] else min(max((s - S[j]) / (S[j + 1] - S[j]), 0.0), 1.0)
    a, b = P[j], P[j + 1]
    return [
        *(round(a[k] + (b[k] - a[k]) * f, 4) for k in range(3)),
        round(map_check.wrap(a[3] + map_check.wrap(b[3] - a[3]) * f), 6),
        round(v, 4),
    ]


def brake_run(tracks: dict, scenario_json: dict) -> tuple[dict, dict]:
    """esmini's run with the braking Ego above, never faster than esmini's Ego nor past it -> (tracks.json, the
    verdict's shown block). It is measured along esmini's Ego rows, so the corridor follows the lane past a stop on a
    curve."""
    kind, ex = expect_values(scenario_json.get("expect"))
    ents, t = tracks["entities"], tracks["t"]
    ego = next(n for n, e in ents.items() if e["role"] == "ego")
    P, el = tracks["poses"][ego], ents[ego]["dims"][0]
    actors = [n for n, e in ents.items() if e["role"] == "actor"]
    line, half = _EgoPath(P), ex["corridor_m"] / 2
    S = line.s  # esmini's Ego distance along its path
    rows, t_brake, t_seen, slow, target, seen = [], None, None, None, None, {}
    s = v = 0.0
    for i in range(len(t)):
        if t_brake is None:
            s, v = S[i], P[i][4]
            rows.append(P[i])
        else:
            rows.append(_on_path(P, S, s, v))
        if i == len(t) - 1:
            break
        ahead = []  # (gap, speed along the path, actor) in the corridor ahead, as measure() picks them
        for n in actors:
            x, y, _z, h, va = tracks["poses"][n][i]
            length, width, _ = ents[n]["dims"]
            sa, d, lon, lat, rel = _place(line, x, y, h, length, width)
            if abs(d) - lat < half and sa > s:
                ahead.append((max(0.0, sa - lon - (s + el / 2)), va * math.cos(rel), n))
        if t_brake is None:
            limit = max(BRAKE_TTC_S, v / (2 * BRAKE_MPS2) + 0.5)
            if any(v - va > MIN_CLOSING_MPS and g / (v - va) < limit for g, va, _ in ahead):
                t_brake = t[i]
            for n in set(seen) - {n for _, _, n in ahead}:  # out of sight: its speed history starts again
                del seen[n]
            for g, va, n in ahead:
                hist = seen.setdefault(n, [])
                hist.append((t[i], va))
                while len(hist) > 1 and hist[1][0] <= t[i] - LEAD_WINDOW_S + 1e-9:
                    hist.pop(0)
                slows = hist[0][0] <= t[i] - LEAD_WINDOW_S + 1e-9 and hist[0][1] - va > LEAD_SLOWS_MPS2 * LEAD_WINDOW_S
                if t_seen is None and slows and g < LEAD_HEADWAY_S * v:
                    t_seen, slow = t[i], n
            if t_brake is None and t_seen is not None and t[i] >= t_seen + REACTION_S - 1e-9:
                if slow in {n for _, _, n in ahead}:
                    t_brake = t[i]
                else:  # it left the corridor before the Ego reacted: watch again
                    t_seen = slow = None
        if t_brake is not None:
            if ahead:
                target = min(v if target is None else target, BRAKE_TO * max(min(ahead)[1], 0.0))
            dt = t[i + 1] - t[i]
            new = max(0.0, min(v, max(v if target is None else target, v - BRAKE_MPS2 * dt), P[i + 1][4]))
            s, v = min(s + (v + new) / 2 * dt, S[i + 1]), new
    shown = {**tracks, "poses": {**tracks["poses"], ego: rows}, "ego_path": P}
    m = measure(shown, kind, ex, path=P)
    return shown, {
        "t_brake_s": _r(t_brake),
        "collision": m["collision"],
        "t_collision_s": _r(m["t_collision_s"]),
        "min_gap_m": _r(m["min_gap_m"]),
        "min_ttc_s": _r(m["min_ttc_s"]),
        "t_min_ttc_s": _r(m["t_min_ttc_s"]),
    }


RULE_TEXT = {
    "cut_in": "no actor that starts outside the Ego lane comes into it within {cut_in_gap_m:g} m ahead of the Ego",
    "lead_brake": "no actor in the Ego lane within {lead_gap_m:g} m ahead slows down by {brake_drop_mps:g} m/s",
    "stopped_ahead": "no actor at {stopped_mps:g} m/s or less is in the Ego lane within {reach_gap_m:g} m ahead",
}


def _r(v, digits: int = 3):
    return None if v is None else round(v, digits)


def verdict(tracks: dict, log_text: str, scenario_json: dict, fps: int = FPS) -> dict:
    """preview/verdict.json of esmini's run, the Ego that does nothing. The job adds brake_run()'s shown block."""
    kind, ex = expect_values(scenario_json.get("expect"))
    starts, missing = openscenario.event_times(log_text, list(scenario_json.get("events") or []))
    m = measure(tracks, kind, ex)
    if missing:
        label, reason = "missed", f"event(s) {', '.join(missing)} never started in esmini (no start line in esmini.log)"
    elif m["collision"]:  # a crash is kept, also when it is not the situation of expect.kind
        t, a = m["t_collision_s"], m["collision"]
        label = "collision"
        reason = f"the boxes of {EGO} and {a} overlap at {t:.2f} s (the preview's Ego keeps its path and speed)"
    elif not m["rule"]:
        label, reason = "missed", f"{kind}: " + RULE_TEXT[kind].format(**ex)
    else:
        close = []
        if m["min_ttc_s"] is not None and m["min_ttc_s"] < ex["close_ttc_s"]:
            close.append(f"min TTC {m['min_ttc_s']:.2f} s < {ex['close_ttc_s']:g} s")
        if m["min_gap_m"] is not None and m["min_gap_m"] < ex["close_gap_m"]:
            close.append(f"min gap {m['min_gap_m']:.2f} m < {ex['close_gap_m']:g} m")
        label = "close_call" if close else "met"
        reason = "; ".join(close) or f"{kind}: the expected situation happened, with no close call"
    frames = frame_times(tracks, fps)
    return {
        "schema": 1,
        "label": label,
        "keep": label != "missed",
        "reason": reason,
        "kind": kind,
        "min_gap_m": _r(m["min_gap_m"]),
        "min_ttc_s": _r(m["min_ttc_s"]),
        "t_min_ttc_s": _r(m["t_min_ttc_s"]),
        "event_starts": {k: _r(v) for k, v in starts.items()},
        "missed_events": missing,
        "fps": fps,
        "window_s": [frames[0], frames[-1]],
        "sha256": dict(scenario_json.get("sha256") or {}),
    }
