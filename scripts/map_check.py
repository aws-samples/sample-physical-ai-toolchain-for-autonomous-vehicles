#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation (the parts adapted from NVlabs/alpasim at 0fceec9ebc91:
# runtime/route_generator.py, eval/scorers/offroad.py, utils_rs/src/polyline.rs); modified by Amazon (scripts/NOTICE)
"""map_check.py — check the OpenDRIVE map (SCENE_MAP) for a scene of your own with the same rules as AlpaSim,
before the GPU setup.

  python3 -I map_check.py <scene.usdz> <map.xodr> [--start-us N] [--add]
    (a python3 with defusedxml: MAP_TOOLS_PYTHON of fetch_verified.sh install_map_tools, or the CLI's own Python)
    Exit codes: 0 = PASS / 1 = FAIL (the rule name and the pose) / 2 = unreadable input
    --add: on PASS, write map.xodr into the USDZ in place (and an identity T_world_base if there is none)
  `map check --scene-usdz <local .usdz> --scene-map <local .xodr> [--start-offset-us <us>]`
    The same check in the CLI, without AWS, before an upload.
    A scene made from PhysicalAI-AV is confidential derived data: read it from /mnt/runs on the desktop, and do not
    copy it to another machine.

This file re-implements in standard-library Python:
  - the rule of AlpaSim 0fceec9 RouteGeneratorMap (runtime/route_generator.py) that matches every recorded pose to a
    lane (the heading of a pose is its rig yaw) and keeps the projections of one lane in its direction,
  - the rule that projects the ego onto the route at each step (RouteGenerator.generate_route,
    utils_rs/src/polyline.rs),
  - the rule of the off-road scorer that compares the ego box with the lanes (eval/scorers/offroad.py),
  - the OpenDRIVE reading of trajdata a0c1310 (dataset_specific/xodr, maps; unchanged at 64b4baec, the trajdata
    that AlpaSim 0fceec9 pins).
It follows the upstream code as it is, so that the result is the same as in AlpaSim.
Map contract: docs/nurec-alpasim-extras.md §8
Apache License 2.0: adapted from AlpaSim and trajdata, modified by Amazon (scripts/NOTICE).
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
import zipfile
from typing import Any

# trajdata a0c1310 (64b4baec, AlpaSim 0fceec9's pin, adds only a faster MADS parquet loader: same XODR reading)
XODR_RESOLUTION_M = 0.5  # populate_vector_map_from_xodr(resolution=0.5)
MAX_POLYLINE_POINT_DIST = 2.0  # vector_map_export: interpolate lane centre lines to this spacing
MAX_HEADING_ERROR = math.pi / 8  # default of VectorMap.get_current_lane
HEADING_WEIGHT = 0.1  # cost in current_lane_inds = distance + 0.1 x heading difference
# AlpaSim 0fceec9 (runtime/route_generator.py, utils/alpasim_utils/artifact.py)
MAX_DIST_M = 4.0  # get_current_lane(max_dist=4.0) in _determine_waypoints
OFF_MAP_THRESHOLD_M = 10.0
DOWNSAMPLE_MIN_DISTANCE_M = 0.2
BAD_LANE_CONNECTION_ANGLE_THRESHOLD_DEG = 150.0
FOLDBACK_MIN_SEGMENT_M = 1e-3  # short segments that sanity_check_waypoints_for_foldback skips
ROUTE_LOOKAHEAD_DISTANCE_M = 80.0  # if the route past the ego projection is shorter, extend it on successor lanes
MAP_DIRS = ("map_data/", "clipgt/", "fastmap/")  # maps that artifact.py reads before map.xodr
# AlpaSim 0fceec9 (utils_rs/src/polyline.rs: project_point_impl of the route Polyline; 3-D, nearest segment, on a tie
# the earlier segment)
DEGENERATE_SEGMENT_M = 1e-6  # a shorter segment compares by the distance to its start point
# AlpaSim 0fceec9 (eval/scorers/offroad.py, RAABB of eval/data.py, wizard/configs/base_config.yaml)
OFFROAD_LANE_RADIUS_M = 6.0  # get_current_lane(max_dist=6, max_heading_error=2π) of _compute_off_lane
VEHICLE_SHRINK_FACTOR = 0.02  # eval.vehicle.vehicle_shrink_factor: shrink box length and width by this fraction
VEHICLE_CORNER_ROUNDNESS = 0.5  # eval.vehicle.vehicle_corner_roundness: corner radius = this x shrunk short side / 2
FORCE_GT_DURATION_US = 1_700_000  # simulation_config.force_gt_duration_us (shortest of the bundled driver configs);
# scoring starts after it
# values of this check only
MAX_LANE_LENGTH_M = 20_000.0  # limit per road or lane: a broken arc can make a huge lane, and the check
# would not end
OWN_SCENE_START_OFFSET_US = 600_000  # default START_OFFSET_US of scripts/own_scene.sh (clip from time 0)
ROUTE_SNAP_AHEAD_M = 10.0  # if the route this far ahead comes near the ego, the projection can jump there
ROUTE_SNAP_MARGIN_M = 2.0  # margin for the real ego moving off the recorded pose
BOX_STEP_M = 0.1  # check the ego box outline at points this far apart
IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


class Unreadable(Exception):
    """The input cannot be read (exit code 2)."""


# An element of a tree from parse_xml (xml.etree's Element). This file, map_georef.py and openscenario.py parse XML
# only in parse_xml.
Element = Any


def _defused():
    """defusedxml and its ElementTree module, imported when XML is parsed, so the functions that parse nothing
    (openscenario.py env) run without it. Unreadable (exit code 2, not a rule failure) for a Python without it."""
    try:
        import defusedxml
        import defusedxml.ElementTree
    except ImportError:
        raise Unreadable(
            f"defusedxml is not installed for {sys.executable}: pip install -e . (the CLI's Python), or "
            "the MAP_TOOLS_PYTHON of fetch_verified.sh install_map_tools"
        ) from None
    return defusedxml, defusedxml.ElementTree


def parse_xml(text: str, what: str) -> Element:
    """The root element of an XML text, parsed with defusedxml (the pip set pins/pip/map-tools): a DTD, an entity and
    an external reference are refused, so nothing expands. Unreadable("<what> is not XML (…)") if it is not XML."""
    dx, et = _defused()
    try:
        return et.fromstring(text, forbid_dtd=True)
    except (et.ParseError, dx.DefusedXmlException) as e:
        raise Unreadable(f"{what} is not XML ({e})")


def sub_element(parent: Element, tag: str, attrib: dict | None = None, **extra: str) -> Element:
    """ElementTree's SubElement: a new last child of parent, made by parent.makeelement (the parent's own class)."""
    child = parent.makeelement(tag, {**(attrib or {}), **extra})
    parent.append(child)
    return child


def xml_bytes(root: Element, **kw) -> bytes:
    """ElementTree's tostring (defusedxml.ElementTree has it)."""
    return _defused()[1].tostring(root, **kw)


class Lane:
    def __init__(self, road: str, lid: int, type_: str, pts: list, edges: tuple = ([], [])):
        self.road, self.lid, self.type = road, lid, type_
        self.pts = pts  # centre line [(x, y, z)] (interpolated = the same points as AlpaSim's KD tree)
        self.edges = edges  # (inner edge, outer edge) [(x, y)]: trajdata left_edge / right_edge (lane polygon)
        self.hdg: list = []
        self.next: set = set()  # indices of successor lanes (index in lanes = read order)

    def __str__(self) -> str:
        return f"road {self.road} lane {self.lid}"


def wrap(a: float) -> float:
    """angle_wrap of trajdata: [-π, π)"""
    return (a + math.pi) % (2 * math.pi) - math.pi


# --- OpenDRIVE (as trajdata a0c1310 reads it) ----------------------------------------------------------------
def _records(elems: list, s0: float = 0.0, s_key: str = "s") -> list:
    return [(s0 + float(e.attrib[s_key]), *(float(e.attrib[k]) for k in "abcd")) for e in elems]


def _cubic(recs: list):
    """A list of cubics (s, a, b, c, d) -> a function of s.

    It uses the last record at or before s, or else the first one (searchsorted(right) - 1, stopped at 0).
    """
    recs = sorted(recs, key=lambda r: r[0])
    starts = [r[0] for r in recs]

    def at(s: float) -> float:
        s0, a, b, c, d = recs[max(bisect.bisect_right(starts, s) - 1, 0)]
        ds = s - s0
        return a + b * ds + c * ds * ds + d * ds**3

    return at


def _reference_line(road: Element, fails: list) -> tuple[list, list, list, list, list]:
    """sample_centerline: max(2, ceil(L / 0.5)) points per geometry, both ends included, so a joint point appears
    twice. Only line and arc. z comes from elevationProfile (0 if none)."""
    rid = road.get("id")
    elev = _records(road.findall("elevationProfile/elevation"))
    z_at = _cubic(elev) if elev else (lambda s: 0.0)
    xs, ys, zs, hs, ss = [], [], [], [], []
    cum = 0.0
    pv = road.find("planView")
    for gi, g in enumerate(pv.findall("geometry") if pv is not None else []):
        length, x0, y0, h0 = (float(g.attrib[k]) for k in ("length", "x", "y", "hdg"))
        arc = g.find("arc")
        if g.find("line") is None and arc is None:
            # trajdata at AlpaSim's pin reads <line> and <arc> geometries; the check accepts only those.
            tag = next((c.tag for c in g), "none")
            fails.append(
                (
                    "GEOMETRY",
                    f"road {rid} geometry {gi} (s={g.get('s')}) is <{tag}>, not <line> or <arc>: "
                    "the map must use only <line> and <arc> geometries, the ones that trajdata at AlpaSim's pin reads",
                )
            )
            continue
        n = max(2, math.ceil(length / XODR_RESOLUTION_M))
        sv = [length * i / (n - 1) for i in range(n)]
        k = 0.0 if g.find("line") is not None else float(arc.attrib["curvature"])
        if abs(k) < 1e-6:
            pts = [(x0 + math.cos(h0) * s, y0 + math.sin(h0) * s, h0) for s in sv]
        else:
            r = abs(1.0 / k)
            c = h0 + (math.pi / 2 if k > 0 else -math.pi / 2)
            cx, cy = x0 + math.cos(c) * r, y0 + math.sin(c) * r
            a0 = h0 - math.pi / 2 + (math.pi if k < 0 else 0.0)
            pts = [(cx + math.cos(a0 + s * k) * r, cy + math.sin(a0 + s * k) * r, h0 + s * k) for s in sv]
        for (x, y, h), s in zip(pts, sv):
            xs.append(x)
            ys.append(y)
            zs.append(z_at(cum + s))
            hs.append(h)
            ss.append(cum + s)
        cum += length
    return xs, ys, zs, hs, ss


def _road_lanes(road: Element, geoms: dict, fails: list, warns: list) -> None:
    """process_road: right lanes (negative ID) run in the s direction, left lanes (positive) the other way.

    Widths add up from the inner side to the outer side. Every lane except a sidewalk is a lane, and AlpaSim routes on
    it also when it is not of type driving. One lane ID is one lane over all laneSections (the s of a width = the s of
    the section + sOffset).
    """
    rid = road.attrib["id"]
    lanes_el = road.find("lanes")
    if lanes_el is None or lanes_el.find("laneSection") is None:
        return
    total = sum(float(g.attrib["length"]) for g in road.findall("planView/geometry"))
    if not total <= MAX_LANE_LENGTH_M:
        fails.append(("MAX_LANE_LENGTH_M", f"road {rid} is {total:g} m long (limit {MAX_LANE_LENGTH_M:g} m)"))
        return
    xs, ys, zs, hs, ss = _reference_line(road, fails)
    if not xs:
        return
    offsets = _records(lanes_el.findall("laneOffset"))
    if offsets:
        t_at = _cubic(offsets)
        t = [t_at(s) for s in ss]
        if any(t):
            xs = [x - ti * math.sin(h) for x, ti, h in zip(xs, t, hs)]
            ys = [y + ti * math.cos(h) for y, ti, h in zip(ys, t, hs)]
    widths, types, seen = {}, {}, {}
    sections = lanes_el.findall("laneSection")
    for sec in sections:
        s0 = float(sec.get("s", "0"))
        for side in ("left", "right"):
            side_el = sec.find(side)
            for ln in side_el.findall("lane") if side_el is not None else []:
                lid = int(ln.attrib["id"])
                types.setdefault(lid, ln.get("type", "none").lower())
                seen[lid] = seen.get(lid, 0) + 1
                ws = _records(ln.findall("width"), s0, "sOffset")
                if ws:
                    widths.setdefault(lid, []).extend(ws)
    partial = sorted(lid for lid in widths if seen[lid] < len(sections))
    if partial:
        warns.append(
            (
                "LANE_SECTIONS",
                f"road {rid}: lane(s) {partial} are not in every laneSection: trajdata reads "
                "each lane ID as one lane over the whole road, its first or last width extended",
            )
        )
    for left, ids in (
        (True, sorted(lid for lid in widths if lid > 0)),
        (False, sorted((lid for lid in widths if lid < 0), reverse=True)),
    ):
        ex, ey, ez, eh = (xs[::-1], ys[::-1], zs[::-1], hs[::-1]) if left else (xs, ys, zs, hs)
        for lid in ids:
            w_at = _cubic(widths[lid])
            w = [w_at(s) for s in (ss[::-1] if left else ss)]
            sign = 1 if lid > 0 else -1
            ox = [x - sign * wi * math.sin(h) for x, wi, h in zip(ex, w, eh)]
            oy = [y + sign * wi * math.cos(h) for y, wi, h in zip(ey, w, eh)]
            if types[lid] != "sidewalk":  # trajdata makes a sidewalk a PedWalkway, not a lane
                geoms[f"{rid}_{lid}"] = Lane(
                    rid,
                    lid,
                    types[lid],
                    [
                        (x - sign * wi / 2 * math.sin(h), y + sign * wi / 2 * math.cos(h), z)
                        for x, y, z, wi, h in zip(ex, ey, ez, w, eh)
                    ],
                    (list(zip(ex, ey)), list(zip(ox, oy))),
                )
            ex, ey = ox, oy


def _links(root: Element, geoms: dict) -> dict:
    """Successor lanes (sets of unique_id).

    parse_lane_successors_predecessors: to the lanes of the road that the road link (elementType="road") names. A
    left lane runs the other way, so successor and predecessor swap. A predecessor link adds this lane to the
    successors of the other lane, so splits and merges connect without a junction element.
    process_junction_connections: the laneLink elements of a junction.
    """
    nxt = {u: set() for u in geoms}
    road_link = {}
    for road in root.findall("road"):
        lk = road.find("link")
        for kind in ("successor", "predecessor"):
            el = lk.find(kind) if lk is not None else None
            if el is not None and el.get("elementType") == "road":
                road_link.setdefault(road.attrib["id"], {})[kind] = el.attrib["elementId"]
    for road in root.findall("road"):
        rid, lanes_el = road.attrib["id"], road.find("lanes")
        for sec in lanes_el.findall("laneSection") if lanes_el is not None else []:
            for side in ("left", "right"):
                side_el = sec.find(side)
                for ln in side_el.findall("lane") if side_el is not None else []:
                    lid, lk = int(ln.attrib["id"]), ln.find("link")
                    me = f"{rid}_{lid}"
                    if me not in geoms or lk is None:
                        continue
                    for kind, to_next in (("successor", not lid > 0), ("predecessor", lid > 0)):
                        el, other_road = lk.find(kind), road_link.get(rid, {}).get(kind)
                        if el is not None and el.get("id") and other_road is not None:
                            other = f"{other_road}_{el.get('id')}"
                            if other in geoms:
                                nxt[me if to_next else other].add(other if to_next else me)
    for conn in root.findall("junction/connection"):
        inc, con = conn.get("incomingRoad"), conn.get("connectingRoad")
        start = conn.get("contactPoint", "start") == "start"
        for ll in conn.findall("laneLink") if inc and con else []:
            a, b = f"{inc}_{ll.get('from')}", f"{con}_{ll.get('to')}"
            if ll.get("from") and ll.get("to") and a in geoms and b in geoms:
                nxt[a if start else b].add(b if start else a)
    return nxt


def _interpolate(pts: list) -> list:
    """map_utils.interpolate(max_dist=MAX_POLYLINE_POINT_DIST): add evenly spaced points to long segments."""
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        n = int(math.dist(a, b) // MAX_POLYLINE_POINT_DIST)
        out += [tuple(a[k] + (b[k] - a[k]) * j / (n + 1) for k in range(3)) for j in range(1, n + 1)]
        out.append(b)
    return out


def _headings(pts: list) -> list:
    """get_polyline_headings: an end point gets the heading of its end segment, an inner point the circular mean of the
    two segments around it (scipy circmean, low=-π, high=π).

    The 0-length segment of a repeated joint point counts as atan2(0, 0) = 0 in the mean. This bends the heading at
    the joint point, as upstream does.
    """
    v = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(pts, pts[1:])]
    mid = []
    for a, b in zip(v, v[1:]):
        r = math.atan2(math.sin(a + math.pi) + math.sin(b + math.pi), math.cos(a + math.pi) + math.cos(b + math.pi))
        mid.append((r + 2 * math.pi if r < 0 else r) - math.pi)
    return [v[0], *mid, v[-1]]


def _geo_reference(root: Element) -> str | None:
    """get_t_rig_enu_from_ecef: if the first <geoReference> has +lat_0 and +lon_0 in range, AlpaSim moves the map by
    T_world_base, taken as an ECEF pose. Otherwise it uses the identity. Return the text only when the map moves."""
    geos = root.findall(".//geoReference")
    if not geos or geos[0].text is None:
        return None
    lat = lon = None
    for part in geos[0].text.split():
        try:
            if part.startswith("+lat_0") and "=" in part:
                lat = float(part.split("=", 1)[1])
            elif part.startswith("+lon_0") and "=" in part:
                lon = float(part.split("=", 1)[1])
        except ValueError:
            continue
    ok = lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0
    return geos[0].text.strip() if ok else None


def refuse_dtd(text: str) -> None:
    """Refuse a map with a DTD before the parse, with a message that names it (parse_xml refuses a DTD too). The
    AlpaSim XODR reader also reads the same file. map_georef.py uses this too."""
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise Unreadable("the map has a DTD (<!DOCTYPE / <!ENTITY): refused before parsing")


def read_map(text: str) -> tuple[list, list, list, int]:
    """Map -> (lanes in trajdata order = ID number, FAIL, WARN, number of roads). FAIL / WARN are (rule, text)."""
    refuse_dtd(text)
    root = parse_xml(text, "the map")
    fails, warns = [], []
    if root.tag != "OpenDRIVE":
        fails.append(
            (
                "XODR",
                f"the root element is <{root.tag}>, not <OpenDRIVE> (trajdata reads the <road> elements "
                "of the root, without a namespace)",
            )
        )
    geo = _geo_reference(root)
    if geo:
        fails.append(
            (
                "GEO_REFERENCE",
                f"the map has a <geoReference> with +lat_0 / +lon_0 ({geo[:80]}): AlpaSim then "
                "takes T_world_base as an ECEF pose and moves the map; a map in the USDZ world frame has none "
                "(a supplier map: `map georef` moves it into the scene frame)",
            )
        )
    geoms: dict = {}
    roads = root.findall("road")
    try:
        for road in roads:
            _road_lanes(road, geoms, fails, warns)
        nxt = _links(root, geoms)
    except (KeyError, ValueError, OverflowError) as e:
        fails.append(
            (
                "XODR",
                f"the map cannot be read as trajdata reads it ({type(e).__name__}: {e}): AlpaSim's map "
                "loader stops on it",
            )
        )
        return [], fails, warns, len(roads)
    ids = {u: i for i, u in enumerate(geoms)}  # lane number = read order (vector_map_export lane ID = that number)
    lanes = []
    for u, lane in geoms.items():
        if sum(math.dist(a, b) for a, b in zip(lane.pts, lane.pts[1:])) <= MAX_LANE_LENGTH_M:
            lane.pts = _interpolate(lane.pts)
        else:  # interpolation would add far too many points
            fails.append(
                (
                    "MAX_LANE_LENGTH_M",
                    f"{lane} is longer than {MAX_LANE_LENGTH_M:g} m (a degenerate arc or lane width?)",
                )
            )
        lane.hdg = _headings(lane.pts)
        lane.next = {ids[v] for v in nxt[u]}
        lanes.append(lane)
    other = [f"{ln} ({ln.type})" for ln in lanes if ln.type != "driving"]
    if other:
        warns.append(
            (
                "LANE_TYPE",
                f"{len(other)} lane(s) not of type driving, which AlpaSim routes on too: "
                f"{', '.join(other[:5])}{' ...' if len(other) > 5 else ''}",
            )
        )
    if not any(ln.type == "driving" for ln in lanes):
        fails.append(("NO_DRIVING_LANE", "the map has no lane of type driving"))
    return lanes, fails, warns, len(roads)


# --- Scene (the USDZ is read only) ---------------------------------------------------------------------------
def read_scene(path: str) -> dict:
    """The poses (t, x, y, z) of the only rig trajectory in rig_trajectories.json (AlpaSim reads exactly one), and
    the members that concern the map."""
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            rig = json.loads(z.read("rig_trajectories.json"))
            meta = z.read("metadata.yaml").decode("utf-8", "replace") if "metadata.yaml" in names else ""
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as e:
        raise Unreadable(f"{path}: not a USDZ with a readable rig_trajectories.json ({e})")
    trajs = rig.get("rig_trajectories") or []
    if len(trajs) != 1:
        raise Unreadable(f"{path}: {len(trajs)} rig trajectories (AlpaSim reads exactly one)")
    return scene_of(trajs[0], path, names, meta, rig.get("T_world_base"))


def scene_of(rig, what: str, names=(), meta: str = "", twb=None) -> dict:
    """A scene for check_scene(): the poses (t, x, y, z) of one rig trajectory in the form of rig_trajectories.json
    (T_rig_world_timestamps_us, T_rig_worlds and an optional rig_bbox), and the members of its USDZ that concern the
    map. A dataset import gives the rig poses of its NCore sequence and no USDZ members
    (containers/dataset_import/dataset_maps.py)."""
    if not isinstance(rig, dict):
        raise Unreadable(f"{what}: the rig trajectory is not a mapping")
    ts, mats = rig.get("T_rig_world_timestamps_us") or [], rig.get("T_rig_worlds") or []
    try:
        poses = [(int(t), float(m[0][3]), float(m[1][3]), float(m[2][3])) for t, m in zip(ts, mats)]
        # Pose.yaw() of the rig quaternion (utils_rs pose.rs): atan2(2(wz + xy), 1 - 2(y² + z²)), the same as
        # atan2(R10, R00) of the rotation matrix
        yaws = [math.atan2(float(m[1][0]), float(m[0][0])) for m in mats]
    except (TypeError, ValueError, IndexError) as e:
        raise Unreadable(f"{what}: T_rig_worlds are not 4x4 poses ({e})")
    if len(ts) != len(mats) or any(b[0] <= a[0] for a, b in zip(poses, poses[1:])):
        raise Unreadable(f"{what}: {len(mats)} poses for {len(ts)} timestamps, or the timestamps do not increase")
    return {"poses": poses, "yaws": yaws, "names": list(names), "meta": meta, "twb": twb, "rig": rig}


def default_start_us(meta: str) -> int:
    """The same as scripts/own_scene.sh: a clip whose metadata.yaml time_range starts at 0 starts at the default
    START_OFFSET_US."""
    lines = meta.splitlines()
    if "time_range:" not in lines:
        return 0
    i = lines.index("time_range:")
    t0 = next((ln.split(":")[1].strip() for ln in lines[i + 1 : i + 3] if ln.strip().startswith("start:")), "")
    return OWN_SCENE_START_OFFSET_US if t0 == "0" else 0


def clip_start(poses: list, start_us: int) -> list:
    """Rig.clip_start (Trajectory.clip): one point linearly interpolated at the first pose + start_us, then every
    later pose to the end of the recording."""
    if start_us <= 0:
        return poses
    t = poses[0][0] + start_us
    after = [p for p in poses if p[0] > t]
    before = [p for p in poses if p[0] <= t]
    if not after:
        return [p for p in poses if p[0] == t]
    a, b = before[-1], after[0]
    f = (t - a[0]) / (b[0] - a[0])
    return [(t, *(a[k] + (b[k] - a[k]) * f for k in (1, 2, 3)))] + after


def clip_yaws(poses: list, yaws: list, start_us: int) -> list:
    """The yaw of each pose that clip_start() returns: the first one interpolated like its position, the shorter way
    round (what the spherical interpolation of AlpaSim's trajectory gives for a rotation about z)."""
    if start_us <= 0:
        return yaws
    t = poses[0][0] + start_us
    after = [i for i, p in enumerate(poses) if p[0] > t]
    before = [i for i, p in enumerate(poses) if p[0] <= t]
    if not after:
        return [yaws[i] for i in before if poses[i][0] == t]
    a, b = before[-1], after[0]
    f = (t - poses[a][0]) / (poses[b][0] - poses[a][0])
    return [yaws[a] + f * wrap(yaws[b] - yaws[a])] + [yaws[i] for i in after]


def _matrix_ok(m) -> bool:
    return (
        isinstance(m, list)
        and len(m) == 4
        and all(isinstance(r, list) and len(r) == 4 for r in m)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for r in m for v in r)
    )


# --- Replay the AlpaSim MAP route (RouteGeneratorMap) on the recorded poses ----------------------------------
class LaneIndex:
    """trajdata LaneCenterKDTree (centre points and headings of all lanes), looked up on a MAX_DIST_M grid."""

    def __init__(self, lanes: list):
        self.grid: dict = {}
        for li, lane in enumerate(lanes):
            for p, h in zip(lane.pts, lane.hdg):
                self.grid.setdefault(self._cell(p), []).append((li, p, h))

    @staticmethod
    def _cell(p) -> tuple:
        return math.floor(p[0] / MAX_DIST_M), math.floor(p[1] / MAX_DIST_M)

    @staticmethod
    def _gap(p, c) -> float:  # horizontal distance from a point to a grid cell (lower bound of the 3-D one)
        dx = max(c[0] * MAX_DIST_M - p[0], 0.0, p[0] - (c[0] + 1) * MAX_DIST_M)
        dy = max(c[1] * MAX_DIST_M - p[1], 0.0, p[1] - (c[1] + 1) * MAX_DIST_M)
        return math.hypot(dx, dy)

    def candidates(self, p, heading: float) -> list:
        """current_lane_inds: the lanes with a point within MAX_DIST_M (3-D) and a heading difference below
        MAX_HEADING_ERROR, in the order of the lowest cost of their points (distance + HEADING_WEIGHT x heading
        difference). On a tie, the earlier lane."""
        cost: dict = {}
        cx, cy = self._cell(p)
        for c in ((cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
            for li, q, h in self.grid.get(c, ()):
                d, he = math.dist(p, q), abs(wrap(heading - h))
                if d <= MAX_DIST_M and he < MAX_HEADING_ERROR and d + HEADING_WEIGHT * he < cost.get(li, math.inf):
                    cost[li] = d + HEADING_WEIGHT * he
        return sorted(cost, key=lambda li: (cost[li], li))

    def nearest(self, p) -> int:
        """get_closest_lane: the lane of the nearest centre point in 3-D (for a pose without candidates)."""
        best = (math.inf, 0)
        for c in sorted(self.grid, key=lambda c: self._gap(p, c)):
            if self._gap(p, c) > best[0]:
                break
            for li, q, _ in self.grid[c]:
                best = min(best, (math.dist(p, q), li))
        return best[1]

    def within(self, p, radius: float) -> set:
        """get_current_lane(max_dist=radius, max_heading_error=2π): the lanes with a centre point within radius (3-D).

        The heading does not matter: the angle difference wraps to [-π, π), so it is always below 2π.
        """
        n = math.ceil(radius / MAX_DIST_M)
        cx, cy = self._cell(p)
        return {
            li
            for i in range(-n, n + 1)
            for j in range(-n, n + 1)
            for li, q, _ in self.grid.get((cx + i, cy + j), ())
            if math.dist(p, q) <= radius
        }


def _cells(x0: float, y0: float, x1: float, y1: float) -> list:
    """The MAX_DIST_M grid cells that the plane area [x0, x1] x [y0, y1] touches (the same grid as LaneIndex)."""
    return [
        (i, j)
        for i in range(math.floor(x0 / MAX_DIST_M), math.floor(x1 / MAX_DIST_M) + 1)
        for j in range(math.floor(y0 / MAX_DIST_M), math.floor(y1 / MAX_DIST_M) + 1)
    ]


def project(pts: list, p) -> tuple:
    """trajdata Polyline.project_onto: the projection onto the nearest segment of the whole lane, and the index of
    that segment's start point. A 0-length segment counts as distance 1e6 (nan_to_num). On a tie, the earlier
    segment."""
    best, bi, bd = pts[0], 0, math.inf
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        d = [b[k] - a[k] for k in range(3)]
        n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        if n2 == 0:
            q, dd = a, 1e6
        else:
            u = max(0.0, min(1.0, sum((p[k] - a[k]) * d[k] for k in range(3)) / n2))
            q = tuple(a[k] + u * d[k] for k in range(3))
            dd = math.dist(q, p)
        if dd < bd:
            best, bi, bd = q, i, dd
    return best, bi


def foldback(pts: list, start: int = 1) -> tuple | None:
    """sanity_check_waypoints_for_foldback: (index, angle) of the first point from start that turns more than
    BAD_LANE_CONNECTION_ANGLE_THRESHOLD_DEG.

    Segments shorter than FOLDBACK_MIN_SEGMENT_M are skipped, the same as upstream.
    """
    for i in range(max(start, 1), len(pts) - 1):
        v1 = [pts[i][k] - pts[i - 1][k] for k in range(3)]
        v2 = [pts[i + 1][k] - pts[i][k] for k in range(3)]
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < FOLDBACK_MIN_SEGMENT_M or n2 < FOLDBACK_MIN_SEGMENT_M:
            continue
        deg = math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)))))
        if deg > BAD_LANE_CONNECTION_ANGLE_THRESHOLD_DEG:
            return i, deg
    return None


def _consistent(upcoming: list) -> str:
    """find_consistent_upcoming_lane_id: the lane that stays in the candidates of the next poses. It decides when one
    lane is left."""
    pot = list(upcoming[0])
    if len(pot) == 1:
        return pot[0]
    for nxt in upcoming[1:]:
        for lid in list(pot):
            if lid not in nxt:
                pot.remove(lid)
                if len(pot) <= 1:
                    return pot[0]
    return pot[0]


def _where(poses: list, i: int) -> str:
    t, x, y, z = poses[i]
    return f"pose {i} (t={t} us, x={x:.2f} y={y:.2f} z={z:.2f})"


def replay(lanes: list, poses: list, yaws: list) -> tuple[list, list, list]:
    """RouteGeneratorMap(recorded poses and rig quaternions), the route extension up to ROUTE_LOOKAHEAD_DISTANCE_M
    past the end of the recording (_extend_waypoints), and the projection at each step (route_snap). yaws: the yaw of
    each pose (0fceec9 takes a pose's heading from its rig quaternion, not from the step to the next pose).
    -> (FAIL, WARN, summary lines)"""
    if len(poses) < 2:
        return [("POSES", f"{len(poses)} pose(s) from the rollout start: AlpaSim's route generator needs two")], [], []
    pts = [p[1:] for p in poses]

    def where(i: int) -> str:
        return _where(poses, i)

    index, possible, fallback = LaneIndex(lanes), [], []
    for i, p in enumerate(pts):
        c = index.candidates(p, yaws[i])
        if not c:
            c = [index.nearest(p)]
            fallback.append(i)
        possible.append(c)
    seq = [_consistent(possible)]  # _determine_best_lane_sequence
    for i in range(1, len(possible)):
        if seq[-1] in possible[i]:
            seq.append(seq[-1])
        else:
            inter = set(possible[i]) & lanes[seq[-1]].next
            seq.append(next(iter(inter)) if len(inter) == 1 else _consistent(possible[i:]))
    fails, warns = [], []
    if fallback:
        warns.append(
            (
                "MAX_HEADING_ERROR",
                f"{len(fallback)} pose(s) had no lane within MAX_DIST_M {MAX_DIST_M:g} m "
                f"(3-D) and MAX_HEADING_ERROR pi/8 of their heading and took the nearest lane, as AlpaSim does "
                f"(first: {where(fallback[0])})",
            )
        )
    resolved, worst, at, dist = [], (0.0, 0), [], []
    for i, p in enumerate(pts):
        q, seg = project(lanes[seq[i]].pts, p)
        at.append(seg)
        dist.append(math.dist(q, lanes[seq[i]].pts[seg]))
        off = math.dist(p, q)
        worst = max(worst, (off, i))
        resolved.append(q)
        if off > OFF_MAP_THRESHOLD_M:
            fails.append(
                (
                    "OFF_MAP_THRESHOLD_M",
                    f"{where(i)} is {off:.2f} m from {lanes[seq[i]]} (horizontal "
                    f"{math.dist(p[:2], q[:2]):.2f} m, vertical {abs(p[2] - q[2]):.2f} m) > {OFF_MAP_THRESHOLD_M:g} m: "
                    "AlpaSim's route generator raises (map in another frame, at another scale or height?)",
                )
            )
            return fails, warns, []
    # Each run of poses on one lane keeps its projections in the lane's direction (sorted by the segment, then the
    # distance from its start point; stable): a car that creeps backward at a stop does not fold the route back.
    s0 = 0
    for k in range(1, len(seq) + 1):
        if k == len(seq) or seq[k] != seq[s0]:
            grp = list(range(s0, k))
            order = sorted(grp, key=lambda j: (at[j], dist[j]))
            resolved[s0:k] = [resolved[j] for j in order]
            s0 = k
    used = [str(lanes[u]) for k, u in enumerate(seq) if k == 0 or u != seq[k - 1]]
    off, wi = worst
    lines = [
        f"lanes along the route: {' -> '.join(used[:12])}{' ...' if len(used) > 12 else ''}",
        f"largest offset to the lane: {off:.2f} m at pose {wi} (horizontal "
        f"{math.dist(pts[wi][:2], resolved[wi][:2]):.2f} m, vertical {abs(pts[wi][2] - resolved[wi][2]):.2f} m)",
    ]
    keep = [0]  # downsample_with_min_distance (3-D). Keep the pose index of each point.
    for i in range(1, len(resolved)):
        if math.dist(resolved[keep[-1]], resolved[i]) >= DOWNSAMPLE_MIN_DISTANCE_M:
            keep.append(i)
    route = [resolved[i] for i in keep]
    fb = foldback(route)
    if fb:
        i = keep[fb[0]]
        fails.append(
            (
                "BAD_LANE_CONNECTION_ANGLE_THRESHOLD_DEG",
                f"the route turns {fb[1]:.1f} deg at {where(i)} on "
                f"{lanes[seq[i]]} (projections downsampled at {DOWNSAMPLE_MIN_DISTANCE_M:g} m): AlpaSim's "
                "route generator raises (a fold-back, or a lane choice that flips)",
            )
        )
        return fails, warns, lines
    # Extension: first the rest of the current lane, from the segment after the projection of the last point onto
    # the whole lane, not downsampled. Then a successor lane: with one, min(); with several, the one whose start
    # heading is nearest to the end heading. A tie: the lower index wins.
    cur, ext, prev, chunks, n_rec = seq[-1], 0.0, None, [], len(route)
    for _ in range(10 * len(lanes) + 10):  # so that a loop of lanes that add no points cannot run forever
        if cur is None or ext >= ROUTE_LOOKAHEAD_DISTANCE_M:
            break
        lane = lanes[cur]
        n0 = len(route)
        for p in lane.pts[project(lane.pts, route[-1])[1] + 1 :]:
            ext += math.dist(route[-1], p)
            route.append(p)
        fb = foldback(route, n0 - 1)
        if fb:
            fails.append(
                (
                    "BAD_LANE_CONNECTION_ANGLE_THRESHOLD_DEG",
                    f"the route extended past the last pose along "
                    f"{lane} turns {fb[1]:.1f} deg {ext:.1f} m ahead: AlpaSim's route generator raises when the "
                    "ego gets within ROUTE_LOOKAHEAD_DISTANCE_M of it",
                )
            )
            return fails, warns, lines
        chunks.append((len(route), cur, prev))  # (route points so far, added lane, lane it links from)
        prev = cur
        if not lane.next:
            cur = None
        elif len(lane.next) == 1:
            cur = min(lane.next)
        else:

            def diff(u):
                d = abs(lane.hdg[-1] - lanes[u].hdg[0])
                return min(d, 2 * math.pi - d)

            cur = min(sorted(lane.next), key=diff)
    lines.append(f"route past the last pose: {ext:.1f} m (ROUTE_LOOKAHEAD_DISTANCE_M {ROUTE_LOOKAHEAD_DISTANCE_M:g} m)")
    if ext < ROUTE_LOOKAHEAD_DISTANCE_M:
        warns.append(
            (
                "ROUTE_LOOKAHEAD_DISTANCE_M",
                f"the route ends {ext:.1f} m past the last pose ({lanes[seq[-1]]}"
                " and its successors): near the end of the rollout the driver gets a shorter route",
            )
        )
    f, more = route_snap(lanes, poses, keep, route, n_rec, chunks)
    return fails + f, warns, lines + more


def _on_segment(p, a, b, s_a: float, s_min: float = -math.inf) -> tuple[float, float]:
    """project_point_to_segment_impl of utils_rs (3-D): (distance, position along the route) from a point to segment
    a->b. s_a is the position of a. A segment shorter than DEGENERATE_SEGMENT_M is its start point. The part before
    s_min is ignored."""
    d = [b[k] - a[k] for k in range(3)]
    n = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    if n < DEGENERATE_SEGMENT_M:
        return math.dist(p, a), s_a
    u = min(max(sum((p[k] - a[k]) * d[k] for k in range(3)) / n, 0.0, s_min - s_a), n)
    return math.dist(p, [a[k] + d[k] * u / n for k in range(3)]), s_a + u


def route_snap(lanes: list, poses: list, keep: list, route: list, n_rec: int, chunks: list) -> tuple[list, list]:
    """Replay RouteGenerator.generate_route at each step on the recorded poses.

    At every step, upstream projects the ego onto the nearest segment of the whole stored route
    (_ensure_sufficient_waypoints and resample_from_point; get_cumulative_distances_from_point). If the route past the
    projection is shorter than ROUTE_LOOKAHEAD_DISTANCE_M, it extends the route on successor lanes
    (_extend_waypoints). It gives the driver the route from the projection.
    This function follows the ego's own position: the projection of its pose, near the keep points, which only moves
    forward. On the route as extended up to that step, if a part more than ROUTE_SNAP_AHEAD_M ahead comes within the
    ego's own distance + ROUTE_SNAP_MARGIN_M, the result is FAIL. The cause is the recording itself (within the n_rec
    points) or the extension (chunks: (number of points, lane, previous lane)). -> (FAIL, summary lines)
    """
    arc = [0.0]
    for a, b in zip(route, route[1:]):
        arc.append(arc[-1] + math.dist(a, b))
    ends = [n_rec, *(n for n, _, _ in chunks)]  # route points after each extension
    grid: dict = {}
    for k, (a, b) in enumerate(zip(route, route[1:])):
        for c in _cells(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])):
            grid.setdefault(c, []).append(k)
    hits, s_own = [], 0.0
    for i, (_, *p) in enumerate(poses):
        j = bisect.bisect_right(keep, i) - 1  # the downsampled route point near the projection of this pose
        own = [_on_segment(p, route[k], route[k + 1], arc[k]) for k in (j - 1, j) if 0 <= k < len(route) - 1]
        d_own, s = min(own) if own else (math.dist(p, route[j]), arc[j])
        s_own = max(s_own, s)
        n_av = next((n for n in ends if arc[n - 1] - s_own >= ROUTE_LOOKAHEAD_DISTANCE_M), ends[-1])
        lim, r = s_own + ROUTE_SNAP_AHEAD_M, d_own + ROUTE_SNAP_MARGIN_M
        best: dict = {}
        for k in {k for c in _cells(p[0] - r, p[1] - r, p[0] + r, p[1] + r) for k in grid.get(c, ())}:
            if k + 1 >= n_av or arc[k + 1] <= lim:
                continue
            d, s_far = _on_segment(p, route[k], route[k + 1], arc[k], lim)
            cause = "recording" if k + 1 < n_rec else "continuation"
            if d <= r and (d, s_far, k) < best.get(cause, (math.inf,)):
                best[cause] = (d, s_far, k)
        if best:
            cause = "recording" if "recording" in best else "continuation"
            hits.append((i, s_own, d_own, cause, *best[cause]))
    if not hits:
        return [], [
            f"route snap: none over {len(poses)} pose(s) (ROUTE_SNAP_AHEAD_M {ROUTE_SNAP_AHEAD_M:g} m, "
            f"ROUTE_SNAP_MARGIN_M {ROUTE_SNAP_MARGIN_M:g} m)"
        ]
    i, s_own, d_own, cause, d, s_far, k = hits[0]
    if cause == "recording":
        part = (
            f"in the recording's own stretch where the drive comes back at {_where(poses, keep[k])}",
            "the "
            "recording itself comes back there: only another rollout start (START_OFFSET_US) gives a window without "
            "it",
        )
    else:
        _, lane, prev = chunks[bisect.bisect_right(ends, k + 1) - 1]
        part = (
            (
                f"in its continuation past the recording along the rest of {lanes[lane]}",
                "the lane runs back past the drive: a lane that ends or turns away fixes it",
            )
            if prev is None
            else (
                f"in its continuation past the recording along {lanes[lane]} (lane link {lanes[prev]} -> "
                f"{lanes[lane]})",
                "cutting that lane link, or another one on the way there, fixes it",
            )
        )
    return [
        (
            "ROUTE_SNAP",
            f"at {_where(poses, i)} the ego is {s_own:.1f} m along the route and {d_own:.2f} m from it; "
            f"the route {s_far:.1f} m along, {part[0]}, passes {d:.2f} m from the pose, within that distance + "
            f"ROUTE_SNAP_MARGIN_M {ROUTE_SNAP_MARGIN_M:g} m: AlpaSim's route generator projects the ego onto the "
            f"nearest segment of the whole route at every step, so the projection can jump {s_far - s_own:.1f} m ahead "
            f"and the driver then gets the route from there; {part[1]} ({len(hits)} pose(s) in all)",
        )
    ], []


# --- The AlpaSim off-road scorer (OffRoadScorer) on the recorded poses --------------------------------------------
def _box_outline(dx: float, dy: float) -> list:
    """RAABB and RenderableTrajectory.to_polygons: a box with length and width shrunk by VEHICLE_SHRINK_FACTOR, and
    corners rounded with radius VEHICLE_CORNER_ROUNDNESS x shrunk short side / 2.

    -> (outline points [(x, y)] at most BOX_STEP_M apart, from the box centre with front = +x and left = +y,
    half length, half width)
    """
    f = 1.0 - VEHICLE_SHRINK_FACTOR
    a, b = dx * f / 2, dy * f / 2
    r = VEHICLE_CORNER_ROUNDNESS * min(dx, dy) * f / 2
    out = []
    # From the front side, counter-clockwise: a side (start, end), then a corner arc (centre, start angle x π/2).
    for (x0, y0), (x1, y1), (cx, cy), q in (
        ((a, r - b), (a, b - r), (a - r, b - r), 0),
        ((a - r, b), (r - a, b), (r - a, b - r), 1),
        ((-a, b - r), (-a, r - b), (r - a, r - b), 2),
        ((r - a, -b), (a - r, -b), (a - r, r - b), 3),
    ):
        n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / BOX_STEP_M))
        out += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
        n = max(1, math.ceil(r * math.pi / 2 / BOX_STEP_M))
        out += [
            (cx + r * math.cos((q + k / n) * math.pi / 2), cy + r * math.sin((q + k / n) * math.pi / 2))
            for k in range(n)
        ]
    return out, a, b


def _box_side(out: list, a: float, b: float) -> str:
    """Which side of the box has the outline points outside the lanes.

    It takes the larger axis of the point mean divided by the box size. Near the centre, the result is "several sides".
    """
    nx, ny = sum(x for x, _ in out) / len(out) / a, sum(y for _, y in out) / len(out) / b
    if max(abs(nx), abs(ny)) < 0.25:
        return "several sides"
    return ("the front" if nx > 0 else "the rear") if abs(nx) >= abs(ny) else ("the left" if ny > 0 else "the right")


def _inside(pt, poly: tuple) -> bool:
    """True if a plane point is inside the polygon (crossing number)."""
    x, y, inside = pt[0], pt[1], False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _on_edge(pt, poly: tuple, eps: float = 1e-6) -> bool:
    """True if a plane point is on an edge of the polygon (shapely contains also counts a box that touches an edge)."""
    for a, b in zip(poly, poly[1:] + poly[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        n2 = dx * dx + dy * dy
        u = 0.0 if n2 == 0 else max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / n2))
        if math.hypot(a[0] + u * dx - pt[0], a[1] + u * dy - pt[1]) <= eps:
            return True
    return False


class LaneQuads:
    """The trajdata lane polygons (_get_lane_polygon: left_edge + reversed right_edge, in the plane), split into
    quads of 2 adjacent edge points each and looked up on a MAX_DIST_M grid. The union of the quads is the polygon."""

    def __init__(self, lanes: list):
        self.grid: dict = {}
        for li, lane in enumerate(lanes):
            inner, outer = lane.edges
            for k in range(len(inner) - 1):
                q = (inner[k], inner[k + 1], outer[k + 1], outer[k])
                xs, ys = [v[0] for v in q], [v[1] for v in q]
                for c in _cells(min(xs), min(ys), max(xs), max(ys)):
                    self.grid.setdefault(c, []).append((li, q))

    def covers(self, pt, near: set) -> bool:
        """True if the point is inside or on an edge of the union of the polygons of the near lanes."""
        quads = [q for li, q in self.grid.get(LaneIndex._cell(pt), ()) if li in near]
        return any(_inside(pt, q) for q in quads) or any(_on_edge(pt, q) for q in quads)


def lane_union(lanes: list, scene: dict, poses: list) -> tuple[list, list]:
    """OffRoadScorer (eval/scorers/offroad.py): at each scored time, is the ego box inside the union of the polygons of
    the lanes within OFFROAD_LANE_RADIUS_M of the box centre?

    The ego box is rig_bbox, shrunk and rounded by RAABB. Its centre is the rig pose ∘ the rig_bbox centroid, and its
    heading is the rig yaw. At a time where the box is not inside, min_distance_to_lane_boundary_m is 0. If the box
    also touches a road edge, offroad is 1. AlpaSim scores the eval_relevant times (scenario_evaluator: from the first
    camera image + force_gt_duration_us). Here that is from the rollout start + FORCE_GT_DURATION_US to the end of the
    recording; the first image is within one frame of the start. -> (WARN, summary lines)
    """
    rig, head = scene["rig"], f"ego box inside the lanes within OFFROAD_LANE_RADIUS_M {OFFROAD_LANE_RADIUS_M:g} m"
    box = rig.get("rig_bbox")
    try:
        cen, dim, rot = ([float(v) for v in box[k]] for k in ("centroid", "dim", "rot"))
    except (TypeError, KeyError, ValueError):
        return [], [f"{head}: not checked (no rig_bbox: AlpaSim then takes runtime.simulation_config.vehicle)"]
    if len(cen) != 3 or len(dim) != 3 or not all(v > 0 for v in dim[:2]) or any(abs(v) >= 1e-4 for v in rot):
        return [], [f"{head}: not checked (rig_bbox is not three positive sizes without rotation, which AlpaSim needs)"]
    t0 = poses[0][0] + FORCE_GT_DURATION_US
    mats = {int(t): m for t, m in zip(rig["T_rig_world_timestamps_us"], rig["T_rig_worlds"]) if int(t) >= t0}
    scored = [i for i, p in enumerate(poses) if p[0] >= t0]  # after t0, every pose is a recorded pose as is
    if not scored:
        return [], [
            f"{head}: no pose {FORCE_GT_DURATION_US / 1e6:g} s or more after the rollout start (FORCE_GT_DURATION_US)"
        ]
    index, quads, bad = LaneIndex(lanes), LaneQuads(lanes), []
    outline, a, b = _box_outline(dim[0], dim[1])
    for i in scored:
        try:
            m = [[float(v) for v in row[:3]] for row in mats[poses[i][0]][:3]]
        except (TypeError, ValueError, IndexError) as e:
            raise Unreadable(f"T_rig_worlds at t={poses[i][0]} us has no 3x3 rotation ({e})")
        yaw = math.atan2(m[1][0], m[0][0])
        c = [poses[i][k + 1] + sum(m[k][j] * cen[j] for j in range(3)) for k in range(3)]
        near, cs, sn = index.within(c, OFFROAD_LANE_RADIUS_M), math.cos(yaw), math.sin(yaw)
        out = [(x, y) for x, y in outline if not quads.covers((c[0] + x * cs - y * sn, c[1] + x * sn + y * cs), near)]
        if out:
            bad.append((i, out))
    lines = [
        f"{head}: {len(scored) - len(bad)} of {len(scored)} scored pose(s) (rig_bbox {dim[0]:g} x {dim[1]:g} m, from "
        f"{FORCE_GT_DURATION_US / 1e6:g} s after the rollout start)"
    ]
    if not bad:
        return [], lines
    (i, out), j = bad[0], bad[-1][0]
    return [
        (
            "LANE_UNION",
            f"the recorded ego box is not inside the lanes within OFFROAD_LANE_RADIUS_M "
            f"{OFFROAD_LANE_RADIUS_M:g} m of it at {len(bad)} of {len(scored)} scored pose(s), first at "
            f"{_where(poses, i)} ({_box_side(out, a, b)} of the box out), last at {_where(poses, j)}: AlpaSim's "
            "off-road scorer gives a driver that keeps to the recording min_distance_to_lane_boundary_m 0 there, and "
            "offroad 1 where the box also touches a road edge (a lane that ends with the recording, or lanes narrower "
            "than the drive or beside it)",
        )
    ], lines


# --- Verdict and the write into the USDZ ---------------------------------------------------------------------
def check(usdz: str, xodr: bytes, start_us: int | None) -> tuple[list, list, list]:
    """-> (FAIL, WARN, summary lines). Raise Unreadable if the input cannot be read."""
    return check_scene(read_scene(usdz), xodr, start_us)


def check_scene(scene: dict, xodr: bytes, start_us: int | None) -> tuple[list, list, list]:
    """check() of a scene of read_scene() or scene_of(). -> (FAIL, WARN, summary lines)"""
    try:
        text = xodr.decode("utf-8")  # the same as AlpaSim (read as UTF-8)
    except UnicodeDecodeError as e:
        raise Unreadable(f"the map is not UTF-8 ({e})")
    lanes, fails, warns, nroads = read_map(text)
    lines = [
        f"map: {nroads} road(s), {len(lanes)} lane(s), {sum(ln.type == 'driving' for ln in lanes)} of type driving"
    ]
    found = sorted({d for d in MAP_DIRS for n in scene["names"] if n.startswith(d)})
    if found:
        fails.append(
            (
                "MAP_DIRS",
                f"the scene already has {', '.join(found)}: AlpaSim loads that map first and never reads map.xodr",
            )
        )
    if scene["twb"] is not None and not _matrix_ok(scene["twb"]):
        fails.append(
            ("T_WORLD_BASE", "rig_trajectories.json has a T_world_base that is not a 4x4: AlpaSim's map loader raises")
        )
    if "map.xodr" in scene["names"]:
        warns.append(("MAP_XODR", "the scene already has a map.xodr: --add replaces it"))
    start = default_start_us(scene["meta"]) if start_us is None else start_us
    poses = clip_start(scene["poses"], start)
    yaws = clip_yaws(scene["poses"], scene["yaws"], start)
    lines.append(f"poses: {len(poses)} from {start / 1e6:g} s after the first rig pose to the end of the recording")
    if fails:
        lines.append("route replay skipped (the map or the scene fails the rules below)")
        return fails, warns, lines
    f, w, more = replay(lanes, poses, yaws)
    if f:
        return fails + f, warns + w, lines + more
    w2, more2 = lane_union(lanes, scene, poses)
    return fails, warns + w + w2, lines + more + more2


def add_map(usdz: str, xodr: bytes) -> str:
    """Write map.xodr into this USDZ, and rig_trajectories.json with an identity T_world_base if it has none.

    The other members keep their content and order (scene_edit_usdz.rewrite_usdz: every member stored uncompressed,
    data on 64-byte boundaries).
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from scene_edit_usdz import rewrite_usdz  # in the same scripts/ (the runner copies both into /opt)

    with zipfile.ZipFile(usdz) as z:
        rig = json.loads(z.read("rig_trajectories.json"))
        had_map = "map.xodr" in z.namelist()
    new = {"map.xodr": xodr}
    if rig.get("T_world_base") is None:
        # Without a geoReference in the map, AlpaSim does not use it. The loader only needs a 4x4.
        new["rig_trajectories.json"] = json.dumps({**rig, "T_world_base": IDENTITY}).encode()
    how = "T_world_base identity written" if "rig_trajectories.json" in new else "T_world_base kept"
    rewrite_usdz(usdz, new)
    return how + (", map.xodr replaced" if had_map else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("usdz")
    ap.add_argument("xodr")
    ap.add_argument(
        "--start-us",
        type=int,
        help="rollout start after the first rig pose in us (START_OFFSET_US, "
        "the suite row's event_t0_us less force_gt_duration_us; default: as scripts/own_scene.sh)",
    )
    ap.add_argument("--add", action="store_true", help="on PASS, write map.xodr into the USDZ (in place)")
    a = ap.parse_args(argv)
    try:
        with open(a.xodr, "rb") as f:
            xodr = f.read()
        fails, warns, lines = check(a.usdz, xodr, a.start_us)
    except (Unreadable, OSError) as e:
        print(f"map_check: {e}", file=sys.stderr)
        return 2
    print(f"map_check: {a.xodr} on {a.usdz}")
    for line in lines:
        print(f"  {line}")
    for rule, text in warns:
        print(f"WARN {rule}: {text}")
    for rule, text in fails:
        print(f"FAIL {rule}: {text}")
    print("FAIL" if fails else "PASS")
    if fails:
        return 1
    if a.add:
        print(f"map_check: map.xodr added to {a.usdz} ({add_map(a.usdz, xodr)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
