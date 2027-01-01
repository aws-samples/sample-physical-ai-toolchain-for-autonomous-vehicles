#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""map_georef.py — move a map supplier's OpenDRIVE (an HD map in projected coordinates) into the world frame of a
scene of your own

  python3 -I map_georef.py <scene.usdz> <supplier.xodr> <out.xodr>
    exit code 0 = written / 1 = refused (the rule name) / 2 = unreadable input
  the CLI's map georef --scene-usdz <local .usdz> --supplier-map <local .xodr> --scene-map <out .xodr>
      [--start-offset-us <us>]   (no AWS; then the same checks as map check)

world -> ECEF (T_world_base): T_world_base of the scene's rig_trajectories.json.
The point transform f: map (x, y, z) + the header offset -> inverse transverse Mercator (tmerc / utm, WGS 84) ->
latitude and longitude, height = z -> ECEF -> T_world_base⁻¹. A line or an arc moves by a similarity transform (start
and end points are f itself, length × the chord ratio, curvature ÷ the chord ratio, heading + the chord rotation).
A geometry whose midpoint differs from f by more than MAX_FIT_ERROR_M is refused. The other elements that use s
move with the s map of each road. The elevation is written again as linear records every ELEVATION_STEP_M (the
world tilt and the curve of the earth go into the heights). The map heights move along the geodetic up to the height
of the recorded rig (the difference of the height datum, such as the geoid height). Roads farther than CROP_M from
the recorded poses are dropped, and geoReference and offset are removed (a map in the scene frame has no
geoReference).
No datum transform: the GNSS and the map must use the same datum. The map contract: docs/nurec-alpasim-extras.md §8
move_map(…, reading="alpasim") reads the map as AlpaSim's map loader does (trajdata a0c1310
get_t_rig_enu_from_ecef, alpasim_origin): (x, y, z) are east, north and up at +lat_0 / +lon_0 / +alt_0 (or +h_0) of the
first <geoReference>, whatever its +proj, then T_world_base⁻¹ of the scene. The dataset import moves a map that comes
with the rig_trajectories.json of its own scene this way (containers/dataset_import/dataset_maps.py scene_frame).
Apache License 2.0: alpasim_origin and EnuFrame are adapted from trajdata a0c1310
(dataset_specific/xodr/geo_transform.py), modified by Amazon (scripts/NOTICE).
Transverse Mercator: the Krüger series of C. F. F. Karney, "Transverse Mercator with an accuracy of a few
nanometers", J. Geodesy 85 (2011) (to order n⁴; only the formulas are used, no code is copied).
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import runpy
import statistics
import sys
from typing import NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # map_check.py in the same scripts/
import map_check as mc  # noqa: E402

# The command name in the hints (pipeline_cli/core/repo.py cli_name). Read it by path, with the standard library only:
# with -I, sys.path does not have the repository. The dataset import job runs move_map without the repository
# (containers/dataset_import/dataset_maps.py): its messages then say "the CLI".
_REPO_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline_cli", "core", "repo.py")
CLI = runpy.run_path(_REPO_PY)["cli_name"]() if os.path.isfile(_REPO_PY) else "the CLI"

# The values of this tool (design values; check F12 of docs/design/multi-sensor-ingest.md can change them)
CROP_M = 200.0  # keep a road only if a reference line point is this close (horizontal) to a pose
ELEVATION_STEP_M = 2.0  # the step between the elevation records written again
MAX_FIT_ERROR_M = 0.1  # geometry midpoint: the maximum horizontal difference of the similarity and f (larger
# with a tilted world and long arcs)
LEVEL_RADIUS_M = 10.0  # levelling: compare with the nearest reference line point this close (horizontal)
MAX_Z_OFFSET_M = 100.0  # the levelling limit (geoid heights are about ±100 m; more = another datum or unit)
MAX_TILT_DEG = 15.0  # the maximum angle of the world z axis to the geodetic up (finds an inverted ECEF -> world)
HEIGHT_RANGE_M = (-1000.0, 10000.0)  # ellipsoid height of the world origin (near ground; finds ENU / local matrix)
USER_DATA_CODE = "physical-ai:map_georef"

# WGS 84 (GRS80 differs by less than 0.1 mm, so it is treated as the same) and the transverse Mercator series (to
# order n⁴: µm precision)
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)
_E = math.sqrt(WGS84_E2)
_N = WGS84_F / (2 - WGS84_F)
_RECT = WGS84_A / (1 + _N) * (1 + _N**2 / 4 + _N**4 / 64)  # meridian arc length / 2π (rectifying radius)
_ALPHA = (
    _N / 2 - 2 * _N**2 / 3 + 5 * _N**3 / 16 + 41 * _N**4 / 180,
    13 * _N**2 / 48 - 3 * _N**3 / 5 + 557 * _N**4 / 1440,
    61 * _N**3 / 240 - 103 * _N**4 / 140,
    49561 * _N**4 / 161280,
)  # latitude, longitude -> plane
_BETA = (
    _N / 2 - 2 * _N**2 / 3 + 37 * _N**3 / 96 - _N**4 / 360,
    _N**2 / 48 + _N**3 / 15 - 437 * _N**4 / 1440,
    17 * _N**3 / 480 - 37 * _N**4 / 840,
    4397 * _N**4 / 161280,
)  # plane -> conformal latitude
_DELTA = (
    2 * _N - 2 * _N**2 / 3 - 2 * _N**3 + 116 * _N**4 / 45,
    7 * _N**2 / 3 - 8 * _N**3 / 5 - 227 * _N**4 / 45,
    56 * _N**3 / 15 - 136 * _N**4 / 35,
    4279 * _N**4 / 630,
)  # conformal latitude -> latitude
# The accepted PROJ keys. Other keys, EPSG codes and WKT are refused
PROJ_KEYS = {
    "proj",
    "zone",
    "south",
    "lat_0",
    "lon_0",
    "k",
    "k_0",
    "x_0",
    "y_0",
    "ellps",
    "datum",
    "towgs84",
    "units",
    "vunits",
    "geoidgrids",
    "no_defs",
    "type",
    "axis",
}


class Refused(Exception):
    """A refusal (exit code 1): the rule name and the text."""

    def __init__(self, rule: str, text: str):
        super().__init__(f"{rule}: {text}")
        self.rule, self.text = rule, text


class Projection(NamedTuple):
    kind: str  # tmerc | utm
    lat_0: float
    lon_0: float
    k0: float
    x_0: float
    y_0: float
    heights: str  # ellipsoid | geoid (+geoidgrids: the levelling fills the height datum difference)


class Geom(NamedTuple):
    el: mc.Element
    s: float
    x: float
    y: float
    hdg: float
    length: float
    k: float  # curvature (0 for a line)
    kind: str  # line | arc | the name of another child element


# --- Geodesy -----------------------------------------------------------------------------------------------------
def geodetic_to_ecef(lat_deg: float, lon_deg: float, h: float) -> tuple[float, float, float]:
    """WGS 84 latitude, longitude (degrees) and ellipsoid height (m) -> ECEF (m). A closed formula."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(lat) ** 2)
    return (
        (n + h) * math.cos(lat) * math.cos(lon),
        (n + h) * math.cos(lat) * math.sin(lon),
        (n * (1 - WGS84_E2) + h) * math.sin(lat),
    )


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """ECEF -> latitude, longitude (degrees) and ellipsoid height. Near the ground, a few iterations converge to better
    than 0.1 mm (not for points above the poles)."""
    p, lat = math.hypot(x, y), math.atan2(z, math.hypot(x, y) * (1 - WGS84_E2))
    for _ in range(8):
        n = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(lat) ** 2)
        h = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - WGS84_E2 * n / (n + h)))
    n = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(lat) ** 2)
    return math.degrees(lat), math.degrees(math.atan2(y, x)), p / math.cos(lat) - n


def up(lat_deg: float, lon_deg: float) -> tuple[float, float, float]:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    return math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)


def _tm(lat_deg: float, dlon_deg: float) -> tuple[float, float]:
    """Latitude and longitude from the central meridian -> (ξ, η) (north and east distance / (k0 · rectifying
    radius))."""
    lat, lam = math.radians(lat_deg), math.radians(dlon_deg)
    t = math.sinh(math.atanh(math.sin(lat)) - _E * math.atanh(_E * math.sin(lat)))
    xi_p, eta_p = math.atan2(t, math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    xi = xi_p + sum(a * math.sin(2 * j * xi_p) * math.cosh(2 * j * eta_p) for j, a in enumerate(_ALPHA, 1))
    eta = eta_p + sum(a * math.cos(2 * j * xi_p) * math.sinh(2 * j * eta_p) for j, a in enumerate(_ALPHA, 1))
    return xi, eta


def tm_forward(p: Projection, lat_deg: float, lon_deg: float) -> tuple[float, float]:
    xi, eta = _tm(lat_deg, lon_deg - p.lon_0)
    return p.x_0 + p.k0 * _RECT * eta, p.y_0 + p.k0 * _RECT * (xi - _tm(p.lat_0, 0.0)[0])


def tm_inverse(p: Projection, x: float, y: float) -> tuple[float, float]:
    xi = (y - p.y_0) / (p.k0 * _RECT) + _tm(p.lat_0, 0.0)[0]
    eta = (x - p.x_0) / (p.k0 * _RECT)
    xi_p = xi - sum(b * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, b in enumerate(_BETA, 1))
    eta_p = eta - sum(b * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, b in enumerate(_BETA, 1))
    chi = math.asin(math.sin(xi_p) / math.cosh(eta_p))
    lat = chi + sum(d * math.sin(2 * j * chi) for j, d in enumerate(_DELTA, 1))
    return math.degrees(lat), p.lon_0 + math.degrees(math.atan2(math.sinh(eta_p), math.cos(xi_p)))


# --- The world -> ECEF matrix -----------------------------------------------------------------------------------
def _finite_4x4(m) -> bool:
    return mc._matrix_ok(m) and all(math.isfinite(v) for r in m for v in r)


def _is_identity(m) -> bool:
    return all(abs(m[i][j] - (1.0 if i == j else 0.0)) < 1e-12 for i in range(4) for j in range(4))


def check_twb(m, what: str) -> float:
    """Check a world -> ECEF 4×4 -> the angle (degrees) of the world z axis to the geodetic up. It must be rigid
    (orthonormal, det +1), with the origin near the ground and the z axis up (an inverted or an ENU matrix fails here).
    If one of these fails, refuse with T_WORLD_BASE."""
    if not _finite_4x4(m):
        raise Refused("T_WORLD_BASE", f"{what} is not a 4x4 of finite numbers")
    if _is_identity(m):
        raise Refused(
            "T_WORLD_BASE",
            f"{what} is the identity: the scene is not georeferenced",
        )
    R = [r[:3] for r in m[:3]]
    rtr = max(
        abs(sum(R[k][i] * R[k][j] for k in range(3)) - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3)
    )
    det = (
        R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
        - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
        + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0])
    )
    if m[3] != [0, 0, 0, 1] or rtr > 1e-6 or abs(det - 1) > 1e-6:
        raise Refused("T_WORLD_BASE", f"{what} is not a rigid transform (rotation and translation)")
    lat, lon, h = ecef_to_geodetic(m[0][3], m[1][3], m[2][3])
    if not HEIGHT_RANGE_M[0] <= h <= HEIGHT_RANGE_M[1]:
        raise Refused(
            "T_WORLD_BASE",
            f"{what} puts the world origin {h:.0f} m from the WGS 84 ellipsoid: not a world -> "
            "ECEF pose (an ENU or local matrix?)",
        )
    u = up(lat, lon)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, sum(R[i][2] * u[i] for i in range(3))))))
    if tilt > MAX_TILT_DEG:
        raise Refused(
            "T_WORLD_BASE",
            f"{what}: the world z axis is {tilt:.1f} deg from the geodetic up (MAX_TILT_DEG "
            f"{MAX_TILT_DEG:g}): an inverted matrix (ECEF -> world)?",
        )
    return tilt


# --- Reading the map --------------------------------------------------------------------------------------------
def _num(el: mc.Element, key: str, default: float | None = None) -> float:
    v = el.get(key)
    if v is None:
        if default is None:
            raise Refused("XODR", f"<{el.tag}> has no {key}")
        return default
    try:
        f = float(v)
    except ValueError:
        raise Refused("XODR", f"<{el.tag} {key}={v[:24]!r}> is not a number") from None
    if not math.isfinite(f):
        raise Refused("XODR", f"<{el.tag} {key}={v[:24]!r}> is not finite")
    return f


def projection(root: mc.Element) -> Projection:
    """The PROJ string of the one <geoReference> in the header -> Projection. Only a closed set of keys (tmerc / utm,
    WGS 84 or GRS80; GRS80 if no ellipsoid is given, as in PROJ). Refuse anything else with GEO_REFERENCE."""
    geos = root.findall(".//geoReference")
    header = root.find("header")
    if not geos:
        raise Refused(
            "GEO_REFERENCE",
            "the map has no <geoReference>: it is in a local frame, perhaps the scene frame "
            f"already (check it with {CLI} map check)",
        )
    if len(geos) != 1 or header is None or header.find("geoReference") is not geos[0]:
        raise Refused("GEO_REFERENCE", f"{len(geos)} <geoReference> elements: exactly one, in <header>")
    text = (geos[0].text or "").strip()
    keys: dict[str, str] = {}
    for part in text.split():
        key, _, value = part[1:].partition("=")
        if not part.startswith("+") or key not in PROJ_KEYS:
            raise Refused(
                "GEO_REFERENCE",
                f"{part[:40]!r} in {text[:80]!r}: only a PROJ string of +proj=tmerc or "
                f"+proj=utm on WGS 84 is read (keys {', '.join(sorted(PROJ_KEYS))}; no EPSG code, no WKT)",
            )
        if key in keys:
            raise Refused("GEO_REFERENCE", f"+{key} twice in {text[:80]!r}")
        keys[key] = value

    def f(key: str, default: float, lo: float = -math.inf, hi: float = math.inf) -> float:
        try:
            v = float(keys[key]) if key in keys else default
        except ValueError:
            v = math.nan
        if not (math.isfinite(v) and lo <= v <= hi):
            raise Refused("GEO_REFERENCE", f"+{key}={keys.get(key, '')[:24]} in {text[:80]!r} is out of range")
        return v

    def only(key: str, allowed: tuple[str, ...], why: str) -> None:
        if key in keys and keys[key] not in allowed:
            raise Refused("GEO_REFERENCE", f"+{key}={keys[key][:24]}: {why}")

    kind = keys.get("proj")
    only("proj", ("tmerc", "utm"), "only transverse Mercator (tmerc, utm) is read")
    if kind is None:
        raise Refused("GEO_REFERENCE", f"no +proj in {text[:80]!r}")
    only("ellps", ("WGS84", "GRS80"), "only the WGS 84 / GRS80 ellipsoid is read (no datum shift is applied)")
    only("datum", ("WGS84",), "only WGS84 is read (no datum shift is applied)")
    only("units", ("m",), "metres only")
    only("vunits", ("m",), "metres only")
    only("type", ("crs",), "a coordinate reference system only")
    only("axis", ("enu",), "east, north, up only")
    for flag in ("south", "no_defs"):
        only(flag, ("",), "a flag without a value")
    if "towgs84" in keys:
        try:
            shift = [float(v) for v in keys["towgs84"].split(",")]
        except ValueError:
            shift = [math.nan]
        if len(shift) not in (3, 7) or any(v != 0 for v in shift):
            raise Refused(
                "GEO_REFERENCE",
                f"+towgs84={keys['towgs84'][:40]}: a datum shift is not applied (GNSS and map must share the datum)",
            )
    heights = "geoid" if "geoidgrids" in keys else "ellipsoid"
    if kind == "utm":
        extra = sorted(set(keys) & {"lat_0", "lon_0", "k", "k_0", "x_0", "y_0"})
        if extra or "zone" not in keys:
            raise Refused("GEO_REFERENCE", f"+proj=utm takes +zone (and +south), not {', '.join(extra) or 'no zone'}")
        zone = f("zone", 0, 1, 60)
        if zone != int(zone):
            raise Refused("GEO_REFERENCE", f"+zone={keys['zone'][:8]} is not a zone number")
        return Projection("utm", 0.0, 6 * zone - 183, 0.9996, 500000.0, 10000000.0 if "south" in keys else 0.0, heights)
    if "zone" in keys or "south" in keys or ("k" in keys and "k_0" in keys):
        raise Refused("GEO_REFERENCE", "+proj=tmerc takes +lat_0, +lon_0, +k (or +k_0), +x_0 and +y_0")
    return Projection(
        "tmerc",
        f("lat_0", 0.0, -90, 90),
        f("lon_0", 0.0, -180, 180),
        f("k_0" if "k_0" in keys else "k", 1.0, 0.99, 1.01),
        f("x_0", 0.0),
        f("y_0", 0.0),
        heights,
    )


def alpasim_origin(root: mc.Element) -> tuple[float, float, float] | None:
    """The ENU origin that AlpaSim's map loader reads from the map (trajdata a0c1310 get_t_rig_enu_from_ecef): +lat_0,
    +lon_0 and +alt_0 or +h_0 (else 0) of the first <geoReference>, each token skipped when it does not read; None
    (AlpaSim keeps the map as it is) without both in range."""
    geos = root.findall(".//geoReference")
    if not geos or geos[0].text is None:
        return None
    lat = lon = alt = None
    for part in geos[0].text.strip().split():
        if "=" not in part:
            continue
        try:
            if part.startswith("+lat_0"):
                lat = float(part.split("=", 1)[1])
            elif part.startswith("+lon_0"):
                lon = float(part.split("=", 1)[1])
            elif part.startswith("+alt_0") or part.startswith("+h_0"):
                alt = float(part.split("=", 1)[1])
        except ValueError:
            continue
    if lat is None or lon is None or not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    if not all(math.isfinite(v) for v in (lat, lon, alt or 0.0)):
        return None
    return lat, lon, alt if alt is not None else 0.0


def header_offset(header: mc.Element) -> tuple[float, float, float]:
    """The <offset> of the header: projected coordinates = map coordinates + (x, y, z). Refuse a rotating hdg
    (OFFSET)."""
    offsets = header.findall("offset")
    if len(offsets) > 1:
        raise Refused("OFFSET", f"{len(offsets)} <offset> elements in <header>")
    if not offsets:
        return 0.0, 0.0, 0.0
    if _num(offsets[0], "hdg", 0.0) != 0:
        raise Refused("OFFSET", "the header <offset> has a non-zero hdg: a rotated offset is not applied")
    return tuple(_num(offsets[0], k, 0.0) for k in "xyz")


def _geoms(road: mc.Element) -> list[Geom]:
    out = []
    for g in road.findall("planView/geometry"):
        kind = next((c.tag for c in g if c.tag != "userData"), "none")
        arc = g.find("arc")
        out.append(
            Geom(
                g,
                _num(g, "s"),
                _num(g, "x"),
                _num(g, "y"),
                _num(g, "hdg"),
                _num(g, "length"),
                _num(arc, "curvature") if kind == "arc" else 0.0,
                kind,
            )
        )
        if out[-1].length < 0:
            raise Refused("XODR", f"road {road.get('id')} geometry s={g.get('s')} has a negative length")
    return out


def _at(g: Geom, ds: float) -> tuple[float, float, float]:
    """The reference line point and heading at ds from the start of the geometry (line and arc)."""
    if abs(g.k) < 1e-12:
        return g.x + math.cos(g.hdg) * ds, g.y + math.sin(g.hdg) * ds, g.hdg
    h = g.hdg + g.k * ds
    return g.x + (math.sin(h) - math.sin(g.hdg)) / g.k, g.y - (math.cos(h) - math.cos(g.hdg)) / g.k, h


def _elevation(road: mc.Element):
    """The map elevation z(s), read as trajdata reads it (map_check._cubic: the last record at or before s). 0 if
    none."""
    recs = [tuple(_num(e, k) for k in ("s", "a", "b", "c", "d")) for e in road.findall("elevationProfile/elevation")]
    return mc._cubic(recs) if recs else (lambda s: 0.0)


def _crop_points(geoms: list[Geom]):
    """The reference line points that decide if a road stays (map coordinates): the start of each geometry, and every
    CROP_M / 4 on a line or an arc."""
    for g in geoms:
        yield g.x, g.y
        if g.kind in ("line", "arc"):
            n = max(1, math.ceil(g.length / (CROP_M / 4)))
            for i in range(1, n + 1):
                yield _at(g, g.length * i / n)[:2]


def _grid(points, cell: float) -> dict:
    grid: dict = {}
    for p in points:
        grid.setdefault((math.floor(p[0] / cell), math.floor(p[1] / cell)), []).append(p)
    return grid


def _nearest(grid: dict, cell: float, x: float, y: float):
    """The nearest point within cell of (x, y) horizontally (None if there is none)."""
    best, bd = None, cell
    cx, cy = math.floor(x / cell), math.floor(y / cell)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for p in grid.get((cx + i, cy + j), ()):
                d = math.hypot(p[0] - x, p[1] - y)
                if d <= bd:
                    best, bd = p, d
    return best


# --- Map point -> world -------------------------------------------------------------------------------------------
class Frame:
    """f: map (x, y, z) -> world. dh is the levelling (m added along the geodetic up)."""

    def __init__(self, proj: Projection, offset: tuple, twb: list, dh: float = 0.0):
        self.proj, self.offset, self.dh = proj, offset, dh
        self.R, self.t = [r[:3] for r in twb[:3]], [twb[i][3] for i in range(3)]

    def world(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        lat, lon = tm_inverse(self.proj, x + self.offset[0], y + self.offset[1])
        d = [a - b for a, b in zip(geodetic_to_ecef(lat, lon, z + self.offset[2] + self.dh), self.t)]
        return tuple(sum(self.R[i][j] * d[i] for i in range(3)) for j in range(3))

    def to_map(self, p) -> tuple[float, float]:
        """World point -> horizontal map coordinates (used only to decide if a road stays)."""
        lat, lon, _ = ecef_to_geodetic(*(sum(self.R[i][j] * p[j] for j in range(3)) + self.t[i] for i in range(3)))
        x, y = tm_forward(self.proj, lat, lon)
        return x - self.offset[0], y - self.offset[1]

    def rotation(self, x: float, y: float, z: float, hdg: float) -> float:
        """The rotation of the horizontal heading at the point (rad), from the image of the point 1 m along hdg."""
        a, b = self.world(x, y, z), self.world(x + math.cos(hdg), y + math.sin(hdg), z)
        return math.atan2(b[1] - a[1], b[0] - a[0]) - hdg

    def up_z(self) -> float:
        """The world z component of the geodetic up at the world origin."""
        lat, lon, _ = ecef_to_geodetic(*self.t)
        return sum(self.R[i][2] * u for i, u in enumerate(up(lat, lon)))


class EnuFrame(Frame):
    """f of AlpaSim's map loader (reading "alpasim"): map (x, y, z) + the header offset are east, north and up at the
    origin (lat, lon, height), then ECEF -> T_world_base⁻¹. dh is added to up."""

    def __init__(self, origin: tuple, offset: tuple, twb: list, dh: float = 0.0):
        super().__init__(Projection("enu", origin[0], origin[1], 1.0, 0.0, 0.0, "ellipsoid"), offset, twb, dh)
        lat, lon = math.radians(origin[0]), math.radians(origin[1])
        self.ref = geodetic_to_ecef(*origin)
        self.enu = (  # the ECEF axes of east, north and up (rows of trajdata's ecef_2_enu_matrix)
            (-math.sin(lon), math.cos(lon), 0.0),
            (-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)),
            (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)),
        )

    def world(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        e = (x + self.offset[0], y + self.offset[1], z + self.offset[2] + self.dh)
        ecef = [self.ref[i] + sum(e[k] * self.enu[k][i] for k in range(3)) for i in range(3)]
        d = [a - b for a, b in zip(ecef, self.t)]
        return tuple(sum(self.R[i][j] * d[i] for i in range(3)) for j in range(3))

    def to_map(self, p) -> tuple[float, float]:
        d = [sum(self.R[i][j] * p[j] for j in range(3)) + self.t[i] - self.ref[i] for i in range(3)]
        return (
            sum(self.enu[0][i] * d[i] for i in range(3)) - self.offset[0],
            sum(self.enu[1][i] * d[i] for i in range(3)) - self.offset[1],
        )


class Moved(NamedTuple):
    geoms: list  # [(Geom, s', start (x', y'), hdg', chord ratio)]
    length: float
    samples: list  # [(s', x', y', z')]: the reference line points every ELEVATION_STEP_M (world)
    fit_m: float
    scale: float  # the maximum of |chord ratio − 1|


def move_road(rid: str, geoms: list[Geom], z_at, frame: Frame) -> Moved:
    """Move the reference line of one road with f (line and arc only)."""
    out, s_new, fit, scale = [], 0.0, 0.0, 0.0
    for gi, g in enumerate(geoms):
        p0 = frame.world(g.x, g.y, z_at(g.s))
        x1, y1, _ = _at(g, g.length)
        z1 = z_at(g.s + g.length)
        chord = math.hypot(x1 - g.x, y1 - g.y)
        if chord < 1.0:  # zero or short (also a closed arc): use the image of 1 m along the start heading
            x1, y1, z1, chord = g.x + math.cos(g.hdg), g.y + math.sin(g.hdg), z_at(g.s), 1.0
        p1 = frame.world(x1, y1, z1)
        lam = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / chord
        phi = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) - math.atan2(y1 - g.y, x1 - g.x)
        if g.length > 0:
            mx, my, _ = _at(g, g.length / 2)
            pm = frame.world(mx, my, z_at(g.s + g.length / 2))
            dx, dy = mx - g.x, my - g.y
            err = math.hypot(
                pm[0] - p0[0] - lam * (math.cos(phi) * dx - math.sin(phi) * dy),
                pm[1] - p0[1] - lam * (math.sin(phi) * dx + math.cos(phi) * dy),
            )
            if err > MAX_FIT_ERROR_M:
                raise Refused(
                    "FIT",
                    f"road {rid} geometry {gi} (s={g.s:g}, <{g.kind}>, {g.length:g} m): its middle is "
                    f"{err:.3f} m off the moved geometry (MAX_FIT_ERROR_M {MAX_FIT_ERROR_M:g}; the scene world "
                    "is tilted, or the geometry is long: split it)",
                )
            fit = max(fit, err)
        scale = max(scale, abs(lam - 1))
        out.append((g, s_new, p0[:2], g.hdg + phi, lam))
        s_new += lam * g.length
    starts = [s for _, s, *_ in out]
    samples = []
    n = max(1, math.ceil(s_new / ELEVATION_STEP_M))
    for k in range(n + 1):
        sk = s_new * k / n
        g, s0, _, _, lam = out[max(bisect.bisect_right(starts, sk) - 1, 0)]
        ds = min(max((sk - s0) / lam, 0.0), g.length)
        x, y, _ = _at(g, ds)
        samples.append((sk, *frame.world(x, y, z_at(g.s + ds))))
    return Moved(out, s_new, samples, fit, scale)


def _s_map(moved: Moved):
    """The s map of a road (map s -> moved s): s'ᵢ + λᵢ (s − sᵢ)."""
    old = [g.s for g, *_ in moved.geoms]

    def s_new(s: float) -> float:
        g, s0, _, _, lam = moved.geoms[max(bisect.bisect_right(old, s) - 1, 0)]
        return s0 + lam * (s - g.s)

    return s_new


def _fmt(v: float) -> str:
    return f"{v:.12g}"


def _dz(poses: list, samples: list) -> list[float]:
    """For each pose: (pose z − the z of the nearest reference line point within LEVEL_RADIUS_M horizontally)."""
    grid = _grid([(x, y, z) for _, x, y, z in samples], LEVEL_RADIUS_M)
    out = []
    for _, x, y, z in poses:
        q = _nearest(grid, LEVEL_RADIUS_M, x, y)
        if q is not None:
            out.append(z - q[2])
    return out


def _thin(poses: list, step_m: float = 1.0) -> list:
    out = [poses[0]]
    for p in poses[1:]:
        if math.dist(p[1:], out[-1][1:]) >= step_m:
            out.append(p)
    return out


def _rewrite_road(road: mc.Element, moved: Moved, frame: Frame) -> None:
    """Write the moved reference line, the s map, the rewritten elevation and the inertial positions into the road
    elements."""
    for g, s0, (x, y), hdg, lam in moved.geoms:
        g.el.set("s", _fmt(s0))
        g.el.set("x", _fmt(x))
        g.el.set("y", _fmt(y))
        g.el.set("hdg", _fmt(hdg))
        g.el.set("length", _fmt(lam * g.length))
        if g.kind == "arc":
            g.el.find("arc").set("curvature", _fmt(g.k / lam))
    road.set("length", _fmt(moved.length))
    s_new = _s_map(moved)
    skip = set(road.find("planView").iter())
    elev = road.find("elevationProfile")
    if elev is None:
        elev = road.makeelement("elevationProfile", {})
        road.insert(list(road).index(road.find("planView")) + 1, elev)
    skip |= set(elev.iter())
    for sec in road.findall("lanes/laneSection"):  # sOffset is the distance from the s of the laneSection
        s_sec = _num(sec, "s", 0.0)
        for el in sec.iter():
            if "sOffset" in el.attrib:
                el.set("sOffset", _fmt(s_new(s_sec + _num(el, "sOffset")) - s_new(s_sec)))
    for el in road.iter():
        if el in skip:
            continue
        for key in ("s", "sStart", "sEnd"):
            if key in el.attrib:
                el.set(key, _fmt(s_new(_num(el, key))))
    for el in road.iter("positionInertial"):
        x, y, z, hdg = (_num(el, k, 0.0) for k in ("x", "y", "z", "hdg"))
        p = frame.world(x, y, z)
        for key, v in zip(("x", "y", "z", "hdg"), (*p, hdg + frame.rotation(x, y, z, hdg))):
            el.set(key, _fmt(v))
    for el in road.iter("cornerInertial"):
        for key, v in zip("xyz", frame.world(*(_num(el, k, 0.0) for k in "xyz"))):
            el.set(key, _fmt(v))
    for e in list(elev):
        elev.remove(e)
    pts = moved.samples
    for (s0, *_, z0), (s1, *_, z1) in zip(pts, [*pts[1:], pts[-1]]):
        mc.sub_element(
            elev, "elevation", s=_fmt(s0), a=_fmt(z0), b=_fmt((z1 - z0) / (s1 - s0) if s1 > s0 else 0.0), c="0", d="0"
        )


def _prune(root: mc.Element, kept: list[mc.Element]) -> None:
    """Remove the dropped roads, the road links and junction connections to them, and junctions left without a
    connection."""
    ids = {r.get("id") for r in kept}
    for road in root.findall("road"):
        if road not in kept:
            root.remove(road)
    for junction in root.findall("junction"):
        for conn in junction.findall("connection"):
            if conn.get("incomingRoad") not in ids or conn.get("connectingRoad") not in ids:
                junction.remove(conn)
        if junction.find("connection") is None:
            root.remove(junction)
    junctions = {j.get("id") for j in root.findall("junction")}
    for road in kept:
        link = road.find("link")
        for el in list(link) if link is not None else []:
            target = ids if el.get("elementType") == "road" else junctions
            if el.tag in ("successor", "predecessor") and el.get("elementId") not in target:
                link.remove(el)
        if road.get("junction", "-1") not in junctions:
            road.set("junction", "-1")


# --- Whole map ----------------------------------------------------------------------------------------------------
def world_to_ecef(scene: dict) -> tuple[list, str, float, list[str]]:
    """-> (T_world_base, source, world tilt (degrees), summary lines): the scene's T_world_base."""
    twb = scene["twb"]
    if twb is not None and not _finite_4x4(twb):
        raise Refused("T_WORLD_BASE", "rig_trajectories.json has a T_world_base that is not a 4x4 of finite numbers")
    if twb is None:
        raise Refused("T_WORLD_BASE", "the scene has no T_world_base: its rig_trajectories.json gives none")
    tilt = check_twb(twb, "the scene's T_world_base")
    return twb, "scene", tilt, ["T_world_base: the scene's rig_trajectories.json"]


def move_map(scene: dict, src: bytes, reading: str = "proj") -> tuple[bytes, list[str]]:
    """The scene (map_check.read_scene) and the supplier map -> (the map in the scene frame, summary lines).
    reading: "proj" (the PROJ string of the <geoReference>) or "alpasim" (as AlpaSim's map loader reads it: module
    doc). Unreadable for unreadable input, Refused for a refusal."""
    try:
        text = src.decode("utf-8")
    except UnicodeDecodeError as e:
        raise mc.Unreadable(f"the map is not UTF-8 ({e})")
    mc.refuse_dtd(text)
    root = mc.parse_xml(text, "the map")
    twb, source, tilt, lines = world_to_ecef(scene)
    if root.tag != "OpenDRIVE":
        raise Refused("XODR", f"the root element is <{root.tag}>, not <OpenDRIVE>")
    header = root.find("header")
    if reading == "alpasim":
        origin = alpasim_origin(root)
        if origin is None or header is None:
            raise Refused(
                "GEO_REFERENCE",
                "no <geoReference> in <header> with +lat_0 and +lon_0 in range and a finite +alt_0 / +h_0: the move "
                "as AlpaSim reads the map needs all three",
            )
        # Only those of <header> are removed below: one left elsewhere would make AlpaSim move the map again
        if any(g not in header.findall("geoReference") for g in root.findall(".//geoReference")):
            raise Refused("GEO_REFERENCE", "a <geoReference> outside <header>: the moved map would keep it")
        offset = header_offset(header)
        if any(offset):  # the loader's reading of a header offset is not part of this move
            raise Refused("OFFSET", "the header has an <offset>: the move as AlpaSim reads the map takes none")
        proj = Projection("enu", origin[0], origin[1], 1.0, 0.0, 0.0, "ellipsoid")

        def make(dh: float = 0.0) -> Frame:
            return EnuFrame(origin, offset, twb, dh)

    else:
        proj = projection(root)
        offset = header_offset(header)

        def make(dh: float = 0.0) -> Frame:
            return Frame(proj, offset, twb, dh)

    frame = make()

    if len(scene["poses"]) < 2:
        raise Refused(
            "POSES", f"{len(scene['poses'])} rig pose(s) in the scene: the map is cropped and levelled to the drive"
        )
    poses = _thin(scene["poses"])
    grid = _grid([frame.to_map(p[1:]) for p in poses], CROP_M)
    roads = root.findall("road")
    geoms = {r: _geoms(r) for r in roads}
    kept = [r for r in roads if any(_nearest(grid, CROP_M, x, y) for x, y in _crop_points(geoms[r]))]
    if not kept:
        raise Refused(
            "NO_OVERLAP",
            f"no road of the map within CROP_M {CROP_M:g} m of the recorded poses: the map "
            "does not cover the drive, or the georeference is wrong",
        )
    for road in kept:
        for gi, g in enumerate(geoms[road]):
            if g.kind not in ("line", "arc"):
                raise Refused(
                    "GEOMETRY",
                    f"road {road.get('id')} geometry {gi} (s={g.s:g}) is <{g.kind}>, not <line> "
                    "or <arc>: trajdata at AlpaSim's pin reads only <line> and <arc> geometries",
                )
    z_at = {r: _elevation(r) for r in kept}

    # Levelling: the median height difference between the recorded poses and the reference line (at the map
    # heights) becomes dh along the geodetic up
    dz = _dz(poses, [p for r in kept for p in move_road(r.get("id"), geoms[r], z_at[r], frame).samples])
    if not dz:
        raise Refused(
            "NO_OVERLAP",
            f"no recorded pose within LEVEL_RADIUS_M {LEVEL_RADIUS_M:g} m of a road's reference "
            "line: the map does not cover the drive, or the georeference is wrong",
        )
    dh = statistics.median(dz) / frame.up_z()
    if abs(dh) > MAX_Z_OFFSET_M:
        raise Refused(
            "Z_OFFSET",
            f"the map's heights are {-dh:+.1f} m off the drive's rig height (MAX_Z_OFFSET_M "
            f"{MAX_Z_OFFSET_M:g}): another height reference or unit, or the wrong georeference",
        )
    frame = make(dh)
    moved = {r: move_road(r.get("id"), geoms[r], z_at[r], frame) for r in kept}
    left = sorted(_dz(poses, [p for m in moved.values() for p in m.samples]))

    for road in kept:
        _rewrite_road(road, moved[road], frame)
    _prune(root, kept)
    for el in header.findall("geoReference") + header.findall("offset"):
        header.remove(el)
    for key in ("north", "south", "east", "west"):
        header.attrib.pop(key, None)
    fit = max(m.fit_m for m in moved.values())
    scale = max(m.scale for m in moved.values()) * 1e6
    provenance = {
        "tool": "scripts/map_georef.py",
        "source_sha256": hashlib.sha256(src).hexdigest(),
        "georeference": source,
        "projection": proj.kind,
        "heights": proj.heights,
        "roads_kept": len(kept),
        "roads_dropped": len(roads) - len(kept),
        "z_offset_m": round(dh, 3),
        "max_fit_error_m": round(fit, 4),
        "scale_ppm": round(scale, 1),
        "tilt_deg": round(tilt, 3),
    }
    mc.sub_element(header, "userData", code=USER_DATA_CODE, value=json.dumps(provenance, separators=(",", ":")))
    q = statistics.quantiles(left, n=10) if len(left) > 1 else (left or [math.nan]) * 9
    first = scene["poses"][0]
    lines += [
        f"projection: {proj.kind}{' (as AlpaSim reads the map)' if proj.kind == 'enu' else ''}"
        f"{' with geoid heights' if proj.heights == 'geoid' else ''}, header offset "
        f"{'applied' if any(offset) else 'none'}",
        f"world z axis {tilt:.2f} deg from the geodetic up; the first rig pose is {math.dist(first[1:], (0, 0, 0)):.2f} "
        "m from the world origin",
        f"roads: {len(kept)} kept, {len(roads) - len(kept)} dropped (CROP_M {CROP_M:g} m)",
        f"heights moved {dh:+.2f} m along the geodetic up; left over at {len(left)} pose(s): p10 {q[0]:+.2f} m, "
        f"p90 {q[-1]:+.2f} m",
        f"geometry: largest fit error {fit:.3f} m, largest scale {scale:.0f} ppm (lane widths and polynomial "
        "coefficients keep their values)",
    ]
    return mc.xml_bytes(root, encoding="utf-8", xml_declaration=True), lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("usdz", help="your scene (NuRec USDZ with rig_trajectories.json)")
    ap.add_argument("xodr", help="the supplier's OpenDRIVE map with a PROJ <geoReference>")
    ap.add_argument("out", help=f"the scene-frame map to write (then {CLI} map check)")
    a = ap.parse_args(argv)
    if os.path.realpath(a.out) in (os.path.realpath(a.xodr), os.path.realpath(a.usdz)):
        print(f"map_georef: {a.out} is an input: write the scene-frame map to another file", file=sys.stderr)
        return 2
    try:
        with open(a.xodr, "rb") as f:
            src = f.read()
        data, lines = move_map(mc.read_scene(a.usdz), src)
        tmp = f"{a.out}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, a.out)
    except (mc.Unreadable, OSError) as e:
        print(f"map_georef: {e}", file=sys.stderr)
        return 2
    except Refused as r:
        print(f"map_georef: {a.xodr} on {a.usdz}")
        print(f"FAIL {r.rule}: {r.text}")
        print("FAIL")
        return 1
    print(f"map_georef: {a.xodr} on {a.usdz} -> {a.out}")
    for line in lines:
        print(f"  {line}")
    print(f"wrote {a.out}: check it with {CLI} map check ({CLI} map georef runs it next)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
