#!/usr/bin/env python3
"""dataset_maps.py: the maps of the dataset import (docs/design/datasets.md D11). A source's map is never discarded.

prepare() runs the adapter's maps() and every check before anything of the scene is written, so a scene whose map is
wrong is refused whole. A map whose check fails is kept with its FAIL verdict: the AlpaSim runner checks a SCENE_MAP
again before any GPU work.
Standard library at import. map_check.py parses the XML with defusedxml (pins/pip/dataset-import).
"""

from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import math
import os
import statistics
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import dataset_adapters as A
import dataset_origin as O

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_SCHEMA = "physical-ai/map-check"
MAP_PII = "unredacted"  # the class of the NCore copies (dataset_import.NCORE_PII): a map locates the drive
START_US = 0  # the check covers the whole recording, from the first rig pose
CONTENT_TYPES = {
    ".xodr": "application/xml",
    ".xml": "application/xml",
    ".osm": "application/xml",
    ".json": "application/json",
}


def _script(name: str, module: str):
    """scripts/<name> next to this file (the job's /tmp), else in the checkout, by path."""
    for p in (os.path.join(HERE, name), os.path.join(HERE, "..", "..", "scripts", name)):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location(module, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(name)


@lru_cache(maxsize=None)
def map_check():
    """scripts/map_check.py by path (_script)."""
    return _script("map_check.py", "_pai_map_check_dataset")


@lru_cache(maxsize=None)
def map_georef():
    """scripts/map_georef.py by path (_script); it imports map_check.py from its own folder."""
    return _script("map_georef.py", "_pai_map_georef_dataset")


class NotMoved(ValueError):
    """scene_frame() cannot move the map into the scene frame: the reason."""


def scene_frame(xodr: Path, rig: dict, twb, out: Path) -> Path:
    """A source's map.xodr in the frame of its scene's rig poses: the file itself without a <geoReference>, else moved
    to out as AlpaSim's loader moves it. twb: T_world_base (world -> ECEF). NotMoved: the import keeps only the
    source's file."""
    G = map_georef()
    src = Path(xodr).read_bytes()
    try:
        text = src.decode("utf-8")
        G.mc.refuse_dtd(text)
        # The map check's rule of a <geoReference>: a map that fails it is never kept as is
        if G.mc._geo_reference(G.mc.parse_xml(text, "the map")) is None:
            return Path(xodr)
        if twb is None:
            raise NotMoved(
                "T_WORLD_BASE: the map has a <geoReference>, and rig_trajectories.json has no T_world_base to move it"
            )
        moved, _ = G.move_map(G.mc.scene_of(rig, "the rig poses", twb=twb), src, reading="alpasim")
    except G.Refused as e:
        raise NotMoved(f"{e.rule}: {e.text}"[:300]) from None
    except (G.mc.Unreadable, UnicodeDecodeError) as e:
        raise NotMoved(f"UNREADABLE: {str(e)[:280]}") from None
    except NotMoved:
        raise
    except Exception as e:  # noqa: BLE001  any other error on third-party geometry: the source's file stays
        raise NotMoved(f"MOVE_ERROR: the move stopped ({type(e).__name__})") from None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(moved)
    return out


class Prepared(NamedTuple):
    """A scene's map, checked and ready to write."""

    files: tuple  # (kind, key, local path) of each native file (map-native) and of map.xodr (map-xodr)
    check_key: str  # map_check.json ("" without a map.xodr: nothing to check)
    check: bytes
    verdict: str  # the check's verdict, PASS or FAIL ("" without a map.xodr)
    facts: dict  # the drive's measured map facts (stacks/modalities.py MEASURED map)


def no_map() -> dict:
    """The measured map facts of a drive whose map the import did not get."""
    return {"native_files": 0, "xodr": False}


def _file(path, work: Path, what: str) -> Path:
    """A regular file in the work folder (no link), or ValueError."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"{what}: not a regular file of the work folder")
    try:
        p.resolve().relative_to(work.resolve())
    except ValueError:
        raise ValueError(f"{what}: outside the work folder") from None
    return p


def check_record(xodr: bytes, rig: dict) -> dict:
    """map_check.json of one map.xodr against the rig poses. A map or poses that do not read, or a check that stops,
    give a FAIL."""
    mc = map_check()
    scene = None
    try:
        scene = mc.scene_of(rig, "the rig poses")
        fails, warns, lines = mc.check_scene(scene, xodr, START_US)
    except mc.Unreadable as e:
        fails, warns, lines = [("UNREADABLE", str(e)[:300])], [], []
    except Exception as e:  # noqa: BLE001  any other error of the checker on third-party geometry: the map stays, FAIL
        fails, warns, lines = [("CHECK_ERROR", f"the map check stopped ({type(e).__name__})")], [], []
    return {
        "schema": CHECK_SCHEMA,
        "schema_version": 1,
        "verdict": "FAIL" if fails else "PASS",
        "checker": "scripts/map_check.py",
        "map": "map.xodr",
        "map_sha256": hashlib.sha256(xodr).hexdigest(),
        "start_us": START_US,
        "poses": len(scene["poses"]) if scene else 0,
        "fails": [{"rule": r, "text": t} for r, t in fails],
        "warns": [{"rule": r, "text": t} for r, t in warns],
        "lines": lines,
    }


def prepare(adapter, fetched, out_dir: Path, work: Path, source: str, drive_id: str, run_id: str) -> Optional[Prepared]:
    """The scene's map from adapter.maps(), checked, or None. ValueError refuses the scene: nothing of it is written."""
    L = A.L
    out_dir.mkdir(parents=True, exist_ok=True)
    got = adapter.maps(fetched, out_dir)
    if got is not None and not isinstance(got, A.SceneMap):
        raise ValueError("maps(): not a SceneMap")
    if got is None or not (got.native or got.xodr):
        if A.declares_map(adapter):
            raise ValueError(
                "the source holds a native map (its profile), and maps() gives no file of the scene: a "
                "map is never discarded"
            )
        return None
    files, names = [], set()
    for item in got.native:
        if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)):
            raise ValueError("maps(): native is (name, path) pairs")
        name, path = item
        if name in names:
            raise ValueError(f"maps(): two native files named {name[:80]!r}")
        names.add(name)
        try:
            key = L.map_native_key(source, drive_id, run_id, name)
        except ValueError:
            raise ValueError(f"maps(): the native name {name[:80]!r} is not a data path of stacks/layout.py") from None
        files.append(("map-native", key, _file(path, work, f"native {name[:80]}")))
    if A.declares_map(adapter) and not files:
        raise ValueError("the source holds a native map (its profile), and maps() gives no native file of the scene")
    if not got.xodr:
        return Prepared(tuple(files), "", b"", "", {"native_files": len(files), "xodr": False})
    xodr = _file(got.xodr, work, "map.xodr")
    if not (isinstance(got.rig, dict) and got.rig):
        raise ValueError("maps(): a map.xodr needs the rig poses of the scene (rig), which its check matches it to")
    record = check_record(xodr.read_bytes(), got.rig)
    files.append(("map-xodr", L.map_xodr_key(source, drive_id, run_id), xodr))
    body = (json.dumps(record, indent=1, sort_keys=True) + "\n").encode("utf-8")
    return Prepared(
        tuple(files),
        L.map_check_key(source, drive_id, run_id),
        body,
        record["verdict"],
        {"native_files": len(files) - 1, "xodr": True},
    )


def write(put, s3, bucket: str, prepared: Prepared, run_id: str, outputs: list) -> Optional[dict]:
    """Puts a prepared map into the artifacts bucket, map_check.json last. outputs gets (name, S3 URI, sha256) of each
    object. Returns the drive's map check, or None without a map.xodr."""
    for kind, key, path in prepared.files:
        put(
            s3,
            bucket,
            key,
            path=path,
            pii=MAP_PII,
            run=run_id,
            content_type=CONTENT_TYPES.get(Path(key).suffix, "application/octet-stream"),
        )
        outputs.append((kind, f"s3://{bucket}/{key}", O.sha256_file(path)[0]))
    if not prepared.check_key:
        return None
    put(s3, bucket, prepared.check_key, body=prepared.check, pii=MAP_PII, run=run_id, content_type="application/json")
    uri, sha = f"s3://{bucket}/{prepared.check_key}", hashlib.sha256(prepared.check).hexdigest()
    outputs.append(("map-check", uri, sha))
    return A.M.check(prepared.verdict, uri, sha)


# --- the OpenDRIVE of a converted lane map (D11; the map contract of docs/nurec-alpasim-extras.md) --------------------
SIMPLIFY_M = 0.05  # a lane point is dropped when the line without it stays this near it (plan, height and width)
MIN_STEP_M = 0.01  # lane points nearer than this to the point before are one point
HEIGHT_NEAR_M = 3.0  # a rig position this near a lane point (plan view) gives a height difference


class LaneRoad(NamedTuple):
    """One lane of a converted map, written as one road."""

    id: object  # the road ID: the source's lane ID
    line: list  # the lane centre [(x, y, z, width)] in the scene frame (lane_line), at least two points
    type: str  # the OpenDRIVE lane type: driving, biking or bus
    speed: str = ""  # a <speed> element of the lane, or ""


def _steps(pts: list) -> list:
    """The points that are MIN_STEP_M or more (plan view) from the point kept before them."""
    out = []
    for p in pts:
        if not out or math.dist(p[:2], out[-1][:2]) >= MIN_STEP_M:
            out.append(p)
    return out


def _simplify(pts: list, tol: float) -> list:
    """Ramer-Douglas-Peucker on all values of a point (x, y, z, width), to tol."""
    keep = [True] + [False] * (len(pts) - 2) + [True]
    dims = range(len(pts[0]))
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        a, b = pts[i], pts[j]
        ab = [b[k] - a[k] for k in dims]
        n = sum(v * v for v in ab)
        far, at = tol, None
        for m in range(i + 1, j):
            ap = [pts[m][k] - a[k] for k in dims]
            t = 0.0 if n == 0 else max(0.0, min(1.0, sum(x * y for x, y in zip(ap, ab)) / n))
            d = math.dist(pts[m], [a[k] + t * ab[k] for k in dims])
            if d > far:
                far, at = d, m
        if at is not None:
            keep[at] = True
            stack += [(i, at), (at, j)]
    return [p for p, k in zip(pts, keep) if k]


def lane_line(pts: list) -> list:
    """A lane centre for its road: the points MIN_STEP_M or more apart, simplified to SIMPLIFY_M."""
    line = _steps(pts)
    return _steps(_simplify(line, SIMPLIFY_M)) if len(line) > 1 else line


def height_shift(lanes, positions: list):
    """The median height of the rig positions [(x, y, z)] above the nearest lane point within HEIGHT_NEAR_M (plan
    view), or None."""
    cell, grid = 2 * HEIGHT_NEAR_M, {}
    for pts in lanes:
        for p in pts:
            grid.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append(p)
    dz = []
    for x, y, z in positions[:: max(1, len(positions) // 200)]:
        cx, cy = int(x // cell), int(y // cell)
        near = [p for i in (-1, 0, 1) for j in (-1, 0, 1) for p in grid.get((cx + i, cy + j), ())]
        best = min(near, key=lambda p: math.hypot(p[0] - x, p[1] - y), default=None)
        if best is not None and math.hypot(best[0] - x, best[1] - y) <= HEIGHT_NEAR_M:
            dz.append(z - best[2])
    return statistics.median(dz) if dz else None


def _f(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}"


def _polys(s: list, values: list, scale: float = 1.0) -> list:
    """(s, a, b) of the linear pieces of values along s: one piece when the values are equal."""
    if len({_f(v * scale) for v in values}) == 1:
        return [(0.0, values[0] * scale, 0.0)]
    return [
        (s[i], values[i] * scale, (values[i + 1] - values[i]) * scale / (s[i + 1] - s[i])) for i in range(len(s) - 1)
    ]


def lane_xodr(roads: list, edges, code: str, user: dict, dz: float = 0.0) -> str:
    """The map.xodr text of a lane map: one road per LaneRoad, one right lane -1 on its centre, heights moved by dz.
    edges: (u, v) when lane u leads to v. A single successor or predecessor gets a road link; the other edges are
    connections of one junction. user: a JSON object, the header's userData of code."""
    ids = {r.id for r in roads}
    edges = {(u, v) for u, v in edges if u in ids and v in ids and u != v}
    outs, ins = {}, {}
    for u, v in edges:
        outs.setdefault(u, []).append(v)
        ins.setdefault(v, []).append(u)
    succ = {u: vs[0] for u, vs in outs.items() if len(vs) == 1}
    pred = {v: us[0] for v, us in ins.items() if len(us) == 1}
    joins = sorted((u, v) for u, v in edges if succ.get(u) != v and pred.get(v) != u)
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<OpenDRIVE>",
        '  <header revMajor="1" revMinor="6">',
        f'    <userData code="{code}" value="{html.escape(json.dumps(user, sort_keys=True))}"/>',
        "  </header>",
    ]
    for road in roads:
        rid, line = road.id, road.line
        geoms, elev, ss, s = [], [], [], 0.0
        for a, b in zip(line, line[1:]):
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            hdg = math.atan2(b[1] - a[1], b[0] - a[0])
            geoms.append(
                f'      <geometry s="{_f(s)}" x="{_f(a[0])}" y="{_f(a[1])}" hdg="{_f(hdg, 9)}" '
                f'length="{_f(length)}"><line/></geometry>'
            )
            elev.append(
                f'      <elevation s="{_f(s)}" a="{_f(a[2] + dz)}" b="{_f((b[2] - a[2]) / length, 9)}" c="0" d="0"/>'
            )
            ss.append(s)
            s += round(length, 4)
        ss.append(s)
        widths = [p[3] for p in line]
        offsets = "".join(
            f'      <laneOffset s="{_f(s0) if s0 else 0}" a="{_f(a)}" b="{_f(b, 9) if b else 0}" c="0" d="0"/>\n'
            for s0, a, b in _polys(ss, widths, 0.5)
        )
        width = "".join(
            f'<width sOffset="{_f(s0) if s0 else 0}" a="{_f(a)}" b="{_f(b, 9) if b else 0}" c="0" d="0"/>'
            for s0, a, b in _polys(ss, widths)
        )
        link = "".join(
            [
                f'<predecessor elementType="road" elementId="{pred[rid]}" contactPoint="end"/>' if rid in pred else "",
                f'<successor elementType="road" elementId="{succ[rid]}" contactPoint="start"/>' if rid in succ else "",
            ]
        )
        lane_link = "".join(
            ['<predecessor id="-1"/>' if rid in pred else "", '<successor id="-1"/>' if rid in succ else ""]
        )
        out += [
            f'  <road id="{rid}" length="{_f(s)}" junction="-1">',
            *([f"    <link>{link}</link>"] if link else []),
            "    <planView>",
            *geoms,
            "    </planView>",
            "    <elevationProfile>",
            *elev,
            "    </elevationProfile>",
            "    <lanes>",
            offsets.rstrip("\n"),
            '      <laneSection s="0">',
            '        <center><lane id="0" type="none"/></center>',
            f'        <right><lane id="-1" type="{road.type}">'
            + (f"<link>{lane_link}</link>" if lane_link else "")
            + f"{width}{road.speed}</lane></right>",
            "      </laneSection>",
            "    </lanes>",
            "  </road>",
        ]
    if joins:
        out.append('  <junction id="1" name="lane connections">')
        out += [
            f'    <connection id="{n}" incomingRoad="{u}" connectingRoad="{v}" contactPoint="start">'
            '<laneLink from="-1" to="-1"/></connection>'
            for n, (u, v) in enumerate(joins)
        ]
        out.append("  </junction>")
    out.append("</OpenDRIVE>")
    return "\n".join(out) + "\n"
