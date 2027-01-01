#!/usr/bin/env python3
"""A scenario spec (scenario.yaml) -> scenario.xosc, map.xodr and scenario.json. Standard library, mini_yaml and
defusedxml only. The same spec gives the same bytes with either YAML parser: every number goes through num() and fmt().
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import reprlib
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
ROOT = SCRIPTS.parent


def _load(name: str, *paths: Path):
    for p in paths:
        if p.is_file():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{paths[0].name} not found")


MY = _load("_pai_scenario_mini_yaml", SCRIPTS / "flywheel" / "mini_yaml.py")
# The preview's rules, so that compile refuses what the preview job would refuse
PV = _load("_pai_scenario_preview", HERE / "preview.py")
O = PV.openscenario  # the module that preview.py loaded
MC, SE = O.map_check, O.scene_edit_usdz  # the modules that openscenario.py itself uses
LAYOUT = _load("_pai_scenario_layout", SCRIPTS / "layout.py", ROOT / "stacks" / "layout.py")  # RUN_ID_RE, keys
# look and tags take this schema's values, no taxonomy of their own
TAG_SCHEMA = ROOT / "containers" / "search_tags" / "tag_schema_v2.json"
EXAMPLES = HERE / "examples"

SCHEMA = 1  # of scenario.json
EGO = O.EGO
AUTHOR = "sample-physical-ai-autonomous-vehicle-toolchain"
DATE = "2000-01-01T00:00:00"  # a fixed FileHeader date: the same spec gives the same bytes
MAX_SPEC_BYTES = 256 << 10
MAX_TRACKS_BYTES = 256 << 20  # a sequence_tracks.json: the input limit of scripts/nurec_tracks.py
FILES = ("scenario.yaml", "scenario.xosc", "map.xodr", "scenario.json")
MAP_KINDS = ("template", "road", "scene", "xodr")
ROUTES = ("preview", "a", "b")
EFFECTS = {
    "esmini": "esmini acts on it (scenario.xosc, map.xodr)",
    "preview": "only the scene-less preview and route b; never in scenario.xosc (docs/design/openscenario.md D3)",
    "prompt": "only the Cosmos prompt; never esmini or the preview render",
    "measured": "the preview's verdict measures it; never assumed",
    "route_b_only": "only route b",
    "record": "kept in scenario.json only (name, route, provenance, search tags)",
}
NAME_MAX = 48  # an actor or event name: the storyboard names made from it (<name>Maneuver) stay within NAME_RE
# type -> box [length, width, height] m, front axle x m, track width m, wheel diameter m (car = the examples' box)
VEHICLES = {
    "car": ([4.6, 1.9, 1.5], 2.7, 1.6, 0.7),
    "truck": ([8.0, 2.5, 3.2], 5.0, 2.0, 1.0),
    "bus": ([12.0, 2.55, 3.2], 6.5, 2.1, 1.0),
}
# The VEHICLE_LABELS that bind() prefers for each type
FAMILY = {
    "car": {"auto", "automobile", "car", "passenger_car", "vehicle", "other_vehicle"},
    "truck": {"heavy_truck", "truck", "trailer"},
    "bus": {"bus"},
}
MAX_SPEED_MPS, MAX_DECEL_MPS2 = 50.0, 10.0  # the Performance of every vehicle: esmini caps at it, so refuse above
LANES = {"same": 0, "left": 1, "right": -1}  # RelativeLanePosition dLane and RelativeTargetLane value: + = left
ROUTE_A_MIN_S = O.MIN_TRAFFIC_DURATION_US / 1e6  # openscenario prepare refuses a shorter scenario
FORCE_GT_S = O.FORCE_GT_DURATION_US / 1e6
# Route b's Cosmos 3 window: (POSES - 1) / FPS of cosmos3/wsm_scene.py, which needs numpy (a test compares)
ROUTE_B_WINDOW_S = 297 / 30
MIN_CURVE_RADIUS_M, TESTED_CURVE_RADIUS_M = 20.0, 100.0
TEMPLATES = {
    "straight_2lane": {
        "lanes": 2,
        "length_m": 500.0,
        "lane_width_m": 3.5,
        "curve_radius_m": 0.0,
        "description": "straight, 2 lanes of 3.5 m in one direction, 500 m (scripts/openscenario_examples' road)",
    },
    "straight_3lane": {
        "lanes": 3,
        "length_m": 500.0,
        "lane_width_m": 3.5,
        "curve_radius_m": 0.0,
        "description": "straight, 3 lanes of 3.5 m in one direction, 500 m",
    },
    "curve_2lane": {
        "lanes": 2,
        "length_m": 500.0,
        "lane_width_m": 3.5,
        "curve_radius_m": 250.0,
        "description": "2 lanes of 3.5 m, 500 m: 125 m straight, a left curve of 250 m radius, 125 m straight",
    },
}
EXPECT_KINDS = tuple(PV.EXPECT_DEFAULTS)
S3_XODR = re.compile(rf"s3://{O.BUCKET_RE}/datasets/[A-Za-z0-9._/-]+\.xodr")
SHA256 = re.compile(r"[0-9a-f]{64}")
TRACK = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _row(
    path,
    type_,
    effect,
    *,
    on=ROUTES,
    unit=None,
    limits=None,
    tested=None,
    enum=None,
    enum_of=None,
    default=None,
    required=False,
):
    return {
        "path": path,
        "type": type_,
        "unit": unit,
        "limits": limits,
        "tested": tested,
        "enum": list(enum) if enum else None,
        "enum_of": enum_of,
        "default": default,
        "required": required,
        "routes": list(on),
        "effect": effect,
        "help": HELP.get(path, ""),
    }


PB = ("preview", "b")
V = MAX_SPEED_MPS
HELP = {
    "scenario.name": "the folder name, here and on S3: lower case, a letter or digit first (stacks/layout.py name)",
    "scenario.description": "one line: the FileHeader and the Cosmos prompt",
    "scenario.length_s": "the stop time (StopTrigger)",
    "scenario.route": "preview: no scene; a: a NuRec scene of your own, then AlpaSim; b: a road of its own, Cosmos",
    "scenario.source": "provenance of an agent-written spec (author, model, prompt_sha256 of the request)",
    "map": "exactly one of template, road, scene, xodr",
    "map.template": "a map template (the templates command lists them)",
    "map.road": "a road of its own: lines and one arc",
    "map.road.lanes": "driving lanes in one direction",
    "map.road.curve_radius_m": f"0 = straight; else a left curve of this radius ({MIN_CURVE_RADIUS_M:g} m or more, "
    f"tested from {TESTED_CURVE_RADIUS_M:g} m) over the middle half of the road",
    "map.scene": "a NuRec run: the scene's map.xodr (route a; the preview reads it from the USDZ)",
    "map.xodr": "s3://<artifacts-bucket>/datasets/<...>/map.xodr",
    "ego": "never in scenario.xosc: the driver under test drives Ego (route a: the recorded drive)",
    "ego.lane": "1 = the rightmost lane of the driving direction",
    "ego.start_m": "s along the reference line",
    "actors": "the other road users: vehicles only",
    "actors[].name": "not Ego",
    "actors[].type": "its box (route a: the bound track's cuboid replaces it)",
    "actors[].lane": "relative to the ego lane",
    "actors[].ahead_m": "its start along the lane from Ego (RelativeLanePosition ds); negative = behind",
    "actors[].speed_rel_mps": "its start speed relative to Ego's (one of speed_rel_mps, speed_mps)",
    "actors[].speed_mps": "its start speed",
    "events": "what the actors do",
    "events[].name": "unique: the esmini log names it",
    "events[].actor": "an actor's name (never Ego)",
    "events[].when": "exactly one key",
    "events[].when.gap_lt_m": "the actor is less than this far ahead of or behind Ego, bumper to bumper",
    "events[].when.time_s": "the simulation time",
    "events[].when.after": "another event's action has ended",
    "events[].to": "lane_change: the target lane",
    "events[].duration_s": "lane_change (sinusoidal, more than 0) and speed (linear; 0 = a step)",
    "events[].speed_rel_mps": "speed: the target relative to Ego's speed",
    "events[].speed_mps": "speed: the target",
    "events[].decel_mps2": "stop: the deceleration to 0",
    "expect": "what the preview's verdict measures",
    **{
        f"expect.{k}": f"{text} (the default of each kind: preview.py EXPECT_DEFAULTS)"
        for k, (_, _, text) in PV.EXPECT_KEYS.items()
    },
    "look": "reaches only the Cosmos prompt",
    "tags": "search tags of containers/search_tags/tag_schema_v2.json",
    "tags.*": "a field of the tag schema without tag_ (an enum value, or a list)",
    "bind": "route a and the preview of a scene: actor -> track of the scene",
    "bind.*": "a track ID of sequence_tracks.json (the bind command proposes one)",
}
# limits: refused outside (a mapping: its key count, a list: its length). tested: a warning outside. on: the routes
# where it has its effect. A `*` key takes any name. normalise() holds the rules across fields.
FIELDS = (
    _row("scenario", "mapping", "record", required=True),
    _row("scenario.name", "folder", "record", limits=[1, 64], required=True),
    _row("scenario.description", "text", "prompt", limits=[0, 300], default=""),
    _row("scenario.length_s", "number", "esmini", unit="s", limits=[1, PV.MAX_LENGTH_S], tested=[5, 30], required=True),
    _row("scenario.route", "enum", "record", enum=ROUTES, default="preview"),
    _row("scenario.source", "mapping", "record"),
    _row("scenario.source.author", "text", "record", limits=[1, 64]),
    _row("scenario.source.model", "text", "record", limits=[1, 128]),
    _row("scenario.source.prompt_sha256", "sha256", "record"),
    _row("map", "mapping", "esmini", required=True),
    _row("map.template", "enum", "esmini", on=PB, enum=TEMPLATES),
    _row("map.road", "mapping", "esmini", on=PB),
    _row("map.road.lanes", "int", "esmini", on=PB, limits=[1, 6], tested=[1, 4], required=True),
    _row("map.road.length_m", "number", "esmini", on=PB, unit="m", limits=[50, 5e3], tested=[200, 1e3], required=True),
    _row("map.road.lane_width_m", "number", "esmini", on=PB, unit="m", limits=[2.5, 6], tested=[3, 4], default=3.5),
    _row("map.road.curve_radius_m", "number", "esmini", on=PB, unit="m", limits=[0, 100000], default=0.0),
    _row("map.scene", "run_id", "esmini", on=("preview", "a")),
    _row("map.xodr", "uri", "esmini", on=("preview", "a")),
    _row("ego", "mapping", "preview", required=True),
    _row("ego.lane", "int", "preview", limits=[1, 6], default=1),
    _row("ego.start_m", "number", "preview", unit="m", limits=[0, 5000], default=50.0),
    _row("ego.speed_mps", "number", "preview", unit="m/s", limits=[0, V], tested=[5, 30], required=True),
    _row("actors", "list", "esmini", limits=[1, 8], required=True),
    _row("actors[].name", "name", "esmini", limits=[1, NAME_MAX], required=True),
    _row("actors[].type", "enum", "esmini", enum=VEHICLES, default="car"),
    _row("actors[].lane", "enum", "esmini", enum=LANES, required=True),
    _row("actors[].ahead_m", "number", "esmini", unit="m", limits=[-500, 500], tested=[-60, 150], required=True),
    _row("actors[].speed_rel_mps", "number", "esmini", unit="m/s", limits=[-V, V], tested=[-15, 15]),
    _row("actors[].speed_mps", "number", "esmini", unit="m/s", limits=[0, V], tested=[0, 30]),
    _row("events", "list", "esmini", limits=[1, 16], required=True),
    _row("events[].name", "name", "esmini", limits=[1, NAME_MAX], required=True),
    _row("events[].actor", "ref", "esmini", required=True),
    _row("events[].when", "mapping", "esmini", limits=[1, 1], required=True),
    _row("events[].when.gap_lt_m", "number", "esmini", unit="m", limits=[0.5, 500], tested=[5, 50]),
    _row("events[].when.time_s", "number", "esmini", unit="s", limits=[0, PV.MAX_LENGTH_S], tested=[2, 20]),
    _row("events[].when.after", "ref", "esmini"),
    _row("events[].do", "enum", "esmini", enum=("lane_change", "speed", "stop"), required=True),
    _row("events[].to", "enum", "esmini", enum=("ego_lane", "left", "right")),
    _row("events[].duration_s", "number", "esmini", unit="s", limits=[0, 30], tested=[0, 6]),
    _row("events[].speed_rel_mps", "number", "esmini", unit="m/s", limits=[-V, V], tested=[-15, 15]),
    _row("events[].speed_mps", "number", "esmini", unit="m/s", limits=[0, V]),
    _row("events[].decel_mps2", "number", "esmini", unit="m/s2", limits=[0.5, MAX_DECEL_MPS2], tested=[2, 8]),
    _row("expect", "mapping", "measured"),
    _row("expect.kind", "enum", "measured", enum=EXPECT_KINDS, default="none"),
    *(_row(f"expect.{k}", "number", "measured", unit=u, limits=list(lim)) for k, (u, lim, _) in PV.EXPECT_KEYS.items()),
    _row("look", "mapping", "prompt"),
    _row("look.weather", "enum", "prompt", enum_of="tag_weather"),
    _row("look.time_of_day", "enum", "prompt", enum_of="tag_time_of_day"),
    _row("tags", "mapping", "record"),
    _row("tags.*", "tag", "record"),
    _row("bind", "mapping", "esmini", on=("preview", "a")),
    _row("bind.*", "track", "esmini", on=("a",)),
)
_ROWS = {r["path"]: r for r in FIELDS}
_BAD = object()  # a value that failed its row


class Refused(Exception):
    """The spec fails (exit 2). fails = [(field path, text)]"""

    def __init__(self, fails: list[tuple[str, str]]):
        super().__init__(fails)
        self.fails = fails


# --- numbers -------------------------------------------------------------------------------------------------
def num(v) -> float | None:
    """A spec number as a float, None if not finite. mini_yaml keeps 2.5 as text."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    elif isinstance(v, str):
        try:
            x = float(v.strip())
        except ValueError:
            return None
    else:
        return None
    return x if math.isfinite(x) else None


def fmt(x: float, digits: int = 6) -> str:
    """The one text of a number in the XML and the messages: no trailing zeros, no -0."""
    s = f"{x:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


# --- the tag schema ------------------------------------------------------------------------------------------
@functools.cache
def tag_schema() -> dict:
    if not TAG_SCHEMA.is_file():
        raise MC.Unreadable(f"{TAG_SCHEMA} not found")
    return json.loads(TAG_SCHEMA.read_text())


def _tag_values(field: str) -> tuple[str, list | None]:
    """A tags key -> (its kind: enum, multi, relation or None, its values)."""
    s, key = tag_schema(), f"tag_{field}"
    if key in s["enums"]:
        return "enum", s["enums"][key]
    if key in s["multi"]:
        return "multi", s["multi"][key]
    if key in s.get("relations", {}) and "kinds" in s["relations"][key]:
        return "relation", s["relations"][key]["kinds"]
    return None, None


def fields() -> list[dict]:
    """FIELDS with the tag schema's enums filled in."""
    out = []
    for r in FIELDS:
        r = dict(r)
        if r.pop("enum_of"):
            r["enum"] = tag_schema()["enums"][_ROWS[r["path"]]["enum_of"]]
        out.append(r)
    return out


# --- one field against its row -------------------------------------------------------------------------------
def _children(pattern: str) -> dict[str, dict]:
    """The rows one level under `pattern` ("" = the top-level keys), by their last key."""
    if not pattern:
        return {r["path"]: r for r in FIELDS if "." not in r["path"]}
    n = len(pattern) + 1
    return {r["path"][n:]: r for r in FIELDS if r["path"].startswith(pattern + ".") and "." not in r["path"][n:]}


def _text(v) -> str | None:
    if isinstance(v, str):
        return v
    if isinstance(v, int) and not isinstance(v, bool):  # PyYAML makes 4 an int (a track ID, a name)
        return str(v)
    return None


# A value in a message: PyYAML expands aliases, so a small spec can hold a value whose full repr is gigabytes
_REPR = reprlib.Repr()
_REPR.maxlevel, _REPR.maxlist, _REPR.maxdict, _REPR.maxstring, _REPR.maxother = 2, 4, 4, 60, 60
_show = _REPR.repr


def _value(v, row: dict, where: str, fails: list, warns: list):
    t, lim = row["type"], row["limits"]
    if t == "mapping":
        return _mapping(v, row["path"], where, fails, warns)
    if t == "list":
        if not isinstance(v, list):
            fails.append((where, "expected a list (- items)"))
            return _BAD
        if not lim[0] <= len(v) <= lim[1]:
            fails.append((where, f"{len(v)} items: give {lim[0]} to {lim[1]}"))
            return _BAD
        out = [_mapping(item, row["path"] + "[]", f"{where}[{i}]", fails, warns) for i, item in enumerate(v)]
        return _BAD if _BAD in out else out
    if t in ("number", "int"):
        x = num(v)
        if x is None or (t == "int" and not x.is_integer()):
            fails.append((where, f"{_show(v)} is not {'an integer' if t == 'int' else 'a number'}"))
            return _BAD
        unit = f" {row['unit']}" if row["unit"] else ""
        if lim and not lim[0] <= x <= lim[1]:
            fails.append((where, f"{fmt(x)}{unit} is outside {fmt(lim[0])} to {fmt(lim[1])}{unit}"))
            return _BAD
        if row["tested"] and not row["tested"][0] <= x <= row["tested"][1]:
            lo, hi = row["tested"]
            warns.append((where, f"{fmt(x)}{unit} is outside the tested range {fmt(lo)} to {fmt(hi)}{unit}"))
        return int(x) if t == "int" else x
    s = _text(v)
    if s is None:
        fails.append((where, f"{_show(v)} is not text: write it in single quotes"))
        return _BAD
    if t == "name":
        if not (O.NAME_RE.fullmatch(s) and len(s) <= lim[1]):
            fails.append((where, f"{_show(s)} must match [A-Za-z0-9_.-]{{1,{lim[1]}}}"))
            return _BAD
    elif t == "folder":
        try:  # a folder and an S3 key value: the layout's rule refuses '.' and '..'
            LAYOUT.scenario_prefix(s, "0" * 12)
        except ValueError as e:
            fails.append((where, f"not a folder name: {e}"))
            return _BAD
    elif t == "text":
        if len(s) > lim[1] or any(ord(c) < 32 or ord(c) == 127 for c in s):
            fails.append((where, f"one line of at most {lim[1]} characters, no control characters"))
            return _BAD
    elif t == "enum":
        values = row["enum"] or tag_schema()["enums"][row["enum_of"]]
        if s not in values:
            fails.append((where, f"{_show(s)} is not one of {', '.join(values)}"))
            return _BAD
    elif t == "ref" and not O.NAME_RE.fullmatch(s):
        fails.append((where, f"{_show(s)} is not a name"))
        return _BAD
    elif t == "sha256" and not SHA256.fullmatch(s):
        fails.append((where, "64 lower-case hex characters"))
        return _BAD
    elif t == "run_id" and not LAYOUT.RUN_ID_RE.fullmatch(s):
        fails.append((where, f"{_show(s)} is not a run ID (the RUN_ID that the NuRec launch printed)"))
        return _BAD
    elif t == "uri" and (not S3_XODR.fullmatch(s) or ".." in s):
        fails.append((where, "s3://<artifacts-bucket>/datasets/<...>.xodr ([A-Za-z0-9._/-], no '..')"))
        return _BAD
    elif t == "track" and not TRACK.fullmatch(s):
        fails.append((where, f"{_show(s)} is not a track ID ([A-Za-z0-9_.-])"))
        return _BAD
    return s


def _tag(v, field: str, where: str, fails: list):
    kind, values = _tag_values(field)
    if kind is None:
        fails.append((where, f"tag_{field} is not an enum, multi or relation field of the tag schema"))
        return _BAD
    got = [v] if kind == "enum" else v
    if not isinstance(got, list) or not all(isinstance(x, str) for x in got) or (kind == "enum" and len(got) != 1):
        fails.append((where, f"tag_{field} takes {'one value' if kind == 'enum' else 'a list of values'}"))
        return _BAD
    bad = [x for x in got if x not in values]
    if bad:
        fails.append((where, f"{bad} not in tag_{field} ({', '.join(values)})"))
        return _BAD
    return v


def _mapping(value, pattern: str, where: str, fails: list, warns: list):
    """Check a mapping against the FIELDS rows under `pattern` and fill the defaults. where: its path in the spec."""
    if value is None:
        value = {}
    if not isinstance(value, dict):
        fails.append((where, "expected a mapping (key: value)"))
        return _BAD
    rows, out, before = _children(pattern), {}, len(fails)
    for k, v in value.items():
        k = str(k)
        row, p = rows.get(k) or rows.get("*"), f"{where}.{k}"
        if row is None:
            fails.append((p, f"unknown field (the fields of {where}: {', '.join(sorted(rows))})"))
            continue
        x = _tag(v, k, p, fails) if row["type"] == "tag" else _value(v, row, p, fails, warns)
        if x is not _BAD:
            out[k] = x
    lim = _ROWS.get(pattern, {}).get("limits")
    if lim and _ROWS[pattern]["type"] == "mapping" and not lim[0] <= len(value) <= lim[1]:
        fails.append((where, f"give exactly one of {', '.join(sorted(rows))}"))
    for k, row in rows.items():
        if k == "*" or k in value:
            continue
        if row["required"]:
            fails.append((f"{where}.{k}", "required"))
        elif row["default"] is not None:
            out[k] = row["default"]
    return _BAD if len(fails) > before else out


# --- the spec ------------------------------------------------------------------------------------------------
def parse(text: str, read=None) -> dict:
    """The YAML document of a spec, by default with mini_yaml.load (PyYAML when it is installed)."""
    if len(text.encode()) > MAX_SPEC_BYTES:
        raise Refused([("scenario.yaml", f"more than {MAX_SPEC_BYTES} bytes")])
    try:
        doc = (read or MY.load)(text)
    except ValueError as e:
        raise Refused([("scenario.yaml", f"not the YAML subset of scripts/flywheel/mini_yaml.py ({e})")]) from None
    if not isinstance(doc, dict):
        raise Refused([("scenario.yaml", "expected a mapping of scenario, map, ego, actors, events, …")])
    return doc


def road_of(spec: dict) -> dict | None:
    """The road that compile writes, or None for a scene's map or an xodr."""
    m = spec["map"]
    if "template" in m:
        return {k: v for k, v in TEMPLATES[m["template"]].items() if k != "description"}
    return dict(m["road"]) if "road" in m else None


def normalise(doc: dict) -> tuple[dict, list]:
    """The spec with its defaults -> (spec, warnings). Refused with every field that fails. The spec never scripts
    the Ego (docs/design/openscenario.md D3)."""
    fails, warns = [], []
    top = _children("")
    spec = {}
    for k, v in doc.items():
        k = str(k)
        if k not in top:
            fails.append((k, f"unknown field (the fields: {', '.join(top)})"))
            continue
        x = _value(v, top[k], k, fails, warns)
        if x is not _BAD:
            spec[k] = x
    for k, row in top.items():
        if k not in doc and row["required"]:
            fails.append((k, "required"))
    if fails:
        raise Refused(fails)
    for k in ("expect", "look", "tags", "bind"):
        spec.setdefault(k, {})
    _rules(spec, fails, warns)
    if fails:
        raise Refused(fails)
    return spec, warns


def _differs(a, b, path: str = "") -> str:
    """The first field path where two normalised specs differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        k = next((k for k in sorted(set(a) | set(b)) if a.get(k, _BAD) != b.get(k, _BAD)), None)
        if k is not None:
            return _differs(a.get(k), b.get(k), f"{path}.{k}" if path else k)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if i is not None:
            return _differs(a[i], b[i], f"{path}[{i}]")
    return path or "scenario.yaml"


def spec_of(text: str) -> tuple[dict, list]:
    """normalise(parse(text)), refused where mini_yaml reads another spec: a `pip install -e .` CLI has no PyYAML, so
    the bytes would differ on another host (D4)."""
    spec, warns = normalise(parse(text))
    try:
        other = normalise(parse(text, MY.mini_yaml))[0]
    except Refused as e:
        raise Refused([(p, f"without PyYAML: {t}") for p, t in e.fails]) from None
    if other != spec:
        raise Refused(
            [
                (
                    _differs(spec, other),
                    "PyYAML and scripts/flywheel/mini_yaml.py read it differently: write text in single quotes "
                    "and numbers plainly",
                )
            ]
        )
    return spec, warns


def _rules(spec: dict, fails: list, warns: list) -> None:
    bad, warn = (lambda p, t: fails.append((p, t))), (lambda p, t: warns.append((p, t)))
    sc, m, route = spec["scenario"], spec["map"], spec["scenario"]["route"]
    T = sc["length_s"]
    kinds = [k for k in MAP_KINDS if k in m]
    if len(kinds) != 1:
        return bad("map", f"give exactly one of template, road, scene, xodr (got {kinds or 'none'})")
    if route == "b" and kinds[0] in ("scene", "xodr"):  # the run folder holds only the map that compile makes
        bad(f"map.{kinds[0]}", "route b reads the map.xodr that compile makes: give map.template or map.road")
    elif route not in _ROWS["map." + kinds[0]]["routes"]:
        warn(f"map.{kinds[0]}", f"route {route} runs on the scene's map: this map serves the preview only")
    if route == "b" and T < ROUTE_B_WINDOW_S:
        window = fmt(ROUTE_B_WINDOW_S, 2)
        bad("scenario.length_s", f"{fmt(T)} s cannot hold the Cosmos 3 window of route b ({window} s)")
    if (route == "a" or kinds[0] == "scene") and T < ROUTE_A_MIN_S:  # the preview of a scene prepares it as route a
        bad("scenario.length_s", f"{fmt(T)} s: shorter than min_traffic_duration_us ({fmt(ROUTE_A_MIN_S)} s)")
    road = road_of(spec)
    if road and road["curve_radius_m"]:
        R, arc = road["curve_radius_m"], road["length_m"] / 2
        if R < MIN_CURVE_RADIUS_M:
            bad("map.road.curve_radius_m", f"0 for a straight road, else {fmt(MIN_CURVE_RADIUS_M)} m or more")
        elif arc / R > math.pi:
            bad(
                "map.road.curve_radius_m",
                f"the curve turns {fmt(math.degrees(arc / R), 0)} deg: more than 180 deg "
                "puts the road on top of itself",
            )
        elif R < TESTED_CURVE_RADIUS_M:
            warn("map.road.curve_radius_m", f"{fmt(R)} m is under the tested {fmt(TESTED_CURVE_RADIUS_M)} m")
    if road is None:
        warn("map", "the preview checks the lanes and the road length against that map, not this compile")
    _actors(spec, road, bad, warn)
    if fails:
        return
    _events(spec, road, bad, warn)
    agents = [a["name"] for a in spec["actors"]]
    binds = route == "a" or kinds[0] == "scene"
    if spec["bind"]:
        if not binds:
            warn("bind", f"only route a and the preview of a scene bind actors to tracks (route {route})")
        for _, text in O.binding(_binding_text(spec["bind"]), agents)[1]:
            (warn if "does not bind" in text else bad)("bind", text)  # a part bind compiles: the bind command
    elif binds:
        warn("bind", "each actor needs a track of the scene before the preview (the bind command proposes them)")
    try:  # the kind's keys and defaults, as the verdict reads them
        kind, values = PV.expect_values(spec["expect"])
        if road and "corridor_m" in values and "corridor_m" not in spec["expect"]:
            # the Ego lane only: a default corridor wider than the lanes takes in an actor of the next lane
            values["corridor_m"] = min(values["corridor_m"], road["lane_width_m"])
        spec["expect"] = {"kind": kind, **values}
    except PV.Refused as e:
        for _, text in e.fails:
            bad("expect", text)
    # xosc()'s storyboard names must be unique: the esmini log names them and openscenario.check refuses twins
    taken = {"ScenarioStory": "the story", "ScenarioAct": "the story"}
    for i, a in enumerate(spec["actors"]):
        taken.update({f"{a['name']}Group": f"actors[{i}].name", f"{a['name']}Maneuver": f"actors[{i}].name"})
    if not fails:
        for i, e in enumerate(spec["events"]):
            for n in (e["name"], f"{e['name']}Action"):
                if n in taken:
                    bad(f"events[{i}].name", f"it makes the storyboard name {n!r}, which {taken[n]} makes too")
                taken[n] = f"events[{i}].name"


def _binding_text(bind: dict) -> str:
    return ",".join(f"{e}:{t}" for e, t in bind.items())


def _relative_speed(spec: dict, where: str, rel: float, bad) -> None:
    """With a known ego speed (not route a), the actor's speed stays in 0 … MAX_SPEED_MPS."""
    v = spec["ego"]["speed_mps"] + rel
    if spec["scenario"]["route"] != "a" and not 0 <= v <= MAX_SPEED_MPS:
        bad(
            where,
            f"ego.speed_mps {fmt(spec['ego']['speed_mps'])} + {fmt(rel)} m/s = {fmt(v)} m/s, outside 0 to "
            f"{fmt(MAX_SPEED_MPS)} m/s",
        )


def _actors(spec: dict, road: dict | None, bad, warn) -> None:
    ego = spec["ego"]
    n = road["lanes"] if road else None
    if road and ego["lane"] > n:
        bad("ego.lane", f"lane {ego['lane']} does not exist: the road has {n} lane(s)")
    if road and not 0 <= ego["start_m"] < road["length_m"]:
        bad("ego.start_m", f"{fmt(ego['start_m'])} m is outside the road (0 to {fmt(road['length_m'])} m)")
    ego_len, seen, starts = VEHICLES["car"][0][0], set(), []
    for i, a in enumerate(spec["actors"]):
        p, length = f"actors[{i}]", VEHICLES[a["type"]][0][0]
        if a["name"] == EGO:
            bad(f"{p}.name", "Ego is the driver under test: the spec never scripts it (name only the other road users)")
        elif a["name"] in seen:
            bad(f"{p}.name", f"{a['name']!r} is used twice")
        seen.add(a["name"])
        speeds = [k for k in ("speed_rel_mps", "speed_mps") if k in a]
        if len(speeds) != 1:
            bad(p, f"give exactly one of speed_rel_mps, speed_mps (got {speeds or 'none'})")
        elif speeds == ["speed_rel_mps"]:
            _relative_speed(spec, f"{p}.speed_rel_mps", a["speed_rel_mps"], bad)
        lane, s = ego["lane"] + LANES[a["lane"]], ego["start_m"] + a["ahead_m"]
        if road and not 1 <= lane <= n:
            bad(f"{p}.lane", f"no lane {a['lane']} of the ego lane {ego['lane']}: the road has {n} lane(s)")
        if road and not 0 <= s <= road["length_m"]:
            bad(
                f"{p}.ahead_m", f"the actor starts at s = {fmt(s)} m, outside the road (0 to {fmt(road['length_m'])} m)"
            )
        if lane == ego["lane"] and abs(a["ahead_m"]) < (ego_len + length) / 2:
            warn(f"{p}.ahead_m", "the actor's box overlaps the ego's at the start")
        for j, (lane2, s2, len2) in enumerate(starts):
            if lane2 == lane and abs(s2 - s) < (len2 + length) / 2:
                warn(f"{p}.ahead_m", f"the actor's box overlaps the box of actors[{j}] at the start")
        starts.append((lane, s, length))


TAKES = {
    "lane_change": {"to", "duration_s"},
    "speed": {"speed_rel_mps", "speed_mps", "duration_s"},
    "stop": {"decel_mps2"},
}


def _events(spec: dict, road: dict | None, bad, warn) -> None:
    actors = {a["name"]: a for a in spec["actors"]}
    ego, T, events = spec["ego"], spec["scenario"]["length_s"], spec["events"]
    names = [e["name"] for e in events]
    offset = {a["name"]: LANES[a["lane"]] for a in spec["actors"]}  # each actor's lane relative to the ego lane
    latest = {}  # each actor's latest time_s so far: the lane checks follow the list, esmini the start times
    for i, e in enumerate(events):
        p, when, do = f"events[{i}]", e["when"], e["do"]
        if e["name"] in names[:i]:
            bad(f"{p}.name", f"{e['name']!r} is used twice")
        if e["actor"] == EGO:
            bad(
                f"{p}.actor",
                "Ego is the driver under test: the spec never scripts it (no Ego action, "
                "docs/design/openscenario.md D3)",
            )
            continue
        a = actors.get(e["actor"])
        if a is None:
            bad(f"{p}.actor", f"{e['actor']!r} is not an actor ({', '.join(actors)})")
            continue
        if when.get("time_s", -1) >= T:
            bad(f"{p}.when.time_s", f"{fmt(when['time_s'])} s is not before the end ({fmt(T)} s): it never starts")
        elif 0 <= when.get("time_s", -1) < FORCE_GT_S and spec["scenario"]["route"] == "a":
            warn(
                f"{p}.when.time_s",
                f"inside AlpaSim's force-GT window ({fmt(FORCE_GT_S)} s): the ego follows the log until then",
            )
        if "time_s" in when:
            if when["time_s"] < latest.get(e["actor"], 0.0):
                warn(
                    f"{p}.when.time_s",
                    "it starts before an event listed above it for the same actor: list the events in the order "
                    "they start, as the lane checks follow the list",
                )
            latest[e["actor"]] = max(latest.get(e["actor"], 0.0), when["time_s"])
        if "after" in when and (when["after"] not in names or when["after"] == e["name"]):
            bad(f"{p}.when.after", f"{when['after']!r} is not another event ({', '.join(names)})")
        if "gap_lt_m" in when:
            free = abs(a["ahead_m"]) - (VEHICLES["car"][0][0] + VEHICLES[a["type"]][0][0]) / 2
            if free < when["gap_lt_m"]:
                warn(f"{p}.when.gap_lt_m", f"the gap is {fmt(max(free, 0), 1)} m at the start: it starts at once")
        for k in sorted(set(e) - {"name", "actor", "when", "do"} - TAKES[do]):
            bad(f"{p}.{k}", f"{do} takes {', '.join(sorted(TAKES[do]))}")
        if do == "lane_change":
            if "to" not in e:
                bad(f"{p}.to", "required for lane_change")
            elif e.get("duration_s", 0) <= 0:
                bad(f"{p}.duration_s", "lane_change needs a duration of more than 0 s")
            else:
                before = offset[e["actor"]]
                offset[e["actor"]] = 0 if e["to"] == "ego_lane" else before + LANES[e["to"]]
                lane = ego["lane"] + offset[e["actor"]]
                if road and not 1 <= lane <= road["lanes"]:
                    bad(f"{p}.to", f"the target lane {lane} does not exist: the road has {road['lanes']} lane(s)")
                if offset[e["actor"]] == before:
                    warn(f"{p}.to", "the actor is in that lane already")
        elif do == "speed":
            speeds = [k for k in ("speed_rel_mps", "speed_mps") if k in e]
            if len(speeds) != 1:
                bad(p, f"speed: give exactly one of speed_rel_mps, speed_mps (got {speeds or 'none'})")
            elif "duration_s" not in e:
                bad(f"{p}.duration_s", "required for speed (0 = a step)")
            elif speeds == ["speed_rel_mps"]:
                _relative_speed(spec, f"{p}.speed_rel_mps", e["speed_rel_mps"], bad)
        elif "decel_mps2" not in e:
            bad(f"{p}.decel_mps2", "required for stop")
    # An event that waits on itself through `after` never starts
    after = {e["name"]: e["when"].get("after") for e in events}
    for i, e in enumerate(events):
        chain, n = [e["name"]], after.get(e["name"])
        while n in after and n not in chain:
            chain.append(n)
            n = after[n]
        if n in chain:
            bad(f"events[{i}].when.after", f"{e['name']!r} waits on itself: {' -> '.join([*chain, n])}")


# --- scenario.xosc -------------------------------------------------------------------------------------------
def _vehicle(entities, name: str, type_: str) -> None:
    (length, width, height), front_x, track, wheel = VEHICLES[type_]
    sub = MC.sub_element
    v = sub(
        sub(entities, "ScenarioObject", {"name": name}), "Vehicle", {"name": name.lower(), "vehicleCategory": type_}
    )
    bb = sub(v, "BoundingBox")
    sub(bb, "Center", {"x": "0", "y": "0", "z": fmt(height / 2)})
    sub(bb, "Dimensions", {"width": fmt(width), "length": fmt(length), "height": fmt(height)})
    sub(
        v,
        "Performance",
        {"maxSpeed": fmt(MAX_SPEED_MPS), "maxAcceleration": "4", "maxDeceleration": fmt(MAX_DECEL_MPS2)},
    )
    axles = sub(v, "Axles")
    for tag, steer, x in (("FrontAxle", "0.5", front_x), ("RearAxle", "0", 0.0)):
        sub(
            axles,
            tag,
            {
                "maxSteering": steer,
                "wheelDiameter": fmt(wheel),
                "trackWidth": fmt(track),
                "positionX": fmt(x),
                "positionZ": fmt(wheel / 2),
            },
        )
    sub(v, "Properties")


def _speed_target(parent, d: dict) -> None:
    sub = MC.sub_element
    tgt = sub(parent, "SpeedActionTarget")
    if "speed_rel_mps" in d:
        sub(
            tgt,
            "RelativeTargetSpeed",
            {
                "entityRef": EGO,
                "value": fmt(d["speed_rel_mps"]),
                "speedTargetValueType": "delta",
                "continuous": "false",
            },
        )
    else:
        sub(tgt, "AbsoluteTargetSpeed", {"value": fmt(d.get("speed_mps", 0.0))})


def _action(event, e: dict) -> None:
    sub = MC.sub_element
    pa = sub(sub(event, "Action", {"name": f"{e['name']}Action"}), "PrivateAction")
    if e["do"] == "lane_change":
        lc = sub(sub(pa, "LateralAction"), "LaneChangeAction")
        sub(
            lc,
            "LaneChangeActionDynamics",
            {"dynamicsShape": "sinusoidal", "value": fmt(e["duration_s"]), "dynamicsDimension": "time"},
        )
        ref, value = (EGO, 0) if e["to"] == "ego_lane" else (e["actor"], LANES[e["to"]])
        sub(sub(lc, "LaneChangeTarget"), "RelativeTargetLane", {"entityRef": ref, "value": str(value)})
        return
    sa = sub(sub(pa, "LongitudinalAction"), "SpeedAction")
    if e["do"] == "stop":
        sub(
            sa,
            "SpeedActionDynamics",
            {"dynamicsShape": "linear", "value": fmt(e["decel_mps2"]), "dynamicsDimension": "rate"},
        )
        _speed_target(sa, {"speed_mps": 0.0})
        return
    shape = "linear" if e["duration_s"] > 0 else "step"
    sub(sa, "SpeedActionDynamics", {"dynamicsShape": shape, "value": fmt(e["duration_s"]), "dynamicsDimension": "time"})
    _speed_target(sa, e)


def _time_condition(group, name: str, t: float) -> None:
    """A SimulationTimeCondition: edge none at t = 0 (true from the first step), rising later (as the examples)."""
    sub = MC.sub_element
    c = sub(group, "Condition", {"name": name, "delay": "0", "conditionEdge": "none" if t == 0 else "rising"})
    sub(sub(c, "ByValueCondition"), "SimulationTimeCondition", {"value": fmt(t), "rule": "greaterThan"})


def _trigger(event, e: dict) -> None:
    sub = MC.sub_element
    group = sub(sub(event, "StartTrigger"), "ConditionGroup")
    when, name = e["when"], f"{e['name']}Start"
    if "time_s" in when:
        _time_condition(group, name, when["time_s"])
        return
    c = sub(group, "Condition", {"name": name, "delay": "0", "conditionEdge": "rising"})
    if "after" in when:
        sub(
            sub(c, "ByValueCondition"),
            "StoryboardElementStateCondition",
            {
                "storyboardElementType": "action",
                "storyboardElementRef": f"{when['after']}Action",
                "state": "endTransition",
            },
        )
        return
    bec = sub(c, "ByEntityCondition")
    sub(sub(bec, "TriggeringEntities", {"triggeringEntitiesRule": "any"}), "EntityRef", {"entityRef": e["actor"]})
    sub(
        sub(bec, "EntityCondition"),
        "RelativeDistanceCondition",
        {
            "entityRef": EGO,
            "relativeDistanceType": "longitudinal",
            "freespace": "true",
            "value": fmt(when["gap_lt_m"]),
            "rule": "lessThan",
            "coordinateSystem": "entity",
        },
    )


def _xml(root) -> bytes:
    O._indent(root)
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + MC.xml_bytes(root, encoding="utf-8") + b"\n"


def xosc(spec: dict) -> bytes:
    """scenario.xosc, OpenSCENARIO 1.1. Ego gets no action."""
    sub = MC.sub_element
    sc = spec["scenario"]
    root = MC.parse_xml("<OpenSCENARIO/>", "the root element")  # defusedxml: this module imports no other XML module
    sub(
        root,
        "FileHeader",
        {
            "revMajor": "1",
            "revMinor": "1",
            "date": DATE,
            "description": sc["description"] or sc["name"],
            "author": AUTHOR,
        },
    )
    sub(root, "CatalogLocations")
    sub(sub(root, "RoadNetwork"), "LogicFile", {"filepath": "map.xodr"})
    ents = sub(root, "Entities")
    _vehicle(ents, EGO, "car")
    for a in spec["actors"]:
        _vehicle(ents, a["name"], a["type"])
    sb = sub(root, "Storyboard")
    actions = sub(sub(sb, "Init"), "Actions")
    for a in spec["actors"]:
        priv = sub(actions, "Private", {"entityRef": a["name"]})
        sub(
            sub(sub(sub(priv, "PrivateAction"), "TeleportAction"), "Position"),
            "RelativeLanePosition",
            {"entityRef": EGO, "dLane": str(LANES[a["lane"]]), "ds": fmt(a["ahead_m"]), "offset": "0"},
        )
        sa = sub(sub(sub(priv, "PrivateAction"), "LongitudinalAction"), "SpeedAction")
        sub(sa, "SpeedActionDynamics", {"dynamicsShape": "step", "value": "0", "dynamicsDimension": "time"})
        _speed_target(sa, a)
    act = sub(sub(sb, "Story", {"name": "ScenarioStory"}), "Act", {"name": "ScenarioAct"})
    for a in spec["actors"]:
        mine = [e for e in spec["events"] if e["actor"] == a["name"]]
        if not mine:
            continue
        mg = sub(act, "ManeuverGroup", {"name": f"{a['name']}Group", "maximumExecutionCount": "1"})
        sub(sub(mg, "Actors", {"selectTriggeringEntities": "false"}), "EntityRef", {"entityRef": a["name"]})
        man = sub(mg, "Maneuver", {"name": f"{a['name']}Maneuver"})
        for e in mine:
            # parallel: an overwrite event stops the running events of its maneuver when it starts (OpenSCENARIO 1.1
            # Priority), so an event listed first but started later would end a lane change halfway
            ev = sub(man, "Event", {"name": e["name"], "priority": "parallel", "maximumExecutionCount": "1"})
            _action(ev, e)
            _trigger(ev, e)
    _time_condition(sub(sub(act, "StartTrigger"), "ConditionGroup"), "ScenarioActStart", 0.0)
    stop = sub(sub(sb, "StopTrigger"), "ConditionGroup")
    c = sub(stop, "Condition", {"name": "End", "delay": "0", "conditionEdge": "rising"})
    sub(sub(c, "ByValueCondition"), "SimulationTimeCondition", {"value": fmt(sc["length_s"]), "rule": "greaterThan"})
    return _xml(root)


# --- map.xodr ------------------------------------------------------------------------------------------------
def _geometries(length: float, radius: float) -> list[tuple]:
    """(s, x, y, hdg, length, curvature) of the reference line. Each start comes from the rounded values before it,
    so the joins meet."""
    if not radius:
        return [(0.0, 0.0, 0.0, 0.0, length, 0.0)]
    k = float(fmt(1 / radius, 9))
    out, s, x, y, h = [], 0.0, 0.0, 0.0, 0.0
    for part, curv in ((length / 4, 0.0), (length / 2, k), (length / 4, 0.0)):
        out.append((s, x, y, h, part, curv))
        if curv:
            x, y = (
                x + (math.sin(h + curv * part) - math.sin(h)) / curv,
                y - (math.cos(h + curv * part) - math.cos(h)) / curv,
            )
            h += curv * part
        else:
            x, y = x + math.cos(h) * part, y + math.sin(h) * part
        s, x, y, h = s + part, float(fmt(x)), float(fmt(y)), float(fmt(h, 9))
    return out


def xodr(name: str, road: dict) -> bytes:
    """map.xodr: one road of lines and one arc only, as map_check and trajdata at AlpaSim's pin read. Spec lane 1 is
    the outermost, -n."""
    sub = MC.sub_element
    n, w = road["lanes"], road["lane_width_m"]
    root = MC.parse_xml("<OpenDRIVE/>", "the root element")
    sub(root, "header", {"revMajor": "1", "revMinor": "6", "name": name, "version": "1"})
    rd = sub(root, "road", {"name": name, "id": "1", "length": fmt(road["length_m"]), "junction": "-1"})
    pv = sub(rd, "planView")
    for s, x, y, h, length, k in _geometries(road["length_m"], road["curve_radius_m"]):
        g = sub(pv, "geometry", {"s": fmt(s), "x": fmt(x), "y": fmt(y), "hdg": fmt(h, 9), "length": fmt(length)})
        sub(g, "arc", {"curvature": fmt(k, 9)}) if k else sub(g, "line")
    sec = sub(sub(rd, "lanes"), "laneSection", {"s": "0"})
    mark = {"sOffset": "0", "weight": "standard", "color": "standard", "width": "0.15"}
    center = sub(sub(sec, "center"), "lane", {"id": "0", "type": "none", "level": "false"})
    sub(center, "roadMark", {"sOffset": "0", "type": "solid", **mark})
    right = sub(sec, "right")
    for i in range(1, n + 1):
        ln = sub(right, "lane", {"id": f"-{i}", "type": "driving", "level": "false"})
        sub(ln, "width", {"sOffset": "0", "a": fmt(w), "b": "0", "c": "0", "d": "0"})
        sub(ln, "roadMark", {"sOffset": "0", "type": "solid" if i == n else "broken", **mark})
    return _xml(root)


# --- compile and check ---------------------------------------------------------------------------------------
def _sha(data: bytes | None) -> str | None:
    return hashlib.sha256(data).hexdigest() if data is not None else None


# preview.ego_path's refusals -> the spec field
EGO_RULES = {"EGO_LANE": "ego.lane", "EGO_START": "ego.start_m", "EGO_PATH": "ego.speed_mps"}


def _ego_path_fails(xodr_text: str, spec: dict) -> list:
    """[(field, text)] that preview.ego_path refuses on the compiled map."""
    try:
        PV.ego_path(xodr_text, spec["ego"], spec["scenario"]["length_s"])
    except PV.Refused as e:
        return [(EGO_RULES.get(rule, "ego"), text) for rule, text in e.fails]
    return []


def compile_spec(text: str) -> tuple[dict[str, bytes], dict, list]:
    """A spec's text -> ({file name: bytes}, the spec, warnings). Refused unless openscenario.check() and map_check
    pass."""
    spec, warns = spec_of(text)
    sc, road = spec["scenario"], road_of(spec)
    files = {"scenario.yaml": text.encode(), "scenario.xosc": xosc(spec)}
    if road:
        files["map.xodr"] = xodr(spec["map"].get("template", sc["name"]), road)
    agents = [a["name"] for a in spec["actors"]]
    full = spec["bind"] and set(spec["bind"]) == set(agents)
    cfails, _ = O.check(files["scenario.xosc"], _binding_text(spec["bind"]) if full else None)
    fails = [("scenario.xosc", f"{rule}: {t}") for rule, t in cfails]
    if road:
        _, mfails, mwarns, _ = MC.read_map(files["map.xodr"].decode())
        fails += [("map.xodr", f"{rule}: {t}") for rule, t in mfails]
        warns += [("map.xodr", f"{rule}: {t}") for rule, t in mwarns]
        if not mfails:
            fails += _ego_path_fails(files["map.xodr"].decode(), spec)
    if fails:
        raise Refused(fails)
    kind = next(k for k in MAP_KINDS if k in spec["map"])
    doc = {
        "schema": SCHEMA,
        "name": sc["name"],
        "description": sc["description"],
        "route": sc["route"],
        # each other file of the folder, so that the sha256 of this file names the whole folder (folder_key)
        "sha256": {
            "yaml": _sha(files["scenario.yaml"]),
            "xosc": _sha(files["scenario.xosc"]),
            "xodr": _sha(files.get("map.xodr")),
        },
        "ego": {k: spec["ego"][k] for k in ("lane", "start_m", "speed_mps")},
        "actors": [{"name": a["name"], "type": a["type"], "dims": VEHICLES[a["type"]][0]} for a in spec["actors"]],
        "events": [e["name"] for e in spec["events"]],
        "expect": spec["expect"],
        "look": spec["look"],
        "tags": spec["tags"],
        "bind": spec["bind"],
        "source": sc.get("source"),
        "map": {"kind": kind, "ref": spec["map"][kind]},
    }
    files["scenario.json"] = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode()
    return files, spec, warns


def _read(p: Path, limit: int) -> bytes:
    """A regular file of at most limit bytes, read no further than that (a FIFO or /dev/zero never ends)."""
    try:
        if not p.is_file():
            raise MC.Unreadable(f"{p}: not a file")
        data = O._read(str(p), limit)
    except OSError as e:
        raise MC.Unreadable(f"{p}: {e.strerror}") from None
    if len(data) > limit:
        raise MC.Unreadable(f"{p}: more than {limit} bytes")
    return data


def read_spec(path: Path) -> str:
    """The text of a spec file, or of scenario.yaml in a compiled folder."""
    data = _read(path / "scenario.yaml" if path.is_dir() else path, MAX_SPEC_BYTES)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused([("scenario.yaml", "not UTF-8 text")]) from None


def _compiled_map(out: Path) -> bool:
    """True if out/map.xodr has the sha256 that out/scenario.json records."""
    m, record = out / "map.xodr", out / "scenario.json"
    if m.is_symlink() or not m.is_file() or not record.is_file() or record.stat().st_size > PV.MAX_JSON_BYTES:
        return False
    try:
        want = json.loads(record.read_bytes())["sha256"]["xodr"]
    except (ValueError, TypeError, KeyError):
        return False
    with open(m, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == want


def check_out(files: dict[str, bytes], out: Path) -> None:
    """Refused when write_folder() would refuse. It only reads, so a plan runs it too."""
    stale = Path(out) / "map.xodr"
    if "map.xodr" not in files and (stale.exists() or stale.is_symlink()) and not _compiled_map(Path(out)):
        raise Refused(
            [("map.xodr", f"{out} holds a map.xodr that no compile of this folder wrote: give another --out")]
        )


def write_folder(files: dict[str, bytes], out: Path) -> None:
    """Write a compile's files to out, each whole, so a reader never sees half a file. It deletes an earlier compile's
    map.xodr when the spec makes none, and refuses any other (check_out)."""
    out = Path(out)
    check_out(files, out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = out / name
        if name not in files:
            if name == "map.xodr" and target.is_file():
                target.unlink()
            continue
        tmp = out / f".{name}.tmp"
        tmp.write_bytes(files[name])
        os.replace(tmp, target)


def check_dir(folder: Path) -> tuple[dict[str, bytes], dict, list]:
    """compile_spec() of a compiled folder, refused unless each file equals the compile of its scenario.yaml."""
    files, spec, warns = compile_spec(read_spec(folder))
    fails = []
    for name in FILES:
        p = folder / name
        if name not in files:
            if p.exists():
                fails.append((name, "the spec makes no such file (another map?): compile it again"))
        elif not p.is_file():
            fails.append((name, "missing: compile it again"))
        elif p.stat().st_size != len(files[name]) or p.read_bytes() != files[name]:  # a larger file stays unread
            fails.append(
                (
                    name,
                    f"differs from the compile of scenario.yaml (sha256 {_sha(files[name])[:12]}): "
                    "compile it again, never edit it by hand",
                )
            )
    if fails:
        raise Refused(fails)
    return files, spec, warns


def folder_key(files: dict[str, bytes], name: str) -> str:
    """The compiled folder's S3 key, named by the sha256 of scenario.json, which holds the sha256 of each other file
    and the ego."""
    return LAYOUT.scenario_prefix(name, _sha(files["scenario.json"])[:12])


def catalogue() -> dict:
    """The document of `pai scenario templates --json`."""
    examples = {}
    for p in sorted(EXAMPLES.glob("*.yaml")):
        spec, _ = spec_of(p.read_text())
        examples[p.stem] = {"path": str(p.relative_to(ROOT)), "description": spec["scenario"]["description"]}
    return {
        "templates": TEMPLATES,
        "examples": examples,
        "routes": list(ROUTES),
        "effects": EFFECTS,
        "fields": fields(),
    }


# --- bind: tracks of a NuRec scene ---------------------------------------------------------------------------
# openscenario._track_fails texts -> the short reasons of the refused-track counts
REASONS = (
    ("not a track ID", "not a track ID ([A-Za-z0-9_.-])"),
    ("not in sequence_tracks.json", "not in sequence_tracks.json"),
    ("not CONTROLLABLE", "not CONTROLLABLE"),
    ("the check refuses a static track", f"static (moves under {SE.STATIC_DISPLACEMENT_M:g} m)"),
    ("not a vehicle", "not a vehicle label"),
    ("cuboids_dims", "no cuboid size"),
    ("never moves faster", f"never faster than {O.YAW_MIN_SPEED_MPS:g} m/s"),
    ("off its direction of travel", f"heading more than {O.YAW_TOLERANCE_DEG:g} deg off its travel"),
)


def read_tracks(path: Path) -> tuple[dict, list[dict], bool | None]:
    """A NuRec .usdz or its sequence_tracks.json -> (sequence_tracks, inventory() rows, has_map: None for JSON). It
    reads at most MAX_TRACKS_BYTES."""
    path, what = Path(path), f"{Path(path).name} is not a NuRec .usdz or sequence_tracks.json"
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                member = next((i for i in z.infolist() if i.filename.endswith("sequence_tracks.json")), None)
                if member is not None and member.file_size > MAX_TRACKS_BYTES:
                    raise MC.Unreadable(f"{path.name}: {member.filename} is more than {MAX_TRACKS_BYTES} bytes")
                _, seq = O._tracks(z)
                has_map = "map.xodr" in z.namelist()
            source = str(path)
        else:
            data = _read(path, MAX_TRACKS_BYTES)
            seq, has_map, source = json.loads(data), None, io.BytesIO()
            with zipfile.ZipFile(source, "w") as z:  # inventory() reads a zip: give it one that holds only this file
                z.writestr("sequence_tracks.json", data)
        if not isinstance(seq, dict) or not all(isinstance(s, dict) for s in seq.values()):
            raise MC.Unreadable(what)
        O._track_index(seq)  # the shape that propose() reads
        rows = SE.inventory(source)["tracks"]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, zipfile.BadZipFile) as e:
        raise MC.Unreadable(f"{what} ({str(e)[:200]})") from None
    return seq, rows, has_map


def _fails(entity: str, tid: str, row: dict | None, seq: dict, index: dict) -> list:
    try:
        return O._track_fails(entity, tid, row, seq, index.get(tid))
    except (KeyError, IndexError, TypeError, ValueError):
        return [("TRACK", f"{entity}:{tid}: track {tid} has no readable poses, timestamps or cuboids_dims")]


def propose(spec: dict, seq: dict, rows: list[dict]) -> dict:
    """A track for each actor: its `bind:` track if it passes, else the passing track of its type that moves most,
    then any passing track. Each track once."""
    index = O._track_index(seq)
    by_id = {r["track_id"]: r for r in rows}
    ok, refused = [], Counter()
    for r in rows:
        # a track ID that the launch's binding refuses never reaches the proposal, nor the terminal
        fails = [("TRACK", "not a track ID")] if not TRACK.fullmatch(r["track_id"]) else None
        fails = fails or _fails("track", r["track_id"], r, seq, index)
        if fails:
            text = fails[0][1]
            refused[next((label for needle, label in REASONS if needle in text), "other")] += 1
        else:
            ok.append(r)
    ok.sort(key=lambda r: -(r["displacement_m"] or 0.0))
    # bind: entries first, so that an actor listed before them cannot take their track
    chosen, notes = {}, {a["name"]: [] for a in spec["actors"]}
    for entity, want in spec["bind"].items():
        fails = _fails(entity, want, by_id.get(want), seq, index)
        if fails:
            notes[entity] += [t for _, t in fails]
        else:
            chosen[entity] = by_id[want]
    used, out, unbound = {r["track_id"] for r in chosen.values()}, [], []
    for a in spec["actors"]:
        name = a["name"]
        free = [r for r in ok if r["track_id"] not in used]
        same = [r for r in free if O._label(r["label"]) in FAMILY[a["type"]]]
        pick = chosen.get(name) or next(iter(same or free), None)
        if pick is None:
            unbound.append(name)
            out.append({"entity": name, "track": None, "notes": notes[name]})
            continue
        used.add(pick["track_id"])
        out.append(
            {
                "entity": name,
                "track": pick["track_id"],
                # the label as the launch reads it: the raw text can hold control characters, and the CLI prints this
                "label": O._label(pick["label"]),
                "displacement_m": pick["displacement_m"],
                "from": "bind" if name in chosen else "proposed",
                "alternatives": [r["track_id"] for r in same if r["track_id"] != pick["track_id"]][:5],
                "notes": notes[name],
            }
        )
    binding = ",".join(f"{x['entity']}:{x['track']}" for x in out if x["track"] is not None)
    if not unbound:
        _, bfails = O.binding(binding, [a["name"] for a in spec["actors"]])
        if bfails:  # the rules of the launch: a proposal that breaks them is a bug here
            raise Refused([("bind", t) for _, t in bfails])
    return {"binding": binding, "actors": out, "unbound": unbound, "refused": dict(refused), "passing": len(ok)}
