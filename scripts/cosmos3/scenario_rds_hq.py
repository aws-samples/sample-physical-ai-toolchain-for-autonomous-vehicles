#!/usr/bin/env python3
"""scenario_rds_hq.py: a scenario preview run -> the inputs of rds_hq_write.py (Route B of the scenario builder).

Run it in a Python with numpy, pyarrow and defusedxml: scripts/omnidreams_renderer/scene.py reads the map with
scripts/map_check.py, and the round trip measures with scripts/scenario/preview.py (which loads openscenario.py and
scene_edit_usdz.py). Deploy it in the layout of scripts/ (with transfer_ncore/). The maths of time and poses is in
wsm_scene.py. The guide: docs/scenario-builder.md, Route B.

  scenario_rds_hq.py --run RUN --rig hyperion8.json --cameras cam,… --out OUT
      RUN: a preview run folder of `pai scenario preview` (input/scenario.json, input/map.xodr, preview/tracks.json,
      preview/verdict.json). --rig: hyperion8.json of NVIDIA's scenario-to-rds-hq skill in the checkout of
      cosmos-framework at COSMOS_FRAMEWORK_REF (read at run time, never copied into this repository). OUT gets:
        scene/              scene.json, timeline.json, rig_world.npy, vehicle_to_world.npy, camera_to_world/<cam>.npy
                            (the files of ncore_to_rds_hq.py scene)
        map/clipgt/         egomotion_estimate.parquet, lane_line.parquet, road_boundary.parquet (from map.xodr)
        roundtrip.json      the offline round-trip check (roundtrip())
        map-alignment.json  {"ok": true, "source": "scenario"}, only when the round trip passes: the poses and the map
                            share the frame of map.xodr
      Then: rds_hq_write.py --scene OUT/scene --map OUT/map --alignment OUT/map-alignment.json … as for a clip.
      Exit 0, or 1 when an input does not fit or the round trip fails.

The rules (the same as docs/design/cosmos3.md D6 for a clip):
  - Input: a kept preview (verdict.json keep) on a road that compile makes (map.kind template or road; a scene's map
    is route a's, an xodr map serves the preview only). preview/tracks.json is the videos' run (preview.py brake_run:
    the actors of esmini's run, an Ego that brakes; ego_path: esmini's Ego rows, which the corridor follows);
    verdict.json shown measures it along ego_path, and a shown collision stops: no clip shows a crash.
  - Time: one 30 Hz grid of wsm_scene.POSES poses (WSM_FRAMES camera frames + the end of the last LiDAR sweep). The
    window is centred on the event time of the videos' run (verdict.json shown t_min_ttc_s, else the first event start)
    and moved inside the scenario. A scenario shorter than the window stops.
  - Poses: a tracks.json pose is the box centre in x and y and the road under it in z (preview.py tracks_json). An
    actor's box centre is its pose raised by half the box height. The Ego's box has its front EGO_FRONT_M ahead of the
    rig's vehicle origin (the rear axle on the ground). The RDS-HQ world is the vehicle pose of frame 0.
  - Cameras: camera_to_world = vehicle_to_world @ camera_to_vehicle of hyperion8.json, with its F-theta intrinsics.
  - LiDAR: the rig's LiDAR mount is LIDAR_TO_VEHICLE, the renderer's nominal top-LiDAR mount (rds_hq_write.build_clip
    needs a mount for the range map).
  - Objects: the actors' boxes, resampled with wsm_scene.interpolate_track, classes through wsm_scene.rds_class.
  - Map: scene.py map_lines (road boundaries and lane lines of the lane borders) and parquets; the egomotion is the
    vehicle poses in the frame of map.xodr, so the map anchor of rds_hq_write.py has zero offset.
scene.json keeps map {kind, ref} of scenario.json. A template or road map holds no dataset content.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _d in (HERE, HERE.parent / "transfer_ncore"):  # the same layout as scripts/
    sys.path.insert(0, str(_d))
import ncore_plan  # noqa: E402
import rds_hq_write  # noqa: E402
import wsm_scene  # noqa: E402

FPS = wsm_scene.FPS
# 9.9 s at 30 Hz: the scenario must last at least this long.
WINDOW_US = round((wsm_scene.POSES - 1) * 1e6 / FPS)
WINDOW_S = WINDOW_US / 1e6
# The renderer's top-LiDAR mount for a clip without a rig file: vehicle FLU, metres from the rear-axle centre on the
# ground (cosmos_auto/lidar/pose_source.py DEFAULT_LIDAR_TO_VEHICLE). pins/pins.toml lists it to check again when the
# pin moves.
LIDAR_TO_VEHICLE = ((1.0, 0.0, 0.0, 1.14), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 1.94), (0.0, 0.0, 0.0, 1.0))
# The Hyperion 8 car's front, metres ahead of its rear axle (hyperion8.json camera_front_fisheye_200fov). The Ego box's
# front goes there, so the cameras see the gaps that the verdict measures. pins/pins.toml lists this read too.
EGO_FRONT_M = 3.8
# Resampling to 30 Hz and finite-difference speeds move a minimum by up to one preview sample: about 0.1 s and a few
# centimetres.
GAP_TOL_M = 0.3
TTC_TOL_S = 0.25
# The members that rds_hq_write.py reads (scene.parquets also writes FlashDreams' calibration)
MAP_MEMBERS = ("clipgt/egomotion_estimate.parquet", "clipgt/lane_line.parquet", "clipgt/road_boundary.parquet")
ALIGNMENT = {"ok": True, "source": "scenario"}
ROUTE_B_MAPS = ("template", "road")  # the maps that compile makes (spec._rules)


class InputError(ValueError):
    """An input of the run folder or the rig does not meet what the conversion needs."""


class RoundTripError(ValueError):
    """The written scene does not reproduce the videos' run (verdict.json shown). report = the content for
    roundtrip.json."""

    def __init__(self, msg: str, report: dict):
        super().__init__(msg)
        self.report = report


def _module(name: str, rel: str):
    """A module of scripts/ by path (rel: its path under scripts/)."""
    spec = importlib.util.spec_from_file_location(name, HERE.parent / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scene_module():
    """scripts/omnidreams_renderer/scene.py (its map_lines and parquets; it loads map_check.py one folder up)."""
    return _module("pai_omnidreams_scene", "omnidreams_renderer/scene.py")


# The round trip measures with the preview's own measure and thresholds: one definition
PREVIEW = _module("pai_scenario_preview", "scenario/preview.py")
# The preview's limits, and scripts/scenario/spec.py MAX_TRACKS_BYTES for tracks.json and scene.json: the scenario job
# wrote its files under the same limits. A larger file is refused before it is parsed.
MAX_JSON_BYTES, MAX_MAP_BYTES = PREVIEW.MAX_JSON_BYTES, PREVIEW.MAX_MAP_BYTES
MAX_TRACKS_BYTES = 256 << 20


def _read(path: Path, limit: int) -> bytes:
    """A file of at most limit bytes (one more byte is read, so a larger file is refused without reading all of it)."""
    try:
        with path.open("rb") as f:
            data = f.read(limit + 1)
    except OSError as e:
        raise InputError(f"{path}: {e}") from None
    if len(data) > limit:
        raise InputError(f"{path}: more than {limit} bytes")
    return data


def _json(path: Path, limit: int = MAX_JSON_BYTES) -> dict:
    try:
        doc = json.loads(_read(path, limit))
    except ValueError as e:
        raise InputError(f"{path}: {e}") from None
    if not isinstance(doc, dict):
        raise InputError(f"{path}: not a JSON object")
    return doc


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _num(v) -> float | None:
    """A finite JSON number, else None (null, a string, NaN)."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _rigid(T) -> bool:
    """A 4x4 rigid transform, within the tolerances of NVIDIA's validate_clip (check_transform)."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        return False
    R = T[:3, :3]
    return bool(np.allclose(R.T @ R, np.eye(3), atol=1e-3) and abs(np.linalg.det(R) - 1) < 1e-3)


# --- Inputs -------------------------------------------------------------------------------------------------------
def read_tracks(doc: dict) -> tuple[list[int], str, dict]:
    """preview/tracks.json -> (times in µs, the Ego's name, {name: {type, dims, rows}}). Each row is [x, y, z, yaw,
    speed] at the time of the same index."""
    t = doc.get("t")
    if doc.get("schema") != 1 or not isinstance(t, list) or len(t) < 2 or any(_num(v) is None for v in t):
        raise InputError("tracks.json: schema 1 with a list t of two or more numbers is needed")
    t_us = [round(float(v) * 1e6) for v in t]
    if any(b <= a for a, b in zip(t_us, t_us[1:])):
        raise InputError("tracks.json: the times t do not increase")
    entities, poses = doc.get("entities"), doc.get("poses")
    if not isinstance(entities, dict) or not isinstance(poses, dict):
        raise InputError("tracks.json: entities and poses must be objects")
    out, egos = {}, []
    for name, e in entities.items():
        rows, dims = poses.get(name), e.get("dims") if isinstance(e, dict) else None
        if not isinstance(dims, list) or len(dims) != 3 or not all((_num(v) or 0) > 0 for v in dims):
            raise InputError(f"tracks.json: entities.{name}.dims must be three positive numbers [l, w, h]")
        if not isinstance(rows, list) or len(rows) != len(t_us):
            raise InputError(f"tracks.json: poses.{name} must have one row for each time of t")
        if any(not isinstance(r, list) or len(r) != 5 or any(_num(v) is None for v in r) for r in rows):
            raise InputError(f"tracks.json: each row of poses.{name} must be five numbers [x, y, z, yaw, speed]")
        if e.get("role") == "ego":
            egos.append(name)
        elif e.get("role") != "actor":
            raise InputError(f"tracks.json: entities.{name}.role must be ego or actor")
        out[name] = {"type": str(e.get("type", "")), "dims": [float(v) for v in dims], "rows": rows}
    if len(egos) != 1:
        raise InputError(f"tracks.json: exactly one entity must have role ego (found {len(egos)})")
    path = doc.get("ego_path")
    if (
        not isinstance(path, list)
        or len(path) != len(t_us)
        or any(not isinstance(r, list) or len(r) != 5 or any(_num(v) is None for v in r) for r in path)
    ):
        raise InputError(
            "tracks.json: ego_path must have one row [x, y, z, yaw, speed] for each time of t (a preview made before "
            "the videos' run kept esmini's path): preview the spec again"
        )
    return t_us, egos[0], out


def event_time(verdict: dict) -> tuple[float | None, str]:
    """The time that the window is centred on: the block's minimum TTC (verdict.json shown), else the verdict's first
    event start (else None: the middle of the scenario)."""
    t = _num(verdict.get("t_min_ttc_s"))
    if t is not None:
        return t, "t_min_ttc_s"
    starts = [v for v in map(_num, (verdict.get("event_starts") or {}).values()) if v is not None]
    return (min(starts), "event_starts") if starts else (None, "middle")


def window_start(t0_us: int, t1_us: int, event_s: float | None) -> int:
    """The first time (µs) of the window: centred on event_s and moved inside [t0_us, t1_us]."""
    if t1_us - t0_us < WINDOW_US:
        raise InputError(
            f"the scenario runs {(t1_us - t0_us) / 1e6:.2f} s (preview/tracks.json), and the WSM window needs "
            f"{WINDOW_S:.2f} s ({wsm_scene.POSES} poses at {FPS} Hz): set scenario.length_s to "
            f"{math.ceil(WINDOW_S)} or more"
        )
    centre = (t0_us + t1_us) // 2 if event_s is None else round(event_s * 1e6)
    return min(max(centre - WINDOW_US // 2, t0_us), t1_us - WINDOW_US)


def load_rig(path: Path, cameras: list[str]) -> dict[str, tuple[list[float], np.ndarray]]:
    """hyperion8.json ({camera: {ftheta_intrinsics: [11 or 14], camera_to_vehicle: 4x4 OpenCV camera -> vehicle FLU}})
    -> {camera: (intrinsic, camera_to_vehicle)} of the cameras asked for."""
    doc = _json(path)
    out = {}
    for c in cameras:
        e = doc.get(c)
        if not isinstance(e, dict):
            raise InputError(f"{path.name} has no camera {c} (it has: {', '.join(sorted(doc))})")
        intr = e.get("ftheta_intrinsics")
        if not isinstance(intr, list) or len(intr) not in (11, 14) or any(_num(v) is None for v in intr):
            raise InputError(f"{path.name} {c}: ftheta_intrinsics must be 11 or 14 numbers")
        if intr[10] not in (0, 1) or not (intr[2] > 0 and intr[3] > 0):
            raise InputError(f"{path.name} {c}: ftheta_intrinsics has no image size or polynomial direction")
        T = e.get("camera_to_vehicle")
        try:
            T = np.asarray(T, dtype=np.float64)
        except (TypeError, ValueError):
            T = np.zeros(0)
        if not _rigid(T):
            raise InputError(f"{path.name} {c}: camera_to_vehicle is not a rigid 4x4 transform")
        out[c] = ([float(v) for v in intr], T)
    return out


# --- The measure of the verdict -------------------------------------------------------------------------------------
def _rounded(m: dict) -> dict:
    """preview.measure() as roundtrip.json holds it: rounded as verdict.json, the collision as a flag."""
    keys = ("min_gap_m", "t_min_gap_s", "min_ttc_s", "t_min_ttc_s", "t_collision_s")
    return {
        **{k: None if m[k] is None else round(float(m[k]), 3) for k in keys},
        "collision": m["collision"] is not None,
    }


def written_tracks(scene: dict, v2w: np.ndarray) -> dict:
    """The written scene/ (frame 0, 30 Hz) as a tracks.json document for measure(): the Ego's box centre from
    vehicle_to_world and scene.json's ego_box, the actors from their boxes. The speeds come from finite differences of
    the written positions."""
    sc = scene["scenario"]
    n = int(scene["frames"])
    t = np.asarray(scene["times_us"][:n], dtype=np.float64) / 1e6

    def rows(xy, z, yaw) -> list:
        speed = np.hypot(*np.gradient(xy, t, axis=0).T)
        return np.column_stack([xy, z, yaw, speed]).tolist()

    T = np.asarray(v2w, dtype=np.float64)[:n]
    ahead = float(sc["ego_box"]["centre_in_vehicle_m"][0])
    entities = {sc["ego"]: {"type": "car", "dims": sc["ego_box"]["dims"], "role": "ego"}}
    poses = {sc["ego"]: rows(T[:, :2, 3] + ahead * T[:, :2, 0], T[:, 2, 3], np.arctan2(T[:, 1, 0], T[:, 0, 0]))}
    for o in scene["objects"]:
        b = np.asarray(o["boxes"], dtype=np.float64)
        entities[o["track_id"]] = {"type": o["label"], "dims": b[0, 3:6].tolist(), "role": "actor"}
        poses[o["track_id"]] = rows(b[:, :2], b[:, 2], b[:, 6])
    return {"t": t.tolist(), "entities": entities, "poses": poses}


# --- The scene ------------------------------------------------------------------------------------------------------
def clip_id(scenario: dict) -> str:
    """scenario-<name>-<the first 12 hex of the XOSC sha256>, in the [A-Za-z0-9_-] form of rds_hq_write.CLIP_ID."""
    sha = str((scenario.get("sha256") or {}).get("xosc", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise InputError("scenario.json: sha256.xosc must be 64 hex characters")
    name = re.sub(r"[^A-Za-z0-9_-]", "-", str(scenario.get("name", "")))[:64]
    return f"scenario-{name}-{sha[:12]}"


def build(run: Path, rig_path: Path, cameras: list[str], out: Path) -> dict:
    """Write scene/ and map/ of OUT. Returns scene.json's content."""
    scenario, verdict = _json(run / "input/scenario.json"), _json(run / "preview/verdict.json")
    if verdict.get("keep") is not True:
        raise InputError(
            f"preview/verdict.json: label {verdict.get('label')}, keep false: Route B renders a kept preview only "
            "(change the spec and preview it again)"
        )
    shown = verdict.get("shown")
    if not isinstance(shown, dict):
        raise InputError(
            "preview/verdict.json has no shown block (a preview made before the videos' Ego brakes): preview the spec "
            "again"
        )
    if shown.get("collision") is not None:
        raise InputError(
            f"preview/verdict.json shown.collision {shown['collision']}: the Ego of the videos still meets it, and no "
            "clip shows a crash (change the spec and preview it again)"
        )
    smap = scenario.get("map") or {}
    if smap.get("kind") not in ROUTE_B_MAPS:
        raise InputError(
            f"scenario.json map.kind {smap.get('kind')}: Route B reads a road that compile makes (map.template or "
            "map.road); a scene's map goes with route a"
        )
    t_us, ego_name, ents = read_tracks(_json(run / "preview/tracks.json", MAX_TRACKS_BYTES))
    rig = load_rig(rig_path, cameras)
    ev, ev_from = event_time({"t_min_ttc_s": shown.get("t_min_ttc_s"), "event_starts": verdict.get("event_starts")})
    start = window_start(t_us[0], t_us[-1], ev)
    grid = [start + round(i * 1e6 / FPS) for i in range(wsm_scene.POSES)]
    frames = grid[: wsm_scene.WSM_FRAMES]

    ego = ents[ego_name]
    ahead = EGO_FRONT_M - ego["dims"][0] / 2  # the box centre, ahead of the vehicle origin
    src = np.stack(
        [
            rds_hq_write.box_pose([x - ahead * math.cos(yaw), y - ahead * math.sin(yaw), z, 0, 0, 0, yaw])
            for x, y, z, yaw, _speed in ego["rows"]
        ]
    )
    rig_world = np.stack([wsm_scene.interp_pose(t_us, src, g) for g in grid])
    v2w = wsm_scene.relative_to_first(rig_world)
    inv0 = np.linalg.inv(rig_world[0])
    objects, labels = [], []
    for name, e in sorted(ents.items()):
        if name == ego_name:
            continue
        cls = wsm_scene.rds_class(e["type"])
        if not cls:  # the render would leave it out, the verdict counts it
            raise InputError(f"tracks.json: actor {name} has type {e['type']!r}, which has no RDS-HQ class")
        labels.append(e["type"])
        boxes = [
            wsm_scene.overlay.transform_box([x, y, z + e["dims"][2] / 2, *e["dims"], yaw], inv0)
            for x, y, z, yaw, _speed in e["rows"]
        ]
        rec = wsm_scene.interpolate_track(t_us, boxes, frames)
        objects.append(
            {
                "track_id": name,
                "label": e["type"],
                "rds_class": cls,
                "frames": [i for i, _ in rec],
                "boxes": [b for _, b in rec],
            }
        )

    scene_mod = _scene_module()
    try:
        xodr = _read(run / "input/map.xodr", MAX_MAP_BYTES).decode("utf-8")
    except UnicodeDecodeError as e:
        raise InputError(f"input/map.xodr: {e}") from None
    try:
        bounds, lines, skipped = scene_mod.map_lines(xodr)
    except Exception as e:  # map_check refuses a DTD or an unreadable map
        raise InputError(f"input/map.xodr: {type(e).__name__}: {e}") from None
    if not bounds and not lines:
        raise InputError("input/map.xodr gives no road boundary and no lane line (an empty map is not 'no lanes')")
    members = scene_mod.parquets("{}", grid, rig_world, bounds, lines)

    ref = wsm_scene.REF_CAMERA if wsm_scene.REF_CAMERA in cameras else cameras[0]
    scene = {
        "clip": clip_id(scenario),
        "fps": FPS,
        "start_s": start / 1e6,
        "ref_camera": ref,
        "times_us": grid,
        "frames": wsm_scene.WSM_FRAMES,
        "lidar_sweep_frames": [
            [k * wsm_scene.LIDAR_EVERY, (k + 1) * wsm_scene.LIDAR_EVERY] for k in range(wsm_scene.LIDAR_SWEEPS)
        ],
        "cameras": {c: {"resolution": [int(i[2]), int(i[3])], "ftheta_intrinsic": i} for c, (i, _) in rig.items()},
        "objects": objects,
        "classes": wsm_scene.class_summary(labels),
        "lidar": {"id": "nominal_top_lidar", "lidar_to_vehicle": [list(r) for r in LIDAR_TO_VEHICLE]},
        "source": "scenario",
        "scenario": {
            "name": scenario.get("name"),
            "route": scenario.get("route"),
            "sha256": scenario.get("sha256"),
            "ego": ego_name,
            "ego_box": {"dims": ego["dims"], "centre_in_vehicle_m": [ahead, 0.0, ego["dims"][2] / 2]},
            "event_time_s": ev,
            "event_from": ev_from,
            "window_s": [start / 1e6, grid[-1] / 1e6],
            "verdict": verdict.get("label"),
            "t_brake_s": shown.get("t_brake_s"),
            "rig": {"file": rig_path.name, "sha256": _sha256(rig_path)},
            "map": {
                "kind": smap.get("kind"),
                "ref": smap.get("ref"),
                "road_boundaries": len(bounds),
                "lane_lines": len(lines),
                "junction_roads_left_out": skipped,
            },
        },
    }
    sd = out / "scene"
    (sd / "camera_to_world").mkdir(parents=True, exist_ok=True)
    np.save(sd / "rig_world.npy", rig_world)
    np.save(sd / "vehicle_to_world.npy", v2w)
    for c, (_, c2v) in rig.items():
        np.save(sd / "camera_to_world" / f"{c}.npy", v2w[: wsm_scene.WSM_FRAMES] @ c2v)
    (sd / "scene.json").write_text(json.dumps(scene))
    timeline = {"fps": FPS, "start_s": start / 1e6, "ref_camera": ref, "times_us": frames, "source": "scenario"}
    timeline["cameras"] = {c: list(range(wsm_scene.WSM_FRAMES)) for c in rig}  # the scenario's own frames
    (sd / "timeline.json").write_text(json.dumps(timeline))
    (out / "map/clipgt").mkdir(parents=True, exist_ok=True)
    for name in MAP_MEMBERS:
        (out / "map" / name).write_bytes(members[name])
    return scene


# --- The round trip ---------------------------------------------------------------------------------------------
def _differ(a: float | None, b: float | None, tol: float) -> bool:
    return (a is None) != (b is None) or (a is not None and abs(a - b) > tol)


def roundtrip(run: Path, out: Path) -> dict:
    """The offline check before any GPU work. Returns the report; raises RoundTripError with the report when a check
    fails.
      - map.xodr has the sha256 of scenario.json, and the verdict is that of the same compiled scenario.
      - measure() of the whole run (tracks.json, the videos' run, along its ego_path) gives verdict.json shown: else
        shown comes from another measure.
      - measure() of the written boxes and poses (scene/) gives shown's collision and min TTC, and its min gap when
        the run's closest gap lies in the window. Outside it, the written minimum is larger or none (a note), never
        smaller.
      - shown's t_min_ttc_s lies in the window."""
    scenario, verdict = _json(run / "input/scenario.json"), _json(run / "preview/verdict.json")
    tracks = _json(run / "preview/tracks.json", MAX_TRACKS_BYTES)
    read_tracks(tracks)  # the same checks as build()
    scene = _json(out / "scene/scene.json", MAX_TRACKS_BYTES)
    sha = scenario.get("sha256") or {}
    problems, notes = [], []
    xodr = _sha256(run / "input/map.xodr")
    if xodr != sha.get("xodr"):
        problems.append(f"input/map.xodr has sha256 {xodr[:12]}…, not sha256.xodr of scenario.json")
    for k in ("xosc", "xodr"):
        if (verdict.get("sha256") or {}).get(k) != sha.get(k):
            problems.append(f"verdict.json sha256.{k} is not that of scenario.json: the verdict of another scenario")
    try:
        kind, ex = PREVIEW.expect_values(scenario.get("expect"))
    except PREVIEW.Refused as e:
        raise InputError(f"scenario.json expect: {'; '.join(t for _, t in e.fails)}") from None
    shown = verdict.get("shown") if isinstance(verdict.get("shown"), dict) else {}
    want = {k: _num(shown.get(k)) for k in ("min_gap_m", "min_ttc_s", "t_min_ttc_s")}
    want["collision"] = shown.get("collision") is not None
    whole = _rounded(PREVIEW.measure(tracks, kind, ex, tracks["ego_path"]))
    # The corridor follows esmini's ego_path, as in shown, in frame 0 like the boxes
    inv0 = np.linalg.inv(np.load(out / "scene/rig_world.npy")[0])
    path = []
    for x, y, z, yaw, speed in tracks["ego_path"]:
        b = wsm_scene.overlay.transform_box([x, y, z, 0, 0, 0, yaw], inv0)
        path.append([b[0], b[1], b[2], b[6], speed])
    got = _rounded(PREVIEW.measure(written_tracks(scene, np.load(out / "scene/vehicle_to_world.npy")), kind, ex, path))

    off = [k for k, tol in (("min_gap_m", GAP_TOL_M), ("min_ttc_s", TTC_TOL_S)) if _differ(whole[k], want[k], tol)]
    off += ["collision"] if whole["collision"] != want["collision"] else []
    if off:
        problems.append(
            "the run (preview/tracks.json) measures "
            + ", ".join(f"{k} {whole[k]}" for k in off)
            + f", verdict.json shown {', '.join(f'{k} {want[k]}' for k in off)}: shown comes from another measure"
        )
    if got["collision"] != want["collision"]:
        problems.append(f"collision: written {got['collision']}, shown {want['collision']}")
    if _differ(got["min_ttc_s"], want["min_ttc_s"], TTC_TOL_S):
        problems.append(f"min TTC: written {got['min_ttc_s']} s, shown {want['min_ttc_s']} s (± {TTC_TOL_S} s)")
    a, b = scene["scenario"]["window_s"]
    g, w, tg = got["min_gap_m"], want["min_gap_m"], whole["t_min_gap_s"]
    if tg is not None and a <= tg <= b:
        if _differ(g, w, GAP_TOL_M):
            problems.append(f"min gap: written {g} m, shown {w} m (± {GAP_TOL_M} m; the run's is at {tg} s)")
    elif g is not None and (w is None or g < w - GAP_TOL_M):
        problems.append(f"min gap: written {g} m, shown {w} m: the written scene comes closer than the run")
    elif g != w:
        notes.append(f"the run's min gap ({w} m at {tg} s) lies outside the window (written {g} m)")
    if want["t_min_ttc_s"] is not None and not a <= want["t_min_ttc_s"] <= b:
        problems.append(f"shown t_min_ttc_s {want['t_min_ttc_s']} s is outside the window [{a}, {b}] s")
    report = {
        "ok": not problems,
        "problems": problems,
        "notes": notes,
        "tolerance": {"gap_m": GAP_TOL_M, "ttc_s": TTC_TOL_S},
        "corridor_m": ex["corridor_m"],
        "window_s": [a, b],
        "verdict": {"label": verdict.get("label")},
        "shown": want,
        "written": got,
        "run": whole,
        "sha256": {"map_xodr": xodr, "scenario": sha, "verdict": verdict.get("sha256")},
    }
    if problems:
        raise RoundTripError("; ".join(problems), report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path, help="the preview run folder (input/, preview/)")
    ap.add_argument("--rig", required=True, type=Path, help="hyperion8.json of the pinned scenario-to-rds-hq skill")
    ap.add_argument("--cameras", required=True, help="camera_front_wide_120fov,…")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    cams = [c for c in a.cameras.split(",") if c]
    if not cams or any(not ncore_plan.CAMERA_RE.fullmatch(c) for c in cams) or len(set(cams)) != len(cams):
        ap.error("--cameras: one or more distinct camera IDs of the rig (camera_front_wide_120fov,…)")
    # map-alignment.json lets build_clip read the scene: only a passed round trip of this run writes it
    for name in ("map-alignment.json", "roundtrip.json"):
        (a.out / name).unlink(missing_ok=True)
    try:
        scene = build(a.run, a.rig, cams, a.out)
        report = roundtrip(a.run, a.out)
    except RoundTripError as e:
        (a.out / "roundtrip.json").write_text(json.dumps(e.report, indent=1))
        print(f"ERROR: the round trip failed (roundtrip.json): {e}", file=sys.stderr)
        return 1
    except (InputError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    (a.out / "roundtrip.json").write_text(json.dumps(report, indent=1))
    (a.out / "map-alignment.json").write_text(json.dumps(ALIGNMENT))
    print(
        json.dumps(
            {
                "ok": True,
                "clip_id": scene["clip"],
                "window_s": scene["scenario"]["window_s"],
                "objects": len(scene["objects"]),
                "map": scene["scenario"]["map"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
