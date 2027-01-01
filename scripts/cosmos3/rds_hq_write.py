#!/usr/bin/env python3
"""rds_hq_write.py: scene/ (ncore_to_rds_hq.py scene) and NVIDIA's map (usdz_map.py) -> the WSM renderer input (RDS-HQ).

Run it in the renderer venv (scripts/cosmos3/wsm-requirements.txt: numpy, pyarrow). NVIDIA's rds_hq_io writes and
checks the output (wsm/skills/scenario-to-rds-hq/scripts/ of cosmos-framework; --rds-hq-io gives its location).
write_clip checks with validate_clip before it publishes, and raises ValueError if the clip does not match. This file
makes only the poses and the records (docs/design/cosmos3.md D6; the upstream shapes come from the pinned commit):
  - Map: clipgt/<element>.parquet (one struct column named after the element, with points as {x, y, z} lists, read as
    ludus_renderer/clipgt.py reads them) -> the eight RDS-HQ layers (LAYERS). The script matches
    clipgt/egomotion_estimate.parquet (the rig poses in the map's frame) to the clip's rig trajectory and puts the map
    at frame 0 (wsm_scene.anchor). If the offset is more than max_m of map-alignment.json, it stops. An attribute that
    a map element does not give, or gives outside the RDS-HQ vocabulary (BOUNDARY_TYPES, LANE_LINE_TYPES, the sign and
    road marking prefixes), gets the RDS-HQ default, and conversion in validation.json counts them per layer.
  - Objects: the tracks of scene.json -> per frame {track_id: object_to_world, object_lwh, object_type,
    object_is_moving}
  - Cameras: camera_to_world/<camera>.npy and ftheta_intrinsic (as in scene/)
  - The inputs of the LiDAR range map (cosmos-auto-lidar-rangemap): vehicle_pose/<clip>.tar (POSES vehicle_to_world
    poses) and rig/<clip>.json (lidar_to_vehicle of scene.json as roll-pitch-yaw in degrees and t)

  rds_hq_write.py --scene SCENE --map MAP --alignment map-alignment.json --rds-hq-io <dir> --out OUT
      OUT/rds-hq/<component>/<clip_id>.tar and OUT/validation.json. A stop or a failed check gives exit code 1, and
      validation.json is still written.
WARNING: data made from PhysicalAI-AV and the NuRec maps is confidential under the dataset terms. Keep it in the
artifacts bucket (runs/cosmos3/) and on the desktop only.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the same layout as scripts/
import wsm_scene  # noqa: E402

# clipgt table and column name -> RDS-HQ layer (rds_hq_io.MAP_GEOMETRY)
LAYERS = {
    "lane_line": "3d_lanelines",
    "road_boundary": "3d_road_boundaries",
    "crosswalk": "3d_crosswalks",
    "wait_line": "3d_wait_lines",
    "pole": "3d_poles",
    "traffic_sign": "3d_traffic_signs",
    "road_marking": "3d_road_markings",
    "traffic_light": "3d_traffic_lights",
}
GEOMETRY = {
    "3d_lanelines": "polyline3d",
    "3d_road_boundaries": "polyline3d",
    "3d_crosswalks": "surface",
    "3d_wait_lines": "polyline3d",
    "3d_poles": "polyline3d",
    "3d_traffic_signs": "cuboid3d",
    "3d_road_markings": "surface",
    "3d_traffic_lights": "cuboid3d",
}
EGO = "egomotion_estimate"
# docs/rds-hq.md of NVIDIA's skill. An unknown boundary is curb (the skill's default), counted as defaulted.
BOUNDARY_TYPES = {
    "barrier",
    "fence",
    "curb",
    "low_curb",
    "tall_curb",
    "road_boundary",
    "obstacle_bars",
    "wall",
    "other_marking",
    "other_physical",
}
BOUNDARY_DEFAULT = "curb"
# Colour -> styles (docs/rds-hq.md of NVIDIA's skill). The renderer draws any other pair as a solid OTHER line. An
# unknown colour, or a style outside its colour's, becomes OTHER, counted as defaulted.
LANE_LINE_TYPES = {
    "WHITE": {"SOLID_SINGLE", "LONG_DASHED_SINGLE", "SHORT_DASHED_SINGLE", "DOT_DASHED_SINGLE", "SOLID_GROUP", "OTHER"},
    "YELLOW": {
        "DOT_SOLID_SINGLE",
        "DOT_SOLID_GROUP",
        "DASHED_SOLID",
        "SOLID_DASHED",
        "SOLID_SINGLE",
        "SOLID_GROUP",
        "LONG_DASHED_SINGLE",
        "OTHER",
    },
    "OTHER": {"OTHER"},
}
POLE_HEIGHT_M = 3.0  # a pole with one point (as ludus_renderer/clipgt.py read_pole)
# x = depth (the face normal), y = width, z = height, as ludus_renderer/clipgt.py. CORNERS is in RDS-HQ vertex order.
CUBOID_DEFAULT = {"traffic_sign": (0.01, 0.5, 0.8), "traffic_light": (0.3, 0.3, 0.5)}
CORNERS = np.array(
    [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1], [-1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, -1, 1]],
    dtype=np.float64,
)
# object_is_moving is true in every record of a track whose centre moves more than this from its first position. An
# estimate (docs/design/cosmos3.md).
MOVING_M = 0.5
# The LiDAR name in the renderer's rig (cosmos_auto/lidar/sensor_model.py RIG_LIDAR_SENSOR_PREFERENCE, Pandar128)
LIDAR_SENSOR = "lidar:gt:top:p128"
# The clip ID becomes the RDS-HQ file name, so only this form makes a path (as RDS_CID of run_cosmos3.sh).
CLIP_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


class InputError(ValueError):
    """An input (scene/, the map, the alignment) does not meet what this conversion needs."""


# --- Poses --------------------------------------------------------------------------------------------------------
def box_pose(box) -> np.ndarray:
    """Box [x, y, z, length, width, height, yaw] (in the frame of frame 0) -> object_to_world (centre, yaw about z)."""
    x, y, z, _l, _w, _h, yaw = (float(v) for v in box)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


def quat_rot(q: dict) -> np.ndarray:
    """{x, y, z, w} (clipgt orientation) -> rotation matrix. A missing component takes its identity-quaternion value."""
    x, y, z, w = (
        float(q.get(k, d) if q.get(k) is not None else d) for k, d in (("x", 0), ("y", 0), ("z", 0), ("w", 1))
    )
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not n:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rpy_deg(R) -> list[float]:
    """Rotation matrix -> [roll, pitch, yaw] in degrees (fixed x, y, z axes; the inverse of the renderer's
    rotation_from_rpy_deg)."""
    R = np.asarray(R, dtype=np.float64)
    return [
        math.degrees(math.atan2(R[2, 1], R[2, 2])),
        math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0])))),
        math.degrees(math.atan2(R[1, 0], R[0, 0])),
    ]


def _move(p: np.ndarray, T: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


# --- Objects ------------------------------------------------------------------------------------------------------
def frame_objects(scene: dict) -> list[dict]:
    """The objects of scene.json -> one {track_id: {object_to_world, object_lwh, object_type, object_is_moving}} per
    frame, for frames frames (JSON values only; one moving value per track)."""
    frames = [{} for _ in range(int(scene["frames"]))]
    for o in scene["objects"]:
        centre = np.asarray([b[:3] for b in o["boxes"]], dtype=np.float64)
        moving = bool(np.linalg.norm(centre - centre[0], axis=1).max() > MOVING_M)
        for i, box in zip(o["frames"], o["boxes"]):
            frames[i][str(o["track_id"])] = {
                "object_to_world": box_pose(box).tolist(),
                "object_lwh": [float(v) for v in box[3:6]],
                "object_type": o["rds_class"],
                "object_is_moving": moving,
            }
    return frames


# --- Map (clipgt -> RDS-HQ) ---------------------------------------------------------------------------------------
def points(value) -> np.ndarray | None:
    """A list of {x, y, z} (as ludus_renderer/clipgt.py _points_to_tensor) -> (N, 3). None if empty, NaN or another
    shape."""
    if value is None or len(value) == 0:
        return None
    try:
        p = np.asarray([[q["x"], q["y"], q["z"]] if isinstance(q, dict) else list(q) for q in value], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    return p if p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all() else None


def _distinct(p: np.ndarray, closed: bool = False) -> np.ndarray:
    """Merges repeated consecutive points. For a polygon, it drops the last point if it equals the first, because
    RDS-HQ does not repeat the start point."""
    p = p[[0] + [i for i in range(1, len(p)) if not np.allclose(p[i], p[i - 1])]]
    return p[:-1] if closed and len(p) > 1 and np.allclose(p[0], p[-1]) else p


def simple_polygon(xy: np.ndarray) -> bool:
    """True if the XY outline has an area and no two non-adjacent edges cross (the simple polygon that validate_clip
    needs)."""
    n = len(xy)
    if n < 3 or abs(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))) / 2 <= 1e-8:
        return False

    def side(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    for i in range(n):
        a, b = xy[i], xy[(i + 1) % n]
        for j in range(i + 2, n):
            if (j + 1) % n == i:
                continue
            c, d = xy[j], xy[(j + 1) % n]
            if side(c, d, a) * side(c, d, b) < 0 and side(a, b, c) * side(a, b, d) < 0:
                return False
    return True


def _cuboid(rec: dict, element: str) -> np.ndarray | None:
    """Centre, orientation (xyzw) and size -> the eight vertices in RDS-HQ order (local x is the face normal). None if
    the centre is missing or NaN."""
    c = rec.get("center")
    if not isinstance(c, dict) or any(c.get(k) is None or not math.isfinite(float(c[k])) for k in "xyz"):
        return None
    dims = rec.get("dimensions") if isinstance(rec.get("dimensions"), dict) else {}
    half = np.array([float(dims.get(k) or d) for k, d in zip("xyz", CUBOID_DEFAULT[element])]) / 2
    R = quat_rot(rec["orientation"]) if isinstance(rec.get("orientation"), dict) else np.eye(3)
    return (CORNERS * half) @ R.T + np.array([float(c[k]) for k in "xyz"])


def _text(rec: dict, accept) -> str | None:
    """The first string value of the struct that is in the RDS-HQ vocabulary. The upstream attribute names are not
    known (check 8 of the design)."""
    return next((v.strip() for v in rec.values() if isinstance(v, str) and accept(v.strip())), None)


def _first(v) -> str | None:
    """The first value of colors / styles (as ludus_renderer/clipgt.py read_lane_line), in upper case."""
    return str(v[0]).strip().upper() if isinstance(v, (list, tuple)) and v and v[0] else None


def convert(element: str, rec: dict, index: int, count: dict) -> tuple[np.ndarray, list] | None:
    """One clipgt row (struct) -> (vertices in the USDZ world, RDS-HQ attributes). None for a shape that cannot be
    used (counted as omitted)."""
    defaulted = count["defaulted"]
    if element in CUBOID_DEFAULT:
        v = _cuboid(rec, element)
        if v is None:
            return None
        if element == "traffic_light":
            return v, [{"name": "feature_id", "text": f"traffic_light_{index}"}]
        cls = _text(rec, lambda s: s.upper().startswith("TRAFFIC_SIGN_"))
        if cls is None:
            defaulted["sign_class"] = defaulted.get("sign_class", 0) + 1
        return v, [{"name": "sign_class", "text": (cls or "OTHER").upper()}]
    p = (
        points(rec.get("line_rail") if rec.get("line_rail") is not None else rec.get("path"))
        if element == "lane_line"
        else points(rec.get("location"))
    )
    if p is None:
        return None
    if element == "pole" and len(p) == 1:
        p = np.vstack([p, p + [0.0, 0.0, POLE_HEIGHT_M]])
    surface = element in ("crosswalk", "road_marking")
    p = _distinct(p, closed=surface)
    if len(np.unique(p, axis=0)) < (3 if surface else 2) or (surface and not simple_polygon(p[:, :2])):
        return None
    attrs = []
    if element == "lane_line":
        color, style = _first(rec.get("colors")), _first(rec.get("styles"))
        if color not in LANE_LINE_TYPES:
            defaulted["colors"] = defaulted.get("colors", 0) + 1
            color = "OTHER"
        if style not in LANE_LINE_TYPES[color]:
            defaulted["styles"] = defaulted.get("styles", 0) + 1
            style = "OTHER"
        for name, value in (("colors", color), ("styles", style)):
            attrs.append({"name": name, "enumsList": {"enumsList": [value]}})
    elif element == "road_boundary":
        bt = _text(rec, lambda s: s.lower() in BOUNDARY_TYPES)
        if bt is None:
            defaulted["boundary_type"] = defaulted.get("boundary_type", 0) + 1
        attrs.append({"name": "boundary_type", "text": (bt or BOUNDARY_DEFAULT).lower()})
    elif element == "wait_line":
        flag = rec.get("is_implicit")
        if not isinstance(flag, bool):
            defaulted["is_implicit"] = defaulted.get("is_implicit", 0) + 1
        attrs.append({"name": "is_implicit", "flag": flag if isinstance(flag, bool) else False})
    elif element == "road_marking":
        cls = _text(rec, lambda s: s.upper().startswith("ROI_POLYGON_"))
        if cls is None:
            defaulted["road_marking_class"] = defaulted.get("road_marking_class", 0) + 1
        attrs.append({"name": "road_marking_class", "text": (cls or "OTHER").upper()})
    return p, attrs


def _table(map_dir: Path, element: str) -> list[dict] | None:
    """The rows of clipgt/<element>.parquet or clipgt/*.<element>.parquet (the names of ludus_renderer/clipgt.py).
    None if there is no such file."""
    import pyarrow.parquet as pq

    d = map_dir / "clipgt"
    files = (
        [d / f"{element}.parquet"] if (d / f"{element}.parquet").is_file() else sorted(d.glob(f"*.{element}.parquet"))
    )
    if not files:
        return None
    table = pq.read_table(files[0])
    if element not in table.column_names:
        raise InputError(
            f"clipgt/{files[0].name} has no '{element}' column (columns: {table.column_names}); "
            "update rds_hq_write.py from ludus_renderer/clipgt.py at COSMOS_FRAMEWORK_REF"
        )
    return table.to_pylist()


def map_layers(map_dir: Path, world_to_frame0: np.ndarray) -> tuple[dict, dict]:
    """The eight clipgt elements -> ({RDS-HQ layer: {"labels": […]}} in the frame of frame 0, the counts per layer
    {labels, omitted, defaulted, absent}). Stops if every layer is empty: an empty map does not mean "no lanes"."""
    layers, conversion = {}, {}
    for element, layer in LAYERS.items():
        rows = _table(map_dir, element)
        count = {"labels": 0, "omitted": 0, "defaulted": {}, "absent": rows is None}
        labels = []
        for r in rows or []:
            got = convert(element, r[element], len(labels), count) if isinstance(r.get(element), dict) else None
            if got is None:
                count["omitted"] += 1
                continue
            labels.append(
                {
                    "labelData": {
                        "shape3d": {
                            GEOMETRY[layer]: {"vertices": _move(got[0], world_to_frame0).tolist()},
                            "attributes": got[1],
                        }
                    }
                }
            )
        count["labels"] = len(labels)
        layers[layer], conversion[layer] = {"labels": labels}, count
    if not any(c["labels"] for c in conversion.values()):
        raise InputError(f"no usable map element in {map_dir / 'clipgt'} ({', '.join(LAYERS)})")
    return layers, conversion


def traffic_light_states(layers: dict, frames: int) -> dict:
    """aggregated_states.json: no state is observed, so every light is unknown in every frame ({} and {} if there
    are no lights)."""
    ids = [
        a["text"]
        for lab in layers["3d_traffic_lights"]["labels"]
        for a in lab["labelData"]["shape3d"]["attributes"]
        if a["name"] == "feature_id"
    ]
    if not ids:
        return {"state_to_legacy_render_state": {}, "traffic_light_states": {}}
    return {
        "state_to_legacy_render_state": {"unknown": "unknown"},
        "traffic_light_states": {str(i): {"feature_id": f, "state": ["unknown"] * frames} for i, f in enumerate(ids)},
    }


def ego_track(map_dir: Path) -> tuple[list[int], np.ndarray]:
    """clipgt/egomotion_estimate.parquet -> (times in µs, rig -> map world poses). For a repeated time, the first row
    wins."""
    rows = _table(map_dir, EGO)
    if rows is None:
        raise InputError(f"no clipgt/{EGO}.parquet: the map cannot be placed (it shares the map's frame)")
    track = {}
    for r in rows:
        e, k = r.get(EGO), r.get("key")
        if not isinstance(e, dict) or not isinstance(k, dict) or k.get("timestamp_micros") is None:
            continue
        loc, ori = e.get("location"), e.get("orientation")
        if not isinstance(loc, dict) or not isinstance(ori, dict):
            continue
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_rot(ori), [float(loc[c]) for c in "xyz"]
        track.setdefault(int(k["timestamp_micros"]), T)
    times = sorted(track)
    return times, np.stack([track[t] for t in times]) if times else np.zeros((0, 4, 4))


# --- RDS-HQ -------------------------------------------------------------------------------------------------------
def build_clip(scene_dir: Path, map_dir: Path, alignment: dict) -> dict:
    """One clip for write_clip (all in the frame of frame 0 = the RDS-HQ world) and the LiDAR inputs."""
    if alignment.get("ok") is not True:
        raise InputError("map-alignment.json did not pass (ncore_to_rds_hq.py align)")
    scene = json.loads((scene_dir / "scene.json").read_text())
    if not CLIP_ID.fullmatch(str(scene.get("clip", ""))):
        raise InputError("scene.json clip is not 1-128 characters of [A-Za-z0-9_-] (it names the RDS-HQ files)")
    v2w = np.load(scene_dir / "vehicle_to_world.npy")
    if not np.allclose(v2w[0], np.eye(4)):
        raise InputError("vehicle_to_world[0] is not the identity (scene/ was not written by ncore_to_rds_hq.py scene)")
    if not scene.get("lidar"):
        raise InputError("scene.json has no LiDAR mount: the HD-map range map needs it")
    times, ego = ego_track(map_dir)
    anchor = wsm_scene.anchor(
        scene["times_us"],
        np.load(scene_dir / "rig_world.npy"),
        times,
        ego,
        float(alignment.get("max_m", wsm_scene.MAP_ALIGN_MAX_M)),
    )
    layers, conversion = map_layers(map_dir, np.asarray(anchor["world_to_frame0"], dtype=np.float64))
    lidar = np.asarray(scene["lidar"]["lidar_to_vehicle"], dtype=np.float64)
    cams = sorted(scene["cameras"])
    return {
        "clip_id": scene["clip"],
        "frames": int(scene["frames"]),
        "camera_poses": {c: np.load(scene_dir / "camera_to_world" / f"{c}.npy") for c in cams},
        "intrinsics": {c: np.asarray(scene["cameras"][c]["ftheta_intrinsic"], dtype=np.float64) for c in cams},
        "objects": frame_objects(scene),
        "layers": layers,
        "traffic_light_states": traffic_light_states(layers, int(scene["frames"])),
        "vehicle_to_world": v2w,
        "rig": {
            "rig": {
                "sensors": [
                    {
                        "name": LIDAR_SENSOR,
                        "nominalSensor2Rig_FLU": {"roll-pitch-yaw": rpy_deg(lidar[:3, :3]), "t": lidar[:3, 3].tolist()},
                    }
                ]
            }
        },
        "conversion": conversion,
        "map_anchor": {"source": f"clipgt/{EGO}.parquet", **anchor},
    }


def write_rds_hq(rds_hq_io, clip: dict, root: Path) -> dict:
    """NVIDIA's write_clip (it checks with validate_clip before it publishes, and raises ValueError on a mismatch),
    then the LiDAR range-map inputs (vehicle_pose/ through rds_hq_io.write_archive, rig/ as JSON). Returns the
    validate_clip report."""
    cid = clip["clip_id"]
    report = rds_hq_io.write_clip(
        root,
        cid,
        clip["camera_poses"],
        clip["intrinsics"],
        clip["objects"],
        clip["layers"],
        clip["traffic_light_states"],
        "ftheta",
    )
    rds_hq_io.write_archive(
        root / "vehicle_pose" / f"{cid}.tar",
        cid,
        {f"{i:06d}.vehicle_pose.npy": p for i, p in enumerate(clip["vehicle_to_world"])},
    )
    (root / "rig").mkdir(parents=True, exist_ok=True)
    (root / "rig" / f"{cid}.json").write_text(json.dumps(clip["rig"]))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--map", required=True, type=Path)
    ap.add_argument("--alignment", required=True, type=Path)
    ap.add_argument("--rds-hq-io", required=True, type=Path, help="the directory of NVIDIA's rds_hq_io.py")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if not (a.rds_hq_io / "rds_hq_io.py").is_file():
        ap.error(f"--rds-hq-io: no rds_hq_io.py in {a.rds_hq_io}")
    clip, out = None, {"ok": False, "problems": []}
    try:
        clip = build_clip(a.scene, a.map, json.loads(a.alignment.read_text()))
        sys.path.insert(0, str(a.rds_hq_io))  # NVIDIA's script imports from its own directory
        out["validate_clip"] = write_rds_hq(importlib.import_module("rds_hq_io"), clip, a.out / "rds-hq")
        out["ok"] = True
    except ValueError as e:  # InputError, wsm_scene.AlignError, a failed write_clip check
        out["problems"].append(str(e))
        if isinstance(e, wsm_scene.AlignError):
            out["map_anchor"] = {"source": f"clipgt/{EGO}.parquet", **e.report, "error": str(e)}
        print(f"ERROR: {e}", file=sys.stderr)
    if clip is not None:
        out.update(
            {
                "clip_id": clip["clip_id"],
                "written": "rds-hq/",
                "frames": clip["frames"],
                "cameras": sorted(clip["camera_poses"]),
                "tracks": len({t for f in clip["objects"] for t in f}),
                "map_layers": {k: len(v["labels"]) for k, v in clip["layers"].items()},
                "conversion": clip["conversion"],
                "map_anchor": clip["map_anchor"],
                "lidar_extrinsic": f"rig:{LIDAR_SENSOR}",
            }
        )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "validation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out.get(k) for k in ("ok", "clip_id", "tracks", "map_layers")}))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
