#!/usr/bin/env python3
"""sequence_rds_hq.py: an NCore (V4) sequence of your own drive and its OpenDRIVE map -> the inputs of rds_hq_write.py.

Run it in the NCore venv (ncore_venv of scripts/ncore_clip.sh) with pyarrow and defusedxml, as scenario_rds_hq.py:
scripts/omnidreams_renderer/scene.py reads the map with scripts/map_check.py. Deploy it in the layout of scripts/
(with transfer_ncore/ and annotation/). The maths of time and poses is in wsm_scene.py. See docs/design/cosmos3.md D6.

  sequence_rds_hq.py --meta <sequence>.json --map map.xodr --rig hyperion8.json --cameras cam,… --start S --out OUT
      --meta: the meta JSON of the NCore sequence (its component stores next to it). --map: its OpenDRIVE map, in the
      sequence's world frame. --rig: hyperion8.json of NVIDIA's scenario-to-rds-hq skill in the checkout of
      cosmos-framework at COSMOS_FRAMEWORK_REF (read at run time, never copied into this repository). OUT gets:
        scene/              scene.json, timeline.json, rig_world.npy, vehicle_to_world.npy, camera_to_world/<cam>.npy
                            (the files of ncore_to_rds_hq.py scene)
        map/clipgt/         egomotion_estimate.parquet, lane_line.parquet, road_boundary.parquet (from map.xodr)
        map-alignment.json  {"ok": true, "source": "sequence", "map_fit": …}; with "ok": false and the reason when an
                            input does not fit
      Then: rds_hq_write.py --scene OUT/scene --map OUT/map --alignment OUT/map-alignment.json … as for a clip.
      Exit 0, or 1 when an input does not fit (map-alignment.json then has "ok": false and the reason).

The rules (the same as docs/design/cosmos3.md D6 for a clip):
  - Time: one 30 Hz grid of wsm_scene.POSES poses from START seconds after the first frame of the time camera
    (camera_front_wide_120fov if the sequence has it, else its first camera). The window must lie inside its frames.
  - Poses: the sequence's rig is the vehicle frame (NCore: x forward, the origin at the rear axle on the ground). The
    RDS-HQ world is the vehicle pose of frame 0.
  - Cameras: the virtual Hyperion 8.1 rig, the only rig that Transfer-Auto takes: camera_to_world = vehicle_to_world @
    camera_to_vehicle of hyperion8.json, with its F-theta intrinsics. The sequence's own cameras are not drawn.
  - LiDAR: the rig's LiDAR mount is the renderer's nominal top-LiDAR mount, as for a scenario.
  - Objects: the sequence's own cuboid tracks (none is fine), with the class rules of a clip.
  - Map: scene.py map_lines (road boundaries and lane lines of the lane borders) and parquets. The map is in the
    sequence's world frame, so the egomotion is the rig poses and the map anchor of rds_hq_write.py has zero offset.
    The map fit stops a map of another drive, frame or scale: the rig origin must lie on a driving lane of the map in
    every frame of the window, within MAX_HEIGHT_GAP_M of the height of that lane's road.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _d in (HERE, HERE.parent / "transfer_ncore", HERE.parent / "annotation"):  # the same layout as scripts/
    sys.path.insert(0, str(_d))
import scenario_rds_hq as srb  # noqa: E402
import wsm_scene  # noqa: E402

FPS = wsm_scene.FPS
InputError = srb.InputError
ALIGNMENT = {"ok": True, "source": "sequence"}
# As stacks/sfn_runner/stages.py SEQUENCE_CLIP: the sequence ID and 12 hex of the sha256 of the ID, start and map
CLIP_RE = re.compile(r"sequence-[A-Za-z0-9_-]{1,64}-[0-9a-f]{12}")
MAX_START_S = 3600
# The rig origin is on the ground: a larger gap means a map in another height frame, so the road is drawn above or
# below the ego. An estimate, with room for slopes and pose noise
MAX_HEIGHT_GAP_M = 1.0
# The map_check FAILs that stop the fit. The others are AlpaSim's rules: a road that map_check does not read has no
# lane, so the fit stops a rig on it
STOP_RULES = ("XODR", "GEO_REFERENCE", "NO_DRIVING_LANE")


def clip_id(sequence_id: str, start_s: float, map_sha256: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "-", sequence_id)[:64] or "sequence"
    key = hashlib.sha256(f"{sequence_id}|{start_s:g}|{map_sha256}".encode()).hexdigest()
    return f"sequence-{name}-{key[:12]}"


def grid(frame_times_us: list[int], start_s: float) -> list[int]:
    """The 30 Hz grid of wsm_scene.POSES times from start_s after the first frame. The last time must not pass the
    last frame."""
    if len(frame_times_us) < 2:
        raise InputError("the time camera has fewer than two frames")
    t0 = int(frame_times_us[0]) + round(start_s * 1e6)
    g = [t0 + round(i * 1e6 / FPS) for i in range(wsm_scene.POSES)]
    have = (int(frame_times_us[-1]) - int(frame_times_us[0])) / 1e6
    if g[-1] > int(frame_times_us[-1]):
        raise InputError(
            f"the sequence has {have:.2f} s of frames: a start of {start_s:g} s and the {(g[-1] - t0) / 1e6:.2f} s "
            f"window do not fit (NCORE_START_S up to {max(have - (g[-1] - t0) / 1e6, 0):.2f})"
        )
    return g


def _height_gap(mc, lanes, quads, driving: set, T: np.ndarray) -> float | None:
    """The rig height above the road of the driving lanes whose polygon holds the rig origin (map_check.LaneQuads, the
    off-road polygons of lane_union): the gap to the z of the nearest centre-line point (plane distance) of each such
    lane, the smallest in size (one road over another). None if the origin is on no driving lane."""
    x, y, z = (float(v) for v in T[:3, 3])
    near = {
        li
        for li, q in quads.grid.get(mc.LaneIndex._cell((x, y)), ())
        if li in driving and (mc._inside((x, y), q) or mc._on_edge((x, y), q))
    }
    if not near:
        return None
    gaps = [z - min(lanes[li].pts, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)[2] for li in near]
    return min(gaps, key=abs)


def map_fit(xodr: str, times_us: list[int], rig_world: np.ndarray) -> dict:
    """The map fit (map-alignment.json map_fit): the frames whose rig origin lies on no driving lane of the map, and the
    largest height gap between the rig and that lane's road. A map of another drive, frame or scale puts the rig off its
    lanes, and a map of another height frame puts it above or below the road. Raises InputError with the report."""
    mc = srb._scene_module()._sibling("map_check")
    lanes, fails, _warns, _roads = mc.read_map(xodr)
    stop = [(r, t) for r, t in fails if r in STOP_RULES]
    if stop:
        raise InputError("the map: " + "; ".join(f"{r}: {t}" for r, t in stop) + " (pai map check)")
    driving = {
        i for i, ln in enumerate(lanes) if ln.type == "driving" and len(ln.edges[0]) >= 2 and len(ln.edges[1]) >= 2
    }
    if not driving:
        raise InputError("the map has no driving lane")
    quads = mc.LaneQuads(lanes)  # each frame tests only the quads of its grid cell
    gaps = [_height_gap(mc, lanes, quads, driving, T) for T in rig_world]
    off = [i for i, g in enumerate(gaps) if g is None]
    report = {"frames": len(times_us), "off_lane_frames": len(off), "driving_lanes": len(driving)}
    if fails:
        report["map_check_rules_not_used"] = sorted({r for r, _ in fails})
    if off:
        i = off[0]
        report["first_off_lane_s"] = round((times_us[i] - times_us[0]) / 1e6, 3)
        report["first_off_lane_xy"] = [round(float(rig_world[i][0, 3]), 3), round(float(rig_world[i][1, 3]), 3)]
        err = InputError(
            f"the rig is on no driving lane of the map in {len(off)} of {len(times_us)} frames (the first at "
            f"+{report['first_off_lane_s']} s of the window, x y {report['first_off_lane_xy']}): a map of another "
            "drive, frame or scale, or a window where the map has no lane (a later NCORE_START_S)"
        )
        err.report = report
        raise err
    i = max(range(len(gaps)), key=lambda k: abs(gaps[k]))
    report["max_height_gap_m"] = round(float(gaps[i]), 3)
    if abs(gaps[i]) > MAX_HEIGHT_GAP_M:
        report["max_height_gap_s"] = round((times_us[i] - times_us[0]) / 1e6, 3)
        err = InputError(
            f"the rig is {abs(gaps[i]):.2f} m {'above' if gaps[i] > 0 else 'below'} the road of its lane on the map "
            f"at +{report['max_height_gap_s']} s of the window (at most {MAX_HEIGHT_GAP_M:g} m): a map in another "
            "height frame (its elevationProfile, or none, does not follow the drive)"
        )
        err.report = report
        raise err
    return report


def build(
    sequence_id: str,
    times_us: list[int],
    rig_world: np.ndarray,
    tracks: dict[str, dict],
    xodr_path: Path,
    rig_path: Path,
    cameras: list[str],
    start_s: float,
    out: Path,
    time_camera: str,
) -> dict:
    """Write scene/, map/ and map-alignment.json of OUT from the window's rig poses (rig -> world, one per time) and the
    sequence's cuboid tracks ({track: {label, t, boxes in the frame of frame 0}}). Returns scene.json's content."""
    rig = srb.load_rig(rig_path, cameras)
    raw = srb._read(xodr_path, srb.MAX_MAP_BYTES)
    try:
        xodr = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise InputError(f"{xodr_path.name}: {e}") from None
    fit = map_fit(xodr, times_us, rig_world)
    scene_mod = srb._scene_module()
    try:
        bounds, lines, skipped = scene_mod.map_lines(xodr)
    except Exception as e:  # map_check refuses a DTD or an unreadable map
        raise InputError(f"{xodr_path.name}: {type(e).__name__}: {e}") from None
    if not bounds and not lines:
        raise InputError(f"{xodr_path.name} gives no road boundary and no lane line (an empty map is not 'no lanes')")
    members = scene_mod.parquets("{}", times_us, rig_world, bounds, lines)

    frames = times_us[: wsm_scene.WSM_FRAMES]
    v2w = wsm_scene.relative_to_first(rig_world)
    objects, labels = [], []
    for tid, tr in sorted(tracks.items()):
        labels.append(tr["label"])
        cls = wsm_scene.rds_class(tr["label"])
        rec = wsm_scene.interpolate_track(tr["t"], tr["boxes"], frames) if cls else []
        if rec:
            objects.append(
                {
                    "track_id": tid,
                    "label": tr["label"],
                    "rds_class": cls,
                    "frames": [i for i, _ in rec],
                    "boxes": [b for _, b in rec],
                }
            )
    map_sha = hashlib.sha256(raw).hexdigest()
    ref = wsm_scene.REF_CAMERA if wsm_scene.REF_CAMERA in cameras else cameras[0]
    scene = {
        "clip": clip_id(sequence_id, start_s, map_sha),
        "fps": FPS,
        "start_s": start_s,
        "ref_camera": ref,
        "times_us": times_us,
        "frames": wsm_scene.WSM_FRAMES,
        "lidar_sweep_frames": [
            [k * wsm_scene.LIDAR_EVERY, (k + 1) * wsm_scene.LIDAR_EVERY] for k in range(wsm_scene.LIDAR_SWEEPS)
        ],
        "cameras": {c: {"resolution": [int(i[2]), int(i[3])], "ftheta_intrinsic": i} for c, (i, _) in rig.items()},
        "objects": objects,
        "classes": wsm_scene.class_summary(labels),
        "lidar": {"id": "nominal_top_lidar", "lidar_to_vehicle": [list(r) for r in srb.LIDAR_TO_VEHICLE]},
        "source": "sequence",
        "sequence": {
            "id": sequence_id,
            "time_camera": time_camera,
            "window_s": [start_s, start_s + (times_us[-1] - times_us[0]) / 1e6],
            "rig": {"file": rig_path.name, "sha256": srb._sha256(rig_path)},
            "map": {
                "sha256": map_sha,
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
    timeline = {"fps": FPS, "start_s": start_s, "ref_camera": ref, "times_us": frames, "source": "sequence"}
    timeline["cameras"] = {c: list(range(wsm_scene.WSM_FRAMES)) for c in rig}  # the virtual rig's own frames
    (sd / "timeline.json").write_text(json.dumps(timeline))
    (out / "map/clipgt").mkdir(parents=True, exist_ok=True)
    for name in srb.MAP_MEMBERS:
        (out / "map" / name).write_bytes(members[name])
    (out / "map-alignment.json").write_text(json.dumps({**ALIGNMENT, "map_fit": fit}))
    return scene


def read_sequence(meta: Path, start_s: float) -> tuple[str, str, list[int], np.ndarray, dict]:
    """The NCore sequence -> (sequence ID, time camera, the window's times, rig -> world per time, cuboid tracks in the
    frame of frame 0). ncore_frames and ncore_to_rds_hq load only here: the NCore SDK is in the NCore venv."""
    import ncore_frames
    import ncore_to_rds_hq

    clip = ncore_frames.Clip(meta)
    cams = clip.available_cameras()
    if not cams:
        raise InputError(f"{meta.name}: the sequence has no camera with frames (the time base)")
    tc = wsm_scene.REF_CAMERA if wsm_scene.REF_CAMERA in cams else cams[0]
    times = grid([int(t) for t in clip.camera(tc).timestamps], start_s)
    poses = []
    for t in times:
        T = clip.pose("rig", "world", t)
        if T is None:
            raise InputError(f"no rig -> world pose at {t} us in the sequence: the window needs the ego's poses")
        poses.append(T)
    rig_world = np.stack(poses)
    return clip.sequence_id, tc, times, rig_world, ncore_to_rds_hq._world_boxes(clip, np.linalg.inv(rig_world[0]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", required=True, type=Path, help="the meta JSON of the NCore sequence")
    ap.add_argument("--map", required=True, type=Path, help="its OpenDRIVE map, in the sequence's world frame")
    ap.add_argument("--rig", required=True, type=Path, help="hyperion8.json of the pinned scenario-to-rds-hq skill")
    ap.add_argument("--cameras", required=True, help="the Hyperion 8.1 cameras to render, comma-separated")
    ap.add_argument("--start", required=True, type=float, help="seconds after the first frame of the time camera")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    cams = [c for c in a.cameras.split(",") if c]
    try:
        if not cams:
            raise InputError("no camera")
        if not (math.isfinite(a.start) and 0 <= a.start <= MAX_START_S):
            raise InputError(f"--start {a.start:g}: 0 to {MAX_START_S} seconds")
        seq, tc, times, rig_world, tracks = read_sequence(a.meta, a.start)
        scene = build(seq, times, rig_world, tracks, a.map, a.rig, cams, a.start, a.out, tc)
    except (InputError, OSError, RuntimeError) as e:  # RuntimeError: the NCore SDK (no store, poses or intrinsics)
        a.out.mkdir(parents=True, exist_ok=True)
        fail = {"ok": False, "source": "sequence", "error": str(e) if isinstance(e, InputError) else repr(e)}
        if getattr(e, "report", None):
            fail["map_fit"] = e.report
        (a.out / "map-alignment.json").write_text(json.dumps(fail))
        print(f"sequence_rds_hq: {e}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "clip_id": scene["clip"],
                "frames": scene["frames"],
                "cameras": len(scene["cameras"]),
                "objects": len(scene["objects"]),
                "window_s": scene["sequence"]["window_s"],
                **scene["classes"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
