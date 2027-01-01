#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""route_b_scene.py: the scene of a route b scenario for the world-model renderers of AlpaSim (TRANSFER_AUTO_RUN of
pai launch alpasim; docs/design/generative-simulation.md D49).

scripts/alpasim_renderer.sh route_b_scene runs it on the AlpaSim instance before the clone, in a Python with numpy,
pillow and defusedxml, in the layout of scripts/ (ROUTE_B_SCENE_FILES). The scene is a scene of your own in the form
that scripts/own_scene.sh and scripts/omnidreams_renderer/scene.py read, with no NuRec reconstruction:

  - frames/camera_front_wide_120fov/<us>.jpeg: the front-wide video of the first preset of the cosmos3-auto run, one
    JPEG per frame as FFmpeg wrote it, named by the frame times of its WSM run (timeline.json times_us);
  - the camera: the F-theta model of the WSM run's RDS-HQ intrinsic, resized to the frames by rescale(), and its pose
    on the rig (the WSM poses are relative to frame 0: only their camera-to-vehicle part is used);
  - the rig: the Ego of the preview's videos (preview/tracks.json poses, the Ego that brakes), its rear axle
    scenario_rds_hq.EGO_FRONT_M less half its length behind the box centre, as the WSM rig;
  - the actors: the other entities of tracks.json as CONTROLLABLE tracks (box centres);
  - map.xodr: the preview's map (its sha256 is that of scenario.json), checked with map_check.py;
  - the times: the scene starts at the last track time at or before LEAD_US ahead of the first frame (else at the
    scenario's start), and every time moves by that start (time_shift_us of the record), so that the default start
    of a scene from time 0 is the first frame of the video.

  route_b_scene.py inputs <auto run.json>
      -> "<wsm run> <scenario run> <scenario clip> <preset>" of the Transfer-Auto run; exit 2 with the cause
  route_b_scene.py check --auto DIR --wsm DIR
      the rules of the run.json, summary.json and timeline.json files (before the video download); exit 2 with the cause
  route_b_scene.py build --auto DIR --wsm DIR --scenario DIR --video MP4 --frames DIR --out USDZ --record JSON
      writes the scene and its record; prints "param|note <key> <value>" lines; exit 2 with the cause
      DIR of --auto: run.json, summary.json. --wsm: run.json, timeline.json, rds-hq/<kind>/<clip>.tar.
      --scenario: input/scenario.json, input/map.xodr, preview/tracks.json. --frames: the decoded JPEGs (name order).

The same inputs give the same bytes (a stored zip, data on 64-byte boundaries, the dates of 1980-01-01)."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
import tarfile
import uuid
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import map_check  # noqa: E402  (scripts/; it reads the map with defusedxml)
import scene_edit_usdz  # noqa: E402

CAMERA = "camera_front_wide_120fov"
VIEW = "front_wide"  # the cosmos3 view name of CAMERA (stages.py MV_VIEW_CAMERAS)
RDS_HQ = ("ftheta_intrinsic", "pose", "vehicle_pose")  # stages.py TRANSFER_AUTO_RDS_HQ
DATE = (1980, 1, 1, 0, 0, 0)
FPS = 30
RUN_ID = re.compile(r"[0-7][0-9a-hjkmnp-tv-z]{25}")
CLIP = re.compile(r"scenario-[A-Za-z0-9_-]{1,64}-[0-9a-f]{12}")  # stages.py SCENARIO_CLIP
PRESET = re.compile(r"[A-Za-z0-9_-]{1,64}")
# A camera whose optical axis is further than this from the rig's forward axis is not a front camera (a convention
# error of the pose)
MAX_AXIS_DEG = 30.0
MAX_JSON_BYTES = 1 << 20
MAX_TRACKS_BYTES = 256 << 20
MAX_TAR_BYTES = 64 << 20
MAX_MEMBER_BYTES = 1 << 20
MAX_JPEG_BYTES = 16 << 20
MAX_FRAMES = 4096
# own_scene.sh gives each frame of start = end the exposure OWN_FRAME_SHUTTER_US before its time, and AlpaSim keeps the
# frames that open at or after the rollout start (Rig.clip_start): so the first frame opens at the default start
FRAME_SHUTTER_US = 30_000
LEAD_US = map_check.OWN_SCENE_START_OFFSET_US + FRAME_SHUTTER_US


class InputError(ValueError):
    """An input of the three runs does not give a scene."""


def _rds():
    """scripts/cosmos3/scenario_rds_hq.py (read_tracks, clip_id, EGO_FRONT_M; the converter calls nothing that loads
    omnidreams_renderer/scene.py)."""
    spec = importlib.util.spec_from_file_location("pai_route_b_rds", HERE / "cosmos3/scenario_rds_hq.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(path: Path, limit: int) -> bytes:
    try:
        with path.open("rb") as f:
            data = f.read(limit + 1)
    except OSError as e:
        raise InputError(f"{path.name}: {e}") from None
    if len(data) > limit:
        raise InputError(f"{path.name}: more than {limit} bytes")
    return data


def _json(path: Path, limit: int = MAX_JSON_BYTES) -> dict:
    try:
        doc = json.loads(_read(path, limit))
    except ValueError as e:
        raise InputError(f"{path.name}: {e}") from None
    if not isinstance(doc, dict):
        raise InputError(f"{path.name}: not a JSON object")
    return doc


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _params(doc: dict) -> dict:
    return doc["params"] if isinstance(doc.get("params"), dict) else {}


# --- The runs -------------------------------------------------------------------------------------------------------
def inputs(auto: dict) -> tuple[str, str, str, str]:
    """The Transfer-Auto run.json -> (WSM run, scenario run, scenario clip, preset): a successful cosmos3-auto run of a
    scenario with the front-wide view (stages.py transfer_auto_run_errors has the same rules)."""
    p = _params(auto)
    if auto.get("status") != "SUCCEEDED" or p.get("mode") != "auto":
        raise InputError(f"the run is {auto.get('status')!r} of mode {p.get('mode')!r}: a successful cosmos3-auto run")
    scn, clip, wsm = (str(p.get(k) or "") for k in ("scenario_run", "scenario_clip", "wsm_run"))
    if not (RUN_ID.fullmatch(scn) and CLIP.fullmatch(clip)):
        raise InputError(
            "the run has no scenario (a Cosmos 3 (Nano Transfer-Auto) run of a PhysicalAI-AV clip): the scene comes "
            "from a route b run"
        )
    if not RUN_ID.fullmatch(wsm):
        raise InputError("the run names no WSM run (wsm_run)")
    if VIEW not in str(p.get("views") or "").split(","):
        raise InputError(f"the run has no {VIEW} view (views {p.get('views')!r})")
    preset = next((x for x in str(p.get("presets") or "").split(",") if x), "")
    if not PRESET.fullmatch(preset):
        raise InputError(f"the run names no preset (presets {p.get('presets')!r})")
    return wsm, scn, clip, preset


def check(auto_dir: Path, wsm_dir: Path) -> dict:
    """The rules of the small files of the Transfer-Auto run and its WSM run. Returns {wsm, scenario, clip, preset,
    times (us), width, height}."""
    auto = _json(auto_dir / "run.json")
    wsm_id, scn, clip, preset = inputs(auto)
    wsm = _json(wsm_dir / "run.json")
    q = _params(wsm)
    if wsm.get("run_id") not in (None, wsm_id) or wsm.get("status") != "SUCCEEDED" or q.get("mode") != "wsm":
        raise InputError(f"wsm/run.json: not the successful cosmos3-wsm run {wsm_id}")
    if (q.get("scenario_run"), q.get("scenario_clip")) != (scn, clip):
        raise InputError(
            f"the WSM run {wsm_id} renders scenario {q.get('scenario_run')} ({q.get('scenario_clip')}), not {scn} "
            f"({clip})"
        )
    tl = _json(wsm_dir / "timeline.json")
    times = tl.get("times_us")
    if (
        tl.get("fps") != FPS
        or not isinstance(tl.get("ref_camera"), str)
        or not isinstance(times, list)
        or len(times) < 2
        or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
        or len(times) > MAX_FRAMES
    ):
        raise InputError(f"timeline.json: {FPS} fps, a ref_camera and increasing times_us (us) are needed")
    samples = _json(auto_dir / "summary.json").get("samples")
    samples = [s for s in samples if isinstance(s, dict)] if isinstance(samples, list) else []
    sample = next((s for s in samples if s.get("preset") == preset), None)
    if sample is None:  # another preset's video is not the one that the record names
        raise InputError(f"summary.json: no sample of preset {preset}, the first preset of the run")
    view = (sample.get("views") or {}).get(CAMERA) if isinstance(sample.get("views"), dict) else None
    if not isinstance(view, dict):
        raise InputError(f"summary.json: no {CAMERA} video of preset {preset}")
    w, h, n = view.get("width"), view.get("height"), view.get("frames")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (w, h, n)) or view.get("fps") != FPS:
        raise InputError(f"summary.json: the {CAMERA} video has no width, height, frames and {FPS} fps")
    if n != len(times):
        raise InputError(
            f"the {CAMERA} video has {n} frames, its WSM run's timeline {len(times)}: each frame needs its time"
        )
    return {"wsm": wsm_id, "scenario": scn, "clip": clip, "preset": preset, "times": times, "width": w, "height": h}


# --- The camera -----------------------------------------------------------------------------------------------------
def _member(tar_path: Path, clip: str, suffix: str) -> np.ndarray:
    """The array of the tar member <clip>.<suffix> (or <suffix>): regular files under the size limits only, read with
    allow_pickle=False."""
    if tar_path.stat().st_size > MAX_TAR_BYTES:
        raise InputError(f"{tar_path.name}: more than {MAX_TAR_BYTES} bytes")
    want = {f"{clip}.{suffix}", suffix}
    try:
        with tarfile.open(tar_path) as t:
            names = []
            for m in t.getmembers():
                names.append(m.name)
                if m.name.rsplit("/", 1)[-1] not in want:
                    continue
                if not m.isfile() or m.size > MAX_MEMBER_BYTES:
                    raise InputError(f"{tar_path.name}: {m.name} is not a regular file under {MAX_MEMBER_BYTES} bytes")
                return np.load(io.BytesIO(t.extractfile(m).read()), allow_pickle=False)
    except (tarfile.TarError, OSError, ValueError) as e:
        raise InputError(f"{tar_path.name}: {type(e).__name__}: {e}") from None
    raise InputError(f"{tar_path.name}: no member {clip}.{suffix} (it has {', '.join(names[:4])}, ...)")


def rescale(intrinsic, width: int, height: int) -> dict:
    """The F-theta camera of an RDS-HQ intrinsic -> the NuRec FTheta parameters of that camera when its source frame is
    resized to width x height. The intrinsic has 14 numbers: the principal point (x, y), the source frame's width and
    height, 6 coefficients of the polynomial from the lowest order, 1 for a backward polynomial, and the linear term
    c, d, e.

    The model: a ray at angle theta from the optical axis meets the frame at principal point + [[c, d], [e, 1]] @ q,
    where q points along the ray's azimuth and its length rho is the pixel distance; the backward polynomial gives
    theta of rho. A resize by fx = width / source width and fy = height / source height takes a pixel centre u to
    (u + 1/2) f - 1/2, and an offset from the principal point to diag(fx, fy) @ offset = fy [[fx / fy, 0], [0, 1]] @
    offset. The linear term keeps its 1, so rho takes fy (the coefficient of rho^n is divided by fy^n), and c and d
    take fx / fy: the x and y scales can differ."""
    k = np.asarray(intrinsic, dtype=np.float64).reshape(-1)
    # The route b WSM camera (hyperion8.json) has the backward polynomial, the scene's reference polynomial. A forward
    # one (its coefficient of theta^n times fy) is refused: max_angle would need its inverse.
    if k.size != 14 or not np.isfinite(k).all() or k[10] != 1 or min(k[2], k[3]) <= 0 or k[11] == k[12] * k[13]:
        raise InputError(
            "the WSM intrinsic is not an F-theta camera of 14 numbers with a backward polynomial (pixel distance to "
            "angle), an image size and an invertible linear term"
        )
    if width <= 0 or height <= 0:
        raise InputError(f"the frames of {width}x{height} have no pixels")
    (cx, cy, src_w, src_h), coeffs, (c, d, e) = k[:4].tolist(), k[4:10].tolist(), k[11:].tolist()
    fx, fy = width / src_w, height / src_h
    centre = [(cx + 0.5) * fx - 0.5, (cy + 0.5) * fy - 0.5]
    linear = [c * fx / fy, d * fx / fy, e]
    to_angle = [a / fy**n for n, a in enumerate(coeffs)]
    # max_angle: the angle at the frame corner (pixel edges) with the longest pixel distance, which is the corner's
    # offset through the inverse of the linear term
    inverse = np.linalg.inv([[linear[0], linear[1]], [linear[2], 1.0]])
    offsets = np.array([[x, y] for x in (-0.5, width - 0.5) for y in (-0.5, height - 0.5)]) - centre
    rho_max = float(np.linalg.norm(offsets @ inverse.T, axis=1).max())
    return {
        "resolution": [width, height],
        "shutter_type": "GLOBAL",
        "principal_point": centre,
        "reference_poly": "PIXELDIST_TO_ANGLE",
        "pixeldist_to_angle_poly": to_angle,
        "angle_to_pixeldist_poly": [],
        "linear_cde": linear,
        "max_angle": float(np.polynomial.polynomial.polyval(rho_max, to_angle)),
        # for the record only: r scales the pixel distances, s stretches x on top of r, w1 is the source width at r
        # (w1 * s = width)
        "rescale": {"r": fy, "w1": src_w * fy, "s": fx / fy},
    }


def sensor_rig(vehicle_pose, pose) -> list[list[float]]:
    """T_sensor_rig (OpenCV camera -> rig FLU) of frame 0 of the WSM run: inv(vehicle_to_world) @ camera_to_world. The
    camera must look within MAX_AXIS_DEG of the rig's forward axis."""
    v, p = (np.asarray(m, dtype=np.float64) for m in (vehicle_pose, pose))
    if v.shape != (4, 4) or p.shape != (4, 4) or not (np.isfinite(v).all() and np.isfinite(p).all()):
        raise InputError("the WSM poses of frame 0 are not 4x4 transforms")
    t = np.linalg.inv(v) @ p
    r = t[:3, :3]
    if not (np.allclose(r.T @ r, np.eye(3), atol=1e-3) and abs(np.linalg.det(r) - 1) < 1e-3):
        raise InputError("the WSM camera pose is not a rigid transform")
    axis = math.degrees(math.acos(max(-1.0, min(1.0, float(r[0, 2])))))
    if axis > MAX_AXIS_DEG:
        raise InputError(
            f"the WSM camera looks {axis:.1f} degrees away from the rig's forward axis: not a front camera"
        )
    return [[float(x) for x in row] for row in t]


# --- The scene ------------------------------------------------------------------------------------------------------
def _jpegs(frames: Path, n: int, size: tuple[int, int]) -> list[bytes]:
    from PIL import Image

    files = sorted(p for p in frames.iterdir() if p.suffix == ".jpg")
    if len(files) != n:
        raise InputError(f"the video gives {len(files)} frames, its WSM run's timeline {n}: each frame needs its time")
    out = []
    for f in files:
        data = _read(f, MAX_JPEG_BYTES)
        with Image.open(io.BytesIO(data)) as im:
            if im.format != "JPEG" or im.size != size:
                raise InputError(
                    f"{f.name}: a {im.format} of {im.size[0]}x{im.size[1]}, not a JPEG of {size[0]}x{size[1]}"
                )
        out.append(data)
    return out


def _metadata(scene_id: str, run: str, preset: str, date: str, digest: str, t0: int, t1: int) -> bytes:
    """metadata.yaml with the keys at column 0 (own_scene.sh reads it by line) and every key of AlpaSim's Metadata."""
    return (
        f"scene_id: {scene_id}\n"
        f"uuid: {uuid.UUID(bytes=hashlib.sha256(digest.encode()).digest()[:16], version=4)}\n"
        f"version_string: route-b-{preset}\n"
        f"training_date: '{date}'\n"
        f"dataset_hash: {digest}\n"
        "is_resumable: false\n"
        "time_range:\n"
        f"  start: {t0}\n"
        f"  end: {t1}\n"
        "sensors:\n"
        "  camera_ids:\n"
        f"  - {CAMERA}\n"
        "  lidar_ids: []\n"
        "logger:\n"
        "  name: pai-route-b\n"
        f"  run_id: {run}\n"
        f"  run_url: cosmos3/{run}\n"
    ).encode()


def build(a: argparse.Namespace) -> tuple[dict, list[tuple[str, str, str]]]:
    """Write the scene to a.out and its record to a.record. Returns the record and the lines to print."""
    rds = _rds()
    c = check(a.auto, a.wsm)
    clip, times, (w, h) = c["clip"], c["times"], (c["width"], c["height"])
    auto = _json(a.auto / "run.json")
    files = {
        "front.mp4": a.video,
        "timeline.json": a.wsm / "timeline.json",
        **{f"{k}.tar": a.wsm / "rds-hq" / k / f"{clip}.tar" for k in RDS_HQ},
        "scenario.json": a.scenario / "input/scenario.json",
        "map.xodr": a.scenario / "input/map.xodr",
        "tracks.json": a.scenario / "preview/tracks.json",
    }
    shas = {}
    for name, path in files.items():
        try:
            with path.open("rb") as f:
                shas[name] = hashlib.file_digest(f, "sha256").hexdigest()
        except OSError as e:
            raise InputError(f"{name}: {e}") from None
    scenario = _json(files["scenario.json"])
    if rds.clip_id(scenario) != clip:
        raise InputError(
            f"scenario.json is of clip {rds.clip_id(scenario)}, the Cosmos 3 (Nano Transfer-Auto) run of {clip}"
        )
    xodr = _read(files["map.xodr"], rds.MAX_MAP_BYTES)
    if _sha(xodr) != str((scenario.get("sha256") or {}).get("xodr")):
        raise InputError("input/map.xodr is not the map of scenario.json (its sha256.xodr)")
    try:
        t_us, ego_name, ents = rds.read_tracks(_json(files["tracks.json"], MAX_TRACKS_BYTES))
    except rds.InputError as e:
        raise InputError(str(e)) from None
    if not (t_us[0] <= times[0] and times[-1] <= t_us[-1]):
        raise InputError(
            f"the tracks run from {t_us[0]} to {t_us[-1]} us, the frames from {times[0]} to {times[-1]} us: the rig "
            "needs a pose at each frame"
        )
    # The scene starts at the last track time at or before LEAD_US ahead of the first frame (or at the scenario's
    # start), and its times then start at 0: the default start of a scene from time 0 (OWN_SCENE_START_OFFSET_US) is
    # then the first frame of the video, with the Ego's own history before it. No reconstruction ties these times.
    i0 = max(bisect.bisect_right(t_us, times[0] - LEAD_US) - 1, 0)
    shift = t_us[i0]
    t_us, times = [t - shift for t in t_us[i0:]], [t - shift for t in times]
    for e in ents.values():
        e["rows"] = e["rows"][i0:]
    cam = rescale(_member(files["ftheta_intrinsic.tar"], clip, f"ftheta_intrinsic.{CAMERA}.npy"), w, h)
    t_sr = sensor_rig(
        _member(files["vehicle_pose.tar"], clip, "000000.vehicle_pose.npy"),
        _member(files["pose.tar"], clip, f"000000.pose.{CAMERA}.npy"),
    )
    jpegs = _jpegs(a.frames, len(times), (w, h))

    ego = ents[ego_name]
    length, width_m, height_m = ego["dims"]
    ahead = rds.EGO_FRONT_M - length / 2  # the box centre ahead of the rig (the WSM rig's placement)
    rig_poses = [
        [
            [math.cos(yaw), -math.sin(yaw), 0.0, x - ahead * math.cos(yaw)],
            [math.sin(yaw), math.cos(yaw), 0.0, y - ahead * math.sin(yaw)],
            [0.0, 0.0, 1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ]
        for x, y, z, yaw, _speed in ego["rows"]
    ]
    uid = f"{CAMERA}@{clip}"
    params = {k: v for k, v in cam.items() if k != "rescale"}
    rig = {
        "world_to_nre": {"matrix": np.eye(4).tolist()},
        "camera_calibrations": {
            uid: {
                "logical_sensor_name": CAMERA,
                "T_sensor_rig": t_sr,
                "camera_model": {"type": "ftheta", "parameters": params},
            }
        },
        "rig_trajectories": [
            {
                "sequence_id": clip,
                "T_rig_world_timestamps_us": t_us,
                "T_rig_worlds": rig_poses,
                # start = end: own_scene.sh gives each frame its exposure (OWN_FRAME_SHUTTER_US)
                "cameras_frame_timestamps_us": {uid: [[t, t] for t in times]},
                "rig_bbox": {
                    "centroid": [ahead, 0.0, height_m / 2],
                    "dim": [length, width_m, height_m],
                    "rot": [0, 0, 0],
                },
            }
        ],
        "T_world_base": np.eye(4).tolist(),  # the map's frame (map_check.add_map's identity)
    }
    actors = sorted(n for n in ents if n != ego_name)
    tracks = {
        clip: {
            "tracks_data": {
                "tracks_id": actors,
                "tracks_label_class": [ents[n]["type"] for n in actors],
                "tracks_flags": ["CONTROLLABLE" for _ in actors],
                "tracks_timestamps_us": [t_us for _ in actors],
                "tracks_poses": [
                    [
                        [x, y, z + ents[n]["dims"][2] / 2, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
                        for x, y, z, yaw, _speed in ents[n]["rows"]
                    ]
                    for n in actors
                ],
            },
            "cuboidtracks_data": {"cuboids_dims": [ents[n]["dims"] for n in actors]},
        }
    }
    digest = _sha("".join(f"{n} {s}\n" for n, s in sorted(shas.items())).encode())
    finished = str(auto.get("finished") or "")[:10]
    date = finished if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", finished) else "unknown"
    run = str(auto.get("run_id") or "")
    if not RUN_ID.fullmatch(run):
        raise InputError("auto/run.json names no run_id")
    scene_id = f"{clip}-{run}"
    meta = _metadata(scene_id, run, c["preset"], date, digest, t_us[0], t_us[-1])
    members = [
        ("metadata.yaml", meta),
        ("rig_trajectories.json", json.dumps(rig, separators=(",", ":")).encode()),
        ("sequence_tracks.json", json.dumps(tracks, separators=(",", ":")).encode()),
        *((f"frames/{CAMERA}/{t}.jpeg", j) for t, j in zip(times, jpegs)),
        ("map.xodr", xodr),
    ]
    traj = rig["rig_trajectories"][0]
    names = [n for n, _ in members if n != "map.xodr"]
    try:
        fails, warns, _lines = map_check.check_scene(
            map_check.scene_of(traj, "the route b scene", names, meta.decode(), rig["T_world_base"]), xodr, None
        )
    except map_check.Unreadable as e:
        raise InputError(f"map.xodr: {e}") from None
    if fails:
        raise InputError("map.xodr: " + "; ".join(f"{r}: {t}" for r, t in fails))
    tmp = a.out.with_name(a.out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for name, data in members:
            scene_edit_usdz.write_aligned(z, name, DATE, data)
    tmp.replace(a.out)
    usdz_sha = _sha(a.out.read_bytes())
    record = {
        "schema": 1,
        "transfer_auto_run": run,
        "preset": c["preset"],
        "wsm_run": c["wsm"],
        "scenario_run": c["scenario"],
        "scenario_clip": clip,
        "scene_id": scene_id,
        # the scene's times are the preview's less time_shift_us (the frames' too)
        "time_shift_us": shift,
        "frames": {"count": len(times), "width": w, "height": h, "first_us": times[0], "last_us": times[-1]},
        "camera": cam,
        "ego": {"name": ego_name, "dims": ego["dims"], "rig_behind_box_centre_m": ahead},
        "actors": actors,
        "inputs": {n: {"sha256": s} for n, s in sorted(shas.items())},
        "cosmos_framework": next(
            (
                x.get("git_sha")
                for x in (auto.get("code") or {}).get("components") or []
                if x.get("name") == "cosmos-framework"
            ),
            None,
        ),
        "map_warnings": [f"{r}: {t}" for r, t in warns],
        "usdz_sha256": usdz_sha,
    }
    a.record.write_text(json.dumps(record, indent=1))
    # params, so that `pai runs list --param` finds the runs of a scenario; the scene's sha256 is that of its
    # scene_usdz input (its download records it)
    lines = [
        ("param", "transfer_auto_preset", c["preset"]),
        ("param", "wsm_run", c["wsm"]),
        ("param", "scenario_run", c["scenario"]),
        ("param", "scenario_clip", clip),
        ("param", "scene_source", "route_b"),
        (
            "note",
            "route_b_scene",
            f"{len(times)} frames {w}x{h} from {times[0]} us (preview time {times[0] + shift} us), "
            f"{len(actors)} actor(s), {scene_id}",
        ),
    ]
    return record, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("run_json", type=Path)
    p = sub.add_parser("check")
    p.add_argument("--auto", type=Path, required=True)
    p.add_argument("--wsm", type=Path, required=True)
    p = sub.add_parser("build")
    for k in ("auto", "wsm", "scenario", "video", "frames", "out", "record"):
        p.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "inputs":
            print(" ".join(inputs(_json(a.run_json))))
        elif a.cmd == "check":
            c = check(a.auto, a.wsm)
            print(f"{len(c['times'])} frames {c['width']}x{c['height']} of preset {c['preset']}")
        else:
            for kind, key, value in build(a)[1]:
                print(f"{kind} {key} {value}")
    except (InputError, map_check.Unreadable) as e:
        print(f"route_b_scene: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
