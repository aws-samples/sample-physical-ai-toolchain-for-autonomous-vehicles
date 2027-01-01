#!/usr/bin/env python3
"""The steps of each AlpaSim rollout as its driver saw them, from its rollout.asl. Standard library, loaded by path,
Python 3.10+. run_alpasim.sh (KEEP_STEPS=1) runs it with the host's own python3, never AlpaSim's venv, after every
container that plugin code can reach was removed. The log is untrusted: a size, a count or a field outside the limits
refuses the rollout (its folder is removed), never the run (docs/design/byo-models.md D2, D3).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The renderer-scene.json camera keys that calibration.json adds as "scene". frames: the camera model of the driver's
# frames (the guardrail proxy re-projects to it). model: the FTheta camera that only the video model saw
# (docs/design/generative-simulation.md D33)
SCENE_CAMERA_KEYS = ("scene_camera", "scene_model", "fitted", "fit", "letterbox", "model", "frames")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RF = _load("_pai_rs_rollout_facts", HERE / "rollout_facts.py")

STEPS_V = 1
INDEX = "index.json"
SUMS = "SHA256SUMS"
# LogEntry fields (logging.proto at ALPASIM_REF)
ENTRIES = {
    "rollout_metadata": 1,
    "driver_request": 4,
    "driver_return": 5,
    "driver_session_request": 10,
    "driver_camera_image": 11,
    "driver_ego_trajectory": 12,
    "egomotion_estimate_error": 16,  # a common.PoseAtTime (FIELDS "PoseAtTime")
    "route_request": 17,
}
# Field numbers by message, as in the protos at the pin (tests/test_rollout_steps.py compares them with a clone)
FIELDS = {
    "RolloutMetadata": {
        "session_metadata": 1,
        "force_gt_duration": 3,
        "transform_ego_coords_rig_to_aabb": 6,
        "ego_rig_recorded_ground_truth_trajectory": 7,
    },
    "SessionMetadata": {
        "session_uuid": 1,
        "n_sim_steps": 4,
        "start_timestamp_us": 5,
        "control_timestep_us": 6,
        "render_start_timestamp_us": 10,
        "scene": 11,
    },
    "SceneInfo": {"source": 4},
    "DataSource": {"clip": 1},
    "ClipDataSource": {"clip_id": 1},
    "DriveRequest": {"time_now_us": 3, "time_query_us": 4},
    "DriveResponse": {"trajectory": 2},
    "DriveSessionRequest": {"rollout_spec": 5},
    "RolloutSpec": {"vehicle": 1},
    "VehicleDefinition": {"available_cameras": 3},
    "AvailableCamera": {"intrinsics": 1, "rig_to_camera": 2, "logical_id": 3},
    "CameraSpec": {
        "ftheta_param": 2,
        "opencv_pinhole_param": 3,
        "opencv_fisheye_param": 4,
        "logical_id": 5,
        "resolution_h": 7,
        "resolution_w": 8,
        "shutter_type": 9,
        "bivariate_windshield_model_param": 10,
    },
    "FthetaCameraParam": {
        "principal_point_x": 1,
        "principal_point_y": 2,
        "reference_poly": 3,
        "pixeldist_to_angle_poly": 4,
        "angle_to_pixeldist_poly": 5,
        "max_angle": 6,
        "linear_cde": 7,
    },
    "LinearCde": {"linear_c": 1, "linear_d": 2, "linear_e": 3},
    "OpenCVPinholeCameraParam": {
        "principal_point_x": 1,
        "principal_point_y": 2,
        "focal_length_x": 3,
        "focal_length_y": 4,
        "radial_coeffs": 5,
        "tangential_coeffs": 6,
        "thin_prism_coeffs": 7,
    },
    "OpenCVFisheyeCameraParam": {
        "principal_point_x": 1,
        "principal_point_y": 2,
        "focal_length_x": 3,
        "focal_length_y": 4,
        "radial_coeffs": 5,
        "max_angle": 6,
    },
    "BivariateWindshieldModelParameters": {
        "reference_poly": 1,
        "horizontal_poly": 2,
        "vertical_poly": 3,
        "horizontal_poly_inverse": 4,
        "vertical_poly_inverse": 5,
    },
    "RolloutCameraImage": {"camera_image": 3},
    "CameraImage": {"frame_start_us": 2, "frame_end_us": 3, "image_bytes": 4, "logical_id": 5},
    "RolloutEgoTrajectory": {"trajectory": 3, "dynamic_states": 5},
    "DynamicState": {"angular_velocity": 1, "linear_velocity": 2, "linear_acceleration": 3, "angular_acceleration": 4},
    "RouteRequest": {"route": 3},
    "Route": {"waypoints": 1, "timestamp_us": 2},
    "Trajectory": {"poses": 1},
    "PoseAtTime": {"pose": 1, "timestamp_us": 2},
}
_F = FIELDS
# CameraSpec's oneof camera_param, and the words of its enums
MODELS = {"ftheta_param": "ftheta", "opencv_pinhole_param": "opencv_pinhole", "opencv_fisheye_param": "opencv_fisheye"}
SHUTTERS = (
    "UNKNOWN",
    "ROLLING_TOP_TO_BOTTOM",
    "ROLLING_LEFT_TO_RIGHT",
    "ROLLING_BOTTOM_TO_TOP",
    "ROLLING_RIGHT_TO_LEFT",
    "GLOBAL",
)
POLYS = ("UNKNOWN", "PIXELDIST_TO_ANGLE", "ANGLE_TO_PIXELDIST")
WINDSHIELD_POLYS = ("FORWARD", "BACKWARD")
# The pose frames, as calibration.json names them. Without an egomotion error model the estimated and the true frames
# are the same (AlpaSim's CONTRIBUTING.md at ALPASIM_REF).
FRAMES = {
    "ego": "local_to_rig_estimated",
    "logged": "local_to_rig",
    "plan": "local_to_rig_estimated",
    "route": "rig_estimated",
    "rig_to_camera": "AvailableCamera.rig_to_camera",
}
IDENTITY_TOL = 1e-6  # an egomotion error within this of the identity, in each value of its pose, is no error
IMAGE_TYPES = ((b"\xff\xd8\xff", "jpg"), (b"\x89PNG\r\n\x1a\n", "png"))
CAMERA_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # a camera's logical_id: also a folder name
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")  # a reason stays one line
# Limits of one rollout and of a run
MAX_STEPS = 20_000
MAX_FRAMES = 100_000
MAX_FRAME_BYTES = 32 * 1024**2
MAX_CAMERAS = 32
MAX_POSES = 1_000_000  # ego poses, plan poses and route points of one rollout
MAX_VALUES = 64  # the doubles of one camera parameter list
MAX_ROLLOUTS = 4096
MAX_TOTAL_BYTES = 64 * 1024**3  # every frame of a run: a rollout that would pass it is refused


class Refused(ValueError):
    """A rollout whose log breaks a rule or a limit. The text is one line."""


# --- the decoder (rollout_facts.py fields) ----------------------------------------------------------------------
def _f(fs: list, msg: str, name: str, kind: type, default=None):
    return RF._one(fs, _F[msg][name], kind, default)


def _sub(fs: list, msg: str, name: str) -> list:
    """The fields of the sub-message msg.name ([] when it is not there)."""
    return RF.fields(_f(fs, msg, name, bytes, b""))


def _many(fs: list, msg: str, name: str) -> list:
    return RF._many(fs, _F[msg][name])


def _text(fs: list, msg: str, name: str) -> str:
    try:
        return _f(fs, msg, name, bytes, b"").decode("utf-8")
    except UnicodeDecodeError:
        raise Refused(f"{msg}.{name} is not UTF-8") from None


def _scene_id(sm: list) -> str:
    """The clip ID of a log's SessionMetadata: scene.source.clip.clip_id ("" without one)."""
    clip = _sub(_sub(_sub(sm, "SessionMetadata", "scene"), "SceneInfo", "source"), "DataSource", "clip")
    return _text(clip, "ClipDataSource", "clip_id")


def _int(fs: list, msg: str, name: str, default: int | None = 0) -> int | None:
    v = _f(fs, msg, name, int, default)
    if v is not None and v > RF.MAX_US:
        raise Refused(f"{msg}.{name} out of range")
    return v


def warmup(session: dict, time_query_us: int) -> bool | None:
    """Whether a step is in AlpaSim's warm-up on the logged path, where the runtime drops the driver's plan
    (force_gt_period of unbound_rollout.py at ALPASIM_REF). None, never False, when the log lacks a value: protobuf
    does not write a 0."""
    start, duration = session.get("render_start_timestamp_us"), session.get("force_gt_duration_us")
    if start is None or duration is None:
        return None
    return start <= time_query_us <= start + duration


def egomotion_error(body) -> bool | None:
    """Whether one egomotion_estimate_error entry (the error of the estimated rig pose) is not the identity. None (not
    readable) for a malformed message, a value that is not finite, or a quaternion of zeros."""
    try:
        x, y, z, qw, qx, qy, qz = _pose(_f(RF.fields(body), "PoseAtTime", "pose", bytes, b""))
    except (TypeError, ValueError):  # Refused is a ValueError
        return None
    if not any((qw, qx, qy, qz)):
        return None
    return any(abs(v) > IDENTITY_TOL for v in (x, y, z, qx, qy, qz, abs(qw) - 1.0))


def error_model(seen: set) -> bool | None:
    return True if True in seen else None if None in seen else False


def _double(v: int) -> float:
    """A double from a fixed64 field (rollout_facts.fields reads it as an int)."""
    if not 0 <= v < 1 << 64:
        raise Refused("a double field that is no fixed64")
    return struct.unpack("<d", v.to_bytes(8, "little"))[0]


def _doubles(fs: list, msg: str, name: str) -> list:
    """A repeated double: packed (one bytes value) or not (one fixed64 value each); finite values only."""
    out: list = []
    for n, x in fs:
        if n != _F[msg][name]:
            continue
        if isinstance(x, bytes):
            if len(x) % 8:
                raise Refused(f"{msg}.{name}: a packed double list of {len(x)} bytes")
            out += struct.unpack(f"<{len(x) // 8}d", x)
        elif isinstance(x, int):
            out.append(_double(x))
        else:
            raise Refused(f"{msg}.{name} of another type")
        if len(out) > MAX_VALUES:
            raise Refused(f"{msg}.{name}: more than {MAX_VALUES} values")
    return [_finite(v, f"{msg}.{name}") for v in out]


def _one_double(fs: list, msg: str, name: str) -> float:
    v = _f(fs, msg, name, int, None)
    return 0.0 if v is None else _finite(_double(v), f"{msg}.{name}")


def _finite(v: float, where: str) -> float:
    if not math.isfinite(v):
        raise Refused(f"{where} is not finite")
    return v


def _enum(fs: list, msg: str, name: str, words: tuple) -> str:
    v = _f(fs, msg, name, int, 0)
    return words[v] if 0 <= v < len(words) else "UNKNOWN"


def _pose(b: bytes) -> list:
    return [_finite(v, "Pose") for v in RF._pose(b)]


def _vec3(b: bytes) -> list:
    fs = RF.fields(b)
    return [RF._one(fs, RF._F["Vec3"][k], float, 0.0) for k in "xyz"]


def _route(blobs: list) -> list:
    """The waypoints of a Route. AlpaSim pads a short route with NaN waypoints (RouteGenerator.prepare_for_policy at
    ALPASIM_REF): each is None. Any other non-finite value, also a real waypoint after the padding, refuses."""
    out: list = []
    for b in blobs:
        p = _vec3(b)
        if all(math.isnan(v) for v in p):
            out.append(None)
        elif out and out[-1] is None:
            raise Refused("Route.waypoints is not finite")
        else:
            out.append([_finite(v, "Route.waypoints") for v in p])
    return out


def _trajectory(b: bytes, limit: int) -> list:
    """[{timestamp_us, pose}] of a common.Trajectory."""
    out = []
    for p in _many(RF.fields(b), "Trajectory", "poses"):
        pt = RF.fields(p)
        out.append(
            {
                "timestamp_us": _int(pt, "PoseAtTime", "timestamp_us"),
                "pose": _pose(_f(pt, "PoseAtTime", "pose", bytes, b"")),
            }
        )
        if len(out) > limit:
            raise Refused(f"more than {limit} poses in one trajectory")
    return out


def _camera_model(spec: list) -> dict:
    """The camera model of a CameraSpec, with its windshield model, resolution and shutter."""
    out: dict = {"model": None}
    # The oneof: the member that comes last in the message wins, as in protobuf (not the order of MODELS)
    members = {_F["CameraSpec"][f]: f for f in MODELS}
    last = next((members[n] for n, _ in reversed(spec) if n in members), None)
    for field, word in MODELS.items():
        b = _f(spec, "CameraSpec", field, bytes, None) if field == last else None
        if b is None:
            continue
        msg = {
            "ftheta_param": "FthetaCameraParam",
            "opencv_pinhole_param": "OpenCVPinholeCameraParam",
            "opencv_fisheye_param": "OpenCVFisheyeCameraParam",
        }[field]
        fs = RF.fields(b)
        params: dict = {}
        for name in _F[msg]:
            if name == "reference_poly":
                params[name] = _enum(fs, msg, name, POLYS)
            elif name == "linear_cde":
                cde = _sub(fs, msg, name)
                params[name] = {k: _one_double(cde, "LinearCde", k) for k in _F["LinearCde"]}
            elif name.endswith(("_poly", "_coeffs")):
                params[name] = _doubles(fs, msg, name)
            else:
                params[name] = _one_double(fs, msg, name)
        out = {"model": word, "params": params}
    ws = _f(spec, "CameraSpec", "bivariate_windshield_model_param", bytes, None)
    if ws is not None:
        fs, msg = RF.fields(ws), "BivariateWindshieldModelParameters"
        out["windshield"] = {
            name: _enum(fs, msg, name, WINDSHIELD_POLYS) if name == "reference_poly" else _doubles(fs, msg, name)
            for name in _F[msg]
        }
    out["resolution_w"] = _f(spec, "CameraSpec", "resolution_w", int, 0)
    out["resolution_h"] = _f(spec, "CameraSpec", "resolution_h", int, 0)
    out["shutter"] = _enum(spec, "CameraSpec", "shutter_type", SHUTTERS)
    return out


def _cameras(fs: list) -> list:
    """The rig's cameras of a DriveSessionRequest."""
    vehicle = _sub(_sub(fs, "DriveSessionRequest", "rollout_spec"), "RolloutSpec", "vehicle")
    out = []
    for b in _many(vehicle, "VehicleDefinition", "available_cameras"):
        cam = RF.fields(b)
        name = _text(cam, "AvailableCamera", "logical_id")
        if not CAMERA_RE.fullmatch(name):
            raise Refused(f"a camera logical_id {name[:40]!r} that is no folder name")
        out.append(
            {
                "camera": name,
                "rig_to_camera": _pose(_f(cam, "AvailableCamera", "rig_to_camera", bytes, b"")),
                **_camera_model(_sub(cam, "AvailableCamera", "intrinsics")),
            }
        )
        if len(out) > MAX_CAMERAS:
            raise Refused(f"more than {MAX_CAMERAS} cameras")
    return out


# --- one rollout ---------------------------------------------------------------------------------------------------
class _Rollout:
    """The steps, the ego poses, the cameras and the frames of one log, written to dest as they are read."""

    def __init__(self, dest: Path, budget: list, scene: dict | None = None):
        self.dest, self.budget = dest, budget  # budget: [bytes left for the frames of the run]
        self.scene = scene  # scene_camera() of a converted scene, or None
        self.session: dict = {}
        self.rig_to_box = None
        self.cameras: list = []
        self.steps: list = []
        self.pending: list = []  # the frames since the step before
        self.route = None
        self.ego: dict = {}
        self.logged: list = []
        self.frames = self.skipped = self.duplicate = self.poses = self.bytes = self.nonfinite_dynamic = 0
        self.files: dict = {}  # (camera, frame_start_us) -> the file of its first frame
        self.errors: set = set()  # egomotion_error() of each egomotion_estimate_error entry

    def entry(self, num: int, fs: list) -> None:
        if num == ENTRIES["rollout_metadata"]:
            sm = _sub(fs, "RolloutMetadata", "session_metadata")
            self.session = {
                "session_uuid": _text(sm, "SessionMetadata", "session_uuid"),
                "scene_id": _scene_id(sm),
                "n_sim_steps": _f(sm, "SessionMetadata", "n_sim_steps", int, 0),
                "start_timestamp_us": _int(sm, "SessionMetadata", "start_timestamp_us"),
                "control_timestep_us": _int(sm, "SessionMetadata", "control_timestep_us"),
                # for warmup(): None when not in the log
                "render_start_timestamp_us": _int(sm, "SessionMetadata", "render_start_timestamp_us", None),
                "force_gt_duration_us": _int(fs, "RolloutMetadata", "force_gt_duration", None),
            }
            box = _f(fs, "RolloutMetadata", "transform_ego_coords_rig_to_aabb", bytes, None)
            self.rig_to_box = _pose(box) if box is not None else None
            gt = _f(fs, "RolloutMetadata", "ego_rig_recorded_ground_truth_trajectory", bytes, b"")
            self.logged = sorted(_trajectory(gt, MAX_POSES), key=lambda p: p["timestamp_us"])
            self.count(len(self.logged))
        elif num == ENTRIES["driver_session_request"]:
            self.cameras = _cameras(fs)
        elif num == ENTRIES["driver_camera_image"]:
            self.frame(_sub(fs, "RolloutCameraImage", "camera_image"))
        elif num == ENTRIES["driver_ego_trajectory"]:
            traj = _trajectory(_f(fs, "RolloutEgoTrajectory", "trajectory", bytes, b""), MAX_POSES)
            dyn = _many(fs, "RolloutEgoTrajectory", "dynamic_states")
            for i, p in enumerate(traj):  # dynamic_states are 1:1 with the poses (egodriver.proto)
                d = self.dynamic(dyn[i]) if i < len(dyn) else None
                self.ego[p["timestamp_us"]] = {**p, "dynamic": d}
            self.count(len(traj))
        elif num == ENTRIES["route_request"]:
            r = _sub(fs, "RouteRequest", "route")
            pts = _route(_many(r, "Route", "waypoints"))
            self.route = {"timestamp_us": _int(r, "Route", "timestamp_us"), "waypoints": pts}
            self.count(len(pts))
        elif num == ENTRIES["driver_request"]:
            if len(self.steps) >= MAX_STEPS:
                raise Refused(f"more than {MAX_STEPS} steps")
            self.steps.append(
                {
                    "step": len(self.steps),
                    "time_now_us": _int(fs, "DriveRequest", "time_now_us"),
                    "time_query_us": _int(fs, "DriveRequest", "time_query_us"),
                    "warmup": None,  # finish(): the metadata can come after a step
                    "frames": self.pending,
                    "route": self.route,
                    "plan": None,
                }
            )
            self.pending = []
        elif num == ENTRIES["driver_return"] and self.steps:
            plan = _trajectory(_f(fs, "DriveResponse", "trajectory", bytes, b""), MAX_POSES)
            self.steps[-1]["plan"] = plan
            self.count(len(plan))

    def dynamic(self, b: bytes) -> dict | None:
        """The DynamicState of one ego pose, or None when a value is not finite: the pose stays valid, and a trainer
        reads the null as a state that the log does not give."""
        d = {k: _vec3(_f(RF.fields(b), "DynamicState", k, bytes, b"")) for k in _F["DynamicState"]}
        if all(math.isfinite(v) for vec in d.values() for v in vec):
            return d
        self.nonfinite_dynamic += 1
        return None

    def count(self, n: int) -> None:
        self.poses += n
        if self.poses > MAX_POSES:
            raise Refused(f"more than {MAX_POSES} poses and route points")

    def frame(self, fs: list) -> None:
        camera = _text(fs, "CameraImage", "logical_id")
        if not CAMERA_RE.fullmatch(camera):
            raise Refused(f"a frame of camera {camera[:40]!r}, which is no folder name")
        start, end = _int(fs, "CameraImage", "frame_start_us"), _int(fs, "CameraImage", "frame_end_us")
        data = _f(fs, "CameraImage", "image_bytes", bytes, b"")
        ext = next((e for magic, e in IMAGE_TYPES if data.startswith(magic)), None)
        if ext is None or len(data) > MAX_FRAME_BYTES:
            self.skipped += 1  # not JPEG or PNG, or too large: the step names no file
            return
        # One file per camera and frame_start_us: the step of a second frame at that time names the first file
        name = self.files.get((camera, start))
        if name is None:
            if self.frames >= MAX_FRAMES:
                raise Refused(f"more than {MAX_FRAMES} frames")
            if len(data) > self.budget[0]:
                raise Refused(f"the frames of the run would pass {MAX_TOTAL_BYTES} bytes")
            self.budget[0] -= len(data)
            self.bytes += len(data)
            p = self.dest / "frames" / camera
            p.mkdir(parents=True, exist_ok=True)
            (p / f"{start}.{ext}").write_bytes(data)
            name = self.files[(camera, start)] = f"frames/{camera}/{start}.{ext}"
            self.frames += 1
        else:
            self.duplicate += 1
        self.pending.append({"camera": camera, "frame_start_us": start, "frame_end_us": end, "file": name})

    def finish(self) -> dict:
        """Write the rollout's files and return its index entry."""
        if not self.steps:
            raise Refused("no driver step in the log")
        for s in self.steps:
            s["warmup"] = warmup(self.session, s["time_query_us"])
        _lines(self.dest / "steps.jsonl", self.steps)
        _lines(self.dest / "ego.jsonl", [self.ego[t] for t in sorted(self.ego)])
        _lines(self.dest / "logged.jsonl", self.logged)
        model = error_model(self.errors)
        cal = {
            "v": STEPS_V,
            "session": {**self.session, "egomotion_error_model": model},
            "rig_to_box": self.rig_to_box,
            "frames": FRAMES,
            "cameras": [
                {**c, "scene": self.scene["scene"]} if self.scene and c["camera"] == self.scene["as"] else c
                for c in self.cameras
            ],
        }
        (self.dest / "calibration.json").write_text(json.dumps(cal, indent=1) + "\n", encoding="utf-8")
        sums = "".join(
            f"{_sha_file(p)}  {p.relative_to(self.dest).as_posix()}\n"
            for p in sorted(x for x in self.dest.rglob("*") if x.is_file())
        )
        (self.dest / SUMS).write_text(sums, encoding="utf-8")
        return {
            "steps": len(self.steps),
            "frames": self.frames,
            "frames_skipped": self.skipped,
            "frames_duplicate": self.duplicate,
            "ego_poses": len(self.ego),
            "nonfinite_dynamic": self.nonfinite_dynamic,
            "logged_poses": len(self.logged),
            "cameras": len(self.cameras),
            "egomotion_error_model": model,
            "sha256": hashlib.sha256(sums.encode("utf-8")).hexdigest(),
        }


def _lines(path: Path, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scene_camera(path: Path) -> dict:
    """The camera of renderer-scene.json, the runner's own record of its converter. ValueError when it does not read."""
    try:
        cam = json.loads(path.read_text(encoding="utf-8"))["camera"]
        out = {"as": str(cam["as"]), "scene": {k: cam[k] for k in SCENE_CAMERA_KEYS}}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path.name}: not a record of the scene converter ({type(e).__name__})") from None
    return out


def read_rollout(asl: Path, dest: Path, budget: list, scene: dict | None = None) -> dict:
    """Write the steps of one rollout.asl to dest (a new folder) and return its index entry. Refused, with dest
    removed and its frames given back to the budget, on a log that breaks a rule or a limit."""
    size = asl.stat().st_size
    if size > RF.MAX_ASL_BYTES:
        raise Refused(f"{RF.ASL} larger than {RF.MAX_ASL_BYTES} bytes")
    dest.mkdir(parents=True)
    ro = _Rollout(dest, budget, scene)
    wanted = set(ENTRIES.values())
    try:
        with open(asl, "rb") as f:
            while True:
                head = f.read(4)
                n = int.from_bytes(head, "big") if len(head) == 4 else -1
                start = f.tell()
                if n < 0 or start + n > size:
                    break
                peek = f.read(min(n, 10))
                if not peek or RF._varint(peek, 0)[0] >> 3 not in wanted:
                    f.seek(start + n)
                    continue
                if n > RF.MAX_ENTRY_BYTES:
                    raise Refused(f"an entry larger than {RF.MAX_ENTRY_BYTES} bytes")
                for num, body in RF.fields(peek + f.read(n - len(peek))):
                    if num == ENTRIES["egomotion_estimate_error"]:
                        ro.errors.add(egomotion_error(body))  # one that cannot be read is null, never a refusal
                    elif num in wanted and isinstance(body, bytes):
                        ro.entry(num, RF.fields(body))
        return ro.finish()
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        budget[0] += ro.bytes  # the limit is on the frames that the run keeps
        raise


def extract(rollouts: Path, out: Path, scene: dict | None = None) -> dict:
    """index.json of out (a new folder): the steps of each rollout under rollouts, by the checked IDs of its folders,
    never through a link."""
    out.mkdir(parents=True)
    budget = [MAX_TOTAL_BYTES]
    index: dict = {"v": STEPS_V, "rollouts": [], "refused": []}
    pairs = []
    if rollouts.is_dir() and not rollouts.is_symlink():
        for c in sorted(rollouts.iterdir()):
            if not c.is_dir() or c.is_symlink() or not RF.ID_RE.fullmatch(c.name) or c.name in (".", ".."):
                continue
            for r in sorted(c.iterdir()):
                if r.is_dir() and not r.is_symlink() and RF.ID_RE.fullmatch(r.name) and r.name not in (".", ".."):
                    pairs.append((c.name, r.name))
    for clip, rid in pairs[:MAX_ROLLOUTS]:
        ids = {"clipgt_id": clip, "rollout_id": rid}  # our field name; the folder name is AlpaSim's scene_key
        p = RF.asl_path(rollouts, clip, rid)
        if p is None:
            index["refused"].append({**ids, "why": f"no {RF.ASL}"})
            continue
        try:
            index["rollouts"].append({**ids, **read_rollout(p, out / clip / rid, budget, scene)})
        except (OSError, ValueError) as e:  # Refused, and a malformed protobuf of rollout_facts.fields
            index["refused"].append({**ids, "why": _CTRL.sub(" ", str(e))[:160] or type(e).__name__})
    for clip, rid in pairs[MAX_ROLLOUTS:]:
        index["refused"].append({"clipgt_id": clip, "rollout_id": rid, "why": f"over {MAX_ROLLOUTS} rollouts"})
    (out / INDEX).write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return index


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3):
        print("usage: rollout_steps.py <rollouts dir> <out dir> [<renderer-scene.json>]", file=sys.stderr)
        return 2
    try:
        scene = scene_camera(Path(args[2])) if len(args) == 3 else None
    except ValueError as e:
        print(f"rollout steps: {e}", file=sys.stderr)
        return 1
    try:
        index = extract(Path(args[0]), Path(args[1]), scene)
    except OSError as e:
        print(f"rollout steps: cannot write {args[1]} ({type(e).__name__})", file=sys.stderr)
        return 1
    ok = index["rollouts"]
    print(
        f"rollout steps: {len(ok)} rollout(s), {sum(r['steps'] for r in ok)} step(s), "
        f"{sum(r['frames'] for r in ok)} frame(s); {len(index['refused'])} refused"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
