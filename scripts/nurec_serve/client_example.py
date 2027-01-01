#!/usr/bin/env python3
"""client_example.py: render one camera of a scene along its recorded rig path through the NuRec render service
(`pai launch nurec-serve`; docs/nurec-alpasim-extras.md §19, docs/design/byo-models.md D15).

It runs on the operator's computer, after the SSM port forward of the service is open, in a venv of the hash lock
scripts/nurec_serve/requirements.txt (grpcio, grpcio-tools and protobuf of pins/pip/nurec-serve-client):

  1. The stubs: grpcio-tools compiles common.proto and sensorsim.proto of AlpaSim at ALPASIM_REF (pins/pins.toml),
     read with `git show` from a local AlpaSim clone that has that commit, into a temporary folder.
  2. The scene: the scene_id and scene_url of a row of scenes in the run's serve.json. Each request about the scene
     carries both as gRPC metadata (x-nre-scene-url, x-nre-scene-id): the renderer loads the scene on its first
     request. Then the camera and the recorded rig path: get_available_cameras and get_available_trajectories of
     SensorsimService.
  3. Each frame: the camera pose at the start and at the end of the exposure (a rolling shutter reads the rows of the
     image between them), from the rig pose at those times and the camera's rig_to_camera, as AlpaSim's runtime makes
     them (sensorsim_service.py construct_rgb_render_request at the pin); then render_rgb and one image file.

The two steps that a client computes itself are in camera_pose() and frame_poses():
  - Poses are rigid transforms "A to B" (common.proto Pose: the position of B in A, and its rotation; quaternions in
    the order w, x, y, z). A rig pose of the recorded path is local to rig: the rig in the scene's local frame. The
    camera's rig_to_camera is the camera in the rig frame. The camera pose that render_rgb takes is local to camera:
    rig pose ∘ rig_to_camera (the rotation of the rig applied to the camera's position, then added to the rig's).
  - The rig frame is x forward, y left, z up, with its origin at the rear axle on the ground (AlpaSim's
    CONTRIBUTING.md). The camera frame of an NCore scene is the optical frame: z along the optical axis, x right and
    y down in the image, right-handed. A front camera's +z thus points along the rig's +x; the example prints that
    direction for the chosen camera.
  - A moving rig is at another pose at the end of a frame's exposure than at its start: send both, at the frame's
    own times, never one pose twice.
Positions are in the scene's local frame, in the scene's units (metres for a scene at car scale; a scene that was
scaled before its reconstruction takes poses in its scaled units). Times are µs of the scene's clock.

  python3 scripts/nurec_serve/client_example.py --alpasim <AlpaSim clone> --out <folder> --scene <scene id>
      [--scene-url /mnt/nre-data/<i>/scene.usdz] [--camera <logical id>] [--frames 20] [--every-us 100000]
      [--shutter-us 30000] [--port 50051]

Standard library for the pose math (tests import it without grpc); grpc only in main().
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT = 50051  # stacks/sfn_runner/stages.py NUREC_SERVE_PORT (tests/test_nurec_serve.py compares them)
PROTOS = ("common", "sensorsim")  # src/grpc/alpasim_grpc/v0/<name>.proto of AlpaSim
MAX_MESSAGE = 64 * 1024 * 1024  # one PNG of a large camera is above gRPC's default limit of 4 MiB
# The headers of AlpaSim's src/utils/alpasim_utils/scene_artifact_headers.py (tests compare them). NuRec registers a
# scene on demand: it loads a scene on its first request and lists no scene before
SCENE_URL_HEADER, SCENE_ID_HEADER = "x-nre-scene-url", "x-nre-scene-id"
SCENE_URL = "/mnt/nre-data/1/scene.usdz"  # scene_url of the first row of scenes in serve.json (run_nurec_serve.sh)
OPTICAL_AXIS = (0.0, 0.0, 1.0)  # +z of the camera frame
# The service's answer names the frames' folder: such a name cannot write outside --out
CAMERA_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")


# --- Pose math (common.proto Pose: vec, then quat w x y z) ------------------------------------------------------------
def q_mul(a: tuple, b: tuple) -> tuple:
    """The Hamilton product a * b of two quaternions (w, x, y, z): first b, then a."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def q_norm(q: tuple) -> tuple:
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-9:
        raise ValueError("a zero quaternion")
    return tuple(c / n for c in q)


def rotate(q: tuple, v: tuple) -> tuple:
    """v rotated by the unit quaternion q (q v q*)."""
    w, x, y, z = q_mul(q_mul(q, (0.0, *v)), (q[0], -q[1], -q[2], -q[3]))
    return (x, y, z)


def compose(a: tuple, b: tuple) -> tuple:
    """a ∘ b of two poses (position, quaternion): A to B, then B to C gives A to C (Pose.compose of AlpaSim's
    utils_rs: position a.p + a.q b.p, rotation a.q b.q)."""
    (ap, aq), (bp, bq) = a, b
    r = rotate(aq, bp)
    return (tuple(p + d for p, d in zip(ap, r)), q_norm(q_mul(aq, bq)))


def slerp(q0: tuple, q1: tuple, t: float) -> tuple:
    """The spherical interpolation of two unit quaternions, on the short arc."""
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0:
        q1, dot = tuple(-c for c in q1), -dot
    if dot > 0.9995:
        return q_norm(tuple(a + t * (b - a) for a, b in zip(q0, q1)))
    theta = math.acos(min(1.0, dot))
    s0, s1 = math.sin((1 - t) * theta) / math.sin(theta), math.sin(t * theta) / math.sin(theta)
    return q_norm(tuple(s0 * a + s1 * b for a, b in zip(q0, q1)))


def interpolate(path: list[tuple[int, tuple]], t_us: int) -> tuple:
    """The rig pose at t_us on a recorded path [(timestamp_us, pose)] in time order: positions linear, rotations
    spherical, as AlpaSim's Trajectory.interpolate_pose. ValueError outside the path."""
    if not path or not path[0][0] <= t_us <= path[-1][0]:
        raise ValueError(f"{t_us} µs is outside the recorded path")
    for (t0, (p0, q0)), (t1, (p1, q1)) in zip(path, path[1:]):
        if t0 <= t_us <= t1:
            a = 0.0 if t1 == t0 else (t_us - t0) / (t1 - t0)
            return (tuple(x + a * (y - x) for x, y in zip(p0, p1)), slerp(q0, q1, a))
    return path[-1][1]


def camera_pose(rig_pose: tuple, rig_to_camera: tuple) -> tuple:
    """local to camera = local to rig ∘ rig to camera: the camera pose of render_rgb's sensor_pose."""
    return compose(rig_pose, rig_to_camera)


def frame_poses(path: list, rig_to_camera: tuple, start_us: int, end_us: int) -> tuple:
    """The camera poses at the start and at the end of one frame's exposure (a rolling shutter: two poses of a moving
    rig, each at its own time)."""
    return camera_pose(interpolate(path, start_us), rig_to_camera), camera_pose(
        interpolate(path, end_us), rig_to_camera
    )


def frame_times(first_us: int, last_us: int, frames: int, every_us: int, shutter_us: int) -> list[tuple[int, int]]:
    """(frame_start_us, frame_end_us) of up to `frames` frames, every `every_us` from the path's first pose, each frame
    fully inside the path."""
    out, t = [], first_us
    while len(out) < frames and t + shutter_us <= last_us:
        out.append((t, t + shutter_us))
        t += every_us
    return out


def camera_dir(out: Path, logical_id: str) -> Path:
    """The folder of a camera's frames under `out`. ValueError for a name that is not CAMERA_NAME."""
    if not isinstance(logical_id, str) or not CAMERA_NAME.fullmatch(logical_id):
        raise ValueError(f"camera {logical_id!r}: not a name of letters, digits and ._- (not starting with .)")
    return out / logical_id


# --- gRPC (only here: the math above runs without it) -----------------------------------------------------------------
def alpasim_ref() -> str:
    """ALPASIM_REF of pins/pins.toml (stacks/pins.py, by path)."""
    spec = importlib.util.spec_from_file_location("_pai_pins", ROOT / "stacks" / "pins.py")
    pins = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pins)
    return pins.value("ALPASIM_REF")


def make_stubs(alpasim: Path, ref: str, out: Path) -> None:
    """The protos of AlpaSim at `ref` (git show; the clone's checkout does not matter) compiled into `out`."""
    from grpc_tools import protoc  # the venv of the hash lock

    v0 = out / "alpasim_grpc" / "v0"
    v0.mkdir(parents=True)
    for name in PROTOS:
        src = f"{ref}:src/grpc/alpasim_grpc/v0/{name}.proto"
        p = subprocess.run(["git", "-C", str(alpasim), "show", src], capture_output=True, check=False)
        if p.returncode:
            raise SystemExit(f"ERROR: git show {src} in {alpasim}: {p.stderr.decode(errors='replace').strip()}")
        (v0 / f"{name}.proto").write_bytes(p.stdout)
    files = [f"alpasim_grpc/v0/{n}.proto" for n in PROTOS]
    if protoc.main(["protoc", f"-I{out}", f"--python_out={out}", f"--grpc_python_out={out}", *files]):
        raise SystemExit("ERROR: grpc_tools.protoc could not compile the protos (above)")


def pose_of(msg) -> tuple:
    return ((msg.vec.x, msg.vec.y, msg.vec.z), q_norm((msg.quat.w, msg.quat.x, msg.quat.y, msg.quat.z)))


def to_msg(common, pose: tuple):
    (x, y, z), (w, qx, qy, qz) = pose
    return common.Pose(vec=common.Vec3(x=x, y=y, z=z), quat=common.Quat(w=w, x=qx, y=qy, z=qz))


def positive(text: str) -> int:
    """An argparse type: an integer above 0. A frame step of 0 writes one file again and again, a negative one leaves
    the recorded path, and a shutter of 0 is a frame whose end is not after its start."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n} is not above 0")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpasim", type=Path, required=True, help="a local AlpaSim clone that has ALPASIM_REF")
    ap.add_argument("--out", type=Path, required=True, help="the folder for the images and poses.jsonl")
    ap.add_argument("--port", type=positive, default=PORT, help="the local port of the port forward")
    ap.add_argument("--scene", required=True, help="scene_id of a row of scenes in the run's serve.json")
    ap.add_argument("--scene-url", default=SCENE_URL, help=f"scene_url of that row (default: {SCENE_URL})")
    ap.add_argument("--camera", help="a camera logical ID of the scene (default: the first)")
    ap.add_argument("--frames", type=positive, default=20)
    ap.add_argument("--every-us", type=positive, default=100_000, help="µs between frame starts")
    ap.add_argument("--shutter-us", type=positive, default=30_000, help="µs of each frame's exposure")
    a = ap.parse_args(argv)
    import grpc  # the venv of the hash lock

    with tempfile.TemporaryDirectory() as tmp:
        make_stubs(a.alpasim, alpasim_ref(), Path(tmp))
        sys.path.insert(0, tmp)
        common = importlib.import_module("alpasim_grpc.v0.common_pb2")
        ss = importlib.import_module("alpasim_grpc.v0.sensorsim_pb2")
        ss_grpc = importlib.import_module("alpasim_grpc.v0.sensorsim_pb2_grpc")
        # One channel for every request: an open connection keeps the service from its idle stop
        opts = [("grpc.max_receive_message_length", MAX_MESSAGE)]
        with grpc.insecure_channel(f"127.0.0.1:{a.port}", options=opts) as ch:  # the SSM tunnel's local end
            api = ss_grpc.SensorsimServiceStub(ch)
            scene, md = a.scene, ((SCENE_URL_HEADER, a.scene_url), (SCENE_ID_HEADER, a.scene))
            # the first request loads the scene
            cams = api.get_available_cameras(
                ss.AvailableCamerasRequest(scene_id=scene), timeout=600, metadata=md
            ).available_cameras
            want = a.camera or (cams[0].logical_id if cams else None)
            cam = next((c for c in cams if c.logical_id == want), None)
            if cam is None:
                raise SystemExit(f"ERROR: give --camera, one of {[c.logical_id for c in cams]}")
            trajs = api.get_available_trajectories(
                ss.AvailableTrajectoriesRequest(scene_id=scene), timeout=60, metadata=md
            )
            if not trajs.available_trajectories:
                raise SystemExit(f"ERROR: scene {scene} has no recorded rig path")
            path = sorted((p.timestamp_us, pose_of(p.pose)) for p in trajs.available_trajectories[0].trajectory.poses)
            rig_to_camera = pose_of(cam.rig_to_camera)
            axis = tuple(round(c, 3) for c in rotate(rig_to_camera[1], OPTICAL_AXIS))
            print(f"scene {scene}, camera {cam.logical_id}: its optical axis (+z) in the rig frame is {axis}")
            try:
                out = camera_dir(a.out, cam.logical_id)
            except ValueError as e:
                raise SystemExit(f"ERROR: {e}") from None
            out.mkdir(parents=True, exist_ok=True)
            times = frame_times(path[0][0], path[-1][0], a.frames, a.every_us, a.shutter_us)
            with open(a.out / "poses.jsonl", "w") as log:
                for i, (start, end) in enumerate(times):
                    p0, p1 = frame_poses(path, rig_to_camera, start, end)
                    req = ss.RGBRenderRequest(
                        scene_id=scene,
                        resolution_h=cam.intrinsics.resolution_h,
                        resolution_w=cam.intrinsics.resolution_w,
                        camera_intrinsics=cam.intrinsics,
                        frame_start_us=start,
                        frame_end_us=end,
                        sensor_pose=ss.PosePair(start_pose=to_msg(common, p0), end_pose=to_msg(common, p1)),
                        image_format=ss.PNG,
                        image_quality=95,
                        insert_ego_mask=False,
                    )
                    img = api.render_rgb(req, timeout=600 if i == 0 else 120, metadata=md).image_bytes
                    (out / f"{start}.png").write_bytes(img)
                    log.write(json.dumps({"frame_start_us": start, "frame_end_us": end, "start": p0, "end": p1}) + "\n")
                    print(f"{cam.logical_id} {start}: {len(img)} bytes")
    print(f"{len(times)} frame(s) in {out}, the camera poses in {a.out / 'poses.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
