#!/usr/bin/env python3
"""guard_proxy.py: the Cosmos guardrails in front of the OmniDreams renderer (RENDERER=omnidreams;
docs/design/generative-simulation.md, the guardrail decision).

In the renderer container, this proxy is the renderer that AlpaSim's runtime calls: a WorldModelService server on the
compose bridge that forwards each call to the FlashDreams server on the container's loopback, with the checks of the
desktop drive's guardrail worker (scripts/desktop/lib/sim_auto_guard.py: Cosmos-Guardrail1 in the cosmos-framework
venv at COSMOS_FRAMEWORK_REF):

  guard_proxy.py --host <address> --port <port> --guard-python <python> --guard-script <sim_auto_guard.py>
                 [--guard-env K=V]… [--upstream-port P] [--start-timeout-s S] [--call-timeout-s S]
                 [--scene-camera <dir>] -- <the server's argv>

  - start_session: the text guardrail checks the session's positive and negative prompts before the call goes on. An
    empty positive prompt is refused: the server would then generate from a built-in prompt that nothing checked.
  - render_video_chunk: the face blur runs on every frame of the reply (the RGB and HD-map frames of each camera)
    before the reply goes back.
  - close_session and get_version are forwarded.
  - --scene-camera (a scene from your drives; docs/design/generative-simulation.md D33): the files that
    scripts/omnidreams_renderer/scene.py wrote, on a read-only mount. start_session then takes exactly the one camera
    of the converted scene, and gives the server the model's camera instead of the scene's (the spec, the first frame
    and the calibration of the session's map); render_video_chunk re-projects each frame, after the face blur, to the
    scene camera's own model and size. So AlpaSim's runtime, the driver and the videos see the scene's camera, and
    only the model sees its fitted FTheta camera.
Any verdict but pass, a guard worker that is gone, does not answer in time (--call-timeout-s) or answers outside its
protocol, a frame that does not decode, a session or frame that does not match the scene camera, or an upstream error
fails the RPC.
A guardrail failure also ends the proxy, so the container and the run end (fail closed): no unchecked prompt reaches
the model, and no unblurred frame reaches AlpaSim's runtime, its videos or the driver. The proxy starts the guard
worker and the server as its children and listens only when both are ready; when either ends, the proxy ends. Its
log tells the causes apart for the runner, which fails the run on either: STOP_MARK for a check that did not pass (a
guardrail stop), END_MARK for a guard worker or FlashDreams server that ended, did not start or did not answer, a
server reply that no check can read (a frame that does not decode, an empty chunk), or a proxy that cannot load or
listen (no check ran: not a security stop, so a relaunch can help). It logs no prompt
and no frame. Run it with the python of the FlashDreams venv (grpcio, numpy, Pillow and FlashDreams'
generated WorldModelService stubs).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

# FlashDreams' generated stubs of WorldModelService (package omnidreams.video_model; the same wire format as AlpaSim's
# src/grpc/alpasim_grpc/v0/video_model.proto)
STUBS = "omnidreams.impl.grpc.protos"
# video_model.proto ImageFormat: the server returns JPEG (default) or PNG; any other format is not checked, so refused
FORMATS = {1: "PNG", 2: "JPEG"}
JPEG_QUALITY = 90  # the server's own default (--jpeg_quality)
MAX_MESSAGE = 100 * 1024 * 1024  # the server's message limits
# The markers in the container log (scripts/alpasim_renderer.sh renderer_stopped fails the run on either): a check
# that did not pass, and the end of the guard worker, the server or the proxy for another cause
STOP_MARK = "guard_proxy: STOP"
END_MARK = "guard_proxy: END"
# A scene from your drives (--scene-camera): the one camera of the renderer (check.py, scene.py CAMERA), the files of
# scene.py PROXY_FILES by their fixed names, and FthetaCameraParam.ANGLE_TO_PIXELDIST of AlpaSim's sensorsim.proto
CAMERA = "camera_front_wide_120fov"
SCENE_FILES = ("camera.json", "calibration_estimate.parquet", "maps.npz")
ANGLE_TO_PIXELDIST = 2
MAX_SCENE_FILE = 256 * 1024 * 1024


class GuardError(RuntimeError):
    """A check did not pass: the call fails, and the proxy ends."""


class WorkerError(GuardError):
    """The guard worker did not start, is gone, did not answer in time or answered outside its protocol: no check
    ran, so the call still fails and the proxy ends (fail closed), but the log marks an END, not a guardrail STOP."""


class OutputError(GuardError):
    """A reply of the FlashDreams server that no check can read (a frame that does not decode, an image format that
    is not checked, an empty chunk, frames of one camera in different sizes): no check ran, so the call still fails
    and the proxy ends (fail closed), but the log marks an END, not a guardrail STOP."""


class CameraError(GuardError):
    """The scene camera's files, a session's camera or a frame do not match what the converter wrote (--scene-camera),
    or the re-projection failed: the call still fails and the proxy ends (fail closed), but the log marks an END, not a
    guardrail STOP."""


class ServerError(RuntimeError):
    """The FlashDreams server ended, did not start or did not answer, or the proxy cannot listen: the proxy ends."""


def log(msg: str) -> None:
    print(f"guard_proxy: {msg}", file=sys.stderr, flush=True)


def mark(e: GuardError) -> str:
    """END for a guard worker that failed, a server reply that no check can read or a camera that does not match (no
    check ran), STOP for a check that did not pass."""
    return "END" if isinstance(e, (WorkerError, OutputError, CameraError)) else "STOP"


def load_worker_module(path: str):
    """The guard worker's module (its framing: read_message, write_message, read_exact). Standard library only at import,
    so the FlashDreams venv loads it too: one protocol in one file."""
    spec = importlib.util.spec_from_file_location("sim_auto_guard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Guard:
    """The client of the guard worker (its protocol: sim_auto_guard.py). One call at a time, each within its time: a
    worker that does not answer in time is stopped, so the call fails and the proxy ends."""

    def __init__(self, proc: subprocess.Popen, proto, call_timeout_s: float = 900, start_timeout_s: float = 1800):
        self._proc, self._p, self._lock, self._timeout = proc, proto, threading.Lock(), call_timeout_s
        if self._within(start_timeout_s, self._read).get("ready") is not True:
            raise WorkerError("the guardrail worker did not start")

    def alive(self) -> bool:
        return self._proc.poll() is None

    def _within(self, seconds: float, fn):
        """fn() within seconds. Else the worker is killed: its pipes close, so a blocked read or write ends."""
        late = threading.Event()

        def stop() -> None:
            late.set()
            self._proc.kill()

        timer = threading.Timer(seconds, stop)
        timer.daemon = True
        timer.start()
        try:
            return fn()
        except GuardError:
            if late.is_set():
                raise WorkerError(f"the guardrail worker did not answer in time ({seconds:g} s)") from None
            raise
        finally:
            timer.cancel()

    def _read(self) -> dict:
        try:
            reply = self._p.read_message(self._proc.stdout)
        except Exception as e:  # EOF, a broken length or header: the worker is gone
            raise WorkerError(f"the guardrail worker is gone (exit {self._proc.poll()})") from e
        if not isinstance(reply, dict):
            raise WorkerError("a malformed guardrail reply (not an object)")
        return reply

    def _exchange(self, header: dict, payload: bytes) -> tuple[dict, bytes]:
        try:
            self._p.write_message(self._proc.stdin, header, payload)
        except (OSError, ValueError) as e:
            raise WorkerError("the guardrail worker is gone") from e
        reply = self._read()
        data = b""
        if reply.get("verdict") == "pass" and "shape" in reply:
            t, h, w, c = reply["shape"]
            try:
                data = self._p.read_exact(self._proc.stdout, t * h * w * c)
            except Exception as e:
                raise WorkerError("the guardrail worker is gone") from e
        return reply, data

    def _call(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        with self._lock:
            try:
                return self._within(self._timeout, lambda: self._exchange(header, payload))
            except GuardError:
                raise
            except Exception as e:  # a reply outside the protocol (a shape that is not 4 sizes): no pass
                raise WorkerError(f"a malformed guardrail reply ({type(e).__name__})") from e

    def text(self, text: str) -> str:
        return self._call({"op": "text", "text": text})[0].get("verdict", "error")

    def frames(self, frames):
        """uint8 [T, H, W, 3] in, the same shape out with faces blurred. Raises unless the verdict is pass."""
        import numpy as np

        frames = np.ascontiguousarray(frames, dtype=np.uint8)
        reply, data = self._call({"op": "frames", "shape": list(frames.shape)}, frames.tobytes())
        if reply.get("verdict") != "pass" or reply.get("shape") != list(frames.shape):
            raise GuardError(f"face blur verdict: {reply.get('verdict', 'error')}")
        return np.frombuffer(data, dtype=np.uint8).reshape(frames.shape)

    def close(self) -> None:
        try:
            self._proc.stdin.close()
            self._proc.wait(timeout=30)
        except Exception:
            self._proc.kill()


def session_texts(request) -> list[str]:
    """Every text of a SessionRequest that the proxy passes on to the server: the positive and the negative prompt."""
    prompt = request.text_prompt
    if not prompt.positive.strip():
        raise GuardError("no positive prompt: the server would generate from its built-in prompt, which is not checked")
    return list(dict.fromkeys(t for t in (prompt.positive, prompt.negative) if t.strip()))


def check_session(request, guard: Guard) -> None:
    texts = session_texts(request)
    for i, text in enumerate(texts):
        verdict = guard.text(text)
        log(f"text {i + 1}/{len(texts)}: {verdict}")
        if verdict != "pass":
            raise GuardError(f"text guardrail verdict: {verdict}")
    # The server's --seed_for_every_rollout applies (run.json renderer_seed), not a seed of the request
    request.random_seed = 0


def decode(data: bytes, fmt: int):
    import numpy as np
    from PIL import Image

    if fmt not in FORMATS:
        raise OutputError(f"cannot check a frame of image format {fmt}")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format != FORMATS[fmt]:
                raise OutputError(f"a frame is not {FORMATS[fmt]}")
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except GuardError:
        raise
    except Exception as e:
        raise OutputError(f"a frame does not decode ({type(e).__name__})") from e


def encode(frame, fmt: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame, "RGB").save(buf, format=FORMATS[fmt], **({"quality": JPEG_QUALITY} if fmt == 2 else {}))
    return buf.getvalue()


class Remap:
    """Bilinear samples of an image of size src_hw at fixed positions (at: [h, w, 2], x and y of pixel centres; NaN or
    outside the image: black), set up once for every frame of the session."""

    def __init__(self, at, src_hw: tuple[int, int]):
        import numpy as np

        h, w = src_hw
        x, y = (np.asarray(at[..., k], np.float64) for k in (0, 1))
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(x) & np.isfinite(y) & (x >= -0.5) & (x <= w - 0.5) & (y >= -0.5) & (y <= h - 0.5)
        x, y = np.clip(np.where(ok, x, 0.0), 0, w - 1), np.clip(np.where(ok, y, 0.0), 0, h - 1)
        x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        fx, fy = x - x0, y - y0
        self.src_hw, self.shape = (h, w), at.shape[:2]
        self.index = [(yy * w + xx).ravel() for yy, xx in ((y0, x0), (y0, x1), (y1, x0), (y1, x1))]
        weights = ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
        self.weight = [(wt * ok).astype(np.float32).ravel()[:, None] for wt in weights]

    def __call__(self, img):
        import numpy as np

        if img.shape != (*self.src_hw, 3):
            raise CameraError(f"a frame of {img.shape[1]}x{img.shape[0]}, not {self.src_hw[1]}x{self.src_hw[0]}")
        flat = img.reshape(-1, 3).astype(np.float32)
        out = sum(flat[i] * wt for i, wt in zip(self.index, self.weight))
        return np.clip(out + 0.5, 0, 255).astype(np.uint8).reshape(*self.shape, 3)


def _spec(spec) -> dict | None:
    """The FTheta values of a CameraSpec, in the form of scene.py spec_values; None for another camera model."""
    if spec.WhichOneof("camera_param") != "ftheta_param":
        return None
    f = spec.ftheta_param
    return {
        "resolution_w": int(spec.resolution_w),
        "resolution_h": int(spec.resolution_h),
        "principal_point_x": float(f.principal_point_x),
        "principal_point_y": float(f.principal_point_y),
        "angle_to_pixeldist_poly": [float(c) for c in f.angle_to_pixeldist_poly],
        "linear_cde": [float(f.linear_cde.linear_c), float(f.linear_cde.linear_d), float(f.linear_cde.linear_e)],
        "reference_poly": int(f.reference_poly),
        "pixeldist_to_angle_poly": [float(c) for c in f.pixeldist_to_angle_poly],
    }


def _same(got: dict | None, want: dict) -> bool:
    if got is None or got["reference_poly"] != ANGLE_TO_PIXELDIST or got["pixeldist_to_angle_poly"]:
        return False
    for k, v in want.items():
        a, b = (got[k], v) if isinstance(v, list) else ([got[k]], [v])
        # float32 precision: a proto float field rounds what the runtime parsed, and a real mismatch is far larger
        if len(a) != len(b) or not all(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9) for x, y in zip(a, b)):
            return False
    return True


class SceneCamera:
    """The camera of a scene from your drives (--scene-camera: scene.py PROXY_FILES, a read-only mount): the camera of
    the session that AlpaSim's runtime sends (the scene camera at its own size), the model's camera, the map's
    calibration of the model's camera, and the two pixel maps. Any fault is a CameraError: fail closed."""

    def __init__(self, folder: str):
        import numpy as np

        d = Path(folder)
        try:
            data = {}
            for name in SCENE_FILES:
                if (d / name).stat().st_size > MAX_SCENE_FILE:
                    raise CameraError(f"{name} is larger than {MAX_SCENE_FILE} bytes")
                data[name] = (d / name).read_bytes()
            doc = json.loads(data["camera.json"])
            for name in SCENE_FILES[1:]:
                if hashlib.sha256(data[name]).hexdigest() != doc["sha256"][name]:
                    raise CameraError(f"{name} is not the file that camera.json names")
            if doc.get("v") != 1 or doc.get("camera") != CAMERA:
                raise CameraError(f"camera.json is not of the one camera {CAMERA}")
            self.runtime, self.model = doc["runtime"], doc["model"]
            self.calibration = data["calibration_estimate.parquet"]
            with np.load(io.BytesIO(data["maps.npz"]), allow_pickle=False) as z:
                into, back = z["model_to_scene"], z["scene_to_model"]
            rt = (int(self.runtime["resolution_h"]), int(self.runtime["resolution_w"]))
            md = (int(self.model["resolution_h"]), int(self.model["resolution_w"]))
            if into.shape != (*md, 2) or back.shape != (*rt, 2):
                raise CameraError("the pixel maps do not have the sizes of the two cameras")
            self.into, self.back = Remap(into, rt), Remap(back, md)
        except CameraError:
            raise
        except Exception as e:  # a file that is missing or does not read: no re-projection can run
            raise CameraError(f"the scene camera's files in {folder} do not read ({type(e).__name__})") from e

    def session(self, request) -> None:
        """The session's one camera, its first frame and its map's calibration, from the scene's to the model's, in
        place (start_session, after the text guardrail)."""
        try:
            specs, frames = list(request.camera_specs), list(request.initial_frames)
            if len(specs) != 1 or len(frames) != 1 or len(request.rig_to_camera) != 1:
                raise CameraError(f"a session of {len(specs)} cameras, not the one {CAMERA} of the converted scene")
            spec = specs[0]
            if spec.logical_id != CAMERA or not _same(_spec(spec), self.runtime):
                raise CameraError(f"the session's camera {spec.logical_id!r} is not the camera of the converted scene")
            f, m = spec.ftheta_param, self.model
            spec.resolution_w, spec.resolution_h = m["resolution_w"], m["resolution_h"]
            f.principal_point_x, f.principal_point_y = m["principal_point_x"], m["principal_point_y"]
            del f.angle_to_pixeldist_poly[:]
            f.angle_to_pixeldist_poly.extend(m["angle_to_pixeldist_poly"])
            f.linear_cde.linear_c, f.linear_cde.linear_d, f.linear_cde.linear_e = m["linear_cde"]
            img = frames[0]
            img.data = encode(self.into(decode(img.data, img.format)), img.format)
            world = request.static_world_map
            world.hdmap_parquets = self._map(world.hdmap_parquets)
        except GuardError:
            raise
        except Exception as e:  # a request that the rewrite cannot read: nothing goes on to the server
            raise CameraError(f"the session's camera cannot be rewritten ({type(e).__name__})") from e

    def _map(self, data: bytes) -> bytes:
        """The session's HD-map ZIP with its one calibration member (<clip_id>.calibration_estimate.parquet) of the
        model's camera."""
        zin = zipfile.ZipFile(io.BytesIO(data))
        cal = [i for i in zin.infolist() if i.filename.rsplit("/", 1)[-1].endswith("calibration_estimate.parquet")]
        if len(cal) != 1:
            raise CameraError(f"the session's map has {len(cal)} calibration files, not one")
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                zout.writestr(info, self.calibration if info is cal[0] else zin.read(info))
        return out.getvalue()

    def frame(self, frame):
        """A frame of the model's camera (after the face blur) -> the scene camera's own model and size."""
        try:
            return self.back(frame)
        except GuardError:
            raise
        except Exception as e:
            raise CameraError(f"a frame cannot be re-projected ({type(e).__name__})") from e


def blur_reply(reply, guard: Guard, scene: SceneCamera | None = None):
    """A VideoChunkReturn with every frame through the face blur, in place (the same format; with a scene camera,
    each frame then re-projected to the scene camera's own model and size)."""
    import numpy as np

    n = 0
    for cam in reply.camera_outputs:
        if scene is not None and cam.camera_logical_id != CAMERA:
            raise CameraError(f"a reply of camera {cam.camera_logical_id!r}, not {CAMERA}")
        for images in (cam.rgb_frames, cam.hdmap_condition_frames):
            if not len(images):
                continue
            frames = [decode(img.data, img.format) for img in images]
            if len({f.shape for f in frames}) != 1:
                raise OutputError("the frames of one camera differ in size")
            for img, out in zip(images, guard.frames(np.stack(frames))):
                img.data = encode(out if scene is None else scene.frame(out), img.format)
            n += len(frames)
    if not n:
        raise OutputError("the reply has no frame")
    return reply


class Proxy:
    """The WorldModelService that AlpaSim's runtime calls (the method names of video_model.proto). status: grpc's
    StatusCode; failed: set on a guardrail failure (main ends the proxy); scene: the SceneCamera of a scene from your
    drives, else None (an NVIDIA scene: the model's camera is the scene's)."""

    def __init__(self, upstream, guard: Guard, status, call_timeout_s: float, scene: SceneCamera | None = None):
        self.upstream, self.guard, self.status, self.timeout = upstream, guard, status, call_timeout_s
        self.scene = scene
        self.failed = threading.Event()

    def _run(self, context, fn):
        try:
            return fn()
        except GuardError as e:
            self.failed.set()
            log(f"{mark(e)}: {e}")
            context.abort(self.status.FAILED_PRECONDITION, f"guardrail: {e}")
        except Exception as e:  # an upstream error: nothing unchecked goes back
            log(f"upstream call failed: {type(e).__name__}")
            context.abort(self.status.UNAVAILABLE, f"renderer: {type(e).__name__}")

    def start_session(self, request, context):
        def go():
            check_session(request, self.guard)
            if self.scene is not None:
                self.scene.session(request)
            return self.upstream.start_session(request, timeout=self.timeout)

        return self._run(context, go)

    def render_video_chunk(self, request, context):
        def go():
            reply = self.upstream.render_video_chunk(request, timeout=self.timeout)
            return blur_reply(reply, self.guard, self.scene)

        return self._run(context, go)

    def close_session(self, request, context):
        return self._run(context, lambda: self.upstream.close_session(request, timeout=self.timeout))

    def get_version(self, request, context):
        return self._run(context, lambda: self.upstream.get_version(request, timeout=self.timeout))


def guard_env(pairs: list[str]) -> dict[str, str]:
    env = {}
    for kv in pairs:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            raise SystemExit(f"guard_proxy: --guard-env takes K=V (got {kv!r})")
        env[k] = v
    return env


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--host", required=True)  # the container's address on the compose bridge (no host port, D3)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--upstream-port", type=int, default=50051)
    ap.add_argument("--guard-python", required=True)
    ap.add_argument("--guard-script", required=True)
    ap.add_argument("--guard-env", action="append", default=[], help="K=V for the worker's environment")
    ap.add_argument("--start-timeout-s", type=float, default=1800)
    ap.add_argument("--call-timeout-s", type=float, default=900)
    ap.add_argument("--scene-camera", help="the folder of scene.py's files of a scene from your drives (read-only)")
    ap.add_argument("server", nargs=argparse.REMAINDER, help="-- and the FlashDreams server's argv")
    args = ap.parse_args(argv)
    if args.server[:1] == ["--"]:
        args.server = args.server[1:]
    if not args.server:
        ap.error("the FlashDreams server's argv after --")
    if args.port == args.upstream_port:
        ap.error("--port and --upstream-port must differ (the server listens on the loopback, the proxy on --host)")
    return args


def wait_upstream(grpc, stubs, server: subprocess.Popen, port: int, deadline: float):
    """The stub of the FlashDreams server on the loopback, once get_version answers."""
    options = [("grpc.max_send_message_length", MAX_MESSAGE), ("grpc.max_receive_message_length", MAX_MESSAGE)]
    channel = grpc.insecure_channel(f"127.0.0.1:{port}", options=options)
    stub = stubs.video_model_pb2_grpc.WorldModelServiceStub(channel)
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise ServerError(f"the FlashDreams server ended (exit {server.returncode})")
        try:
            stub.get_version(stubs.common_pb2.Empty(), timeout=10)
            return stub
        except grpc.RpcError:
            time.sleep(5)
    raise ServerError("the FlashDreams server did not answer in time")


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    children: list[subprocess.Popen] = []
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    rc = 1
    # One start deadline for the worker and the server together: they start at the same time, so the proxy listens
    # within --start-timeout-s, inside the runtime's start-up wait (alpasim_renderer.sh RENDERER_STARTUP_TIMEOUT_S)
    deadline = time.monotonic() + args.start_timeout_s
    try:
        import grpc
        from concurrent import futures

        stubs = argparse.Namespace(
            common_pb2=importlib.import_module(f"{STUBS}.common_pb2"),
            video_model_pb2_grpc=importlib.import_module(f"{STUBS}.video_model_pb2_grpc"),
        )
        proto = load_worker_module(args.guard_script)
        # A scene from your drives: its camera files before any child starts (a CameraError ends the proxy: an END)
        scene = SceneCamera(args.scene_camera) if args.scene_camera else None
        if scene is not None:
            m, rt = scene.model, scene.runtime
            log(
                f"the camera of a scene from your drives: the model gets {m['resolution_w']}x{m['resolution_h']}, "
                f"AlpaSim {rt['resolution_w']}x{rt['resolution_h']}"
            )
        # A variable program on purpose: the cosmos-framework venv's python of the image, argv words, no shell
        # nosemgrep: dangerous-subprocess-use-audit - an absolute path from the renderer command, no shell
        worker = subprocess.Popen(  # nosec B603  # an absolute path, no shell
            [args.guard_python, "-I", args.guard_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=guard_env(args.guard_env),
        )
        children.append(worker)
        # The server listens on the loopback only, so nothing reaches it before the proxy listens (after both are ready)
        # nosemgrep: dangerous-subprocess-use-audit - the server argv of the renderer command, no shell
        server = subprocess.Popen(args.server)  # nosec B603  # the renderer command's argv, no shell
        children.append(server)
        guard = Guard(worker, proto, args.call_timeout_s, max(1.0, deadline - time.monotonic()))
        log("the guardrail worker is ready")
        upstream = wait_upstream(grpc, stubs, server, args.upstream_port, deadline)
        options = [("grpc.max_send_message_length", MAX_MESSAGE), ("grpc.max_receive_message_length", MAX_MESSAGE)]
        srv = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=options)
        proxy = Proxy(upstream, guard, grpc.StatusCode, args.call_timeout_s, scene)
        stubs.video_model_pb2_grpc.add_WorldModelServiceServicer_to_server(proxy, srv)
        try:  # grpcio returns 0 or, in newer versions, raises when it cannot bind
            bound = srv.add_insecure_port(f"{args.host}:{args.port}")
        except RuntimeError:
            bound = 0
        if not bound:
            raise ServerError(f"cannot listen on {args.host}:{args.port}")
        srv.start()
        log(f"listening on {args.host}:{args.port}, the FlashDreams server on 127.0.0.1:{args.upstream_port}")
        while not stop.is_set():
            if proxy.failed.is_set():
                rc = 3
                break
            if not guard.alive():
                log("END: the guardrail worker ended")
                rc = 3
                break
            if server.poll() is not None:
                log(f"END: the FlashDreams server ended (exit {server.returncode})")
                rc = 4
                break
            time.sleep(1)
        else:
            rc = 0
        srv.stop(grace=2)
    except GuardError as e:
        log(f"{mark(e)}: {e}")
        rc = 3
    except ServerError as e:
        log(f"END: {e}")
        rc = 4
    except Exception as e:  # for example stubs or a servicer that do not load: no check ran, so an END (fail closed)
        # its message names what did not load; no prompt or frame reaches it (the calls run in the server's threads)
        log(f"END: the proxy failed: {type(e).__name__}: {str(e)[:300]}")
        rc = 4
    finally:
        for p in reversed(children):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
    return rc


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
