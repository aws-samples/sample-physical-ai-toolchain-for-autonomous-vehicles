#!/usr/bin/env python3
"""Web-based manual driver for AlpaSim.

Replaces the pygame-based ManualModelGUI with a web interface.
Runs as an EXTERNAL driver service — the wizard launches all sim services
except the driver, and the runtime connects to this process at localhost:6789.

Usage:
    python web_manual_driver.py --port 8081 --html /path/to/manual_drive.html
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import os
import struct
import sys
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Stub heavy packages that alpasim_driver.main imports at module level but
# the manual driver never actually uses.  ManualModel is CPU-only (numpy);
# torch / AI model packages only live inside the Docker container.
# ---------------------------------------------------------------------------
def _make_stub(name: str) -> types.ModuleType:
    """Create a stub module, setting __path__ so it acts as a package."""
    mod = types.ModuleType(name)
    mod.__path__ = []  # makes it a package — allows child imports
    mod.__package__ = name
    return mod


def _install_stubs():
    """Install all stub modules in one shot."""
    # -- Dummy base class used by model stubs --
    _DummyCls = type("_Dummy", (), {
        "__init__": lambda self, *a, **kw: None,
        "from_pretrained": classmethod(lambda cls, *a, **kw: cls()),
        "to": lambda self, *a, **kw: self,
        "eval": lambda self, *a, **kw: self,
        "load_state_dict": lambda self, *a, **kw: None,
    })
    _noop_ctx = type("ctx", (), {
        "__init__": lambda self, *a, **kw: None,
        "__enter__": lambda s: s,
        "__exit__": lambda s, *a: None,
    })

    # ── torch ─────────────────────────────────────────────────────────
    torch = _make_stub("torch")
    torch.device = type("device", (), {"__init__": lambda self, *a, **kw: None})
    torch.Tensor = type("Tensor", (), {})
    torch.float32 = "float32"
    torch.float16 = "float16"
    torch.bfloat16 = "bfloat16"
    torch.no_grad = lambda: _noop_ctx()
    torch.set_grad_enabled = lambda enabled: None
    torch.inference_mode = lambda: _noop_ctx()
    torch.tensor = lambda *a, **kw: None
    torch.stack = lambda *a, **kw: None
    torch.load = lambda *a, **kw: {}

    # torch.cuda
    _cuda = _make_stub("torch.cuda")
    _cuda.is_available = lambda: False
    _cuda.device_count = lambda: 0
    torch.cuda = _cuda
    sys.modules["torch.cuda"] = _cuda

    # torch.nn / torch.nn.functional
    _nn = _make_stub("torch.nn")
    _nn.Module = type("Module", (), {})
    _nn.functional = _make_stub("torch.nn.functional")
    torch.nn = _nn
    sys.modules["torch.nn"] = _nn
    sys.modules["torch.nn.functional"] = _nn.functional

    # torch.amp (autocast)
    _amp = _make_stub("torch.amp")
    _amp.autocast = _noop_ctx
    torch.amp = _amp
    sys.modules["torch.amp"] = _amp

    # torch.jit
    _jit = _make_stub("torch.jit")
    _jit.load = lambda *a, **kw: _DummyCls()
    torch.jit = _jit
    sys.modules["torch.jit"] = _jit

    # torch.serialization
    _ser = _make_stub("torch.serialization")
    _ser.add_safe_globals = lambda *a, **kw: None
    torch.serialization = _ser
    sys.modules["torch.serialization"] = _ser

    sys.modules["torch"] = torch

    # ── alpamayo1_5 (package + submodules) ────────────────────────────
    a15 = _make_stub("alpamayo1_5")
    a15_helper = _make_stub("alpamayo1_5.helper")
    a15.helper = a15_helper
    a15_models = _make_stub("alpamayo1_5.models")
    a15_models_inner = _make_stub("alpamayo1_5.models.alpamayo1_5")
    a15_models_inner.Alpamayo1_5 = _DummyCls
    a15_models.alpamayo1_5 = a15_models_inner
    a15.models = a15_models
    for k, v in {
        "alpamayo1_5": a15,
        "alpamayo1_5.helper": a15_helper,
        "alpamayo1_5.models": a15_models,
        "alpamayo1_5.models.alpamayo1_5": a15_models_inner,
    }.items():
        sys.modules.setdefault(k, v)

    # ── alpamayo_r1 (package + submodules) ────────────────────────────
    ar1 = _make_stub("alpamayo_r1")
    ar1_helper = _make_stub("alpamayo_r1.helper")
    ar1.helper = ar1_helper
    ar1_models = _make_stub("alpamayo_r1.models")
    ar1_models_inner = _make_stub("alpamayo_r1.models.alpamayo_r1")
    ar1_models_inner.AlpamayoR1 = _DummyCls
    ar1_models.alpamayo_r1 = ar1_models_inner
    ar1.models = ar1_models
    for k, v in {
        "alpamayo_r1": ar1,
        "alpamayo_r1.helper": ar1_helper,
        "alpamayo_r1.models": ar1_models,
        "alpamayo_r1.models.alpamayo_r1": ar1_models_inner,
    }.items():
        sys.modules.setdefault(k, v)

    # ── vam (package + submodules) ────────────────────────────────────
    vam = _make_stub("vam")
    vam_helper = _make_stub("vam.helper")
    vam.helper = vam_helper
    vam_action = _make_stub("vam.action_expert")
    vam_action.VideoActionModelInference = _DummyCls
    vam.action_expert = vam_action
    vam_datalib = _make_stub("vam.datalib")
    vam_transforms = _make_stub("vam.datalib.transforms")
    vam_transforms.NeuroNCAPTransform = _DummyCls
    vam_datalib.transforms = vam_transforms
    vam.datalib = vam_datalib
    for k, v in {
        "vam": vam,
        "vam.helper": vam_helper,
        "vam.action_expert": vam_action,
        "vam.datalib": vam_datalib,
        "vam.datalib.transforms": vam_transforms,
    }.items():
        sys.modules.setdefault(k, v)

    # ── utils_rs (Rust extension — Docker only) ────────────────────────
    utils_rs = _make_stub("utils_rs")
    utils_rs.Pose = _DummyCls
    utils_rs.Polyline = _DummyCls
    utils_rs.Trajectory = _DummyCls
    utils_rs.DynamicTrajectory = _DummyCls
    utils_rs.version = lambda: "stub"
    sys.modules["utils_rs"] = utils_rs

    # ── matplotlib ────────────────────────────────────────────────────
    mpl = _make_stub("matplotlib")
    mpl_plt = _make_stub("matplotlib.pyplot")
    mpl_fig = _make_stub("matplotlib.figure")
    mpl.pyplot = mpl_plt
    mpl.figure = mpl_fig
    sys.modules["matplotlib"] = mpl
    sys.modules["matplotlib.pyplot"] = mpl_plt
    sys.modules["matplotlib.figure"] = mpl_fig

    # ── pygame ────────────────────────────────────────────────────────
    pg = _make_stub("pygame")
    pg.K_w = 119; pg.K_s = 115; pg.K_a = 97; pg.K_d = 100
    pg.K_UP = 273; pg.K_DOWN = 274; pg.K_LEFT = 276; pg.K_RIGHT = 275
    pg.K_SPACE = 32; pg.K_ESCAPE = 27; pg.K_q = 113
    pg.QUIT = 256; pg.KEYDOWN = 768; pg.KEYUP = 769
    pg.VIDEORESIZE = 65281; pg.RESIZABLE = 16; pg.SRCALPHA = 65536
    pg.init = lambda: None; pg.quit = lambda: None
    pg.display = _make_stub("pygame.display")
    pg.font = _make_stub("pygame.font")
    pg.surfarray = _make_stub("pygame.surfarray")
    pg.Surface = type("Surface", (), {})
    sys.modules["pygame"] = pg
    sys.modules["pygame.display"] = pg.display
    sys.modules["pygame.font"] = pg.font
    sys.modules["pygame.surfarray"] = pg.surfarray


_install_stubs()
del _install_stubs, _make_stub

log = logging.getLogger("manual-driver")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

@dataclass
class ControlState:
    """Mirror of upstream ManualModel's ControlState (read-only constants)."""
    target_speed: float = 0.0
    steering_angle: float = 0.0
    quit_requested: bool = False
    MAX_SPEED: float = 5.0       # ~18 km/h — gentle cruising
    MAX_REVERSE_SPEED: float = 2.5  # ~9 km/h
    MAX_STEERING: float = 0.4
    WHEELBASE: float = 2.85
    ACCEL_RATE: float = 1.5        # gentler acceleration (was 3.0)
    COAST_DECELERATION_RATE: float = 0.6  # smoother coast-down
    STEER_RATE: float = 0.5        # smoother steering (was 0.8)
    STEER_RETURN_RATE: float = 1.0  # smoother return-to-center (was 1.5)


control = ControlState()
pressed_keys: set[str] = set()
_keys_lock = threading.Lock()

# Per-camera JPEG frames keyed by camera suffix ('left', 'front', 'right')
_frames_jpeg: dict[str, bytes] = {}
_frame_lock = threading.Lock()
_frame_event = threading.Event()
_frame_count: int = 0
_fps_counter: float = 0.0
_fps_last_time: float = time.monotonic()
_fps_frames: int = 0

# ---------------------------------------------------------------------------
# Physics update (called from background thread)
# ---------------------------------------------------------------------------

_physics_last: float = time.monotonic()


def update_physics() -> None:
    """Tick the control state based on currently pressed keys."""
    global _physics_last
    now = time.monotonic()
    dt = min(now - _physics_last, 0.2)  # cap to avoid jumps
    _physics_last = now

    with _keys_lock:
        keys = set(pressed_keys)

    # Speed
    if "w" in keys or "arrowup" in keys:
        control.target_speed += control.ACCEL_RATE * dt
        control.target_speed = min(control.target_speed, control.MAX_SPEED)
    elif "s" in keys or "arrowdown" in keys:
        control.target_speed -= control.ACCEL_RATE * dt
        control.target_speed = max(control.target_speed, -control.MAX_REVERSE_SPEED)
    else:
        # Coast deceleration toward 0
        if control.target_speed > 0:
            control.target_speed = max(0.0, control.target_speed - control.COAST_DECELERATION_RATE * dt)
        elif control.target_speed < 0:
            control.target_speed = min(0.0, control.target_speed + control.COAST_DECELERATION_RATE * dt)

    if " " in keys or "space" in keys:
        control.target_speed = 0.0

    # Steering
    if "a" in keys or "arrowleft" in keys:
        control.steering_angle += control.STEER_RATE * dt
        control.steering_angle = min(control.steering_angle, control.MAX_STEERING)
    elif "d" in keys or "arrowright" in keys:
        control.steering_angle -= control.STEER_RATE * dt
        control.steering_angle = max(control.steering_angle, -control.MAX_STEERING)
    else:
        # Return to center
        if control.steering_angle > 0:
            control.steering_angle = max(0.0, control.steering_angle - control.STEER_RETURN_RATE * dt)
        elif control.steering_angle < 0:
            control.steering_angle = min(0.0, control.steering_angle + control.STEER_RETURN_RATE * dt)


def _physics_loop() -> None:
    """Background thread: tick physics at 20Hz."""
    while not control.quit_requested:
        update_physics()
        time.sleep(0.05)


# ---------------------------------------------------------------------------
# Frame encoding
# ---------------------------------------------------------------------------

def encode_jpeg(frame: np.ndarray, quality: int = 75) -> bytes:
    """Encode numpy HWC RGB frame to JPEG bytes."""
    try:
        import cv2
        # AlpaSim sensorsim delivers RGB; cv2.imencode expects BGR
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()
    except ImportError:
        pass
    # Fallback: PIL (expects RGB natively)
    from PIL import Image
    img = Image.fromarray(frame)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# WebManualGUI — drop-in replacement for ManualModelGUI
# ---------------------------------------------------------------------------

class WebManualGUI:
    """Replacement for the pygame-based ManualModelGUI.

    Same interface:
      - set_frame(np.ndarray)   → push camera frame to MJPEG stream
      - wait_until_sim_time(ts) → timing sync
      - run_main_loop()         → blocks, runs the aiohttp server
      - stop()                  → shuts down
      - tick()                  → no-op (no pygame event loop)
    """

    def __init__(self, port: int, html_path: str) -> None:
        self.port = port
        self.html_path = html_path
        self._ws_clients: list[Any] = []
        self._ws_lock = threading.Lock()
        self._server_started = threading.Event()
        self._stop_event = threading.Event()
        self._stats_task: asyncio.Task | None = None

    def set_frame(self, frame: np.ndarray) -> None:
        """Single-camera compat — treat as front camera."""
        self.set_frames({"front": frame})

    def set_frames(self, frames: dict[str, np.ndarray]) -> None:
        """Called by ManualModel.predict() with per-camera images."""
        global _frame_count, _fps_frames, _fps_counter, _fps_last_time

        with _frame_lock:
            for key, frame in frames.items():
                _frames_jpeg[key] = encode_jpeg(frame)
            _frame_count += 1
            _fps_frames += 1
            now = time.monotonic()
            elapsed = now - _fps_last_time
            if elapsed >= 1.0:
                _fps_counter = _fps_frames / elapsed
                _fps_frames = 0
                _fps_last_time = now
        _frame_event.set()

    def wait_until_sim_time(self, sim_time_us: int) -> None:
        """Block until wall-clock time catches up to simulation time."""
        now = time.time()

        if not hasattr(self, '_last_sim_time_us') or self._last_sim_time_us is None:
            self._last_sim_time_us = sim_time_us
            self._last_wall_clock = now
            self._wait_count = 0
            return

        sim_delta_s = (sim_time_us - self._last_sim_time_us) / 1_000_000.0
        wall_target = self._last_wall_clock + sim_delta_s
        sleep_s = wall_target - now

        self._wait_count = getattr(self, '_wait_count', 0) + 1
        if self._wait_count <= 5 or self._wait_count % 100 == 0:
            log.info("wait_until_sim_time: sim_delta=%.3fs sleep=%.3fs (call #%d)",
                     sim_delta_s, max(0, sleep_s), self._wait_count)

        if sleep_s > 0:
            time.sleep(sleep_s)

        self._last_sim_time_us = sim_time_us
        self._last_wall_clock = time.time()

    def tick(self) -> None:
        """No-op — no pygame event loop needed."""
        pass

    def stop(self) -> None:
        """Signal shutdown."""
        control.quit_requested = True
        self._stop_event.set()
        _frame_event.set()  # wake up any waiting streams

    def run_main_loop(self) -> None:
        """Block and run the aiohttp web server."""
        import aiohttp.web as web

        async def handle_index(request: web.Request) -> web.Response:
            html = Path(self.html_path).read_text()
            return web.Response(text=html, content_type="text/html")

        async def handle_health(request: web.Request) -> web.Response:
            return web.json_response({
                "status": "ok",
                "speed_kmh": round(control.target_speed * 3.6, 1),
                "steering_deg": round(np.degrees(control.steering_angle), 1),
                "frame_count": _frame_count,
                "fps": round(_fps_counter, 1),
            })

        async def handle_stream_camera(request: web.Request) -> web.StreamResponse:
            """MJPEG multipart stream for a specific camera."""
            camera_key = request.match_info.get("camera", "front")
            resp = web.StreamResponse()
            resp.content_type = "multipart/x-mixed-replace; boundary=frame"
            await resp.prepare(request)

            last_count = 0
            try:
                while not control.quit_requested:
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda: _frame_event.wait(timeout=1.0)
                    )
                    _frame_event.clear()

                    with _frame_lock:
                        jpeg = _frames_jpeg.get(camera_key, b"")
                        count = _frame_count

                    if count == last_count or not jpeg:
                        continue
                    last_count = count

                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    )
                    await resp.write(header + jpeg + b"\r\n")
            except (ConnectionResetError, ConnectionAbortedError):
                pass
            return resp

        async def handle_stream_default(request: web.Request) -> web.StreamResponse:
            """Backward-compatible /stream endpoint (front camera)."""
            request.match_info["camera"] = "front"
            return await handle_stream_camera(request)

        async def handle_ws(request: web.Request) -> web.WebSocketResponse:
            """WebSocket for keyboard input + stats push."""
            import json
            ws = web.WebSocketResponse()
            await ws.prepare(request)

            with self._ws_lock:
                self._ws_clients.append(ws)
            log.info("WebSocket client connected (%d total)", len(self._ws_clients))

            try:
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        try:
                            data = json.loads(msg.data)
                        except json.JSONDecodeError:
                            continue
                        if data.get("type") == "key":
                            key = data.get("key", "").lower()
                            state = data.get("state", "")
                            with _keys_lock:
                                if state == "down":
                                    pressed_keys.add(key)
                                    log.info("Key DOWN: %s (pressed: %s)", key, pressed_keys)
                                elif state == "up":
                                    pressed_keys.discard(key)
                        elif data.get("type") == "release_all":
                            with _keys_lock:
                                pressed_keys.clear()
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        log.warning("WebSocket error: %s", ws.exception())
            finally:
                with self._ws_lock:
                    self._ws_clients.remove(ws)
                log.info("WebSocket client disconnected (%d remaining)", len(self._ws_clients))

            return ws

        async def stats_broadcaster() -> None:
            """Push stats to all connected WebSocket clients at 1Hz."""
            import json
            while not control.quit_requested:
                await asyncio.sleep(1.0)
                msg = json.dumps({
                    "type": "stats",
                    "speed_kmh": round(control.target_speed * 3.6, 1),
                    "steering_deg": round(np.degrees(control.steering_angle), 1),
                    "fps": round(_fps_counter, 1),
                    "frame": _frame_count,
                })
                with self._ws_lock:
                    clients = list(self._ws_clients)
                for ws in clients:
                    try:
                        await ws.send_str(msg)
                    except Exception:
                        pass

        async def on_startup(app: web.Application) -> None:
            self._stats_task = asyncio.create_task(stats_broadcaster())
            log.info("Manual drive UI: http://127.0.0.1:%d", self.port)
            self._server_started.set()

        async def on_cleanup(app: web.Application) -> None:
            if self._stats_task:
                self._stats_task.cancel()

        import aiohttp
        app = web.Application()
        app.router.add_get("/", handle_index)
        app.router.add_get("/health", handle_health)
        app.router.add_get("/stream", handle_stream_default)
        app.router.add_get("/stream/{camera}", handle_stream_camera)
        app.router.add_get("/ws", handle_ws)

        async def handle_stop(request: web.Request) -> web.Response:
            """Stop the simulation gracefully.

            Signals the manual driver to shut down AND tells the UI backend
            at :8080 to cancel the sim (kills wizard + containers).
            """
            log.info("Stop requested via /stop endpoint")
            control.quit_requested = True
            self._stop_event.set()
            # Also trigger cancel on the UI backend
            try:
                import aiohttp as _aiohttp
                async with _aiohttp.ClientSession() as session:
                    async with session.post(
                        "http://localhost:8080/api/sim/cancel", timeout=_aiohttp.ClientTimeout(total=5)
                    ) as resp:
                        log.info("Cancel response from :8080: %s", resp.status)
            except Exception as e:
                log.warning("Failed to cancel via :8080: %s", e)
            return web.json_response({"status": "stopping"})

        async def handle_advance(request: web.Request) -> web.Response:
            """Advance to the next scene in suite mode.

            Proxies to the UI backend at :8080 which manages the suite.
            """
            log.info("Advance scene requested via /advance endpoint")
            try:
                import aiohttp as _aiohttp
                async with _aiohttp.ClientSession() as session:
                    async with session.post(
                        "http://localhost:8080/api/suite/advance",
                        timeout=_aiohttp.ClientTimeout(total=5),
                    ) as resp:
                        body = await resp.json()
                        log.info("Advance response from :8080: %s", body)
                        return web.json_response(body)
            except Exception as e:
                log.warning("Failed to advance via :8080: %s", e)
                return web.json_response({"error": str(e)}, status=502)

        app.router.add_post("/advance", handle_advance)
        app.router.add_post("/stop", handle_stop)
        app.on_startup.append(on_startup)
        app.on_cleanup.append(on_cleanup)

        # DCV-only posture: bind loopback. The web UI is reached from the browser
        # inside the DCV desktop; nothing crosses the network in plaintext HTTP.
        # Override with IDP_BIND_HOST only for an SSH-tunnel workflow.
        bind_host = os.environ.get("IDP_BIND_HOST", "127.0.0.1")
        web.run_app(app, host=bind_host, port=self.port, print=lambda *a: None)


# ---------------------------------------------------------------------------
# Monkey-patching: replace ManualModelGUI before importing alpasim_driver
# ---------------------------------------------------------------------------

def _install_pygame_mock() -> None:
    """Install a fake pygame module so ManualModelGUI imports don't fail."""
    if "pygame" in sys.modules:
        return

    mock = types.ModuleType("pygame")
    mock.init = lambda: None
    mock.quit = lambda: None
    mock.display = types.ModuleType("pygame.display")
    mock.display.set_mode = lambda *a, **kw: None
    mock.display.set_caption = lambda *a: None
    mock.display.flip = lambda: None
    mock.event = types.ModuleType("pygame.event")
    mock.event.get = lambda: []
    mock.font = types.ModuleType("pygame.font")
    mock.font.init = lambda: None
    mock.font.SysFont = lambda *a, **kw: type("FakeFont", (), {
        "render": lambda self, *a, **kw: type("FakeSurf", (), {
            "get_rect": lambda s, **k: type("R", (), {"x": 0, "y": 0, "topleft": (0, 0)})()
        })()
    })()
    mock.Surface = lambda *a, **kw: type("FakeSurf", (), {
        "fill": lambda s, *a: None,
        "blit": lambda s, *a: None,
        "get_rect": lambda s, **k: type("R", (), {"x": 0, "y": 0})(),
    })()
    mock.surfarray = types.ModuleType("pygame.surfarray")
    mock.surfarray.make_surface = lambda arr: mock.Surface()
    mock.transform = types.ModuleType("pygame.transform")
    mock.transform.scale = lambda surf, size: surf
    mock.transform.rotate = lambda surf, angle: surf
    mock.time = types.ModuleType("pygame.time")
    mock.time.Clock = lambda: type("FakeClock", (), {"tick": lambda s, fps: None})()

    for attr in ("QUIT", "KEYDOWN", "KEYUP", "K_w", "K_a", "K_s", "K_d",
                 "K_SPACE", "K_ESCAPE", "K_UP", "K_DOWN", "K_LEFT", "K_RIGHT",
                 "RESIZABLE", "SCALED"):
        setattr(mock, attr, 0)

    sys.modules["pygame"] = mock
    sys.modules["pygame.display"] = mock.display
    sys.modules["pygame.event"] = mock.event
    sys.modules["pygame.font"] = mock.font
    sys.modules["pygame.surfarray"] = mock.surfarray
    sys.modules["pygame.transform"] = mock.transform
    sys.modules["pygame.time"] = mock.time


def _patch_manual_model(gui: WebManualGUI) -> None:
    """Replace ManualModelGUI with our WebManualGUI in the driver module."""
    try:
        from alpasim_driver.models import manual_model
    except ImportError:
        from alpasim_driver.models import manual_model  # type: ignore

    # Patch the GUI class
    original_init = manual_model.ManualModelGUI.__init__

    class PatchedGUI(manual_model.ManualModelGUI):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            # Skip pygame init, just store the web GUI reference
            self._web_gui = gui

        def set_frame(self, frame: np.ndarray) -> None:
            gui.set_frame(frame)

        def set_frames(self, frames: dict[str, np.ndarray]) -> None:
            gui.set_frames(frames)

        def wait_until_sim_time(self, ts: int) -> None:
            gui.wait_until_sim_time(ts)

        def run_main_loop(self) -> None:
            gui.run_main_loop()

        def stop(self) -> None:
            gui.stop()

        def tick(self) -> None:
            gui.tick()

    manual_model.ManualModelGUI = PatchedGUI

    # Patch ManualModel.__init__ to capture its ControlState instance
    _original_init = manual_model.ManualModel.__init__

    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        _original_init(self, *args, **kwargs)
        # Replace the model's internal ControlState with our shared one
        self._control = control
        log.info("ManualModel._control replaced with shared web ControlState")

    manual_model.ManualModel.__init__ = patched_init

    log.info("ManualModelGUI patched with WebManualGUI")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Web manual driver for AlpaSim")
    parser.add_argument("--port", type=int, default=8081, help="HTTP port for web UI")
    parser.add_argument("--grpc-port", type=int, default=6789, help="gRPC port for driver service")
    parser.add_argument("--html", type=str, required=True, help="Path to manual_drive.html")
    args = parser.parse_args()

    if not Path(args.html).is_file():
        log.error("HTML file not found: %s", args.html)
        sys.exit(1)

    log.info("Starting web manual driver on port %d (gRPC %d)", args.port, args.grpc_port)

    # Step 1: Mock pygame
    _install_pygame_mock()

    # Step 2: Create our web GUI
    gui = WebManualGUI(port=args.port, html_path=args.html)

    # Step 3: Patch ManualModelGUI
    _patch_manual_model(gui)

    # Step 4: Start physics update thread
    physics_thread = threading.Thread(target=_physics_loop, daemon=True)
    physics_thread.start()

    # Step 5: Register ManualModel in the plugin registry (entry points aren't
    # available when running from PYTHONPATH outside Docker).
    try:
        from alpasim_plugins.plugins import models as model_registry
        from alpasim_driver.models.manual_model import ManualModel as _MM
        avail = model_registry.get_available()  # triggers cache init
        if "manual" not in avail:
            avail["manual"] = _MM
            log.info("Registered ManualModel in plugin registry")
    except Exception as exc:
        log.warning("Could not register ManualModel plugin: %s", exc)

    # Step 6: Start the upstream driver (which will use our patched GUI)
    # The driver starts its gRPC server on the configured port and calls ManualModelGUI.run_main_loop()
    # which now runs our web server instead of pygame.
    log.info("Starting AlpaSim driver with manual config...")
    try:
        # Bypass Hydra entirely — construct DriverConfig from manual.yaml values.
        # Hydra's config_path resolution breaks with PYTHONPATH-only packages.
        from alpasim_driver.schema import DriverConfig, ModelConfig, InferenceConfig, RouteConfig
        from alpasim_driver.main import _run_grpc_in_thread
        from alpasim_driver.models.manual_model import ManualModel

        cfg = DriverConfig(
            log_level="INFO",
            model=ModelConfig(
                model_type="manual",
                checkpoint_path="unused",
                device="cpu",
            ),
            # DCV-only posture: gRPC driver service is consumed on-box by the sim
            # runtime; bind loopback. Override via IDP_BIND_HOST if ever needed.
            host=os.environ.get("IDP_BIND_HOST", "127.0.0.1"),
            port=args.grpc_port,
            inference=InferenceConfig(
                use_cameras=[
                    "camera_cross_left_120fov",
                    "camera_front_wide_120fov",
                    "camera_cross_right_120fov",
                ],
                max_batch_size=1,
                subsample_factor=1,
                context_length=1,
            ),
            route=RouteConfig(
                default_command=2,
                use_waypoint_commands=False,
            ),
            output_dir=".",
            plot_debug_images=False,
        )

        # Same flow as upstream main() for manual mode:
        # 1. Start gRPC in background thread
        # 2. Run GUI (our web server) on main thread
        ready_event = threading.Event()
        grpc_thread = threading.Thread(
            target=_run_grpc_in_thread,
            args=(cfg, ready_event),
            name="grpc-server",
            daemon=True,
        )
        grpc_thread.start()
        ready_event.wait(timeout=30.0)

        if ManualModel._gui_instance is not None:
            log.info("gRPC server ready — starting web UI on main thread")
            ManualModel._gui_instance.run_main_loop()
        else:
            log.warning("ManualModel GUI not initialized, waiting for gRPC")
            grpc_thread.join()

    except SystemExit:
        pass
    except Exception:
        log.exception("Driver crashed")
    finally:
        gui.stop()
        log.info("Web manual driver shut down")


if __name__ == "__main__":
    main()
