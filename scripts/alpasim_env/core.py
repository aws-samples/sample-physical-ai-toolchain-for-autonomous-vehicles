#!/usr/bin/env python3
"""core.py: the environment API of `pai launch alpasim-env` without gRPC (standard library only, loaded by path).

With driver_source=external_dynamic AlpaSim starts no driver: server.py is that driver and passes each
EgodriverService call to Env. The HTTP JSON API listens on 127.0.0.1 only, one request and one episode at a time. A
pose is in the estimated local frame (local to rig_est). Python 3.9 or newer: the operator's python3 runs prepare.py
and its reward check (docs/design/byo-models.md D10-D12).
"""

from __future__ import annotations

import base64
import functools
import hashlib
import importlib.util
import json
import math
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8765  # the API port on the instance's loopback (the SSM port forward's portNumber)
MAX_BODY = 1 << 20  # bytes of one request body
MAX_PLAN_POSES = 256
FRAMES_PER_CAMERA = 8  # the newest, per observation (the warm-up sends more)
START_WAIT_S = 1800  # the first observation of an episode: the renderer can load the scene first
STEP_WAIT_S = 600  # the next observation after a step
# A stalled socket read or write ends the request: it holds the one request slot and the idle stop
SOCKET_TIMEOUT_S = 600
MAX_SEED = 2**64 - 1
# The trainer's Host, any port: the forward's local port can differ
LOOPBACK = re.compile(r"(?:127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?")
END_REASONS = ("done", "steps", "reset", "idle", "timeout", "error", "stop")


class Refused(Exception):
    """A request that the API refuses: the HTTP status and one line."""

    def __init__(self, status: int, text: str):
        super().__init__(text)
        self.status = status


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=1)
def reward_module():
    """scripts/flywheel/reward.py (loaded once): next to this folder in the checkout and in the runner's copy."""
    return _load("_pai_env_reward", HERE.parent / "flywheel" / "reward.py")


def reward_terms(data: bytes, sha256: str) -> list:
    """The checked terms of a reward file of this sha256, without distance_to_gt. reward.Refused otherwise."""
    rw = reward_module()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise rw.Refused(f"its sha256 is {got}, REWARD_FILE_SHA256 says {sha256[:64]}")
    terms = rw.check(rw.parse(data))
    if any(t["kind"] == "distance_to_gt" for t in terms):
        raise rw.Refused(
            "a distance_to_gt term: the environment's metrics hold no executed path and recorded path, which AlpaGym "
            "computes that term from (use metric terms, or compute it from the observations)"
        )
    return terms


def finite(v):
    """v with each float that is not finite as None: JSON has no NaN, and AlpaSim aggregates a metric without valid
    values to NaN."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: finite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [finite(x) for x in v]
    return v


def episode_reward(terms, aggregated: dict) -> tuple:
    """(reward, {metric: value}, why): the sum of scale x metric over the terms. A missing or non-finite metric gives
    reward None and why."""
    if not terms:
        return None, None, None
    values, total = {}, 0.0
    for t in terms:
        name = t["metric_name"]
        v = aggregated.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None, values, f"the episode has no finite value of {name}"
        values[name] = float(v)
        total += t["scale"] * float(v)
    return total, values, None


# --- The messages of the runtime as JSON (duck-typed: server.py passes the protobuf messages) ----------------------
def vec3(v) -> list:
    return [float(v.x), float(v.y), float(v.z)]


def quat(q) -> list:
    return [float(q.w), float(q.x), float(q.y), float(q.z)]


def pose_json(pose_at_time) -> dict:
    """A common.PoseAtTime: its time, position and quaternion (w, x, y, z)."""
    p = pose_at_time.pose
    return {"timestamp_us": int(pose_at_time.timestamp_us), "position": vec3(p.vec), "quaternion": quat(p.quat)}


def dynamic_json(d) -> dict:
    """A common.DynamicState in the rig frame."""
    return {
        "linear_velocity": vec3(d.linear_velocity),
        "angular_velocity": vec3(d.angular_velocity),
        "linear_acceleration": vec3(d.linear_acceleration),
        "angular_acceleration": vec3(d.angular_acceleration),
    }


def ego_json(trajectory, dynamic_states) -> list:
    """RolloutEgoTrajectory: each estimated pose with its dynamic state (1:1 with the poses; None when missing)."""
    states = list(dynamic_states)
    out = []
    for i, p in enumerate(trajectory.poses):
        e = pose_json(p)
        e["dynamic_state"] = dynamic_json(states[i]) if i < len(states) else None
        out.append(e)
    return out


def route_json(route) -> dict:
    """egodriver.Route: the waypoints in the rig frame at its timestamp."""
    return {"timestamp_us": int(route.timestamp_us), "waypoints": [vec3(w) for w in route.waypoints]}


def image_format(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return "unknown"


def frame_json(camera_image) -> dict:
    """RolloutCameraImage.CameraImage: the bytes that the runtime sent, as base64, with their times."""
    data = bytes(camera_image.image_bytes)
    return {
        "camera": str(camera_image.logical_id),
        "frame_start_us": int(camera_image.frame_start_us),
        "frame_end_us": int(camera_image.frame_end_us),
        "format": image_format(data),
        "image": base64.b64encode(data).decode("ascii"),
    }


def _floats(v, n: int, what: str) -> tuple:
    if (
        not isinstance(v, list)
        or len(v) != n
        or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in v)
    ):
        raise Refused(400, f"{what}: {n} finite numbers")
    return tuple(float(x) for x in v)


def plan_poses(value) -> list:
    """A step's plan: [(timestamp_us, (x, y, z), (w, x, y, z))]. Refused (400) unless the times strictly increase and
    no quaternion is zero."""
    if not isinstance(value, list) or len(value) > MAX_PLAN_POSES:
        raise Refused(400, f"plan: a list of up to {MAX_PLAN_POSES} poses")
    out, last = [], -1
    for i, p in enumerate(value):
        where = f"plan[{i}]"
        if not isinstance(p, dict) or set(p) != {"timestamp_us", "position", "quaternion"}:
            raise Refused(400, f"{where}: an object of timestamp_us, position [x, y, z] and quaternion [w, x, y, z]")
        ts = p["timestamp_us"]
        if isinstance(ts, bool) or not isinstance(ts, int) or not last < ts <= MAX_SEED:
            raise Refused(400, f"{where}: timestamp_us must be a whole number of µs, later than the pose before")
        pos = _floats(p["position"], 3, f"{where}.position")
        q = _floats(p["quaternion"], 4, f"{where}.quaternion")
        if not any(q):
            raise Refused(400, f"{where}.quaternion: not zero")
        out.append((ts, pos, q))
        last = ts
    return out


# --- Episodes ------------------------------------------------------------------------------------------------------
class Episode:
    """One rollout: from reset to the end of its simulate call."""

    def __init__(self, n: int, scene: str, start_us: int, seed: int):
        self.n, self.scene, self.start_us, self.seed = n, scene, start_us, seed
        self.uuid = str(uuid.uuid4())
        self.t0 = time.time()
        self.calibration = None
        self.frames: list = []
        self.dropped = 0
        self.ego: list = []
        self.route = None
        self.steps = 0
        self.obs = None  # the observation of the pending drive
        self.seq = self.sent = 0  # observations made / returned to the trainer
        self.waiting = False  # a drive call waits for the trainer's step
        self.action = None  # (plan, done) for the waiting drive call
        self.terminate = False
        self.end = None  # END_REASONS
        self.result = None  # the simulate result
        self.final = None  # the response of the end

    def brief(self) -> dict:
        return {
            "episode": self.n,
            "scene": self.scene,
            "start_us": self.start_us,
            "seed": self.seed,
            "steps": self.steps,
        }


class Env:
    """The episodes of one environment run. simulate(scene, start_us, seed, session_uuid) runs one rollout and returns
    at its end (server.py simulator). log gets one JSON line per ended episode."""

    def __init__(
        self,
        scenes: list,
        simulate=None,
        *,
        terms=None,
        log=None,
        max_episodes: int = 1000,
        idle_s: float = 1800,
        start_wait_s: float = START_WAIT_S,
        step_wait_s: float = STEP_WAIT_S,
        stop_at: float | None = None,
    ):
        self.scenes = {s["scene"]: s for s in scenes}
        self.simulate = simulate
        self.terms = terms
        self.log = Path(log) if log else None
        self.max_episodes, self.idle_s = max_episodes, idle_s
        self.start_wait_s, self.step_wait_s = start_wait_s, step_wait_s
        self.stop_at = stop_at  # a wall-clock time (the billing guard's end): stop then
        self.cond = threading.Condition()
        self.busy = threading.Lock()
        self.ep = None
        self.started = 0
        self.ended = 0
        self.stopping = None
        self.inflight = 0
        self.last = time.monotonic()

    # --- the trainer's side ---
    def info(self) -> dict:
        with self.cond:
            return {
                "scenes": list(self.scenes.values()),
                "episodes": self.ended,
                "max_episodes": self.max_episodes,
                "idle_minutes": self.idle_s / 60,
                "episode": self.ep.brief() if self.ep and self.ep.result is None else None,
                "reward_terms": self.terms,
            }

    def reset(self, body: dict) -> dict:
        scene = body.get("scene")
        if not isinstance(scene, str) or scene not in self.scenes:
            raise Refused(400, f"scene: one of {', '.join(sorted(self.scenes))} (GET /info)")
        if set(body) - {"scene", "start_us", "seed"}:
            raise Refused(400, "reset takes scene, start_us and seed only")
        s = self.scenes[scene]
        if s["start_us"] is None and "start_us" in body:
            # the runtime serves the scene at AUTO only (server.py simulator: another start needs an ego_history fork)
            raise Refused(
                400, "start_us: this scene starts at AlpaSim's own start (AUTO, null in GET /info): leave it out"
            )
        start_us, seed = body.get("start_us", s["start_us"]), body.get("seed", 0)
        for k, v, lo in (("start_us", start_us, s["min_start_us"]), ("seed", seed, 0)):
            if k == "start_us" and v is None and "start_us" not in body:
                continue  # AUTO: the runtime picks the start
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= MAX_SEED:
                raise Refused(400, f"{k}: a whole number from {lo} (0 for seed: the runtime picks one)")
        # A reset that the limits refuse leaves the running episode as it is
        with self.cond:
            self._refuse_start()
        self._end_current("reset")
        with self.cond:
            self._refuse_start()
            self.started += 1
            ep = self.ep = Episode(self.started, scene, start_us, seed)
        threading.Thread(target=self._run, args=(ep,), daemon=True).start()
        return self._wait(ep, self.start_wait_s)

    def _refuse_start(self) -> None:
        """410 when the environment ends or the episode limit is reached (the caller holds cond)."""
        if self.stopping:
            raise Refused(410, f"the environment ends ({self.stopping})")
        if self.started >= self.max_episodes:
            raise Refused(410, f"the episode limit ({self.max_episodes}) is reached")

    def step(self, body: dict) -> dict:
        if set(body) - {"plan", "done"}:
            raise Refused(400, "step takes plan and done only")
        done = body.get("done", False)
        if not isinstance(done, bool):
            raise Refused(400, "done: true or false")
        plan = plan_poses(body.get("plan", []))
        if not plan and not done:
            raise Refused(400, "plan: at least one pose (or done: true)")
        with self.cond:
            ep = self.ep
            if ep is None or ep.result is not None:
                raise Refused(409, "no episode runs: reset first")
            if not ep.waiting or ep.sent != ep.seq:
                raise Refused(409, "no step is pending: the runtime has not asked for a plan")
            now = ep.obs["time_now_us"]
            if plan and plan[0][0] > now:
                raise Refused(400, f"plan[0].timestamp_us: at or before time_now_us of the observation ({now})")
            ep.action, ep.waiting = (plan, done), False
            if done and ep.end is None:
                ep.end = "done"
            self.cond.notify_all()
        return self._wait(ep, self.step_wait_s)

    def _wait(self, ep: Episode, timeout: float) -> dict:
        """The next observation of ep that the trainer has not had, or its end. 504 after timeout seconds: the
        episode then ends at the next drive call."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while ep.result is None and ep.seq == ep.sent:
                left = deadline - time.monotonic()
                if left <= 0:
                    ep.terminate = True
                    ep.end = ep.end or "timeout"
                    self.cond.notify_all()
                    raise Refused(504, f"the runtime gave no observation in {timeout:g} s: the episode ends")
                self.cond.wait(left)
            if ep.result is not None:
                return ep.final
            ep.sent = ep.seq
            return ep.obs

    def _end_current(self, reason: str, wait_s: float | None = None) -> None:
        """Ends the running episode (at its next drive call) and waits for its simulate call to return."""
        wait_s = self.step_wait_s if wait_s is None else wait_s
        with self.cond:
            ep = self.ep
            if ep is None or ep.result is not None:
                return
            ep.terminate = True
            ep.end = ep.end or reason
            self.cond.notify_all()
            deadline = time.monotonic() + wait_s
            while ep.result is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise Refused(504, f"episode {ep.n} did not end in {wait_s:g} s")
                self.cond.wait(left)

    def _run(self, ep: Episode) -> None:
        try:
            res = self.simulate(ep.scene, ep.start_us, ep.seed, ep.uuid)
        except Exception as e:  # noqa: BLE001  (the episode ends with the error; the environment goes on)
            res = {"success": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        res = finite({"success": False, "error": None, "aggregated": {}, "timestep": [], **(res or {})})
        reward, values, why = episode_reward(self.terms, res["aggregated"])
        with self.cond:
            ep.result = res
            ep.end = ep.end or ("steps" if res["success"] else "error")
            ep.final = {
                **ep.brief(),
                "done": True,
                "end": ep.end,
                "success": bool(res["success"]),
                "error": res["error"],
                "reward": reward,
                "reward_terms": values,
                "reward_note": why,
                "metrics": {"aggregated": res["aggregated"], "timestep": res["timestep"]},
            }
            self.ended += 1
            if self.ended >= self.max_episodes and not self.stopping:
                self.stopping = "episodes"
            # The waiting request gets the end before the log line: a log that fails keeps no request waiting
            self.cond.notify_all()
            record = {k: v for k, v in ep.final.items() if k not in ("done", "metrics")}
            self._log(
                {
                    **record,
                    "session_uuid": ep.uuid,
                    "rollout_uuid": res.get("rollout_uuid"),
                    "seconds": round(time.time() - ep.t0, 1),
                    "aggregated": res["aggregated"],
                }
            )

    def _log(self, record: dict) -> None:
        if self.log:
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True, allow_nan=False, default=str) + "\n")

    # --- the runtime's side (server.py's EgodriverService) ---
    def _session(self, session_uuid: str) -> Episode:
        ep = self.ep
        if ep is None or ep.uuid != session_uuid or ep.result is not None:
            raise Refused(409, f"session {session_uuid[:40]} is not the episode that runs")
        return ep

    def on_start_session(self, session_uuid: str, calibration: list) -> None:
        with self.cond:
            self._session(session_uuid).calibration = calibration

    def on_image(self, session_uuid: str, frame: dict) -> None:
        with self.cond:
            ep = self._session(session_uuid)
            ep.frames.append(frame)
            same = [f for f in ep.frames if f["camera"] == frame["camera"]]
            if len(same) > FRAMES_PER_CAMERA:
                ep.frames.remove(same[0])
                ep.dropped += 1

    def on_egomotion(self, session_uuid: str, poses: list) -> None:
        with self.cond:
            self._session(session_uuid).ego.extend(poses)

    def on_route(self, session_uuid: str, route: dict) -> None:
        with self.cond:
            self._session(session_uuid).route = route

    def on_drive(self, session_uuid: str, time_now_us: int, time_query_us: int) -> tuple:
        """(plan, terminate) for one drive call: the observation goes to the trainer, then the call waits for its
        step, up to idle_s (then the episode ends: idle)."""
        with self.cond:
            ep = self._session(session_uuid)
            if ep.terminate:
                return [], True
            # A NaN would fail the JSON answer and lose the observation
            ep.obs = finite(
                {
                    **ep.brief(),
                    "done": False,
                    "time_now_us": int(time_now_us),
                    "time_query_us": int(time_query_us),
                    "frames": ep.frames,
                    "frames_dropped": ep.dropped,
                    "ego": ep.ego,
                    "route": ep.route,
                    "calibration": ep.calibration,
                }
            )
            ep.frames, ep.dropped, ep.ego = [], 0, []
            ep.seq += 1
            ep.waiting, ep.action = True, None
            self.cond.notify_all()
            deadline = time.monotonic() + self.idle_s
            while ep.action is None and not ep.terminate and ep.result is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    ep.terminate = True
                    ep.end = ep.end or "idle"
                    break
                self.cond.wait(left)
            ep.waiting = False
            if ep.action is None:
                return [], True
            (plan, done), ep.action = ep.action, None
            ep.steps += 1
            ep.terminate = ep.terminate or done
            return plan, done

    def on_close_session(self, session_uuid: str) -> None:
        with self.cond:
            ep = self.ep
            if ep is not None and ep.uuid == session_uuid:
                ep.terminate = True

    # --- the limits ---
    def touch(self, delta: int) -> None:
        with self.cond:
            self.inflight += delta
            self.last = time.monotonic()

    def should_stop(self) -> str | None:
        """Why the environment stops now (guard, episodes, idle), or None. stop_at applies even while a request waits:
        a reset waits up to START_WAIT_S, which can pass the runner's own shutdown."""
        with self.cond:
            if self.stop_at is not None and time.time() >= self.stop_at:
                return "guard"
            if self.inflight:
                return None
            if self.stopping:
                return self.stopping
            if time.monotonic() - self.last >= self.idle_s:
                return "idle"
            return None

    def close(self, reason: str) -> None:
        with self.cond:
            self.stopping = self.stopping or reason
        try:
            self._end_current("stop", wait_s=60)
        except Refused:
            pass


# --- The HTTP API ----------------------------------------------------------------------------------------------------
def request_refusal(method: str, headers) -> str | None:
    """Why a request is refused (403), or None. Only a trainer on loopback gets an answer: another Host, an Origin
    header or a Sec-Fetch-Site other than none marks a web page."""
    host = LOOPBACK.fullmatch(headers.get("Host") or "")
    if not host or not 0 < int(host.group(1) or 1) < 65536:
        return "Host must be 127.0.0.1 or localhost, with any port"
    if headers.get("Origin") is not None:
        return "a request with an Origin header (a web page) gets no answer"
    site = headers.get("Sec-Fetch-Site")
    if site is not None and site != "none":
        return f"a request with Sec-Fetch-Site: {site[:20]} (a web page) gets no answer"
    return None


def read_body(headers, rfile) -> dict:
    """The one JSON object of a POST body (Content-Type application/json, up to MAX_BODY bytes)."""
    if (headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
        raise Refused(415, "the body must be one JSON object (Content-Type: application/json)")
    n = headers.get("Content-Length")
    if n is None or not n.isdigit():
        raise Refused(411, "Content-Length is required")
    if int(n) > MAX_BODY:
        raise Refused(413, f"the body is larger than {MAX_BODY} bytes")
    try:
        body = json.loads(rfile.read(int(n)) or b"null")
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise Refused(400, "the body must be one JSON object")
    return body


def _json_body(payload) -> bytes:
    """An answer's JSON bytes (no NaN or infinity: strict clients refuse them)."""
    return json.dumps(payload, allow_nan=False, default=str).encode()


def handler(env: Env):
    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "pai-alpasim-env", ""
        timeout = SOCKET_TIMEOUT_S  # StreamRequestHandler sets it on the connection

        def log_message(self, fmt, *args):  # one line per request, never a body
            print(f"http: {self.command} {self.path[:40]} {args[1] if len(args) > 1 else ''}", file=sys.stderr)

        def _send(self, status: int, payload) -> None:
            self._write(status, _json_body(payload))

        def _write(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _serve(self, routes: dict) -> None:
            why = request_refusal(self.command, self.headers)
            if why:
                self._send(403, {"error": why})
                return
            fn = routes.get(self.path)
            if fn is None:
                self._send(404, {"error": f"no {self.command} {self.path[:40]} (GET /info, POST /reset, POST /step)"})
                return
            if not env.busy.acquire(blocking=False):
                self._send(409, {"error": "another request runs: one request at a time"})
                return
            env.touch(1)
            # Send after the slot is free: a client that sends its next request at once must not get a false 409
            try:
                try:
                    status, body = 200, _json_body(fn())
                except Refused as e:
                    status, body = e.status, _json_body({"error": str(e)})
                except Exception as e:  # noqa: BLE001  (one line, never a traceback with frames to the client)
                    status, body = 500, _json_body({"error": f"{type(e).__name__}: {str(e)[:200]}"})
            finally:
                env.touch(-1)
                env.busy.release()
            self._write(status, body)

        def do_GET(self):
            self._serve({"/info": env.info})

        def do_POST(self):
            def body():
                return read_body(self.headers, self.rfile)

            self._serve({"/reset": lambda: env.reset(body()), "/step": lambda: env.step(body())})

    return Handler


def serve_http(env: Env, port: int = PORT) -> ThreadingHTTPServer:
    """The API on 127.0.0.1:port only (the port forward reaches it there), served on a daemon thread."""
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler(env))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def run_until_stop(env: Env, httpd, poll_s: float = 5) -> str:
    """Waits for Env.should_stop, ends the running episode, closes the API and returns the reason."""
    while True:
        reason = env.should_stop()
        if reason:
            break
        time.sleep(poll_s)
    env.close(reason)
    httpd.shutdown()
    httpd.server_close()
    return reason
