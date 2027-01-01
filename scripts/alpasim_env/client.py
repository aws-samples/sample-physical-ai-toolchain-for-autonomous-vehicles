#!/usr/bin/env python3
"""client.py: the trainer's client of `pai launch alpasim-env`. Standard library and Python 3.9 or newer: copy it into
any project.

Give Env the local port of the SSM port forward (docs/nurec-alpasim-extras.md). A plan is [{"timestamp_us",
"position", "quaternion"}, ...], its first pose at or before obs["time_now_us"]:

    env = Env(8765)
    obs = env.reset("<scene_id>", seed=1)
    while not obs["done"]:
        obs = env.step(plan_of(obs))
    print(obs["reward"], obs["metrics"]["aggregated"])
"""

from __future__ import annotations

import base64
import http.client
import json
import urllib.error
import urllib.request


class Refused(Exception):
    """The API refused the request: status is its HTTP status."""

    def __init__(self, status: int, text: str):
        super().__init__(f"{status}: {text}")
        self.status = status


class Ended(Exception):
    """No answer: the environment ended (idle stop, episode limit, billing guard) or the port forward is closed."""


class Env:
    # timeout_s: longer than the slowest answer, a reset (600 s to end the running episode, then 1800 s for the first
    # observation), so that a slow answer gives its 504, not Ended
    def __init__(self, port: int = 8765, host: str = "127.0.0.1", timeout_s: float = 2700):
        self.base = f"http://{host}:{port}"
        self.timeout_s = timeout_s
        # No proxy: the API is on this computer's loopback
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with self._open(req, timeout=self.timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            # The HTTP reason when the body is cut off or not a JSON object
            try:
                text = json.loads(e.read()).get("error", "")
            except (ValueError, AttributeError, OSError, http.client.HTTPException):
                text = e.reason
            raise Refused(e.code, str(text)) from None
        # OSError also covers a read timeout (socket.timeout, not TimeoutError, on Python 3.9). HTTPException: an answer
        # cut off when the environment stops
        except (OSError, http.client.HTTPException) as e:
            raise Ended(
                f"no answer from {self.base} ({e}): the environment ended or the port forward is closed"
            ) from None

    def info(self) -> dict:
        """The scenes (scene, nurec_run, start_us, min_start_us), the limits and the episode that runs."""
        return self._call("GET", "/info")

    def reset(self, scene: str, start_us: int | None = None, seed: int = 0) -> dict:
        """A new episode on scene -> its first observation; a running episode ends first. start_us: µs after the first
        rig pose, refused when /info gives null. seed 0: the runtime picks one."""
        body = {"scene": scene, "seed": seed}
        if start_us is not None:
            body["start_us"] = start_us
        return self._call("POST", "/reset", body)

    def step(self, plan: list, done: bool = False) -> dict:
        """The plan of the pending step -> the next observation, or the end of the episode (done: true ends it at
        once)."""
        return self._call("POST", "/step", {"plan": plan, "done": done})


def frame_bytes(frame: dict) -> bytes:
    """The image bytes of one frame of an observation (frame["format"] says jpeg or png)."""
    return base64.b64decode(frame["image"])
