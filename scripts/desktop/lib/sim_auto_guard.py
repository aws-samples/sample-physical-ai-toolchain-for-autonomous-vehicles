#!/usr/bin/env python3
"""sim_auto_guard.py: the Cosmos guardrails for sim-auto-drive (docs/design/generative-simulation.md D18).

The repository adds the Cosmos guardrails to FlashDreams' drive of Cosmos3-Nano-Sim-Auto: sim_auto_drive.py starts
this worker in the cosmos-framework venv at COSMOS_FRAMEWORK_REF (the same code and models as `pai launch cosmos3`)
and sends it every text and every frame over its stdin and stdout:

  sim_auto_guard.py [--presets-module PATH]

Each message is a 4-byte big-endian length, a JSON header and, for frames, the raw bytes:
  {"op": "text", "text": "…"}                          -> {"verdict": "pass" | "blocked" | "error"}
  {"op": "frames", "shape": [T, H, W, 3]} + T*H*W*3 B   -> {"verdict": "pass", "shape": […]} + bytes
                                                           | {"verdict": "blocked"} | {"verdict": "error"}
At start it writes {"ready": true}, or exits with 2 if a guardrail runner cannot be made.
  - Text: presets.create_text_guardrail_runner(raise_on_error=True) and presets.run_text_guardrail (Blocklist and
    Qwen3Guard). Only True is pass. An exception is error.
  - Frames: presets.create_video_guardrail_runner and presets.run_video_guardrail (the framework's video guardrail at
    the pinned commit: RetinaFace face blur). None is blocked. A change of shape is error.
  - The framework's log: TEXT_FAIL_LINES at any time but a frames check (from the framework's import on), and
    VIDEO_FAIL_LINES during a frames check, are FAIL lines. Such a line before ready is exit 2; after one, the
    verdict of the check that follows it and every later one is error.
The caller treats every verdict but pass as a stop (fail closed). The names are the text_check and video_check of
scripts/cosmos3/framework-interface.json (tests/test_sim_auto.py). --presets-module is for the tests: a file that
replaces the upstream module. Messages never hold the texts or the frames.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import struct
import sys

PRESETS_MODULE = "cosmos_framework.auxiliary.guardrail.common.presets"
TEXT_CHECK = "run_text_guardrail"
VIDEO_CHECK = "run_video_guardrail"
MAX_HEADER = 1 << 20
MAX_FRAME_BYTES = 1 << 30
# The framework's log lines that fail a check. TEXT_FAIL_LINES are the FAIL_LINES of scripts/cosmos3/text_guard.py
# (tests/test_sim_auto.py). A frames check counts only VIDEO_FAIL_LINES.
TEXT_FAIL_LINES = (
    "Error reading file",
    "No content-safety models configured",
    "Unexpected error occurred when running Qwen3Guard guardrail",
)
VIDEO_FAIL_LINES = ("No postprocessors found",)


class LogWatch:
    """A text stream that writes through to stream and sets state["failed"] when a line of state["lines"] (the lines
    that count for the step that runs) goes through. main() puts it in place before the framework's import, whose log
    sink takes sys.stdout then. A new step (state["step"]) starts with an empty tail, so text of the step before it
    never joins a line of the next step."""

    def __init__(self, stream, state: dict):
        self._stream, self._tail, self._step, self.state = stream, "", state["step"], state

    def write(self, s):
        if self._step != self.state["step"]:
            self._tail, self._step = "", self.state["step"]
        text = self._tail + str(s)
        if any(line in text for line in self.state["lines"]):
            self.state["failed"] = True
        self._tail = text[-256:]  # a line that comes in two writes
        return self._stream.write(s)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def new_state() -> dict:
    """The log state of one worker: the lines that count now (TEXT_FAIL_LINES but during a frames check), the step
    number of the current lines, and whether a FAIL line went through."""
    return {"lines": TEXT_FAIL_LINES, "step": 0, "failed": False}


def set_lines(state: dict, lines: tuple) -> None:
    state["lines"], state["step"] = lines, state["step"] + 1


class GuardLogFailed(Exception):
    """The framework logged a FAIL line while a runner was made or a check ran."""


def load_presets(path: str | None):
    if not path:
        return importlib.import_module(PRESETS_MODULE)
    spec = importlib.util.spec_from_file_location("guardrail_presets_stand_in", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_exact(stream, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError("the stream ended")
        data += chunk
    return data


def read_message(stream) -> dict:
    (n,) = struct.unpack(">I", read_exact(stream, 4))
    if n > MAX_HEADER:
        raise ValueError("header too large")
    return json.loads(read_exact(stream, n))


def write_message(stream, header: dict, payload: bytes = b"") -> None:
    body = json.dumps(header).encode()
    stream.write(struct.pack(">I", len(body)) + body + payload)
    stream.flush()


def frame_shape(header: dict) -> tuple[int, int, int, int]:
    shape = header.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 4
        or shape[3] != 3
        or not all(isinstance(v, int) and v > 0 for v in shape)
    ):
        raise ValueError("frames need shape [T, H, W, 3]")
    t, h, w, c = shape
    if t * h * w * c > MAX_FRAME_BYTES:
        raise ValueError("frames too large")
    return t, h, w, c


def serve(presets, stdin, stdout, state: dict) -> int:
    """The protocol loop. state is the log state of the LogWatch streams (new_state(), main() puts them in place)."""
    import numpy as np

    def watched(lines, call, *args, **kwargs):
        """call(*args) while lines count in the framework's log, then TEXT_FAIL_LINES again; a FAIL line, now or
        before, is GuardLogFailed."""
        if state["failed"]:
            raise GuardLogFailed()
        set_lines(state, lines)
        try:
            out = call(*args, **kwargs)
        finally:
            set_lines(state, TEXT_FAIL_LINES)
        if state["failed"]:
            raise GuardLogFailed()
        return out

    try:
        text_runner = watched(
            TEXT_FAIL_LINES, presets.create_text_guardrail_runner, offload_model_to_cpu=False, raise_on_error=True
        )
        video_runner = watched(TEXT_FAIL_LINES, presets.create_video_guardrail_runner, offload_model_to_cpu=False)
        text_check, video_check = getattr(presets, TEXT_CHECK), getattr(presets, VIDEO_CHECK)
    except GuardLogFailed:
        print("sim_auto_guard: a FAIL line in the guardrail log: exit 2", file=sys.stderr)
        return 2
    except Exception as e:  # no runner means no check, so nothing may be shown
        print(f"sim_auto_guard: cannot create the guardrail runners: {type(e).__name__}", file=sys.stderr)
        return 2
    write_message(stdout, {"ready": True})
    while True:
        try:
            header = read_message(stdin)
        except EOFError:
            return 0
        op = header.get("op")
        try:
            if op == "text":
                ok = watched(TEXT_FAIL_LINES, text_check, str(header.get("text", "")), text_runner) is True
                write_message(stdout, {"verdict": "pass" if ok else "blocked"})
            elif op == "frames":
                shape = frame_shape(header)
                frames = np.frombuffer(read_exact(stdin, int(np.prod(shape))), dtype=np.uint8).reshape(shape)
                out = watched(VIDEO_FAIL_LINES, video_check, frames.copy(), video_runner)
                if out is None:
                    write_message(stdout, {"verdict": "blocked"})
                    continue
                out = np.asarray(out)
                if out.shape != shape or out.dtype != np.uint8:
                    raise ValueError("the video check changed the frames' shape or type")
                write_message(stdout, {"verdict": "pass", "shape": list(shape)}, np.ascontiguousarray(out).tobytes())
            else:
                raise ValueError("unknown op")
        except (EOFError, struct.error):
            return 1
        except GuardLogFailed:
            print(f"sim_auto_guard: {op}: a FAIL line in the guardrail log: verdict error", file=sys.stderr)
            write_message(stdout, {"verdict": "error"})
        except Exception as e:
            print(f"sim_auto_guard: {op}: {type(e).__name__}", file=sys.stderr)
            write_message(stdout, {"verdict": "error"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--presets-module", default=None)
    args = ap.parse_args(argv)
    state = new_state()  # TEXT_FAIL_LINES count from the framework's import on (LogWatch)
    sys.stdout, sys.stderr = LogWatch(sys.stdout, state), LogWatch(sys.stderr, state)
    try:
        presets = load_presets(args.presets_module)
    except Exception as e:
        print(f"sim_auto_guard: cannot import the guardrail presets: {type(e).__name__}", file=sys.stderr)
        return 2
    # The protocol gets its own copy of fd 1, and fd 1 becomes stderr: no framework log line can reach the protocol.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(presets, sys.stdin.buffer, out, state)


if __name__ == "__main__":
    sys.exit(main())
