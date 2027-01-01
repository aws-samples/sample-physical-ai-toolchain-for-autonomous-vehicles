#!/usr/bin/env python3
"""worker.py — Alpamayo 2 Edge for Robotics inference for the AlpaSim driver a2e_robotics_1cam (research or
evaluation only; scripts/alpasim_a2er_driver/README.md).

  worker.py --ckpt <dir>

The driver (pai_a2e_robotics.model, in AlpaSim's driver venv) starts it in the driver container with the Python of
the worker venv (upstream's uv.lock at A2ER_REF) and upstream's src/ on PYTHONPATH. It checks the local checkpoint
with upstream's validate_checkpoint, loads upstream's WaypointPolicy once (CUDA, BF16, PyTorch attention), sends its
ready values (the checkpoint's embodiments, waypoint intervals and horizons, and upstream's frame constants), then
answers one request per prediction over the pipe of protocol.py: stdin the requests, the original stdout the answers.
Everything else that the libraries print goes to stderr (the driver's log).

The worker keeps the kept frames of each session (each one arrives once, in the call that keeps it), builds the
prompt's frames with upstream's history_frame_indices, and runs pack and sample with the request's seed. Indoor goals
are the instruction; offroad goals are upstream's point_goal, with the odometry relative to the frame (image time 0).
The answer: the waypoints [8, 3] [forward_m, left_m, yaw_rad] in the body frame of the current frame. protocol.py sits
next to this file (a2er_driver.sh copies it). It opens no socket and writes no file.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

MAX_SESSIONS = 8


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"a2er_{name}", Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Store:
    """The kept frames of each session (index -> image), for at most MAX_SESSIONS sessions; the oldest goes first."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._max = max_sessions
        self._sessions: OrderedDict[int, dict] = OrderedDict()

    def frames(self, session: int, new: bool) -> dict:
        if new or session not in self._sessions:
            self._sessions[session] = {}
        self._sessions.move_to_end(session)
        while len(self._sessions) > self._max:
            self._sessions.popitem(last=False)
        return self._sessions[session]


def inputs(header: dict, arrays: dict, store: Store, prompt, clip_frames: int) -> tuple[str, list, list[int], dict]:
    """(goal, frames, frame_indices, the pack arguments of the mode) of one request. The kept frames go into the
    session's store first."""
    import numpy as np

    mode = header["mode"]
    frames = store.frames(int(header["session"]), bool(header.get("new_session")))
    keep = [int(i) for i in header.get("keep") or []]
    kept = arrays.get("kept")
    if len(keep) != (0 if kept is None else len(kept)):
        raise ValueError(f"the request keeps {keep} with {0 if kept is None else len(kept)} images")
    for i, image in zip(keep, kept if kept is not None else ()):
        frames[i] = np.array(image)
    current = int(header["current"])
    if mode == "offroad" and current >= clip_frames:
        raise ValueError(f"offroad frame index {current}: the indices of a clip run from 0 to {clip_frames - 1}")
    indices = prompt.history_frame_indices(current)
    if header.get("current_image"):
        now = arrays["current"]
    elif current in frames:
        now = frames[current]
    else:
        raise ValueError(f"no kept frame {current} in session {header['session']}")
    missing = [i for i in indices[:-1] if i not in frames]
    if missing:
        raise ValueError(f"no kept frames {missing} in session {header['session']}")
    images = [frames[i] for i in indices[:-1]] + [np.asarray(now)]
    if mode == "indoor":
        goal = str(header["instruction"])
        kwargs = {"image_time_s": None, "world_odometry": None}
    elif mode == "offroad":
        forward_m, left_m = (float(v) for v in header["goal_m"])
        goal = prompt.point_goal(forward_m, left_m)
        kwargs = {"image_time_s": 0.0, "world_odometry": np.asarray(arrays["odometry"], dtype=np.float64)}
    else:
        raise ValueError(f"mode {mode!r} is not indoor or offroad")
    return goal, images, indices, kwargs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args(argv)
    protocol = _load("protocol")
    answers = os.fdopen(os.dup(1), "wb")  # the protocol's own copy of stdout; fd 1 goes to stderr
    os.dup2(2, 1)
    requests = sys.stdin.buffer
    t = time.perf_counter()
    try:
        import torch
        import transformers
        from alpamayo2_edge_robotics import prompt
        from alpamayo2_edge_robotics.checkpoint import validate_checkpoint
        from alpamayo2_edge_robotics.policy import WaypointPolicy

        ckpt = Path(args.ckpt)
        if not ckpt.is_absolute() or not ckpt.is_dir():
            raise FileNotFoundError(f"{ckpt}: not a local checkpoint folder")
        validate_checkpoint(ckpt)  # upstream's: every file present, none that would load in place of them
        dtype = torch.bfloat16
        policy = WaypointPolicy(ckpt, device="cuda", dtype=dtype, attn_implementation="sdpa")
        config = policy.config
        ready = {
            "ready": True,
            "load_s": round(time.perf_counter() - t, 1),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "attn": "sdpa",
            "dtype": str(dtype).removeprefix("torch."),
            "embodiments": list(config.embodiment_names),
            "action_interval_s": [float(x) for x in config.action_interval_s],
            "action_horizon": int(config.action_horizon),
            "pose_history_horizon": int(config.pose_history_horizon),
            "history_frames": int(prompt.HISTORY_FRAMES),
            "offroad_frame_spacing_m": float(prompt.OFFROAD_FRAME_SPACING_M),
            "offroad_clip_frames": int(prompt.OFFROAD_CLIP_FRAMES),
            "offroad_goal_frames_ahead": int(prompt.OFFROAD_GOAL_FRAMES_AHEAD),
        }
    except Exception as exc:  # the driver reports it and stops
        protocol.send(answers, {"ready": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
        return 1
    protocol.send(answers, ready)
    store = Store()
    while True:
        try:
            header, arrays = protocol.recv(requests)
        except EOFError:
            return 0
        try:
            if header.get("op") != "predict":
                raise ValueError(f"op {header.get('op')!r}")
            if header["mode"] not in config.embodiment_names:
                raise ValueError(f"mode {header['mode']!r} is not one of {list(config.embodiment_names)}")
            goal, images, indices, kwargs = inputs(header, arrays, store, prompt, ready["offroad_clip_frames"])
            torch.cuda.synchronize()
            t = time.perf_counter()
            batch = policy.pack(goal=goal, frames=images, frame_indices=indices, embodiment=header["mode"], **kwargs)
            waypoints = policy.sample(batch, seed=int(header["seed"]))[0]
            torch.cuda.synchronize()
            infer_s = round(time.perf_counter() - t, 3)
            if not torch.isfinite(waypoints).all():
                raise ValueError("the model returned nonfinite waypoints")
            out = waypoints.numpy().astype("float32")
            if out.shape != (ready["action_horizon"], 3):
                raise ValueError(f"waypoints of shape {list(out.shape)}")
            offroad = header["mode"] == "offroad"
            history = batch["action_inputs"]
            protocol.send(
                answers,
                {
                    "ok": True,
                    "infer_s": infer_s,
                    "frame_indices": [int(i) for i in indices],
                    "goal_text": goal,
                    "prompt_tokens": int(batch["inputs"]["attention_mask"].sum()),
                    "pose_history": history.pose_history[0].tolist() if offroad else None,
                    "pose_history_mask": history.pose_history_mask[0].tolist() if offroad else None,
                },
                {"waypoints": out},
            )
        except Exception as exc:  # one call's input or run; the driver reports it and stops the rollout
            protocol.send(answers, {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})


if __name__ == "__main__":
    sys.exit(main())
