"""The AlpaSim driver a2e_robotics_1cam: Alpamayo 2 Edge for Robotics in closed loop, one front camera (research or
evaluation only).

This file runs in AlpaSim's driver venv and loads no weights: worker.py runs the model in its own venv (protocol.py).
Between two predictions the driver returns the held plan. The waypoints go back in the rig frame of the frame that
the model saw, with its time as model_t0_us.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
from alpasim_driver.models.alpamayo_base import build_ego_history
from alpasim_driver.models.base import (
    BaseTrajectoryModel,
    DriveCommand,
    ModelInputValidationError,
    ModelPrediction,
    PredictionInput,
)
from alpasim_driver.models.trajectory_selection import plan_in_local_frame

from . import protocol, steps

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(os.environ.get("PAI_A2ER_OUTPUT_DIR", "/mnt/output/driver")) / "a2e_robotics"
SETTINGS = "a2er/settings.json"
# Inside AlpaSim's 900 s start-up wait (scripts/run_alpasim.sh), so that the driver reports its own timeout first
READY_TIMEOUT_S = 600
STEP_TIMEOUT_S = 300
ACTION_HORIZON = 8
JPEG_QUALITY = 90
# One count per driver process: every rollout's lines go to one steps.jsonl, told apart by step and session. next()
# is atomic (GIL)
_STEP = itertools.count(1)


def to_hwc_uint8(image) -> np.ndarray:
    """A frame of AlpaSim's frame cache (numpy, or a torch tensor with image_decode_device) as RGB uint8 [H, W, 3]."""
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def ready_errors(ready: dict, mode: str) -> list[str]:
    """The worker's ready values (upstream's numbers) that stop the driver at start."""
    names = list(ready.get("embodiments") or [])
    if mode not in names:
        return [f"the checkpoint has no embodiment {mode!r} (it has {names})"]
    err = []
    if ready.get("action_horizon") != ACTION_HORIZON:
        err.append(f"action_horizon {ready.get('action_horizon')}, not {ACTION_HORIZON}")
    intervals = list(ready.get("action_interval_s") or [])
    interval = intervals[names.index(mode)] if len(intervals) == len(names) else None
    if mode == "indoor" and interval != 0.0:
        err.append(f"the indoor waypoints have the interval {interval} s, not 0.0 (one step apart)")
    if mode == "offroad" and not (isinstance(interval, (int, float)) and interval > 0):
        err.append(f"the offroad waypoints have the interval {interval} s, not more than 0")
    for k in ("offroad_frame_spacing_m", "offroad_clip_frames", "offroad_goal_frames_ahead"):
        if not (isinstance(ready.get(k), (int, float)) and ready[k] > 0):
            err.append(f"{k} {ready.get(k)!r}")
    return err


class Worker:
    """worker.py in its own process, with the Alpamayo 2 Edge for Robotics venv. One request at a time."""

    def __init__(self, settings: dict, checkpoint_path: str):
        env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")
            if k in os.environ
        }
        env.update(
            {
                "PYTHONPATH": settings["src"],
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        if not all(isinstance(settings.get(k), str) and os.path.isabs(settings[k]) for k in ("python", "worker")):
            raise RuntimeError("settings.json: python and worker must be absolute paths")
        # -P keeps the worker's folder off sys.path (it loads protocol.py by path). -B writes no .pyc into the mount
        # nosemgrep: dangerous-subprocess-use-audit - the worker venv's Python, an absolute path (checked above)
        self._proc = subprocess.Popen(
            [settings["python"], "-B", "-P", settings["worker"], "--ckpt", checkpoint_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        self._lock = threading.Lock()
        ready, _ = self._call(None, READY_TIMEOUT_S)
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(f"the Alpamayo 2 Edge for Robotics worker did not start: {ready}")
        logger.info(
            "Alpamayo 2 Edge for Robotics worker ready: torch %s, transformers %s, %s, %s, model load %s s",
            ready.get("torch"),
            ready.get("transformers"),
            ready.get("gpu"),
            ready.get("attn"),
            ready.get("load_s"),
        )
        self.info = ready

    def _call(self, request: tuple[dict, dict] | None, timeout_s: float) -> tuple[dict, dict]:
        box: dict = {}

        def work():
            try:
                if request is not None:
                    protocol.send(self._proc.stdin, *request)
                box["answer"] = protocol.recv(self._proc.stdout)
            except Exception as exc:  # raised again below
                box["error"] = exc

        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive() or "error" in box:
            self._proc.kill()
            reason = "timeout" if t.is_alive() else box["error"]
            raise RuntimeError(f"the Alpamayo 2 Edge for Robotics worker stopped ({reason})")
        return box["answer"]

    def predict(self, header: dict, arrays: dict) -> tuple[dict, dict]:
        with self._lock:
            return self._call((header, arrays), STEP_TIMEOUT_S)

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(10)
            except subprocess.TimeoutExpired:
                self._proc.kill()


def request_of(
    session: steps.Session,
    d: steps.Decision,
    step: int,
    mode: str,
    seed: int,
    instruction: str | None,
    goal_m: list[float] | None,
    odometry: np.ndarray | None,
) -> tuple[dict, dict]:
    """One call's worker request: the kept frames (each sent once), the current frame, the goal, offroad odometry."""
    header = {
        "op": "predict",
        "session": session.id,
        "new_session": bool(d.new_session),
        "step": int(step),
        "mode": mode,
        "seed": int(seed) % 2**63,
        "instruction": instruction if mode == "indoor" else None,
        "goal_m": goal_m if mode == "offroad" else None,
        "keep": [int(i) for i, _ in d.keep],
        "current": int(d.current),
        "current_image": d.current_image is not None,
    }
    arrays = {}
    if d.keep:
        arrays["kept"] = np.stack([to_hwc_uint8(img) for _, img in d.keep])
    if d.current_image is not None:
        arrays["current"] = to_hwc_uint8(d.current_image)
    if mode == "offroad":
        arrays["odometry"] = np.asarray(odometry, dtype=np.float32)
    return header, arrays


def _route_points(route) -> tuple[np.ndarray | None, int | None]:
    if route is None or not len(route.waypoints):
        return None, None
    return np.array([[w.x, w.y, w.z] for w in route.waypoints], dtype=np.float64), int(route.timestamp_us)


class A2eRoboticsModel(BaseTrajectoryModel):
    """Alpamayo 2 Edge for Robotics behind AlpaSim's model interface, its inference in worker.py."""

    MIN_FRAME_HW = None

    @classmethod
    def from_config(
        cls, model_cfg: Any, device: Any, camera_ids: list[str], context_length: int | None, output_frequency_hz: int
    ) -> A2eRoboticsModel:
        if list(camera_ids) != [steps.CAMERA]:
            raise ValueError(f"{cls.__name__} drives with {steps.CAMERA} only, not {list(camera_ids)}")
        if int(getattr(model_cfg, "num_trajectory_samples", 1)) != 1:
            raise ValueError(f"{cls.__name__} samples one trajectory (num_trajectory_samples 1)")
        data = Path(os.environ.get("PAI_DRIVER_DATA_DIR", "/mnt/drivers/pai-data"))
        settings = json.loads((data / SETTINGS).read_text())
        worker = Worker(settings, model_cfg.checkpoint_path)
        try:
            return cls(settings, list(camera_ids), context_length or 1, output_frequency_hz, worker)
        except Exception:
            worker.close()
            raise

    def __init__(self, settings: dict, camera_ids: list[str], context_length: int, output_frequency_hz: int, worker):
        mode = settings.get("mode")
        if mode not in steps.MODES:
            raise ValueError(f"settings.json: mode {mode!r} is not one of {steps.MODES}")
        scale = float(settings.get("scale", 0))
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"settings.json: scale {settings.get('scale')!r} is not a positive number")
        err = ready_errors(worker.info, mode)
        if err:
            raise RuntimeError("the worker's checkpoint does not fit this driver: " + "; ".join(err))
        self._camera_ids, self._context_length = list(camera_ids), int(context_length)
        self._output_frequency_hz = int(output_frequency_hz)
        self._settings, self._mode, self._scale = settings, mode, scale
        self._worker, ready = worker, worker.info
        self._interval_s = float(ready["action_interval_s"][list(ready["embodiments"]).index(mode)])
        self._spacing_m = float(ready["offroad_frame_spacing_m"])
        self._clip_frames = int(ready["offroad_clip_frames"])
        self._goal_ahead_m = int(ready["offroad_goal_frames_ahead"]) * self._spacing_m
        self._instruction = settings.get("instruction") or None
        if mode == "indoor" and not self._instruction:
            raise ValueError("settings.json: the indoor mode needs an instruction")
        self._speed_floor = float(settings.get("speed_floor_mps", 0.2))
        self._sessions = steps.Sessions()
        self._lock = threading.Lock()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "config.json").write_text(json.dumps(self.config(), indent=1) + "\n")
        logger.info("A2eRoboticsModel: mode %s, scale %s, camera %s", mode, scale, steps.CAMERA)

    def config(self) -> dict:
        s = self._settings
        return {
            "mode": self._mode,
            "instruction": self._instruction if self._mode == "indoor" else None,
            "instruction_source": s.get("instruction_source") if self._mode == "indoor" else None,
            "scale": self._scale,
            "scale_from": s.get("scale_from"),
            "speed_floor_mps": self._speed_floor,
            "camera": steps.CAMERA,
            "step_rule": {
                "step_m": steps.STEP_M,
                "step_deg": math.degrees(steps.STEP_RAD),
                "partial_m": steps.PARTIAL_M,
                "partial_deg": math.degrees(steps.PARTIAL_RAD),
            },
            "replan_after_s": steps.REPLAN_AFTER_S,
            "arcs": {
                "turn_radius_m": steps.TURN_RADIUS_M,
                "min_turn_radius_scene_m": steps.MIN_TURN_RADIUS_SCENE_M,
                "radius_m": steps.arc_radius_m(self._scale),
            },
            "min_dt_s": steps.MIN_DT_S,
            "odometry_s": steps.ODOMETRY_S,
            "offroad_goal_ahead_m": self._goal_ahead_m,
            "worker": self._worker.info,
            "pins": s.get("pins", {}),
        }

    @property
    def camera_ids(self) -> list[str]:
        return self._camera_ids

    @property
    def context_length(self) -> int:
        return self._context_length

    @property
    def output_frequency_hz(self) -> int:
        # Not used for the plan: each prediction carries its own waypoint times
        return self._output_frequency_hz

    def _encode_command(self, command: DriveCommand) -> Any:
        """The model takes an instruction (indoor) or a goal point (offroad), not a discrete command."""
        return None

    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        self._validate_cameras(prediction_input.camera_images)
        if not prediction_input.ego_pose_history:
            raise ModelInputValidationError(f"{self.__class__.__name__} needs ego pose history")
        rows = steps.planar_rows(prediction_input.ego_pose_history)
        t0_us = max(r[0] for r in rows)
        seed = int(prediction_input.inference_seed) % 2**63
        frames = [(int(f[0]), f[1]) for f in prediction_input.camera_images[steps.CAMERA]]
        # The run's rollouts share the sessions and the worker
        with self._lock:
            s, continues = self._sessions.get(seed, t0_us)
            s.track.merge(rows)
            try:
                d = steps.decide(s, frames, t0_us, self._mode, self._scale, self._spacing_m, self._clip_frames)
            except steps.InputError as e:
                raise ModelInputValidationError(str(e)) from e
            if d.kind == "hold":
                s.held_calls += 1
                return s.held.prediction
            return self._predict(prediction_input, s, d, seed, continues, t0_us)

    def _predict(
        self, prediction_input: PredictionInput, s: steps.Session, d: steps.Decision, seed: int, continues: bool, t0_us
    ) -> ModelPrediction:
        if s.speed is None:
            s.speed = steps.recorded_speed(s.track, self._scale, self._speed_floor)
        goal_m, goal_source, odometry = None, "instruction", None
        if self._mode == "offroad":
            route, route_t = _route_points(prediction_input.route)
            route_pose = s.track.pose(route_t) if route_t is not None else None
            goal_m, goal_source = steps.route_goal(route, route_pose, d.pose, self._scale, self._goal_ahead_m)
            odometry = steps.odometry_rows(s.track, d.t_img_us, self._scale)
        step = next(_STEP)
        answer, arrays = self._worker.predict(
            *request_of(s, d, step, self._mode, seed, self._instruction, goal_m, odometry)
        )
        if not answer.get("ok"):
            raise RuntimeError(f"Alpamayo 2 Edge for Robotics worker: {answer.get('error')}")
        waypoints = np.asarray(arrays["waypoints"], dtype=np.float64)
        if waypoints.shape != (ACTION_HORIZON, 3) or not np.isfinite(waypoints).all():
            raise RuntimeError(f"Alpamayo 2 Edge for Robotics worker: waypoints of shape {waypoints.shape}")
        p = steps.plan(waypoints, self._mode, self._scale, d.t_img_us, self._interval_s, s.speed[1])
        pose_local_to_rig_t0 = build_ego_history(s.track.raw(), d.t_img_us, 1, 0.1)[2]
        prediction = ModelPrediction(
            candidate_positions=p["positions"][np.newaxis],
            candidate_rotations=p["rotations"][np.newaxis],
            selected_index=0,
            reasoning_text=None,
            model_t0_us=int(d.t_img_us),
            pose_local_to_rig_t0=pose_local_to_rig_t0,
            waypoint_timestamps_us=p["stamps_us"],
            selected_plan=plan_in_local_frame(p["positions"], p["rotations"], p["stamps_us"], pose_local_to_rig_t0),
        )
        stall = steps.stalled(s, t0_us, self._scale)
        held_calls, s.held_calls = s.held_calls, 0
        s.held = steps.Held(prediction, int(d.t_img_us), int(p["stamps_us"][-1]), bool(p["stop"]))
        line = {
            "step": step,
            "session": s.id,
            "new_session": bool(d.new_session),
            "mode": self._mode,
            "seed": seed,
            "seed_continues": continues,
            "t0_us": int(t0_us),
            "t_img_us": int(d.t_img_us),
            "replan": "kept" if d.keep else "fallback",
            "held_calls": held_calls,
            "kept_total": s.kept_total,
            "new_kept": d.new_kept,
            "clip": s.clip,
            "current": {"index": int(d.current), "kind": d.kind},
            "frame_indices": answer.get("frame_indices"),
            "goal_text": answer.get("goal_text"),
            "goal_m": goal_m,
            "goal_source": goal_source,
            "speed_mps": {
                "now": float(prediction_input.speed) / self._scale,
                "recorded": s.speed[0] if self._mode == "indoor" else None,
                "used": s.speed[1] if self._mode == "indoor" else None,
            },
            "scale": self._scale,
            "odometry_rows": 0 if odometry is None else len(odometry),
            "pose_history": answer.get("pose_history"),
            "pose_history_mask": answer.get("pose_history_mask"),
            "waypoints": waypoints.tolist(),
            "turns_as_arcs": p["arcs"],
            "arc_radius_m": p["radius_m"],
            "waypoint_dt_s": [round(x, 6) for x in p["dt_s"]],
            "stop": bool(p["stop"]),
            "stall": stall,
            "prompt_tokens": answer.get("prompt_tokens"),
            "infer_s": answer.get("infer_s"),
        }
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with (OUTPUT_DIR / "steps.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        self._write_frames(s, d)
        return prediction

    def _write_frames(self, s: steps.Session, d: steps.Decision) -> None:
        """Each frame that the model got as a kept frame, so that a reader sees what the model saw."""
        if not d.keep:
            return
        from PIL import Image  # AlpaSim's driver venv has Pillow

        folder = OUTPUT_DIR / "frames" / str(s.id)
        folder.mkdir(parents=True, exist_ok=True)
        for index, img in d.keep:
            Image.fromarray(to_hwc_uint8(img)).save(folder / f"{s.clip}_{index}.jpg", quality=JPEG_QUALITY)

    def __del__(self):
        worker = getattr(self, "_worker", None)
        if worker is not None and hasattr(worker, "close"):
            worker.close()
