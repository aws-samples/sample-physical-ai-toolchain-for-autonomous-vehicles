"""The AlpaSim driver alpamayo2_edge: Alpamayo 2 Edge in closed loop (docs/design/alpamayo2-edge.md D13).

This file runs in AlpaSim's driver venv (transformers 4.57.1) and loads no weights. worker.py runs the model in the
Alpamayo 2 Edge venv (transformers 5.17.0), over a pipe (protocol.py). Each step adds a line to
<output>/alpamayo2_edge/steps.jsonl, one file per run for all its rollouts.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
from alpasim_driver.models.alpamayo_base import (
    _validate_camera_frame_at_or_before_t0,
    _validate_ego_history_span,
    build_ego_history,
)
from alpasim_driver.models.base import (
    BaseTrajectoryModel,
    DriveCommand,
    ModelInputValidationError,
    ModelPrediction,
    PredictionInput,
)
from alpasim_driver.models.trajectory_selection import (
    TrajectorySelectionStrategy,
    plan_in_local_frame,
    select_trajectory,
)

from . import frames, protocol

logger = logging.getLogger(__name__)

NOMINAL = "<NOMINAL>"
NOMINAL_TEXT = "Nominal driving: the model gave no reasoning text (<NOMINAL>)"
MISSING_TRAJECTORY = "No <traj_future_start> token found"
MAX_MARKER_RETRIES = 1
OUTPUT_DIR = Path(os.environ.get("PAI_A2E_OUTPUT_DIR", "/mnt/output/driver")) / "alpamayo2_edge"
# Inside AlpaSim's 900 s start-up wait (scripts/run_alpasim.sh), so that the driver reports its own timeout first
READY_TIMEOUT_S = 600
STEP_TIMEOUT_S = 300
# One count per driver process: a run's rollouts share steps.jsonl and have no other key. next() is atomic (GIL)
_STEP = itertools.count(1)


def is_nominal(text: str) -> bool:
    """True when a reasoning text is only the model's NOMINAL token (the rule of scripts/bench2edge.py)."""
    upper = text.upper()
    return NOMINAL in upper and not upper.replace(NOMINAL, "").strip()


def to_hwc_uint8(image) -> np.ndarray:
    """A frame of AlpaSim's frame cache (numpy, or a torch tensor with image_decode_device) as RGB uint8 [H, W, 3]."""
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    return np.asarray(image, dtype=np.uint8)


def waypoint_timestamps_us(t0_us: int, n: int, hz: int = 10) -> np.ndarray:
    """The times of the model's waypoints: one step after t0, then every 1 / hz s."""
    return t0_us + np.arange(1, n + 1, dtype=np.uint64) * (1_000_000 // hz)


class Worker:
    """worker.py in its own process, with the Alpamayo 2 Edge venv. One request at a time."""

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
        # -P keeps the worker's folder off sys.path (it loads protocol.py and samples.py by path). -B writes no .pyc
        # into the read-only mount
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
            raise RuntimeError(f"the Alpamayo 2 Edge worker did not start: {ready}")
        logger.info(
            "Alpamayo 2 Edge worker ready: torch %s, transformers %s, %s, model load %s s",
            ready.get("torch"),
            ready.get("transformers"),
            ready.get("gpu"),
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
            raise RuntimeError(f"the Alpamayo 2 Edge worker stopped ({'timeout' if t.is_alive() else box['error']})")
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
    rig: dict, history_xyz, history_rot, nav_text: str, t0_us: int, seed: int, sampling: dict, num_samples: int
) -> tuple[dict, dict]:
    """One step's worker request: the 22 frames in upstream's camera order, their times, the history and sampling."""
    names = [name for _, _, name in frames.CAMERAS]
    header = {
        "t0_us": int(t0_us),
        "nav_text": nav_text,
        "seed": int(seed) % 2**63,
        "num_traj_samples": num_samples,
        **sampling,
        "cameras": [{"name": n, "t_us": [int(t) for t, _ in rig[n]]} for n in names],
    }
    arrays = {
        "frames": np.stack([a for n in names for _, a in rig[n]]),
        "ego_history_xyz": np.asarray(history_xyz, dtype=np.float32).reshape(-1, 3),
        "ego_history_rot": np.asarray(history_rot, dtype=np.float32).reshape(-1, 3, 3),
    }
    return header, arrays


class Alpamayo2EdgeModel(BaseTrajectoryModel):
    """Alpamayo 2 Edge behind AlpaSim's model interface, its inference in worker.py."""

    NUM_HISTORY_STEPS: int = 20  # -1.9 s to t0 at 0.1 s (the model card)
    HISTORY_TIME_STEP: float = 0.1
    OUTPUT_FREQUENCY_HZ: int = 10
    WAYPOINTS: int = 64

    @classmethod
    def from_config(
        cls, model_cfg: Any, device: Any, camera_ids: list[str], context_length: int | None, output_frequency_hz: int
    ) -> Alpamayo2EdgeModel:
        if output_frequency_hz != cls.OUTPUT_FREQUENCY_HZ:
            raise ValueError(
                f"{cls.__name__} predicts waypoints at {cls.OUTPUT_FREQUENCY_HZ} Hz, not {output_frequency_hz} Hz"
            )
        if (context_length or frames.CONTEXT_LENGTH) < frames.CONTEXT_LENGTH:
            raise ValueError(
                f"{cls.__name__} needs inference.context_length {frames.CONTEXT_LENGTH} or more (2 s of "
                f"frames at 10 Hz and the frame of t0), not {context_length}"
            )
        settings = json.loads(
            (Path(os.environ.get("PAI_DRIVER_DATA_DIR", "/mnt/drivers/pai-data")) / "a2e" / "settings.json").read_text()
        )
        selection = model_cfg.trajectory_selection
        return cls(
            model_cfg.checkpoint_path,
            list(camera_ids),
            settings,
            model_cfg.num_trajectory_samples,
            TrajectorySelectionStrategy(selection.strategy),
            selection.max_num_distance_points,
            selection.skip_first_n_distance_points,
            context_length or frames.CONTEXT_LENGTH,
        )

    def __init__(
        self,
        checkpoint_path: str,
        camera_ids: list[str],
        settings: dict,
        num_samples: int,
        strategy: Any,
        max_num_distance_points: int,
        skip_first_n_distance_points: int,
        context_length: int = frames.CONTEXT_LENGTH,
    ):
        self._camera_ids, self._context_length = list(camera_ids), int(context_length)
        # settings.json can map a scene camera of another name to front wide (alpamayo2_edge_1cam)
        self._slot_of = frames.slot_names(self._camera_ids, settings.get("camera_map") or {})
        self._slots = frames.plan_slots(list(self._slot_of.values()))
        self._settings = settings
        self._num_samples = int(num_samples)
        self._strategy, self._max_points, self._skip_points = (
            strategy,
            max_num_distance_points,
            skip_first_n_distance_points,
        )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "rig.json").write_text(
            json.dumps(
                {
                    "slots": self._slots,
                    "camera_map": {c: s for c, s in self._slot_of.items() if c != s},
                    "tele_crop_fraction": settings["tele_crop_fraction"],
                    "pins": settings.get("pins", {}),
                    "sampling": settings["sampling"],
                    "num_trajectory_samples": self._num_samples,
                },
                indent=1,
            )
            + "\n"
        )
        self._worker = Worker(settings, checkpoint_path)
        logger.info("Alpamayo2EdgeModel: rendered %s, slots %s", self._camera_ids, self._slots)

    @property
    def camera_ids(self) -> list[str]:
        return self._camera_ids

    @property
    def context_length(self) -> int:
        return self._context_length

    @property
    def output_frequency_hz(self) -> int:
        return self.OUTPUT_FREQUENCY_HZ

    def _encode_command(self, command: DriveCommand) -> Any:
        """The model takes the route as navigation text, not a discrete command."""
        return None

    def nav_text(self, prediction_input: PredictionInput) -> tuple[str, str]:
        """(text, source): AlpaSim's route instruction, else the settings' default (upstream needs a text)."""
        navigation = prediction_input.navigation
        text = navigation.instruction_text.strip() if navigation is not None else ""
        if text:
            return text, "route"
        return self._settings["default_nav_text"], "default"

    def predict(self, prediction_input: PredictionInput) -> ModelPrediction:
        self._validate_cameras(prediction_input.camera_images)
        if not prediction_input.ego_pose_history:
            raise ModelInputValidationError(f"{self.__class__.__name__} needs ego pose history")
        t0_us = int(prediction_input.ego_pose_history[-1].timestamp_us)
        _validate_camera_frame_at_or_before_t0(
            prediction_input.camera_images, planning_t0_us=t0_us, model_name=self.__class__.__name__
        )
        _validate_ego_history_span(
            prediction_input.ego_pose_history,
            planning_t0_us=t0_us,
            num_history_steps=self.NUM_HISTORY_STEPS,
            history_time_step=self.HISTORY_TIME_STEP,
            model_name=self.__class__.__name__,
        )
        history_xyz, history_rot, pose_local_to_rig_t0 = build_ego_history(
            prediction_input.ego_pose_history, t0_us, self.NUM_HISTORY_STEPS, self.HISTORY_TIME_STEP
        )
        cams = {
            self._slot_of[c]: [(int(f[0]), to_hwc_uint8(f[1])) for f in prediction_input.camera_images[c]]
            for c in self._camera_ids
        }
        try:
            rig = frames.rig_frames(cams, t0_us, self._slots, self._settings["tele_crop_fraction"])
        except frames.RigError as e:
            raise ModelInputValidationError(str(e)) from e
        nav, nav_source = self.nav_text(prediction_input)
        initial_seed = int(prediction_input.inference_seed) % 2**63
        seed, retry_count = initial_seed, 0
        while True:
            answer, arrays = self._worker.predict(
                *request_of(
                    rig,
                    np.asarray(history_xyz)[0, 0],
                    np.asarray(history_rot)[0, 0],
                    nav,
                    t0_us,
                    seed,
                    self._settings["sampling"],
                    self._num_samples,
                )
            )
            if answer.get("ok"):
                break
            error = str(answer.get("error") or "")
            if MISSING_TRAJECTORY not in error or retry_count >= MAX_MARKER_RETRIES:
                raise RuntimeError(f"Alpamayo 2 Edge worker: {error}")
            retry_count += 1
            seed = (initial_seed + retry_count) % 2**63
            logger.warning(
                "Alpamayo 2 Edge missed %s at t0=%s; retrying with seed %s",
                MISSING_TRAJECTORY,
                t0_us,
                seed,
            )
        return self.prediction(
            answer,
            arrays,
            prediction_input,
            t0_us,
            pose_local_to_rig_t0,
            nav,
            nav_source,
            seed=seed,
            retry_count=retry_count,
            initial_seed=initial_seed,
        )

    def prediction(
        self,
        answer: dict,
        arrays: dict,
        prediction_input: PredictionInput,
        t0_us: int,
        pose_local_to_rig_t0,
        nav: str,
        nav_source: str,
        *,
        seed: int | None = None,
        retry_count: int = 0,
        initial_seed: int | None = None,
    ) -> ModelPrediction:
        """The worker's answer as AlpaSim's ModelPrediction, and the step's line in steps.jsonl."""
        positions = np.asarray(arrays["xyz"], dtype=np.float64)
        rotations = np.asarray(arrays["rot"], dtype=np.float64)
        stamps = waypoint_timestamps_us(t0_us, positions.shape[1], self.OUTPUT_FREQUENCY_HZ)
        select = select_trajectory(
            candidate_positions=positions,
            candidate_timestamps_us=stamps,
            previous_plan_in_local=prediction_input.previous_plan,
            pose_local_to_rig_t0=pose_local_to_rig_t0,
            strategy=self._strategy,
            max_num_distance_points=self._max_points,
            skip_first_n_distance_points=self._skip_points,
        )
        texts = list(answer.get("cot") or [])
        text = texts[select] if select < len(texts) else (texts[0] if texts else "")
        nominal = is_nominal(text)
        used_seed = int(prediction_input.inference_seed) if seed is None else int(seed)
        requested_seed = used_seed if initial_seed is None else int(initial_seed)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with (OUTPUT_DIR / "steps.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "t0_us": t0_us,
                        "seed": used_seed,
                        "initial_seed": requested_seed,
                        "retry_count": int(retry_count),
                        "step": next(_STEP),
                        "nav_text": nav,
                        "nav_source": nav_source,
                        "selected": int(select),
                        "candidates": len(positions),
                        "cot": text,
                        "nominal": nominal,
                        "infer_s": answer.get("infer_s"),
                    }
                )
                + "\n"
            )
        return ModelPrediction(
            candidate_positions=positions,
            candidate_rotations=rotations,
            selected_index=int(select),
            reasoning_text=NOMINAL_TEXT if nominal else text,
            model_t0_us=t0_us,
            pose_local_to_rig_t0=pose_local_to_rig_t0,
            waypoint_timestamps_us=stamps,
            selected_plan=plan_in_local_frame(positions[select], rotations[select], stamps, pose_local_to_rig_t0),
        )

    def __del__(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.close()
