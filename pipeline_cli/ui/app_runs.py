"""The run page: facts, inputs and outputs, Results, handoffs, Relaunch, tracking, charts and AlpaSim Steps."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import shlex
import urllib.parse
from pipeline_cli.core import aws as core_aws, hints, mask, prefixes
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib import launch as lib_launch
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import sources as lib_sources
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib.reader import Reader
from pipeline_cli.lib.runs import (
    RUN_SETTLE_S,
    age_s,
    identity_of,
    log_key_of,
    run_stage,
    run_step,
    state,
    where_of,
)
from pipeline_cli.lib.sfn import DIR_MACHINES, IMPROVE_MACHINE, MACHINE_STAGE, PIPELINE_MACHINES
from pipeline_cli.lib.store import KEEP, console, shared_reads
from pipeline_cli.ui.common import (
    NC,
    _VALUE_CTRL,
    _inputs,
    as_profile,
    aws_profile,
    layout,
    repo,
    run_of_uri,
    stages,
    step_word,
)
from pipeline_cli.ui.app_common import (
    BATCH,
    CANDIDATE,
    CURATE_CAPTIONS,
    FREE_FORM_COPY,
    LOG_BY_PHASE,
    NAMED_REFUSED,
    PF,
    RELAUNCH_FREE_FORM,
    RELAUNCH_NAMED_INPUTS,
    SHARED_S,
    _NUREC_SCENE,
    _held_of,
    _launch_value,
    ended_key,
    io_kind,
    io_ref,
    launch_row,
    step_name,
)
from pipeline_cli.ui.results import finish_results, results_spec
from pipeline_cli.ui.results_cosmos import _TRANSFER_EXECUTION, clip_in_scene, input_videos, scene_span
from pipeline_cli.ui.results_data import _hit_tags, read_ncore
from pipeline_cli.ui.results_flywheel import (
    CONF_STEPS,
    STEP_FRAME,
    jsonl_rows,
    read_improve,
    rollout_view,
    step_ids_ok,
    steps_asked,
    steps_index_view,
    steps_output_sha,
)
from pipeline_cli.ui.results_alpasim import MINE_TITLE
from pipeline_cli.ui.results_nurec import HARVEST_STEP, HARVESTED_USDZ, guard_stopped, harvest_kind
from pipeline_cli.ui.results_words import RESULT_MAX, _clean, _count, _plural


# Read caps of an AlpaSim run's steps (--keep-steps). A longer steps.jsonl gives its first steps; a longer index is
# not the one that run.json records
STEPS_INDEX_MAX = 4 << 20  # steps/index.json (rollout_steps.py MAX_ROLLOUTS entries)
STEPS_READ = 8 << 20  # steps.jsonl of one rollout
PATHS_READ = 8 << 20  # ego.jsonl and logged.jsonl of one rollout
NO_STEPS = "The launch ran without --keep-steps, so it kept no steps (a launch with --keep-steps keeps them, on ec2)"
STEPS_LOST = "The launch asked for its steps (--keep-steps), but run.json records no steps/: the WARNING line of its log says why"
# The Input row name of a parent that no input names, by folder (A2E_CHECKPOINT_RUN: the driver's weights)
PARENT_KEY = {"alpamayo2edgesft": "Weights"}
# `track log`'s check_record. Only track.py's log imports mlflow, so this load calls no MLflow
TR = repo.load("scripts/track.py")


# Relaunch: run.json params name → launch key (some differ: presets → PRESET). Recorded facts and outputs stay out.
# tests/test_pipeline_ui.py compares it with the names that the runners record
RELAUNCH_PARAMS = {
    "alpasim": {
        "driver": "DRIVER",
        "harmonizer": "HARMONIZER",
        "reasoning_overlay": "REASONING_OVERLAY",
        "planner_delay_ms": "PLANNER_DELAY_MS",
        "scene_ids": "SCENE_IDS",
        "suite": "SUITE",
        "scene_uuid": "SCENE_UUID",
        "scene_sha256": "SCENE_SHA256",
        "traffic": "TRAFFIC",
        "ego": "EGO",
        "renderer": "RENDERER",
        "requirement": "REQUIREMENT",
        "scene_edit": "SCENE_EDIT",
        "asset_swap": "ASSET_SWAP",
        "exclude_objects": "EXCLUDE_OBJECTS",
        "nav_text": "NAV_TEXT",
        "asset_swap_scale": "ASSET_SWAP_SCALE",
        "start_offset_us": "START_OFFSET_US",
        "scene_start_us": "SCENE_START_US",
        "front_camera": "FRONT_CAMERA",
        # recorded only with DRIVER_PLUGIN (driver_plugin.sh)
        "driver_plugin_requirements_sha256": "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
        "openscenario_tracks": "OPENSCENARIO_TRACKS",
        "wiz_extra": "WIZ_EXTRA",
        # route b: relaunch() leaves out its scene_usdz
        "transfer_auto_run": "TRANSFER_AUTO_RUN",
    },
    # AlpaGym's start_offset_us is a recorded fact: it takes no START_OFFSET_US
    "alpagym": {
        "experiment": "EXPERIMENT",
        "scene_ids": "SCENE_IDS",
        "steps": "STEPS",
        "local_usdz_dir": "LOCAL_USDZ_DIR",
        "nurec_runs": "NUREC_RUNS",
        "reward": "REWARD",
        "alpagym_overrides": "ALPAGYM_OVERRIDES",
        "init_alpagym_run": "INIT_ALPAGYM_RUN",
    },
    # depth and init are derived (AUX_ARGS, AUX_S3, NRE_OVERRIDES): never a key
    "nurec": {
        "cameras": "CAMERAS",
        "lidar": "LIDAR",
        "epochs": "EPOCHS",
        "instant_nurec": "INSTANT_NUREC",
        "harvest": "HARVEST",
        "nre_config": "NRE_CONFIG",
        "nre_overrides": "NRE_OVERRIDES",
        "resume_ckpt": "RESUME_CKPT",
    },
    # clips_window is a recorded fact, not a key
    "transfer": {
        "presets": "PRESET",
        "clips_seconds": "CLIPS_SECONDS",
        "offload_guardrail": "OFFLOAD_GUARDRAIL",
        "quality_gate": "QUALITY_GATE",
        "guidance": "GUIDANCE",
        "seed": "SEED",
        "num_steps": "NUM_STEPS",
        "prompt_text": "PROMPT_TEXT",
        "ncore_start_s": "NCORE_START_S",
        "ncore_camera": "NCORE_CAMERA",
        "ncore_seconds": "NCORE_SECONDS",
        "ncore_control": "NCORE_CONTROL",
        "ncore_lidar": "NCORE_LIDAR",
        "ncore_out": "NCORE_OUT",
        "scenario_run": "SCENARIO_RUN",
        "scenario_control": "SCENARIO_CONTROL",
    },
    "transfer-mv": {
        "presets": "PRESET",
        "offload_guardrail": "OFFLOAD_GUARDRAIL",
        "guidance": "GUIDANCE",
        "seed": "SEED",
        "num_steps": "NUM_STEPS",
        "prompt_text": "PROMPT_TEXT",
        "ncore_start_s": "NCORE_START_S",
        "mv_views": "MV_VIEWS",
        "mv_chunks": "MV_CHUNKS",
        "mv_control": "MV_CONTROL",
        "ncore_lidar": "NCORE_LIDAR",
    },
    # captioning_algorithm off → CAPTION=0 (relaunch())
    "curate": {
        "splitting_algorithm": "SPLIT_ALGO",
        "embedding_algorithm": "EMBED_ALGO",
        "captioning_algorithm": "CAPTION_ALGO",
        "limit": "LIMIT",
        "extra_args": "CURATE_ARGS",
    },
    "autolabel": {
        "score_thresh": "SCORE_THRESH",
        "frame_step": "FRAME_STEP",
        "max_frames": "MAX_FRAMES",
        "min_track_len": "MIN_TRACK_LEN",
        "lidar_id": "LIDAR_ID",
        "intensity_scale": "INTENSITY_SCALE",
        "input_z_offset": "INPUT_Z_OFFSET",
    },
    "annotation": {
        "cameras": "CAMERAS",
        "source": "SOURCE",
        "min_score": "MIN_SCORE",
        "frame_step": "FRAME_STEP",
        "max_frames": "MAX_FRAMES",
        "fps": "FPS",
    },
    "autolabel-train": {
        "epochs": "EPOCHS",
        "batch_size": "BATCH_SIZE",
        "lr": "LR",
        "frame_step": "FRAME_STEP",
        "max_frames": "MAX_FRAMES",
        "lidar_id": "LIDAR_ID",
        "points_mode": "POINTS_MODE",
    },
    # The cosmos3 stages share runs/cosmos3/ (run_stage). cosmos3-auto's clip_id, views and ncore_start_s follow from
    # WSM_RUN: no keys
    "cosmos3": {
        "presets": "PRESET",
        "context_end_s": "CONTEXT_END_S",
        "ncore_camera": "NCORE_CAMERA",
        "offload_guardrail": "OFFLOAD_GUARDRAIL",
        "quality_gate": "QUALITY_GATE",
        "seed": "SEED",
        "num_steps": "NUM_STEPS",
        "guidance": "GUIDANCE",
    },
    "cosmos3-wsm": {
        "clip_id": "CLIP_ID",
        "ncore_start_s": "NCORE_START_S",
        "views": "MV_VIEWS",
        "wsm_v3": "WSM_V3",
        "scenario_run": "SCENARIO_RUN",
        # recorded as params (run_cosmos3.sh)
        "ncore_s3": "NCORE_S3",
        "scene_map": "SCENE_MAP",
    },
    "cosmos3-auto": {
        "wsm_run": "WSM_RUN",
        "presets": "PRESET",
        "lidar_out": "LIDAR_OUT",
        "offload_guardrail": "OFFLOAD_GUARDRAIL",
        "seed": "SEED",
        "guidance": "GUIDANCE",
    },
    "cosmos3-caption": {
        "clips_prefix": "CLIPS_PREFIX",
        "camera": "CAMERA",
        "max_clips": "MAX_CLIPS",
        "offload_guardrail": "OFFLOAD_GUARDRAIL",
    },
    "cosmos3-transfer": {
        "presets": "PRESET",
        "offload_guardrail": "OFFLOAD_GUARDRAIL",
        "quality_gate": "QUALITY_GATE",
        "guidance": "GUIDANCE",
        "seed": "SEED",
        "num_steps": "NUM_STEPS",
        "prompt_text": "PROMPT_TEXT",
        "input": "INPUT",
        "ncore_start_s": "NCORE_START_S",
        "ncore_camera": "NCORE_CAMERA",
        "ncore_seconds": "NCORE_SECONDS",
        "ncore_control": "NCORE_CONTROL",
        "ncore_lidar": "NCORE_LIDAR",
        "ncore_out": "NCORE_OUT",
    },
    "alpamayo-export": {"seed": "SEED", "write_plugin": "WRITE_PLUGIN"},
    "nurec-render": {"harmonize": "HARMONIZE"},
    # hours is recorded only when given (run_nurec_serve.sh)
    "nurec-serve": {
        "nurec_run": "NUREC_RUN",
        "nurec_runs": "NUREC_RUNS",
        "idle_minutes": "IDLE_MINUTES",
        "hours": "HOURS",
    },
    "alpasim-env": {
        "nurec_runs": "NUREC_RUNS",
        "cameras": "CAMERAS",
        "idle_minutes": "IDLE_MINUTES",
        "max_episodes": "MAX_EPISODES",
    },
    "rollout-judge": {
        "source_run": "SOURCE_RUN",
        "votes": "VOTES",
        "milestones": "MILESTONES",
        "order_check": "ORDER_CHECK",
        "reuse": "REUSE",
        "max_rollouts": "MAX_ROLLOUTS",
    },
}
# Runner defaults are not filled: the run is the same and passes on every backend (Batch takes no TRAFFIC, EGO or
# RENDERER: stages.BATCH_ENV)
RELAUNCH_DEFAULTS = {
    "alpasim": {"TRAFFIC": "replay", "EGO": "closed", "RENDERER": "nurec", "KEEP_STEPS": "0"},
    "alpagym": {"REWARD": "progress_safety"},  # HyperPod takes no REWARD (stages.HYPERPOD_ENV)
    "alpamayo-export": {"WRITE_PLUGIN": "0"},
    "transfer": {"NCORE_OUT": "0"},
    "cosmos3-transfer": {"NCORE_OUT": "0"},
    "rollout-judge": {"MILESTONES": "auto", "ORDER_CHECK": "0", "REUSE": "1"},
}
# Runners that record every given key once they record this param: no key to fill then means the stage defaults
RELAUNCH_COMPLETE = {"alpamayo-export": "checkpoint_source"}
# Cap of a generate run's Transfer runs whose state is read (one run.json each); the rest keep Started
GENERATE_STATES = 40


def _transfer_summary(n: int, kinds: list[str]) -> dict | None:
    """A generate run's Outcome from its n Transfer runs' read states: failed, else running, else succeeded, or None."""
    if not kinds:
        return None
    job = "Transfer job" if n == 1 else "Transfer jobs"
    failed, running = kinds.count("failed"), kinds.count("running")
    if failed:
        return {"kind": "failed", "word": f"{failed} of {n} {job} failed"}
    if running:
        return {"kind": "running", "word": f"{running} of {n} {job} running"}
    return {"kind": "ok", "word": f"{n} {job} succeeded"} if kinds.count("ok") == n else None


# Failure sets that a training batch's Next lists, newest first (each mine makes one)
MINED_SHOWN = 3
# Keys that the runner records as no param, read from run.json request.params (KEEP_STEPS is only the output
# rollout_steps)
RELAUNCH_REQUEST = {"alpasim": ("KEEP_STEPS",)}
# Inputs recorded late (driver_plugin.sh, after download): without an input record they come from request.params,
# with the same pin rules. A recorded input wins
RELAUNCH_REQUEST_INPUTS = {"alpasim": ("DRIVER_WEIGHTS", "DRIVER_DATA")}
# run.json inputs[] name (before the : of clip:<uuid>) → (launch key, how). how: uri (the s3:// URI), prefix (up to its
# last /), run (its run ID), clip (the <uuid>), clips (the <uuid>s, space-joined). Weights need a pin (RELAUNCH_PINS)
RELAUNCH_INPUTS = {
    "alpasim": {
        "scene_usdz": ("SCENE_USDZ", "uri"),
        "alpagym_driver": ("ALPAGYM_RUN", "run"),
        "scene_map": ("SCENE_MAP", "uri"),
        "openscenario": ("OPENSCENARIO", "uri"),
        "driver_plugin": ("DRIVER_PLUGIN", "uri"),
        "driver_weights": ("DRIVER_WEIGHTS", "uri"),
        "driver_data": ("DRIVER_DATA", "uri"),
    },
    "alpagym": {
        "scene_usdz": ("NUREC_RUN", "run"),
        "scene_map": ("SCENE_MAP", "uri"),
        "reward_file": ("REWARD_FILE", "uri"),
    },
    "nurec": {"clip": ("CLIP_ID", "clip"), "dataset": ("DATASET_S3", "uri"), "aux": ("AUX_S3", "uri")},
    "transfer": {"clip": ("CLIP_ID", "clip"), "ncore": ("NCORE_S3", "uri")},
    "transfer-mv": {"clip": ("CLIP_ID", "clip"), "ncore": ("NCORE_S3", "uri"), "mv-control": ("MV_CONTROL_S3", "uri")},
    "autolabel": {
        "clip": ("CLIP_ID", "clip"),
        "ncore": ("DATASET_S3", "uri"),
        "points": ("POINTS_S3", "uri"),
        "checkpoint": ("CHECKPOINT_S3", "uri"),
        "model_config": ("MODEL_CONFIG_S3", "uri"),
    },
    "annotation": {"autolabel": ("AUTOLABEL_RUN", "run"), "clip": ("CLIP_ID", "clip"), "ncore": ("DATASET_S3", "uri")},
    "autolabel-train": {
        "ncore": ("DATASET_S3", "uri"),
        "initial_checkpoint": ("CHECKPOINT_S3", "uri"),
        "model_config": ("MODEL_CONFIG_S3", "uri"),
        "reviewed-labels": ("LABELS_S3", "prefix"),
        "train": ("TRAIN_CLIPS", "clips"),
        "eval": ("EVAL_CLIPS", "clips"),
    },
    # cosmos3's clip:<id> is a CLIPS mp4, not CLIP_ID. Validate checks a negative prompt's content and size again
    "cosmos3": {"ncore": ("NCORE_S3", "uri"), "negative-prompt": ("NEGATIVE_PROMPT_S3", "uri")},
    "cosmos3-auto": {"captions": ("CAPTIONS_S3", "uri"), "negative-prompt": ("NEGATIVE_PROMPT_S3", "uri")},
    # a CLIPS mp4's clip:<id> fails CLIP_ID's format and is dropped
    "cosmos3-transfer": {"clip": ("CLIP_ID", "clip"), "ncore": ("NCORE_S3", "uri")},
    "alpamayo-export": {"checkpoint": ("ALPAMAYO_CHECKPOINT", "uri"), "eval": ("EVAL_CLIPS", "clips")},
    # a NUREC_RUN run records its scene too: SCENE_USDZ gives the same one
    "nurec-render": {"scene": ("SCENE_USDZ", "uri"), "rig": ("RIG_JSON", "uri")},
    # its scenes are NUREC_RUNS, a param: its scene_usdz inputs are no key
    "alpasim-env": {"reward_file": ("REWARD_FILE", "uri"), "scene_map": ("SCENE_MAP", "uri")},
}
# Weights key → (its sha256 pin key, models[] name). The pin comes from the input record or models[]: weights are never
# relaunched with the default pin
RELAUNCH_PINS = {
    "CHECKPOINT_S3": ("CHECKPOINT_SHA256", lambda uri: "centerpoint:" + uri.rsplit("/", 1)[-1]),
    "ALPAMAYO_CHECKPOINT": (
        "ALPAMAYO_CHECKPOINT_SHA256",
        lambda uri: "alpamayo-r1-finetune:" + uri.rstrip("/").rsplit("/", 1)[-1],
    ),
    # pin from the input record only (no models[] entry)
    "REWARD_FILE": ("REWARD_FILE_SHA256", lambda uri: ""),
    # the launch needs its pin (stages.alpasim_plugin_errors)
    "DRIVER_PLUGIN": ("DRIVER_PLUGIN_SHA256", lambda uri: ""),
    # pickled weights run code when loaded: without a pin they are named, not filled
    "DRIVER_WEIGHTS": ("DRIVER_WEIGHTS_SHA256", lambda uri: ""),
}
# Optional pins: filled from the input record's sha256 when it has one
RELAUNCH_INPUT_PINS = {"DRIVER_DATA": "DRIVER_DATA_SHA256"}
# Run page text in place of a relaunch (App.run)
GUARD_STOP_SAY = (
    "The Cosmos guardrails stopped this run (guard_proxy: STOP), which is a security stop, so this page offers no "
    "relaunch. Read why in wizard-output.log first"
)
# A relaunch line could send preset files' names only as deployed presets, so another preset would run
PRESET_FILE_SAY = (
    "This run used preset files of your own (launch transfer --preset-file), which a relaunch line cannot send, so this "
    "page offers no relaunch. Launch it again with the same files: Parameters has the sha256 of each (preset_sha256)"
)
# The head's line in Copy CLI command's place (a failed run's What went wrong says it); PRESET_FILE_SAY is its title
PRESET_FILE_HEAD = "No relaunch: it ran preset files of your own"


def preset_file_run(doc) -> bool:
    """A Transfer run.json that took preset files (preset_source, PRESET_FILES). Not text: True (fail closed)."""
    doc = doc if isinstance(doc, dict) else {}
    raw = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    req = doc.get("request") if isinstance(doc.get("request"), dict) else {}
    asked = req.get("params") if isinstance(req.get("params"), dict) else {}
    src = raw.get("preset_source", "")
    return not isinstance(src, str) or "=preset-file" in src or bool(asked.get("PRESET_FILES"))


# The revision key of a clips input (alpamayo-export eval:<uuid>)
RELAUNCH_REVISION = {("alpamayo-export", "EVAL_CLIPS"): "HF_DATASET_REV"}
# Page texts say what the operator does, never a file name. This one: Parameters' why of a free-form key
FREE_FORM_WHY = "free text, so it is not filled in: check it before you add it"
# A left-out key's short why on Launch's # line (run.js namedLines) and under a relaunch line (relaunch_notes)
RELAUNCH_NOTE_WHY = {"AUX_S3": "given aux data, for the same start with depth supplied"}
FREE_FORM_NOTE = "free text"
FREE_FORM_SAY = "its value is free text, so it is not filled in"
# Added under a relaunch line when the continue line sends the key. Launch's # line never says it: Launch has no
# continue
RESUME_NOTE = "; continuing this run sends it"
REFUSED_WHAT = {"AUX_S3": "given aux data"}
# Why Continue is off: it sends a refused named location (the button shows disabled, with no continue line)
RESUME_OFF = "Continue is off: its {} {} is outside the allowed locations, so a launch refuses it."
RESUME_OFF_WHAT = {"AUX_S3": "aux data"}
# Why Continue is off when its line fails the launch checks for another reason (no resume_cmd)
RESUME_CHECKS_OFF = "Continue is off: its recorded values do not pass the launch checks."


def free_form_shown(v) -> str:
    """A left-out key's value on Launch's # line and in the copy box: one printable line, else FREE_FORM_COPY.
    A control character would end the # line and leave the rest outside the comment."""
    return v if isinstance(v, str) and v and v.isprintable() else FREE_FORM_COPY


# The launch key that set a NuRec run's depth or init (run_nurec.sh records both). Any other depth comes from
# AUX_ARGS --depth-backend, any other init from NRE_OVERRIDES
START_FROM = {("depth", "supplied"): "AUX_S3", ("init", "instant-nurec"): "INSTANT_NUREC"}
START_OTHER = {"depth": ("none", "AUX_ARGS"), "init": ("default", "NRE_OVERRIDES")}
# The start in words, as parts.js START_KEY and START_WORD. Other names (depthanythingv2, random) stay as recorded
START_KEY_WORDS = {"depth": "camera depth", "init": "background"}
START_WORDS = {
    "depth": {"none": "off", "supplied": "supplied"},
    "init": {
        "default": "recipe default",
        "lidar_rig_trajectory": "lidar along the rig path",
        "instant-nurec": "InstantNuRec seed",
    },
}


def start_said(fact: dict) -> str:
    """A nurec_start fact in words: "camera depth off", "camera depth not recorded"."""
    key = START_KEY_WORDS.get(fact["key"], fact["key"])
    v = fact.get("value")
    return f"{key} {START_WORDS.get(fact['key'], {}).get(v, v)}" if v else f"{key} not recorded"


def start_from(key: str, value: str) -> str | None:
    """The launch key that set this depth or init value, or None for the runner's own value."""
    own, other = START_OTHER[key]
    return START_FROM.get((key, value)) or (other if value != own else None)


# NEXT key forms besides the launch keys' own: dir:<folder/> (under the run's prefix, if a file is listed there) and
# value:<v> (fixed). ask: keys always named in a # line
_HANDOFF_DIR = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*/")
# The run-reference rules of the target's Validate and bin/run-gpu.sh (stages.py). A named key counts as given
HANDOFF_RUN_RULES = {
    "WSM_RUN": lambda params, doc, named: stages.wsm_run_errors(doc, {**named, **params}),
    "MV_CONTROL_S3": lambda params, doc, named: stages.wsm_control_errors(params, doc),
}
NEXT = {
    "nurec": [
        {"label": "AlpaSim on this scene", "stage": "alpasim", "keys": {"NUREC_RUN": "run"}, "needs": (_NUREC_SCENE,)},
        # HARVEST=1: the operator picks the ASSET_SWAP object. The row cannot set SCENE_EDIT=1: the checks refuse it
        # without an edit (stages.scene_edit_errors)
        {
            "label": "AlpaSim with a harvested asset",
            "stage": "alpasim",
            "keys": {"SCENE_USDZ": f"key:{HARVESTED_USDZ}"},
            "needs": (re.escape(HARVESTED_USDZ), r"harvest/assets/.+\.ply"),
            "ask": {
                "ASSET_SWAP": "with SCENE_EDIT=1, <object>:<asset>, an object of the scene that takes the look of a "
                "harvested asset (Asset harvest lists the assets by track)"
            },
        },
    ],
    "alpagym": [
        {
            "label": "AlpaSim with these weights",
            "stage": "alpasim",
            "keys": {"ALPAGYM_RUN": "run"},
            "needs": (r"driver/.+",),
        }
    ],
    # a points-only auto-label has no cameras: run_annotation.sh stops on the instance
    "autolabel": [
        {
            "label": "Review videos",
            "stage": "annotation",
            "keys": {"AUTOLABEL_RUN": "run"},
            "needs": (r"manifest\.json", r"cuboids\.json", r"detections\.jsonl"),
            "skip": ("points",),
        }
    ],
    "autolabel-train": [
        {
            "label": "Auto-label with this checkpoint",
            "stage": "autolabel",
            "keys": {"CHECKPOINT_S3": "key:checkpoint.pth", "CHECKPOINT_SHA256": "param:checkpoint_sha256"},
            "needs": (r"checkpoint\.pth",),
            "name": {
                "model_config": (
                    "MODEL_CONFIG_S3",
                    "trained with a model config of its own (see its recorded inputs): set the same one",
                )
            },
        }
    ],
}

# Charts of a run's CSV / TSV files with a step or time column. Roles come from the first CHART_PEEK bytes; earlier x
# candidates win. index is a GPU number (nvidia-smi) only on a time axis with at most CHART_GROUPS values
CHART_SEP = {".csv": ",", ".tsv": "\t"}
CHART_X = (
    ("step", False),
    ("global_step", False),
    ("iteration", False),
    ("epoch", False),
    ("time", True),
    ("timestamp", True),
    ("wall_time", True),
)
CHART_GROUP = "index"
CHART_PEEK = 4096
CHART_FILES = 20  # CSVs per run whose header is read
# A running run's phase: the last "[PHASE +Ns] <phase>" log line of the runners' phase(). Only the last PHASE_PEEK
# bytes are read
PHASE_PEEK = 4096
_PHASE_LINE = re.compile(r"^\[PHASE(?: \+\d+s)?(?: \d\d:\d\d:\d\d)?\] (.+)$")
_UNIT_HEAD = re.compile(r"\s*\[[^\]]*\]$")  # the unit in an nvidia-smi header (memory.used [MiB])
# The log that a failed run's reason names (as js/parts.js plainWhy), and its tail's error line: the last exception,
# else the last error or fatal line
_SEE_LOG = re.compile(r"\(see ([\w.-]+\.log)\b", re.I)
# a bare AssertionError too, not the shutdown note "Exception ignored in: …"
_EXC_LINE = re.compile(r"^[\w.]*(?:Error|Exception)\b(?! ignored in)")
_ERROR_LINE = re.compile(r"(?<!\d )(?<!no )\b(?:error|fatal)\b", re.I)
# Separate integer and fraction groups: long digit runs do not backtrack (as js/graphs.js NUM_CELL)
_NUM_CELL = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?: ?(?:%|[KMGT]iB|W|MHz))?$")
CHART_GROUPS = 16  # most distinct values for a GPU-number column (index); more means row numbers
# As scripts/track.py STAGES (tests/test_pipeline_ui.py compares them)
TRACKED_DIRS = ("alpasim", "alpagym", "alpamayo2edge")

# Desktop commands of a run: IDs as the tools' RUN_RE (scripts/desktop/lib/frames.sh), starting with a letter or digit
# so never a flag. Values go in unquoted: run IDs, listed keys and fixed text, never file content. A variants
# execution name is in pai-fiftyone's format
DESK_RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
DESK_EXECUTION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")


def csv_chart(text: str, sep: str = ",") -> dict | None:
    """The chart roles of a CSV start (x, time, group, series, header), or None without a numeric column.
    Only lines that end in a newline count: the last one may be cut."""
    lines = text.split("\n")[:-1] if "\n" in text else []
    lines = [ln.rstrip("\r") for ln in lines if ln.strip()]
    if len(lines) < 2:
        return None
    cell = lambda c: c.strip().strip('"').strip()  # noqa: E731
    header = [cell(c) for c in lines[0].split(sep)]
    names = [_UNIT_HEAD.sub("", c).lower() for c in header]
    x = next(((names.index(n), t) for n, t in CHART_X if n in names), None)
    if x is None:
        return None
    xs = {i for i, n in enumerate(names) if n in dict(CHART_X)}
    index = names.index(CHART_GROUP) if CHART_GROUP in names else None
    series = [i for i in range(len(header)) if i not in xs and i != index]
    rows = [[cell(c) for c in ln.split(sep)] for ln in lines[1:]]
    rows = [r for r in rows if len(r) == len(header)]
    group = index if index is not None and x[1] and len({r[index] for r in rows}) <= CHART_GROUPS else None
    if not any(_NUM_CELL.match(r[i]) for r in rows for i in series):
        return None
    return {"x": x[0], "time": x[1], "group": group, "series": series, "header": header, "sep": sep}


def tracker_link(template: str, d: str, run_id: str) -> str:
    q = lambda s: urllib.parse.quote(s, safe="")  # noqa: E731
    return template.replace("{dir}", q(d)).replace("{run_id}", q(run_id))


def _pin(doc: dict, key: str, entry: dict) -> str | None:
    """The sha256 pin of weights: the input record's, else that of the s3 models[] entry of the same name."""
    if re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256") or "")):
        return entry["sha256"]
    name = RELAUNCH_PINS[key][1](entry["uri"])
    for m in doc.get("models") or []:
        rev = (
            str(m.get("revision") or "")
            if isinstance(m, dict) and m.get("name") == name and m.get("source") == "s3"
            else ""
        )
        if re.fullmatch(r"sha256:[0-9a-f]{64}", rev):
            return rev[len("sha256:") :]
    return None


def unrecorded_identity(rl: dict) -> list[str]:
    """The identity keys that Continue cannot fill: not in run.json and not in this relaunch. A free-form key counts
    only by its name row: an older run, or one that ended early, may not record it."""
    st = rl["stage"]
    recorded = {k for k in RELAUNCH_PARAMS.get(st, {}).values() if k not in RELAUNCH_FREE_FORM}
    recorded |= {k for k, _ in RELAUNCH_INPUTS.get(st, {}).values()}
    recorded |= {pin for k, (pin, _) in RELAUNCH_PINS.items() if k in recorded}
    seen = set(rl.get("params") or {}) | {n["key"] for n in rl.get("named") or []} | set(rl.get("empty") or ())
    return [k for k in stages.RESUME_IDENTITY_ENV.get(st, ()) if k not in recorded and k not in seen]


def relaunch(d: str, doc) -> dict | None:
    """Launch with these parameters: the stage, the keys to fill, and those named instead (free values, unpinned
    weights). Without run.json, the stage only. None (no button) for an unknown stage or a preset-file Transfer run."""
    doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else {}
    raw = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    stage = run_stage(d, raw)
    if not stage or (stage == "transfer" and preset_file_run(doc)):
        return None
    allowed = stages.STAGES[stage]["env"]
    defaults = RELAUNCH_DEFAULTS.get(stage, {})
    params: dict[str, str] = {}
    named: list[dict] = []

    def put(key: str, val: str) -> None:
        if key in RELAUNCH_FREE_FORM:
            # shown and note: its # line on Launch (run.js namedLines)
            named.append(
                {"key": key, "value": val, "why": FREE_FORM_WHY, "note": FREE_FORM_NOTE, "shown": free_form_shown(val)}
            )
        elif key in RELAUNCH_NAMED_INPUTS:
            # AUX_S3 has no format: an unprintable value (U+2028) would break its # line too
            shown = free_form_shown(val)
            named.append(
                {
                    "key": key,
                    "value": val,
                    "why": RELAUNCH_NAMED_INPUTS[key],
                    "note": RELAUNCH_NOTE_WHY.get(key, RELAUNCH_NAMED_INPUTS[key]),
                    **({"shown": shown} if shown != val else {}),
                }
            )
        elif key in allowed and defaults.get(key) != val:
            params[key] = val

    def fill(key: str, val: str, e: dict) -> None:  # e: the input record
        if key in RELAUNCH_PINS:  # never with the default pin
            pin = _pin(doc, key, e)
            if not pin:
                named.append(
                    {"key": key, "value": val, "why": "no sha256 pin is recorded for it, so it is not filled in"}
                )
                return
            params[RELAUNCH_PINS[key][0]] = pin
        put(key, val)
        if key in RELAUNCH_INPUT_PINS and (pin := _launch_value(RELAUNCH_INPUT_PINS[key], e.get("sha256"))):
            put(RELAUNCH_INPUT_PINS[key], pin)

    table = RELAUNCH_PARAMS.get(stage, {})
    defaulted = overrides_defaulted(raw)
    for k, v in raw.items():
        key = table.get(str(k))
        val = _launch_value(key, v) if key else None
        if stage == "curate" and key == "CAPTION_ALGO" and v == "off":
            key, val = "CAPTION", "0"
        # recipe-default overrides go back as nothing: sent, the new run would record them as given
        if val and not (key == "NRE_OVERRIDES" and defaulted):
            put(key, val)
    req = doc.get("request") if isinstance(doc.get("request"), dict) else {}
    asked = req.get("params") if isinstance(req.get("params"), dict) else {}
    for key in RELAUNCH_REQUEST.get(stage, ()):
        if val := _launch_value(key, asked.get(key)):
            put(key, val)
    # only a transfer run that recorded ncore_* had an NCore input
    ncore = stage == "transfer" and ("ncore_camera" in raw or "ncore_start_s" in raw)
    inputs = RELAUNCH_INPUTS.get(stage, {}) if stage != "transfer" or ncore else {}
    entries = [e for e in _inputs(doc) if isinstance(e, dict) and isinstance(e.get("uri"), str)]
    # on a label set, train: / eval: are its columns, not TRAIN_CLIPS / EVAL_CLIPS
    labelled = any(str(e.get("name")) == "reviewed-labels" for e in entries)
    many: dict[str, list[str]] = {}
    revs: dict[str, set[str]] = {}
    for e in entries:
        name, uri = str(e.get("name") or ""), e["uri"]
        key, how = inputs.get(name.split(":", 1)[0] if ":" in name else name, (None, None))
        if key not in allowed or (key == "AUX_S3" and "aux_reused_from" in raw):
            continue
        if how == "clips":
            uuid = name.split(":", 1)[1] if ":" in name else ""
            if not (labelled and key in ("TRAIN_CLIPS", "EVAL_CLIPS")) and re.fullmatch(
                stages.FORMATS["CLIP_ID"], uuid
            ):
                many.setdefault(key, []).append(uuid)
                revs.setdefault(key, set()).add(str(e.get("revision") or ""))
            continue
        if how == "uri":
            val = uri if uri.startswith("s3://") else None
        elif how == "prefix":
            val = uri[: uri.rindex("/") + 1] if uri.startswith("s3://") else None
        elif how == "run":
            got = run_of_uri(uri)
            val = got["run_id"] if got else None
        else:  # clip
            val = name.split(":", 1)[1] if ":" in name else None
        val = _launch_value(key, val)
        if val:
            fill(key, val, e)
    for key in RELAUNCH_REQUEST_INPUTS.get(stage, ()):  # a recorded input wins (filled or named)
        if key not in allowed or key in params or key in {n["key"] for n in named}:
            continue
        pin_key = RELAUNCH_PINS[key][0] if key in RELAUNCH_PINS else RELAUNCH_INPUT_PINS[key]
        if val := _launch_value(key, asked.get(key)):
            fill(key, val, {"uri": val, "sha256": asked.get(pin_key)})
    for key, uuids in many.items():
        val = _launch_value(key, " ".join(dict.fromkeys(uuids)))
        if val:
            put(key, val)
            rev_key = RELAUNCH_REVISION.get((stage, key))
            rev = next(iter(revs[key])) if len(revs[key]) == 1 else ""
            if rev_key and _launch_value(rev_key, rev):
                put(rev_key, rev)
    if ncore and {"CLIP_ID", "NCORE_S3"} & set(params):
        params["INPUT"] = "ncore"
    # ncore_lidar is recorded on a CLIP_ID too: NCORE_LIDAR goes back only where its rules allow it
    if "NCORE_LIDAR" in params:
        rest = {k: v for k, v in params.items() if k != "NCORE_LIDAR"}
        if set(stages.rule_errors(stage, params)) - set(stages.rule_errors(stage, rest)):
            params.pop("NCORE_LIDAR")
    # with NUREC_RUNS, each scene's input is one of them, not NUREC_RUN
    if "NUREC_RUNS" in params:
        params.pop("NUREC_RUN", None)
    # route b: the runner refuses SCENE_USDZ with TRANSFER_AUTO_RUN; the relaunch builds the scene again
    if stage == "alpasim" and "TRANSFER_AUTO_RUN" in params:
        params.pop("SCENE_USDZ", None)
    named += _unfilled_inputs(stage, params, named, entries)
    out = {"stage": stage, "params": params, "named": named}
    # run_nurec.sh records nre_overrides only when set: with init and none of the operator's, Continue sets none
    if stage == "nurec" and "init" in raw and ("nre_overrides" not in raw or defaulted):
        out["empty"] = ["NRE_OVERRIDES"]
    return out


def input_refusal(stage: str, params: dict, why: str) -> str:
    """A relaunch's refusal when its record fills no key of a one_of set (a Transfer run's CLIPS): that refusal alone,
    without the rules that need the set too. Any other refusal stays."""
    spec = stages.STAGES.get(stage) or {}
    if why != f"{stage}: " + "; ".join(stages.rule_errors(stage, params)):
        return why  # another check failed first (a format, a required key)
    # only sets of plain keys (an item can be a list or KEY=value)
    plain = [g for g in spec.get("one_of", []) if all(isinstance(i, str) and "=" not in i for i in g)]
    unset = {i for g in plain if not set(g) & set(params) for i in g}
    keys = lambda items: {k for i in items for k in ([i] if isinstance(i, str) else i)}  # noqa: E731
    drop = {k.split("=")[0] for k, items in spec.get("needs", {}).items() if unset & keys(items)}
    rest = stages.rule_errors(stage, {k: v for k, v in params.items() if k not in drop}) if drop else []
    return f"{stage}: " + "; ".join(rest) if rest else why


def refusal_words(stage: str, why: str) -> str:
    """A relaunch's refusal in `launch <stage>` words: no stage name or repository path, env keys as their flags.
    why itself goes in the line's title."""
    text = re.sub(
        r" \((?:docs|scripts|stacks|containers|bin|pipeline_cli)/[^()]*\)", "", why.removeprefix(f"{stage}: ")
    )
    return lib_launch.flag_text(text, lib_launch.stage_rows(stage)) if stage in stages.STAGES else text


def overrides_defaulted(raw: dict) -> bool:
    """A NuRec run.json records its NRE_OVERRIDES as the recipe's default (nre_overrides_given false)."""
    return raw.get("nre_overrides_given") in ("false", False)


def filled_from(rl: dict, doc) -> list[str]:
    """The run.json params names that filled launch keys; Parameters names only the rest, as "also …"."""
    raw = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
    table = RELAUNCH_PARAMS.get(rl["stage"], {})
    keys = set(rl["params"]) | {n["key"] for n in rl["named"]}
    return [
        str(k) for k in raw if table.get(str(k)) in keys or (table.get(str(k)) == "CAPTION_ALGO" and "CAPTION" in keys)
    ]


def nurec_start(doc) -> list[dict]:
    """A NuRec run's depth and init facts, each with from (the launch key that set it) or default (the recipe's
    overrides), then a reused_from fact for reused aux data. [] without params or for a harvest only."""
    doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else {}
    raw = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    if not raw or raw.get("harvest_only") == "1":
        return []
    out: list[dict] = []
    for key in ("depth", "init"):
        v = raw.get(key)
        if not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", v):
            out.append({"key": key})
            continue
        fact = {"key": key, "value": v}
        src = start_from(key, v)
        # lidar_rig_trajectory without NRE_OVERRIDES is the runner's own start (nurec_seed_init). Checked first: such
        # a run also records nre_overrides_given false
        if key == "init" and v == "lidar_rig_trajectory" and "nre_overrides" not in raw:
            src = None
            fact["note"] = (
                "the runner's fallback, as InstantNuRec gave no seed"
                if raw.get("instant_nurec") == "1"
                else "the runner's default, not given at the launch"
            )
        # the recipe's default overrides are not the operator's
        elif src == "NRE_OVERRIDES" and overrides_defaulted(raw):
            src, fact["default"] = None, True
        if src:
            fact["from"] = src
        if src == "AUX_S3":
            uri = next((e.get("uri") for e in _inputs(doc) if isinstance(e, dict) and e.get("name") == "aux"), None)
            if _launch_value("AUX_S3", uri):
                fact["uri"] = uri
        out.append(fact)
    src = raw.get("aux_reused_from")
    if isinstance(src, str) and prefixes.RUN_ID.fullmatch(src):
        out.append({"key": "aux", "reused_from": src})
    return out


def relaunch_notes(rl: dict, doc) -> list[dict]:
    """What a relaunch line leaves out, as text under it, never in what Copy copies: per key its reason and copy (the
    flag with the quoted value). A multi-line free-form value or a refused location gets no copy."""
    rows = lib_launch.rows_of(rl["stage"])
    flags = {r.env: r.flag for r in rows}
    sent = (rl.get("resume") or {}) if rl.get("resume_cmd") else {}
    out = []
    for n in rl.get("named") or []:
        key, val = n["key"], n.get("value") or ""
        flag = flags.get(key) or lib_launch.Row(key).flag
        why = (FREE_FORM_SAY if key in RELAUNCH_FREE_FORM else n.get("note") or n["why"]) + (
            RESUME_NOTE if key in sent else ""
        )
        say = f"This command leaves out {flag}: {lib_launch.flag_text(why, rows)}."
        if n.get("refused"):
            out.append({"say": say})
        elif val and free_form_shown(val) == FREE_FORM_COPY:
            out.append({"say": f"{say} Copy it from Parameters, check it, then add it as {flag}."})
        elif n.get("folder"):
            # a folder to look in, not a value (_unfilled_inputs)
            out.append(
                {"say": f"{say} Add it with the inputs to use under this folder:", "copy": f"{flag} {shlex.quote(val)}"}
            )
        else:
            out.append({"say": f"{say} Check it, then add it:", "copy": f"{flag} {shlex.quote(val)}" if val else flag})
    raw = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
    src = raw.get("aux_reused_from")
    if rl["stage"] == "nurec" and isinstance(src, str) and prefixes.RUN_ID.fullmatch(src):
        out.append({"say": f"Aux data: reused from nurec/{src} by its aux identity. A relaunch looks for it again."})
    return out


def _unfilled_inputs(stage: str, params: dict, named: list[dict], entries: list[dict]) -> list[dict]:
    """Unfilled required location keys: a # line names the common folder of the recorded s3:// inputs, never sent (the
    operator checks and writes it). scene-clip: inputs do not count: they are no inputs to fill in."""
    uris = [
        e["uri"]
        for e in entries
        if e["uri"].startswith("s3://")
        and not _VALUE_CTRL.search(e["uri"])
        and not str(e.get("name") or "").startswith("scene-clip:")
    ]
    common = os.path.commonprefix(uris) if uris else ""
    common = common[: common.rfind("/") + 1]
    if not re.fullmatch(r"s3://[^/]+/[^/].*/", common) or ".." in common or len(common) > 1024:
        return []
    spec, have = stages.STAGES[stage], set(params) | {n["key"] for n in named}
    out = []
    for group in [[k] for k in spec.get("required") or []] + [list(g) for g in spec.get("one_of") or []]:
        key = next((k for k in group if k in stages.S3_PREFIX or k in ("CLIPS", "CLIPS_PREFIX")), None)
        if key and not have & set(group):
            out.append(
                {
                    "key": key,
                    "value": common,
                    "why": f"Launch leaves it empty; the run read {len(uris)} "
                    f"input{'s' if len(uris) != 1 else ''} under this folder, so check "
                    "it and fill it in",
                    "note": f"the run read {len(uris)} input{'s' if len(uris) != 1 else ''} under this folder",
                    # not a value: App.run never calls it refused (a value under it can pass)
                    "folder": True,
                }
            )
            have.add(key)
    return out


def handoffs(
    d: str, run_id: str, doc, names: set[str], bucket: str, entries=None, prefix: str | None = None
) -> list[dict]:
    """Use in rows (NEXT, or entries) of a SUCCEEDED run. names: the files under its prefix. A row holds only values
    that the target's checks pass."""
    doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else {}
    raw = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    producer = run_stage(d, raw)
    if not producer or doc.get("status") != "SUCCEEDED" or not prefixes.RUN_ID.fullmatch(run_id or "") or not bucket:
        return []
    recorded = {str(e.get("name") or "").split(":", 1)[0] for e in _inputs(doc) if isinstance(e, dict)}
    base = prefix or layout.run_prefix(d, run_id)
    out = []
    for n in NEXT.get(producer, ()) if entries is None else entries:  # entries: a reader's next (same form)
        target, keys = n.get("stage"), n.get("keys")
        if (
            target not in stages.STAGES
            or not isinstance(keys, dict)
            or not keys
            or recorded & set(n.get("skip", ()))
            or not all(any(re.fullmatch(p, k) for k in names) for p in n.get("needs", ()))
        ):
            continue
        params: dict[str, str | None] = {}
        for key, how in keys.items():
            how = how if isinstance(how, str) else ""
            val = None
            if how == "run":
                val = run_id
            elif how.startswith("key:") and how[4:] in names:
                val = f"s3://{bucket}/{base}{how[4:]}"
            elif (
                how.startswith("dir:") and _HANDOFF_DIR.fullmatch(how[4:]) and any(k.startswith(how[4:]) for k in names)
            ):
                val = f"s3://{bucket}/{base}{how[4:]}"
            elif how.startswith("param:"):
                val = raw.get(how[6:])
            elif how.startswith("value:"):
                val = how[6:]
            params[key] = val
        named = [{"key": k, "why": why} for inp, (k, why) in (n.get("name") or {}).items() if inp in recorded]
        named += [
            {"key": k, "why": _clean(why, 400)}
            for k, why in (n.get("ask") or {}).items()
            if isinstance(why, str) and k in stages.STAGES[target]["env"]
        ]
        row = launch_row(n.get("label") or target, target, params, bucket, named)
        given = {x["key"]: "named" for x in row["named"]} if row else {}
        if row and not any(
            rule(row["params"], doc, given) for k, rule in HANDOFF_RUN_RULES.items() if k in row["params"]
        ):
            # before: what to check first; see: where on the page
            row.update({k: _clean(n[k], 200) for k in ("before", "see") if isinstance(n.get(k), str) and n[k]})
            out.append(row)
    return out


# Use in after an NCore conversion is copied. needs: at least one sensor of that kind
NCORE_NEXT = (
    {
        "label": "NuRec on this sequence",
        "stage": "nurec",
        "keys": ("DATASET_S3", "CAMERAS", "LIDAR"),
        "needs": "cameras",
    },
    {"label": "Auto-label this sequence", "stage": "autolabel", "keys": ("DATASET_S3", "LIDAR_ID"), "needs": "lidars"},
)


def ncore_handoffs(plan: dict, bucket: str) -> list[dict]:
    """A copied NCore sequence (plan dataset) → NuRec and auto-label launch rows."""
    lids = plan["lidars"]
    values = {
        "DATASET_S3": f"s3://{bucket}/{plan['dataset']}",
        "CAMERAS": ",".join(plan["cameras"]),
        "LIDAR": lids[0] if lids else "none",
        "LIDAR_ID": lids[0] if lids else None,
    }
    rows = [
        launch_row(n["label"], n["stage"], {k: values[k] for k in n["keys"]}, bucket)
        for n in NCORE_NEXT
        if plan[n["needs"]]
    ]
    return [r for r in rows if r]


def desktop_cmds(
    where: str, d: str, run_id: str, state: str, info: dict, doc, names: set[str], prefix: str = ""
) -> dict | None:
    """The desktop commands of a finished run whose listing holds the files that the tool reads, else None.
    pai-fiftyone load refuses a points-only auto-label."""
    if not DESK_RUN.fullmatch(run_id or "") or state == "running":
        return None
    inputs = doc.get("inputs") if isinstance(doc, dict) and isinstance(doc.get("inputs"), list) else []
    recorded = {str(e.get("name") or "").split(":", 1)[0] for e in inputs if isinstance(e, dict)}
    cmds, review, note = [], False, None
    if (
        (where, d) == ("gpu", "autolabel")
        and state == "ok"
        and "points" not in recorded
        and {"manifest.json", "cuboids.json", "detections.jsonl"} <= names
    ):
        cmds = [
            ["Load it in FiftyOne: its boxes on the point cloud and on every camera.", f"pai-fiftyone load {run_id}"],
            ["Or write the same frames as an MCAP for Lichtblick or rerun (in ~/pai-mcap/).", f"pai-mcap {run_id}"],
        ]
        review = True
    elif (where, d) == ("gpu", "annotation") and state == "ok" and any(re.fullmatch(r"[^/]+\.mp4", n) for n in names):
        cmds = [["Load its overlay videos in FiftyOne.", f"pai-fiftyone videos {run_id}"]]
        review = True
    elif (where, d) == ("lake", "search-query") and state == "ok" and "result.json" in names:
        cmds = [["Load the hits and their clips in FiftyOne.", f"pai-fiftyone search-load {run_id}"]]
        note = (
            "The workbench reads search results when it is deployed with [stages.search] enabled = true and "
            "[storage] data_lake_read = true."
        )
        review = True
    elif (where, d) == ("gpu", "transfer"):
        # the batch of a `pipeline run` (Map) execution
        batch = (
            str(info.get("execution_arn") or "").rsplit(":", 1)[-1]
            if info.get("execution_parent") and info.get("execution_machine") == "transfer-state-machine-arn"
            else ""
        )
        if DESK_EXECUTION.fullmatch(batch):
            cmds.append(
                [
                    "Load the batch's variants in FiftyOne: each sample with its preset, verdict, guardrail and "
                    "source clip.",
                    f"pai-fiftyone variants {batch}",
                ]
            )
        if any(n.startswith("scores/") for n in names) and prefix:
            cmds.append(["Watch its outputs here (and rejected/).", f"/mnt/runs/{prefix[len('runs/') :]}outputs/"])
    return {"cmds": cmds, "review": review, "note": note} if cmds else None


# --- The Input and output block (App.run_io, App.step_io) ---------------------------------------------------------
# A row: k and one value (v, run, item, clip, video, drive, browse, bytes or time). Optional: lamp, via, key, sub, head
# (the head shows it) and resume. Values are masked; links pass the checks of the readers that they open
IO_ROWS = 40
# The Output row name of a run's results status word (default Outcome)
IO_OUTCOME = {
    "alpamayo-export": "Checks",
    "alpasim": "Driving",
    "alpasim-batch": "Gates",
    # not Reward: Input names REWARD
    "alpagym": "Training",
    "annotation": "Review",
    "autolabel": "Labels",
    "autolabel-train": "Training",
    "caption": "Captions",
    "flywheel-agreement": "Verdict",
    "flywheel-gate": "Verdict",
    "flywheel-generate": "Jobs",
    "flywheel-mine": "Failures",
    "flywheel-review": "Review",
    "ncore": "Checks",
    "nurec": "Road users",
    "nurec-render": "Harmonizer",
    "search-query": "Hits",
    "transfer": "Gate",
}
# Results facts that a step page shows as Output rows (head: a run page has them in Results)
IO_OUT_FACTS = {"caption": ("Tags", "Tags withheld", "Tags with left-out fields"), "alpamayo2edgesft": ("Checkpoints",)}
# Results facts that are a run's input
IO_IN_FACTS = {"alpamayo2edgesft": ("Data", "Validation days")}
# A search's input facts; IO_SEARCH_HEAD: those that the head shows
IO_SEARCH_IN = ("Query", "Mode", "Results", "Filter", "Camera", "Window cameras", "Source", "Vehicle", "Rig", "Tags")
IO_SEARCH_HEAD = ("Query", "Filter", "Camera", "Window cameras", "Source", "Vehicle", "Rig", "Tags")
# Free-text keys that no format checks: never an Input row of a running run
IO_FREE_FORM = (*RELAUNCH_FREE_FORM, "PROMPT_TEXT")
IO_RUNNING = "Running: its output shows when it ends"
IO_FAILED = "Wrote nothing before it failed"
# A success with only its record and log: Outcome says No output, so a green Succeeded does not read as a result
IO_EMPTY = "No output: the run succeeded, but its folder holds only {what}"


def launch_prompt(doc, execution) -> str | None:
    """The PROMPT_TEXT that a launch set, masked: from run.json, a failed run's request, else the execution's input."""
    d = doc if isinstance(doc, dict) else {}
    params = d.get("params") if isinstance(d.get("params"), dict) else {}
    req = d.get("request") if isinstance(d.get("request"), dict) else {}
    rparams = req.get("params") if isinstance(req.get("params"), dict) else {}
    try:
        xparams = json.loads((execution or {}).get("input") or "{}").get("params")
    except (ValueError, AttributeError):
        xparams = None
    xparams = xparams if isinstance(xparams, dict) else {}
    for v in (params.get("prompt_text"), rparams.get("PROMPT_TEXT"), xparams.get("PROMPT_TEXT")):
        if isinstance(v, str) and v.strip():
            return mask.for_terminal(v.strip())[:4000]
    return None


class RunPages:
    """The run page's methods of App."""

    def read_result(self, where: str, key: str):
        """A result file: .csv as {header, rows}, .jsonl as {rows} (up to RESULT_MAX rows), others with read_json.
        Too large or not UTF-8: {"_unreadable": True}."""
        if not key.endswith((".csv", ".jsonl")):
            return self.read_json(where, key)
        bucket = self.bucket_or_404(where)
        try:
            body = self.aws.client("s3", where).get_object(Bucket=bucket, Key=key)["Body"].read(prefixes.TEXT_MAX + 1)
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) in ("NoSuchKey", "404", "NotFound"):
                return None
            raise
        try:
            if len(body) > prefixes.TEXT_MAX:
                raise ValueError("too large")
            if key.endswith(".jsonl"):
                lines = [x for x in body.decode("utf-8").splitlines() if x.strip()]
                return {"rows": [json.loads(x) for x in lines[: RESULT_MAX["items"]]]}
            reader = csv.reader(io.StringIO(body.decode("utf-8")))
            header = next(reader, [])
            rows = [dict(zip(header, r)) for r, _ in zip(reader, range(RESULT_MAX["items"]))]
        except (UnicodeDecodeError, ValueError, csv.Error):
            return {"_unreadable": True}
        return {"header": header, "rows": rows}

    def read_tail(self, where: str, key: str, size) -> dict | None:
        """A growing JSON-lines file, read from its end in one Range request: the rows of its last whole lines, and cut
        when the file is longer. None when it is gone."""
        if size == 0:  # S3 refuses a range of an empty object
            return {"rows": [], "cut": False}
        bucket = self.bucket_or_404(where)
        try:
            r = self.aws.client("s3", where).get_object(Bucket=bucket, Key=key, Range=f"bytes=-{prefixes.TEXT_MAX}")
            body = r["Body"].read(prefixes.TEXT_MAX)
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) in ("NoSuchKey", "404", "NotFound"):
                return None
            raise
        cut = size > len(body) if isinstance(size, int) else len(body) >= prefixes.TEXT_MAX
        rows = []
        for line in body.decode("utf-8", "replace").splitlines()[1 if cut else 0 :]:  # cut: the first line is a part
            try:
                v = json.loads(line)
            except ValueError:
                continue
            if isinstance(v, dict):
                rows.append(v)
        return {"rows": rows[-RESULT_MAX["items"] :], "cut": cut}

    def _execution_runs(self, key: str, x: dict) -> dict:
        """The execution page's runs: a stage machine's run (its execution name), or a pipeline's child runs with their
        states and its pipeline ID. A console start has its own name: pipeline_children reads runs from the input."""
        name = x.get("name") or ""
        if key in MACHINE_STAGE:
            if not prefixes.RUN_ID.fullmatch(name):
                return {}
            d = stages.runs_dir(MACHINE_STAGE[key])
            running = state(x.get("status")) == "running"
            folder = self.has_folder("gpu", self.run_base("gpu", d, name))
            i = None
            # the listing has a run with only its catalogue record, and a running one's limit (up to SHARED_S old)
            if running or not folder:
                try:
                    with shared_reads(SHARED_S):
                        rows = self.runs(d)
                    i = next((r for r in rows if r["run_id"] == name), None)
                except Exception:  # noqa: BLE001
                    i = None
            if not (running or folder or i):
                return {}
            run = {"b": "gpu", "dir": d, "id": name}
            # the execution page also names runs whose billing does not stop
            if running and i and i.get("limit_min"):
                run.update(overdue=bool(i.get("overdue")), limit_min=i["limit_min"])
            return {"run": run}
        if key not in PIPELINE_MACHINES:
            return {}
        try:
            got = self.pipeline_children(key, x["arn"]) or {}
        except Exception:  # noqa: BLE001  unreadable: the page shows the execution without its runs
            got = {}
        out, listed = [], {}
        for c in got.get("runs", []):
            d = c["dir"]
            if d not in listed:
                try:
                    listed[d] = {r["run_id"]: r for r in self.runs(d)}
                except Exception:  # noqa: BLE001
                    listed[d] = {}
            i = listed[d].get(c["run_id"])
            out.append(
                {
                    "dir": d,
                    "run_id": c["run_id"],
                    "step": c["step"],
                    "status": i["status"] if i else None,
                    "time": i.get("time") if i else None,
                    # unstarted: an allocated child of an ended pipeline; result: an ended one's key number
                    **({k: i[k] for k in ("unstarted", "waiting", "cancel_cmd", "result") if i.get(k)} if i else {}),
                }
            )
        if not got:
            return {}
        # an improve loop's verdict files, values included: the page is the operator's own view (R-CONF)
        try:
            verdict = lib_flywheel.improve_verdict(self, got.get("runs")) if key == IMPROVE_MACHINE else None
        except Exception:  # noqa: BLE001  unreadable: the page shows the runs without the verdict
            verdict = None
        if verdict:  # the PhysicalAI-AV tag beside the values
            try:
                verdict = {**verdict, "confidential": self.ref_confidential(verdict["run"])}
            except Exception:  # noqa: BLE001  fail closed
                verdict = {**verdict, "confidential": True}
            # as the verdict's run page says it (read_improve), so both pages read the same
            docs = {f"{n}.json": verdict[n] for n in lib_flywheel.VERDICT_FILES}
            raw = read_improve(docs, {"execution": x.get("name") or None})
            verdict["says"] = finish_results(raw, "gpu", verdict["folder"], set(), [])
        return {"children": out, "pipeline_id": got.get("pipeline_id"), **({"verdict": verdict} if verdict else {})}

    def run(self, d: str, run_id: str, where: str = "gpu") -> dict:
        if not prefixes.DIR.fullmatch(d or "") or not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey("bad run")
        prefix = self.run_base(where, d, run_id)
        self.check_key(where, prefix)
        info = self.run_row(where, d, run_id)
        if info.get("status") == "ALLOCATED" and layout.RUN_ID_RE.fullmatch(run_id):
            info["cancel_cmd"] = self.stop_cmd("cancel", d, run_id)
        # an ended run's listing, charts and results are kept under its end status (ended_key)
        ended = ended_key(info)
        # RUN_SETTLE_S after an ok or failed end, its EXIT trap and tag pass are done: the listing goes on the disk too
        since_end = age_s(info.get("finished"), dt.datetime.now(dt.timezone.utc)) if info.get("finished") else None
        settled_run = bool(ended and state(info.get("status")) in ("ok", "failed") and (since_end or 0) > RUN_SETTLE_S)
        files = self.run_files(where, d, run_id, keep=ended, settled_run=settled_run)
        # The runs that read this run list every stage: Lineage reads them later (/api/lineage)
        reg_f, tag_f = (
            self.page_pool.submit(self.run_register, d, run_id),
            self.page_pool.submit(self.run_tagged, d, run_id),
        )
        objects = [dict(o) for o in files["objects"]]  # the listing is the cache's content: copy before adding
        # NuRec's quality/val/ inputs sort before its pred_* videos: a cut listing can miss them, so list those too
        if d == "nurec" and files.get("truncated"):
            try:
                quality_val = self.list_prefix(
                    where, prefix + "quality/val/pred_", delimiter=True, limit=100, ttl=10, keep=ended
                )
            except Exception:  # noqa: BLE001  an extra listing: its failure leaves the page as the run listing shows it
                quality_val = {"objects": []}
            seen = {x.get("key") for x in objects}
            objects.extend(
                o
                for o in quality_val["objects"]
                if re.search(r"/pred_(?:rgb|distance|opacity)-[^/]+\.mp4$", o.get("key", ""))
                and o.get("key") not in seen
            )
        launch = (
            self._starting(where, d, run_id, info)
            if not objects and not info.get("has_run_json") and not info.get("status")
            else None
        )
        exe_f = self.page_pool.submit(self.execution, info["execution_arn"]) if info.get("execution_arn") else None
        csvs = [o for o in objects if os.path.splitext(o["key"].lower())[1] in CHART_SEP][:CHART_FILES]
        live = state((info or {}).get("status")) == "running"
        for o, chart in zip(
            csvs,
            self.pool.map(lambda o: self.chart_header(where, o["key"], live, (o.get("size"), o.get("modified"))), csvs),
        ):
            if chart:
                o["chart"] = chart
        doc = self.get_json(where, prefix + "run.json")
        b = self.bucket_or_404(where)
        r = self.aws.region_of(where)
        # `pipeline summary`'s folder is not a run: nothing to relaunch
        rl = relaunch(d, doc) if where == "gpu" else None
        # a guardrail stop is a security stop: no relaunch line, link or other backend
        stopped = where == "gpu" and d == "alpasim" and guard_stopped(doc)
        if stopped:
            rl = None
        own_presets = where == "gpu" and d == "transfer" and preset_file_run(doc)
        if (
            rl
            and rl["stage"] in stages.RESUME_IDENTITY_ENV
            and state(info.get("status")) in ("failed", "caution")
            and any(o["key"] == prefix + "resume/state.json" and (o.get("size") or 0) > 2 for o in objects)
        ):
            # the saved state of a run that used up its attempts ({} after a success): continue with RESUME_FROM
            # (AlpaGym saves only with RESUME_CKPT=1)
            rl["resume"] = {"RESUME_FROM": run_id, **({"RESUME_CKPT": "1"} if rl["stage"] == "alpagym" else {})}
            # a given named input (AUX_S3) is in the saved identity, compared as given: send request.params' value, as
            # the input record always ends in "/"
            req = doc.get("request") if isinstance(doc, dict) and isinstance(doc.get("request"), dict) else {}
            asked = req.get("params") if isinstance(req.get("params"), dict) else {}
            for n in rl["named"]:
                if n["key"] in RELAUNCH_NAMED_INPUTS:
                    given = _launch_value(n["key"], asked.get(n["key"]))
                    same = bool(given) and given.rstrip("/") == n["value"].rstrip("/")
                    rl["resume"][n["key"]] = given if same else n["value"]
            # unrecorded identity keys: if they differ, the instance stops at the identity check (scripts/resume.sh)
            rl["resume_unrecorded"] = unrecorded_identity(rl)
        # a named location that a launch refuses: no # line offers it, and a Continue that sends it is off
        resume = (rl or {}).get("resume") or {}
        for n in (rl or {}).get("named") or []:
            if n["key"] in stages.S3_PREFIX and n.get("value") and not n.get("folder"):
                try:
                    self._check_locations(rl["stage"], {n["key"]: n["value"]})
                except stages.InvalidInput:
                    n["refused"] = NAMED_REFUSED
                    # never say how to set a refused value; another key keeps its own reason first
                    if n["key"] in RELAUNCH_NAMED_INPUTS:
                        n["note"] = " ".join(filter(None, (REFUSED_WHAT.get(n["key"]), NAMED_REFUSED)))
                        n["why"] = n["note"]
                    else:
                        n["note"] = f"{n.get('note') or n['why']}; {NAMED_REFUSED}"
                        n["why"] = f"{n['why']}; {NAMED_REFUSED}"
                    if n["key"] in resume:
                        what = RESUME_OFF_WHAT.get(n["key"], n["key"])
                        rl["resume_off"] = RESUME_OFF.format(what, resume[n["key"]])
        params = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
        complete = bool(rl) and rl["stage"] in RELAUNCH_COMPLETE and RELAUNCH_COMPLETE[rl["stage"]] in params
        recorded = bool(rl and (rl["params"] or rl["named"] or complete))
        if recorded:
            rl["filled_from"] = filled_from(rl, doc)
        if recorded and ended and info.get("status") != "LOST":
            # only from what run.json recorded: else the stage defaults would bill a run of another scene or input
            rl.update(self.relaunch_cmds(rl))
            if rl.get("resume") and not rl.get("resume_cmd") and not rl.get("resume_off"):
                rl["resume_off"] = RESUME_CHECKS_OFF
            # only an offered continue line says that it sends a key
            if rl.get("resume_cmd"):
                for n in rl["named"]:
                    if n["key"] in rl["resume"]:
                        n["why"] += ". Continue this run sends it"
            rl["cmd_notes"] = relaunch_notes(rl, doc)
        names = {o["key"][len(prefix) :] for o in objects if o["key"].startswith(prefix)}
        # a reason that names a log ("see infer.log"): that log's last error line says it in words
        seen = _SEE_LOG.search(str(info.get("failure_phase") or "")) if ended else None
        log = next((o for o in objects if o["key"] == prefix + seen[1]), None) if seen else None
        line = self.log_error_line(where, log) if log and state(info.get("status")) == "failed" else None
        if line:
            info = {**info, "reason_log": {"log": seen[1], "line": line}}  # a copy: the row can be a kept value
        results = (
            self.ncore_results(run_id, doc, live)
            if (where, d) == ("restricted", "ncore")
            else self.results(where, d, prefix, doc, objects, live)
        )
        if results and (where, d) == ("gpu", "flywheel-generate"):
            results = self.generate_transfer_states(results)
        if results and (where, d) == ("gpu", "alpasim-batch"):
            results = self.train_batch_mined(results, run_id)
        captions = (
            self.curate_captions(where, prefix, objects, live)
            if d == "curate" and CURATE_CAPTIONS in names
            else self.caption_run_captions(doc)
            if (where, d) == ("lake", "caption") and not live
            else None
        )
        ok = where == "gpu" and state(info.get("status")) == "ok"
        nxt = handoffs(d, run_id, doc, names, b, prefix=prefix) if ok else []
        if ok and results and results["next"]:
            nxt += [
                x for x in handoffs(d, run_id, doc, names, b, entries=results["next"], prefix=prefix) if x not in nxt
            ]
        plan = results.pop("sync", None) if results else None
        if results:
            del results["next"]
        # whether an NCore conversion was copied to the artifacts bucket
        sync = (
            self.ncore_sync(run_id, plan, prefix, objects)
            if where in ("lake", "restricted") and d == "ncore" and plan
            else None
        )
        if sync:
            nxt += sync.pop("next")
        desk = desktop_cmds(where, d, run_id, state(info.get("status")), info, doc, names, prefix)
        if (
            sync
            and sync.get("state") == "copied"
            and re.fullmatch(r"datasets/ncore/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/", sync["dataset"])
            and ".." not in sync["dataset"]
        ):
            # pai-fiftyone load and pai-mcap take s3://$BUCKET/datasets/…
            seq = f"s3://$BUCKET/{sync['dataset']}"
            desk = {
                "cmds": [
                    [
                        "Load the sequence in FiftyOne (no auto-label boxes; its own cuboids, if any, as the "
                        "ground truth).",
                        f"pai-fiftyone load {seq}",
                    ],
                    ["Or write it as an MCAP for Lichtblick or rerun (in ~/pai-mcap/).", f"pai-mcap {seq}"],
                ],
                "review": False,
                "note": None,
            }
        tracking = self.tracking_cmds(d, run_id) if where == "gpu" else None
        # uri: only from the checked prefix and the bucket. A final status record lists a run without reading run.json:
        # this page read it, so it does not say "Not yet"
        has = info.get("has_run_json") or (isinstance(doc, dict) and not doc.get("_unreadable"))
        ident = identity_of(doc)
        out = {
            "info": {
                **info,
                "has_run_json": bool(has),
                "uri": f"s3://{b}/{prefix}",
                **({"identity": ident} if ident else {}),
            },
            "prefix": prefix,
            "run_json": doc,
            "files": objects,
            "files_truncated": files["truncated"],
            "log_key": log_key_of(where, d, run_id, prefix),
            "log_by_phase": where == "gpu" and d in LOG_BY_PHASE,
            "relaunch": rl,
            **(
                {"no_relaunch": GUARD_STOP_SAY}
                if stopped
                else {"no_relaunch": PRESET_FILE_SAY, "no_relaunch_say": PRESET_FILE_HEAD}
                if own_presets
                else {}
            ),
            **({"start": nurec_start(doc)} if where == "gpu" and d == "nurec" else {}),
            "tracker": tracker_link(self.tracker, d, run_id) if self.tracker else None,
            "tracking": tracking,
            "tracking_results": self.tracking_results(d, run_id, doc, b, prefix) if tracking else None,
            "desktop": desk,
            # only report.html right under the prefix (opens in the /api/html frame)
            "report": prefix + "report.html" if "report.html" in names else None,
            "results": results,
            "next": nxt,
            **({"ncore_sync": sync} if sync else {}),
            **({"launch": launch} if launch else {}),
            **({"captions": captions} if captions else {}),
            "console": {"s3": console(r, f"s3/buckets/{b}?region={r}&prefix={urllib.parse.quote(prefix)}")},
        }
        try:  # a search embed's progress.json: the page's bar
            progress = self.embed_progress(where, d, run_id, info.get("status"))
        except Exception:  # noqa: BLE001  the display only: the page shows the rest
            progress = None
        if progress:
            out["embed_progress"] = progress
        if where == "gpu" and d == "nurec" and harvest_kind(params):
            out["step_label"] = HARVEST_STEP
        out["run_stage"] = run_step(d, info) if where == "gpu" else None
        # the page names the flags where a runner's reason names env keys
        if out["run_stage"] in stages.STAGES and isinstance(out["info"].get("failure_phase"), str):
            out["info"]["failure_phase"] = lib_launch.flag_text(
                out["info"]["failure_phase"], lib_launch.stage_rows(out["run_stage"])
            )
        h = doc.get("harness") if isinstance(doc, dict) and isinstance(doc.get("harness"), dict) else {}
        sid = next((s["id"] for s in self.steps() if [where, d] in s["dirs"]), None)
        out["harness"] = {
            "candidate": h["candidate"]
            if isinstance(h.get("candidate"), str) and prefixes.RUN_ID.fullmatch(h["candidate"])
            else None,
            "components": self.flywheel_of(sid) if where == "gpu" else None,
        }
        out["confidential"] = self.run_confidential(where, d, run_id, doc)
        if (where, d) == ("gpu", lib_bench.KINDS["library"]["stage"]) and "gates.json" in names and not live:
            out["vs"] = self.batch_vs(prefix)
        if (where, d) == ("gpu", BATCH):
            out["candidates"] = self.batch_candidates(doc)
        elif (where, d) == ("gpu", CANDIDATE) and "candidate.json" in names:
            own = self.policy_candidate(run_id)
            out["candidates"] = [{"label": None, **own}] if own else []
        if (where, d) == ("gpu", "flywheel-gate") and "gate.json" in names:
            out["head_to_head"] = self.gate_pair(prefix)
            out["upgrade"] = self.gate_upgrade_at(prefix)
        elif (where, d) == ("gpu", CANDIDATE) and "candidate.json" in names:
            out["upgrade"] = self.gate_upgrade(
                {**(self.candidate_doc(f"{CANDIDATE}/{run_id}") or {}), "candidate": f"{CANDIDATE}/{run_id}"}
            )
        # the head names the upgrade: Results does not repeat it
        if out.get("upgrade") and isinstance(results, dict) and isinstance(results.get("facts"), list):
            facts = [f for f in results["facts"] if not (isinstance(f, list) and f[:1] in (["Component"], ["Version"]))]
            out["results"] = {**results, "facts": facts}
        mv = self.anonymised_video(doc, self.bucket("lake")) if (where, d) == ("restricted", "anonymise") else None
        if mv:
            out["main_video"] = mv
        if not live:
            out["input_media"] = input_videos(doc, where, prefix, names, self.bucket_names())
        log_obj = next((o for o in objects if o["key"] == out["log_key"]), None) if live else None
        phase = self.phase_now(where, log_obj) if log_obj else None
        if phase:
            out["phase_now"] = phase
        rerun = self.ncore_rerun(info.get("params") or {}) if where in ("lake", "restricted") and d == "ncore" else None
        if rerun:
            out["rerun"] = {"cmd": rerun}
        iid = info.get("instance_id")
        if iid and re.fullmatch(r"i-[0-9a-f]{8,17}", iid):
            out["console"]["ec2"] = console(r, f"ec2/home?region={r}#InstanceDetails:instanceId={iid}")
        # the register's backend is the page's Via when the merge found none
        reg = reg_f.result()
        if reg:
            out["register"] = reg
            alloc = (reg.get("record") or {}).get("allocator") or {}
            if not out["info"].get("backend") and alloc.get("backend"):
                out["info"]["backend"] = "sfn" if alloc["backend"].startswith("sfn-") else alloc["backend"]
        tagged = tag_f.result()  # status.tagged (None: no tag expected)
        if tagged is not None:
            out["tagged"] = tagged
        # cancel: a running, allocated or lost run. repair: an ended run that its end did not tag (a running one tags at
        # its end; an allocated or lost one has no end)
        if layout.RUN_ID_RE.fullmatch(run_id):
            open_ = info.get("status") in ("ALLOCATED", "LOST")
            want = {"cancel": live or open_, "repair": tagged is False and not live and not open_}
            out["stop_cmds"] = {k: self.stop_cmd(k, d, run_id) for k, on in want.items() if on}
        if info.get("relaunched_as"):
            out["console"]["ec2_relaunch"] = console(
                r, f"ec2/home?region={r}#InstanceDetails:instanceId={info['relaunched_as']}"
            )
        if exe_f:
            try:
                out["execution"] = exe_f.result()
            except Exception as e:  # noqa: BLE001
                out["execution_error"] = core_aws.code(e) or str(e)[:300]
        # free text: never an Input row; the run facts show it
        prompt = launch_prompt(doc, out.get("execution"))
        if prompt:
            out["prompt"] = prompt
        out["io"] = self.run_io(
            where,
            d,
            run_id,
            out["info"],
            doc,
            objects,
            results,
            out.get("input_media"),
            files["truncated"],
            out["confidential"],
            register=reg,
            execution=out.get("execution"),
            pair=out.get("head_to_head"),
        )
        if mv:
            out["io"]["output"].insert(1 if out["io"]["output"][:1] else 0, {"k": "Blurred video", "video": mv})
        # the artifacts copy is an Output row, not a note under Next
        if sync and sync.get("state") == "copied":
            n = sync["files"]
            out["io"]["output"].append(
                {
                    "k": "Artifacts copy",
                    "browse": {"b": "gpu", "key": sync["dataset"]},
                    "v": f"{n} file{'' if n == 1 else 's'}",
                    "sub": "NuRec and auto-label read it",
                }
            )
        # Last output: the run's own step only, none for an unknown step in a shared folder. A listing up to SHARED_S
        # old is enough: the page reloads every 15 s and the row only links to the last succeeded run
        mine = out["run_stage"]
        several = sum(stages.runs_dir(s) == d for s in stages.STAGES) > 1
        if out["io"]["state"] in ("running", "failed", "caution") and not (mine is None and several):
            try:
                with shared_reads(SHARED_S):
                    rows = self.runs(d, where)
                last = next(
                    (
                        x
                        for x in rows
                        if x.get("status") == "SUCCEEDED"
                        and x["run_id"] != run_id
                        and (mine is None or run_step(d, x) == mine)
                    ),
                    None,
                )
            except Exception:  # noqa: BLE001  the list does not read: no Last output row
                last = None
            step = step_word(mine) if mine in stages.STAGES else None
            if last and (ref := io_ref(where, d, last["run_id"], step)):
                out["io"]["last"] = {**ref, "time": last.get("time")}
        return out

    def io_parent_step(self, p: dict) -> str | None:
        """The step of a parent run in a folder that several stages write (its run.json's stage), else the folder in
        words, never another step. None for other folders."""
        d = p.get("dir")
        if p.get("b") != "gpu" or sum(stages.runs_dir(s) == d for s in stages.STAGES) < 2:
            return None
        try:  # get_json keeps it: one read per parent
            key = (p.get("prefix") or self.run_base("gpu", d, p.get("run_id"))) + "run.json"
            self.check_key("gpu", key)
            doc = self.get_json("gpu", key)
        except Exception:  # noqa: BLE001  not read: the folder in words, never a guess
            doc = None
        doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else {}
        # No params: run_stage would guess single view for a transfer run
        params = doc.get("params") if isinstance(doc.get("params"), dict) else None
        stage = run_stage(d, params) if params is not None else None
        return step_word(stage) if stage else step_name(str(d))

    def run_io(
        self,
        where: str,
        d: str,
        run_id: str,
        info: dict,
        doc,
        objects: list[dict],
        results: dict | None,
        media: dict | None = None,
        truncated: bool = False,
        confidential: bool = False,
        register: dict | None = None,
        execution: dict | None = None,
        pair: dict | None = None,
    ) -> dict:
        """The Input and output block of one run: from run.json and its parents, input videos, the results' status word
        and, while it runs without run.json, its register record and launch keys. No metric value (R-CONF)."""
        prefix = info["prefix"]
        names = self.bucket_names()
        doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else None
        st = state(info.get("status"))
        live = st == "running"
        lin = self.lineage_io(where, d, run_id, prefix, doc or {}, names)
        parents = self.parents_of(doc, names) if doc else []
        inp: list[dict] = []
        used: set = set()
        for e in lin["inputs"]:
            if e.get("name") == "run_prefix" or (e.get("b") == where and str(e.get("key") or "").startswith(prefix)):
                continue
            nm = str(e.get("name") or "")
            if nm.startswith("clip:") and layout.UUID_RE.fullmatch(nm[5:]):
                inp.append({"k": "Clip", "clip": {"source": "physicalai-av", "clip": nm[5:]}})
                continue
            # an input in a parent's folder, or copied from it, names that run
            got = run_of_uri(e.get("uri"))
            src = None if got else self.copy_source(e.get("uri"))
            at = (got["stage"], got["run_id"]) if got else (src["dir"], src["run_id"]) if src else None
            p = next((p for p in parents if (p["dir"], p["run_id"]) == at), None)
            row = {"k": io_kind(e.get("name")), "item": e}
            if p and (ref := io_ref(p["b"], p["dir"], p["run_id"], self.io_parent_step(p))):
                used.add(at)
                row["run"] = ref
                if p.get("via"):
                    row["via"] = mask.one_line(p["via"], 80)
            # a run shows once: its other files go to its row's more
            same = (
                next((x for x in inp if x.get("run") == row["run"] and x["k"] == row["k"]), None)
                if row.get("run")
                else None
            )
            if same is not None:
                same.setdefault("more", []).append(e)
                continue
            inp.append(row)
        for p in parents:  # a parent that no input names (a run ID in the launch keys)
            if (p["dir"], p["run_id"]) not in used and (
                ref := io_ref(p["b"], p["dir"], p["run_id"], self.io_parent_step(p))
            ):
                used.add((p["dir"], p["run_id"]))
                k = PARENT_KEY.get(p["dir"], "Run")
                inp.append({"k": k, "run": ref, **({"via": mask.one_line(p["via"], 80)} if p.get("via") else {})})
        if (where, d) == ("gpu", "flywheel-gate") and not live:
            if pair is None and any(o["key"] == prefix + "gate.json" for o in objects):
                pair = self.gate_pair(prefix)
            for k, x in (("Candidate", (pair or {}).get("b")), ("Baseline", (pair or {}).get("a"))):
                stg, _, rid = str(x or "").partition("/")
                if (stg, rid) not in used and (ref := io_ref("gpu", stg, rid)):
                    inp.append({"k": k, "run": ref})
        res = results if isinstance(results, dict) else {}
        # a library batch's failed launch says Failed, so it does not read as one that ran
        bad = {
            r.get("run_id")
            for b in res.get("blocks") or []
            if isinstance(b, dict) and b.get("title") == "Launches that failed"
            for i in b.get("items") or []
            for r in i.get("runs") or []
            if isinstance(r, dict)
        }
        for x in inp:
            if bad and x.get("run") and x["run"]["id"] in bad:
                x["state"] = {"kind": "failed", "word": "Failed"}
        facts = [f for f in res.get("facts") or [] if isinstance(f, list) and len(f) >= 2 and isinstance(f[1], str)]
        if (where, d) == ("lake", "search-query"):  # a search records its query in result.json, not in a run.json
            inp[:0] = [
                {"k": f[0], "v": f[1], **({"head": True} if f[0] in IO_SEARCH_HEAD else {})}
                for f in facts
                if f[0] in IO_SEARCH_IN
            ]
        inp += [{"k": f[0], "v": f[1]} for f in facts if where == "gpu" and f[0] in IO_IN_FACTS.get(d, ())]
        if (where, d) == ("gpu", "transfer") and doc:
            # a clip whose scene was the input says which part it is (the scene video stays on the instance)
            for x in inp:
                it = x.get("item") or {}
                nm = str(it.get("name") or "")
                if nm.startswith("clip:") and (sc := clip_in_scene(doc, nm[5:], it.get("uri"))) is not None:
                    said = scene_span(sc)
                    x["sub"] = said[:1].upper() + said[1:]
        if where == "gpu" and d == "nurec" and doc:
            # in words; the recorded values in the title
            began = [f for f in nurec_start(doc) if not f.get("reused_from")]
            if began:
                raw = " · ".join(f"{f['key']} {f.get('value') or 'not recorded'}" for f in began)
                said = " · ".join(start_said(f) for f in began)
                inp.append(
                    {"k": "Start", "v": mask.one_line(said, 200), "title": mask.one_line(raw, 200), "head": True}
                )
        for m in lin["models"]:
            rev = m.get("revision")
            short = rev.split(":")[-1][:12] if rev else ""
            # a model that an input row names gets its revision there (whole path parts: my-model never matches model)
            leaf = str(m["name"]).split(":")[-1].strip("/")
            row = next(
                (
                    x
                    for x in inp
                    if leaf
                    and x.get("item")
                    and ("/" + str(x["item"].get("uri") or "").rstrip("/")).endswith("/" + leaf)
                ),
                None,
            )
            if row is not None:
                if short and "sub" not in row:
                    row["sub"] = mask.one_line(f"Revision {short}", 80)
                continue
            inp.append({"k": "Model", "v": mask.one_line(f"{m['name']}@{short}" if rev else m["name"], 200)})
        rows_at = {(x["item"].get("b"), x["item"].get("key")): x for x in inp if x.get("item") and not x.get("run")}
        for v in (media or {}).get("videos") or []:
            if (row := rows_at.get((v["b"], v["key"]))) is not None:
                row["video"] = {"b": v["b"], "key": v["key"]}
            else:
                inp.append({"k": "Video", "video": {"b": v["b"], "key": v["key"]}})
        # videos past the cap get a row only when the input rows do not list them
        more = (media or {}).get("more") or 0
        listed = sum(
            1
            for x in inp
            for it in [x.get("item") or {}, *(x.get("more") or [])]
            if isinstance(it, dict) and it.get("kind") == "video"
        )
        if more and listed < len((media or {}).get("videos") or []) + more:
            inp.append({"k": "Videos", "v": f"and {more} more"})
        if live and not doc and not inp:
            inp += self._io_launch(where, d, run_id, info, register, execution)
        out: list[dict] = []
        keys = {o["key"] for o in objects}
        sw = res.get("status") if isinstance(res.get("status"), dict) else None
        if sw and sw.get("word"):
            # the result files read, so the row never reads as no output
            read = [
                {"b": where, "key": k, "kind": prefixes.kind_of(k)}
                for k in res.get("sources") or []
                if isinstance(k, str) and k in keys and k != prefix + "run.json" and (res.get("b") or where) == where
            ][:3]
            # a file of the run's input/ folder is what it read: an Input row
            took = [f for f in read if f["key"].startswith(prefix + "input/")]
            read = [f for f in read if f not in took]
            inp += [{"k": "Input file", "item": f} for f in took]
            # an ok with a caveat is a caution, as Outcome says it (outcomeLamp): never a bare GO beside a warning
            hl = res.get("headline") if isinstance(res.get("headline"), str) and res["headline"] else None
            caveat = sw.get("kind") == "ok" and (hl or res.get("warnings"))
            out.append(
                {
                    "k": IO_OUTCOME.get(d, "Outcome"),
                    "v": hl or sw["word"] if caveat else sw["word"],
                    "lamp": "caution" if caveat else sw.get("kind"),
                    "head": True,
                    **({"files": read} if read else {}),
                }
            )
        out += [{"k": f[0], "v": f[1], "head": True} for f in facts if f[0] in IO_OUT_FACTS.get(d, ())]
        if d == "flywheel-generate":  # the Transfer runs that it started
            out += [
                {"k": "Transfer", "run": ref}
                for it in res.get("items") or []
                if isinstance(it.get("link"), dict)
                and (ref := io_ref(it["link"]["b"], it["link"]["dir"], it["link"]["run_id"]))
            ]

        # run.json can name files that it never wrote: only listed ones are rows, unless the listing was cut
        def listed(e: dict) -> bool:
            k = str(e.get("key") or "")
            if truncated or e.get("b") != where or not k.startswith(prefix):
                return True
            return k in keys or (k.endswith("/") and any(x.startswith(k) for x in keys))

        own = [
            e
            for e in lin["outputs"]
            if e.get("name") != "run_prefix"
            and e.get("key") != prefix
            and not str(e.get("name") or "").startswith("hit:")
            and listed(e)
        ]
        # a file shows in one row only
        named = {e.get("key") for e in own}
        for x in out:
            left = [f for f in x.pop("files", []) if f["key"] not in named]
            if left:
                x["files"] = left
        vids = [e for e in own if e.get("kind") == "video"]
        if vids:
            out.append({"k": "Videos", "v": f"{len(vids)} video{'' if len(vids) == 1 else 's'}"})
        out += [{"k": io_kind(e.get("name")), "item": e} for e in own if e.get("kind") != "video"]
        # harvested assets: run.json names only the scene
        plys = sum(k.startswith(prefix + "harvest/assets/") and k.lower().endswith(".ply") for k in keys)
        if d == "nurec" and plys:
            out.append(
                {
                    "k": "Assets",
                    "v": f"{plys} PLY file{'' if plys == 1 else 's'}, one per object",
                    "browse": {"b": where, "key": prefix + "harvest/assets/"},
                }
            )
        n = len(objects)
        bad = st in ("failed", "caution") and not res.get("no_fault")
        # the file that Continue this run reads
        saved = prefix + "resume/state.json"
        if bad and any(o["key"] == saved and (o.get("size") or 0) > 2 for o in objects):
            item = {"b": where, "key": saved, "kind": prefixes.kind_of(saved)}
            out.append({"k": "Saved state", "item": item, "resume": True})
        # any other file is a write, also when run.json names none
        wrote = keys - {prefix + "run.json", log_key_of(where, d, run_id, prefix)}
        # an unknown result kind is no result: its Outcome row goes, so the page says No output once
        empty = (
            st == "ok"
            and bool(doc)
            and not truncated
            and not own
            and not wrote
            and not (sw and sw.get("kind") != "unknown")
        )
        if empty:
            out = [x for x in out if not (x.get("head") and x.get("lamp") == "unknown")]
        say = (
            f"{IO_RUNNING} · {n}{'+' if truncated else ''} file{'' if n == 1 else 's'} so far"
            if live
            else IO_FAILED
            if bad and not own and not wrote
            else IO_EMPTY.format(
                what="run.json and its log" if log_key_of(where, d, run_id, prefix) in keys else "run.json"
            )
            if empty
            else None
        )
        return {
            "state": st,
            "input": inp[:IO_ROWS],
            "output": out[:IO_ROWS],
            "files": n,
            "files_more": bool(truncated),
            "has_run_json": bool(doc),
            "record": bool(info.get("record")),
            "say": say,
            **({"empty": True} if empty else {}),
            "confidential": bool(confidential),
        }

    def _io_launch(self, where: str, d: str, run_id: str, info: dict, register, execution) -> list[dict]:
        """The input of a running run without run.json: its register record's rows and its execution's launch keys
        (formatted env keys only; no free-form key, no secret)."""
        rows: list[dict] = []
        reg = register if register is not None else self.run_register(d, run_id)
        rec = (reg or {}).get("record") if isinstance(reg, dict) else None
        rec = rec if isinstance(rec, dict) else {}
        for p in rec.get("parents") or []:
            stg, _, rid = str(p).partition("/")
            dd = stages.runs_dir(stg) if stg in stages.STAGES else stg
            step = self.io_parent_step({"b": where_of(dd), "dir": dd, "run_id": rid})
            if ref := io_ref(where_of(dd), dd, rid, step):
                rows.append({"k": "Run", "run": ref})
        rows += [
            {"k": "Drive", "drive": x}
            for x in rec.get("drive_ids") or []
            if isinstance(x, str) and prefixes.DRIVE.fullmatch(x)
        ]
        rows += [{"k": "Clip", "v": mask.one_line(x, 80)} for x in rec.get("clip_ids") or [] if isinstance(x, str)]
        rows += [{"k": "Scene", "v": mask.one_line(x, 80)} for x in rec.get("scene_ids") or [] if isinstance(x, str)]
        if isinstance(rec.get("dataset"), str) and rec["dataset"]:
            rows.append({"k": "Dataset", "v": mask.one_line(rec["dataset"], 200)})
        x = execution
        if x is None and info.get("execution_arn") and prefixes.EXEC_ARN.fullmatch(info["execution_arn"]):
            try:
                x = Reader.execution(self, info["execution_arn"])
            except Exception:  # noqa: BLE001  no execution read: the register's rows only
                x = None
        try:
            params = json.loads((x or {}).get("input") or "{}").get("params")
        except (ValueError, AttributeError):
            params = None
        stage = run_step(d, info) if where == "gpu" else None
        env = stages.STAGES.get(stage, {}).get("env", []) if stage else []
        for k in env if isinstance(params, dict) else []:
            v = params.get(k)
            if not isinstance(v, (str, int)) or isinstance(v, bool) or str(v) == "":
                continue
            if k in IO_FREE_FORM or mask.SECRET_NAME.search(k) or not _launch_value(k, str(v)):
                continue
            rows.append({"k": k, "v": mask.one_line(str(v), 300), "key": True})
        return rows[:IO_ROWS]

    def anonymised_video(self, doc, bucket: str) -> dict | None:
        """An anonymisation run's output video (under the data lake's anonymised/), if it passes the /api/object checks
        and exists."""
        outs = doc.get("outputs") if isinstance(doc, dict) and isinstance(doc.get("outputs"), list) else []
        for e in outs:
            m = (
                re.fullmatch(r"s3://([^/]+)/(anonymised/.+)", str(e.get("uri") or ""))
                if isinstance(e, dict) and e.get("name") == "anonymised_video"
                else None
            )
            if not m or m.group(1) != bucket or ".." in m.group(2) or prefixes.kind_of(m.group(2)) != "video":
                continue
            try:
                self.check_key("lake", m.group(2))
                there = self.head("lake", m.group(2))
            except Exception:  # noqa: BLE001  unreadable: just not shown (the run page does not fail)
                there = None
            if there:
                return {"b": "lake", "key": m.group(2)}
        return None

    def _starting(self, where: str, d: str, run_id: str, info: dict) -> dict | None:
        """A run with an empty folder that matches a launch of this session or an execution of its name: a run on its
        way, not a mistyped ID. Returns the launch's {id, label, started}."""
        if where != "gpu":
            return None
        mine = next(
            (
                x
                for x in self.launches.list()
                if x.get("run_id") == run_id
                and not x["dry_run"]
                and not x["desktop"]
                and x.get("stage") in stages.STAGES
                and stages.runs_dir(x["stage"]) == d
                and x["exit_code"] in (None, 0)
            ),
            None,
        )
        exe = next((x for key in DIR_MACHINES.get(d, ()) for x in self.executions(key) if x["name"] == run_id), None)
        if exe:
            info.update(
                execution_arn=exe["arn"],
                execution_status=exe["status"],
                execution_started=exe["started"],
                execution_machine=exe["machine"],
            )
        elif mine and prefixes.EXEC_ARN.fullmatch(mine.get("execution_arn") or ""):
            info["execution_arn"] = mine["execution_arn"]  # launch output's started: line (ahead of the 15 s cache)
        if not (mine or exe):
            return None
        info["time"] = (exe or {}).get("started") or (mine or {}).get("started")
        if exe and state(exe["status"]) != "running":
            info["status"] = exe["status"]
        else:
            info.update(status="RUNNING", starting=True)
        return {"id": mine["id"], "label": mine["label"], "started": mine["started"]} if mine else None

    def results(self, where: str, d: str, prefix: str, doc, objects: list[dict], live: bool) -> dict | None:
        """A run's results sections, or None when no result file is listed. Kept by file size and time: for good when
        finished, 30 s while running."""
        params = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
        spec = results_spec(d, params)
        if not spec:
            return None
        listed = {o["key"][len(prefix) :]: o for o in objects if o["key"].startswith(prefix)}
        present = [n for n in spec["files"] if n in listed]
        if not present:
            return None
        # readers also read run.json, the names and spec local's checkout files: a change rereads
        sig = tuple(
            (n, listed[n].get("size"), listed[n].get("modified")) for n in (*present, "run.json") if n in listed
        ) + (len(listed), *(spec["local"]() if spec.get("local") else ()))

        def first(n: str):
            if n in spec.get("tail", ()):
                return self.read_tail(where, prefix + n, listed[n].get("size"))
            if n in spec.get("text", ()):
                return self._text_or_unreadable(where, prefix + n)
            return self.read_result(where, prefix + n)

        def fetch():
            docs = dict(zip(present, self.page_pool.map(first, present)))
            if spec.get("more"):
                # files that a result file names (Transfer's scores): an unreadable one fails alone
                more = [n for n in spec["more"](docs, set(listed)) if n in listed and n not in docs]
                read = lambda n: (  # noqa: E731
                    self._text_or_unreadable(where, prefix + n)
                    if n in spec.get("text", ())
                    else self._read_or_unreadable(where, prefix + n)
                )
                docs.update(zip(more, self.pool.map(read, more)))
            # another run's file (a gate's candidate gate.json): same bucket and allowed keys only
            for n, (bucket, key) in (spec["also"](docs) if spec.get("also") else {}).items():
                try:
                    self.check_key(where, key)
                except BadKey:
                    continue
                if self.bucket_names().get(bucket) == where:
                    docs[n] = self._read_or_unreadable(where, key)
            ctx = {
                "doc": doc if isinstance(doc, dict) and not doc.get("_unreadable") else {},
                "names": set(listed),
                "sizes": {n: o.get("size") for n, o in listed.items()},
                "prefix": prefix,
                "buckets": self.bucket_names(),
                "lake_region": self.aws.region_of("lake"),
                "region": self.aws.region,
                "live": live,
            }
            # spec raw files (positions, transforms) stay out of the heading: readers show only their fit and limits
            shown = [n for n in present if n not in spec.get("raw", ())]
            raw = spec["read"](docs, ctx)
            if d == "alpasim-batch" and isinstance(raw, dict) and isinstance(raw.get("scenarios"), list):
                raw["scenarios"] = self.scenario_sources(raw["scenarios"])
            return finish_results(raw, where, prefix, set(listed), shown)

        try:
            res = self.cache.get(("results", where, prefix, sig), 30 if live else KEEP, fetch)
        except Exception as e:  # noqa: BLE001  unreadable: the section says so (the run page does not fail)
            return {
                "status": {"kind": "unknown", "word": "Not readable"},
                "facts": [],
                "columns": [],
                "items": [],
                "notes": [f"Could not read {', '.join(present)}: {core_aws.code(e) or type(e).__name__}"],
                "sources": [prefix + n for n in present],
                "next": [],
            }
        return {**res, "next": list(res["next"])}  # the memo stays unchanged (App.run removes next)

    def scenario_sources(self, scenarios: list) -> list:
        """Each NuRec scene card of a library batch with its source: the drive, the scenario's start on it (its first
        launch's, else the library's), the scene's window, and the clip at that start with a camera's video and tags."""

        def one(s):
            run = (s.get("scene") or {}).get("run") if isinstance(s, dict) else None
            if not run:
                return s
            try:
                start = self._launch_start_s((s.get("launches") or [{}])[0].get("run_id"))
                src = self._scenario_source(run, s.get("start_s") or 0.0 if start is None else start)
            except Exception:  # noqa: BLE001  unreadable: the card shows without its source clip
                src = None
            return {**s, "source": src} if src else s

        return list(self.pool.map(one, scenarios))

    def _launch_start_s(self, run_id) -> float | None:
        """The rollout start of an AlpaSim launch on its scene (run.json params start_offset_us) in seconds, or None."""
        if not isinstance(run_id, str) or not prefixes.RUN_ID.fullmatch(run_id):
            return None
        doc = self.get_json("gpu", layout.run_prefix("alpasim", run_id) + "run.json")
        us = (doc.get("params") or {}).get("start_offset_us") if isinstance(doc, dict) else None
        us = str(us) if isinstance(us, int) and not isinstance(us, bool) else us
        return int(us) / 1e6 if isinstance(us, str) and re.fullmatch(r"[0-9]{1,10}", us) else None

    def _scenario_source(self, nurec_run: str, start_s: float) -> dict | None:
        nr = self.get_json("gpu", layout.run_prefix("nurec", nurec_run) + "run.json")
        uri = next((e.get("uri") for e in _inputs(nr) if isinstance(e, dict) and e.get("name") == "dataset"), None)
        m = re.fullmatch(r"s3://[^/]+/(ncore/.+)", uri) if isinstance(uri, str) else None
        seq = layout.sequence_folder(m[1]) if m else None
        if not seq or "run_id" not in seq:
            return None
        src, drive = seq["source"], seq["drive_id"]
        nc = self.get_json(where_of("ncore"), layout.run_prefix("ncore", seq["run_id"]) + "run.json")
        params = nc.get("params") if isinstance(nc, dict) and isinstance(nc.get("params"), dict) else {}
        try:
            begin = float(params.get("start_s"))
            at = begin + float(start_s)
        except (TypeError, ValueError):
            return {"drive": drive}
        w = layout.WINDOW_SECONDS
        try:
            end = begin + float(params.get("duration_s"))
        except (TypeError, ValueError):
            end = None
        win = (
            {"scene": {"start_s": begin, "end_s": end, "first": int(begin // w), "last": math.ceil(end / w) - 1}}
            if end is not None and math.isfinite(end) and end > begin >= 0
            else {}
        )
        try:
            _, clips = self._clip_index(src, drive, w)
        except NotFound:
            return {"drive": drive, "at_s": at, **win}
        n = int(at // w)
        # the first front camera (the clip window's default), else the first
        has = next((x["cameras"] for x in clips if x["clip"] == n), [])
        cam = next((x for x in has if "front" in x), has[0] if has else None)
        if not cam:
            return {"drive": drive, "at_s": at, **win}
        folder = f"clips/source={src}/drive_id={drive}/window={w}s/clip={n:06d}/"
        ts, schema = lib_sources._tag_schema([])
        s = self._clip_camera(folder, cam, ts, schema)
        try:
            chips = _hit_tags(ts.index_values(schema, s["tags"])) if isinstance(s.get("tags"), dict) else {}
        except (ValueError, KeyError, TypeError):
            chips = {}
        return {
            "drive": drive,
            "at_s": at,
            **win,
            "window": w,
            "clip": n,
            "key": f"{folder}{cam}.mp4",
            # a withheld caption by its verdict, as a clip window's card
            **(
                {"caption": s["text"]}
                if s.get("text")
                else {"held": _held_of(s["doc"], s["entry"])["verdict"]}
                if s.get("held")
                else {}
            ),
            **{k: chips[k] for k in ("tags", "more") if k in chips},
        }

    def generate_transfer_states(self, results: dict) -> dict:
        """A flywheel-generate run's Results with its Transfer runs' states and the Outcome from them (they end after
        it, so its memo lacks them). Returns a copy."""
        items = results.get("items") or []
        started = [
            n
            for n, it in enumerate(items)
            if isinstance(it.get("link"), dict) and it["link"].get("dir") == "transfer" and it["link"].get("run_id")
        ]
        at = started[:GENERATE_STATES]
        if not at:
            return results
        infos = dict(
            zip(at, self.pool.map(lambda n: self._run_info("gpu", "transfer", items[n]["link"]["run_id"]), at))
        )
        items = list(items)
        kinds = []
        for n, info in infos.items():
            st = state(info.get("status"))
            if not isinstance(info.get("status"), str) or st == "unknown":  # no record yet: the job's Started stays
                continue
            res = info.get("result") if st == "ok" and isinstance(info.get("result"), dict) else None
            # the counts (1 accepted), else the word
            said = (res.get("text") or res.get("word")) if res else ""
            word = str(info["status"]).replace("_", " ").capitalize() + (f" · {said}" if said else "")
            items[n] = {**items[n], "status": {"kind": res["kind"] if res else st, "word": word}}
            kinds.append(st)
        if not kinds:
            return {**results, "items": items}
        # all started runs count: past the cap the unread ones keep it from Succeeded
        status = _transfer_summary(len(started), kinds) or results["status"]
        return {**results, "items": items, "status": status}

    def generate_outcome(self, refs: list[str]) -> dict:
        """A flywheel-generate run's Outcome for a list, as its run page says it. Started while none has a record, never
        ✓. refs: transfer/<run-id>."""
        ids = [r.split("/", 1)[1] for r in refs if isinstance(r, str) and r.startswith("transfer/")]
        if not ids:
            return {"kind": "caution", "word": "No Transfer job started"}
        infos = list(self.pool.map(lambda i: self._run_info("gpu", "transfer", i), ids[:GENERATE_STATES]))
        kinds = [state(x.get("status")) for x in infos if isinstance(x.get("status"), str)]
        kinds = [k for k in kinds if k != "unknown"]
        return _transfer_summary(len(ids), kinds) or {"kind": "idle", "word": "Started"}

    def train_batch_mined(self, results: dict, run_id: str) -> dict:
        """A training batch's Next once mined: its newest failure sets in place of the plan to mine. mine_runs reads
        only the newest sets, so an older one leaves the plan. Returns a copy."""
        blocks = results.get("blocks") or []
        at = next((n for n, x in enumerate(blocks) if x.get("place") == "next" and x.get("title") == MINE_TITLE), None)
        if at is None:
            return results
        src = f"alpasim-batch/{run_id}"
        try:
            sets = self.cache.get(("mine-runs",), 20, lambda: lib_flywheel.mine_runs(self))
        except Exception:  # noqa: BLE001  unreadable failure sets: the plan to mine stays
            return results
        mined = [m for m in sets if m["source"] == src][:MINED_SHOWN]
        if not mined:
            return results

        # the words of flywheel.js fwRunsSection, so a failure set reads the same on both pages
        def review(m):
            r = m["review"]
            if r and r["complete"]:
                return {"kind": "ok", "word": "Reviewed"}
            if not m["candidates"]:
                return {"kind": "idle", "word": "Nothing to review"}
            # a review waits for you and nothing is broken: (i)
            return {"kind": "info", "word": "Review not complete" if r else "To review"}

        def scenes(m):
            # did not pass, not failed: its rollouts completed and broke a rule
            held = m["scenes"] - m["candidates"]
            return _plural(m["scenes"], "scene") + " did not pass" + (f", {held} held out" if held > 0 else "")

        block = {
            "title": "Review its failures",
            "place": "next",
            "columns": ["Failure set", "Scenes", "Review"],
            "items": [
                {
                    "name": m["run"],
                    "link": {"b": "gpu", "dir": lib_flywheel.MINE, "run_id": m["run_id"]},
                    "cells": [scenes(m), review(m)],
                }
                for m in mined
            ],
            "notes": [
                "A training batch's failure set goes to the review and is never the evidence of an approval: open it, "
                "then Review these failures"
            ],
        }
        done = finish_results({"blocks": [block]}, "gpu", "", set(), [])["blocks"]
        return {**results, "blocks": [*blocks[:at], *done, *blocks[at + 1 :]]}

    def ncore_results(self, run_id: str, doc, live: bool) -> dict | None:
        """A restricted NCore run's Results: checks.json and, once exported, the artifacts copy's projection images,
        which open there: the restricted bucket's images are payload. None without the IDs."""
        params = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
        rec = (self.run_register("ncore", run_id) or {}).get("record") or {}
        try:
            base = layout.drive_prefix(
                "ncore",
                params.get("source") or (rec.get("sources") or [""])[0],
                params.get("drive") or (rec.get("drive_ids") or [""])[0],
                run_id,
            )
        except (ValueError, TypeError):
            return None
        key = base + "checks/checks.json"
        try:
            checks = self._read_or_unreadable("restricted", key) if self.head("restricted", key) else None
        except Exception as e:  # noqa: BLE001  unreadable: the section says so (the run page does not fail)
            checks = {"_unreadable": core_aws.code(e) or type(e).__name__}
        try:
            copy = {
                o["key"][len(base) :] for o in self.list_prefix("gpu", base + "checks/", delimiter=False)["objects"]
            }
        except Exception:  # noqa: BLE001  no artifacts bucket in this region: not copied
            copy = set()
        exported = "checks/checks.json" in copy
        where, names = ("gpu", copy) if exported else ("restricted", {"checks/checks.json"} if checks else set())
        ctx = {
            "doc": doc if isinstance(doc, dict) and not doc.get("_unreadable") else {},
            "names": names,
            "prefix": base,
            "buckets": self.bucket_names(),
            "lake_region": self.aws.region_of("lake"),
            "region": self.aws.region,
            "live": live,
            "run_id": run_id,
            "exported": exported,
        }
        res = finish_results(
            read_ncore({"checks/checks.json": checks}, ctx),
            where,
            base,
            set(names),
            ["checks/checks.json"] if checks else [],
        )
        return {**res, "b": where, "next": list(res["next"])}

    def ncore_sync(self, run_id: str, plan: dict, prefix: str, objects: list[dict]) -> dict:
        """An NCore conversion's copy in the artifacts bucket: copied when all planned files are there at the source
        sizes and an export's checks.json (written last) is too. Else the copy command: this page copies nothing."""
        dest = plan["dataset"]
        export = dest.startswith("ncore/")
        out = {"dataset": dest, "files": len(plan["files"]), "copied": 0, "next": []}
        cmd = self.export_cmd(plan["drive"], run_id) if export else None
        try:
            self.check_key("gpu", dest)
            gpu = self.bucket_or_404("gpu")
            listing = self.list_prefix("gpu", dest, delimiter=False, limit=prefixes.MAX_LIST)
            done = not export or bool(self.head("gpu", dest[: -len("sequence/")] + "checks/checks.json"))
            seq, objects = (
                (dest, self.list_prefix("restricted", dest, delimiter=False, limit=prefixes.MAX_LIST)["objects"])
                if export
                else (prefix + "sequence/", objects)
            )
        except Exception as e:  # noqa: BLE001  unreadable: just say so (the run page does not fail)
            return {
                **out,
                "state": "unknown",
                "why": str(e)[:200] if isinstance(e, NotFound) else core_aws.code(e) or type(e).__name__,
                **({"command": cmd} if cmd else {}),
            }
        src = {o["key"][len(seq) :]: o.get("size") for o in objects if o["key"].startswith(seq)}
        have = {o["key"][len(dest) :]: o.get("size") for o in listing["objects"]}
        copied = [f for f in plan["files"] if f in have and (f not in src or have[f] == src[f])]
        state = (
            "copied"
            if len(copied) == len(plan["files"]) and done
            else "partly"
            if any(f in have for f in plan["files"])
            else "not_copied"
        )
        out.update(state=state, copied=len(copied))
        if state == "copied":
            out["next"] = ncore_handoffs(plan, gpu)
        elif cmd:
            out["command"] = cmd
        return out

    def export_cmd(self, drive: str, run_id: str) -> str | None:
        """data ncore-export of an NCore run into the artifacts bucket (a billed Batch job)."""
        if not (layout.DRIVE_ID_RE.fullmatch(drive or "") and layout.RUN_ID_RE.fullmatch(run_id or "")):
            return None
        region, src = self.aws.region, self.aws.region_of("lake")
        return as_profile(
            hints.cmd(
                "data ncore-export",
                drive=drive,
                run=run_id,
                allow_unredacted=True,
                region=region,
                src_region=src if src != region else None,
            ),
            aws_profile(),
        )

    def ncore_rerun(self, params: dict) -> str | None:
        """The NCore conversion again, same drive and window (a billed Batch job), from params in the launcher's formats
        only."""
        drive, start, length = (str(params.get(k) or "") for k in ("drive", "start_s", "duration_s"))
        if not (
            NC.rig.DRIVE_ID.fullmatch(drive)
            and re.fullmatch(r"[0-9]{1,7}", start)
            and re.fullmatch(r"[0-9]{1,7}", length)
        ):
            return None
        return as_profile(
            hints.cmd(
                "data ncore", drive=drive, start_s=start, duration_s=length, src_region=self.aws.region_of("lake")
            ),
            aws_profile(),
        )

    def _read_or_unreadable(self, where: str, key: str):
        try:
            return self.read_result(where, key)
        except Exception:  # noqa: BLE001
            return {"_unreadable": True}

    def _text_or_unreadable(self, where: str, key: str) -> dict:
        """A result text file as {"text": …}. Past prefixes.TEXT_MAX, the whole lines of its start and end, so that a
        reader finds the last lines too."""
        try:
            head = self.text(where, key, False)
            if not head["truncated"]:
                return {"text": head["text"]}
            # drop the start's cut last line: a number in it can be cut
            return {"text": head["text"].rpartition("\n")[0] + "\n" + self.text(where, key, True)["text"]}
        except Exception:  # noqa: BLE001
            return {"_unreadable": True}

    def summary_cmd(self, name: str) -> str | None:
        """pipeline summary of a pai-auto-transfer execution (its start writes one S3 object)."""
        return (
            as_profile(hints.cmd(["pipeline", "summary", name], region=self.aws.region), aws_profile())
            if _TRANSFER_EXECUTION.match(name or "")
            else None
        )

    def tracking_cmds(self, d: str, run_id: str) -> dict | None:
        """track log / track ui for a TRACKED_DIRS run when the tracking contract exists. No App ARN, and no UI URL: it
        is good for one use."""
        if d not in TRACKED_DIRS:
            return None
        try:
            deployed = self.contract("tracking", "tracking-uri")
        except Exception:  # noqa: BLE001  unreadable: just not shown (the run page does not fail)
            return None
        return (
            {"track": self.copy_cmd("track log", run=f"{d}/{run_id}"), "ui": self.copy_cmd("track ui")}
            if deployed
            else None
        )

    def tracking_switch(self) -> str:
        """The owner's switch (SSM tracking/results): only "true" is on, as in track.py results_allowed. Unreadable is
        unknown, and track log is off then."""
        try:
            return "on" if self.contract("tracking", "results") == "true" else "off"
        except Exception:  # noqa: BLE001
            return "unknown"

    def tracking_results(self, d: str, run_id: str, doc, bucket: str, prefix: str) -> dict:
        """The run page's Experiment tracking: the switch and, with a run.json, why track.py check_record skips it."""
        out: dict = {"switch": self.tracking_switch()}
        if isinstance(doc, dict) and not doc.get("_unreadable"):
            try:  # the runtime role writes run.json: a malformed record never fails the page
                why = TR.check_record(doc, bucket, d, run_id, prefix)
            except Exception:  # noqa: BLE001
                why = "not a valid run manifest"
            if why:
                out["skip"] = why
        return out

    def tracking_step(self, s: dict) -> dict | None:
        """The station's Experiment tracking, for stations with a TRACKED_DIRS folder."""
        if not any(where == "gpu" and d in TRACKED_DIRS for where, d in s.get("dirs", ())):
            return None
        try:
            deployed = self.contract("tracking", "tracking-uri")
        except Exception:  # noqa: BLE001  unreadable: just not shown
            return None
        return (
            {"track": self.copy_cmd("track log"), "ui": self.copy_cmd("track ui"), "switch": self.tracking_switch()}
            if deployed
            else None
        )

    def chart_header(self, where: str, key: str, live: bool = False, sig: tuple = ()) -> dict | None:
        """The chart roles of a CSV from its first CHART_PEEK bytes, or None (no chart button). Kept for good when the
        run ended; 1 minute while it runs, as Lightning's CSVLogger rewrites the header for a new metric."""
        sep = CHART_SEP.get(os.path.splitext(key.lower())[1])
        if not sep:
            return None
        try:
            self.check_key(where, key)
        except (BadKey, Forbidden):
            return None
        bucket = self.bucket_or_404(where)

        def fetch():
            try:
                r = self.aws.client("s3", where).get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{CHART_PEEK - 1}")
                text = mask.redact(r["Body"].read(CHART_PEEK).decode("utf-8", errors="replace"))
            except Exception:  # noqa: BLE001  not read: kept a minute, then read again
                return None
            return csv_chart(text, sep) or False  # False: read, nothing to chart

        got = self.cache.get(("chart", where, key, *sig), lambda v: 60 if live or v is None else KEEP, fetch)
        return got or None

    def phase_now(self, where: str, obj: dict) -> str | None:
        """The phase of the last [PHASE +Ns] line in a running run's log tail, masked. None when unreadable."""
        bucket = self.bucket_or_404(where)

        def fetch():
            try:
                r = self.aws.client("s3", where).get_object(Bucket=bucket, Key=obj["key"], Range=f"bytes=-{PHASE_PEEK}")
                text = r["Body"].read(PHASE_PEEK).decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                return None
            hits = [m.group(1).strip() for m in map(_PHASE_LINE.match, text.splitlines()) if m]
            return (_clean(hits[-1], 200) or None) if hits else None

        return self.cache.get(("phase", where, obj["key"], obj.get("size"), obj.get("modified")), 60, fetch)

    def log_error_line(self, where: str, obj: dict) -> str | None:
        """The last error line in the tail of the log that a failed run's reason names, masked. None keeps the recorded
        reason."""
        bucket = self.bucket_or_404(where)

        def fetch():
            try:
                r = self.aws.client("s3", where).get_object(Bucket=bucket, Key=obj["key"], Range=f"bytes=-{PHASE_PEEK}")
                text = mask.redact(r["Body"].read(PHASE_PEEK).decode("utf-8", errors="replace"))
            except Exception:  # noqa: BLE001
                return None
            lines = [ln.strip() for ln in text.splitlines()]
            hits = [ln for ln in lines if _EXC_LINE.search(ln)] or [ln for ln in lines if _ERROR_LINE.search(ln)]
            return (_clean(hits[-1], 240) or None) if hits else None

        key = ("log-error", where, obj["key"], obj.get("size"), obj.get("modified"))
        return self.cache.get(key, lambda v: KEEP if v else 60, fetch)

    def steps_of(self, run_id: str) -> dict:
        """An AlpaSim run's steps: index only when its sha256 is run.json's rollout_steps, else why. An unreadable
        run.json is confidential (fail closed)."""
        if not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey("id: the run ID of an AlpaSim run")
        prefix = layout.run_prefix("alpasim", run_id, "artifacts")
        doc = self.get_json("gpu", prefix + "run.json")
        readable = isinstance(doc, dict) and not doc.get("_unreadable")
        try:
            conf = not readable or self.run_confidential("gpu", "alpasim", run_id, doc)
        except Exception:  # noqa: BLE001  fail closed
            conf = True
        out = {"prefix": prefix, "index": None, "confidential": conf}
        sha = steps_output_sha(doc)
        if not readable:
            return {**out, "why": "No readable run.json: the run records its steps there"}
        if sha is None:
            return {**out, "why": STEPS_LOST if steps_asked(doc) else NO_STEPS}
        body = self.cache.get(
            ("steps-index", run_id, sha),
            300,
            lambda: self.read_bytes("gpu", prefix + "steps/index.json", STEPS_INDEX_MAX),
        )
        if body is None:
            return {**out, "why": "run.json records steps/, but steps/index.json is not there (expired or removed)"}
        try:
            index = json.loads(body) if hashlib.sha256(body).hexdigest() == sha else None
        except ValueError:
            index = None
        if not isinstance(index, dict):
            return {**out, "why": "steps/index.json is not the one that run.json records (rollout_steps)"}
        return {**out, "index": index, "why": None}

    @staticmethod
    def _steps_entry(s: dict, clip: str, rid: str) -> dict:
        """The index entry of one rollout; NotFound when the checked index holds none."""
        got = next(
            (
                r
                for r in (s["index"] or {}).get("rollouts") or []
                if isinstance(r, dict) and (r.get("clipgt_id"), r.get("rollout_id")) == (clip, rid)
            ),
            None,
        )
        if got is None:
            raise NotFound(s["why"] or f"no steps of the rollout {clip}/{rid} in steps/index.json")
        return got

    def alpasim_steps(self, run_id: str) -> dict:
        """The run page's Steps: each rollout's counts and each refused one's reason, or why none."""
        s = self.steps_of(run_id)
        return {
            "run": run_id,
            "uri": f"s3://{self.bucket_or_404('gpu')}/{s['prefix']}steps/",
            "state": "ok" if s["index"] is not None else "none",
            "why": s["why"],
            "confidential": s["confidential"],
            "conf_why": CONF_STEPS if s["confidential"] else None,
            **(steps_index_view(s["index"]) if s["index"] is not None else {}),
        }

    def alpasim_rollout(self, run_id: str, clip: str, rid: str) -> dict:
        """One rollout of the run page's Steps. Forbidden for a confidential scene, NotFound when the index lacks it."""
        if not step_ids_ok(clip, rid):
            raise BadKey("clip and rollout: a clipgt_id and a rollout_id of steps/index.json")
        s = self.steps_of(run_id)
        if s["confidential"]:
            raise Forbidden(CONF_STEPS)
        entry = self._steps_entry(s, clip, rid)
        base = f"{s['prefix']}steps/{clip}/{rid}/"

        def build() -> dict:
            files = (("steps.jsonl", STEPS_READ), ("ego.jsonl", PATHS_READ), ("logged.jsonl", PATHS_READ))
            bodies = list(self.pool.map(lambda f: self.read_bytes("gpu", base + f[0], f[1]), files))
            (steps, cut), (ego, _), (logged, _) = (jsonl_rows(b, cap) for b, (_, cap) in zip(bodies, files))
            return rollout_view(base, steps, cut, ego, logged, self.read_json("gpu", base + "calibration.json"))

        view = self.cache.get(("steps-rollout", run_id, clip, rid, entry.get("sha256")), 300, build)
        counts = {k: _count(entry.get(k)) for k in ("steps", "frames", "frames_skipped", "frames_duplicate")}
        return {"run": run_id, "clipgt_id": clip, "rollout_id": rid, "counts": counts, **view}

    @staticmethod
    def _steps_key(key) -> tuple[str, str] | None:
        """(run ID, path under steps/) of a key under an AlpaSim run's steps/, else None. Only the run folder is parsed:
        a segment outside the layout's rule (an @ of a rollout ID) still gets the check (fail closed)."""
        p = layout.parse_run_folder("artifacts", key) if isinstance(key, str) else None
        if p and p["stage"] == "alpasim" and p["path"].startswith("steps/"):
            return p["run_id"], p["path"][len("steps/") :]
        return None

    def steps_frame(self, run_id: str, rest: str) -> None:
        """Forbidden unless rest is <clipgt_id>/<rollout_id>/frames/<camera>/<frame_start_us>.jpg|png of a rollout of
        the checked index, its scene is not confidential, and the rollout's pinned SHA256SUMS lists it."""
        clip, _, tail = rest.partition("/")
        rid, _, file = tail.partition("/")
        if not (step_ids_ok(clip, rid) and STEP_FRAME.fullmatch(file)):
            raise Forbidden("Under steps/, only the frames of a rollout stream, from the run page's Steps")
        s = self.steps_of(run_id)
        if s["confidential"]:
            raise Forbidden(CONF_STEPS)
        entry = self._steps_entry(s, clip, rid)
        sums_key = f"{s['prefix']}steps/{clip}/{rid}/{PF.SUMS}"

        def named() -> frozenset | None:
            body = self.read_bytes("gpu", sums_key, PF.MAX_SUMS)
            if body is None or len(body) > PF.MAX_SUMS or hashlib.sha256(body).hexdigest() != entry.get("sha256"):
                return None
            return frozenset(line.partition("  ")[2] for line in body.decode("utf-8", "replace").splitlines())

        if file not in (self.cache.get(("steps-sums", run_id, clip, rid, entry.get("sha256")), 600, named) or ()):
            raise Forbidden(
                "Not a frame that the rollout's SHA256SUMS names (the one of the index that run.json records)"
            )
