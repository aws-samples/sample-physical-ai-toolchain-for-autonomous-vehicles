"""The table of GPU stages for every Step Functions backend, and the only home of the billing guards.

Standard library only: the runner Lambda bundles this file. Its values match bin/run-gpu.sh, and many rules copy rules
of scripts/ (not in the Lambda asset): tests compare each copy.
"""

from __future__ import annotations

import fnmatch
import hashlib
import importlib.util
import json
import os
import re
import shlex
import sys
from datetime import datetime, timedelta, timezone


def _layout():
    """Load layout.py by path (beside this file, else ../), so that python3 -I and the Lambda load it the same way."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "layout.py"), os.path.join(here, "..", "layout.py")):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("_pai_stages_layout", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"layout.py: not next to {here} or in its parent")


LAYOUT = _layout()
# A lower-case ULID. It also names the run's S3 folder, EC2 tag, execution and Batch and SLURM jobs
RUN_ID_RE = LAYOUT.RUN_ID_RE
# One shell word in the user data (the Lambda's actions check RUN_ID_RE first)
_SHELL_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
MAX_VALUE_LEN = 2048
# The most Transfer samples on one instance (MAX_SAMPLES of run-gpu.sh)
TRANSFER_MAX_SAMPLES = 24
# --preset-file: the launcher puts each file at <run folder>presets/<name>.json. Copies of scripts/transfer_spec.py
# (tests/test_transfer_preset_files.py). PRESET_FILE_RESERVED: the runner's folders spec/presets/ and outputs/mv/
PRESET_FILE_NAME = re.compile(r"[a-z0-9_]{1,64}")
PRESET_FILE_RESERVED = ("presets", "mv")
MAX_PRESET_FILES, PRESET_FILE_MAX_BYTES = 4, 65536
# Guard minutes of INPUT=ncore / MULTIVIEW=1: copies of the budget of scripts/transfer_ncore/ncore_plan.py
# (tests/test_transfer_ncore.py)
NCORE_PREP_MIN, MV_PREP_MIN, MV_LOAD_MIN, MV_MIN_PER_CHUNK = 20, 40, 30, 30
# Quality gate minutes (copies of ncore_plan.py)
QG_MIN = 15
QG_MIN_PER_VIDEO = 2
# Minutes per video of NCORE_OUT=1 (a copy of ncore_plan.py)
NCORE_OUT_MIN_PER_VIDEO = 5
# Single-view input: default seconds, fps, frames of one chunk, guard minutes per extra chunk (copies of ncore_plan.py)
TRANSFER_SECONDS, TRANSFER_FPS, TRANSFER_CHUNK, TRANSFER_MIN_PER_CHUNK = 10, 16, 93, 10
MV_MAX_PRESETS, MV_MAX_CHUNKS = 4, 4
# 8.5 s: long enough for a driver's history and inside WSM_FRAMES (a copy of ncore_plan.py)
MV_DEFAULT_CHUNKS = 3
# Copies of ncore_plan.py. NCORE_CLIP_SECONDS: the length of a PhysicalAI-AV clip
MV_CHUNK, MV_OVERLAP, MV_FPS, NCORE_CLIP_SECONDS = 29, 1, 10, 20
# Multiview views -> NCore cameras, in the upstream order (a copy of ncore_plan.VIEWS)
MV_VIEW_CAMERAS: dict[str, str] = {
    "front_wide": "camera_front_wide_120fov",
    "cross_right": "camera_cross_right_120fov",
    "rear_right": "camera_rear_right_70fov",
    "rear": "camera_rear_tele_30fov",
    "rear_left": "camera_rear_left_70fov",
    "cross_left": "camera_cross_left_120fov",
    "front_tele": "camera_front_tele_30fov",
}
MV_VIEWS = tuple(MV_VIEW_CAMERAS)
# 7 views need 8 GPUs (upstream: Ampere or later)
TRANSFER_MV_TYPES = ["g7e.48xlarge", "p5.48xlarge", "p5en.48xlarge"]
# Copies of scripts/cosmos3/wsm_scene.py (tests/test_cosmos3_wsm.py). The WSM render needs EGL: RTX PRO 6000, not H100
WSM_FRAMES, WSM_MAX_START_S = 297, 10
# NCORE_S3: a copy of MAX_START_S of scripts/cosmos3/sequence_rds_hq.py
WSM_SEQUENCE_MAX_START_S = 3600
COSMOS3_RENDER_TYPES = ["g7e.2xlarge", "g7e.4xlarge", "g7e.8xlarge"]
# Nano uses one RTX PRO 6000 96GB or H100 80GB: an L40S 48GB is too small with the guardrails (docs/design/cosmos3.md
# D3, D5)
COSMOS3_PREDICT_TYPES = ["g7e.2xlarge", "g7e.4xlarge", "g7e.8xlarge", "p5.4xlarge"]
# The prefixes that Cosmos3InstanceRole reads (stacks/cosmos3_stack.py). Copy: CLIP_PREFIXES of scripts/run_cosmos3.sh
COSMOS3_CLIP_PREFIXES = ("clips/", "datasets/")
# Per instance (samples = clips x presets): estimates, copies of scripts/cosmos3/plan.py (docs/design/cosmos3.md)
COSMOS3_MAX_PRESETS, COSMOS3_MAX_SAMPLES = 4, 8
# cosmos3-auto (docs/design/cosmos3.md D3, D7): 7 views of 297 frames at 720p on 8 GPUs
# (cp-size 8), on the 8-GPU H200 / B200 instances of the upstream list of verified GPUs
COSMOS3_AUTO_TYPES = ["p5en.48xlarge", "p5e.48xlarge", "p6-b200.48xlarge"]
# A copy of DEFAULT_PRESET["auto"] of scripts/cosmos3/plan.py
COSMOS3_AUTO_DEFAULT_PRESET = "night_rain"
# cosmos3-transfer: samples and window (s), estimates copied from scripts/cosmos3/transfer_map.py. Its types are
# COSMOS3_PREDICT_TYPES: Nano BF16 transfer (NIM) needs 64 GiB or more (docs/design/cosmos3.md D4)
COSMOS3_XFER_MAX_SAMPLES, COSMOS3_XFER_MAX_SECONDS = 4, 20
# TRANSFER_MODEL -> stage. Only the A/B comparison changes the default (Transfer 2.5)
TRANSFER_MODELS = {"transfer2.5": "transfer", "cosmos3": "cosmos3-transfer"}
DEFAULT_TRANSFER_MODEL = "transfer2.5"
# With TRANSFER_MODEL=cosmos3 these stop the launch, so that none is ignored silently
TRANSFER25_ONLY = {
    "CLIP_S3": "use CLIPS=s3://… (one or more clips)",
    "VARIANT": "use PRESET=…",
    "MULTIVIEW": "multiview is Cosmos (Transfer 2.5) auto/multiview: `launch transfer-mv`",
    "MV_VIEWS": "multiview is Cosmos (Transfer 2.5) auto/multiview: `launch transfer-mv`",
    "MV_CHUNKS": "multiview is Cosmos (Transfer 2.5) auto/multiview: `launch transfer-mv`",
    "MV_CONTROL": "multiview is Cosmos (Transfer 2.5) auto/multiview: `launch transfer-mv`",
    "MV_CONTROL_S3": "multiview is Cosmos (Transfer 2.5) auto/multiview: `launch transfer-mv`",
    "MV_CONTROL_WEIGHT": "multiview is Cosmos (Transfer 2.5) auto/multiview: `launch transfer-mv`",
    "CLIPS_PER_INSTANCE": "the fan-out (CLIPS_PREFIX) runs Cosmos (Transfer 2.5) only",
    "MAX_PARALLEL": "the fan-out (CLIPS_PREFIX) runs Cosmos (Transfer 2.5) only",
    "MAX_SAMPLES": f"Cosmos 3 takes up to {COSMOS3_XFER_MAX_SAMPLES} samples on one instance",
    "MIN_PER_SAMPLE": "Cosmos 3's billing guard comes from scripts/cosmos3/transfer_map.py",
    "TRANSFER_REF": "Cosmos 3 runs the pinned cosmos-framework (COSMOS_FRAMEWORK_REF)",
    "KEEP_CLASSES": "the kept-object check is a check of the Cosmos (Transfer 2.5) quality gate",
    "SCENARIO_RUN": "a scenario preview is a Cosmos (Transfer 2.5) input: `launch transfer --scenario-run` without "
    "--model",
    "SCENARIO_CONTROL": "a scenario preview is a Cosmos (Transfer 2.5) input: `launch transfer --scenario-run` without "
    "--model",
    "PRESET_FILE": "a preset file is a Cosmos (Transfer 2.5) preset: `launch transfer --preset-file` without --model",
    "PRESET_FILES": "a preset file is a Cosmos (Transfer 2.5) preset: `launch transfer --preset-file` without --model",
    "CLIPS_SECONDS": "the scene around a clip is a Cosmos (Transfer 2.5) input: Cosmos 3 reads each CLIPS video as it "
    f"is, up to its first {COSMOS3_XFER_MAX_SECONDS} s",
}
# A copy of CAPTION_MAX_CLIPS of scripts/cosmos3/plan.py
COSMOS3_CAPTION_MAX_CLIPS = 100
# A drive's window folder, no trailing /. A copy of the "clips" template of stacks/layout.py
# (tests/test_cosmos3_caption.py)
WINDOW_FOLDER = re.compile(
    r"clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=[a-z0-9][a-z0-9-]{2,62}/"
    r"window=[1-9][0-9]{0,3}s"
)
# Copies: NEGATIVE_OVERRIDE_MAX_BYTES of scripts/cosmos3/plan.py, NEG_MAX_BYTES of scripts/run_cosmos3.sh. Validate and
# bin/run-gpu.sh check the HeadObject size, the runner the content that it reads
NEGATIVE_PROMPT_MAX_BYTES = 4000
# One RTX PRO 6000 (SM120) and 128 GiB RAM or more: the export needs 1.5 times the checkpoint size in host memory.
# Provisional until compute.gpus of run.json and max_rss_kb of export.json confirm them (docs/design/alpamayo-export.md
# D1)
ALPAMAYO_EXPORT_TYPES = ["g7e.4xlarge", "g7e.8xlarge"]
# Keeps the user data and the run time finite (not measured)
ALPAMAYO_EXPORT_MAX_EVAL_CLIPS = 20
# An L40S 48GB or RTX PRO 6000 holds Reason2-8B in bf16 with its frames (an L4 24GB is too small). The guard covers
# JUDGE_MAX_ROLLOUTS, also without MAX_ROLLOUTS (the rest is excluded over-limit, as scripts/rollout_judge/core.py):
# the setup, then about twice the plan's estimate per rollout, not measured (docs/design/flywheel-ops.md D14)
ROLLOUT_JUDGE_TYPES = ["g6e.2xlarge", "g6e.4xlarge", "g7e.2xlarge"]
JUDGE_MAX_ROLLOUTS = 200
JUDGE_SETUP_MIN, JUDGE_GUARD_S_PER_ROLLOUT = 45, 90


def judge_guard(rollouts: int) -> int:
    """The billing guard of a judge run of this many rollouts (minutes)."""
    return JUDGE_SETUP_MIN + -(-int(rollouts) * JUDGE_GUARD_S_PER_ROLLOUT // 60)


# HARVEST_TIMEOUT (minutes): the limit keeps the wait and the state machine timeout finite
DEFAULT_HARVEST_TIMEOUT = "150m"
MAX_HARVEST_MIN = 300
# validate_params, bin/run-gpu.sh and scripts/run_nurec.sh refuse a lidar list
LIDAR_ONE = "NuRec trains on exactly one (--lidar <id>) or none (--lidar none)"
# QUALITY_MIN of scripts/run_nurec.sh: the runner adds it to its guard, guard_minutes and bin/run-gpu.sh to the wait
NUREC_QUALITY_MIN = 30
# nurec-serve. PORT: gRPC on the instance's loopback only (copies: scripts/run_nurec_serve.sh, client_example.py).
# MAX_SCENES: the renderer cache of AlpaSim's 1gpu topology holds 5. SETUP_MIN: the time to ready, which HOURS must
# leave inside the guard, not measured (docs/design/byo-models.md D15)
NUREC_SERVE_PORT = 50051
NUREC_SERVE_MAX_SCENES = 4
NUREC_SERVE_IDLE_RANGE = (5, 240)
NUREC_SERVE_SETUP_MIN = 40
_REGION = re.compile(r"[a-z]{2}(?:-[a-z]+)+-[0-9]")


def serve_forward(region: str, instance_id: str = "<instance-id>") -> str:
    """The SSM port forward of nurec-serve (scripts/run_nurec_serve.sh prints a copy: tests/test_nurec_serve.py)."""
    if not _REGION.fullmatch(region or ""):
        raise InvalidInput(f"serve-forward: {region!r} is not a Region")
    port = str(NUREC_SERVE_PORT)
    params = json.dumps({"portNumber": [port], "localPortNumber": [port]}, separators=(",", ":"))
    return (
        f"aws ssm start-session --region {region} --target {instance_id} "
        f"--document-name AWS-StartPortForwardingSession --parameters '{params}'"
    )


# A bad value stops here, before a GPU starts. A key without a format gets only the control-character and length checks
_RUN_REF = RUN_ID_RE.pattern[1:-1]
_S3_BUCKET = r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]"
_PLUGIN_DIR = r"[a-z0-9][a-z0-9_-]{0,63}"
# Only [A-Za-z0-9._/-]: the key goes unchanged into Hydra quotes and comma-separated variables
_PLUGIN_KEY = rf"s3://{_S3_BUCKET}/models/alpasim/{_PLUGIN_DIR}/(?:[A-Za-z0-9._-]+/)*"
# Copies: REQ_RE of scripts/alpasim_library.py and containers/lineage/build_lineage.py
_REQ_ID = r"[A-Za-z][A-Za-z0-9._:-]{0,63}"
# A copy of PAIR_RE of scripts/openscenario.py. _KEY_SEG: no leading '.'
_OSC_PAIR = r"[A-Za-z0-9_.-]{1,64}:[A-Za-z0-9_.-]{1,64}"
_KEY_SEG = r"[A-Za-z0-9_-][A-Za-z0-9._-]*"
# No Hydra quote, OmegaConf interpolation or shell special character (copies in scripts/scene_edit.sh, run_alpasim.sh)
_DRIVER_TEXT = r"[A-Za-z0-9 ,.:;!?()/%+-]{1,160}"
# Keeps the user data and run.json finite (not measured)
MAX_REQUIREMENTS = 16
# The files of AlpaGym's conf/reward/ at ALPAGYM_REF: read them again on an upgrade
ALPAGYM_REWARDS = ("distance_to_gt", "metrics", "progress_safety")
# The only keys that ALPAGYM_OVERRIDES may set: an override can change commands. run_alpagym.sh has a copy
_FLOAT = r"(?:0|[1-9][0-9]{0,3})(?:\.[0-9]{1,8})?(?:[eE]-?[0-9]{1,2})?"
ALPAGYM_OVERRIDE_KEYS: dict[str, str] = {
    "cosmos.train.train_policy.kl_beta": _FLOAT,
    "cosmos.train.optm_lr": _FLOAT,
    "cosmos.rollout.n_generation": r"[1-9][0-9]?",
}
# Each scene is downloaded and prepared on the instance: the limit keeps that finite (not measured)
ALPAGYM_MAX_SCENES = 16
FORMATS: dict[str, str] = {
    "CLIP_ID": r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    "CAMERAS": r"[A-Za-z0-9_,]*",
    # A comma list passes, so that validate_params can say why it refuses it (LIDAR_ONE)
    "LIDAR": r"[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*",
    "EPOCHS": r"[1-9][0-9]{0,4}",
    "STEPS": r"[1-9][0-9]{0,5}",
    "LIMIT": r"[0-9]{1,6}",
    # A built-in driver or the config of DRIVER_PLUGIN (alpasim_plugin_errors tells them apart)
    "DRIVER": r"[a-z][a-z0-9_]{1,63}",
    "PRESET": r"[a-z0-9_, ]+",  # validate_params normalises 'a, b,a' to 'a,b'
    # Only the launcher sets it. Validate and the runner check each file's sha256
    "PRESET_FILES": rf"{PRESET_FILE_NAME.pattern}=[0-9a-f]{{64}}(,{PRESET_FILE_NAME.pattern}=[0-9a-f]{{64}})"
    rf"{{0,{MAX_PRESET_FILES - 1}}}",
    "INSTANT_NUREC": r"[01]",
    "HARVEST": r"[01]",
    "HARMONIZER": r"[01]",
    "CAPTION": r"[01]",
    "OFFLOAD_GUARDRAIL": r"[01]",
    "REASONING_OVERLAY": r"[01]",
    "KEEP_STEPS": r"[01]",
    # 1: the built-in Alpamayo drivers decode the images on the CPU, not the GPU. Recommended when one driver serves
    # several rollouts at once (docs/nurec-alpasim-extras.md)
    "CPU_DECODE": r"[01]",
    "PLANNER_DELAY_MS": r"[0-9]{1,4}",
    "QUALITY_GATE": r"[01]",
    "NCORE_OUT": r"[01]",
    # The classes that a variant must keep (transfer_errors checks the words)
    "KEEP_CLASSES": r"[a-z_]+(,[a-z_]+)*",
    "INSTANT_NUREC_MODEL": r"pa-front|pa-multiview|pq-front",
    "HARVEST_TIMEOUT": r"[1-9][0-9]*m",
    # Asset Harvester's --track-ids (the form of TRACK_ID of scripts/scene_tracks.py)
    "HARVEST_TRACKS": r"[A-Za-z0-9_.:-]{1,128}(,[A-Za-z0-9_.:-]{1,128}){0,49}",
    "SPLIT_ALGO": r"transnetv2|fixed-stride",
    "EMBED_ALGO": r"cosmos-embed1-(224p|336p|448p)",
    "NUREC_RUN": _RUN_REF,
    "ALPAGYM_RUN": _RUN_REF,
    "AUTOLABEL_RUN": _RUN_REF,
    "SOURCE": r"cuboids|detections|both",
    "SCENE_IDS": r"[A-Za-z0-9_,.-]*",
    "SUITE": r"[A-Za-z0-9_.-]*",
    # Pins one NVIDIA scene's artifact (a row of AlpaSim's clip_catalog.csv): a scene ID alone takes the newest
    "SCENE_UUID": r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    # run_alpasim.sh stops on a scene with other bytes
    "SCENE_SHA256": r"[0-9a-f]{64}",
    "EXPERIMENT": r"[A-Za-z0-9_.-]+",
    # It goes into Hydra overrides: with no space or quote it adds no other override
    "LOCAL_USDZ_DIR": r"/[A-Za-z0-9._/-]+",
    "NUREC_RUNS": rf"{_RUN_REF}(,{_RUN_REF})*",
    # REWARD_FILE: an operator's terms file. run_alpagym.sh compares its sha256 before it uses it
    "REWARD": "|".join(ALPAGYM_REWARDS),
    "REWARD_FILE": rf"s3://{_S3_BUCKET}/datasets/[A-Za-z0-9._/-]+\.(yaml|yml|json)",
    "REWARD_FILE_SHA256": r"[0-9a-f]{64}",
    # alpasim_env_errors checks the range
    "MAX_EPISODES": r"[1-9][0-9]{0,5}",
    # The form only: alpagym_errors checks the keys and values
    "ALPAGYM_OVERRIDES": r"[a-z0-9_.]{1,64}=[0-9.eE-]{1,16}(,[a-z0-9_.]{1,64}=[0-9.eE-]{1,16})*",
    # AlpaGym starts from that run's driver/, not from the Alpamayo (1.5) release
    "INIT_ALPAGYM_RUN": _RUN_REF,
    # The rollout judge (rollout_judge_errors)
    "SOURCE_RUN": rf"(alpasim|alpasim-batch|flywheel-mine|flywheel-label-sample)/{_RUN_REF}",
    "VOTES": r"1|3|5",
    "MILESTONES": r"auto|always|off",
    "ORDER_CHECK": r"[01]",
    "REUSE": r"[01]",
    "MAX_ROLLOUTS": r"[1-9][0-9]{0,3}",
    # A flywheel-candidate run: its pins become runner overrides, only those of HARNESS_PINS (harness_env)
    "HARNESS": _RUN_REF,
    # Upstream's GUIDANCE is an integer from 0 to 7
    "SEED": r"[0-9]{1,10}",
    "NUM_STEPS": r"[1-9][0-9]{0,3}",
    "GUIDANCE": r"[0-7]",
    # Copies of SCENE_EDIT_*_RE of scripts/scene_edit.sh
    "SCENE_EDIT": r"[01]",
    "ASSET_SWAP": r"[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+)*",
    "EXCLUDE_OBJECTS": r"[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+)*",
    "NAV_TEXT": _DRIVER_TEXT,
    "ASSET_SWAP_SCALE": r"[0-9]{1,2}(\.[0-9]{1,3})?",
    # The checks of run_transfer.sh. NCORE_START_S: an NCORE_S3 sequence can be longer than 20 s (CLIP_ID: 0 to 19)
    "INPUT": r"clips|ncore",
    "NCORE_CONTROL": r"preset|lidar|both",
    # Only [a-z0-9_]: the runners use it in file names (CAMERA_RE of ncore_plan.py)
    "NCORE_CAMERA": r"[a-z][a-z0-9_]{1,63}",
    "NCORE_LIDAR": r"[a-z][a-z0-9_]{1,63}",
    "NCORE_SECONDS": r"[1-9]|1[0-9]|20",
    # 4 s is the clip as it is (scripts/clip_window.py)
    "CLIPS_SECONDS": r"[4-9]|1[0-9]|20",
    "NCORE_START_S": r"0|[1-9][0-9]{0,4}",
    # A pai scenario preview run (docs/scenario-builder.md)
    "SCENARIO_RUN": _RUN_REF,
    "SCENARIO_CONTROL": r"preset|preview|both",
    "MV_VIEWS": r"[a-z_,]*",
    "MV_CHUNKS": r"[1-4]",
    "MV_CONTROL": r"lidar|s3",
    # A commit of the CLIP_ID dataset, not a branch such as main
    "HF_DATASET_REV": r"[0-9a-f]{40}",
    "MV_CONTROL_WEIGHT": r"0(\.[0-9]{1,3})?|1(\.0{1,3})?",
    # A trailing '/' is a prefix. Copies of FORMATS of scripts/driver_plugin.py (tests/test_alpasim_plugins.py)
    "DRIVER_PLUGIN": rf"{_PLUGIN_KEY}[A-Za-z0-9._-]{{1,200}}\.whl",
    "DRIVER_WEIGHTS": rf"{_PLUGIN_KEY}[A-Za-z0-9._-]+/?",
    "DRIVER_DATA": rf"{_PLUGIN_KEY}[A-Za-z0-9._-]+/?",
    "DRIVER_PLUGIN_SHA256": r"[0-9a-f]{64}",
    "DRIVER_PLUGIN_REQUIREMENTS_SHA256": r"[0-9a-f]{64}",
    "DRIVER_WEIGHTS_SHA256": r"[0-9a-f]{64}",
    "DRIVER_DATA_SHA256": r"[0-9a-f]{64}",
    # Under maps/ only the map.xodr of a dataset import (the one form with '=')
    "SCENE_MAP": rf"s3://{_S3_BUCKET}/(?:[A-Za-z0-9._/-]+\.xodr|{LAYOUT.MAP_XODR_KEY})",
    # replay: the log (default). catk: a model on the GPU. track_idm: the logged paths with yielding speeds, on the CPU
    "TRAFFIC": r"replay|catk|track_idm",
    # auto adds a flat ground mesh to a scene without mesh_ground.ply (scripts/own_scene.sh)
    "GROUND": r"auto|none",
    # µs after the first rig pose (scripts/own_scene.sh)
    "START_OFFSET_US": r"0|[1-9][0-9]{0,9}",
    # The same for one NVIDIA scene (SCENE_UUID)
    "SCENE_START_US": r"0|[1-9][0-9]{0,9}",
    # A sensor name of the scene's rig: the front wide camera of alpamayo2_edge_1cam, or a world model's start camera
    "FRONT_CAMERA": r"[a-z0-9][a-z0-9_]{0,63}",
    # Upstream's max_generation_length. scripts/alpasim_a2e_driver/a2e_driver.sh checks 64 to 4096
    "A2E_REASONING_TOKENS": r"[1-9][0-9]{1,3}",
    # An alpamayo2edgesft run: the driver loads its last model/checkpoint-<N>/
    "A2E_CHECKPOINT_RUN": _RUN_REF,
    # a2e_robotics_1cam (research or evaluation only). The instruction is the goal of indoor mode
    "A2ER_MODE": r"indoor|offroad",
    "A2ER_INSTRUCTION": _DRIVER_TEXT,
    # RESUME_FROM: another run of the same stage (docs/design/spot-resume.md)
    "RESUME": r"[01]",
    "RESUME_CKPT": r"[01]",
    "RESUME_FROM": _RUN_REF,
    # NuRec aux reuse across runs (docs/nurec-alpasim-extras.md)
    "AUX_REUSE": r"[01]",
    # Only the IDs: the text stays in the requirements tool (docs/design/safety-evidence.md D6)
    "REQUIREMENT": rf"{_REQ_ID}(,{_REQ_ID})*",
    # logged: the recorded path (docs/design/safety-evidence.md D3)
    "EGO": r"closed|logged",
    # recorded: the logged frames (D4). omnidreams, sim-auto: a world model makes one front-wide camera
    # (docs/design/generative-simulation.md D1, D36)
    "RENDERER": r"nurec|recorded|omnidreams|sim-auto",
    # sim-auto only (D37)
    "ATTENTION": r"auto|flash4|flex",
    # Also render WSM V3, for the MV_CONTROL_S3 of transfer-mv
    "WSM_V3": r"[01]",
    # Seconds: the second before it is the context, inside the 20 s clip
    "CONTEXT_END_S": r"[1-9]|1[0-9]",
    # CAPTIONS_S3: one <camera_key>.json per view
    "WSM_RUN": _RUN_REF,
    # A cosmos3-auto run of a route b scenario: the runner builds the scene from it (scripts/route_b_scene.py)
    "TRANSFER_AUTO_RUN": _RUN_REF,
    "CAPTIONS_S3": rf"s3://{_S3_BUCKET}/datasets/[A-Za-z0-9._/-]+/?",
    "LIDAR_OUT": r"[01]",
    # CAMERA: the camera rule of stacks/layout.py
    "MAX_CLIPS": r"[1-9][0-9]{0,2}",
    "CAMERA": r"[a-z0-9][a-z0-9_-]{0,63}",
    # A benchmark override for Cosmos 3. The runner checks its text before generation
    "NEGATIVE_PROMPT_S3": rf"s3://{_S3_BUCKET}/datasets/[A-Za-z0-9._/-]+\.txt",
    # An R1 fine-tune in Hugging Face layout. SHA256: of checkpoint.SHA256SUMS (scripts/alpamayo_export/ckpt_check.py)
    "ALPAMAYO_CHECKPOINT": rf"s3://{_S3_BUCKET}/datasets/alpamayo/[A-Za-z0-9._-]{{1,128}}/",
    "ALPAMAYO_CHECKPOINT_SHA256": r"[0-9a-f]{64}",
    # 1: also upload runtime/ (TensorRT and CUDA libraries) and the plugin wheel (docs/design/alpamayo-export.md D7)
    "WRITE_PLUGIN": r"[01]",
    # nurec-render: an NDAS rig JSON, and the Harmonizer mode
    "RIG_JSON": rf"s3://{_S3_BUCKET}/datasets/[A-Za-z0-9._/-]+\.json",
    "HARMONIZE": r"temporal|nontemporal|0",
    # nurec-serve and alpasim-env: each stage checks its own range
    "IDLE_MINUTES": r"[1-9][0-9]{0,3}",
    "HOURS": r"[1-9][0-9]?",
    # ';'-separated Hydra overrides, appended last. The UI reads this form (A-Za-z0-9 first) as "plain text". An
    # override can change images and commands: wiz_extra_errors has the key rules
    "WIZ_EXTRA": rf"[A-Za-z0-9 !-~]{{1,{MAX_VALUE_LEN}}}",
    # Copies of URI_RE / PAIR_RE of scripts/openscenario.py (openscenario_errors checks the rest)
    "OPENSCENARIO": rf"s3://{_S3_BUCKET}/datasets/[A-Za-z0-9._/-]+\.xosc",
    "OPENSCENARIO_TRACKS": r"[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+)*",
    # SFT weights for a built-in driver. A name must not start with '.'
    "DRIVER_CKPT_S3": rf"s3://{_S3_BUCKET}/datasets/(?:{_KEY_SEG}/)*{_KEY_SEG}/?",
}
# The UI's Browse lists (GET /api/lookup?kind=…): key -> kind. run:<stage>: runs of that stage. run: of the stage to
# launch
LOOKUP: dict[str, str] = {
    "NUREC_RUN": "run:nurec",
    "ALPAGYM_RUN": "run:alpagym",
    "AUTOLABEL_RUN": "run:autolabel",
    "WSM_RUN": "run:cosmos3-wsm",
    "TRANSFER_AUTO_RUN": "run:cosmos3-auto",
    "INIT_ALPAGYM_RUN": "run:alpagym",
    "RESUME_FROM": "run",
    "CLIP_ID": "clip-id",
    "TRAIN_CLIPS": "clip-id",
    "EVAL_CLIPS": "clip-id",
    "CLIPS": "clip",
    "CLIPS_PREFIX": "clips-prefix",
    "DATASET_S3": "dataset:ncore",
    "NCORE_S3": "dataset:ncore",
    "SCENE_USDZ": "scene",
    "LABELS_S3": "labels",
}
# Keys of a run that a pai command makes, not a launch -> its RUN_DIRS family of stacks/layout.py. No Browse list
RUN_REFS: dict[str, str] = {"SCENARIO_RUN": "scenario"}
# Space-separated lists: a Browse pick appends to them
LOOKUP_LISTS = ("CLIPS", "TRAIN_CLIPS", "EVAL_CLIPS")
# The keys that need SCENE_EDIT=1
SCENE_EDIT_KEYS = ("ASSET_SWAP", "EXCLUDE_OBJECTS", "NAV_TEXT", "ASSET_SWAP_SCALE")
NAV_TEXT_DRIVERS = ("alpamayo1_5", "alpamayo1_5_cfg_guidance", "alpamayo1_5_1cam")


def run_folder_prefixes(stage_dir: str) -> tuple[str, ...]:
    """The runs of a stage: runs/stage=<dir>/ (the run template of stacks/layout.py)."""
    return (f"runs/stage={stage_dir}/",)


# S3 inputs only under prefixes that GPU roles read and GPU jobs cannot write, or the output of an earlier stage. Only
# AutolabelTrainInstanceRole writes the autolabel-train runs
AUTOLABEL_MODEL_PREFIXES = ("datasets/", *run_folder_prefixes("autolabel-train"))
# ncore/: the copies of pai data ncore-export (only its role writes there)
NCORE_INPUT_PREFIXES = ("datasets/", "ncore/")
S3_PREFIX: dict[str, str | tuple[str, ...]] = {
    # POINTS_S3 in a cosmos3 run: only the form of cosmos3_points_run (only Cosmos3InstanceRole writes there)
    "DATASET_S3": NCORE_INPUT_PREFIXES,
    "POINTS_S3": ("datasets/", *run_folder_prefixes("cosmos3")),
    "CHECKPOINT_S3": AUTOLABEL_MODEL_PREFIXES,
    "MODEL_CONFIG_S3": AUTOLABEL_MODEL_PREFIXES,
    "AUX_S3": ("datasets/", *run_folder_prefixes("nurec")),
    "SCENE_USDZ": "runs/",
    # The training role reads only datasets/: the operator copies the sets there from runs/desktop/labels/
    "LABELS_S3": "datasets/labels/",
    # MV_CONTROL_S3 in a cosmos3 run: only the form of wsm_control_run
    "NCORE_S3": NCORE_INPUT_PREFIXES,
    "MV_CONTROL_S3": ("datasets/", *run_folder_prefixes("cosmos3")),
    # maps/: only the map.xodr of a dataset import, which the AlpaSim roles read (docs/design/datasets.md D11)
    "SCENE_MAP": ("datasets/", "runs/", "maps/"),
    "CAPTIONS_S3": "datasets/",
    "NEGATIVE_PROMPT_S3": "datasets/",
    # Only the operator writes there: the AlpaSim roles only read
    "DRIVER_PLUGIN": "models/alpasim/",
    "DRIVER_WEIGHTS": "models/alpasim/",
    "DRIVER_DATA": "models/alpasim/",
    "ALPAMAYO_CHECKPOINT": "datasets/alpamayo/",
    "RIG_JSON": "datasets/",
    "OPENSCENARIO": "datasets/",
    "DRIVER_CKPT_S3": "datasets/",
    "REWARD_FILE": "datasets/",
}

# Runner role -> the SSM contract (component, key) that publishes it. Step Functions passes these roles
ROLE_CONTRACT: dict[str, tuple[str, str]] = {
    "gpu": ("base", "gpu-instance-role-arn"),
    "alpasim": ("base", "alpasim-instance-role-arn"),
    "annotation": ("annotation", "instance-role-arn"),  # -c annotationRender=true
    "autolabel-train": ("autolabel-train", "instance-role-arn"),  # -c autolabelTrain=true
    "cosmos3": ("cosmos3", "instance-role-arn"),  # -c cosmos3=true
    "alpamayo-export": ("alpamayo-export", "instance-role-arn"),  # -c alpamayoExport=true
    "rollout-judge": ("rollout-judge", "instance-role-arn"),  # -c rolloutJudge=true
}


def lt_env(stage: str) -> str:
    """The Lambda env name of a stage's launch template ID ('-' is not allowed: transfer-mv -> LT_TRANSFER_MV)."""
    return "LT_" + stage.upper().replace("-", "_")


# Runner variables of bin/run-gpu.sh only. Empty: Step Functions takes the same, WIZ_EXTRA too. pipeline_cli/ui reads it
OPERATOR_ONLY_ENV: dict[str, tuple[str, ...]] = {}

# The value rules of STAGES (rule_errors). The UI's launch form sorts the keys with them. An item is a key (a
# non-empty value), "KEY=VALUE" or a list of items (any of them):
#   one_of   exactly one item of each group
#   excludes at most one item of each group
#   needs    if the key (or KEY=VALUE) holds, every one of its items is required
# "why": the refusal text, by the key of needs or the first item of a group. Copies of runner checks
# (autolabel_errors, scene_edit_errors) do not go here
_RESUME_OFF = "RESUME=0 turns resume off; it does not combine with RESUME_FROM or RESUME_CKPT=1"
NCORE_LIDAR_WHY = (
    "NCORE_LIDAR names the LiDAR of an NCORE_S3 sequence for the LiDAR depth control (NCORE_CONTROL=lidar or both); "
    "a PhysicalAI-AV CLIP_ID has one LiDAR"
)
# The keys of launch nurec that a harvest only (NUREC_RUN) does not take
_NUREC_TRAINING = (
    "CLIP_ID",
    "DATASET_S3",
    "AUTOLABEL_RUN",
    "HF_DATASET_REV",
    "CAMERAS",
    "LIDAR",
    "EPOCHS",
    "AUX_ARGS",
    "AUX_S3",
    "NRE_CONFIG",
    "NRE_OVERRIDES",
    "INSTANT_NUREC=1",
    "INSTANT_NUREC_MODEL",
    "RESUME_FROM",
    "RESUME_CKPT=1",
)
# "outputs": key regexes that CheckOutputs requires in the run folder after a success. A (regex, parameter) entry only
# when that parameter is set. Only what goes up before the EXIT trap writes run.json (not the logs or gpu.csv).
# "step", "about": UI display only. "ud_guard_min": the default billing guard in minutes (guards() applies pai.toml).
# "ngc_key": the user data gets SECRET_ARN, and the launch checks need the NGC key (bin/lib/checklist.py)
STAGES: dict[str, dict] = {
    # Stage 5 Cosmos (Transfer 2.5): about 65GB VRAM. The sample count sets the guard
    "transfer": {
        "stage_tag": "5",
        "runner": "run_transfer.sh",
        "lt": "transfer",
        "role": "gpu",
        "step": "Single-view Transfer",
        "about": (
            "Cosmos (Transfer 2.5) re-renders clips (CLIPS: a clip of the data lake as the scene of CLIPS_SECONDS "
            "around it, an NCore clip with INPUT=ncore, or the front video of a scenario preview, SCENARIO_RUN) under "
            "preset prompts such as real2real_rain or real2real_snow (PRESET; `launch presets transfer` lists them), "
            "and the quality gate sorts the videos into outputs/ and rejected/."
        ),
        "ngc_key": False,
        "home": False,
        "types": ["g7e.2xlarge", "g7e.4xlarge", "g7e.8xlarge", "p5.4xlarge"],
        "ud_guard_min": None,  # transfer_guard() (default_guard: one sample)
        "backends": ["ec2", "batch"],
        # A run can reject every video. NCORE_OUT=1: checks.json goes up last
        "outputs": [
            r"(outputs|rejected)/.+\.mp4",
            r"summary\.json",
            (r"ncore/[a-z0-9_]+/[A-Za-z0-9_.-]+/checks\.json", "NCORE_OUT"),
        ],
        "env": [
            "CLIPS",
            "CLIPS_SECONDS",
            "PRESET",
            "GUIDANCE",
            "SEED",
            "NUM_STEPS",
            "OFFLOAD_GUARDRAIL",
            "PROMPT_TEXT",
            "INPUT",
            "CLIP_ID",
            "NCORE_S3",
            "NCORE_CAMERA",
            "NCORE_SECONDS",
            "NCORE_START_S",
            "NCORE_CONTROL",
            "NCORE_LIDAR",
            "HF_DATASET_REV",
            "QUALITY_GATE",
            "NCORE_OUT",
            "KEEP_CLASSES",
            "SCENARIO_RUN",
            "SCENARIO_CONTROL",
            "PRESET_FILES",  # set by --preset-file
        ],
        "required": [],
        "one_of": [["CLIPS", "CLIP_ID", "NCORE_S3", "SCENARIO_RUN"]],
        "excludes": [["INPUT=ncore", ["CLIPS", "SCENARIO_RUN"]], ["KEEP_CLASSES", "QUALITY_GATE=0"]],
        # NCORE_OUT=1: outputs derived from PhysicalAI-AV (CLIP_ID) must not become a dataset outside runs/
        "needs": {
            **{
                k: ["INPUT=ncore"]
                for k in ("CLIP_ID", "NCORE_S3", "NCORE_CAMERA", "NCORE_SECONDS", "NCORE_START_S", "NCORE_CONTROL")
            },
            "HF_DATASET_REV": ["INPUT=ncore", "CLIP_ID"],
            "NCORE_OUT=1": ["INPUT=ncore", "NCORE_S3"],
            "SCENARIO_CONTROL": ["SCENARIO_RUN"],
            "CLIPS_SECONDS": ["CLIPS"],
            "NCORE_LIDAR": ["NCORE_S3", ["NCORE_CONTROL=lidar", "NCORE_CONTROL=both"]],
        },
        "why": {
            "NCORE_LIDAR": NCORE_LIDAR_WHY,
            "INPUT=ncore": "INPUT=ncore reads CLIP_ID / NCORE_S3, not CLIPS or SCENARIO_RUN",
            "CLIPS_SECONDS": (
                "CLIPS_SECONDS is the scene around each clip of CLIPS: not with INPUT=ncore (NCORE_SECONDS) or "
                "SCENARIO_RUN"
            ),
            "NCORE_OUT=1": (
                "NCORE_OUT=1 writes an NCore sequence only from an NCORE_S3 sequence of your own data: INPUT=ncore "
                "NCORE_S3=… (outputs derived from a PhysicalAI-AV CLIP_ID stay in runs/)"
            ),
            "KEEP_CLASSES": "KEEP_CLASSES is a check of the quality gate: it does not take QUALITY_GATE=0",
        },
    },
    # Stage 5 multiview (-c transferMultiview=true). It writes transfer's run folder, so the role stays GpuInstanceRole
    "transfer-mv": {
        "stage_tag": "5",
        "runner": "run_transfer.sh",
        "lt": "transfer-mv",
        "role": "gpu",
        "step": "Multiview Transfer",
        "about": (
            "Cosmos (Transfer 2.5) auto/multiview re-renders the seven synchronised cameras of one NCore clip "
            "(CLIP_ID or NCORE_S3) together on 8 GPUs, into the same runs/transfer/ folder. MV_CHUNKS (1-4) sets its "
            f"length, 29 frames at 10 fps and 28 for each further chunk: {MV_DEFAULT_CHUNKS} by default "
            f"({(MV_CHUNK + (MV_CHUNK - MV_OVERLAP) * (MV_DEFAULT_CHUNKS - 1)) / MV_FPS:g} s from NCORE_START_S)."
        ),
        "ngc_key": False,
        "home": False,
        "runs": "transfer",
        "fixed_env": {"INPUT": "ncore", "MULTIVIEW": "1"},
        "types": TRANSFER_MV_TYPES,
        "ud_guard_min": None,  # as transfer
        "backends": ["ec2"],
        # a sample with a broken view goes to rejected/ (view_integrity)
        "outputs": [r"(outputs|rejected)/.+\.mp4", r"summary\.json"],
        "env": [
            "CLIP_ID",
            "NCORE_S3",
            "NCORE_START_S",
            "PRESET",
            "GUIDANCE",
            "SEED",
            "NUM_STEPS",
            "OFFLOAD_GUARDRAIL",
            "PROMPT_TEXT",
            "MV_VIEWS",
            "MV_CHUNKS",
            "MV_CONTROL",
            "MV_CONTROL_S3",
            "MV_CONTROL_WEIGHT",
            "NCORE_LIDAR",
            "HF_DATASET_REV",
        ],
        "required": [],
        "one_of": [["CLIP_ID", "NCORE_S3"]],
        "needs": {
            "NCORE_LIDAR": ["NCORE_S3"],
            "HF_DATASET_REV": ["CLIP_ID"],
            "MV_CONTROL=s3": ["MV_CONTROL_S3"],
            "MV_CONTROL_S3": ["MV_CONTROL=s3"],
        },
        "why": {
            "NCORE_LIDAR": (
                "NCORE_LIDAR names the LiDAR of an NCORE_S3 sequence for the LiDAR depth control "
                "(MV_CONTROL=lidar, the default); a PhysicalAI-AV CLIP_ID has one LiDAR"
            ),
            "HF_DATASET_REV": "HF_DATASET_REV selects the PhysicalAI-AV revision of CLIP_ID (not NCORE_S3)",
            "MV_CONTROL=s3": "MV_CONTROL=s3 and MV_CONTROL_S3 go together",
            "MV_CONTROL_S3": "MV_CONTROL=s3 and MV_CONTROL_S3 go together",
        },
    },
    # Stage 6 NuRec AV (needs RT cores and 128GB RAM or more)
    "nurec": {
        "stage_tag": "6",
        "runner": "run_nurec.sh",
        "lt": "nurec",
        "role": "gpu",
        "step": "NuRec reconstruction",
        "about": (
            "NuRec reconstructs one NCore clip (a PhysicalAI-AV CLIP_ID, or your recording with "
            "DATASET_S3; without either, a PhysicalAI-AV sample clip) into a neural scene, output/…/last.usdz, that "
            "AlpaSim and nurec-render load. "
            "AUTOLABEL_RUN puts the tracks of an auto-label run of the same DATASET_S3 into the scene. "
            "HARVEST=1 with NUREC_RUN harvests objects (HARVEST_TRACKS) from the scene of a finished run, untrained."
        ),
        "ngc_key": False,  # its images are in private ECR (`pai cache fill --fill nurec`)
        "home": True,
        "types": ["g6e.4xlarge", "g7e.4xlarge", "g6e.8xlarge", "g7e.8xlarge"],
        "ud_guard_min": 320,
        "backends": ["ec2", "batch"],
        "outputs": [r"output/(.+/)?(artifacts|usd-out)/last\.usdz"],
        "env": [
            "CLIP_ID",
            "CAMERAS",
            "EPOCHS",
            "DATASET_S3",
            "AUTOLABEL_RUN",
            "LIDAR",
            "AUX_ARGS",
            "NRE_CONFIG",
            "NRE_OVERRIDES",
            "AUX_S3",
            "AUX_REUSE",
            "INSTANT_NUREC",
            "INSTANT_NUREC_MODEL",
            "HARVEST",
            "HARVEST_MAX_SAMPLES",
            "HARVEST_TIMEOUT",
            "HARVEST_CAMERAS",
            "HARVEST_TRACKS",
            "NUREC_RUN",
            "RESUME",
            "RESUME_CKPT",
            "RESUME_FROM",
            "HF_DATASET_REV",
        ],
        "required": [],
        # One input at most: with DATASET_S3, run_nurec.sh never reads CLIP_ID
        "excludes": [
            ["RESUME=0", ["RESUME_FROM", "RESUME_CKPT=1"]],
            ["LIDAR=none", "INSTANT_NUREC=1"],
            ["CLIP_ID", "DATASET_S3"],
            ["NUREC_RUN", [*_NUREC_TRAINING]],
        ],
        "needs": {
            "HF_DATASET_REV": ["CLIP_ID"],
            "AUTOLABEL_RUN": ["DATASET_S3"],
            "HARVEST_TRACKS": ["HARVEST=1"],
        },
        "why": {
            "NUREC_RUN": "NUREC_RUN harvests the scene of a finished nurec run and trains nothing: it reads that run's "
            "own input, so it takes none of " + ", ".join(_NUREC_TRAINING),
            "HARVEST_TRACKS": "HARVEST_TRACKS (--harvest-tracks) chooses the tracks of HARVEST=1 (--harvest)",
            "CLIP_ID": "CLIP_ID (a PhysicalAI-AV clip) and DATASET_S3 (your NCore sequence) are two inputs: give one of "
            "them, or neither for the PhysicalAI-AV sample clip",
            "RESUME=0": _RESUME_OFF,
            "LIDAR=none": "INSTANT_NUREC=1 (--instant-nurec) needs a lidar: the camera-only recipe (LIDAR=none) sets its "
            "own initialization after the seed, so the training would not use it; drop --instant-nurec, or give "
            "--lidar <id>",
            "HF_DATASET_REV": "HF_DATASET_REV selects the PhysicalAI-AV revision of CLIP_ID (not DATASET_S3)",
            "AUTOLABEL_RUN": "AUTOLABEL_RUN puts its tracks into the NCore sequence that the auto-label run read "
            "(DATASET_S3)",
        },
    },
    # Stage 6 render and Harmonizer (NuRec's template and role). The guard is provisional, not measured
    "nurec-render": {
        "stage_tag": "6",
        "runner": "run_nurec_render.sh",
        "lt": "nurec",
        "role": "gpu",
        "step": "Render + Harmonizer",
        "about": (
            "Renders a NuRec scene (NUREC_RUN or SCENE_USDZ) through its own cameras or a target rig (RIG_JSON) "
            "and enhances each camera's frames with NVIDIA Harmonizer, into raw/, harmonized/ and video/."
        ),
        "ngc_key": True,
        "home": True,
        "types": ["g6e.4xlarge", "g7e.4xlarge", "g6e.8xlarge", "g7e.8xlarge"],
        "ud_guard_min": 240,
        "backends": ["ec2"],
        "outputs": [r"raw/camera_[A-Za-z0-9_]+/[0-9]{6}\.png", r"timestamps\.json"],
        "env": ["NUREC_RUN", "SCENE_USDZ", "RIG_JSON", "HARMONIZE"],
        "required": [],
        "one_of": [["NUREC_RUN", "SCENE_USDZ"]],
        "why": {
            "NUREC_RUN": "set exactly one of NUREC_RUN (a nurec run) and SCENE_USDZ (s3://<artifacts-bucket>/runs/….usdz)"
        },
    },
    # The NuRec render service: on the loopback, reached through an SSM port forward only. The guard is provisional: the
    # idle stop usually ends a service first (docs/design/byo-models.md D15)
    "nurec-serve": {
        "stage_tag": "6",
        "runner": "run_nurec_serve.sh",
        "lt": "alpasim",
        "role": "alpasim",
        "step": "NuRec render service",
        "about": (
            "Serves AlpaSim's NuRec renderer for scenes of operator data (NUREC_RUN or NUREC_RUNS) on the loopback of "
            "the instance, for an outside simulator through an SSM port forward, until IDLE_MINUTES without a "
            "connection, HOURS or the billing guard. It keeps no render."
        ),
        "ngc_key": False,
        "home": True,
        "types": ["g6e.4xlarge", "g7e.4xlarge", "g6e.8xlarge", "g7e.8xlarge"],
        "ud_guard_min": 300,
        "backends": ["ec2"],
        "outputs": [r"serve\.json"],
        "env": ["NUREC_RUN", "NUREC_RUNS", "IDLE_MINUTES", "HOURS"],
        "required": [],
        "one_of": [["NUREC_RUN", "NUREC_RUNS"]],
        "why": {
            "NUREC_RUN": "set exactly one of NUREC_RUN (one nurec run) and NUREC_RUNS (nurec runs, comma-separated)"
        },
    },
    # Stage 8 AlpaSim closed loop (instance_types() takes the types of the driver)
    "alpasim": {
        "stage_tag": "8",
        "runner": "run_alpasim.sh",
        "lt": "alpasim",
        "role": "alpasim",
        "step": "AlpaSim closed loop",
        "about": (
            "AlpaSim drives a policy (DRIVER, or AlpaGym weights with ALPAGYM_RUN, or the fine-tuned Alpamayo 2 "
            "Edge of an alpamayo2edgesft run with A2E_CHECKPOINT_RUN) through NuRec scenes in closed loop and "
            "writes the rollout videos and the metrics (aggregate/). RENDERER=omnidreams makes "
            "the camera with the OmniDreams world model instead, on NVIDIA scenes (default: the scene of AlpaSim's "
            "managed_flashdreams preset) or a scene from your drives (NUREC_RUN or SCENE_USDZ), with DRIVER=vavam "
            "(default), alpamayo1_5_1cam, alpamayo2_edge_1cam or a driver plugin of its one camera, on a g7e type "
            "(default: g7e.4xlarge, then g7e.8xlarge and g7e.12xlarge; g7e.12xlarge for alpamayo1_5_1cam, which "
            "needs its own GPU); NuRec stays the renderer of validation scores. RENDERER=sim-auto makes the camera "
            "with Cosmos 3 (Nano Sim-Auto) on NVIDIA scenes or a scene from your drives (NUREC_RUN or SCENE_USDZ; no "
            "driver plugin), with the same drivers, on the g7e types of OmniDreams, then the 8-GPU H100, H200 and "
            "B200 types (p5.48xlarge first); ATTENTION=auto (default) runs FlexAttention on the RTX PRO 6000 of g7e "
            "and the released FlashAttention-4 config on the others. TRANSFER_AUTO_RUN (a cosmos3-auto run of a route "
            "b scenario) builds the scene on the instance from that run's front-wide video, its WSM run's camera and "
            "its preview's Ego, actors and map, for RENDERER=sim-auto (default) or omnidreams."
        ),
        "ngc_key": False,
        "home": False,
        "types": None,
        # guard_minutes adds the minutes of a prepared driver and of a world-model renderer
        "ud_guard_min": 180,
        "backends": ["ec2", "batch"],
        "outputs": [r"aggregate/.+"],
        # What bin/run-gpu.sh passes, except its own and ALPASIM_DCGM_EXPORTER (tests/test_orchestration_backends.py)
        "env": [
            "DRIVER",
            "SCENE_IDS",
            "SUITE",
            "SCENE_UUID",
            "SCENE_SHA256",
            "SCENE_USDZ",
            "NUREC_RUN",
            "TRANSFER_AUTO_RUN",
            "SCENE_MAP",
            "START_OFFSET_US",
            "SCENE_START_US",
            "GROUND",
            "FRONT_CAMERA",
            "A2E_REASONING_TOKENS",
            "A2E_CHECKPOINT_RUN",
            "A2ER_MODE",
            "A2ER_INSTRUCTION",
            "ALPAGYM_RUN",
            "HARMONIZER",
            "REASONING_OVERLAY",
            "PLANNER_DELAY_MS",
            "KEEP_STEPS",
            "CPU_DECODE",
            "TRAFFIC",
            "SCENE_EDIT",
            "ASSET_SWAP",
            "EXCLUDE_OBJECTS",
            "NAV_TEXT",
            "ASSET_SWAP_SCALE",
            "REQUIREMENT",
            "EGO",
            "RENDERER",
            "ATTENTION",
            "DRIVER_PLUGIN",
            "DRIVER_PLUGIN_SHA256",
            "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
            "DRIVER_WEIGHTS",
            "DRIVER_WEIGHTS_SHA256",
            "DRIVER_DATA",
            "DRIVER_DATA_SHA256",
            "WIZ_EXTRA",
            "OPENSCENARIO",
            "OPENSCENARIO_TRACKS",
            "DRIVER_CKPT_S3",
            "HARNESS",
        ],
        "required": [],
        # One scene source. The "needs" take TRANSFER_AUTO_RUN for SCENE_MAP, FRONT_CAMERA and SCENE_SHA256, so that
        # only the refusal of transfer_auto_errors shows
        "excludes": [
            ["SCENE_IDS", "SUITE", ["NUREC_RUN", "SCENE_USDZ"], "TRANSFER_AUTO_RUN"],
            ["DRIVER_CKPT_S3", "A2E_CHECKPOINT_RUN"],
        ],
        "needs": {
            "SCENE_MAP": [["SCENE_USDZ", "NUREC_RUN", "TRANSFER_AUTO_RUN"]],
            "START_OFFSET_US": [["NUREC_RUN", "SCENE_USDZ", "TRANSFER_AUTO_RUN"]],
            "GROUND": [["NUREC_RUN", "SCENE_USDZ", "TRANSFER_AUTO_RUN"]],
            "FRONT_CAMERA": [
                ["NUREC_RUN", "SCENE_USDZ", "TRANSFER_AUTO_RUN"],
                ["DRIVER=alpamayo2_edge_1cam", "RENDERER=omnidreams", "RENDERER=sim-auto"],
            ],
            "A2E_REASONING_TOKENS": [["DRIVER=alpamayo2_edge", "DRIVER=alpamayo2_edge_1cam"]],
            "A2E_CHECKPOINT_RUN": [["DRIVER=alpamayo2_edge", "DRIVER=alpamayo2_edge_1cam"]],
            "A2ER_MODE": [["DRIVER=a2e_robotics_1cam"]],
            "A2ER_INSTRUCTION": [["DRIVER=a2e_robotics_1cam"]],
            "ATTENTION": ["RENDERER=sim-auto"],
            "SCENE_UUID": ["SCENE_IDS"],
            "SCENE_START_US": ["SCENE_UUID"],
            "SCENE_SHA256": [["SCENE_IDS", "NUREC_RUN", "SCENE_USDZ", "TRANSFER_AUTO_RUN"]],
        },
        "why": {
            "SCENE_MAP": "SCENE_MAP needs a scene of your own (SCENE_USDZ or NUREC_RUN): NVIDIA scenes carry their "
            "own map",
            "SCENE_UUID": "SCENE_UUID needs SCENE_IDS with the one NVIDIA scene whose artifact it pins",
            "SCENE_START_US": "SCENE_START_US needs SCENE_UUID (with the one NVIDIA scene in SCENE_IDS): the start is a "
            "row of a scene-suite file that names that artifact",
            "SCENE_SHA256": "SCENE_SHA256 needs the one scene whose bytes it pins (SCENE_IDS, NUREC_RUN or SCENE_USDZ)",
            "GROUND": "GROUND needs a scene of your own (NUREC_RUN, SCENE_USDZ or TRANSFER_AUTO_RUN): NVIDIA scenes "
            "carry their own ground mesh",
            "A2E_REASONING_TOKENS": "A2E_REASONING_TOKENS needs DRIVER=alpamayo2_edge or alpamayo2_edge_1cam: the "
            "reasoning budget of Alpamayo 2 Edge",
            "A2E_CHECKPOINT_RUN": "A2E_CHECKPOINT_RUN needs DRIVER=alpamayo2_edge or alpamayo2_edge_1cam: the "
            "fine-tuned model of an alpamayo2edgesft run",
            "A2ER_MODE": "A2ER_MODE needs DRIVER=a2e_robotics_1cam: the mode of Alpamayo 2 Edge for Robotics",
            "A2ER_INSTRUCTION": "A2ER_INSTRUCTION needs DRIVER=a2e_robotics_1cam: the indoor language goal of Alpamayo 2 "
            "Edge for Robotics",
            "ATTENTION": "ATTENTION needs RENDERER=sim-auto: the attention of the Cosmos 3 (Nano Sim-Auto) generator",
            "FRONT_CAMERA": "FRONT_CAMERA needs a scene of your own (NUREC_RUN or SCENE_USDZ) and "
            "DRIVER=alpamayo2_edge_1cam, RENDERER=omnidreams or RENDERER=sim-auto: the scene camera that the driver "
            "takes as its front wide camera, or that the world model starts from",
            "START_OFFSET_US": "START_OFFSET_US needs a scene of your own (NUREC_RUN, SCENE_USDZ or "
            "TRANSFER_AUTO_RUN): an NVIDIA scene's start is SCENE_START_US with SCENE_UUID (RENDERER=omnidreams and "
            "sim-auto start it from its first frame)",
        },
    },
    # Stage 7 AlpaGym closed-loop RL (a training GPU and 2 or more rollout GPUs with RT cores)
    "alpagym": {
        "stage_tag": "7",
        "runner": "run_alpagym.sh",
        "lt": "alpasim",
        "role": "alpasim",
        "step": "AlpaGym RL",
        "about": (
            "AlpaGym trains Alpamayo (1.5) with closed-loop RL (GRPO) in AlpaSim on NVIDIA scenes (SCENE_IDS) and "
            "writes the trained weights as an AlpaSim driver to driver/. The plan refuses a scene of this pipeline's "
            "NuRec (NUREC_RUN, NUREC_RUNS): train on NVIDIA scenes."
        ),
        "ngc_key": True,
        "home": True,
        "types": ["g6e.12xlarge", "g6e.24xlarge"],
        "ud_guard_min": 240,
        "backends": ["ec2", "hyperpod"],
        # The improve loop's trained AlpaSim reads driver/
        "outputs": [r"runs/.+", *((r"driver/.+", k) for k in ("NUREC_RUN", "NUREC_RUNS", "SCENE_IDS"))],
        # No START_OFFSET_US: AlpaGym's AlpaSim starts each rollout at the scene's first camera frame
        "env": [
            "SCENE_IDS",
            "STEPS",
            "EXPERIMENT",
            "LOCAL_USDZ_DIR",
            "NUREC_RUN",
            "SCENE_MAP",
            "RESUME_CKPT",
            "RESUME_FROM",
            "NUREC_RUNS",
            "REWARD",
            "REWARD_FILE",
            "REWARD_FILE_SHA256",
            "ALPAGYM_OVERRIDES",
            "INIT_ALPAGYM_RUN",
        ],
        "required": [],
        # SCENE_IDS can select scenes of LOCAL_USDZ_DIR
        "excludes": [
            ["NUREC_RUN", "LOCAL_USDZ_DIR"],
            ["NUREC_RUNS", ["NUREC_RUN", "LOCAL_USDZ_DIR", "SCENE_IDS"]],
            ["REWARD", "REWARD_FILE"],
        ],
        "needs": {
            "SCENE_MAP": ["NUREC_RUN"],
            "RESUME_FROM": ["RESUME_CKPT=1"],
            "REWARD_FILE": ["REWARD_FILE_SHA256"],
            "REWARD_FILE_SHA256": ["REWARD_FILE"],
        },
        "why": {
            "SCENE_MAP": "SCENE_MAP needs a scene of your own (NUREC_RUN): NVIDIA scenes carry their own map",
            "RESUME_FROM": "RESUME_FROM needs RESUME_CKPT=1 (AlpaGym saves training checkpoints only with it)",
            "NUREC_RUNS": "NUREC_RUNS names every scene: no NUREC_RUN, LOCAL_USDZ_DIR or SCENE_IDS with it",
            "REWARD": "set only one of REWARD (a shipped reward), REWARD_FILE (your terms file)",
            "REWARD_FILE": "REWARD_FILE needs REWARD_FILE_SHA256 (the sha256 of the file's bytes: sha256sum FILE)",
            "REWARD_FILE_SHA256": "REWARD_FILE_SHA256 goes with REWARD_FILE",
        },
    },
    # Stage 8 environment API: one GPU for the renderer. The guard bounds the whole session, IDLE_MINUTES and
    # MAX_EPISODES end it sooner (docs/design/byo-models.md D10-D12)
    "alpasim-env": {
        "stage_tag": "8",
        "runner": "run_alpasim_env.sh",
        "lt": "alpasim",
        "role": "alpasim",
        "step": "AlpaSim environment API",
        "about": (
            "AlpaSim on NuRec scenes from your drives (NUREC_RUNS) without a driver of its own: an outside trainer resets "
            "episodes and steps them with its plans through an HTTP JSON API on the instance's loopback, which an "
            "SSM port forward reaches (scripts/alpasim_env/client.py). It writes episodes.jsonl (each episode's "
            "reward and end) and env.json (the port-forward command)."
        ),
        "ngc_key": False,
        "home": False,
        "types": ["g6e.4xlarge", "g6e.8xlarge", "g7e.4xlarge"],
        "ud_guard_min": 240,
        "backends": ["ec2"],
        "outputs": [r"episodes\.jsonl"],
        "env": [
            "NUREC_RUNS",
            "SCENE_MAP",
            "CAMERAS",
            "REWARD_FILE",
            "REWARD_FILE_SHA256",
            "IDLE_MINUTES",
            "MAX_EPISODES",
        ],
        "required": ["NUREC_RUNS"],
        "needs": {"REWARD_FILE": ["REWARD_FILE_SHA256"], "REWARD_FILE_SHA256": ["REWARD_FILE"]},
        "why": {
            "REWARD_FILE": "REWARD_FILE needs REWARD_FILE_SHA256 (the sha256 of the file's bytes: sha256sum FILE)",
            "REWARD_FILE_SHA256": "REWARD_FILE_SHA256 goes with REWARD_FILE",
        },
    },
    # Stage 3 Cosmos Curator (-c curate=true)
    "curate": {
        "stage_tag": "3",
        "runner": "run_curate.sh",
        "lt": "curate",
        "role": "gpu",
        "step": "Cosmos Curator",
        "about": (
            "Cosmos Curator splits the videos under CLIPS_PREFIX into scene clips, adds Cosmos Embed "
            "embeddings and Cosmos Reason captions, and writes output/clips/ and manifest.json."
        ),
        "ngc_key": True,
        "home": True,
        "types": ["g6e.2xlarge", "g6e.4xlarge", "g7e.2xlarge", "g6e.12xlarge"],
        "ud_guard_min": 410,
        "backends": ["ec2"],
        "outputs": [r"output/clips/.+\.mp4", r"manifest\.json"],
        "env": [
            "CLIPS_PREFIX",
            "SPLIT_ALGO",
            "EMBED_ALGO",
            "CAPTION_ALGO",
            "CAPTION",
            "LIMIT",
            "CURATE_MODELS",
            "CURATE_ARGS",
            "CURATOR_REF",
            "CLIPS_BUCKET",
        ],
        "required": ["CLIPS_PREFIX"],
    },
    # Stage 3 lidar auto-labels (-c autolabel=true)
    "autolabel": {
        "stage_tag": "3",
        "runner": "run_autolabel.sh",
        "lt": "autolabel",
        "role": "gpu",
        "step": "Lidar auto-labels",
        "about": (
            "CenterPoint puts 3D boxes on the lidar points of one NCore clip (CLIP_ID, DATASET_S3 or "
            "POINTS_S3), tracks them and writes cuboids.json and detections.jsonl."
        ),
        "ngc_key": False,
        "home": True,
        "types": ["g6.2xlarge", "g5.2xlarge", "g6e.xlarge", "g6.4xlarge", "g6e.2xlarge"],
        "ud_guard_min": 120,
        "backends": ["ec2"],
        "outputs": [r"manifest\.json", r"cuboids\.json", r"detections\.jsonl"],
        "env": [
            "CLIP_ID",
            "DATASET_S3",
            "POINTS_S3",
            "CHECKPOINT_S3",
            "CHECKPOINT_SHA256",
            "MODEL_CONFIG_S3",
            "LIDAR_ID",
            "SCORE_THRESH",
            "FRAME_STEP",
            "MAX_FRAMES",
            "MIN_TRACK_LEN",
            "CLASS_MAP",
            "POINT_DIMS",
            "FRAME_ID",
            "INTENSITY_SCALE",
            "INPUT_Z_OFFSET",
            "ALLOW_PICKLE",
            "ALLOW_UNPINNED",
            "HF_REVISION",
            "OPENPCDET_BUILD_CACHE",
        ],
        "required": [],
    },
    # Auto-label review videos (-c annotationRender=true). The CPU renders, so the smallest GPU instance is enough
    "annotation": {
        "stage_tag": "3",
        "runner": "run_annotation.sh",
        "lt": "annotation",
        "role": "annotation",
        "step": "Label review videos",
        "about": (
            "Projects an auto-label run's cuboids and detections (AUTOLABEL_RUN) onto the clip's camera images "
            "and writes one review video per camera."
        ),
        "ngc_key": False,
        "home": True,
        "types": ["g6.xlarge", "g5.xlarge", "g6.2xlarge", "g5.2xlarge"],
        "ud_guard_min": 90,
        "backends": ["ec2"],
        "outputs": [r"[^/]+\.mp4", r"render\.json"],
        "env": [
            "AUTOLABEL_RUN",
            "CLIP_ID",
            "DATASET_S3",
            "CAMERAS",
            "SOURCE",
            "MIN_SCORE",
            "FRAME_STEP",
            "MAX_FRAMES",
            "FPS",
            "ALLOW_UNPINNED",
            "HF_REVISION",
        ],
        "required": ["AUTOLABEL_RUN"],
    },
    # Stage 3 auto-label training (-c autolabelTrain=true)
    "autolabel-train": {
        "stage_tag": "3",
        "runner": "run_autolabel_train.sh",
        "lt": "autolabel-train",
        "role": "autolabel-train",
        "step": "Auto-label training",
        "about": (
            "Fine-tunes the CenterPoint checkpoint on labelled NCore clips (TRAIN_CLIPS, DATASET_S3 or a "
            "reviewed LABELS_S3 set), scores it before and after on the eval clips, and writes checkpoint.pth "
            "and metrics.json."
        ),
        "ngc_key": False,
        "home": True,
        "types": ["g6e.8xlarge", "g6e.4xlarge", "g6e.16xlarge", "p5.4xlarge"],
        "ud_guard_min": 600,
        "backends": ["ec2"],
        "outputs": [r"checkpoint\.pth", r"metrics\.json"],
        "env": [
            "TRAIN_CLIPS",
            "EVAL_CLIPS",
            "DATASET_S3",
            "LABELS_S3",
            "CHECKPOINT_S3",
            "CHECKPOINT_SHA256",
            "MODEL_CONFIG_S3",
            "LIDAR_ID",
            "EPOCHS",
            "BATCH_SIZE",
            "LR",
            "FRAME_STEP",
            "MAX_FRAMES",
            "EVAL_MAX_FRAMES",
            "TRAIN_CLASS_MAP",
            "POINTS_MODE",
            "INTENSITY_SCALE",
            "WORKERS",
            "ALLOW_PICKLE",
            "ALLOW_UNPINNED",
            "HF_REVISION",
            "OPENPCDET_BUILD_CACHE",
            "RESUME",
            "RESUME_FROM",
        ],
        "required": [],
        "excludes": [["RESUME=0", "RESUME_FROM"]],
        "why": {"RESUME=0": _RESUME_OFF},
    },
    # Cosmos 3 prediction. The cosmos3 stages share the template of -c cosmos3=true and Cosmos3InstanceRole. No launcher
    # takes free prompt text or framework options: presets are deployed files only. The guard: the plan.py budget at
    # the sample limit, + 10 / + 20, an estimate (docs/design/cosmos3.md D5)
    "cosmos3": {
        "stage_tag": "5",
        "runner": "run_cosmos3.sh",
        "lt": "cosmos3",
        "role": "cosmos3",
        "step": "Cosmos 3 prediction",
        "about": (
            "Cosmos 3 (Nano) continues the second before CONTEXT_END_S of a real clip (CLIPS, CLIP_ID or NCORE_S3) "
            "into a preset event such as a cut-in or a hard brake, and writes the videos to outputs/."
        ),
        "ngc_key": False,
        "home": True,
        "runs": "cosmos3",
        "fixed_env": {"MODE": "predict"},
        "types": COSMOS3_PREDICT_TYPES,
        "ud_guard_min": 215,
        "backends": ["ec2"],
        "outputs": [r"(outputs|rejected)/.+\.mp4", r"summary\.json"],
        "env": [
            "CLIPS",
            "CLIP_ID",
            "NCORE_S3",
            "HF_DATASET_REV",
            "NCORE_CAMERA",
            "CONTEXT_END_S",
            "PRESET",
            "SEED",
            "NUM_STEPS",
            "GUIDANCE",
            "OFFLOAD_GUARDRAIL",
            "QUALITY_GATE",
            "NEGATIVE_PROMPT_S3",
        ],
        "required": [],
        "one_of": [["CLIPS", "CLIP_ID", "NCORE_S3"]],
        "needs": {"HF_DATASET_REV": ["CLIP_ID"], "NCORE_CAMERA": [["CLIP_ID", "NCORE_S3"]]},
        "why": {
            "HF_DATASET_REV": "HF_DATASET_REV selects the PhysicalAI-AV revision of CLIP_ID",
            "NCORE_CAMERA": "NCORE_CAMERA picks the camera of an NCore clip (CLIP_ID / NCORE_S3), not of CLIPS",
        },
    },
    # World Scenario Map controls. No launcher takes renderer settings (docs/design/cosmos3.md D6)
    "cosmos3-wsm": {
        "stage_tag": "5",
        "runner": "run_cosmos3.sh",
        "lt": "cosmos3",
        "role": "cosmos3",
        "step": "World Scenario Map controls",
        "about": (
            "Aligns a PhysicalAI-AV clip (CLIP_ID) with NVIDIA's map, or takes a scenario preview (SCENARIO_RUN) or "
            "an NCore sequence of your own drive on its map (NCORE_S3, SCENE_MAP), writes it as RDS-HQ and renders "
            "the per-camera WSM control videos and the lidar control into controls/, the input of cosmos3-auto."
        ),
        "ngc_key": False,
        "home": True,
        "runs": "cosmos3",
        "fixed_env": {"MODE": "wsm"},
        "types": COSMOS3_RENDER_TYPES,
        # an estimate. The runner's guard is 10 minutes shorter
        "ud_guard_min": 180,
        "backends": ["ec2"],
        "outputs": [
            r"controls/wsm4/camera_[a-z0-9_]+\.mp4",
            r"controls/lidar/lidar_control\.safetensors",
            r"summary\.json",
        ],
        "env": [
            "CLIP_ID",
            "SCENARIO_RUN",
            "NCORE_S3",
            "SCENE_MAP",
            "HF_DATASET_REV",
            "NCORE_START_S",
            "MV_VIEWS",
            "WSM_V3",
        ],
        "required": [],
        # A scenario has its own window and no PhysicalAI-AV revision. NCORE_S3 has no NVIDIA map: SCENE_MAP is its map.
        # WSM V3 is the MV_CONTROL_S3 of transfer-mv, which takes the same CLIP_ID
        "one_of": [["CLIP_ID", "SCENARIO_RUN", "NCORE_S3"]],
        "needs": {
            **{k: ["CLIP_ID"] for k in ("HF_DATASET_REV", "WSM_V3=1")},
            "NCORE_START_S": [["CLIP_ID", "NCORE_S3"]],
            "NCORE_S3": ["SCENE_MAP"],
            "SCENE_MAP": ["NCORE_S3"],
        },
    },
    # Cosmos 3 (Nano Transfer-Auto). The guard as for cosmos3, with the plan.py auto-budget at 4 presets with lidar
    # (docs/design/cosmos3.md D7)
    "cosmos3-auto": {
        "stage_tag": "5",
        "runner": "run_cosmos3.sh",
        "lt": "cosmos3",
        "role": "cosmos3",
        "step": "Cosmos 3 (Nano Transfer-Auto)",
        "about": (
            "Cosmos 3 (Nano Transfer-Auto) generates all seven camera views (and lidar with LIDAR_OUT=1) from a "
            "WSM controls run (WSM_RUN) and per-view captions (CAPTIONS_S3; a scenario's own text by default), one "
            "set per preset, into outputs/."
        ),
        "ngc_key": False,
        "home": True,
        "runs": "cosmos3",
        "fixed_env": {"MODE": "auto"},
        "types": COSMOS3_AUTO_TYPES,
        "ud_guard_min": 425,
        "backends": ["ec2"],
        "outputs": [r"outputs/[a-z0-9_]+/[A-Za-z0-9_-]+_camera_[a-z0-9_]+\.mp4", r"summary\.json"],
        "env": [
            "WSM_RUN",
            "CAPTIONS_S3",
            "PRESET",
            "SEED",
            "GUIDANCE",
            "OFFLOAD_GUARDRAIL",
            "LIDAR_OUT",
            "NEGATIVE_PROMPT_S3",
        ],
        "required": ["WSM_RUN"],
    },
    # Cosmos 3 caption A/B. It reads the omni weights (about 34 GB), so it takes the types of cosmos3. The guard as for
    # cosmos3, with the plan.py caption budget at the clip limit (docs/design/cosmos3.md)
    "cosmos3-caption": {
        "stage_tag": "5",
        "runner": "run_cosmos3.sh",
        "lt": "cosmos3",
        "role": "cosmos3",
        "step": "Cosmos 3 caption A/B",
        "about": (
            "Cosmos 3 Reasoner captions one CAMERA of the clip windows of a drive (CLIPS_PREFIX, its window "
            "folder clips/source=…/drive_id=…/window=4s) with Stage 3b's prompt and settings, and compare.md "
            "sets each caption beside Stage 3b's Cosmos Reason (Reason1-7B) caption of the same clip."
        ),
        "ngc_key": False,
        "home": True,
        "runs": "cosmos3",
        "fixed_env": {"MODE": "caption"},
        "types": COSMOS3_PREDICT_TYPES,
        "ud_guard_min": 195,
        "backends": ["ec2"],
        "outputs": [r"captions\.json", r"compare\.json", r"summary\.json"],
        "env": ["CLIPS_PREFIX", "CAMERA", "MAX_CLIPS", "OFFLOAD_GUARDRAIL"],
        "required": ["CLIPS_PREFIX", "CAMERA"],
    },
    # Cosmos 3 transfer (launch transfer --model cosmos3). No Batch: its GPU queue is L40S 48GB. The guard as for
    # cosmos3, with the transfer_map.py budget at its limit (docs/design/cosmos3.md D4)
    "cosmos3-transfer": {
        "stage_tag": "5",
        "runner": "run_cosmos3.sh",
        "lt": "cosmos3",
        "role": "cosmos3",
        "step": "Cosmos 3 transfer",
        "about": (
            "Cosmos 3 (Nano) re-renders clips (CLIPS, or an NCore clip with INPUT=ncore) under the Transfer presets, "
            "the second Stage 5 model beside Cosmos (Transfer 2.5) (`launch transfer --model cosmos3` is the same "
            "launch), into outputs/."
        ),
        "ngc_key": False,
        "home": True,
        "runs": "cosmos3",
        "fixed_env": {"MODE": "transfer"},
        "types": COSMOS3_PREDICT_TYPES,
        "ud_guard_min": 275,
        "backends": ["ec2"],
        # As for transfer
        "outputs": [
            r"(outputs|rejected)/.+\.mp4",
            r"summary\.json",
            (r"ncore/[a-z0-9_]+/[A-Za-z0-9_.-]+/checks\.json", "NCORE_OUT"),
        ],
        "env": [
            "CLIPS",
            "PRESET",
            "GUIDANCE",
            "SEED",
            "NUM_STEPS",
            "OFFLOAD_GUARDRAIL",
            "PROMPT_TEXT",
            "INPUT",
            "CLIP_ID",
            "NCORE_S3",
            "NCORE_CAMERA",
            "NCORE_SECONDS",
            "NCORE_START_S",
            "NCORE_CONTROL",
            "NCORE_LIDAR",
            "HF_DATASET_REV",
            "QUALITY_GATE",
            "NCORE_OUT",
        ],
        "required": [],
        # As for transfer
        "one_of": [["CLIPS", "CLIP_ID", "NCORE_S3"]],
        "excludes": [["INPUT=ncore", "CLIPS"]],
        "needs": {
            **{
                k: ["INPUT=ncore"]
                for k in ("CLIP_ID", "NCORE_S3", "NCORE_CAMERA", "NCORE_SECONDS", "NCORE_START_S", "NCORE_CONTROL")
            },
            "HF_DATASET_REV": ["INPUT=ncore", "CLIP_ID"],
            "NCORE_OUT=1": ["INPUT=ncore", "NCORE_S3"],
            "NCORE_LIDAR": ["NCORE_S3", ["NCORE_CONTROL=lidar", "NCORE_CONTROL=both"]],
        },
        "why": {
            "INPUT=ncore": "INPUT=ncore reads CLIP_ID / NCORE_S3, not CLIPS",
            "NCORE_LIDAR": NCORE_LIDAR_WHY,
            "NCORE_OUT=1": (
                "NCORE_OUT=1 writes an NCore sequence only from an NCORE_S3 sequence of your own data: INPUT=ncore "
                "NCORE_S3=… (outputs derived from a PhysicalAI-AV CLIP_ID stay in runs/)"
            ),
        },
    },
    # Alpamayo (1) export (-c alpamayoExport=true). No launcher takes export or reference options
    # (docs/design/alpamayo-export.md D1–D4, D6)
    "alpamayo-export": {
        "stage_tag": "7",
        "runner": "run_alpamayo_export.sh",
        "lt": "alpamayo-export",
        "role": "alpamayo-export",
        "step": "Alpamayo export",
        "about": (
            "Exports Alpamayo (1) (or a fine-tune of it, ALPAMAYO_CHECKPOINT) to TensorRT Edge-LLM ONNX and SM120 "
            "engines and, with EVAL_CLIPS, compares them with the PyTorch reference on held-out clips."
        ),
        "ngc_key": False,
        "home": True,
        "types": ALPAMAYO_EXPORT_TYPES,
        # an estimate (docs/design/alpamayo-export.md D12); the runner's guard is 10 minutes shorter
        "ud_guard_min": 480,
        "backends": ["ec2"],
        "outputs": [
            r"onnx/SHA256SUMS",
            r"export\.json",
            r"engines/sm120/SHA256SUMS",
            (r"accuracy/summary\.json", "EVAL_CLIPS"),
            (r"runtime/SHA256SUMS", "WRITE_PLUGIN"),
            (r"plugin/pai_alpamayo_edge-[0-9.]+-py3-none-any\.whl", "WRITE_PLUGIN"),
            r"summary\.json",
        ],
        "env": [
            "ALPAMAYO_CHECKPOINT",
            "ALPAMAYO_CHECKPOINT_SHA256",
            "EVAL_CLIPS",
            "HF_DATASET_REV",
            "SEED",
            "WRITE_PLUGIN",
        ],
        "required": [],
    },
    # Stage 8 rollout judge (-c rolloutJudge=true). It reads only the run folders of its source stages, and the model
    # from the shared cache. No launcher takes a prompt or a model setting (docs/design/flywheel-ops.md D14)
    "rollout-judge": {
        "stage_tag": "8",
        "runner": "run_rollout_judge.sh",
        "lt": "rollout-judge",
        "role": "rollout-judge",
        "step": "Rollout judge",
        "about": (
            "Cosmos Reason watches the camera and map panels of the rollout videos of an AlpaSim run, batch, "
            "mined failure set or labelled sample (SOURCE_RUN) and writes an advisory pass, fail or "
            "inconclusive outcome for each rollout into outcomes.jsonl; it never changes a verdict."
        ),
        "ngc_key": False,
        "home": True,
        "types": ROLLOUT_JUDGE_TYPES,
        "ud_guard_min": judge_guard(JUDGE_MAX_ROLLOUTS),  # provisional, not measured
        "backends": ["ec2"],
        "outputs": [r"outcomes\.jsonl", r"summary\.json"],
        "env": ["SOURCE_RUN", "VOTES", "MILESTONES", "ORDER_CHECK", "REUSE", "MAX_ROLLOUTS"],
        "required": ["SOURCE_RUN"],
    },
}

# Every repository that the runner passes to hf_token_check
# (scripts/hf_token.sh), which stops without the licence consent. All of them, also those that only some inputs use
# (HF_REPOS_SOME_INPUTS). Not the Harmonizer of nurec-render, which the runner skips without consent. The launcher
# checks the same before anything bills (tests/test_before_billing.py)
_NCORE, _NUREC = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore", "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
_TRANSFER_REPOS = ("nvidia/Cosmos-Transfer2.5-2B", "nvidia/Cosmos-Guardrail1", "nvidia/Cosmos-Predict2.5-2B", _NCORE)
HF_REPOS: dict[str, tuple[str, ...]] = {
    "transfer": _TRANSFER_REPOS,
    "transfer-mv": _TRANSFER_REPOS,
    "nurec": (_NCORE,),
    "nurec-render": (),
    "nurec-serve": (),  # operator data only, and the renderer image is in private ECR
    # omni-dreams-models: RENDERER=omnidreams. Cosmos-Guardrail1: RENDERER=omnidreams and sim-auto
    "alpasim": ("nvidia/Cosmos-Reason2-8B", _NUREC, "nvidia/omni-dreams-models", "nvidia/Cosmos-Guardrail1"),
    "alpagym": ("nvidia/Cosmos-Reason2-8B", _NUREC),
    "alpasim-env": (),  # operator data only, no driver weights
    "curate": ("nvidia/Cosmos-Reason2-8B",),
    "autolabel": (_NCORE,),
    "annotation": (_NCORE,),
    "autolabel-train": (_NCORE,),
    "cosmos3": ("nvidia/Cosmos-Guardrail1", _NCORE),
    "cosmos3-wsm": (_NCORE, _NUREC),
    "cosmos3-auto": ("nvidia/Cosmos-Guardrail1",),
    "cosmos3-caption": ("nvidia/Cosmos-Guardrail1",),
    "cosmos3-transfer": ("nvidia/Cosmos-Guardrail1", _NCORE),
    "alpamayo-export": ("nvidia/PhysicalAI-Autonomous-Vehicles",),
    "rollout-judge": (),  # the model comes from the shared cache, never from the Hub
}
# {stage: {repository: input}}: VAR (not empty), VAR=<value> (a trailing * matches a prefix; a|b: one of the values)
# or VAR!=<value> (none of the values, also when unset); input_read() decides. With that input and no consent the
# launcher stops. Without the input it only prints a WARNING, so that a run on the operator's data does not stop on a
# PhysicalAI-AV licence that it does not use. The runner's own check stops a run that reads it with the default input
HF_REPOS_SOME_INPUTS: dict[str, dict[str, str]] = {
    "transfer": {_NCORE: "CLIP_ID"},
    "transfer-mv": {_NCORE: "CLIP_ID"},
    "nurec": {_NCORE: "CLIP_ID"},
    "alpasim": {
        "nvidia/Cosmos-Reason2-8B": "DRIVER=alpamayo1_5*",
        _NUREC: "SCENE_IDS",
        "nvidia/omni-dreams-models": "RENDERER=omnidreams",
        "nvidia/Cosmos-Guardrail1": "RENDERER=omnidreams|sim-auto",
    },
    "alpagym": {_NUREC: "SCENE_IDS"},
    "curate": {"nvidia/Cosmos-Reason2-8B": "CAPTION!=0"},  # CAPTION=0: no captions
    "autolabel": {_NCORE: "CLIP_ID"},
    "annotation": {_NCORE: "CLIP_ID"},
    "autolabel-train": {_NCORE: "TRAIN_CLIPS"},
    "cosmos3": {_NCORE: "CLIP_ID"},
    # SCENARIO_RUN and NCORE_S3 read neither
    "cosmos3-wsm": {_NCORE: "CLIP_ID", _NUREC: "CLIP_ID"},
    "cosmos3-transfer": {_NCORE: "CLIP_ID"},
    "alpamayo-export": {"nvidia/PhysicalAI-Autonomous-Vehicles": "EVAL_CLIPS"},
}


def _value_is(v: str, want: str) -> bool:
    return v == want or (want.endswith("*") and v.startswith(want[:-1]))


def input_read(cond: str, env) -> bool:
    """Is a HF_REPOS_SOME_INPUTS condition true for these launch values (bin/lib/checklist.py, the pipeline UI)?"""
    var, _, want = cond.partition("=")
    if var.endswith("!"):
        return not any(_value_is(env.get(var[:-1], ""), w) for w in want.split("|"))
    v = env.get(var, "")
    return bool(v) if not want else any(_value_is(v, w) for w in want.split("|"))


def input_words(cond: str) -> list[str]:
    """A HF_REPOS_SOME_INPUTS condition as the VAR=<value> inputs that each read the repository (for the messages)."""
    var, _, want = cond.partition("=")
    if not want:
        return [f"{var}=…"]
    return [cond] if var.endswith("!") else [f"{var}={w}" for w in want.split("|")]


# A copy of the case in bin/run-gpu.sh
# Licence note: the weights of the default vavam (VaVAM-B) are for research only (VideoActionModel Research-Only
#   RAIL-M; no commercial use or product integration; NOTICE). The weights of the Alpamayo drivers are under
#   OpenMDW-1.1, those of a2e_robotics_1cam under the NVIDIA OneWay Noncommercial License (research or evaluation
#   only; THIRD_PARTY_LICENSES.md)
DRIVER_TYPES: dict[str, list[str]] = {
    "vavam": ["g6e.4xlarge", "g6e.8xlarge"],
    "alpamayo1": ["g6e.12xlarge", "g7e.4xlarge", "g7e.8xlarge"],
    # its tested type. --types may name another
    "alpamayo1_5": ["g6e.12xlarge"],
    "alpamayo1_5_1cam": ["g6e.12xlarge"],
    "alpamayo1_5_cfg_guidance": ["g7e.4xlarge", "g7e.8xlarge", "g7e.12xlarge"],
    "alpamayo2": ["g7e.12xlarge"],
    # About 12 GiB: its own L40S, or one 96 GB g7e beside the renderer. NVIDIA validates it on H100 only
    # (docs/design/alpamayo2-edge.md D13)
    "alpamayo2_edge": ["g6e.12xlarge", "g7e.4xlarge", "g7e.8xlarge"],
    "alpamayo2_edge_1cam": ["g6e.12xlarge", "g7e.4xlarge", "g7e.8xlarge"],
    # 2.6B parameters: one 96 GB g7e beside the renderer, or its own L40S. NVIDIA validates neither GPU for it
    "a2e_robotics_1cam": ["g7e.4xlarge", "g7e.8xlarge", "g6e.12xlarge"],
}
# Drivers that prepare a venv and weights before the rollouts: the runner's guard and the wait add A2E_GUARD_EXTRA_MIN
# (tests/test_orchestration_backends.py)
A2E_DRIVERS = ("alpamayo2_edge", "alpamayo2_edge_1cam")
A2ER_DRIVERS = ("a2e_robotics_1cam",)
PREPARED_DRIVERS = A2E_DRIVERS + A2ER_DRIVERS
A2E_GUARD_EXTRA_MIN = 45
# RENDERER=omnidreams needs Blackwell or Hopper. Types in capacity-fallback order (as bin/run-gpu.sh): one RTX PRO 6000
# 96 GB holds the renderer with VaVAM or Alpamayo 2 Edge. With Alpamayo (1.5) the renderer needs 96 GB before the
# guardrail models, so that driver gets its own GPU. Any alpasim type passes here: renderer_gpu_check needs 2 GPUs of
# 80 GB or more (the driver on GPU 1), or for the other drivers one of 90 GB or more. The image build and downloads
# run before the wizard: the guard and the wait add OMNIDREAMS_GUARD_EXTRA_MIN (docs/design/generative-simulation.md
# D8, D9, D35)
WORLD_MODEL_RENDERERS = ("omnidreams", "sim-auto")
OMNIDREAMS_DRIVER = "vavam"
OMNIDREAMS_DRIVERS = (OMNIDREAMS_DRIVER, "alpamayo1_5_1cam", "alpamayo2_edge_1cam")
OMNIDREAMS_TYPES = ["g7e.4xlarge", "g7e.8xlarge", "g7e.12xlarge"]
OMNIDREAMS_ALPAMAYO_TYPES = ["g7e.12xlarge"]
# A plugin never takes this rule, whatever its name: the runner cannot know its memory (D32)
OMNIDREAMS_OWN_GPU_DRIVER = "alpamayo1_5_1cam"
OMNIDREAMS_GUARD_EXTRA_MIN = 60
# RENDERER=sim-auto takes the rules of OmniDreams: only what differs has its own name. Its image holds three CUDA
# environments and about 36 GB of downloads, so it needs more guard minutes (RENDERER_*_MIN of sim_auto.sh, D36-D45)
SIM_AUTO_GUARD_EXTRA_MIN = 90
# ATTENTION (D37): flash4 is the
# released config (FlashAttention-4), on compute capability 9.0, 10.0 and 10.3 only (H100, H200, B200, B300); flex is
# the runner's copy on FlexAttention's Triton kernels, also on the RTX PRO 6000 (12.0). auto takes flex on 12.0, else
# flash4. The runner's renderer_gpu_check stops any other case before the image build (copies: RENDERER_*_CAPS of
# sim_auto.sh)
SIM_AUTO_ATTENTIONS = ("auto", "flash4", "flex")
SIM_AUTO_FLASH4_CAPS = ("9.0", "10.0", "10.3")
SIM_AUTO_FLEX_CAPS = ("12.0",)
# The default sim-auto types, in capacity-fallback order: the g7e types of OmniDreams
# (OMNIDREAMS_TYPES, or OMNIDREAMS_ALPAMAYO_TYPES for Alpamayo (1.5)), then the 8-GPU H100, H200 and B200 types, the
# smallest with 2 or more of these GPUs of 80 GB (p5.4xlarge has one). all_instance_types leaves them out: the runner
# role takes them by EXPLICIT_TYPE_PATTERNS
SIM_AUTO_FLASH4_TYPES = ["p5.48xlarge", "p5e.48xlarge", "p5en.48xlarge", "p6-b200.48xlarge"]
SIM_AUTO_FLEX_TYPES = ("g7e.*",)


def sim_auto_attention(attention: str | None, instance_type: str) -> str | None:
    """The attention of sim-auto on instance_type, as far as the plan knows (the runner decides, D37).
    None: flash4 on SIM_AUTO_FLEX_TYPES, where the runner stops."""
    flex_only = any(fnmatch.fnmatchcase(instance_type, p) for p in SIM_AUTO_FLEX_TYPES)
    chosen = attention or "auto"
    if chosen == "auto":
        return "flex" if flex_only else "flash4"
    return None if chosen == "flash4" and flex_only else chosen


WORLD_MODEL_GUARD_EXTRA_MIN = {"omnidreams": OMNIDREAMS_GUARD_EXTRA_MIN, "sim-auto": SIM_AUTO_GUARD_EXTRA_MIN}
# The suites with what the video model reads. The order matters: the runner pins each scene to the first suite that has
# it
OMNIDREAMS_SUITES = ("public_2601_video_model", "public_2604")
# The scene of AlpaSim's managed_flashdreams preset (tests/test_omnidreams_renderer.py reads the preset)
OMNIDREAMS_SCENE = "clipgt-01d503d4-449b-46fc-8d78-9085e70d3554"
# Copies of scripts/omnidreams_renderer/scene.py for a scene from your drives (tests/test_omnidreams_scene.py,
# D27-D31)
OMNIDREAMS_CAMERA = "camera_front_wide_120fov"
OMNIDREAMS_FRAME = (1280, 704)
OMNIDREAMS_FIT_LIMIT_PX = 3.0
# sim-auto: its frame and the control step of one 12-frame chunk (AlpaSim chunking/cosmos3_sim_auto.yaml, D44)
SIM_AUTO_FRAME = (832, 480)
SIM_AUTO_CONTROL_STEP_US = 399_996
# The default RENDERER of TRANSFER_AUTO_RUN, as run_alpasim.sh. validate_params sets it, and the launchers read it back
# from the checked params
TRANSFER_AUTO_RENDERER = "sim-auto"


def own_scene(env: dict[str, str]) -> bool:
    """Whether the scene is the operator's: NUREC_RUN, SCENE_USDZ or a route b scenario (TRANSFER_AUTO_RUN)."""
    return bool(env.get("NUREC_RUN") or env.get("SCENE_USDZ") or env.get("TRANSFER_AUTO_RUN"))


def transfer_auto_errors(env: dict[str, str]) -> list[str]:
    """The refusals of TRANSFER_AUTO_RUN. Not a "needs" rule: pai ui and --help read the rules before validate_params
    sets TRANSFER_AUTO_RENDERER."""
    if not env.get("TRANSFER_AUTO_RUN"):
        return []
    err = []
    if env.get("RENDERER", TRANSFER_AUTO_RENDERER) not in WORLD_MODEL_RENDERERS:
        err.append(
            "TRANSFER_AUTO_RUN needs RENDERER=sim-auto or RENDERER=omnidreams: the scene has the camera frames of a "
            "Cosmos 3 (Nano Transfer-Auto) run and no NuRec reconstruction: drop RENDERER (sim-auto is the default)"
        )
    why = {
        "SCENE_MAP": "the scene has the map.xodr of its preview run",
        "FRONT_CAMERA": "the scene has one camera, camera_front_wide_120fov",
        "SCENE_SHA256": "the runner builds the scene's bytes on the instance (run.json records their sha256)",
    }
    err += [f"TRANSFER_AUTO_RUN takes no {k}: {text}: drop it" for k, text in why.items() if env.get(k)]
    if env.get("GROUND") == "none":
        err.append(
            "TRANSFER_AUTO_RUN takes no GROUND=none: the scene has no ground mesh of its own, and AlpaSim's physics "
            "needs one: drop GROUND (auto adds a flat ground)"
        )
    return err


def a2er_errors(env: dict[str, str]) -> list[str]:
    """The refusals of DRIVER=a2e_robotics_1cam. NuRec only: the world models make no camera for it, and recorded has
    no closed loop."""
    if env.get("DRIVER") not in A2ER_DRIVERS:
        return []
    err = []
    if env.get("A2ER_INSTRUCTION") and env.get("A2ER_MODE") == "offroad":
        err.append(
            "A2ER_INSTRUCTION is the goal of A2ER_MODE=indoor: offroad drives to a point on the route: drop "
            "A2ER_INSTRUCTION"
        )
    if env.get("RENDERER", "nurec") != "nurec":
        err.append(f"DRIVER={env['DRIVER']} runs with RENDERER=nurec only, not RENDERER={env['RENDERER']}")
    return err


# AlpaGym writes its weights in this driver's format (run_alpagym.sh)
ALPAGYM_DRIVER = "alpamayo1_5"
# Types that can give a plugin driver its own GPU. TYPES / DRIVER_TYPES change them
PLUGIN_DRIVER_TYPES = ["g6e.12xlarge", "g7e.4xlarge", "g7e.8xlarge"]
# Names that a plugin cannot use: the built-in and the upstream driver configs
RESERVED_DRIVERS = (*DRIVER_TYPES, "manual", "vavam_video_model")
PLUGIN_KEYS = (
    "DRIVER_PLUGIN",
    "DRIVER_PLUGIN_SHA256",
    "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
    "DRIVER_WEIGHTS",
    "DRIVER_WEIGHTS_SHA256",
    "DRIVER_DATA",
    "DRIVER_DATA_SHA256",
)
# All three under the same models/alpasim/<plugin>/
PLUGIN_URI_KEYS = ("DRIVER_PLUGIN", "DRIVER_WEIGHTS", "DRIVER_DATA")
# Where PhysicalAiAutoBase deploys the checkout's scripts/ in the artifacts bucket
CODE_PREFIX = "code/"


def repo_path(key: str) -> str:
    """The checkout's path of a deployed key (code/scripts/pins.env: scripts/pins.env)."""
    return key[len(CODE_PREFIX) :]


# Runner markers (*_SCRIPT, *_SCRIPTS): Validate checks with HeadObject each one that a launch needs, so that a
# deployment without it stops before a GPU starts (orchestration_stack.py CheckDeployedRunnerScripts). Each note says
# what a runner without it does. DRIVER_PLUGIN: stops with "unknown DRIVER" after the GPU setup
PLUGIN_RUNNER_SCRIPTS = ("code/scripts/driver_plugin.sh", "code/scripts/driver_plugin.py")
# SCENE_MAP: ignores the map silently and runs the RECORDED path
SCENE_MAP_RUNNER_SCRIPT = "code/scripts/map_check.py"
# EGO=logged: runs the closed loop silently
LOG_REPLAY_RUNNER_SCRIPT = "code/scripts/log_replay.sh"
# LOGGED_HISTORY_DRIVERS on the logged path: starts them, and they stop at their first plan
LOGGED_HISTORY_RUNNER_SCRIPT = "code/scripts/patches/alpasim-0fceec9e-logged-history.patch"
# RENDERER=recorded: uses NuRec frames silently
RECORDED_RUNNER_SCRIPT = "code/scripts/recorded_frames.py"
# RENDERER=omnidreams: stops after the GPU starts
OMNIDREAMS_RUNNER_SCRIPT = "code/scripts/alpasim_renderer.sh"
# RENDERER=sim-auto: run_alpasim.sh sources it after alpasim_renderer.sh
SIM_AUTO_RUNNER_SCRIPT = "code/scripts/sim_auto_renderer/sim_auto.sh"
# NCORE_S3 of cosmos3-wsm: the converter and what it loads. A copy of require_deployed of bin/run-gpu.sh
# (tests/test_orchestration_backends.py)
SEQUENCE_WSM_FILES = (
    "cosmos3/sequence_rds_hq.py",
    "cosmos3/scenario_rds_hq.py",
    "scenario/preview.py",
    "openscenario.py",
    "scene_edit_usdz.py",
    "omnidreams_renderer/scene.py",
    "map_check.py",
)
SEQUENCE_WSM_RUNNER_SCRIPTS = tuple(f"code/scripts/{f}" for f in SEQUENCE_WSM_FILES)
# TRANSFER_AUTO_RUN: the converter and what it loads. A copy of alpasim_renderer.sh (tests/test_route_b_scene.py)
ROUTE_B_SCENE_FILES = (
    "route_b_scene.py",
    "cosmos3/scenario_rds_hq.py",
    "cosmos3/rds_hq_write.py",
    "cosmos3/wsm_scene.py",
    "transfer_ncore/ncore_plan.py",
    "annotation/overlay.py",
    "scenario/preview.py",
    "openscenario.py",
    "map_check.py",
    "scene_edit_usdz.py",
)
ROUTE_B_SCENE_RUNNER_SCRIPTS = tuple(f"code/scripts/{f}" for f in ROUTE_B_SCENE_FILES)
RENDERER_RUNNER_SCRIPTS = {
    "recorded": RECORDED_RUNNER_SCRIPT,
    "omnidreams": OMNIDREAMS_RUNNER_SCRIPT,
    "sim-auto": SIM_AUTO_RUNNER_SCRIPT,
}
# RENDERER=omnidreams on a scene from your drives or with a plugin: stops after the GPU starts (D27, D32)
OMNIDREAMS_SCENE_RUNNER_SCRIPT = "code/scripts/omnidreams_renderer/scene.py"
# OPENSCENARIO: runs the plain scene under the scenario's name
OPENSCENARIO_RUNNER_SCRIPT = "code/scripts/openscenario.py"
# SCENE_UUID: takes the newest artifact of the scene ID and records no scene sha256
SCENE_UUID_RUNNER_SCRIPT = "code/scripts/alpasim_scenes.py"
# LABELS_S3: trains on the default PhysicalAI-AV lists silently
REVIEWED_LABELS_RUNNER_SCRIPT = "code/scripts/autolabel/reviewed_labels.py"
# AUTOLABEL_RUN of nurec: reconstructs the scene without other road users
NUREC_TRACKS_RUNNER_SCRIPT = "code/scripts/nurec_tracks.py"
# NUREC_RUN of nurec: trains the sample clip
NUREC_HARVEST_RUNNER_SCRIPT = "code/scripts/scene_tracks.py"
# Validate and bin/run-gpu.sh check that they exist
AUTOLABEL_RUN_FILES = {
    "annotation": ("manifest.json", "cuboids.json", "detections.jsonl"),
    "nurec": ("run.json", "cuboids.json"),
}
# cosmos3-wsm: starts a GPU instance and stops at once
COSMOS3_WSM_RUNNER_SCRIPT = "code/scripts/cosmos3/wsm-requirements.txt"
# cosmos3 and cosmos3-auto (the pin step writes it): does not know the generation flags and stops at once
COSMOS3_INTERFACE_SCRIPT = "code/scripts/cosmos3/framework-interface.json"
# alpamayo-export: starts a GPU instance and stops at once
ALPAMAYO_EXPORT_RUNNER_SCRIPT = "code/scripts/alpamayo_export/export-requirements.txt"
# alpamayo-export: builds no engines and ends with OutputsMissing after the GPU time (docs/design/alpamayo-export.md
# D5, D7)
ALPAMAYO_EXPORT_NATIVE_SCRIPT = "code/scripts/alpamayo_export/runtime_tree.py"
# nurec-render: no runner, the GPU instance stops at once
NUREC_RENDER_RUNNER_SCRIPT = "code/scripts/nurec_render/harmonize.py"
# nurec-serve: no runner
NUREC_SERVE_RUNNER_SCRIPT = "code/scripts/nurec_serve/scenes.py"
# rollout-judge: no judge
ROLLOUT_JUDGE_RUNNER_SCRIPT = "code/scripts/rollout_judge/requirements.txt"
# alpasim-env: no runner, the GPU instance stops at once
ALPASIM_ENV_RUNNER_SCRIPT = "code/scripts/alpasim_env/server.py"
# The pins that the runners source. Validate checks it for every stage
PINS_ENV_SCRIPT = "code/scripts/pins.env"
# Blockers of the alpamayo-export pin step (docs/design/alpamayo-export.md D10): while one is set, Validate,
# bin/run-gpu.sh and the runner stop. Copies of scripts/run_alpamayo_export.sh (tests/test_alpamayo_export.py).
# Export: every run. Reference:
# with EVAL_CLIPS. Both are empty: THIRD_PARTY_LICENSES.md names the licences of the lock, the uv.lock dependencies of
# NVlabs/alpamayo, physical-ai-av and the Qwen3-VL-2B preprocessor, which the runner installs at a pinned version
ALPAMAYO_EXPORT_BLOCKED = ""
ALPAMAYO_REFERENCE_BLOCKED = ""
# Validate checks each PRESET name with HeadObject. cosmos3-auto has its own subfolder: a prediction preset does not
# launch it
PRESET_DIRS = {
    "transfer": "code/scripts/transfer_presets/",
    "transfer-mv": "code/scripts/transfer_presets/",
    "cosmos3": "code/scripts/cosmos3_presets/",
    "cosmos3-auto": "code/scripts/cosmos3_presets/auto/",
    "cosmos3-transfer": "code/scripts/transfer_presets/",
}


# No TRAFFIC on Batch: its queue has one L40S, CATK's memory beside the renderer is not measured, and track_idm is not
# tested there
BATCH_ENV: dict[str, list[str]] = {
    "nurec": ["CLIP_ID", "DATASET_S3", "CAMERAS", "EPOCHS", "RESUME", "RESUME_CKPT", "RESUME_FROM", "HF_DATASET_REV"],
    "alpasim": [
        "DRIVER",
        "SCENE_IDS",
        "SUITE",
        "SCENE_USDZ",
        "NUREC_RUN",
        "SCENE_MAP",
        "HARMONIZER",
        "REASONING_OVERLAY",
        "PLANNER_DELAY_MS",
    ],
    "transfer": [
        "CLIPS",
        "CLIPS_SECONDS",
        "PRESET",
        "INPUT",
        "CLIP_ID",
        "NCORE_S3",
        "NCORE_CAMERA",
        "NCORE_SECONDS",
        "NCORE_START_S",
        "NCORE_CONTROL",
        "NCORE_LIDAR",
        "HF_DATASET_REV",
        "QUALITY_GATE",
        "NCORE_OUT",
        "PRESET_FILES",
    ],
}
# The Batch queue is g6e.4xlarge (one L40S 48GB): only VaVAM fits beside the renderer
BATCH_DRIVERS = ["vavam"]
# A copy in scripts/hyperpod/sbatch_alpagym.sh
HYPERPOD_ENV: dict[str, list[str]] = {
    "alpagym": ["SCENE_IDS", "STEPS", "EXPERIMENT", "NUREC_RUN"],
}
# Minutes added to the wait for the HyperPod queue
HYPERPOD_QUEUE_MIN = 120
# Only a lost instance relaunches. A runner failure does not: it would fail again and bill hours of GPU time again
RELAUNCH_STATUSES = ("SPOT_INTERRUPTED", "LAUNCH_LOST")
# Per run (orchestration_stack.EC2_SPOT_RELAUNCHES, bin/run-gpu.sh): one, as BATCH_ATTEMPTS=2 of Batch
SPOT_RELAUNCHES = 1
# Seconds before the next try without GPU capacity (the stage machines and bin/run-gpu.sh)
CAPACITY_BACKOFF_S = [300, 450, 675, 1013, 1519]
SPOT_REASON = "Server.SpotInstanceTermination"
# EC2 ended the instance during the launch: without run.json the runner did not start, so relaunch as for a Spot reclaim
LAUNCH_LOST_REASONS = ("Server.InternalError", "Server.InsufficientInstanceCapacity")


def relaunch_status(reason_code: str, run_status: str | None) -> str | None:
    """One of RELAUNCH_STATUSES to relaunch an ended instance, else None. The caller counts SPOT_RELAUNCHES.
    run_status: of this attempt's run.json (SUCCEEDED also when only its log shows success, None for neither)."""
    if run_status == "SUCCEEDED":
        return None
    if reason_code == SPOT_REASON:
        return "SPOT_INTERRUPTED"
    if run_status is None and reason_code in LAUNCH_LOST_REASONS:
        return "LAUNCH_LOST"
    return None


# Copies of scripts/resume.py (tests/test_spot_resume.py). Also the marker of RESUME_FROM: without it the runner
# ignores RESUME_FROM silently and trains from the start
RESUME_RUNNER_SCRIPT = "code/scripts/resume.py"
RESUME_SCHEMA, RESUME_VERSION = "physical-ai/spot-resume", 1
# scripts/run_nurec.sh puts it before the NRE_OVERRIDES of a lidar run, and the saved identity has both
NUREC_LIDAR_START = "model/gaussians/initialization@model.layers.background.initialization=lidar_rig_trajectory"
# Copies of RESUME_REQUEST of each runner. Validate compares only the values that the request sets
RESUME_IDENTITY_ENV: dict[str, tuple[str, ...]] = {
    "nurec": (
        "CLIP_ID",
        "DATASET_S3",
        "CAMERAS",
        "LIDAR",
        "EPOCHS",
        "NRE_CONFIG",
        "NRE_OVERRIDES",
        "AUX_ARGS",
        "AUX_S3",
        "INSTANT_NUREC",
        "INSTANT_NUREC_MODEL",
    ),
    "autolabel-train": (
        "TRAIN_CLIPS",
        "EVAL_CLIPS",
        "DATASET_S3",
        "LABELS_S3",
        "CHECKPOINT_S3",
        "CHECKPOINT_SHA256",
        "MODEL_CONFIG_S3",
        "LIDAR_ID",
        "EPOCHS",
        "BATCH_SIZE",
        "LR",
        "FRAME_STEP",
        "MAX_FRAMES",
        "TRAIN_CLASS_MAP",
        "POINTS_MODE",
        "INTENSITY_SCALE",
        "WORKERS",
        "HF_REVISION",
    ),
    "alpagym": (
        "SCENE_IDS",
        "STEPS",
        "EXPERIMENT",
        "LOCAL_USDZ_DIR",
        "NUREC_RUN",
        "SCENE_MAP",
        "NUREC_RUNS",
        "REWARD",
        "REWARD_FILE",
        "REWARD_FILE_SHA256",
        "ALPAGYM_OVERRIDES",
        "INIT_ALPAGYM_RUN",
    ),
}
_HEX64 = re.compile(r"[0-9a-f]{64}")
_RESUME_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_RESUME_SEGMENT = re.compile(r"[A-Za-z0-9._=+,@-]{1,255}")
# Seconds of skew between the instance clock and S3 LastModified, when the time decides an object's attempt
CLOCK_SKEW_S = 60


# autolabel value ranges: copies of validate in scripts/autolabel/params.py (tests/test_orchestration_backends.py)
AUTOLABEL_CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]
_INT = re.compile(r"[1-9][0-9]*")
_NUM = re.compile(r"-?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?")  # signed: each key has its range
_IDENT = re.compile(r"[A-Za-z0-9_.-]+")
_CLIP_UUID = re.compile(FORMATS["CLIP_ID"])
_AUTOLABEL_FLAGS = ("ALLOW_PICKLE", "ALLOW_UNPINNED", "OPENPCDET_BUILD_CACHE")


# The texts of scripts/*/params.py. They skip an empty value (the runner's default)
def _int_ranges(env: dict[str, str], specs: tuple[tuple[str, int, int], ...]) -> list[str]:
    return [
        f"{k}={env[k]!r} must be an integer in [{lo}, {hi}]"
        for k, lo, hi in specs
        if env.get(k, "") and not (_INT.fullmatch(env[k]) and lo <= int(env[k]) <= hi)
    ]


def _num_ranges(env: dict[str, str], specs: tuple[tuple[str, float, float], ...]) -> list[str]:
    return [
        f"{k}={env[k]!r} must be a number in [{lo}, {hi}]"
        for k, lo, hi in specs
        if env.get(k, "") and not (_NUM.fullmatch(env[k]) and lo <= float(env[k]) <= hi)
    ]


def _flags01(env: dict[str, str], keys: tuple[str, ...]) -> list[str]:
    return [f"{k}={env[k]!r} must be 0 or 1" for k in keys if env.get(k, "") not in ("", "0", "1")]


def _idents(env: dict[str, str], keys: tuple[str, ...]) -> list[str]:
    return [
        f"{k}={env[k]!r} may only contain letters, digits, '_', '.', '-'"
        for k in keys
        if env.get(k) and not _IDENT.fullmatch(env[k])
    ]


def _sha256(env: dict[str, str]) -> list[str]:
    sha = env.get("CHECKPOINT_SHA256", "").strip().lower()
    return ["CHECKPOINT_SHA256 must be 64 hex characters"] if sha and not re.fullmatch(r"[0-9a-f]{64}", sha) else []


_HF_COMMIT = re.compile(FORMATS["HF_DATASET_REV"])


def _hf_revision(env: dict[str, str], names: str = r"[A-Za-z0-9_.-]{1,64}") -> list[str]:
    """HF_REVISION: a 40-hex commit, because branches and tags move (a name only with ALLOW_UNPINNED=1)."""
    v = env.get("HF_REVISION", "")
    if not v or _HF_COMMIT.fullmatch(v) or (env.get("ALLOW_UNPINNED") == "1" and re.fullmatch(names, v)):
        return []
    return ["HF_REVISION must be a 40-hex commit of the dataset (a branch or tag only with ALLOW_UNPINNED=1)"]


def autolabel_errors(env: dict[str, str]) -> list[str]:
    """The checks of validate in scripts/autolabel/params.py."""
    err = _int_ranges(
        env, (("FRAME_STEP", 1, 10**6), ("MAX_FRAMES", 1, 10**9), ("MIN_TRACK_LEN", 1, 10**6), ("POINT_DIMS", 4, 64))
    )
    err += _num_ranges(
        env, (("SCORE_THRESH", 0.0, 1.0), ("INTENSITY_SCALE", 1e-9, 1e9), ("INPUT_Z_OFFSET", -10.0, 10.0))
    )
    err += _flags01(env, _AUTOLABEL_FLAGS)
    if env.get("CLIP_ID") and not re.fullmatch(r"[0-9a-f-]+", env["CLIP_ID"]):
        err.append("CLIP_ID must be a PhysicalAI-AV clip UUID")
    err += _idents(env, ("LIDAR_ID", "FRAME_ID"))
    err += _hf_revision(env)
    err += _sha256(env)
    if env.get("CLASS_MAP"):
        try:
            cm = json.loads(env["CLASS_MAP"])
            if not isinstance(cm, dict):
                raise ValueError(f"CLASS_MAP must be a JSON object, got {type(cm).__name__}")
            for k, v in cm.items():
                if k not in AUTOLABEL_CLASSES:
                    raise ValueError(f"CLASS_MAP: unknown model class '{k}' (known: {', '.join(AUTOLABEL_CLASSES)})")
                if v is not None and (not isinstance(v, str) or not v):
                    raise ValueError(f"CLASS_MAP: value for '{k}' must be a non-empty string or null")
        except ValueError as e:  # json.JSONDecodeError is a ValueError too
            err.append(str(e))
    if sum(1 for k in ("CLIP_ID", "DATASET_S3", "POINTS_S3") if env.get(k)) > 1:
        err.append("set only one of CLIP_ID, DATASET_S3, POINTS_S3")
    return err


# annotation value ranges: copies of validate in scripts/annotation/params.py (tests/test_annotation.py)
_AN_CAMERAS = re.compile(r"all|[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*")
ANNOTATION_SOURCES = ("cuboids", "detections", "both")


def annotation_errors(env: dict[str, str]) -> list[str]:
    """The checks of validate in scripts/annotation/params.py."""
    err: list[str] = []
    run = env.get("AUTOLABEL_RUN", "")
    if not run:
        err.append("AUTOLABEL_RUN=<autolabel run ID> is required")
    elif not RUN_ID_RE.fullmatch(run):
        err.append(f"AUTOLABEL_RUN={run!r} must be a run ID (a lower-case ULID)")
    err += _int_ranges(env, (("FRAME_STEP", 1, 10**6), ("MAX_FRAMES", 1, 10**6), ("FPS", 1, 60)))
    err += _num_ranges(env, (("MIN_SCORE", 0, 1),))
    if env.get("CAMERAS") and not _AN_CAMERAS.fullmatch(env["CAMERAS"]):
        err.append("CAMERAS must be 'all' or camera IDs separated by commas (e.g. camera_front_wide_120fov)")
    if env.get("SOURCE") and env["SOURCE"] not in ANNOTATION_SOURCES:
        err.append(f"SOURCE must be one of {', '.join(ANNOTATION_SOURCES)}")
    if env.get("CLIP_ID") and not _CLIP_UUID.fullmatch(env["CLIP_ID"]):
        err.append("CLIP_ID must be a PhysicalAI-AV clip UUID")
    if env.get("CLIP_ID") and env.get("DATASET_S3"):
        err.append("set only one of CLIP_ID, DATASET_S3 (default: the clip recorded in the autolabel run's manifest)")
    if ".." in env.get("DATASET_S3", ""):
        err.append("DATASET_S3: '..' not allowed")
    err += _hf_revision(env, r"[A-Za-z0-9._/-]{1,64}")
    return err


AUTOLABEL_MAX_TRAIN_CLIPS, AUTOLABEL_MAX_EVAL_CLIPS = 200, 50
# The caller checks the bucket
_AUTOLABEL_LABELS_S3 = re.compile(r"s3://[^/\s]+/datasets/labels/[A-Za-z0-9._-]{1,128}/?")
AUTOLABEL_POINTS_MODES = ("motion-compensated", "rays")


def _clip_list(v: str) -> list[str]:
    return _uniq(re.split(r"[\s,]+", v.strip()))


def autolabel_train_errors(env: dict[str, str]) -> list[str]:
    """The checks of validate_train in scripts/autolabel/params.py."""
    err = _int_ranges(
        env,
        (
            ("EPOCHS", 1, 200),
            ("BATCH_SIZE", 1, 64),
            ("FRAME_STEP", 1, 10**6),
            ("MAX_FRAMES", 1, 10**6),
            ("EVAL_MAX_FRAMES", 1, 10**6),
            ("WORKERS", 1, 64),
        ),
    )
    err += _num_ranges(env, (("LR", 1e-9, 1.0), ("INTENSITY_SCALE", 1e-9, 1e9)))
    err += _flags01(env, _AUTOLABEL_FLAGS)
    if env.get("POINTS_MODE") and env["POINTS_MODE"] not in AUTOLABEL_POINTS_MODES:
        err.append(f"POINTS_MODE must be one of {', '.join(AUTOLABEL_POINTS_MODES)}")
    err += _idents(env, ("LIDAR_ID",))
    err += _hf_revision(env)  # no '/' in a branch name, unlike annotation
    err += _sha256(env)
    if env.get("TRAIN_CLASS_MAP"):
        try:
            cm = json.loads(env["TRAIN_CLASS_MAP"])
            if not isinstance(cm, dict):
                raise ValueError(f"TRAIN_CLASS_MAP must be a JSON object, got {type(cm).__name__}")
            for k, v in cm.items():
                if not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", k):
                    raise ValueError(f"TRAIN_CLASS_MAP: key {k!r} must be an NCore class_id")
                if v is not None and v not in AUTOLABEL_CLASSES:
                    raise ValueError(
                        f"TRAIN_CLASS_MAP: '{k}' -> {v!r} is not a model class ({', '.join(AUTOLABEL_CLASSES)})"
                    )
        except ValueError as e:  # json.JSONDecodeError is a ValueError too
            err.append(str(e))
    train, ev = _clip_list(env.get("TRAIN_CLIPS", "")), _clip_list(env.get("EVAL_CLIPS", ""))
    for name, clips, cap in (
        ("TRAIN_CLIPS", train, AUTOLABEL_MAX_TRAIN_CLIPS),
        ("EVAL_CLIPS", ev, AUTOLABEL_MAX_EVAL_CLIPS),
    ):
        bad = [c for c in clips if not _CLIP_UUID.fullmatch(c)]
        if bad:
            err.append(f"{name}: not PhysicalAI-AV clip UUIDs: {', '.join(bad[:5])}")
        if len(clips) > cap:
            err.append(f"{name}: {len(clips)} clips (max {cap} per run)")
    if set(train) & set(ev):
        err.append(f"TRAIN_CLIPS and EVAL_CLIPS overlap: {', '.join(sorted(set(train) & set(ev))[:5])}")
    if bool(train) != bool(ev):
        err.append("set both TRAIN_CLIPS and EVAL_CLIPS (or neither for the default lists)")
    if env.get("DATASET_S3") and (train or ev):
        err.append("set only one of DATASET_S3 and TRAIN_CLIPS / EVAL_CLIPS")
    labels = env.get("LABELS_S3", "")
    if labels and (not _AUTOLABEL_LABELS_S3.fullmatch(labels) or set(labels.rstrip("/").rsplit("/", 1)[1]) == {"."}):
        err.append(
            "LABELS_S3 must be s3://<artifacts-bucket>/datasets/labels/<set>/ (copy the set there from runs/desktop/labels/<set>/)"
        )
    if labels and (env.get("DATASET_S3") or train or ev):
        err.append("set only one of LABELS_S3, DATASET_S3 and TRAIN_CLIPS / EVAL_CLIPS")
    return err


def alpamayo_export_errors(env: dict[str, str]) -> list[str]:
    err = []
    ckpt = env.get("ALPAMAYO_CHECKPOINT", "")
    if ckpt.rstrip("/").rsplit("/", 1)[-1] in (".", ".."):
        err.append("ALPAMAYO_CHECKPOINT: '.' and '..' are not checkpoint names")
    if env.get("ALPAMAYO_CHECKPOINT_SHA256") and not ckpt:
        err.append("ALPAMAYO_CHECKPOINT_SHA256 pins ALPAMAYO_CHECKPOINT (the default R1 is pinned by its revision)")
    clips = _clip_list(env.get("EVAL_CLIPS", ""))
    bad = [c for c in clips if not _CLIP_UUID.fullmatch(c)]
    if bad:
        err.append(f"EVAL_CLIPS: not PhysicalAI-AV clip UUIDs: {', '.join(bad[:5])}")
    if len(clips) > ALPAMAYO_EXPORT_MAX_EVAL_CLIPS:
        err.append(f"EVAL_CLIPS: {len(clips)} clips (max {ALPAMAYO_EXPORT_MAX_EVAL_CLIPS} per run)")
    err += [
        f"{k} applies to the accuracy check: it needs EVAL_CLIPS"
        for k in ("HF_DATASET_REV", "SEED")
        if env.get(k) and not clips
    ]
    # --noise-seed is a 32-bit integer, and the reference uses SEED+1 too (D6)
    if env.get("SEED") and int(env["SEED"]) > 2**31 - 1:
        err.append(f"SEED={env['SEED']} must be at most {2**31 - 1}")
    if env.get("WRITE_PLUGIN") == "1" and not clips:
        err.append(
            "WRITE_PLUGIN=1 needs EVAL_CLIPS: runtime/ and the plugin are uploaded only after their loop ran the "
            "accuracy check (docs/design/alpamayo-export.md D7)"
        )
    if ALPAMAYO_EXPORT_BLOCKED:
        err.append(f"the export waits on the pin step: {ALPAMAYO_EXPORT_BLOCKED} (docs/design/alpamayo-export.md D10)")
    if clips and ALPAMAYO_REFERENCE_BLOCKED:
        err.append(
            f"EVAL_CLIPS waits on the pin step: {ALPAMAYO_REFERENCE_BLOCKED} (docs/design/alpamayo-export.md D10)"
        )
    return err


def alpagym_errors(env: dict[str, str]) -> list[str]:
    """The AlpaGym values that FORMATS cannot state: the override keys and values, and the NUREC_RUNS count."""
    err = []
    pairs = [x.split("=", 1) for x in env.get("ALPAGYM_OVERRIDES", "").split(",") if x]
    for k, v in pairs:
        if k not in ALPAGYM_OVERRIDE_KEYS:
            err.append(f"ALPAGYM_OVERRIDES: {k} is not one of {', '.join(ALPAGYM_OVERRIDE_KEYS)}")
        elif not re.fullmatch(ALPAGYM_OVERRIDE_KEYS[k], v):
            err.append(f"ALPAGYM_OVERRIDES: {k}={v}: expected {ALPAGYM_OVERRIDE_KEYS[k]}")
    if len({k for k, _ in pairs}) != len(pairs):
        err.append("ALPAGYM_OVERRIDES sets a key twice")
    runs = [x for x in env.get("NUREC_RUNS", "").split(",") if x]
    if len(set(runs)) != len(runs) or len(runs) > ALPAGYM_MAX_SCENES:
        err.append(f"NUREC_RUNS takes up to {ALPAGYM_MAX_SCENES} different nurec runs")
    return err


# Copies of the limits of scripts/run_alpasim_env.sh
ALPASIM_ENV_MAX_SCENES, ALPASIM_ENV_MAX_CAMERAS = 16, 8
ALPASIM_ENV_MAX_IDLE_MIN, ALPASIM_ENV_MAX_EPISODES = 1440, 100000
_ENV_CAMERAS = re.compile(r"[a-z0-9][a-z0-9_]{0,63}(,[a-z0-9][a-z0-9_]{0,63}){0,%d}" % (ALPASIM_ENV_MAX_CAMERAS - 1))


def alpasim_env_errors(env: dict[str, str]) -> list[str]:
    """The alpasim-env counts, ranges and repeats that FORMATS cannot state (prepare.py refuses a camera name twice)."""
    err = []
    runs = [x for x in env.get("NUREC_RUNS", "").split(",") if x]
    if len(set(runs)) != len(runs) or len(runs) > ALPASIM_ENV_MAX_SCENES:
        err.append(f"NUREC_RUNS takes 1 to {ALPASIM_ENV_MAX_SCENES} different nurec runs")
    if env.get("SCENE_MAP") and len(runs) != 1:
        err.append("SCENE_MAP is the map of one scene: NUREC_RUNS names one run")
    cams = env.get("CAMERAS", "").split(",")
    if "CAMERAS" in env and (not _ENV_CAMERAS.fullmatch(env["CAMERAS"]) or len(set(cams)) != len(cams)):
        err.append(
            f"CAMERAS: 1 to {ALPASIM_ENV_MAX_CAMERAS} different camera names of the scene's rig ([a-z0-9_], "
            "comma-separated)"
        )
    err += _int_ranges(
        env, (("IDLE_MINUTES", 1, ALPASIM_ENV_MAX_IDLE_MIN), ("MAX_EPISODES", 1, ALPASIM_ENV_MAX_EPISODES))
    )
    return err


# Copies of scripts/transfer_spec.py (tests/test_quality_gate.py)
KEEP_CLASS_WORDS = (
    "car",
    "truck",
    "bus",
    "motorcycle",
    "cyclist",
    "pedestrian",
    "animal",
    "debris",
    "emergency_vehicle",
    "construction_zone",
)
MAX_KEEP_CLASSES = 4


def transfer_errors(env: dict[str, str]) -> list[str]:
    """KEEP_CLASSES: 1 to MAX_KEEP_CLASSES words of KEEP_CLASS_WORDS, each once."""
    words = [w for w in env.get("KEEP_CLASSES", "").split(",") if w]
    bad = [w for w in words if w not in KEEP_CLASS_WORDS]
    err = [f"KEEP_CLASSES: {bad[0]!r} is not a class word (one of {', '.join(KEEP_CLASS_WORDS)})"] if bad else []
    if len(set(words)) != len(words) or len(words) > MAX_KEEP_CLASSES:
        err.append(f"KEEP_CLASSES takes up to {MAX_KEEP_CLASSES} different class words")
    return err


def preset_files(value: str) -> dict[str, str]:
    """PRESET_FILES 'a=<sha256>,b=<sha256>' -> {name: sha256}, in order."""
    return dict(e.split("=", 1) for e in value.split(",") if e)


def preset_files_errors(env: dict[str, str]) -> list[str]:
    """PRESET_FILES, after PRESET is normalised: unique names, no runner folder name, each also in PRESET."""
    names = [e.split("=", 1)[0] for e in env.get("PRESET_FILES", "").split(",") if e]
    presets = env.get("PRESET", "").split(",")
    err = []
    if len(set(names)) != len(names):
        err.append("PRESET_FILES names each preset file once")
    err += [f"PRESET_FILES: {n!r} is a folder name of the runner" for n in names if n in PRESET_FILE_RESERVED]
    missing = [n for n in names if n not in presets]
    if missing:
        err.append(f"PRESET_FILES: {missing} not in PRESET (the launcher adds the name of each preset file to PRESET)")
    return err


def nurec_serve_errors(env: dict[str, str]) -> list[str]:
    """nurec-serve: HOURS, the setup and the runner's 20 minutes of margin must fit the billing guard. Without HOURS
    the guard must leave one hour, else the service ends at once after its setup."""
    err = []
    runs = [x for x in env.get("NUREC_RUNS", "").split(",") if x]
    if len(set(runs)) != len(runs) or len(runs) > NUREC_SERVE_MAX_SCENES:
        err.append(f"NUREC_RUNS takes up to {NUREC_SERVE_MAX_SCENES} different nurec runs")
    err += _int_ranges(env, (("IDLE_MINUTES", *NUREC_SERVE_IDLE_RANGE),))
    guard = guards()["nurec-serve"]
    margin = f"(the setup takes up to {NUREC_SERVE_SETUP_MIN}, the runner stops 20 before the guard)"
    if env.get("HOURS") and int(env["HOURS"]) * 60 + NUREC_SERVE_SETUP_MIN + 20 > guard:
        err.append(
            f"HOURS={env['HOURS']} does not fit the billing guard of {guard} minutes {margin}: set "
            "[stages.nurec-serve] guard_min of pai.toml, or fewer hours"
        )
    elif not env.get("HOURS") and 60 + NUREC_SERVE_SETUP_MIN + 20 > guard:
        err.append(
            f"the billing guard of {guard} minutes leaves less than one hour of service {margin}: set "
            f"[stages.nurec-serve] guard_min of pai.toml to {60 + NUREC_SERVE_SETUP_MIN + 20} or more"
        )
    return err


def rollout_judge_errors(env: dict[str, str]) -> list[str]:
    """MAX_ROLLOUTS up to JUDGE_MAX_ROLLOUTS, which the billing guard covers."""
    if int(env.get("MAX_ROLLOUTS", "1")) > JUDGE_MAX_ROLLOUTS:
        return [f"MAX_ROLLOUTS up to {JUDGE_MAX_ROLLOUTS} rollouts in one run (its billing guard)"]
    return []


_STAGE_ERRORS = {
    "autolabel": autolabel_errors,
    "annotation": annotation_errors,
    "autolabel-train": autolabel_train_errors,
    "alpamayo-export": alpamayo_export_errors,
    "alpagym": alpagym_errors,
    "alpasim-env": alpasim_env_errors,
    "transfer": transfer_errors,
    "rollout-judge": rollout_judge_errors,
    "nurec-serve": nurec_serve_errors,
}


def scene_edit_errors(env: dict[str, str]) -> list[str]:
    """AlpaSim scene edits (copies of scripts/scene_edit.sh and scripts/alpasim_batch.py)."""
    err: list[str] = []
    edits = [k for k in SCENE_EDIT_KEYS if env.get(k)]
    if env.get("SCENE_EDIT", "0") != "1":
        if edits:
            err.append(f"{edits} need SCENE_EDIT=1")
        return err
    if not [k for k in edits if k != "ASSET_SWAP_SCALE"]:
        err.append("SCENE_EDIT=1 needs ASSET_SWAP, EXCLUDE_OBJECTS or NAV_TEXT")
    pairs = [p.split(":") for p in env.get("ASSET_SWAP", "").split(",") if p]
    originals = [o for o, _ in pairs]
    if any(o == r for o, r in pairs):
        err.append("ASSET_SWAP swaps a track with itself")
    if len(set(originals)) != len(originals):
        err.append("ASSET_SWAP swaps a track more than once")
    both = sorted(set(originals) & {e for e in env.get("EXCLUDE_OBJECTS", "").split(",") if e})
    if both:
        err.append(f"tracks {both} are both swapped and excluded")
    if env.get("NAV_TEXT") and env.get("DRIVER", "vavam") not in NAV_TEXT_DRIVERS:
        err.append(f"NAV_TEXT needs an Alpamayo (1.5) driver {list(NAV_TEXT_DRIVERS)}")
    if env.get("ASSET_SWAP_SCALE") and not 0.1 <= float(env["ASSET_SWAP_SCALE"]) <= 10:
        err.append("ASSET_SWAP_SCALE must be from 0.1 to 10")
    if env.get("ASSET_SWAP_SCALE") and not env.get("ASSET_SWAP"):
        err.append("ASSET_SWAP_SCALE needs ASSET_SWAP (it scales the swap assets only)")
    return err


# Drivers that use only the scene's cameras. VaVAM renders virtual cameras with no recording, and Alpamayo 2's camera
# config is not reviewed (a copy of scripts/log_replay.sh)
RECORDED_DRIVERS = ("alpamayo1", "alpamayo1_5", "alpamayo1_5_cfg_guidance", "alpamayo1_5_1cam")
# Drivers that need 1.5 s of ego poses before their first plan on the logged path (AlpaSim _validate_ego_history_span)
# -> the earliest rollout start (us), with a margin. The patch seeds the poses before the start, and the first plan
# waits for the driver's frames (0.3 s, 0.9 s for alpamayo1_5_1cam). Alpamayo 2 Edge waits for 2.3 s of frames, more
# than its 1.9 s. A copy of scripts/log_replay.sh
LOGGED_HISTORY_DRIVERS = {
    "alpamayo1": 1_400_000,
    "alpamayo1_5": 1_400_000,
    "alpamayo1_5_cfg_guidance": 1_400_000,
    "alpamayo1_5_1cam": 800_000,
    "alpamayo2": 1_400_000,
}
# The start when such a launch gives none
LOGGED_HISTORY_US = 2_000_000
# The USDZ of a nurec run, at the place of STAGES["nurec"]["outputs"]. repackaged/ scenes have a replaced look, so they
# do not match
NUREC_USDZ = re.compile(r"output/(.+/)?(artifacts|usd-out)/last\.usdz")


def run_in(uri, stage_dir: str, path: re.Pattern, bucket: str | None = None) -> tuple[str, str] | None:
    """(run ID, run folder key) if uri is s3://<bucket>/<a run folder of stage_dir><path> (path matches all the rest),
    else None. bucket None: any bucket."""
    name, _, key = (
        uri[len("s3://") :].partition("/") if isinstance(uri, str) and uri.startswith("s3://") else ("", "", "")
    )
    if not (name == bucket if bucket else re.fullmatch(_S3_BUCKET, name)):
        return None
    got = LAYOUT.parse_run_folder("artifacts", key)
    if not got or got["stage"] != stage_dir or not path.fullmatch(got["path"]):
        return None
    return got["run_id"], got["prefix"]


def log_replay_errors(env: dict[str, str]) -> list[str]:
    """AlpaSim log replay and logged frames (copies of scripts/log_replay.sh)."""
    err: list[str] = []
    if env.get("EGO", "closed") == "logged" and env.get("TRAFFIC", "replay") != "replay":
        err.append(
            f"EGO=logged replays the log: TRAFFIC={env['TRAFFIC']} needs the closed loop (trafficsim is skipped)"
        )
    driver = env.get("DRIVER", "vavam")
    if env.get("EGO", "closed") == "logged" and driver in LOGGED_HISTORY_DRIVERS:
        own = own_scene(env)
        key = "START_OFFSET_US" if own else "SCENE_START_US"
        if not own and not (env.get("SCENE_UUID") and not env.get("SUITE")):
            err.append(
                f"EGO=logged with DRIVER={driver} needs a scene of your own or one NVIDIA scene with SCENE_UUID: the "
                f"runner starts it {LOGGED_HISTORY_US} us after its first pose, for the driver's 1.5 s of ego poses"
            )
        elif env.get(key, "0") != "0" and int(env[key]) < LOGGED_HISTORY_DRIVERS[driver]:
            err.append(
                f"EGO=logged with DRIVER={driver}: {key}={env[key]} leaves the driver less than its 1.5 s of ego "
                f"poses: give at least {LOGGED_HISTORY_DRIVERS[driver]}, or no start ({LOGGED_HISTORY_US})"
            )
    if env.get("RENDERER", "nurec") != "recorded":
        return err
    if env.get("EGO", "closed") != "logged":
        err.append("RENDERER=recorded needs EGO=logged (logged frames exist only along the logged path)")
    if env.get("DRIVER", "vavam") not in RECORDED_DRIVERS:
        err.append(f"RENDERER=recorded needs an Alpamayo (1, 1.5) driver {list(RECORDED_DRIVERS)}")
    if not (run_in(env["SCENE_USDZ"], "nurec", NUREC_USDZ) if env.get("SCENE_USDZ") else env.get("NUREC_RUN")):
        err.append(
            "RENDERER=recorded needs the scene of a nurec run (NUREC_RUN, or SCENE_USDZ=<nurec run folder>"
            "output/…/last.usdz; not repackaged/)"
        )
    if env.get("ASSET_SWAP") or env.get("EXCLUDE_OBJECTS"):
        err.append("RENDERER=recorded shows the logged scene: no ASSET_SWAP / EXCLUDE_OBJECTS")
    if any(env.get(k) for k in PLUGIN_KEYS):
        err.append("RENDERER=recorded runs the built-in Alpamayo drivers only (no DRIVER_PLUGIN)")
    bad = [x for x in wiz_extra_items(env.get("WIZ_EXTRA", "")) if not RECORDED_WIZ_EXTRA.fullmatch(x)]
    if bad:
        err.append(
            f"RENDERER=recorded takes only the WIZ_EXTRA overrides `launch alpasim-batch` writes "
            f"(runtime.simulation_config.n_rollouts=<n>, eval.parse_unstructured_debug_info=false), not {bad}"
        )
    return err


# RENDERER=omnidreams refuses only what would fail on the instance or take the guardrail out of the path. Copies of
# scripts/alpasim_renderer.sh, run on the same inputs by tests/test_alpasim_traffic.py. A driver plugin must ask for
# the one camera, else the runner's dry-run check stops it before the wizard (docs/design/generative-simulation.md
# D8, D32)
OMNIDREAMS_REFUSED_WHY = {
    "scene edits and OpenSCENARIO change NuRec scenes: run them with RENDERER=nurec": (
        "ASSET_SWAP",
        "EXCLUDE_OBJECTS",
        "NAV_TEXT",
        "OPENSCENARIO",
        "OPENSCENARIO_TRACKS",
    ),
    # alpamayo1_5 drives on cameras that the model does not make
    "AlpaGym weights run with RENDERER=nurec: give DRIVER=vavam or alpamayo1_5_1cam, or a driver plugin": (
        "ALPAGYM_RUN",
    ),
}
# key -> (the one value that it takes, what to do instead). Empty is the same default. Leading zeros do not count
OMNIDREAMS_FIXED = {
    "EGO": ("closed", "the logged path runs with RENDERER=nurec or recorded"),
    "HARMONIZER": ("0", "the Harmonizer post-processes NuRec frames: drop it"),
    "SCENE_EDIT": ("0", "scene edits run with RENDERER=nurec"),
    "PLANNER_DELAY_MS": ("0", "AlpaSim's video-model deploy asserts a zero decision delay: drop it"),
}
# More WIZ_EXTRA patterns that it refuses (a copy of scripts/alpasim_renderer.sh): the runner sets them, and its one
# renderer service has no external address, so that every session goes through the guardrail. TAKEN cuts a SUITE: a
# whole suite does not fit one launch (D24, D28)
OMNIDREAMS_WIZ_EXTRA_REFUSED = (
    "cameras",
    "chunking",
    "scenes",
    "scenes.*",
    "services.renderer*",
    "wizard.external_services*",
    "runtime",
    "runtime.simulation_config",
    "runtime.simulation_config.cameras*",
    "runtime.simulation_config.start_time_offset_us",
    "runtime.simulation_config.planner_delay_us",
    "runtime.simulation_config.assert_zero_decision_delay",
    "runtime.simulation_config.control_timestep_us",
    "runtime.simulation_config.force_gt_duration_us",
    "runtime.renderer.video_model_config",
    "runtime.renderer.video_model_config.fps",
    "runtime.renderer.video_model_config.first_chunk_frames",
    "runtime.renderer.video_model_config.chunk_frames",
)
OMNIDREAMS_WIZ_EXTRA_TAKEN = ("scenes.limit_to_first_n",)


def renderer_errors(env: dict[str, str]) -> list[str]:
    """The refusals of RENDERER=omnidreams, and of sim-auto through sim_auto_errors. The runner checks each scene's
    suite and the GPUs after the clone."""
    if env.get("RENDERER") == "sim-auto":
        return sim_auto_errors(env)
    if env.get("RENDERER") != "omnidreams":
        return []
    err: list[str] = []
    driver = env.get("DRIVER") or OMNIDREAMS_DRIVER
    # A driver plugin names its own driver config
    if driver not in OMNIDREAMS_DRIVERS and not env.get("DRIVER_PLUGIN"):
        err.append(
            f"RENDERER=omnidreams drives {' or '.join(OMNIDREAMS_DRIVERS)} or a driver plugin on its one camera, not "
            f"DRIVER={driver}: give one of them, or no DRIVER for {OMNIDREAMS_DRIVER}"
        )
    if env.get("SUITE") and env["SUITE"] not in OMNIDREAMS_SUITES:
        err.append(
            f"RENDERER=omnidreams runs the scenes of {' or '.join(OMNIDREAMS_SUITES)}, not SUITE={env['SUITE']}: give "
            "one of them, SCENE_IDS of their scenes, or no scene for the preset's"
        )
    # An NVIDIA scene's first frame is fixed in its artifact (D28)
    if env.get("START_OFFSET_US") and not own_scene(env):
        err.append(
            "RENDERER=omnidreams starts an NVIDIA scene from its first frame: drop START_OFFSET_US, or give a scene "
            "from your drives (NUREC_RUN)"
        )
    if env.get("SCENE_START_US"):
        err.append(
            "RENDERER=omnidreams starts an NVIDIA scene from its first frame: drop SCENE_START_US, or give a scene "
            "from your drives (NUREC_RUN) with START_OFFSET_US"
        )
    for why, keys in OMNIDREAMS_REFUSED_WHY.items():
        given = [k for k in keys if env.get(k)]
        if given:
            err.append(f"RENDERER=omnidreams takes no {', '.join(given)}: {why}")
    for k, (want, why) in OMNIDREAMS_FIXED.items():
        if (env.get(k) or want).lstrip("0") != want.lstrip("0"):
            err.append(f"RENDERER=omnidreams takes no {k}={env[k]}: {why}")
    bad = [
        x
        for x in wiz_extra_items(env.get("WIZ_EXTRA", ""))
        if hydra_key(x) not in OMNIDREAMS_WIZ_EXTRA_TAKEN
        and any(fnmatch.fnmatchcase(hydra_key(x), p) for p in OMNIDREAMS_WIZ_EXTRA_REFUSED)
    ]
    if bad:
        err.append(
            "RENDERER=omnidreams: the runner sets the camera, the rollout start, the chunking and its control step, the "
            f"zero decision delay, the scenes and the one renderer with its guardrail: drop WIZ_EXTRA {bad} (choose the "
            "scenes with SCENE_IDS or SUITE, and cut a SUITE with scenes.limit_to_first_n=<n>)"
        )
    extra = [x for x in wiz_extra_items(env.get("WIZ_EXTRA", "")) if hydra_key(x).startswith("runtime.extra_cameras")]
    if extra and own_scene(env):
        err.append(
            "RENDERER=omnidreams on a scene from your drives: the converter sets the one camera at the scene camera's "
            f"own size, which the guardrail proxy checks: drop WIZ_EXTRA {extra}"
        )
    return err + world_model_prompt_errors(env)


# RENDERER=sim-auto: the rules of OmniDreams, SCENE_START_US and a driver plugin. Copies of
# scripts/sim_auto_renderer/sim_auto.sh, run on the same inputs by tests/test_sim_auto_renderer.py (D37, D44)
SIM_AUTO_DRIVERS = OMNIDREAMS_DRIVERS
SIM_AUTO_REFUSED_OWN_SCENE = ("SCENE_START_US",)
SIM_AUTO_REFUSED_PLUGIN = ("DRIVER_PLUGIN",)
SIM_AUTO_REFUSED_WHY = {
    "scene edits and OpenSCENARIO change NuRec scenes: run them with RENDERER=nurec": (
        "ASSET_SWAP",
        "EXCLUDE_OBJECTS",
        "NAV_TEXT",
        "OPENSCENARIO",
        "OPENSCENARIO_TRACKS",
    ),
    "AlpaGym weights run with RENDERER=nurec: give DRIVER=vavam, alpamayo1_5_1cam or alpamayo2_edge_1cam": (
        "ALPAGYM_RUN",
    ),
}
SIM_AUTO_FIXED = {
    **OMNIDREAMS_FIXED,
    "PLANNER_DELAY_MS": ("0", "AlpaSim's renderer preset asserts a zero decision delay: drop it"),
}
# Also the renderer preset and the defines that the runner sets with the image and the checkpoint. The positive prompt
# stays free within world_model_prompt_errors (the proxy checks it)
SIM_AUTO_WIZ_EXTRA_REFUSED = (*OMNIDREAMS_WIZ_EXTRA_REFUSED, "renderer", "renderer.*", "defines.cosmos3_sim_auto*")


def sim_auto_errors(env: dict[str, str]) -> list[str]:
    """The refusals of RENDERER=sim-auto (copies of scripts/sim_auto_renderer/sim_auto.sh)."""
    if env.get("RENDERER") != "sim-auto":
        return []
    err: list[str] = []
    driver = env.get("DRIVER") or OMNIDREAMS_DRIVER
    given = [k for k in SIM_AUTO_REFUSED_PLUGIN if env.get(k)]
    if given:
        err.append(
            f"RENDERER=sim-auto takes no {', '.join(given)}: drop it, or run the plugin with RENDERER=omnidreams "
            "or nurec"
        )
    if driver not in SIM_AUTO_DRIVERS:
        err.append(
            f"RENDERER=sim-auto drives {' or '.join(SIM_AUTO_DRIVERS)}, not DRIVER={driver}: give one of them, or no "
            f"DRIVER for {OMNIDREAMS_DRIVER}"
        )
    if env.get("SUITE") and env["SUITE"] not in OMNIDREAMS_SUITES:
        err.append(
            f"RENDERER=sim-auto runs the scenes of {' or '.join(OMNIDREAMS_SUITES)}, not SUITE={env['SUITE']}: give one "
            "of them, SCENE_IDS of their scenes, or no scene for the default"
        )
    own = own_scene(env)
    given = [k for k in ("SCENE_MAP", "GROUND", "FRONT_CAMERA") if env.get(k)]
    if given and not own:  # the "needs" rule of STAGES, said for this renderer
        err.append(
            f"RENDERER=sim-auto takes no {', '.join(given)} on an NVIDIA scene: they belong to a scene from your "
            "drives: drop them, or give NUREC_RUN"
        )
    if env.get("START_OFFSET_US") and not own:
        err.append(
            "RENDERER=sim-auto starts an NVIDIA scene from its first frame: drop START_OFFSET_US, or give a scene "
            "from your drives (NUREC_RUN)"
        )
    given = [k for k in SIM_AUTO_REFUSED_OWN_SCENE if env.get(k)]
    if given:
        err.append(
            f"RENDERER=sim-auto takes no {', '.join(given)}: it starts an NVIDIA scene of {' or '.join(OMNIDREAMS_SUITES)} "
            "from its first frame: drop it, or give a scene from your drives (NUREC_RUN) with START_OFFSET_US"
        )
    for why, keys in SIM_AUTO_REFUSED_WHY.items():
        given = [k for k in keys if env.get(k)]
        if given:
            err.append(f"RENDERER=sim-auto takes no {', '.join(given)}: {why}")
    for k, (want, why) in SIM_AUTO_FIXED.items():
        if (env.get(k) or want).lstrip("0") != want.lstrip("0"):
            err.append(f"RENDERER=sim-auto takes no {k}={env[k]}: {why}")
    bad = [
        x
        for x in wiz_extra_items(env.get("WIZ_EXTRA", ""))
        if hydra_key(x) not in OMNIDREAMS_WIZ_EXTRA_TAKEN
        and any(fnmatch.fnmatchcase(hydra_key(x), p) for p in SIM_AUTO_WIZ_EXTRA_REFUSED)
    ]
    if bad:
        err.append(
            "RENDERER=sim-auto: the runner sets the camera, the chunking and its control step, the zero decision delay, "
            f"the scenes and the one renderer with its guardrail: drop WIZ_EXTRA {bad} (choose the scenes with SCENE_IDS "
            "or SUITE, and cut a SUITE with scenes.limit_to_first_n=<n>)"
        )
    extra = [x for x in wiz_extra_items(env.get("WIZ_EXTRA", "")) if hydra_key(x).startswith("runtime.extra_cameras")]
    if extra and own_scene(env):
        err.append(
            "RENDERER=sim-auto on a scene from your drives: the converter sets the one camera at the scene camera's "
            f"own size, which the guardrail proxy checks: drop WIZ_EXTRA {extra}"
        )
    return err + world_model_prompt_errors(env)


# The runner passes the line of the prompt file as ++<WORLD_MODEL_PROMPT_KEY>="<text>" before WIZ_EXTRA, so a
# WIZ_EXTRA item of that key replaces it for one run (docs/design/generative-simulation.md D48)
WORLD_MODEL_PROMPT_DIR = "alpasim_prompts"
WORLD_MODEL_PROMPT_KEY = "runtime.renderer.video_model_config.text_prompt_positive"
WORLD_MODEL_NEGATIVE_KEY = "runtime.renderer.video_model_config.text_prompt_negative"
# Hydra syntax in an unquoted value (',' makes a sweep). Only the wizard on the instance parses WIZ_EXTRA, after the
# downloads and the image build
HYDRA_UNQUOTED_SYNTAX = ",'\"!&()={}[]#~`<>^;"


def world_model_prompt_errors(env: dict[str, str]) -> list[str]:
    """Refuses the WIZ_EXTRA prompt items of a world-model renderer that would stop the run on the instance or change
    nothing (copies of scripts/alpasim_renderer.sh)."""
    renderer = env.get("RENDERER")
    if renderer not in WORLD_MODEL_RENDERERS:
        return []
    err: list[str] = []
    for x in wiz_extra_items(env.get("WIZ_EXTRA", "")):
        key = hydra_key(x)
        if key == WORLD_MODEL_NEGATIVE_KEY:
            err.append(f"RENDERER={renderer}: the launch refuses text_prompt_negative (WIZ_EXTRA {x!r}): drop it")
            continue
        if key != WORLD_MODEL_PROMPT_KEY:
            continue
        prefix = x[: len(x) - len(x.lstrip("+~ "))].replace(" ", "")
        # Hydra takes spaces before a quoted value, not after it, and no same quote inside it. A '\' before the closing
        # quote escapes it and leaves the value open
        value = x.split("=", 1)[1].lstrip(" ") if "=" in x else ""
        quote = value[:1] if value[:1] in ("'", '"') else ""
        if quote and not (
            len(value) >= 2 and value.endswith(quote) and quote not in value[1:-1] and "\\" not in value[1:-1]
        ):
            err.append(
                f"RENDERER={renderer}: Hydra stops on the instance on the quoted prompt of WIZ_EXTRA {x!r}: give the "
                f"text in one pair of {quote}, with no other {quote} and no '\\' in it and nothing after it. A ';' "
                "separates the WIZ_EXTRA items, so the text cannot hold one"
            )
            continue
        text = value[1:-1] if quote else value.rstrip(" ")
        syntax = "" if quote else "".join(c for c in HYDRA_UNQUOTED_SYNTAX if c in value)
        # An unquoted null is no value in Hydra, which the dry-run check refuses after the image build
        if "~" in prefix or not text.strip(" ") or (not quote and text.lower() == "null"):
            err.append(
                f"RENDERER={renderer}: WIZ_EXTRA {x!r} leaves the session without a positive prompt, which the "
                f"guardrail proxy refuses: give a text, or drop it for scripts/{WORLD_MODEL_PROMPT_DIR}/{renderer}.txt"
            )
        elif prefix == "+":
            err.append(
                f"RENDERER={renderer}: the runner adds the prompt key with ++ before WIZ_EXTRA, so Hydra refuses the "
                f"'+' of WIZ_EXTRA {x!r}: drop the '+'"
            )
        elif "${" in value:
            err.append(
                f"RENDERER={renderer}: Hydra reads '${{' in WIZ_EXTRA {x!r} as an interpolation, also in quotes: drop "
                "the '${' from the text"
            )
        elif syntax:
            err.append(
                f"RENDERER={renderer}: Hydra reads {syntax} in the unquoted prompt of WIZ_EXTRA {x!r} as syntax (a ',' "
                f'makes a sweep), and the wizard would stop on the instance: give the text in double quotes, {key}="<text>" '
                f"(on the command line: --wiz-extra '{key}=\"<text>\"')"
            )
    return err


def prompt_file_errors(renderer: str, data: bytes) -> list[str]:
    """The rule of a world model's prompt file: one line of printable ASCII without '"', '\\' or '${', because the
    runner passes it in Hydra's double quotes (D48). The launchers check the checkout's file: its deployed copy must be
    the same."""
    text = data.decode("utf-8", "replace").rstrip("\n")
    text = text[:-1] if text.endswith("\r") else text  # the line end of an editor on Windows
    if not text.strip(" "):
        why = "it holds no text"
    elif "\n" in text:
        why = "it holds more than one line"
    elif bad := next((c for c in text if not " " <= c <= "~"), ""):
        why = f"it holds {bad!r}, which is not printable ASCII (a tab, or a curly quote or long dash from an editor)"
    elif bad := next((s for s in ('"', "\\", "${") if s in text), ""):
        why = f"it holds {bad!r}"
    else:
        return []
    return [
        f"scripts/{WORLD_MODEL_PROMPT_DIR}/{renderer}.txt: {why}. The file must hold one line of printable ASCII without "
        '", \\ or ${: edit it, then deploy PhysicalAiAutoBase'
    ]


# WIZ_EXTRA rules copy runner rules: they refuse only overrides that contradict the record, the map check or the
# conversion. Overrides that change images or commands pass. Here: TRAFFIC and RENDERER record those choices, and host
# networking and server mode stay off, so that no service port is exposed (a copy of scripts/alpasim_batch.py)
WIZ_EXTRA_REFUSED = (
    "trafficsim",
    "trafficsim.model",
    "runtime.endpoints",  # the parent block, e.g. runtime.endpoints={trafficsim:{skip:true}}; its leaf keys pass
    "runtime.endpoints.trafficsim",
    "runtime.endpoints.trafficsim.skip",
    "deploy",
    "runtime.renderer",
    "runtime.renderer.kind",
    "wizard",
    "wizard.debug_flags",
    "wizard.debug_flags.*",
    "wizard.run_mode",
)
# Only START_OFFSET_US or SCENE_START_US sets the start (a copy of scripts/own_scene.sh)
WIZ_EXTRA_START_KEYS = ("runtime", "runtime.simulation_config", "start_time_offset_us", "*.start_time_offset_us")
# A copy of RECORDED_WIZ_EXTRA_RE of scripts/log_replay.sh
RECORDED_WIZ_EXTRA = re.compile(
    r"runtime\.simulation_config\.n_rollouts=[1-9][0-9]{0,3}|"
    r"eval\.parse_unstructured_debug_info=false"
)
# A copy of WIZ_EXTRA_REFUSED of scripts/openscenario.py
OPENSCENARIO_WIZ_EXTRA_REFUSED = (
    "*start_time_offset_us",
    "trafficsim*",
    "runtime.endpoints",
    "runtime.endpoints.trafficsim*",
    "runtime",
    "runtime.simulation_config",
    "runtime.simulation_config.n_sim_steps",
    "runtime.simulation_config.control_timestep_us",
    "runtime.simulation_config.force_gt_duration_us",
    "runtime.simulation_config.min_traffic_duration_us",
    "runtime.simulation_config.physics_update_mode",
    "runtime.simulation_config.vehicle",
    "runtime.simulation_config.vehicle.*",
    "runtime.simulation_config.excluded_object_ids",
    "runtime.smooth_trajectories",
    "scenes",
    "scenes.*",
)


def wiz_extra_items(value: str) -> list[str]:
    """WIZ_EXTRA split as the runner's IFS=';' read -ra: an empty item after the last ';' does not count."""
    return value.split(";")[:-1] if value.endswith(";") or not value else value.split(";")


def hydra_key(override: str) -> str:
    """The Hydra key of an override, without + / ++ / ~, the value and the @ package (as run_alpasim.sh)."""
    return re.split(r"[=@ ]", override.lstrip("+~ "), maxsplit=1)[0]


def wiz_extra_errors(env: dict[str, str]) -> list[str]:
    """The WIZ_EXTRA key rules of run_alpasim.sh and own_scene.sh (the renderers and OPENSCENARIO have their own)."""
    err: list[str] = []
    own = own_scene(env)
    for x in wiz_extra_items(env.get("WIZ_EXTRA", "")):
        key = hydra_key(x)
        if any(fnmatch.fnmatchcase(key, p) for p in WIZ_EXTRA_REFUSED):
            err.append(
                f"WIZ_EXTRA {x!r}: the runner refuses it (choose the traffic with TRAFFIC=replay|catk|track_idm and "
                "the frames with RENDERER, both in run.json; AlpaSim's networking is fixed)"
            )
        elif any(fnmatch.fnmatchcase(key, p) for p in WIZ_EXTRA_START_KEYS):
            # the start is a scene-suite row, for either kind of scene
            err.append(
                f"WIZ_EXTRA {x!r}: set the rollout start of a scene from your drives with START_OFFSET_US=<us after the "
                "first rig pose> (the map check uses the same value), and of an NVIDIA scene with SCENE_START_US with "
                "SCENE_UUID"
                if own
                else f"WIZ_EXTRA {x!r}: set the rollout start of an NVIDIA scene with SCENE_START_US=<us after its "
                "first rig pose> with SCENE_UUID"
            )
    return err


_OSC_URI = r"s3://{bucket}/datasets/[A-Za-z0-9._/-]+\.xosc"
_OSC_START = re.compile(r"0|[1-9][0-9]{0,9}")


def openscenario_errors(env: dict[str, str]) -> list[str]:
    """The OPENSCENARIO launch rules (a copy of env_errors of scripts/openscenario.py). The file content rules are
    only in openscenario.py check, which the runner runs before the clone."""
    osc, tracks = env.get("OPENSCENARIO") or "", env.get("OPENSCENARIO_TRACKS") or ""
    if not osc and not tracks:
        return []
    errs = []
    if not osc or not tracks:
        errs.append("OPENSCENARIO and OPENSCENARIO_TRACKS go together (the file and its Entity:track binding)")
    bucket = env.get("BUCKET") or ""
    if osc and (
        not re.fullmatch(_OSC_URI.format(bucket=re.escape(bucket) if bucket else _S3_BUCKET), osc) or ".." in osc
    ):
        errs.append(
            f"OPENSCENARIO must be an .xosc under s3://{bucket or '<artifacts-bucket>'}/datasets/ ([A-Za-z0-9._/-], "
            "no '..'): only the operator writes there"
        )
    pairs = [x.strip() for x in tracks.split(",") if x.strip()]
    if tracks and not all(re.fullmatch(_OSC_PAIR, p) for p in pairs):
        errs.append(f"OPENSCENARIO_TRACKS={tracks!r} must be Entity:track[,Entity:track] ([A-Za-z0-9_.-])")
    if env.get("SCENE_IDS") or env.get("SUITE"):
        errs.append(
            "OPENSCENARIO needs a scene of your own: the wizard downloads NVIDIA scenes (SCENE_IDS, SUITE), so "
            "their tracks cannot be rewritten"
        )
    elif not own_scene(env):
        errs.append(
            "OPENSCENARIO needs a scene of your own with a map (NUREC_RUN= or SCENE_USDZ=, and SCENE_MAP= or "
            "map.xodr in the USDZ)"
        )
    if (env.get("TRAFFIC") or "replay") != "replay":
        errs.append(
            "OPENSCENARIO needs TRAFFIC=replay: CATK and track_idm would change the scripted agents after the force-GT "
            "window"
        )
    if (env.get("EGO") or "closed") != "closed":
        errs.append("OPENSCENARIO needs EGO=closed: the scenario tests the driver in closed loop")
    if (env.get("RENDERER") or "nurec") != "nurec":
        errs.append("OPENSCENARIO needs RENDERER=nurec: the rewritten tracks are drawn by NuRec")
    for x in (env.get("WIZ_EXTRA") or "").split(";"):
        if x.strip() and any(fnmatch.fnmatchcase(hydra_key(x), pat) for pat in OPENSCENARIO_WIZ_EXTRA_REFUSED):
            errs.append(
                f"WIZ_EXTRA {x.strip()!r}: OPENSCENARIO fixes the start, length, traffic, physics, vehicle box, "
                "tracks and scene the conversion used (set the start with START_OFFSET_US=)"
            )
    start = env.get("START_OFFSET_US") or ""
    if start and not _OSC_START.fullmatch(start):
        errs.append(f"START_OFFSET_US must be us after the first rig pose, 0 or a positive integer (got {start!r})")
    excluded = {x.strip() for x in (env.get("EXCLUDE_OBJECTS") or "").split(",") if x.strip()}
    both = sorted({p.split(":", 1)[1] for p in pairs if ":" in p} & excluded)
    if both:
        errs.append(f"track(s) {both} are bound in OPENSCENARIO_TRACKS and removed by EXCLUDE_OBJECTS")
    return errs


# PEP 427, for alpasim-base: CPython 3.12, Linux x86_64, glibc 2.35. A copy of scripts/driver_plugin.py. Only the GPU
# side checks the content. The version takes only key characters (no + or !)
WHEEL_NAME = re.compile(
    r"(?P<dist>[A-Za-z0-9](?:[A-Za-z0-9._]*[A-Za-z0-9])?)-(?P<ver>[0-9][A-Za-z0-9_.]*)"
    r"(?:-(?P<build>[0-9][A-Za-z0-9_.]*))?-(?P<py>[a-z0-9_.]+)-(?P<abi>[a-z0-9_.]+)"
    r"-(?P<plat>[a-z0-9_.]+)\.whl"
)


def _wheel_platform_ok(p: str) -> bool:
    if p in ("any", "manylinux1_x86_64", "manylinux2010_x86_64", "manylinux2014_x86_64"):
        return True
    m = re.fullmatch(r"manylinux_2_(\d+)_x86_64", p)
    return bool(m) and int(m.group(1)) <= 35


def _wheel_tag_ok(py: str, abi: str, plat: str) -> bool:
    if not _wheel_platform_ok(plat):
        return False
    if abi == "none":
        return py in ("py3", "py312", "cp312")
    if abi == "cp312":
        return py == "cp312"
    m = re.fullmatch(r"cp3(\d+)", py)
    return abi == "abi3" and bool(m) and 2 <= int(m.group(1)) <= 12


def wheel_name_errors(name: str) -> list[str]:
    m = WHEEL_NAME.fullmatch(name)
    if not m:
        return [f"{name}: not a wheel file name (PEP 427: <dist>-<version>-<python>-<abi>-<platform>.whl)"]
    if not any(
        _wheel_tag_ok(p, a, pl) for p in m["py"].split(".") for a in m["abi"].split(".") for pl in m["plat"].split(".")
    ):
        return [
            f"{name}: tags {m['py']}-{m['abi']}-{m['plat']} do not install in alpasim-base (CPython 3.12, Linux "
            "x86_64, glibc 2.35): build py3-none-any, cp312-cp312-manylinux…_x86_64 or cp3x-abi3-manylinux…_x86_64"
        ]
    return []


def _plugin_dir(uri: str) -> str:
    parts = uri.split("/")  # s3: '' <bucket> models alpasim <plugin> …
    return parts[5] if len(parts) > 5 else ""


def plugin_uri_errors(key: str, uri: str) -> list[str]:
    """The rules of a key under models/alpasim/<plugin>/, with clearer reasons than FORMATS (a copy of
    scripts/driver_plugin.py)."""
    if not uri.startswith("s3://"):
        return [f"{key} must be s3://<artifacts-bucket>/models/alpasim/<plugin>/<key>"]
    rest = uri[len("s3://") :]
    err: list[str] = []
    bad = sorted({c for c in rest if not re.fullmatch(r"[A-Za-z0-9._/-]", c)})
    if bad:
        err.append(f"{key}: characters outside [A-Za-z0-9._/-] are not allowed ({''.join(bad)!r})")
    if "//" in rest:
        err.append(f"{key}: empty path segments ('//') are not allowed")
    if ".." in rest or "." in rest.rstrip("/").split("/"):
        err.append(f"{key}: '..' and '.' segments are not allowed")
    if key == "DRIVER_PLUGIN" and uri.endswith("/"):
        err.append("DRIVER_PLUGIN: a trailing '/' is not allowed (the wheel is one object)")
    parts = rest.rstrip("/").split("/")  # <bucket> models alpasim <plugin> <key…>
    if parts[1:3] != ["models", "alpasim"] or len(parts) < 5:
        err.append(f"{key} must be a key under s3://<artifacts-bucket>/models/alpasim/<plugin>/")
    elif not re.fullmatch(_PLUGIN_DIR, parts[3]):
        err.append(f"{key}: the plugin directory {parts[3]!r} must match {_PLUGIN_DIR}")
    return err


def alpasim_plugin_errors(env: dict[str, str]) -> list[str]:
    """AlpaSim custom drivers (a copy of plugin_errors of scripts/driver_plugin.py)."""
    err: list[str] = []
    plugin, drv = env.get("DRIVER_PLUGIN", ""), env.get("DRIVER", "")
    if not plugin:
        given = [k for k in PLUGIN_KEYS if env.get(k)]
        if given:
            err.append(f"{given} need DRIVER_PLUGIN=s3://<artifacts-bucket>/models/alpasim/<plugin>/<file>.whl")
        if drv and drv not in DRIVER_TYPES:
            err.append(
                f"DRIVER={drv!r} is not a built-in driver {list(DRIVER_TYPES)} (a plugin driver needs DRIVER_PLUGIN)"
            )
        return err
    # The pin is required: no ALLOW_UNPINNED, no separate .sha256 file
    if not env.get("DRIVER_PLUGIN_SHA256"):
        err.append(
            "DRIVER_PLUGIN needs DRIVER_PLUGIN_SHA256=<64 hex> (sha256sum of the wheel; ALLOW_UNPINNED does "
            "not apply to plugins)"
        )
    if not drv:
        err.append("DRIVER_PLUGIN needs DRIVER=<the driver config name the plugin ships (driver/<name>.yaml)>")
    elif drv in RESERVED_DRIVERS:
        err.append(f"DRIVER={drv!r} is a built-in AlpaSim driver config; a plugin driver needs its own name")
    elif drv.endswith("_configs"):
        err.append(f"DRIVER={drv!r}: names ending in _configs are the camera / simulation part of a driver config")
    err += wheel_name_errors(plugin.rsplit("/", 1)[-1])
    for k in PLUGIN_URI_KEYS[1:]:
        w = env.get(k, "")
        if w and _plugin_dir(w) != _plugin_dir(plugin):
            err.append(
                f"{k} must be in the plugin's own directory models/alpasim/{_plugin_dir(plugin)}/ (the same "
                "<plugin> as DRIVER_PLUGIN)"
            )
        if env.get(f"{k}_SHA256") and (not w or w.endswith("/")):
            err.append(f"{k}_SHA256 pins a single {k} object (not a prefix ending in '/')")
    if env.get("ALPAGYM_RUN"):
        err.append("set only one of DRIVER_PLUGIN, ALPAGYM_RUN (AlpaGym weights run in the alpamayo1_5 driver)")
    if env.get("SCENE_EDIT", "0") != "0" or any(env.get(k) for k in SCENE_EDIT_KEYS):
        err.append(
            "DRIVER_PLUGIN does not combine with SCENE_EDIT (the plugin image starts from the unpatched alpasim-base)"
        )
    return err


class InvalidInput(ValueError):
    """An input error (a retry does not fix it). The Lambda error name is the class name, so Step Functions fails."""


def runs_dir(stage: str) -> str:
    """The <dir> of runs/stage=<dir>/ (transfer-mv uses the one of transfer)."""
    return STAGES[stage].get("runs", stage)


def output_errors(
    stage: str, params: dict[str, str], objects: list[tuple[str, float]], started: float, written: float
) -> list[str]:
    """One error for each declared output with no key written in this attempt's window, or with keys from outside it,
    because a mixed output cannot go to the next stage. objects: (relative key, LastModified in epoch seconds)."""
    lo, hi = started - CLOCK_SKEW_S, written + CLOCK_SKEW_S
    errors = []
    for entry in STAGES[stage]["outputs"]:
        pattern, needs = entry if isinstance(entry, tuple) else (entry, "")
        if needs and not params.get(needs):
            continue
        times = [t for key, t in objects if re.fullmatch(pattern, key)]
        outside = sum(1 for t in times if not lo <= t <= hi)
        if not times:
            errors.append(f"{pattern}: no object")
        elif outside:
            errors.append(f"{pattern}: {outside} of {len(times)} object(s) written by another attempt or run")
    return errors


RESUME_STATE = "resume/state.json"


def resume_state_key(stage: str, run_id: str) -> str:
    """The saved state in the run's folder."""
    return LAYOUT.run_prefix(runs_dir(stage), run_id, "artifacts") + RESUME_STATE


def _resume_key_ok(key, prefix: bool = False) -> bool:
    if not isinstance(key, str) or not key or key.startswith("/") or (prefix != key.endswith("/")):
        return False
    segs = key[:-1].split("/") if prefix else key.split("/")
    return all(_RESUME_SEGMENT.fullmatch(s) and s not in (".", "..") for s in segs)


def _resume_group_errors(label: str, g, is_set: bool) -> list[str]:
    if not isinstance(g, dict):
        return [f"{label}: not an object"]
    err = []
    prefix = g.get("prefix")
    if not _resume_key_ok(prefix, prefix=True):
        err.append(f"{label}: prefix {prefix!r} must be a key prefix inside the run (no '..', ends with '/')")
    elif is_set != prefix.startswith("resume/sets/") or (not is_set and prefix.startswith("resume/")):
        err.append(f"{label}: prefix {prefix!r} must be " + ("under resume/sets/" if is_set else "outside resume/"))
    files = g.get("files")
    if not isinstance(files, list) or not files:
        return err + [f"{label}: no files"]
    for f in files:
        if not (
            isinstance(f, list)
            and len(f) == 2
            and _resume_key_ok(f[0])
            and isinstance(f[1], int)
            and not isinstance(f[1], bool)
            and f[1] >= 0
        ):
            err.append(f"{label}: file entry {f!r} must be [<key inside the prefix>, <size in bytes>]")
            break
    return err


def resume_state_errors(state, stage: str, run_id: str) -> list[str]:
    """Whether resume/state.json can serve the run that wrote it (a copy of state_errors in scripts/resume.py)."""
    if not isinstance(state, dict):
        return ["not a JSON object"]
    err = []
    if state.get("schema") != RESUME_SCHEMA or state.get("v") != RESUME_VERSION:
        err.append(f"schema {state.get('schema')!r} v{state.get('v')!r}, expected {RESUME_SCHEMA!r} v{RESUME_VERSION}")
    if state.get("stage") != stage:
        err.append(f"stage {state.get('stage')!r}, expected {stage!r}")
    if state.get("run_id") != run_id:
        err.append(f"run_id {state.get('run_id')!r} is not the run whose prefix holds it ({run_id!r})")
    ident = state.get("identity")
    if not (
        isinstance(ident, dict)
        and isinstance(ident.get("sha256"), str)
        and _HEX64.fullmatch(ident["sha256"])
        and ident.get("complete") is True
        and isinstance(ident.get("parts"), dict)
        and isinstance(ident.get("request", {}), dict)
    ):
        err.append("identity: needs a complete identity (sha256, parts, request)")
    phases = state.get("phases", {})
    if not isinstance(phases, dict):
        err.append("phases: not an object")
        phases = {}
    for name, g in phases.items():
        if not _RESUME_NAME.fullmatch(str(name)):
            err.append(f"phase name {name!r} must match {_RESUME_NAME.pattern}")
        err += _resume_group_errors(f"phase {name}", g, False)
    if state.get("set") is not None:
        err += _resume_group_errors("set", state["set"], True)
    if not phases and state.get("set") is None:
        err.append("nothing saved (no phase, no set)")
    return err


def resume_from_errors(stage: str, src: str, body: bytes | None, params: dict[str, str]) -> list[str]:
    """Checks RESUME_FROM=<src> before the GPU starts: the saved state exists and is valid, and the identity values
    that the request sets match it. body: the state.json, None or empty if there is none."""
    where = f"RESUME_FROM={src}: {resume_state_key(stage, src)}"
    if not body:
        return [f"{where}: no saved state (the run saved nothing, or it succeeded and released it)"]
    try:
        state = json.loads(body)
    except ValueError:
        return [f"{where}: not JSON"]
    errors = resume_state_errors(state, stage, src)
    if errors:
        return [f"{where}: " + "; ".join(errors)]
    saved = state["identity"].get("request") or {}

    def same(k: str) -> bool:
        return params[k] == saved[k] or (
            k == "NRE_OVERRIDES" and bool(params[k]) and saved[k] == f"{NUREC_LIDAR_START};{params[k]}"
        )

    return [
        f"RESUME_FROM={src} was saved with {k}={saved[k]!r}, this request sets {k}={params[k]!r}"
        for k in RESUME_IDENTITY_ENV.get(stage, ())
        if k in params and k in saved and not same(k)
    ]


def _holds(item, env: dict[str, str]) -> bool:
    """Whether a rule item holds: a key = a non-empty value, KEY=VALUE = that value, a list = any of its items."""
    if isinstance(item, list):
        return any(_holds(i, env) for i in item)
    key, eq, value = item.partition("=")
    return env.get(key) == value if eq else bool(env.get(key))


def _item_text(item, sep: str) -> str:
    return sep.join(item) if isinstance(item, list) else item


def rule_errors(stage: str, env: dict[str, str]) -> list[str]:
    """The refusals of the value rules of STAGES[stage]: the why, or a fixed text."""
    spec = STAGES[stage]
    why = spec.get("why", {})
    err: list[str] = []
    for group in spec.get("excludes", []):
        if sum(_holds(i, env) for i in group) > 1:
            err.append(
                why.get(_item_text(group[0], " / "))
                or "set only one of " + ", ".join(_item_text(i, " / ") for i in group)
            )
    for group in spec.get("one_of", []):
        got = [_item_text(i, " / ") for i in group if _holds(i, env)]
        if len(got) != 1:
            err.append(
                why.get(_item_text(group[0], " / "))
                or f"set exactly one of {', '.join(_item_text(i, ' / ') for i in group)} (got {got or 'none'})"
            )
    lacking: dict[str, list[str]] = {}
    for key, items in spec.get("needs", {}).items():
        lack = [i for i in items if not _holds(i, env)] if _holds(key, env) else []
        if lack and key in why:
            err.append(why[key])
        elif lack:
            lacking.setdefault(_item_text(lack[0], " or "), []).append(key)
    return err + [f"{keys} need {req}" for req, keys in lacking.items()]


def _views(stage: str, out: dict[str, str]) -> None:
    """Puts MV_VIEWS in the upstream key order. An unknown name stops. Empty = all 7 views."""
    views = [v for v in out.get("MV_VIEWS", "").split(",") if v]
    bad = [v for v in views if v not in MV_VIEWS]
    if bad:
        raise InvalidInput(f"{stage}: unknown MV_VIEWS {bad} (one of {', '.join(MV_VIEWS)})")
    if views:
        out["MV_VIEWS"] = ",".join(v for v in MV_VIEWS if v in views)


def mv_seconds(chunks: int) -> float:
    """The input seconds that MV_CHUNKS=K needs (a copy of ncore_plan.mv_seconds)."""
    return (MV_CHUNK + (MV_CHUNK - MV_OVERLAP) * (chunks - 1)) / MV_FPS


def stages_for(backend: str) -> list[str]:
    return [s for s, d in STAGES.items() if backend in d["backends"]]


# An explicit --types may name any g or p GPU type, also a new one, so that a new model can be tried on it. The
# defaults stay the tested types. The runner role's ec2:InstanceType condition takes the same patterns
# (orchestration_stack.py, StringLike)
EXPLICIT_TYPE_PATTERNS = ("g*.*", "p*.*")
# The x86_64 DLAMI cannot run these: an AMD GPU (g4ad) or an Arm host (g5g, p6e-gb200)
EXPLICIT_TYPE_EXCLUDED = ("g4ad.*", "g5g.*", "p6e-gb*")
# A name, not a pattern: EC2's offering filter takes * and ? as wildcards
INSTANCE_TYPE_RE = re.compile(r"[a-z][a-z0-9-]*\.[a-z0-9]+")
# The launch sweep tries each type in each AZ and market. The local UI has the same limit
MAX_EXPLICIT_TYPES = 10


def all_instance_types(stages: list[str] | None = None) -> list[str]:
    """The IAM ec2:InstanceType allowlist: the union of the default types of the stages."""
    out: set[str] = set()
    for s in stages or list(STAGES):
        t = STAGES[s]["types"]
        world = [OMNIDREAMS_TYPES, OMNIDREAMS_ALPAMAYO_TYPES]
        out |= set(t) if t else {x for v in [*DRIVER_TYPES.values(), PLUGIN_DRIVER_TYPES, *world] for x in v}
    return sorted(out)


def _uniq(items: list[str]) -> list[str]:
    seen: list[str] = []
    for i in items:
        if i and i not in seen:
            seen.append(i)
    return seen


def validate_params(stage: str, params: dict | None) -> dict[str, str]:
    """Checks params against the env allowlist and formats of the stage, and returns the non-empty values only."""
    if stage not in STAGES:
        raise InvalidInput(f"unknown stage {stage!r} (one of {', '.join(STAGES)})")
    spec = STAGES[stage]
    params = params or {}
    if not isinstance(params, dict):
        raise InvalidInput("params must be an object of runner environment variables")
    unknown = sorted(set(params) - set(spec["env"]))
    if unknown:
        raise InvalidInput(f"{stage}: unknown parameter(s) {unknown} (allowed: {spec['env']})")
    out: dict[str, str] = {}
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (str, int)):
            raise InvalidInput(f"{k}: values are strings")
        v = str(v)
        if v == "":
            continue
        if len(v) > MAX_VALUE_LEN or _CTRL.search(v.replace("\n", " ") if k == "CLIPS" else v):
            raise InvalidInput(f"{k}: control characters or longer than {MAX_VALUE_LEN}")
        e = plugin_uri_errors(k, v) if k in PLUGIN_URI_KEYS else []
        if e:
            raise InvalidInput(f"{stage}: " + "; ".join(e))
        fmt = FORMATS.get(k)
        if fmt and not re.fullmatch(fmt, v):
            raise InvalidInput(f"{k}={v!r}: expected {fmt}")
        if ".." in v and (k in S3_PREFIX or k in ("CLIPS", "CLIPS_PREFIX", "LOCAL_USDZ_DIR")):
            raise InvalidInput(f"{k}: '..' not allowed")
        out[k] = v
    missing = [k for k in spec["required"] if k not in out]
    if missing:
        raise InvalidInput(f"{stage}: {missing} required")
    if stage == "alpasim" and "TRANSFER_AUTO_RUN" in out:  # the route b scene's renderer, before the value rules
        out.setdefault("RENDERER", TRANSFER_AUTO_RENDERER)
    errors = rule_errors(stage, out)  # before the per-stage checks below
    if stage == "alpasim" and errors:  # the renderer's refusal first: it says what to do instead
        errors = list(dict.fromkeys(renderer_errors(out) + errors))
    if errors:
        raise InvalidInput(f"{stage}: " + "; ".join(errors))
    if stage == "alpasim":
        if out.get("RENDERER") in WORLD_MODEL_RENDERERS:  # its defaults, as run_alpasim.sh
            if not out.get("DRIVER_PLUGIN"):
                out.setdefault("DRIVER", OMNIDREAMS_DRIVER)
            if not any(k in out for k in ("SCENE_IDS", "SUITE", "SCENE_USDZ", "NUREC_RUN", "TRANSFER_AUTO_RUN")):
                out["SCENE_IDS"] = OMNIDREAMS_SCENE
        errors = alpasim_plugin_errors(out)
        if errors:  # the renderer's refusal first (ALPAGYM_RUN)
            raise InvalidInput("alpasim: " + "; ".join(renderer_errors(out) or errors))
        if "SCENE_UUID" in out and "," in out["SCENE_IDS"]:
            raise InvalidInput("alpasim: SCENE_UUID pins the artifact of one scene: SCENE_IDS names exactly one")
        if "SCENE_SHA256" in out and "," in out.get("SCENE_IDS", ""):
            raise InvalidInput("alpasim: SCENE_SHA256 pins the bytes of one scene: SCENE_IDS names exactly one")
        if "ALPAGYM_RUN" in out and out.get("RENDERER") not in WORLD_MODEL_RENDERERS:  # renderer_errors says why
            if out.setdefault("DRIVER", ALPAGYM_DRIVER) != ALPAGYM_DRIVER:
                raise InvalidInput(f"alpasim: ALPAGYM_RUN needs DRIVER={ALPAGYM_DRIVER} (the AlpaGym export format)")
        errors = (
            scene_edit_errors(out)
            + log_replay_errors(out)
            + renderer_errors(out)
            + wiz_extra_errors(out)
            + openscenario_errors(out)
            + transfer_auto_errors(out)
            + a2er_errors(out)
        )
        if errors:
            raise InvalidInput("alpasim: " + "; ".join(errors))
        reqs = out["REQUIREMENT"].split(",") if "REQUIREMENT" in out else []
        if len(reqs) > MAX_REQUIREMENTS or len(set(reqs)) != len(reqs):
            raise InvalidInput(f"alpasim: REQUIREMENT takes up to {MAX_REQUIREMENTS} different requirement ids")
    if stage == "nurec-render" and "SCENE_USDZ" in out and not out["SCENE_USDZ"].endswith(".usdz"):
        raise InvalidInput("nurec-render: SCENE_USDZ must be a .usdz")
    if stage == "nurec" and int(out.get("HARVEST_TIMEOUT", DEFAULT_HARVEST_TIMEOUT).rstrip("m")) > MAX_HARVEST_MIN:
        raise InvalidInput(f"nurec: HARVEST_TIMEOUT up to {MAX_HARVEST_MIN}m")
    if stage == "nurec" and "," in out.get("LIDAR", ""):
        raise InvalidInput(f"nurec: LIDAR={out['LIDAR']} names more than one lidar: {LIDAR_ONE}")
    # Not a needs rule: it would share the why of the excludes group of NUREC_RUN
    if stage == "nurec" and "NUREC_RUN" in out and out.get("HARVEST") != "1":
        raise InvalidInput(
            "nurec: NUREC_RUN harvests the scene of a finished nurec run, so it needs HARVEST=1 (--harvest)"
        )
    if stage in _STAGE_ERRORS:
        errors = _STAGE_ERRORS[stage](out)
        if errors:
            raise InvalidInput(f"{stage}: " + "; ".join(errors))
    # Only CLIP_ID: ncore_to_mp4.py refuses a window outside an NCORE_S3 sequence
    if out.get("CLIP_ID") and int(out.get("NCORE_START_S", "0")) >= NCORE_CLIP_SECONDS:
        raise InvalidInput(
            f"{stage}: NCORE_START_S={out['NCORE_START_S']} is past the {NCORE_CLIP_SECONDS} s PhysicalAI-AV "
            f"clip (CLIP_ID: 0-{NCORE_CLIP_SECONDS - 1}; an NCORE_S3 sequence of your own data takes larger whole "
            "seconds)"
        )
    if stage == "curate":
        p = out["CLIPS_PREFIX"]
        if not p.startswith(("clips/", "datasets/")):
            raise InvalidInput("curate: CLIPS_PREFIX must be under clips/ or datasets/")
        out["CLIPS_PREFIX"] = p.rstrip("/") + "/"
    if stage in ("transfer", "transfer-mv"):
        out["PRESET"] = ",".join(_uniq([p.strip() for p in out.get("PRESET", "real2real_snow").split(",")]))
    errors = preset_files_errors(out) if stage == "transfer" else []
    if errors:
        raise InvalidInput("transfer: " + "; ".join(errors))
    if stage == "transfer" and out.get("NCORE_OUT") == "0":
        del out["NCORE_OUT"]  # the default, so that the ncore/ output does not apply
    if stage == "transfer" and (out.get("INPUT", "clips") == "ncore" or out.get("SCENARIO_RUN")):
        n = len(out["PRESET"].split(","))  # one clip
        if n > TRANSFER_MAX_SAMPLES:
            raise InvalidInput(f"transfer: {n} presets on one instance (max {TRANSFER_MAX_SAMPLES})")
    elif stage == "transfer":
        clips = _uniq(out["CLIPS"].split())
        if not clips or any(not c.startswith("s3://") for c in clips):
            raise InvalidInput("transfer: CLIPS must be s3:// URIs separated by spaces")
        out["CLIPS"] = " ".join(clips)
        n = len(clips) * len(out["PRESET"].split(","))
        if n > TRANSFER_MAX_SAMPLES:
            raise InvalidInput(
                f"transfer: {n} samples on one instance (max {TRANSFER_MAX_SAMPLES}); "
                "use `pipeline run --clips …` (Map over jobs)"
            )
    if stage == "transfer-mv":
        if len(out["PRESET"].split(",")) > MV_MAX_PRESETS:
            raise InvalidInput(f"transfer-mv: up to {MV_MAX_PRESETS} presets on one instance")
        _views(stage, out)
        # Multiview needs the exact frame count of MV_CHUNKS (ncore_to_mp4.py --min-frames)
        start, need = int(out.get("NCORE_START_S", "0")), mv_seconds(int(out.get("MV_CHUNKS", MV_DEFAULT_CHUNKS)))
        if start + need > NCORE_CLIP_SECONDS:
            raise InvalidInput(
                f"transfer-mv: NCORE_START_S={start} + {need:g} s (MV_CHUNKS) is past the "
                f"{NCORE_CLIP_SECONDS} s clip (NCORE_START_S <= {int(NCORE_CLIP_SECONDS - need)})"
            )
    # A 32-bit unsigned seed, as scripts/cosmos3/plan.py
    if stage in ("cosmos3", "cosmos3-auto", "cosmos3-transfer") and int(out.get("SEED", "0")) > 2**32 - 1:
        raise InvalidInput(f"{stage}: SEED must be at most {2**32 - 1}")
    if stage == "cosmos3":
        nclip = 1
        if "CLIPS" in out:
            clips = _uniq(out["CLIPS"].split())
            if any(not c.startswith("s3://") for c in clips):
                raise InvalidInput("cosmos3: CLIPS must be s3:// URIs separated by spaces")
            out["CLIPS"], nclip = " ".join(clips), len(clips)
        npre = 1  # the runner's default preset
        if "PRESET" in out:
            out["PRESET"] = _cosmos3_presets(stage, out["PRESET"])
            npre = len(out["PRESET"].split(","))
        errors = _int_ranges(out, (("NUM_STEPS", 1, 200),))  # as scripts/cosmos3/plan.py
        if errors:
            raise InvalidInput("cosmos3: " + "; ".join(errors))
        if nclip * npre > COSMOS3_MAX_SAMPLES:
            raise InvalidInput(
                f"cosmos3: {nclip} clip(s) x {npre} preset(s) = {nclip * npre} samples on one instance "
                f"(max {COSMOS3_MAX_SAMPLES})"
            )
    if stage == "cosmos3-transfer":
        _cosmos3_transfer(out)
    if stage == "cosmos3-wsm":
        _views(stage, out)
        if out.get("CLIP_ID") and int(out.get("NCORE_START_S", "0")) > WSM_MAX_START_S:
            raise InvalidInput(
                f"cosmos3-wsm: NCORE_START_S up to {WSM_MAX_START_S} ({WSM_FRAMES} frames at 30 fps "
                f"inside the {NCORE_CLIP_SECONDS} s clip)"
            )
        # The runner checks that the window lies inside the frames (scripts/cosmos3/sequence_rds_hq.py)
        if out.get("NCORE_S3") and int(out.get("NCORE_START_S", "0")) > WSM_SEQUENCE_MAX_START_S:
            raise InvalidInput(f"cosmos3-wsm: NCORE_START_S up to {WSM_SEQUENCE_MAX_START_S} for NCORE_S3")
    if stage == "cosmos3-auto":
        # The default by name too, so that Validate checks that it is deployed
        out["PRESET"] = _cosmos3_presets(stage, out.get("PRESET", COSMOS3_AUTO_DEFAULT_PRESET))
    if stage == "cosmos3-caption":
        # Only a window folder in clips/, which Cosmos3InstanceRole reads. No trailing /: <CLIPS_PREFIX>/clips.json
        p = out["CLIPS_PREFIX"].rstrip("/")
        if not WINDOW_FOLDER.fullmatch(p):
            raise InvalidInput(
                "cosmos3-caption: CLIPS_PREFIX must be a drive's window folder "
                "clips/source=<source>/drive_id=<drive>/window=<L>s (its clips.json)"
            )
        out["CLIPS_PREFIX"] = p
        if int(out.get("MAX_CLIPS", "1")) > COSMOS3_CAPTION_MAX_CLIPS:
            raise InvalidInput(f"cosmos3-caption: MAX_CLIPS up to {COSMOS3_CAPTION_MAX_CLIPS} clips on one instance")
    if stage == "alpamayo-export" and "EVAL_CLIPS" in out:
        out["EVAL_CLIPS"] = " ".join(_clip_list(out["EVAL_CLIPS"]))
    if stage == "alpamayo-export" and out.get("WRITE_PLUGIN") == "0":
        del out["WRITE_PLUGIN"]  # the default, so that the runtime/ and plugin/ outputs do not apply
    return out


def _cosmos3_transfer(out: dict[str, str]) -> None:
    """The values of cosmos3-transfer (as scripts/run_cosmos3.sh and scripts/cosmos3/transfer_map.py)."""
    out["PRESET"] = ",".join(_uniq([p.strip() for p in out.get("PRESET", "real2real_snow").split(",")]))
    npre = len(out["PRESET"].split(","))
    if any(not re.fullmatch(r"[a-z0-9_]{1,64}", p) for p in out["PRESET"].split(",")) or npre > COSMOS3_MAX_PRESETS:
        raise InvalidInput(
            f"cosmos3-transfer: PRESET names up to {COSMOS3_MAX_PRESETS} presets of "
            f"{PRESET_DIRS['cosmos3-transfer']}<name>.json"
        )
    nclip = 1
    if out.get("INPUT", "clips") == "clips":
        clips = _uniq(out["CLIPS"].split())
        if not clips or any(not c.startswith("s3://") for c in clips):
            raise InvalidInput("cosmos3-transfer: CLIPS must be s3:// URIs separated by spaces")
        out["CLIPS"], nclip = " ".join(clips), len(clips)
    if nclip * npre > COSMOS3_XFER_MAX_SAMPLES:
        raise InvalidInput(
            f"cosmos3-transfer: {nclip} clip(s) x {npre} preset(s) = {nclip * npre} samples on one "
            f"instance (max {COSMOS3_XFER_MAX_SAMPLES})"
        )
    if (
        out.get("CLIP_ID")
        and int(out.get("NCORE_START_S", "0")) + int(out.get("NCORE_SECONDS", "10")) > NCORE_CLIP_SECONDS
    ):
        raise InvalidInput(
            f"cosmos3-transfer: NCORE_START_S + NCORE_SECONDS must stay inside the {NCORE_CLIP_SECONDS} s "
            "PhysicalAI-AV clip"
        )
    errors = _int_ranges(out, (("NUM_STEPS", 1, 200),))
    if errors:
        raise InvalidInput("cosmos3-transfer: " + "; ".join(errors))
    if out.get("NCORE_OUT") == "0":
        del out["NCORE_OUT"]  # the default


def transfer_model_stage(stage: str, environ: dict[str, str] | None = None) -> str:
    """The stage of launch transfer or cosmos3-transfer (as bin/run-gpu.sh). Cosmos 3 refuses the Transfer 2.5
    variables and the other backends, so that none is ignored silently."""
    environ = os.environ if environ is None else environ
    model = (environ.get("TRANSFER_MODEL") or "").strip()
    if model and model not in TRANSFER_MODELS:
        raise InvalidInput(
            f"TRANSFER_MODEL={model!r}: expected one of {', '.join(TRANSFER_MODELS)} (default {DEFAULT_TRANSFER_MODEL})"
        )
    if stage == "cosmos3-transfer":
        if model and TRANSFER_MODELS[model] != stage:
            raise InvalidInput(
                f"`launch cosmos3-transfer` runs Cosmos 3 (Nano): TRANSFER_MODEL={model} is `launch transfer`"
            )
        out = stage
    elif stage == "transfer":
        out = TRANSFER_MODELS[model or DEFAULT_TRANSFER_MODEL]
    else:
        raise InvalidInput(f"TRANSFER_MODEL selects the stage of `launch transfer`, not {stage}")
    if out == "cosmos3-transfer":
        bad = [f"{k} ({why})" for k, why in TRANSFER25_ONLY.items() if environ.get(k)]
        if environ.get("BACKEND", "ec2") not in ("", "ec2"):
            bad.append(
                f"BACKEND={environ['BACKEND']} (Cosmos 3 runs on EC2 only: the Batch GPU queue is L40S 48 GB, "
                "Nano transfer needs 64 GiB)"
            )
        if bad:
            raise InvalidInput(
                "TRANSFER_MODEL=cosmos3 does not take the options of Cosmos (Transfer 2.5): " + "; ".join(bad)
            )
    return out


def _cosmos3_presets(stage: str, value: str) -> str:
    """Normalises the Cosmos 3 PRESET ('a, b,a' -> 'a,b', as scripts/cosmos3/plan.py)."""
    names = _uniq([p.strip() for p in value.split(",")])
    if not names or any(not re.fullmatch(r"[a-z0-9_]{1,64}", n) for n in names):
        raise InvalidInput(f"{stage}: PRESET names {value!r} ({PRESET_DIRS[stage]}<name>.json)")
    if len(names) > COSMOS3_MAX_PRESETS:
        raise InvalidInput(f"{stage}: up to {COSMOS3_MAX_PRESETS} presets on one instance")
    return ",".join(names)


WSM_CONTROLS = re.compile(r"controls/wsm3/?")
COSMOS3_POINTS = re.compile(r"outputs/[a-z0-9_]{1,64}/[A-Za-z0-9_-]+_points/?")


def wsm_control_run(uri: str, bucket: str) -> str | None:
    """The run ID if MV_CONTROL_S3 is the controls/wsm3/ of a cosmos3-wsm run. Transfer 2.5 multiview is trained on
    WSM V3, so wsm4/ is refused (docs/design/cosmos3.md D6)."""
    got = run_in(uri, "cosmos3", WSM_CONTROLS, bucket)
    return got[0] if got else None


def wsm_control_errors(params: dict[str, str], run) -> list[str]:
    """Whether MV_CONTROL_S3 can use the controls/wsm3/ of a cosmos3-wsm run. run: its run.json, or None.
    NCORE_START_S is the start of the time base, which the runner compares itself (run_transfer.sh)."""
    if not isinstance(run, dict):
        return [
            "no readable run.json of that cosmos3-wsm run (MV_CONTROL_S3 must be a finished cosmos3-wsm WSM_V3=1 run)"
        ]
    p = run.get("params") if isinstance(run.get("params"), dict) else {}
    err = []
    if run.get("status") != "SUCCEEDED":
        err.append(f"the cosmos3-wsm run is {run.get('status')!r}, not SUCCEEDED")
    if p.get("mode") != "wsm" or str(p.get("wsm_v3")) != "1":
        err.append("the run has no WSM V3 controls (`launch cosmos3-wsm --wsm-v3`)")
    if params.get("NCORE_S3"):
        err.append("WSM controls are rendered from a PhysicalAI-AV clip: use CLIP_ID, not NCORE_S3")
    elif p.get("clip_id") != params.get("CLIP_ID"):
        err.append(f"the controls are of clip {p.get('clip_id')}, this run reads {params.get('CLIP_ID')}")
    if str(p.get("ncore_start_s")) != params.get("NCORE_START_S", "0"):
        err.append(
            f"the controls start at NCORE_START_S={p.get('ncore_start_s')}, this run at "
            f"{params.get('NCORE_START_S', '0')}"
        )
    have = str(p.get("views") or "").split(",")
    missing = [v for v in (params.get("MV_VIEWS") or ",".join(MV_VIEWS)).split(",") if v not in have]
    if missing:
        err.append(f"the run has no controls for MV_VIEWS {missing} (it rendered {','.join(v for v in have if v)})")
    frames = round(mv_seconds(int(params.get("MV_CHUNKS", MV_DEFAULT_CHUNKS))) * 30)
    if frames > WSM_FRAMES:
        err.append(
            f"MV_CHUNKS={params.get('MV_CHUNKS', MV_DEFAULT_CHUNKS)} needs {frames} frames at 30 fps; the controls "
            f"have {WSM_FRAMES}"
        )
    return err


def cosmos3_points_run(uri: str, bucket: str) -> str | None:
    """The run ID if POINTS_S3 is the outputs/<preset>/<name>_points/ of a cosmos3-auto run (as bin/run-gpu.sh)."""
    got = run_in(uri, "cosmos3", COSMOS3_POINTS, bucket)
    return got[0] if got else None


# The RDS-HQ clip names of scripts/cosmos3/scenario_rds_hq.py and sequence_rds_hq.py
SCENARIO_CLIP = re.compile(r"scenario-[A-Za-z0-9_-]{1,64}-[0-9a-f]{12}")
SEQUENCE_CLIP = re.compile(r"sequence-[A-Za-z0-9_-]{1,64}-[0-9a-f]{12}")


def wsm_run_errors(run, params: dict[str, str] | None = None) -> list[str]:
    """Whether WSM_RUN is a successful cosmos3-wsm run (as scripts/cosmos3/plan.py). run: its run.json, or None.
    With params, CAPTIONS_S3 is needed unless the run is of a scenario, whose text gives the default captions."""
    if not isinstance(run, dict):
        return ["no readable run.json of that run (WSM_RUN must be a finished cosmos3-wsm run)"]
    p = run.get("params") if isinstance(run.get("params"), dict) else {}
    err = []
    if run.get("status") != "SUCCEEDED":
        err.append(f"the run is {run.get('status')!r}, not SUCCEEDED")
    if p.get("mode") != "wsm":
        err.append(f"the run is mode {p.get('mode')!r}, not a cosmos3-wsm run")
    if not p.get("views") or any(v not in MV_VIEWS for v in str(p["views"]).split(",")):
        err.append(f"the run names no known views ({p.get('views')!r})")
    scenario, sequence = p.get("scenario_run"), p.get("sequence_clip")
    if scenario:
        if not RUN_ID_RE.fullmatch(str(scenario)) or not SCENARIO_CLIP.fullmatch(str(p.get("scenario_clip") or "")):
            err.append("the run names no scenario preview run and RDS-HQ clip")
    elif sequence:
        if not SEQUENCE_CLIP.fullmatch(str(sequence)):
            err.append("the run names no RDS-HQ clip of its sequence")
    elif not _CLIP_UUID.fullmatch(str(p.get("clip_id") or "")):
        err.append("the run names no PhysicalAI-AV clip, scenario or sequence")
    if params is not None and not scenario and not params.get("CAPTIONS_S3"):
        what = "a sequence of your own" if sequence else "a PhysicalAI-AV clip"
        err.append(f"CAPTIONS_S3 is needed: the WSM run is of {what} (only a scenario's run has its text)")
    return err


def transfer_auto_run_errors(auto, wsm) -> list[str]:
    """Whether TRANSFER_AUTO_RUN is a successful cosmos3-auto run of a route b scenario whose WSM run renders the same
    scenario. auto, wsm: their run.json, or None."""
    if not isinstance(auto, dict):
        return ["no readable run.json of that run (TRANSFER_AUTO_RUN must be a finished cosmos3-auto run)"]
    p = auto.get("params") if isinstance(auto.get("params"), dict) else {}
    err = [] if auto.get("status") == "SUCCEEDED" else [f"the run is {auto.get('status')!r}, not SUCCEEDED"]
    if p.get("mode") != "auto":
        err.append(f"the run is mode {p.get('mode')!r}, not a cosmos3-auto run")
    if not (
        RUN_ID_RE.fullmatch(str(p.get("scenario_run") or ""))
        and SCENARIO_CLIP.fullmatch(str(p.get("scenario_clip") or ""))
    ):
        err.append(
            "the run has no scenario (a Cosmos 3 (Nano Transfer-Auto) run of a PhysicalAI-AV clip): the scene comes "
            "from a route b run only (pai scenario preview, then launch cosmos3-wsm and cosmos3-auto with its "
            "SCENARIO_RUN)"
        )
    if "front_wide" not in str(p.get("views") or "").split(","):
        err.append(f"the run has no front_wide view (views {p.get('views')!r}): the scene's camera is its video")
    if not [x for x in str(p.get("presets") or "").split(",") if x]:
        err.append("the run names no preset")
    if not RUN_ID_RE.fullmatch(str(p.get("wsm_run") or "")):
        return err + ["the run names no WSM run (wsm_run)"]
    err += [f"its WSM run {p['wsm_run']}: {e}" for e in wsm_run_errors(wsm)]
    q = wsm.get("params") if isinstance(wsm, dict) and isinstance(wsm.get("params"), dict) else {}
    if not err and (q.get("scenario_run"), q.get("scenario_clip")) != (p.get("scenario_run"), p.get("scenario_clip")):
        err.append(
            f"its WSM run {p['wsm_run']} renders scenario {q.get('scenario_run')} ({q.get('scenario_clip')}), not "
            f"{p.get('scenario_run')} ({p.get('scenario_clip')})"
        )
    return err


TRANSFER_AUTO_CAMERA = "camera_front_wide_120fov"
# The RDS-HQ members that give the scene's camera (scripts/route_b_scene.py)
TRANSFER_AUTO_RDS_HQ = ("ftheta_intrinsic", "pose", "vehicle_pose")


def transfer_auto_run_files(run_id: str, auto: dict) -> list[tuple[str, str, str]]:
    """The (folder family, run ID, file) from which route_b_scene builds the scene.
    Call it only after transfer_auto_run_errors passes."""
    p = auto["params"]
    clip, wsm, scn = p["scenario_clip"], p["wsm_run"], p["scenario_run"]
    preset = next(x for x in str(p["presets"]).split(",") if x)
    return [
        ("cosmos3", run_id, "summary.json"),
        ("cosmos3", run_id, f"outputs/{preset}/{clip}_{preset}_{TRANSFER_AUTO_CAMERA}.mp4"),
        ("cosmos3", wsm, "timeline.json"),
        *(("cosmos3", wsm, f"rds-hq/{d}/{clip}.tar") for d in TRANSFER_AUTO_RDS_HQ),
        *(("scenario", scn, f) for f in ("input/scenario.json", "input/map.xodr", "preview/tracks.json")),
    ]


# The files of a SCENARIO_RUN that each stage reads. Transfer also reads the depth and seg videos unless
# SCENARIO_CONTROL=preset (docs/scenario-builder.md)
SCENARIO_RUN_FILES: dict[str, tuple[str, ...]] = {
    "transfer": ("input/scenario.json", "preview/front.mp4"),
    "cosmos3-wsm": ("input/scenario.json", "input/map.xodr", "preview/tracks.json", "preview/verdict.json"),
}
SCENARIO_CONTROL_FILES = ("preview/front_depth.mp4", "preview/front_seg.mp4")


def scenario_run_files(stage: str, params: dict[str, str]) -> tuple[str, ...]:
    """The files of SCENARIO_RUN that the stage reads (empty without SCENARIO_RUN)."""
    if not params.get("SCENARIO_RUN") or stage not in SCENARIO_RUN_FILES:
        return ()
    extra = SCENARIO_CONTROL_FILES if stage == "transfer" and params.get("SCENARIO_CONTROL") != "preset" else ()
    return SCENARIO_RUN_FILES[stage] + extra


def scenario_run_errors(stage: str, run, verdict=None) -> list[str]:
    """Whether SCENARIO_RUN can feed the stage: a finished preview whose videos show no crash, and for cosmos3-wsm a
    kept one (scenario_rds_hq.py refuses the rest after a GPU start). run, verdict: its run.json and
    preview/verdict.json, or None."""
    if not isinstance(run, dict):
        return ["no readable run.json of that run (SCENARIO_RUN must be a finished pai scenario preview run)"]
    err = [] if run.get("status") == "SUCCEEDED" else [f"the preview run is {run.get('status')!r}, not SUCCEEDED"]
    shown = verdict.get("shown") if isinstance(verdict, dict) else None
    if not isinstance(verdict, dict):
        err.append("no readable preview/verdict.json of that run")
    elif not isinstance(shown, dict):
        err.append(
            "preview/verdict.json has no shown block (a preview made before the videos' Ego brakes): preview it again"
        )
    elif shown.get("collision") is not None:
        err.append(
            f"preview/verdict.json shown.collision {shown['collision']!r}: the Ego of the videos still meets it, and no "
            "clip shows a crash (change the spec and preview it again)"
        )
    if stage == "cosmos3-wsm" and not (isinstance(verdict, dict) and verdict.get("keep") is True):
        label = verdict.get("label") if isinstance(verdict, dict) else None
        err.append(f"preview/verdict.json: label {label!r}, keep false: route b renders a kept preview only")
    return err


def negative_prompt_size_errors(size) -> list[str]:
    """The size rule of NEGATIVE_PROMPT_S3 (its HeadObject ContentLength), as bin/run-gpu.sh."""
    if isinstance(size, bool) or not isinstance(size, int):
        return ["NEGATIVE_PROMPT_S3: no object size from HeadObject"]
    if not 1 <= size <= NEGATIVE_PROMPT_MAX_BYTES:
        return [f"NEGATIVE_PROMPT_S3 is {size} bytes: one UTF-8 text of 1 to {NEGATIVE_PROMPT_MAX_BYTES} bytes"]
    return []


def check_locations(stage: str, params: dict[str, str], bucket: str, lake_bucket: str = "") -> None:
    """Whether the S3 inputs are where the GPU roles can read them (the rule of run-gpu.sh)."""
    for k, prefix in S3_PREFIX.items():
        v = params.get(k)
        prefixes = (prefix,) if isinstance(prefix, str) else prefix
        if v and not any(v.startswith(f"s3://{bucket}/{x}") for x in prefixes):
            raise InvalidInput(f"{k} must be under " + " or ".join(f"s3://{bucket}/{x}" for x in prefixes))
    if stage == "autolabel-train" and params.get("DATASET_S3", "").startswith(f"s3://{bucket}/ncore/"):
        # Training reads a train/ and eval/ tree from datasets/: one exported NCore run is no such tree
        raise InvalidInput(
            f"DATASET_S3 of autolabel-train must be under s3://{bucket}/datasets/ (<dir>/train/ and <dir>/eval/)"
        )
    smap = params.get("SCENE_MAP", "")
    # Cosmos3InstanceRole reads datasets/ only of these (stacks/cosmos3_stack.py)
    if stage == "cosmos3-wsm" and smap and not (smap.startswith(f"s3://{bucket}/datasets/") and smap.endswith(".xodr")):
        raise InvalidInput(f"SCENE_MAP of cosmos3-wsm must be a .xodr file under s3://{bucket}/datasets/")
    if smap.startswith(f"s3://{bucket}/maps/") and not re.fullmatch(
        f"s3://{re.escape(bucket)}/{LAYOUT.MAP_XODR_KEY}", smap
    ):
        raise InvalidInput(
            f"SCENE_MAP under maps/ must be the map.xodr of a dataset import: s3://{bucket}/maps/"
            "source=<source>/drive_id=<drive>/run_id=<run>/map.xodr"
        )
    mv = params.get("MV_CONTROL_S3", "")
    if mv.startswith(f"s3://{bucket}/runs/") and not wsm_control_run(mv, bucket):
        raise InvalidInput(
            f"MV_CONTROL_S3 under runs/ must be the WSM V3 controls of a cosmos3-wsm run with WSM_V3=1: "
            f"s3://{bucket}/<its run folder>controls/wsm3/ (Cosmos (Transfer 2.5) was trained on WSM V3)"
        )
    pts = params.get("POINTS_S3", "")
    if pts.startswith(f"s3://{bucket}/runs/") and not cosmos3_points_run(pts, bucket):
        raise InvalidInput(
            f"POINTS_S3 under runs/ must be the LiDAR points of a cosmos3-auto run: "
            f"s3://{bucket}/<its run folder>outputs/<preset>/<name>_points/"
        )
    for c in params.get("CLIPS", "").split():
        if stage in ("cosmos3", "cosmos3-transfer"):  # Cosmos3InstanceRole reads no data lake
            if not any(c.startswith(f"s3://{bucket}/{p}") for p in COSMOS3_CLIP_PREFIXES):
                raise InvalidInput(
                    f"{c} must be under " + " or ".join(f"s3://{bucket}/{p}" for p in COSMOS3_CLIP_PREFIXES)
                )
        elif not (c.startswith(f"s3://{bucket}/") or (lake_bucket and c.startswith(f"s3://{lake_bucket}/clips/"))):
            raise InvalidInput(
                f"{c} must be in s3://{bucket}/" + (f" or s3://{lake_bucket}/clips/" if lake_bucket else "")
            )
    cb = params.get("CLIPS_BUCKET")
    if cb and cb != lake_bucket:
        raise InvalidInput("CLIPS_BUCKET must be the data lake bucket of [storage] data_lake_read = true")
    # The data lake read access covers clips/* only (base_stack.grant_data_lake_clips_read)
    if cb and not params.get("CLIPS_PREFIX", "").startswith("clips/"):
        raise InvalidInput("CLIPS_BUCKET (LAKE=1) reads the data lake clips/ only: CLIPS_PREFIX must be under clips/")


def instance_types(stage: str, params: dict[str, str], requested: list[str] | None = None) -> list[str]:
    """The instance types to try, in order: the stage's tested types, or the requested ones. A requested type is one
    of the stage or a GPU type that the runner AMI can run. sim-auto with ATTENTION=flash4 refuses a request that names
    only RTX PRO 6000 types."""
    spec = STAGES[stage]
    sim = params.get("RENDERER") == "sim-auto"
    if spec["types"] is not None:
        default = spec["types"]
    elif sim and params.get("ATTENTION") == "flash4":  # the GPUs of the released config only (D37)
        default = SIM_AUTO_FLASH4_TYPES
    elif params.get("RENDERER") in WORLD_MODEL_RENDERERS:  # Alpamayo (1.5) gets its own GPU
        alpamayo = not params.get("DRIVER_PLUGIN") and (params.get("DRIVER") or OMNIDREAMS_DRIVER) == (
            OMNIDREAMS_OWN_GPU_DRIVER
        )
        default = OMNIDREAMS_ALPAMAYO_TYPES if alpamayo else OMNIDREAMS_TYPES
        if sim:  # then the Hopper and datacenter Blackwell types (D37)
            default = default + SIM_AUTO_FLASH4_TYPES
    elif params.get("DRIVER_PLUGIN"):
        default = PLUGIN_DRIVER_TYPES
    else:
        default = DRIVER_TYPES[params.get("DRIVER", "vavam")]
    if not requested:
        return list(default)
    allowed = set(all_instance_types([stage]))

    def ok(t: object) -> bool:
        if not isinstance(t, str):
            return False
        if t in allowed:
            return True
        gpu = any(fnmatch.fnmatchcase(t, p) for p in EXPLICIT_TYPE_PATTERNS)
        excluded = any(fnmatch.fnmatchcase(t, p) for p in EXPLICIT_TYPE_EXCLUDED)
        return bool(INSTANCE_TYPE_RE.fullmatch(t)) and gpu and not excluded

    bad = [t for t in requested if not ok(t)]
    if bad:
        raise InvalidInput(
            f"{stage}: instance types {bad} are not allowed (IAM allows the stage's types {sorted(allowed)} and the GPU "
            f"types {', '.join(EXPLICIT_TYPE_PATTERNS)}, by name; the runner AMI (x86_64, NVIDIA) cannot run "
            f"{', '.join(EXPLICIT_TYPE_EXCLUDED)})"
        )
    out = _uniq(list(requested))
    if len(out) > MAX_EXPLICIT_TYPES:
        raise InvalidInput(f"{stage}: {len(out)} instance types, at most {MAX_EXPLICIT_TYPES}")
    if sim and all(sim_auto_attention(params.get("ATTENTION"), t) is None for t in out):
        raise InvalidInput(
            f"{stage}: ATTENTION=flash4 runs on compute capability {', '.join(SIM_AUTO_FLASH4_CAPS)} only, not on "
            f"{' '.join(out)} (RTX PRO 6000, 12.0): give ATTENTION=auto or flex, or TYPES of "
            f"{' '.join(SIM_AUTO_FLASH4_TYPES)}"
        )
    return out


# --- Capacity reservations -------------------------------------------------------------------------------------------
# RESERVATION (--reservation, [global] gpu_reservation of pai.toml): the run starts on EC2 in the operator's capacity
# reservation, on its type and AZ only, with no wait for capacity. RESERVATION_NONE overrides the pai.toml setting.
RESERVATION_RE = re.compile(r"cr-[0-9a-f]{8,17}")
RESERVATION_NONE = "none"
RESERVATION_PLATFORM = "Linux/UNIX"  # the runner AMIs (x86_64 DLAMI)
# EC2 terminates the instances of a Capacity Block this many minutes before its end
CAPACITY_BLOCK_END_MIN = 30
# The runners start only in a reservation with the deployment's Project tag (orchestration_stack.py RunInReservations)
RESERVATION_TAG = "Project"
RESERVATION_OUTSIDE = (
    f"To run without it (Spot, then On-Demand, in every AZ of the deployment), give --reservation {RESERVATION_NONE}. "
    "WARNING: an unused reservation still bills (an On-Demand Capacity Reservation while it is active, a Capacity "
    "Block is paid in advance)"
)


def reservation_id(value) -> str:
    """The cr- ID of a RESERVATION value, or "" for none. InvalidInput for another value."""
    if value in (None, "", RESERVATION_NONE):
        return ""
    if isinstance(value, str) and RESERVATION_RE.fullmatch(value):
        return value
    raise InvalidInput(f"RESERVATION must be a capacity reservation ID (cr-…) or {RESERVATION_NONE}, not {value!r}")


def reservation_request(stage: str, backend: str, value, types) -> str:
    """The checked RESERVATION of a start: ec2 only, and no TYPES because the reservation sets the type."""
    rid = reservation_id(value)
    if rid and backend != "ec2":
        raise InvalidInput(f"{stage}: RESERVATION runs on backend ec2 only, not {backend}")
    if rid and types:
        raise InvalidInput(f"{stage}: RESERVATION sets the instance type (the reservation's): give no TYPES")
    return rid


def _utc(value) -> datetime | None:
    """A date of DescribeCapacityReservations: a datetime (boto3) or an ISO 8601 string (the AWS CLI)."""
    if value in (None, ""):
        return None
    t = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _when(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def reservation_launch(
    stage: str, params: dict, cr: dict, azs, wait_min: int, project: str, now: datetime | None = None
) -> dict:
    """How a run starts in the capacity reservation cr (an item of DescribeCapacityReservations). wait_min: the
    longest that its instance runs. InvalidInput when the reservation cannot take the run."""
    rid, t, az = cr.get("CapacityReservationId", "?"), cr.get("InstanceType", ""), cr.get("AvailabilityZone", "")
    block = cr.get("ReservationType") == "capacity-block"
    kind = "Capacity Block" if block else "On-Demand Capacity Reservation"
    now = now or datetime.now(timezone.utc)
    end = _utc(cr.get("EndDate")) if block or cr.get("EndDateType") == "limited" else None
    stop = end - timedelta(minutes=CAPACITY_BLOCK_END_MIN) if end and block else end

    def no(why: str) -> None:  # raises
        raise InvalidInput(
            f"{stage}: reservation {rid} ({kind}, {t} in {az}) {why}: nothing started. {RESERVATION_OUTSIDE}"
        )

    state = cr.get("State", "")
    if state == "scheduled":
        start = _utc(cr.get("StartDate"))
        no(f"is scheduled: it starts at {_when(start)}" if start else "is scheduled: it has not started")
    if state != "active":
        no(f"is {state or 'in no known state'}, not active")
    if {"Key": RESERVATION_TAG, "Value": project} not in (cr.get("Tags") or []):
        no(
            f"has no tag {RESERVATION_TAG}={project}: the runners start only in a reservation that is tagged for this "
            f"deployment (aws ec2 create-tags --resources {rid} --tags Key={RESERVATION_TAG},Value={project})"
        )
    if cr.get("InstancePlatform") != RESERVATION_PLATFORM:
        no(f"is for {cr.get('InstancePlatform')}, the runner AMI is {RESERVATION_PLATFORM}")
    if cr.get("Tenancy", "default") != "default":
        no(f"has tenancy {cr.get('Tenancy')}, the launch templates use default")
    try:
        instance_types(stage, params, [t])
        tested = instance_types(stage, params)
    except (InvalidInput, KeyError) as e:
        no(f"is for a type that the stage does not run ({e})")
    if az not in set(azs):
        no(f"is in an AZ without a private subnet of the deployment ({', '.join(sorted(set(azs))) or 'none'})")
    free, total = int(cr.get("AvailableInstanceCount") or 0), int(cr.get("TotalInstanceCount") or 0)
    if free < 1:
        no(f"is full: {total} of {total} instances run in it")
    if block and stop and now >= stop:
        no(f"ends at {_when(end)}: EC2 terminates its instances from {_when(stop)}")
    market = "capacity-block" if block else "on-demand"
    lines = [
        f"reservation {rid}: {kind}, {t} in {az}, {free} of {total} free, "
        f"ends {_when(end) if end else 'when cancelled'}; no Spot, no other type or AZ"
    ]
    warnings = []
    if t not in tested:
        warnings.append(
            f"{t} is not a tested type of {stage} ({' '.join(tested)}): a test run, which can bill and fail"
        )
    if stop and now + timedelta(minutes=wait_min) > stop:
        if block:
            warnings.append(
                f"the Capacity Block ends at {_when(end)}: EC2 terminates its instances from {_when(stop)}, before the "
                f"run's limit ({wait_min} min from its start): the run can stop before its end"
            )
        else:
            warnings.append(
                f"the reservation ends at {_when(end)}, before the run's limit ({wait_min} min from its start): then "
                "the instance runs on, billed as On-Demand"
            )
    return {"type": t, "az": az, "market": market, "lines": lines, "warnings": warnings}


# --- Billing guards ---------------------------------------------------------------------------------------------------
# A deployment can set each stage's guard ([stages.<stage>] guard_min of pai.toml). A longer guard is a higher cost
# bound on a stuck run
GUARD_MIN_RANGE = (30, 1440)
# The completion wait, after which the instance is terminated, is this much longer than the guard
WAIT_MARGIN_MIN = 10
# The one sample whose guard is the default of transfer and transfer-mv. transfer_guard adds the rest
_ONE_SAMPLE = {
    "transfer": {"CLIPS": "s3://b/clips/x.mp4", "PRESET": "p"},
    "transfer-mv": {"PRESET": "p", "MV_CHUNKS": "1"},
}
# These runners compute their own guard (run_cosmos3.sh). GUARD_EXTRA_MIN gives them the deployment's change
GUARD_EXTRA_STAGES = ("cosmos3", "cosmos3-auto", "cosmos3-caption", "cosmos3-transfer")
# The Batch job keys that the launcher computes from the guard, as the EC2 user data gives them
BATCH_GUARD_ENV: dict[str, tuple[str, ...]] = {"transfer": ("GUARD_MIN", "INFER_MIN")}
# A process gets the effective settings, or the one line of what is wrong in pai.toml (stacks/config.py)
CONTEXT_ENV, ERROR_ENV = "PAI_CONTEXT_JSON", "PAI_CONFIG_ERROR"


def guard_key(stage: str) -> str:
    """The context key of a stage's guard, for example transferMvGuardMin."""
    head, *rest = stage.split("-")
    return head + "".join(w.capitalize() for w in rest) + "GuardMin"


def transfer_chunks(seconds: int) -> int:
    """The Transfer 2.5 chunks of a single-view input (a chunk starts on the last frame of the one before)."""
    frames = seconds * TRANSFER_FPS + 1
    return 1 if frames <= TRANSFER_CHUNK else 1 + -(-(frames - TRANSFER_CHUNK) // (TRANSFER_CHUNK - 1))


def transfer_length_min(seconds: int) -> int:
    """The guard minutes that a single-view input adds to each sample past TRANSFER_SECONDS (a copy of length_min of
    scripts/transfer_ncore/ncore_plan.py)."""
    return TRANSFER_MIN_PER_CHUNK * max(0, transfer_chunks(seconds) - transfer_chunks(TRANSFER_SECONDS))


def _transfer_formula(params: dict[str, str], stage: str) -> dict[str, int]:
    """The default budget of transfer and transfer-mv in minutes (as run-gpu.sh). The quality gate counts even with
    QUALITY_GATE=0, because the guard is an upper limit."""
    npre = len(params["PRESET"].split(","))
    if stage == "transfer-mv":
        infer = MV_LOAD_MIN + npre * int(params.get("MV_CHUNKS", MV_DEFAULT_CHUNKS)) * MV_MIN_PER_CHUNK
        guard = infer + 70 + MV_PREP_MIN
    else:
        ncore = params.get("INPUT") == "ncore"
        nclip = 1 if ncore or params.get("SCENARIO_RUN") else len(params["CLIPS"].split())
        nsamp = nclip * npre
        seconds = params.get("NCORE_SECONDS" if ncore else "CLIPS_SECONDS") or TRANSFER_SECONDS
        length = 0 if params.get("SCENARIO_RUN") else transfer_length_min(int(seconds))
        infer = 100 + (nsamp - 1) * 20 + (npre - 1) * 10 + length * nsamp
        guard = infer + 70 + (NCORE_PREP_MIN if ncore else 0) + QG_MIN + QG_MIN_PER_VIDEO * nsamp
        guard += NCORE_OUT_MIN_PER_VIDEO * nsamp if params.get("NCORE_OUT") == "1" else 0
    return {"INFER_MIN": infer, "GUARD_MIN": guard}


def default_guard(stage: str) -> int:
    """The default guard of a stage in minutes, the user data's shutdown -h +N."""
    if stage in _ONE_SAMPLE:
        return _transfer_formula(_ONE_SAMPLE[stage], stage)["GUARD_MIN"] + 10
    return STAGES[stage]["ud_guard_min"]


def guard_range(stage: str) -> tuple[int, int]:
    """The guards that a deployment can set (minutes). Transfer moves only its inference time, so its guard keeps the
    setup and 10 minutes of inference of one sample. The rollout judge keeps JUDGE_SETUP_MIN, the time for judge.py
    and the text guardrail."""
    lo, hi = GUARD_MIN_RANGE
    if stage in _ONE_SAMPLE:
        lo = max(lo, default_guard(stage) - (_transfer_formula(_ONE_SAMPLE[stage], stage)["INFER_MIN"] - 10))
    if stage == "rollout-judge":
        lo = max(lo, JUDGE_SETUP_MIN)
    return lo, hi


def _context(environ=None) -> dict:
    """The settings that this process got, or {}. InvalidInput with the line of ERROR_ENV."""
    environ = os.environ if environ is None else environ
    if environ.get(ERROR_ENV):
        raise InvalidInput(environ[ERROR_ENV])
    try:
        got = json.loads(environ.get(CONTEXT_ENV) or "{}")
    except ValueError:
        raise InvalidInput(f"{CONTEXT_ENV}: not JSON") from None
    return got if isinstance(got, dict) else {}


def guards(ctx: dict | None = None) -> dict[str, int]:
    """The effective guard of each stage in minutes. ctx None: this process's settings. InvalidInput outside
    guard_range."""
    ctx = _context() if ctx is None else ctx
    out = {}
    for stage in STAGES:
        key, v = guard_key(stage), ctx.get(guard_key(stage))
        if v is None or v == "":
            out[stage] = default_guard(stage)
            continue
        lo, hi = guard_range(stage)
        if (
            isinstance(v, bool)
            or not (isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"[0-9]{1,5}", v)))
            or not lo <= int(v) <= hi
        ):
            raise InvalidInput(f"{key}={v!r} ([stages.{stage}] guard_min): expected {lo} to {hi} minutes")
        out[stage] = int(v)
    return out


def guard_context(g: dict[str, int]) -> dict[str, int]:
    """The context keys of the guards that differ from their default."""
    return {guard_key(s): m for s, m in sorted(g.items()) if m != default_guard(s)}


def transfer_guard(params: dict[str, str], stage: str = "transfer", g: dict[str, int] | None = None) -> dict[str, int]:
    """The billing guard of a transfer or transfer-mv run: the deployment's change of the guard goes to the inference
    time, so every sample count moves by the same minutes."""
    base = _transfer_formula(params, stage)
    extra = (guards() if g is None else g)[stage] - default_guard(stage)
    infer, guard = base["INFER_MIN"] + extra, base["GUARD_MIN"] + extra
    return {
        "INFER_MIN": infer,
        "GUARD_MIN": guard,
        "ud_guard_min": guard + 10,
        "wait_min": guard + 10 + WAIT_MARGIN_MIN,
    }


def max_wait_min(stage: str, g: dict[str, int] | None = None, world_model: bool = True) -> int:
    """The longest completion wait of the stage in minutes, for the state machine timeout. world_model=False: an
    AlpaSim launch that cannot render with a world model."""
    g = guards() if g is None else g
    if stage == "transfer":  # the longest: 1 NCore clip x the most presets, with NCORE_OUT=1
        return transfer_guard(
            {
                "INPUT": "ncore",
                "NCORE_S3": "s3://b/datasets/x/",
                "NCORE_SECONDS": str(NCORE_CLIP_SECONDS),
                "NCORE_OUT": "1",
                "PRESET": ",".join(f"p{i}" for i in range(TRANSFER_MAX_SAMPLES)),
            },
            g=g,
        )["wait_min"]
    if stage == "transfer-mv":
        return transfer_guard(
            {"PRESET": ",".join(f"p{i}" for i in range(MV_MAX_PRESETS)), "MV_CHUNKS": str(MV_MAX_CHUNKS)}, stage, g
        )["wait_min"]
    wait = g[stage] + WAIT_MARGIN_MIN
    if stage == "nurec":
        return wait + 30 + MAX_HARVEST_MIN + NUREC_QUALITY_MIN
    if stage == "alpasim":  # both set-ups can run before the wizard
        return wait + A2E_GUARD_EXTRA_MIN + (max(WORLD_MODEL_GUARD_EXTRA_MIN.values()) if world_model else 0)
    return wait


def guard_minutes(stage: str, params: dict[str, str], g: dict[str, int] | None = None) -> tuple[int, int]:
    """(the user data shutdown -h +N, the completion wait limit) in minutes.
    The Lambda terminates an instance past the wait limit."""
    g = guards() if g is None else g
    if stage in ("transfer", "transfer-mv"):
        tg = transfer_guard(params, stage, g)
        return tg["ud_guard_min"], tg["wait_min"]
    ud = g[stage]
    wait = ud + WAIT_MARGIN_MIN
    if stage == "nurec":  # the runner extends its guard by the same formula
        extra = (
            30 * int(params.get("INSTANT_NUREC", "0"))
            + NUREC_QUALITY_MIN
            + int(params.get("HARVEST", "0")) * int(params.get("HARVEST_TIMEOUT", DEFAULT_HARVEST_TIMEOUT).rstrip("m"))
        )
        wait += extra
    if stage == "alpasim" and params.get("DRIVER") in PREPARED_DRIVERS:  # the same
        wait += A2E_GUARD_EXTRA_MIN
    if stage == "alpasim":  # the same
        wait += WORLD_MODEL_GUARD_EXTRA_MIN.get(params.get("RENDERER", ""), 0)
    return ud, wait


def batch_timeout_min(stage: str, g: dict[str, int] | None = None) -> int:
    """The timeout of the stage's Batch job definition in minutes: its completion wait, as on EC2. Batch takes none
    of the options that extend a guard. A Transfer job gets its own (validate_for timeout_s)."""
    return guard_minutes(stage, {}, g)[1]


# The NVMe instance-store step after the billing guard. bin/lib/launch.sh and stacks/launch_template.py use it too. The
# Lambda asset is this directory
INSTANCE_STORE_SH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "instance_store.sh")
# Bytes before base64: RunInstances refuses more
USER_DATA_MAX_BYTES = 16384
# The ECS RunTask limit of the container overrides, in characters of JSON
BATCH_ENV_MAX_CHARS = 8192
# The run's request (docs/orchestration.md):
# run_manifest.py hashes it into the identity of run.json. No stage's env allowlist has it, so a StartExecution caller
# cannot set it.
REQUEST_ENV = "RUN_REQUEST"
# A longer value is recorded as sha256:<hex>, so that the request still fits the user data and Batch limits
REQUEST_VALUE_MAX = 256


def request(stage: str, params: dict[str, str]) -> str:
    """The value of REQUEST_ENV: {"stage", "params"} as compact JSON, with the checked values and the stage's
    fixed_env."""

    def short(v: str) -> str:
        return v if len(v) <= REQUEST_VALUE_MAX else "sha256:" + hashlib.sha256(v.encode("utf-8")).hexdigest()

    return json.dumps(
        {
            "stage": stage,
            "params": {k: short(str(v)) for k, v in {**params, **STAGES[stage].get("fixed_env", {})}.items()},
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


# --- Harness candidates (HARNESS): a version canary of one component of the operator's Flywheel Spec -----------------
# The candidate.json of a flywheel-candidate run holds a component's pin values, and its registry/ record holds its
# state. A run with
# HARNESS gets those values as the runner's own overrides, and nothing else: HARNESS_PINS is the allowlist, pin name ->
# (stage, runner variable, value form). Each value is a full commit or a patch list, no branch or tag.
HARNESS_STAGE, HARNESS_FILE = "flywheel-candidate", "candidate.json"
_HEX40 = r"[0-9a-f]{40}"
_PATCH = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.patch"
HARNESS_PINS: dict[str, tuple[str, str, str]] = {
    # These override pins.env. A new file of code/scripts/patches/ comes with a deploy. No PIN_ name
    # here: PhysicalAiAutoIngest ships this file, and stacks/pins.py uses() counts a written name as a read
    "ALPASIM_REF": ("alpasim", "ALPASIM_REF", _HEX40),
    "ALPASIM_PATCHES_BASE": ("alpasim", "ALPASIM_PATCHES_BASE", _HEX40),
    "ALPASIM_PATCHES": ("alpasim", "ALPASIM_PATCH_LIST", rf"(?:{_PATCH}(?: {_PATCH}){{0,15}})?"),
}
# The patch of HARMONIZER=1 (scripts/alpasim_patches.sh), for the AlpaSim commit in its name
HARMONIZER_PATCH = "alpasim-0fceec9e-harmonizer.patch"
HARNESS_MAX = 16384  # bytes read of a candidate.json or a registry record
# Not rejected (scripts/flywheel/registry.py STATES)
HARNESS_STATES = ("candidate", "confounded", "approved", "retired")


def harness_doc_key(run_id: str) -> str:
    """The candidate.json of the flywheel-candidate run run_id."""
    return LAYOUT.run_prefix(HARNESS_STAGE, run_id, "artifacts") + HARNESS_FILE


def _harness_doc(run_id: str, doc) -> dict:
    """The checked candidate.json: {component, version_key, overrides: {pin: value}}; InvalidInput otherwise."""
    why = f"HARNESS={run_id}: its {HARNESS_FILE}"
    if not isinstance(doc, dict) or doc.get("v") != 1 or doc.get("run_id") != run_id:
        raise InvalidInput(f"{why} is not the candidate record of that run (pai flywheel candidate create makes one)")
    comp, key, over = doc.get("component"), doc.get("version_key"), doc.get("overrides")
    try:
        LAYOUT.registry_key(comp, key)
    except ValueError as e:
        raise InvalidInput(f"{why}: {e}") from None
    if not isinstance(over, dict) or not over or not all(isinstance(v, str) for v in over.values()):
        raise InvalidInput(f"{why} has no overrides")
    return {"component": comp, "version_key": key, "overrides": dict(over)}


def harness_record_key(run_id: str, doc) -> str:
    """The registry/ record of the candidate's version."""
    d = _harness_doc(run_id, doc)
    return LAYOUT.registry_key(d["component"], d["version_key"])


def harness_env(stage: str, run_id: str, doc, record, harmonizer: str = "") -> dict[str, str]:
    """The {runner variable: value} overrides of a run with HARNESS=run_id. InvalidInput unless the candidate.json and
    the registry record agree, the record is not rejected and each pin is in HARNESS_PINS for this stage. With
    HARMONIZER=1 the AlpaSim must be the commit of HARMONIZER_PATCH, else the runner stops on the GPU instance."""
    d = _harness_doc(run_id, doc)
    comp, key, over = d["component"], d["version_key"], d["overrides"]
    if not isinstance(record, dict) or record.get("component") != comp or record.get("version_key") != key:
        raise InvalidInput(
            f"HARNESS={run_id}: no registry record of {comp} {key[:12]} "
            f"({LAYOUT.registry_key(comp, key)}): only a candidate's record makes it runnable"
        )
    if record.get("state") not in HARNESS_STATES:
        raise InvalidInput(
            f"HARNESS={run_id}: {comp} {key[:12]} is {record.get('state')} in the registry: a rejected "
            "version does not run (a new candidate with --retry says why it is tried again)"
        )
    pins = record.get("pins")
    if not isinstance(pins, list) or not all(isinstance(x, str) for x in pins) or sorted(pins) != sorted(over):
        raise InvalidInput(
            f"HARNESS={run_id}: its overrides ({', '.join(sorted(over))}) are not the pins of {comp} "
            f"({', '.join(map(str, pins)) if isinstance(pins, list) else '-'})"
        )
    canonical = json.dumps({"pins": over}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != key:
        raise InvalidInput(f"HARNESS={run_id}: its overrides do not give the version {key[:12]} of its record")
    out = {}
    for pin, value in sorted(over.items()):
        if pin not in HARNESS_PINS:
            raise InvalidInput(
                f"HARNESS={run_id}: no run can override {pin} (stages.py HARNESS_PINS): a change of it needs a deploy"
            )
        where, var, form = HARNESS_PINS[pin]
        if where != stage:
            raise InvalidInput(f"HARNESS={run_id}: {pin} of {comp} is a pin of {where}, not of {stage}")
        if not re.fullmatch(form, value):
            raise InvalidInput(f"HARNESS={run_id}: {pin}={value[:80]!r} is not a pinned value ({form})")
        out[var] = value
    commit = HARMONIZER_PATCH.split("-")[1]
    other = [out[k] for k in ("ALPASIM_REF", "ALPASIM_PATCHES_BASE") if not out.get(k, commit).startswith(commit)]
    if harmonizer == "1" and other:
        raise InvalidInput(
            f"HARNESS={run_id}: HARMONIZER=1 needs {HARMONIZER_PATCH}, which is for AlpaSim {commit}, not "
            f"{other[0][:12]} (docs/alpasim-patches.md): run this candidate without the harmonizer"
        )
    return out


def instance_store_user_data() -> str:
    """The content of instance_store.sh (without the trailing newline)."""
    with open(INSTANCE_STORE_SH, encoding="utf-8") as f:
        return f.read().rstrip("\n")


def user_data(
    stage: str,
    *,
    bucket: str,
    run_id: str,
    params: dict[str, str],
    secret_arn: str = "",
    attempt: int = 1,
    g: dict[str, int] | None = None,
    harness: dict[str, str] | None = None,
) -> str:
    """The user data of bin/run-gpu.sh: billing guard, NVMe instance store, the runner from S3, run detached.

    shlex.quote makes every value one word, so WIZ_EXTRA reaches the runner unchanged. No stage's env allowlist has
    RUN_ID or RUN_ATTEMPT, so a caller cannot set them. InvalidInput above USER_DATA_MAX_BYTES."""
    if not isinstance(run_id, str) or not _SHELL_ID.fullmatch(run_id):
        raise InvalidInput(f"run_id {run_id!r}: expected {_SHELL_ID.pattern}")
    spec = STAGES[stage]
    g = guards() if g is None else g
    ud_guard, _ = guard_minutes(stage, params, g)
    env = {"BUCKET": bucket, "RUN_ID": run_id, "RUN_ATTEMPT": str(int(attempt))}
    if spec["ngc_key"]:
        env["SECRET_ARN"] = secret_arn
    if spec["home"]:
        env["HOME"] = "/root"
    if stage in ("transfer", "transfer-mv"):
        tg = transfer_guard(params, stage, g)
        env.update(GUARD_MIN=str(tg["GUARD_MIN"]), INFER_MIN=str(tg["INFER_MIN"]))
    env.update(params)
    env.update(harness or {})  # HARNESS_PINS variables only: no stage's env allowlist has them
    env.update(spec.get("fixed_env", {}))  # params cannot change them
    # The guard of the user data, from which the runner sets its own (no allowlist of a stage has these keys)
    env["UD_GUARD_MIN"] = str(int(ud_guard))
    if stage in GUARD_EXTRA_STAGES:
        env["GUARD_EXTRA_MIN"] = str(g[stage] - default_guard(stage))
    env[REQUEST_ENV] = request(stage, params)
    runner = spec["runner"]
    args = " ".join(shlex.quote(f"{k}={v}") for k, v in env.items())
    q = shlex.quote
    ud = "\n".join(
        [
            "#!/bin/bash",
            "set -uo pipefail",
            f"shutdown -h +{int(ud_guard)}   # billing guard (the trap of the runner handles a normal exit)",
            instance_store_user_data(),
            "TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')",
            'export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" '
            "http://169.254.169.254/latest/meta-data/placement/region)",
            f"aws s3 cp {q(f's3://{bucket}/code/scripts/{runner}')} /opt/{runner} || {{ shutdown -h +2; exit 1; }}",
            f'setsid nohup env {args} AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/{runner} '
            f"> /var/log/{stage}.launch.log 2>&1 &",
            "",
        ]
    )
    size = len(ud.encode("utf-8"))
    if size > USER_DATA_MAX_BYTES:
        raise InvalidInput(
            f"{stage}: the user data would be {size} bytes, EC2 takes up to {USER_DATA_MAX_BYTES}: shorten "
            "the longest values"
        )
    return ud


def validate_for(stage: str, backend: str, params: dict | None, g: dict[str, int] | None = None) -> dict:
    """The first check of the state machine (every backend): it takes only the env that the backend can pass.
    Returns params, batch (the Batch job's env), timeout_s (of a Transfer Batch job) and wait_min."""
    if stage not in STAGES:
        raise InvalidInput(f"unknown stage {stage!r}")
    if backend not in STAGES[stage]["backends"]:
        raise InvalidInput(f"{stage}: backend {backend!r} not available (one of {STAGES[stage]['backends']})")
    g = guards() if g is None else g
    p = validate_params(stage, params)
    out: dict = {"params": p, "batch": {}, "timeout_s": 0, "wait_min": guard_minutes(stage, p, g)[1]}
    if backend == "batch" and p.get("RENDERER") in WORLD_MODEL_RENDERERS:
        raise InvalidInput(
            f"{stage}: RENDERER={p['RENDERER']} runs on BACKEND=ec2 (the default) only: there the runner keeps the "
            "containers off IMDS"
        )
    if backend in ("batch", "hyperpod"):
        allowed = (BATCH_ENV if backend == "batch" else HYPERPOD_ENV)[stage]
        extra = sorted(set(p) - set(allowed))
        if extra:
            raise InvalidInput(f"{stage}: {extra} not supported on {backend} (use backend ec2, or drop them)")
    if backend == "batch":
        if stage == "alpasim" and p.get("DRIVER", "vavam") not in BATCH_DRIVERS:
            raise InvalidInput(f"alpasim on batch runs {BATCH_DRIVERS} only (g6e.4xlarge queue); use backend ec2")
        out["batch"] = {k: p.get(k, "") for k in BATCH_ENV[stage]}
        if stage == "transfer":  # BATCH_GUARD_ENV
            tg = transfer_guard(p, stage, g)
            out["batch"].update(GUARD_MIN=str(tg["GUARD_MIN"]), INFER_MIN=str(tg["INFER_MIN"]))
            out["timeout_s"] = (tg["GUARD_MIN"] + 15) * 60
        out["batch"][REQUEST_ENV] = request(stage, p)
        # As ECS gets it, with the RUN_ID that the state machine adds
        env = [{"name": k, "value": v} for k, v in {**out["batch"], "RUN_ID": PLAN_RUN_ID}.items()]
        size = len(json.dumps(env, separators=(",", ":"), ensure_ascii=False))
        if size > BATCH_ENV_MAX_CHARS:
            raise InvalidInput(
                f"{stage}: the Batch job environment would be {size} characters, Batch takes up to "
                f"{BATCH_ENV_MAX_CHARS}: shorten the longest values"
            )
    if backend == "hyperpod":
        out["wait_min"] += HYPERPOD_QUEUE_MIN
    return out


# The input keys of the improve loop (stacks/orchestration_stack.py). The plan resolves mine_run or search_run into
# IMPROVE_SCENE_KEYS, and bin/pipeline-run.sh adds IMPROVE_ID_KEYS
IMPROVE_KEYS = (
    "clip_id",
    "dataset_s3",
    "nurec_run",
    "scene_map",
    "cameras",
    "epochs",
    "steps",
    "experiment",
    "baseline_driver",
    "nurec_backend",
    "alpagym_backend",
    "mine_run",
    "search_run",
    "reward",
    "reward_file",
    "reward_file_sha256",
    "alpagym_overrides",
    "init_alpagym_run",
    "cpu_decode",
)
IMPROVE_SCENE_KEYS = ("scene_ids", "nurec_runs", "review_run")
IMPROVE_ID_KEYS = ("run_ids", "label")
# One JSON line of pipeline improve --criteria. handler.validate_improve checks its content
IMPROVE_CRITERIA_KEY = "criteria"
# In order (scripts/run_catalog.py PIPELINE_STEPS)
IMPROVE_CHILDREN = ("nurec", "alpasim_base", "alpagym", "alpasim_trained")
IMPROVE_VERDICT = "verdict"  # the Verdict state's run, with criteria
IMPROVE_ALPAGYM = {
    "reward": "REWARD",
    "reward_file": "REWARD_FILE",
    "reward_file_sha256": "REWARD_FILE_SHA256",
    "alpagym_overrides": "ALPAGYM_OVERRIDES",
    "init_alpagym_run": "INIT_ALPAGYM_RUN",
}
# One launch drives all the loop's scenes, so a failed rollout gets a row with metrics.error, and the verdict measures
# only the scenes that both runs ended (scripts/flywheel/verdict.py)
IMPROVE_ALPASIM_WIZ_EXTRA = "eval.allow_aggregation_with_failed_rollouts=true"
# The child run ID of a check before the IDs exist: a ULID that no run has
PLAN_RUN_ID = "0" * 26


def improve_scenes(a: dict) -> tuple[dict, dict]:
    """(AlpaSim scene env, AlpaGym scene env) of an improve input with given scenes. AlpaSim takes one NuRec scene per
    launch, so it gets the first."""
    if a.get("scene_ids"):
        return {"SCENE_IDS": a["scene_ids"]}, {"SCENE_IDS": a["scene_ids"]}
    if a.get("nurec_runs"):
        return {"NUREC_RUN": a["nurec_runs"].split(",")[0]}, {"NUREC_RUNS": a["nurec_runs"]}
    return {}, {}


def validate_improve(
    inp: dict | None,
    run_ids: dict | None = None,
    *,
    nurec_backends: list[str] | None = None,
    alpagym_backends: list[str] | None = None,
) -> dict:
    """The first check of pai-auto-improve-loop: validate_for of all 4 children, so that an AlpaGym error does not run
    NuRec and the baseline for hours. Returns {child: its validate_for result and run_id}. run_ids None: a check before
    the IDs exist."""
    inp = inp or {}
    if not isinstance(inp, dict):
        raise InvalidInput("improve: input must be an object")
    allowed = (*IMPROVE_KEYS, *IMPROVE_SCENE_KEYS, IMPROVE_CRITERIA_KEY, *IMPROVE_ID_KEYS)
    unknown = sorted(set(inp) - set(allowed))
    if unknown:
        raise InvalidInput(f"improve: unknown key(s) {unknown} (allowed: {list(allowed)})")
    if not isinstance(inp.get(IMPROVE_CRITERIA_KEY) or "", str):
        raise InvalidInput("improve: criteria must be the one-line JSON of `pipeline improve --criteria` (a string)")
    a = {k: inp.get(k) or "" for k in (*IMPROVE_KEYS, *IMPROVE_SCENE_KEYS)}
    for k, v in a.items():
        if not isinstance(v, str):
            raise InvalidInput(f"improve: {k} must be a string")
    for k in ("mine_run", "search_run", "review_run"):
        if a[k] and not RUN_ID_RE.fullmatch(a[k]):
            raise InvalidInput(f"improve: {k} must be a run ID (a lower-case ULID)")
    if sum(1 for k in ("clip_id", "dataset_s3", "nurec_run", "scene_ids", "nurec_runs") if a[k]) > 1:
        raise InvalidInput("improve: set only one of clip_id, dataset_s3, nurec_run, scene_ids, nurec_runs")
    if sum(1 for k in ("mine_run", "search_run") if a[k]) > 1:
        raise InvalidInput("improve: set only one of mine_run, search_run")
    many = bool(a["scene_ids"] or a["nurec_runs"])
    if (a["mine_run"] or a["search_run"]) and not many:
        raise InvalidInput(
            "improve: mine_run / search_run need their scenes (scene_ids or nurec_runs): the plan of "
            "`pipeline improve --mine-run | --search-run` resolves them"
        )
    if a["scene_map"] and not a["nurec_run"]:
        raise InvalidInput(
            "improve: scene_map needs nurec_run (an existing reconstruction; check the map against it with `map check`)"
        )
    if a["init_alpagym_run"] and (a["baseline_driver"] or ALPAGYM_DRIVER) != ALPAGYM_DRIVER:
        raise InvalidInput(f"improve: init_alpagym_run is the baseline's weights too: baseline_driver {ALPAGYM_DRIVER}")
    nb, gb = a["nurec_backend"] or "ec2", a["alpagym_backend"] or "ec2"
    for stage, b, avail in (("nurec", nb, nurec_backends), ("alpagym", gb, alpagym_backends)):
        if avail is not None and b not in avail:
            raise InvalidInput(f"improve: {stage}_backend {b!r} is not deployed (one of {avail})")
    given = bool(a["nurec_run"]) or many
    want = [c for c in IMPROVE_CHILDREN if c != "nurec" or not given]
    want += [IMPROVE_VERDICT] if inp.get(IMPROVE_CRITERIA_KEY) else []
    rid = dict.fromkeys(want, PLAN_RUN_ID) if run_ids is None else run_ids
    if not (
        isinstance(rid, dict)
        and set(rid) == set(want)
        and all(isinstance(v, str) and RUN_ID_RE.fullmatch(v) for v in rid.values())
        and (run_ids is None or len(set(rid.values())) == len(rid))
    ):
        raise InvalidInput(f"improve: run_ids must be one lower-case ULID for each of {want}")

    def child(key: str, stage: str, backend: str, params: dict) -> dict:
        return {**validate_for(stage, backend, params), "run_id": rid[key]}

    out = {}
    if not given:
        out["nurec"] = child(
            "nurec",
            "nurec",
            nb,
            {"CLIP_ID": a["clip_id"], "DATASET_S3": a["dataset_s3"], "CAMERAS": a["cameras"], "EPOCHS": a["epochs"]},
        )
    sim, gym = (
        improve_scenes(a) if many else ({"NUREC_RUN": a["nurec_run"] or rid["nurec"], "SCENE_MAP": a["scene_map"]},) * 2
    )
    base = (
        {"ALPAGYM_RUN": a["init_alpagym_run"], "DRIVER": ALPAGYM_DRIVER}
        if a["init_alpagym_run"]
        else {"DRIVER": a["baseline_driver"] or ALPAGYM_DRIVER}
    )
    # Both AlpaSim runs take CPU_DECODE, so both drive the same way
    wiz = {"WIZ_EXTRA": IMPROVE_ALPASIM_WIZ_EXTRA, **({"CPU_DECODE": a["cpu_decode"]} if a["cpu_decode"] else {})}
    out["alpasim_base"] = child("alpasim_base", "alpasim", "ec2", {**sim, **base, **wiz})
    out["alpagym"] = child(
        "alpagym",
        "alpagym",
        gb,
        {**gym, "STEPS": a["steps"], "EXPERIMENT": a["experiment"], **{e: a[k] for k, e in IMPROVE_ALPAGYM.items()}},
    )
    out["alpasim_trained"] = child(
        "alpasim_trained", "alpasim", "ec2", {**sim, "ALPAGYM_RUN": rid["alpagym"], "DRIVER": ALPAGYM_DRIVER, **wiz}
    )
    return out


# The Map's MaxConcurrency of pai-auto-transfer (0 is no limit). The compute environment runs fewer (maxvCpus 16), so
# more only queues
TRANSFER_MAX_PARALLEL = 8
# pai-auto-alpasim-library: max_parallel stays within the runner Lambda's MAX_RUNNING slots, because a launch that
# waits past the TooManyRunners retries fails unstarted. The Report job takes the last LIBRARY_REPORT_MIN of the
# timeout. LIBRARY_MAX_LAUNCHES keeps the input below the 256 KiB of Step Functions
LIBRARY_KIND = "alpasim-library"
LIBRARY_MAX_PARALLEL = 8
LIBRARY_EXECUTION_HOURS = 72
LIBRARY_REPORT_MIN = 60
LIBRARY_MAX_LAUNCHES = 200
# As scripts/alpasim_batch.py names the copy of the library file
LIBRARY_COPY_RE = re.compile(r"batch\.(yaml|yml|csv|json)")
# The files of the library's Report job. The plan refuses a deployed copy that differs from the checkout's before any
# launch, because that copy expands the library again after the launches
LIBRARY_REPORT_FILES = (
    "scripts/alpasim_batch.py",
    "scripts/alpasim_library.py",
    "scripts/driver_plugin.py",
    "scripts/openscenario.py",
    "scripts/map_check.py",
    "scripts/scene_edit_usdz.py",
    "scripts/recorded_frames.py",
    "scripts/run_catalog.py",
    "scripts/lineage/run_manifest.py",
    "scripts/lineage/sources.py",
    "scripts/flywheel/pairs.py",
    "scripts/flywheel/mini_yaml.py",
    "scripts/flywheel/metric_contract.py",
    "scripts/flywheel/metric_contract.json",
    "scripts/flywheel/rollout_facts.py",
    "scripts/ego_motion.py",
    "stacks/layout.py",
    "stacks/sfn_runner/stages.py",
    "containers/search_tags/tag_schema_v1.json",
)


def files_sha256(root, files) -> str:
    """The digest of the files under root: each path and the sha256 of its bytes, in order."""
    h = hashlib.sha256()
    for rel in files:
        with open(os.path.join(root, rel), "rb") as f:
            h.update(f"{rel}\0{hashlib.sha256(f.read()).hexdigest()}\n".encode())
    return h.hexdigest()


def library_report_sha256(root) -> str:
    return files_sha256(root, LIBRARY_REPORT_FILES)


# The other files of the runner Lambda. Here, so that the plan computes the runner's digest without CDK
RUNNER_EXTRA = (
    "stacks/layout.py",
    "scripts/run_catalog.py",
    "scripts/flywheel/verdict.py",
    "scripts/flywheel/metric_contract.py",
    "scripts/flywheel/metric_contract.json",
    "scripts/lineage/run_manifest.py",
)


def runner_files(root) -> list[str]:
    """The runner Lambda's code under root: stacks/sfn_runner/ (not __init__.py, bytecode or dot files), then
    RUNNER_EXTRA. runner_code() of stacks/orchestration_stack.py copies each to the root of the Lambda's asset."""
    d = os.path.join(root, "stacks", "sfn_runner")
    own = sorted(
        n
        for n in os.listdir(d)
        if os.path.isfile(os.path.join(d, n)) and n != "__init__.py" and not n.endswith(".pyc") and n[0] != "."
    )
    return [f"stacks/sfn_runner/{n}" for n in own] + list(RUNNER_EXTRA)


def runner_sha256(root) -> str:
    """The digest of runner_files(root), which the plan of a start compares with the deployed one, because the
    deployed runner checks each start again with its own rules."""
    return files_sha256(root, runner_files(root))


# The Batch timeout of one scenario preview, a billing guard
SCENARIO_PREVIEW_MIN = 30
# The launcher refuses a deployed copy of these that is not the checkout's
SCENARIO_JOB_EXTRA = (
    "scripts/openscenario.py",
    "scripts/map_check.py",
    "scripts/scene_edit_usdz.py",
    "scripts/omnidreams_renderer/scene.py",
    "scripts/transfer_ncore/ncore_lidar_render.py",
    "scripts/transfer_ncore/ncore_plan.py",
    "scripts/flywheel/mini_yaml.py",
    "scripts/run_catalog.py",
    "scripts/lineage/run_manifest.py",
    "scripts/s3_put.py",
    "stacks/layout.py",
    "stacks/sfn_runner/stages.py",
    "containers/search_tags/tag_schema_v2.json",
)


def scenario_job_files(root) -> tuple:
    """The scenario job's code under root: scripts/scenario/*.py, then SCENARIO_JOB_EXTRA."""
    own = sorted(n for n in os.listdir(os.path.join(root, "scripts", "scenario")) if n.endswith(".py"))
    return (*(f"scripts/scenario/{n}" for n in own), *SCENARIO_JOB_EXTRA)


def scenario_job_sha256(root) -> str:
    return files_sha256(root, scenario_job_files(root))


def library_rounds(launches: int, parallel: int, canary: bool) -> int:
    """The rounds of a library's launches: with the canary, launch 1 alone, then the others parallel at a time."""
    if canary and launches > 1:
        return 1 + -(-(launches - 1) // parallel)
    return -(-launches // parallel)


# --reuse takes the launches of an earlier batch that ended OK, each bound to the run.json and results-summary.json
# that the plan read, because Expand and the Report job read both again (scripts/alpasim_batch.py)
REUSE_KEYS = ("n", "run_id", "run_json_sha256", "summary_sha256")
# Causes in the scene's data, so a rerun fails again (a copy of scripts/alpasim_library.py)
REUSE_SKIPPED_CAUSES = ("scene_invalid", "map_or_route")


def content_sha256(doc) -> str:
    """The sha256 of a JSON value in canonical form, so that the same parsed JSON gives the same digest on every
    reader."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _launch_number(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n >= 1


def reuse_block(reuse) -> dict:
    """The checked reuse block {batch, reused, skipped} of a library's input. Skipped launches do not run, and the
    Report job records them as FAIL. InvalidInput for another shape or a number or run ID twice."""
    if not (
        isinstance(reuse, dict)
        and set(reuse) == {"batch", "reused", "skipped"}
        and isinstance(reuse["batch"], str)
        and RUN_ID_RE.fullmatch(reuse["batch"])
    ):
        raise InvalidInput(f"{LIBRARY_KIND}: reuse: expected {{batch, reused, skipped}} with the run ID of a batch")
    got, skipped = reuse["reused"], reuse["skipped"]
    if not (
        isinstance(got, list)
        and isinstance(skipped, list)
        and all(
            isinstance(x, dict)
            and set(x) == {"n", "cause"}
            and _launch_number(x["n"])
            and isinstance(x["cause"], str)
            and x["cause"] in REUSE_SKIPPED_CAUSES
            for x in skipped
        )
    ):
        raise InvalidInput(
            f"{LIBRARY_KIND}: reuse: expected a list of reused launches and the skipped launches {{n, "
            f"cause}} (cause: {', '.join(REUSE_SKIPPED_CAUSES)})"
        )
    for x in got:
        if not (
            isinstance(x, dict)
            and set(x) == set(REUSE_KEYS)
            and _launch_number(x["n"])
            and isinstance(x["run_id"], str)
            and RUN_ID_RE.fullmatch(x["run_id"])
            and all(isinstance(x[k], str) and _HEX64.fullmatch(x[k]) for k in REUSE_KEYS[2:])
        ):
            raise InvalidInput(
                f"{LIBRARY_KIND}: reuse: a reused launch is {{{', '.join(REUSE_KEYS)}}}: its number "
                "from 1, its run ID and two sha256"
            )
    numbers = [x["n"] for x in got + skipped]
    if len(set(numbers)) < len(numbers) or len({x["run_id"] for x in got}) < len(got):
        raise InvalidInput(f"{LIBRARY_KIND}: reuse: a launch number or run ID twice")
    return {
        "batch": reuse["batch"],
        "reused": [{k: x[k] for k in REUSE_KEYS} for x in got],
        "skipped": [{"n": x["n"], "cause": x["cause"]} for x in skipped],
    }


def _validate_library(inp: dict, rid) -> dict:
    """validate_pipeline of pai-auto-alpasim-library: each launch as alpasim on ec2, and the rounds against the
    timeout."""
    launches, par, canary = inp.get("launches"), inp.get("max_parallel"), inp.get("canary", True)
    if not isinstance(launches, list) or not launches or not all(isinstance(x, dict) for x in launches):
        raise InvalidInput(f"{LIBRARY_KIND}: expected a list of launches")
    if len(launches) > LIBRARY_MAX_LAUNCHES:
        raise InvalidInput(
            f"{LIBRARY_KIND}: {len(launches)} launches, at most {LIBRARY_MAX_LAUNCHES} in one execution: "
            "split the library"
        )
    if isinstance(par, bool) or not isinstance(par, int) or par < 1:
        raise InvalidInput(f"{LIBRARY_KIND}: max_parallel {str(par)[:20]!r}: expected a whole number of 1 or more")
    if not isinstance(canary, bool):
        raise InvalidInput(f"{LIBRARY_KIND}: canary: expected true or false")
    if not (isinstance(inp.get("batch_file"), str) and LIBRARY_COPY_RE.fullmatch(inp["batch_file"])):
        raise InvalidInput(f"{LIBRARY_KIND}: batch_file: expected batch.<yaml|yml|csv|json>, the library's copy")
    base = inp.get("baseline") or ""
    if not (isinstance(base, str) and (base == "" or RUN_ID_RE.fullmatch(base))):
        raise InvalidInput(f"{LIBRARY_KIND}: baseline {str(base)[:80]!r}: expected the run ID of a batch, or none")
    out = []
    for i, x in enumerate(launches):
        types = x.get("types") or []
        try:
            extra = sorted(set(x) - {"params", "types", "run_id"})
            if extra:
                raise InvalidInput(f"unknown keys {extra}")
            if not isinstance(types, list) or not all(isinstance(t, str) for t in types):
                raise InvalidInput("types: expected a list of instance types")
            v = validate_for("alpasim", "ec2", x.get("params"))
            # NuRec renders the validation scores of a library (RENDERER=recorded: its consistency launches)
            if v["params"].get("RENDERER") in WORLD_MODEL_RENDERERS:
                raise InvalidInput(
                    f"RENDERER={v['params']['RENDERER']}: a library scenario renders with nurec: drop RENDERER"
                )
            instance_types("alpasim", v["params"], types or None)
        except InvalidInput as e:
            raise InvalidInput(f"{LIBRARY_KIND} launch {i}: {e}") from None
        out.append({**v, "run_id": rid(i), "types": types})
    reuse = None if inp.get("reuse") is None else reuse_block(inp["reuse"])
    if reuse and {x["run_id"] for x in reuse["reused"]} & {*(v["run_id"] for v in out), rid("batch"), reuse["batch"]}:
        raise InvalidInput(f"{LIBRARY_KIND}: reuse: a reused launch has the run ID of a new run or of a batch")
    par = min(par, LIBRARY_MAX_PARALLEL)
    rounds, each = library_rounds(len(out), par, canary), max_wait_min("alpasim", world_model=False)
    need = rounds * each + LIBRARY_REPORT_MIN
    if need > LIBRARY_EXECUTION_HOURS * 60:
        raise InvalidInput(
            f"{LIBRARY_KIND}: {rounds} rounds of up to {each} min and the report need {need} min, more "
            f"than the execution's {LIBRARY_EXECUTION_HOURS * 60} min: raise max_parallel or split the "
            "library"
        )
    return {
        "launches": out,
        "max_parallel": par,
        "canary": canary,
        "rounds": rounds,
        "baseline": base,
        "batch": rid("batch"),
        "batch_file": inp["batch_file"],
        "reuse": reuse,
    }


def validate_pipeline(kind: str, inp: dict | None, run_ids: dict | None = None) -> dict:
    """The first check of pai-auto-loop, pai-auto-transfer and pai-auto-alpasim-library: validate_for of each child,
    so that they start no job that a stage machine refuses. The children take their env and time limit from this
    result, never from the execution input. run_ids None: a check before the IDs exist."""
    inp = inp or {}
    if not isinstance(inp, dict):
        raise InvalidInput(f"{kind}: input must be an object")

    def rid(key):
        r = PLAN_RUN_ID if run_ids is None else (run_ids.get(key) if isinstance(run_ids, dict) else None)
        if not (isinstance(r, str) and RUN_ID_RE.fullmatch(r)):
            raise InvalidInput(f"{kind}: expected one lower-case ULID for child {key}")
        return r

    if kind == "loop":
        nurec = validate_for(
            "nurec",
            "batch",
            {
                "CLIP_ID": inp.get("clip_id"),
                "DATASET_S3": inp.get("dataset_s3"),
                "CAMERAS": inp.get("cameras"),
                "EPOCHS": inp.get("epochs"),
            },
        )
        alpasim = validate_for("alpasim", "batch", {"NUREC_RUN": rid("nurec"), "DRIVER": inp.get("driver")})
        return {"nurec": {**nurec, "run_id": rid("nurec")}, "alpasim": {**alpasim, "run_id": rid("alpasim")}}
    if kind == LIBRARY_KIND:
        return _validate_library(inp, rid)
    if kind != "transfer":
        raise InvalidInput(f"pipeline {kind!r}: expected loop, transfer or {LIBRARY_KIND}")
    jobs, par = inp.get("jobs"), inp.get("max_parallel")
    if not isinstance(jobs, list) or not jobs or not all(isinstance(j, dict) for j in jobs):
        raise InvalidInput("transfer: expected a list of jobs")
    if isinstance(par, bool) or not isinstance(par, int) or par < 1:
        raise InvalidInput(f"transfer: max_parallel {str(par)[:20]!r}: expected a whole number of 1 or more")
    control = inp.get("ncore_control")
    out = []
    for i, job in enumerate(jobs):
        params = {
            "CLIPS": job.get("clips"),
            "INPUT": job.get("input"),
            "CLIP_ID": job.get("clip_id"),
            "PRESET": inp.get("preset"),
        }
        # The Map sends its default "preset" with every job, and NCORE_CONTROL applies to INPUT=ncore only
        if job.get("input") == "ncore" or control not in (None, "", "preset"):
            params["NCORE_CONTROL"] = control
        if job.get("input") != "ncore" and inp.get("clips_seconds") not in (None, ""):
            params["CLIPS_SECONDS"] = inp["clips_seconds"]
        try:
            out.append({**validate_for("transfer", "batch", params), "run_id": rid(i)})
        except InvalidInput as e:
            raise InvalidInput(f"transfer job {i}: {e}") from None
    return {"jobs": out, "max_parallel": min(par, TRANSFER_MAX_PARALLEL)}


def params_from_env(stage: str, environ: dict[str, str] | None = None) -> dict[str, str]:
    """The non-empty launch variables in the allowlist of this stage."""
    environ = os.environ if environ is None else environ
    return {k: environ[k] for k in STAGES[stage]["env"] if environ.get(k)}


def _main(argv: list[str]) -> int:
    # params <stage> [<bucket>] -> the checked params JSON. With a bucket it also checks the S3 input locations
    # stages <backend> -> the stages that the backend can run
    if len(argv) in (3, 4) and argv[1] == "params":
        try:
            params = validate_params(argv[2], params_from_env(argv[2]))
            if len(argv) == 4:
                check_locations(argv[2], params, argv[3])
            print(json.dumps(params))
        except InvalidInput as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0
    # types <stage> <params-json> <type>... -> the check of the requested types against
    # the stage's allowlist that the EC2 launch of Step Functions makes (instance_types), for the plan of
    # bin/pipeline-run.sh
    if len(argv) >= 5 and argv[1] == "types":
        try:
            params = json.loads(argv[3])
            instance_types(argv[2], params, argv[4:])
            tested = instance_types(argv[2], params)
        except (InvalidInput, KeyError, ValueError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        for t in argv[4:]:
            if t not in tested:
                print(
                    f"WARNING: {t} is not a tested type of {argv[2]} ({' '.join(tested)}): a test run, which can bill and fail",
                    file=sys.stderr,
                )
        return 0
    # reservation <stage> <params-json|-> <wait-min|-> <project> <az>... < DescribeCapacityReservations JSON -> the
    # plan lines and warnings on stderr, then "<type> <az> <market>" on stdout. Exit 2 with the refusal. "-": the params
    # of the launch variables, the wait of guard_minutes
    if len(argv) >= 6 and argv[1] == "reservation":
        try:
            params = params_from_env(argv[2]) if argv[3] == "-" else json.loads(argv[3])
            wait = guard_minutes(argv[2], params)[1] if argv[4] == "-" else int(argv[4])
            items = json.load(sys.stdin).get("CapacityReservations") or [{}]
            r = reservation_launch(argv[2], params, items[0], argv[6:], wait, argv[5])
        except (InvalidInput, KeyError, ValueError, AttributeError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        for line in r["lines"]:
            print(line, file=sys.stderr)
        for w in r["warnings"]:
            print(f"WARNING: {w}", file=sys.stderr)
        print(r["type"], r["az"], r["market"])
        return 0
    if len(argv) == 3 and argv[1] == "stages":
        print(" ".join(stages_for(argv[2])))
        return 0
    # runner-sha256 -> the runner Lambda's digest of this checkout
    if len(argv) == 2 and argv[1] == "runner-sha256":
        print(runner_sha256(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
        return 0
    # ngc-stages -> the stages that read the NGC key
    if len(argv) == 2 and argv[1] == "ngc-stages":
        print(" ".join(k for k, v in STAGES.items() if v["ngc_key"]))
        return 0
    # serve-forward <region> [<instance-id>] -> the SSM port forward of launch nurec-serve
    if len(argv) in (3, 4) and argv[1] == "serve-forward":
        try:
            if len(argv) == 4 and not re.fullmatch(r"i-[0-9a-f]{8,17}", argv[3]):
                raise InvalidInput(f"serve-forward: {argv[3]!r} is not an instance ID")
            print(serve_forward(*argv[2:]))
        except InvalidInput as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0
    # request <stage> -> the run's request from the checked launch variables
    if len(argv) == 3 and argv[1] == "request":
        try:
            print(request(argv[2], validate_params(argv[2], params_from_env(argv[2]))))
        except (InvalidInput, KeyError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0
    # harness-record <run_id> < candidate.json -> the registry record key of the candidate's version
    # harness <stage> <run_id> <candidate.json> <record.json> -> its overrides as NAME=value lines
    if len(argv) in (3, 6) and argv[1] in ("harness-record", "harness"):
        try:
            if argv[1] == "harness-record":
                print(harness_record_key(argv[2], json.loads(sys.stdin.buffer.read(HARNESS_MAX + 1) or b"null")))
                return 0
            docs = []
            for path in argv[4:6]:
                with open(path, "rb") as f:
                    body = f.read(HARNESS_MAX + 1)
                docs.append(json.loads(body) if body and len(body) <= HARNESS_MAX else None)
            for k, v in harness_env(argv[2], argv[3], *docs, os.environ.get("HARMONIZER", "")).items():
                print(f"{k}={v}")
        except (InvalidInput, ValueError, OSError, KeyError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0
    # improve '<input JSON>' -> the checks of the 4 children, before the run IDs exist
    if len(argv) == 3 and argv[1] == "improve":
        try:
            inp = json.loads(argv[2])
            print(json.dumps({k: v["params"] for k, v in validate_improve(inp).items()}))
        except (InvalidInput, ValueError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0
    # pipeline <loop|transfer> < input.json -> validate_pipeline. On stdin, because a Transfer input can be long
    if len(argv) == 3 and argv[1] == "pipeline":
        try:
            validate_pipeline(argv[2], json.loads(sys.stdin.buffer.read() or b"null"))
        except (InvalidInput, ValueError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0
    # resume-from <stage> <run_id> < state.json -> the RESUME_FROM check
    if len(argv) == 4 and argv[1] == "resume-from":
        errors = resume_from_errors(argv[2], argv[3], sys.stdin.buffer.read(), params_from_env(argv[2]))
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 2 if errors else 0
    # relaunch <StateReason.Code> <run.json status|-> <attempt> -> the reason and exit 0 to relaunch, else exit 1
    if len(argv) == 5 and argv[1] == "relaunch":
        why = relaunch_status(argv[2], None if argv[3] == "-" else argv[3])
        if why and argv[4].isdigit() and int(argv[4]) <= SPOT_RELAUNCHES:
            print(why)
            return 0
        return 1
    # capacity-backoff -> the waits of CAPACITY_BACKOFF_S
    if len(argv) == 2 and argv[1] == "capacity-backoff":
        print(" ".join(map(str, CAPACITY_BACKOFF_S)))
        return 0
    # mv-control <bucket> < run.json -> the MV_CONTROL_S3 check of launch transfer-mv
    if len(argv) == 3 and argv[1] == "mv-control":
        try:
            params = validate_params("transfer-mv", params_from_env("transfer-mv"))
            check_locations("transfer-mv", params, argv[2])
            errors = []
            if wsm_control_run(params.get("MV_CONTROL_S3", ""), argv[2]):
                try:
                    run = json.loads(sys.stdin.buffer.read() or b"null")
                except ValueError:
                    run = None
                errors = wsm_control_errors(params, run)
        except InvalidInput as e:
            errors = [str(e)]
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 2 if errors else 0
    # transfer-model <stage> -> the stage of launch transfer or cosmos3-transfer
    if len(argv) == 3 and argv[1] == "transfer-model":
        try:
            print(transfer_model_stage(argv[2]))
        except InvalidInput as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        return 0
    # negative-prompt-size <bytes> -> the NEGATIVE_PROMPT_S3 size check
    if len(argv) == 3 and argv[1] == "negative-prompt-size":
        errors = negative_prompt_size_errors(int(argv[2]) if argv[2].isdigit() else None)
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 2 if errors else 0
    # prompt-file <renderer> < scripts/alpasim_prompts/<renderer>.txt -> the prompt file check (D48)
    if len(argv) == 3 and argv[1] == "prompt-file" and argv[2] in WORLD_MODEL_RENDERERS:
        errors = prompt_file_errors(argv[2], sys.stdin.buffer.read())
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 2 if errors else 0
    # wsm-run < run.json -> the WSM_RUN check of launch cosmos3-auto
    if len(argv) == 2 and argv[1] == "wsm-run":
        try:
            run = json.loads(sys.stdin.buffer.read() or b"null")
        except ValueError:
            run = None
        errors = wsm_run_errors(run, params_from_env("cosmos3-auto"))
        for e in errors:
            print(f"ERROR: WSM_RUN: {e}", file=sys.stderr)
        return 2 if errors else 0
    # scenario-run <stage> < {"run": <run.json>, "verdict": <preview/verdict.json>} -> the SCENARIO_RUN check. Prints
    # the files of the run that the stage reads
    if len(argv) == 3 and argv[1] == "scenario-run" and argv[2] in SCENARIO_RUN_FILES:
        try:
            doc = json.loads(sys.stdin.buffer.read() or b"null")
        except ValueError:
            doc = None
        doc = doc if isinstance(doc, dict) else {}
        errors = scenario_run_errors(argv[2], doc.get("run"), doc.get("verdict"))
        for e in errors:
            print(f"ERROR: SCENARIO_RUN: {e}", file=sys.stderr)
        if errors:
            return 2
        print("\n".join(scenario_run_files(argv[2], {"SCENARIO_RUN": "1", **params_from_env(argv[2])})))
        return 0
    # transfer-auto-run <run_id> < {"auto": <run.json>, "wsm": <run.json>} -> the TRANSFER_AUTO_RUN check. Prints
    # the files that the runner reads, one "<folder family> <run ID> <file>" line each
    if len(argv) == 3 and argv[1] == "transfer-auto-run":
        try:
            doc = json.loads(sys.stdin.buffer.read() or b"null")
        except ValueError:
            doc = None
        doc = doc if isinstance(doc, dict) else {}
        errors = transfer_auto_run_errors(doc.get("auto"), doc.get("wsm"))
        for e in errors:
            print(f"ERROR: TRANSFER_AUTO_RUN: {e}", file=sys.stderr)
        if errors:
            return 2
        print("\n".join(" ".join(f) for f in transfer_auto_run_files(argv[2], doc["auto"])))
        return 0
    print(
        "usage: stages.py params <stage> [<bucket>] | types <stage> <params JSON> <type>... | stages <backend> | "
        "request <stage> | improve <input JSON> | "
        "harness-record <run_id> < candidate.json | harness <stage> <run_id> <candidate.json> <record.json> | "
        "pipeline <loop|transfer> < input.json | "
        "resume-from <stage> <run_id> | relaunch <reason> <status|-> <attempt> | capacity-backoff | "
        "mv-control <bucket> | wsm-run | scenario-run <transfer|cosmos3-wsm> | transfer-auto-run <run_id> | "
        "negative-prompt-size <bytes> | prompt-file <omnidreams|sim-auto> < <file> | transfer-model <stage> | "
        "serve-forward <region> [<instance-id>]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
