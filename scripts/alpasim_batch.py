#!/usr/bin/env python3
"""alpasim_batch.py — Stage 8: AlpaSim batch runs (scenes x drivers x repeats) with one metrics table.

Runs on the operator machine (the CLI's `launch alpasim-batch <file>`; `pipeline library <file>` runs a scenario
library on Step Functions instead: bin/pipeline_library.py plans it with launch_env, and the machine's Report job runs
this file with --collect <batch run ID> on AWS Batch). Each run is one `bin/run-gpu.sh alpasim`
launch (one EC2 instance, same Spot -> On-Demand sweep, same self-terminating runner), so a batch needs no new
AWS resources. When every run has finished, the per-run AlpaSim aggregate (aggregate/results-summary.json, the
eval module's run-level means) is collected into one table, plus a table averaged over repeats. Runs with replayed
and reactive traffic, or from another renderer, are never averaged together. stats.csv gives per driver and metric
the coverage counts, mean and standard deviation over cases (one value per case: the mean of its per-rollout values),
deltas.csv the paired differences between two drivers on the same cases. The batch prints the table only when every
scene is a NuRec reconstruction of operator data (values_withheld, R-CONF): for any other scene it prints the path of
summary.md, and pai ui shows the values. A library of set train (a training batch to mine) prints no value on any
scene, and has no verdict. The batch has its own run ID
(scripts/run_catalog.py allocate, with a register record): its files go to its own folder
runs/stage=alpasim-batch/dt=<dt>/run_id=<run_id>/ (batch_folder()). The batch prints RUN_ID=<run_id> and (when it
uploads) RUN_URI=<its folder> before its first launch. Each
launch has the label alpasim-batch:<run_id> (RUN_TAG) and its own run ID and folder from run-gpu.sh's RUN_ID= and
RUN_URI= lines. The launches' and the NuRec scenes' folders are run folders of stacks/layout.py.

Batch file: CSV (one row per item) or YAML (`runs:` list, optional `defaults:`). Fields per item:
  label       free text, used to group results (default: the scene)
  scenes      list; each entry is one run:
                clipgt-...                  NVIDIA scene ID (SCENE_IDS)
                suite:<suite_id>            AlpaSim scene suite, the stem of a data/scenes/scene_suites file (SUITE)
                nurec:<run-id>              NuRec scene of your own, artifacts/last.usdz (NUREC_RUN)
                nurec:<run-id>:repackaged   the same scene repackaged with harvested assets (`launch nurec --harvest`)
                s3://<artifacts-bucket>/runs/...usdz   any USDZ under runs/ (SCENE_USDZ)
  drivers     list of DRIVER values (default vavam)
  repeats     independent launches per scene x driver (default 1)
  rollouts    rollouts per scene inside one launch (runtime.simulation_config.n_rollouts; cheaper than repeats)
  length_s    seconds: every driver of the item runs rollouts of this length (its n_sim_steps from DRIVER_TIMING);
              not set (default): each driver's native length (vavam 50 s, Alpamayo 20 s)
  harmonizer  true/false: NuRec Harmonizer post-processing on the renderer (HARMONIZER=1)
  traffic     replay (default) | catk | track_idm: the other agents replay the log, react to the ego (AlpaSim CATK),
              or keep their logged paths, vehicles and riders braking for the ego and each other (AlpaSim
              track_idm, CPU, no weights; TRAFFIC, docs/nurec-alpasim-extras.md §9). A scene of your own needs a map
              for catk (map:, or map.xodr in the USDZ)
  renderer    nurec (default) | omnidreams | sim-auto: the OmniDreams or Cosmos 3 (Nano Sim-Auto) world model makes
              the front-wide camera (RENDERER; sim-auto: the built-in drivers only, no driver_plugin, D36-D45;
              docs/design/generative-simulation.md). NVIDIA scenes (clipgt-… or suite:) of public_2601_video_model or
              public_2604, or scenes from your drives (nurec:…, s3://…usdz; the runner converts them, D27-D31, D44), the
              driver vavam (the default, as for every item), alpamayo1_5_1cam, alpamayo2_edge_1cam (D35) or, with
              omnidreams, a driver_plugin of the renderer's one camera (D32), and the other launch rules of
              stacks/sfn_runner/stages.py renderer_errors; not in a library scenario, no length_s, and start_us only
              with a scene from your drives. Its rows go to world_model.csv and a table of their own, never into the
              summary: NuRec stays the renderer of validation scores
  attention   auto (default) | flash4 | flex, with renderer: sim-auto only: the attention of its generator (ATTENTION;
              auto: FlexAttention on g7e, the released FlashAttention-4 config on the p types; D37)
  wiz_extra   extra wizard overrides, ';'-separated (WIZ_EXTRA; not the keys run_alpasim.sh refuses, and not the
              rollout start when the item has a scene of your own or start_us)
  start_us    rollout start in us after the first rig pose: the START_OFFSET_US of a scene of your own (the map
              check uses the same value), the SCENE_START_US of an NVIDIA scene (it needs uuid: and goes into the
              scene's suite row); 0 = AUTO
  types       instance types to try (TYPES), space-separated
  map         s3://<artifacts-bucket>/datasets|runs/.../<name>.xodr, or the map.xodr of a dataset import under maps/: an
              OpenDRIVE map of the drive (SCENE_MAP; checked before the run, docs/nurec-alpasim-extras.md §8). The item
              has exactly one scene, one of your own (nurec:… or s3://…usdz)
  Scene edit (opt-in, runs the patched AlpaSim tree: scripts/scene_edit.sh, docs/alpasim-scene-edit.md):
  asset_swap        "original:replacement[,…]" track IDs (ASSET_SWAP; replacement = a harvested asset)
  exclude_objects   "id[,…]" track IDs to remove (EXCLUDE_OBJECTS)
  nav_text          free-text navigation instruction for Alpamayo (1.5) drivers (NAV_TEXT)
  asset_swap_scale  scale applied to the swap assets' PLYs of scenes of your own (ASSET_SWAP_SCALE, default 1)
  Any of the first three sets SCENE_EDIT=1 for that item.
  OpenSCENARIO (opt-in, docs/openscenario.md):
  openscenario         s3://<artifacts-bucket>/datasets/.../<name>.xosc: other road users scripted on the scene's map
                       (OPENSCENARIO; the item has exactly one scene of your own and traffic replay)
  openscenario_tracks  "Entity:track[,…]": every entity of the file but Ego bound to a track (OPENSCENARIO_TRACKS;
                       quote it in YAML, as asset_swap)
  Driver plugin (opt-in, docs/nurec-alpasim-extras.md §6): the item's drivers are driver configs the plugin ships
  driver_plugin                      s3://<artifacts-bucket>/models/alpasim/<plugin>/.../<file>.whl (DRIVER_PLUGIN)
  driver_plugin_sha256               sha256 of the wheel, required (DRIVER_PLUGIN_SHA256)
  driver_plugin_requirements_sha256  the wheel's requirements.txt (DRIVER_PLUGIN_REQUIREMENTS_SHA256)
  driver_weights / driver_data       in the plugin's own directory (DRIVER_WEIGHTS / DRIVER_DATA), each with an optional
                                     driver_weights_sha256 / driver_data_sha256
  Checked at expand with the runner's rules (scripts/driver_plugin.py plugin_errors); run-gpu.sh checks the S3 objects
  before each launch. Not in a library scenario or a consistency item, not with a scene edit. A driver name stands for
  one plugin and weights per batch (stats.csv groups by driver): compare two students in two batches. types: replaces
  the plugin default (the instance types of Alpamayo (1.5)).

Scenario library (YAML with a `library: {name, version}` block; scripts/alpasim_library.example.yaml): every item is
one scenario with
  id            [a-z][a-z0-9_-]{0,63}, unique and stable across versions; it is the item's label
  odd           [key=value, ...] from containers/search_tags/tag_schema_v1.json without the tag_ prefix
  requirements  [id, ...] requirement ids [A-Za-z][A-Za-z0-9._:-]{0,63}
  uuid          an NVIDIA scene's (clipgt-…) artifact: the uuid of its row in the pinned AlpaSim's
                data/scenes/clip_catalog.csv (SCENE_UUID: the launch gets a one-row suite, not the newest artifact of the
                scene ID). Without it the plan warns, and the launch takes the newest artifact
  sha256        the sha256 of the scene's bytes (the last.usdz or repackaged.usdz of a scene of your own, an
                NVIDIA scene's cached file; run.json of a NuRec or AlpaSim run records it): the launch gets
                SCENE_SHA256, and the runner stops on any other bytes. Without it the plan warns, and the launch
                records the value. The batch records its scene set (scene_set_sha256: the sha256 of the sorted
                scenario<TAB>scene<TAB>sha256 lines); `runs diff` says not comparable for two batches on another
                scene set
and exactly one scene (not suite:) and rollouts >= 1. Its wiz_extra may not set the rollouts, the start or the eval;
the batch appends eval.parse_unstructured_debug_info=false last. A driver entry {driver: alpamayo1_5, alpagym_run:
<run-id>} evaluates the weights of that AlpaGym run (ALPAGYM_RUN): its results, statistics, deltas and gates carry the
label alpamayo1_5@alpagym:<run-id>, and gates.json drivers records the list: digest of the run's driver/ that its
launches recorded (their run.json input alpagym_driver). A driver entry {driver: <name>, policy_candidate: <run-id>}
runs the driver plugin of that Policy candidate (docs/design/byo-models.md D7): its plugin values come from the
candidate.json of the flywheel-candidate run (resolve_candidates; pai flywheel candidate create policy), never from the
library, and so do its instance types when the candidate names them (they replace the item's types), and its results,
statistics, deltas and gates carry the label <name>@candidate:<run-id>; each launch must
record the sha256 of the plugin, weights, data and requirements file that the candidate pins. driver_plugin fields stay
out of libraries. A driver whose launches ran as a plugin (a Policy candidate, the Alpamayo 2 Edge drivers; run.json
param graded_by) is listed in graded_by of gates.json and gate.json: plugin code ran next to its metrics. A top-level
`gates:` list sets limits per metric (scripts/alpasim_library.py; docs/nurec-alpasim-extras.md §4).
  consistency   true: the scenario's log-to-sim consistency (safety-evidence.md D3, D4). Each launch drives the logged
                path twice (EGO=logged RENDERER=recorded), on NuRec frames and on the logged camera frames; the gap per
                min_ade horizon goes to consistency.csv, reported and never gated. Needs its own Alpamayo (1, 1.5)
                drivers, a nurec:<run-id> scene and no edits, wiz_extra, requirements or traffic other than replay.

A library may hold a top-level `gate_policy:` block: a relative gate against a baseline batch of the same library
file, split seal and metric contract (--baseline <batch-run-id|dir>; scripts/flywheel/pairs.py; safety-evidence.md
D7). Flow mappings keep it in the YAML subset that mini_yaml reads:
  gate_policy:
    version: 1
    defaults: {tier: required, max_drop: 0}
    metrics:
      collision_at_fault: {stat: new_events}
      progress_clipped_rel: {tier: supporting, max_drop: 0.02}
The batch then writes gate.json and gate.md, and exits 3 on NO-GO and 6 on INCONCLUSIVE. Library launches of the
Alpamayo drivers get driver.model.force_determinism=true (the pinned AlpaSim still draws each rollout's session seed at
random: the two batches are independent draws). With --parallel > 1 the first launch runs alone (the canary), and the
others start only after it succeeded with readable metrics (--no-canary starts them all at once).

--reuse <batch run ID> runs a library again in a new batch run, but takes the launches of that earlier batch that
ended OK as they are (reuse_plan): the same library file, split seal, metric contract and harness, every rollout, no
failed rollout, the same request. A launch whose cause is the scene's data (scene_invalid, map_or_route) is skipped:
it will fail again (--include-deterministic runs it). The reused launches keep their run IDs and are parents of the new
batch; each is bound to the sha256 of its run.json and results-summary.json as the plan read them.

In CSV, list cells are separated by '|' or whitespace (commas belong to the CSV), e.g. `vavam|alpamayo1_5`.
In CSV, separate asset_swap / exclude_objects entries with '|' as well (e.g. `4:12|0:7`).
In YAML, quote asset_swap (`asset_swap: "4:12"`): YAML 1.1 reads an unquoted 4:12 as the base-60 integer 252.

Navigation prompts: at the pinned AlpaSim commit Alpamayo (1.5) is conditioned on a navigation string that the runtime
derives from the route ("Turn left in 16m" / "Continue straight"; the driver config's nav_instruction.source
geometry, alpasim_utils/nav_text.py). nav_text replaces it with a fixed instruction (scene-edit patch). Choose the route source per item with
wiz_extra: runtime.simulation_config.route_generator_type=MAP|RECORDED.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import fnmatch
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import runpy
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "lineage"))
import alpasim_library as L  # noqa: E402  (scripts/, next to this file)
import driver_plugin as DP  # noqa: E402  (scripts/; its value rules are standard library only)
import openscenario as O  # noqa: E402  (scripts/; its launch rules are standard library only)
import recorded_frames as RF  # noqa: E402  (scripts/; its frame-source rule is standard library only)
import run_catalog as RC  # noqa: E402  (scripts/; standard library only, it loads stacks/ by path)
import run_manifest as RM  # noqa: E402  (scripts/lineage/, standard library only)

REPO = Path(__file__).resolve().parent.parent
RUN_GPU = REPO / "bin" / "run-gpu.sh"
CONTRACT_SH = REPO / "bin" / "lib" / "contract.sh"


# {cli}: the CLI's name (echo_withheld_line)
ECHO_WITHHELD = "[result lines withheld: this batch prints no value; {cli} ui shows them on the launch's run page]"


def cli_name() -> str | None:
    """The CLI's name: PIPELINE_CLI of the CLI that started the batch, else cli_name() of pipeline_cli/core/repo.py by
    its path (standard library only); None where neither reads (the Report job's code asset has no pipeline_cli/)."""
    try:
        return (
            os.environ.get("PIPELINE_CLI")
            or runpy.run_path(str(REPO / "pipeline_cli" / "core" / "repo.py"))["cli_name"]()
        )
    except Exception:  # noqa: BLE001  a message only: the words of ui_name() stand in
        return None


def ui_name() -> str:
    """`<cli> ui`, or "the pipeline UI" where the CLI's name does not read: the place that shows withheld values."""
    cli = cli_name()
    return f"{cli} ui" if cli else "the pipeline UI"


def echo_withheld_line() -> str:
    """ECHO_WITHHELD with the CLI's name (ui_name)."""
    return ECHO_WITHHELD.replace("{cli} ui", ui_name())


def _echo_filter(args):
    """The filter of the launch echo (R-CONF): None when the batch prints its values, else the Results of the CLI's
    core/mask.py, loaded by its path when a launch needs it (standard library only, as bin/lib/mask_lines.py loads
    it; the Report job's code asset holds no CLI and never launches). A batch that did not decide (no
    args.echo_withheld) withholds too, and a mask.py that does not load echoes no runner log line (fail closed)."""
    if not getattr(args, "echo_withheld", True):
        return None
    try:
        spec = importlib.util.spec_from_file_location("_pai_batch_mask", REPO / "pipeline_cli" / "core" / "mask.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Results(True, echo_withheld_line())
    except Exception:  # noqa: BLE001  fail closed: any load error, also a mask.py of another checkout state
        return lambda lines: []


DRIVERS = {
    "vavam",
    "alpamayo1",
    "alpamayo1_5",
    "alpamayo1_5_cfg_guidance",
    "alpamayo1_5_1cam",
    "alpamayo2",
    "alpamayo2_edge",
    "alpamayo2_edge_1cam",
}
FIELDS = {
    "label",
    "scenes",
    "drivers",
    "repeats",
    "rollouts",
    "harmonizer",
    "traffic",
    "renderer",
    "attention",
    "wiz_extra",
    "types",
    "asset_swap",
    "exclude_objects",
    "nav_text",
    "asset_swap_scale",
    "map",
    "start_us",
    "openscenario",
    "openscenario_tracks",
    "driver_plugin",
    "driver_plugin_sha256",
    "driver_plugin_requirements_sha256",
    "driver_weights",
    "driver_weights_sha256",
    "driver_data",
    "driver_data_sha256",
    "length_s",
}
# A copy of stacks/sfn_runner/stages.py ALPAGYM_DRIVER (the AlpaGym export format)
ALPAGYM_DRIVER = "alpamayo1_5"
# A library driver entry {driver: alpamayo1_5, alpagym_run: <run-id>}
ALPAGYM_ENTRY = {"driver", "alpagym_run"}
# A library driver entry {driver: <name>, policy_candidate: <run-id>}
CANDIDATE_ENTRY = {"driver", "policy_candidate"}
# (control_timestep_us, n_sim_steps) of the built-in drivers at ALPASIM_REF, from upstream's wizard configs. A stale
# entry cannot pass: the gate compares the length that ran with length_s (alpasim_library._group).
DRIVER_TIMING = {
    "vavam": (500_000, 100),
    **{
        d: (100_000, 200)
        for d in ("alpamayo1", "alpamayo1_5", "alpamayo1_5_cfg_guidance", "alpamayo1_5_1cam", "alpamayo2")
    },
}
# length_s: seconds above 0, below 10000, at most 3 decimals
LENGTH_S_RE = re.compile(r"[0-9]{1,4}(\.[0-9]{1,3})?")
LENGTH_KEYS = ("n_sim_steps", "*.n_sim_steps", "control_timestep_us", "*.control_timestep_us")
# Only in a file with a library: block
LIBRARY_ITEM_FIELDS = {"id", "odd", "requirements", "consistency", "uuid", "sha256"}
# stages.py FORMATS SCENE_UUID
SCENE_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
SCENE_SHA256_RE = re.compile(r"[0-9a-f]{64}")  # stages.py FORMATS SCENE_SHA256
UNPINNED_SCENE = "the run records the sha256 of the bytes that it gets; not pinned"
# bin/pipeline-run.sh prints the same line for launch alpasim
NEWEST_ARTIFACT = "the newest artifact of that scene ID; not reproducible"
# TRAFFIC (stages.py FORMATS): run_alpasim.sh maps them to AlpaSim's trafficsim=
TRAFFIC_MODES = ("replay", "catk", "track_idm")
# The patterns that run_alpasim.sh wizard_choices refuses, refused here before a launch
WIZ_EXTRA_REFUSED = (
    "trafficsim",
    "trafficsim.model",
    "runtime.endpoints",  # the parent block, as in runtime.endpoints={trafficsim:{skip:true}}: its leaf keys pass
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
# Keys that set the rollout start again: refused on a scene of your own (scripts/own_scene.sh) and next to start_us,
# so the map check and AlpaSim start at the same time
WIZ_EXTRA_START_KEYS = ("runtime", "runtime.simulation_config", "start_time_offset_us", "*.start_time_offset_us")
# These keys (and their blocks) would change what the library records about a scenario
LIBRARY_WIZ_EXTRA_REFUSED = (
    *WIZ_EXTRA_START_KEYS,
    "n_rollouts",
    "*.n_rollouts",
    "eval",
    "parse_unstructured_debug_info",
    "*.parse_unstructured_debug_info",
    "driver",
    "driver.model",
    "*.force_determinism",
)
# Last in a library launch's wiz_extra: else the eval unpickles the driver's bytes in the process that computes the
# metrics (safety-evidence.md D5). Only the reasoning overlay of the videos is lost.
LIBRARY_EVAL_OVERRIDE = "eval.parse_unstructured_debug_info=false"
# After it, for these drivers on a closed-loop library scenario: a rollout is reproducible from its session seed. The
# runtime still draws that seed at random, so two batches are independent draws. Not on a consistency launch (D7).
DETERMINISM_OVERRIDE = "driver.model.force_determinism=true"
DETERMINISTIC_DRIVERS = ("alpamayo1", "alpamayo1_5", "alpamayo1_5_cfg_guidance", "alpamayo1_5_1cam", "alpamayo2")
# The format that own_scene_start_check accepts
START_US_RE = re.compile(r"0|[1-9][0-9]{0,9}")
# The least positive start of an NVIDIA scene: the first frame renders over the shutter before it (own_scene.sh)
SCENE_START_MIN_US = 30000
# run.json params.renderer: a summary row never mixes renderers
RENDERER = "nurec"
# A copy of stacks/sfn_runner/stages.py WORLD_MODEL_RENDERERS. Their launches never go into the summary, the
# statistics or the deltas.
WORLD_MODEL_RENDERERS = ("omnidreams", "sim-auto")
WORLD_MODEL_FILE = "world_model.csv"
WORLD_MODEL_TITLE = "World-model renderers"
WORLD_MODEL_NOTE = (
    "A world model generates these frames. NuRec stays the renderer of validation scores "
    "(docs/design/generative-simulation.md)."
)
# A copy of stacks/sfn_runner/stages.py RECORDED_DRIVERS: VaVAM's virtual camera has no logged frame
RECORDED_DRIVERS = ("alpamayo1", "alpamayo1_5", "alpamayo1_5_cfg_guidance", "alpamayo1_5_1cam")
# run-gpu.sh checks the values again before each launch
SCENE_EDIT_FIELDS = {
    "asset_swap": "ASSET_SWAP",
    "exclude_objects": "EXCLUDE_OBJECTS",
    "nav_text": "NAV_TEXT",
    "asset_swap_scale": "ASSET_SWAP_SCALE",
}
SCENE_EDIT_ENV = ("SCENE_EDIT", *SCENE_EDIT_FIELDS.values())
# From an item's fields only: the operator shell's values are dropped, so an item without them runs its built-in
# driver. types: sets TYPES for a plugin item too.
PLUGIN_FIELDS = {
    "driver_plugin": "DRIVER_PLUGIN",
    "driver_plugin_sha256": "DRIVER_PLUGIN_SHA256",
    "driver_plugin_requirements_sha256": "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
    "driver_weights": "DRIVER_WEIGHTS",
    "driver_weights_sha256": "DRIVER_WEIGHTS_SHA256",
    "driver_data": "DRIVER_DATA",
    "driver_data_sha256": "DRIVER_DATA_SHA256",
}
PLUGIN_ENV = (
    "DRIVER_PLUGIN",
    "DRIVER_PLUGIN_SHA256",
    "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
    "DRIVER_WEIGHTS",
    "DRIVER_WEIGHTS_SHA256",
    "DRIVER_DATA",
    "DRIVER_DATA_SHA256",
    "DRIVER_TYPES",
)
# Set per launch from the item: launch() drops them from the operator's shell, which gives the rest to every launch.
# A library's requirements stay in its batch record, not in REQUIREMENT.
LAUNCH_SET_KEYS = (
    "SCENE_IDS",
    "SUITE",
    "SCENE_UUID",
    "SCENE_SHA256",
    "NUREC_RUN",
    "SCENE_USDZ",
    "SCENE_MAP",
    "START_OFFSET_US",
    "SCENE_START_US",
    "HARMONIZER",
    "TRAFFIC",
    "WIZ_EXTRA",
    "DRIVER",
    "REQUIREMENT",
    "EGO",
    "RENDERER",
    "ATTENTION",
    "OPENSCENARIO",
    "OPENSCENARIO_TRACKS",
    "HARNESS",
    *SCENE_EDIT_ENV,
    *PLUGIN_ENV,
)
NAV_TEXT_RE = re.compile(r"[A-Za-z0-9 ,.:;!?()/%+-]{1,160}")
TRACK_PAIR_RE = re.compile(r"[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+")
TRACK_RE = re.compile(r"[A-Za-z0-9_.-]+")
# stages.py FORMATS SCENE_MAP (run-gpu.sh checks the object before each launch)
MAP_RE = re.compile(
    r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/(?:(?:datasets|runs)/[A-Za-z0-9._/-]+\.xodr|" + RC.L.MAP_XODR_KEY + ")"
)
NAV_TEXT_DRIVERS = {"alpamayo1_5", "alpamayo1_5_cfg_guidance", "alpamayo1_5_1cam"}
# One summary row per value of these columns (the mean over repeats)
SUMMARY_GROUP = ("label", "scene", "map", "start_us", "driver", "harmonizer", "traffic", "renderer")
# The Markdown summary's columns (the CSV keeps every metric)
DEFAULT_MD_METRICS = ["KPI", "KPI_at_fault", "collision_at_fault", "offroad", "progress_clipped_rel"]


# --- batch file -------------------------------------------------------------------------------------------
BATCH_SUFFIXES = (".yaml", ".yml", ".csv", ".json")  # the batch files, and the copy that ran (batch.<suffix>)
# Without PyYAML (scripts/flywheel/mini_yaml.py, shared with the Flywheel Spec)
_MY = L._load_flywheel("mini_yaml")
mini_yaml = _MY.mini_yaml
# shared with the reader of wizard-config.yaml (wizard_values)
_scalar, _strip_comment = _MY._scalar, _MY._strip_comment
# The rollout-facts.json that the GPU host writes per launch
FACTS = L._load_flywheel("rollout_facts")


def _hydra_key(override: str) -> str:
    """The Hydra key of a wizard override, cut as run_alpasim.sh wizard_choices cuts it (no + / ++ / ~, no =value / @pkg)."""
    return re.split(r"[=@ ]", override.lstrip("+~ "), maxsplit=1)[0]


def _split_list(v) -> list:
    if v is None or v == "":
        return []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return [x for x in re.split(r"[|\s]+", str(v).strip()) if x]


def _bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _read_doc(path: Path) -> dict:
    """A batch file as {"runs": [...], "defaults": {...}, ...}; CSV gives runs only. A .json file is the same document
    as JSON (the held-out batch that bin/flywheel.py verdict writes: no YAML parser needed)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".csv":
        return {
            "runs": [
                {k.strip(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(io.StringIO(text))
            ]
        }
    if path.suffix.lower() == ".json":
        try:
            doc = json.loads(text)
        except ValueError as e:
            raise ValueError(f"not JSON ({e})") from None
        if not isinstance(doc, dict) or not isinstance(doc.get("runs"), list):
            raise ValueError("JSON batch file needs a `runs:` list")
        return doc
    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(text)
    except ImportError:
        doc = mini_yaml(text)
    if isinstance(doc, list):
        doc = {"runs": doc}
    if not isinstance(doc, dict) or not isinstance(doc.get("runs"), list):
        raise ValueError("YAML batch file needs a `runs:` list")
    return doc


def load_batch(path: Path) -> list[dict]:
    doc = _read_doc(path)
    library = "library" in doc
    for key in ("gates", "gate_policy"):
        if key in doc and not library:
            raise ValueError(f"{key}: needs a library: block (docs/nurec-alpasim-extras.md §4)")
    allowed = FIELDS | (LIBRARY_ITEM_FIELDS if library else set())
    defaults = doc.get("defaults") or {}
    for key in ("uuid", "sha256"):
        if isinstance(defaults, dict) and key in defaults:
            raise ValueError(
                f"{key}: names the {'artifact' if key == 'uuid' else 'bytes'} of one scenario's scene, not a default"
            )
    items = []
    for i, r in enumerate(doc["runs"], 1):
        if not isinstance(r, dict):
            raise ValueError(f"item {i}: expected a mapping")
        merged = {**defaults, **{k: v for k, v in r.items() if v not in (None, "")}}
        unknown = set(merged) - allowed
        if unknown & LIBRARY_ITEM_FIELDS:
            raise ValueError(
                f"item {i}: {sorted(unknown & LIBRARY_ITEM_FIELDS)} only with a library: block "
                "(a YAML scenario library, docs/nurec-alpasim-extras.md §4)"
            )
        if unknown:
            raise ValueError(f"item {i}: unknown field(s) {sorted(unknown)} (allowed: {sorted(allowed)})")
        if r.get("consistency") and not r.get("drivers"):
            raise ValueError(f"item {i}: a consistency item names its own drivers, Alpamayo (1, 1.5), not the defaults")
        items.append(merged)
    return items


def load_library(path: Path, items: list[dict], runs: list[dict], split_path: Path | None = None) -> dict | None:
    """The checked scenario library of a batch file with a library: block (None for an ordinary batch). split_path
    replaces the library's split: (REPORT= uses the copy that ran)."""
    doc = _read_doc(path)
    return L.check_library(doc, items, runs, path, split_path) if "library" in doc else None


def expand(items: list[dict]) -> list[dict]:
    """scenes x drivers x repeats -> one run spec per launch."""
    runs = []
    # what launch() keeps from the operator's shell (not for a library scenario)
    stage_env = RC.stages().STAGES["alpasim"]["env"]
    shell = {k: v for k, v in os.environ.items() if k in stage_env and k not in LAUNCH_SET_KEYS}
    for i, it in enumerate(items, 1):
        scenes = _split_list(it.get("scenes"))
        if not scenes:
            raise ValueError(f"item {i}: `scenes` is empty")
        plugin = {env: str(it[f]).strip() for f, env in PLUGIN_FIELDS.items() if it.get(f) not in (None, "")}
        renderer = str(it.get("renderer") or RENDERER).strip()
        if renderer not in (RENDERER, *WORLD_MODEL_RENDERERS):
            raise ValueError(f"item {i}: renderer must be {' or '.join((RENDERER, *WORLD_MODEL_RENDERERS))}")
        world = renderer in WORLD_MODEL_RENDERERS
        # stages.py FORMATS ATTENTION and its needs rule
        attention = str(it.get("attention") or "").strip()
        if attention and (renderer != "sim-auto" or attention not in RC.stages().SIM_AUTO_ATTENTIONS):
            raise ValueError(
                f"item {i}: attention is {' or '.join(RC.stages().SIM_AUTO_ATTENTIONS)} on a renderer: sim-auto item"
            )
        drivers = driver_entries(it.get("drivers"), i) or ([] if plugin else ["vavam"])
        if plugin and not drivers:
            raise ValueError(f"item {i}: an item with driver_plugin names the plugin's driver(s) in drivers")
        bases = [L.driver_parts(d)[0] for d in drivers]
        bad = [] if plugin else [L.driver_parts(d)[0] for d in drivers if not L.candidate_of(d)]
        bad = [d for d in bad if d not in DRIVERS]
        if bad:
            raise ValueError(f"item {i}: unknown driver(s) {bad} ({sorted(DRIVERS)})")
        repeats = int(it.get("repeats") or 1)
        rollouts = int(it.get("rollouts") or 0)
        if repeats < 1 or rollouts < 0:
            raise ValueError(f"item {i}: repeats must be >= 1 and rollouts >= 0")
        extra = [x for x in str(it.get("wiz_extra") or "").split(";") if x.strip()]
        traffic = str(it.get("traffic") or "replay").strip()
        if traffic not in TRAFFIC_MODES:
            raise ValueError(f"item {i}: traffic must be replay, catk or track_idm")
        start = it.get("start_us")
        if start is not None and (isinstance(start, bool) or not START_US_RE.fullmatch(str(start).strip())):
            raise ValueError(f"item {i}: start_us must be us after the first rig pose (0 or a positive integer)")
        start = "" if start is None else str(start).strip()
        # a library scenario (its id is its label)
        scenario = it.get("id")
        if scenario is not None:
            if it.get("label") is not None:
                raise ValueError(f"item {i}: a library scenario's label is its id (drop label)")
            if len(scenes) != 1 or scenes[0].startswith("suite:"):
                raise ValueError(f"item {i}: a library scenario has exactly one scene, not a suite")
            if rollouts < 1:
                raise ValueError(f"item {i}: a library scenario needs rollouts >= 1 (on the item or in defaults)")
            refused = [
                x.strip()
                for x in extra
                if any(fnmatch.fnmatchcase(_hydra_key(x), pat) for pat in LIBRARY_WIZ_EXTRA_REFUSED)
            ]
            if refused:
                raise ValueError(
                    f"item {i}: a library scenario's wiz_extra may not set {refused}: use rollouts: and "
                    "start_us: (the batch sets the eval)"
                )
        uuid = it.get("uuid")
        if uuid is not None:
            if not isinstance(uuid, str) or not SCENE_UUID_RE.fullmatch(uuid):
                raise ValueError(
                    f"item {i}: uuid must be the artifact uuid of the scene's row in the pinned AlpaSim's "
                    "data/scenes/clip_catalog.csv (lower-case hex)"
                )
            if "SCENE_IDS" not in scene_env(scenes[0], i):
                raise ValueError(
                    f"item {i}: uuid pins an NVIDIA scene (clipgt-…); a scene of your own is its run's output"
                )
        sha256 = it.get("sha256")
        if sha256 is not None and (not isinstance(sha256, str) or not SCENE_SHA256_RE.fullmatch(sha256)):
            raise ValueError(
                f"item {i}: sha256 must be the 64 lower-case hex of the scene's bytes (run.json of the "
                "NuRec run: its usdz output; of an AlpaSim run: its scene input)"
            )
        consistency = it.get("consistency", False)
        if not isinstance(consistency, bool):
            raise ValueError(f"item {i}: consistency must be true or false")
        if plugin and (scenario is not None or consistency):
            raise ValueError(
                f"item {i}: a library scenario or a consistency item runs built-in drivers (no driver_plugin; "
                "the plugin of a Policy candidate is the driver entry {driver: <name>, policy_candidate: <run-id>})"
            )
        if drivers != bases and scenario is None:
            raise ValueError(
                f"item {i}: alpagym_run and policy_candidate go on a driver entry of a library scenario (an "
                "ordinary batch takes --alpagym-run or driver_plugin for every launch)"
            )
        if consistency:
            consistency_errors(it, i, scenario, scenes, drivers, extra, traffic)
        # length_s does not know a world model's step (one chunk of its frames)
        if world and (scenario is not None or consistency):
            raise ValueError(
                f"item {i}: a library scenario renders with nurec (validation scores), not {renderer}: drop "
                "renderer:, or move the item out of the library (an ordinary batch takes it)"
            )
        if world and it.get("length_s") not in (None, ""):
            raise ValueError(
                f"item {i}: length_s is for nurec items: {renderer} steps one chunk of its frames: drop length_s (a "
                "world-model item's rollout length is that of AlpaSim's preset)"
            )
        # A scene from your drives takes START_OFFSET_US, where the runner cuts it (D28)
        if world and start and not all(s.startswith(("nurec:", "s3://")) for s in scenes):
            raise ValueError(
                f"item {i}: start_us is for nurec items and scenes from your drives: {renderer} starts each rollout "
                "of an NVIDIA scene from its first frame: drop start_us, or put the NVIDIA scenes in an item of their "
                "own"
            )
        length_us = length_steps(it, i, drivers, plugin, consistency, extra)
        for x in extra:
            key = _hydra_key(x)
            if any(fnmatch.fnmatchcase(key, pat) for pat in WIZ_EXTRA_REFUSED):
                raise ValueError(
                    f"item {i}: run_alpasim.sh refuses wiz_extra {x.strip()!r} (use traffic: for the "
                    "traffic; the renderer and AlpaSim's networking are fixed: its service ports stay on the instance)"
                )
            if any(fnmatch.fnmatchcase(key, pat) for pat in WIZ_EXTRA_START_KEYS):
                raise ValueError(
                    f"item {i}: wiz_extra {x.strip()!r} would set the rollout start: set it with start_us: (the "
                    "START_OFFSET_US of a scene of your own, whose map check uses the same value, or the "
                    "SCENE_START_US of an NVIDIA scene with uuid:)"
                )
        if rollouts:
            extra.append(f"runtime.simulation_config.n_rollouts={rollouts}")
        edit = scene_edit_env(it, bases, i)
        for d in drivers if plugin else ():
            errs = DP.plugin_errors({**plugin, **edit, "DRIVER": d})
            if errs:
                raise ValueError(f"item {i}: " + "; ".join(errs))
        osc = openscenario_env(it, scenes, i)
        smap = str(it.get("map") or "").strip()
        if smap:
            if not MAP_RE.fullmatch(smap) or ".." in smap:
                raise ValueError(
                    f"item {i}: map must be s3://<artifacts-bucket>/datasets/.../<name>.xodr, "
                    "s3://<artifacts-bucket>/runs/.../<name>.xodr or the map.xodr of a dataset import "
                    "(s3://<artifacts-bucket>/maps/source=<source>/drive_id=<drive>/run_id=<run>/map.xodr)"
                )
            if len(scenes) != 1 or not scenes[0].startswith(("nurec:", "s3://")):
                raise ValueError(
                    f"item {i}: map goes with exactly one scene of your own (nurec:... or s3://...usdz): "
                    "a map is for one drive, and NVIDIA scenes carry their own"
                )
        for scene in scenes:
            env = {
                **scene_env(scene, i),
                **({"SCENE_MAP": smap} if smap else {}),
                **({"SCENE_UUID": uuid} if uuid else {}),
                **({"SCENE_SHA256": sha256} if sha256 else {}),
            }
            # Never in wiz_extra: the runner refuses another start key
            scene_extra = list(extra)
            if start and scene.startswith(("nurec:", "s3://")):
                env["START_OFFSET_US"] = start
            elif start:
                if not uuid:
                    raise ValueError(
                        f"item {i}: start_us on an NVIDIA scene needs uuid: (the start is a row of a scene-suite file "
                        "that names the one artifact; its row in the pinned AlpaSim's data/scenes/clip_catalog.csv)"
                    )
                if 0 < int(start) < SCENE_START_MIN_US:
                    raise ValueError(
                        f"item {i}: start_us {start} is under one camera shutter ({SCENE_START_MIN_US} us): use 0 "
                        f"(AUTO) or at least {SCENE_START_MIN_US}"
                    )
                env["SCENE_START_US"] = start
            if scenario is not None:
                scene_extra.append(LIBRARY_EVAL_OVERRIDE)
            if osc:
                # The S3 rules stay with run-gpu.sh, as for SCENE_USDZ
                errs = O.env_errors(
                    {
                        **{("NUREC_RUN" if k == "__repackaged__" else k): v for k, v in env.items()},
                        **edit,
                        **osc,
                        "TRAFFIC": traffic,
                        "WIZ_EXTRA": ";".join(scene_extra),
                        "EGO": "logged" if consistency else "closed",
                        "RENDERER": "recorded" if consistency else renderer,
                    }
                )
                if errs:
                    raise ValueError(f"item {i}: " + "; ".join(errs))
            for drv in drivers:
                # a world model steps by the runner's +chunking=8frame, not the driver's step
                step_us, native_steps = (
                    (None, None) if world else DRIVER_TIMING.get(L.driver_parts(drv)[0], (None, None))
                )
                drv_extra = list(scene_extra)
                if length_us:
                    # before the library's eval override, which comes last
                    tail = [LIBRARY_EVAL_OVERRIDE] if drv_extra[-1:] == [LIBRARY_EVAL_OVERRIDE] else []
                    drv_extra = drv_extra[: len(drv_extra) - len(tail)] + [
                        f"runtime.simulation_config.n_sim_steps={length_us // step_us}",
                        *tail,
                    ]
                wiz = [
                    *drv_extra,
                    *(
                        [DETERMINISM_OVERRIDE]
                        if scenario is not None and not consistency and L.driver_parts(drv)[0] in DETERMINISTIC_DRIVERS
                        else []
                    ),
                ]
                if world:  # the same rules as run-gpu.sh and Validate
                    errs = RC.stages().renderer_errors(
                        {
                            **shell,
                            **{("NUREC_RUN" if k == "__repackaged__" else k): v for k, v in env.items()},
                            **edit,
                            **osc,
                            **plugin,
                            "DRIVER": L.driver_parts(drv)[0],
                            "HARMONIZER": "1" if _bool(it.get("harmonizer", False)) else "0",
                            "TRAFFIC": traffic,
                            "WIZ_EXTRA": ";".join(wiz),
                            "RENDERER": renderer,
                        }
                    )
                    if errs:
                        raise ValueError(f"item {i}: " + "; ".join(errs))
                    try:  # the runner refuses a type only after the instance starts
                        RC.stages().instance_types(
                            "alpasim",
                            {"RENDERER": renderer, "ATTENTION": attention},
                            _split_list(it.get("types")) or None,
                        )
                    except ValueError as e:
                        raise ValueError(f"item {i}: {e}") from None
                for rep in range(1, repeats + 1):
                    runs.append(
                        {
                            "label": str(scenario if scenario is not None else it.get("label") or scene),
                            "scenario": "" if scenario is None else str(scenario),
                            "scene": scene,
                            "driver": drv,
                            "alpagym_run": L.driver_parts(drv)[1],
                            # its plugin values come from the candidate's record (resolve_candidates)
                            "policy_candidate": L.candidate_of(drv),
                            "repeat": rep,
                            "consistency": consistency,
                            "ego": "logged" if consistency else "closed",
                            "renderer": "recorded" if consistency else renderer,
                            "attention": attention,
                            "harmonizer": _bool(it.get("harmonizer", False)),
                            "traffic": traffic,
                            "start_us": start,
                            "wiz_extra": ";".join(wiz),
                            "requested_rollouts": rollouts,
                            "length_s": length_us / 1e6 if length_us else None,
                            "native_length_s": step_us * native_steps / 1e6 if step_us else None,
                            "types": " ".join(_split_list(it.get("types"))),
                            "scene_env": env,
                            "scene_edit": dict(edit),
                            "openscenario": dict(osc),
                            "plugin": dict(plugin),
                        }
                    )
    seen: dict = {}
    for r in runs:
        if seen.setdefault(r["driver"], r["plugin"]) != r["plugin"]:
            raise ValueError(
                f"driver {r['driver']!r} comes from two plugins or weights in one batch (stats.csv groups by "
                "driver): compare them in two batches"
            )
    for n, r in enumerate(runs, 1):
        r["n"] = n
    return runs


def driver_entries(v, i: int) -> list[str]:
    """An item's drivers as labels: a driver name, a mapping {driver: alpamayo1_5, alpagym_run: <run-id>} for the
    weights of that AlpaGym run (L.driver_label: alpamayo1_5@alpagym:<run-id>), or a mapping {driver: <name>,
    policy_candidate: <run-id>} for the driver plugin of that Policy candidate (<name>@candidate:<run-id>)."""
    out = []
    for x in v if isinstance(v, list) else _split_list(v):
        if not isinstance(x, dict):
            name = str(x).strip()
            # the label is an output: only the mapping form is input, with its driver and run ID checked
            if L.ALPAGYM_TAG in name or L.CANDIDATE_TAG in name:
                raise ValueError(
                    f"item {i}: AlpaGym weights and Policy candidates are the driver entries {{driver: "
                    f"{ALPAGYM_DRIVER}, alpagym_run: <run-id>}} and {{driver: <name>, policy_candidate: <run-id>}}, "
                    f"not the label {name!r}"
                )
            if name:
                out.append(name)
            continue
        if "policy_candidate" in x:
            cid = L.layout.run_id_of(str(x.get("policy_candidate") or "").strip())
            name = str(x.get("driver") or "").strip()
            if set(x) != CANDIDATE_ENTRY or not re.fullmatch(DP.FORMATS["DRIVER"], name):
                raise ValueError(
                    f"item {i}: a Policy candidate's driver entry is {{driver: <name>, policy_candidate: <run-id>}} "
                    f"(the driver config name of its plugin), not {x}"
                )
            if not L.layout.RUN_ID_RE.fullmatch(cid):
                raise ValueError(
                    f"item {i}: policy_candidate must be the run ID of a flywheel-candidate run (a ULID), not {cid!r}"
                )
            out.append(f"{name}{L.CANDIDATE_TAG}{cid}")
            continue
        gym = L.layout.run_id_of(str(x.get("alpagym_run") or "").strip())
        if set(x) != ALPAGYM_ENTRY or str(x.get("driver")).strip() != ALPAGYM_DRIVER:
            raise ValueError(
                f"item {i}: a driver entry mapping is {{driver: {ALPAGYM_DRIVER}, alpagym_run: <run-id>}} "
                f"(AlpaGym weights in the {ALPAGYM_DRIVER} driver, their export format), not {x}"
            )
        if not L.layout.RUN_ID_RE.fullmatch(gym):
            raise ValueError(f"item {i}: alpagym_run must be the run ID of an alpagym run (a ULID), not {gym!r}")
        out.append(L.driver_label(ALPAGYM_DRIVER, gym))
    return out


def length_steps(it: dict, i: int, drivers: list[str], plugin: dict, consistency: bool, extra: list[str]) -> int | None:
    """length_s of an item in us, or None (each driver runs its native length). Every driver of the item then runs
    that length: the batch sets its n_sim_steps from DRIVER_TIMING. Refused when a driver's step is unknown (a plugin,
    or a driver without an entry), when the length is not a whole number of a driver's steps, and with consistency or
    openscenario items or a wiz_extra that sets the length itself."""
    v = it.get("length_s")
    if v is None or v == "":
        return None
    if isinstance(v, bool) or not LENGTH_S_RE.fullmatch(str(v).strip()) or float(v) <= 0:
        raise ValueError(f"item {i}: length_s must be seconds above 0 (below 10000, at most 3 decimals)")
    length_us = round(float(v) * 1_000_000)
    if plugin:
        raise ValueError(f"item {i}: length_s needs a built-in driver: a plugin driver's step is unknown")
    if consistency or it.get("openscenario"):
        raise ValueError(f"item {i}: length_s is for closed-loop items without openscenario")
    if any(fnmatch.fnmatchcase(_hydra_key(x), pat) for x in extra for pat in LENGTH_KEYS):
        raise ValueError(f"item {i}: set the rollout length once, with length_s or in wiz_extra")
    for d in (L.driver_parts(x)[0] for x in drivers):
        if d not in DRIVER_TIMING:
            raise ValueError(
                f"item {i}: length_s: the step of driver {d} is unknown (known: {', '.join(sorted(DRIVER_TIMING))})"
            )
        step_us = DRIVER_TIMING[d][0]
        if length_us % step_us:
            raise ValueError(
                f"item {i}: length_s {float(v):g} s is not a whole number of {d}'s {step_us / 1e6:g} s steps"
            )
    return length_us


def length_text(run: dict) -> str:
    """The plan's length of a launch: 'length 50 s (native)', 'length 20 s (native 50 s, shortened by length_s)'."""
    got, native = run.get("length_s"), run.get("native_length_s")
    if got is None:
        return f"length {native:g} s (native)" if native else ""
    if native is None or native == got:
        return f"length {got:g} s"
    return f"length {got:g} s (native {native:g} s, {'shortened' if got < native else 'lengthened'} by length_s)"


def consistency_errors(
    it: dict, i: int, scenario, scenes: list[str], drivers: list[str], extra: list[str], traffic: str
) -> None:
    """A consistency: true item drives the logged path on NuRec and on the logged frames: only what both passes can
    hold equal (safety-evidence.md D3). Raises ValueError like every batch-file rule."""
    if scenario is None:
        raise ValueError(f"item {i}: consistency: true is a library scenario (a library: block and an id)")
    bad = [d for d in drivers if d not in RECORDED_DRIVERS]
    if bad:
        raise ValueError(
            f"item {i}: consistency runs Alpamayo (1, 1.5) drivers on the logged frames, not {bad} "
            "(VaVAM renders a virtual camera with no logged frame)"
        )
    if not re.fullmatch(r"nurec:[A-Za-z0-9._-]+(:last)?", scenes[0]):
        raise ValueError(
            f"item {i}: consistency needs a nurec:<run-id> scene, whose run.json names the logged clip "
            "(not :repackaged, an NVIDIA scene or a USDZ key)"
        )
    if it.get("asset_swap") or it.get("exclude_objects"):
        raise ValueError(f"item {i}: consistency shows the logged scene: no asset_swap / exclude_objects")
    if extra:
        raise ValueError(
            f"item {i}: consistency takes no wiz_extra (the recorded pass takes only the batch's rollouts "
            "and eval overrides)"
        )
    if it.get("requirements"):
        raise ValueError(f"item {i}: consistency results are reported, never gated: no requirements")
    if traffic != "replay":
        raise ValueError(f"item {i}: consistency replays the log: traffic must be replay")


def _id_list(v) -> list[str]:
    """'4:12,0:7' / '4:12|0:7' / ['4:12', '0:7'] -> ['4:12', '0:7'] (YAML may also give ints)."""
    items = v if isinstance(v, list) else [v]
    return [x for s in items for x in re.split(r"[,|\s]+", str(s).strip()) if x]


def scene_edit_env(it: dict, drivers: list[str], i: int) -> dict:
    """Scene-edit fields of one item -> runner env (empty = default AlpaSim, no patch)."""
    env: dict = {}
    raw = it.get("asset_swap")
    # YAML 1.1 reads an unquoted 4:12 as the base-60 int 252: track pairs must be strings
    if any(isinstance(x, int) and not isinstance(x, bool) for x in (raw if isinstance(raw, list) else [raw])):
        raise ValueError(
            f"item {i}: asset_swap {raw!r} was read as a number (YAML reads 4:12 as base 60); "
            'quote it: asset_swap: "4:12"'
        )
    swaps = _id_list(raw or [])
    excludes = _id_list(it.get("exclude_objects") or [])
    nav = str(it.get("nav_text") or "").strip()
    scale = str(it.get("asset_swap_scale") or "").strip()
    bad = [s for s in swaps if not TRACK_PAIR_RE.fullmatch(s)] + [e for e in excludes if not TRACK_RE.fullmatch(e)]
    if bad:
        raise ValueError(f"item {i}: bad track ID(s) {bad} (asset_swap original:replacement, exclude_objects id)")
    originals = [s.split(":")[0] for s in swaps]
    if any(o == s.split(":")[1] for o, s in zip(originals, swaps)) or len(set(originals)) != len(originals):
        raise ValueError(f"item {i}: asset_swap swaps a track with itself or more than once")
    if set(originals) & set(excludes):
        raise ValueError(f"item {i}: tracks {sorted(set(originals) & set(excludes))} are both swapped and excluded")
    if nav:
        if not NAV_TEXT_RE.fullmatch(nav):
            raise ValueError(f"item {i}: nav_text must be 1-160 letters, digits, spaces and , . : ; ! ? ( ) / % + -")
        other = sorted(set(drivers) - NAV_TEXT_DRIVERS)
        if other:
            raise ValueError(f"item {i}: nav_text needs Alpamayo (1.5) drivers, not {other}")
    if scale:
        if not re.fullmatch(r"[0-9]{1,2}(\.[0-9]{1,3})?", scale) or not 0.1 <= float(scale) <= 10:
            raise ValueError(f"item {i}: asset_swap_scale must be a number from 0.1 to 10")
        if not swaps:
            raise ValueError(f"item {i}: asset_swap_scale without asset_swap")
    if swaps:
        env["ASSET_SWAP"] = ",".join(swaps)
    if excludes:
        env["EXCLUDE_OBJECTS"] = ",".join(excludes)
    if nav:
        env["NAV_TEXT"] = nav
    if scale:
        env["ASSET_SWAP_SCALE"] = scale
    if env:
        env["SCENE_EDIT"] = "1"
    return env


def openscenario_env(it: dict, scenes: list[str], i: int) -> dict:
    """OpenSCENARIO fields of one item -> runner env (empty = no scenario). The binding names the tracks of one scene."""
    osc = str(it.get("openscenario") or "").strip()
    raw = it.get("openscenario_tracks")
    if not osc and raw in (None, "", []):
        return {}
    # As for asset_swap: YAML reads an unquoted 4:12 as an int
    if any(isinstance(x, int) and not isinstance(x, bool) for x in (raw if isinstance(raw, list) else [raw])):
        raise ValueError(
            f'item {i}: openscenario_tracks {raw!r} was read as a number; quote it: openscenario_tracks: "Lead:4"'
        )
    if len(scenes) != 1:
        raise ValueError(f"item {i}: openscenario goes with exactly one scene (its binding names that scene's tracks)")
    return {"OPENSCENARIO": osc, "OPENSCENARIO_TRACKS": ",".join(_id_list(raw or []))}


def edit_summary(edit: dict) -> str:
    return " ".join(f"{k.lower()}={v}" for k, v in edit.items() if k != "SCENE_EDIT")


def plugin_summary(plugin: dict) -> str:
    """A plugin run's wheel, weights and data as names with the first 12 hex of their pins ('' without a plugin)."""

    def one(key: str) -> str:
        uri, pin = plugin.get(key, ""), plugin.get(f"{key}_SHA256", "")
        return f"{key.lower()}={uri.rstrip('/').rsplit('/', 1)[-1]}{'@' + pin[:12] if pin else ''}" if uri else ""

    return " ".join(x for x in map(one, DP.PLUGIN_URI_KEYS) if x)


def variant(run: dict) -> str:
    """A run's scene edit, OpenSCENARIO and plugin values, as its label suffix ('' without any). A Policy candidate's
    plugin is no variant of the case: its driver label names it, so its case pairs with the other drivers' (deltas)."""
    return " ".join(
        x
        for x in (
            edit_summary(run.get("scene_edit") or {}),
            edit_summary(run.get("openscenario") or {}),
            "" if run.get("policy_candidate") else plugin_summary(run.get("plugin") or {}),
        )
        if x
    )


def _map(run: dict) -> str:
    return run["scene_env"].get("SCENE_MAP", "")


def _traffic(run: dict, sep: str) -> str:
    """' traffic=catk' for a run that does not replay the log (the default prints nothing)."""
    return "" if run["traffic"] == "replay" else f"{sep}traffic={run['traffic']}"


def _world(run: dict) -> bool:
    """A closed-loop launch of a world-model renderer: its own table and file (WORLD_MODEL_FILE)."""
    return not run.get("consistency") and run.get("renderer") in WORLD_MODEL_RENDERERS


def _renderer(run: dict, sep: str) -> str:
    """' renderer=omnidreams' for a world-model launch, with sim-auto's attention of the item (NuRec and a consistency
    launch print nothing here)."""
    if not _world(run):
        return ""
    return f"{sep}renderer={run['renderer']}" + (f"{sep}attention={run['attention']}" if run.get("attention") else "")


def scene_env(scene: str, i: int) -> dict:
    if scene.startswith("suite:"):
        return {"SUITE": scene[6:]}
    if scene.startswith("nurec:"):
        parts = scene.split(":")
        if len(parts) == 2 or (len(parts) == 3 and parts[2] == "last"):
            return {"NUREC_RUN": parts[1]}
        if len(parts) == 3 and parts[2] == "repackaged":
            return {"__repackaged__": parts[1]}
        raise ValueError(f"item {i}: bad scene '{scene}' (nurec:<run-id>[:last|:repackaged])")
    if scene.startswith("s3://"):
        return {"SCENE_USDZ": scene}
    if "," in scene or not re.fullmatch(r"[A-Za-z0-9_.\-]+", scene):
        raise ValueError(f"item {i}: bad scene ID '{scene}' (one scene per entry)")
    return {"SCENE_IDS": scene}


# --- AWS (read-only lookups + the operator's own S3 reads/writes) ----------------------------------------
def aws(*args: str, region: str | None) -> str:
    return subprocess.run(
        ["aws", *args, *(["--region", region] if region else [])], check=True, capture_output=True, text=True
    ).stdout


def gpu_bucket(region: str | None) -> str:
    """Artifacts bucket from the SSM contract (bin/lib/contract.sh: /pai-auto/artifacts/bucket)."""
    r = subprocess.run(
        ["bash", str(CONTRACT_SH), "get", "artifacts", "bucket"],
        capture_output=True,
        text=True,
        env={**os.environ, "PAI_REGION": region or ""},
    )
    b = r.stdout.strip()
    if r.returncode or not b:
        raise SystemExit("PhysicalAiAutoArtifacts not found (check REGION / credentials)")
    return b


def batch_lake(args) -> tuple[str, str] | None:
    """(bucket, Region) of the data lake of SRC_REGION (default the batch's Region): the catalogue of the batch's
    records. None, with the reason on stderr, when there is no PhysicalAiAutoDataLake there."""
    lake_region = os.environ.get("SRC_REGION") or args.region or ""
    r = (
        subprocess.run(
            ["bash", str(CONTRACT_SH), "get", "datalake", "bucket"],
            capture_output=True,
            text=True,
            env={**os.environ, "PAI_REGION": lake_region},
        )
        if lake_region
        else None
    )
    lake = r.stdout.strip() if r is not None and r.returncode == 0 else ""
    if not lake:
        print(
            f"ERROR: no PhysicalAiAutoDataLake in {lake_region or 'the data lake region'} (SRC_REGION): a start "
            "needs its register record: nothing started",
            file=sys.stderr,
        )
        return None
    return lake, lake_region


def batch_claim(args, run_id: str) -> tuple | None:
    """This process is the batch's one attempt: it claims the status record that allocate wrote (compute none: the
    operator's computer), before any launch. (store, attempt), or None with the reason on stderr: nothing starts."""
    got = batch_lake(args)
    if not got:
        return None
    store = RC.Boto3Store(*got)
    try:
        rec, _ = RC.claim(store, "alpasim-batch", run_id, compute={})
    except (RC.CatalogError, ValueError) as e:
        print(f"ERROR: the batch holds no claim of its status record ({e}): nothing started", file=sys.stderr)
        return None
    return store, rec["attempt"]


def batch_end(
    claimed: tuple | None,
    run_id: str,
    rc: int,
    body: bytes | None = None,
    bucket: str | None = None,
    region: str | None = None,
) -> bool:
    """The batch's final status, once. With its run.json (body: its bytes): run.json into batch_folder() with
    If-None-Match, then the status that it gives (run_catalog.finish). Without one (--no-upload, an interrupted batch):
    succeeded when every launch had its results (rc 0; 3, a library that is not PASS or NO-GO; 6, INCONCLUSIVE). False
    after a refusal (a WARNING), or on a dry run (claimed None)."""
    if claimed is None:
        return False
    store, attempt = claimed
    try:
        if body is not None:
            RC.finish(
                store,
                RC.Boto3Store(bucket, region),
                "alpasim-batch",
                run_id,
                attempt=attempt,
                run_json=json.loads(body),
                key=batch_folder(run_id) + "run.json",
                body=body,
            )
        else:
            RC.conclude(store, "alpasim-batch", run_id, attempt=attempt, succeeded=rc in (0, 3, 6))
    except (RC.CatalogError, ValueError) as e:
        print(f"WARNING: the batch's status record is not final: {e}", file=sys.stderr)
        return False
    return True


def batch_run_id(args, launches: int) -> str | None:
    """The batch's own run ID, its folder batch_folder(); its launches carry the label
    RUN_TAG=alpasim-batch:<run_id>. scripts/run_catalog.py allocate checks the clock and writes the register and status
    records in the data lake of SRC_REGION (--require-register: every start needs them); a dry run
    gets a preview ID. None when there is no PhysicalAiAutoDataLake there, or when allocate refuses (the reason is on
    stderr): nothing starts. batch_claim() then claims the status record and batch_end() finishes it."""
    if args.dry_run:
        return _catalog("new", capture_output=True, check=True).stdout.strip()
    got = batch_lake(args)
    if not got:
        return None
    lake, lake_region = got
    region = args.region or lake_region
    # args.parallel launches at a time (the canary alone first), each up to one AlpaSim run's wait
    rounds = (
        1 + math.ceil((launches - 1) / args.parallel) if canary(args, launches) else math.ceil(launches / args.parallel)
    )
    wait = rounds * RC.stages().max_wait_min("alpasim")
    p = _catalog(
        "allocate",
        "--bucket",
        lake,
        "--lake-region",
        lake_region,
        "--region",
        region,
        "--job",
        "alpasim-batch",
        "--wait-min",
        str(wait),
        "--launcher",
        "scripts/alpasim_batch.py",
        "--command",
        "launch alpasim-batch",
        "--backend",
        "ec2",
        "--require-register",
        stdout=subprocess.PIPE,
    )
    return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None


def _catalog(*args: str, **kw) -> subprocess.CompletedProcess:
    """scripts/run_catalog.py of this checkout with this Python (sys.executable, the interpreter of the CLI): the one
    program of this file that is not a literal name; an argv list, no shell."""
    # nosemgrep: dangerous-subprocess-use-audit - sys.executable with this checkout's run_catalog.py, no shell
    return subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "run_catalog.py"), *args], text=True, **kw)


def _numbers(d) -> dict:
    """The finite numbers of a metrics mapping whose names match L.METRIC_RE: the names come from a file that driver
    containers can write, and they reach CSV headers and the HTML report."""
    if not isinstance(d, dict):
        return {}
    return {
        k: v
        for k, v in d.items()
        if isinstance(k, str)
        and L.METRIC_RE.fullmatch(k)
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
    }


# AlpaSim's rollout verdict (aggregation/processing.py): a failed rollout's failure_reason is its error text
ROLLOUT_STATUSES = ("pass", "fail", "unscored")
REASON_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def parse_summary(doc) -> tuple[dict | None, list[dict]]:
    """results-summary.json -> (run-level means, per-rollout rows). One wizard launch = one run_uuid -> one row of
    run-level means in metrics_results (std columns dropped); rollouts[] holds one row per rollout, aggregated over time.
    A row is an error when it is not a mapping or carries metrics.error; a field of the wrong type reads as missing.
    A row's actors_seen says whether another road user was in its scored window (metric_contract.actors_seen: the null
    min_distance_to_obstacle_m, which the finite metrics leave out, is False). A row also keeps AlpaSim's scene_key (as
    clipgt_id) and rollout_id (the names of its videos/<scene>/<rollout>/ folder; rollout_facts.is_id), its status and
    its failure_reason (a word: a failed rollout's error text is left out). The means are {} (not None) for a readable
    file with empty rollouts[] and metrics_results: AlpaSim left out every rollout (a rollout that fails or is rejected
    is not listed), which the batch marks DROPPED."""
    if not isinstance(doc, dict):
        return None, []
    mr, ro = doc.get("metrics_results"), doc.get("rollouts")
    if ro == [] and mr == []:
        return {}, []
    first = mr[0] if isinstance(mr, list) and mr else None
    means = {k: v for k, v in _numbers(first).items() if not k.endswith("_std")}
    rows = []
    for x in ro if isinstance(ro, list) else []:
        m = x.get("metrics") if isinstance(x, dict) else None
        x = x if isinstance(x, dict) else {}
        rows.append(
            {
                "metrics": _numbers(m),
                "error": not isinstance(m, dict) or bool(m.get("error")),
                "actors_seen": L.MC.actors_seen(m),
                # scene_key as clipgt_id: the name that rollout_facts.py, mining.py and the rollout judge read
                **{
                    k: v
                    for k, v in (("clipgt_id", x.get("scene_key")), ("rollout_id", x.get("rollout_id")))
                    if FACTS.is_id(v)
                },
                **({"status": x["status"]} if x.get("status") in ROLLOUT_STATUSES else {}),
                **(
                    {"failure_reason": x["failure_reason"]}
                    if isinstance(x.get("failure_reason"), str) and REASON_RE.fullmatch(x["failure_reason"])
                    else {}
                ),
            }
        )
    return means or None, rows


def fetch_summary(folder: str, region: str | None) -> tuple[dict | None, list[dict]]:
    """folder: the launch's run folder, s3://<bucket>/<run folder>/"""
    return parse_summary(L.read_json_s3(folder + "aggregate/results-summary.json", region))


# Statuses that fail the batch (exit 1): failed, summary unreadable, every rollout dropped
LAUNCH_FAILED = ("FAIL", "NO_METRICS", "DROPPED")


# --- the cause of a launch that did not end OK (launch_cause; the names: L.LAUNCH_CAUSES) ---------------------------
LOG_TAIL = 256 * 1024  # tail of wizard-output.log, one ranged read
CAUSE_LINE_MAX = 200
# scripts/own_scene.sh checks before the wizard: a FAIL: from the scene's data, not the setup
PHASE_CAUSES = (
    ("map_or_route", re.compile(r"FAIL: (map check of |TRAFFIC=catk needs a map)")),
    (
        "scene_invalid",
        re.compile(
            r"FAIL: (own scene .* has no ego box|scene sha256 .* is not |.* needs the cameras .*, "
            r"which this scene does not have|--driver \S+ takes frames of at least)"
        ),
    ),
)
# AlpaSim's error texts at ALPASIM_REF (check them when the pin moves). A vector map load failure is also
# INVALID_SCENE, so the map rule comes first
LOG_CAUSES = (
    ("map_or_route", re.compile(r"failed to load vector map|route too far from original trajectory")),
    ("scene_invalid", re.compile(r"INVALID_SCENE:|No data source found for scene_id|OverflowError: Python integer")),
    ("gpu_memory", re.compile(r"CUDA out of memory|OutOfMemoryError")),
    ("service_start", re.compile(r"DEADLINE_EXCEEDED")),
)
JOBS_FAILED = re.compile(r"\d+ jobs failed:")
# Errors that AlpaSim retried (telemetry/rpc_wrapper.py, daemon/scheduler.py) give no cause: a retry can succeed
RETRIED = re.compile(r"; retrying in [0-9.]+s: |Retrying failed rollout: ")
# the wizard's timeout (rc 124), and a recorded pass past the billing guard's time
TIME_LIMIT = ("INCOMPLETE: rc=124 ", "FAIL: recorded frames: no time left")
STOP_NOTICE = re.compile(r"spot interruption notice|stopped the job|stopped while it waited")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def cause_line(text) -> str:
    """Display text of a log line, a phase or a reason: escape sequences and control characters removed, at most
    CAUSE_LINE_MAX characters. It stays untrusted text (the UI escapes it)."""
    return " ".join(_CONTROL.sub(" ", _ANSI.sub("", str(text or ""))).split())[:CAUSE_LINE_MAX]


def launch_cause(status: str, record=None, catalog=None, log: str | None = None) -> tuple[str, str] | None:
    """(cause, line) of a launch that did not end OK (LAUNCH_FAILED), None for another. The inputs: the batch's status
    of the launch, its run.json (failure.phase and the phases of timings), its status record (status and reason; the
    reason of run-gpu.sh for a launch that never started) and the last LOG_TAIL bytes of its wizard-output.log. The
    first rule that matches wins:
      no_capacity    the reason `never started: no capacity`
      interrupted    the status record is interrupted, or its reason is a Spot or stop notice
      map_or_route, scene_invalid   a scene check before the wizard (PHASE_CAUSES)
      setup          another FAIL: phase, and no wizard: phase (pins, downloads, the HF token or licence, the image)
      time_limit     INCOMPLETE: rc=124 (the wizard's timeout), or no time left for the recorded pass
      black_frames   DROPPED: AlpaSim left out every rollout (the log is not read; a rollout that fails or is
                     rejected is not listed)
      no_metrics     NO_METRICS: the run ended OK, so the errors in its log are ones that AlpaSim retried (the log
                     is not read)
      map_or_route, scene_invalid, gpu_memory, service_start   AlpaSim's error texts (LOG_CAUSES): in the failed jobs'
                     lines after the last `jobs failed:`, else anywhere in the log but the lines of a retried error
                     (RETRIED)
      rollout_error  `jobs failed:` without one of those
      unknown        none of these
    The line is the text that the rule matched (cause_line), for unknown the failure phase, the reason or that there
    is no run.json. The log can hold any container's text: a class is a hint, and its line says why."""
    if status not in LAUNCH_FAILED:
        return None
    rec = record if isinstance(record, dict) else {}
    cat = catalog if isinstance(catalog, dict) else {}
    reason = cause_line(cat.get("reason"))
    fail = rec.get("failure") if isinstance(rec.get("failure"), dict) else {}
    phase = fail["phase"] if isinstance(fail.get("phase"), str) else ""
    phases = (
        [t["phase"] for t in rec.get("timings") or [] if isinstance(t, dict) and isinstance(t.get("phase"), str)]
        if isinstance(rec.get("timings"), list)
        else []
    )
    if reason.startswith("never started: no capacity"):
        return "no_capacity", reason
    if cat.get("status") == "interrupted" or STOP_NOTICE.search(reason):
        return "interrupted", reason
    if phase.startswith("FAIL:"):
        hit = next((c for c, rx in PHASE_CAUSES if rx.match(phase)), None)
        if hit or not any(p.startswith("wizard:") for p in phases):
            return hit or "setup", cause_line(phase)
    timed = next((p for p in [phase, *phases] if p.startswith(TIME_LIMIT)), None)
    if timed:
        return "time_limit", cause_line(timed)
    if status == "DROPPED":
        return "black_frames", ""
    if status == "NO_METRICS":
        return "no_metrics", ""
    lines = (log or "").splitlines()
    end = next((i for i in range(len(lines) - 1, -1, -1) if JOBS_FAILED.search(lines[i])), None)
    # the failed jobs' lines, else the whole log newest first, less retried errors
    where = (
        [x for x in lines[end + 1 : end + 4] if "Scene " in x]
        if end is not None
        else [x for x in reversed(lines) if not RETRIED.search(x)]
    )
    for cause, rx in LOG_CAUSES:
        m = next((m for m in map(rx.search, where) if m), None)
        if m:
            return cause, cause_line(m.string[max(0, m.start() - 60) :])
    if end is not None:
        return "rollout_error", cause_line((where or [lines[end]])[0])
    return "unknown", cause_line(phase or reason) or (
        "" if rec else "no run.json: it did not start, or it stopped before its record"
    )


def fetch_failure(folder: str, run_id: str, region: str | None) -> tuple[dict | None, str | None]:
    """The evidence of a launch that did not end OK, in its folder (read only; untrusted): its
    run.json (None when it names another run) and the last LOG_TAIL bytes of its wizard-output.log."""
    doc = L.read_json_s3(folder + "run.json", region)
    ok = isinstance(doc, dict) and doc.get("stage") == "alpasim" and doc.get("run_id") == run_id
    return (doc if ok else None), L.read_tail_s3(folder + "wizard-output.log", region, LOG_TAIL)


def launch_status(store, run_id: str) -> dict | None:
    """A launch's status record in the catalogue (its status and reason), None without a store or a readable record.
    The local batch reads it with the operator's credentials; the Report job's role reads only alpasim-batch records."""
    if store is None or not run_id:
        return None
    try:
        return RC.read_status(store, "alpasim", run_id)[0]
    except (RC.CatalogError, ValueError):
        return None


def cause_counts(results: list[dict]) -> dict:
    """{cause: launches} in the order of L.LAUNCH_CAUSES, for gates.json and the batch's run.json (no metric value)."""
    got = [r.get("cause") for r in results]
    return {c: got.count(c) for c in L.LAUNCH_CAUSES if c in got}


# run.json params that tell what a launch actually ran (scripts/run_alpasim.sh), which the library checks or shows.
# graded_by: plugin code ran next to the metrics
RECORD_PARAMS = (
    "traffic",
    "renderer",
    "scene_has_map",
    "start_offset_us",
    "scene_start_us",
    "ego",
    "recorded_frames",
    "nre_frames",
    "openscenario_tracks",
    "time_aggregation",
    "driver",
    "harmonizer",
    "wiz_extra",
    "planner_delay_ms",
    "scene_tracks",
    "ground",
    "cameras",
    *(param for _, param in L.CANDIDATE_PINS),
    "graded_by",
)
# Values of the wizard-config.yaml that ran, which a library gate compares with the request
# (alpasim_library._executed_errors). Warm-up and actor filter are AlpaSim defaults that an upgrade can change, so one
# group must share them (alpasim_library.SAME_IN_GROUP)
EXECUTED_KEYS = {
    "n_rollouts": ("runtime", "simulation_config", "n_rollouts"),
    "n_sim_steps": ("runtime", "simulation_config", "n_sim_steps"),
    "control_timestep_us": ("runtime", "simulation_config", "control_timestep_us"),
    "planner_delay_us": ("runtime", "simulation_config", "planner_delay_us"),
    "parse_unstructured_debug_info": ("eval", "parse_unstructured_debug_info"),
    "force_gt_duration_us": ("runtime", "simulation_config", "force_gt_duration_us"),
    "skip_driver_during_force_gt": ("runtime", "simulation_config", "skip_driver_during_force_gt"),
    "min_traffic_duration_us": ("runtime", "simulation_config", "min_traffic_duration_us"),
}
SCENE_T0_RE = re.compile(r"[^@]+@t0=(AUTO|0|[1-9][0-9]{0,15})")


def executed_start(executed: dict | None, rows: list[dict]) -> None:
    """Adds start_us to the executed config: the rollout start that ran, in us after the first rig pose, or None.

    The start is a scene-suite row (policy_start_us, which the scene's results carry as the '@t0=' part of scene_key,
    <clip>@t0=<start>; AUTO: the earliest valid handoff = 0 here) and the policy takes over force_gt_duration_us after
    the recording start, so the start is policy_start_us minus the warm-up (force_gt_duration_us of the same
    wizard-config.yaml). None when the rollouts name more than one start, none, or a warm-up that is not a number (fail
    closed: a group's gate then reports it)."""
    if not isinstance(executed, dict):
        return
    got = {m.group(1) for x in rows if (m := SCENE_T0_RE.fullmatch(str(x.get("clipgt_id") or "")))}
    fgt = executed.get("force_gt_duration_us")
    start = None
    if got == {"AUTO"}:
        start = 0
    elif len(got) == 1 and next(iter(got)).isdigit() and isinstance(fgt, int) and not isinstance(fgt, bool):
        start = int(next(iter(got))) - fgt
        start = start if start >= 0 else None
    executed["start_us"] = start


WIZARD_KEY_RE = re.compile(r"( *)([A-Za-z_][A-Za-z0-9_]*):(?: (.*))?")


def wizard_values(text: str) -> dict:
    """EXECUTED_KEYS from the text of a wizard-config.yaml (block-style YAML as AlpaSim's wizard writes it): the scalar
    at each path, None where the path is absent. Standard library only: it follows the nesting of mapping keys by their
    indentation and skips list items and flow values, which none of these paths holds."""
    want = {path: name for name, path in EXECUTED_KEYS.items()}
    out = dict.fromkeys(EXECUTED_KEYS)
    stack: list[tuple[int, str]] = []
    in_list: int | None = None  # indentation of the skipped list item
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line.strip() or line.strip() in ("---", "..."):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if in_list is not None and indent > in_list:  # list item keys are not mapping paths
            continue
        in_list = None
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if line.lstrip(" ").startswith("-"):
            in_list = indent
            continue
        m = WIZARD_KEY_RE.fullmatch(line)
        if not m:  # a continuation line
            continue
        key, value = m.group(2), (m.group(3) or "").strip()
        path = (*(k for _, k in stack), key)
        if path in want and value and value not in ("null", "~"):
            try:
                out[want[path]] = _scalar(value.replace("_", "") if re.fullmatch(r"-?[0-9][0-9_]*", value) else value)
            except ValueError:
                # an escape in double quotes: the text reads as no number, so the gate fails closed
                out[want[path]] = value
        if not value:
            stack.append((indent, key))
    return out


def fetch_executed(folder: str, region: str | None) -> dict | None:
    """The AlpaSim config that the launch ran (EXECUTED_KEYS of wizard-config.yaml in its folder; untrusted): the
    gates use it only to fail closed. None when the file cannot be read or holds no n_rollouts."""
    text = L.read_text_s3(folder + "wizard-config.yaml", region)
    values = wizard_values(text) if text else None
    return values if values and values["n_rollouts"] is not None else None


def fetch_record(folder: str, iid: str, region: str | None) -> dict | None:
    """The launch's own claim of what it ran (the params of run.json in its folder; untrusted):
    the gates use it only to fail closed. A record that names another run reads as none."""
    doc = L.read_json_s3(folder + "run.json", region)
    if (
        not isinstance(doc, dict)
        or doc.get("stage") != "alpasim"
        or doc.get("run_id") != iid
        or not isinstance(doc.get("params"), dict)
    ):
        return None
    # instance_type: a relative gate compares both sides. time: read_results moves it to the launch, as a failed launch
    # has no record but may have a time
    compute = doc.get("compute") if isinstance(doc.get("compute"), dict) else {}
    return {
        **{k: doc["params"].get(k) for k in RECORD_PARAMS},
        "instance_type": compute.get("instance_type"),
        "alpagym_driver": alpagym_driver(doc),
        "scene_sha256": scene_sha256(doc),
        "harness": launch_harness(doc),
        "time": RM.run_time(doc),
    }


def scene_sha256(doc: dict) -> str | None:
    """The sha256 of the scene that a launch's run.json records (scripts/run_alpasim.sh: the input scene_usdz of a
    NuRec scene of this pipeline, scene:<id> of an NVIDIA scene); None unless the record names exactly one."""
    got = {
        e["sha256"]
        for e in doc.get("inputs") or []
        if isinstance(e, dict)
        and (e.get("name") == "scene_usdz" or str(e.get("name") or "").startswith("scene:"))
        and isinstance(e.get("sha256"), str)
        and SCENE_SHA256_RE.fullmatch(e["sha256"])
    }
    return next(iter(got)) if len(got) == 1 else None


def alpagym_driver(doc: dict) -> dict | None:
    """The AlpaGym weights that a launch's run.json records (input alpagym_driver, scripts/run_alpasim.sh): the run ID
    of the alpagym folder that holds the driver/ prefix, and the list: version of that prefix as the run identity hashes
    it (run_manifest.input_version; None when the listing is not complete). None without such an input."""
    e = next((e for e in doc.get("inputs") or [] if isinstance(e, dict) and e.get("name") == "alpagym_driver"), None)
    if e is None:
        return None
    _, _, key = str(e.get("uri") or "").removeprefix("s3://").partition("/")
    got = L.layout.parse_run_folder("artifacts", key)
    version, pinned = RM.input_version(e)
    return {
        "run_id": got["run_id"] if got and got["stage"] == "alpagym" and got["path"] == "driver/" else None,
        "identity": version if pinned and version.startswith("list:") else None,
    }


def batch_folder(run_id: str) -> str:
    """runs/stage=alpasim-batch/dt=<dt>/run_id=<run_id>/: the batch's own folder in the artifacts bucket
    (stacks/layout.py), which only the operator's credentials write."""
    return L.layout.run_prefix("alpasim-batch", run_id, "artifacts")


def launch_folder(r: dict, bucket: str) -> str:
    """s3://<bucket>/<folder>/ of a launch: the folder of its RUN_URI= line, else its run folder."""
    return f"s3://{bucket}/{r.get('prefix') or L.layout.run_prefix('alpasim', r['run_id'], 'artifacts')}"


# --- the baseline batch of a relative gate (safety-evidence.md D7) -----------------------------------------------
BATCH_COPY_RE = re.compile(r"batch\.(yaml|yml|csv|json)")


def _json_file(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fetch_baseline(run_id: str, bucket: str, region: str | None, dest: Path) -> Path:
    """A baseline batch run's folder (batch_folder(), read only) into dest: its run.json, runs.json, gates.json, the
    copy that ran and its split.csv. Raise ValueError when its run.json is not that batch's or a file does not read."""
    try:
        src = f"s3://{bucket}/{batch_folder(run_id)}"
    except ValueError:
        raise ValueError(f"{run_id!r} is neither a batch folder nor a batch run ID") from None
    record = L.read_json_s3(src + "run.json", region)
    if not isinstance(record, dict) or record.get("stage") != "alpasim-batch" or record.get("run_id") != run_id:
        raise ValueError(f"{src}run.json is unreadable or names another run")
    copy = next(
        (
            str(e.get("uri") or "").rsplit("/", 1)[-1]
            for e in record.get("inputs") or []
            if isinstance(e, dict) and e.get("name") == "batch_file"
        ),
        "",
    )
    if not BATCH_COPY_RE.fullmatch(copy):
        raise ValueError(f"{src}run.json names no batch.<yaml|yml|csv|json>, the copy that ran")
    params = record.get("params") if isinstance(record.get("params"), dict) else {}
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("runs.json", "gates.json", copy, *(["split.csv"] if params.get("split_seal") else [])):
        try:
            aws("s3", "cp", src + name, str(dest / name), "--quiet", region=region)
        except subprocess.CalledProcessError:
            raise ValueError(f"cannot read {src}{name}") from None
    (dest / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return dest


def load_baseline(d: Path) -> dict:
    """A baseline batch folder (a local batch directory, or fetch_baseline's copy) -> its run ID, what makes it
    comparable (pairs.IDENTITY, from the copy that ran, split.csv and the recorded metric contract) and its results.
    Raise ValueError when it is not the folder of a library batch with per-rollout results."""
    copies = [p for p in d.glob("batch.*") if p.suffix.lower() in BATCH_SUFFIXES]
    if len(copies) != 1:
        raise ValueError(f"{d}: expected one batch.<yaml|yml|csv|json>, the copy that ran")
    block = _read_doc(copies[0]).get("library")
    if not isinstance(block, dict):
        raise ValueError(f"{d}: the copy that ran has no library: block")
    split = None
    if block.get("split"):
        seals = L.load_split(d / "split.csv")["seals"]
        split = f"{block.get('set')} {seals.get(block.get('set'))}"
    gates, record = _json_file(d / "gates.json") or {}, _json_file(d / "run.json") or {}
    record = record if record.get("stage") == "alpasim-batch" else {}
    contract = ((gates.get("contract") or {}).get("version") if isinstance(gates.get("contract"), dict) else None) or (
        record.get("harness") or {}
    ).get("metric_contract")
    results = _json_file(d / "runs.json")
    if not isinstance(results, list) or not all(
        isinstance(r, dict) and {"scenario", "per_rollout", "record"} <= set(r) for r in results
    ):
        raise ValueError(
            f"{d}/runs.json has no per-rollout metrics or run.json records (a batch run before scenario libraries)"
        )
    return {
        "dir": d,
        "run_id": record.get("run_id") or gates.get("run_id"),
        "results": results,
        "identity": {
            "library name": block.get("name"),
            "library version": block.get("version"),
            "library sha256": _sha256(copies[0]),
            "split": split,
            "metric contract": None if contract is None else str(contract),
        },
    }


def library_identity(library: dict, sha256: str) -> dict:
    """pairs.IDENTITY of this batch: the library as it runs (sha256 of the file that runs, or of the copy that ran),
    its split seal and the metric contract that the batch reads the metrics with."""
    sp = library["split"]
    return {
        "library name": library["name"],
        "library version": library["version"],
        "library sha256": sha256,
        "split": f"{sp['set']} {sp['seal']}" if sp else None,
        "metric contract": str(L.CONTRACT["version"]),
    }


def check_baseline(base: dict, library: dict, sha256: str, source: str) -> None:
    """Refuse a baseline that is not comparable (ValueError): before any launch, and before --report gates."""
    diff = L.P.not_comparable(base["identity"], library_identity(library, sha256))
    if diff:
        raise ValueError(
            f"baseline {source} is not comparable (a relative gate needs the same library file, split "
            f"seal and metric contract): {'; '.join(diff)}"
        )


def baseline_folder(value: str, bucket: str | None, region: str | None, outdir: Path) -> Path:
    """--baseline: a local batch folder as it is, or a batch run ID fetched into <outdir>/baseline/."""
    p = Path(value)
    if p.is_dir():
        return p
    if bucket is None:
        raise ValueError(f"{value!r} is not a local folder, and a batch run ID needs the artifacts bucket")
    return fetch_baseline(value, bucket, region, outdir / "baseline")


# --- --reuse: rerun only the launches of an earlier batch that did not end OK --------------------------------------
# Harness keys that a reuse compares with the new launches' (_build.json of PhysicalAiAutoBase). The AlpaSim patches
# follow from the scripts and the request: recorded, not compared
HARNESS_KEYS = ("pins_sha256", "scripts_sha256", "candidate")
BUILD_KEY = "code/scripts/lineage/_build.json"
# What bin/run-gpu.sh adds to a launch's request: a NUREC_RUN's scene file
REQUEST_ADDED = {"NUREC_RUN": "SCENE_USDZ"}
# Batch-wide launch variables from this process's environment (--keep-steps, --reasoning-overlay, --cpu-decode): a
# reuse compares them too
BATCH_REQUEST = ("KEEP_STEPS", "REASONING_OVERLAY", "CPU_DECODE")


def launch_harness(doc) -> dict | None:
    """{pins_sha256, scripts_sha256, alpasim_patches, candidate} of a launch's run.json; None without a harness block."""
    h = doc.get("harness") if isinstance(doc, dict) else None
    return (
        {k: h.get(k) for k in ("pins_sha256", "scripts_sha256", "alpasim_patches", "candidate")}
        if isinstance(h, dict)
        else None
    )


def deployed_harness(bucket: str, region: str | None, candidate: str | None) -> dict:
    """HARNESS_KEYS of the new launches: the digests of the deployed scripts and pins (_build.json, read only) and the
    harness candidate. ValueError when _build.json has no digests: a reuse fails closed then."""
    build = L.read_json_s3(f"s3://{bucket}/{BUILD_KEY}", region)
    got = {k: build.get(k) if isinstance(build, dict) else None for k in HARNESS_KEYS[:2]}
    if not all(isinstance(v, str) and SCENE_SHA256_RE.fullmatch(v) for v in got.values()):
        raise ValueError(
            f"s3://{bucket}/{BUILD_KEY} has no scripts and pins digests, so the harness of the new launches "
            "is not known (deploy PhysicalAiAutoBase)"
        )
    return {**got, "candidate": candidate}


def same_request(run: dict, doc, harness: str | None) -> bool:
    """Whether a launch's run.json records the request of run: stages.request of its checked launch_env, as the stage
    machine's Validate makes it, with the BATCH_REQUEST values of this batch's environment; a launch from this computer
    also has the SCENE_USDZ of its NUREC_RUN (REQUEST_ADDED). Another value or key (a variable of the operator's
    shell): another launch."""
    st = RC.stages()
    env = {**launch_env(run, harness), **{k: os.environ[k] for k in BATCH_REQUEST if os.environ.get(k)}}
    try:
        want = json.loads(st.request("alpasim", st.validate_params("alpasim", env)))["params"]
    except st.InvalidInput:
        return False
    req = doc.get("request") if isinstance(doc, dict) else None
    got = req.get("params") if isinstance(req, dict) and req.get("stage") == "alpasim" else None
    added = {v for k, v in REQUEST_ADDED.items() if k in want}
    return isinstance(got, dict) and all(got.get(k) == v for k, v in want.items()) and set(got) - set(want) <= added


def reuse_read(
    run: dict, run_id: str, bucket: str, region: str | None, harness: str | None
) -> tuple[dict | None, str, dict | None]:
    """A launch of an earlier batch for run, from its folder (read only; claims of the launch): (its binding
    {run_id, run_json_sha256, summary_sha256}, "", its harness) when its run.json is a SUCCEEDED alpasim run of run_id
    with the request of run (same_request) and its results-summary.json has metrics, every requested rollout and no
    failed rollout (metrics.error); else (None, why, None). The two sha256 (stages.content_sha256) bind the launch to
    what was read: the batch reads both again after its launches, and so do Expand and the Report job of pai pipeline
    library."""
    folder = f"s3://{bucket}/{L.layout.run_prefix('alpasim', run_id, 'artifacts')}"
    doc = L.read_json_s3(folder + "run.json", region)
    if not (
        isinstance(doc, dict)
        and doc.get("stage") == "alpasim"
        and doc.get("run_id") == run_id
        and doc.get("status") == "SUCCEEDED"
    ):
        return None, f"alpasim/{run_id} has no run.json of a SUCCEEDED run", None
    if not same_request(run, doc, harness):
        return None, f"the request in the run.json of alpasim/{run_id} is not this launch's", None
    summary = L.read_json_s3(folder + "aggregate/results-summary.json", region)
    metrics, rows = parse_summary(summary)
    if not metrics or len(rows) < run["requested_rollouts"] or any(x["error"] for x in rows):
        return None, f"alpasim/{run_id} has no metrics, not every rollout, or a failed rollout", None
    st = RC.stages()
    return (
        {"run_id": run_id, "run_json_sha256": st.content_sha256(doc), "summary_sha256": st.content_sha256(summary)},
        "",
        launch_harness(doc),
    )


def reuse_plan(
    runs: list[dict],
    old: list,
    *,
    bucket: str,
    region: str | None,
    want: dict,
    harness: str | None,
    include_deterministic: bool = False,
) -> dict:
    """Which launches of an earlier batch of the same library file this batch takes (old: its runs.json). The launch
    of old with the number, scenario, scene, driver and repeat of a launch of runs is reused when it ended OK and
    reuse_read takes it. AlpaSim's verdict of a rollout (pass or fail) does not count: a rerun by outcome would bias the
    gates. A FAIL launch whose cause is the scene's data (L.SCENE_DATA_CAUSES) will fail again: it is skipped, unless
    include_deterministic; a launch that the earlier batch skipped is such a FAIL in its runs.json too
    (reused_results). The others run. ValueError when a reused launch ran on another harness than want (HARNESS_KEYS;
    a run.json without the digests fails closed; the message names the keys only: the run.json is the launch's
    claim). Returns {reused: [{n, run_id, run_json_sha256, summary_sha256}], skipped: [{n, cause}], run: [n],
    why: {n: why a launch that ended OK runs again}}."""
    by_n = {x.get("n"): x for x in old if isinstance(x, dict)}
    out: dict = {"reused": [], "skipped": [], "run": [], "why": {}}
    for r in runs:
        o = by_n.get(r["n"]) or {}
        same = all(o.get(k) == r[k] for k in ("scenario", "scene", "driver", "repeat"))
        if same and o.get("status") == "FAIL" and o.get("cause") in L.SCENE_DATA_CAUSES and not include_deterministic:
            out["skipped"].append({"n": r["n"], "cause": o["cause"]})
            continue
        rid = o.get("run_id")
        got = None
        if same and o.get("status") == "OK" and isinstance(rid, str) and L.layout.RUN_ID_RE.fullmatch(rid):
            got, why, h = reuse_read(r, rid, bucket, region, harness)
            h = h or {}
            if got is None:
                out["why"][r["n"]] = why
            elif any(h.get(k) != want[k] for k in HARNESS_KEYS):  # want has both digests: none fails closed
                keys = ", ".join(k for k in HARNESS_KEYS if h.get(k) != want[k])
                raise ValueError(
                    f"launch {r['n']} (alpasim/{rid}) ran on another harness than the new launches "
                    f"(another {keys}): run the library without --reuse"
                )
        if got is None:
            out["run"].append(r["n"])
        else:
            out["reused"].append({"n": r["n"], **got})
    return out


def plan_reuse(
    run_id: str,
    runs: list[dict],
    library: dict | None,
    sha256: str,
    *,
    bucket: str,
    region: str | None,
    harness: str | None,
    include_deterministic: bool = False,
) -> dict:
    """--reuse <batch run ID>: the earlier batch's folder (read only, as a baseline's: fetch_baseline), refused when it
    ran another library file, split seal or metric contract (pairs.IDENTITY), then reuse_plan against the harness of
    the new launches (deployed_harness) with batch: its run ID. ValueError when refused, or when nothing is left to
    run (--report gates a batch folder again)."""
    if not library:
        raise ValueError("it takes the launches of a scenario library (a library: block)")
    with tempfile.TemporaryDirectory(prefix="pai-batch-reuse-") as d:
        old = load_baseline(fetch_baseline(run_id, bucket, region, Path(d)))
    diff = L.P.not_comparable(old["identity"], library_identity(library, sha256))
    if diff:
        raise ValueError(
            f"alpasim-batch/{run_id} ran another library file, split seal or metric contract: {'; '.join(diff)}"
        )
    plan = reuse_plan(
        runs,
        old["results"],
        bucket=bucket,
        region=region,
        want=deployed_harness(bucket, region, harness),
        harness=harness,
        include_deterministic=include_deterministic,
    )
    if not plan["run"]:
        raise ValueError(f"every launch of alpasim-batch/{run_id} is reused or will fail again: nothing to run")
    return {**plan, "batch": run_id}


def reuse_lines(plan: dict, runs: list[dict]) -> list[str]:
    """The plan's lines of --reuse: k of n reused, m to run, and why each launch that ended OK or is skipped runs or
    not."""
    by_n = {r["n"]: r for r in runs}
    tag = lambda n: f"launch {n} {by_n[n]['label']} {by_n[n]['driver']} #{by_n[n]['repeat']}"  # noqa: E731
    skipped = f", {len(plan['skipped'])} skipped" if plan["skipped"] else ""
    lines = [
        f"reuse alpasim-batch/{plan['batch']}: {len(plan['reused'])} of {len(runs)} launches reused, "
        f"{len(plan['run'])} to run{skipped} (the same library file, split seal, metric contract and harness)"
    ]
    lines += [
        f"  {tag(x['n'])}: will fail again (the scene's data, {x['cause']}): skipped (--include-deterministic runs it)"
        for x in plan["skipped"]
    ]
    lines += [f"  {tag(n)}: runs again: {why}" for n, why in plan["why"].items()]
    return lines


def reused_results(runs: list[dict], plan: dict) -> list[dict]:
    """The results of the launches that the plan took from the earlier batch, before read_results: each reused launch
    OK with its run ID, reused_from (the earlier batch) and reused (its binding, which read_results checks again);
    each skipped launch FAIL with its cause of the earlier batch and skipped_from, without a run ID (it did not run).
    So runs.json, launch_causes and the next --reuse of this batch see the skipped launches too."""
    by_n = {x["n"]: x for x in plan["reused"]}
    skipped = {x["n"]: x["cause"] for x in plan["skipped"]}
    line = f"skipped: the scene's data failed it in alpasim-batch/{plan['batch']} (--include-deterministic runs it)"
    return [
        {
            **r,
            "rc": 0,
            "status": "OK",
            "run_id": by_n[r["n"]]["run_id"],
            "prefix": "",
            "instance": "",
            "bucket": "",
            "reused_from": plan["batch"],
            "reused": {k: by_n[r["n"]][k] for k in RC.stages().REUSE_KEYS[2:]},
        }
        if r["n"] in by_n
        else {
            **r,
            "rc": 1,
            "status": "FAIL",
            "run_id": "",
            "prefix": "",
            "instance": "",
            "bucket": "",
            "skipped_from": plan["batch"],
            "cause": skipped[r["n"]],
            "cause_line": line,
        }
        for r in runs
        if r["n"] in by_n or r["n"] in skipped
    ]


def check_independent(base: dict, run_ids, source: str) -> None:
    """Refuse a baseline that ran a launch of this batch (ValueError): a launch that --reuse takes from it, or from a
    batch that took it from the baseline. The relative gate pairs the rollouts of the two batches by scenario, driver,
    repeat and rollout: the same run on both sides is a pair with a delta of 0, so the gate would lean to no
    difference (it takes the two batches as independent draws)."""
    shared = {r.get("run_id") for r in base["results"] if isinstance(r, dict) and r.get("run_id")} & set(run_ids)
    if shared:
        raise ValueError(
            f"baseline {source} ran {len(shared)} of the launches of this batch (--reuse): a relative "
            "gate would pair those runs with themselves; take a baseline that this batch does not reuse"
        )


def check_reused(results: list[dict], bucket: str | None, region: str | None, harness: str | None) -> None:
    """After the launches: a reused launch stays OK only with the run.json and results-summary.json that the plan read
    (reuse_read again: their sha256 and its request) and the harness of this batch's own launches (their run.json,
    HARNESS_KEYS). Else FAIL, cause unknown with the reason."""
    own = {
        tuple(((r.get("record") or {}).get("harness") or {}).get(k) for k in HARNESS_KEYS)
        for r in results
        if not r.get("reused_from") and r["status"] == "OK" and isinstance(r.get("record"), dict)
    }
    for r in (r for r in results if r.get("reused_from") and r["status"] == "OK"):
        got, why, h = reuse_read(r, r["run_id"], bucket, region, harness) if bucket else (None, "no bucket", None)
        if got is not None and any(got[k] != v for k, v in r["reused"].items()):
            why = f"the run.json or results-summary.json of alpasim/{r['run_id']} changed since the plan"
        elif got is not None and own and own != {tuple((h or {}).get(k) for k in HARNESS_KEYS)}:
            why = f"alpasim/{r['run_id']} ran on another harness than this batch's launches"
        elif got is not None:
            continue
        r.update(
            status="FAIL",
            cause="unknown",
            cause_line=cause_line("reused: " + why),
            metrics=None,
            per_rollout=[],
            record=None,
            executed=None,
        )
        say(f"[{r['n']}] reused launch refused: {why}")


# --- execution ---------------------------------------------------------------------------------------------
PRINT_LOCK = threading.Lock()


def say(msg: str) -> None:
    with PRINT_LOCK:
        print(msg, flush=True)


def launch_env(run: dict, harness: str | None = None) -> dict:
    """The launch variables of one launch (the runner env of pai-auto-stage-alpasim and bin/run-gpu.sh; TYPES apart):
    the scene, its edits, OpenSCENARIO, the plugin, the driver (the AlpaGym weights of a driver entry: ALPAGYM_RUN),
    the harmonizer, traffic, wiz_extra, a consistency launch's EGO and RENDERER and a world model's RENDERER (with
    sim-auto's ATTENTION when the item names it).
    bin/pipeline_library.py puts the same values into the library machine's input, and --collect checks them again
    against the library's copy."""
    env = {k: v for k, v in run["scene_env"].items() if not k.startswith("__")}
    env.update(run.get("scene_edit") or {})
    env.update(run.get("openscenario") or {})
    env.update(run.get("plugin") or {})
    drv, gym = L.driver_parts(run["driver"])
    env.update(
        {
            "DRIVER": drv,
            "HARMONIZER": "1" if run["harmonizer"] else "0",
            "TRAFFIC": run["traffic"],
            "WIZ_EXTRA": run["wiz_extra"],
        }
    )
    if gym:
        env["ALPAGYM_RUN"] = gym  # run-gpu.sh checks the run's driver/ before the launch
    if harness:
        env["HARNESS"] = harness  # a harness candidate's pins (run-gpu.sh checks its record)
    if run.get("consistency"):
        env.update(EGO=run["ego"], RENDERER=run["renderer"])
    elif run["renderer"] in WORLD_MODEL_RENDERERS:
        env["RENDERER"] = run["renderer"]
        if run.get("attention"):  # sim-auto's attention (expand checked it)
            env["ATTENTION"] = run["attention"]
    return env


def launch(run: dict, args, outdir: Path, total: int, label: str | None = None) -> dict:
    # a library scenario tests only its named driver: no trained weights from the shell, no planner delay (gates need 0)
    trained = ("ALPAGYM_RUN", "DRIVER_CKPT_S3", "A2E_CHECKPOINT_RUN", "PLANNER_DELAY_MS") if run.get("scenario") else ()
    env = {k: v for k, v in os.environ.items() if k not in (*LAUNCH_SET_KEYS, *trained)}
    env.update(launch_env(run, getattr(args, "harness", None)))
    if run["types"]:
        env["TYPES"] = run["types"]
    if args.region:
        env["REGION"] = args.region
    if args.parallel > 1:
        env["FORCE"] = "1"  # several instances from the same launch template at once (run-gpu.sh guard)
        # a capacity reservation takes one launch at a time (bin/lib/launch.sh pai_reservation)
        env["RESERVATION"] = "none"
    if args.dry_run:
        env["DRY_RUN"] = "1"
    if label:
        env["RUN_TAG"] = label  # register record label and RunLabel cost tag
    tag = f"[{run['n']}/{total} {run['label']} {run['driver']} #{run['repeat']}]"
    log = outdir / f"run-{run['n']:03d}.log"
    say(
        f"{tag} start: scene={run['scene']}{' map=' + _map(run) if _map(run) else ''}"
        f"{' start_us=' + run['start_us'] if run['start_us'] else ''}"
        f"{' harmonizer' if run['harmonizer'] else ''}{_traffic(run, ' ')}{_renderer(run, ' ')}"
        f"{' wiz_extra=' + run['wiz_extra'] if run['wiz_extra'] else ''}"
        f"{' scene edit: ' + edit_summary(run['scene_edit']) if run.get('scene_edit') else ''}"
        f"{' ' + edit_summary(run['openscenario']) if run.get('openscenario') else ''}"
        f"{' ' + plugin_summary(run['plugin']) if run.get('plugin') else ''}"
        f"{' consistency (EGO=logged RENDERER=recorded)' if run.get('consistency') else ''}"
    )
    iid = rid = bucket = uri = unstarted = None
    # R-CONF: a batch that prints no value echoes no runner result line either (run-*.log keeps them)
    echo = _echo_filter(args) if args.parallel == 1 else None
    with open(log, "w", encoding="utf-8") as f:
        # /bin/bash: the interpreter of run-gpu.sh's #!/bin/bash
        p = subprocess.Popen(
            ["/bin/bash", str(RUN_GPU), "alpasim"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            cwd=REPO,
        )
        for line in p.stdout:  # type: ignore[union-attr]
            f.write(line)
            # First match only: the runner's log that follows (plugin hook output too) can print lines of the same shape
            m = re.match(r"launched (i-[0-9a-f]+) ", line)
            if m and iid is None:
                iid = m.group(1)
                say(f"{tag} launched {iid}")
            # the run ID and its folder: a relaunch keeps them
            m = re.fullmatch(r"RUN_ID=([A-Za-z0-9_-]{1,80})", line.rstrip("\n"))
            if m and rid is None:
                rid = m.group(1)
            m = re.fullmatch(r"RUN_URI=s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/(\S{1,1024})", line.rstrip("\n"))
            if m and uri is None:
                uri = m.group(1)
            m = re.search(r"\bbucket=(\S+)", line)
            if m and line.startswith("job=") and bucket is None:
                bucket = m.group(1)
            # no instance started: run-gpu.sh's reason, as in the run's status record
            if iid is None and unstarted is None and line.startswith("ERROR: no capacity for: "):
                unstarted = "never started: " + cause_line(line.removeprefix("ERROR: "))
            if args.parallel == 1:
                for out in [line] if echo is None else [x + "\n" for x in echo([line.rstrip("\n")])]:
                    sys.stdout.write(out)
        rc = p.wait()
    status = "FAIL" if rc != 0 else ("DRY_RUN" if args.dry_run else "OK")
    say(f"{tag} {status} (rc={rc}, log {log})")
    # RUN_URI= only when it is an alpasim folder of this run ID; main() reads it in the contract bucket
    got = L.layout.parse_run_folder("artifacts", uri) if uri and rid else None
    prefix = got["prefix"] if got and not got["path"] and (got["stage"], got["run_id"]) == ("alpasim", rid) else ""
    return {
        **run,
        "rc": rc,
        "status": status,
        "run_id": rid or "",
        "prefix": prefix,
        "instance": iid or "",
        "bucket": bucket or "",
        **({"unstarted": unstarted} if unstarted else {}),
    }


# --- report --------------------------------------------------------------------------------------------------
def fmt(v) -> str:
    return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def _write_csv(path: Path, columns: tuple, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows([fmt(r[c]) for c in columns] for r in rows)


def _summary_rows(groups: dict, metric_names: list[str], shown: list[str]) -> tuple[list[str], list[list]]:
    """One row per group (SUMMARY_GROUP values -> launches): the Markdown table of the `shown` metrics, and the CSV
    rows of every metric (the mean over the launches with metrics)."""
    head = [*SUMMARY_GROUP, "runs ok", *shown]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    rows = []
    for key, rs in groups.items():
        ok = [r for r in rs if r.get("metrics")]
        means = {
            k: (sum(r["metrics"][k] for r in ok if k in r["metrics"]) / max(1, sum(1 for r in ok if k in r["metrics"])))
            if any(k in r["metrics"] for r in ok)
            else None
            for k in metric_names
        }
        runs_ok = f"{len(ok)}/{len(rs)}"
        cells = dict(zip(SUMMARY_GROUP, key))
        rows.append([*cells.values(), runs_ok] + [fmt(means[k]) for k in metric_names])
        cells["harmonizer"] = "on" if cells["harmonizer"] else "off"  # the CSV keeps 0/1
        lines.append(
            "| " + " | ".join(str(v) for v in [*cells.values(), runs_ok, *(fmt(means[k]) for k in shown)]) + " |"
        )
    return lines, rows


def write_reports(
    results: list[dict],
    outdir: Path,
    md_metrics: list[str],
    meta: list[tuple[str, str]] | None = None,
    gates: dict | None = None,
    consistency: list[dict] | None = None,
) -> tuple[Path, Path]:
    """runs.csv, summary.csv, summary.md, stats.csv, deltas.csv and report.html in outdir. `meta`: the report header
    (batch file, sha256, time); `gates`: a library's gates.json, whose tables go into summary.md and the report;
    `consistency`: the rows of consistency.csv, likewise. Summaries and statistics take closed-loop launches only (a
    consistency launch's metrics are the logged-frames pass), of NuRec: the launches of a world-model renderer go to
    WORLD_MODEL_FILE and a table of their own under WORLD_MODEL_TITLE. runs.csv lists every launch. summary.md and the
    report add the batch's own measures (L.own_stats: comfort against the log, advisory) when the rollouts have them."""
    metric_names = sorted({k for r in results for k in (r.get("metrics") or {})})
    base = [
        "n",
        "label",
        "scene",
        "driver",
        "repeat",
        "harmonizer",
        "traffic",
        "renderer",
        "ego",
        "scene_edit",
        "openscenario",
        "plugin",
        "map",
        "start_us",
        "status",
        "run_id",
        "instance",
        "s3",
    ]
    launches = [
        [
            r["n"],
            r["label"],
            r["scene"],
            r["driver"],
            r["repeat"],
            int(r["harmonizer"]),
            r["traffic"],
            r["renderer"],
            r.get("ego", "closed"),
            edit_summary(r.get("scene_edit") or {}),
            edit_summary(r.get("openscenario") or {}),
            plugin_summary(r.get("plugin") or {}),
            _map(r),
            r["start_us"],
            r["status"],
            r.get("run_id", ""),
            r["instance"],
            r.get("s3", ""),
        ]
        for r in results
    ]
    runs_csv = outdir / "runs.csv"
    with open(runs_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(base + metric_names)
        for row, r in zip(launches, results):
            m = r.get("metrics") or {}
            w.writerow(row + [fmt(m.get(k)) for k in metric_names])
    # world-model launches get their own table and file (WORLD_MODEL_FILE)
    groups: dict = {}
    world: dict = {}
    for r in (r for r in results if not r.get("consistency")):
        label = r["label"] + (f" [{variant(r)}]" if variant(r) else "")
        cols = {**r, "label": label, "map": _map(r), "harmonizer": int(r["harmonizer"])}
        (world if _world(r) else groups).setdefault(tuple(cols[c] for c in SUMMARY_GROUP), []).append(r)
    shown = [k for k in md_metrics if k in metric_names] or metric_names[:6]
    lines, summary_rows = _summary_rows(groups, metric_names, shown)
    world_lines, world_rows = _summary_rows(world, metric_names, shown)
    summary_csv = outdir / "summary.csv"
    for path, rows in ((summary_csv, summary_rows), *([(outdir / WORLD_MODEL_FILE, world_rows)] if world else [])):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([*SUMMARY_GROUP, "runs_ok"] + metric_names)
            w.writerows(rows)
    # the scenario mean is the unit; traffic modes and renderers stay apart here too
    cases = [(dict(zip(SUMMARY_GROUP, key)), rs) for key, rs in groups.items()]
    stats, deltas = L.stats(cases), L.deltas(cases)
    _write_csv(outdir / "stats.csv", L.STATS_COLUMNS, stats)
    _write_csv(outdir / "deltas.csv", L.DELTA_COLUMNS, deltas)
    unequal = sorted(
        {
            f"{r['driver_a']} {r['length_a_s']} s vs {r['driver_b']} {r['length_b_s']} s"
            for r in deltas
            if r["comparable"] == "no"
        }
    )
    length_note = f"{L.LENGTH_NOTE} Not comparable here: {'; '.join(unequal)}." if unequal else ""
    # the batch's own comfort measures, advisory: NuRec launches only
    own = L.own_stats([r for r in results if not _world(r)])
    md = outdir / "summary.md"
    md.write_text(
        "# AlpaSim batch summary\n\nMean of the per-run AlpaSim aggregate over repeats "
        "(aggregate/results-summary.json); runs with replayed and reactive traffic, or from another "
        "renderer, are never averaged together. All metrics: summary.csv / runs.csv.\n\n"
        + (length_note + "\n\n" if length_note else "")
        + "\n".join(lines)
        + "\n"
        + (f"\n## {WORLD_MODEL_TITLE}\n\n{WORLD_MODEL_NOTE}\n\n" + "\n".join(world_lines) + "\n" if world else "")
        + (L.gates_markdown(gates) if gates else "")
        + (L.consistency_markdown(consistency) if consistency is not None else "")
        + (L.own_markdown(own) if own else ""),
        encoding="utf-8",
    )
    # static HTML: every value escaped, no script, no external resource
    notes = [
        L.CONFIDENTIAL,
        *([L.CATK_WARNING] if any(r["traffic"] == "catk" for r in results) else []),
        *([length_note] if length_note else []),
    ]
    if gates:
        lib = gates["library"]
        meta = [
            *(meta or []),
            ("library", f"{lib['name']}@{lib['version']} sha256 {lib['sha256']}"),
            ("status", gates["status"]),
        ]
        notes += [
            gates["note"],
            L.split_line(gates),
            *L.count_lines(gates),
            f"ODD values without a scenario: {', '.join(L.coverage_gaps(gates)) or 'none'}",
        ]
    tables = [
        (
            "Summary (mean over repeats of the run-level means)",
            [*SUMMARY_GROUP, "runs_ok", *metric_names],
            summary_rows,
        ),
        (
            "Statistics per driver and metric (one value per case)",
            L.STATS_COLUMNS,
            [[fmt(r[c]) for c in L.STATS_COLUMNS] for r in stats],
        ),
        (
            "Paired deltas (driver_b - driver_a on the same cases)",
            L.DELTA_COLUMNS,
            [[fmt(r[c]) for c in L.DELTA_COLUMNS] for r in deltas],
        ),
        *([(WORLD_MODEL_TITLE, [*SUMMARY_GROUP, "runs_ok", *metric_names], world_rows)] if world else []),
        *(L.gate_tables(gates) if gates else []),
        *(
            [
                (
                    "Log-to-sim consistency (reported, never gated)",
                    list(L.CONSISTENCY_COLUMNS),
                    [[fmt(r[c]) for c in L.CONSISTENCY_COLUMNS] for r in consistency],
                )
            ]
            if consistency is not None
            else []
        ),
        *(
            [
                (
                    "The batch's own measures (not AlpaSim's): comfort against the log, advisory",
                    list(L.OWN_COLUMNS),
                    [[fmt(r[c]) for c in L.OWN_COLUMNS] for r in own],
                )
            ]
            if own
            else []
        ),
        ("Launches", base, launches),
    ]
    if consistency is not None:
        notes.append(L.CONSISTENCY_NOTE)
    if world:
        notes.append(WORLD_MODEL_NOTE)
    if own:
        notes.append(L.OWN_NOTE)
    (outdir / "report.html").write_text(
        L.html_report("AlpaSim batch report", meta or [], tables, notes), encoding="utf-8"
    )
    return summary_csv, md


def scene_tracks(library: dict | None, bucket: str | None, region: str | None) -> dict | None:
    """NuRec run ID -> the scene_tracks param of its run.json (read only; scripts/run_nurec.sh), None for a run.json
    that does not read, names another run or records none: the library plan's evidence line. None without a bucket
    (the plan reads nothing)."""
    if not library or not bucket:
        return None
    out: dict = {}
    for sc in library["scenarios"]:
        key = L.profile_key(sc["scene"])
        rid = key.removeprefix("nurec:")
        if sc["consistency"] or not key.startswith("nurec:") or rid in out:
            continue
        doc = L.run_json(bucket, "nurec", rid, region)[1]
        ok = (
            isinstance(doc, dict)
            and doc.get("stage") == "nurec"
            and doc.get("run_id") == rid
            and isinstance(doc.get("params"), dict)
        )
        n = doc["params"].get("scene_tracks") if ok else None
        out[rid] = int(n) if isinstance(n, str) and n.isdigit() else None
    return out


def print_plan(runs: list[dict], library: dict | None, path: Path, tracks: dict | None = None) -> None:
    """The plan's lines; tracks: the NuRec scenes' track counts (scene_tracks) for the evidence line, None when the
    plan reads no run.json (--plan)."""
    print(f"{len(runs)} run(s) from {path}:")
    for r in runs:
        print(
            f"  {r['n']:3d}  {r['label']:<24} {r['scene']:<48} {r['driver']:<26} #{r['repeat']}"
            f"{'  map=' + _map(r) if _map(r) else ''}{'  start_us=' + r['start_us'] if r['start_us'] else ''}"
            f"{'  harmonizer' if r['harmonizer'] else ''}{_traffic(r, '  ')}{_renderer(r, '  ')}"
            f"{'  ' + r['wiz_extra'] if r['wiz_extra'] else ''}"
            f"{'  ' + length_text(r) if length_text(r) else ''}"
            f"{'  scene edit: ' + edit_summary(r['scene_edit']) if r['scene_edit'] else ''}"
            f"{'  ' + edit_summary(r['openscenario']) if r['openscenario'] else ''}"
            f"{'  ' + plugin_summary(r['plugin']) if r.get('plugin') else ''}"
            f"{'  consistency: logged path on NuRec, then logged frames' if r['consistency'] else ''}"
        )
    for ren in dict.fromkeys(r["renderer"] for r in runs if _world(r)):
        print(
            f"renderer {ren}: {sum(_world(r) and r['renderer'] == ren for r in runs)} launch(es); the world model makes "
            "the front-wide camera, and Cosmos Guardrail checks the prompts of each session and blurs the faces of "
            "every frame, fail closed (Built on NVIDIA Cosmos). Each scene runs its artifact of the first of "
            f"{' and '.join(RC.stages().OMNIDREAMS_SUITES)} that has it (the runner pins it). Their rows go to "
            f"{WORLD_MODEL_FILE}, not the summary: NuRec stays the renderer of validation scores"
        )
    # as the runner's driver_decode_args WARNING
    several = re.compile(r"n_rollouts=([2-9]|[1-9][0-9])")
    alpamayo = re.compile(r"alpamayo1|alpamayo1_5|alpamayo1_5_\w+|alpamayo2")
    if os.environ.get("CPU_DECODE") != "1" and any(
        alpamayo.fullmatch(L.driver_parts(r["driver"])[0])
        and several.search(r["wiz_extra"] or "")
        and "image_decode_device" not in (r["wiz_extra"] or "")
        for r in runs
    ):
        print(
            "recommended: --cpu-decode (launches with several rollouts at once; compare batches of one decode only; "
            "docs/nurec-alpasim-extras.md)"
        )
    # as the runner's renderer_validate and renderer_notes: a warning, never a refusal
    for drv in dict.fromkeys(L.driver_parts(r["driver"])[0] for r in runs if _world(r)):
        if drv.startswith("alpamayo1_5"):
            print(
                f"WARNING: DRIVER={drv} runs on its tested type, {' '.join(RC.stages().DRIVER_TYPES.get(drv, []))}, "
                "with NuRec; this renderer runs it as a test (the default is "
                f"DRIVER={RC.stages().OMNIDREAMS_DRIVER})",
                file=sys.stderr,
            )
    # as renderer_notes: one-GPU types start, but renderer_gpu_check then stops Alpamayo (1.5) there (a warning)
    st = RC.stages()
    one_gpu = set(st.OMNIDREAMS_TYPES) - set(st.OMNIDREAMS_ALPAMAYO_TYPES)
    for drv, ren, single in dict.fromkeys(
        (L.driver_parts(r["driver"])[0], r["renderer"], " ".join(t for t in r["types"].split() if t in one_gpu))
        for r in runs
        if _world(r)
    ):
        if drv == st.OMNIDREAMS_OWN_GPU_DRIVER and single:
            default = " ".join(st.instance_types("alpasim", {"RENDERER": ren, "DRIVER": drv}))
            print(
                f"WARNING: {single}: one GPU, where DRIVER={drv} stops after the start; drop types (for {default}) "
                f"or run the default DRIVER={st.OMNIDREAMS_DRIVER}",
                file=sys.stderr,
            )
    # NVIDIA scenes by ID: one warning per scenario or scene; a world-model launch runs its suite's artifact
    for scenario, scene in dict.fromkeys(
        (r["scenario"], r["scene"])
        for r in runs
        if "SCENE_IDS" in r["scene_env"] and "SCENE_UUID" not in r["scene_env"] and not _world(r)
    ):
        how = (
            "add uuid: from the pinned AlpaSim's data/scenes/clip_catalog.csv"
            if scenario
            else "a library scenario pins one with uuid:"
        )
        print(
            f"WARNING: {'scenario ' + scenario + ': ' if scenario else ''}{scene} has no uuid: {NEWEST_ARTIFACT} "
            f"({how})",
            file=sys.stderr,
        )
    if not library:
        return
    for sc in library["scenarios"]:
        if not sc.get("sha256"):
            print(
                f"WARNING: scenario {sc['key']}: {sc['scene']} has no sha256: {UNPINNED_SCENE} (add sha256: from "
                "run.json of its NuRec or AlpaSim run)",
                file=sys.stderr,
            )
    print(f"library {library['name']}@{library['version']} sha256 {library['sha256']}")
    print(
        f"  rollouts expected: {L.expected_rollouts(library)} (scenarios x drivers x repeats x rollouts); metric "
        f"contract v{L.CONTRACT['version']} (scripts/flywheel/metric_contract.json)"
    )
    sp = library["split"]
    print(
        f"  split {sp['file']} sha256 {sp['sha256']}: set {sp['set']}, seal {sp['seal']}"
        if sp
        else "  no split: leakage between training and evaluation scenes is not checked"
    )
    if L.is_train(library):
        print(
            "  set train: a training batch to mine (flywheel mine): no gates and no verdict, never a baseline or the "
            "evidence of an approval; the batch prints no value, only states and counts"
        )
    for label in dict.fromkeys(d for sc in library["scenarios"] for d in sc["drivers"]):
        drv, gym = L.driver_parts(label)
        if gym:
            print(
                f"  driver {label}: the weights of alpagym run {gym} in {drv} (ALPAGYM_RUN; bin/run-gpu.sh checks "
                "its driver/ before each launch)"
            )
        cand = L.candidate_of(label)
        plugin, types = next(((r.get("plugin"), r["types"]) for r in runs if r["driver"] == label), (None, ""))
        if cand:
            print(
                f"  driver {label}: the driver plugin of flywheel-candidate {cand}"
                + (f" ({plugin_summary(plugin)})" if plugin else "")
                + " from its candidate.json (each launch checks the objects and their sha256)"
                + (f"; its launches try {types}" if types else "")
            )
    for sc in library["scenarios"]:
        print(
            f"  scenario {sc['key']}: {sc['scene']}{' uuid ' + sc['uuid'] if sc['uuid'] else ''}"
            f"{' sha256 ' + sc['sha256'][:12] if sc.get('sha256') else ''}"
            f"  odd: {', '.join(sc['odd']) or '-'}"
            f"  requirements: {', '.join(sc['requirements']) or '-'}"
        )
    profiles = L.evidence_line(library, tracks)
    if profiles:
        print(profiles)
    for g in library["gates"]:
        limit = " ".join(f"{k} {v:g}" for k, v in g["limit"].items())
        print(
            f"  gate {g['n']}: {g['metric']} {g['stat']} {limit} ({g['mark']})"
            f"{'  driver ' + g['driver'] if g['driver'] else ''}"
            f"{'  requirement ' + g['requirement'] if g['requirement'] else ''}"
            f": {len(g['covers'])} scenario x driver"
        )
    policy = library.get("policy")
    if not policy:
        return
    # one pair per closed-loop rollout, matched by scenario, driver, repeat and rollout index
    pairs = L.expected_rollouts(library)
    scenarios = sum(1 for sc in library["scenarios"] if not sc["consistency"])
    print(
        f"  gate_policy v{policy['version']}: {pairs} pairs per metric over {scenarios} scenario(s) against a baseline "
        f"batch (--baseline; {L.P.MIN_PAIRS} or more, else INSUFFICIENT_EVIDENCE; under {L.P.MIN_SCENARIOS} "
        f"scenarios, or an event rate under {L.P.MIN_RATE_N} pairs, a result is indicative, as the rollouts of one "
        "scene are not independent)"
    )
    for name, r in policy["metrics"].items():
        print(f"  relative {name} {r['stat']} max_drop {r['max_drop']:g} ({r['tier']}; {r['direction']} is better)")
    if pairs < L.P.MIN_PAIRS:
        print(
            f"WARNING: gate_policy: {pairs} pairs per metric, fewer than {L.P.MIN_PAIRS}: every relative gate is "
            "INSUFFICIENT_EVIDENCE (add repeats or rollouts)",
            file=sys.stderr,
        )


def canary(args, launches: int) -> bool:
    """With --parallel > 1, the first launch runs alone and the others fan out after it succeeded (--no-canary
    skips)."""
    return args.parallel > 1 and launches > 1 and not getattr(args, "no_canary", False)


def canary_passed(r: dict, bucket: str | None, region: str | None) -> bool:
    """Whether the canary succeeded as the batch judges a launch after the fan-out (main(), LAUNCH_FAILED): a dry run,
    or OK with a run ID, in the artifacts bucket, and a results-summary.json with metrics (not NO_METRICS or
    DROPPED). A harness that drops every rollout then costs one launch too."""
    if r["status"] == "DRY_RUN":
        return True
    if r["status"] != "OK" or not bucket or not r["run_id"] or (r["bucket"] and r["bucket"] != bucket):
        return False
    return bool(fetch_summary(launch_folder(r, bucket), region)[0])


def plan_baseline(args, library: dict | None, ran: dict | None = None) -> dict | None:
    """--baseline in the plan: refused without a gate_policy; a local batch folder is loaded and checked here against
    ran (the library as it runs, or for --report the copy that ran; no AWS call); a run ID is read and checked later,
    before any launch (None)."""
    if not args.baseline:
        return None
    if not (library and library.get("policy")):
        raise ValueError("it needs a library with a gate_policy: block (docs/nurec-alpasim-extras.md §4)")
    if not Path(args.baseline).is_dir():
        try:
            batch_folder(args.baseline)
        except ValueError:
            raise ValueError(f"{args.baseline!r} is neither a local batch folder nor a batch run ID") from None
        print(
            f"baseline {args.baseline}: its folder is read and checked before the first launch (the plan makes no "
            "AWS call)"
        )
        return None
    base = load_baseline(Path(args.baseline))
    ran = ran or library
    check_baseline(base, ran, ran["sha256"], args.baseline)
    print(f"baseline {base['run_id'] or args.baseline}: the same library file, split seal and metric contract")
    return base


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=Path, nargs="?", help="batch file (.csv / .yaml / .yml / .json)")
    ap.add_argument("--region", default=os.environ.get("REGION") or None)
    ap.add_argument("--parallel", type=int, default=1, help="concurrent launches (default 1; >1 sets FORCE=1)")
    ap.add_argument(
        "--plan",
        action="store_true",
        help="print the expanded runs and exit (no AWS calls; with --reuse the read-only reads of the earlier batch)",
    )
    ap.add_argument("--dry-run", action="store_true", help="DRY_RUN=1 for every launch (permission check only)")
    ap.add_argument("--continue-on-error", action="store_true", help="keep going after a failed run (sequential)")
    ap.add_argument("--out", type=Path, default=None, help="local output dir (default build/alpasim-batch/<UTC>)")
    ap.add_argument("--no-upload", action="store_true", help="do not copy the summary to s3://<artifacts-bucket>/runs/")
    ap.add_argument("--metrics", default=",".join(DEFAULT_MD_METRICS), help="metrics shown in summary.md")
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        metavar="DIR",
        help="recompute summaries and gates from a batch directory (local files only, no AWS; a "
        "--baseline run ID is the one AWS read, read only)",
    )
    ap.add_argument(
        "--baseline",
        metavar="RUN_ID|DIR",
        help="a batch run ID or a local batch folder of the same library file, split seal and metric "
        "contract: evaluate the library's gate_policy against it (gate.json, gate.md)",
    )
    ap.add_argument(
        "--no-values",
        action="store_true",
        help="print the path of summary.md, not its tables, and no relative gate lines: the measured values "
        "stay in the files (pai flywheel verdict: held-out results on PhysicalAI-AV scenes are "
        "confidential)",
    )
    ap.add_argument(
        "--harness",
        metavar="RUN_ID",
        help="a harness candidate (pai flywheel candidate create): every launch runs with its AlpaSim pins "
        "(HARNESS; bin/run-gpu.sh checks its record), and run.json records it (harness.candidate); a "
        "HARNESS of the shell never reaches a launch",
    )
    ap.add_argument(
        "--no-canary",
        action="store_true",
        help="with --parallel > 1, start every launch at once (by default the first runs alone, and the "
        "others start after it succeeded with readable metrics)",
    )
    ap.add_argument(
        "--collect",
        metavar="RUN_ID",
        help="the Report job of pai-auto-alpasim-library (pai pipeline library) for this batch run: its "
        "folder's library copy and launches.json, the results of the launches that started, then the "
        "same files and run.json as a local batch (BUCKET, CATALOG_BUCKET, CATALOG_REGION; no values "
        "printed)",
    )
    ap.add_argument(
        "--launched",
        choices=("all", "canary"),
        default="all",
        help="with --collect: canary when the canary failed and the other launches never started",
    )
    ap.add_argument(
        "--reuse",
        metavar="RUN_ID",
        help="an earlier batch run of the same library file, split seal, metric contract and harness: take "
        "its launches that ended OK (every rollout, none failed, the same request) as they are and run "
        "only the others, in a new batch run. A launch whose cause is the scene's data (scene_invalid, "
        "map_or_route) will fail again: it is skipped. The plan reads that batch's folder, its launches' "
        "run.json and results-summary.json and the deployed _build.json (read only)",
    )
    ap.add_argument(
        "--include-deterministic",
        action="store_true",
        help="with --reuse: run the launches whose cause is the scene's data again too",
    )
    args = ap.parse_args()
    if args.parallel < 1:
        ap.error("--parallel must be >= 1")
    if args.harness is not None and not L.layout.RUN_ID_RE.fullmatch(args.harness):
        ap.error("--harness must be the run ID of a flywheel-candidate run (a lower-case ULID)")
    if args.reuse is not None and (not L.layout.RUN_ID_RE.fullmatch(args.reuse) or args.report or args.collect):
        ap.error("--reuse takes the run ID of an alpasim-batch run (a lower-case ULID), without --report or --collect")
    if args.include_deterministic and args.reuse is None:
        ap.error("--include-deterministic goes with --reuse")
    if args.collect is not None:
        if not L.layout.RUN_ID_RE.fullmatch(args.collect) or args.batch or args.report or args.harness:
            ap.error("--collect takes the run ID of an alpasim-batch run (a lower-case ULID), and no batch file")
        return collect(args)
    if args.batch is None:
        ap.error("the batch file is required")
    if args.report:
        return report_only(args)

    try:
        items = load_batch(args.batch)
        runs = expand(items)
        library = load_library(args.batch, items, runs)
        if any(r["policy_candidate"] for r in runs):  # a read, also in the plan
            resolve_candidates(runs, gpu_bucket(args.region), args.region)
    except (OSError, ValueError) as e:
        print(f"ERROR: {args.batch}: {e}", file=sys.stderr)
        return 2
    args.no_values = args.no_values or L.is_train(library)  # a train batch: no value, also in the launch echo
    print_plan(runs, library, args.batch)
    try:
        base = plan_baseline(args, library)
    except (OSError, ValueError) as e:
        print(f"ERROR: {args.batch}: --baseline: {e}", file=sys.stderr)
        return 2
    todo, reuse = runs, None
    if args.reuse:
        # a read, also in the plan: it says which launches run
        bucket = gpu_bucket(args.region)
        resolve_repackaged(runs, bucket)
        try:
            reuse = plan_reuse(
                args.reuse,
                runs,
                library,
                _sha256(args.batch),
                bucket=bucket,
                region=args.region,
                harness=args.harness,
                include_deterministic=args.include_deterministic,
            )
        except (OSError, ValueError) as e:
            print(f"ERROR: {args.batch}: --reuse: {e}: nothing launched", file=sys.stderr)
            return 2
        for line in reuse_lines(reuse, runs):
            print(line)
        todo = [r for r in runs if r["n"] in reuse["run"]]
        try:  # a baseline that ran a reused launch would pair it with itself
            if base is not None:
                check_independent(base, [x["run_id"] for x in reuse["reused"]], args.baseline)
            elif args.baseline == args.reuse and reuse["reused"]:
                raise ValueError(
                    f"baseline {args.baseline} is the batch that --reuse takes launches from: a relative "
                    "gate would pair those runs with themselves; take another baseline"
                )
        except ValueError as e:
            print(f"ERROR: {args.batch}: --baseline: {e}: nothing launched", file=sys.stderr)
            return 2
    if canary(args, len(todo)):
        rest = f"launches 2-{len(runs)}" if reuse is None else f"the other {len(todo) - 1} launches to run"
        print(
            f"canary: launch {todo[0]['n']} runs alone; {rest} start after it succeeded, {args.parallel} at a "
            "time (--no-canary starts them all at once)"
        )
    if args.harness:
        print(f"harness candidate {args.harness}: every launch runs with its pins (HARNESS={args.harness})")
    if args.plan:
        return 0

    started = dt.datetime.now(dt.timezone.utc)
    ts = started.strftime("%Y%m%dT%H%M%SZ")
    outdir = args.out or (REPO / "build" / "alpasim-batch" / ts)
    outdir.mkdir(parents=True, exist_ok=True)
    # the copy that ran, next to its results (REPORT= compares a library with it)
    batch_copy = outdir / ("batch" + args.batch.suffix)
    batch_copy.write_bytes(args.batch.read_bytes())
    split = library and library["split"]
    bucket = None
    if (
        any("__repackaged__" in r["scene_env"] for r in runs)
        or not args.no_upload
        or needs_reads(library)
        or (args.baseline and base is None)
        or reuse
    ):
        bucket = gpu_bucket(args.region)
    try:
        check_scenes(library, bucket, args.region)
    except ValueError as e:
        print(f"ERROR: {args.batch}: {e}", file=sys.stderr)
        return 2
    if args.baseline and base is None:
        # a baseline run ID: fetched read only, checked before any launch
        try:
            base = load_baseline(baseline_folder(args.baseline, bucket, args.region, outdir))
            check_baseline(base, library, library["sha256"], args.baseline)
            if reuse:
                check_independent(base, [x["run_id"] for x in reuse["reused"]], args.baseline)
        except (OSError, ValueError) as e:
            print(f"ERROR: {args.batch}: --baseline: {e}: nothing launched", file=sys.stderr)
            return 2
        print(f"baseline {args.baseline}: the same library file, split seal and metric contract")
    if split:
        (outdir / "split.csv").write_bytes(Path(split["path"]).read_bytes())
    resolve_repackaged(runs, bucket)

    run_id = batch_run_id(args, len(todo))
    if not run_id:
        print(f"ERROR: {args.batch}: no run ID for the batch (above): nothing launched", file=sys.stderr)
        return 1
    claimed = None if args.dry_run else batch_claim(args, run_id)
    if not args.dry_run and claimed is None:
        return 1
    label = f"alpasim-batch:{run_id}"
    say(f"batch run {run_id}: each launch has the label {label}")
    if not args.dry_run:
        # before the launches' lines: a caller (pai --json) takes the first RUN_ID= and RUN_URI= of a start
        say(f"RUN_ID={run_id}")
        if bucket and not args.no_upload:
            say(f"RUN_URI=s3://{bucket}/{batch_folder(run_id)}")
    # read where finish() will (after an OK launch, even with --no-upload); a failed lookup withholds
    read_bucket = bucket
    if read_bucket is None and not args.dry_run and not args.no_values:
        try:
            read_bucket = gpu_bucket(args.region)
        except SystemExit:
            read_bucket = None
    args.echo_withheld = echo_withheld(runs, args, read_bucket)
    results: list[dict] = []
    try:
        if args.parallel == 1:
            for r in todo:
                res = launch(r, args, outdir, len(runs), label)
                results.append(res)
                if res["status"] == "FAIL" and not args.continue_on_error:
                    say("stopping after the failure above (use CONTINUE_ON_ERROR=1 to keep going)")
                    break
        else:
            rest = todo
            if canary(args, len(todo)):
                # the canary: a harness that fails every launch costs one launch, not N
                say(f"canary: launch {todo[0]['n']} of {len(runs)} alone; the others start after it succeeded")
                results.append(launch(todo[0], args, outdir, len(runs), label))
                if results[0]["status"] == "OK":
                    bucket = bucket or gpu_bucket(args.region)
                rest = todo[1:] if canary_passed(results[0], bucket, args.region) else []
                if not rest:
                    say(
                        f"canary failed (status {results[0]['status']}, or no readable metrics): the other "
                        f"{len(todo) - 1} launches did not start (--no-canary starts them all at once)"
                    )
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel)
            futures = [ex.submit(launch, r, args, outdir, len(runs), label) for r in rest]
            try:
                results += [f.result() for f in futures]
            finally:
                # on Ctrl-C, drop the queued launches (no new EC2 instances); running ones get the SIGINT
                ex.shutdown(wait=False, cancel_futures=True)
    except KeyboardInterrupt:
        say("interrupted: queued runs cancelled; launched instances keep running and self-terminate (see run-*.log)")
        batch_end(claimed, run_id, 130)
        return 130

    if reuse:  # in library order
        results = sorted(results + reused_results(runs, reuse), key=lambda r: r["n"])
    if bucket is None and any(r["status"] == "OK" for r in results):
        bucket = gpu_bucket(args.region)
    # status records with the operator's credentials, through the claim's store
    read_results(results, bucket, args.region, store=claimed[0] if claimed else None, harness=args.harness)
    upload = (
        [batch_copy, *([outdir / "split.csv"] if split else [])]
        if bucket and not args.no_upload and not args.dry_run
        else None
    )
    return conclude(
        results,
        runs,
        library,
        outdir,
        args,
        run_id=run_id,
        base=base,
        bucket=bucket,
        batch_copy=batch_copy,
        batch_file=args.batch.name,
        started=started,
        claimed=claimed,
        upload=upload,
    )


def needs_reads(library: dict | None) -> bool:
    """Whether check_scenes reads run.json files: a consistency scenario, or NuRec scenes under a split."""
    return bool(library) and (
        any(sc["consistency"] for sc in library["scenarios"])
        or bool(library["split"] and any(L.scene_key(sc["scene"]).startswith("nurec:") for sc in library["scenarios"]))
    )


def check_scenes(library: dict | None, bucket: str | None, region: str | None) -> None:
    """Before any launch (read only): the logged frames' source of each consistency scenario, as the runner will check
    it (its NuRec run.json), and with a split the sources of its NuRec scenes, which may not sit in another set of the
    split, and the split by catalogue drive (alpasim_library.split_drives: the run.json files of the runs that the
    data of each NuRec scene came from, so a Transfer variant has the drive of its source). Its
    warnings go to stderr. ValueError when one is refused."""
    if not needs_reads(library):
        return
    for sc in (sc for sc in library["scenarios"] if sc["consistency"]):
        rid = L.scene_key(sc["scene"]).removeprefix("nurec:")
        try:
            RF.source_from_record(L.run_json(bucket, "nurec", rid, region)[1], bucket, rid)
        except ValueError as e:
            raise ValueError(f"scenario {sc['id']}: {e}") from None
    if library["split"] and any(L.scene_key(sc["scene"]).startswith("nurec:") for sc in library["scenarios"]):
        for w in L.check_sources(
            library, lambda rid: L.run_json(bucket, "nurec", rid, region)[1], L.walk_read(bucket, region)
        ):
            print(f"WARNING: {w}", file=sys.stderr)


def resolve_candidates(runs: list[dict], bucket: str | None, region: str | None) -> None:
    """The plugin values of each launch of a Policy candidate's driver entry (<driver>@candidate:<run-id>): the launch
    values of the candidate.json of that flywheel-candidate run in the artifacts bucket (bin/flywheel.py candidate, an
    operator's write), never text of the library; one read per candidate. The candidate's instance types (its types,
    when it names them) replace the item's types for its launches: a plugin can need another GPU. ValueError when it
    does not read, is not the candidate of a driver plugin of that run and driver, its values break the runner's rules
    (scripts/driver_plugin.py plugin_errors with the bucket and the launch's scene edit) or its types are not
    AlpaSim's (stages.py instance_types): nothing launches."""
    docs: dict = {}
    for r in runs:
        cid = r.get("policy_candidate")
        if not cid:
            continue
        if cid not in docs:
            if not bucket:
                raise ValueError(f"policy_candidate {cid}: its candidate.json needs the artifacts bucket")
            uri = f"s3://{bucket}/{RC.stages().harness_doc_key(cid)}"
            doc = L.read_json_s3(uri, region)
            values = doc.get("plugin") if isinstance(doc, dict) else None
            types = doc.get("types", []) if isinstance(doc, dict) else None
            if not (
                isinstance(doc, dict)
                and doc.get("run_id") == cid
                and doc.get("artefact") == "driver_plugin"
                and isinstance(values, dict)
                and set(values) <= {*DP.PLUGIN_KEYS, "DRIVER"}
                and all(isinstance(v, str) for v in values.values())
                and isinstance(types, list)
                and all(isinstance(t, str) for t in types)
            ):
                raise ValueError(
                    f"policy_candidate {cid}: {uri} is not the candidate.json of a driver plugin candidate "
                    "(pai flywheel candidate create policy --driver-plugin …)"
                )
            try:
                RC.stages().instance_types("alpasim", values, types or None)
            except RC.stages().InvalidInput as e:
                raise ValueError(f"policy_candidate {cid}: types: {e}") from None
            docs[cid] = values, " ".join(types)
        (values, types), drv = docs[cid], L.driver_parts(r["driver"])[0]
        if values.get("DRIVER") != drv:
            raise ValueError(
                f"launch {r['n']}: candidate {cid} is the driver plugin of {values.get('DRIVER')}, not {drv}"
            )
        errs = DP.plugin_errors({**values, **(r.get("scene_edit") or {})}, bucket)
        if errs:
            raise ValueError(f"launch {r['n']}: candidate {cid}: " + "; ".join(DP.printable(e) for e in errs[:3]))
        r["plugin"] = {k: v for k, v in values.items() if k != "DRIVER"}
        if types:
            r["types"] = types


def resolve_repackaged(runs: list[dict], bucket: str | None) -> None:
    """A repackaged NuRec scene (nurec:<run-id>:repackaged): SCENE_USDZ in its run folder of the artifacts bucket."""
    for r in runs:
        rp = r["scene_env"].pop("__repackaged__", None)
        if rp:
            r["scene_env"]["SCENE_USDZ"] = (
                f"s3://{bucket}/{L.layout.run_prefix('nurec', rp, 'artifacts')}repackaged/repackaged.usdz"
            )


def read_results(
    results: list[dict], bucket: str | None, region: str | None, store=None, harness: str | None = None
) -> None:
    """Each launch's results and run.json record from its folder in the artifacts bucket (read only): metrics,
    per_rollout (each row with its facts of rollout-facts.json when the host wrote them), record (and
    per_rollout_nurec of a consistency launch), time (run_manifest.run_time: the times, instance type, market and GPUs
    of its run.json; also of a FAIL launch); an OK launch without metrics becomes DROPPED (no rollout) or NO_METRICS
    (unreadable), and one whose output named another bucket FAIL. Each launch that did not end OK gets its cause and
    cause_line (launch_cause); a FAIL launch's from its folder and, with store (the catalogue), its status record. Then
    the launches of an earlier batch that --reuse took (check_reused; harness: the batch's --harness)."""
    for r in results:
        # only the contract's artifacts bucket is read
        refused = r["status"] == "OK" and r["bucket"] and r["bucket"] != bucket
        if refused:
            say(
                f"[{r['n']}] run-gpu.sh named bucket {r['bucket']!r}, not the artifacts bucket {bucket}: its results are not read"
            )
            r["status"] = "FAIL"
        b = bucket
        r["s3"] = launch_folder(r, b) if b and r["run_id"] else ""
        ok = r["status"] == "OK" and b and r["run_id"]
        r["metrics"], r["per_rollout"] = fetch_summary(r["s3"], region) if ok else (None, [])
        r["record"] = fetch_record(r["s3"], r["run_id"], region) if ok else None
        # a failed launch's time comes from fetch_failure below
        r["time"] = r["record"].pop("time", None) if isinstance(r["record"], dict) else None
        # a library gate compares it with the request (design D2); deltas.csv reads its rollout length
        r["executed"] = fetch_executed(r["s3"], region) if ok else None
        executed_start(r["executed"], r["per_rollout"])
        # rollout facts, joined by AlpaSim's IDs: mining copies the times into its failures. No gate reads the comfort
        # measures
        doc = L.read_json_s3(r["s3"] + FACTS.FILE, region) if ok and r["per_rollout"] else None
        facts, own = FACTS.check(doc), FACTS.own_measures(doc)
        for x in r["per_rollout"]:
            key = (x.get("clipgt_id"), x.get("rollout_id"))
            if facts.get(key):
                x["facts"] = facts[key]
            if own.get(key):
                x["own"] = own[key]
        if ok and r.get("consistency"):  # the launch's NuRec pass
            r["per_rollout_nurec"] = parse_summary(
                L.read_json_s3(r["s3"] + "nurec/aggregate/results-summary.json", region)
            )[1]
        if r["status"] == "OK" and r["metrics"] == {}:
            # AlpaSim left out every rollout: keep it visible and fail the batch
            r["status"] = "DROPPED"
            say(f"[{r['n']}] aggregate/results-summary.json under {r['s3']} has no rollout: AlpaSim dropped them all")
        elif r["status"] == "OK" and not r["metrics"]:
            # metrics unreadable: keep it visible and fail the batch
            r["status"] = "NO_METRICS"
            say(f"[{r['n']}] no readable aggregate/results-summary.json under {r['s3']}")
        if r["status"] in LAUNCH_FAILED and not r.get("skipped_from"):  # a skipped launch keeps its earlier cause
            # DROPPED and NO_METRICS say why already; a refused launch is not read
            read = r["status"] == "FAIL" and not refused
            rec, log = fetch_failure(r["s3"], r["run_id"], region) if read and r["s3"] else (None, None)
            r["time"] = r["time"] or RM.run_time(rec)
            status = (launch_status(store, r["run_id"]) if read else None) or (
                {"reason": r["unstarted"]} if r.get("unstarted") else None
            )
            r["cause"], r["cause_line"] = launch_cause(r["status"], rec, status, log)
            if refused:
                r["cause_line"] = "run-gpu.sh named another bucket than the artifacts bucket: not read"
    if any(r.get("reused_from") for r in results):
        check_reused(results, bucket, region, harness)


def conclude(
    results: list[dict],
    runs: list[dict],
    library: dict | None,
    outdir: Path,
    args,
    *,
    run_id: str,
    base: dict | None,
    bucket: str | None,
    batch_copy: Path,
    batch_file: str,
    started: dt.datetime,
    claimed: tuple | None,
    upload: list[Path] | None,
) -> int:
    """After the launches: runs.json, finish() (gates, gate and summaries), then with upload (the files that go with
    the results; None: nothing is uploaded) every file into the batch's folder and its run.json once, then its final
    status (batch_end). Returns finish()'s exit code."""
    ts = started.strftime("%Y%m%dT%H%M%SZ")
    (outdir / "runs.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    meta = [("batch file", batch_file), ("sha256", _sha256(batch_copy)), ("run ID", run_id), ("generated (UTC)", ts)]
    # R-CONF: the ancestor walk decides whether the values print (values_withheld)
    read = L.walk_read(bucket, args.region) if bucket else None
    rc, files = finish(results, runs, library, outdir, args, meta, baseline=base, run_id=run_id, read=read)
    print(f"local: {outdir}/ ({', '.join(f.name for f in files)}, runs.json, run-*.log)")
    if upload is None:
        batch_end(claimed, run_id, rc)
        return rc
    # only the operator and the library's Report job write the batch's folder
    dest = f"s3://{bucket}/{batch_folder(run_id)}"
    for f in (*files, outdir / "runs.json", *upload):
        aws("s3", "cp", str(f), dest + f.name, "--quiet", region=args.region)
    # last, so its listing holds every file above
    record = batch_record(
        results,
        runs,
        library,
        bucket=bucket,
        run_id=run_id,
        started=started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        batch_file=batch_file,
        batch_copy=batch_copy.name,
        batch_sha256=_sha256(batch_copy),
        region=args.region,
        harness=getattr(args, "harness", None),
    )
    (outdir / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    # run.json once (If-None-Match), then the final status that it gives
    if batch_end(claimed, run_id, rc, (outdir / "run.json").read_bytes(), bucket, args.region):
        print(f"uploaded: {dest} (run.json: {record['manifest_uri']})")
    return rc


# --- the Report job of pai-auto-alpasim-library (stacks/orchestration_stack.py) ---------------------------------------
LIBRARY_PLAN = "launches.json"  # written by bin/pipeline_library.py


def _job_compute(env=None) -> dict:
    """The compute IDs of the Report job's attempt (its status record): the Batch job and its attempt."""
    env = os.environ if env is None else env
    n = env.get("AWS_BATCH_JOB_ATTEMPT", "")
    out = {
        "batch_job_id": env.get("AWS_BATCH_JOB_ID"),
        "batch_attempt": int(n) if n.isdigit() and int(n) >= 1 else None,
    }
    return {k: v for k, v in out.items() if v is not None}


def collect(args) -> int:
    """--collect <batch run ID>: the Report job of pai-auto-alpasim-library, a CPU job on AWS Batch after the launches.
    It claims the batch run's status record (allocated by `pipeline library` with the pipeline), reads launches.json
    and the library's copy (with split.csv) from the batch's folder, expands the copy with this file's rules and
    refuses launches that differ from it, so the gates always come from the library that ran. Each launch that started
    is OK when its run.json says SUCCEEDED (the others FAIL; with --launched canary only the canary started). With a
    reuse block (--reuse of `pipeline library`, stages.reuse_block) launches.json holds only the launches that run:
    the expansion without the reused and the skipped ones; the reused and the skipped launches join the results
    (reused_results), and read_results checks the reused ones again (check_reused); a baseline that ran a reused
    launch is refused (check_independent). Then the same as a local batch: the results (read_results), the baseline
    of the plan, finish() and the upload into the batch's folder, run.json once and the final status. It prints no
    metric value (the job log). Exit 0 when the batch ran every launch with results (finish() 0, 3 or 6: the gates'
    verdict is in gates.json), else 1."""
    rid, region = args.collect, args.region or os.environ.get("AWS_REGION")
    bucket = os.environ.get("BUCKET", "")
    lake, lake_region = os.environ.get("CATALOG_BUCKET", ""), os.environ.get("CATALOG_REGION", "")
    if not (bucket and lake and lake_region and region):
        print("ERROR: --collect needs BUCKET, CATALOG_BUCKET, CATALOG_REGION and the region", file=sys.stderr)
        return 1
    args.region, args.no_values, args.dry_run = region, True, False
    store = RC.Boto3Store(lake, lake_region)
    try:
        rec, _ = RC.claim(store, "alpasim-batch", rid, compute=_job_compute())
    except (RC.CatalogError, ValueError) as e:
        print(f"ERROR: alpasim-batch/{rid}: the Report job holds no claim of its status record ({e})", file=sys.stderr)
        return 1
    claimed = (store, rec["attempt"])
    started = dt.datetime.now(dt.timezone.utc)
    outdir = args.out or (REPO / "build" / "alpasim-batch" / rid)
    outdir.mkdir(parents=True, exist_ok=True)
    src = f"s3://{bucket}/{batch_folder(rid)}"
    try:
        plan = L.read_json_s3(src + LIBRARY_PLAN, region)
        if not (
            isinstance(plan, dict)
            and isinstance(plan.get("launches"), list)
            and BATCH_COPY_RE.fullmatch(str(plan.get("batch_file")))
        ):
            raise ValueError(f"{src}{LIBRARY_PLAN} is not the plan of `pipeline library`")
        batch_copy = outdir / plan["batch_file"]
        aws("s3", "cp", src + batch_copy.name, str(batch_copy), "--quiet", region=region)
        items = load_batch(batch_copy)
        runs = expand(items)
        block = _read_doc(batch_copy).get("library")
        split = None
        if isinstance(block, dict) and block.get("split"):
            split = outdir / "split.csv"
            aws("s3", "cp", src + split.name, str(split), "--quiet", region=region)
        library = load_library(batch_copy, items, runs, split)
        if library is None:
            raise ValueError(f"{batch_copy.name} has no library: block")
        resolve_candidates(runs, bucket, region)
        resolve_repackaged(runs, bucket)
        st = RC.stages()
        try:  # --reuse: launches taken from an earlier batch, and those that will fail again
            reuse = None if plan.get("reuse") is None else st.reuse_block(plan["reuse"])
        except st.InvalidInput as e:
            raise ValueError(f"{LIBRARY_PLAN}: {e}") from None
        taken = {x["n"] for x in reuse["reused"] + reuse["skipped"]} if reuse else set()
        if not taken <= {r["n"] for r in runs}:
            raise ValueError(f"the reuse of {LIBRARY_PLAN} names a launch that {batch_copy.name} does not expand")
        todo = [r for r in runs if r["n"] not in taken]
        # without the batch-wide values (BATCH_REQUEST), which no item sets
        ran = [
            {"params": {k: v for k, v in x["params"].items() if k not in BATCH_REQUEST}, "types": x.get("types") or []}
            if isinstance(x, dict) and isinstance(x.get("params"), dict)
            else None
            for x in plan["launches"]
        ]
        if ran != [{"params": launch_env(r), "types": r["types"].split()} for r in todo]:
            raise ValueError(
                f"the launches of {LIBRARY_PLAN} are not the expansion of {batch_copy.name} (redeploy "
                "PhysicalAiAutoOrchestration when the checkout that planned it is newer)"
            )
        ids = [x.get("run_id") for x in plan["launches"]]
        if not all(isinstance(i, str) and L.layout.RUN_ID_RE.fullmatch(i) for i in ids):
            raise ValueError(f"{LIBRARY_PLAN} has no run ID for every launch")
        if reuse and set(ids) & {x["run_id"] for x in reuse["reused"]}:
            raise ValueError(f"{LIBRARY_PLAN}: a reused launch has the run ID of a new launch")
        base = None
        if plan.get("baseline"):
            args.baseline = plan["baseline"]
            base = load_baseline(fetch_baseline(plan["baseline"], bucket, region, outdir / "baseline"))
            check_baseline(base, library, library["sha256"], plan["baseline"])
            if reuse:
                check_independent(base, [x["run_id"] for x in reuse["reused"]], plan["baseline"])
        n = 1 if args.launched == "canary" else len(todo)
        if n < len(todo):
            say(f"canary failed: the other {len(todo) - 1} launches did not start")
        results = []
        for r, run_id in zip(todo[:n], ids):
            doc = L.read_json_s3(f"s3://{bucket}/{L.layout.run_prefix('alpasim', run_id, 'artifacts')}run.json", region)
            ok = (
                isinstance(doc, dict)
                and doc.get("stage") == "alpasim"
                and doc.get("run_id") == run_id
                and doc.get("status") == "SUCCEEDED"
            )
            results.append(
                {
                    **r,
                    "rc": 0 if ok else 1,
                    "status": "OK" if ok else "FAIL",
                    "run_id": run_id,
                    "prefix": "",
                    "instance": "",
                    "bucket": "",
                }
            )
            say(
                f"[{r['n']}/{len(runs)} {r['label']} {r['driver']} #{r['repeat']}] {results[-1]['status']} "
                f"alpasim/{run_id}"
            )
        if reuse:
            results = sorted(results + reused_results(runs, reuse), key=lambda r: r["n"])
        # no store: the Report job's role reads only the batch's own status record
        read_results(results, bucket, region)
        rc = conclude(
            results,
            runs,
            library,
            outdir,
            args,
            run_id=rid,
            base=base,
            bucket=bucket,
            batch_copy=batch_copy,
            batch_file=batch_copy.name,
            started=started,
            claimed=claimed,
            upload=[],
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        print(f"ERROR: alpasim-batch/{rid}: {e}", file=sys.stderr)
        batch_end(claimed, rid, 1)
        return 1
    return 0 if rc in (0, 3, 6) else 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- the batch's own run.json (run.json of batch_folder()) -----------------------------------------------------------
def _git_build_info() -> dict:
    """{git_sha, git_dirty} of this checkout by the rule of stacks/build_info.py (a copy: the code of the Report job,
    LIBRARY_REPORT_FILES of stacks/sfn_runner/stages.py, has no build_info.py)."""

    def git(*args: str) -> str | None:
        try:
            p = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    sha, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    return {"git_sha": sha, "git_dirty": bool(dirty) if sha and dirty is not None else None}


def batch_record(
    results: list[dict],
    runs: list[dict],
    library: dict | None,
    *,
    bucket: str,
    run_id: str,
    started: str,
    batch_file: str,
    batch_copy: str,
    batch_sha256: str,
    region: str | None,
    resolve: bool = True,
    harness: str | None = None,
) -> dict:
    """The batch's run.json (run_manifest.build; safety-evidence.md D5): its uploaded batch file and each OK launch's
    results-summary.json as inputs (ETag and VersionId resolved with the operator's credentials), every launch with a
    run ID as a parent, and for a library its scenarios, which launches give each result and the driver/ prefix of
    each AlpaGym run that a driver entry names (listed, so its list: version is in the identity; the AlpaGym run
    becomes a parent). params name the evaluation set: the library's name, version and sha256, the scene set's sha256
    when the bytes of every scenario are known (alpasim_library.scene_set; scene_set lists them) and, with a split, the
    split's sha256, set and seal (`runs diff` says not comparable for batches on different sets), and
    harness.metric_contract the version of the metric contract, harness.candidate the harness candidate that every
    launch ran (--harness), and launch_causes the launches that did not end OK by cause (cause_counts). launch_harness
    lists the harness blocks that its launches' run.json record (launch_harness: the deployed scripts and pins, the
    AlpaSim patches, the candidate). With --reuse, params.reused_from names the earlier batch (also when the batch
    only skipped launches of it) and reused lists the launches taken from it with the sha256 of their run.json and
    results-summary.json; they are parents and inputs as the others. No gate status and no metric value: build_lineage.py copies this record into the lineage stores, the
    verdicts stay in gates.json. exit_code is the launch outcome (1 = a launch failed, had no metrics or did not
    run)."""
    run_uri = f"s3://{bucket}/{batch_folder(run_id)}"
    records = [["input", run_uri + batch_copy, "batch_file"]]
    for r in results:
        if not r["run_id"]:
            continue
        launch = launch_folder(r, bucket)
        records.append(["parent", "alpasim", r["run_id"], launch])
        if r["status"] in ("OK", "DROPPED"):
            records.append(
                ["input", launch + "aggregate/results-summary.json", f"results_summary:{r['run_id']}", "", region or ""]
            )
        if r["status"] == "OK" and r.get("consistency"):
            records.append(
                [
                    "input",
                    launch + "nurec/aggregate/results-summary.json",
                    f"results_summary_nurec:{r['run_id']}",
                    "",
                    region or "",
                ]
            )
    for gym in dict.fromkeys(
        L.driver_parts(d)[1] for sc in (library or {}).get("scenarios", []) for d in sc["drivers"]
    ):
        if gym:  # the trained driver's weights (scripts/run_alpasim.sh ALPAGYM_RUN)
            records.append(
                [
                    "input",
                    f"s3://{bucket}/{L.layout.run_prefix('alpagym', gym, 'artifacts')}driver/",
                    f"alpagym_driver:{gym}",
                    "",
                    region or "",
                ]
            )
    params = {"batch_file": batch_file, "batch_sha256": batch_sha256}
    reused = [r for r in results if r.get("reused_from")]
    src = next(
        (
            r.get("reused_from") or r.get("skipped_from")
            for r in results
            if r.get("reused_from") or r.get("skipped_from")
        ),
        None,
    )
    if src:  # --reuse: the earlier batch
        params["reused_from"] = src
    scenes = L.scene_set(library, results) if library else None
    if library:
        params.update(
            library=library["name"], library_version=str(library["version"]), library_sha256=library["sha256"]
        )
        if scenes["sha256"]:  # runs diff: another scene set is another evaluation set
            params["scene_set_sha256"] = scenes["sha256"]
        if library["split"]:
            sp = library["split"]
            params.update(split_sha256=sp["sha256"], split_set=sp["set"], split_seal=sp["seal"])
    records += [["param", k, v] for k, v in params.items()]
    failed = any(r["status"] in LAUNCH_FAILED for r in results) or len(results) < len(runs)
    # runs diff names a batch on other GPU types (design D7)
    types = L.instance_types(results)
    m = RM.build(
        records,
        stage="alpasim-batch",
        run_id=run_id,
        run_uri=run_uri,
        started=started,
        exit_code=int(failed),
        status=None,
        build_info=_git_build_info(),
        resolve=resolve,
        compute={"instance_type": " ".join(types)} if types else None,
    )
    # runs diff: another metric contract version is not comparable
    m["harness"]["metric_contract"] = str(L.CONTRACT["version"])
    m["harness"]["candidate"] = harness
    # pai runs show prints them; runs.json has each line
    m["launch_causes"] = cause_counts(results)
    # each harness block once: a board can fold batches by it
    got = {
        json.dumps(r["record"]["harness"], sort_keys=True)
        for r in results
        if isinstance(r.get("record"), dict) and r["record"].get("harness")
    }
    m["launch_harness"] = [json.loads(x) for x in sorted(got)]
    if reused:  # each reused launch's content binding (stages.content_sha256), as the plan read it
        m["reused"] = [{"n": r["n"], "run_id": r["run_id"], **r["reused"], "status": r["status"]} for r in reused]
    if library:
        # top-level lists, so lineage.runs.params stays flat strings as in every run.json
        m["scenarios"] = [
            {
                "key": sc["key"],
                "odd": sc["odd"],
                "requirements": sc["requirements"],
                "scene": sc["scene"],
                "uuid": sc["uuid"] or None,
                "sha256": sc.get("sha256") or None,
                "start_us": sc["start_us"] or None,
            }
            for sc in library["scenarios"]
        ]
        m["scene_set"] = scenes
        m["results"] = [
            {
                "scenario": sc["key"],
                "driver": d,
                "renderer": sc["renderer"],
                "runs": [
                    r["run_id"] for r in results if r.get("scenario") == sc["id"] and r["driver"] == d and r["run_id"]
                ],
                "uri": run_uri + ("consistency.csv" if sc["consistency"] else "gates.json"),
            }
            for sc in library["scenarios"]
            for d in sc["drivers"]
        ]
    return m


def _scene_withheld(scene: str, read) -> str | None:
    """Why the values of a batch with this scene stay in its files (values_withheld), or None for a NuRec
    reconstruction of operator data."""
    try:
        key = L.scene_key(scene)
    except ValueError:
        key = ""
    if L.SRC.confidential_source(scene) or not key.startswith("nurec:"):
        return f"{scene} is not a NuRec reconstruction of your data"
    rid = key.removeprefix("nurec:")
    if read is None:
        return f"{scene}: the runs that its data came from are not read here"
    try:
        rec = read("nurec", rid)[1]
    except (OSError, ValueError) as e:
        return f"{scene}: its run.json did not read ({type(e).__name__})"
    if not L.nurec_sources(rec, rid):
        return f"{scene}: its run.json names no dataset or clip"
    why = L.SRC.reason(L.SRC.ancestors("nurec", rid, read, doc=rec))
    return f"{scene}: {why}" if why else None


def values_withheld(runs: list[dict], read) -> str | None:
    """Why a batch prints no measured value (R-CONF, flywheel-ops D9), or None when every scene is a NuRec
    reconstruction of operator data. The rule is the one of the benchmark boards (pipeline_cli/lib/bench.py
    _own_scenes) over scripts/lineage/sources.py, fail closed: an NVIDIA scene or suite, a USDZ whose source is not
    recorded, a NuRec run.json that does not read or names no dataset or clip, and a walk (sources.ancestors) that is
    on PhysicalAI-AV data or does not read. read: L.walk_read, the run.json files of the artifacts bucket (no register
    record, unlike bench.py); None (--report reads no AWS) withholds each NuRec scene too. A batch with no scene and
    a record that breaks a reader withhold as well: the decision never stops the batch before its upload."""
    scenes = list(dict.fromkeys(r["scene"] for r in runs))
    if not scenes:
        return "the batch has no scene"
    for scene in scenes:
        try:
            why = _scene_withheld(scene, read)
        except Exception as e:  # noqa: BLE001  fail closed: a run.json that breaks a reader (its inputs not a list)
            why = f"{scene}: its records did not read ({type(e).__name__})"
        if why:
            return why
    return None


def echo_withheld(runs: list[dict], args, bucket: str | None) -> bool:
    """Whether the launch echo of --parallel 1 (the runner log that bin/run-gpu.sh follows) drops AlpaSim's result
    lines (R-CONF): with --no-values (the gate, the verdict), and when values_withheld gives a reason over the same
    reads as finish(), fail closed."""
    if getattr(args, "no_values", False):
        return True
    try:
        return values_withheld(runs, L.walk_read(bucket, args.region) if bucket else None) is not None
    except Exception:  # noqa: BLE001  fail closed: a decision that does not read keeps the result lines out
        return True


def finish(
    results: list[dict],
    runs: list[dict],
    library: dict | None,
    outdir: Path,
    args,
    meta: list[tuple[str, str]],
    ran_sha256: str | None = None,
    baseline: dict | None = None,
    run_id: str | None = None,
    read=None,
) -> tuple[int, list[Path]]:
    """gates.json (a library, not on a dry run), with a baseline gate.json and gate.md (the library's gate_policy
    against it, design D7), the summaries and report.html; prints summary.md and the relative verdict's states (with
    --no-values only the path of summary.md; when values_withheld gives a reason, with read its read, the path of
    summary.md and the states; a train library (L.is_train): the path, its launch and rollout counts and the mine
    line). Returns
    the exit code and the files written: 1 = a launch failed, had no metrics or did not run, before 3 = a library that
    is not PASS (when it has gates: or no baseline) or NO-GO, before 6 = INCONCLUSIVE. A train library has no verdict:
    0 when every launch has results."""
    gates = L.evaluate(library, results) if library and not args.dry_run else None
    consistency = (
        L.consistency(library, results) if gates and any(sc["consistency"] for sc in library["scenarios"]) else None
    )
    files, rel = [], None
    if gates and baseline:
        # gate.json is uploaded: a local folder's name, never its path
        source = Path(args.baseline).name if Path(args.baseline).is_dir() else args.baseline
        rel = L.relative(
            library,
            baseline["results"],
            results,
            {"baseline": {"run_id": baseline["run_id"], "source": source}, "candidate": {"run_id": run_id}},
        )
        if ran_sha256:  # --report: both batches ran this file, the policy is the given file's (as gates.json)
            rel["library"]["ran_sha256"] = ran_sha256
        (outdir / "gate.json").write_text(json.dumps(rel, indent=2), encoding="utf-8")
        (outdir / "gate.md").write_text(L.gate_markdown(rel), encoding="utf-8")
        files += [outdir / "gate.json", outdir / "gate.md"]
    if gates:
        if ran_sha256:
            gates["library"]["ran_sha256"] = ran_sha256
        gates["run_id"] = run_id
        if rel:
            gates["baseline"] = {"run_id": baseline["run_id"], "verdict": rel["verdict"], "gate": "gate.json"}
        gates["launch_causes"] = cause_counts(results)  # runs.json: each launch's cause and cause_line
        (outdir / "gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
        files.append(outdir / "gates.json")
    summary_csv, md = write_reports(
        results, outdir, [m for m in args.metrics.split(",") if m], meta, gates, consistency
    )
    if consistency is not None:
        _write_csv(outdir / "consistency.csv", L.CONSISTENCY_COLUMNS, consistency)
        files.append(outdir / "consistency.csv")
    if any(_world(r) for r in results):  # write_reports wrote it
        files.append(outdir / WORLD_MODEL_FILE)
    train = L.is_train(library)
    no_values = getattr(args, "no_values", False) or train
    withheld = None if no_values else values_withheld(runs, read)
    if no_values:  # R-CONF (flywheel verdict, Report job, train batch): values stay in the files
        print(f"summary: {md} (not printed: {'a train batch prints no value' if train else '--no-values'})")
    elif withheld:  # R-CONF: results on PhysicalAI-AV data stay in the files; the gate lines hold no value
        # without an upload the batch's run page has none of its values
        uploads = not (
            getattr(args, "dry_run", False) or getattr(args, "no_upload", False) or getattr(args, "report", None)
        )
        page = "the batch's run page" if uploads else "each launch's run page (this batch uploads nothing)"
        print(f"summary: {md} (values not printed: {withheld}; {ui_name()} shows them on {page})")
        for line in L.gate_lines(rel) if rel else []:
            print(line)
    else:
        print(md.read_text(encoding="utf-8"))
        for line in L.gate_lines(rel) if rel else []:
            print(line)
    files += [summary_csv, md, *(outdir / f for f in ("report.html", "stats.csv", "deltas.csv", "runs.csv"))]
    causes = cause_counts(results)
    if causes:  # class names and counts only: the lines stay in runs.json
        print("launch causes: " + ", ".join(f"{c} {n}" for c, n in causes.items()) + " (runs.json: cause, cause_line)")
    if train and gates:  # states and counts: a training batch has no verdict, its failures go to mining
        ro, cli = gates["rollouts"], cli_name()
        print(
            f"train batch: {sum(r['status'] == 'OK' for r in results)} of {len(runs)} launch(es) OK, {ro['seen']} of "
            f"{ro['expected']} rollouts; no gates and no verdict; next: {cli + ' ' if cli else ''}flywheel mine "
            f"alpasim-batch/{run_id or '<run-id>'} (the plan)"
        )
    if any(r["status"] in LAUNCH_FAILED for r in results) or len(results) < len(runs):
        return 1, files
    # gates: must PASS; only a gate_policy: the relative verdict decides; a train library has no verdict
    if gates and not train and gates["status"] != "PASS" and (library["gates"] or not rel):
        return 3, files
    return (L.P.EXIT[rel["verdict"]] if rel else 0), files


def _identity(library: dict | None) -> tuple:
    """What REPORT= may not change about a library besides its scenarios: its name and the set it evaluates."""
    return (library["name"], (library["split"] or {}).get("set")) if library else (None, None)


def report_only(args) -> int:
    """--report <dir>: gates and summaries again from a batch directory (its runs.json and batch.<ext>, the copy that ran)
    with local files only: no upload, and no AWS call but the read-only reads of a --baseline run ID (the contract's
    bucket and the batch's folder; a local baseline folder keeps it offline). Only gates and marks may change;
    scenarios that differ from the copy are refused (exit 2), so the evidence in a batch's folder always comes from the
    batch that ran the launches. With no read of the runs that a scene's data came from, it prints the path of
    summary.md, not its tables (values_withheld, fail closed)."""
    d = args.report
    try:
        copies = [p for p in d.glob("batch.*") if p.suffix.lower() in BATCH_SUFFIXES]
        if len(copies) != 1:
            raise ValueError(f"{d}: expected one batch.<yaml|yml|csv|json>, the copy that ran")
        items, ran_items = load_batch(args.batch), load_batch(copies[0])
        if items != ran_items:
            raise ValueError(f"its items differ from {copies[0]}, the copy that ran: only gates may change")
        runs = expand(items)
        split = d / "split.csv"
        library = load_library(args.batch, items, runs, split)
        ran = load_library(copies[0], ran_items, runs, split)
        if _identity(library) != _identity(ran):
            raise ValueError(f"its library block differs from {copies[0]}, the copy that ran")
        results = json.loads((d / "runs.json").read_text(encoding="utf-8"))
        if not isinstance(results, list) or (
            library
            and not all(isinstance(r, dict) and {"scenario", "per_rollout", "record"} <= set(r) for r in results)
        ):
            raise ValueError(
                f"{d}/runs.json has no per-rollout metrics or run.json records (a batch run before "
                "scenario libraries): run the batch again"
            )
    except (OSError, ValueError) as e:
        print(f"ERROR: {args.batch}: {e}", file=sys.stderr)
        return 2
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = args.out or (REPO / "build" / "alpasim-batch" / f"{ts}-report")
    outdir.mkdir(parents=True, exist_ok=True)
    base = None
    try:
        # the baseline is compared with the copy that ran; the policy is the given file's
        base = plan_baseline(args, library, ran)
        if args.baseline and base is None:  # a run ID: the one AWS read of --report
            base = load_baseline(baseline_folder(args.baseline, gpu_bucket(args.region), args.region, outdir))
            check_baseline(base, ran, ran["sha256"], args.baseline)
        if base is not None:  # reused launches are also the earlier batch's
            check_independent(base, [r.get("run_id") for r in results if r.get("reused_from")], args.baseline)
    except (OSError, ValueError) as e:
        print(f"ERROR: {args.batch}: --baseline: {e}", file=sys.stderr)
        return 2
    own = _json_file(d / "run.json") or {}
    run_id = (own.get("run_id") if own.get("stage") == "alpasim-batch" else None) or (
        _json_file(d / "gates.json") or {}
    ).get("run_id")
    meta = [
        ("batch file", args.batch.name),
        ("sha256", _sha256(args.batch)),
        ("ran as", f"{d.name}/{copies[0].name} sha256 {_sha256(copies[0])}"),
        ("generated (UTC)", ts),
    ]
    rc, files = finish(results, runs, library, outdir, args, meta, ran and ran["sha256"], baseline=base, run_id=run_id)
    print(f"local: {outdir}/ ({', '.join(f.name for f in files)}; nothing uploaded)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
