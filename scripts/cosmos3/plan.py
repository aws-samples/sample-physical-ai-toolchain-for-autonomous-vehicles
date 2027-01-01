#!/usr/bin/env python3
"""plan.py: presets, requests and guardrail evidence for the Cosmos 3 stages (standard library only).

The stages are future prediction (launch cosmos3, MODE=predict), Transfer-Auto (launch cosmos3-auto, MODE=auto) and
the caption A/B (launch cosmos3-caption, MODE=caption). See docs/design/cosmos3.md D2, D5, D7 and D10. The callers
are run_cosmos3.sh (GPU side), bin/run-gpu.sh and launch presets cosmos3 (operator side):

  plan.py list DIR…                                   The presets (name, mode, description)
  plan.py validate FILE… --mode predict|auto          Checks the presets (exit code 1 if one is not valid)
  plan.py presets LIST --dir DIR --mode predict|auto  Normalises PRESET ('a, b,a' → a,b; empty = default), checks each
  plan.py texts --dir DIR --presets a,b --out JSON    The prompts for the text pre-check (the same strings as
                                                      the requests)
  plan.py budget --samples N                          "GEN_MIN GUARD_MIN UPLOAD_MIN" (generation cap, billing
                                                      guard, upload; minutes)
  plan.py interface --file JSON --ref SHA [--offload] Checks the framework-interface.json of the pin step
                                                      (missing = exit code 3)
  plan.py context --src MP4 --out MP4 [--end-s N]     The context video (the 1 s before --end-s; without it,
                                                      --src). Prints the integer fps
  plan.py override --file TXT                         Checks NEGATIVE_PROMPT_S3 (size, UTF-8, characters).
                                                      Prints its sha256
  plan.py negative --mode predict|auto --dir DIR --presets a,b --interface JSON --checkout DIR --texts JSON --out JSON
                   [--override TXT]
                                                      The negative prompt of each preset: NVIDIA's text without the
                                                      dropped clauses, or the one override text. Adds the override to
                                                      the --texts of the text pre-check. Prints the dropped clauses
                                                      (per preset, one JSON line)
  plan.py requests --manifest TSV --dir DIR --inputs DIR --fps TSV --text-pass JSON --negative JSON --out JSONL
                   [--seed S] [--guidance G] [--num-steps K]
                                                      The requests (one line per sample), only for the presets that
                                                      passed the pre-check
  plan.py argv --interface JSON --requests JSONL --out-dir DIR --checkpoint DIR [--offload]
                                                      The arguments for the framework's python (one per line)
  plan.py hf-overlay --hub DIR --out DIR --copy REPO=REV… --link REPO=REV…
                                                      The HF cache that the framework process reads (refs/main = the
                                                      pinned revision)
  plan.py evidence --setup-args JSON --log FILE [--log FILE] --ref SHA [--reasoner]
                                                      The guardrail evidence. Prints guardrail_coverage (exit code 1 if
                                                      the evidence is not enough)
  plan.py collect --interface JSON --gen DIR --manifest TSV --outputs DIR --out JSON
                                                      Moves each request's video to
                                                      outputs/<preset>/<clip_id>_<preset>.mp4 and records its shape
  plan.py summary --run-id R --s3 URI --manifest TSV --outputs DIR --collect JSON --text-pass JSON --gate DIR
                  --coverage C --upload-ok 0|1 --out JSON
                                                      summary.json (the shape of Transfer, plus mode and the pre-check).
                                                      Prints "<succeeded> <total>"

Transfer-Auto (MODE=auto. The views are NCore camera IDs in the order of ncore_plan.VIEWS. A request is named
<clip_id>_<preset>):
  plan.py wsm-run --run-json JSON                     Checks the run.json of WSM_RUN. Prints
                                                      "views<TAB>clip_id<TAB>ncore_start_s<TAB>scenario_run<TAB>source"
                                                      ('-' for the start of a scenario or sequence and the scenario of
                                                      a clip or sequence; source: clip, scenario or sequence)
  plan.py scenario-captions --scenario JSON --cameras c,… --out DIR
                                                      <camera>.json of a scenario's WSM run: its description and look
                                                      (transfer_spec.py scenario_prompt) in every view
  plan.py auto-budget --presets N --lidar-out 0|1     "GEN_MIN GUARD_MIN UPLOAD_MIN"
  plan.py auto-captions --dir DIR --presets a,b --cameras c,… --captions DIR --out DIR --texts JSON
                                                      captions/<preset>/<camera>.json (the view caption + the preset's
                                                      property sentence), and {<preset>/<camera>: text} for the text
                                                      pre-check
  plan.py auto-requests --dir DIR --presets a,b --cameras c,… --clip-id ID --controls DIR --captions DIR
                        --text-pass JSON --negative JSON --lidar-out 0|1 --out JSONL [--seed S] [--guidance G]
                                                      The requests (one line per preset), only for the presets whose
                                                      every view passed the pre-check. Prints those preset names
                                                      (comma-separated)
  plan.py auto-argv --interface JSON --requests JSONL --out-dir DIR --checkpoint DIR --cp-size N [--offload]
                                                      The arguments for torchrun (one per line)
  plan.py auto-videos --interface JSON --gen DIR --clip-id ID --presets a,b --cameras c,… --blurred DIR --out TSV
                                                      The views for the runner's face blur (guardrail_pass.py --videos)
  plan.py auto-collect --interface JSON --gen DIR --clip-id ID --presets a,b --cameras c,… --lidar-out 0|1 --outputs DIR
                       --out JSON [--blurred DIR --blur-pass JSON]
                                                      Moves to outputs/<preset>/ only the presets that have every view
                                                      (and the LiDAR output)
  plan.py auto-points --points DIR --outputs DIR --clip-id ID --presets a,b --out JSON
                                                      Copies the points that lidar_points.py wrote in points/ to
                                                      outputs/<preset>/ (only regular files with the expected names)
  plan.py auto-summary --run-id R --s3 URI --clip-id ID --views v,… --presets a,b --cameras c,… --collect JSON
                       --text-pass JSON --coverage C --video-guardrail-by framework|runner --lidar-out 0|1
                       --upload-ok 0|1 --out JSON [--blur-pass JSON] [--points JSON]
                                                      summary.json. Prints "<succeeded> <total>"

Caption A/B (launch cosmos3-caption, MODE=caption. The requests are named c000…, in the order of clips.json):
  plan.py caption-budget --max-clips N                "CLIPS GEN_MIN GUARD_MIN UPLOAD_MIN" (empty = the default count)
  plan.py caption-plan --index JSON --camera C --max-clips N --out JSON
                                                      The plan for camera C of the first N windows of the drive's
                                                      clips.json that have it. Prints "request<TAB>clip name", the
                                                      name clip=<NNNNNN>/<C>.mp4 (relative to the window folder)
  plan.py caption-texts --out JSON                    The prompt for the text pre-check (the same string as
                                                      the requests)
  plan.py caption-requests --plan JSON --clips DIR --text-pass JSON --out JSONL
                                                      The reasoner requests (one line per clip). Prints their count
  plan.py caption-argv --interface JSON --requests JSONL --out-dir DIR --checkpoint DIR [--offload]
                                                      The arguments for the framework's python (one per line)
  plan.py redact --log RAW --out LOG                  Removes from the log the texts that the guardrail
                                                      blocked (upload LOG, not RAW)
  plan.py caption-collect --plan JSON --gen DIR --clips DIR --log RAW --bucket B --clips-prefix P --s3 URI --run-id R
                          --model-revision REV --started T --ended T --text-pass JSON --out-dir DIR
                          [--stage3b DIR --stage3b-uri URI]
                                                      captions.json (the Stage 3b shape), compare.json and compare.md;
                                                      DIR holds Stage 3b's clip=<NNNNNN>/<C>.captions.json
  plan.py caption-summary --out-dir DIR --run-id R --s3 URI --clips-prefix P --text-pass JSON --coverage C
                          --upload-ok 0|1 --out JSON
                                                      summary.json. Prints "<succeeded> <total>"

The manifest is "clip_s3<TAB>clip_id<TAB>preset" (the same as run_transfer.sh and quality_gate.py). The upstream names
that the design checked are constants here. The pin step checks the other names, and they are only in
framework-interface.json: the CLI's input and output flags, the location of each request's video and LiDAR output,
the Transfer-Auto negative-prompt file, the text and video check functions, and the LiDAR ray function (the "Upstream
interface" table of the design). The requests and the presets have no guardrail keys.

Negative prompt (design D5, D7): the default is NVIDIA's text. For Transfer-Auto, the script reads the file that
negative_prompt of framework-interface.json names in the checkout. It removes the preset's negative_prompt_drop clauses
(each one is a sentence of that text, as it stands) and puts the result in each request as per_view_negative_prompt.
It does not use the CLI flag, because the flag overrides the request. If a clause is not in the text, the run stops
before generation. The future-prediction presets drop no clauses. So their requests have no negative_prompt, and the
framework default (NVIDIA's neg_prompts.json) applies. In both modes, NEGATIVE_PROMPT_S3 replaces the text of every
preset (without the drop clauses), and it goes into the requests only if it passed the text pre-check. The repository
does not hold NVIDIA's text: the presets name only the clauses to drop.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(os.path.dirname(_HERE), "transfer_ncore")]  # the same layout as scripts/
# Standard library only, as this file.
from ncore_plan import VIEWS  # noqa: E402
from wsm_controls import FPS as AUTO_FPS, FRAMES as AUTO_FRAMES, probe, safetensors_header, shape_errors  # noqa: E402

MODES = ("predict", "auto")
NAME_RE = re.compile(r"^[a-z0-9_]{1,64}$")
# Only these keys: a preset cannot bring in a guardrail setting or a framework option. Transfer-Auto has no step
# count, because the billing guard uses AUTO_STEPS (D7).
PRESET_KEYS = {
    "predict": {"name", "mode", "description", "prompt", "guidance", "num_steps", "seed"},
    "auto": {"name", "mode", "description", "properties", "guidance", "seed", "negative_prompt_drop"},
}
DEFAULT_PRESET = {"predict": "cut_in", "auto": "night_rain"}
# The key and label of each sentence after the caption, in this order. A value has no '.', because '.' ends a sentence.
PROPERTIES = (
    ("time_of_day", "Time of day"),
    ("weather", "Weather"),
    ("road_surface", "Road surface"),
    ("region", "Region"),
)
PROPERTY_RE = re.compile(r"^[A-Za-z0-9 ,'-]{1,60}$")
# Per-instance caps (copies of stacks/sfn_runner/stages.py COSMOS3_MAX_PRESETS / COSMOS3_MAX_SAMPLES).
MAX_PRESETS, MAX_SAMPLES = 4, 8
# Billing-guard estimates. Setup = token, clip and model downloads, NCore environment, uv sync. Load = text pre-check
# and model load (docs/design/cosmos3.md).
SETUP_MIN, LOAD_MIN, SAMPLE_MIN, UPLOAD_MIN = 60, 15, 15, 10
# The context is the last latent frame (5 frames). 189 is the upstream default (D5).
NUM_FRAMES, CONTEXT_MIN_FRAMES, CONTEXT_SECONDS = 189, 5, 1
RESOLUTION, ASPECT_RATIO = "720", "16,9"
FFMPEG = "ffmpeg"
INFERENCE_MODULE = "cosmos_framework.scripts.inference"
CHECKPOINT_FLAG = "--checkpoint-path"
INTERFACE_KEYS = {
    "cosmos_framework_ref",
    "input_flag",
    "output_flag",
    "offload_guardrail_flag",
    "video",
    "text_check",
    "multiview_video",
    "lidar_output",
    "negative_prompt",
    "video_check",
    "lidar_rays",
}
FLAG_RE = re.compile(r"^--[a-z][a-z0-9-]*$")
PATH_RE = re.compile(r"^[A-Za-z0-9_./-]*$")
FUNC_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
# run_cosmos3.sh's default COSMOS_FRAMEWORK_REF: the guardrail coverage was read at this commit (D2).
PINNED_FRAMEWORK_REF = "PIN_COSMOS_FRAMEWORK_REF"
# Two of text_guard.py FAIL_LINES. One such log line makes the evidence void.
FAILED_CHECK = ("Unexpected error occurred when running Qwen3Guard guardrail", "Error reading file")
# With this log line of the pinned commit, the coverage is the text check and the face blur.
CLASSIFIER_DISABLED = "Video content safety classifier is disabled"
COVERAGE_AT_PIN, COVERAGE_UNKNOWN = "text+face_blur", "unverified"
# 1 chunk = 297 frames of the 30 fps control video (D7). Minute estimates: setup and load as SETUP_MIN, without the
# NCore environment. LiDAR = the extra generation, face blur and points time.
AUTO_GUIDANCE, AUTO_CONTROL_GUIDANCE, AUTO_SHIFT, AUTO_STEPS = 3, 1, 10, 35
AUTO_SETUP_MIN, AUTO_LOAD_MIN, AUTO_PRESET_MIN, AUTO_LIDAR_PRESET_MIN, AUTO_UPLOAD_MIN = 60, 20, 60, 20, 15
# One torchrun process for all presets: one model load. The runner sets cp-size to the GPU count.
AUTO_ARGS = (
    "--resolution",
    RESOLUTION,
    "--num-steps",
    str(AUTO_STEPS),
    "--cfgp-size",
    "1",
    "--no-use-torch-compile",
    "--no-diffusion-cache",
)
# NVIDIA's Transfer-Auto negative prompt file is one line of '. '-separated sentences. The override cap is in bytes (a
# copy of stages.py NEGATIVE_PROMPT_MAX_BYTES). Its pre-check key is upper case, so no preset or view uses it.
CP_FLAG, NEGATIVE_MAX, NEGATIVE_OVERRIDE_MAX_BYTES, DROP_MAX = "--cp-size", 4000, 4000, 8
PREDICT_NEGATIVE_KEY, AUTO_NEGATIVE_KEY, NEGATIVE_TEXT_KEY = (
    "negative_prompt",
    "per_view_negative_prompt",
    "NEGATIVE_PROMPT_S3",
)
NEGATIVE_SOURCES = ("nvidia", "override")
_CLAUSE_SPLIT = re.compile(r"(?<=\.) ")  # split, then ' '.join, gives the original text
# The view captions: the D6 shape, one chunk only.
CAPTION_CHUNK, CAPTION_MAX = f"chunk_0_{AUTO_FRAMES}", 2000
_CTRL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")  # control characters other than a newline
LIDAR_CONTROL = "lidar/lidar_control.safetensors"  # under controls/ of cosmos3-wsm (wsm_controls.LIDAR_NAME)
# Copies of the Stage 3b settings of containers/curation/caption.py (the tests compare them): both models get the same
# instruction, so the operator can compare Nano with Cosmos-Reason1-7B.
CAPTION_PROMPT = (
    "You are analyzing dashcam footage for autonomous-vehicle development. "
    "Describe this driving clip densely and specifically: road type, lane "
    "dynamics, traffic participants (vehicles, pedestrians, cyclists), "
    "traffic signals/signs, weather and lighting, and any safety-critical "
    "events or unusual situations. Reply in 2-4 sentences."
)
CAPTION_VIDEO_FPS, CAPTION_MAX_NEW_TOKENS, CAPTION_DO_SAMPLE = 2, 256, False
CAPTION_MODE, CAPTION_MODEL, STAGE3B_MODEL = "caption", "nvidia/Cosmos3-Nano", "nvidia/Cosmos-Reason1-7B"
# As the Stage 3b default ([stages.captions] windows): each Nano caption has a Reason1-7B pair while that setting is 0
# or at least this. The cap copies stages.py COSMOS3_CAPTION_MAX_CLIPS.
CAPTION_DEFAULT_CLIPS, CAPTION_MAX_CLIPS = 8, 100
# Minute estimates: setup and load as SETUP_MIN, without the NCore environment. One clip = decode, generation and both
# text checks.
CAPTION_SETUP_MIN, CAPTION_LOAD_MIN, CAPTION_CLIP_MIN, CAPTION_UPLOAD_MIN = 60, 15, 1, 10
# The pinned commit's keys (inference/args.py ReasonerDataOverrides). No sound, so enable_sound=false. An .mp4
# vision_path loads as a video at video_fps.
CAPTION_REQUEST_KEYS = (
    "model_mode",
    "name",
    "prompt",
    "vision_path",
    "enable_sound",
    "max_new_tokens",
    "do_sample",
    "video_fps",
)
# A failed or blocked clip does not stop the whole CLI. It does not change the guardrails.
REASONER_ARGS = ("--keep-going",)
CAPTION_TEXT_KEY = "caption_prompt"  # its key in text-pass.json
# Relative to the drive's window folder (stacks/layout.py clip key, stages.py CAMERA)
CLIP_NAME_RE = re.compile(r"^clip=[0-9]{6}/[a-z0-9][a-z0-9_-]{0,63}\.mp4$")
CAMERA_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
# The pinned commit logs this for a reasoner-only run: text output, so no video guardrail.
REASONER_ONLY = "Reasoner-only inputs detected"
COVERAGE_TEXT = "text"
# Upstream log forms: a stopped sample, a text-check block (its reason holds the text), a record start.
SAMPLE_ERROR = re.compile(r"Error generating sample '([A-Za-z0-9_]+)': (.*)")
BLOCKED = "Guardrail blocked prompt"
_LOG_RECORD = re.compile(r"^\[\d\d-\d\d \d\d:\d\d:\d\d\|")
WITHHELD = "<withheld: the text guardrail blocked it>"


class PlanError(ValueError):
    pass


def pinned_framework_ref() -> str:
    """PIN_COSMOS_FRAMEWORK_REF (run_cosmos3.sh loads it from pins.env into the environment). Stops if it is not set."""
    ref = os.environ.get(PINNED_FRAMEWORK_REF, "")
    if not HEX40.match(ref):
        raise PlanError(f"{PINNED_FRAMEWORK_REF} is not set (pins.env not loaded: run_cosmos3.sh loads it first)")
    return ref


class Missing(PlanError):
    pass


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_json(path: str, doc) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)


def read_manifest(path: str) -> list[tuple[str, str, str]]:
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t")[:3]) for line in f if line.count("\t") >= 2]


def _int(v, lo: int, hi: int, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise PlanError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


# --- Presets ----------------------------------------------------------------------------------------------------
def validate_preset(data, stem: str | None = None, mode: str = "predict") -> dict:
    if not isinstance(data, dict):
        raise PlanError("preset must be a JSON object")
    if mode not in PRESET_KEYS:
        raise PlanError(f"mode {mode!r} (one of {', '.join(MODES)})")
    unknown = set(data) - PRESET_KEYS[mode]
    if unknown:
        raise PlanError(f"unknown keys {sorted(unknown)} (allowed: {sorted(PRESET_KEYS[mode])})")
    if data.get("mode") != mode:
        raise PlanError(f"mode {data.get('mode')!r}, this stage runs mode {mode!r}")
    name = data.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise PlanError(f"invalid preset name {name!r}")
    if stem is not None and name != stem:
        raise PlanError(f"name {name!r} does not match file name {stem!r}")
    if mode == "predict" and (not isinstance(data.get("prompt"), str) or not data["prompt"].strip()):
        raise PlanError("prompt is required")
    if mode == "auto":
        props, keys = data.get("properties"), [k for k, _ in PROPERTIES]
        if not isinstance(props, dict) or not props or set(props) - set(keys):
            raise PlanError(f"properties must set one or more of {keys}")
        for k, v in props.items():
            if not isinstance(v, str) or not PROPERTY_RE.match(v):
                raise PlanError(f"properties.{k} must be 1-60 letters, digits, spaces or , ' -: {v!r}")
        if "negative_prompt_drop" in data:
            _drop_list(data["negative_prompt_drop"])
    if not isinstance(data.get("description", ""), str):
        raise PlanError("description must be a string")
    for key, lo, hi in (("guidance", 0, 7), ("num_steps", 1, 200), ("seed", 0, 2**32 - 1)):
        if key in data:
            _int(data[key], lo, hi, key)
    return data


def _drop_list(drop) -> list[str]:
    """negative_prompt_drop: the clauses to remove from NVIDIA's negative prompt. Each one is one sentence of that text,
    as it stands, and ends with '.'. No duplicates, at most DROP_MAX."""
    if not isinstance(drop, list) or not 1 <= len(drop) <= DROP_MAX or len(set(map(str, drop))) != len(drop):
        raise PlanError(f"negative_prompt_drop must be a list of 1-{DROP_MAX} different clauses")
    for c in drop:
        if (
            not isinstance(c, str)
            or not c.endswith(".")
            or c != c.strip()
            or not 2 <= len(c) <= NEGATIVE_MAX
            or _CLAUSE_SPLIT.search(c)
            or re.search(r"[\x00-\x1f\x7f]", c)
        ):
            raise PlanError(
                "negative_prompt_drop: each entry is one sentence of the negative prompt as it stands there, "
                f"ending with '.': {c!r}"
            )
    return drop


def load_preset(path: str, mode: str = "predict") -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise PlanError(f"{path}: {e}") from e
    try:
        return validate_preset(data, os.path.splitext(os.path.basename(path))[0], mode)
    except PlanError as e:
        raise PlanError(f"{path}: {e}") from e


def property_sentence(preset: dict) -> str:
    """The property sentence of a Transfer-Auto preset ('Time of day: night. Weather: heavy rain.'), added after the
    caption."""
    return " ".join(f"{label}: {preset['properties'][k]}." for k, label in PROPERTIES if k in preset["properties"])


def normalize_presets(value: str, mode: str = "predict") -> list[str]:
    """'a, b,a' -> ['a', 'b'] (split at commas, as stages.py does). Empty = the default of the mode."""
    out = []
    for p in (value or "").split(","):
        p = p.strip()
        if p and p not in out:
            if not NAME_RE.match(p):
                raise PlanError(f"invalid preset name {p!r}")
            out.append(p)
    out = out or [DEFAULT_PRESET[mode]]
    if len(out) > MAX_PRESETS:
        raise PlanError(f"{len(out)} presets (at most {MAX_PRESETS} on one instance)")
    return out


def prompt_of(preset: dict) -> str:
    """The prompt of the request. The text pre-check checks this same string."""
    return preset["prompt"].strip()


# --- Billing guard ----------------------------------------------------------------------------------------------
def budget(samples: int) -> tuple[int, int, int]:
    """(GEN_MIN, GUARD_MIN, UPLOAD_MIN). ud_guard_min / wait_min of stages.py STAGES["cosmos3"] are the values at the
    sample cap + 10 / + 20."""
    if not 1 <= samples <= MAX_SAMPLES:
        raise PlanError(f"{samples} sample(s) (clips x presets): 1 to {MAX_SAMPLES} on one instance")
    gen = LOAD_MIN + SAMPLE_MIN * samples
    return gen, SETUP_MIN + gen + UPLOAD_MIN, UPLOAD_MIN


# --- How to call upstream (framework-interface.json, written by the pin step) ---------------------------------
def load_interface(path: str, ref: str | None = None, offload: bool = False) -> dict:
    if not os.path.isfile(path):
        raise Missing(f"{path} is missing: the pin step writes it (docs/design/cosmos3.md D10)")
    doc = _read_json(path)
    if not isinstance(doc, dict) or set(doc) != INTERFACE_KEYS:
        raise PlanError(f"{path}: expected exactly the keys {sorted(INTERFACE_KEYS)}")
    if not isinstance(doc["cosmos_framework_ref"], str) or not HEX40.match(doc["cosmos_framework_ref"]):
        raise PlanError("cosmos_framework_ref must be a 40-hex commit")
    if ref is not None and doc["cosmos_framework_ref"] != ref:
        raise PlanError(
            f"written for cosmos-framework {doc['cosmos_framework_ref'][:12]}, this run checks out {ref[:12]}: "
            "repeat the pin step for this COSMOS_FRAMEWORK_REF"
        )
    for key in ("input_flag", "output_flag"):
        v = doc[key]
        # an input or output flag must not change the guardrails
        if not isinstance(v, str) or not FLAG_RE.match(v) or "guardrail" in v:
            raise PlanError(f"{key} must be one long option (--name), not about the guardrails: {v!r}")
    off = doc["offload_guardrail_flag"]
    if off is not None and not (isinstance(off, str) and FLAG_RE.match(off) and "offload" in off):
        raise PlanError(f"offload_guardrail_flag must be null or the offload option (--…offload…): {off!r}")
    if offload and off is None:
        raise PlanError("OFFLOAD_GUARDRAIL=1 is not an option at this framework commit")
    _template(doc, "video", ("name",))
    _template(doc, "multiview_video", ("name", "camera_key"), ("view",))
    _template(doc, "lidar_output", ("name",))
    neg = doc["negative_prompt"]
    if neg is not None and not (
        isinstance(neg, str) and neg and PATH_RE.match(neg) and ".." not in neg and not neg.startswith("/")
    ):
        raise PlanError(f"negative_prompt must be null or a path inside the checkout, no '..': {neg!r}")
    for key in ("text_check", "video_check"):
        v = doc[key]
        if not isinstance(v, str) or not v.isidentifier() or v.startswith("_"):
            raise PlanError(f"{key} must name a function of the guardrail presets module: {v!r}")
    if not isinstance(doc["lidar_rays"], str) or not FUNC_RE.match(doc["lidar_rays"]):
        raise PlanError(f"lidar_rays must be <module>:<function> of the renderer: {doc['lidar_rays']!r}")
    return doc


def _template(doc: dict, key: str, fields: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    """An output location: a path relative to the output directory, with each {…} of fields once and each {…} of
    optional zero times or once (no '..', no absolute path)."""
    v = rest = doc[key]
    ok = isinstance(v, str) and ".." not in v and not v.startswith("/")
    for f in (*fields, *optional):
        n = rest.count("{" + f + "}") if ok else 0
        ok = ok and (n == 1 or (n == 0 and f in optional))
        rest = rest.replace("{" + f + "}", "") if ok else rest
    if not (ok and PATH_RE.match(rest)):
        names = " and ".join("{" + f + "}" for f in fields) + "".join(f" (optional {{{f}}})" for f in optional)
        raise PlanError(f"{key} must be a path relative to the output directory with {names} once each, no '..': {v!r}")


def _abs(path: str, what: str) -> str:
    if not os.path.isabs(path) or "\n" in path:
        raise PlanError(f"{what} must be an absolute path: {path!r}")
    return path


def argv(iface: dict, requests: str, out_dir: str, checkpoint: str, offload: bool) -> list[str]:
    """The arguments of python -m <INFERENCE_MODULE>. Nothing that changes the guardrails, except the offload of
    OFFLOAD_GUARDRAIL=1."""
    out = [
        "-m",
        INFERENCE_MODULE,
        iface["input_flag"],
        _abs(requests, "--requests"),
        iface["output_flag"],
        _abs(out_dir, "--out-dir"),
        CHECKPOINT_FLAG,
        _abs(checkpoint, "--checkpoint"),
    ]
    if offload:
        out.append(iface["offload_guardrail_flag"])
    return out


# --- Context and requests ---------------------------------------------------------------------------------------
def context(src: str, out: str, end_s: int | None) -> int:
    """Writes the CONTEXT_SECONDS before end_s to out (without end_s, src is the context). Returns the integer fps,
    and requires at least CONTEXT_MIN_FRAMES frames."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if end_s is not None:
        if end_s < CONTEXT_SECONDS:
            raise PlanError(f"--end-s {end_s}: the context needs {CONTEXT_SECONDS} s before it")
        r = subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-ss",
                str(end_s - CONTEXT_SECONDS),
                "-i",
                src,
                "-t",
                str(CONTEXT_SECONDS),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                # moov first: the run page plays it
                "-movflags",
                "+faststart",
                out,
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if r.returncode != 0:
            raise PlanError(f"ffmpeg exit {r.returncode}: {(r.stderr.strip().splitlines() or [''])[-1]}")
    elif os.path.abspath(src) != os.path.abspath(out):
        shutil.copyfile(src, out)
    try:
        shape = probe(out)
    except (subprocess.SubprocessError, ValueError, KeyError) as e:
        raise PlanError(f"ffprobe {out}: {type(e).__name__}") from e
    if shape["frames"] < CONTEXT_MIN_FRAMES or shape["fps"] < 1:
        raise PlanError(
            f"{shape['frames']} frame(s) at {shape['fps']} fps in the context: it needs "
            f"{CONTEXT_MIN_FRAMES} (is the clip long enough for CONTEXT_END_S?)"
        )
    return round(shape["fps"])


def build_requests(
    rows,
    presets_dir: str,
    inputs: str,
    fps: dict[str, int],
    text_pass: dict,
    seed: int | None = None,
    guidance: int | None = None,
    num_steps: int | None = None,
    negative: dict | None = None,
) -> list[dict]:
    """One request per sample, with the D5 keys only (an optional key without a value is not written). Only the
    presets that the pre-check says pass (a missing or unreadable verdict is not pass). If negative (the output of
    plan.py negative) has a text for the preset, the request gets it as negative_prompt."""
    overrides = {"seed": seed, "guidance": guidance, "num_steps": num_steps}
    for key, lo, hi in (("seed", 0, 2**32 - 1), ("guidance", 0, 7), ("num_steps", 1, 200)):
        if overrides[key] is not None:
            _int(overrides[key], lo, hi, key.upper())
    neg = negative_texts(negative, text_pass)
    out = []
    for _clip_s3, cid, name in rows:
        if text_pass.get(name) != "pass":
            continue
        preset = load_preset(os.path.join(presets_dir, f"{name}.json"))
        req = {
            "name": f"{cid}_{name}",
            "model_mode": "video2video",
            "prompt": prompt_of(preset),
            "vision_path": os.path.join(inputs, f"{cid}.mp4"),
            "condition_video_keep": "last",
            "num_frames": NUM_FRAMES,
            "fps": fps[cid],
            "resolution": RESOLUTION,
            "aspect_ratio": ASPECT_RATIO,
        }
        for key, v in overrides.items():
            v = preset.get(key) if v is None else v
            if v is not None:
                req[key] = v
        _put_negative(req, PREDICT_NEGATIVE_KEY, neg, name)
        out.append(req)
    return out


# --- Negative prompt (design D5, D7) ----------------------------------------------------------------------------
def split_clauses(text: str) -> list[str]:
    """Splits into sentences (after '. '). ' '.join gives the original text."""
    return _CLAUSE_SPLIT.split(text)


def drop_clauses(text: str, drop: list[str], preset: str, source: str) -> str:
    """Removes the drop clauses from text (whole sentences only) and keeps the rest as it is. If a drop clause is not
    in text, it stops: the upstream text changed, so the preset's drop list needs a review."""
    clauses = split_clauses(text)
    for c in drop:
        if c not in clauses:
            raise PlanError(
                f"preset {preset}: the negative_prompt_drop clause {c!r} is not a sentence of {source} at "
                "this framework commit (an upstream change): review the preset's drop list; nothing is "
                "generated"
            )
    kept = [c for c in clauses if c not in drop]
    if not kept:
        raise PlanError(f"preset {preset}: negative_prompt_drop removes every sentence of {source}")
    return " ".join(kept)


def read_override(path: str) -> tuple[str, str]:
    """The NEGATIVE_PROMPT_S3 file -> (text, sha256). It must be 1 to NEGATIVE_OVERRIDE_MAX_BYTES bytes of UTF-8, with
    no control characters other than newlines, and not blank."""
    try:
        with open(path, "rb") as f:
            raw = f.read(NEGATIVE_OVERRIDE_MAX_BYTES + 1)
    except OSError as e:
        raise PlanError(f"cannot read the NEGATIVE_PROMPT_S3 copy {path}: {type(e).__name__}") from e
    if not 1 <= len(raw) <= NEGATIVE_OVERRIDE_MAX_BYTES:
        raise PlanError(
            f"NEGATIVE_PROMPT_S3 must be 1-{NEGATIVE_OVERRIDE_MAX_BYTES} bytes ({'over' if raw else 'empty'})"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise PlanError(f"NEGATIVE_PROMPT_S3 is not UTF-8 (byte {e.start})") from e
    if _CTRL.search(text) or not text.strip():
        raise PlanError("NEGATIVE_PROMPT_S3 must be text without control characters (newlines allowed), not blank")
    return text.strip(), hashlib.sha256(raw).hexdigest()


def negative_doc(
    mode: str,
    presets_dir: str,
    presets: list[str],
    iface: dict | None = None,
    checkout: str | None = None,
    override: str | None = None,
) -> dict:
    """{"source": nvidia|override, "texts": {preset: text|None}, "dropped": {preset: [clause]}}. None = the request
    gets no negative-prompt key (future prediction: the framework default; Transfer-Auto: negative_prompt of the
    interface is null)."""
    if mode not in MODES:
        raise PlanError(f"mode {mode!r} (one of {', '.join(MODES)})")
    if override:  # one text for every preset, no drop clauses
        text, _sha = read_override(override)
        return {"source": "override", "texts": dict.fromkeys(presets, text), "dropped": {}}
    if mode == "predict":  # no drop clauses (PRESET_KEYS): the framework default applies
        return {"source": "nvidia", "texts": dict.fromkeys(presets), "dropped": {p: [] for p in presets}}
    rel = (iface or {}).get("negative_prompt")
    base = negative_prompt(os.path.join(_abs(checkout or "", "--checkout"), rel)) if rel is not None else None
    texts, dropped = {}, {}
    for p in presets:
        drop = load_preset(os.path.join(presets_dir, f"{p}.json"), "auto").get("negative_prompt_drop", [])
        if base is None and drop:
            raise PlanError(
                f"preset {p}: negative_prompt_drop names clauses, but framework-interface.json names no "
                "negative-prompt file"
            )
        texts[p] = None if base is None else drop_clauses(base, drop, p, rel)
        dropped[p] = list(drop)
    return {"source": "nvidia", "texts": texts, "dropped": dropped}


def negative_texts(doc: dict | None, text_pass: dict) -> dict | None:
    """The {preset: text|None} for the requests (doc None = no negative-prompt key). The override goes in only if the
    pre-check says pass; otherwise nothing is generated."""
    if doc is None:
        return None
    if (
        not isinstance(doc, dict)
        or doc.get("source") not in NEGATIVE_SOURCES
        or not isinstance(doc.get("texts"), dict)
        or not all(v is None or isinstance(v, str) and v for v in doc["texts"].values())
    ):
        raise PlanError("no readable negative-prompt plan (plan.py negative): nothing is generated")
    if doc["source"] == "override" and text_pass.get(NEGATIVE_TEXT_KEY) != "pass":
        raise PlanError(
            f"the text pre-check says {text_pass.get(NEGATIVE_TEXT_KEY, 'not checked')!r} for "
            "NEGATIVE_PROMPT_S3 (text-pass.json): nothing is generated"
        )
    return doc["texts"]


def _put_negative(req: dict, key: str, texts: dict | None, preset: str) -> None:
    if texts is None:
        return
    if preset not in texts:
        raise PlanError(f"no negative prompt planned for preset {preset} (plan.py negative --presets)")
    if texts[preset] is not None:
        req[key] = texts[preset]


# --- HF cache (the framework process reads only this, with HF_HUB_OFFLINE=1) -----------------------------------
def _repo_dir(hub: str, repo: str) -> str:
    return os.path.join(hub, "models--" + repo.replace("/", "--"))


def _pin(spec: str) -> tuple[str, str]:
    repo, _, rev = spec.partition("=")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not HEX40.match(rev):
        raise PlanError(f"expected <org>/<repo>=<40-hex revision>, got {spec!r}")
    return repo, rev


def _link_tree(src: str, dst: str, folder: str) -> None:
    """dst: a real directory with a link to each entry of src, except <folder>: a real directory with a link to each
    of its entries."""
    os.makedirs(os.path.join(dst, folder))
    for name in os.listdir(src):
        if name != folder:
            os.symlink(os.path.abspath(os.path.join(src, name)), os.path.join(dst, name))
    for name in os.listdir(os.path.join(src, folder)):
        os.symlink(os.path.abspath(os.path.join(src, folder, name)), os.path.join(dst, folder, name))


def hf_overlay(hub: str, out: str, copy: list[str], link: list[str], link_dir: list[str] = ()) -> None:
    """copy: copies the snapshot as real files and points refs/main at that revision (for the models that the
    framework reads without a revision). link: makes the snapshot a link into the shared cache (for the models that
    the code reads at a pinned revision). link_dir (<org>/<repo>=<revision>:<folder>): a link as well, but the snapshot
    and its <folder> are real directories of links, so that a file can be added to <folder> in the overlay only (the
    framework writes its converted sound tokenizer next to Cosmos3-Nano's). For all, the function reads refs/main
    again to check it."""
    dirs = {}
    for spec in link_dir:
        pin, _, folder = spec.rpartition(":")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", folder) or folder in (".", ".."):
            raise PlanError(f"expected <org>/<repo>=<40-hex revision>:<folder>, got {spec!r}")
        dirs[_pin(pin)] = folder
    pins = [(*_pin(s), True) for s in copy] + [(*_pin(s), False) for s in link] + [(*k, False) for k in dirs]
    for repo, rev, _ in pins:
        if not os.path.isdir(os.path.join(_repo_dir(hub, repo), "snapshots", rev)):
            raise PlanError(f"{repo}: no snapshot {rev} in {hub}")
    for (repo, rev), folder in dirs.items():
        if not os.path.isdir(os.path.join(_repo_dir(hub, repo), "snapshots", rev, folder)):
            raise PlanError(f"{repo}: no folder {folder} in snapshot {rev}")
    for repo, rev, real in pins:
        src = os.path.join(_repo_dir(hub, repo), "snapshots", rev)
        dst = os.path.join(_repo_dir(out, repo), "snapshots", rev)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.islink(dst) or os.path.isfile(dst):
            os.remove(dst)
        elif os.path.isdir(dst):
            shutil.rmtree(dst)
        if real:
            shutil.copytree(src, dst, symlinks=False)  # copy the HF blob content, not the links
        elif (repo, rev) in dirs:
            _link_tree(src, dst, dirs[(repo, rev)])
        else:
            os.symlink(os.path.abspath(src), dst)
        refs = os.path.join(_repo_dir(out, repo), "refs")
        os.makedirs(refs, exist_ok=True)
        with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
            f.write(rev)
    for repo, rev, _ in pins:
        with open(os.path.join(_repo_dir(out, repo), "refs", "main"), encoding="utf-8") as f:
            if f.read().strip() != rev or not os.path.isdir(os.path.join(_repo_dir(out, repo), "snapshots", rev)):
                raise PlanError(f"{repo}: the overlay does not resolve main to {rev}")


# --- Guardrail evidence -----------------------------------------------------------------------------------------
def evidence(setup_args: str, logs: str | list[str], ref: str, reasoner: bool = False) -> str:
    """Returns guardrail_coverage if setup_args.json (written by the framework's rank 0) has guardrails: true and the
    logs (the generation, and the runner's face blur if it ran) have no FAILED_CHECK line. The result is text+face_blur
    only at the pinned commit with the CLASSIFIER_DISABLED line, else unverified. For the reasoner (captions), it is
    text only at the pinned commit with the reasoner-only line."""
    doc = _read_json(setup_args)
    if not isinstance(doc, dict):
        raise PlanError(
            f"no readable setup_args.json ({setup_args}): the framework did not record its guardrail setting"
        )
    if doc.get("guardrails") is not True:
        raise PlanError(f"setup_args.json says guardrails={doc.get('guardrails')!r}, not true")
    text = ""
    for log in [logs] if isinstance(logs, str) else logs:
        try:
            with open(log, encoding="utf-8", errors="replace") as f:
                text += f.read()
        except OSError as e:
            raise PlanError(f"cannot read the log {log}: {e}") from e
    for line in FAILED_CHECK:
        if line in text:
            raise PlanError(f"the log has the line {line!r}: the runner counts it as a failed text check")
    pinned = ref == pinned_framework_ref()
    if reasoner:
        return COVERAGE_TEXT if pinned and REASONER_ONLY in text else COVERAGE_UNKNOWN
    return COVERAGE_AT_PIN if pinned and CLASSIFIER_DISABLED in text else COVERAGE_UNKNOWN


# --- Outputs ----------------------------------------------------------------------------------------------------
def own_file(root: str, path: str) -> bool:
    """A regular file under root that no link leads to. The offline user owns gen/ and blurred/: through a link, root
    would move, read or upload a file of its own."""
    real = os.path.realpath(path)
    return os.path.isfile(real) and real == os.path.join(os.path.realpath(root), os.path.relpath(path, root))


def collect(iface: dict, gen: str, rows, outputs: str) -> dict:
    """Moves each request's video to outputs/<preset>/<clip_id>_<preset>.mp4 (no link). Returns the ffprobe shape
    (frames, fps, width, height)."""
    out = {}
    for _clip_s3, cid, preset in rows:
        name = f"{cid}_{preset}"
        src = os.path.join(gen, iface["video"].format(name=name))
        if not own_file(gen, src):
            continue
        dst = os.path.join(outputs, preset, f"{name}.mp4")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        try:
            out[name] = probe(dst)
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            out[name] = {"probe_error": f"{type(e).__name__}: {e}"[:200]}
    return out


def summary(a) -> dict:
    rows = read_manifest(a.manifest)
    shapes = _read_json(a.collect) or {}
    text_pass = _read_json(a.text_pass) or {}
    gate = _read_json(os.path.join(a.gate, "status.json")) or {"status": "degraded", "reason": "no status.json"}
    s3 = a.s3.rstrip("/")
    samples = []
    for clip_s3, cid, preset in rows:
        name = f"{cid}_{preset}"
        where = "rejected" if os.path.isfile(os.path.join(a.gate, "rejected", preset, f"{name}.mp4")) else "outputs"
        made = (
            where == "rejected" or os.path.isfile(os.path.join(a.outputs, preset, f"{name}.mp4"))
        ) and "probe_error" not in shapes.get(name, {})  # unreadable by ffprobe (cut short by a timeout): no output
        verdict = text_pass.get(preset, "not checked")
        s = {
            "clip": clip_s3,
            "clip_id": cid,
            "preset": preset,
            "output": f"{s3}/{where}/{preset}/{name}.mp4",
            "text_pass": verdict,
            "ok": verdict == "pass" and made and a.upload_ok == "1",
        }
        if made:
            s.update(shapes.get(name, {}))
        scores = _read_json(os.path.join(a.gate, "scores", preset, f"{name}.json")) or {}
        if scores.get("verdict"):
            s["verdict"] = scores["verdict"]
        if verdict != "pass":
            s["error"] = f"text pre-check: {verdict} (text-pass.json); not generated"
        elif not made:
            s["error"] = "no output video (see infer.log)"
        elif a.upload_ok != "1":
            s["error"] = "output upload to S3 failed"
        samples.append(s)
    ok = sum(s["ok"] for s in samples)
    return {
        "run_id": a.run_id,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "mode": "predict",
        "guardrails": {
            "requested": "on",
            "text_pass": text_pass,
            "coverage": a.coverage,
            "video_guardrail_by": "framework",
            "evidence": [f"{s3}/meta/setup_args-generate.json", f"{s3}/infer.log", f"{s3}/text-pass.json"],
        },
        "quality_gate": gate,
        "presets": sorted({s["preset"] for s in samples}),
        "total": len(samples),
        "succeeded": ok,
        "failed": len(samples) - ok,
        "samples": samples,
    }


# --- Transfer-Auto (MODE=auto, design D7) -----------------------------------------------------------------------
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


# As stacks/layout.py RUN_ID_RE and stages.py SCENARIO_CLIP, SEQUENCE_CLIP
RUN_ID_RE = re.compile(r"^[0-7][0-9a-hjkmnp-tv-z]{25}$")
SCENARIO_CLIP_RE = re.compile(r"^scenario-[A-Za-z0-9_-]{1,64}-[0-9a-f]{12}$")
SEQUENCE_CLIP_RE = re.compile(r"^sequence-[A-Za-z0-9_-]{1,64}-[0-9a-f]{12}$")


def wsm_run(doc) -> tuple[str, str, str, str, str]:
    """The run.json of WSM_RUN -> (views, clip_id, ncore_start_s, scenario_run, source). Only a succeeded launch
    cosmos3-wsm run (the same rule as stacks/sfn_runner/stages.py wsm_run_errors). A clip's run has scenario_run '-';
    a scenario's or a sequence's has its RDS-HQ clip name as clip_id and the start '-' (a sequence's also scenario_run
    '-'). source: clip, scenario or sequence."""
    if not isinstance(doc, dict):
        raise PlanError("no readable run.json of that run (WSM_RUN must be a finished cosmos3-wsm run)")
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    views, clip, start = str(p.get("views") or ""), str(p.get("clip_id") or ""), str(p.get("ncore_start_s") or "0")
    if doc.get("status") != "SUCCEEDED" or p.get("mode") != "wsm":
        raise PlanError(
            f"the run is {doc.get('status')!r} mode {p.get('mode')!r}: WSM_RUN must be a finished cosmos3-wsm run"
        )
    if not views or any(v not in VIEWS for v in views.split(",")):
        raise PlanError(f"the run names no known views ({views!r})")
    if p.get("scenario_run"):
        scenario, clip = str(p["scenario_run"]), str(p.get("scenario_clip") or "")
        if not RUN_ID_RE.match(scenario) or not SCENARIO_CLIP_RE.match(clip):
            raise PlanError(f"the run names no scenario run and RDS-HQ clip ({scenario!r}, {clip!r})")
        return views, clip, "-", scenario, "scenario"
    if p.get("sequence_clip"):
        clip = str(p["sequence_clip"])
        if not SEQUENCE_CLIP_RE.match(clip):
            raise PlanError(f"the run names no RDS-HQ clip of its sequence ({clip!r})")
        return views, clip, "-", "-", "sequence"
    if not UUID_RE.match(clip) or not start.isdigit():
        raise PlanError(f"the run names no clip or start ({clip!r}, {start!r})")
    return views, clip, start, "-", "clip"


def scenario_captions(scenario: str, cameras: list[str], out: str) -> str:
    """<out>/<camera>.json for a scenario's WSM run (the captions-in of auto_captions): the description and look of its
    scenario.json (transfer_spec.py scenario_prompt, one folder up as in scripts/) in every view. Returns the text."""
    sys.path.insert(0, os.path.dirname(_HERE))
    import transfer_spec  # only this mode reads it (run_auto fetches it next to cosmos3/)

    try:
        text = transfer_spec.scenario_prompt(transfer_spec.read_scenario(scenario))  # with its size limit
    except transfer_spec.PresetError as e:
        raise PlanError(str(e)) from None
    for c in cameras:
        _write_json(os.path.join(out, f"{c}.json"), caption_doc(text))
    return text


def auto_budget(presets: int, lidar: bool) -> tuple[int, int, int]:
    """(GEN_MIN, GUARD_MIN, UPLOAD_MIN). ud_guard_min / wait_min of stages.py STAGES["cosmos3-auto"] are the values
    at the cap (MAX_PRESETS, with LiDAR) + 10 / + 20."""
    if not 1 <= presets <= MAX_PRESETS:
        raise PlanError(f"{presets} preset(s): 1 to {MAX_PRESETS} on one instance")
    gen = AUTO_LOAD_MIN + (AUTO_PRESET_MIN + (AUTO_LIDAR_PRESET_MIN if lidar else 0)) * presets
    return gen, AUTO_SETUP_MIN + gen + AUTO_UPLOAD_MIN, AUTO_UPLOAD_MIN


def caption_doc(text: str) -> dict:
    return {"caption_structured": {CAPTION_CHUNK: {"start_frame": 0, "end_frame": AUTO_FRAMES, "caption": text}}}


def read_caption(path: str) -> str:
    """A view caption, in the caption_doc shape only: one chunk, frames 0 to AUTO_FRAMES, 1 to CAPTION_MAX characters,
    no control characters other than newlines."""
    doc = _read_json(path)
    chunk = (
        (doc.get("caption_structured") or {}) if isinstance(doc, dict) and set(doc) == {"caption_structured"} else {}
    )
    c = chunk.get(CAPTION_CHUNK) if isinstance(chunk, dict) and set(chunk) == {CAPTION_CHUNK} else None
    text = c.get("caption") if isinstance(c, dict) and set(c) == {"start_frame", "end_frame", "caption"} else None
    if (
        not isinstance(text, str)
        or type(c["start_frame"]) is not int
        or type(c["end_frame"]) is not int
        or (c["start_frame"], c["end_frame"]) != (0, AUTO_FRAMES)
    ):
        raise PlanError(f"{path}: missing, or not {json.dumps(caption_doc('…'))}")
    if not text.strip() or len(text) > CAPTION_MAX or _CTRL.search(text):
        raise PlanError(f"{path}: the caption must be 1-{CAPTION_MAX} characters without control characters")
    return text.strip()


def without_preset_properties(caption: str, preset: dict) -> str:
    """The caption without its '<label>: <value>.' sentences of the properties that the preset sets. The look of a
    scenario ('Time of day: afternoon.') has the same form, and the preset's sentence comes after it: one value per
    property, so that the caption does not ask for two times of day."""
    labels = [label for k, label in PROPERTIES if k in preset["properties"]]
    if not labels:
        return caption
    pattern = rf"(?:^| )(?:{'|'.join(map(re.escape, labels))}): {PROPERTY_RE.pattern[1:-1]}\.(?= |$)"
    return re.sub(pattern, "", caption, flags=re.MULTILINE).strip()


def auto_captions(
    presets_dir: str, presets: list[str], cameras: list[str], captions_in: str, out: str
) -> dict[str, str]:
    """captions/<preset>/<camera>.json = the view caption + the preset's property sentence (no second model); the
    preset's value replaces a caption sentence of the same property. Returns {<preset>/<camera>: text} for the text
    pre-check (the same strings that the generation process reads)."""
    base = {c: read_caption(os.path.join(captions_in, f"{c}.json")) for c in cameras}
    texts = {}
    for name in presets:
        preset = load_preset(os.path.join(presets_dir, f"{name}.json"), "auto")
        sentence = property_sentence(preset)
        for c in cameras:
            texts[f"{name}/{c}"] = f"{without_preset_properties(base[c], preset)} {sentence}".strip()
            _write_json(os.path.join(out, name, f"{c}.json"), caption_doc(texts[f"{name}/{c}"]))
    return texts


def auto_requests(
    presets_dir: str,
    presets: list[str],
    cameras: list[str],
    clip_id: str,
    controls: str,
    captions: str,
    text_pass: dict,
    lidar: bool,
    seed: int | None = None,
    guidance: int | None = None,
    negative: dict | None = None,
) -> list[dict]:
    """One request per preset, in the D7 shape: the prompt is empty, and only the property sentence of the caption sets
    the look. Only the presets whose every view passed the pre-check (a missing or unreadable verdict is not pass). If
    negative (the output of plan.py negative) has a text for the preset, the request gets it as
    per_view_negative_prompt (one text that all views share; upstream TextDataOverrides)."""
    if seed is not None:
        _int(seed, 0, 2**32 - 1, "SEED")
    if guidance is not None:
        _int(guidance, 0, 7, "GUIDANCE")
    neg = negative_texts(negative, text_pass)
    out = []
    for name in presets:
        if any(text_pass.get(f"{name}/{c}") != "pass" for c in cameras):
            continue
        preset = load_preset(os.path.join(presets_dir, f"{name}.json"), "auto")
        views = []
        for c in cameras:
            control = os.path.join(controls, "wsm4", f"{c}.mp4")
            if not os.path.isfile(control):
                raise PlanError(f"no WSM control {control}")
            views.append(
                {"camera_key": c, "control_path": control, "caption_path": os.path.join(captions, name, f"{c}.json")}
            )
        req = {
            "name": f"{clip_id}_{name}",
            "model_mode": "text2video",
            "prompt": "",
            "wsm": {},
            "multiview": {"load_caption_from_data": True, "use_first_chunk_only": True, "views": views},
            "resolution": RESOLUTION,
            "aspect_ratio": ASPECT_RATIO,
            "fps": AUTO_FPS,
            "num_frames": AUTO_FRAMES,
            "num_video_frames_per_chunk": AUTO_FRAMES,
            "guidance": guidance if guidance is not None else preset.get("guidance", AUTO_GUIDANCE),
            "control_guidance": AUTO_CONTROL_GUIDANCE,
            "shift": AUTO_SHIFT,
            "num_steps": AUTO_STEPS,
            "seed": seed if seed is not None else preset.get("seed", 0),
        }
        if lidar:
            control = os.path.join(controls, LIDAR_CONTROL)
            if not os.path.isfile(control):
                raise PlanError(f"no LiDAR control {control}")
            req["lidar"] = {"control_path": control}
        _put_negative(req, AUTO_NEGATIVE_KEY, neg, name)
        out.append(req)
    return out


def auto_argv(iface: dict, requests: str, out_dir: str, checkpoint: str, cp_size: int, offload: bool) -> list[str]:
    """The arguments after torchrun --standalone --nproc-per-node=N (from -m). Nothing that changes the guardrails. The
    negative prompt is only in per_view_negative_prompt of the request, because the CLI flag overrides the request."""
    out = [
        *argv(iface, requests, out_dir, checkpoint, False),
        *AUTO_ARGS,
        CP_FLAG,
        str(_int(cp_size, 1, 8, "--cp-size")),
    ]
    if offload:
        out.append(iface["offload_guardrail_flag"])
    return out


def negative_prompt(path: str) -> str:
    """NVIDIA's Transfer-Auto negative prompt: one line of the file in the checkout (1 to NEGATIVE_MAX characters, no
    control characters)."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().rstrip("\n")
    except (OSError, UnicodeDecodeError) as e:
        raise PlanError(
            f"no readable negative-prompt file {path} in the checkout (framework-interface.json "
            f"negative_prompt): {type(e).__name__}"
        ) from e
    if not text.strip() or len(text) > NEGATIVE_MAX or re.search(r"[\x00-\x1f\x7f]", text):
        raise PlanError(
            f"{path}: the negative prompt must be one line of 1-{NEGATIVE_MAX} characters without control characters"
        )
    return text.strip()


def _view_source(iface: dict, gen: str, req: str, camera: str, view: int, blurred: str | None, preset: str) -> str:
    """The generated video of a view ({view} = its 2-digit index in the request's views: upstream
    safe_multiview_camera_name), or the blurred video."""
    if blurred:
        return os.path.join(blurred, preset, f"{camera}.mp4")
    return os.path.join(gen, iface["multiview_video"].format(name=req, camera_key=camera, view=f"{view:02d}"))


def auto_videos(iface: dict, gen: str, clip_id: str, presets: list[str], cameras: list[str], blurred: str) -> list[str]:
    """The list for the runner's face blur (preset<TAB>camera<TAB>generated video<TAB>blurred video): every view of
    every preset."""
    return [
        f"{p}\t{c}\t{_view_source(iface, gen, f'{clip_id}_{p}', c, i, None, p)}\t{os.path.join(blurred, p, c + '.mp4')}"
        for p in presets
        for i, c in enumerate(cameras)
    ]


def auto_collect(
    iface: dict,
    gen: str,
    clip_id: str,
    presets: list[str],
    cameras: list[str],
    outputs: str,
    lidar: bool,
    blurred: str | None = None,
    blur_pass: dict | None = None,
) -> dict:
    """Moves only the presets that have every view (and the LiDAR output) to
    outputs/<preset>/<clip_id>_<preset>_<camera>.mp4 (and _lidar.safetensors). With blurred, it uses only the blurred
    videos of the presets that passed the runner's face blur, and never moves an unblurred video.
    Returns {preset: {"ok", "views": {camera: shape}, "lidar"?, "error"?}}."""
    out = {}
    for p in presets:
        req, rec, moves = f"{clip_id}_{p}", {"views": {}}, []
        if blurred and (blur_pass or {}).get(p) != "pass":
            rec["error"] = f"runner face blur: {(blur_pass or {}).get(p, 'not run')}"
        for i, c in enumerate(cameras):
            src = _view_source(iface, gen, req, c, i, blurred, p)
            try:
                if os.path.islink(src):  # the offline user owns gen/ and blurred/: never upload a link
                    raise OSError("a symbolic link")
                shape = probe(src)
                rec["views"][c] = {**shape, **({"shape_errors": shape_errors(shape)} if shape_errors(shape) else {})}
                moves.append((src, os.path.join(outputs, p, f"{req}_{c}.mp4")))
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
                rec["views"][c] = {"error": f"{type(e).__name__}"}
                rec.setdefault("error", f"view {c}: no readable output (see infer.log)")
        if lidar:
            src = os.path.join(gen, iface["lidar_output"].format(name=req))
            try:
                if os.path.islink(src):
                    raise OSError("a symbolic link")
                rec["lidar"] = safetensors_header(Path(src))
                moves.append((src, os.path.join(outputs, p, f"{req}_lidar.safetensors")))
            except (OSError, ValueError) as e:
                rec["lidar"] = {"error": f"{type(e).__name__}"}
                rec.setdefault("error", "no readable LiDAR output (see infer.log)")
        rec["ok"] = "error" not in rec
        if rec["ok"]:
            for src, dst in moves:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(src, dst)
        out[p] = rec
    return out


POINTS_TIMES = "timestamps.json"
POINTS_ERROR_RE = re.compile(r"(points|sensor model or timeline): [A-Za-z]{1,60}")  # the error form of lidar_points.py


def _open_nofollow(name: str, dir_fd: int | None = None, directory: bool = False) -> int:
    """Does not open a link (O_NOFOLLOW) and does not wait on a FIFO (O_NONBLOCK). Raises OSError if the result is not
    a regular file or a directory."""
    fd = os.open(
        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_DIRECTORY if directory else 0), dir_fd=dir_fd
    )
    if not (stat.S_ISDIR if directory else stat.S_ISREG)(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"{name}: not a {'folder' if directory else 'regular file'}")
    return fd


def auto_points(points: str, outputs: str, clip_id: str, presets: list[str]) -> dict:
    """Root copies the points that lidar_points.py (the offline user) wrote in
    points/<preset>/<clip_id>_<preset>_points/ to new files in outputs/<preset>/. The offline process cannot write to
    outputs/. For each preset that points/points.json of lidar_points.py gives as sweeps N, it copies only 000000.npy
    to (N-1).npy and timestamps.json, and each must be a regular file. If there is a link, another name or a wrong
    count, it copies nothing for that preset. Returns {preset: {"sweeps": N} or {"error": …}} for meta/points.json
    (root writes it)."""
    root = _open_nofollow(points, directory=True)
    try:
        try:
            with os.fdopen(_open_nofollow("points.json", root), encoding="utf-8") as f:
                claimed = json.loads(f.read(1 << 20))
        except (OSError, ValueError):
            claimed = {}
        out = {}
        for p in presets:
            c = claimed.get(p) if isinstance(claimed, dict) else None
            n = c.get("sweeps") if isinstance(c, dict) else None
            if type(n) is not int or not 1 <= n <= AUTO_FRAMES:
                e = c.get("error") if isinstance(c, dict) else None
                out[p] = {
                    "error": e if isinstance(e, str) and POINTS_ERROR_RE.fullmatch(e) else "points: not converted"
                }
                continue
            stem, dst, fds = f"{clip_id}_{p}_points", None, []
            try:
                fds.append(_open_nofollow(p, root, directory=True))
                fds.append(_open_nofollow(stem, fds[0], directory=True))
                names = sorted(os.listdir(fds[1]))
                if names != sorted([f"{k:06d}.npy" for k in range(n)] + [POINTS_TIMES]):
                    raise OSError("other names")
                os.makedirs(os.path.join(outputs, p, stem))
                dst = os.path.join(outputs, p, stem)
                for name in names:
                    with os.fdopen(_open_nofollow(name, fds[1]), "rb") as r, open(os.path.join(dst, name), "xb") as w:
                        shutil.copyfileobj(r, w)
                out[p] = {"sweeps": n}
            except OSError as e:
                if dst:
                    shutil.rmtree(dst, ignore_errors=True)
                out[p] = {
                    "error": f"points: {stem}/ is not what lidar_points.py writes (a link, another name or a "
                    f"missing file: {type(e).__name__}); nothing copied"
                }
            finally:
                for fd in fds:
                    os.close(fd)
        return out
    finally:
        os.close(root)


def auto_summary(a) -> dict:
    collect = _read_json(a.collect) or {}
    text_pass = _read_json(a.text_pass) or {}
    blur_pass = _read_json(a.blur_pass) if a.blur_pass else None
    points = (_read_json(a.points) or {}) if a.points else None
    s3, cameras = a.s3.rstrip("/"), [c for c in a.cameras.split(",") if c]
    samples = []
    for p in [x for x in a.presets.split(",") if x]:
        verdicts = {text_pass.get(f"{p}/{c}", "not checked") for c in cameras}
        verdict = "pass" if verdicts == {"pass"} else sorted(verdicts - {"pass"})[0]
        rec = collect.get(p, {})
        s = {
            "preset": p,
            "clip_id": a.clip_id,
            "outputs": f"{s3}/outputs/{p}/",
            "text_pass": verdict,
            "views": rec.get("views", {}),
        }
        if a.lidar_out == "1":
            s["lidar"] = rec.get("lidar")
            s["points"] = (points or {}).get(p, {"error": "not converted"})
        error = (
            f"text pre-check: {verdict} (text-pass.json); not generated"
            if verdict != "pass"
            else rec.get("error")
            or ("no outputs" if not rec else None)
            or (s.get("points") or {}).get("error")
            or ("output upload to S3 failed" if a.upload_ok != "1" else None)
        )
        s["ok"] = error is None
        if error:
            s["error"] = error
        samples.append(s)
    ok = sum(s["ok"] for s in samples)
    evidence_keys = [f"{s3}/meta/setup_args-generate.json", f"{s3}/infer.log", f"{s3}/text-pass.json"]
    if blur_pass is not None:
        evidence_keys += [f"{s3}/meta/blur-pass.json", f"{s3}/meta/blur-pass.log"]
    return {
        "run_id": a.run_id,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "mode": "auto",
        "clip_id": a.clip_id,
        "views": a.views,
        "cameras": cameras,
        "lidar_out": a.lidar_out == "1",
        "guardrails": {
            "requested": "on",
            "text_pass": text_pass,
            "coverage": a.coverage,
            "video_guardrail_by": a.video_guardrail_by,
            "face_blur": blur_pass,
            "evidence": evidence_keys,
        },
        # not gated (docs/design/video-quality-gate.md D1)
        "quality_gate": {"status": "off", "reason": "multiview"},
        "presets": [s["preset"] for s in samples],
        "total": len(samples),
        "succeeded": ok,
        "failed": len(samples) - ok,
        "samples": samples,
    }


# --- Caption A/B (MODE=caption) ---------------------------------------------------------------------------------
def caption_budget(max_clips: str | int | None) -> tuple[int, int, int, int]:
    """(clips, GEN_MIN, GUARD_MIN, UPLOAD_MIN). Empty = the default count. ud_guard_min / wait_min of stages.py
    STAGES["cosmos3-caption"] are the values at the clip cap + 10 / + 20."""
    n = CAPTION_DEFAULT_CLIPS if max_clips in (None, "") else max_clips
    if isinstance(n, str):
        if not re.fullmatch(r"[1-9][0-9]{0,2}", n):
            raise PlanError(f"MAX_CLIPS must be an integer 1-{CAPTION_MAX_CLIPS}, got {n!r}")
        n = int(n)
    n = _int(n, 1, CAPTION_MAX_CLIPS, "MAX_CLIPS")
    gen = CAPTION_LOAD_MIN + CAPTION_CLIP_MIN * n
    return n, gen, CAPTION_SETUP_MIN + gen + CAPTION_UPLOAD_MIN, CAPTION_UPLOAD_MIN


def caption_plan(index, camera: str, max_clips: int) -> list[dict]:
    """camera's clip of the first max_clips windows of the drive's clips.json that have it (the windows Stage 3b
    caption.py takes, for one camera) -> [{request, name, entry, error?}]; name: clip=<NNNNNN>/<camera>.mp4. A window
    that is not a whole number gets an error: no download and no request, and captions.json keeps it with
    caption_error."""
    if not isinstance(camera, str) or not CAMERA_RE.match(camera):
        raise PlanError(f"CAMERA={str(camera)[:80]!r}: not a camera ID (lower case, digits, '_-')")
    clips = index.get("clips") if isinstance(index, dict) else None
    if not isinstance(clips, list) or not clips:
        raise PlanError('clips.json lists no clips (expected {"clips": [{"clip": 0, "cameras": ["front", …]}, …]})')
    rows = []
    for c in clips:
        if len(rows) >= _int(max_clips, 1, CAPTION_MAX_CLIPS, "MAX_CLIPS"):
            break
        if not isinstance(c, dict) or camera not in (c.get("cameras") or ()):
            continue
        k, i = c.get("clip"), len(rows)
        ok = isinstance(k, int) and not isinstance(k, bool) and 0 <= k < 10**6
        name = f"clip={k:06d}/{camera}.mp4" if ok else None
        row = {
            "request": f"c{i:03d}",
            "name": name,
            "entry": {"name": name, "clip": k if ok else None, "clip_id": c.get("clip_id") if ok else None},
        }
        if not ok:
            row["error"] = f"not a window of clips.json ({str(k)[:40]!r}): not captioned"
        rows.append(row)
    if not rows:
        raise PlanError(f"no window of clips.json has the camera {camera}")
    return rows


def caption_requests(rows: list[dict], clips_dir: str, text_pass: dict) -> list[dict]:
    """One reasoner request per clip (CAPTION_REQUEST_KEYS only, no guardrail key). Only if the prompt passed the
    pre-check (a missing or unreadable verdict is not pass), and only for the clips that downloaded."""
    if text_pass.get(CAPTION_TEXT_KEY) != "pass":
        return []
    out = []
    for r in rows:
        path = os.path.join(_abs(clips_dir, "--clips"), r["name"]) if not r.get("error") else ""
        if path and os.path.isfile(path):
            out.append(
                {
                    "model_mode": "reasoner",
                    "name": r["request"],
                    "prompt": CAPTION_PROMPT,
                    "vision_path": path,
                    "enable_sound": False,
                    "max_new_tokens": CAPTION_MAX_NEW_TOKENS,
                    "do_sample": CAPTION_DO_SAMPLE,
                    "video_fps": CAPTION_VIDEO_FPS,
                }
            )
    return out


def caption_argv(iface: dict, requests: str, out_dir: str, checkpoint: str, offload: bool) -> list[str]:
    """The arguments of argv + REASONER_ARGS. Nothing that changes the guardrails."""
    return [*argv(iface, requests, out_dir, checkpoint, offload), *REASONER_ARGS]


def redact(src: str, dst: str) -> int:
    """Writes src to dst with each text that the upstream text check blocked replaced by WITHHELD. The form is
    Guardrail blocked prompt '<dir>': '<text>'; a caption can hold newlines, so the text runs to the next log record.
    Returns the count of blocked texts. Upload only dst: a blocked text must not leave the instance."""
    with open(src, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines(keepends=True)
    out, n, skip = [], 0, False
    for line in lines:
        if _LOG_RECORD.match(line):
            skip = False
        if skip:
            continue
        i = line.find(BLOCKED)
        if i < 0:
            out.append(line)
            continue
        j = line.find("':", i)
        out.append((line[: j + 2] if j >= 0 else line[: i + len(BLOCKED)]) + f" {WITHHELD}\n")
        n, skip = n + 1, True
    with open(dst, "w", encoding="utf-8") as f:
        f.writelines(out)
    return n


def _mtime(path: str) -> float | None:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def _layout():
    """stacks/layout.py by path: the copy in the scripts/ of a host (run_cosmos3.sh fetches code/scripts/layout.py of
    PhysicalAiAutoBase into its tools for the caption mode), else the checkout's. Only _stage3b loads it."""
    scripts = os.path.dirname(_HERE)
    for path in (os.path.join(scripts, "layout.py"), os.path.join(os.path.dirname(scripts), "stacks", "layout.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_layout_cosmos3", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("layout.py beside cosmos3/ (code/scripts/layout.py: pai infra deploy PhysicalAiAutoBase)")


def _stage3b(folder: str | None, rows: list[dict]) -> dict | None:
    """Stage 3b's captions of the planned clips, as one captions.json of the caption.py shape: folder holds
    clip=<NNNNNN>/<camera>.captions.json (each with its one clip <camera>.mp4); a clip entry gets the plan's name. Only
    a caption that counts (stacks/layout.py caption_text) is taken: a withheld record of the caption job's text check,
    a failed or an empty caption is left out, so its clip shows no Stage 3b caption. The model, revision and prompt
    are the first readable file's. None if no file is readable."""
    if not folder:
        return None
    L = _layout()
    out = None
    for r in rows:
        name = r.get("name")
        if not isinstance(name, str) or not CLIP_NAME_RE.match(name):
            continue
        doc = _read_json(os.path.join(folder, name[: -len(".mp4")] + ".captions.json"))
        clips = doc.get("clips") if isinstance(doc, dict) else None
        if not isinstance(clips, list):
            continue
        if out is None:
            out = {k: doc.get(k) for k in ("model", "model_revision", "prompt")} | {"clips": []}
        own = name.rsplit("/", 1)[1]
        if L.caption_text(doc, own) is None:
            continue
        out["clips"] += [{**c, "name": name} for c in clips if isinstance(c, dict) and c.get("name") == own][:1]
    return out


def _caption_cell(rec: dict | None) -> dict | None:
    """One model's cell in compare.json: the caption, its length (characters, words) and time, or caption_error."""
    if not isinstance(rec, dict):
        return None
    if isinstance(rec.get("caption"), str):
        cell = {"caption": rec["caption"], "chars": len(rec["caption"]), "words": len(rec["caption"].split())}
        if isinstance(rec.get("caption_s"), (int, float)) and not isinstance(rec.get("caption_s"), bool):
            cell["caption_s"] = rec["caption_s"]
        return cell
    return {"caption_error": str(rec.get("caption_error") or "no caption")[:300]}


def _md(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def caption_collect(a) -> tuple[dict, dict, str]:
    """(captions.json, compare.json, compare.md). captions.json has the Stage 3b shape (model, model_revision, prompt,
    clips, model_load_s, total_elapsed_s; each clip is the plan's entry + caption and caption_s, or caption_error).
    The times come from the framework's files of each request. caption_s = from sample_args.json (the start of the
    clip) to reasoner_text.txt (after the guardrail), without the video decode. model_load_s = from the process start
    to the first sample_args.json."""
    rows = _read_json(a.plan) or []
    text_pass = _read_json(a.text_pass) or {}
    try:
        with open(a.log, encoding="utf-8", errors="replace") as f:
            log = f.read()
    except OSError:
        log = ""
    errors = {m.group(1): "blocked" if m.group(2).startswith(BLOCKED) else "error" for m in SAMPLE_ERROR.finditer(log)}
    started, ended = float(a.started), float(a.ended)
    prefix = a.clips_prefix.rstrip("/")
    results, firsts = [], []
    for r in rows:
        entry, req = dict(r.get("entry") or {}), os.path.join(a.gen, str(r.get("request")))
        text_file, args_file = os.path.join(req, "reasoner_text.txt"), os.path.join(req, "sample_args.json")
        t0 = _mtime(args_file)
        if t0 is not None:
            firsts.append(t0)
        if r.get("error"):
            results.append({**entry, "caption_error": r["error"]})
        elif text_pass.get(CAPTION_TEXT_KEY) != "pass":
            results.append(
                {
                    **entry,
                    "caption_error": f"text pre-check of the prompt: "
                    f"{text_pass.get(CAPTION_TEXT_KEY, 'not checked')} (text-pass.json); "
                    "not captioned",
                }
            )
        elif own_file(a.gen, text_file):  # upstream writes this file only if the caption passed the text check
            with open(text_file, encoding="utf-8", errors="replace") as f:
                rec = {**entry, "caption": f.read().strip()}
            t1 = _mtime(text_file)
            if t0 is not None and t1 is not None and t1 >= t0:
                rec["caption_s"] = round(t1 - t0, 1)
            results.append(rec)
        elif errors.get(str(r.get("request"))) == "blocked":
            results.append({**entry, "caption_error": "the text guardrail blocked it (infer.log)"})
        elif not os.path.isfile(os.path.join(a.clips, str(r.get("name")))):
            results.append({**entry, "caption_error": f"cannot download s3://{a.bucket}/{prefix}/{r.get('name')}"})
        else:
            results.append(
                {
                    **entry,
                    "caption_error": "no caption from the framework (infer.log)"
                    + (": it failed on this clip" if errors.get(str(r.get("request"))) == "error" else ""),
                }
            )
    captions = {
        "model": CAPTION_MODEL,
        "model_revision": a.model_revision,
        "prompt": CAPTION_PROMPT,
        "clips": results,
        "model_load_s": round(min(firsts) - started, 1) if firsts else None,
        "total_elapsed_s": round(ended - started, 1),
        "settings": {
            "video_fps": CAPTION_VIDEO_FPS,
            "max_new_tokens": CAPTION_MAX_NEW_TOKENS,
            "do_sample": CAPTION_DO_SAMPLE,
        },
        "timing": "caption_s: from the framework's sample_args.json of the clip to its reasoner_text.txt (the "
        "prompt's text check, the generation and the caption's text check; not the video decode); "
        "model_load_s: from the framework process start to the first clip's sample_args.json",
    }
    b = _stage3b(a.stage3b, rows)
    by_name = {c.get("name"): c for c in (b or {}).get("clips", []) if isinstance(c, dict)}
    s3 = a.s3.rstrip("/")
    cameras = sorted({str(r["name"]).rsplit("/", 1)[1][: -len(".mp4")] for r in rows if isinstance(r.get("name"), str)})
    compare = {
        "run_id": a.run_id,
        "clips_prefix": f"s3://{a.bucket}/{prefix}/",
        "camera": ",".join(cameras) or None,
        "prompt": CAPTION_PROMPT,
        "prompt_matches_stage3b": (b.get("prompt") == CAPTION_PROMPT) if b else None,
        "settings": captions["settings"],
        "models": {
            "stage3b": {
                "model": b.get("model"),
                "model_revision": b.get("model_revision"),
                "source": a.stage3b_uri,
                "model_load_s": b.get("model_load_s"),
                "total_elapsed_s": b.get("total_elapsed_s"),
            }
            if b
            else {
                "model": STAGE3B_MODEL,
                "source": None,
                "note": f"no readable Stage 3b captions beside the clips in s3://{a.bucket}/{prefix}/: Cosmos 3 only",
            },
            "nano": {
                "model": CAPTION_MODEL,
                "model_revision": a.model_revision,
                "source": f"{s3}/captions.json",
                "model_load_s": captions["model_load_s"],
                "total_elapsed_s": captions["total_elapsed_s"],
            },
        },
        "clips": [
            {
                "name": rec.get("name"),
                "stage3b": _caption_cell(by_name.get(rec.get("name"))),
                "nano": _caption_cell(rec),
            }
            for rec in results
        ],
        "note": "No automatic quality score: read the captions side by side (compare.md) and judge them.",
    }
    md = [
        f"# Caption A/B: {compare['models']['stage3b']['model'] or STAGE3B_MODEL} (Stage 3b) and {CAPTION_MODEL}",
        "",
        f"Clips: {compare['clips_prefix']} (the first {len(results)} of clips.json), run {a.run_id}. Both models get "
        f"the same prompt, video at {CAPTION_VIDEO_FPS} fps, at most {CAPTION_MAX_NEW_TOKENS} new tokens, greedy "
        "decoding.",
        f"Stage 3b captions: {a.stage3b_uri}" if b else "Stage 3b captions: none found, Cosmos 3 only.",
        "",
    ]
    if b and not compare["prompt_matches_stage3b"]:
        md += ["Note: the Stage 3b captions were written with another prompt.", ""]
    md += ["| Clip | Stage 3b | Cosmos 3 Reasoner |", "|---|---|---|"]

    def cell(c):
        if c is None:
            return "—"
        if "caption" in c:
            return (
                _md(c["caption"])
                + f" ({c['words']} words"
                + (f", {c['caption_s']} s" if "caption_s" in c else "")
                + ")"
            )
        return "error: " + _md(c["caption_error"])

    md += [f"| {_md(str(c['name']))} | {cell(c['stage3b'])} | {cell(c['nano'])} |" for c in compare["clips"]]
    return captions, compare, "\n".join(md) + "\n"


def caption_summary(a) -> dict:
    captions = _read_json(os.path.join(a.out_dir, "captions.json")) or {}
    compare = _read_json(os.path.join(a.out_dir, "compare.json")) or {}
    clips = [c for c in captions.get("clips") or [] if isinstance(c, dict)]
    ok = sum(1 for c in clips if isinstance(c.get("caption"), str)) if a.upload_ok == "1" else 0
    s3 = a.s3.rstrip("/")
    return {
        "run_id": a.run_id,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "mode": CAPTION_MODE,
        "clips_prefix": a.clips_prefix,
        "guardrails": {
            "requested": "on",
            "text_pass": _read_json(a.text_pass) or {},
            "coverage": a.coverage,
            "evidence": [f"{s3}/meta/setup_args-caption.json", f"{s3}/infer.log", f"{s3}/text-pass.json"],
        },
        "stage3b_captions": ((compare.get("models") or {}).get("stage3b") or {}).get("source"),
        "outputs": [f"{s3}/captions.json", f"{s3}/compare.json", f"{s3}/compare.md"],
        "upload_ok": a.upload_ok == "1",
        "total": len(clips),
        "succeeded": ok,
        "failed": len(clips) - ok,
    }


# --- CLI -------------------------------------------------------------------------------------------------------
def _cmd(a) -> int:
    if a.cmd == "list":
        rc = 0
        for d in a.dirs:
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".json"):
                    try:
                        p = load_preset(os.path.join(d, fn), str((_read_json(os.path.join(d, fn)) or {}).get("mode")))
                        print(f"{p['name']:<24} {p['mode']:<8} {p.get('description', '')}")
                    except PlanError as e:
                        print(f"INVALID {fn}: {e}", file=sys.stderr)
                        rc = 1
        return rc
    if a.cmd == "validate":
        for path in a.files:
            load_preset(path, a.mode)
    elif a.cmd == "presets":
        names = normalize_presets(a.value, a.mode)
        for n in names:
            load_preset(os.path.join(a.dir, f"{n}.json"), a.mode)
        print(",".join(names))
    elif a.cmd == "texts":
        _write_json(
            a.out, {n: prompt_of(load_preset(os.path.join(a.dir, f"{n}.json"))) for n in normalize_presets(a.presets)}
        )
    elif a.cmd == "budget":
        print(*budget(a.samples))
    elif a.cmd == "interface":
        load_interface(a.file, a.ref, a.offload)
    elif a.cmd == "context":
        print(context(a.src, a.out, a.end_s))
    elif a.cmd == "requests":
        with open(a.fps, encoding="utf-8") as f:
            fps = {cid: int(v) for cid, v in (line.rstrip("\n").split("\t")[:2] for line in f if "\t" in line)}
        reqs = build_requests(
            read_manifest(a.manifest),
            a.dir,
            a.inputs,
            fps,
            _read_json(a.text_pass) or {},
            a.seed,
            a.guidance,
            a.num_steps,
            _negative_plan(a.negative),
        )
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in reqs)
        print(len(reqs))
    elif a.cmd == "override":
        print(read_override(a.file)[1])
    elif a.cmd == "negative":
        if a.mode == "auto" and not a.override and not (a.interface and a.checkout):
            raise PlanError("--interface and --checkout name the negative-prompt file of Cosmos 3 (Nano Transfer-Auto)")
        doc = negative_doc(
            a.mode,
            a.dir,
            normalize_presets(a.presets, a.mode),
            load_interface(a.interface) if a.interface else None,
            a.checkout,
            a.override,
        )
        texts = _read_json(a.texts)
        if not isinstance(texts, dict) or not texts:
            raise PlanError(f"{a.texts}: no texts of the pre-check (plan.py texts / auto-captions first)")
        if doc["source"] == "override":  # the override goes through the text pre-check too
            texts[NEGATIVE_TEXT_KEY] = next(iter(doc["texts"].values()))
            _write_json(a.texts, texts)
        _write_json(a.out, doc)
        print(json.dumps(doc["dropped"], separators=(",", ":")))
    elif a.cmd == "argv":
        print(
            "\n".join(
                argv(load_interface(a.interface, offload=a.offload), a.requests, a.out_dir, a.checkpoint, a.offload)
            )
        )
    elif a.cmd == "hf-overlay":
        hf_overlay(a.hub, a.out, a.copy, a.link, a.link_dir)
    elif a.cmd == "evidence":
        print(evidence(a.setup_args, a.log, a.ref, a.reasoner))
    elif a.cmd == "collect":
        _write_json(a.out, collect(load_interface(a.interface), a.gen, read_manifest(a.manifest), a.outputs))
    elif a.cmd == "summary":
        doc = summary(a)
        _write_json(a.out, doc)
        print(doc["succeeded"], doc["total"])
    elif a.cmd == "wsm-run":
        print(*wsm_run(_read_json(a.run_json)), sep="\t")
    elif a.cmd == "scenario-captions":
        scenario_captions(a.scenario, _names(a.cameras), a.out)
    elif a.cmd == "auto-budget":
        print(*auto_budget(a.presets, a.lidar_out == "1"))
    elif a.cmd == "auto-captions":
        _write_json(a.texts, auto_captions(a.dir, _names(a.presets), _names(a.cameras), a.captions, a.out))
    elif a.cmd == "auto-requests":
        reqs = auto_requests(
            a.dir,
            _names(a.presets),
            _names(a.cameras),
            a.clip_id,
            a.controls,
            a.captions,
            _read_json(a.text_pass) or {},
            a.lidar_out == "1",
            a.seed,
            a.guidance,
            _negative_plan(a.negative),
        )
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in reqs)
        print(",".join(r["name"][len(a.clip_id) + 1 :] for r in reqs))
    elif a.cmd == "auto-argv":
        print(
            "\n".join(
                auto_argv(
                    load_interface(a.interface, offload=a.offload),
                    a.requests,
                    a.out_dir,
                    a.checkpoint,
                    a.cp_size,
                    a.offload,
                )
            )
        )
    elif a.cmd == "auto-videos":
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(
                line + "\n"
                for line in auto_videos(
                    load_interface(a.interface), a.gen, a.clip_id, _names(a.presets), _names(a.cameras), a.blurred
                )
            )
    elif a.cmd == "auto-collect":
        _write_json(
            a.out,
            auto_collect(
                load_interface(a.interface),
                a.gen,
                a.clip_id,
                _names(a.presets),
                _names(a.cameras),
                a.outputs,
                a.lidar_out == "1",
                a.blurred,
                _read_json(a.blur_pass) if a.blur_pass else None,
            ),
        )
    elif a.cmd == "auto-points":
        _write_json(a.out, auto_points(a.points, a.outputs, a.clip_id, _names(a.presets)))
    elif a.cmd == "auto-summary":
        doc = auto_summary(a)
        _write_json(a.out, doc)
        print(doc["succeeded"], doc["total"])
    elif a.cmd == "caption-budget":
        print(*caption_budget(a.max_clips))
    elif a.cmd == "caption-plan":
        rows = caption_plan(_read_json(a.index), a.camera, caption_budget(a.max_clips)[0])
        _write_json(a.out, rows)
        print("\n".join(f"{r['request']}\t{r['name']}" for r in rows if not r.get("error")))
    elif a.cmd == "caption-texts":
        _write_json(a.out, {CAPTION_TEXT_KEY: CAPTION_PROMPT})
    elif a.cmd == "caption-requests":
        reqs = caption_requests(_read_json(a.plan) or [], a.clips, _read_json(a.text_pass) or {})
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in reqs)
        print(len(reqs))
    elif a.cmd == "caption-argv":
        print(
            "\n".join(
                caption_argv(
                    load_interface(a.interface, offload=a.offload), a.requests, a.out_dir, a.checkpoint, a.offload
                )
            )
        )
    elif a.cmd == "redact":
        print(redact(a.log, a.out))
    elif a.cmd == "caption-collect":
        captions, compare, md = caption_collect(a)
        _write_json(os.path.join(a.out_dir, "captions.json"), captions)
        _write_json(os.path.join(a.out_dir, "compare.json"), compare)
        with open(os.path.join(a.out_dir, "compare.md"), "w", encoding="utf-8") as f:
            f.write(md)
    elif a.cmd == "caption-summary":
        doc = caption_summary(a)
        _write_json(a.out, doc)
        print(doc["succeeded"], doc["total"])
    return 0


def _names(value: str) -> list[str]:
    return [x for x in value.split(",") if x]


def _negative_plan(path: str) -> dict:
    """The output of plan.py negative. If it is missing or unreadable, nothing is generated (negative_texts stops)."""
    doc = _read_json(path)
    return doc if isinstance(doc, dict) else {"source": None}


def main(argv_: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list").add_argument("dirs", nargs="+")
    p = sp.add_parser("validate")
    p.add_argument("files", nargs="+")
    p.add_argument("--mode", required=True, choices=MODES)
    p = sp.add_parser("presets")
    p.add_argument("value")
    p.add_argument("--dir", required=True)
    p.add_argument("--mode", required=True, choices=MODES)
    p = sp.add_parser("texts")
    for k in ("--dir", "--presets", "--out"):
        p.add_argument(k, required=True)
    sp.add_parser("budget").add_argument("--samples", type=int, required=True)
    p = sp.add_parser("interface")
    for k in ("--file", "--ref"):
        p.add_argument(k, required=True)
    p.add_argument("--offload", action="store_true")
    p = sp.add_parser("context")
    for k in ("--src", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--end-s", type=int)
    sp.add_parser("override").add_argument("--file", required=True)
    p = sp.add_parser("negative")
    p.add_argument("--mode", required=True, choices=MODES)
    for k in ("--dir", "--presets", "--texts", "--out"):
        p.add_argument(k, required=True)
    for k in ("--interface", "--checkout", "--override"):
        p.add_argument(k)
    p = sp.add_parser("requests")
    for k in ("--manifest", "--dir", "--inputs", "--fps", "--text-pass", "--negative", "--out"):
        p.add_argument(k, required=True)
    for k in ("--seed", "--guidance", "--num-steps"):
        p.add_argument(k, type=int)
    p = sp.add_parser("argv")
    for k in ("--interface", "--requests", "--out-dir", "--checkpoint"):
        p.add_argument(k, required=True)
    p.add_argument("--offload", action="store_true")
    p = sp.add_parser("hf-overlay")
    for k in ("--hub", "--out"):
        p.add_argument(k, required=True)
    for k in ("--copy", "--link", "--link-dir"):
        p.add_argument(k, action="append", default=[])
    p = sp.add_parser("evidence")
    for k in ("--setup-args", "--ref"):
        p.add_argument(k, required=True)
    p.add_argument("--log", action="append", required=True)
    p.add_argument("--reasoner", action="store_true")
    p = sp.add_parser("collect")
    for k in ("--interface", "--gen", "--manifest", "--outputs", "--out"):
        p.add_argument(k, required=True)
    p = sp.add_parser("summary")
    for k in (
        "--run-id",
        "--s3",
        "--manifest",
        "--outputs",
        "--collect",
        "--text-pass",
        "--gate",
        "--coverage",
        "--out",
    ):
        p.add_argument(k, required=True)
    p.add_argument("--upload-ok", required=True, choices=["0", "1"])
    sp.add_parser("wsm-run").add_argument("--run-json", required=True)
    p = sp.add_parser("scenario-captions")
    for k in ("--scenario", "--cameras", "--out"):
        p.add_argument(k, required=True)
    p = sp.add_parser("auto-budget")
    p.add_argument("--presets", type=int, required=True)
    p.add_argument("--lidar-out", required=True, choices=["0", "1"])
    p = sp.add_parser("auto-captions")
    for k in ("--dir", "--presets", "--cameras", "--captions", "--out", "--texts"):
        p.add_argument(k, required=True)
    p = sp.add_parser("auto-requests")
    for k in (
        "--dir",
        "--presets",
        "--cameras",
        "--clip-id",
        "--controls",
        "--captions",
        "--text-pass",
        "--negative",
        "--out",
    ):
        p.add_argument(k, required=True)
    p.add_argument("--lidar-out", required=True, choices=["0", "1"])
    for k in ("--seed", "--guidance"):
        p.add_argument(k, type=int)
    p = sp.add_parser("auto-argv")
    for k in ("--interface", "--requests", "--out-dir", "--checkpoint"):
        p.add_argument(k, required=True)
    p.add_argument("--cp-size", type=int, required=True)
    p.add_argument("--offload", action="store_true")
    p = sp.add_parser("auto-videos")
    for k in ("--interface", "--gen", "--clip-id", "--presets", "--cameras", "--blurred", "--out"):
        p.add_argument(k, required=True)
    p = sp.add_parser("auto-collect")
    for k in ("--interface", "--gen", "--clip-id", "--presets", "--cameras", "--outputs", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--lidar-out", required=True, choices=["0", "1"])
    p.add_argument("--blurred")
    p.add_argument("--blur-pass")
    p = sp.add_parser("auto-points")
    for k in ("--points", "--outputs", "--clip-id", "--presets", "--out"):
        p.add_argument(k, required=True)
    p = sp.add_parser("auto-summary")
    for k in (
        "--run-id",
        "--s3",
        "--clip-id",
        "--views",
        "--presets",
        "--cameras",
        "--collect",
        "--text-pass",
        "--coverage",
        "--out",
    ):
        p.add_argument(k, required=True)
    p.add_argument("--video-guardrail-by", required=True, choices=["framework", "runner"])
    for k in ("--lidar-out", "--upload-ok"):
        p.add_argument(k, required=True, choices=["0", "1"])
    p.add_argument("--blur-pass")
    p.add_argument("--points")
    sp.add_parser("caption-budget").add_argument("--max-clips", default="")
    p = sp.add_parser("caption-plan")
    for k in ("--index", "--camera", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--max-clips", default="")
    sp.add_parser("caption-texts").add_argument("--out", required=True)
    p = sp.add_parser("caption-requests")
    for k in ("--plan", "--clips", "--text-pass", "--out"):
        p.add_argument(k, required=True)
    p = sp.add_parser("caption-argv")
    for k in ("--interface", "--requests", "--out-dir", "--checkpoint"):
        p.add_argument(k, required=True)
    p.add_argument("--offload", action="store_true")
    p = sp.add_parser("redact")
    for k in ("--log", "--out"):
        p.add_argument(k, required=True)
    p = sp.add_parser("caption-collect")
    for k in (
        "--plan",
        "--gen",
        "--clips",
        "--log",
        "--bucket",
        "--clips-prefix",
        "--s3",
        "--run-id",
        "--model-revision",
        "--started",
        "--ended",
        "--text-pass",
        "--out-dir",
    ):
        p.add_argument(k, required=True)
    for k in ("--stage3b", "--stage3b-uri"):
        p.add_argument(k)
    p = sp.add_parser("caption-summary")
    for k in ("--out-dir", "--run-id", "--s3", "--clips-prefix", "--text-pass", "--coverage", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--upload-ok", required=True, choices=["0", "1"])
    a = ap.parse_args(argv_)
    try:
        return _cmd(a)
    except Missing as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    except (PlanError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
