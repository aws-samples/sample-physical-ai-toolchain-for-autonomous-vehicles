#!/usr/bin/env python3
"""transfer_spec.py — Stage 5 Cosmos (Transfer 2.5): preset checks, spec builds and result summaries (standard library only).

The BucketDeployment of BaseStack deploys it to s3://<bucket>/code/scripts/. run_transfer.sh (GPU side) and bin/run-gpu.sh
/ bin/transfer-fanout.sh (operator side) both use it.

A preset (scripts/transfer_presets/<name>.json) is a subset of the inference spec of Cosmos (Transfer 2.5), plus
`description`, an optional `odd` (the ODD values that the preset intends: key=value of the library vocabulary) and an
optional `attribute` that the quality gate checks (never copied into the spec). The attribute's `odd_key` makes its
answer the observed value of that ODD key: each option is a value of the key, or `odd_values` maps each option to
the values that it stands for. The inference spec uses pydantic extra="forbid", so this script refuses unknown keys
early (instead of a validation error after the GPU instance starts). The guardrails are a CLI setting and not part of
the spec, so a preset cannot turn them off.

  transfer_spec.py list <dir>                         list the presets
  transfer_spec.py validate <preset.json>...          checks only (exit 1 if one is not valid). The ODD values are
                                                      checked against the tag schema where it is (the checkout: the
                                                      launchers and the tests); the GPU host checks their form
  transfer_spec.py keep-classes "<a, b,a>"            normalise KEEP_CLASSES (-> a,b; words of KEEP_CLASS_WORDS only)
  transfer_spec.py clip-id <s3://bucket/key.mp4>       the clip ID for output names
  transfer_spec.py clip-ids < uris.txt                 "uri<TAB>clip_id" without duplicates, with a hash on a collision
  transfer_spec.py presets "<a, b,a>"                 normalise PRESET (-> a,b)
  transfer_spec.py preset-files [--preset "<a,b>"] [--presets-dir DIR] [--copy-to DIR] FILE...
                                                      preset files of launch transfer --preset-file (check_preset_files):
                                                      one line "<name><TAB><sha256><TAB><path>" each (exit 1 if one is
                                                      refused). --preset / --presets-dir: names that a file must not
                                                      take; --copy-to: write the checked bytes to DIR/<name>.json, the
                                                      path of the line (the upload reads them, not the file again)
  transfer_spec.py build --preset P --name N --video V --out SPEC [--prompt-file F] [--guidance G] [--seed S] [--num-steps K]
                         [--control depth=PATH [--control seg=PATH] --control-mode only|both]
                                                      --control: a control video of the input (the LiDAR depth of an
                                                      NCore clip, a scenario preview's depth and seg renders) as that
                                                      control's control_path (add_controls)
  transfer_spec.py controls --presets DIR "<a,b>" [--control depth=PATH [--control seg=PATH] --control-mode only|both]
                                                      the control checkpoints that upstream loads for these presets
                                                      and the controls that it computes (load_controls), two lines:
                                                      "checkpoints <keys>" and "computed <keys>"
  transfer_spec.py scenario-prompt --scenario JSON [--look | --licence]
                                                      the prompt of a scenario preview (scenario_prompt), or its look
                                                      or data licence note as run.json records them
  transfer_spec.py summary --run-id R --s3 URI --manifest TSV --outputs DIR --out FILE [--views a,b] [--gate DIR]
                           [--resumed TSV] [--specs DIR]
                                                      prints "<succeeded> <total> <effective guardrail state
                                                      (on | not_verified)>". --gate = the quality gate work directory
                                                      (scripts/quality_gate.py): its status.json, and the verdict and
                                                      the variant checks (odd, objects, lost_object) of each sample
                                                      (rejected outputs are in rejected/).
                                                      --resumed = the samples restored from an earlier attempt (the
                                                      output of resumed). --specs = the spec directory of the runner
                                                      (<preset>/<clip id>.json): each sample's conditions (conditions())
  transfer_spec.py done --manifest TSV --outputs DIR [--finished FILE] [--views a,b]
                                                      Spot resume: the finished samples, one JSON line each
                                                      (scripts/resume.py)
  transfer_spec.py resumed --restored JSON --manifest TSV --outputs DIR --out TSV
                                                      prints how many restored samples the evidence of their attempt
                                                      lets the run keep
  transfer_spec.py mv-checkpoint --outputs DIR      MULTIVIEW=1: exit 1 unless every upstream mv/debug*.log under DIR
                                                      shows the load of the pinned multiview checkpoint and config
                                                      (PIN_COSMOS_TRANSFER25_MV_* of pins.env, in the environment)
  transfer_spec.py aggregate --jobs TSV --presets a,b --out FILE [--execution JSON] [--search result.json]
                                                      (exit 0 if every sample succeeded, else 3; a reject counts as a
                                                      success). --execution = the Step Functions execution (name /
                                                      status / start / stop and the search of its input), --search =
                                                      the result.json of that search (adds rank / score / drive to
                                                      each sample by clip key)

Guardrail evidence: the lines that upstream writes to -o <dir>/debug.log (GUARDRAIL_RAN and others, confirmed at the
default TRANSFER_REF commit). A sample succeeds only with that evidence. If another TRANSFER_REF stops writing these
lines, the run fails for lack of evidence.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys

# The InferenceArguments keys that a preset can set (cosmos_transfer2/config.py). The runner sets name, video_path
# and prompt_path.
SPEC_KEYS = {
    "prompt",
    "negative_prompt",
    "guidance",
    "seed",
    "num_steps",
    "sigma_max",
    "resolution",
    "max_frames",
    "num_conditional_frames",
    "num_video_frames_per_chunk",
    "edge",
    "vis",
    "depth",
    "seg",
}
CONTROL_KEYS = {"edge", "vis", "depth", "seg"}
# No path keys: they would conflict with the runner's inputs.
CONTROL_FIELDS = {
    "edge": {"control_weight", "preset_edge_threshold"},
    "vis": {"control_weight", "preset_blur_strength"},
    "depth": {"control_weight"},
    "seg": {"control_weight", "control_prompt"},
}
# Checked here so that a preset fails before the GPU setup (cosmos_transfer2/config.py Threshold).
THRESHOLDS = ("very_low", "low", "medium", "high", "very_high")
META_KEYS = {"name", "description", "attribute", "odd"}
# At most 4 attribute options: the quality gate asks for a letter A to D (scripts/quality_gate.py).
ATTRIBUTE_KEYS = {"question", "options", "expected"}
ATTRIBUTE_ODD_KEYS = {"odd_key", "odd_values"}
MAX_OPTIONS = 4
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
# A --preset-file stem is the preset name, never a runner folder (spec/presets/, outputs/mv/).
# stacks/sfn_runner/stages.py PRESET_FILE_* is a copy (tests/test_transfer_preset_files.py).
PRESET_FILE_NAME = re.compile(r"[a-z0-9_]{1,64}")  # fullmatch
PRESET_FILE_RESERVED = ("presets", "mv")
MAX_PRESET_FILES, PRESET_FILE_MAX_BYTES = 4, 65536
ODD_RE = re.compile(r"[a-z][a-z0-9_]{0,40}=[a-z0-9_]{1,40}")
# The ODD vocabulary: the tag schema without the tag_ prefix. The GPU host gets scripts/ only, so there only the form
# of an odd value is checked.
TAG_SCHEMA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "containers", "search_tags", "tag_schema_v1.json"
)
# The classes that a variant must keep: tag_critical_objects plus car. stacks/sfn_runner/stages.py KEEP_CLASS_WORDS
# is a copy (tests/test_quality_gate.py). MAX_KEEP_CLASSES keeps the gate's yes/no questions within its GPU budget.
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

# Only debug.log has these lines (DEBUG, rank 0): the console and infer-*.log drop cosmos_transfer2._src.imaginaire.*
GUARDRAIL_RAN = (
    "Running guardrail: BLOCKLIST",
    "Running guardrail: QWEN3GUARD",
    "Passed guardrail on prompt",
    "Running guardrail: VIDEOCONTENTSAFETYFILTER",
    "Running guardrail: RETINAFACEFILTER",
    "Passed guardrail on generated video",
)
# Upstream's default keep_going writes no video for a blocked sample and goes on.
GUARDRAIL_BLOCKED = "GUARDRAIL BLOCKED"
# One such line anywhere in a log: no sample of that log is confirmed (fail closed).
GUARDRAIL_FAILED_CHECK = (
    "Unexpected error occurred when running Qwen3Guard guardrail",
    "Failed to run safety classifier on frame_number",
    "No safety models found, returning safe",
    "No postprocessors found, returning original frames",
    "Error reading file",
    "Loaded 0 words/phrases from blocklist",
    "Guardrail checks on prompt are disabled",
    "Guardrail checks on video are disabled",
)
# Sample separator (generate of cosmos_transfer2/inference.py / multiview.py)
SAMPLE_LINE = re.compile(r"\[\d+/\d+\] Processing sample (\S+)\s*$")
# The word list masks each matched word as ****, so the masked prompt holds no matched word (common/core.py).
GUARDRAIL_BLOCK_LINE = re.compile(r"GUARDRAIL BLOCKED: ([A-Z0-9_]+): (.*)")
GUARDRAIL_CHECKS = {"BLOCKLIST": "prompt", "QWEN3GUARD": "prompt", "VIDEOCONTENTSAFETYFILTER": "generated video"}
CENSORED = "Censored Prompt: "
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # the word list masks each character with a red "*"
MASKED_MAX = 300


class PresetError(ValueError):
    pass


def _num(v, lo, hi, what, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
        raise PresetError(f"{what} must be {'an integer' if integer else 'a number'}")
    if not lo <= v <= hi:
        raise PresetError(f"{what}={v} out of range [{lo}, {hi}]")
    return v


def odd_vocabulary():
    """(single-valued key -> values, multi-valued key -> values) of the tag schema, or None without the file (the GPU
    host)."""
    try:
        with open(TAG_SCHEMA, encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        return None
    return (
        {k.removeprefix("tag_"): v for k, v in doc["enums"].items()},
        {k.removeprefix("tag_"): v for k, v in doc["multi"].items()},
    )


def _validate_odd(odd, vocab):
    """A preset's intended ODD: key=value of the vocabulary (no unknown), each once, a single-valued key once."""
    if not isinstance(odd, list) or not odd or not all(isinstance(t, str) and ODD_RE.fullmatch(t) for t in odd):
        raise PresetError("odd must be a non-empty list of key=value (the ODD words of the scenario libraries)")
    if len(set(odd)) != len(odd):
        raise PresetError("odd repeats a value")
    if vocab is None:
        return
    single, multi = vocab
    for t in odd:
        k, _, v = t.partition("=")
        if v == "unknown" or v not in ({**single, **multi}.get(k) or ()):
            raise PresetError(
                f"odd {t!r} is not a key=value of containers/search_tags/tag_schema_v1.json (keys "
                f"without the tag_ prefix: {', '.join([*single, *multi])})"
            )
    keys = [t.partition("=")[0] for t in odd]
    twice = [k for k in single if keys.count(k) > 1]
    if twice:
        raise PresetError(f"odd names the single-valued key {twice[0]} twice")


def option_values(a) -> dict:
    """option -> the ODD values of its key that it stands for (odd_values, or the option itself)."""
    return {o: list(a["odd_values"][o]) if "odd_values" in a else [o] for o in a["options"]}


def _validate_attribute_odd(a, odd, vocab):
    """odd_key: a single-valued ODD key whose values the options are (or odd_values maps them to); the preset's odd
    names its intended value, and attribute.expected stands for it."""
    key = a["odd_key"]
    if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", key):
        raise PresetError("attribute.odd_key must be an ODD key (the tag schema's key without tag_)")
    vals = a.get("odd_values")
    if vals is not None and (
        not isinstance(vals, dict)
        or set(vals) != set(a["options"])
        or not all(
            isinstance(v, list) and v and all(isinstance(x, str) for x in v) and len(set(v)) == len(v)
            for v in vals.values()
        )
    ):
        raise PresetError("attribute.odd_values must map each option to a non-empty list of distinct values")
    by = option_values(a)
    flat = [v for vs in by.values() for v in vs]
    if not all(isinstance(v, str) and re.fullmatch(r"[a-z0-9_]{1,40}", v) for v in flat):
        raise PresetError(f"attribute.options must be values of {key} (or set attribute.odd_values)")
    if len(set(flat)) != len(flat):
        raise PresetError("attribute.odd_values names a value under two options")
    if vocab is not None:
        single = vocab[0]
        if key not in single:
            raise PresetError(f"attribute.odd_key {key!r} is not a single-valued ODD key (one of {', '.join(single)})")
        bad = [v for v in flat if v not in single[key]]
        if bad:
            raise PresetError(
                f"attribute: {bad[0]!r} is not a value of {key} ({', '.join(single[key])})"
                + ("" if vals is not None else "; set attribute.odd_values")
            )
    mine = [t.partition("=")[2] for t in odd or [] if t.partition("=")[0] == key]
    if len(mine) != 1:
        raise PresetError(f"attribute.odd_key {key} needs exactly one {key}=<value> in odd (the intended value)")
    if mine[0] not in by[a["expected"]]:
        raise PresetError(f"attribute.expected {a['expected']!r} does not stand for the intended {key}={mine[0]}")


def _validate_attribute(a, odd=None, vocab=None):
    if not isinstance(a, dict) or not ATTRIBUTE_KEYS <= set(a) or set(a) - ATTRIBUTE_KEYS - ATTRIBUTE_ODD_KEYS:
        raise PresetError(
            f"attribute must be an object with the keys {sorted(ATTRIBUTE_KEYS)} and optionally "
            f"{sorted(ATTRIBUTE_ODD_KEYS)}"
        )
    if not isinstance(a["question"], str) or not a["question"].strip():
        raise PresetError("attribute.question must be a non-empty string")
    opts = a["options"]
    if (
        not isinstance(opts, list)
        or not 2 <= len(opts) <= MAX_OPTIONS
        or not all(isinstance(o, str) and o.strip() for o in opts)
    ):
        raise PresetError(f"attribute.options must be 2-{MAX_OPTIONS} non-empty strings")
    if len({o.strip().casefold() for o in opts}) != len(opts):
        raise PresetError("attribute.options must be distinct")
    if a["expected"] not in opts:
        raise PresetError("attribute.expected must be one of attribute.options")
    if "odd_values" in a and "odd_key" not in a:
        raise PresetError("attribute.odd_values needs attribute.odd_key")
    if "odd_key" in a:
        _validate_attribute_odd(a, odd, vocab)


def keep_classes(s) -> list:
    """KEEP_CLASSES 'a, b,a' -> ['a', 'b']: words of KEEP_CLASS_WORDS, at most MAX_KEEP_CLASSES."""
    out = list(dict.fromkeys(w for w in re.split(r"[,\s]+", s or "") if w))
    bad = [w for w in out if w not in KEEP_CLASS_WORDS]
    if bad:
        raise PresetError(f"KEEP_CLASSES: {bad[0][:40]!r} is not a class word (one of {', '.join(KEEP_CLASS_WORDS)})")
    if not out or len(out) > MAX_KEEP_CLASSES:
        raise PresetError(f"KEEP_CLASSES takes 1 to {MAX_KEEP_CLASSES} class words")
    return out


def validate_preset(data, file_stem=None, vocab=None):
    """Check a preset dict and return it. Raise PresetError if it is not valid. vocab: odd_vocabulary() (None: the
    form of the odd values only)."""
    if not isinstance(data, dict):
        raise PresetError("preset must be a JSON object")
    unknown = set(data) - SPEC_KEYS - META_KEYS
    if unknown:
        raise PresetError(f"unknown keys {sorted(unknown)} (allowed: {sorted(SPEC_KEYS | META_KEYS)})")
    name = data.get("name", file_stem)
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise PresetError(f"invalid preset name {name!r}")
    if file_stem is not None and name != file_stem:
        raise PresetError(f"name {name!r} does not match file name {file_stem!r}")
    if not isinstance(data.get("prompt"), str) or not data["prompt"].strip():
        raise PresetError("prompt is required")
    if "negative_prompt" in data and not isinstance(data["negative_prompt"], str):
        raise PresetError("negative_prompt must be a string")
    if "guidance" in data:
        _num(data["guidance"], 0, 7, "guidance", integer=True)
    if "seed" in data:
        _num(data["seed"], 0, 2**32 - 1, "seed", integer=True)
    if "num_steps" in data:
        _num(data["num_steps"], 1, 200, "num_steps", integer=True)
    # The JSON types of InferenceArguments (null where its default is None), so that a wrong one fails here and not on
    # the GPU host. A number written as a string is refused, which pydantic's lax mode would take
    for k, nullable in (("sigma_max", True), ("resolution", False)):
        if k in data and not (data[k] is None and nullable) and (not isinstance(data[k], str) or not data[k].strip()):
            raise PresetError(f"{k} must be a non-empty string")
    for k, nullable in (("max_frames", True), ("num_video_frames_per_chunk", False)):
        if k in data and not (data[k] is None and nullable):
            _num(data[k], 1, 2**31 - 1, k, integer=True)
    if "num_conditional_frames" in data:
        _num(data["num_conditional_frames"], 0, 2, "num_conditional_frames", integer=True)
    controls = [k for k in CONTROL_KEYS if k in data]
    if not controls:
        raise PresetError("at least one control (edge / vis / depth / seg) is required")
    for k in controls:
        c = data[k]
        if not isinstance(c, dict):
            raise PresetError(f"{k} must be an object")
        bad = set(c) - CONTROL_FIELDS[k]
        if bad:
            raise PresetError(f"{k}: unsupported keys {sorted(bad)}")
        if "control_weight" in c:
            _num(c["control_weight"], 0.0, 1.0, f"{k}.control_weight")
        for field in ("preset_edge_threshold", "preset_blur_strength"):
            if field in c and c[field] not in THRESHOLDS:
                raise PresetError(f"{k}.{field} {c[field]!r}: expected one of {', '.join(THRESHOLDS)}")
        if "control_prompt" in c and (not isinstance(c["control_prompt"], str) or not c["control_prompt"].strip()):
            raise PresetError(f"{k}.control_prompt must be a non-empty string")
    if "odd" in data:
        _validate_odd(data["odd"], vocab)
    if "attribute" in data:
        _validate_attribute(data["attribute"], data.get("odd"), vocab)
    return data


def load_preset(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise PresetError(f"{path}: {e}") from e
    try:
        return validate_preset(data, stem, odd_vocabulary())
    except PresetError as e:
        raise PresetError(f"{path}: {e}") from e


def read_preset_file(path, vocab=None):
    """One preset file of launch transfer --preset-file, read once: (name, sha256, bytes). The name is the file stem of
    <name>.json (PRESET_FILE_NAME, not PRESET_FILE_RESERVED), the file has at most PRESET_FILE_MAX_BYTES, and it is a
    valid preset (validate_preset with vocab). PresetError otherwise."""
    base = os.path.basename(path)
    stem = base[: -len(".json")] if base.endswith(".json") else ""
    if re.search(r"\s", path) or not PRESET_FILE_NAME.fullmatch(stem) or stem in PRESET_FILE_RESERVED:
        raise PresetError(
            f"{path}: a preset file is <name>.json, a name of 1 to 64 of a-z, 0-9 and _ (not "
            f"{' or '.join(PRESET_FILE_RESERVED)}), on a path without spaces"
        )
    try:
        with open(path, "rb") as f:
            raw = f.read(PRESET_FILE_MAX_BYTES + 1)
    except OSError as e:
        raise PresetError(f"{path}: {e}") from e
    if len(raw) > PRESET_FILE_MAX_BYTES:
        raise PresetError(f"{path}: larger than {PRESET_FILE_MAX_BYTES} bytes")
    try:
        validate_preset(json.loads(raw.decode("utf-8")), stem, vocab)
    # PresetError, JSON and UTF-8 errors, and a wrong type in the operator's file
    except (ValueError, TypeError) as e:
        raise PresetError(f"{path}: {e}") from e
    return stem, hashlib.sha256(raw).hexdigest(), raw


def check_preset_files(paths, presets=(), presets_dir=None, vocab=None):
    """The preset files of one launch: [(name, sha256, bytes)] in the order of paths (read_preset_file). Up to
    MAX_PRESET_FILES, each name once, and none with a name of presets (the --preset names) or of a preset in
    presets_dir (the checkout's transfer_presets/): a file never takes the place of a shared preset. PresetError
    otherwise."""
    if not paths or len(paths) > MAX_PRESET_FILES:
        raise PresetError(f"1 to {MAX_PRESET_FILES} preset files")
    out = []
    for path in paths:
        name, sha, raw = read_preset_file(path, vocab)
        if name in [n for n, _, _ in out]:
            raise PresetError(f"{path}: a second preset file named {name}")
        if name in presets:
            raise PresetError(f"{path}: {name} is also a --preset name")
        if presets_dir and os.path.exists(os.path.join(presets_dir, f"{name}.json")):
            raise PresetError(f"{path}: {name} is the name of a shared preset ({name}.json of {presets_dir})")
        out.append((name, sha, raw))
    return out


def clip_id(uri):
    """s3://bucket/clips/drive001/camera_front/clip_0003.mp4 → drive001_camera_front_clip_0003"""
    key = uri.split("://", 1)[-1]
    key = key.split("/", 1)[1] if "/" in key else key
    if key.startswith("clips/"):
        key = key[len("clips/") :]
    key = re.sub(r"\.mp4$", "", key, flags=re.IGNORECASE)
    cid = re.sub(r"[^A-Za-z0-9_.-]+", "_", key.replace("/", "_")).strip("_.")
    return cid[:120] or "clip"


def assign_clip_ids(uris):
    """URIs -> [(uri, clip_id)]. A duplicate URI counts once. If two URIs give the same ID, the first 8 characters of
    the sha1 tell them apart (the runner's output names and the fan-out aggregate use the same rule)."""
    out, seen_uri, seen_id = [], set(), set()
    for u in uris:
        if u in seen_uri:
            continue
        seen_uri.add(u)
        cid = clip_id(u)
        if cid in seen_id:
            cid = f"{cid}_{hashlib.sha1(u.encode(), usedforsecurity=False).hexdigest()[:8]}"
        seen_id.add(cid)
        out.append((u, cid))
    return out


def build_spec(preset, name, video, prompt_text=None, guidance=None, seed=None, num_steps=None):
    spec = {k: v for k, v in preset.items() if k in SPEC_KEYS}
    if prompt_text is not None:
        if not prompt_text.strip():
            raise PresetError("prompt override is empty")
        spec["prompt"] = prompt_text.strip()
    if guidance is not None:
        spec["guidance"] = _num(guidance, 0, 7, "GUIDANCE", integer=True)
    if seed is not None:
        spec["seed"] = _num(seed, 0, 2**32 - 1, "SEED", integer=True)
    if num_steps is not None:
        spec["num_steps"] = _num(num_steps, 1, 200, "NUM_STEPS", integer=True)
    spec["name"] = name
    spec["video_path"] = video
    return spec


def add_controls(spec, paths, mode):
    """The one control rule of a single view spec: control videos of the input (paths: {"depth": path} for the LiDAR
    depth of an NCore clip, NCORE_CONTROL; {"depth": path, "seg": path} for a scenario preview's renders,
    SCENARIO_CONTROL) as their control_path. mode only: these controls only. both: the preset's controls and these
    (upstream multicontrol). A control keeps the preset's weight for its key, else the first preset control's, else
    1.0."""
    if mode not in ("only", "both"):
        raise PresetError(f"control mode {mode!r}: expected only or both")
    bad = sorted(set(paths) - {"depth", "seg"})
    if bad or not paths:
        raise PresetError(f"control videos {bad or 'none'}: depth and seg only")
    ordered = [k for k in ("edge", "vis", "depth", "seg") if k in spec]
    first = spec[ordered[0]].get("control_weight", 1.0) if ordered else 1.0
    out = {k: v for k, v in spec.items() if mode == "both" or k not in CONTROL_KEYS}
    for k, path in sorted(paths.items()):
        weight = (spec.get(k) or {}).get("control_weight", first)
        out[k] = {"control_weight": _num(weight, 0, 1, f"{k} control_weight"), "control_path": path}
    return out


# Upstream's order of the control keys (cosmos_transfer2/config.py CONTROL_KEYS)
UPSTREAM_CONTROL_KEYS = ("edge", "vis", "depth", "seg")


def load_controls(presets, paths, mode):
    """(checkpoints, computed) of a single view run, each in upstream's key order. presets: the preset documents, one
    inference.py call each; paths and mode: the control videos of the input (add_controls; none: the presets as they
    are). A spec with one control loads the checkpoint of that control, with more than one all four (inference.py
    Control2WorldInference). A depth or seg control without a control_path is computed upstream, by models from
    Hugging Face."""
    checkpoints, computed = set(), set()
    for preset in presets:
        spec = add_controls(preset, paths, mode) if paths else preset
        controls = {k: v for k, v in spec.items() if k in CONTROL_KEYS}
        checkpoints |= set(controls) if len(controls) <= 1 else set(UPSTREAM_CONTROL_KEYS)
        computed |= {k for k in ("depth", "seg") if k in controls and not controls[k].get("control_path")}
    return [k for k in UPSTREAM_CONTROL_KEYS if k in checkpoints], [k for k in UPSTREAM_CONTROL_KEYS if k in computed]


# A scenario's look (scripts/scenario/spec.py). 'unknown' says nothing about the look, so it is left out.
SCENARIO_LOOK = (("weather", "Weather"), ("time_of_day", "Time of day"))
SCENARIO_WORD = re.compile(r"[a-z][a-z_]{0,31}")
SCENARIO_TEXT_MAX = 600
# The prompt holds words, not unit signs ("3 m/s" -> "3 metres per second").
SCENARIO_UNITS = {
    "m/s2": "metres per second squared",
    "m/s²": "metres per second squared",
    "km/h": "kilometres per hour",
    "m/s": "metres per second",
    "m": "metres",
    "s": "seconds",
}
SCENARIO_UNIT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?) ?(m/s2|m/s²|km/h|m/s|m|s)(?![\w/²])")
# The GPU side refuses a larger scenario.json unread (scripts/scenario/preview.py MAX_JSON_BYTES).
SCENARIO_JSON_MAX = 1 << 20
# The data licence note of an output made from a scenario preview, by map.kind (scripts/scenario/spec.py MAP_KINDS),
# as run.json records it. scripts/lineage/sources.py reads it when no ancestor names a source, and counts any note as
# confidential. So a compiled road, which holds no dataset content, gets no note
SCENARIO_LICENCE = {
    "template": "",
    "road": "",
    "xodr": "the terms of the scenario's map.xodr source: derived outputs confidential, keep in the private bucket",
    "scene": (
        "the terms of the scenario's scene (if it is PhysicalAI-AV: NVIDIA AV dataset licence, derived outputs "
        "confidential, keep in the private bucket)"
    ),
}


def read_scenario(path):
    """The scenario.json of a preview run, up to SCENARIO_JSON_MAX bytes."""
    try:
        with open(path, "rb") as f:
            data = f.read(SCENARIO_JSON_MAX + 1)
    except OSError as e:
        raise PresetError(f"cannot read {path}: {e}") from None
    if len(data) > SCENARIO_JSON_MAX:
        raise PresetError(f"{path}: more than {SCENARIO_JSON_MAX} bytes")
    try:
        return json.loads(data)
    except ValueError:
        raise PresetError(f"{path} is not JSON") from None


def scenario_licence(doc):
    """The data licence note of scenario.json's map.kind ('' for none); an unknown kind gets the scene's (fail
    closed)."""
    kind = (doc.get("map") or {}).get("kind") if isinstance(doc, dict) and isinstance(doc.get("map"), dict) else None
    return SCENARIO_LICENCE.get(kind, SCENARIO_LICENCE["scene"])


def _unit_words(number, unit):
    words = SCENARIO_UNITS[unit]
    return words.replace("metres", "metre", 1).replace("seconds", "second", 1) if number == "1" else words


def scenario_prompt(doc):
    """The prompt of a scenario preview (Transfer's PROMPT_TEXT and the default captions of a Cosmos 3 run of a
    scenario): one camera-neutral line, the description of scenario.json and then its look. The look is a request:
    the preview render does not show it, so the output may not show it either."""
    if not isinstance(doc, dict):
        raise PresetError("scenario.json is not an object")
    desc = " ".join(str(doc.get("description") or "").split()).rstrip(".")
    desc = SCENARIO_UNIT.sub(lambda m: f"{m[1]} {_unit_words(m[1], m[2])}", desc)
    look = doc.get("look") if isinstance(doc.get("look"), dict) else {}
    parts = ["Photorealistic video from a camera of a car driving on a road" + (f": {desc}." if desc else ".")]
    for key, label in SCENARIO_LOOK:
        v = look.get(key)
        if isinstance(v, str) and SCENARIO_WORD.fullmatch(v) and v != "unknown":
            parts.append(f"{label}: {v.replace('_', ' ')}.")
    text = " ".join(parts)
    if len(text) > SCENARIO_TEXT_MAX or any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise PresetError(f"scenario prompt: up to {SCENARIO_TEXT_MAX} printable characters")
    return text


def scenario_look(doc):
    """The look of scenario.json as run.json records it ('weather=rain,time_of_day=midday'): requested, not measured."""
    look = doc.get("look") if isinstance(doc, dict) and isinstance(doc.get("look"), dict) else {}
    return ",".join(
        f"{k}={look[k]}" for k, _ in SCENARIO_LOOK if isinstance(look.get(k), str) and SCENARIO_WORD.fullmatch(look[k])
    )


def conditions(spec):
    """The resolved conditions of one sample, from the inference spec that ran (build_spec, or ncore_plan.py mv-spec):
    the prompt, the negative prompt, each control with its weight and settings (no path), the guidance, the seed and
    the steps. A key that the spec does not set is None: upstream's default at TRANSFER_REF applies. A multiview spec
    has one control weight for the control video of every view (its control: "multiview"). None without a spec (a
    sample restored from an earlier attempt: its spec stayed on that instance)."""
    if not isinstance(spec, dict):
        return None
    controls = {
        k: {f: v for f, v in spec[k].items() if not f.endswith("_path")}
        for k in sorted(CONTROL_KEYS)
        if isinstance(spec.get(k), dict)
    }
    if "control_weight" in spec:
        controls["multiview"] = {"control_weight": spec["control_weight"]}
    return {
        "prompt": spec.get("prompt"),
        "negative_prompt": spec.get("negative_prompt"),
        "controls": controls,
        "guidance": spec.get("guidance"),
        "seed": spec.get("seed"),
        "num_steps": spec.get("num_steps"),
    }


def _parse_int(s):
    if s is None or s == "":
        return None
    try:
        return int(s)
    except ValueError:
        raise PresetError(f"not an integer: {s!r}") from None


def cmd_list(a):
    rc = 0
    for fn in sorted(os.listdir(a.dir)):
        if not fn.endswith(".json"):
            continue
        try:
            p = load_preset(os.path.join(a.dir, fn))
            attr = p.get("attribute")
            checks = [f"odd: {', '.join(p['odd'])}"] if p.get("odd") else []
            checks += (
                [
                    f"checks: {attr['expected']} of {'/'.join(attr['options'])}"
                    + (f" as {attr['odd_key']}" if "odd_key" in attr else "")
                ]
                if attr
                else []
            )
            print(f"{p['name']:<24} {p.get('description', '')}" + (f"  [{'; '.join(checks)}]" if checks else ""))
        except PresetError as e:
            print(f"INVALID {e}", file=sys.stderr)
            rc = 1
    return rc


def cmd_validate(a):
    rc = 0
    for path in a.files:
        try:
            load_preset(path)
        except PresetError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            rc = 1
    return rc


def cmd_clip_id(a):
    print(clip_id(a.uri))
    return 0


def cmd_clip_ids(a):
    """URIs on stdin (separated by spaces or newlines) -> "uri<TAB>clip_id" lines"""
    for u, cid in assign_clip_ids(sys.stdin.read().split()):
        print(f"{u}\t{cid}")
    return 0


def normalize_presets(s):
    """'a, b,a' -> ['a', 'b'] (strip spaces; of duplicates, keep the first)"""
    out = []
    for p in re.split(r"[,\s]+", s or ""):
        if p and p not in out:
            if not NAME_RE.match(p):
                raise PresetError(f"invalid preset name {p!r}")
            out.append(p)
    if not out:
        raise PresetError("PRESET is empty")
    return out


def cmd_presets(a):
    print(",".join(normalize_presets(a.value)))
    return 0


def cmd_preset_files(a):
    taken = normalize_presets(a.preset) if a.preset else []
    files = check_preset_files(a.files, taken, a.presets_dir, odd_vocabulary())
    lines = []
    for (name, sha, raw), path in zip(files, a.files):
        if a.copy_to:  # the bytes that were checked and hashed, in a new private file
            path = os.path.join(a.copy_to, f"{name}.json")
            try:
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                    f.write(raw)
            except OSError as e:
                raise PresetError(f"{path}: {e}") from e
        lines.append(f"{name}\t{sha}\t{path}")
    print("\n".join(lines))
    return 0


def cmd_keep_classes(a):
    print(",".join(keep_classes(a.value)))
    return 0


def cmd_build(a):
    preset = load_preset(a.preset)
    prompt = None
    if a.prompt_file:
        with open(a.prompt_file, encoding="utf-8") as f:
            prompt = f.read()
    spec = build_spec(
        preset, a.name, a.video, prompt, _parse_int(a.guidance), _parse_int(a.seed), _parse_int(a.num_steps)
    )
    if a.control:
        paths = dict(c.partition("=")[::2] for c in a.control)
        spec = add_controls(spec, paths, a.control_mode or "both")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    return 0


def cmd_controls(a):
    presets = [load_preset(os.path.join(a.presets, f"{n}.json")) for n in normalize_presets(a.names)]
    paths = dict(c.partition("=")[::2] for c in a.control or ())
    checkpoints, computed = load_controls(presets, paths, a.control_mode or "both")
    print(" ".join(["checkpoints", *checkpoints]))
    print(" ".join(["computed", *computed]))
    return 0


def cmd_scenario_prompt(a):
    doc = read_scenario(a.scenario)
    print(scenario_look(doc) if a.look else scenario_licence(doc) if a.licence else scenario_prompt(doc))
    return 0


def _read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def _segments(log_text):
    """Sample name -> its lines of the log (from its Processing sample line to the next)."""
    segments, cur = {}, None
    for line in log_text.splitlines():
        m = SAMPLE_LINE.search(line)
        if m:
            cur = m.group(1)
            segments[cur] = []
        elif cur is not None:
            segments[cur].append(line)
    return segments


def guardrail_block(log_text, name):
    """What the guardrail blocked in one sample: {check, on, masked (the word list's masked prompt)}; None without a
    GUARDRAIL BLOCKED line in its part of the log."""
    for line in _segments(log_text).get(name, []):
        m = GUARDRAIL_BLOCK_LINE.search(ANSI.sub("", line))
        if not m:
            continue
        check, msg = m.groups()
        out = {"check": check, "on": GUARDRAIL_CHECKS.get(check, "prompt or generated video")}
        if check == "BLOCKLIST" and CENSORED in msg:
            masked = "".join(c for c in msg.split(CENSORED, 1)[1] if c.isprintable()).strip()
            out["masked"] = masked[:MASKED_MAX] + ("…" if len(masked) > MASKED_MAX else "")
        return out
    return None


def masked_words(masked, around=30, most=80):
    """The masked words in their context ('…the ego, ****/s slower…'): the run's cause is cut at 200 characters."""
    i = masked.find("*")
    if i < 0:
        return masked[:most]
    last = masked.rfind("*") + 1
    start = max(0, i - around)
    end = min(len(masked), last + around, start + most)
    # whole words only
    if start and 0 <= masked.find(" ", start) < i:
        start = masked.find(" ", start) + 1
    if end < len(masked) and masked.rfind(" ", last, end) > 0:
        end = masked.rfind(" ", last, end)
    return ("…" if start else "") + masked[start:end] + ("…" if end < len(masked) else "")


def block_detail(block):
    """What a block stopped and what to do, check first ("" when the log does not say). The guardrails stay on."""
    if not isinstance(block, dict) or not block.get("check"):
        return ""
    words = f"{block['check']} stopped the {block.get('on')}"
    if block.get("on") != "prompt":
        return words + "; no video is kept"
    if block.get("masked"):
        words += f'; change the masked words "{masked_words(block["masked"])}"'
    return words + " (the same prompt is blocked again)"


def cmd_blocked(a):
    """The run's FAIL line when the guardrail blocked a sample (nothing otherwise): the count and the first block."""
    doc = _read_json(a.summary) or {}
    samples = [s for s in doc.get("samples") or [] if isinstance(s, dict)]
    blocked = [s for s in samples if s.get("guardrail") == "blocked"]
    if blocked:
        detail = block_detail(blocked[0].get("guardrail_block"))
        first = "" if len(blocked) == 1 else "the first: "
        print(
            f"the Cosmos guardrail blocked {len(blocked)} of {len(samples)} sample(s)"
            + (f": {first}{detail}" if detail else "")
            + "; summary.json"
        )
    return 0


def guardrail_states(log_text, names):
    """Sample name -> passed (all ran and passed) | blocked | not_verified (no evidence, or a GUARDRAIL_FAILED_CHECK
    line in the log)."""
    segments = _segments(log_text)
    failed_check = any(s in log_text for s in GUARDRAIL_FAILED_CHECK)

    def state(name):
        if failed_check or name not in segments:
            return "not_verified"
        seg = "\n".join(segments[name])
        if GUARDRAIL_BLOCKED in seg:
            return "blocked"
        return "passed" if all(s in seg for s in GUARDRAIL_RAN) else "not_verified"

    return {n: state(n) for n in names}


def _read_log(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _read_json(path):
    """A JSON object. None if the file is missing, unreadable or not an object."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _views(s):
    return [v for v in (s or "").split(",") if v]


def _videos(cid, preset, views, d=None):
    """The videos of a sample (relative to outputs/). Single view: one. Multiview: one per view + grid
    (save_combined_views=false of cosmos_transfer2/multiview.py). d = the directory (default the preset; mv for
    multiview during inference)."""
    d, name = d or preset, f"{cid}_{preset}"
    if views:
        return [f"{d}/{name}_{v}.mp4" for v in views] + [f"{d}/{name}_grid.mp4"]
    return [f"{d}/{name}.mp4"]


# --- Spot resume (docs/design/spot-resume.md D6): sample = item "<preset>/<clip_id>_<preset>" --------------------
def done_items(rows, outputs, views=(), finished=()):
    """The finished samples that can get a mark (scripts/resume.py uploads evidence, then videos, then the mark).

    A sample qualifies when all its videos exist, every guardrail ran and passed in its part of debug.log
    (guardrail_states = passed; a blocked or unconfirmed sample is generated again), and the next sample started or the
    inference ended normally (a preset in finished). A video that is still being written does not qualify.
    """
    out = []
    # Upstream debug.log: single view in -o outputs/<preset>/ per preset, multiview in outputs/mv/ of the one torchrun
    for d in sorted({"mv" if views else p for _c, _i, p in rows}):
        text = _read_log(os.path.join(outputs, d, "debug.log"))
        started = [m.group(1) for m in map(SAMPLE_LINE.search, text.splitlines()) if m]
        mine = [(cid, p) for _c, cid, p in rows if ("mv" if views else p) == d]
        states = guardrail_states(text, [f"{cid}_{p}" for cid, p in mine])
        for cid, p in mine:
            name, files = f"{cid}_{p}", _videos(cid, p, views, d)
            if states[name] != "passed" or (started[-1:] == [name] and p not in finished):
                continue
            if all(os.path.isfile(os.path.join(outputs, f)) for f in files):
                out.append({"item": f"{p}/{name}", "files": files, "evidence": [f"{d}/debug.log"]})
    return out


def cmd_done(a):
    finished = set(_read_log(a.finished).split()) if a.finished else set()
    for d in done_items(_read_tsv(a.manifest), a.outputs, _views(a.views), finished):
        print(json.dumps(d))
    return 0


def cmd_resumed(a):
    """Of the samples restored from an earlier attempt (the marks in restored.json of scripts/resume.py), keep only
    those whose guardrail passed in the log of the attempt that made them (the evidence, debug-a<N>.log).

    A sample from a log that later shows a GUARDRAIL_FAILED_CHECK line is not kept. The videos of the other
    samples and the logs that no kept sample uses are deleted (this attempt generates them again). The kept samples go
    to --out as "item<TAB>evidence".
    """
    want = {f"{p}/{cid}_{p}" for _c, cid, p in _read_tsv(a.manifest)}
    kept, drop, logs = [], [], set()
    for m in (_read_json(a.restored) or {}).get("markers", []):
        item, ev, files = m.get("item", ""), m.get("evidence") or [], [f for f, _size in m.get("files", [])]
        name = item.rpartition("/")[2]
        logs.update(ev)
        if (
            item in want
            and len(ev) == 1
            and all(os.path.isfile(os.path.join(a.outputs, f)) for f in files)
            and guardrail_states(_read_log(os.path.join(a.outputs, ev[0])), [name])[name] == "passed"
        ):
            kept.append((item, ev[0]))
        else:
            drop += files
    for rel in drop + sorted(logs - {e for _i, e in kept}):
        if os.path.isfile(os.path.join(a.outputs, rel)):
            os.remove(os.path.join(a.outputs, rel))
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(f"{i}\t{e}\n" for i, e in kept)
    print(len(kept))
    return 0


def cmd_summary(a):
    """The summary.json of the runner. The manifest has "clip_s3<TAB>clip_id<TAB>preset" lines."""
    samples = []
    views = _views(a.views)
    rows = _read_tsv(a.manifest)
    base = f"{a.s3.rstrip('/')}/outputs/"
    # As in done_items
    log_dirs = {p: "mv" if views else p for _c, _i, p in rows}
    states = {}
    for d in set(log_dirs.values()):
        states.update(
            guardrail_states(
                _read_log(os.path.join(a.outputs, d, "debug.log")),
                [f"{cid}_{p}" for _c, cid, p in rows if log_dirs[p] == d],
            )
        )
    # A restored sample is judged by the log of the attempt that made it.
    resumed = dict(r[:2] for r in _read_tsv(a.resumed)) if a.resumed and os.path.isfile(a.resumed) else {}
    # The gate moves rejected outputs to rejected/<preset>/. A rejected sample stays ok if generation and upload worked.
    gate = None
    if a.gate:
        gate = _read_json(os.path.join(a.gate, "status.json")) or {"status": "degraded", "reason": "no status.json"}
    for clip_s3, cid, preset in rows:
        rels = _videos(cid, preset, views)
        where, root = "outputs", a.outputs
        if a.gate and any(os.path.isfile(os.path.join(a.gate, "rejected", r)) for r in rels):
            where, root = "rejected", os.path.join(a.gate, "rejected")
        missing = [r for r in rels if not os.path.isfile(os.path.join(root, r))]
        made = not missing
        name = f"{cid}_{preset}"
        log = resumed.get(f"{preset}/{name}")
        state = guardrail_states(_read_log(os.path.join(a.outputs, log)), [name])[name] if log else states[name]
        log = log or f"{log_dirs[preset]}/debug.log"
        s = {
            "clip": clip_s3,
            "clip_id": cid,
            "preset": preset,
            "output": f"{a.s3.rstrip('/')}/{where}/{rels[-1]}",
            "guardrail": state,
            "ok": made and a.upload_ok == "1" and state == "passed",
        }
        if f"{preset}/{name}" in resumed:
            s["resumed"] = True
        if a.specs:  # for the Flywheel cycle records and the generator-prefs export
            spec = _read_json(os.path.join(a.specs, preset, f"{cid}.json"))
            s["conditions"] = conditions(spec) if spec and spec.get("name") == name else None
        if a.gate:
            scores = _read_json(os.path.join(a.gate, "scores", preset, f"{cid}_{preset}.json")) or {}
            if scores.get("verdict"):
                s["verdict"] = scores["verdict"]
            # The variant checks (quality_gate.py decide) are advisory: they change no verdict.
            checks = scores.get("checks") if isinstance(scores.get("checks"), dict) else {}
            s.update({k: checks[k] for k in ("odd", "objects") if isinstance(checks.get(k), dict)})
            if isinstance(scores.get("lost_object"), bool):
                s["lost_object"] = scores["lost_object"]
        if views:
            s["views"] = {v: f"{a.s3.rstrip('/')}/{where}/{r}" for v, r in zip(views, rels)}
        if state == "blocked":
            block = guardrail_block(_read_log(os.path.join(a.outputs, log)), name)
            if block:
                s["guardrail_block"] = block
            detail = block_detail(block)
            s["error"] = f"blocked by the Cosmos guardrail{': ' + detail if detail else ''} (see outputs/{log})"
        elif not made:
            s["error"] = (
                "no output video (see infer-<preset>.log)"
                if not views
                else f"missing {', '.join(os.path.basename(r) for r in missing)} (see infer-mv.log)"
            )
        elif a.upload_ok != "1":
            s["error"] = "output upload to S3 failed"
        elif state != "passed":
            s["error"] = f"no evidence that the Cosmos guardrail ran (outputs/{log})"
        samples.append(s)
    n_ok = sum(s["ok"] for s in samples)
    effective = "on" if samples and all(s["guardrail"] in ("passed", "blocked") for s in samples) else "not_verified"
    doc = {
        "run_id": a.run_id,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "guardrails": {
            "requested": "on",
            "offload_models": a.offload_guardrail == "1",
            "effective": effective,
            "evidence": sorted(
                f"{base}{rel}"
                for rel in {f"{d}/debug.log" for d in log_dirs.values()} | set(resumed.values())
                if os.path.isfile(os.path.join(a.outputs, rel))
            ),
        },
        **({"multiview": {"model": "nvidia/Cosmos-Transfer2.5-2B/auto/multiview", "views": views}} if views else {}),
        **({"quality_gate": gate} if gate is not None else {}),
        "presets": sorted({s["preset"] for s in samples}),
        "total": len(samples),
        "succeeded": n_ok,
        "failed": len(samples) - n_ok,
        **({"resumed": sum(s.get("resumed", False) for s in samples)} if resumed else {}),
        "samples": samples,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"{n_ok} {len(samples)} {effective}")
    return 0


# The multiview checkpoint and config that upstream pins at the default TRANSFER_REF. Its loader prints the config's
# checkpoint path, then the loaded snapshot file, into each debug.log on rank 0
# (cosmos_transfer2/_src/predict2/utils/model_loader.py).
MV_PINS = ("PIN_COSMOS_TRANSFER25_MV_REV", "PIN_COSMOS_TRANSFER25_MV_FILE", "PIN_COSMOS_TRANSFER25_MV_EXPERIMENT")
MV_CONFIG_LINE = "Overriding config checkpoint path with: "
MV_LOAD_LINE = "Loading model cached locally from "
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def mv_checkpoint_problems(text, rev, file, experiment):
    """What in one upstream log is not the pinned multiview checkpoint (the file at revision rev) and config
    (experiment). Empty: both loads are the pinned ones."""
    lines = _ANSI.sub("", text).splitlines()
    configs = [x.split(MV_CONFIG_LINE, 1)[1].strip() for x in lines if MV_CONFIG_LINE in x]
    loads = [x.split(MV_LOAD_LINE, 1)[1].strip() for x in lines if MV_LOAD_LINE in x]
    want = f"/snapshots/{rev}/{file}"
    exp = re.compile(rf"/{re.escape(experiment)}(-\d+)?/checkpoints/")
    return (
        ([] if configs else [f"no '{MV_CONFIG_LINE.strip()}' line"])
        + [f"config {c}, not the pinned experiment {experiment}" for c in configs if not exp.search(c)]
        + ([] if loads else [f"no '{MV_LOAD_LINE.strip()}' line"])
        + [f"loaded {x}, not …{want}" for x in loads if not x.endswith(want)]
    )


def cmd_mv_checkpoint(a):
    pins = [os.environ.get(k, "") for k in MV_PINS]
    if not all(pins):
        print(f"FAIL: {', '.join(k for k, v in zip(MV_PINS, pins) if not v)} not set (pins.env not loaded)")
        return 1
    d = os.path.join(a.outputs, "mv")
    logs = sorted(f for f in os.listdir(d) if re.fullmatch(r"debug(-a\d+)?\.log", f)) if os.path.isdir(d) else []
    problems = [f"mv/{f}: {p}" for f in logs for p in mv_checkpoint_problems(_read_log(os.path.join(d, f)), *pins)]
    if not logs:
        problems = ["no upstream mv/debug.log"]
    for p in problems:
        print(f"FAIL: {p}")
    if not problems:
        print(f"multiview checkpoint: {pins[1]} at {pins[0][:12]}, config {pins[2]} ({len(logs)} log(s))")
    return 1 if problems else 0


def _clip_key(uri):
    """s3://<bucket>/clips/… -> clips/… (the same for a data lake URI and the same key in the artifacts bucket)"""
    return uri.split("://", 1)[-1].split("/", 1)[-1] if isinstance(uri, str) else None


def cmd_aggregate(a):
    """The fan-out aggregate. jobs has "index<TAB>rc<TAB>instance_id<TAB>clip list file<TAB>summary.json path (empty
    if none)<TAB>run.json path (optional)" lines. An empty rc / instance_id comes from exit_code / compute.instance_id
    of run.json. For an instance without a summary.json (launch failure, Spot interruption), each clip × preset counts
    as failed."""
    presets = normalize_presets(a.presets) if a.presets.strip() else []
    jobs, samples, attributions, gated = [], [], [], []
    for row in _read_tsv(a.jobs):
        row += [""] * (6 - len(row))
        idx, rc, iid, clips_file, path, run_path = row[:6]
        clips = []
        if clips_file and os.path.isfile(clips_file):
            with open(clips_file, encoding="utf-8") as f:
                clips = [x.strip() for x in f if x.strip()]
        job = {
            "job": int(idx),
            "rc": int(rc) if rc.lstrip("-").isdigit() else None,
            "instance_id": iid or None,
            "clips": clips,
            "summary": None,
        }
        rec = _read_json(run_path) if run_path else None
        if rec:
            # After a Spot reclaim, the child run.json holds the last attempt only (batch_job_attempt).
            comp = rec.get("compute") if isinstance(rec.get("compute"), dict) else {}
            job.update(
                run_id=rec.get("run_id"),
                duration_s=rec.get("duration_s"),
                instance_type=comp.get("instance_type"),
                market=comp.get("market"),
                batch_job_attempt=comp.get("batch_job_attempt"),
            )
            if job["rc"] is None and isinstance(rec.get("exit_code"), int):
                job["rc"] = rec["exit_code"]
            job["instance_id"] = job["instance_id"] or comp.get("instance_id")
            if rec.get("attribution") and rec["attribution"] not in attributions:
                attributions.append(rec["attribution"])
        s = _read_json(path) if path else None
        if s:
            job["summary"] = {k: s.get(k) for k in ("run_id", "total", "succeeded", "failed", "guardrails")}
            qg = s.get("quality_gate") if isinstance(s.get("quality_gate"), dict) else {}
            job["summary"]["quality_gate"] = qg.get("status")
            # Enforced only with a threshold or an enforced attribute check. Else warn only: accept means "did not
            # fail an enforced check".
            gated.append(
                any(v is not None for v in (qg.get("thresholds") or {}).values())
                or (qg.get("enforce_attribute") is True and (qg.get("checks") or {}).get("attribute") == "on")
            )
            for x in s.get("samples", []):
                samples.append(dict(x, job=job["job"], instance_id=job["instance_id"]))
        if job["summary"] is None:
            gated.append(False)
            for c, cid in assign_clip_ids(clips):
                for p in presets:
                    samples.append(
                        {
                            "clip": c,
                            "clip_id": cid,
                            "preset": p,
                            "output": None,
                            "ok": False,
                            "job": job["job"],
                            "instance_id": job["instance_id"],
                            "error": "no summary.json (launch failed or instance interrupted)",
                        }
                    )
        jobs.append(job)
    execution = _read_json(a.execution) if a.execution else None
    search = None
    if a.search:
        # The captions and tags stay in result.json.
        r = _read_json(a.search) or {}
        search = {
            **((execution or {}).get("search") or {}),
            **{
                k: r.get(k)
                for k in ("query", "example", "excluded_drive", "same_drive", "mode", "filter", "k", "index")
            },
        }
        hits = {h.get("id"): (i, h) for i, h in enumerate(r.get("hits") or [], 1) if isinstance(h, dict)}
        for s in samples:
            rank, h = hits.get(_clip_key(s.get("clip")), (None, {}))
            if rank:
                d = re.search(r"/drive_id=([^/]+)/", h["id"])  # a drive's clip key, else clips/<drive>/…
                s.update(rank=rank, score=h.get("score"), drive=d.group(1) if d else (h["id"].split("/") + [None])[1])
        if r.get("attribution") and r["attribution"] not in attributions:
            attributions.insert(0, r["attribution"])
    n_ok = sum(1 for s in samples if s.get("ok"))
    verdicts = [s.get("verdict") for s in samples]
    doc = {
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        **({"execution": {k: execution.get(k) for k in ("name", "status", "start", "stop")}} if execution else {}),
        **({"search": search} if search else {}),
        "jobs": jobs,
        "jobs_ok": sum(1 for j in jobs if j["rc"] == 0),
        "samples_total": len(samples),
        "samples_ok": n_ok,
        # A sample without a verdict did not go through the gate.
        "samples_accepted": verdicts.count("accept"),
        "samples_rejected": verdicts.count("reject"),
        "samples_degraded": verdicts.count("degraded"),
        # A retry blocks the same content again.
        "samples_blocked": sum(1 for s in samples if s.get("guardrail") == "blocked"),
        "quality_gate_enforced": bool(gated) and all(gated),
        "samples": samples,
        **({"attribution": "; ".join(attributions)} if attributions else {}),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"{'job':>4} {'rc':>4} {'instance':<20} {'clips':>5} {'ok/total':>9}")
    for j in jobs:
        s = j["summary"] or {}
        okt = f"{s.get('succeeded', '?')}/{s.get('total', '?')}" if s else "-"
        print(f"{j['job']:>4} {str(j['rc']):>4} {j['instance_id'] or '-':<20} {len(j['clips']):>5} {okt:>9}")
    for s in samples:
        if not s.get("ok"):
            print(f"  FAILED {s.get('preset')} {s.get('clip')}")
    print(f"jobs ok {doc['jobs_ok']}/{len(jobs)}  samples ok {n_ok}/{len(samples)}")
    print(
        f"quality gate: accepted {doc['samples_accepted']}  rejected {doc['samples_rejected']}  "
        f"degraded {doc['samples_degraded']}  not gated {len(samples) - len([v for v in verdicts if v])}"
        f"  ({'enforced' if doc['quality_gate_enforced'] else 'warn only: no threshold set in some job'})"
        f"; guardrail blocked {doc['samples_blocked']}"
    )
    return 0 if samples and n_ok == len(samples) and doc["jobs_ok"] == len(jobs) else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("list")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_list)
    p = sp.add_parser("validate")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_validate)
    p = sp.add_parser("clip-id")
    p.add_argument("uri")
    p.set_defaults(fn=cmd_clip_id)
    p = sp.add_parser("clip-ids")
    p.set_defaults(fn=cmd_clip_ids)
    p = sp.add_parser("presets")
    p.add_argument("value")
    p.set_defaults(fn=cmd_presets)
    p = sp.add_parser("preset-files")
    p.add_argument("files", nargs="+")
    p.add_argument("--preset", default="", help="the --preset names, which a file must not take")
    p.add_argument(
        "--presets-dir", default="", help="the shared presets (<name>.json), whose names a file must not take"
    )
    p.add_argument("--copy-to", default="", help="an existing private folder: write the checked bytes to <name>.json")
    p.set_defaults(fn=cmd_preset_files)
    p = sp.add_parser("keep-classes")
    p.add_argument("value")
    p.set_defaults(fn=cmd_keep_classes)
    p = sp.add_parser("build")
    for k in ("--preset", "--name", "--video", "--out"):
        p.add_argument(k, required=True)
    for k in ("--prompt-file", "--guidance", "--seed", "--num-steps", "--control-mode"):
        p.add_argument(k)
    p.add_argument("--control", action="append")
    p.set_defaults(fn=cmd_build)
    p = sp.add_parser("controls")
    p.add_argument("--presets", required=True, help="the folder of the presets (<name>.json)")
    p.add_argument("names", help="the preset names (PRESET)")
    p.add_argument("--control", action="append")
    p.add_argument("--control-mode")
    p.set_defaults(fn=cmd_controls)
    p = sp.add_parser("scenario-prompt")
    p.add_argument("--scenario", required=True)
    what = p.add_mutually_exclusive_group()
    what.add_argument("--look", action="store_true", help="print the look as run.json records it, not the prompt")
    what.add_argument("--licence", action="store_true", help="print the data licence note of its map, not the prompt")
    p.set_defaults(fn=cmd_scenario_prompt)
    p = sp.add_parser("summary")
    for k in ("--run-id", "--s3", "--manifest", "--outputs", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--offload-guardrail", default="0")
    p.add_argument("--upload-ok", default="1")
    p.add_argument(
        "--views", default="", help="MULTIVIEW=1: comma-separated views (outputs <clip>_<preset>_<view>.mp4)"
    )
    p.add_argument("--gate", default="", help="the quality gate directory (status.json, scores/, rejected/)")
    p.add_argument("--resumed", default="", help="samples restored from an earlier attempt (the resumed command's TSV)")
    p.add_argument("--specs", default="", help="the spec directory (<preset>/<clip id>.json): each sample's conditions")
    p.set_defaults(fn=cmd_summary)
    p = sp.add_parser("blocked")
    p.add_argument("--summary", required=True)
    p.set_defaults(fn=cmd_blocked)
    p = sp.add_parser("done")
    for k in ("--manifest", "--outputs"):
        p.add_argument(k, required=True)
    p.add_argument("--finished", default="", help="file of the presets whose inference exited 0")
    p.add_argument("--views", default="")
    p.set_defaults(fn=cmd_done)
    p = sp.add_parser("resumed")
    for k in ("--restored", "--manifest", "--outputs", "--out"):
        p.add_argument(k, required=True)
    p.set_defaults(fn=cmd_resumed)
    p = sp.add_parser("mv-checkpoint")
    p.add_argument("--outputs", required=True)
    p.set_defaults(fn=cmd_mv_checkpoint)
    p = sp.add_parser("aggregate")
    for k in ("--jobs", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--presets", default="")
    p.add_argument("--execution", default="", help="the Step Functions execution: name, status, start, stop, search")
    p.add_argument("--search", default="", help="the search's result.json: rank, score and drive per sample")
    p.set_defaults(fn=cmd_aggregate)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except PresetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
