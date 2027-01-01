#!/usr/bin/env python3
"""quality_gate.py — quality gate for the generated videos of Stage 5 (docs/design/video-quality-gate.md).

BaseStack deploys it to s3://<bucket>/code/scripts/. run_transfer.sh calls it after inference (single view and
multiview) and before the upload (run_cosmos3.sh MODE=predict and MODE=transfer call it at the same point, with --stage
cosmos3 and cosmos3-transfer). calibrate runs on the desktop: a person labels videos accept / reject, and calibrate
derives the thresholds from them.

  quality_gate.py integrity --gate DIR --manifest TSV --inputs DIR --outputs DIR [--stage S] [--views a,b
                            --view-inputs TSV] [--expect frames=N,fps=F,size=WxH]
      view_integrity of every output view (standard library and Ubuntu's FFmpeg, CPU): decode and the requested
      frames, size and rate; the edge correlation with the same view of the input; noise, black and frozen views
      (broken). Writes checks.view_integrity of <gate>/scores/<preset>/<stem>.json. --views: multiview outputs
      <stem>_<view>.mp4, and --view-inputs the "view<TAB>camera" lines (ncore_plan.py views) of <inputs>/<camera>.mp4.
  quality_gate.py score     --gate DIR --manifest TSV --input clips|ncore --s3 URI --inputs DIR --outputs DIR [--stage S]
      scores each output with Cosmos Evaluator (<gate>/evaluator = the checkout of EVALUATOR_REF) and adds its checks
      to <gate>/scores/<preset>/<stem>.json. Run it in the evaluator venv.
  quality_gate.py attributes --gate DIR --manifest TSV --presets DIR --outputs DIR --revision REV [--free-prompt]
                             [--keep-classes a,b]
      for each output of a preset with an attribute (not with --free-prompt), asks its question to the verifier
      (PIN_ATTRIBUTE_MODEL_ID of pins.env, Cosmos-Reason2-8B; REV, local cache only) as option letters and writes
      checks.attribute of the scores file, with the verifier's family and the warning same-family-as-captioner when a
      captioner of the pipeline has that family. --keep-classes (KEEP_CLASSES): one yes/no question per class on the
      same frames, checks.objects. Run it in the evaluator venv, on the GPU.
  quality_gate.py decide    --gate DIR --manifest TSV --outputs DIR [--presets DIR] [--free-prompt] [--stage S]
                            [--views a,b] [--keep-classes a,b]
      the verdict of each video (accept | reject | degraded), all files of a rejected sample to
      <gate>/rejected/<preset>/, and <gate>/status.json. Prints one line "<status>: accept a, reject r, degraded d
      (reason)". The status is failed when an enforced check has no result (error or missing): the run then fails.
      --stage (default transfer): checks that do not apply to the stage (NOT_APPLICABLE) get no score and no verdict.
      --presets: for outputs of a preset with an attribute, the verdict also uses the attribute check (not with
      --free-prompt, that is PROMPT_TEXT). The variant checks change no verdict: checks.odd (the preset's intended
      ODD against the observed one) and, with --keep-classes, lost_object when a kept class is missing
  quality_gate.py records   --gate DIR --s3 URI --evaluator-commit SHA [--attribute-revision REV]
      the run.json records (the arguments of run_record, one line each, tab-separated). Per-run values only.
  quality_gate.py calibrate --labels CSV --scores-root DIR [--max-accept-loss F]
      prints candidate thresholds from labelled videos (desktop). It never changes code.

Except for score and attributes, it uses only the standard library (integrity also runs FFmpeg). The per-video values
stay in scores/ only (in the
Artifacts bucket). run.json gets only the thresholds, counts, status and the scores/ location, because lineage copies the
params of run.json out of the artifacts bucket (S3 Tables, Neptune).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

CHECKS = ("hallucination", "physical_plausibility", "view_integrity")
# view_integrity is model-free: integrity runs it on every stage
EVALUATOR_CHECKS = ("hallucination", "physical_plausibility")
# A person commits the calibrate output. None = warn only. A check with a threshold fails closed. The broken class of
# view_integrity (VI_*) is always enforced.
THRESHOLDS: dict[str, float | None] = {"hallucination": None, "physical_plausibility": None, "view_integrity": None}
# physical_plausibility is off by default. Turn it on only when your legal team confirms that the terms of the V-JEPA
# 2.1 weights allow your use (THIRD_PARTY_LICENSES.md).
ENABLED = {"hallucination": True, "physical_plausibility": False, "view_integrity": True}
OFF_REASON = {
    "physical_plausibility": "turn it on only when your legal team confirms that the terms of the V-JEPA 2.1 weights "
    "allow your use (THIRD_PARTY_LICENSES.md)"
}
# Checks that do not apply to a stage: not scored and not in the verdict. As skipped, they would make every output
# degraded.
_MV_NA = "multiview: views too short for it, and no single-view threshold yet (docs/design/video-quality-gate.md D1)"
_LFS_NA = "needs the Cosmos Evaluator's Git LFS files, which run_cosmos3.sh does not fetch (docs/design/cosmos3.md D4a)"
NOT_APPLICABLE: dict[str, dict[str, str]] = {
    "cosmos3": {"hallucination": "the preset changes the motion on purpose (docs/design/cosmos3.md D8)"},
    "cosmos3-transfer": {"hallucination": _LFS_NA, "physical_plausibility": _LFS_NA},
    "transfer-mv": {"hallucination": _MV_NA, "physical_plausibility": _MV_NA},
}
STAGES = ("transfer", "transfer-mv", "cosmos3", "cosmos3-transfer")
# physical_plausibility uses bad_logit, as upstream does, so that saturated sigmoids keep their order. structure: the
# lowest edge correlation of the sample's views with their inputs.
SCORE_KEY = {"hallucination": "score", "physical_plausibility": "bad_logit", "view_integrity": "structure"}
HIGHER_PASSES = ("hallucination", "view_integrity")

# Grey frames of 128 x 72: small enough for pure Python, large enough that pixel noise does not average out to flat
VI_WIDTH, VI_HEIGHT = 128, 72
VI_FRAMES = 24
VI_ANALYSIS = {"width": VI_WIDTH, "height": VI_HEIGHT, "frames": VI_FRAMES, "format": "gray"}
# The broken class: fixed, conservative limits, enforced before any calibration. A view is broken only if its input
# does not show the fault.
VI_NOISE_TEMPORAL = 0.2  # noise: the correlation with the frame VI_NOISE_STRIDE later is below this,
VI_NOISE_HF = 0.5  # the share of the variance above a 3x3 box blur is above this (white noise is about 0.89),
VI_NOISE_STRUCTURE = 0.1  # and the edge correlation with the input view is below this
# The video VAE of Cosmos decodes each latent frame into 4 frames, so noise repeats inside a group of 4: compare
# frames 4 apart, never in the same group
VI_NOISE_STRIDE = 4
VI_FLAT_STD = 2.0  # blank: the grey standard deviation of every measured frame is below this (0-255)
VI_BLACK_MEAN = 32.0  # a blank view darker than this is black
VI_FROZEN_MAD = 0.5  # frozen: the mean absolute difference to the next frame is below this and below
VI_FROZEN_SHARE = 0.1  # this share of the input's (with no input: frames that never change)
VI_TIMEOUT_S = 600  # one FFmpeg decode

# A threshold has a meaning only for this size and format: the scores record it, and calibrate uses no other
ANALYSIS_HEIGHT = 720
# The evaluator opens h264, av1 and vp9. Its bundled FFmpeg decodes lossless VP9 in software, without NVDEC.
ANALYSIS_FORMAT = "vp9-lossless"
PLAUSIBILITY_MIN_FRAMES = 64  # the upstream model takes 64 evenly spaced frames from the whole video
MIN_PER_CLASS = 10  # calibrate: usable videos required per label
MAX_ACCEPT_LOSS = 0.1  # calibrate: max share of accepted videos that a threshold can drop
# The same as CONTROL_KEYS of transfer_spec.py
CONTROL_KEYS = ("edge", "vis", "depth", "seg")
# Ubuntu's FFmpeg (a software H.264 decoder)
FFMPEG = "/usr/bin/ffmpeg"
FFPROBE = "/usr/bin/ffprobe"
GPU_WAIT_S = 300  # max wait for Transfer to free the GPU before physical_plausibility loads
# The pins.env names of the default EVALUATOR_REF and of what the evaluator at that commit pins by sha256
PINNED_EVALUATOR = "PIN_EVALUATOR_REF"
PLAUSIBILITY_PINS = {
    "vjepa2": "PIN_PLAUSIBILITY_VJEPA2_REF",
    "classifier_revision": "PIN_PLAUSIBILITY_CLASSIFIER_REV",
    "checkpoint_sha256": "PIN_PLAUSIBILITY_CHECKPOINT_SHA256",
}
UNPINNED_SOURCE = "unknown-for-this-EVALUATOR_REF"


def pin(name: str) -> str:
    """A pins.env value (run_transfer.sh and run_cosmos3.sh load pins.env into the environment). Stops if missing."""
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"quality_gate.py: {name} is not set (pins.env not loaded: the runner loads it first)")
    return value


# The attribute check is not in CHECKS: it has no numeric threshold (pins: stacks/pins.py ATTRIBUTE_PIN, CAPTION_PINS)
ATTRIBUTE_MODEL_PIN, ATTRIBUTE_FAMILY_PIN, CAPTION_FAMILIES_PIN = (
    "PIN_ATTRIBUTE_MODEL_ID",
    "PIN_ATTRIBUTE_MODEL_FAMILY",
    "PIN_CAPTION_FAMILIES",
)
# A verifier of the captioners' family shares their blind spots (a warning only)
SAME_FAMILY = "same-family-as-captioner"
# The attribute check warns only (calibrate prints a candidate value)
ENFORCE_ATTRIBUTE = False
VLM_FPS = 4  # input frame rate of the Reason2 model card
VLM_MAX_FRAMES = 8  # an estimate, measured by the checks after deployment
VLM_MAX_NEW_TOKENS = 16  # the answer is one option letter
LETTERS = "ABCD"  # an attribute in transfer_spec.py has 2 to 4 options
# KEEP_CLASSES: one yes/no question per class on the same frames. A class answered no makes the sample lost_object.
# Advisory, as the ODD check (D14).
OBJECT_QUESTION = "Is any {} visible in this video?"
YES_NO = ["yes", "no"]
CLASS_RE = re.compile(r"[a-z][a-z_]{0,31}")


def active_checks(stage: str) -> list[str]:
    """The checks that score and decide for the stage (enabled and applicable)."""
    return [c for c in CHECKS if ENABLED[c] and c not in NOT_APPLICABLE.get(stage, {})]


def check_states(stage: str) -> dict[str, str]:
    """The checks of status.json: on / off: <reason> / n/a: <reason>"""
    na = NOT_APPLICABLE.get(stage, {})
    return {
        c: f"n/a: {na[c]}"
        if c in na
        else "on"
        if ENABLED[c]
        else f"off: {OFF_REASON.get(c, 'disabled in quality_gate.py')}"
        for c in CHECKS
    }


def passes(check: str, value: float, threshold: float) -> bool:
    return value >= threshold if check in HIGHER_PASSES else value <= threshold


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _short(e: BaseException) -> str:
    return " ".join(f"{type(e).__name__}: {e}".split())[:300]


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path: str, doc) -> None:
    """A temporary file + os.replace (a stop half-way leaves no partial file)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)


def read_manifest(path: str) -> list[tuple[str, str, str]]:
    """The manifest of run_transfer.sh: "clip_s3<TAB>clip_id<TAB>preset"."""
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split("\t")[:3]) for line in f if line.count("\t") >= 2]


def output_path(outputs: str, preset: str, cid: str) -> str:
    return os.path.join(outputs, preset, f"{cid}_{preset}.mp4")


def has_output(outputs: str, preset: str, cid: str, views=()) -> bool:
    """A sample is gated when it has its video (multiview: any view)."""
    names = [f"{cid}_{preset}_{v}.mp4" for v in views] if views else [f"{cid}_{preset}.mp4"]
    return any(os.path.isfile(os.path.join(outputs, preset, n)) for n in names)


def read_scores(gate: str, cid: str, preset: str) -> tuple[str, dict]:
    """Path and content of a sample's scores file. If score wrote none (timeout, crash), a minimal content."""
    stem = f"{cid}_{preset}"
    path = os.path.join(gate, "scores", preset, f"{stem}.json")
    doc = _read_json(path)
    if not isinstance(doc, dict):
        doc = {"video": f"outputs/{preset}/{stem}.mp4", "preset": preset, "clip_id": cid, "checks": {}}
    if not isinstance(doc.get("checks"), dict):
        doc["checks"] = {}
    return path, doc


def preset_doc(presets: str, preset: str) -> dict:
    """A preset file (checked by transfer_spec.py validate). Empty without a directory or file."""
    doc = _read_json(os.path.join(presets, f"{preset}.json")) if presets else None
    return doc if isinstance(doc, dict) else {}


def preset_attribute(presets: str, preset: str) -> dict | None:
    """The attribute of a preset. None without a directory or attribute."""
    attr = preset_doc(presets, preset).get("attribute")
    return attr if isinstance(attr, dict) else None


def keep_classes(text: str) -> list[str]:
    """--keep-classes a,b (KEEP_CLASSES as transfer_spec.py keep-classes normalised it)."""
    out = [c for c in (text or "").split(",") if c]
    bad = [c for c in out if not CLASS_RE.fullmatch(c)]
    if bad:
        raise SystemExit(f"quality_gate.py: --keep-classes {bad[0][:40]!r} is not a class word")
    return out


# --- score (evaluator venv) ------------------------------------------------------------------------------------
def _tool_env() -> dict:
    """The environment of Ubuntu's FFmpeg / FFprobe: without the LD_LIBRARY_PATH for the FFmpeg bundled with the
    evaluator."""
    return {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}


def _tool_out(program: str, r: subprocess.CompletedProcess) -> str:
    if r.returncode != 0:
        tail = (r.stderr.strip().splitlines() or [""])[-1]
        raise RuntimeError(f"{os.path.basename(program)} exit {r.returncode}: {tail}")
    return r.stdout


# Every video input: files only (no network protocol) and the demuxer of its extension, so that FFmpeg does not guess
# a format from the bytes of a file that a runtime wrote.
MP4_DEMUXER = "mov,mp4,m4a,3gp,3g2,mj2"
WEBM_DEMUXER = "matroska,webm"


def _input(path: str) -> tuple[str, ...]:
    """The options before a video input: -protocol_whitelist file, the demuxer of its extension, -i path."""
    fmt = WEBM_DEMUXER if str(path).endswith(".webm") else MP4_DEMUXER
    return ("-protocol_whitelist", "file", "-f", fmt, "-i", str(path))


def _ffprobe(*args: str, timeout: int = 1800) -> str:
    return _tool_out(
        FFPROBE, subprocess.run([FFPROBE, *args], capture_output=True, text=True, env=_tool_env(), timeout=timeout)
    )


def _ffmpeg(*args: str, timeout: int = 1800) -> str:
    return _tool_out(
        FFMPEG, subprocess.run([FFMPEG, *args], capture_output=True, text=True, env=_tool_env(), timeout=timeout)
    )


def probe(path: str) -> dict:
    """fps (string and number), frame count and size of the first video stream."""
    out = json.loads(
        _ffprobe(
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_packets",
            "-of",
            "json",
            *_input(path),
        )
    )
    s = out["streams"][0]
    rate = s.get("avg_frame_rate") if s.get("avg_frame_rate") not in (None, "0/0") else s.get("r_frame_rate")
    num, _, den = rate.partition("/")
    return {
        "rate": rate,
        "fps": round(float(num) / float(den or 1), 3),
        "frames": int(s["nb_read_packets"]),
        "width": int(s["width"]),
        "height": int(s["height"]),
    }


def normalise(src: str, dst: str, rate: str) -> None:
    """Height ANALYSIS_HEIGHT (even width from the aspect ratio), rate fps, yuv420p, lossless VP9 (WebM).

    This is a lossless format that the evaluator can open.
    """
    _ffmpeg(
        "-nostdin",
        "-v",
        "error",
        "-y",
        *_input(src),
        "-an",
        "-vf",
        f"fps={rate},scale=-2:{ANALYSIS_HEIGHT}",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libvpx-vp9",
        "-lossless",
        "1",
        "-row-mt",
        "1",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-f",
        "webm",
        dst,
    )


def install_runfiles_stub(stub: str) -> None:
    """A stub for the rules_python runfiles that utils/bazel.py of the evaluator imports.

    The gate passes config_dir, so nothing calls it. If something calls it, it returns None, and the evaluator's
    config lookup fails (fail closed).
    """
    d = os.path.join(stub, "python", "runfiles")
    os.makedirs(d, exist_ok=True)
    body = (
        "def Create(*args, **kwargs):\n    return None\n\n\n"
        "class Runfiles:\n    @staticmethod\n    def Create(*args, **kwargs):\n        return None\n"
    )
    init = "from . import runfiles\nfrom .runfiles import Create, Runfiles\n"
    for path, text in (
        (os.path.join(d, "runfiles.py"), body),
        (os.path.join(d, "__init__.py"), init),
        (os.path.join(stub, "python", "__init__.py"), ""),
    ):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


# Only the two checkers below name cosmos-evaluator's modules. The offline tests cannot check them, the checks after
# deployment do (docs/checks-after-deployment.md). A name that differs gives error: the video is degraded, never
# accepted. clip_id only names the result.
def _clip_id(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def hallucination_checker(config_dir: str):
    from checks.hallucination.processor import HallucinationProcessor

    proc = HallucinationProcessor(None, config_dir=config_dir)
    return lambda original, output: proc.process(_clip_id(output), original, output)


def plausibility_checker(config_dir: str):
    from checks.physical_plausibility.processor import PhysicalPlausibilityProcessor

    proc = PhysicalPlausibilityProcessor(None, config_dir=config_dir)
    return lambda output: proc.process(_clip_id(output), output)


def as_dict(result) -> dict:
    if hasattr(result, "model_dump"):
        return dict(result.model_dump())
    if isinstance(result, dict):
        return dict(result)
    if hasattr(result, "__dict__"):
        return dict(vars(result))
    raise TypeError(f"unexpected result type {type(result).__name__}")


def check_result(check: str, run, frames: int) -> dict | None:
    """The result of one check (a value of checks in the scores). run() returns the upstream result.

    A disabled check gives None (run is not called). The status is ok only with a finite SCORE_KEY value. The upstream
    scalar values stay, with passed / threshold renamed upstream_*.
    """
    if not ENABLED[check]:
        return None
    if check == "physical_plausibility" and frames < PLAUSIBILITY_MIN_FRAMES:
        return {"status": "skipped", "reason": f"{frames} frame(s), needs {PLAUSIBILITY_MIN_FRAMES}"}
    try:
        d = as_dict(run())
    except Exception as e:  # error: the video is never accept
        return {"status": "error", "error": _short(e)}
    key = SCORE_KEY[check]
    if not _finite(d.get(key)):
        return {"status": "error", "error": "no score"}
    out = {"status": "ok", key: float(d[key])}
    for k, v in d.items():
        name = {"passed": "upstream_passed", "threshold": "upstream_threshold"}.get(k, k)
        if (v is None or isinstance(v, (str, bool)) or _finite(v)) and name not in out:
            out[name] = v
    return out


def _once(build):
    """Call build() only the first time (a failure is kept, and the same exception is raised again). One model load."""
    box: dict = {}

    def get():
        if not box:
            try:
                box["value"] = build()
            except Exception as e:
                box["error"] = e
        if "error" in box:
            raise box["error"]
        return box["value"]

    return get


def wait_for_gpu(timeout_s: int = GPU_WAIT_S) -> None:
    """Wait until no GPU compute process remains (with a limit; after it, go on, and a load failure becomes error)."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return
        if r.returncode != 0 or not r.stdout.strip():
            return
        time.sleep(5)


def score_clip(a, gate: str, cid: str, made: list[tuple[str, str]], checkers: dict) -> None:
    """Score the outputs of one clip (made = [(clip_s3, preset)]) and write one scores file per video.

    The input video is normalised once per fps. A failure of one video is an error of that video, and the others go on.
    """
    work = os.path.join(gate, "work", cid)
    os.makedirs(work, exist_ok=True)
    originals: dict[str, str | Exception] = {}

    def original(rate: str) -> str:
        if rate not in originals:
            p = os.path.join(work, f"original-{len(originals)}.webm")
            try:
                normalise(os.path.join(a.inputs, f"{cid}.mp4"), p, rate)
                originals[rate] = p
            except Exception as e:
                originals[rate] = e
        if isinstance(originals[rate], Exception):
            raise originals[rate]
        return originals[rate]

    try:
        for clip_s3, preset in made:
            stem, video = f"{cid}_{preset}", output_path(a.outputs, preset, cid)
            # keep the result of integrity, which runs first
            kept = {k: v for k, v in read_scores(gate, cid, preset)[1]["checks"].items() if k not in EVALUATOR_CHECKS}
            doc = {
                "video": f"outputs/{preset}/{stem}.mp4",
                "original": clip_s3 if a.input == "clips" else f"{a.s3.rstrip('/')}/inputs/{cid}.mp4",
                "preset": preset,
                "clip_id": cid,
                "analysis": None,
                "checks": kept,
            }
            norm = os.path.join(work, f"{stem}.webm")
            mine = [c for c in active_checks(a.stage) if c in EVALUATOR_CHECKS]
            try:
                rate = probe(video)["rate"]
                normalise(video, norm, rate)
                info = probe(norm)
                doc["analysis"] = {
                    "frames": info["frames"],
                    "fps": info["fps"],
                    "width": info["width"],
                    "height": info["height"],
                    "format": ANALYSIS_FORMAT,
                }
            except Exception as e:
                doc["checks"].update({c: {"status": "error", "error": "normalise: " + _short(e)} for c in mine})
            else:
                runs = {
                    "hallucination": lambda: checkers["hallucination"]()(original(rate), norm),
                    "physical_plausibility": lambda: checkers["physical_plausibility"]()(norm),
                }
                for c in mine:
                    r = check_result(c, runs[c], info["frames"])
                    if r is not None:
                        doc["checks"][c] = r
            write_json(os.path.join(gate, "scores", preset, f"{stem}.json"), doc)
            print(f"{stem}: " + ", ".join(f"{c} {r['status']}" for c, r in doc["checks"].items()), flush=True)
            if os.path.exists(norm):
                os.remove(norm)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def cmd_score(a) -> int:
    gate = os.path.abspath(a.gate)
    install_runfiles_stub(os.path.join(gate, "stub"))
    # The stub first, so that it wins over a python.runfiles in the evaluator checkout
    sys.path[:0] = [os.path.join(gate, "stub"), os.path.join(gate, "evaluator")]
    config_dir = os.path.join(gate, "evaluator", "checks")
    checkers = {
        "hallucination": _once(lambda: hallucination_checker(config_dir)),
        "physical_plausibility": _once(lambda: (wait_for_gpu(), plausibility_checker(config_dir))[1]),
    }
    clips: dict[str, list[tuple[str, str]]] = {}
    for clip_s3, cid, preset in read_manifest(a.manifest):
        if os.path.isfile(output_path(a.outputs, preset, cid)):
            clips.setdefault(cid, []).append((clip_s3, preset))
    for cid, made in clips.items():
        score_clip(a, gate, cid, made, checkers)
    return 0


# --- attributes (evaluator venv, GPU) ------------------------------------------------------------------------
def attribute_prompt(attr: dict) -> str:
    return "\n".join(
        [
            attr["question"],
            *(f"{LETTERS[i]}. {o}" for i, o in enumerate(attr["options"])),
            "Answer with the letter of one option only.",
        ]
    )


def parse_choice(reply: str, options: list[str]) -> str | None:
    """The chosen option, only if exactly one option letter follows the reasoning (up to </think>).

    None if there is no letter, more than one, or a letter out of range.
    """
    found = set(re.findall(rf"\b([{LETTERS}])\b", str(reply).rpartition("</think>")[2]))
    if len(found) != 1:
        return None
    i = LETTERS.index(found.pop())
    return options[i] if i < len(options) else None


def sample_frames(video: str, work: str):
    """Up to VLM_MAX_FRAMES evenly spaced RGB frames from VLM_FPS (height ANALYSIS_HEIGHT) -> (frames, fps of the kept
    frames).

    Ubuntu's FFmpeg writes rawvideo, and numpy reads it.
    """
    import numpy as np

    info = probe(video)
    h = ANALYSIS_HEIGHT
    w = 2 * round(info["width"] * h / info["height"] / 2)
    raw = os.path.join(work, "frames.rgb")
    try:
        _ffmpeg(
            "-nostdin",
            "-v",
            "error",
            "-y",
            *_input(video),
            "-an",
            "-vf",
            f"fps={VLM_FPS},scale={w}:{h}",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            raw,
        )
        frames = np.fromfile(raw, dtype=np.uint8).reshape(-1, h, w, 3)
    finally:
        if os.path.exists(raw):
            os.remove(raw)
    n = len(frames)
    if n == 0:
        raise RuntimeError("ffmpeg returned no frames")
    if n <= VLM_MAX_FRAMES:
        return frames, float(VLM_FPS)
    idx = np.linspace(0, n - 1, VLM_MAX_FRAMES).round().astype(int)
    return frames[idx], VLM_FPS * (VLM_MAX_FRAMES - 1) / (n - 1)


# The boundary to transformers (Reason2 is Qwen3-VL): the offline tests cannot check it. Calls that differ give error,
# and the video is degraded. No trust_remote_code and no device_map (docs/design/video-quality-gate.md).
def reason2_answerer(revision: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0, name = time.monotonic(), pin(ATTRIBUTE_MODEL_PIN)
    processor = AutoProcessor.from_pretrained(name, revision=revision, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            name, revision=revision, local_files_only=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    print(f"reason2: loaded {name}@{revision} in {time.monotonic() - t0:.0f}s", flush=True)

    def ask(frames, fps: float, prompt: str) -> str:
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        meta = {"fps": fps, "total_num_frames": len(frames), "frames_indices": list(range(len(frames)))}
        inputs = processor(
            text=[text], videos=[frames], video_metadata=[meta], do_sample_frames=False, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=VLM_MAX_NEW_TOKENS, do_sample=False)
        print(f"reason2: peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        return processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]

    return ask


def video_replies(answerer, video: str, work: str, prompts: list[str]) -> tuple[list, int, float]:
    """The model's replies to the prompts about one video, on frames sampled once: (replies, frames, seconds without
    the model load). answerer() returns the model's ask (it loads only the first time)."""
    ask = answerer()  # the load time is not part of the seconds per video
    t0 = time.monotonic()
    frames, fps = sample_frames(video, work)
    return [ask(frames, fps, p) for p in prompts], len(frames), round(time.monotonic() - t0, 1)


def attribute_result(attr: dict, reply, frames: int, seconds: float) -> dict:
    """checks.attribute in the scores of one video, from the model's reply. A reply that is not one option letter is
    error (the video is never accept). The scores keep the option or the length of the reply, never its text."""
    expected = attr["expected"]
    choice = parse_choice(reply, attr["options"])
    if choice is None:
        return {"status": "error", "error": "unparsable", "expected": expected, "reply_chars": len(str(reply))}
    return {
        "status": "ok",
        "expected": expected,
        "answer": choice,
        "passed": choice == expected,
        "frames": frames,
        "seconds": seconds,
    }


def object_prompt(cls: str) -> str:
    return attribute_prompt({"question": OBJECT_QUESTION.format(cls.replace("_", " ")), "options": YES_NO})


def object_result(classes: list[str], replies: list) -> dict:
    """checks.objects: the classes asked and those answered no (missing). A reply that is not one yes/no letter
    makes the check error: then the sample is neither lost_object nor known to keep its objects."""
    answers = [parse_choice(r, YES_NO) for r in replies]
    if None in answers:
        return {"status": "error", "error": "unparsable", "asked": classes}
    return {"status": "ok", "asked": classes, "missing": [c for c, x in zip(classes, answers) if x == "no"]}


def verifier() -> dict:
    """checks.attribute's record of the verifier (pins.env): its family, and SAME_FAMILY when a captioner of the
    pipeline has it."""
    family = pin(ATTRIBUTE_FAMILY_PIN)
    same = family in pin(CAPTION_FAMILIES_PIN).split()
    return {"verifier_family": family, **({"verifier_warning": SAME_FAMILY} if same else {})}


def cmd_attributes(a) -> int:
    gate = os.path.abspath(a.gate)
    work = os.path.join(gate, "work", "attributes")
    who = verifier()
    if "verifier_warning" in who:
        print(
            f"attribute: the verifier is of the captioners' family ({who['verifier_family']}): {SAME_FAMILY}",
            flush=True,
        )
    answerer = _once(lambda: (wait_for_gpu(), reason2_answerer(a.revision))[1])
    attrs: dict[str, dict | None] = {}
    classes = keep_classes(a.keep_classes)
    os.makedirs(work, exist_ok=True)
    try:
        for _clip_s3, cid, preset in read_manifest(a.manifest):
            if preset not in attrs:  # a free prompt (PROMPT_TEXT) can ask for something else: no preset attribute
                attrs[preset] = None if a.free_prompt else preset_attribute(a.presets, preset)
            attr, video = attrs[preset], output_path(a.outputs, preset, cid)
            if (attr is None and not classes) or not os.path.isfile(video):
                continue
            prompts = [attribute_prompt(attr)] if attr else []
            try:
                replies, frames, seconds = video_replies(
                    answerer, video, work, prompts + [object_prompt(c) for c in classes]
                )
            except Exception as e:  # error: the video is never accept
                err = {"status": "error", "error": _short(e)}
                results = {
                    **({"attribute": {**err, "expected": attr["expected"]}} if attr else {}),
                    **({"objects": {**err, "asked": classes}} if classes else {}),
                }
            else:
                results = {
                    **({"attribute": attribute_result(attr, replies[0], frames, seconds)} if attr else {}),
                    **({"objects": object_result(classes, replies[len(prompts) :])} if classes else {}),
                }
            path, doc = read_scores(gate, cid, preset)  # add to the results of score
            doc["checks"].update({k: {**v, **who} for k, v in results.items()})
            write_json(path, doc)
            print(f"{cid}_{preset}: " + ", ".join(f"{k} {v['status']}" for k, v in results.items()), flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


# --- integrity (standard library and Ubuntu's FFmpeg, CPU): view_integrity -------------------------------------
def grey_frames(video: str, rate: str | None = None) -> list[bytes]:
    """The frames of a video as grey VI_WIDTH x VI_HEIGHT (rate: resample to that frame rate first)."""
    vf = (f"fps={rate}," if rate else "") + f"scale={VI_WIDTH}:{VI_HEIGHT}:flags=area,format=gray"
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    r = subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", *_input(video), "-an", "-vf", vf, "-f", "rawvideo", "-"],
        capture_output=True,
        env=env,
        timeout=VI_TIMEOUT_S,
    )
    if r.returncode != 0:
        tail = (r.stderr.decode(errors="replace").strip().splitlines() or [""])[-1]
        raise RuntimeError(f"ffmpeg exit {r.returncode}: {tail}")
    n = VI_WIDTH * VI_HEIGHT
    return [r.stdout[i : i + n] for i in range(0, len(r.stdout) - n + 1, n)]


def _corr(a, b) -> float | None:
    """Pearson correlation of two equal-length sequences (None if one of them is flat)."""
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sab = saa = sbb = 0.0
    for x, y in zip(a, b):
        dx, dy = x - ma, y - mb
        sab += dx * dy
        saa += dx * dx
        sbb += dy * dy
    return sab / math.sqrt(saa * sbb) if saa > 0 and sbb > 0 else None


def _std(f) -> tuple[float, float]:
    m = sum(f) / len(f)
    return m, math.sqrt(sum((x - m) ** 2 for x in f) / len(f))


def _inner(f: bytes, w: int, h: int):
    """(pixel, the 3x3 neighbourhood a..i row by row) of each inner pixel."""
    for y in range(1, h - 1):
        r0, r1, r2 = (y - 1) * w, y * w, (y + 1) * w
        for x in range(1, w - 1):
            yield (
                f[r0 + x - 1],
                f[r0 + x],
                f[r0 + x + 1],
                f[r1 + x - 1],
                f[r1 + x],
                f[r1 + x + 1],
                f[r2 + x - 1],
                f[r2 + x],
                f[r2 + x + 1],
            )


def edges(f: bytes, w: int = VI_WIDTH, h: int = VI_HEIGHT) -> list[int]:
    """The Sobel magnitude |gx| + |gy| of each inner pixel."""
    return [
        abs(c + 2 * f_ + i - a - 2 * d - g) + abs(g + 2 * h_ + i - a - 2 * b - c)
        for a, b, c, d, _e, f_, g, h_, i in _inner(f, w, h)
    ]


def hf_share(f: bytes, w: int = VI_WIDTH, h: int = VI_HEIGHT) -> float | None:
    """The share of the variance of the inner pixels that is above a 3x3 box blur (None for a flat frame)."""
    px, hf = [], 0.0
    for n in _inner(f, w, h):
        px.append(n[4])
        hf += (n[4] - sum(n) / 9) ** 2
    _m, s = _std(px)
    return hf / (s * s * len(px)) if s > 0 else None


def _picks(n: int, gap: int = 1) -> list[int]:
    """Up to VI_FRAMES evenly spaced frame indices that have a frame gap later (or [0] for fewer frames)."""
    if n <= gap:
        return [0] if n else []
    last = n - 1 - gap
    k = min(VI_FRAMES, last + 1)
    return sorted({round(j * last / max(k - 1, 1)) for j in range(k)})


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def view_stats(frames: list[bytes]) -> dict:
    """The measures of one view: blank (every frame flat) and its brightness, motion (the mean absolute difference to
    the next frame), temporal (the correlation with the frame VI_NOISE_STRIDE later, or the next one in a shorter
    view), hf (hf_share)."""
    picks = _picks(len(frames))
    stds = [_std(frames[i]) for i in picks]
    pairs = [(frames[i], frames[i + 1]) for i in picks if i + 1 < len(frames)]
    gap = VI_NOISE_STRIDE if len(frames) > VI_NOISE_STRIDE else 1
    later = [(frames[i], frames[i + gap]) for i in _picks(len(frames), gap) if i + gap < len(frames)]
    return {
        "blank": all(s < VI_FLAT_STD for _m, s in stds),
        "brightness": max((m for m, _s in stds), default=0.0),
        "motion": _mean(sum(abs(x - y) for x, y in zip(a, b)) / len(a) for a, b in pairs),
        "temporal": _mean(_corr(a, b) for a, b in later),
        "hf": _mean(hf_share(frames[i]) for i in picks),
    }


def structure(out: list[bytes], ref: list[bytes]) -> float | None:
    """The mean edge correlation of the output's frames with the input's frames of the same index."""
    picks = _picks(min(len(out), len(ref)))
    return _mean(_corr(edges(out[i]), edges(ref[i])) for i in picks)


def _noisy(m: dict, struct: float | None = None) -> bool:
    return (
        m["temporal"] is not None
        and m["temporal"] < VI_NOISE_TEMPORAL
        and m["hf"] is not None
        and m["hf"] > VI_NOISE_HF
        and (struct is None or struct < VI_NOISE_STRUCTURE)
    )


def broken_reason(out: dict, ref: dict | None, struct: float | None) -> str | None:
    """noise | black | blank | frozen when the view shows that fault and its input (if any) does not, else None.
    Noise first: a noise frame can be nearly flat at the analysis size, but it does not repeat from frame to frame."""
    if _noisy(out, struct) and not (ref and _noisy(ref)):
        return "noise"
    if out["blank"] and not (ref and ref["blank"]):
        return "black" if out["brightness"] < VI_BLACK_MEAN else "blank"
    if (
        out["motion"] is not None
        and out["motion"] < VI_FROZEN_MAD
        and (out["motion"] == 0 if ref is None else out["motion"] < VI_FROZEN_SHARE * (ref["motion"] or 0))
    ):
        return "frozen"
    return None


def parse_expect(s: str) -> dict:
    """'frames=29,fps=10,size=1280x720' -> {'frames': 29, 'fps': 10.0, 'width': 1280, 'height': 720}."""
    out: dict = {}
    for part in (p for p in (s or "").split(",") if p):
        k, _, v = part.partition("=")
        if k == "frames":
            out["frames"] = int(v)
        elif k == "fps":
            out["fps"] = float(v)
        elif k == "size":
            w, _, h = v.partition("x")
            out["width"], out["height"] = int(w), int(h)
        else:
            raise ValueError(f"--expect: unknown key {k!r} (frames, fps, size)")
    return out


def format_problems(info: dict, expect: dict) -> list[str]:
    """What differs from the request (frames, fps, size)."""
    out = []
    if "frames" in expect and info["frames"] != expect["frames"]:
        out.append(f"frames {info['frames']}, requested {expect['frames']}")
    if "fps" in expect and abs(info["fps"] - expect["fps"]) > 0.01:
        out.append(f"fps {info['fps']:g}, requested {expect['fps']:g}")
    if "width" in expect and (info["width"], info["height"]) != (expect["width"], expect["height"]):
        out.append(f"size {info['width']}x{info['height']}, requested {expect['width']}x{expect['height']}")
    return out


class InputError(RuntimeError):
    """The input view cannot be read: an error of the check (the run fails), not a broken output."""


def view_result(video: str, ref: str | None, expect: dict | None, refs: dict) -> dict:
    """view_integrity of one output view. expect None: the request is the input's frames, size and rate. refs caches
    the input's frames and measures for each (path, rate). An output that is missing or does not decode is broken; an
    input that does not decode raises InputError. FFmpeg or FFprobe that cannot start or times out raises (an error of
    the check, not a broken output)."""
    if not os.path.isfile(video):
        return {"class": "broken", "reason": "missing"}
    try:
        info = probe(video)
        frames = grey_frames(video)
    except (OSError, subprocess.SubprocessError):
        raise
    except Exception as e:  # a nonzero exit of FFmpeg or FFprobe, or no video stream
        return {"class": "broken", "reason": "decode: " + _short(e)}
    if not frames:
        return {"class": "broken", "reason": "no frames"}
    r = {k: info[k] for k in ("frames", "fps", "width", "height")}
    m, mref, struct = view_stats(frames), None, None
    if ref:
        key = (ref, info["rate"])
        if key not in refs:
            try:
                ref_frames = grey_frames(ref, info["rate"])
                if not ref_frames:
                    raise RuntimeError("no frames")
                refs[key] = (ref_frames, view_stats(ref_frames), None if expect is not None else probe(ref))
            except Exception as e:
                raise InputError(f"input {os.path.basename(ref)}: {_short(e)}") from None
        ref_frames, mref, ref_info = refs[key]
        struct = structure(frames, ref_frames)
        if expect is None:
            expect = {k: ref_info[k] for k in ("frames", "fps", "width", "height")}
    r.update(
        {k: None if m[k] is None else round(m[k], 4) for k in ("motion", "temporal", "hf")},
        structure=None if struct is None else round(struct, 4),
        format=format_problems(info, expect or {}),
    )
    reason = broken_reason(m, mref, struct)
    r["class"] = "broken" if reason else "ok"
    if reason:
        r["reason"] = reason
    return r


def integrity_result(views: dict[str, tuple[str, str | None]], expect: dict | None, refs: dict) -> dict:
    """checks.view_integrity of one sample: views = {name: (output video, input video or None)}. structure is the
    lowest of the views (None without an input)."""
    try:
        out = {v: view_result(video, ref, expect, refs) for v, (video, ref) in views.items()}
    except Exception as e:  # never accept, and an enforced error fails the run
        return {"status": "error", "error": _short(e)}
    structs = [x["structure"] for x in out.values() if _finite(x.get("structure"))]
    return {
        "status": "ok",
        "structure": min(structs) if structs else None,
        "analysis": dict(VI_ANALYSIS),
        "broken": [f"{v}: {x['reason']}" for v, x in out.items() if x["class"] == "broken"],
        "views": out,
    }


def _view_inputs(path: str) -> dict[str, str]:
    """ "view<TAB>camera" lines (ncore_plan.py views) -> {view: camera}."""
    with open(path, encoding="utf-8") as f:
        return dict(line.rstrip("\n").split("\t")[:2] for line in f if "\t" in line)


def cmd_integrity(a) -> int:
    gate = os.path.abspath(a.gate)
    views = [v for v in a.views.split(",") if v]
    cams = _view_inputs(a.view_inputs) if views else {}
    expect = parse_expect(a.expect) if a.expect else None
    if expect is None and a.stage not in ("transfer", "cosmos3-transfer"):
        expect = {}  # no known request: decode only (a prediction's length is the model's)
    refs: dict = {}
    for _clip_s3, cid, preset in read_manifest(a.manifest):
        stem = f"{cid}_{preset}"
        if not has_output(a.outputs, preset, cid, views):
            continue  # summary.json has the reason
        if views:
            pairs = {
                v: (
                    os.path.join(a.outputs, preset, f"{stem}_{v}.mp4"),
                    os.path.join(a.inputs, f"{cams[v]}.mp4") if v in cams else None,
                )
                for v in views
            }
            missing = [v for v in views if v not in cams]
            result = (
                {"status": "error", "error": f"no input for view(s) {', '.join(missing)} in --view-inputs"}
                if missing
                else integrity_result(pairs, expect, refs)
            )
        else:
            ref = os.path.join(a.inputs, f"{cid}.mp4")
            result = integrity_result({"video": (output_path(a.outputs, preset, cid), ref)}, expect, refs)
        path, doc = read_scores(gate, cid, preset)
        if views:
            doc["video"] = f"outputs/{preset}/{stem}_grid.mp4"
        doc["checks"]["view_integrity"] = result
        write_json(path, doc)
        print(
            f"{stem}: view_integrity {result['status']}"
            + (f", broken {'; '.join(result['broken'])}" if result.get("broken") else ""),
            flush=True,
        )
    return 0


# --- decide (standard library) -------------------------------------------------------------------------------
def _view_integrity(r: dict, failed: list[str], warnings: list[str]) -> str:
    """The status of an ok view_integrity result after its checks: each broken view fails the sample (always
    enforced), a frame count, size or rate that differs from the request warns, and a threshold applies to structure."""
    views = r.get("views")
    if not isinstance(views, dict) or not views or not all(isinstance(x, dict) for x in views.values()):
        return "error"
    for v, x in views.items():
        if x.get("class") == "broken":
            failed.append(f"view_integrity: broken ({v}: {x.get('reason') or '?'})")
        elif x.get("class") != "ok":
            return "error"
        warnings += [f"view_integrity: {v} {p}" for p in x.get("format") or [] if isinstance(p, str)]
    t = THRESHOLDS["view_integrity"]
    if t is not None and not (_finite(r.get("structure")) and passes("view_integrity", r["structure"], t)):
        failed.append("view_integrity: fail")
    return "ok"


def judge(
    checks: dict, stage: str = "transfer", attribute: bool = False
) -> tuple[str, list[str], list[str], list[str]]:
    """(verdict, failed, warnings, errors).

    A check with a threshold passes only when it is ok and passes (fail closed). A video that a check without a
    threshold could not score is degraded (never accept). An enabled check that is not in checks is added as missing.
    Checks that do not apply to the stage are ignored. attribute = also use the attribute check (ENFORCE_ATTRIBUTE
    enforces it). view_integrity is always enforced: a broken view rejects the sample. errors: the enforced checks
    whose result is error or missing (an evaluator error: the run fails).
    """
    failed, warnings, errors, unscored = [], [], [], False
    for c in active_checks(stage):
        r = checks.get(c) if isinstance(checks.get(c), dict) else None
        if r is None:
            r = checks[c] = {"status": "missing"}
        status = r.get("status") or "missing"
        if c == "view_integrity":
            if status == "ok":
                status = _view_integrity(r, failed, warnings)
            if status != "ok":
                failed.append(f"{c}: {status}")
                errors += [c] if status in ("error", "missing") else []
            continue
        if status == "ok" and not _finite(r.get(SCORE_KEY[c])):
            status = "error"
        t = THRESHOLDS[c]
        if status != "ok":
            if t is None:
                warnings.append(f"{c}: {status}")
                unscored = True
            else:
                failed.append(f"{c}: {status}")
                errors += [c] if status in ("error", "missing") else []
        elif t is not None:
            if not passes(c, r[SCORE_KEY[c]], t):
                failed.append(f"{c}: fail")
        elif r.get("upstream_passed") is False:
            warnings.append(f"{c}: below upstream default")
    if attribute:
        r = checks.get("attribute") if isinstance(checks.get("attribute"), dict) else None
        if r is None:
            r = checks["attribute"] = {"status": "missing"}
        status = r.get("status") or "missing"
        if status == "ok" and not isinstance(r.get("passed"), bool):
            status = "error"
        if status != "ok":
            problem = status
        else:
            problem = "" if r["passed"] else "fail"
        if problem:
            (failed if ENFORCE_ATTRIBUTE else warnings).append(f"attribute: {problem}")
        if status != "ok" and not ENFORCE_ATTRIBUTE:
            unscored = True
        errors += ["attribute"] if ENFORCE_ATTRIBUTE and status in ("error", "missing") else []
    return ("reject" if failed else "degraded" if unscored else "accept"), failed, warnings, errors


def sample_files(stem: str, views=()) -> list[str]:
    """The exact file names of one sample (a glob on stem a_P would also match another stem such as a_P_control_x_P).
    Multiview (views): each view and the grid (the grid last)."""
    if views:
        return [*(f"{stem}_{v}.mp4" for v in views), f"{stem}_grid.mp4"]
    return [
        f"{stem}.mp4",
        f"{stem}.json",
        f"{stem}.txt",
        *(f"{stem}_{kind}_{k}.mp4" for kind in ("control", "mask") for k in CONTROL_KEYS),
    ]


def odd_result(preset: dict, attribute) -> dict | None:
    """checks.odd of one sample: the preset's intended ODD, the values that the attribute's answer stands for when its
    odd_key names an ODD key (source attribute; the tags of generated clips are a later source), and match: True when
    every intended key was observed with its value, False when an observed key has another value, None when an
    intended key was not observed (no odd_key, or no answer). None for a preset without odd."""
    intended = preset.get("odd") if isinstance(preset.get("odd"), list) else None
    if not intended:
        return None
    attr = preset.get("attribute") if isinstance(preset.get("attribute"), dict) else {}
    observed, source = [], None
    answer = attribute.get("answer") if isinstance(attribute, dict) and attribute.get("status") == "ok" else None
    if attr.get("odd_key") and answer in attr.get("options", []):
        values = attr["odd_values"][answer] if isinstance(attr.get("odd_values"), dict) else [answer]
        observed, source = [f"{attr['odd_key']}={v}" for v in values], "attribute"
    keys = {t.partition("=")[0] for t in observed}
    seen = [t for t in intended if t.partition("=")[0] in keys]
    match = False if any(t not in observed for t in seen) else True if len(seen) == len(intended) else None
    return {"intended": intended, "observed": observed, "source": source, "match": match}


def variant_checks(doc: dict, preset: dict | None, classes: list[str]) -> list[str]:
    """The variant checks of one sample into its scores doc (advisory: no verdict changes): checks.odd for a preset
    with odd (None: a free prompt or multiview), and with KEEP_CLASSES checks.objects (missing without a result) and
    lost_object (true when a kept class is missing, false when every one is there, absent without an ok result).
    Returns the warnings."""
    warnings = []
    odd = odd_result(preset, doc["checks"].get("attribute")) if preset is not None else None
    if odd:
        doc["checks"]["odd"] = odd
        if odd["match"] is not True:
            warnings.append(
                "odd: "
                + (
                    "not observed"
                    if odd["match"] is None
                    else f"observed {' or '.join(odd['observed'])}, intended {', '.join(odd['intended'])}"
                )
            )
    doc.pop("lost_object", None)
    if classes:
        r = doc["checks"].get("objects")
        if not isinstance(r, dict):
            r = doc["checks"]["objects"] = {"status": "missing", "asked": classes}
        if r.get("status") == "ok" and isinstance(r.get("missing"), list):
            doc["lost_object"] = bool(r["missing"])
            warnings += [f"objects: lost {c}" for c in r["missing"]]
        else:
            warnings.append(f"objects: {r.get('status') or 'missing'}")
    return warnings


def decide_sample(
    gate: str,
    outputs: str,
    cid: str,
    preset: str,
    stage: str = "transfer",
    attribute: bool = False,
    views=(),
    preset_file: dict | None = None,
    classes: list[str] = (),
) -> tuple[str, bool, list[str]]:
    """Write the verdict of one sample to its scores file. For reject, move all its files to rejected/<preset>/.
    preset_file and classes: the variant checks (variant_checks).

    Returns (verdict, True if an enabled check (and the attribute check with attribute) is not ok, the enforced checks
    without a result).
    """
    stem = f"{cid}_{preset}"
    path, doc = read_scores(gate, cid, preset)  # without a scores file, every enabled check is missing
    verdict, failed, warnings, errors = judge(doc["checks"], stage, attribute)
    warnings += variant_checks(doc, preset_file, list(classes))
    doc.update(verdict=verdict, failed=failed, warnings=warnings)
    write_json(path, doc)  # write the verdict first (a stop during the move still shows reject)
    if verdict == "reject":
        dst = os.path.join(gate, "rejected", preset)
        os.makedirs(dst, exist_ok=True)
        names = sample_files(stem, views)
        for name in names:
            src = os.path.join(outputs, preset, name)
            if os.path.isfile(src):
                os.replace(src, os.path.join(dst, name))
        doc["video"] = f"rejected/{preset}/{names[-1] if views else names[0]}"
        write_json(path, doc)
    used = active_checks(stage) + (["attribute"] if attribute else [])
    return verdict, any(doc["checks"][c].get("status") != "ok" for c in used), errors


def cmd_decide(a) -> int:
    gate = a.gate
    counts = {"accept": 0, "reject": 0, "degraded": 0}
    gated = not_scored = with_attribute = 0
    unjudged: list[str] = []
    rows = read_manifest(a.manifest)
    views = [v for v in a.views.split(",") if v]
    # A free prompt (PROMPT_TEXT) can ask for something other than the preset's attribute: not checked
    attr = set() if a.free_prompt or views else {p for p in {r[2] for r in rows} if preset_attribute(a.presets, p)}
    # The variant checks, single view only (D14)
    files = {} if a.free_prompt or views else {p: preset_doc(a.presets, p) for p in {r[2] for r in rows}}
    classes = [] if views else keep_classes(a.keep_classes)
    active, states = active_checks(a.stage), check_states(a.stage)
    if active or attr:
        for _clip_s3, cid, preset in rows:
            if not has_output(a.outputs, preset, cid, views):
                continue  # summary.json has the reason
            verdict, unscored, errors = decide_sample(
                gate, a.outputs, cid, preset, a.stage, preset in attr, views, files.get(preset), classes
            )
            gated += 1
            counts[verdict] += 1
            not_scored += unscored
            with_attribute += preset in attr
            unjudged += [f"{cid}_{preset}: {c}" for c in errors]
    states["attribute"] = (
        "off: PROMPT_TEXT set"
        if a.free_prompt
        else "on"
        if with_attribute
        else "off: no gated video has a preset attribute"
    )
    if classes:  # the kept-object check ran on the gated samples
        states["objects"] = "on" if gated else "off: no gated video"
    try:
        with open(os.path.join(gate, "errors.txt"), encoding="utf-8") as f:
            errors = [line.strip() for line in f if line.strip()]
    except OSError:
        errors = []
    if not active and not attr:
        status = "off"
        reason = f"no check runs for {a.stage}: " + "; ".join(f"{c} {s}" for c, s in states.items())
    elif not gated:
        status, reason = "off", "no outputs"
    elif unjudged:
        # An enforced check without a result fails the run, as Cosmos Data Factory does for evaluator errors (D6)
        status = "failed"
        reason = f"{len(unjudged)} enforced check(s) without a result, e.g. {unjudged[0]}" + (
            f" ({errors[0]})" if errors else ""
        )
    elif errors or not_scored:
        status = "degraded"
        reason = errors[0] if errors else f"{not_scored} of {gated} video(s) not scored by every check"
    else:
        status, reason = "ok", ""
    write_json(
        os.path.join(gate, "status.json"),
        {
            "status": status,
            "reason": reason,
            "checks": states,
            "thresholds": dict(THRESHOLDS),
            "enforce_attribute": ENFORCE_ATTRIBUTE,
            "counts": counts,
            "analysis": {"height": ANALYSIS_HEIGHT, "format": ANALYSIS_FORMAT},
        },
    )
    print(
        f"{status}: accept {counts['accept']}, reject {counts['reject']}, degraded {counts['degraded']}"
        + (f" ({reason})" if reason else "")
    )
    return 0


# --- records (standard library): run.json holds per-run values only -------------------------------------------
def records(status: dict, s3: str, commit: str, attribute_revision: str = "") -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = [("param", "quality_gate_status", str(status.get("status") or "degraded"))]
    counts = status.get("counts")
    if not isinstance(counts, dict) or status.get("status") == "off":
        return out  # the gate did not run (summary.json has the reason)
    on = [c for c, v in (status.get("checks") or {}).items() if v == "on"]
    thresholds = status.get("thresholds")
    if "attribute" in on:  # no numeric threshold, only enforce or not
        thresholds = {
            **(thresholds if isinstance(thresholds, dict) else {}),
            "enforce_attribute": status.get("enforce_attribute") is True,
        }
    compact = {"separators": (",", ":"), "sort_keys": True}
    out += [
        ("param", "quality_checks", ",".join(on)),
        ("param", "quality_thresholds", json.dumps(thresholds, **compact)),
        ("param", "quality_counts", json.dumps(counts, **compact)),
        ("output", f"{s3.rstrip('/')}/scores/", "scores"),
    ]
    if counts.get("reject"):
        out.append(("output", f"{s3.rstrip('/')}/rejected/", "rejected"))
    if commit:
        out.append(("code", "cosmos-evaluator", "https://github.com/NVIDIA/cosmos-evaluator", commit))
    if "physical_plausibility" in on:
        # The revisions that the evaluator pins: unknown for an EVALUATOR_REF other than the default (empty, never "hf")
        pinned = bool(commit) and commit == pin(PINNED_EVALUATOR)
        p = {k: pin(v) for k, v in PLAUSIBILITY_PINS.items()} if pinned else {}
        out += [
            ("code", "vjepa2", "https://github.com/facebookresearch/vjepa2", p.get("vjepa2", "")),
            (
                "model",
                "nvidia/physical-plausibility-evaluator",
                p.get("classifier_revision", ""),
                "hf-pinned-by-cosmos-evaluator" if pinned else UNPINNED_SOURCE,
            ),
            (
                "model",
                "vjepa2_1_vitl_dist_vitG_384",
                f"sha256:{p['checkpoint_sha256']}" if pinned else "",
                "pinned-by-cosmos-evaluator" if pinned else UNPINNED_SOURCE,
            ),
        ]
    if ("attribute" in on or "objects" in on) and attribute_revision:  # the one model of both checks
        out.append(("model", pin(ATTRIBUTE_MODEL_PIN), attribute_revision, "hf"))
    return out


def cmd_records(a) -> int:
    status = _read_json(os.path.join(a.gate, "status.json"))
    for rec in records(status if isinstance(status, dict) else {}, a.s3, a.evaluator_commit, a.attribute_revision):
        print("\t".join(rec))
    return 0


# --- calibrate (standard library, desktop) ---------------------------------------------------------------------
LABEL_VIDEO = re.compile(r"^[A-Za-z0-9_-]{1,80}/(outputs|rejected)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.mp4$")


class LabelError(ValueError):
    pass


def read_labels(path: str) -> dict[str, tuple[str, str]]:
    """labels.csv (header video,label) -> {relative path of the scores file: (video, label)}.

    A video labelled twice (also once under outputs/ and once under rejected/) or a malformed line raises LabelError.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:  # also reads the BOM that spreadsheets add
        rows = list(csv.reader(f))
    if not rows or [c.strip() for c in rows[0]] != ["video", "label"]:
        raise LabelError("the first line must be the header video,label")
    out: dict[str, tuple[str, str]] = {}
    for n, row in enumerate(rows[1:], 2):
        if not any(c.strip() for c in row):
            continue
        if len(row) != 2:
            raise LabelError(f"line {n}: expected video,label")
        video, label = row[0].strip(), row[1].strip()
        if ".." in video or not LABEL_VIDEO.match(video):
            raise LabelError(f"line {n}: video must be <RUN_ID>/outputs|rejected/<preset>/<stem>.mp4, got {video!r}")
        if label not in ("accept", "reject"):
            raise LabelError(f"line {n}: label must be accept or reject, got {label!r}")
        run, _where, preset, name = video.split("/")
        key = f"{run}/scores/{preset}/{name[: -len('.mp4')]}.json"
        if key in out:
            raise LabelError(f"line {n}: {video} is labelled twice")
        out[key] = (video, label)
    return out


def usable_value(doc, check: str) -> float | None:
    """A value for the threshold: ok, finite, and scored with the normalisation of the gate.

    The normalisation is ANALYSIS_HEIGHT / ANALYSIS_FORMAT (view_integrity: its own VI_ANALYSIS).
    """
    if not isinstance(doc, dict):
        return None
    r = (doc.get("checks") or {}).get(check) or {}
    analysis = (r.get("analysis") if check == "view_integrity" else doc.get("analysis")) or {}
    if (
        analysis != VI_ANALYSIS
        if check == "view_integrity"
        else analysis.get("height") != ANALYSIS_HEIGHT or analysis.get("format") != ANALYSIS_FORMAT
    ):
        return None
    v = r.get(SCORE_KEY[check])
    return float(v) if r.get("status") == "ok" and _finite(v) else None


def calibrate(
    check: str, accepted: list[tuple[float, str]], rejected: list[tuple[float, str]], cap: float
) -> dict | None:
    """The strictest threshold (an observed value) that drops at most the cap share of accepted videos.

    None if there are too few videos.
    """
    if len(accepted) < MIN_PER_CLASS or len(rejected) < MIN_PER_CLASS:
        return None
    loss = math.floor(cap * len(accepted) + 1e-9)
    # Value number loss from the strict side: only accepted videos on the stricter side drop (an equal value passes)
    t = sorted((v for v, _ in accepted), reverse=check not in HIGHER_PASSES)[loss]
    return {
        "threshold": t,
        "lost": [p for v, p in accepted if not passes(check, v, t)],
        "caught": [p for v, p in rejected if not passes(check, v, t)],
    }


def attribute_agreement(labels: dict, docs: dict, cap: float) -> bool | None:
    """Agreement of the attribute check with the labels (D7): the videos that enforcing it would drop.

    Only if labelled videos have attribute results, it prints a candidate ENFORCE_ATTRIBUTE (True if at most the cap
    share of accepted videos drops). None if it cannot compute one.
    """
    by: dict[str, list[tuple[bool, str]]] = {"accept": [], "reject": []}
    for key, (video, label) in labels.items():
        doc = docs[key] if isinstance(docs[key], dict) else {}
        r = (doc.get("checks") or {}).get("attribute")
        if isinstance(r, dict) and r.get("status") == "ok" and isinstance(r.get("passed"), bool):
            by[label].append((r["passed"], video))
    if not by["accept"] and not by["reject"]:
        return None
    enforce = None
    if len(by["accept"]) < MIN_PER_CLASS or len(by["reject"]) < MIN_PER_CLASS:
        print(
            f"attribute: refused ({len(by['accept'])} accept / {len(by['reject'])} reject usable, "
            f"need {MIN_PER_CLASS} each)"
        )
    else:
        caught = [v for passed, v in by["reject"] if not passed]
        lost = [v for passed, v in by["accept"] if not passed]
        enforce = len(lost) <= math.floor(cap * len(by["accept"]) + 1e-9)
        print(
            f"attribute: enforcing it would catch {len(caught)} of {len(by['reject'])} rejected, lose {len(lost)} "
            f"of {len(by['accept'])} accepted (cap {cap})"
        )
        for p in caught:
            print(f"  caught {p}")
        for p in lost:
            print(f"  lost   {p}")
    print(f"ENFORCE_ATTRIBUTE = {enforce is True}")
    return enforce


def cmd_calibrate(a) -> int:
    if not 0 <= a.max_accept_loss < 1:
        print("ERROR: --max-accept-loss must be in [0, 1)", file=sys.stderr)
        return 2
    try:
        labels = read_labels(a.labels)
    except (OSError, LabelError) as e:
        print(f"ERROR: {a.labels}: {e}", file=sys.stderr)
        return 2
    docs = {key: _read_json(os.path.join(a.scores_root, key)) for key in labels}
    missing = sorted(video for key, (video, _l) in labels.items() if docs[key] is None)
    if missing:
        print(f"{len(missing)} labelled video(s) without a scores file, e.g. {missing[0]}")
    found = {c: None for c in CHECKS}
    for c in CHECKS:
        by = {"accept": [], "reject": []}
        for key, (video, label) in labels.items():
            v = usable_value(docs[key], c)
            if v is not None:
                by[label].append((v, video))
        res = calibrate(c, by["accept"], by["reject"], a.max_accept_loss)
        if res is None:
            print(
                f"{c}: refused ({len(by['accept'])} accept / {len(by['reject'])} reject usable, "
                f"need {MIN_PER_CLASS} each)"
            )
            continue
        found[c] = res["threshold"]
        op = ">=" if c in HIGHER_PASSES else "<="
        print(
            f"{c}: threshold {res['threshold']!r} (passes when {SCORE_KEY[c]} {op} threshold): catches "
            f"{len(res['caught'])} of {len(by['reject'])} rejected, loses {len(res['lost'])} of "
            f"{len(by['accept'])} accepted (cap {a.max_accept_loss})"
        )
        for p in res["caught"]:
            print(f"  caught {p}")
        for p in res["lost"]:
            print(f"  lost   {p}")
    enforce = attribute_agreement(labels, docs, a.max_accept_loss)
    print("THRESHOLDS = {" + ", ".join(f'"{c}": {found[c]!r}' for c in CHECKS) + "}")
    return 0 if any(v is not None for v in found.values()) or enforce is not None else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("score")
    for k in ("--gate", "--manifest", "--s3", "--inputs", "--outputs"):
        p.add_argument(k, required=True)
    p.add_argument("--input", required=True, choices=["clips", "ncore"])
    p.add_argument("--stage", default="transfer", choices=STAGES)
    p.set_defaults(fn=cmd_score)
    p = sp.add_parser("attributes")
    for k in ("--gate", "--manifest", "--presets", "--outputs", "--revision"):
        p.add_argument(k, required=True)
    p.add_argument("--free-prompt", action="store_true", help="PROMPT_TEXT was set: no preset attribute")
    p.add_argument("--keep-classes", default="", help="KEEP_CLASSES: a yes/no question per class (checks.objects)")
    p.set_defaults(fn=cmd_attributes)
    p = sp.add_parser("decide")
    for k in ("--gate", "--manifest", "--outputs"):
        p.add_argument(k, required=True)
    p.add_argument("--presets", default="", help="the preset files (their attribute)")
    p.add_argument("--free-prompt", action="store_true", help="PROMPT_TEXT was set: no attribute check")
    p.add_argument("--stage", default="transfer", choices=STAGES)
    p.add_argument("--views", default="", help="multiview: the views (outputs <stem>_<view>.mp4 and <stem>_grid.mp4)")
    p.add_argument("--keep-classes", default="", help="KEEP_CLASSES: lost_object from checks.objects")
    p.set_defaults(fn=cmd_decide)
    p = sp.add_parser("integrity")
    for k in ("--gate", "--manifest", "--inputs", "--outputs"):
        p.add_argument(k, required=True)
    p.add_argument("--stage", default="transfer", choices=STAGES)
    p.add_argument("--views", default="", help="multiview: the views (outputs <stem>_<view>.mp4)")
    p.add_argument(
        "--view-inputs", default="", help='multiview: "view<TAB>camera" lines; the input is <inputs>/<camera>.mp4'
    )
    p.add_argument(
        "--expect",
        default="",
        help="the request: frames=N,fps=F,size=WxH (default: the input's, single view Transfer; none for a prediction)",
    )
    p.set_defaults(fn=cmd_integrity)
    p = sp.add_parser("records")
    for k in ("--gate", "--s3"):
        p.add_argument(k, required=True)
    p.add_argument("--evaluator-commit", default="")
    p.add_argument("--attribute-revision", default="")
    p.set_defaults(fn=cmd_records)
    p = sp.add_parser("calibrate")
    for k in ("--labels", "--scores-root"):
        p.add_argument(k, required=True)
    p.add_argument("--max-accept-loss", type=float, default=MAX_ACCEPT_LOSS)
    p.set_defaults(fn=cmd_calibrate)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
