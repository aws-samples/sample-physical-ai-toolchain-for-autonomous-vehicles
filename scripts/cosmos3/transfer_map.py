#!/usr/bin/env python3
"""transfer_map.py: the Cosmos 3 transfer of Stage 5 (launch cosmos3-transfer, MODE=transfer).

It holds the one table that maps a Cosmos (Transfer 2.5) preset to a Cosmos 3 (Nano) transfer request. It also makes
the requests, the texts for the pre-check, the billing guard, the face-blur list, the output collection and
summary.json. Standard library only. See docs/design/cosmos3.md D4.

The callers are run_cosmos3.sh (GPU side) and bin/run-gpu.sh (operator side, before the launch):

  transfer_map.py check --dir DIR --presets a,b --input clips|ncore --ncore-control preset|lidar|both
                        [--prompt-text-file F] [--seed S] [--guidance G] [--num-steps K]
                                                      Whether the presets map to Cosmos 3 (if not, the reason and
                                                      exit code 1)
  transfer_map.py presets LIST                        Normalises PRESET ('a, b,a' → a,b; empty = default)
  transfer_map.py frames --seconds S --fps F          The frames and chunks of the window ("FRAMES CHUNKS")
  transfer_map.py resample --src MP4 --out MP4        A CLIPS input: its first 20 s at NCORE_FPS (ffmpeg), so that it
                                                      has the frames that the budget counts
  transfer_map.py window --inputs DIR --clip-ids a,b --out JSON
                                                      The input video shapes and the windows to generate (up to the
                                                      first 20 s). Prints the largest chunk count
  transfer_map.py budget --samples N --chunks C --ncore 0|1 --ncore-out 0|1
                                                      "GEN_MIN GUARD_MIN UPLOAD_MIN" (generation cap, billing guard,
                                                      upload; minutes)
  transfer_map.py texts --dir DIR --presets a,b --out JSON [--prompt-text-file F]
                                                      The texts for the text pre-check (the same strings as the
                                                      requests: the prompt and the negative prompt)
  transfer_map.py requests --manifest TSV --dir DIR --inputs DIR --shapes JSON --text-pass JSON --ncore-control C
                           --out JSONL [--prompt-text-file F] [--seed S] [--guidance G] [--num-steps K]
                                                      The requests (one line per sample), only for the presets whose
                                                      prompt and negative prompt passed the pre-check. Prints the count
  transfer_map.py videos --interface JSON --gen DIR --manifest TSV --blurred DIR --out TSV
                                                      The list for the runner's face blur (guardrail_pass.py --videos)
  transfer_map.py collect --manifest TSV --blurred DIR --blur-pass JSON --outputs DIR --out JSON
                                                      Moves only the blurred videos to
                                                      outputs/<preset>/<clip_id>_<preset>.mp4 and records their shape
  transfer_map.py summary --run-id R --s3 URI --manifest TSV --outputs DIR --collect JSON --text-pass JSON
                          --blur-pass JSON --shapes JSON --gate DIR --coverage C --upload-ok 0|1 --out JSON
                                                      summary.json (the Transfer shape, plus the guardrail, ok and
                                                      output fields that ncore_from_mp4.py reads). Prints
                                                      "<succeeded> <total>"

What the design read at the pinned commit (COSMOS_FRAMEWORK_REF in pins/pins.toml; the table of design D4):
  - Request: model_mode video2video with a control hint (edge / blur / depth / seg / wsm) takes the transfer path
    (_generate_transfer_batch in inference/inference.py). The framework makes edge and blur from the vision_path
    video. depth, seg and wsm need a control video in control_path (inference/transfer.py
    load_transfer_control_frames).
  - Two guidances: guidance (the text CFG, 0 to 7) and control_guidance (the control CFG, 0 to 10). The hint weights
    are divided so that they add up to 1 (build_transfer_batch; no effect with one control).
  - Length: the output has the frame count of the input video (up to max_frames). The framework generates
    num_video_frames_per_chunk frames at a time, and each chunk takes the last num_conditional_frames of the chunk
    before as its condition (generate_transfer_sample). The chunking is upstream's; the runner does not join chunks.
  - Guardrails: the runner's own steps for the dedicated transfer path (how the framework's guardrails apply to that
    path: docs/inference_transfer.md of cosmos-framework). The runner checks every text before generation
    (raise_on_error=True), and after generation it blurs faces in every video with the framework's video guardrail
    (guardrail_pass.py). The coverage is text+face_blur (run.json guardrail_coverage).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE), os.path.join(os.path.dirname(_HERE), "transfer_ncore")]  # as in scripts/
from plan import PlanError, _read_json, _write_json, load_interface, own_file, read_manifest  # noqa: E402
from transfer_spec import PresetError, load_preset  # noqa: E402
from wsm_controls import probe  # noqa: E402
from ncore_plan import SV_FPS  # noqa: E402

MODE = "transfer"
# as Cosmos (Transfer 2.5): run_transfer.sh, stages.py
DEFAULT_PRESET = "real2real_snow"
NAME_RE = re.compile(r"^[a-z0-9_]{1,64}$")
# Per-instance caps (a copy of stacks/sfn_runner/stages.py COSMOS3_XFER_MAX_SAMPLES).
MAX_PRESETS, MAX_SAMPLES = 4, 4
# The Transfer 2.5 window and single-view fps: both models get the same frames, a camera under 30 fps repeats no
# frame, and the NCORE_OUT=1 write-back check passes. run_cosmos3.sh XFER_NCORE_FPS copies it (a test checks).
MAX_SECONDS, NCORE_FPS = 20, SV_FPS
# Upstream transfer spec values at the pinned commit.
RESOLUTION, ASPECT_RATIO = "720", "16,9"
CHUNK_FRAMES, CONDITIONAL_FRAMES = 121, 1  # 121 = 4k + 1; the last frame conditions the next chunk
NUM_STEPS, SHIFT, GUIDANCE = 50, 10.0, 3
# One control: upstream's tuned default (inference/args.py _TRANSFER_DEFAULTS). More: specs/multi_control.json.
CONTROL_GUIDANCE = {"edge": 1.5, "blur": 1.5, "depth": 1.5, "seg": 2.0}
MULTI_CONTROL_GUIDANCE = 1.5
# inference/args.py PresetEdgeThreshold / PresetBlurStrength
EDGE_THRESHOLDS = ("very_low", "low", "medium", "high", "very_high")
BLUR_STRENGTHS = ("none", "very_low", "low", "medium", "high", "very_high")
# DERIVED: the framework makes these from the input video
HINTS = {"edge": "edge", "vis": "blur", "depth": "depth", "seg": "seg"}
DERIVED = ("edge", "blur")
# Refused, so that no key is dropped silently.
REFUSED_KEYS = {
    "sigma_max": "the EDM sigma of Cosmos (Transfer 2.5); Cosmos 3's sampler takes shift",
    "resolution": f"the Cosmos 3 run is {RESOLUTION}p",
    "max_frames": "the runner sets the window (NCORE_SECONDS, at most 20 s)",
    "num_conditional_frames": f"the runner sets Cosmos 3's chunking ({CONDITIONAL_FRAMES} frame)",
    "num_video_frames_per_chunk": f"the runner sets Cosmos 3's chunking ({CHUNK_FRAMES} frames)",
}
REFUSED_CONTROL_FIELDS = {"control_prompt": "the SAM2 prompt of Cosmos (Transfer 2.5) for its own segmentation"}
NCORE_CONTROLS = ("preset", "lidar", "both")
# text-pass.json keys: <preset> = the prompt, <preset>/negative_prompt = the negative prompt.
NEGATIVE_SUFFIX = "/negative_prompt"
# Billing-guard estimates (docs/design/cosmos3.md). Setup = token, input and model downloads, uv sync. Load = text
# pre-check and model load. One chunk = CHUNK_FRAMES generated frames.
SETUP_MIN, NCORE_PREP_MIN, LOAD_MIN, CHUNK_MIN, BLUR_MIN, UPLOAD_MIN = 60, 20, 15, 10, 5, 10
# as scripts/transfer_ncore/ncore_plan.py NCORE_OUT_MIN_PER_VIDEO
NCORE_OUT_MIN = 5
# the camera field of guardrail_pass.py --videos (one view per sample)
VIEW = "view"


def normalize_presets(value: str) -> list[str]:
    out = []
    for p in (value or "").split(","):
        p = p.strip()
        if p and p not in out:
            if not NAME_RE.match(p):
                raise PlanError(f"invalid preset name {p!r}")
            out.append(p)
    out = out or [DEFAULT_PRESET]
    if len(out) > MAX_PRESETS:
        raise PlanError(f"{len(out)} presets (at most {MAX_PRESETS} on one instance)")
    return out


def _preset(presets_dir: str, name: str) -> dict:
    try:
        return load_preset(os.path.join(presets_dir, f"{name}.json"))
    except PresetError as e:
        raise PlanError(str(e)) from e


def _int(v, lo: int, hi: int, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise PlanError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


def controls(preset: dict, ncore_control: str = "preset", lidar: str | None = None) -> dict:
    """The controls of a Cosmos (Transfer 2.5) preset -> Cosmos 3 hints {hint: {weight, …}}. NCORE_CONTROL works as
    in Cosmos (Transfer 2.5) (scripts/transfer_spec.py add_controls): lidar = the LiDAR depth is the only control;
    both = the LiDAR depth is added to the preset's controls (the preset's depth becomes the LiDAR video). A control
    that does not map is refused (PlanError)."""
    if ncore_control not in NCORE_CONTROLS:
        raise PlanError(f"NCORE_CONTROL={ncore_control!r}: expected preset, lidar or both")
    if ncore_control != "preset" and not lidar:
        raise PlanError(f"NCORE_CONTROL={ncore_control} needs INPUT=ncore (the sequence's LiDAR depth)")
    name = preset.get("name", "?")
    bad = sorted(set(preset) & set(REFUSED_KEYS))
    if bad:
        raise PlanError(f"preset {name}: {', '.join(f'{k} ({REFUSED_KEYS[k]})' for k in bad)}: no Cosmos 3 mapping")
    src = {k: preset[k] for k in HINTS if k in preset}
    hints: dict[str, dict] = {}
    for key, c in src.items():
        hint = HINTS[key]
        bad = sorted(set(c) & set(REFUSED_CONTROL_FIELDS))
        if bad:
            raise PlanError(f"preset {name}: {key}.{bad[0]} ({REFUSED_CONTROL_FIELDS[bad[0]]}): no Cosmos 3 mapping")
        out = {"weight": float(c.get("control_weight", 1.0))}
        if "preset_edge_threshold" in c:
            if c["preset_edge_threshold"] not in EDGE_THRESHOLDS:
                raise PlanError(
                    f"preset {name}: edge.preset_edge_threshold {c['preset_edge_threshold']!r} "
                    f"(Cosmos 3: {', '.join(EDGE_THRESHOLDS)})"
                )
            out["preset_edge_threshold"] = c["preset_edge_threshold"]
        if "preset_blur_strength" in c:
            if c["preset_blur_strength"] not in BLUR_STRENGTHS:
                raise PlanError(
                    f"preset {name}: vis.preset_blur_strength {c['preset_blur_strength']!r} "
                    f"(Cosmos 3: {', '.join(BLUR_STRENGTHS)})"
                )
            out["preset_blur_strength"] = c["preset_blur_strength"]
        hints[hint] = out
    if ncore_control != "preset":  # weight as Transfer 2.5: the preset's depth, else the first control
        first = src.get("depth") or (next(iter(src.values())) if src else {})
        depth = {"weight": float(first.get("control_weight", 1.0)), "control_path": lidar}
        hints = {"depth": depth} if ncore_control == "lidar" else {**hints, "depth": depth}
    for hint in hints:
        if hint not in DERIVED and not hints[hint].get("control_path"):
            what = (
                "with INPUT=ncore, NCORE_CONTROL=lidar or both gives the sequence's LiDAR depth"
                if hint == "depth"
                else "no segmentation video is made here"
            )
            raise PlanError(
                f"preset {name}: {hint} needs a control video; this stage makes edge and blur only ({what}): "
                "use `launch transfer`, Cosmos (Transfer 2.5), for it"
            )
    if not hints or sum(h["weight"] for h in hints.values()) <= 0:
        raise PlanError(f"preset {name}: the control weights add up to 0 (Cosmos 3 divides them by their sum)")
    return hints


def frames(seconds: int, fps: float) -> tuple[int, int]:
    """(frames of the window, chunks), counted as upstream counts chunks (inference/transfer.py _get_num_chunks)."""
    if not 1 <= seconds <= MAX_SECONDS:
        raise PlanError(f"{seconds} s: Cosmos 3 runs windows of 1-{MAX_SECONDS} s (NCORE_SECONDS)")
    n = int(round(seconds * fps))
    return n, chunks(n)


def chunks(n: int) -> int:
    if n <= CHUNK_FRAMES:
        return 1
    stride = CHUNK_FRAMES - CONDITIONAL_FRAMES
    return 1 + math.ceil((n - CHUNK_FRAMES) / stride)


def resample(src: str, out: str) -> None:
    """Writes the first MAX_SECONDS of a CLIPS input at NCORE_FPS, the rate of the NCore input (ncore_to_mp4.py). The
    billing guard counts the chunks of a 20 s window at NCORE_FPS, so a 30 fps clip as it is would need more chunks
    than the guard allows."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    r = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            src,
            "-t",
            str(MAX_SECONDS),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            f"fps={NCORE_FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            out,
        ],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if r.returncode != 0:
        raise PlanError(f"ffmpeg exit {r.returncode}: {(r.stderr.strip().splitlines() or [''])[-1]}")


def window(inputs: str, clip_ids: list[str]) -> dict:
    """{clip_id: {"fps", "frames", "chunks", "width", "height"}}: the input video shape and the window to generate (up
    to the first MAX_SECONDS; max_frames of the request). Every input is at NCORE_FPS (resample, ncore_to_mp4.py):
    the billing guard counts the chunks at that rate."""
    out = {}
    for cid in clip_ids:
        try:
            s = probe(os.path.join(inputs, f"{cid}.mp4"))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            raise PlanError(f"ffprobe inputs/{cid}.mp4: {type(e).__name__}") from e
        if s["frames"] < 1 or s["fps"] < 1:
            raise PlanError(f"inputs/{cid}.mp4: {s['frames']} frame(s) at {s['fps']} fps")
        if abs(s["fps"] - NCORE_FPS) > 0.01:
            raise PlanError(f"inputs/{cid}.mp4 is at {s['fps']} fps: the billing guard counts {NCORE_FPS} fps")
        n = min(s["frames"], int(round(MAX_SECONDS * s["fps"])))
        out[cid] = {
            "fps": s["fps"],
            "frames": n,
            "chunks": chunks(n),
            "width": s["width"],
            "height": s["height"],
            **({"source_frames": s["frames"]} if n != s["frames"] else {}),
        }
    return out


def budget(samples: int, chunk_count: int, ncore: bool, ncore_out: bool) -> tuple[int, int, int]:
    """(GEN_MIN, GUARD_MIN, UPLOAD_MIN). ud_guard_min / wait_min of stages.py STAGES["cosmos3-transfer"] are the
    values at the cap (MAX_SAMPLES, 20 s, NCore, NCORE_OUT=1) + 10 / + 20."""
    if not 1 <= samples <= MAX_SAMPLES:
        raise PlanError(f"{samples} sample(s) (clips x presets): 1 to {MAX_SAMPLES} on one instance")
    if not 1 <= chunk_count <= chunks(MAX_SECONDS * NCORE_FPS):
        raise PlanError(f"{chunk_count} chunk(s): over the {MAX_SECONDS} s window")
    gen = LOAD_MIN + CHUNK_MIN * chunk_count * samples
    guard = (
        SETUP_MIN
        + (NCORE_PREP_MIN if ncore else 0)
        + gen
        + BLUR_MIN * samples
        + (NCORE_OUT_MIN * samples if ncore_out else 0)
        + UPLOAD_MIN
    )
    return gen, guard, UPLOAD_MIN


def _prompt_text(path: str | None) -> str | None:
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise PlanError("PROMPT_TEXT is empty")
    return text


def texts(presets_dir: str, presets: list[str], prompt_text: str | None = None) -> dict[str, str]:
    """{key: text}: the same prompts as the requests (PROMPT_TEXT for every preset if it is set) and the negative
    prompts."""
    out = {}
    for name in presets:
        p = _preset(presets_dir, name)
        out[name] = prompt_text if prompt_text is not None else p["prompt"].strip()
        if p.get("negative_prompt", "").strip():
            out[name + NEGATIVE_SUFFIX] = p["negative_prompt"].strip()
    return out


def _passed(text_pass: dict, presets_dir: str, name: str) -> bool:
    """True if the prompt and the negative prompt (if any) both passed the pre-check. A missing or unreadable verdict
    is not pass."""
    keys = [name] + ([name + NEGATIVE_SUFFIX] if _preset(presets_dir, name).get("negative_prompt", "").strip() else [])
    return all(text_pass.get(k) == "pass" for k in keys)


def request(
    preset: dict,
    name: str,
    video: str,
    fps: int,
    n_frames: int,
    ncore_control: str = "preset",
    lidar: str | None = None,
    prompt_text: str | None = None,
    seed: int | None = None,
    guidance: int | None = None,
    num_steps: int | None = None,
) -> dict:
    """One sample's request (the shape of the transfer specs at the pinned commit; no guardrail key). The preset keys
    map as follows: prompt -> prompt (PROMPT_TEXT replaces it), negative_prompt -> negative_prompt (if missing, the
    request has none and NVIDIA's default applies), guidance -> guidance, seed -> seed, num_steps -> num_steps,
    control_weight of edge / vis / depth -> the hint weight, preset_edge_threshold / preset_blur_strength -> the same
    names. controls() and REFUSED_KEYS refuse every other key."""
    if not 1 <= n_frames <= MAX_SECONDS * max(fps, 1) + 1:
        raise PlanError(f"{n_frames} frame(s) at {fps} fps: over the {MAX_SECONDS} s window")
    hints = controls(preset, ncore_control, lidar)
    g = guidance if guidance is not None else preset.get("guidance", GUIDANCE)
    req = {
        "name": name,
        "model_mode": "video2video",
        "prompt": prompt_text if prompt_text is not None else preset["prompt"].strip(),
        "vision_path": video,
        "resolution": RESOLUTION,
        "aspect_ratio": ASPECT_RATIO,
        "fps": int(fps),
        "num_frames": CHUNK_FRAMES,
        "max_frames": int(n_frames),
        "num_video_frames_per_chunk": CHUNK_FRAMES,
        "num_conditional_frames": CONDITIONAL_FRAMES,
        "num_first_chunk_conditional_frames": 0,
        "share_vision_temporal_positions": True,
        "negative_metadata_mode": "none",
        "negative_prompt_keep_metadata": False,
        "emphasize_control_in_prompt": False,
        "guidance": float(_int(g, 0, 7, "guidance")),
        "control_guidance": CONTROL_GUIDANCE[next(iter(hints))] if len(hints) == 1 else MULTI_CONTROL_GUIDANCE,
        "shift": SHIFT,
        "num_steps": _int(
            num_steps if num_steps is not None else preset.get("num_steps", NUM_STEPS), 1, 200, "num_steps"
        ),
    }
    s = seed if seed is not None else preset.get("seed")
    if s is not None:
        req["seed"] = _int(s, 0, 2**32 - 1, "seed")
    if preset.get("negative_prompt", "").strip():
        req["negative_prompt"] = preset["negative_prompt"].strip()
    req.update(hints)
    return req


def build_requests(
    rows,
    presets_dir: str,
    inputs: str,
    shapes: dict,
    text_pass: dict,
    ncore_control: str = "preset",
    prompt_text: str | None = None,
    seed: int | None = None,
    guidance: int | None = None,
    num_steps: int | None = None,
) -> list[dict]:
    """One request per sample (shapes = {clip_id: {"fps", "frames"}}: the input shape and the window). Only the
    presets that passed the pre-check."""
    out = []
    for _clip_s3, cid, name in rows:
        if not _passed(text_pass, presets_dir, name):
            continue
        lidar = os.path.join(inputs, f"{cid}.lidar.mp4") if ncore_control != "preset" else None
        s = shapes[cid]
        out.append(
            request(
                _preset(presets_dir, name),
                f"{cid}_{name}",
                os.path.join(inputs, f"{cid}.mp4"),
                round(s["fps"]),
                s["frames"],
                ncore_control,
                lidar,
                prompt_text,
                seed,
                guidance,
                num_steps,
            )
        )
    return out


def videos(iface: dict, gen: str, rows, blurred: str) -> list[tuple[str, str, str, str]]:
    """The face-blur list (name, view, generated video, video to write), only for the samples with a generated
    video."""
    out = []
    for _clip_s3, cid, preset in rows:
        name = f"{cid}_{preset}"
        src = os.path.join(gen, iface["video"].format(name=name))
        if os.path.isfile(src):
            out.append((name, VIEW, src, os.path.join(blurred, f"{name}.mp4")))
    return out


def collect(rows, blurred: str, blur_pass: dict, outputs: str) -> dict:
    """Moves only the videos of the samples whose blur passed to outputs/<preset>/<clip_id>_<preset>.mp4 (no link), and
    returns their ffprobe shapes. An unblurred generated video stays on the instance."""
    out = {}
    for _clip_s3, cid, preset in rows:
        name = f"{cid}_{preset}"
        src = os.path.join(blurred, f"{name}.mp4")
        if blur_pass.get(name) != "pass" or not own_file(blurred, src):
            continue
        dst = os.path.join(outputs, preset, f"{name}.mp4")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        try:
            out[name] = probe(dst)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            out[name] = {"probe_error": f"{type(e).__name__}: {e}"[:200]}
    return out


def aligned(shape: dict, want: dict) -> bool:
    """True if the output has the frame count and fps of the input window. The NCORE_OUT=1 write-back needs this: one
    frame for each frame of timeline.json."""
    return (
        shape.get("frames") == want.get("frames")
        and abs(float(shape.get("fps") or 0) - float(want.get("fps") or -1)) < 0.01
    )


def summary(a) -> dict:
    rows = read_manifest(a.manifest)
    shapes, want = _read_json(a.collect) or {}, _read_json(a.shapes) or {}
    text_pass, blur_pass = _read_json(a.text_pass) or {}, _read_json(a.blur_pass) or {}
    gate = _read_json(os.path.join(a.gate, "status.json")) or {"status": "degraded", "reason": "no status.json"}
    s3 = a.s3.rstrip("/")
    samples = []
    for clip_s3, cid, preset in rows:
        name = f"{cid}_{preset}"
        where = "rejected" if os.path.isfile(os.path.join(a.gate, "rejected", preset, f"{name}.mp4")) else "outputs"
        made = (
            (where == "rejected" or os.path.isfile(os.path.join(a.outputs, preset, f"{name}.mp4")))
            and name in shapes
            and "probe_error" not in shapes[name]
        )
        verdict, blur = text_pass.get(preset, "not checked"), blur_pass.get(name, "not run")
        neg = text_pass.get(preset + NEGATIVE_SUFFIX)
        text_ok = verdict == "pass" and neg in (None, "pass")
        guard = (
            "passed"
            if text_ok and blur == "pass"
            else ("blocked" if "blocked" in (verdict, neg, blur) else "not_verified")
        )
        s = {
            "clip": clip_s3,
            "clip_id": cid,
            "preset": preset,
            "output": f"{s3}/{where}/{preset}/{name}.mp4",
            "text_pass": verdict,
            "face_blur": blur,
            "guardrail": guard,
            "ok": guard == "passed" and made and a.upload_ok == "1",
        }
        if neg is not None:
            s["negative_prompt_pass"] = neg
        if made:
            s.update(shapes[name])
            s["aligned"] = aligned(shapes[name], want.get(cid, {}))
        scores = _read_json(os.path.join(a.gate, "scores", preset, f"{name}.json")) or {}
        if scores.get("verdict"):
            s["verdict"] = scores["verdict"]
        samples.append(s)
    ok = sum(1 for s in samples if s["ok"])
    return {
        "run_id": a.run_id,
        "mode": MODE,
        "model": "nvidia/Cosmos3-Nano",
        "ok": ok,
        "total": len(samples),
        "presets": list(dict.fromkeys(r[2] for r in rows)),
        "samples": samples,
        "window": {k: want[k] for k in sorted(want)},
        "guardrails": {
            "text_pass": text_pass,
            "face_blur": blur_pass,
            "coverage": a.coverage,
            "text_guardrail_by": "runner",
            "video_guardrail_by": "runner",
            "framework_guardrail_calls": "none on the transfer path",
        },
        "quality_gate": gate,
        "upload_ok": a.upload_ok == "1",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    for k in ("--dir", "--presets", "--input", "--ncore-control"):
        c.add_argument(k, required=True)
    sub.add_parser("presets").add_argument("value", nargs="?", default="")
    f = sub.add_parser("frames")
    f.add_argument("--seconds", type=int, required=True)
    f.add_argument("--fps", type=float, required=True)
    rs = sub.add_parser("resample")
    for k in ("--src", "--out"):
        rs.add_argument(k, required=True)
    w = sub.add_parser("window")
    for k in ("--inputs", "--clip-ids", "--out"):
        w.add_argument(k, required=True)
    b = sub.add_parser("budget")
    b.add_argument("--samples", type=int, required=True)
    b.add_argument("--chunks", type=int, required=True)
    for k in ("--ncore", "--ncore-out"):
        b.add_argument(k, required=True, choices=["0", "1"])
    t = sub.add_parser("texts")
    for k in ("--dir", "--presets", "--out"):
        t.add_argument(k, required=True)
    r = sub.add_parser("requests")
    for k in ("--manifest", "--dir", "--inputs", "--shapes", "--text-pass", "--ncore-control", "--out"):
        r.add_argument(k, required=True)
    for p in (c, t, r):
        p.add_argument("--prompt-text-file", default="")
    for p in (c, r):
        for k in ("--seed", "--guidance", "--num-steps"):
            p.add_argument(k, type=int)
    v = sub.add_parser("videos")
    for k in ("--interface", "--gen", "--manifest", "--blurred", "--out"):
        v.add_argument(k, required=True)
    o = sub.add_parser("collect")
    for k in ("--manifest", "--blurred", "--blur-pass", "--outputs", "--out"):
        o.add_argument(k, required=True)
    s = sub.add_parser("summary")
    for k in (
        "--run-id",
        "--s3",
        "--manifest",
        "--outputs",
        "--collect",
        "--text-pass",
        "--blur-pass",
        "--shapes",
        "--gate",
        "--coverage",
        "--out",
    ):
        s.add_argument(k, required=True)
    s.add_argument("--upload-ok", required=True, choices=["0", "1"])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            if a.input not in ("clips", "ncore"):
                raise PlanError(f"INPUT={a.input!r}: expected clips or ncore")
            prompt = _prompt_text(a.prompt_text_file)
            for name in normalize_presets(a.presets):
                p = _preset(a.dir, name)
                lidar = "lidar.mp4" if a.input == "ncore" and a.ncore_control != "preset" else None
                if a.input != "ncore" and a.ncore_control != "preset":
                    raise PlanError(f"NCORE_CONTROL={a.ncore_control} needs INPUT=ncore (the sequence's LiDAR depth)")
                request(
                    p,
                    "check",
                    "input.mp4",
                    NCORE_FPS,
                    NCORE_FPS,
                    a.ncore_control,
                    lidar,
                    prompt,
                    a.seed,
                    a.guidance,
                    a.num_steps,
                )
            return 0
        if a.cmd == "presets":
            print(",".join(normalize_presets(a.value)))
        elif a.cmd == "frames":
            print(*frames(a.seconds, a.fps))
        elif a.cmd == "resample":
            resample(a.src, a.out)
        elif a.cmd == "window":
            doc = window(a.inputs, [c for c in a.clip_ids.split(",") if c])
            _write_json(a.out, doc)
            print(max(v["chunks"] for v in doc.values()))
        elif a.cmd == "budget":
            print(*budget(a.samples, a.chunks, a.ncore == "1", a.ncore_out == "1"))
        elif a.cmd == "texts":
            _write_json(a.out, texts(a.dir, normalize_presets(a.presets), _prompt_text(a.prompt_text_file)))
        elif a.cmd == "requests":
            reqs = build_requests(
                read_manifest(a.manifest),
                a.dir,
                a.inputs,
                _read_json(a.shapes) or {},
                _read_json(a.text_pass) or {},
                a.ncore_control,
                _prompt_text(a.prompt_text_file),
                a.seed,
                a.guidance,
                a.num_steps,
            )
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(x) + "\n" for x in reqs)
            print(len(reqs))
        elif a.cmd == "videos":
            items = videos(load_interface(a.interface), a.gen, read_manifest(a.manifest), a.blurred)
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.writelines("\t".join(i) + "\n" for i in items)
            print(len(items))
        elif a.cmd == "collect":
            _write_json(a.out, collect(read_manifest(a.manifest), a.blurred, _read_json(a.blur_pass) or {}, a.outputs))
        elif a.cmd == "summary":
            doc = summary(a)
            _write_json(a.out, doc)
            print(doc["ok"], doc["total"])
    except (PlanError, OSError, KeyError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
