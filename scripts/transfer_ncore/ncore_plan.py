#!/usr/bin/env python3
"""ncore_plan.py — the plan for Stage 5 INPUT=ncore / MULTIVIEW=1 (standard library only).

The BucketDeployment of PhysicalAiAutoBase copies it to s3://<bucket>/code/scripts/transfer_ncore/. run_transfer.sh (GPU
side), bin/run-gpu.sh (operator side) and ncore_to_mp4.py / ncore_lidar_render.py (the NCore venv) use it.
stacks/sfn_runner/stages.py cannot include this file in the Lambda asset, so it has a copy of the budget formula.
tests/test_transfer_ncore.py compares both with the same inputs.

Rules:
  - Frame selection by time, not a fixed frame count at equal steps over the whole clip (that turns a 20 s clip into
    a 5 s video with too fast motion): SECONDS seconds at fps steps from the first frame
    of the reference camera + START_S, and for each camera the frame with the nearest timestamp. So all cameras of a
    multiview run show the same time
  - Multiview: the spec for the native auto/multiview of Cosmos-Transfer2.5 (7 cameras, examples/multiview.py,
    guardrail on)

  ncore_plan.py views [--views front_wide,rear,…]          the views (Cosmos key<TAB>NCore camera ID)
  ncore_plan.py budget --mode sv|mv --presets N [--samples N] [--chunks K] [--ncore-out 0|1] [--seconds S]
                                                          → "INFER_MIN GUARD_MIN" (S: the single-view length)
  ncore_plan.py length-min [--seconds S]                    the minutes that a single-view input of S s adds to
                                                          each sample (INPUT=clips and INPUT=ncore)
  ncore_plan.py mv-frames --chunks K [--fps F]              the frame count that multiview needs (at the input fps)
  ncore_plan.py mv-expect --chunks K                        each output view: "frames=N,fps=F,size=WxH" (for
                                                            quality_gate.py integrity --expect)
  ncore_plan.py mv-spec --preset P --name N --inputs DIR --controls DIR --views a,b --out SPEC
                        [--chunks K] [--prompt-file F] [--guidance G] [--seed S] [--num-steps K] [--control-weight W]
  ncore_plan.py mv-outputs --name N --views a,b              the output file names (per view + grid)
  ncore_plan.py clip-id --clip-id <uuid> | --ncore-s3 <uri> [--camera C]   the ID for the output names

The LiDAR of a LiDAR depth control (pick_lidar): ncore_lidar_render.py on the GPU side, and the plan check of an
NCORE_S3 sequence (bin/lib/ncore_lidars.py, from the sequence's JSON) take the same rule.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import sys

# Cosmos-Transfer2.5 multiview views in MULTIVIEW_CAMERA_KEYS order (cosmos_transfer2/multiview_config.py) ->
# PhysicalAI-AV NCore camera IDs
VIEWS: dict[str, str] = {
    "front_wide": "camera_front_wide_120fov",
    "cross_right": "camera_cross_right_120fov",
    "rear_right": "camera_rear_right_70fov",
    "rear": "camera_rear_tele_30fov",
    "rear_left": "camera_rear_left_70fov",
    "cross_left": "camera_cross_left_120fov",
    "front_tele": "camera_front_tele_30fov",
}
# Camera IDs that differ in the output names of upstream generate_control_videos.py (aliases for MV_CONTROL=s3)
CONTROL_ALIASES: dict[str, list[str]] = {"front_tele": ["camera_front_tele_sat_30fov"]}
DEFAULT_CAMERA = "camera_front_wide_120fov"
# As stages.py NCORE_CAMERA: camera_… of PhysicalAI-AV, ring_… and stereo_… of an Argoverse 2 import. It becomes a
# file name (<camera>.mp4) and part of the output names
CAMERA_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

# --- Single view (INPUT=ncore) -------------------------------------------------------------------------
SV_FPS = 16  # Cosmos Transfer 2.5 single view
SV_SECONDS = 10  # the default clip length
MAX_SECONDS = 20  # a PhysicalAI-AV clip is 20 s
# --- Multiview (MULTIVIEW=1) ---------------------------------------------------------------------------
MV_FPS = 10  # the auto/multiview checkpoint (4ecc66e9…) is 10 fps, 29 frames, 720p
MV_SIZE = (1280, 720)  # its output size (RESOLUTIONS["720p"] of cosmos_transfer2/multiview.py)
MV_SOURCE_FPS = 30  # the input and control videos: take 1 in 3, as the upstream example
MV_CHUNK = 29  # frames per generation (at fps=MV_FPS)
MV_OVERLAP = 1  # the autoregressive chunk_overlap (the upstream default)
MV_MAX_CHUNKS = 4
# 3 chunks = 8.5 s, long enough for a driver's history. run_transfer.sh, bin/run-gpu.sh and stages.py
# MV_DEFAULT_CHUNKS hold the same default (tests/test_transfer_ncore.py)
MV_DEFAULT_CHUNKS = 3
MV_MAX_PRESETS = 4
# --- Billing guard (minutes). The same formula as run_transfer.sh / bin/run-gpu.sh / stacks/sfn_runner/stages.py --
SETUP_MIN = 70  # apt + uv sync + weight download
NCORE_PREP_MIN = 20  # NCore download, venv, 720p conversion, LiDAR render (1 camera)
MV_PREP_MIN = 40  # the same for 7 cameras (the LiDAR render runs in parallel per camera)
MV_LOAD_MIN = 30  # the multiview model load (context parallel on 8 GPUs)
MV_MIN_PER_CHUNK = 30  # 1 preset × 1 chunk (7 views × 29 frames, 35 steps). An estimate
# The single-view quality gate's setup, plus a time per video (estimates). It counts also with QUALITY_GATE=0: the
# guard is an upper limit, billing is the real time
QG_MIN = 15
QG_MIN_PER_VIDEO = 2
# NCORE_OUT=1: the write back of one video to NCore (an estimate)
NCORE_OUT_MIN_PER_VIDEO = 5
# A single-view input runs in chunks of SV_CHUNK frames, each after one conditional frame of the chunk before. Each
# chunk past those of SV_SECONDS adds SV_MIN_PER_CHUNK (an estimate)
SV_CHUNK = 93
SV_MIN_PER_CHUNK = 10


class PlanError(ValueError):
    pass


def lidar_ids(meta: dict) -> list[str]:
    """The LiDAR IDs of an NCore (V4) sequence JSON (<seq>.json beside its .zarr.itar stores): the keys of
    components.lidars of each component store."""
    ids = []
    for store in meta.get("component_stores") or []:
        lidars = ((store or {}).get("components") or {}).get("lidars") or {}
        ids += [k for k in lidars if k not in ids]
    return ids


def pick_lidar(ids, requested: str | None = None) -> str:
    """The LiDAR of a LiDAR depth control: the requested one (NCORE_LIDAR), else the sequence's only one. A sequence
    with no LiDAR, or with several and none requested, raises ValueError: a recording names its LiDARs as it likes
    (lidar_front, up_lidar), so a fixed default would fail it after the GPU setup."""
    ids = list(ids)
    if requested:
        if requested not in ids:
            raise ValueError(f"LiDAR {requested!r} is not in the sequence (have: {', '.join(ids) or 'none'})")
        return requested
    if len(ids) == 1:
        return ids[0]
    if not ids:
        raise ValueError("the sequence has no LiDAR")
    raise ValueError(f"the sequence has the LiDARs {', '.join(ids)}: name one (NCORE_LIDAR, --ncore-lidar)")


def parse_views(s: str | None) -> list[str]:
    """'rear,front_wide' -> ['front_wide', 'rear'] (upstream key order, no duplicates). Empty = all 7 views."""
    names = [v for v in re.split(r"[,\s]+", s or "") if v]
    if not names:
        return list(VIEWS)
    bad = [v for v in names if v not in VIEWS]
    if bad:
        raise PlanError(f"unknown view(s) {bad} (one of {', '.join(VIEWS)})")
    return [v for v in VIEWS if v in names]


def mv_frames(chunks: int, fps: int = MV_SOURCE_FPS) -> int:
    """The frame count of the input and control videos (at fps) that a generation with MV_CHUNKS=K needs. The inverse
    of the upstream max_chunks formula."""
    if not 1 <= chunks <= MV_MAX_CHUNKS:
        raise PlanError(f"MV_CHUNKS must be 1-{MV_MAX_CHUNKS}")
    if fps % MV_FPS:
        raise PlanError(f"source fps {fps} must be a multiple of {MV_FPS}")
    model_frames = MV_CHUNK + (MV_CHUNK - MV_OVERLAP) * (chunks - 1)
    return model_frames * (fps // MV_FPS)


def mv_seconds(chunks: int) -> float:
    return mv_frames(chunks, MV_FPS) / MV_FPS


def target_times_us(t0_us: int, fps: float, start_s: float, seconds: float) -> list[int]:
    """The times (microseconds) for seconds s at fps steps, from start_s s after t0."""
    if fps <= 0 or seconds <= 0 or start_s < 0:
        raise PlanError("fps and seconds must be > 0, start >= 0")
    n = int(round(seconds * fps))
    return [int(round(t0_us + (start_s + k / fps) * 1e6)) for k in range(n)]


def nearest_indices(timestamps_us: list[int], targets_us: list[int]) -> list[int]:
    """The number of the nearest frame for each time (timestamps in ascending order)."""
    if not timestamps_us:
        raise PlanError("camera has no frames")
    out = []
    for t in targets_us:
        i = bisect.bisect_left(timestamps_us, t)
        if i <= 0:
            out.append(0)
        elif i >= len(timestamps_us):
            out.append(len(timestamps_us) - 1)
        else:
            out.append(i if timestamps_us[i] - t < t - timestamps_us[i - 1] else i - 1)
    return out


def plan_timeline(
    cameras: dict[str, list[int]], ref: str, fps: float, start_s: float, seconds: float, min_frames: int = 1
) -> dict:
    """Timestamps per camera (microseconds, ascending) -> a common time series and the frame numbers per camera.

    The time series stays inside the range that all cameras have (no camera fills the time after its last frame with
    a "nearest frame"). PlanError if there are fewer than min_frames (for example, one multiview chunk =
    MV_CHUNK × 3 frames)."""
    if ref not in cameras:
        raise PlanError(f"reference camera {ref} not in the clip (have: {', '.join(sorted(cameras))})")
    for cam, ts in cameras.items():
        if not ts:
            raise PlanError(f"camera {cam} has no frames")
        if any(b < a for a, b in zip(ts, ts[1:])):
            raise PlanError(f"camera {cam}: timestamps are not sorted")
    end = min(ts[-1] for ts in cameras.values())
    start = max(ts[0] for ts in cameras.values())
    half = 0.5e6 / fps
    # Start at the common range when another camera starts more than half a frame later: else the first time is
    # dropped, and multiview gets fewer than its exact min_frames
    t0 = cameras[ref][0] if cameras[ref][0] >= start - half else start
    times = [t for t in target_times_us(t0, fps, start_s, seconds) if start - half <= t <= end + half]
    if len(times) < min_frames:
        raise PlanError(
            f"only {len(times)} frame(s) at {fps} fps from +{start_s}s in the common time range of "
            f"{', '.join(sorted(cameras))}; need {min_frames}"
        )
    return {
        "fps": fps,
        "start_s": start_s,
        "times_us": times,
        "cameras": {cam: nearest_indices(ts, times) for cam, ts in cameras.items()},
    }


def sv_chunks(seconds: int) -> int:
    """The chunks of a single-view input of SECONDS at SV_FPS (one frame more for the cut, upstream _get_num_chunks)."""
    if isinstance(seconds, bool) or not isinstance(seconds, int) or not 1 <= seconds <= MAX_SECONDS:
        raise PlanError(f"seconds must be 1-{MAX_SECONDS}")
    frames = seconds * SV_FPS + 1
    return 1 if frames <= SV_CHUNK else 1 + -(-(frames - SV_CHUNK) // (SV_CHUNK - 1))


def length_min(seconds: int | None = None) -> int:
    """The minutes that a single-view input of SECONDS adds to each sample: SV_MIN_PER_CHUNK for each chunk past those
    of SV_SECONDS (0 up to SV_SECONDS, so the guard of a shorter input stays the same). None: SV_SECONDS. A copy is
    stacks/sfn_runner/stages.py transfer_length_min (tests/test_transfer_ncore.py compares them)."""
    seconds = SV_SECONDS if seconds is None else seconds
    return SV_MIN_PER_CHUNK * max(0, sv_chunks(seconds) - sv_chunks(SV_SECONDS))


def budget(
    mode: str,
    presets: int,
    samples: int | None = None,
    chunks: int = MV_DEFAULT_CHUNKS,
    ncore_out: bool = False,
    seconds: int | None = None,
) -> tuple[int, int]:
    """(INFER_MIN, GUARD_MIN). sv = the INPUT=ncore single view (the run_transfer.sh formula + length_min(seconds) per
    sample + the NCore setup + the quality gate, + the write back with NCORE_OUT=1; the default sample count is
    1 clip × the preset count). mv = multiview (the model load + a time per preset and chunk; no gate). The UserData
    adds 10, and the wait for the end adds 20."""
    samples = presets if samples is None else samples
    if presets < 1 or samples < 1:
        raise PlanError("presets and samples must be >= 1")
    if mode == "sv":
        infer = 100 + (samples - 1) * 20 + (presets - 1) * 10 + length_min(seconds) * samples
        out = NCORE_OUT_MIN_PER_VIDEO * samples if ncore_out else 0
        return infer, infer + SETUP_MIN + NCORE_PREP_MIN + QG_MIN + QG_MIN_PER_VIDEO * samples + out
    if ncore_out:
        raise PlanError("NCORE_OUT=1 is single-view only")
    if mode == "mv":
        if presets > MV_MAX_PRESETS:
            raise PlanError(f"MULTIVIEW=1 runs up to {MV_MAX_PRESETS} presets on one instance")
        mv_frames(chunks)  # range check
        infer = MV_LOAD_MIN + presets * chunks * MV_MIN_PER_CHUNK
        return infer, infer + SETUP_MIN + MV_PREP_MIN
    raise PlanError(f"unknown budget mode {mode!r}")


def _num(v, lo, hi, what, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
        raise PlanError(f"{what} must be {'an integer' if integer else 'a number'}")
    if not lo <= v <= hi:
        raise PlanError(f"{what}={v} out of range [{lo}, {hi}]")
    return v


# The keys of a single view preset that the multiview spec (MultiviewInferenceArguments, extra=forbid) also has
MV_PRESET_KEYS = ("prompt", "negative_prompt", "guidance", "seed", "num_steps")


def build_mv_spec(
    preset: dict,
    name: str,
    views: dict[str, tuple[str, str]],
    *,
    chunks: int = MV_DEFAULT_CHUNKS,
    prompt_text: str | None = None,
    guidance: int | None = None,
    seed: int | None = None,
    num_steps: int | None = None,
    control_weight: float | None = None,
) -> dict:
    """The spec for examples/multiview.py. views = {view: (input video, control video)}.

    It does not use the controls (edge / vis / depth / seg), the resolution or the frame settings of the preset: the
    multiview control is the control_path of each view, and the resolution is fixed at 720p. The guardrail is a CLI
    setting and is not in the spec, so the spec cannot turn it off."""
    if not views:
        raise PlanError("no views")
    bad = [v for v in views if v not in VIEWS]
    if bad:
        raise PlanError(f"unknown view(s) {bad}")
    spec = {k: preset[k] for k in MV_PRESET_KEYS if k in preset}
    if prompt_text is not None:
        if not prompt_text.strip():
            raise PlanError("prompt override is empty")
        spec["prompt"] = prompt_text.strip()
    if not isinstance(spec.get("prompt"), str) or not spec["prompt"].strip():
        raise PlanError("prompt is required")
    if guidance is not None:
        spec["guidance"] = _num(guidance, 0, 7, "GUIDANCE", integer=True)
    if seed is not None:
        spec["seed"] = _num(seed, 0, 2**32 - 1, "SEED", integer=True)
    if num_steps is not None:
        spec["num_steps"] = _num(num_steps, 1, 200, "NUM_STEPS", integer=True)
    if control_weight is None:
        c = next((preset[k] for k in ("depth", "edge", "vis", "seg") if isinstance(preset.get(k), dict)), {})
        control_weight = c.get("control_weight", 1.0)
    spec["control_weight"] = _num(control_weight, 0.0, 1.0, "control weight")
    mv_frames(chunks)
    spec.update(name=name, fps=MV_FPS, save_combined_views=False)
    auto = chunks > 1
    if auto:
        spec.update(enable_autoregressive=True, num_chunks=chunks, chunk_overlap=MV_OVERLAP)
    else:
        spec["num_conditional_frames"] = 1
    for v in VIEWS:  # upstream key order
        if v in views:
            inp, ctl = views[v]
            spec[v] = {"input_path": inp, "control_path": ctl}
            if auto:
                spec[v]["num_conditional_frames_per_view"] = 1
    return spec


def mv_outputs(name: str, views: list[str]) -> list[str]:
    """The outputs with save_combined_views=false (cosmos_transfer2/multiview.py: <name>_<view>.mp4 and
    <name>_grid.mp4)."""
    return [f"{name}_{v}.mp4" for v in parse_views(",".join(views))] + [f"{name}_grid.mp4"]


def clip_id(clip: str | None = None, ncore_s3: str | None = None, camera: str | None = None) -> str:
    """The ID in the output names: CLIP_ID=<uuid> -> <uuid>[_<short camera name>], NCORE_S3 -> the path relative to
    datasets/."""
    if bool(clip) == bool(ncore_s3):
        raise PlanError("set exactly one of CLIP_ID and NCORE_S3")
    if clip:
        if not UUID_RE.match(clip):
            raise PlanError("CLIP_ID must be a PhysicalAI-AV clip UUID")
        base = clip
    else:
        key = ncore_s3.split("://", 1)[-1].split("/", 1)[-1].rstrip("/")
        key = key[len("datasets/") :] if key.startswith("datasets/") else key
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", key.replace("/", "_")).strip("_.")[:100] or "ncore"
    if camera:
        if not CAMERA_RE.match(camera):
            raise PlanError(f"invalid camera id {camera!r}")
        base += "_" + re.sub(r"^camera_|_\d+fov$", "", camera)
    return base


def _int(s):
    if s in (None, ""):
        return None
    try:
        return int(s)
    except ValueError:
        raise PlanError(f"not an integer: {s!r}") from None


def _float(s):
    if s in (None, ""):
        return None
    try:
        return float(s)
    except ValueError:
        raise PlanError(f"not a number: {s!r}") from None


def _find_control(controls: str, view: str) -> str:
    """The control video for MV_CONTROL=s3: exactly one .mp4 under <controls>/ with the NCore camera ID (or the upstream
    alias) in its name."""
    names = [VIEWS[view], *CONTROL_ALIASES.get(view, [])]
    hits = []
    for root, _dirs, files in os.walk(controls):
        for f in sorted(files):
            if f.endswith(".mp4") and any(re.search(rf"(^|[._-]){re.escape(n)}([._-]|$)", f[:-4]) for n in names):
                hits.append(os.path.join(root, f))
    if len(hits) != 1:
        raise PlanError(
            f"{view}: expected one control video named like *{VIEWS[view]}*.mp4 under {controls}, found {len(hits)}"
        )
    return hits[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("views")
    p.add_argument("--views", default="")
    p = sp.add_parser("budget")
    p.add_argument("--mode", required=True)
    p.add_argument("--presets", type=int, required=True)
    p.add_argument("--samples", type=int)
    p.add_argument("--chunks", type=int, default=MV_DEFAULT_CHUNKS)
    p.add_argument("--ncore-out", default="0", choices=["0", "1"])
    p.add_argument("--seconds", default="")
    p = sp.add_parser("length-min")
    p.add_argument("--seconds", default="")
    p = sp.add_parser("mv-frames")
    p.add_argument("--chunks", type=int, required=True)
    p.add_argument("--fps", type=int, default=MV_SOURCE_FPS)
    p = sp.add_parser("mv-expect")
    p.add_argument("--chunks", type=int, required=True)
    p = sp.add_parser("mv-spec")
    for k in ("--preset", "--name", "--inputs", "--controls", "--views", "--out"):
        p.add_argument(k, required=True)
    for k in ("--chunks", "--prompt-file", "--guidance", "--seed", "--num-steps", "--control-weight"):
        p.add_argument(k)
    p.add_argument("--control-mode", default="lidar", choices=["lidar", "s3"])
    p = sp.add_parser("mv-outputs")
    p.add_argument("--name", required=True)
    p.add_argument("--views", default="")
    p = sp.add_parser("clip-id")
    p.add_argument("--clip-id", default="")
    p.add_argument("--ncore-s3", default="")
    p.add_argument("--camera", default="")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "views":
            for v in parse_views(a.views):
                print(f"{v}\t{VIEWS[v]}")
        elif a.cmd == "budget":
            print(*budget(a.mode, a.presets, a.samples, a.chunks, a.ncore_out == "1", _int(a.seconds)))
        elif a.cmd == "length-min":
            print(length_min(_int(a.seconds)))
        elif a.cmd == "mv-frames":
            print(mv_frames(a.chunks, a.fps))
        elif a.cmd == "mv-expect":
            print(f"frames={mv_frames(a.chunks, MV_FPS)},fps={MV_FPS},size={MV_SIZE[0]}x{MV_SIZE[1]}")
        elif a.cmd == "mv-spec":
            with open(a.preset, encoding="utf-8") as f:
                preset = json.load(f)
            prompt = None
            if a.prompt_file:
                with open(a.prompt_file, encoding="utf-8") as f:
                    prompt = f.read()
            views = {}
            for v in parse_views(a.views):
                inp = os.path.join(a.inputs, f"{VIEWS[v]}.mp4")
                ctl = (
                    os.path.join(a.controls, f"{VIEWS[v]}.mp4")
                    if a.control_mode == "lidar"
                    else _find_control(a.controls, v)
                )
                for path in (inp, ctl):
                    if not os.path.isfile(path):
                        raise PlanError(f"{v}: {path} missing")
                views[v] = (inp, ctl)
            spec = build_mv_spec(
                preset,
                a.name,
                views,
                chunks=_int(a.chunks) or MV_DEFAULT_CHUNKS,
                prompt_text=prompt,
                guidance=_int(a.guidance),
                seed=_int(a.seed),
                num_steps=_int(a.num_steps),
                control_weight=_float(a.control_weight),
            )
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(spec, f, indent=2)
        elif a.cmd == "mv-outputs":
            print("\n".join(mv_outputs(a.name, parse_views(a.views))))
        elif a.cmd == "clip-id":
            print(clip_id(a.clip_id or None, a.ncore_s3 or None, a.camera or None))
    except PlanError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
