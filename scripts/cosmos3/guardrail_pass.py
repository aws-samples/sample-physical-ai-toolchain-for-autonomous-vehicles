#!/usr/bin/env python3
"""guardrail_pass.py: the runner's own guardrail step (docs/design/cosmos3.md D2). Run it in the framework venv.

  guardrail_pass.py --interface framework-interface.json --texts texts.json --offload 0|1 --out text-pass.json
                    [--presets-module PATH]
  guardrail_pass.py --interface framework-interface.json --videos videos.tsv --offload 0|1 --out blur-pass.json
                    [--presets-module PATH]

--texts (the text pre-check before generation): this step runs the framework's text check (Blocklist and Qwen3Guard)
on the texts that the generation process will see, before it starts, with a runner that raises on an error.
texts.json is {key: text}. plan.py texts, caption-texts and auto-captions, and transfer_map.py texts write the same
strings as the requests.
  - Runner: presets.create_text_guardrail_runner(offload_model_to_cpu=…, raise_on_error=True).
  - Check: text_check of framework-interface.json, a presets function f(text, runner). It returns True only for a
    safe text. The pin step writes its name.
  - Result (text-pass.json, {key: verdict}): only True is pass. Any other value is blocked, and an exception is error.
    If the runner cannot be created, every key is error and the exit code is 2 (run_cosmos3.sh stops the run).
  - The framework's log goes through text_guard.py LogWatch: a FAIL_LINES line is a failed check, so every key is
    error and the exit code is 2.
The output holds only the keys and the verdicts, never the texts.

--videos (the runner's face blur on the joint camera + LiDAR generation of Transfer-Auto and on the Cosmos 3 transfer
path): each line of videos.tsv is "preset<TAB>camera<TAB>generated video<TAB>video to write" (plan.py auto-videos,
transfer_map.py videos). The video guardrail of the framework processes each video:
  - Runner: presets.create_video_guardrail_runner(offload_model_to_cpu=…).
  - Processing: video_check of framework-interface.json, a presets function f(frames, runner). It takes
    (T, H, W, 3) uint8 and returns the processed frames or None. ffmpeg writes the result (libx264 crf 18 yuv420p,
    the same settings as transfer_ncore/ncore_to_mp4.py).
  - Result (blur-pass.json, {preset: verdict}): pass only if every view of the preset was processed. None is blocked.
    An exception, or a change of shape or frame count, is error. The step deletes the written videos of each preset
    that is not pass (fail closed: no unblurred video stays). If the runner cannot be created, every preset is error
    and the exit code is 2.
--presets-module is for the tests: a file that replaces the upstream module.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(os.path.dirname(_HERE), "transfer_ncore")]  # the same layout as scripts/
from plan import PlanError, load_interface  # noqa: E402
from text_guard import PRESETS_MODULE, LogWatch, load_presets, make_runner  # noqa: E402  (the text check's runner)
from wsm_controls import probe  # noqa: E402


# --- Text pre-check -------------------------------------------------------------------------------------------
def check_texts(presets, text_check: str, texts: dict[str, str], offload: bool) -> tuple[dict[str, str], int]:
    """Returns ({key: pass | blocked | error}, exit code). Fail closed: only an explicit True is pass (the rule of
    text_guard.py check)."""
    try:
        runner = make_runner(presets, offload)
        check = getattr(presets, text_check)
    except Exception as e:  # no runner means "not checked", so nothing is generated
        print(f"ERROR: cannot create the text guardrail runner: {type(e).__name__}", file=sys.stderr)
        return {k: "error" for k in texts}, 2
    out = {}
    for key, text in texts.items():
        try:
            out[key] = "pass" if check(text, runner) is True else "blocked"
        except Exception as e:
            print(f"{key}: {type(e).__name__} in {text_check}", file=sys.stderr)
            out[key] = "error"
        print(f"{key}: {out[key]}")
    return out, 0


# --- Face blur (the runner's step) ----------------------------------------------------------------------------
def blur_views(items: list[tuple[str, str, str, str]], run, read, write) -> dict[str, str]:
    """items = [(preset, camera, generated video, video to write)]. Passes the frames of each view through run
    (frames -> frames or None) and writes them. Returns {preset: pass | blocked | error}. Deletes the written videos of
    each preset that is not pass."""
    verdict: dict[str, str] = {}
    for preset, camera, src, dst in items:
        if verdict.setdefault(preset, "pass") != "pass":
            continue
        try:
            frames = read(src)
            out = run(frames)
            if out is None:
                verdict[preset] = "blocked"
            elif getattr(out, "shape", None) != frames.shape or str(getattr(out, "dtype", "")) != "uint8":
                print(f"{preset}/{camera}: the face blur changed the frames' shape or type", file=sys.stderr)
                verdict[preset] = "error"
            else:
                write(dst, out)
        except Exception as e:
            print(f"{preset}/{camera}: {type(e).__name__}: {e}", file=sys.stderr)
            verdict[preset] = "error"
        print(f"{preset}/{camera}: {verdict[preset]}")
    for preset, _camera, _src, dst in items:
        if verdict[preset] != "pass" and os.path.lexists(dst):
            os.remove(dst)
    return verdict


def read_frames(path: str):
    """mp4 -> (T, H, W, 3) uint8 (rgb24, decoded by the apt ffmpeg)."""
    import numpy as np

    shape = probe(path)
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True,
        capture_output=True,
        timeout=1800,
    ).stdout
    # The upstream face blur works in place, and np.frombuffer over bytes is read-only
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, shape["height"], shape["width"], 3).copy()
    if len(frames) != shape["frames"]:
        raise ValueError(f"{path}: decoded {len(frames)} frames, ffprobe counted {shape['frames']}")
    return frames


def write_frames(path: str, frames, fps: float) -> None:
    from ncore_to_mp4 import encode_frames  # the same encode settings

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    encode_frames(frames, fps, frames.shape[2], frames.shape[1], Path(path))


def blur_videos(presets, video_check: str, items, offload: bool) -> tuple[dict[str, str], int]:
    try:
        runner = presets.create_video_guardrail_runner(offload_model_to_cpu=offload)
        check = getattr(presets, video_check)
    except Exception as e:  # no runner means "not blurred", so nothing is uploaded
        print(f"ERROR: cannot create the video guardrail runner: {type(e).__name__}", file=sys.stderr)
        return {p: "error" for p, *_ in items}, 2
    fps = {}

    def read(src):
        fps[src] = probe(src)["fps"]
        return read_frames(src)

    srcs = {dst: src for _p, _c, src, dst in items}
    return blur_views(items, lambda f: check(f, runner), read, lambda dst, f: write_frames(dst, f, fps[srcs[dst]])), 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--interface", required=True)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--texts")
    what.add_argument("--videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offload", required=True, choices=["0", "1"])
    ap.add_argument("--presets-module", default="")
    a = ap.parse_args(argv)
    if a.texts:
        with open(a.texts, encoding="utf-8") as f:
            todo = json.load(f)
        if not isinstance(todo, dict) or not todo or not all(isinstance(v, str) for v in todo.values()):
            print("ERROR: --texts must be a JSON object of texts", file=sys.stderr)
            return 1
    else:
        with open(a.videos, encoding="utf-8") as f:
            todo = [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]
        if not todo or any(len(t) != 4 for t in todo):
            print("ERROR: --videos must list preset<TAB>camera<TAB>source<TAB>destination", file=sys.stderr)
            return 1
    try:
        iface = load_interface(a.interface)
    except PlanError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    state = {"failed": False}  # a FAIL_LINES line in the text pre-check log (plan.py evidence checks the blur's)
    if a.texts:  # before the import: the framework's log sink takes sys.stdout at import (text_guard.py main)
        sys.stdout, sys.stderr = LogWatch(sys.stdout, state), LogWatch(sys.stderr, state)
    try:
        presets = load_presets(a.presets_module)
    except Exception as e:
        print(f"ERROR: cannot import {a.presets_module or PRESETS_MODULE}: {type(e).__name__}", file=sys.stderr)
        keys = todo if a.texts else {p for p, *_ in todo}
        result, rc = {k: "error" for k in keys}, 2
    else:
        result, rc = (
            check_texts(presets, iface["text_check"], todo, a.offload == "1")
            if a.texts
            else blur_videos(presets, iface["video_check"], todo, a.offload == "1")
        )
    if state["failed"]:
        print("ERROR: the text check logged a line of text_guard.py FAIL_LINES: every key is error", file=sys.stderr)
        result, rc = {k: "error" for k in todo}, 2
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
