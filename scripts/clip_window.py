#!/usr/bin/env python3
"""clip_window.py — the scene of CLIPS_SECONDS around a lake clip, for Cosmos (Transfer 2.5) (standard library).

The BucketDeployment of PhysicalAiAutoBase copies it to s3://<bucket>/code/scripts/. run_transfer.sh (GPU side) and
`pai launch transfer` (its plan) use it.

A lake clip is clips/source=<s>/drive_id=<d>/window=<L>s/clip=<NNNNNN>/<camera>.mp4 (stacks/layout.py "clip"), in the
data lake or in its copy of `pai data sync-clips`. Clip k is the window [k·L, (k+1)·L) of the drive's time base, and
its sidecar <camera>.json in the same folder has t_start_ns and t_end_ns (containers/curation/split.py). The scene:

  - SECONDS seconds centred on the middle of the clip, moved to stay inside the clips of the same camera next to it
    (consecutive clips, no gap), and shorter when those clips are shorter;
  - the clip as it is: a key outside the layout, SECONDS no longer than the window L (a scene adds the clips next to a
    clip and never cuts one: a 20 s clip of `pai data import --window 20` runs whole), or a scene that is the clip
    itself;
  - its video: the clips joined, cut to the scene and encoded again at FPS, the frame rate of the Transfer billing
    guard (stacks/sfn_runner/stages.py transfer_length_min).

  clip_window.py near --seconds S <uri>       the sidecars to read: "<k><TAB><sidecar uri><TAB><mp4 uri>" (nothing:
                                              the clip as it is)
  clip_window.py as-is --seconds S <uri>      one line: why a clip that near gives nothing for runs as it is
  clip_window.py plan --seconds S --sidecars DIR <uri>
                                              the scene (JSON) from DIR/<k>.json of those sidecars (a missing one other
                                              than the clip's own ends the clips of the drive)
  clip_window.py clips --plan F               the clips of the scene to read: "<k><TAB><mp4 uri>" (nothing: as it is)
  clip_window.py describe --plan F            one line: what run.json records
  clip_window.py build --plan F --clips DIR --out OUT.mp4
                                              the video from DIR/<k>.mp4 (ffmpeg on PATH)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

# The single-view rate of Cosmos (Transfer 2.5): SV_FPS of scripts/transfer_ncore/ncore_plan.py (a test compares them)
FPS = 16
# The "clip" template of stacks/layout.py (tests/test_clip_window.py compares it with layout.parse_clip_file)
CLIP_KEY = re.compile(
    r"s3://(?P<bucket>[a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/"
    r"(?P<folder>clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=[a-z0-9][a-z0-9-]{2,62}/window=(?P<window>[1-9][0-9]{0,3})s/)"
    r"clip=(?P<clip>[0-9]{6})/(?P<camera>[a-z0-9][a-z0-9_-]{0,63})\.mp4"
)
# Consecutive clips: the next starts where one ends, within one frame (split.py cuts them at k·L)
GAP_NS = 50_000_000
SIDECAR_MAX_BYTES = 1_000_000


class WindowError(ValueError):
    pass


def parse(uri: str) -> dict | None:
    """{bucket, folder (the window folder key, with its /), window (L in s), clip (k), camera} of a lake clip URI, or
    None for any other URI."""
    m = CLIP_KEY.fullmatch(uri) if isinstance(uri, str) else None
    if not m:
        return None
    return {
        "bucket": m["bucket"],
        "folder": m["folder"],
        "window": int(m["window"]),
        "clip": int(m["clip"]),
        "camera": m["camera"],
    }


def _seconds(seconds) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, int) or not 1 <= seconds <= 9999:
        raise WindowError(f"seconds={seconds!r}: expected a whole number of seconds")
    return seconds


def clip_uri(p: dict, k: int, kind: str = "mp4") -> str:
    return f"s3://{p['bucket']}/{p['folder']}clip={k:06d}/{p['camera']}.{kind}"


def near(uri: str, seconds: int) -> list[tuple[int, str, str]]:
    """The clips whose sidecars the plan reads: [(k, sidecar URI, mp4 URI)] from the clip k-n to k+n, n the clips of
    SECONDS - L (a scene at an end of the drive goes that far past the clip). [] for the clip as it is: a key outside
    the layout, or SECONDS <= L (as_is says why)."""
    seconds, p = _seconds(seconds), parse(uri)
    if p is None or seconds <= p["window"]:
        return []
    n = -(-(seconds - p["window"]) // p["window"])
    return [(k, clip_uri(p, k, "json"), clip_uri(p, k)) for k in range(max(0, p["clip"] - n), p["clip"] + n + 1)]


def as_is(uri: str, seconds: int) -> str:
    """One line on a clip that runs as it is (near() is []): run.json clips_window and the launch plan."""
    seconds, p = _seconds(seconds), parse(uri)
    if p is None:
        return "as it is (not a clip of the data lake)"
    if p["window"] > seconds:
        return (
            f"the clip as it is: its {p['window']} s window is longer than {seconds} s, and a scene never cuts a clip"
        )
    return "the clip as it is"


def _span(side, k: int) -> tuple[int, int]:
    a, b = (side.get(f) if isinstance(side, dict) else None for f in ("t_start_ns", "t_end_ns"))
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (a, b)) or not 0 <= a < b:
        raise WindowError(f"clip {k:06d}: its sidecar has no t_start_ns < t_end_ns")
    return a, b


def plan(uri: str, seconds: int, sidecars: dict) -> dict:
    """The scene of SECONDS around the clip of uri, from the sidecars {k: sidecar} of near(): the consecutive clips
    around it give the drive [A, B); the scene is [c - S/2, c + S/2) with c the middle of the clip, moved inside
    [A, B), or all of [A, B) when that is shorter (the runner plans only a clip that near() gives sidecars for, so
    never a part of a clip; recording.scene_window takes it for an NCore window). WindowError without the clip's own
    sidecar. Keys:
    clip, window, camera, seconds (asked), start_s / end_s (the drive's time base), length_s, offset_s (the start in
    the first clip), clips [{clip, uri, start_s, end_s}] and as_is (the scene is the clip: no build)."""
    seconds, p = _seconds(seconds), parse(uri)
    if p is None:
        raise WindowError(f"{uri[:200]}: not a clip of the data lake (clips/source=…/clip=<NNNNNN>/<camera>.mp4)")
    h = p["clip"]
    if h not in sidecars:
        raise WindowError(f"no sidecar {clip_uri(p, h, 'json')} (the window of the clip on the drive)")
    spans = {h: _span(sidecars[h], h)}
    for step in (-1, 1):  # the consecutive clips on each side, up to the first one missing or with a gap
        k = h
        while (k + step) in sidecars:
            try:
                a, b = _span(sidecars[k + step], k + step)
            except WindowError:
                break
            if abs((spans[k][0] - b) if step < 0 else (a - spans[k][1])) > GAP_NS:
                break
            k += step
            spans[k] = (a, b)
    first, last = min(spans), max(spans)
    drive_a, drive_b, want = spans[first][0], spans[last][1], seconds * 1_000_000_000
    if drive_b - drive_a <= want:
        start, end = drive_a, drive_b
    else:
        mid = (spans[h][0] + spans[h][1]) // 2
        start = max(drive_a, min(mid - want // 2, drive_b - want))
        end = start + want
    used = [k for k in sorted(spans) if spans[k][1] > start and spans[k][0] < end]
    as_is = used == [h] and (start, end) == spans[h]
    return {
        "clip": h,
        "window": p["window"],
        "camera": p["camera"],
        "seconds": seconds,
        "start_s": round(start / 1e9, 3),
        "end_s": round(end / 1e9, 3),
        "length_s": round((end - start) / 1e9, 3),
        "offset_s": round((start - spans[used[0]][0]) / 1e9, 3),
        "clips": [
            {
                "clip": k,
                "uri": clip_uri(p, k),
                "start_s": round(spans[k][0] / 1e9, 3),
                "end_s": round(spans[k][1] / 1e9, 3),
            }
            for k in used
        ],
        "as_is": as_is,
    }


def nominal(uri: str, seconds: int) -> dict | None:
    """The plan of uri when every clip of the drive around it is there at its full window (what the launch plan can
    say without reading the sidecars; the runner keeps the scene inside the drive). None: the clip as it is."""
    p, ns = parse(uri), 1_000_000_000
    if p is None or not near(uri, seconds):
        return None
    sides = {
        k: {"t_start_ns": k * p["window"] * ns, "t_end_ns": (k + 1) * p["window"] * ns}
        for k, _, _ in near(uri, seconds)
    }
    return plan(uri, seconds, sides)


def describe(pl: dict | None) -> str:
    """One line of a plan: its length, its part of the drive and its clips (run.json clips_window, the launch plan)."""
    if not pl or pl.get("as_is"):
        return "the clip as it is"
    ks = [c["clip"] for c in pl["clips"]]
    which = f"clip {ks[0]:06d}" if len(ks) == 1 else f"clips {ks[0]:06d}-{ks[-1]:06d}"
    return f"{pl['length_s']:g} s, {pl['start_s']:g}-{pl['end_s']:g} s of the drive, {which}"


def build(pl: dict, clips_dir: str, out: str, ffmpeg: str = "ffmpeg") -> None:
    """The video of a plan: DIR/<k>.mp4 of its clips joined (the concat demuxer), from offset_s for length_s, at FPS,
    H.264 without audio. One thread and the bitexact flags give the same bytes again (the resume identity of the
    runner hashes the input)."""
    if pl.get("as_is"):
        raise WindowError("the plan is the clip as it is: no build")
    exe = shutil.which(ffmpeg)
    if not exe:
        raise WindowError(f"{ffmpeg}: not found")
    names = [f"{c['clip']}.mp4" for c in pl["clips"]]
    for n in names:
        if not os.path.isfile(os.path.join(clips_dir, n)):
            raise WindowError(f"{os.path.join(clips_dir, n)}: missing")
    listing = os.path.join(clips_dir, "concat.txt")
    with open(listing, "w", encoding="utf-8") as f:
        f.writelines(f"file '{n}'\n" for n in names)
    # No stdin: ffmpeg reads it for key commands, and the runner's loop reads the clips of CLIPS from it
    # nosemgrep: dangerous-subprocess-use-audit - ffmpeg found on PATH, an argv list without a shell
    r = subprocess.run(
        [
            exe,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-i",
            listing,
            "-ss",
            f"{pl['offset_s']:.3f}",
            "-t",
            f"{pl['length_s']:.3f}",
            "-an",
            "-vf",
            f"fps={FPS}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-movflags",
            "+faststart",
            out,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if r.returncode != 0 or not os.path.isfile(out) or os.path.getsize(out) == 0:
        raise WindowError(f"ffmpeg exit {r.returncode}: {(r.stderr.strip().splitlines() or [''])[-1][:300]}")


def _read_sidecars(folder: str, uri: str, seconds: int) -> dict:
    out = {}
    for k, _, _ in near(uri, seconds):
        path = os.path.join(folder, f"{k}.json")
        if not os.path.isfile(path):
            continue
        if os.path.getsize(path) > SIDECAR_MAX_BYTES:
            raise WindowError(f"{path}: larger than {SIDECAR_MAX_BYTES} bytes")
        try:
            with open(path, encoding="utf-8") as f:
                out[k] = json.load(f)
        except (OSError, ValueError):
            continue  # a sidecar that is not JSON ends the clips there (the clip's own: plan refuses)
    return out


def _load_plan(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        pl = json.load(f)
    if not isinstance(pl, dict) or not isinstance(pl.get("clips"), list):
        raise WindowError(f"{path}: not a plan of clip_window.py")
    return pl


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("near", "as-is", "plan"):
        p = sp.add_parser(name)
        p.add_argument("--seconds", type=int, required=True)
        p.add_argument("uri")
        if name == "plan":
            p.add_argument("--sidecars", required=True)
    for name in ("clips", "describe", "build"):
        p = sp.add_parser(name)
        p.add_argument("--plan", required=True)
        if name == "build":
            p.add_argument("--clips", required=True)
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "near":
            for k, side, mp4 in near(a.uri, a.seconds):
                print(f"{k}\t{side}\t{mp4}")
        elif a.cmd == "as-is":
            print(as_is(a.uri, a.seconds))
        elif a.cmd == "plan":
            print(json.dumps(plan(a.uri, a.seconds, _read_sidecars(a.sidecars, a.uri, a.seconds)), sort_keys=True))
        elif a.cmd == "clips":
            pl = _load_plan(a.plan)
            for c in [] if pl.get("as_is") else pl["clips"]:
                print(f"{c['clip']}\t{c['uri']}")
        elif a.cmd == "describe":
            print(describe(_load_plan(a.plan)))
        elif a.cmd == "build":
            build(_load_plan(a.plan), a.clips, a.out)
    except (WindowError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
