#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""map_from_path.py — an OpenDRIVE map of one lane along the recorded path of a scene of your own, for a drive that
has no map (an off-road recording such as a TartanDrive import)

  python3 -I map_from_path.py <scene.usdz> <out.xodr> [--start-us N] [--width M]
    exit code 0 = written and PASS / 1 = written, the map check FAILs (the rule name) / 2 = unreadable input
  the CLI's map from-path --scene-usdz <local .usdz> --scene-map <out .xodr> [--start-offset-us <us>] [--width <m>]

The map is one road whose reference line follows the rig poses from the rollout start (map_check.clip_start) to the
end of the recording: the poses every STEP_M of path, smoothed over SMOOTH_POINTS, as <line> geometries, with the
pose heights as a linear elevation record per geometry. It has one right lane of type driving, WIDTH_M wide, whose
centre is the reference line (a laneOffset of half the width). No geoReference: the map is in the scene's world
frame. Then the same check as `map check` (map_check.check_scene), so a written map that FAILs never goes unseen.

It is a stand-in, not a survey: the lane is the path that the car drove, so the MAP route follows that path, the
off-road metric scores the car against a lane of that width, and RENDERER=omnidreams draws road edges along it. A
map of your supplier (`map georef`) is the real one.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # map_check.py in the same scripts/
import map_check as mc  # noqa: E402

STEP_M = 2.0  # the spacing of the reference line points (MAX_POLYLINE_POINT_DIST of trajdata)
SMOOTH_POINTS = 5  # the moving average over the points (odd; the end points stay)
WIDTH_M = 4.0  # the default lane width: a trail of about two widths of the TartanDrive vehicle (1.58 m)
MIN_WIDTH_M, MAX_WIDTH_M = 2.0, 12.0
MIN_POINTS = 3  # fewer points after the start: no path to map


def _f(v: float) -> str:
    return f"{v:.6f}"


def resample(poses: list, step: float = STEP_M) -> list:
    """(x, y, z) of the poses, one every `step` m of horizontal path, with the last pose."""
    out = [poses[0][1:]]
    for p in poses[1:]:
        if math.hypot(p[1] - out[-1][0], p[2] - out[-1][1]) >= step:
            out.append(p[1:])
    last = poses[-1][1:]
    if out[-1] != last and math.hypot(last[0] - out[-1][0], last[1] - out[-1][1]) > step / 4:
        out.append(last)
    return out


def smooth(pts: list, n: int = SMOOTH_POINTS) -> list:
    """A centred moving average of n points; the window shrinks at the ends, and the end points stay."""
    if n <= 1 or len(pts) <= 2:
        return list(pts)
    h, out = n // 2, [pts[0]]
    for i in range(1, len(pts) - 1):
        k = min(h, i, len(pts) - 1 - i)
        win = pts[i - k : i + k + 1]
        out.append(tuple(sum(p[j] for p in win) / len(win) for j in range(3)))
    return [*out, pts[-1]]


def xodr(pts: list, width: float) -> bytes:
    """The map of one road along pts: <line> geometries, a linear elevation record each, one right driving lane."""
    geoms, elev, s = [], [], 0.0
    for a, b in zip(pts, pts[1:]):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length < 1e-3:
            continue
        hdg = math.atan2(b[1] - a[1], b[0] - a[0])
        geoms.append(
            f'      <geometry s="{_f(s)}" x="{_f(a[0])}" y="{_f(a[1])}" hdg="{_f(hdg)}" length="{_f(length)}">'
            "<line/></geometry>"
        )
        elev.append(f'      <elevation s="{_f(s)}" a="{_f(a[2])}" b="{_f((b[2] - a[2]) / length)}" c="0" d="0"/>')
        s += length
    road = "\n".join(
        [
            f'  <road name="recorded path" length="{_f(s)}" id="1" junction="-1">',
            "    <link/>",
            "    <planView>",
            *geoms,
            "    </planView>",
            "    <elevationProfile>",
            *elev,
            "    </elevationProfile>",
            "    <lanes>",
            f'      <laneOffset s="0" a="{_f(width / 2)}" b="0" c="0" d="0"/>',
            '      <laneSection s="0">',
            '        <center><lane id="0" type="none" level="false"/></center>',
            "        <right>",
            '          <lane id="-1" type="driving" level="false">',
            f'            <width sOffset="0" a="{_f(width)}" b="0" c="0" d="0"/>',
            "          </lane>",
            "        </right>",
            "      </laneSection>",
            "    </lanes>",
            "  </road>",
        ]
    )
    head = '  <header revMajor="1" revMinor="6" name="recorded path" vendor="pai map from-path"/>'
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<OpenDRIVE>\n{head}\n{road}\n</OpenDRIVE>\n'.encode()


def build(scene: dict, start_us: int | None, width: float) -> bytes:
    """The map of a scene of map_check.read_scene() from its rollout start (as `map check`). Unreadable for too few
    poses."""
    start = mc.default_start_us(scene["meta"]) if start_us is None else start_us
    poses = mc.clip_start(scene["poses"], start)  # none for a start after the last pose
    pts = smooth(resample(poses)) if poses else []
    if len(pts) < MIN_POINTS:
        raise mc.Unreadable(f"{len(pts)} path points {STEP_M:g} m apart after the start: no path to map")
    return xodr(pts, width)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("usdz")
    ap.add_argument("out")
    ap.add_argument("--start-us", type=int, help="rollout start after the first rig pose in us (START_OFFSET_US)")
    ap.add_argument("--width", type=float, default=WIDTH_M, help=f"lane width in m (default {WIDTH_M:g})")
    a = ap.parse_args(argv)
    if not MIN_WIDTH_M <= a.width <= MAX_WIDTH_M:
        print(f"map_from_path: --width must be {MIN_WIDTH_M:g} to {MAX_WIDTH_M:g} m (got {a.width:g})", file=sys.stderr)
        return 2
    if not a.out.endswith(".xodr"):  # so that a slip of the two paths cannot overwrite the scene
        print("map_from_path: the map to write must be a .xodr file", file=sys.stderr)
        return 2
    try:
        scene = mc.read_scene(a.usdz)
        data = build(scene, a.start_us, a.width)
        with open(a.out, "wb") as f:
            f.write(data)
        fails, warns, lines = mc.check_scene(scene, data, a.start_us)
    except (mc.Unreadable, OSError) as e:
        print(f"map_from_path: {e}", file=sys.stderr)
        return 2
    print(f"map_from_path: {a.out} ({a.width:g} m lane along the recorded path of {a.usdz})")
    for line in lines:
        print(f"  {line}")
    for rule, text in warns:
        print(f"WARN {rule}: {text}")
    for rule, text in fails:
        print(f"FAIL {rule}: {text}")
    print("FAIL" if fails else "PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
