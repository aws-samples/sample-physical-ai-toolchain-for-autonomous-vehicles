"""Map input for NuRec scenes: scripts/map_check.py replays AlpaSim's MAP route rule on the recorded poses from
START_OFFSET_US, and SCENE_MAP adds a map to the run's copy of the scene. Launch paths:
test_orchestration_backends.py."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from defusedxml.ElementTree import fromstring

import cfn
from helpers import (
    ALPASIM_PIN,
    OWN_SCENE_UUID,
    RIG_Z,
    alpasim_clone,
    batch_launch_env,
    code_only,
    load_module,
    nurec_scene,
    run_bash,
    run_python,
    write_exe,
    xodr_road,
)
from stacks import pins
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
CHECK = ROOT / "scripts/map_check.py"
M = load_module("map_check", CHECK)
AB = load_module("alpasim_batch_map", ROOT / "scripts/alpasim_batch.py")
# a fixed rollout start, so the poses and times do not depend on OWN_SCENE_START_OFFSET_US
START_US = 200_000


def _run(*args: str, default_start: bool = False) -> subprocess.CompletedProcess:
    extra = () if default_start or "--start-us" in map(str, args) else ("--start-us", START_US)
    return run_python("-I", CHECK, *args, *extra, capture_output=True, text=True, timeout=60)


def test_map_check_passes_a_lane_along_the_drive(tmp_path):
    """The CLI's `map check` runs this check. The route ahead continues over the arc for ROUTE_LOOKAHEAD_DISTANCE_M."""
    scene = nurec_scene(tmp_path / "scene.usdz", [float(x) for x in range(61)])
    (tmp_path / "map.xodr").write_text(xodr_road())
    r = _run(scene, tmp_path / "map.xodr")
    assert r.returncode == 0 and r.stdout.rstrip().endswith("PASS"), r.stdout + r.stderr
    assert "poses: 59 from 0.2 s" in r.stdout and "route past the last pose: 90.0 m" in r.stdout
    # without --start-us, the check starts where own_scene.sh does
    r = _run(scene, tmp_path / "map.xodr", default_start=True)
    assert r.returncode == 0 and f"from {M.OWN_SCENE_START_OFFSET_US / 1e6:.1f} s" in r.stdout, r.stdout + r.stderr
    # a run's START_OFFSET_US reproduces its verdict
    r = _run(scene, tmp_path / "map.xodr", "--start-us", 500000)
    assert r.returncode == 0 and "poses: 56 from 0.5 s" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize(
    "xs,xodr,rule,where",
    [
        # out and back on one lane: AlpaSim sorts a lane's projections along it, so the ego's projection can jump
        (
            [float(x) for x in [*range(31), *range(29, -1, -1)]],
            xodr_road(),
            "ROUTE_SNAP",
            "pose 7 (t=900000 us, x=9.00",
        ),
        # a map in another frame: 15 m beside the drive
        ([float(x) for x in range(61)], xodr_road(offset=16.75), "OFF_MAP_THRESHOLD_M", "pose 0 (t=200000 us"),
        (
            [float(x) for x in range(61)],
            xodr_road(second='<spiral curvStart="0" curvEnd="0.01"/>'),
            "GEOMETRY",
            "<spiral>",
        ),
        (
            [float(x) for x in range(61)],
            xodr_road(header="<geoReference><![CDATA[+proj=tmerc +lat_0=48.1 +lon_0=11.5]]></geoReference>"),
            "GEO_REFERENCE",
            "+lat_0=48.1",
        ),
    ],
)
def test_map_check_fails_with_the_rule_and_the_pose(tmp_path, xs, xodr, rule, where):
    scene = nurec_scene(tmp_path / "scene.usdz", xs)
    (tmp_path / "map.xodr").write_text(xodr)
    r = _run(scene, tmp_path / "map.xodr")
    assert r.returncode == 1 and r.stdout.rstrip().endswith("FAIL"), r.stdout + r.stderr
    fail = next(line for line in r.stdout.splitlines() if line.startswith("FAIL "))
    assert fail.startswith(f"FAIL {rule}: ") and where in fail, fail


def _winding_scene(path: Path, n: int = 300, jitter: float = 0.0) -> Path:
    """Poses at 10 Hz along a winding, sloped trail, with an optional lateral jitter."""
    mats = []
    for k in range(n):
        s = 0.3 * k
        x, y = s, 12.0 * math.sin(s / 25.0) + jitter * math.sin(1.7 * k)
        h = math.atan2(12.0 / 25.0 * math.cos(s / 25.0), 1.0)
        mats.append(
            [
                [math.cos(h), -math.sin(h), 0.0, x],
                [math.sin(h), math.cos(h), 0.0, y],
                [0.0, 0.0, 1.0, RIG_Z + 0.05 * s],
                [0, 0, 0, 1],
            ]
        )
    return nurec_scene(path, [0.0] * n, rig={"T_rig_worlds": mats})


@pytest.mark.parametrize("jitter", [0.0, 0.3])
def test_map_from_path_writes_a_lane_along_the_drive_that_the_check_passes(tmp_path, jitter):
    scene = _winding_scene(tmp_path / "scene.usdz", jitter=jitter)
    out = tmp_path / "path.xodr"
    r = run_python(
        "-I", ROOT / "scripts/map_from_path.py", scene, out, "--start-us", 1_000_000, "--width", 4,
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert r.returncode == 0 and r.stdout.rstrip().endswith("PASS"), r.stdout + r.stderr
    root = fromstring(out.read_text())
    (road,) = root.findall("road")
    assert root.find("header/geoReference") is None and {g[0].tag for g in road.findall("planView/geometry")} == {
        "line"
    }
    (lane,) = road.findall("lanes/laneSection/right/lane")
    assert lane.get("type") == "driving" and float(lane.find("width").get("a")) == 4.0
    assert float(road.find("lanes/laneOffset").get("a")) == 2.0
    assert len(road.findall("elevationProfile/elevation")) == len(road.findall("planView/geometry"))
    assert _run(scene, out, "--start-us", 1_000_000).returncode == 0
    bad = run_python(
        "-I", ROOT / "scripts/map_from_path.py", scene, out, "--width", 30, capture_output=True, text=True, timeout=60
    )  # fmt: skip
    assert bad.returncode == 2 and "--width must be" in bad.stderr


def test_map_from_path_refuses_a_map_path_that_is_no_xodr_and_a_start_after_the_drive(tmp_path):
    """The scene given as the map path stays as it was."""
    scene = _winding_scene(tmp_path / "scene.usdz")
    before = scene.read_bytes()
    r = run_python("-I", ROOT / "scripts/map_from_path.py", scene, scene, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and ".xodr" in r.stderr and scene.read_bytes() == before, r.stderr
    out = tmp_path / "path.xodr"
    r = run_python(
        "-I", ROOT / "scripts/map_from_path.py", scene, out, "--start-us", 10**12, capture_output=True, text=True,
        timeout=60,
    )  # fmt: skip
    assert r.returncode == 2 and "no path to map" in r.stderr and not out.exists(), r.stderr


RIG_BBOX = {"centroid": [1.4, 0.0, 0.45], "dim": [4.8, 2.0, 1.5], "rot": [0.0, 0.0, 0.0]}


def _ring_xodr(radius: float = 10.0) -> str:
    """Two half-circle roads counter-clockwise from (radius, 0), each the other's successor and predecessor."""
    half = math.pi * radius

    def road(rid: int, other: int, x: float, hdg: float) -> str:
        return f"""  <road id="{rid}" length="{half!r}" junction="-1">
    <link><predecessor elementType="road" elementId="{other}" contactPoint="end"/>
      <successor elementType="road" elementId="{other}" contactPoint="start"/></link>
    <planView>
      <geometry s="0" x="{x!r}" y="0" hdg="{hdg!r}" length="{half!r}"><arc curvature="{1 / radius!r}"/></geometry>
    </planView>
    <elevationProfile><elevation s="0" a="{RIG_Z}" b="0" c="0" d="0"/></elevationProfile>
    <lanes>
      <laneOffset s="0" a="1.75" b="0" c="0" d="0"/>
      <laneSection s="0">
        <center><lane id="0" type="none"/></center>
        <right><lane id="-1" type="driving"><link><predecessor id="-1"/><successor id="-1"/></link>
          <width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></right>
      </laneSection>
    </lanes>
  </road>
"""

    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<OpenDRIVE>\n  <header revMajor="1" revMinor="6"/>\n'
        f"{road(1, 2, radius, math.pi / 2)}{road(2, 1, -radius, -math.pi / 2)}</OpenDRIVE>\n"
    )


def _ring_scene(path: Path, metres: int, radius: float = 10.0) -> Path:
    """Poses every metre round the ring of _ring_xodr."""
    mats = []
    for k in range(metres + 1):
        th, h = k / radius, k / radius + math.pi / 2
        mats.append(
            [
                [math.cos(h), -math.sin(h), 0.0, radius * math.cos(th)],
                [math.sin(h), math.cos(h), 0.0, radius * math.sin(th)],
                [0.0, 0.0, 1.0, RIG_Z],
                [0, 0, 0, 1],
            ]
        )
    return nurec_scene(path, [0.0] * (metres + 1), rig={"T_rig_worlds": mats})


@pytest.mark.parametrize(
    "metres,needles",
    [
        # 15 m: past the recording, the route goes round the ring and passes the rollout start again
        (
            15,
            [
                "the route 62.8 m along, in its continuation past the recording along road 1 lane -1 (lane link road 2 "
                "lane -1 -> road 1 lane -1)",
                "cutting that lane link",
            ],
        ),
        # 1.3 laps: the recording itself comes back over its start
        (
            80,
            [
                "the route 62.7 m along, in the recording's own stretch where the drive comes back at pose 61 "
                "(t=6300000 us",
                "only another rollout start (START_OFFSET_US)",
            ],
        ),
    ],
)
def test_route_snap_names_the_continuation_or_the_recording(tmp_path, metres, needles):
    """AlpaSim projects the ego onto the nearest segment of the whole route, so a route back past the ego fails."""
    scene = _ring_scene(tmp_path / "scene.usdz", metres)
    (tmp_path / "map.xodr").write_text(_ring_xodr())
    r = _run(scene, tmp_path / "map.xodr")
    assert r.returncode == 1 and r.stdout.rstrip().endswith("FAIL"), r.stdout + r.stderr
    fail = next(line for line in r.stdout.splitlines() if line.startswith("FAIL "))
    assert fail.startswith("FAIL ROUTE_SNAP: at pose 0 (t=200000 us") and "the ego is 0.0 m along the route" in fail
    assert all(n in fail for n in needles), fail
    assert r.stdout.count("FAIL ") == 1, r.stdout


@pytest.mark.parametrize(
    "xodr,sides,bad",
    [
        (xodr_road(), None, 0),
        # the lane 1 m to the left: the right side of the 2 m box sticks out of the 3.5 m lane all along
        (xodr_road(offset=2.75), "right", 42),
        # the lane ends 1 m past the last pose: the box's front leaves it for the last three poses
        (
            xodr_road()
            .replace('length="100"><line/>', 'length="61"><line/>')
            .replace(
                '\n      <geometry s="100" x="100" y="0" hdg="0" length="50"><arc curvature="0.01"/></geometry>', ""
            ),
            "front",
            3,
        ),
    ],
)
def test_lane_union_warns_where_the_recorded_box_leaves_the_lanes(tmp_path, xodr, sides, bad):
    """AlpaSim scores the ego box against the lanes within 6 m. A recorded box outside them skews offroad and
    min_distance_to_lane_boundary_m, so the check warns and still passes."""
    scene = nurec_scene(tmp_path / "scene.usdz", [float(x) for x in range(61)], rig={"rig_bbox": RIG_BBOX})
    (tmp_path / "map.xodr").write_text(xodr)
    r = _run(scene, tmp_path / "map.xodr")
    assert r.returncode == 0 and r.stdout.rstrip().endswith("PASS"), r.stdout + r.stderr
    assert (
        f"ego box inside the lanes within OFFROAD_LANE_RADIUS_M 6 m: {42 - bad} of 42 scored pose(s) (rig_bbox "
        f"4.8 x 2 m, from 1.7 s after the rollout start)" in r.stdout
    ), r.stdout
    warn = [line for line in r.stdout.splitlines() if line.startswith("WARN LANE_UNION: ")]
    if sides is None:
        assert "WARN" not in r.stdout and "route snap: none over 59 pose(s)" in r.stdout, r.stdout
        return
    first = {"front": "pose 56 (t=5800000 us", "right": "pose 17 (t=1900000 us"}[sides]
    assert len(warn) == 1 and f"at {bad} of 42 scored pose(s), first at {first}" in warn[0], warn
    assert f"(the {sides} of the box out), last at pose 58 (t=6000000 us" in warn[0], warn
    # without a rig_bbox the scorer's box is a runtime override: not checked
    plain = nurec_scene(tmp_path / "plain.usdz", [float(x) for x in range(61)])
    r = _run(plain, tmp_path / "map.xodr")
    assert "WARN LANE_UNION" not in r.stdout and "not checked (no rig_bbox" in r.stdout, r.stdout


def test_map_check_constants_are_alpasims():
    """The scored window starts at the shortest force-GT of AlpaSim's driver configs."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(p: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{p}"], capture_output=True, text=True, check=True
        ).stdout

    assert f"ROUTE_LOOKAHEAD_DISTANCE_M: float = {M.ROUTE_LOOKAHEAD_DISTANCE_M}" in show(
        "src/runtime/alpasim_runtime/route_generator.py"
    )
    poly = show("src/utils_rs/src/polyline.rs")
    assert float(re.search(r"if segment_length < ([0-9.e-]+) \{", poly).group(1)) == M.DEGENERATE_SEGMENT_M
    assert "if distance < min_distance {" in poly  # the nearest segment of the whole route, the first on a tie
    assert f"max_dist={M.OFFROAD_LANE_RADIUS_M:g}, max_heading_error=2 * np.pi" in show(
        "src/eval/src/eval/scorers/offroad.py"
    )
    config = show("src/wizard/configs/base_config.yaml")
    assert f"vehicle_corner_roundness: {M.VEHICLE_CORNER_ROUNDNESS}\n" in config
    assert f"vehicle_shrink_factor: {M.VEHICLE_SHRINK_FACTOR}\n" in config
    assert int(re.search(r"^    force_gt_duration_us: ([0-9_]+)", config, re.M).group(1)) == M.FORCE_GT_DURATION_US
    names = subprocess.run(
        [
            "git",
            "-C",
            str(clone),
            "ls-tree",
            "-r",
            "--name-only",
            ALPASIM_PIN,
            "--",
            "src/wizard/configs/driver",
            "plugins",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    held = [
        int(v)
        for n in names.split()
        if n.endswith(".yaml")
        for v in re.findall(r"force_gt_duration_us: ([0-9_]+)", show(n))
    ]
    assert held and min(held) >= M.FORCE_GT_DURATION_US, held


def _data_offsets(path: Path) -> dict[str, int]:
    with open(path, "rb") as f, zipfile.ZipFile(path) as z:
        out = {}
        for i in z.infolist():
            f.seek(i.header_offset)
            n, m = struct.unpack("<HH", f.read(30)[26:30])
            out[i.filename] = i.header_offset + 30 + n + m
        return out


def test_add_writes_the_map_and_keeps_every_other_entry(tmp_path):
    """--add keeps every other member's bytes and place: later scorers read them. USDZ data starts on 64-byte bounds."""
    extra = {"pai/goal_bank.json": b'{"goals": [1, 2]}', "assets/a.ply": bytes(range(256)) * 9, "extra_dir/": None}
    src = nurec_scene(tmp_path / "src.usdz", [float(x) for x in range(61)], extra=extra)
    scene = tmp_path / "scene.usdz"
    shutil.copy(src, scene)
    xodr = xodr_road().encode()
    (tmp_path / "map.xodr").write_bytes(xodr)
    r = _run(scene, tmp_path / "map.xodr", "--add")
    assert r.returncode == 0 and "T_world_base identity written" in r.stdout, r.stdout + r.stderr
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(scene) as b:
        assert b.namelist() == [*a.namelist(), "map.xodr"]
        for name in a.namelist():
            if name != "rig_trajectories.json":
                assert b.read(name) == a.read(name), name
        assert b.read("map.xodr") == xodr and b.getinfo("map.xodr").compress_type == zipfile.ZIP_STORED
        rig = json.loads(b.read("rig_trajectories.json"))
        assert rig["T_world_base"] == M.IDENTITY
        assert rig["rig_trajectories"] == json.loads(a.read("rig_trajectories.json"))["rig_trajectories"]
        assert b.testzip() is None
    assert all(o % 64 == 0 for o in _data_offsets(scene).values())
    # again: T_world_base is kept and map.xodr replaced in place
    before = zipfile.ZipFile(scene).read("rig_trajectories.json")
    (tmp_path / "map.xodr").write_bytes(xodr.replace(b'a="3.5"', b'a="3.6"'))
    r = _run(scene, tmp_path / "map.xodr", "--add")
    assert r.returncode == 0 and "T_world_base kept, map.xodr replaced" in r.stdout, r.stdout + r.stderr
    with zipfile.ZipFile(scene) as b:
        assert b.namelist() == [*zipfile.ZipFile(src).namelist(), "map.xodr"]
        assert b.read("rig_trajectories.json") == before and b'a="3.6"' in b.read("map.xodr")


@pytest.mark.parametrize(
    "extra,twb,rule",
    [
        ({"clipgt/lanes.parquet": b"x"}, None, "MAP_DIRS"),
        ({}, [[1, 0], [0, 1]], "T_WORLD_BASE"),
    ],
)
def test_scene_rules_refuse_before_any_write(tmp_path, extra, twb, rule):
    """AlpaSim reads map_data/, clipgt/ and fastmap/ before map.xodr, and its map loader raises without a 4x4
    T_world_base."""
    scene = nurec_scene(tmp_path / "scene.usdz", [float(x) for x in range(61)], extra=extra, twb=twb)
    before = scene.read_bytes()
    (tmp_path / "map.xodr").write_text(xodr_road())
    r = _run(scene, tmp_path / "map.xodr", "--add")
    assert r.returncode == 1 and f"FAIL {rule}: " in r.stdout, r.stdout + r.stderr
    assert scene.read_bytes() == before


def test_unreadable_inputs_exit_2(tmp_path):
    scene = nurec_scene(tmp_path / "scene.usdz", [0.0, 1.0])
    (tmp_path / "dtd.xodr").write_text('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><OpenDRIVE/>')
    r = _run(scene, tmp_path / "dtd.xodr")
    assert r.returncode == 2 and "DTD" in r.stderr, r.stdout + r.stderr
    (tmp_path / "not.usdz").write_text("x")
    assert _run(tmp_path / "not.usdz", tmp_path / "dtd.xodr").returncode == 2


def test_a_python_without_defusedxml_is_unreadable_not_a_rule_failure(monkeypatch):
    """The callers read exit 1 as a refused map, so this is exit 2."""
    monkeypatch.setitem(sys.modules, "defusedxml", None)  # import defusedxml then raises ImportError
    with pytest.raises(M.Unreadable, match="defusedxml is not installed for .*pip install -e ."):
        M.parse_xml(xodr_road(), "the map")


def _own_scene(
    tmp_path: Path,
    xodr: str,
    env: dict | None = None,
    scene_extra: dict | None = None,
    overrides: tuple[str, ...] = (),
    rig: dict | None = None,
    scene_id: str = "own-scene-1",
) -> tuple[subprocess.CompletedProcess, Path]:
    """prepare_own_scene on a stub S3 with the scene and `xodr`. Prints its variables, then OWN_SCENE_ARGS by line.
    `env` None sets SCENE_MAP to that map. `overrides` come after OWN_SCENE_ARGS, as WIZ_EXTRA does."""
    stub, s3, out = tmp_path / "stub", tmp_path / "s3", tmp_path / "own"
    stub.mkdir(parents=True)
    (s3 / "runs/nurec/r1").mkdir(parents=True)
    (s3 / "datasets/maps/a").mkdir(parents=True)
    nurec_scene(
        s3 / "runs/nurec/r1/last.usdz", [float(x) for x in range(61)], extra=scene_extra, rig=rig, scene_id=scene_id
    )
    (s3 / "datasets/maps/a/map.xodr").write_text(xodr)
    write_exe(stub, "aws", '[ "$1 $2" = "s3 cp" ] || exit 2\ncp "$FAKE_S3/${3#s3://b/}" "$4"\n')
    script = (
        '. "$OWN"; phase() { echo "[PHASE] $*"; }; prepare_own_scene s3://b/runs/nurec/r1/last.usdz "$DIR" "$@"; '
        'rc=$?; printf "%s\\n" "START=$START_OFFSET_US PENDING=$OWN_START_PENDING" "SHA=$OWN_MAP_SHA256" '
        '"HAS_MAP=$OWN_SCENE_HAS_MAP" "EGO=$OWN_EGO_BOX" "${OWN_SCENE_ARGS[@]}"; '
        "exit $rc"
    )
    r = subprocess.run(
        ["bash", "-c", script, "_", *overrides],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin:/usr/sbin:/sbin",
            "FAKE_S3": str(s3),
            "OWN": str(ROOT / "scripts/own_scene.sh"),
            "DIR": str(out),
            **({"SCENE_MAP": "s3://b/datasets/maps/a/map.xodr"} if env is None else env),
        },
    )
    return r, out / "scene.usdz"


def test_own_scene_adds_a_checked_map(tmp_path):
    """The identity T_world_base keeps the MAP routes and scene score. A map that fails the check stops the
    preparation and is still recorded by sha256."""
    xodr = xodr_road()
    r, copy = _own_scene(tmp_path, xodr)
    assert r.returncode == 0 and "added as map.xodr: MAP routes" in r.stdout, r.stdout + r.stderr
    with zipfile.ZipFile(copy) as z:
        assert z.read("map.xodr") == xodr.encode()
        assert json.loads(z.read("rig_trajectories.json"))["T_world_base"] == M.IDENTITY
    assert f"SHA={hashlib.sha256(xodr.encode()).hexdigest()}" in r.stdout.splitlines()
    assert f"START={M.OWN_SCENE_START_OFFSET_US} PENDING=1" in r.stdout.splitlines()
    assert "route_generator_type=RECORDED" not in r.stdout and "scene_score.enabled=false" not in r.stdout
    bad = xodr_road(offset=16.75)
    r, copy = _own_scene(tmp_path / "bad", bad)
    assert r.returncode == 1 and "FAIL OFF_MAP_THRESHOLD_M" in r.stdout and "FAIL: map check of" in r.stdout, r.stdout
    assert f"SHA={hashlib.sha256(bad.encode()).hexdigest()}" in r.stdout.splitlines()
    assert "map.xodr" not in zipfile.ZipFile(copy).namelist()


def test_own_scene_says_when_alpasim_would_have_no_ego_box(tmp_path):
    """AlpaSim refuses a scene with neither runtime.simulation_config.vehicle nor rig_bbox (INVALID_SCENE). The
    message comes before any GPU work."""
    r, _ = _own_scene(tmp_path / "none", xodr_road(), env={})
    assert r.returncode == 0 and "EGO=0" in r.stdout and "has no ego box" in r.stdout, r.stdout + r.stderr
    box = {"centroid": [1.4, 0.0, 0.75], "dim": [4.8, 1.9, 1.5], "rot": [0.0, 0.0, 0.0]}
    assert "EGO=1" in _own_scene(tmp_path / "box", xodr_road(), env={}, rig={"rig_bbox": box})[0].stdout
    vehicle = "++runtime.simulation_config.vehicle={aabb_x_m:4.8,aabb_y_m:1.9,aabb_z_m:1.5,aabb_x_offset_m:-1.0}"
    assert "EGO=1" in _own_scene(tmp_path / "override", xodr_road(), env={}, overrides=(vehicle,))[0].stdout


def test_own_scene_counts_the_tracks_that_alpasim_can_load_as_other_road_users(tmp_path):
    """AlpaSim loads a track with 3 s or more of poses from the rollout start to the last rig pose. At 0 tracks it
    warns, because the collision gates are then NO_ACTORS, and never stops the run."""

    def tracks(*spans):
        return {"seq": {"tracks_data": {"tracks_timestamps_us": [list(range(a, b + 1, 100_000)) for a, b in spans]}}}

    script = (
        '. "$1"; phase() { echo "[PHASE] $*"; }; OWN_ID=own-scene-1 START_OFFSET_US=600000; '
        'own_scene_tracks "$2"; rc=$?; echo "TRACKS=$OWN_SCENE_TRACKS"; exit $rc'
    )
    # 0-6 s of rig poses: 1-5 s counts, 0-2 s has 1.4 s after the start, 5.5-9 s has 0.5 s before the last pose
    for name, spans, want in (
        ("some", [(1_000_000, 5_000_000), (0, 2_000_000), (5_500_000, 9_000_000)], "1"),
        ("none", [], "0"),
    ):
        scene = nurec_scene(tmp_path / f"{name}.usdz", [float(x) for x in range(61)], tracks=tracks(*spans))
        r = run_bash(script, ROOT / "scripts/own_scene.sh", scene, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0 and f"TRACKS={want}" in r.stdout, r.stdout + r.stderr
        assert ("NO_ACTORS" in r.stdout) == (want == "0")


def test_a_nurec_run_records_the_tracks_of_its_scene_by_class(tmp_path):
    """The count covers the whole recording, an unknown class is other, and an unreadable scene only warns."""
    td = {
        "tracks_timestamps_us": [
            list(range(a, b + 1, 100_000)) for a, b in ((0, 4_000_000), (1_000_000, 5_000_000), (0, 2_000_000))
        ],
        "tracks_label_class": ["automobile", "bad class!", "pedestrian"],
    }
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(stub, "aws", 'cp "$OWN" "$4"\n')  # aws s3 cp s3://…/code/scripts/own_scene.sh <file> --quiet
    func = re.search(r"^nurec_scene_tracks\(\) \{.*?^\}", (ROOT / "scripts/run_nurec.sh").read_text(), re.S | re.M)
    script = (
        'run_record() { echo "record $*"; }; phase() { echo "phase $*"; }\n'
        + func.group(0)
        + '\nWORK=$1 BUCKET=b\nnurec_scene_tracks "$2"\n'
    )
    env = {"PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin", "OWN": str(ROOT / "scripts/own_scene.sh")}
    for name, tracks, want in (
        (
            "some",
            {"seq": {"tracks_data": td}},
            ["record param scene_tracks 2", "record param scene_tracks_by_class automobile:1,other:1"],
        ),
        ("none", {}, ["record param scene_tracks 0"]),
    ):
        scene = nurec_scene(tmp_path / f"{name}.usdz", [float(x) for x in range(61)], tracks=tracks)
        r = run_bash(script, tmp_path, scene, capture_output=True, text=True, timeout=30, env=env)
        assert [x for x in r.stdout.splitlines() if x.startswith("record")] == want, r.stdout + r.stderr
        assert ("NO_ACTORS" in r.stdout) == (name == "none")
        # tracks went in and none came out: the log says so
        r = run_bash(
            "TRACKS_IN=automobile:3\n" + script, tmp_path, scene, capture_output=True, text=True, timeout=30, env=env
        )
        assert ("the sequence has tracks (automobile:3)" in r.stdout) == (name == "none"), r.stdout
    (tmp_path / "bad.usdz").write_bytes(b"not a zip")
    r = run_bash(script, tmp_path, tmp_path / "bad.usdz", capture_output=True, text=True, timeout=30, env=env)
    assert r.returncode == 0 and "record param" not in r.stdout and "cannot count the tracks" in r.stdout, r.stdout


def _render(fn: str, *args: str) -> str:
    """Run an own_scene.sh render function and print its return code, OWN_* choices and overrides."""
    script = (
        '. "$1"; phase() { echo "[PHASE] $*"; }; OWN_SCENE_ARGS=(); "${@:2}"; rc=$?; printf "%s\\n" "RC=$rc" '
        '"CAMERAS=${OWN_CAMERAS:-}" "EGO_MASK=${OWN_EGO_MASK:-}" "${OWN_SCENE_ARGS[@]}"; exit $rc'
    )
    return subprocess.run(
        ["bash", "-c", script, "_", str(ROOT / "scripts/own_scene.sh"), fn, *args],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout


def test_an_own_scene_renders_without_the_hood_of_nvidias_test_car():
    """AlpaSim's base_config.yaml pastes the Hyperion car's hood over every frame. A wizard override wins."""
    assert _render("own_scene_ego_mask", "a=1").splitlines()[-2:] == [
        "EGO_MASK=off",
        "runtime.simulation_config.ego_mask_rig_config_id=null",
    ]
    out = _render("own_scene_ego_mask", "runtime.simulation_config.ego_mask_rig_config_id=hyperion_8_1")
    assert "EGO_MASK=wiz_extra" in out and "=null" not in out, out


def test_an_own_scene_renders_each_camera_at_its_size_in_the_scene(tmp_path):
    """The driver configs render at NVIDIA's 1080x1900. The scene's size is set by index, so the driver's camera,
    frame interval and shutter stay."""

    def scene(w: int, h: int) -> str:
        cal = {
            "camera_front_wide_120fov@seq": {
                "logical_sensor_name": "camera_front_wide_120fov",
                "camera_model": {"type": "opencv-pinhole", "parameters": {"resolution": [w, h]}},
            }
        }
        with zipfile.ZipFile(path := tmp_path / f"{w}x{h}.usdz", "w") as z:
            z.writestr("rig_trajectories.json", json.dumps({"camera_calibrations": cal, "rig_trajectories": []}))
        return str(path)

    out = _render("own_scene_cameras", scene(640, 480), "alpamayo1_5_1cam", "a=1")
    cameras = "CAMERAS=camera_front_wide_120fov=640x480"  # pragma: allowlist secret  a camera name and its size
    assert "RC=0" in out and cameras in out, out
    assert out.splitlines()[-2:] == [
        "runtime.simulation_config.cameras.0.height=480",
        "runtime.simulation_config.cameras.0.width=640",
    ]
    out = _render("own_scene_cameras", scene(512, 288), "alpamayo1_5_1cam")
    assert "RC=1" in out and "takes frames of at least 576x320" in out and "cameras.0" not in out, out
    # VaVAM's own 16:9 camera at 640x480 would give 853x480 frames, too narrow for its 288x512 crop: it keeps its size
    out = _render("own_scene_cameras", scene(640, 480), "vavam")
    assert "RC=0" in out and "CAMERAS=driver" in out and "cameras.0" not in out, out
    out = _render(
        "own_scene_cameras", scene(640, 480), "alpamayo1_5_1cam", "runtime.simulation_config.cameras=[{height:720}]"
    )
    assert "CAMERAS=wiz_extra" in out and "cameras.0" not in out, out


def test_a_front_camera_of_another_name_drives_the_one_camera_edge_driver(tmp_path):
    """A Boreas camera_front maps to front wide, and front tele is the 30-degree centre crop of its lens."""
    cal = {
        "camera_front@seq": {
            "logical_sensor_name": "camera_front",
            "camera_model": {
                "type": "opencv-pinhole",
                "parameters": {"resolution": [2448, 1600], "focal_length": [1440.0, 1447.0]},
            },
        }
    }
    with zipfile.ZipFile(scene := tmp_path / "scene.usdz", "w") as z:
        z.writestr(
            "rig_trajectories.json",
            json.dumps(
                {
                    "camera_calibrations": cal,
                    "rig_trajectories": [{"cameras_frame_timestamps_us": {"camera_front@seq": [[0, 30_000]]}}],
                }
            ),
        )
    script = (
        '. "$1"; phase() { echo "[PHASE] $*"; }; OWN_SCENE_ARGS=(); FRONT_CAMERA=$3; '
        'own_scene_check_cameras "$2" "--driver $4" "$(own_scene_driver_cameras "$4")" '
        '&& own_scene_front_camera "$2" "$4" && own_scene_cameras "$2" "$4"; rc=$?; '
        'printf "%s\\n" "RC=$rc" "LENS=${OWN_FRONT_LENS:-}" "CROP=${A2E_TELE_CROP:-}" "MAP=${A2E_CAMERA_MAP:-}" '
        '"${OWN_SCENE_ARGS[@]}"'
    )

    def run(camera: str, driver: str = "alpamayo2_edge_1cam") -> list[str]:
        r = run_bash(script, ROOT / "scripts/own_scene.sh", scene, camera, driver, capture_output=True, text=True)
        return r.stdout.splitlines()

    out = run("camera_front")
    crop = f"{2 * 1440 * math.tan(math.radians(15)) / 2448:.4f}"
    assert [x for x in out if not x.startswith("[PHASE]")] == [
        "RC=0",
        "LENS=opencv-pinhole",
        f"CROP={crop}",
        "MAP=camera_front",
        "runtime.simulation_config.cameras.0.logical_id=camera_front",
        "driver.inference.use_cameras=[camera_front]",
        "eval.scorers.image.camera_logical_id=camera_front",
        "eval.video.camera_id_to_render=camera_front",
        "runtime.simulation_config.cameras.0.height=1600",
        "runtime.simulation_config.cameras.0.width=2448",
    ], out
    # VaVAM needs camera_front_wide_120fov: the check names the other driver
    out = run("camera_front", "vavam")
    assert "RC=1" in out and "MAP=" in out and any("--driver alpamayo2_edge_1cam --front-camera" in x for x in out), out
    out = run("camera_rear")
    assert "RC=1" in out and any("needs the cameras camera_rear" in x for x in out), out
    # the six-camera driver needs its rear cameras
    out = run("", "alpamayo2_edge")
    assert "RC=1" in out and any("camera_rear_left_70fov camera_rear_right_70fov" in x for x in out), out
    # RENDERER=omnidreams: the same crop, no camera map or overrides, as scene.py renames the camera
    # (generative-simulation.md D35)
    r = run_bash(
        '. "$1"; phase() { :; }; OWN_SCENE_ARGS=(); own_scene_front_lens "$2" camera_front; '
        'printf "%s\\n" "$OWN_FRONT_LENS $A2E_TELE_CROP" "MAP=${A2E_CAMERA_MAP:-}" "${OWN_SCENE_ARGS[@]}"',
        ROOT / "scripts/own_scene.sh",
        scene,
        capture_output=True,
        text=True,
    )
    assert r.stdout.splitlines() == [f"opencv-pinhole {crop}", "MAP="], r.stdout + r.stderr


def test_the_camera_order_of_each_driver_is_its_config():
    """own_scene_cameras sets the cameras by index, so the order must be the config's. own_scene_min_hw is AlpaSim's
    MIN_FRAME_HW."""

    def sh(fn: str, driver: str) -> list[str]:
        return subprocess.run(
            ["bash", "-c", '. "$1"; "$2" "$3"', "_", str(ROOT / "scripts/own_scene.sh"), fn, driver],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.split()

    ids = lambda text: [c["logical_id"] for c in yaml.safe_load(text)["runtime"]["simulation_config"]["cameras"]]
    a2e = ROOT / "scripts/alpasim_a2e_driver/plugin/pai_alpamayo2_edge/configs/driver"
    for d in ("alpamayo2_edge", "alpamayo2_edge_1cam"):
        # AlpaSim ships its own alpamayo2_edge: this plugin's config of it is pai_alpamayo2_edge
        name = "pai_alpamayo2_edge" if d == "alpamayo2_edge" else d
        assert sh("own_scene_render_cameras", d) == ids((a2e / f"{name}_configs.yaml").read_text()), d
    a2er = ROOT / "scripts/alpasim_a2er_driver/plugin/pai_a2e_robotics/configs/driver/a2e_robotics_1cam_configs.yaml"
    assert sh("own_scene_render_cameras", "a2e_robotics_1cam") == ids(a2er.read_text())
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(p: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{p}"], capture_output=True, text=True, check=True
        ).stdout

    for d, f in (
        ("alpamayo1", "driver/alpamayo_configs"),
        ("alpamayo1_5", "driver/alpamayo_configs"),
        ("alpamayo1_5_cfg_guidance", "driver/alpamayo_configs"),
        ("alpamayo2", "driver/alpamayo_configs"),
        ("alpamayo1_5_1cam", "cameras/1cam_1080"),
    ):
        assert sh("own_scene_render_cameras", d) == ids(show(f"src/wizard/configs/{f}.yaml")), d
    # vavam lists none: each of its extra_cameras has its own size, which own_scene_cameras keeps
    vavam = show("src/wizard/configs/driver/vavam_configs.yaml")
    extra = [c["logical_id"] for c in yaml.safe_load(vavam)["runtime"]["extra_cameras"] if c.get("resolution_hw")]
    assert sh("own_scene_render_cameras", "vavam") == [] and extra == ids(vavam)
    mh, mw = sh("own_scene_min_hw", "alpamayo1_5")
    assert f"MIN_FRAME_HW: tuple[int, int] = ({mh}, {mw})" in show(
        "src/driver/src/alpasim_driver/models/alpamayo_base.py"
    )


def test_own_scene_refuses_a_scene_id_that_is_not_a_plain_name(tmp_path):
    """scene_id comes from whoever wrote the USDZ. A quote or interpolation in it would change the clip catalog, the
    suite and AlpaGym's Hydra overrides."""
    r, copy = _own_scene(tmp_path / "ok", xodr_road(), env={})
    d = copy.parent.resolve().with_name(copy.parent.name + ".pai-own-scene")
    assert r.returncode == 0 and (d / "pai_own_scene.csv").read_text().splitlines() == [
        "clip_id,uuid,event_t0_us",
        f"own-scene-1,{OWN_SCENE_UUID},AUTO",
    ], r.stdout
    assert f"scenes.suite_configs=[{{csv_path:'{d}/pai_own_scene.csv',t0_offset_us:0}}]" in r.stdout.splitlines()
    r, _ = _own_scene(tmp_path / "bad", xodr_road(), env={}, scene_id="x'],a=${oc.env:HOME},b=['y")
    assert r.returncode == 1 and "FAIL: scene_id in metadata.yaml" in r.stdout, r.stdout + r.stderr
    assert "scenes.suite_configs" not in r.stdout and "oc.env" not in r.stdout


def test_own_scene_catalog_row_is_the_wizards_local_row(tmp_path):
    """The row of AlpaSim's scan_local_usdz_directory, so USDZManager links the file as a local artifact outside
    scenes.local_usdz_dir mode."""
    r, copy = _own_scene(tmp_path, xodr_road(), env={})
    d = copy.parent.resolve().with_name(copy.parent.name + ".pai-own-scene")
    rows = list(csv.DictReader((d / "clip_catalog.csv").open()))
    assert r.returncode == 0 and len(rows) == 1, r.stdout
    assert list(rows[0]) == [
        "uuid",
        "clip_id",
        "nre_version_string",
        "path",
        "last_modified",
        "artifact_repository",
        "hf_revision",
    ]
    assert {k: rows[0][k] for k in ("uuid", "clip_id", "path", "artifact_repository", "hf_revision")} == {
        "uuid": OWN_SCENE_UUID,
        "clip_id": "own-scene-1",
        "path": str(copy.resolve()),
        "artifact_repository": "local",
        "hf_revision": "",
    }
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", rows[0]["last_modified"])
    assert f"scenes.clip_catalog_csvs=['{d}/clip_catalog.csv']" in r.stdout.splitlines()
    clone = alpasim_clone()
    if clone is not None:  # the columns and values of the pinned wizard's own scan
        sceneset = subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:src/wizard/alpasim_wizard/scenes/sceneset.py"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        scan = sceneset[sceneset.index("def scan_local_usdz_directory") : sceneset.index("class USDZManager")]
        for k in rows[0]:
            assert f'"{k}":' in scan, k
        assert '"artifact_repository": "local"' in scan and '"hf_revision": ""' in scan
        assert (
            "elif repository == ArtifactRepository.LOCAL:" in sceneset
            and "self._link_local_artifact(uuid, path)" in sceneset
        )


def _start_resolve(tmp_path, start: str, cfg: str, end_us: int = 20_000_000):
    """own_scene_start_resolve with a fake wizard composition that prints `cfg` (force_gt n_sim_steps control_step)."""
    usdz = tmp_path / "own" / "scene.usdz"
    usdz.parent.mkdir(parents=True)
    nurec_scene(usdz, [0.0, 1.0], end_us=end_us)
    fake = tmp_path / "fakepy"
    fake.write_text(f'#!/bin/sh\necho "OWN_START_CFG {cfg}"\necho "$@" > "$(dirname "$0")/args"\n')
    fake.chmod(0o755)
    script = (
        '. "$OWN"; phase() { echo "[PHASE] $*"; }; USDZ_DIR="$D"; OWN_SCENE_ARGS=(); own_scene_suite_files "$D" || exit 1; '
        f"START_OFFSET_US={start}; OWN_START_PENDING=1; "
        'own_scene_start_resolve "$FAKE" -- a=1 b=2; rc=$?; printf "ARGS %s\\n" "${OWN_START_ARGS[@]}"; exit $rc'
    )
    r = run_bash(
        script,
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
            "OWN": str(ROOT / "scripts/own_scene.sh"),
            "D": str(usdz.parent),
            "FAKE": str(fake),
        },
    )
    suite = (
        (usdz.parent.resolve().with_name(usdz.parent.name + ".pai-own-scene") / "pai_own_scene.csv")
        .read_text()
        .splitlines()
    )
    return r, suite, (tmp_path / "args").read_text() if (tmp_path / "args").exists() else ""


def test_an_explicit_start_is_the_suites_event_t0_plus_the_force_gt_duration(tmp_path):
    """AlpaSim starts at T0 (first rig pose) + policy_start_us - force_gt_duration_us of the composed overrides."""
    r, suite, args = _start_resolve(tmp_path, "600000", "1700000 200 100000", end_us=30_000_000)
    assert r.returncode == 0, r.stdout + r.stderr
    assert suite == ["clip_id,uuid,event_t0_us", f"own-scene-1,{OWN_SCENE_UUID},2300000"]
    assert "policy_start_us 2300000 (force_gt_duration_us 1700000)" in r.stdout
    assert args.split()[1:3] == ["a=1", "b=2"] and "ARGS " in r.stdout.splitlines()  # no n_sim_steps: 200 steps fit


def test_an_explicit_start_on_a_short_scene_lowers_n_sim_steps(tmp_path):
    """The wizard refuses an explicit-start scene whose configured horizon runs past the recording."""
    r, suite, _ = _start_resolve(tmp_path, "3000000", "3000000 100 500000", end_us=20_000_000)
    assert r.returncode == 0 and suite[1].endswith(",6000000"), r.stdout + r.stderr
    assert "ARGS runtime.simulation_config.n_sim_steps=33" in r.stdout.splitlines(), r.stdout
    r, _, _ = _start_resolve(tmp_path / "x", "19800000", "1700000 200 500000")
    assert r.returncode == 1 and "no control step" in r.stdout, r.stdout


def test_own_scene_takes_a_local_map_file(tmp_path):
    """own_scene.sh copies the local .xodr of alpasim-drive instead of fetching it: the stub's aws reads only the
    fake bucket."""
    local = tmp_path / "drive.xodr"
    local.write_text(xodr_road())
    r, copy = _own_scene(tmp_path / "s", xodr_road(), env={"SCENE_MAP": str(local)})
    assert r.returncode == 0 and f"scene of your own: map {local}" in r.stdout, r.stdout + r.stderr
    assert zipfile.ZipFile(copy).read("map.xodr") == local.read_bytes()


def test_own_scene_map_uri_rule_is_the_step_functions_rule():
    """Under maps/ only an import's map.xodr passes, the one file AlpaSim reads (docs/design/datasets.md D11)."""
    imported = "s3://gpu-bucket/maps/source=zod/drive_id=zod-000045/run_id=01mcc5rm0000000000000000fm/map.xodr"
    b, ok = (
        "gpu-bucket",
        [
            "s3://gpu-bucket/datasets/maps/a/map.xodr",
            "s3://gpu-bucket/runs/nurec/01mcc5rm0000000000000000fm/map.xodr",
            imported,
        ],
    )
    accepted = []
    for uri in (
        *ok,
        f"s3://{b}/runs/../datasets/m.xodr",
        f"s3://{b}/models/alpasim/m.xodr",
        "s3://other-bucket/datasets/m.xodr",
        f"s3://{b}/datasets/m.json",
        f"s3://{b}/datasets/a b.xodr",
        f"s3://{b}/datasetsx/m.xodr",
        f"s3://{b}/maps/m.xodr",
        imported.replace("map.xodr", "native/map.xodr"),
        imported.replace("run_id=01mcc5rm0000000000000000fm", "run_id=x"),
        imported.replace("/map.xodr", "/a.xodr"),
    ):
        shell = (
            subprocess.run(
                [
                    "bash",
                    "-c",
                    '. "$1" && own_scene_map_uri_ok "$2" "$3"',
                    "_",
                    str(ROOT / "scripts/own_scene.sh"),
                    b,
                    uri,
                ],
                timeout=30,
            ).returncode
            == 0
        )
        try:
            S.check_locations(
                "alpasim",
                S.validate_params("alpasim", {"NUREC_RUN": "01mcc5rm0000000000000000fm", "SCENE_MAP": uri}),
                b,
            )
            sfn = True
        except S.InvalidInput:
            sfn = False
        assert shell == sfn, uri
        if uri.startswith(f"s3://{b}/"):  # the batch file checks the form, and run-gpu.sh the bucket
            assert (bool(AB.MAP_RE.fullmatch(uri)) and ".." not in uri) == shell, uri
        accepted += [uri] if shell else []
    assert accepted == ok


def test_the_runners_record_the_own_scene_map_and_params_that_the_batch_and_the_ui_read():
    """scene_has_map feeds the NO_MAP gates and start_offset_us the check start. The UI relaunch reads scene_map."""
    from pipeline_cli.ui.app_runs import RELAUNCH_INPUTS

    def recorded(runner: str) -> set[str]:
        return set(re.findall(r"run_record param (\w+)", code_only((ROOT / "scripts" / runner).read_text())))

    own = {"scene_has_map", "start_offset_us"}
    assert own <= set(AB.RECORD_PARAMS), own - set(AB.RECORD_PARAMS)
    assert own <= recorded("run_alpasim.sh"), own - recorded("run_alpasim.sh")
    assert "start_offset_us" in recorded("run_alpagym.sh"), "run_alpagym.sh records no start_offset_us"
    for stage in ("alpasim", "alpagym"):
        env = RELAUNCH_INPUTS[stage]["scene_map"][0]
        code = code_only((ROOT / "scripts" / f"run_{stage}.sh").read_text())
        assert re.search(rf'run_record input "?\${env}"? scene_map "?sha256:\$OWN_MAP_SHA256', code), (
            f"run_{stage}.sh records no scene_map input with its sha256"
        )


def test_batch_map_goes_with_one_own_scene(monkeypatch, tmp_path):
    m = "s3://gpu-bucket/datasets/maps/a/map.xodr"
    (run,) = AB.expand([{"scenes": ["nurec:r1"], "map": m}])
    assert run["scene_env"] == {"NUREC_RUN": "r1", "SCENE_MAP": m}
    for item, err in (
        ({"scenes": ["clipgt-a"], "map": m}, "scene of your own"),
        ({"scenes": ["nurec:r1", "nurec:r2"], "map": m}, "exactly one"),
        ({"scenes": ["nurec:r1"], "map": m[:-5] + ".json"}, ".xodr"),
    ):
        with pytest.raises(ValueError, match=err):
            AB.expand([item])
    # an operator's SCENE_MAP never reaches an item without a map
    monkeypatch.setenv("SCENE_MAP", m)
    seen = batch_launch_env(AB, AB.expand([{"scenes": ["nurec:r1"]}])[0], tmp_path, monkeypatch)
    assert "SCENE_MAP" not in seen and seen["NUREC_RUN"] == "r1"
    # two maps of one drive under one label: separate summary rows, each naming its map
    m2 = m.replace("map.xodr", "v2.xodr")
    runs = AB.expand([{"label": "s", "scenes": ["nurec:r1"], "map": x} for x in (m, m2)])
    results = [
        {**r, "status": "OK", "instance": f"i-{n}", "metrics": {"KPI": kpi}}
        for n, (r, kpi) in enumerate(zip(runs, (0.25, 0.75)))
    ]
    summary_csv, md = AB.write_reports(results, tmp_path, ["KPI"])
    assert sorted((r["label"], r["map"], r["KPI"]) for r in csv.DictReader(summary_csv.open())) == [
        ("s", m, "0.250"),
        ("s", m2, "0.750"),
    ]
    assert f"| s | nurec:r1 | {m2} |  | vavam |" in md.read_text()


# (wizard override, sets the rollout start again)
START_OVERRIDES = [
    ("++runtime.simulation_config.start_time_offset_us=5", True),
    ("~runtime.simulation_config.start_time_offset_us", True),
    ("runtime.simulation_config={n_rollouts: 2}", True),  # replaces the whole block, the start with it
    ("runtime={}", True),
    ("runtime.simulation_config.n_rollouts=2", False),
    ("runtime.endpoints.startup_timeout_s=900", False),
]


def test_an_override_cannot_set_an_own_scenes_start_again(tmp_path):
    """Else the map check and AlpaSim would start at different times. An NVIDIA scene's start is SCENE_START_US."""
    for n, (x, sets) in enumerate(START_OVERRIDES):
        r, copy = _own_scene(tmp_path / str(n), xodr_road(), env={}, overrides=("a=1", x))
        assert (r.returncode == 1) == sets, (x, r.stdout + r.stderr)
        own = {"scenes": ["nurec:r1"], "wiz_extra": f"a=1;{x}"}
        if sets:
            assert "set the rollout start of a scene from your drives with START_OFFSET_US" in r.stdout, x
            assert not copy.exists(), x
            with pytest.raises(ValueError, match="start_us"):
                AB.expand([own])
        else:
            assert AB.expand([own])[0]["wiz_extra"] == f"a=1;{x}"
        if sets:
            with pytest.raises(ValueError, match="would set the rollout start: set it with start_us"):
                AB.expand([{"scenes": ["clipgt-a"], "wiz_extra": x}])
        else:
            assert AB.expand([{"scenes": ["clipgt-a"], "wiz_extra": x}])[0]["wiz_extra"] == x
    # one rule: the batch's patterns and stages.py's (Validate, bin/run-gpu.sh) are own_scene.sh's
    case = re.search(
        r'^own_scene_start_check\(\) \{.*?case "\$k" in\s+([^\s)]+)\)',
        (ROOT / "scripts/own_scene.sh").read_text(),
        re.S | re.M,
    ).group(1)
    assert sorted(case.split("|")) == sorted(AB.WIZ_EXTRA_START_KEYS) == sorted(S.WIZ_EXTRA_START_KEYS)
    for x, sets in START_OVERRIDES:
        for scene in (
            {"NUREC_RUN": "r1"},
            {"SCENE_USDZ": "s3://gpu-bucket/runs/nurec/r1/output/a/artifacts/last.usdz"},
        ):
            assert bool(S.wiz_extra_errors({**scene, "WIZ_EXTRA": f"a=1;{x}"})) == sets, x
        got = S.wiz_extra_errors({"SCENE_IDS": "clipgt-a", "WIZ_EXTRA": x})
        assert bool(got) == sets, x
        assert not sets or "SCENE_START_US" in got[0], got


@pytest.mark.parametrize("start,ok", [("3000000", True), ("01", False), ("50000", False)])
def test_start_offset_us_starts_the_wizard_and_the_map_check(tmp_path, start, ok):
    """START_OFFSET_US is in us after the first rig pose. A bad value stops before the map is fetched."""
    r, _ = _own_scene(
        tmp_path, xodr_road(), env={"SCENE_MAP": "s3://b/datasets/maps/a/map.xodr", "START_OFFSET_US": start}
    )
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    if ok:
        assert f"START={start} PENDING=1" in r.stdout.splitlines()
        assert "poses: 31 from 3 s after the first rig pose" in r.stdout
    else:
        assert "START_OFFSET_US" in r.stdout and "SHA=\n" in r.stdout, r.stdout


def _bash(script: str, tmp_path, **env):
    fake = tmp_path / "fakepy"
    fake.write_text('#!/bin/sh\necho "OWN_START_CFG 1700000 200 100000"\necho "$@" > "$(dirname "$0")/args"\n')
    fake.chmod(0o755)
    return run_bash(
        '. "$OWN"; phase() { echo "[PHASE] $*"; }; ' + script,
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
            "OWN": str(ROOT / "scripts/own_scene.sh"),
            "FAKE": str(fake),
            **env,
        },
    )


UUID = "0a1b2c3d-0000-4000-8000-000000000001"


@pytest.mark.parametrize(
    "start,uuid,ok,why",
    [
        ("", "", True, ""),
        ("0", UUID, True, ""),
        ("2000000", UUID, True, ""),
        ("30000", UUID, True, ""),
        ("2000000", "", False, "needs SCENE_UUID"),
        ("29999", UUID, False, "use 0 for AUTO, or at least 30000"),
        ("01", UUID, False, "must be us after the scene's first rig pose"),
        ("-5", UUID, False, "must be us after the scene's first rig pose"),
    ],
)
def test_an_nvidia_scene_start_needs_the_pinned_artifact(tmp_path, start, uuid, ok, why):
    """SCENE_START_US is a row of the one-row suite file, so it needs SCENE_UUID. 0 is AUTO."""
    r = _bash("scene_start_check", tmp_path, SCENE_START_US=start, SCENE_UUID=uuid)
    assert (r.returncode == 0) == ok and why in r.stdout, r.stdout + r.stderr


def test_an_nvidia_scene_start_is_the_suite_rows_event_t0_plus_the_force_gt_duration(tmp_path):
    """The rule of a scene of your own. 0 leaves AUTO."""
    suite = tmp_path / "pai-scene-suite.csv"
    suite.write_text(f"clip_id,uuid,event_t0_us\nclipgt-a,{UUID},AUTO\n")
    r = _bash('scene_start_resolve "$S" "$FAKE" -- a=1 b=2', tmp_path, SCENE_START_US="2000000", S=str(suite))
    assert r.returncode == 0, r.stdout + r.stderr
    assert suite.read_text().splitlines() == ["clip_id,uuid,event_t0_us", f"clipgt-a,{UUID},3700000"]
    assert "a=1 b=2" in (tmp_path / "args").read_text()
    assert "policy_start_us 3700000 (force_gt_duration_us 1700000)" in r.stdout
    suite.write_text(f"clip_id,uuid,event_t0_us\nclipgt-a,{UUID},AUTO\n")
    r = _bash('scene_start_resolve "$S" "$FAKE" -- a=1', tmp_path, SCENE_START_US="0", S=str(suite))
    assert r.returncode == 0 and suite.read_text().splitlines()[1].endswith(",AUTO")


def test_batch_start_us(monkeypatch, tmp_path):
    """start_us never goes into wiz_extra, and runs from different starts are never averaged together."""
    (own,) = AB.expand([{"scenes": ["nurec:r1"], "start_us": 3000000, "rollouts": 2}])
    assert own["scene_env"] == {"NUREC_RUN": "r1", "START_OFFSET_US": "3000000"} and own["start_us"] == "3000000"
    assert own["wiz_extra"] == "runtime.simulation_config.n_rollouts=2"
    uuid = "0a1b2c3d-0000-4000-8000-000000000001"
    (nvidia,) = AB.expand([{"scenes": ["clipgt-a"], "uuid": uuid, "start_us": 3000000, "rollouts": 2}])
    assert nvidia["scene_env"] == {"SCENE_IDS": "clipgt-a", "SCENE_UUID": uuid, "SCENE_START_US": "3000000"}
    assert nvidia["start_us"] == "3000000" and nvidia["wiz_extra"] == "runtime.simulation_config.n_rollouts=2"
    with pytest.raises(ValueError, match="needs uuid"):
        AB.expand([{"scenes": ["clipgt-a"], "start_us": 3000000}])
    with pytest.raises(ValueError, match="under one camera shutter"):
        AB.expand([{"scenes": ["clipgt-a"], "uuid": uuid, "start_us": 1000}])
    (auto,) = AB.expand([{"scenes": ["clipgt-a"], "uuid": uuid, "start_us": 0}])
    assert auto["scene_env"]["SCENE_START_US"] == "0"
    for bad in (True, -1, "01", 1.5):
        with pytest.raises(ValueError, match="start_us must be"):
            AB.expand([{"scenes": ["nurec:r1"], "start_us": bad}])
    monkeypatch.setenv("START_OFFSET_US", "500000")
    seen = batch_launch_env(AB, AB.expand([{"scenes": ["nurec:r1"]}])[0], tmp_path, monkeypatch)
    assert "START_OFFSET_US" not in seen
    runs = AB.expand([{"label": "s", "scenes": ["nurec:r1"], "start_us": s} for s in (200000, 3000000)])
    results = [
        {**r, "status": "OK", "instance": f"i-{n}", "metrics": {"KPI": kpi}}
        for n, (r, kpi) in enumerate(zip(runs, (0.25, 0.75)))
    ]
    summary_csv, _ = AB.write_reports(results, tmp_path, ["KPI"])
    assert sorted((r["start_us"], r["KPI"]) for r in csv.DictReader(summary_csv.open())) == [
        ("200000", "0.250"),
        ("3000000", "0.750"),
    ]
    assert [r["start_us"] for r in csv.DictReader((tmp_path / "runs.csv").open())] == ["200000", "3000000"]


@pytest.mark.parametrize(
    "env,scene_extra,has_map", [({}, None, "0"), (None, None, "1"), ({}, {"map.xodr": xodr_road()}, "1")]
)
def test_own_scene_tells_whether_the_scene_has_a_map(tmp_path, env, scene_extra, has_map):
    """0 makes the batch's map-derived gates NO_MAP."""
    r, _ = _own_scene(tmp_path, xodr_road(), env=env, scene_extra=scene_extra)
    assert r.returncode == 0 and f"HAS_MAP={has_map}" in r.stdout.splitlines(), r.stdout + r.stderr


# --- supplier maps: `map georef` (docs/nurec-alpasim-extras.md) -------------------------------------------------
GEOREF = ROOT / "scripts/map_georef.py"
G = load_module("map_georef", GEOREF)
ORIGIN = (45.0, 9.0, 0.0)  # a made-up world origin (degrees, m)
TMERC = "+proj=tmerc +lat_0=45 +lon_0=9 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
GEOID_M = 40.0  # a geoid stand-in: the supplier's heights are this far above the ellipsoid


def _rot(axis: int, deg: float):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _world_enu(yaw=30.0, shift=(0.0, 0.0, 0.0)):
    """world -> ENU at ORIGIN, as a first rig pose on a cambered, climbing road, moved by `shift` metres."""
    T = np.eye(4)
    T[:3, :3] = _rot(2, yaw) @ _rot(0, 1.0) @ _rot(1, 0.5)
    T[:3, 3] = shift
    return T


def _twb(world_enu) -> list:
    """world -> ECEF (T_world_base): world -> ENU, then ENU at ORIGIN -> ECEF."""
    lat, lon = np.radians(ORIGIN[0]), np.radians(ORIGIN[1])
    T = np.eye(4)
    T[:3, :3] = np.column_stack(
        [
            [-np.sin(lon), np.cos(lon), 0],
            [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        ]
    )
    T[:3, 3] = G.geodetic_to_ecef(*ORIGIN)
    return (T @ world_enu).tolist()


def _supplier(geo: str | None = TMERC, second: str = '<arc curvature="0.01"/>') -> str:
    """The drive's lane in a supplier's tmerc at ORIGIN (mm from ENU over 200 m), heights GEOID_M above ellipsoid."""
    T = _world_enu()
    start, along = [float(v) for v in T[:3, :3] @ [-20.0, 0.0, RIG_Z]], [float(v) for v in T[:3, 0]]
    flat = math.hypot(along[0], along[1])  # horizontal metres per world metre along the lane
    hdg = math.atan2(along[1], along[0])
    xodr = xodr_road(second=second, header=f"<geoReference><![CDATA[{geo}]]></geoReference>" if geo else "")
    xodr = xodr.replace(
        '<geometry s="0" x="0" y="0" hdg="0" length="100">',
        f'<geometry s="0" x="{start[0]!r}" y="{start[1]!r}" hdg="{hdg!r}" length="{150 * flat!r}">',
    )
    xodr = xodr.replace(
        '<geometry s="100" x="100" y="0" hdg="0" length="50">',
        f'<geometry s="{150 * flat!r}" x="{start[0] + 150 * along[0]!r}" y="{start[1] + 150 * along[1]!r}" '
        f'hdg="{hdg!r}" length="50">',
    )
    return xodr.replace(
        f'<elevation s="0" a="{RIG_Z}" b="0" c="0" d="0"/>',
        f'<elevation s="0" a="{start[2] + GEOID_M!r}" b="{along[2] / flat!r}" c="0" d="0"/>',
    )


def _map_georef(*args) -> subprocess.CompletedProcess:
    return run_python("-I", GEOREF, *args, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("right", [True, False])
def test_map_georef_moves_a_supplier_map_onto_the_drive(tmp_path, right):
    """The check passes within cm only if frame, dropped geoReference and geodetic re-levelling are all right."""
    twb = _twb(_world_enu() if right else _world_enu() @ np.vstack([np.c_[_rot(2, 15.0), [0, 0, 0]], [0, 0, 0, 1]]))
    scene = nurec_scene(tmp_path / "scene.usdz", [float(x) for x in range(61)], twb=twb)
    (tmp_path / "supplier.xodr").write_text(_supplier())
    out = tmp_path / "map.xodr"
    r = _map_georef(scene, tmp_path / "supplier.xodr", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "heights moved -40.0" in r.stdout and "roads: 1 kept" in r.stdout, r.stdout
    fails, _, lines = M.check(str(scene), out.read_bytes(), None)
    if not right:
        assert [rule for rule, _ in fails] == ["OFF_MAP_THRESHOLD_M"], fails
        return
    assert fails == [], fails
    offset = float(re.search(r"largest offset to the lane: ([0-9.]+) m", "\n".join(lines)).group(1))
    assert offset < 0.05, lines
    moved = out.read_text()
    assert "geoReference" not in moved and G.USER_DATA_CODE in moved


@pytest.mark.parametrize(
    "case,rule",
    [
        ("no_geo_reference", "GEO_REFERENCE"),
        ("lcc", "GEO_REFERENCE"),
        ("towgs84", "GEO_REFERENCE"),
        ("spiral", "GEOMETRY"),
        ("no_twb", "T_WORLD_BASE"),
        ("identity", "T_WORLD_BASE"),
        ("inverted", "T_WORLD_BASE"),
        ("km_off", "NO_OVERLAP"),
    ],
)
def test_map_georef_refuses_before_writing(tmp_path, case, rule):
    """A map without a georeference is local already, and an inverted T_world_base is ECEF -> world."""
    twb = {
        "no_twb": None,
        "identity": M.IDENTITY,
        "inverted": np.linalg.inv(_twb(_world_enu())).tolist(),
        "km_off": _twb(_world_enu(shift=(5000.0, 0.0, 0.0))),
    }.get(case, _twb(_world_enu()))
    geo = {
        "no_geo_reference": None,
        "lcc": "+proj=lcc +lat_1=44 +lat_2=46 +lat_0=45 +lon_0=9 +ellps=WGS84",
        "towgs84": TMERC + " +towgs84=1.5,0,0",
    }.get(case, TMERC)
    second = '<spiral curvStart="0" curvEnd="0.01"/>' if case == "spiral" else '<arc curvature="0.01"/>'
    scene = nurec_scene(tmp_path / "scene.usdz", [float(x) for x in range(61)], twb=twb)
    (tmp_path / "supplier.xodr").write_text(_supplier(geo, second))
    r = _map_georef(scene, tmp_path / "supplier.xodr", tmp_path / "map.xodr")
    assert r.returncode == 1 and f"FAIL {rule}: " in r.stdout, r.stdout + r.stderr
    assert not (tmp_path / "map.xodr").exists() and not (tmp_path / "map.xodr.tmp").exists()
    (tmp_path / "dtd.xodr").write_text('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><OpenDRIVE/>')
    r = _map_georef(scene, tmp_path / "dtd.xodr", tmp_path / "map.xodr")
    assert r.returncode == 2 and "DTD" in r.stderr and not (tmp_path / "map.xodr").exists()


def _loader_enu_to_world(origin, twb):
    """AlpaSim's map loader move in numpy: inv(ECEF -> ENU at origin @ T_world_base)."""
    lat, lon = np.radians(origin[0]), np.radians(origin[1])
    rot = np.array(
        [
            [-np.sin(lon), np.cos(lon), 0.0],
            [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        ]
    )
    ecef_enu = np.eye(4)
    ecef_enu[:3, :3], ecef_enu[:3, 3] = rot, -rot @ np.array(G.geodetic_to_ecef(*origin))
    return np.linalg.inv(ecef_enu @ np.array(twb))


def test_map_georef_alpasim_reading_moves_a_map_as_alpasims_loader_does(tmp_path):
    """AlpaSim's loader reads (x, y, z) as ENU at the <geoReference> lat_0/lon_0/alt_0, whatever its +proj, and skips
    a bad token."""
    geo = "+proj=tmerc +lat_0=45 +lon_0=9 +=alt_0=0 +ellps=WGS84"  # "+=alt_0=0" does not read: the height is 0
    twb = _twb(_world_enu())
    scene = M.read_scene(str(nurec_scene(tmp_path / "scene.usdz", [float(x) for x in range(61)], twb=twb)))
    src = _supplier(geo).encode()
    with pytest.raises(G.Refused, match="GEO_REFERENCE"):
        G.move_map(scene, src)
    origin = G.alpasim_origin(fromstring(src, forbid_dtd=True))
    assert origin == (45.0, 9.0, 0.0)
    p = (12.5, -3.0, 2.0)
    want = _loader_enu_to_world(origin, twb) @ [*p, 1.0]
    assert G.EnuFrame(origin, (0.0, 0.0, 0.0), twb).world(*p) == pytest.approx(want[:3].tolist(), abs=1e-6)
    moved, lines = G.move_map(scene, src, reading="alpasim")
    assert any("as AlpaSim reads the map" in line for line in lines) and b"geoReference" not in moved
    fails, _, out = M.check_scene(scene, moved, None)
    assert fails == [], fails
    assert float(re.search(r"largest offset to the lane: ([0-9.]+) m", "\n".join(out)).group(1)) < 0.05, out
    with_offset = src.replace(b"</header>", b'<offset x="5" y="0" z="0" hdg="0"/></header>')
    with pytest.raises(G.Refused, match="OFFSET"):
        G.move_map(scene, with_offset, reading="alpasim")
    # A <geoReference> outside <header> would stay in the moved map, and AlpaSim would move the map again
    tail = f"<userData><geoReference>{geo}</geoReference></userData></OpenDRIVE>"
    nested = src.replace(b"</OpenDRIVE>", tail.encode())
    with pytest.raises(G.Refused, match="outside <header>"):
        G.move_map(scene, nested, reading="alpasim")


def test_transverse_mercator_central_meridian_and_conformality():
    """Independent checks of the Krueger series: an error there would shift a map by metres without a failure."""
    xodr = "<OpenDRIVE><header><geoReference>+proj=utm +zone=32 +ellps=WGS84</geoReference></header></OpenDRIVE>"
    utm = G.projection(fromstring(xodr, forbid_dtd=True))  # OpenDRIVE has no DTD
    assert (utm.lon_0, utm.k0, utm.x_0, utm.y_0) == (9.0, 0.9996, 500000.0, 0.0)
    a, e2 = G.WGS84_A, G.WGS84_F * (2 - G.WGS84_F)

    def meridian_arc(lat_deg: float, n: int = 2000) -> float:
        h = math.radians(lat_deg) / n
        f = [a * (1 - e2) / (1 - e2 * math.sin(i * h) ** 2) ** 1.5 for i in range(n + 1)]
        return h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))

    for lat in (10.0, 30.0, 45.0, 60.0, 80.0):
        x, y = G.tm_forward(utm, lat, 9.0)
        assert x == pytest.approx(500000.0, abs=1e-9) and y == pytest.approx(0.9996 * meridian_arc(lat), abs=1e-5)
    for lat, dlon in ((45.0, 3.0), (45.0, 6.0), (10.0, 6.0), (-35.0, 3.0), (70.0, 6.0)):
        x, y = G.tm_forward(utm, lat, 9.0 + dlon)
        back = G.tm_inverse(utm, x, y)
        assert back == pytest.approx((lat, 9.0 + dlon), abs=1e-10)
        p0, pe, pn = (
            G.geodetic_to_ecef(*G.tm_inverse(utm, x + dx, y + dy), 0.0) for dx, dy in ((0, 0), (1, 0), (0, 1))
        )
        east, north = [b - c for b, c in zip(pe, p0)], [b - c for b, c in zip(pn, p0)]
        assert abs(sum(u * v for u, v in zip(east, north))) < 1e-6 and math.hypot(*east) / math.hypot(
            *north
        ) == pytest.approx(1.0, abs=1e-6)


def test_alpagym_gets_the_scene_overrides_without_the_catalog_and_suite_files(tmp_path):
    """ALPAGYM_ALPASIM_REF, another commit, reads the scenes from scenes.local_usdz_dir and sets the catalog and
    suite files itself."""
    recs = {r.name: r.value for r in pins.records()}
    assert recs["ALPAGYM_ALPASIM_REF"] != recs["ALPASIM_REF"]
    lines = _own_scene(tmp_path, xodr_road(), env={})[0].stdout.splitlines()
    built = lines[next(i for i, x in enumerate(lines) if x.startswith("EGO=")) + 1 :]
    gym = (ROOT / "scripts/run_alpagym.sh").read_text()
    loop = re.search(r'^ *for a in "\$\{OWN_SCENE_ARGS\[@\]\}"; do$.*?^ *done$', gym, re.S | re.M).group(0)
    script = 'OWN_SCENE_ARGS=("$@"); E=""\n' + loop + '\necho "$E"'
    passed = run_bash(script, *built, capture_output=True, text=True, timeout=30).stdout.split()
    dropped = ("scenes.clip_catalog_csvs=", "scenes.suite_configs=")
    assert [a.split("=")[0] for a in built if a.startswith(dropped)] == [d[:-1] for d in dropped], built
    assert not any("start_time_offset_us" in a or a.startswith("scenes.local_usdz_dir=") for a in built), built
    assert passed == [a for a in built if not a.startswith(dropped)], (built, passed)


@pytest.mark.parametrize(
    "driver,start,ok",
    [
        ("vavam", None, True),
        ("vavam", "500000", True),
        ("vavam", "200000", False),
        ("alpamayo1_5", "100000", True),
        ("alpamayo1_5", "50000", False),
        ("", "200000", True),
    ],
)
def test_a_clip_that_starts_at_0_needs_a_start_of_at_least_the_drivers_control_step(tmp_path, driver, start, ok):
    """The default is above every bundled step. A shorter start is refused before any GPU set-up."""
    env = {"SCENE_MAP": "", "DRIVER": driver, **({"START_OFFSET_US": start} if start else {})}
    r, _ = _own_scene(tmp_path, xodr_road(), env={k: v for k, v in env.items() if v or k == "SCENE_MAP"})
    if ok:
        want = start or str(M.OWN_SCENE_START_OFFSET_US)
        assert r.returncode == 0 and f"START={want} PENDING=1" in r.stdout.splitlines(), r.stdout
    else:
        assert r.returncode == 1 and "use at least" in r.stdout and f"for {driver or 'this driver'}" in r.stdout, (
            r.stdout
        )


@pytest.mark.parametrize("start,ok", [("", True), ("1000000", True), ("600000", False)])
def test_a_clip_that_starts_at_0_gives_catk_its_second_of_history(tmp_path, start, ok):
    """TRAFFIC=catk reads 1 s of history (11 steps of 100 ms) before the start."""
    env = {"SCENE_MAP": "s3://b/datasets/maps/a/map.xodr", "DRIVER": "vavam", "TRAFFIC": "catk"}
    env |= {"START_OFFSET_US": start} if start else {}
    r, _ = _own_scene(tmp_path, xodr_road(), env=env)
    if ok:
        assert r.returncode == 0 and "START=1000000 PENDING=1" in r.stdout.splitlines(), r.stdout + r.stderr
    else:
        assert r.returncode == 1 and "use at least 1000000 for TRAFFIC=catk" in r.stdout, r.stdout


@pytest.mark.parametrize(
    "renderer,start,ok",
    [
        ("omnidreams", "266664", True),
        ("omnidreams", "200000", False),
        ("sim-auto", "399996", True),
        ("sim-auto", "300000", False),  # one OmniDreams chunk, less than Sim-Auto's 12 frames
    ],
)
def test_a_clip_that_starts_at_0_needs_a_start_of_one_chunk_of_the_world_model(tmp_path, renderer, start, ok):
    """The world-model renderers start the force-GT blend one control step (one chunk) before the first pose."""
    env = {"SCENE_MAP": "", "DRIVER": "alpamayo1_5_1cam", "RENDERER": renderer, "START_OFFSET_US": start}
    r, _ = _own_scene(tmp_path, xodr_road(), env=env)
    if ok:
        assert r.returncode == 0 and f"START={start} PENDING=1" in r.stdout.splitlines(), r.stdout
    else:
        assert r.returncode == 1 and f"for RENDERER={renderer}" in r.stdout and "use at least" in r.stdout, r.stdout


# --- the stand-in map of RENDERER=sim-auto (docs/design/generative-simulation.md D45) ---------------------------------
def _members(usdz: Path) -> list[str]:
    with zipfile.ZipFile(usdz) as z:
        return z.namelist()


def test_sim_auto_writes_a_stand_in_map_along_the_path_for_a_scene_without_a_map(tmp_path):
    """The stand-in map is no S3 input, so OWN_MAP_SHA256 stays empty. The scores are against that one lane."""
    r, usdz = _own_scene(tmp_path, xodr_road(), env={"RENDERER": "sim-auto"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "map.xodr" in _members(usdz)
    lines = r.stdout.splitlines()
    assert "HAS_MAP=1" in lines and "SHA=" in lines, r.stdout
    assert "a stand-in map" in r.stdout and "not a road" in r.stdout, r.stdout


@pytest.mark.parametrize("renderer", ["omnidreams", "nurec", "recorded"])
def test_a_stand_in_map_is_only_for_sim_auto(tmp_path, renderer):
    """OmniDreams warns in the runner, and NuRec routes from the recorded path."""
    r, usdz = _own_scene(tmp_path, xodr_road(), env={"RENDERER": renderer})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "map.xodr" not in _members(usdz) and "HAS_MAP=0" in r.stdout.splitlines(), r.stdout
    assert "stand-in" not in r.stdout


def test_a_given_scene_map_wins_over_the_stand_in_map(tmp_path):
    r, usdz = _own_scene(
        tmp_path, xodr_road(), env={"RENDERER": "sim-auto", "SCENE_MAP": "s3://b/datasets/maps/a/map.xodr"}
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "map.xodr" in _members(usdz) and "stand-in" not in r.stdout
    assert not any(line == "SHA=" for line in r.stdout.splitlines()), r.stdout


def test_a_scene_that_has_a_map_gets_no_stand_in_map(tmp_path):
    r, usdz = _own_scene(
        tmp_path, xodr_road(), env={"RENDERER": "sim-auto"}, scene_extra={"map.xodr": xodr_road().encode()}
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "the scene has a map.xodr: no stand-in map" in r.stdout and "a stand-in map (sha256" not in r.stdout


@pytest.mark.parametrize(
    ("env", "want"),
    [
        ({"RENDERER": "sim-auto", "SCENE_USDZ": "s3://b/runs/stage=nurec/x/last.usdz"}, "1"),
        # a Step Functions launch gives the NuRec run: the runner finds its USDZ only after this decision
        ({"RENDERER": "sim-auto", "NUREC_RUN": "01m8p9qqc3sv416tgm0pbxgjz4"}, "1"),
        ({"RENDERER": "sim-auto", "NUREC_RUN": "01m8p9qqc3sv416tgm0pbxgjz4", "SCENE_MAP": "s3://b/m/map.xodr"}, "0"),
        ({"RENDERER": "omnidreams", "NUREC_RUN": "01m8p9qqc3sv416tgm0pbxgjz4"}, "0"),
        ({"RENDERER": "sim-auto"}, "0"),  # an NVIDIA scene
    ],
)
def test_the_runner_loads_the_stand_in_map_tools_for_a_nurec_run_too(env, want):
    """The decision comes before NUREC_RUN resolves to SCENE_USDZ, so a scene of your own from either one counts.
    Else a sim-auto run with NUREC_RUN would stop in own_scene_standin_map."""
    line = next(
        x for x in code_only((ROOT / "scripts/run_alpasim.sh").read_text()).splitlines() if x.startswith("STANDIN_MAP=")
    )
    full = {"RENDERER": "", "SCENE_USDZ": "", "SCENE_MAP": "", **env}
    r = run_bash(f'{line}\necho "$STANDIN_MAP"', env={"PATH": "/usr/bin:/bin", **full}, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == want, r.stdout + r.stderr


def test_catk_traffic_is_refused_with_a_stand_in_map(tmp_path):
    """CATK predicts the other agents from lanes and boundaries: one lane along the path is not enough."""
    r, _ = _own_scene(tmp_path, xodr_road(), env={"RENDERER": "sim-auto", "TRAFFIC": "catk"})
    assert r.returncode == 1 and "needs a surveyed map" in r.stdout, r.stdout
