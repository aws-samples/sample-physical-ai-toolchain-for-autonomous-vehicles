"""OpenSCENARIO in AlpaSim (scripts/openscenario.py, openscenario.sh). No esmini runs: the tests write its CSV and log
in the design's layout (docs/design/openscenario.md)."""

from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import zipfile
from pathlib import Path

import pytest

import cfn
from helpers import (
    ALPASIM_PIN,
    RIG_Z,
    alpasim_clone,
    load_module,
    nurec_scene,
    pins_env,
    run_python,
    write_exe,
)
from stacks.sfn_runner import stages as S
from test_alpasim_scene_edit import _data_offsets

ROOT = cfn.REPO_ROOT
TOOL = ROOT / "scripts/openscenario.py"
SH = ROOT / "scripts/openscenario.sh"
EXAMPLES = ROOT / "scripts/openscenario_examples"
O = load_module("openscenario", TOOL)
BINDINGS = {"lead_brake": "Lead:4", "cut_in": "Cutter:4", "stopped_ahead": "Obstacle:4"}
MAP = (EXAMPLES / "straight_2lane.xodr").read_text()
RIG_BBOX = {"centroid": [1.4, 0.0, 0.45], "dim": [4.8, 2.0, 1.5], "rot": [0.0, 0.0, 0.0]}
GROUND = RIG_Z + 0.45 - 1.5 / 2  # rig z + centroid_z - dim_z / 2 (AlpaSim's aabb_z_offset_m)
DIMS = [4.5, 1.9, 1.6]


def _run(*args, env: dict | None = None) -> subprocess.CompletedProcess:
    return run_python(
        "-I", TOOL, *args, capture_output=True, text=True, timeout=120, env={"PATH": os.environ["PATH"], **(env or {})}
    )


def _example(name: str) -> str:
    return (EXAMPLES / f"{name}.xosc").read_text()


# --- check ----------------------------------------------------------------------------------------------------
def test_examples_pass_the_check():
    for name, tracks in BINDINGS.items():
        r = _run("check", EXAMPLES / f"{name}.xosc", "--tracks", tracks)
        assert r.returncode == 0 and "PASS" in r.stdout, (name, r.stdout + r.stderr)


_EGO_INIT = (
    '<Private entityRef="Ego"><PrivateAction><LongitudinalAction><SpeedAction>'
    '<SpeedActionDynamics dynamicsShape="step" value="0" dynamicsDimension="time"/>'
    '<SpeedActionTarget><AbsoluteTargetSpeed value="10"/></SpeedActionTarget>'
    '</SpeedAction></LongitudinalAction></PrivateAction></Private>\n        <Private entityRef="Lead">'
)


@pytest.mark.parametrize(
    "base,old,new,tracks,rule,needle",
    [
        (
            "lead_brake",
            "  </Entities>",
            '    <ScenarioObject name="Box"><MiscObject mass="1" miscObjectCategory="obstacle" '
            'name="box"/></ScenarioObject>\n  </Entities>',
            "Lead:4",
            "SUBSET",
            "/Entities/ScenarioObject[3]/MiscObject",
        ),
        (
            "lead_brake",
            "      </Actions>",
            '        <GlobalAction><EntityAction entityRef="Lead"><AddEntityAction/>'
            "</EntityAction></GlobalAction>\n      </Actions>",
            "Lead:4",
            "SUBSET",
            "/Init/Actions/GlobalAction",
        ),
        (
            "lead_brake",
            re.compile(r'<Vehicle name="lead".*?</Vehicle>', re.S),
            '<CatalogReference catalogName="VehicleCatalog" entryName="car"/>',
            "Lead:4",
            "SUBSET",
            "CatalogReference",
        ),
        ("lead_brake", '<Private entityRef="Lead">', _EGO_INIT, "Lead:4", "EGO_ACTION", "START_OFFSET_US"),
        (
            "lead_brake",
            '<EntityRef entityRef="Lead"/></Actors>',
            '<EntityRef entityRef="Lead"/><EntityRef entityRef="Ego"/></Actors>',
            "Lead:4",
            "EGO_ACTION",
            "/ManeuverGroup/Actors",
        ),
        (
            "lead_brake",
            '<RelativeLanePosition entityRef="Ego" dLane="0" ds="30" offset="0"/>',
            '<GeoPosition latitude="0.8" longitude="0.2"/>',
            "Lead:4",
            "SUBSET",
            "/Init/Actions/Private/PrivateAction[1]/TeleportAction/Position/GeoPosition",
        ),
        ("lead_brake", "<OpenSCENARIO>", '<!DOCTYPE x [<!ENTITY a "b">]>\n<OpenSCENARIO>', "Lead:4", "DTD", "DOCTYPE"),
        ("lead_brake", 'revMinor="1"', 'revMinor="4"', "Lead:4", "HEADER", "1.0-1.3"),
        (  # a gap trigger in the lane coordinates
            "lead_brake",
            '<ByValueCondition><SimulationTimeCondition value="$BrakeTime" rule="greaterThan"/></ByValueCondition>',
            '<ByEntityCondition><TriggeringEntities triggeringEntitiesRule="any"><EntityRef entityRef="Lead"/>'
            '</TriggeringEntities><EntityCondition><RelativeDistanceCondition entityRef="Ego" '
            'relativeDistanceType="longitudinal" freespace="true" value="40" rule="lessThan" coordinateSystem="lane"/>'
            "</EntityCondition></ByEntityCondition>",
            "Lead:4",
            "CONDITION",
            "'lane'",
        ),
        (
            "lead_brake",
            '<EntityRef entityRef="Lead"/></Actors>',
            '<EntityRef entityRef="$owner"/></Actors>',
            "Lead:4",
            "NAME",
            "$owner",
        ),
        ("cut_in", 'name="CutterMatchesSpeed"', 'name="CutterCutsIn"', "Cutter:4", "NAME", "'CutterCutsIn'"),
        (
            "lead_brake",
            '<SimulationTimeCondition value="$Length" rule="greaterThan"/>',
            '<StoryboardElementStateCondition storyboardElementType="event" storyboardElementRef="LeadBrake" '
            'state="endTransition"/>',
            "Lead:4",
            "STOP_TRIGGER",
            "SimulationTimeCondition",
        ),
        (
            "cut_in",
            'dynamicsShape="sinusoidal" value="5"',
            'dynamicsShape="sinusoidal" followingMode="follow" value="5"',
            "Cutter:4",
            "ACTION",
            "followingMode",
        ),
        ("lead_brake", "", "", "", "BINDING", "does not bind ['Lead']"),
        ("lead_brake", "", "", "Lead:4,Ghost:4", "BINDING", "track(s) ['4'] more than once"),
    ],
)
def test_check_refuses_outside_the_subset(tmp_path, base, old, new, tracks, rule, needle):
    """The checker is an allowlist: a refusal names its rule and its place in the file."""
    text = _example(base)
    if isinstance(old, re.Pattern):
        assert old.search(text)
        text = old.sub(new, text, count=1)
    elif old:
        assert old in text
        text = text.replace(old, new, 1)
    (tmp_path / "s.xosc").write_text(text)
    r = _run("check", tmp_path / "s.xosc", "--tracks", tracks)
    fails = [line for line in r.stdout.splitlines() if line.startswith(f"FAIL {rule}: ")]
    assert r.returncode == 1 and any(needle in line for line in fails), r.stdout + r.stderr


def test_check_refuses_unreadable_and_oversized_files(tmp_path):
    (tmp_path / "x.xosc").write_text("not xml <")
    assert _run("check", tmp_path / "x.xosc").returncode == 2
    (tmp_path / "big.xosc").write_text(_example("lead_brake") + " " * O.MAX_XOSC_BYTES)
    r = _run("check", tmp_path / "big.xosc", "--tracks", "Lead:4")
    assert r.returncode == 1 and "FAIL SIZE: " in r.stdout, r.stdout + r.stderr


# --- launch rules -----------------------------------------------------------------------------------------------
ENV = {
    "BUCKET": "gpu-bucket",
    "OPENSCENARIO": "s3://gpu-bucket/datasets/scenarios/lead_brake.xosc",
    "OPENSCENARIO_TRACKS": "Lead:4",
    "NUREC_RUN": "01mcc5rm0000000000000000fm",
    "TRAFFIC": "replay",
    "EGO": "closed",
    "RENDERER": "nurec",
    "WIZ_EXTRA": "runtime.simulation_config.route_generator_type=MAP",
    "START_OFFSET_US": "500000",
}


@pytest.mark.parametrize(
    "change,needle",
    [
        ({}, None),
        ({"SCENE_IDS": "clipgt-a"}, "scene of your own"),
        ({"SUITE": "public_2601"}, "scene of your own"),
        ({"NUREC_RUN": ""}, "scene of your own"),
        ({"TRAFFIC": "catk"}, "TRAFFIC=replay"),
        ({"EGO": "logged"}, "EGO=closed"),
        ({"RENDERER": "x"}, "RENDERER=nurec"),
        ({"OPENSCENARIO": "s3://gpu-bucket/runs/alpasim/i-1/a.xosc"}, "datasets/"),
        ({"OPENSCENARIO": "s3://other-bucket/datasets/a.xosc"}, "datasets/"),
        ({"OPENSCENARIO": "s3://gpu-bucket/datasets/../runs/a.xosc"}, "no '..'"),
        ({"OPENSCENARIO_TRACKS": ""}, "go together"),
        ({"EXCLUDE_OBJECTS": "9,4"}, "['4']"),
        ({"START_OFFSET_US": "01"}, "START_OFFSET_US"),
    ],
)
def test_env_errors(change, needle):
    errs = O.env_errors({**ENV, **change})
    assert (not errs) if needle is None else any(needle in e for e in errs), errs
    # Validate's copy (the Lambda asset has no scripts/) agrees, with and without the bucket
    assert S.openscenario_errors({**ENV, **change}) == errs
    no_bucket = {k: v for k, v in {**ENV, **change}.items() if k != "BUCKET"}
    assert S.openscenario_errors(no_bucket) == O.env_errors(no_bucket)


def test_step_functions_takes_openscenario_with_the_runners_rules():
    """The file's own rules need scripts/openscenario.py, which the Lambda asset lacks: the runner checks them on both
    paths, and bin/run-gpu.sh also before a direct launch."""
    assert S.OPENSCENARIO_WIZ_EXTRA_REFUSED == O.WIZ_EXTRA_REFUSED
    assert S.FORMATS["OPENSCENARIO"] == O.URI_RE.format(bucket=O.BUCKET_RE) and O.BUCKET_RE == S._S3_BUCKET
    assert S._OSC_PAIR == O.PAIR_RE.pattern.replace("(", "").replace(")", "")
    assert S.S3_PREFIX["OPENSCENARIO"] == "datasets/" and {"OPENSCENARIO", "OPENSCENARIO_TRACKS"} <= set(
        S.STAGES["alpasim"]["env"]
    )
    params = {k: v for k, v in ENV.items() if k != "BUCKET"}
    assert S.validate_params("alpasim", params) == params
    # spaces or empty items in the Entity:track list: both paths refuse them
    for tracks, ok in (
        ("Lead:4", True),
        ("Lead:4,Cutter:7", True),
        ("Lead:4 , Cutter:7", False),
        ("Lead", False),
        ("Lead:4,", False),
        ("Lead:4;x", False),
        ("L" * 65 + ":4", False),
    ):
        try:
            S.validate_params("alpasim", {**params, "OPENSCENARIO_TRACKS": tracks})
            sfn = True
        except S.InvalidInput:
            sfn = False
        assert sfn == ok, tracks
        if ok:  # what Validate takes, the runner's rule takes too
            assert not O.env_errors({**ENV, "OPENSCENARIO_TRACKS": tracks}), tracks


@pytest.mark.parametrize(
    "key",
    [
        # D7's keys, and the overrides that pick another scene or remove a bound track (docs/design/openscenario.md)
        "runtime.simulation_config.start_time_offset_us",
        "scenes.start_time_offset_us",
        "trafficsim",
        "runtime.endpoints.trafficsim.skip",
        "runtime.simulation_config.n_sim_steps",
        "runtime.simulation_config.control_timestep_us",
        "runtime.simulation_config.force_gt_duration_us",
        "runtime.simulation_config.min_traffic_duration_us",
        "runtime.simulation_config.physics_update_mode",
        "runtime.simulation_config.vehicle",
        "runtime.simulation_config.vehicle.aabb_x_m",
        "runtime.smooth_trajectories",
        "runtime",
        "runtime.simulation_config",
        "runtime.simulation_config.excluded_object_ids",
        "scenes",
        "scenes.scene_ids",
    ],
)
def test_wiz_extra_cannot_undo_the_conversion(key):
    for prefix in ("", "+", "++", "~"):
        x = f"{prefix}{key}" + ("" if prefix == "~" else "=1")
        assert any("WIZ_EXTRA" in e for e in O.env_errors({**ENV, "WIZ_EXTRA": f"a.b=1;{x}"})), x
        assert S.openscenario_errors({**ENV, "WIZ_EXTRA": f"a.b=1;{x}"}) == O.env_errors(
            {**ENV, "WIZ_EXTRA": f"a.b=1;{x}"}
        )


# --- prepare ----------------------------------------------------------------------------------------------------
def _poses(xs, y=0.0, yaw=0.0) -> list:
    return [[x, y, RIG_Z, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)] for x in xs]


def _tracks(**over) -> dict:
    """A 20 s drive at 10 Hz: 4 a car ahead at 14 m/s (the examples bind it), 5 not CONTROLLABLE, 6 a moving sign,
    7 a car heading across its travel, 8 a car that moves 0.5 m."""
    n = 201
    rows = {
        "4": ("car", "CONTROLLABLE", _poses([40 + 1.4 * i for i in range(n)], -3.5)),
        "5": ("car", "", _poses([60 + 1.4 * i for i in range(n)], -3.5)),
        "6": ("sign", "CONTROLLABLE", _poses([80 + 1.4 * i for i in range(n)], -3.5)),
        "7": ("car", "CONTROLLABLE", _poses([100 + 1.4 * i for i in range(n)], -3.5, yaw=math.pi / 2)),
        "8": ("automobile", "CONTROLLABLE", _poses([120 + 0.0025 * i for i in range(n)], -3.5)),
        **over,
    }
    ids = list(rows)
    return {
        "seq": {
            "tracks_data": {
                "tracks_id": ids,
                "tracks_label_class": [rows[t][0] for t in ids],
                "tracks_flags": [rows[t][1] for t in ids],
                "tracks_timestamps_us": [[i * 100_000 for i in range(len(rows[t][2]))] for t in ids],
                "tracks_poses": [rows[t][2] for t in ids],
            },
            "cuboidtracks_data": {"cuboids_dims": [DIMS] * len(ids)},
        }
    }


def _cameras(first_us: int = 0) -> dict:
    """Two cameras at 30 Hz with a 1 ms shutter, from first_us."""
    return {
        cam: [[first_us + i * 33_333, first_us + i * 33_333 + 1_000] for i in range(600)]
        for cam in ("camera_front_wide_120fov", "camera_rear_left_70fov")
    }


def _scene(path: Path, *, rig: dict | None = None, extra: dict | None = None, xodr: str | None = MAP) -> Path:
    """A 20 s NuRec scene at 15 m/s along y = 0."""
    members = {**({"map.xodr": xodr.encode()} if xodr is not None else {}), **(extra or {})}
    return nurec_scene(
        path,
        [1.5 * i for i in range(201)],
        extra=members,
        tracks=_tracks(),
        rig={"rig_bbox": RIG_BBOX, "cameras_frame_timestamps_us": _cameras(), **(rig or {})},
    )


def _prepare(
    tmp_path, scene: Path, xosc: str, tracks: str = "Lead:4", start: str | None = None, capsys=None, driver=""
):
    (tmp_path / "s.xosc").write_text(xosc)
    rc = O.main(
        [
            "prepare",
            str(scene),
            str(tmp_path / "s.xosc"),
            "--tracks",
            tracks,
            "--work",
            str(tmp_path / "w"),
            *(("--start-us", start) if start else ()),
            *(("--driver", driver) if driver else ()),
        ]
    )
    return rc, capsys.readouterr().out if capsys else ""


@pytest.mark.parametrize(
    "scene,xosc,tracks,start,rule,needle",
    [
        ({}, None, "Lead:5", None, "TRACK", "not CONTROLLABLE"),
        ({}, None, "Lead:8", None, "TRACK", "moves 0.5 m"),
        ({}, None, "Lead:6", None, "TRACK", "labelled 'sign'"),
        ({}, None, "Lead:7", None, "TRACK", "heading is 90 deg off"),
        ({"extra": {"clipgt/lanes.parquet": b"x"}}, None, "Lead:4", None, "MAP_CHECK", "MAP_DIRS"),
        (
            {
                "xodr": MAP.replace(
                    '<width sOffset="0" a="3.5" b="0" c="0" d="0"/>\n            <roadMark sOffset="0" type="solid"',
                    '<border sOffset="0" a="3.5" b="0" c="0" d="0"/>\n            <roadMark sOffset="0" type="solid"',
                )
            },
            None,
            "Lead:4",
            None,
            "BORDER",
            "road 1 lane -2",
        ),
        ({"xodr": None}, None, "Lead:4", None, "MAP", "SCENE_MAP"),
        ({"rig": {"rig_bbox": None}}, None, "Lead:4", None, "RIG_BBOX", "no rig_bbox"),
        ({"rig": {"rig_bbox": {**RIG_BBOX, "rot": [0.0, 0.0, 0.1]}}}, None, "Lead:4", None, "RIG_BBOX", "rotated"),
        (
            {},
            ('name="Length" parameterType="double" value="10.0"', 'name="Length" parameterType="double" value="2.5"'),
            "Lead:4",
            None,
            "DURATION",
            "25 control steps",
        ),
        (
            {},
            ('name="Length" parameterType="double" value="10.0"', 'name="Length" parameterType="double" value="19.9"'),
            "Lead:4",
            None,
            "RECORDING",
            "ends at 20 s",
        ),
        (
            {
                "rig": {
                    "cameras_frame_timestamps_us": {
                        **_cameras(),
                        "camera_cross_left_120fov": _cameras(1_000_000)["camera_rear_left_70fov"],
                    }
                }
            },
            None,
            "Lead:4",
            None,
            "CAMERA",
            "camera camera_cross_left_120fov",
        ),
        ({}, None, "Lead:4", "50000", "START", "less than one control step"),
    ],
)
def test_prepare_refuses_scene_track_and_map_problems(tmp_path, capsys, scene, xosc, tracks, start, rule, needle):
    """Each problem would make the conversion disagree with what AlpaSim runs and draws: it stops before esmini or
    the clone."""
    text = _example("lead_brake")
    if xosc:
        assert xosc[0] in text
        text = text.replace(*xosc)
    rc, out = _prepare(tmp_path, _scene(tmp_path / "scene.usdz", **scene), text, tracks, start, capsys)
    assert rc == 1 and any(line.startswith(f"FAIL {rule}: ") and needle in line for line in out.splitlines()), out
    assert not (tmp_path / "w/resolved.xosc").exists()


def test_prepare_writes_the_resolved_file(tmp_path, capsys):
    """Ego's logged path comes first in Init, and the stop is raised by two control steps."""
    scene = _scene(tmp_path / "scene.usdz")
    rc, out = _prepare(tmp_path, scene, _example("lead_brake"), start="200000", capsys=capsys)
    assert rc == 0, out
    work = tmp_path / "w"
    root, _, _ = O.parse((work / "resolved.xosc").read_bytes())  # the tool's own parse: no DTD, <OpenSCENARIO>
    assert root is not None
    assert [e.get("filepath") for e in root.find("RoadNetwork")] == ["map.xodr"]
    assert (work / "map.xodr").read_text() == MAP
    first = root.find("Storyboard/Init/Actions")[0]
    assert first.get("entityRef") == "Ego"
    teleport, follow = (pa[0] for pa in first.findall("PrivateAction"))
    assert teleport.tag == "TeleportAction"
    w = teleport.find("Position/WorldPosition")
    assert (float(w.get("x")), float(w.get("y"))) == pytest.approx((3.0, 0.0))  # the rig at 0.2 s
    fta = follow.find("FollowTrajectoryAction")
    times = [float(v.get("time")) for v in fta.iter("Vertex")]
    assert times[0] == 0.0 and times == sorted(times) and times[-1] >= 10.2
    assert fta.find("TimeReference/Timing").get("domainAbsoluteRelative") == "absolute"
    assert fta.find("TrajectoryFollowingMode").get("followingMode") == "position"
    boxes = {so.get("name"): so.find("Vehicle/BoundingBox") for so in root.iter("ScenarioObject")}
    dims = lambda bb: [float(bb.find("Dimensions").get(k)) for k in ("length", "width", "height")]  # noqa: E731
    centre = lambda bb: [float(bb.find("Center").get(k)) for k in "xyz"]  # noqa: E731
    assert dims(boxes["Lead"]) == DIMS and centre(boxes["Lead"]) == [0.0, 0.0, DIMS[2] / 2]
    assert dims(boxes["Ego"]) == RIG_BBOX["dim"] and centre(boxes["Ego"]) == RIG_BBOX["centroid"]
    stop = root.find("Storyboard/StopTrigger/ConditionGroup/Condition/ByValueCondition/SimulationTimeCondition")
    assert float(stop.get("value")) == pytest.approx(10.2)
    prep = json.loads((work / "prepare.json").read_text())
    assert (prep["n_sim_steps"], prep["t0_us"], prep["binding"], prep["events"]) == (
        100,
        200_000,
        {"Lead": "4"},
        ["LeadBrake"],
    )


# --- apply ------------------------------------------------------------------------------------------------------
HEADER = "Index [-] , TimeStamp [sec] , " + " , ".join(
    f"#{n} {f}"
    for n in (1, 2)
    for f in (
        "Entitity_Name [-]",
        "Entitity_ID [-]",
        "Current_Speed [m/sec]",
        "World_Position_X [m]",
        "World_Position_Y [m]",
        "World_Position_Z [m]",
        "World_Heading_Angle [rad]",
    )
)
LOG = (
    "0.000: LeadBrakeStory standbyState -> startTransition -> runningState\n"
    "4.050: LeadBrake standbyState -> startTransition -> runningState\n"
    "4.050: LeadBrakeToStop standbyState -> startTransition -> runningState\n"
)


def _esmini_csv(times: list[float]) -> str:
    """esmini.csv as the design records it: a line before the header, one row per step with each entity's block."""
    rows = [
        f"{k}, {t:.3f}, Ego, 0, 15.0, {3 + 15 * t:.3f}, 0.000, 0.000, 0.000, "
        f"Lead, 1, 14.0, {30 + 14 * t + (0.5 if k == 0 else 0):.3f}, -3.500, 0.000, 0.100"
        for k, t in enumerate(times)
    ]
    return "esmini GIT REV: test\n" + HEADER + "\n" + "\n".join(rows) + "\n"


def _prepared(tmp_path, capsys) -> tuple[Path, Path]:
    scene = _scene(tmp_path / "scene.usdz")
    rc, out = _prepare(tmp_path, scene, _example("lead_brake"), start="200000", capsys=capsys)
    assert rc == 0, out
    return scene, tmp_path / "w"


def test_apply_rewrites_only_the_bound_tracks(tmp_path, capsys):
    """A sample time becomes t0 + round(t x 1e6), and a repeated time keeps the later row. z is the recorded ground
    plus half the box, and only yaw turns."""
    scene, work = _prepared(tmp_path, capsys)
    times = [0.0, *(0.05 * k for k in range(205))]
    (work / "esmini.csv").write_text(_esmini_csv(times))
    (work / "esmini.log").write_text(LOG)
    before = scene.read_bytes()
    assert O.main(["apply", str(scene), "--work", str(work), "--dry-run", "--esmini-ref", "a" * 40]) == 0
    assert scene.read_bytes() == before
    report = json.loads((work / "report.json").read_text())
    assert report["dry_run"] and report["events"] == {"LeadBrake": 4.05} and report["esmini_ref"] == "a" * 40
    assert any("map's height" in w for w in report["warnings"])  # the example map lies 1.2 m below the ground
    assert O.main(["apply", str(scene), "--work", str(work)]) == 0
    with zipfile.ZipFile(io.BytesIO(before)) as a, zipfile.ZipFile(scene) as b:
        assert b.namelist() == a.namelist()
        for name in a.namelist():
            if name != "sequence_tracks.json":
                assert b.read(name) == a.read(name), name
        old, new = (json.loads(z.read("sequence_tracks.json"))["seq"]["tracks_data"] for z in (a, b))
    assert all(o % 64 == 0 for o in _data_offsets(scene).values())
    i = new["tracks_id"].index("4")
    for k in new:
        for j in range(len(new["tracks_id"])):
            if j != i or k in ("tracks_id", "tracks_label_class", "tracks_flags"):
                assert new[k][j] == old[k][j], (k, j)
    assert new["tracks_timestamps_us"][i] == [200_000 + round(t * 1e6) for t in times[1:]]
    x, y, z, qx, qy, qz, qw = new["tracks_poses"][i][0]
    assert (x, y) == (30.0, -3.5)  # the later of the two rows at 0 s
    assert z == pytest.approx(GROUND + DIMS[2] / 2)
    assert (qx, qy, qz, qw) == pytest.approx((0.0, 0.0, math.sin(0.05), math.cos(0.05)))


@pytest.mark.parametrize(
    "csv_change,log,rule",
    [
        (None, LOG.replace("LeadBrake standbyState", "LeadBrakeX standbyState"), "EVENT"),
        ("backwards", LOG, "TIME"),
        ("header", LOG, "ESMINI"),
        ("symlink", LOG, "ESMINI"),
    ],
)
def test_apply_refuses_what_it_cannot_read(tmp_path, capsys, csv_change, log, rule):
    """An Event that never started means the scenario did not happen. Bad output is refused before anything is
    written."""
    scene, work = _prepared(tmp_path, capsys)
    text = _esmini_csv([0.05 * k for k in range(205)])
    if csv_change == "backwards":
        text = text.replace("\n3, 0.150,", "\n3, 0.050,")
    elif csv_change == "header":
        text = text.replace("World_Heading_Angle", "Heading")
    if csv_change == "symlink":
        (tmp_path / "elsewhere.csv").write_text(text)
        (work / "esmini.csv").symlink_to(tmp_path / "elsewhere.csv")
    else:
        (work / "esmini.csv").write_text(text)
    (work / "esmini.log").write_text(log)
    before = scene.read_bytes()
    assert O.main(["apply", str(scene), "--work", str(work)]) == 1
    out = capsys.readouterr().out
    assert f"FAIL {rule}: " in out, out
    if csv_change == "header":
        assert "Index [-] , TimeStamp [sec]" in out  # the header is shown (it holds no coordinate)
    assert scene.read_bytes() == before


# --- esmini: build and run (scripts/openscenario.sh) ------------------------------------------------------------
def test_esmini_runs_without_network_or_privilege(tmp_path):
    """esmini parses operator input, so it runs under timeout in a locked-down container. Only regular files come
    back."""
    stub, work = tmp_path / "stub", tmp_path / "work"
    stub.mkdir()
    work.mkdir()
    (work / "resolved.xosc").write_text("<OpenSCENARIO/>")
    (work / "map.xodr").write_text("<OpenDRIVE/>")
    write_exe(stub, "timeout", f'echo "timeout $1" >> "{tmp_path}/calls"; shift; exec "$@"\n')
    write_exe(stub, "sudo", '[ "$1" = chown ] && exit 0; exec "$@"\n')
    write_exe(
        stub,
        "docker",
        f"""\
        printf '%s\\n' "$@" > "{tmp_path}/docker.args"
        dir=$(printf '%s\\n' "$@" | sed -n 's/:\\/work$//p')
        echo csv > "$dir/esmini.csv"; ln -s /etc/hostname "$dir/esmini.log"
        """,
    )
    r = subprocess.run(
        ["bash", "-c", '. "$1"; ESMINI_IMAGE=pai-esmini:test openscenario_run', "_", str(SH)],
        env={"PATH": f"{stub}:/usr/bin:/bin", "OSC_WORK": str(work)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    args = (tmp_path / "docker.args").read_text().splitlines()
    assert args[:2] == ["run", "--rm"]
    for flag in (
        ["--network", "none"],
        ["--read-only"],
        ["--user", "65534"],
        ["--cap-drop", "ALL"],
        ["--security-opt", "no-new-privileges"],
        ["--pids-limit", "256"],
        ["--memory", "4g"],
    ):
        assert any(args[k : k + len(flag)] == flag for k in range(len(args))), flag
    mounts = [args[k + 1] for k, a in enumerate(args) if a in ("-v", "--volume", "--mount")]
    assert mounts == [f"{work}/esmini:/work"]
    assert "timeout 10m" in (tmp_path / "calls").read_text()
    assert (work / "esmini.csv").read_text() == "csv\n" and not (work / "esmini.log").exists()
    # the image: the step after the fetch fails if it reaches the network. CMake downloads nothing, no frontend image
    pins = pins_env()
    df = subprocess.run(
        ["bash", "-c", '. "$1"; openscenario_dockerfile', "_", str(SH)],
        capture_output=True,
        text=True,
        env={**os.environ, **pins},
        timeout=30,
    ).stdout.replace("\\\n", " ")
    assert set(re.findall(r"^FROM (\S+)", df, re.M)) == {pins["PIN_UBUNTU_2204"]}, df
    for ref, pin in (("HEAD", "PIN_ESMINI_REF"), ("HEAD:externals/fmt", "PIN_ESMINI_FMT_REF")):
        check = rf'(?:test|\[) "?\$\(git rev-parse {ref}\)"? = {pins[pin]}\b'
        assert re.search(check, df), f"the build checks {ref} against {pin}"
    build, runtime = df.split("\nFROM ", 1)
    runs = [line for line in build.splitlines() if line.startswith("RUN ")]
    assert "apt-get install" in runs[0] and "git fetch" in runs[1] and "--network" not in runs[0] + runs[1]
    assert len(runs) > 2 and all(line.startswith("RUN --network=none ") for line in runs[2:]), runs
    assert "! getent hosts github.com" in runs[2] and "-DDOWNLOAD_EXTERNALS=OFF" in build
    assert "RUN " not in runtime and "# syntax" not in df
    # without pins.env (no esmini commit or base) the image step stops before docker
    (tmp_path / "docker.args").unlink()
    r = subprocess.run(
        ["bash", "-c", '. "$1"; openscenario_image', "_", str(SH)],
        env={"PATH": f"{stub}:/usr/bin:/bin", "OSC_WORK": str(work)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode != 0 and "pins.env not loaded" in r.stderr and not (tmp_path / "docker.args").exists()


def test_length_follows_the_driver(tmp_path, capsys):
    """VaVAM's control step is 500 ms, so the rollout still ends with its tracks."""
    steps = {}
    for driver in ("alpamayo1_5", "vavam"):
        rc, out = _prepare(
            tmp_path, _scene(tmp_path / f"{driver}.usdz"), _example("lead_brake"), capsys=capsys, driver=driver
        )
        assert rc == 0, out
        r = json.loads((tmp_path / "w" / "prepare.json").read_text())
        steps[driver] = r["n_sim_steps"]
        assert r["n_sim_steps"] * r["control_timestep_us"] <= r["T_s"] * 1e6
    assert steps["alpamayo1_5"] == 5 * steps["vavam"]


def test_length_check_stops_another_step(tmp_path):
    """A plugin can bring another control step than prepare.json has."""
    (tmp_path / "prepare.json").write_text('{"n_sim_steps": 20, "control_timestep_us": 500000}')
    for cfg, rc in (("3000000 20 500000", 0), ("3000000 100 500000", 1), ("1700000 20 100000", 1)):
        env = {**os.environ, "OSC_WORK": str(tmp_path), "OSC_SH": str(SH), "CFG": f"OWN_START_CFG {cfg}"}
        r = subprocess.run(
            [
                "bash",
                "-c",
                'source "$OSC_SH"; own_scene_wizard_cfg() { OWN_WIZARD_CFG="$CFG"; }; openscenario_length_check run -- a=1',
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        assert r.returncode == rc, r.stdout + r.stderr


def test_single_noisy_yaw_passes():
    """A real track has a few poses with a wrong yaw: the median decides."""
    poses = _poses([1.4 * i for i in range(100)])
    poses[40] = _poses([1.4 * 40], yaw=2.4)[0]
    assert O._heading_check([i * 100_000 for i in range(100)], poses) < 1


# --- AlpaSim at the pin -----------------------------------------------------------------------------------------
def test_timing_defaults_match_alpasim():
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(p: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{p}"], capture_output=True, text=True, check=True
        ).stdout

    config = show("src/wizard/configs/base_config.yaml")
    for key, value in (
        ("control_timestep_us", O.CONTROL_TIMESTEP_US),
        ("force_gt_duration_us", O.FORCE_GT_DURATION_US),
        ("min_traffic_duration_us", O.MIN_TRAFFIC_DURATION_US),
    ):
        assert int(re.search(rf"^    {key}: ([0-9_]+)", config, re.M).group(1)) == value, key
    vavam = show("src/wizard/configs/driver/vavam_configs.yaml")
    got = [
        int(re.search(rf"^    {k}: ([0-9_]+)", vavam, re.M)[1]) for k in ("control_timestep_us", "force_gt_duration_us")
    ]
    assert tuple(got) == O.DRIVER_TIMING["vavam"]
    labels = show("src/runtime/alpasim_runtime/video_model/utils.py") + show(
        "src/trafficsim/alpasim_trafficsim/catk/obstacle_classes.py"
    )
    assert all(f'"{label}"' in labels for label in O.VEHICLE_LABELS)
