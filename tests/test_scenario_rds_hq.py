"""The Route B adapter of the scenario builder (scripts/cosmos3/scenario_rds_hq.py). Offline: no esmini, renderer,
GPU or AWS. The rig is a made-up file in the form of NVIDIA's hyperion8.json.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

import cfn
from helpers import load_module

ROOT = cfn.REPO_ROOT
SRB = load_module("scenario_rds_hq", ROOT / "scripts/cosmos3/scenario_rds_hq.py")
P = SRB.PREVIEW  # the round trip measures with the preview's verdict
RDS = load_module("rds_hq_write_srb", ROOT / "scripts/cosmos3/rds_hq_write.py")
XODR = (ROOT / "scripts/openscenario_examples/straight_2lane.xodr").read_bytes()  # lanes -1, -2 of 3.5 m, y < 0
XOSC_SHA = hashlib.sha256(b"a made-up scenario.xosc").hexdigest()
CAMS = ["camera_front_wide_120fov", "camera_cross_left_120fov"]
CV_TO_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # OpenCV camera axes in vehicle FLU
DIMS = [4.6, 1.9, 1.5]
AHEAD = SRB.EGO_FRONT_M - DIMS[0] / 2  # the Ego box centre, ahead of the vehicle origin
# The straight_2lane lanes on a left arc that starts with a heading of 0.6 rad
HDG, RADIUS = 0.6, 250.0
CURVE_XODR = XODR.replace(
    b'hdg="0" length="500"><line/>', f'hdg="{HDG}" length="500"><arc curvature="{1 / RADIUS}"/>'.encode()
)
LANE_R = RADIUS + 5.25  # the centre of lane -2, on the outside of the curve
# A tight curve, 250 m long (under one turn)
TIGHT = 50.0
TIGHT_XODR = XODR.replace(b'length="500"', b'length="250"').replace(
    b'hdg="0" length="250"><line/>', f'hdg="{HDG}" length="250"><arc curvature="{1 / TIGHT}"/>'.encode()
)


def _mount(yaw, x, y, z):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ CV_TO_FLU
    T[:3, 3] = [x, y, z]
    return T


RIG = {"camera_front_wide_120fov": _mount(0.0, 1.7, 0.0, 1.4), "camera_cross_left_120fov": _mount(1.0, 2.5, 0.9, 0.9)}
INTRINSIC = [960.0, 540.0, 1924, 1084, 0.0, 1e-3, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0, 0]


def _speed_up(t, x0, t0, dur=2.0):
    """(position, speed): 12 m/s from x0 until t0, then + 1.5 m/s² for dur seconds."""
    if t <= t0:
        return x0 + 12 * t, 12.0
    u = min(t - t0, dur)
    x = x0 + 12 * t0 + 12 * u + 0.75 * u * u
    return x + (12 + 1.5 * dur) * (t - t0 - u), 12 + 1.5 * u


def _cutter(t):
    """40 m ahead in the left lane at 12 m/s, into the Ego's lane over 3-6 s, then 15 m/s by 8 s."""
    x, vx = _speed_up(t, 90.0, 6.0)
    a = math.pi * min(max(t - 3, 0), 3) / 3
    y, vy = -1.75 - 1.75 * (1 - math.cos(a)), (-1.75 * math.pi / 3 * math.sin(a) if 3 < t < 6 else 0.0)
    return [x, y, 0.0, math.atan2(vy, vx), math.hypot(vx, vy)]


def _on_curve(arc, speed, radius=RADIUS):
    """The row of a car `arc` m along lane -2 of CURVE_XODR (or TIGHT_XODR) from the Ego's start at s = 50 m."""
    lane_r = radius + 5.25
    th = 50 / radius + arc / lane_r
    cx, cy = -radius * math.sin(HDG), radius * math.cos(HDG)  # the centre of the arc
    x, y = cx + lane_r * math.sin(HDG + th), cy - lane_r * math.cos(HDG + th)
    return [x, y, 0.0, math.atan2(math.sin(HDG + th), math.cos(HDG + th)), speed]


def _straight_ego(t):
    return [50 + 15 * t, -5.25, 0.0, 0.0, 15.0]


# esmini.log start lines, as openscenario.event_times reads them
CUT_IN_LOG = (
    "3.000: CutterCutsIn standbyState -> startTransition -> runningState\n"
    "6.000: CutterMatchesSpeed standbyState -> startTransition -> runningState\n"
)


def _run(tmp_path, xodr=XODR, ego_row=_straight_ego, actor=("Cutter", _cutter), kind="cut_in", verdict=None):
    """A preview run folder and the rig. The default cut-in: closest TTC 17.4 m / 3 m/s at 6 s, closest gap 14.4 m.
    No TTC comes below BRAKE_TTC_S, so the videos' Ego does not brake."""
    run = tmp_path / "run"
    (run / "input").mkdir(parents=True)
    (run / "preview").mkdir()
    (run / "input/map.xodr").write_bytes(xodr)
    sha = {"xosc": XOSC_SHA, "xodr": hashlib.sha256(xodr).hexdigest()}
    name, motion = actor
    scenario = {
        "schema": 1,
        "name": "cut_in_left",
        "description": "A car in the left lane cuts in ahead of the ego, 3 m/s slower",
        "route": "b",
        "sha256": sha,
        "ego": {"lane": 1, "start_m": 50, "speed_mps": 15},
        "actors": [{"name": name, "type": "car", "dims": DIMS}],
        "events": ["CutterCutsIn", "CutterMatchesSpeed"] if kind == "cut_in" else [],
        "expect": {"kind": kind, **P.EXPECT_DEFAULTS[kind]},
        "look": {"weather": "rain", "time_of_day": "day"},
        "tags": {},
        "bind": {},
        "source": {},
        "map": {"kind": "template", "ref": "straight_2lane"},
    }
    (run / "input/scenario.json").write_text(json.dumps(scenario))
    t = [round(i * 0.05, 6) for i in range(281)]  # 0-14 s
    tracks = {
        "schema": 1,
        "dt_s": 0.05,
        "entities": {
            "Ego": {"type": "car", "dims": DIMS, "role": "ego"},
            name: {"type": "car", "dims": DIMS, "role": "actor"},
        },
        "t": t,
        "poses": {"Ego": [ego_row(s) for s in t], name: [motion(s) for s in t]},
    }
    shown, block = P.brake_run(tracks, scenario)
    (run / "preview/tracks.json").write_text(json.dumps(shown))
    verdict = {**P.verdict(tracks, CUT_IN_LOG if kind == "cut_in" else "", scenario), "shown": block, **(verdict or {})}
    (run / "preview/verdict.json").write_text(json.dumps(verdict))
    rig = tmp_path / "hyperion8.json"
    rig.write_text(
        json.dumps({c: {"ftheta_intrinsics": INTRINSIC, "camera_to_vehicle": T.tolist()} for c, T in RIG.items()})
    )
    return run, ["--run", str(run), "--rig", str(rig), "--cameras", ",".join(CAMS), "--out", str(tmp_path / "out")]


def _clip(out):
    return RDS.build_clip(out / "scene", out / "map", json.loads((out / "map-alignment.json").read_text()))


def _rigid(T):
    return np.allclose(T[3], [0, 0, 0, 1]) and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)


def _mean_y(layer):
    return sorted(
        round(float(np.mean(np.asarray(lab["labelData"]["shape3d"]["polyline3d"]["vertices"])[:, 1])), 3)
        for lab in layer["labels"]
    )


def test_a_compiled_cut_in_passes_build_clip_and_its_round_trip(tmp_path):
    """The round trip measures the verdict's numbers again from the written boxes and poses."""
    run, argv = _run(tmp_path)
    verdict = json.loads((run / "preview/verdict.json").read_text())
    assert verdict["label"] == "met" and verdict["min_ttc_s"] == pytest.approx(5.8) and verdict["t_min_ttc_s"] == 6.0
    out = tmp_path / "out"
    assert SRB.main(argv) == 0
    clip = _clip(out)
    assert clip["clip_id"] == f"scenario-cut_in_left-{XOSC_SHA[:12]}" and RDS.CLIP_ID.fullmatch(clip["clip_id"])
    assert clip["frames"] == len(clip["objects"]) == 297
    assert all(set(f) == {"Cutter"} for f in clip["objects"]), "the first and last frames hold their records"
    assert clip["objects"][0]["Cutter"]["object_type"] == "Car" and clip["objects"][0]["Cutter"]["object_is_moving"]
    scene = json.loads((out / "scene/scene.json").read_text())
    assert scene["scenario"]["window_s"] == pytest.approx([1.05, 10.95]), "centred on t_min_ttc_s = 6 s"
    # the Ego box centre at 1.05 s is x = 65.75 m, and the rear axle is AHEAD behind it
    assert np.allclose(np.load(out / "scene/rig_world.npy")[0][:3, 3], [65.75 - AHEAD, -5.25, 0.0])
    v2w = clip["vehicle_to_world"]
    assert v2w.shape == (298, 4, 4) and np.allclose(v2w[0], np.eye(4)) and np.allclose(v2w[-1][:3, 3], [148.5, 0, 0])
    for c in CAMS:
        poses = clip["camera_poses"][c]
        assert poses.shape == (297, 4, 4) and np.allclose(poses[0], RIG[c]) and all(_rigid(T) for T in poses)
        assert list(clip["intrinsics"][c]) == INTRINSIC
    (lidar,) = clip["rig"]["rig"]["sensors"]
    assert lidar["nominalSensor2Rig_FLU"] == {"roll-pitch-yaw": [0.0, 0.0, 0.0], "t": [1.14, 0.0, 1.94]}
    # y relative to the Ego in lane -2
    assert _mean_y(clip["layers"]["3d_lanelines"]) == [1.75]
    # the WSM renderer draws a pair outside the RDS-HQ vocabulary as a solid line in its OTHER colour
    (border,) = clip["layers"]["3d_lanelines"]["labels"]
    attrs = {a["name"]: a["enumsList"]["enumsList"] for a in border["labelData"]["shape3d"]["attributes"]}
    assert attrs == {"colors": ["WHITE"], "styles": ["LONG_DASHED_SINGLE"]}
    assert _mean_y(clip["layers"]["3d_road_boundaries"]) == [-1.75, 5.25]
    assert clip["map_anchor"]["anchor_residual_m"]["max"] < 1e-6
    rt = json.loads((out / "roundtrip.json").read_text())
    assert rt["ok"] and not rt["written"]["collision"]
    assert rt["written"]["min_ttc_s"] == pytest.approx(5.8, abs=0.1)
    assert rt["written"]["min_gap_m"] == pytest.approx(14.4, abs=0.05)
    assert rt["run"]["min_ttc_s"] == pytest.approx(5.8) and rt["run"]["min_gap_m"] == pytest.approx(14.4)


def test_a_lead_car_on_a_curve_keeps_its_place_and_gap(tmp_path):
    """The round trip measures the gap along the Ego's path, where a straight corridor would lose the car."""

    def lead(t):  # 60 m gap at 0 s, 12 m/s until 8 s, then + 1.5 m/s²
        arc, v = _speed_up(t, DIMS[0] + 60.0, 8.0, dur=6.0)
        return _on_curve(arc, v)

    run, argv = _run(
        tmp_path,
        CURVE_XODR,
        lambda t: _on_curve(15 * t, 15.0),
        ("Lead", lead),
        kind="none",
    )
    out = tmp_path / "out"
    assert SRB.main(argv) == 0
    clip = _clip(out)
    assert clip["map_anchor"]["anchor_residual_m"]["max"] < 1e-6
    # frame 0 = 3.05 s: the Ego 45.75 m and the lead 101.2 m along the lane
    ego0 = _on_curve(45.75, 15.0)
    heading = ego0[3]
    rig0 = np.load(out / "scene/rig_world.npy")[0]
    assert np.allclose(rig0[:3, 3], [ego0[0] - AHEAD * math.cos(heading), ego0[1] - AHEAD * math.sin(heading), 0.0])
    assert math.atan2(rig0[1, 0], rig0[0, 0]) == pytest.approx(heading)
    turn = (101.2 - 45.75) / LANE_R
    box = json.loads((out / "scene/scene.json").read_text())["objects"][0]["boxes"][0]
    want = [LANE_R * math.sin(turn) + AHEAD, LANE_R * (1 - math.cos(turn)), DIMS[2] / 2, *DIMS, turn]
    assert box == pytest.approx(want, abs=1e-6)
    rt = json.loads((out / "roundtrip.json").read_text())
    assert rt["ok"] and rt["written"]["min_gap_m"] == pytest.approx(33.0, abs=0.05)
    assert rt["written"]["min_ttc_s"] == pytest.approx(12.0, abs=0.1)


def test_an_ego_that_brakes_to_a_stop_on_a_tight_curve_passes_its_round_trip(tmp_path):
    """The round trip measures along ego_path, as shown does: the braking Ego's rows end where it stops, and the car
    lies off the straight end of their corridor."""
    run, argv = _run(
        tmp_path,
        TIGHT_XODR,
        lambda t: _on_curve(12 * t, 12.0, TIGHT),
        ("Obstacle", lambda t: _on_curve(35.0, 0.0, TIGHT)),
        kind="stopped_ahead",
    )
    shown = json.loads((run / "preview/verdict.json").read_text())["shown"]
    assert shown["t_brake_s"] is not None and shown["collision"] is None and shown["min_gap_m"] > 5
    assert SRB.main(argv) == 0
    rt = json.loads((tmp_path / "out/roundtrip.json").read_text())
    assert rt["run"]["min_gap_m"] == shown["min_gap_m"]
    assert rt["written"]["min_gap_m"] == pytest.approx(shown["min_gap_m"], abs=0.01)


def test_the_round_trip_stops_another_map_a_moved_box_or_another_verdict(tmp_path):
    """It stops before any GPU work. A refused build leaves no map-alignment.json, so build_clip does not read the
    scene."""
    run, argv = _run(tmp_path)
    out = tmp_path / "out"
    assert SRB.main(argv) == 0

    (run / "input/map.xodr").write_bytes(XODR + b"\n")
    with pytest.raises(SRB.RoundTripError, match="map.xodr has sha256"):
        SRB.roundtrip(run, out)
    (run / "input/map.xodr").write_bytes(XODR)

    scene = json.loads((out / "scene/scene.json").read_text())
    kept = json.dumps(scene)
    for o in scene["objects"]:
        o["boxes"] = [[b[0] - 3.0, *b[1:]] for b in o["boxes"]]
    (out / "scene/scene.json").write_text(json.dumps(scene))
    with pytest.raises(SRB.RoundTripError, match="min TTC: written 4.8.*min gap: written 11.4") as e:
        SRB.roundtrip(run, out)
    assert e.value.report["ok"] is False
    (out / "scene/scene.json").write_text(kept)

    verdict = json.loads((run / "preview/verdict.json").read_text())
    crash = {**verdict, "shown": {**verdict["shown"], "collision": "Cutter"}}
    (run / "preview/verdict.json").write_text(json.dumps(crash))
    with pytest.raises(SRB.RoundTripError) as e:  # build() refuses it first (the window test)
        SRB.roundtrip(run, out)
    problems = e.value.report["problems"]
    assert len(problems) == 2 and problems[0].startswith("the run (preview/tracks.json) measures collision False")
    assert problems[1] == "collision: written False, shown True"
    assert (out / "map-alignment.json").exists() and SRB.main(argv) == 1
    assert not (out / "map-alignment.json").exists()


def test_the_window_sits_around_the_event_inside_a_kept_scenario_on_its_own_road(tmp_path):
    """The event is the closest TTC of the videos' run, else the first event start, else the middle."""
    end = 14_000_000
    assert SRB.window_start(0, end, 6.0) == 1_050_000
    assert SRB.window_start(0, end, 1.0) == 0
    assert SRB.window_start(0, end, 13.5) == end - SRB.WINDOW_US == 4_100_000
    assert SRB.window_start(0, end, None) == 2_050_000
    assert SRB.event_time({"t_min_ttc_s": None, "event_starts": {"B": 4.0, "A": 2.5}}) == (2.5, "event_starts")
    with pytest.raises(SRB.InputError, match="set scenario.length_s to 10 or more"):
        SRB.window_start(0, 8_000_000, 4.0)

    run, _ = _run(tmp_path, verdict={"label": "missed", "keep": False})
    rig = tmp_path / "hyperion8.json"
    with pytest.raises(SRB.InputError, match="label missed, keep false: Route B renders a kept preview only"):
        SRB.build(run, rig, CAMS, tmp_path / "out")
    verdict = {**json.loads((run / "preview/verdict.json").read_text()), "label": "met", "keep": True}
    old = {k: v for k, v in verdict.items() if k != "shown"}
    crash = {**verdict, "shown": {**verdict["shown"], "collision": "Cutter"}}
    for doc, match in (
        (old, "no shown block"),
        (crash, "shown.collision Cutter: the Ego of the videos still meets it"),
    ):
        (run / "preview/verdict.json").write_text(json.dumps(doc))
        with pytest.raises(SRB.InputError, match=match):
            SRB.build(run, rig, CAMS, tmp_path / "out")
    later = {**verdict, "shown": {**verdict["shown"], "t_min_ttc_s": 8.0}}  # the videos' closest TTC, not the verdict's
    (run / "preview/verdict.json").write_text(json.dumps(later))
    scene = SRB.build(run, rig, CAMS, tmp_path / "out")
    assert scene["scenario"]["window_s"][0] == pytest.approx(3.05) and scene["scenario"]["event_from"] == "t_min_ttc_s"
    tracks = json.loads((run / "preview/tracks.json").read_text())
    (run / "preview/tracks.json").write_text(json.dumps({k: v for k, v in tracks.items() if k != "ego_path"}))
    with pytest.raises(SRB.InputError, match="ego_path must have one row .* preview the spec again"):
        SRB.build(run, rig, CAMS, tmp_path / "out")
    (run / "preview/tracks.json").write_text(json.dumps(tracks))
    scenario = json.loads((run / "input/scenario.json").read_text())
    (run / "input/scenario.json").write_text(json.dumps({**scenario, "map": {"kind": "scene", "ref": "<run-id>"}}))
    with pytest.raises(SRB.InputError, match="map.kind scene: Route B reads a road that compile makes"):
        SRB.build(run, rig, CAMS, tmp_path / "out")
