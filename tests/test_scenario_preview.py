"""The scenario preview (scripts/scenario/preview.py and render.py). Offline: the compiled folders come from
scripts/openscenario_examples/, and esmini's CSV and log use the layout of test_openscenario.py."""

from __future__ import annotations

import json
import math
import re

import pytest
from PIL import Image

import cfn
from helpers import load_module, xodr_road
from test_openscenario import DIMS, EXAMPLES, HEADER, RIG_BBOX, _scene

ROOT = cfn.REPO_ROOT
P = load_module("scenario_preview", ROOT / "scripts/scenario/preview.py")
R = load_module("scenario_render", ROOT / "scripts/scenario/render.py")
MAP = (EXAMPLES / "straight_2lane.xodr").read_text()
CAR = [4.6, 1.9, 1.5]
ACTOR = {"cut_in": "Cutter", "lead_brake": "Lead", "stopped_ahead": "Obstacle"}
EVENTS = {
    "cut_in": ["CutterCutsIn", "CutterMatchesSpeed", "CutterSlows"],
    "lead_brake": ["LeadBrake"],
    "stopped_ahead": [],
}


def _compiled(tmp_path, xosc: str = "cut_in", xodr: str = MAP, length: float | None = None, **over):
    """A compiled folder from an example (length sets its Length parameter)."""
    d = tmp_path / "input"
    d.mkdir()
    text = (EXAMPLES / f"{xosc}.xosc").read_text()
    if length is not None:
        text, n = re.subn(r'(name="Length" parameterType="double" value=")[^"]*', rf"\g<1>{length}", text)
        assert n == 1
    (d / "scenario.xosc").write_text(text)
    (d / "map.xodr").write_text(xodr)
    doc = {
        "schema": 1,
        "name": xosc,
        "route": "preview",
        "ego": {"lane": 1, "start_m": 50, "speed_mps": 15},
        "actors": [{"name": ACTOR[xosc], "type": "car", "dims": CAR}],
        "events": EVENTS[xosc],
        "expect": {"kind": xosc},
        "sha256": {"xosc": "a" * 64, "xodr": "b" * 64},
        **over,
    }
    (d / "scenario.json").write_text(json.dumps(doc))
    return d, doc


def _csv(other: str, rows: list) -> str:
    """esmini.csv of Ego and one other entity: rows of (t, Ego (speed, x, y, z, h), other)."""
    cells = [
        f"{k}, {t:.3f}, Ego, 0, {', '.join(map(str, e))}, {other}, 1, {', '.join(map(str, o))}"
        for k, (t, e, o) in enumerate(rows)
    ]
    return "esmini GIT REV: test\n" + HEADER + "\n" + "\n".join(cells) + "\n"


# --- resolve_preview --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "xosc,xodr,ego,lane,step",
    [
        ("cut_in", MAP, {"lane": 1, "start_m": 50, "speed_mps": 15}, ("1", -2), 1.5),  # lane 1: the rightmost
        ("cut_in", MAP, {"lane": 2, "start_m": 50, "speed_mps": 15}, ("1", -1), 1.5),
        ("cut_in", MAP, {"lane": 1, "start_m": 290, "speed_mps": 15}, ("1", -2), 1.5),  # at the lane's end at 14 s
        ("lead_brake", xodr_road(), {"lane": 1, "start_m": 90, "speed_mps": 5}, ("1", -1), 0.5),  # into the arc
    ],
)
def test_resolve_preview_drives_the_ego_along_the_spec_lane(tmp_path, xosc, xodr, ego, lane, step):
    """Without a scene: one vertex per control step on the lane centre, up to the lane's end."""
    d, _ = _compiled(tmp_path, xosc, xodr, ego=ego)
    root = P.map_check.parse_xml(P.resolve_preview(d).decode(), "resolved.xosc")
    first = root.find("Storyboard/Init/Actions")[0]
    assert first.get("entityRef") == "Ego"
    start = first.find("PrivateAction/TeleportAction/Position/WorldPosition")
    vertices = list(root.iter("Vertex"))
    pts = [tuple(float(v.find("Position/WorldPosition").get(k)) for k in ("x", "y", "h")) for v in vertices]
    assert tuple(float(start.get(k)) for k in ("x", "y", "h")) == pts[0]
    stop = float(root.find(".//StopTrigger//SimulationTimeCondition").get("value"))
    times = [float(v.get("time")) for v in vertices]
    assert times == pytest.approx([k * 0.1 for k in range(len(times))]) and stop <= times[-1] < stop + 0.2
    centre = next(ln for ln in P.map_check.read_map(xodr)[0] if (ln.road, ln.lid) == lane).pts
    for (x, y, h), nxt in zip(pts, pts[1:]):
        q, _ = P.map_check.project(centre, (x, y, centre[0][2]))
        assert math.dist(q[:2], (x, y)) < 0.01  # on the lane's centre
        assert math.dist((x, y), nxt[:2]) == pytest.approx(step, abs=1e-3)  # at the speed
        assert h == pytest.approx(math.atan2(nxt[1] - y, nxt[0] - x), abs=0.01)
    if xodr == MAP:
        assert pts[0][0] == pytest.approx(ego["start_m"])
    boxes = P.boxes(P.resolve_preview(d))
    assert boxes[ACTOR[xosc]] == ((0.0, 0.0, CAR[2] / 2), tuple(CAR))
    assert boxes["Ego"] == P.boxes((d / "scenario.xosc").read_bytes())["Ego"] == ((0.0, 0.0, 0.75), (4.6, 1.9, 1.5))


GEO = "<geoReference>+proj=tmerc +lat_0=37.12345678 +lon_0=-122.98765432</geoReference>"


@pytest.mark.parametrize(
    "over,rule,needle",
    [
        ({"ego": {"lane": 3, "start_m": 50, "speed_mps": 15}}, "EGO_LANE", "ego.lane 3"),
        (
            {"ego": {"lane": 1, "start_m": 450, "speed_mps": 15}},
            "EGO_PATH",
            "drives 210.0 m in 14 s, past the end of road 1 lane -2",
        ),
        ({"actors": []}, "DIMS", "agent Cutter"),
        ({"expect": {"kind": "cut_in", "corridor": 3}}, "EXPECT", "expect.corridor"),
        ({"length": 121}, "LENGTH", "at most 120 s"),
        ({"xodr": xodr_road(header=GEO)}, "MAP", "GEO_REFERENCE"),
    ],
)
def test_resolve_preview_refuses_what_esmini_cannot_drive(tmp_path, over, rule, needle):
    """A map refusal names the rule only: its text can hold map coordinates."""
    d, _ = _compiled(tmp_path, **over)
    with pytest.raises(P.Refused) as e:
        P.resolve_preview(d)
    assert any(r == rule and needle in text for r, text in e.value.fails), e.value.fails
    assert "lat_0" not in str(e.value.fails)


def test_resolve_preview_with_a_scene_is_prepare_and_keeps_its_boxes(tmp_path):
    """With a scene it is openscenario.prepare with the bind. tracks.json places the Ego box by the rig box's
    centroid."""
    d, doc = _compiled(tmp_path, "lead_brake", bind={"Lead": "4"})
    resolved = P.resolve_preview(d, scene=_scene(tmp_path / "scene.usdz"), work=tmp_path / "w")
    assert resolved == (tmp_path / "w/resolved.xosc").read_bytes()
    assert P.boxes(resolved) == {
        "Ego": (tuple(RIG_BBOX["centroid"]), tuple(RIG_BBOX["dim"])),
        "Lead": ((0.0, 0.0, DIMS[2] / 2), tuple(DIMS)),
    }
    tracks = P.tracks_json(_csv("Lead", [(0.0, (15, 9, 0, 0, 0), (15, 40, 0, 0, 0))]), doc, resolved)
    assert tracks["poses"]["Ego"][0][:2] == [9 + RIG_BBOX["centroid"][0], 0.0]
    assert tracks["entities"]["Lead"]["dims"] == DIMS


# --- tracks.json ------------------------------------------------------------------------------------------------
def test_tracks_json_normalises_esmini_output(tmp_path):
    """One row per esmini time (of two rows at 0 s, the later) and headings in -π to π."""
    d, doc = _compiled(tmp_path, actors=[{"name": "Cutter", "type": "bus", "dims": [12.0, 2.5, 3.2]}])
    rows = [
        (0.0, (15, 50, -5.25, 0, 0), (12, 99, 9, 0, 0)),  # esmini's initialisation row
        (0.0, (15, 50, -5.25, 0, 0), (12, 90, -1.75, 0, 3.2)),
        (0.05, (15, 50.75, -5.25, 0, 0), (12, 90.6, -1.75, 0, 3.2)),
        (0.1, (15, 51.5, -5.25, 0, 0), (12, 91.2, -1.75, 0, 3.2)),
    ]
    tracks = P.tracks_json(_csv("Cutter", rows), doc, P.resolve_preview(d))
    assert (tracks["schema"], tracks["dt_s"], tracks["t"]) == (1, 0.05, [0.0, 0.05, 0.1])
    assert tracks["entities"] == {
        "Ego": {"type": "car", "dims": CAR, "role": "ego"},  # the Ego box of cut_in.xosc
        "Cutter": {"type": "bus", "dims": [12.0, 2.5, 3.2], "role": "actor"},
    }
    assert tracks["poses"]["Ego"] == [[50 + 0.75 * k, -5.25, 0.0, 0.0, 15.0] for k in range(3)]
    assert tracks["poses"]["Cutter"][0] == [90.0, -1.75, 0.0, pytest.approx(3.2 - 2 * math.pi), 12.0]


# --- verdict ----------------------------------------------------------------------------------------------------
def _tracks(T: float, ego, actors: dict) -> dict:
    """tracks.json at 20 Hz for T s. ego and actors map t to (x, y, yaw, speed)."""
    t = [round(k * 0.05, 6) for k in range(round(T / 0.05) + 1)]
    ents = {"Ego": {"type": "car", "dims": CAR, "role": "ego"}}
    ents |= {n: {"type": "car", "dims": CAR, "role": "actor"} for n in actors}
    poses = {n: [[x, y, 0.0, h, v] for x, y, h, v in map(f, t)] for n, f in {"Ego": ego, **actors}.items()}
    return {"schema": 1, "dt_s": 0.05, "entities": ents, "t": t, "poses": poses}


def _arc(s: float, offset: float, speed: float, radius: float = 100.0) -> tuple:
    """A pose s m along a left curve from (0, 0) heading +x, offset m to its left."""
    a = s / radius
    return (radius - offset) * math.sin(a), radius - (radius - offset) * math.cos(a), a, speed


def _straight(x0: float, v: float, y=lambda t: 0.0):
    return lambda t: (x0 + v * t, y(t), 0.0, v)


def _lead_brakes(t: float) -> tuple:
    """A lead 30 m ahead at 15 m/s that brakes at 4 m/s² from 1 s to 2 s."""
    u = min(max(t - 1, 0.0), 1.0)
    return 30 + 15 * t - 2 * u * u - 4 * max(t - 2, 0.0), 0.0, 0.0, 15 - 4 * u


EGO_15 = _straight(0, 15)
CUT_IN_CLOSE = _tracks(3, EGO_15, {"Cutter": _straight(16, 12, lambda t: max(0.0, 3.5 * (1 - t / 2)))})
SAME_SPEED = _tracks(3, EGO_15, {"Cutter": _straight(30, 15)})  # in the Ego lane from the start, 25.4 m ahead


@pytest.mark.parametrize(
    "tracks,expect,events,log,want,needle",
    [
        # On a curve the gap is measured along the Ego's path: across its heading the car is 2 m off its lane
        (
            _tracks(
                4,
                lambda t: _arc(10 * t, 0.0, 10),
                {"Cutter": lambda t: _arc(20 + 10 * t, min(3.5, max(0.0, 3.5 * (1.5 - t))), 10)},
            ),
            {"kind": "cut_in"},
            ["CutterCutsIn"],
            "0.500: CutterCutsIn standbyState -> startTransition -> runningState\n",
            {"label": "met", "event_starts": {"CutterCutsIn": 0.5}, "min_gap_m": pytest.approx(15.4, abs=0.5)},
            None,
        ),
        # 3 m/s slower than the Ego, into its lane
        (
            CUT_IN_CLOSE,
            {"kind": "cut_in"},
            [],
            "",
            {"label": "close_call", "min_gap_m": 2.4, "min_ttc_s": 0.8, "t_min_ttc_s": 3.0},
            None,
        ),
        (CUT_IN_CLOSE, {"kind": "cut_in", "close_ttc_s": 0.5, "close_gap_m": 1}, [], "", {"label": "met"}, None),
        # Into the Ego lane beside it, at its speed: a crash is kept
        (
            _tracks(4, EGO_15, {"Cutter": _straight(0, 15, lambda t: 3.5 * min(1.0, max(0.0, (3 - t) / 2)))}),
            {"kind": "cut_in"},
            [],
            "",
            {"label": "collision"},
            "Ego and Cutter overlap at 1.95 s",
        ),
        (SAME_SPEED, {"kind": "cut_in"}, [], "", {"label": "missed"}, None),  # it never comes in: it is in
        (
            _tracks(3, EGO_15, {"Lead": _lead_brakes}),
            {"kind": "lead_brake"},
            [],
            "",
            {"label": "met", "min_gap_m": 19.4, "min_ttc_s": 4.85, "t_min_ttc_s": 3.0},
            None,
        ),
        (SAME_SPEED, {"kind": "lead_brake"}, [], "", {"label": "missed"}, None),
        (
            SAME_SPEED,
            {},
            ["LeadBrake"],
            "",
            {"label": "missed", "missed_events": ["LeadBrake"]},
            "event(s) LeadBrake never",
        ),
        # A slower car in the next lane is not in the corridor: no gap
        (
            _tracks(3, EGO_15, {"Car": _straight(10, 10, lambda t: 3.5)}),
            {},
            [],
            "",
            {"label": "met", "min_gap_m": None, "min_ttc_s": None},
            None,
        ),
        # The scenario ends before the stopped car
        (
            _tracks(0.5, EGO_15, {"Obstacle": _straight(30, 0)}),
            {"kind": "stopped_ahead"},
            [],
            "",
            {"label": "close_call", "min_gap_m": 17.9, "min_ttc_s": 1.193},
            None,
        ),
    ],
    ids=[
        "cut_in_on_a_curve",
        "close_call",
        "thresholds_from_expect",
        "cut_in_beside_the_ego",
        "cut_in_from_inside_the_lane",
        "lead_brake",
        "no_brake",
        "event_missed",
        "next_lane",
        "stopped_ahead",
    ],
)
def test_verdict_labels(tracks, expect, events, log, want, needle):
    """In order: missed (an event never started), collision, missed (the kind's rule did not happen), close_call
    (below the thresholds, which expect overrides), met. keep is false only for missed. Gap and TTC count only actors
    in the Ego corridor ahead."""
    doc = {"events": events, "expect": expect, "sha256": {"xosc": "a" * 64, "xodr": "b" * 64}}
    v = P.verdict(tracks, log, doc)
    want = {"missed_events": [], **want}
    assert {k: v[k] for k in want} == want, v
    assert (v["keep"], v["kind"]) == (want["label"] != "missed", expect.get("kind", "none"))
    assert (v["fps"], v["window_s"], v["sha256"]) == (16, [0.0, tracks["t"][-1]], doc["sha256"])
    if needle:  # no field holds the colliding actor and its time
        assert needle in v["reason"], v["reason"]


def test_the_measure_takes_the_boxes_and_stops_the_gap_at_zero():
    """measure() serves the verdict and the Route B round trip. A turned box beside the Ego that does not touch it is
    no collision."""

    def tracks(row0, row1):
        car = {"type": "car", "dims": CAR}
        return {
            "t": [0.0, 0.1],
            "entities": {"Ego": {**car, "role": "ego"}, "A": {**car, "role": "actor"}},
            "poses": {"Ego": [[0.0, 0.0, 0.0, 0.0, 10.0], [1.0, 0.0, 0.0, 0.0, 10.0]], "A": [row0, row1]},
        }

    ex = P.EXPECT_DEFAULTS["none"]
    beside = P.measure(tracks([2.0, 2.2, 0.0, -0.2, 10.0], [3.0, 2.2, 0.0, -0.2, 10.0]), "none", ex)
    assert beside["collision"] is None and beside["min_gap_m"] == 0.0 and beside["t_min_gap_s"] == 0.0
    over = P.measure(tracks([3.0, 0.5, 0.0, 0.3, 10.0], [4.0, 0.5, 0.0, 0.3, 10.0]), "none", ex)
    assert over["collision"] == "A" and over["t_collision_s"] == 0.0


# --- brake_run: the videos' Ego ---------------------------------------------------------------------------------
def _brakes(tracks: dict, kind: str = "none") -> tuple[dict, dict, list]:
    """brake_run() with the checks of every run. Returns (shown without ego_path, block, Ego rows)."""
    shown, block = P.brake_run(tracks, {"expect": {"kind": kind}})
    was, ego = tracks["poses"]["Ego"], shown["poses"]["Ego"]
    assert shown.pop("ego_path") == was
    assert {n: r for n, r in shown["poses"].items() if n != "Ego"} == {
        n: r for n, r in tracks["poses"].items() if n != "Ego"
    }
    assert set(block) == {"t_brake_s", "collision", "t_collision_s", "min_gap_m", "min_ttc_s", "t_min_ttc_s"}
    k = len(was) if block["t_brake_s"] is None else tracks["t"].index(block["t_brake_s"]) + 1
    assert ego[:k] == was[:k]
    for a, b, w in zip(ego[k - 1 :], ego[k:], was[k:]):
        assert 0 <= a[4] - b[4] <= P.BRAKE_MPS2 * 0.05 + 1e-3 and b[4] <= w[4] and b[0] <= w[0] + 1e-3, (a, b, w)
    return shown, block, ego


def test_the_videos_ego_brakes_for_a_close_cut_in_and_a_stopped_car():
    """The TTC trigger: below BRAKE_TTC_S the Ego brakes to BRAKE_TO of the Cutter's speed."""
    cut_in = _tracks(3, EGO_15, {"Cutter": _straight(17, 12, lambda t: max(0.0, 3.5 * (1 - t / 2)))})
    assert P.verdict(cut_in, "", {"expect": {"kind": "cut_in"}})["min_gap_m"] == 3.4
    _, block, ego = _brakes(cut_in, "cut_in")
    assert block["t_brake_s"] == 2.15 and block["collision"] is None and block["min_gap_m"] > 5
    assert ego[-1][4] < 12

    _, block, ego = _brakes(_tracks(5, EGO_15, {"Obstacle": _straight(45, 0)}), "stopped_ahead")
    assert block["t_brake_s"] == 0.7 and block["collision"] is None and block["min_gap_m"] > 10 and ego[-1][4] == 0


def test_the_videos_ego_brakes_after_a_lead_that_slows():
    """The lead trigger: the lead slows by more than LEAD_SLOWS_MPS2 over LEAD_WINDOW_S, and the Ego brakes REACTION_S
    later. A lead that leaves the lane first, or a car that merges far ahead, is no reason to brake."""
    _, block, ego = _brakes(_tracks(6, EGO_15, {"Lead": _lead_brakes}), "lead_brake")
    assert block["t_brake_s"] == 2.05 and block["collision"] is None
    assert ego[-1][4] == pytest.approx(P.BRAKE_TO * 11)

    def cut_out(t):  # the same lead, into the next lane from 1.5 s to 2 s
        x, _, h, v = _lead_brakes(t)
        return x, 3.5 * min(max((t - 1.5) / 0.5, 0.0), 1.0), h, v

    far = _straight(100, 13, lambda t: 3.5 if t < 4 else 0.0)  # 85 m ahead when it merges at 4 s
    tracks = _tracks(6, EGO_15, {"Lead": cut_out, "Far": far})
    shown, block, _ = _brakes(tracks, "lead_brake")
    assert block["t_brake_s"] is None and shown == tracks


def test_the_videos_ego_that_stops_keeps_the_car_ahead_in_its_corridor():
    """At any road heading and on a tight curve. The last crawl is shorter than the 0.1 mm rounding of a pose, so the
    path skips steps under PATH_STEP_M. The Ego's path ends where it stops, so shown is measured along ego_path."""
    c, s = math.cos(2.5), math.sin(2.5)

    def on_road(x0: float, v: float):
        return lambda t: (round((x0 + v * t) * c, 4), round((x0 + v * t) * s, 4), 2.5, v)

    def arc_s(row: list) -> float:  # the distance along the 30 m curve of _arc
        return 30 * math.atan2(row[0], 30 - row[1])

    for tracks, ahead_m, along, t_brake in (
        (_tracks(6, on_road(0, 14.7047), {"Obstacle": on_road(50, 0)}), 50, lambda r: math.hypot(r[0], r[1]), 1.1),
        (_tracks(4, lambda t: _arc(15 * t, 0, 15, 30), {"Obstacle": lambda t: _arc(40, 0, 0, 30)}), 40, arc_s, 0.4),
    ):
        shown, block = P.brake_run(tracks, {"expect": {"kind": "stopped_ahead"}})
        stop = shown["poses"]["Ego"][-1]
        assert block["t_brake_s"] == t_brake and stop[4] == 0 and block["collision"] is None
        assert block["min_gap_m"] == pytest.approx(ahead_m - CAR[0] - along(stop), abs=0.05)
        assert block["min_ttc_s"] is not None


def test_the_videos_ego_does_not_brake_for_what_is_not_ahead():
    """A faster car from behind is not ahead: shown holds the collision, and Transfer and route b refuse it."""
    beside = _tracks(3, EGO_15, {"Car": _straight(10, 10, lambda t: 3.5)})
    shown, block, _ = _brakes(beside)
    assert shown == beside and block["t_brake_s"] is None and block["collision"] is None
    _, block, _ = _brakes(_tracks(3, EGO_15, {"Car": _straight(-20, 25)}))
    assert block["t_brake_s"] is None and block["collision"] == "Car"
    one = _tracks(0, EGO_15, {"Obstacle": _straight(10, 0)})
    shown, block, _ = _brakes(one, "stopped_ahead")
    assert shown == one and block["t_brake_s"] is None


# --- render -----------------------------------------------------------------------------------------------------
def _ahead() -> dict:
    """Ego in lane 1 at x = 50, a car 20 m ahead and a truck 40 m ahead."""
    tracks = _tracks(1, _straight(50, 0, lambda t: -5.25), {"Lead": _straight(70, 0, lambda t: -5.25)})
    tracks["entities"]["Far"] = {"type": "truck", "dims": [10.0, 2.5, 3.5], "role": "actor"}
    tracks["poses"]["Far"] = [[90.0, -5.25, 0.0, 0.0, 0.0] for _ in tracks["t"]]
    return tracks


def test_front_frame_draws_road_markings_and_boxes_far_to_near():
    """Pixel checks for the camera of CAMERA_HEIGHT_M, CAMERA_FORWARD_M and HFOV_DEG, and the bird's-eye view."""
    scene, tracks = R.scene_of(MAP), _ahead()
    rgb, depth, seg = R.front_frame(scene, tracks, 0.0)
    assert rgb.shape == seg.shape == (720, 1280, 3) and depth.shape == (720, 1280)
    colour = lambda v, u: tuple(int(c) for c in seg[v, u])  # noqa: E731
    cam_x = 50 + R.CAMERA_FORWARD_M
    # the car's rear face covers the truck's (rows 360 to 388: the truck's bottom is 640 x 1.5 / 34.5 below the horizon)
    assert depth[375, 640] == pytest.approx(70 - 2.3 - cam_x, abs=0.05) and colour(375, 640) == R.SEG_COLOURS["car"]
    # above the car, the truck's rear face
    assert depth[340, 640] == pytest.approx(90 - 5 - cam_x, abs=0.05) and colour(340, 640) == R.SEG_COLOURS["truck"]
    assert colour(719, 640) == R.SEG_COLOURS["road"] and depth[719, 640] == pytest.approx(1.5 * 640 / 359.5, rel=1e-3)
    assert colour(456, 752) == R.SEG_COLOURS["lane_line"]  # the road's right border, 1.75 m right at 10 m
    assert colour(456, 1000) == R.SEG_COLOURS["terrain"]
    assert colour(10, 640) == R.SEG_COLOURS["sky"] and depth[10, 640] == 0
    bev = R.bev_frame(scene, tracks, 0.0)
    assert bev.getpixel((364, round(720 * R.BEV_EGO_ROW - 20 * R.BEV_PX_PER_M) + 6)) == R.CLASS_RGB["car"]
    assert bev.getpixel((364, round(720 * R.BEV_EGO_ROW) + 6)) == R.EGO_RGB


def test_render_preview_writes_the_videos(tmp_path):
    av = pytest.importorskip("av")
    out = R.render_preview(_ahead(), MAP, tmp_path / "preview")
    assert out == {"frames": 17, "fps": 16, "window_s": [0.0, 1.0]}
    for name, size in (
        ("front", (1280, 720)),
        ("front_depth", (1280, 720)),
        ("front_seg", (1280, 720)),
        ("bev", (720, 720)),
    ):
        with av.open(str(tmp_path / f"preview/{name}.mp4")) as c:
            s = c.streams.video[0]
            assert (s.codec_context.name, s.codec_context.pix_fmt, (s.width, s.height)) == ("h264", "yuv420p", size)
            assert sum(1 for _ in c.decode(video=0)) == 17
    assert Image.open(tmp_path / "preview/poster.png").size == (1280, 720)
