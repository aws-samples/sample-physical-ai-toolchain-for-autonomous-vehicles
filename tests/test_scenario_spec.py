"""The scenario builder's spec (scripts/scenario/spec.py) and `pai scenario` (docs/scenario-builder.md)."""

from __future__ import annotations

import json
import shlex
import sys

import pytest
from click.testing import CliRunner

import cfn
from helpers import load_module
from pipeline_cli import cli
from test_openscenario import _poses, _scene, _tracks

ROOT = cfn.REPO_ROOT
SP = load_module("scenario_spec", ROOT / "scripts/scenario/spec.py")
O, MC, MY = SP.O, SP.MC, SP.MY
EXAMPLES = ROOT / "scripts/openscenario_examples"
SPECS = ROOT / "scripts/scenario/examples"
AGENT = {"cut_in": "Cutter", "lead_brake": "Lead", "stopped_ahead": "Obstacle"}
RUN = "01mcc5rm0000000000000000fm"
# cut_in in flow form, with a provenance record and a binding
FLOW = """\
scenario:
  name: cut_in_left
  description: 'The cutter''s cut-in: 12 m ahead of the ego, 3 m/s slower'
  length_s: 14
  route: a
  source: {author: agent, model: example-model, prompt_sha256: %s}
map:
  template: straight_2lane
ego:
  lane: 1
  start_m: 50
  speed_mps: 15.5
actors:
  - {name: Cutter, type: car, lane: left, ahead_m: 40.25, speed_rel_mps: -3}
events:
  - {name: CutterCutsIn, actor: Cutter, when: {gap_lt_m: 12.5}, do: lane_change, to: ego_lane, duration_s: 3}
  - {name: CutterMatchesSpeed, actor: Cutter, when: {after: CutterCutsIn}, do: speed, speed_rel_mps: 0, duration_s: 2}
expect:
  kind: cut_in
  close_ttc_s: 1.5
look:
  weather: rain
  time_of_day: midday
tags: {interactions: [cut_in], road_type: highway}
bind: {Cutter: 4}
""" % ("ab" * 32)


def _spec(name: str) -> str:
    return (SPECS / f"{name}.yaml").read_text()


def _compile(text: str):
    return SP.compile_spec(text)


def _meaning(data: bytes) -> dict:
    """What esmini acts on, with names and parameters resolved away and numbers as floats."""
    root = MC.parse_xml(data.decode(), "the file")
    params = {p.get("name"): p.get("value") for p in root.iter("ParameterDeclaration")}
    actions = {a.get("name"): ev.get("name") for ev in root.iter("Event") for a in ev.iter("Action")}

    def val(v: str):
        v = params.get(v[1:], v) if v.startswith("$") else v
        try:
            return float(v)
        except ValueError:
            return v

    def leaves(el) -> list:
        out = []
        for e in el.iter():
            a = {k: val(v) for k, v in e.attrib.items() if k != "name"}
            if e.tag == "StoryboardElementStateCondition":
                a["storyboardElementRef"] = actions[e.get("storyboardElementRef")]
            out.append((e.tag, sorted(a.items())))
        return out

    # Alone in its maneuver, an overwrite event stops nothing and acts as parallel, which compile writes for every event
    for man in root.iter("Maneuver"):
        events = man.findall("Event")
        if len(events) == 1 and events[0].get("priority") == "overwrite":
            events[0].set("priority", "parallel")
    return {
        "entities": {o.get("name"): leaves(o.find("Vehicle/BoundingBox")) for o in root.iter("ScenarioObject")},
        "init": {p.get("entityRef"): leaves(p) for p in root.find("Storyboard/Init").iter("Private")},
        "events": {
            ev.get("name"): (mg.find("Actors/EntityRef").get("entityRef"), leaves(ev))
            for mg in root.iter("ManeuverGroup")
            for ev in mg.iter("Event")
        },
        "start": leaves(root.find("Storyboard/Story/Act/StartTrigger")),
        "stop": leaves(root.find("Storyboard/StopTrigger")),
    }


# --- compile --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(AGENT))
def test_example_specs_mean_the_openscenario_examples(name):
    files, spec, warns = _compile(_spec(name))
    assert warns == []
    assert _meaning(files["scenario.xosc"]) == _meaning((EXAMPLES / f"{name}.xosc").read_bytes())
    fails, _ = O.check(files["scenario.xosc"], f"{AGENT[name]}:4")
    assert fails == []
    doc = json.loads(files["scenario.json"])
    assert doc["sha256"]["xosc"] == SP._sha(files["scenario.xosc"]) and doc["map"] == {
        "kind": "template",
        "ref": "straight_2lane",
    }


def test_the_straight_template_is_the_example_road_and_each_template_is_a_valid_map():
    def lanes(text: str):
        found, fails, warns, roads = MC.read_map(text)
        assert (fails, warns, roads) == ([], [], 1)
        return [(lane.lid, lane.type, lane.pts, lane.edges) for lane in found]

    files, _, _ = _compile(_spec("cut_in"))
    assert lanes(files["map.xodr"].decode()) == lanes((EXAMPLES / "straight_2lane.xodr").read_text())
    for name, t in SP.TEMPLATES.items():
        text = SP.xodr(name, {k: v for k, v in t.items() if k != "description"}).decode()
        assert len(lanes(text)) == t["lanes"]
        assert ("<arc " in text) == bool(t["curve_radius_m"]), name


def test_the_same_spec_gives_the_same_bytes_with_either_parser(monkeypatch):
    pytest.importorskip("yaml")
    texts = [FLOW, *(_spec(n) for n in AGENT)]
    with_pyyaml = [_compile(t)[0] for t in texts]
    # Refused at the field when the two parsers read it differently
    for old, new, path in [
        ("bind: {Cutter: 4}", "bind: {Cutter: 010}", "bind.Cutter"),  # PyYAML: the octal 8
        ("  start_m: 50\n", "  start_m: 0x32\n", "ego.start_m"),  # PyYAML: 50
        ("bind: {Cutter: 4}", "bind: {Cutter: +4}", "bind.Cutter"),  # PyYAML: 4
    ]:
        with pytest.raises(SP.Refused) as e:
            _compile(FLOW.replace(old, new))
        assert [p for p, _ in e.value.fails] == [path], (new, e.value.fails)
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert [_compile(t)[0] for t in texts] == with_pyyaml
    flow = json.loads(with_pyyaml[0]["scenario.json"])
    assert flow["bind"] == {"Cutter": "4"} and flow["source"]["model"] == "example-model"
    assert flow["description"] == "The cutter's cut-in: 12 m ahead of the ego, 3 m/s slower"
    assert b' ds="40.25"' in with_pyyaml[0]["scenario.xosc"]
    with pytest.raises(SP.Refused, match="single quotes"):  # mini_yaml decodes no escape in double quotes
        _compile(FLOW.replace("'The cutter''s cut-in: 12 m ahead of the ego, 3 m/s slower'", '"The \\"cutter\\""'))


def test_a_refusal_stays_short_for_a_value_of_many_aliases():
    """PyYAML expands aliases: five levels of ten make 10**5 items from a few hundred bytes."""
    pytest.importorskip("yaml")
    anchors = "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
        f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 10)}]\n" for i in range(1, 6)
    )
    with pytest.raises(SP.Refused) as e:
        _compile(anchors + _spec("cut_in").replace("  name: cut_in\n", "  name: *a5\n"))
    assert "scenario.name" in {p for p, _ in e.value.fails}
    assert sum(len(t) for _, t in e.value.fails) < 2000


def test_time_triggers_start_at_zero_without_an_edge():
    text = _spec("lead_brake").replace("when: {time_s: 4}", "when: {time_s: 0}")
    root = MC.parse_xml(_compile(text)[0]["scenario.xosc"].decode(), "the file")
    edges = {c.get("name"): c.get("conditionEdge") for c in root.iter("Condition")}
    assert edges["LeadBrakeStart"] == "none" and edges["ScenarioActStart"] == "none" and edges["End"] == "rising"
    root = MC.parse_xml(_compile(_spec("lead_brake"))[0]["scenario.xosc"].decode(), "the file")
    assert {c.get("name"): c.get("conditionEdge") for c in root.iter("Condition")}["LeadBrakeStart"] == "rising"


def test_ego_is_declared_and_never_acted_on():
    """A gap trigger names its actor as the triggering entity."""
    gap = _spec("cut_in").replace("when: {time_s: 4}", "when: {gap_lt_m: 12}", 1)
    for text, refs in ((_spec("cut_in"), ["Cutter"]), (gap, ["Cutter", "Cutter"])):
        root = MC.parse_xml(_compile(text)[0]["scenario.xosc"].decode(), "the file")
        assert [o.get("name") for o in root.iter("ScenarioObject")] == ["Ego", "Cutter"]
        assert [p.get("entityRef") for p in root.iter("Private")] == ["Cutter"]
        assert [e.get("entityRef") for e in root.iter("EntityRef")] == refs
    with pytest.raises(SP.Refused) as e:
        _compile(_spec("cut_in").replace("name: Cutter", "name: Ego").replace("actor: Cutter", "actor: Ego"))
    assert {path for path, _ in e.value.fails} >= {"actors[0].name"}
    with pytest.raises(SP.Refused) as e:
        _compile(_spec("cut_in").replace("actor: Cutter\n", "actor: Ego\n", 1))
    assert [path for path, _ in e.value.fails] == ["events[0].actor"]


def test_an_event_never_stops_a_running_event_of_its_actor():
    """An overwrite event stops the running events of its maneuver, so every event is parallel. An event listed after
    one that it starts before warns: the lane checks follow the list."""
    files, _, warns = _compile(_spec("cut_in").replace("when: {after: CutterCutsIn}", "when: {time_s: 2}"))
    root = MC.parse_xml(files["scenario.xosc"].decode(), "the file")
    assert [e.get("priority") for e in root.iter("Event")] == ["parallel"] * 3
    assert [p for p, _ in warns] == ["events[2].when.time_s"]


def test_the_default_corridor_is_no_wider_than_the_lanes():
    """With 3 m lanes an actor in the next lane is out of the corridor. A corridor of the spec stays."""
    road = "  road: {lanes: 2, length_m: 500, lane_width_m: 3.0}\n"
    narrow = _spec("cut_in").replace("  template: straight_2lane\n", road)
    assert json.loads(_compile(narrow)[0]["scenario.json"])["expect"]["corridor_m"] == 3.0
    assert json.loads(_compile(_spec("cut_in"))[0]["scenario.json"])["expect"]["corridor_m"] == 3.5
    wide = narrow.replace("  kind: cut_in\n", "  kind: cut_in\n  corridor_m: 4\n")
    assert json.loads(_compile(wide)[0]["scenario.json"])["expect"]["corridor_m"] == 4


@pytest.mark.parametrize(
    "old, new, path",
    [
        ("    lane: left\n", "    lane: right\n", "actors[0].lane"),  # ego lane 1 is the rightmost lane
        ("ahead_m: -1.5", "ahead_m: 460", "actors[0].ahead_m"),  # beyond the end of the 500 m road
        ("speed_rel_mps: 2\n", "speed_rel_mps: 2\n    speed_mps: 4\n", "actors[0]"),  # two start speeds
        ("  template: straight_2lane\n", "  template: straight_2lane\n  scene: " + RUN + "\n", "map"),
        ("  length_s: 14\n", "  length_s: 5\n  route: b\n", "scenario.length_s"),  # the Cosmos 3 window of route b
        # route b reads the map.xodr that compile makes: the run folder holds no copy of an S3 map
        (
            "  length_s: 14\nmap:\n  template: straight_2lane\n",
            "  length_s: 14\n  route: b\nmap:\n  xodr: s3://my-artifacts/datasets/maps/m/map.xodr\n",
            "map.xodr",
        ),
        # a scene's preview takes AlpaSim's shortest track, as route a does
        (
            "  length_s: 14\nmap:\n  template: straight_2lane\n",
            "  length_s: 2\nmap:\n  scene: " + RUN + "\n",
            "scenario.length_s",
        ),
        ("    to: ego_lane\n", "", "events[0].to"),
        ("when: {time_s: 4}", "when: {time_s: 4, gap_lt_m: 12}", "events[0].when"),
        ("when: {after: CutterCutsIn}", "when: {after: Nobody}", "events[2].when.after"),
        ("  speed_mps: 15\n", "  speed_mps: 70\n", "ego.speed_mps"),  # above every vehicle's maxSpeed
        ("look:\n", "colour: red\nlook:\n", "colour"),
        ("  time_of_day: midday\n", "  time_of_day: day\n", "look.time_of_day"),  # not a value of the tag schema
        ("  name: cut_in\n", "  name: '..'\n", "scenario.name"),  # the folder's name: never above build/scenarios/
        # what the preview job refuses
        ("  lane: 1\n", "  lane: 3\n", "ego.lane"),
        ("  start_m: 50\n", "  start_m: 300\n", "ego.speed_mps"),
        ("  kind: cut_in\n", "  kind: cut_in\n  lead_gap_m: 30\n", "expect"),
        ("  kind: cut_in\n", "  kind: cut_in\n  close_ttc_s: 0\n", "expect.close_ttc_s"),
    ],
)
def test_a_refusal_names_the_field_and_writes_nothing(tmp_path, old, new, path):
    text = _spec("cut_in")
    assert old in text
    (tmp_path / "s.yaml").write_text(text.replace(old, new, 1))
    with pytest.raises(SP.Refused) as e:
        _compile(text.replace(old, new, 1))
    assert path in {p for p, _ in e.value.fails}, e.value.fails
    r = CliRunner().invoke(cli.root, ["scenario", "compile", str(tmp_path / "s.yaml"), "--out", str(tmp_path / "o")])
    assert r.exit_code == 2 and f"FAIL {path}: " in r.stderr and not (tmp_path / "o").exists()


def test_the_ego_path_is_measured_along_the_centre_of_its_lane():
    """200.9 m from s = 300 m: past the 200 m left on the straight road, inside the 201.6 m of lane 1 on the curve's
    outer side."""
    text = (
        _spec("cut_in")
        .replace("  start_m: 50\n", "  start_m: 300\n")
        .replace("  speed_mps: 15\n", "  speed_mps: 14.35\n")
    )
    with pytest.raises(SP.Refused, match="past the end of road 1 lane -2"):
        _compile(text)
    files, _, _ = _compile(text.replace("template: straight_2lane", "template: curve_2lane"))
    assert "map.xodr" in files


def test_the_spec_takes_the_preview_table_and_its_length_limit():
    """A compiled expect holds every threshold of its kind, so the preview reads the values that the spec checked."""
    rows = {r["path"]: r for r in SP.FIELDS}
    keys = {p.removeprefix("expect.") for p in rows if p.startswith("expect.")} - {"kind"}
    assert keys == set(SP.PV.EXPECT_KEYS) == {k for d in SP.PV.EXPECT_DEFAULTS.values() for k in d}
    for kind, defaults in SP.PV.EXPECT_DEFAULTS.items():
        for k, v in defaults.items():
            lo, hi = rows[f"expect.{k}"]["limits"]
            assert lo <= v <= hi, (kind, k)
    assert rows["scenario.length_s"]["limits"][1] == SP.PV.MAX_LENGTH_S
    _, spec, _ = _compile(_spec("cut_in"))
    assert spec["expect"] == {"kind": "cut_in", **SP.PV.EXPECT_DEFAULTS["cut_in"]}


def test_outside_the_tested_range_warns_and_compiles():
    files, _, warns = _compile(_spec("cut_in").replace("  speed_mps: 15\n", "  speed_mps: 32\n"))
    assert [p for p, _ in warns] == ["ego.speed_mps"] and "scenario.xosc" in files


def test_route_b_holds_the_cosmos_window_of_wsm_scene():
    pytest.importorskip("numpy")
    W = load_module("wsm_scene_scenario", ROOT / "scripts/cosmos3/wsm_scene.py")
    assert SP.ROUTE_B_WINDOW_S == (W.POSES - 1) / W.FPS


def test_mini_yaml_reads_the_spec_forms():
    doc = MY.mini_yaml("a:\n  b: 1\nc: {d: [x, y]}\nitems:\n  - {k: 1, w: {t: 2}}\n  - {k: 2}\n")
    assert doc == {"a": {"b": 1}, "c": {"d": ["x", "y"]}, "items": [{"k": 1, "w": {"t": 2}}, {"k": 2}]}
    with pytest.raises(ValueError, match="own line"):
        MY.mini_yaml("c: {d: 1}\n  e: 2\n")


# --- the CLI --------------------------------------------------------------------------------------------------
def _cli(*args):
    return CliRunner().invoke(cli.root, ["scenario", *map(str, args)])


def test_compile_writes_the_folder_and_check_refuses_a_hand_edit(tmp_path):
    out = tmp_path / "cut_in"
    r = _cli("compile", SPECS / "cut_in.yaml", "--out", out)
    assert r.exit_code == 0, r.output
    assert sorted(p.name for p in out.iterdir()) == sorted(SP.FILES)
    assert f"scenario check {out}" in r.stdout
    assert _cli("check", out).exit_code == 0
    xosc = out / "scenario.xosc"
    assert b'ds="-1.5"' in xosc.read_bytes()
    xosc.write_bytes(xosc.read_bytes().replace(b'ds="-1.5"', b'ds="20"'))
    r = _cli("check", out)
    assert r.exit_code == 2 and "FAIL scenario.xosc: differs from the compile" in r.stderr
    doc = json.loads(_cli("templates", "--json").stdout)
    assert set(doc["templates"]) == set(SP.TEMPLATES) and set(doc["examples"]) == set(AGENT)
    assert {f["path"]: f["effect"] for f in doc["fields"]}["look.weather"] == "prompt"
    # A spec without a map removes the map of an earlier compile, never another map.xodr
    (tmp_path / "a.yaml").write_text(_route_a())
    assert _cli("compile", tmp_path / "a.yaml", "--out", out).exit_code == 0 and not (out / "map.xodr").exists()
    (out / "map.xodr").write_text("<OpenDRIVE/>")  # a scene's own map
    r = _cli("compile", tmp_path / "a.yaml", "--out", out)
    assert r.exit_code != 0 and "no compile of this folder wrote" in r.output
    assert (out / "map.xodr").read_text() == "<OpenDRIVE/>"


def _route_a(bind: str = "") -> str:
    text = _spec("cut_in").replace("  length_s: 14\n", "  length_s: 14\n  route: a\n")
    text = text.replace("  template: straight_2lane\n", f"  scene: {RUN}\n")
    return text + (f"bind:\n  Cutter: {bind}\n" if bind else "")


def test_bind_proposes_a_track_that_the_launch_accepts(tmp_path):
    scene = _scene(tmp_path / "scene.usdz")
    (tmp_path / "a.yaml").write_text(_route_a())
    r = _cli("bind", tmp_path / "a.yaml", "--tracks", scene, "--nurec-run", RUN, "--bucket", "my-artifacts")
    # scenario.json holds bind:, so the spec edit comes before the launch
    assert r.exit_code == 0 and "--openscenario-tracks Cutter:4" in r.stdout, r.output
    assert "launch alpasim" not in r.stdout and "next: put this binding into bind: of the spec" in r.stdout
    (tmp_path / "held.yaml").write_text(_route_a("4"))
    r = _cli("bind", tmp_path / "held.yaml", "--tracks", scene, "--nurec-run", RUN, "--bucket", "my-artifacts")
    assert r.exit_code == 0, r.output
    hint = r.stdout.splitlines()[-1].split("then: ", 1)[1]
    words = shlex.split(hint)
    assert words[1:3] == ["launch", "alpasim"] and "--yes" not in words
    assert words[words.index("--openscenario-tracks") + 1] == "Cutter:4"
    assert words[words.index("--nurec-run") + 1] == RUN
    # the other forms of --nurec-run
    for ref in (RUN.upper(), f"nurec/{RUN}"):
        again = _cli("bind", tmp_path / "held.yaml", "--tracks", scene, "--nurec-run", ref, "--bucket", "my-artifacts")
        assert again.exit_code == 0 and again.stdout == r.stdout, again.output
    uri = words[words.index("--openscenario") + 1]
    sha12 = SP._sha(_compile(_route_a("4"))[0]["scenario.json"])[:12]
    assert uri == f"s3://my-artifacts/datasets/scenarios/cut_in/{sha12}/scenario.xosc"
    assert "--scene-map" not in words  # the scene holds its map.xodr
    # The key names the whole folder, not only scenario.xosc
    faster = _compile(_route_a().replace("  speed_mps: 15\n", "  speed_mps: 25\n"))[0]
    assert faster["scenario.xosc"] == _compile(_route_a())[0]["scenario.xosc"]
    assert SP.folder_key(faster, "cut_in") != SP.folder_key(_compile(_route_a())[0], "cut_in")
    # a failing bind: entry (5 is not CONTROLLABLE) gives way to a passing track
    (tmp_path / "b.yaml").write_text(_route_a("5"))
    r = _cli("bind", tmp_path / "b.yaml", "--tracks", scene)
    assert r.exit_code == 0 and "--openscenario-tracks Cutter:4" in r.stdout and "NOTE Cutter: " in r.stderr
    # without --nurec-run, the hint's run is the spec's scene
    assert f"--nurec-run {RUN}" in _cli("bind", tmp_path / "held.yaml", "--tracks", scene).stdout
    # sequence_tracks.json alone: no word of the map
    (tmp_path / "seq.json").write_text(json.dumps(_tracks()))
    doc = json.loads(_cli("bind", tmp_path / "a.yaml", "--tracks", tmp_path / "seq.json", "--json").stdout)
    assert doc["binding"] == "Cutter:4" and doc["has_map"] is None and doc["passing"] == 1
    # A passing bind: entry stays with its actor, also after an actor with none
    two = _route_a("4").replace(
        "actors:\n", "actors:\n  - {name: Free, type: car, lane: left, ahead_m: 80, speed_mps: 15}\n"
    )
    (tmp_path / "two.yaml").write_text(two)
    (tmp_path / "seq9.json").write_text(
        json.dumps(_tracks(**{"9": ("car", "CONTROLLABLE", _poses([60 + 0.5 * i for i in range(201)]))}))
    )
    doc = json.loads(_cli("bind", tmp_path / "two.yaml", "--tracks", tmp_path / "seq9.json", "--json").stdout)
    assert doc["binding"] == "Free:9,Cutter:4" and [a["from"] for a in doc["actors"]] == ["proposed", "bind"]


def test_bind_without_a_passing_track_or_with_a_bad_run_id_fails(tmp_path):
    (tmp_path / "a.yaml").write_text(_route_a())
    seq = _tracks()
    seq["seq"]["tracks_data"]["tracks_flags"][0] = ""  # track 4 is not CONTROLLABLE: none passes
    (tmp_path / "seq.json").write_text(json.dumps(seq))
    r = _cli("bind", tmp_path / "a.yaml", "--tracks", tmp_path / "seq.json")
    assert r.exit_code == 1 and "no passing track for Cutter" in r.stderr and "launch alpasim" not in r.stdout
    r = _cli("bind", tmp_path / "a.yaml", "--tracks", tmp_path / "seq.json", "--nurec-run", "latest")
    assert r.exit_code == 1 and "--nurec-run 'latest': 'latest' is not a run ID" in r.output, r.output
    r = _cli("bind", tmp_path / "a.yaml", "--tracks", tmp_path / "seq.json", "--nurec-run", RUN.replace("0", "1"))
    assert r.exit_code == 1 and "is not the spec's map.scene" in r.output
    # not a sequence_tracks.json: a FAIL line, no traceback
    for doc in ([], {"schema": 1, "dt_s": 0.1, "entities": {}, "t": [], "poses": {}}):
        (tmp_path / "other.json").write_text(json.dumps(doc))
        r = _cli("bind", tmp_path / "a.yaml", "--tracks", tmp_path / "other.json")
        assert r.exit_code == 2 and "not a NuRec .usdz or sequence_tracks.json" in r.stderr, r.output
