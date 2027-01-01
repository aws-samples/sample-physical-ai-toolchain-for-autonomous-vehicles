"""The Scenarios page (#/scenarios, pipeline_cli/ui/app_scenarios.py, js/scenarios.js) and a preview as a Transfer
input. Offline, on the example specs of scripts/scenario/examples/."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess

import pytest
from aws_fakes import R_DONE, ru, run_json, run_key
from helpers import ROOT, cli_command, load_module, ui_namespace
from ui_fixtures import cli, request

from pipeline_cli.core import hints, prefixes, repo
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import scenario as lib_scenario
from stacks import layout

ui = ui_namespace()
TS = load_module("transfer_spec_ui_scenarios", ROOT / "scripts/transfer_spec.py")  # the runner's licence notes
S = lib_scenario.spec()
CUT_IN = (ROOT / "scripts/scenario/examples/cut_in.yaml").read_text()
# cut_in on route a, scene R_DONE (unknown input: PhysicalAI-AV). Its comment with markup checks that the spec
# shows as text
ROUTE_A = (
    CUT_IN.replace("  name: cut_in\n", "  name: cut_in_a\n  route: a\n")
    .replace("  template: straight_2lane\n", f"  scene: {R_DONE}\n")
    .replace("weather: clear", "weather: rain")
    + 'bind:\n  Cutter: "4"\n# <img src=x onerror=alert(1)>\n'
)
CLOSE_CALL = {
    "schema": 1,
    "label": "close_call",
    "keep": True,
    "reason": "min TTC 1.20 s < 1.5 s",
    "kind": "cut_in",
    "min_gap_m": 3.4,
    "min_ttc_s": 1.2,
    "t_min_ttc_s": 6.5,
    "event_starts": {"CutterCutsIn": 4.1, "CutterMatchesSpeed": 7.1},
    "missed_events": [],
    "fps": 10,
    "window_s": [0.0, 14.0],
    # preview.py brake_run: the Ego brakes and meets no actor
    "shown": {
        "t_brake_s": 5.2,
        "collision": None,
        "t_collision_s": None,
        "min_gap_m": 6.1,
        "min_ttc_s": 2.9,
        "t_min_ttc_s": 6.0,
    },
}
MISSED = {**CLOSE_CALL, "label": "missed", "keep": False, "reason": "event(s) CutterMatchesSpeed never started"}
MEDIA = (
    "preview/front.mp4",
    "preview/bev.mp4",
    "preview/front_depth.mp4",
    "preview/front_seg.mp4",
    "preview/poster.png",
)


def folder_uri(files: dict, name: str) -> str:
    return f"s3://gpu-bucket/{S.folder_key(files, name)}"


def preview(fake, name: str, text: str, verdict: dict | None, hours: int = -1, record: bool = True) -> tuple[str, dict]:
    """A finished preview run as scripts/scenario/job.py writes it -> (run ID, compiled files)."""
    files, sp, _warns = S.compile_spec(text)
    rid, g = ru(name, hours), fake.s3["gpu"].objects
    for n in ("scenario.json", "scenario.yaml", "scenario.xosc"):
        g[run_key("scenario", rid, f"input/{n}")] = files[n]
    if verdict:
        g[run_key("scenario", rid, "preview/verdict.json")] = json.dumps(verdict).encode()
        for rel in MEDIA:
            g[run_key("scenario", rid, rel)] = b"mp4"
    if record:
        scene = sp["map"].get("scene")
        doc = json.loads(run_json("scenario", rid, parents=[("nurec", scene)] if scene else ()))
        doc["inputs"] = [{"uri": folder_uri(files, sp["scenario"]["name"]), "name": "scenario"}]
        g[run_key("scenario", rid, "run.json")] = json.dumps(doc).encode()
    return rid, files


def front_uri(rid: str) -> str:
    return f"s3://gpu-bucket/{run_key('scenario', rid, 'preview/front.mp4')}"


def transfer_of(fake, name: str, sid: str) -> str:
    """A Transfer run of the preview's front.mp4, as run_transfer.sh records it."""
    tid, g = ru(name), fake.s3["gpu"].objects
    doc = json.loads(run_json("transfer", tid, parents=[("scenario", sid)]))
    doc["inputs"] = [{"uri": front_uri(sid), "name": "clip:front"}]
    lic = TS.scenario_licence(json.loads(g[run_key("scenario", sid, "input/scenario.json")]))
    doc["params"] = {"scenario_run": sid, **({"data_licence": lic} if lic else {})}
    g[run_key("transfer", tid, "run.json")] = json.dumps(doc).encode()
    out = f"s3://gpu-bucket/{run_key('transfer', tid, 'outputs/sim2real/front_sim2real.mp4')}"
    g[run_key("transfer", tid, "outputs/sim2real/front_sim2real.mp4")] = b"mp4"
    sample = {"clip_id": "front", "preset": "sim2real", "ok": True, "output": out, "clip": front_uri(sid)}
    g[run_key("transfer", tid, "summary.json")] = json.dumps({"samples": [sample]}).encode()
    return tid


def test_the_list_shows_each_preview_with_its_verdict_route_and_physicalai_av_tag(fake):
    a, _ = preview(fake, "sc-a", ROUTE_A, CLOSE_CALL)
    t, _ = preview(fake, "sc-t", CUT_IN, MISSED, hours=-2)
    page = ui.App(fake).scenarios()
    rows = {r["run_id"]: r for r in page["runs"]}
    assert set(rows) == {a, t} and page["more"] == 0
    assert rows[a] | {"time": None} == {
        "run_id": a,
        "status": "SUCCEEDED",
        "time": None,
        "name": "cut_in_a",
        "description": "A faster car in the left lane overtakes the ego, cuts in close ahead of it and slows a little",
        "route_word": "A: own scene, AlpaSim",
        "kind_word": "Cut-in",
        # a kept close call is what the spec asked for
        "verdict": {"kind": "ok", "word": "Close call, kept"},
        "keep": True,
        # a scene of unknown source is tagged (R-CONF fails closed)
        "confidential": True,
        "ended": True,
    }
    # missed: the answer is no, not a failure
    assert rows[t]["verdict"] == {"kind": "negative", "word": "Missed, not kept"} and rows[t]["keep"] is False
    assert rows[t]["route_word"] == "Preview only" and rows[t]["confidential"] is False
    # plan lines, never a start
    assert shlex.split(page["commands"][-1][1]) == cli("scenario", "preview", "<compiled-folder>")
    assert not any("--yes" in c[1] for c in page["commands"])


def test_a_preview_without_a_run_json_that_reads_has_the_physicalai_av_tag(fake):
    # the job writes run.json last: without it the rule cannot be checked, so the tag shows (fail closed)
    sid, _ = preview(fake, "sc-norec", CUT_IN, CLOSE_CALL, record=False)
    app = ui.App(fake)
    assert [r["confidential"] for r in app.scenarios()["runs"]] == [True]
    page = app.scenario(sid)
    assert page["confidential"] is True and page["verdict"]["min_ttc_s"] == 1.2
    assert app.run("scenario", sid)["confidential"] is True


def test_a_verdict_that_was_not_there_while_the_preview_ran_shows_once_it_ended(fake):
    # a live read keeps "not there" for LIVE_S. A read after the end must not reuse it, or the list stops polling
    sid, _ = preview(fake, "sc-live", CUT_IN, None, record=False)
    app = ui.App(fake)
    prefix = app.run_base("gpu", "scenario", sid)
    assert app._scenario_json(prefix, None, "preview/verdict.json") is None
    fake.s3["gpu"].objects[run_key("scenario", sid, "preview/verdict.json")] = json.dumps(CLOSE_CALL).encode()
    ended = ("SUCCEEDED", "2026-10-30T09:00:00Z", "2026-10-30T09:10:00Z", None)
    assert app._scenario_json(prefix, ended, "preview/verdict.json")["label"] == "close_call"


def test_a_preview_s_view_shows_its_verdict_spec_effects_children_and_plan_lines(fake):
    sid, files = preview(fake, "sc-view", ROUTE_A, CLOSE_CALL)
    tid = transfer_of(fake, "sc-xfer", sid)
    xosc = f"{folder_uri(files, 'cut_in_a')}scenario.xosc"
    sim = ru("sc-sim")
    doc = json.loads(run_json("alpasim", sim, parents=[("nurec", R_DONE)]))
    doc["inputs"] = [{"uri": xosc, "name": "openscenario"}]
    fake.s3["gpu"].objects[run_key("alpasim", sim, "run.json")] = json.dumps(doc).encode()
    page = ui.App(fake).scenario(sid)
    v = page["verdict"]
    assert (v["status"], v["keep"], v["min_gap_m"], v["min_ttc_s"]) == (
        {"kind": "caution", "word": "Close call"},
        True,
        3.4,
        1.2,
    )
    assert v["event_starts"] == [["CutterCutsIn", 4.1], ["CutterMatchesSpeed", 7.1]] and v["missed_events"] == []
    assert page["spec"] == {"key": run_key("scenario", sid, "input/scenario.yaml"), "text": ROUTE_A, "truncated": False}
    assert page["media"] == {
        k: run_key("scenario", sid, rel) for k, rel in zip(("front", "bev", "depth", "seg", "poster"), MEDIA)
    }
    look = next(e for e in page["effects"] if e["key"] == "look")
    assert look == {
        "part": "Look",
        "value": "rain, midday",
        "effect": "Cosmos prompt",
        "words": "Requested for the Cosmos prompt. The preview does not show it.",
        "key": "look",
    }
    assert {(c["dir"], c["run_id"], c["via"]) for c in page["children"]} == {
        ("transfer", tid, "parent"),
        ("alpasim", sim, "openscenario"),
    }
    # lib.scenario.next_steps, as `pai scenario show` prints them
    transfer, alpasim = (s["cmd"] for s in page["next"])
    assert shlex.split(transfer) == cli("launch", "transfer", "--scenario-run", sid, "--preset", "sim2real")
    # the Augmentation hint gives the same preset (a render, not a recorded clip)
    (aug,) = [s for s in ui.STEPS if s["id"] == "augmentation"]
    (line,) = [x for x in aug["hint"].splitlines() if "--scenario-run" in x and " transfer " in x]
    assert shlex.split(line) == cli("launch", "transfer", "--scenario-run", "<run-id>", "--preset", "sim2real")
    assert shlex.split(alpasim) == cli(
        "launch", "alpasim", "--nurec-run", R_DONE, "--openscenario", xosc, "--openscenario-tracks", "Cutter:4"
    )
    for s in page["next"]:  # never --yes
        cli_command(s["cmd"])
    # the Kept fact names the runs of these lines only
    assert [s["run"] for s in page["next"]] == ["Transfer", "AlpaSim"]
    assert page["confidential"] is True
    # of PhysicalAI-AV data the flags only, as `pai scenario show` prints
    assert page["videos"] == {"shown": True, "clean": True}
    # the run page's Results read the same verdict
    results = ui.App(fake).run("scenario", sid)["results"]
    assert (
        results["status"] == {"kind": "ok", "word": "Close call, kept"} and ["Videos", "No crash"] in results["facts"]
    )
    assert page["outcome"] == results["status"] and page["verdict"]["status"] == {
        "kind": "caution",
        "word": "Close call",
    }
    # no verdict: no plan line, never a guess
    bare, _ = preview(fake, "sc-bare", CUT_IN, None)
    page = ui.App(fake).scenario(bare)
    assert page["verdict"] is None and page["next"] == [] and page["media"] == {}
    # an ended preview without a verdict made nothing to keep: never a ✓
    res = ui.App(fake).run("scenario", bare)["results"]
    assert res["status"] == {"kind": "caution", "word": "No verdict"} and ["Scenario", "cut_in"] in res["facts"]
    assert res["blocks"][0]["commands"] == [hints.cmd(["scenario", "show", bare])]


def test_the_station_s_rows_name_each_scenario_and_only_a_preview_not_kept_needs_a_look(fake):
    # missed is not Failed (its run succeeded). A crash in the videos needs a look: Transfer and route b refuse it
    kept, _ = preview(fake, "sc-kept", CUT_IN, CLOSE_CALL)
    by_agent = CUT_IN.replace(
        "  name: cut_in\n", "  name: cut_in_late\n  source:\n    author: agent\n    model: model-x\n"
    )
    missed, _ = preview(fake, "sc-missed", by_agent, MISSED)
    crash = {**CLOSE_CALL, "label": "collision", "shown": {**CLOSE_CALL["shown"], "collision": "Cutter"}}
    crashed, _ = preview(fake, "sc-crash", CUT_IN, crash)
    rows = {r["run_id"]: r for r in ui.App(fake).runs("scenario")}
    assert (rows[crashed]["result"]["kind"], rows[crashed]["result"]["word"]) == (
        "caution",
        "Collision, kept: a crash in its videos",
    )
    assert ui.App(fake).run("scenario", crashed)["results"]["status"]["kind"] == "caution"
    assert rows[kept]["result"] == {
        "kind": "ok",
        "word": "Close call, kept",
        "text": "min TTC 1.20 s < 1.5 s",
        "subject": "cut_in",
    }
    assert rows[missed]["result"]["kind"] == "negative" and rows[missed]["result"]["word"] == "Missed, not kept"
    assert (rows[missed]["result"]["subject"], rows[missed]["result"]["model"]) == ("cut_in_late", "model-x")
    # each scenario's newest preview is its verdict. A newer kept preview clears the older ones
    st = ui.App(fake).step("scenarios")
    assert (st["state"], st["word"], st.get("look")) == ("caution", "2 of 2 need a look", True)
    # counted in scenarios, never in previews
    assert (st["counts"]["scenarios"], st["counts"]["scenarios_look"], "look" in st["counts"]) == (2, 2, False)
    assert "not_passed" not in st["counts"]
    preview(fake, "sc-kept-2", CUT_IN, CLOSE_CALL, hours=0)
    preview(fake, "sc-late-2", by_agent, CLOSE_CALL, hours=0)
    st = ui.App(fake).step("scenarios")
    assert st["state"] == "ok" and st["counts"]["scenarios"] == 2
    assert "scenarios_look" not in st["counts"] and "look" not in st["counts"]
    # an ended preview with no verdict is cut_in's newest verdict, until a newer kept one
    bare, _ = preview(fake, "sc-bare", CUT_IN, None, hours=1)
    app = ui.App(fake)
    assert {r["run_id"]: r for r in app.runs("scenario")}[bare]["result"] == {
        "kind": "caution",
        "word": "No verdict",
        "text": "",
        "subject": "cut_in",
    }
    st = app.step("scenarios")
    assert (st["state"], st["word"], st["word_of"]) == ("caution", "1 of 2 need a look", "Scenarios")
    preview(fake, "sc-kept-3", CUT_IN, CLOSE_CALL, hours=2)
    assert ui.App(fake).step("scenarios")["state"] == "ok"


def test_a_preview_with_an_empty_folder_shows_its_status_and_the_line_to_follow_it(fake):
    """An allocated or running preview, or one lost before its upload."""
    rc, rid = repo.run_catalog(), ru("sc-running")
    reg = rc.register_record(
        rid,
        stage="scenario",
        job="scenario",
        region="us-east-2",
        launcher="bin/scenario.py",
        command="scenario preview",
        backend="batch",
        wait_min=20,
    )
    fake.s3["lake"].objects[layout.status_key("scenario", rid)] = json.dumps(rc.status_new(reg)).encode()
    app = ui.App(fake)
    page = app.scenario(rid)
    assert page["status"] and page["verdict"] is None and page["media"] == {} and page["next"] == []
    assert page["commands"][0][1].endswith(f"runs watch scenario/{rid}")
    assert page["ended"] is False and [r["ended"] for r in app.scenarios()["runs"]] == [False]
    js = (ui.STATIC / "js" / "scenarios.js").read_text()
    assert "if (!d.ended) again(15000);" in js and "if (d.runs.some((r) => !r.ended)) again(15000);" in js


def test_route_b_is_offered_for_a_kept_preview_only(fake):
    """scenario_rds_hq.py refuses a preview that is not kept."""
    text = CUT_IN.replace("  length_s: 14\n", "  length_s: 14\n  route: b\n")
    kept, _ = preview(fake, "sc-b-kept", text, CLOSE_CALL)
    missed, _ = preview(fake, "sc-b-missed", text, MISSED)
    assert [s["cmd"].split()[1:3] for s in ui.App(fake).scenario(kept)["next"]] == [
        ["launch", "transfer"],
        ["launch", "cosmos3-wsm"],
    ]
    assert [s["cmd"].split()[1:3] for s in ui.App(fake).scenario(missed)["next"]] == [["launch", "transfer"]]
    assert [s["run"] for s in ui.App(fake).scenario(kept)["next"]] == ["Transfer", "Cosmos 3"]
    js = (ui.STATIC / "js" / "scenarios.js").read_text()
    assert "listJoin(d.next.map((x) => x.run))" in js


# js/scenarios.js childrenTitle, childrenSection and nextSay on the server's steps and pages
CHILDREN_TITLE_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, apiPath, domPath] = process.argv.slice(2);
const {listJoin} = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const fn = js.slice(js.indexOf("function childrenTitle("), js.indexOf("function mapFact("));
const of = fs.readFileSync(apiPath, "utf8").split("\n").find((l) => l.startsWith("const stepOfDir = "));
const {steps, kids, pages} = JSON.parse(fs.readFileSync(0, "utf8"));
const [title, part, say] = new Function("CONFIG", "listJoin",
  `${of}\n${fn}\nreturn [childrenTitle, childrenSection, nextSay];`)({steps}, listJoin);
console.log(JSON.stringify({titles: kids.filter((cs) => cs.length).map(title),
  parts: kids.filter((cs) => !cs.length).map((cs) => part({children: cs})),
  says: pages.map((d) => d.next.map((x) => say(d, x)))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_heading_of_a_preview_s_runs_names_the_stations_of_the_runs_it_holds(fake, tmp_path):
    # the next line of a preview that is not kept says so first, as pai scenario show warns
    text = CUT_IN.replace("  length_s: 14\n", "  length_s: 14\n  route: b\n")
    b, _ = preview(fake, "sc-kids-b", text, CLOSE_CALL)
    transfer_of(fake, "sc-kids-b-t", b)
    c3 = ru("sc-kids-b-c3")
    fake.s3["gpu"].objects[run_key("cosmos3", c3, "run.json")] = run_json("cosmos3", c3, parents=[("scenario", b)])
    a, files = preview(fake, "sc-kids-a", ROUTE_A, CLOSE_CALL, hours=-2)
    transfer_of(fake, "sc-kids-a-t", a)
    sim = ru("sc-kids-a-sim")
    doc = json.loads(run_json("alpasim", sim, parents=[("nurec", R_DONE)]))
    doc["inputs"] = [{"uri": f"{folder_uri(files, 'cut_in_a')}scenario.xosc", "name": "openscenario"}]
    fake.s3["gpu"].objects[run_key("alpasim", sim, "run.json")] = json.dumps(doc).encode()
    none, _ = preview(fake, "sc-kids-none", CUT_IN, CLOSE_CALL, hours=-3)
    missed, _ = preview(fake, "sc-kids-missed", CUT_IN, MISSED, hours=-4)
    app = ui.App(fake)
    kids = [app.scenario(x)["children"] for x in (b, a, none)]
    assert [sorted(c["dir"] for c in cs) for cs in kids] == [["cosmos3", "transfer"], ["alpasim", "transfer"], []]
    pages = [app.scenario(x) for x in (none, missed)]
    assert [[s["run"] for s in p["next"]] for p in pages] == [["Transfer"], ["Transfer"]]
    script = tmp_path / "kids.mjs"
    script.write_text(CHILDREN_TITLE_JS)
    r = subprocess.run(
        ["node", str(script), *(str(ui.STATIC / "js" / f) for f in ("scenarios.js", "api.js", "dom.js"))],
        input=json.dumps(
            {"steps": app.steps(), "kids": [*kids, [c for c in kids[1] if c["dir"] == "alpasim"]], "pages": pages}
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["titles"] == ["Augmentation runs", "Augmentation and validation runs", "Validation runs"]
    assert out["parts"] == [None]
    say = pages[0]["next"][0]["say"]
    assert out["says"] == [[say], [f"Not kept: this line runs the preview as it is. {say}"]]


def test_a_preview_whose_videos_show_a_crash_or_have_no_shown_block_gets_no_transfer_or_route_b_line(fake):
    """lib.scenario.videos_clean: Validate refuses both lines, as `pai scenario show` does."""
    text = CUT_IN.replace("  length_s: 14\n", "  length_s: 14\n  route: b\n")
    hit = {**CLOSE_CALL["shown"], "collision": "Cutter", "t_collision_s": 7.4, "min_gap_m": 0.0}
    crash, old = {**CLOSE_CALL, "shown": hit}, {k: x for k, x in CLOSE_CALL.items() if k != "shown"}
    app = ui.App(fake)
    for name, verdict, word in (
        ("sc-crash", crash, "A crash: Transfer and route b refuse this preview"),
        ("sc-old", old, "Made before the videos' Ego brakes: Transfer and route b refuse this preview"),
    ):
        sid, _ = preview(fake, name, text, verdict)
        page = app.scenario(sid)
        assert page["verdict"]["keep"] is True and page["next"] == [] and page["videos"]["clean"] is False
        assert ["Videos", word] in app.run("scenario", sid)["results"]["facts"]
    # operator data: what the videos' Ego did
    sid, _ = preview(fake, "sc-crash-t", CUT_IN, crash)
    assert app.scenario(sid)["videos"] == {
        "shown": True,
        "clean": False,
        "t_brake_s": 5.2,
        "collision": "Cutter",
        "t_collision_s": 7.4,
        "min_gap_m": 0.0,
    }
    # AlpaSim drives its own Ego, so its line stays
    sid, _ = preview(fake, "sc-crash-a", ROUTE_A, crash)
    page = app.scenario(sid)
    assert [s["run"] for s in page["next"]] == ["AlpaSim"] and page["videos"] == {"shown": True, "clean": False}


def test_a_preview_s_run_page_links_its_scenarios_page():
    js = (ui.STATIC / "js" / "run.js").read_text()
    assert 'b === "gpu" && dir === "scenario" ? link(`#/scenarios/${enc(id)}`, "Open in Scenarios"' in js


def test_every_line_the_scenarios_pages_offer_is_a_command_of_the_cli(fake):
    sid, _ = preview(fake, "sc-lines", ROUTE_A, CLOSE_CALL)
    app = ui.App(fake)
    view = app.scenario(sid)
    lines = [c for _, c in app.scenarios()["commands"] + view["commands"]] + [s["cmd"] for s in view["next"]]
    assert len(lines) >= 6
    for line in lines:
        cli_command(line)


def test_a_file_of_another_shape_shows_no_value_and_the_view_still_reads(fake):
    sid, files = preview(fake, "sc-odd", CUT_IN, {**CLOSE_CALL, "kind": ["cut_in"]})
    g = fake.s3["gpu"].objects
    rec = json.loads(files["scenario.json"])
    g[run_key("scenario", sid, "input/scenario.json")] = json.dumps({**rec, "route": ["a"]}).encode()
    page = ui.App(fake).scenario(sid)
    assert page["verdict"]["kind"] is None and page["scenario"]["route"] is None
    g[run_key("scenario", sid, "preview/verdict.json")] = json.dumps({**CLOSE_CALL, "label": ["met"]}).encode()
    assert ui.App(fake).scenario(sid)["verdict"] is None


def test_a_transfer_of_a_preview_plays_the_preview_as_its_input_and_takes_its_tag(fake):
    sid, _ = preview(fake, "sc-in", CUT_IN, CLOSE_CALL)
    page = ui.App(fake).run("transfer", transfer_of(fake, "sc-in-xfer", sid))
    front = run_key("scenario", sid, "preview/front.mp4")
    (row,) = page["results"]["items"]
    assert {"b": "gpu", "key": front, "kind": "video", "label": "scenario preview", "button": "Play input"} in row[
        "files"
    ]
    assert page["input_media"] == {"videos": [{"b": "gpu", "key": front}], "more": 0, "note": None}
    assert page["confidential"] is False
    sa, _ = preview(fake, "sc-in-a", ROUTE_A, CLOSE_CALL)
    assert ui.App(fake).run("transfer", transfer_of(fake, "sc-in-a-xfer", sa))["confidential"] is True


def test_only_videos_of_a_preview_s_folder_in_the_artifacts_bucket_play_as_an_input(fake, server):
    sid, _ = preview(fake, "sc-rule", CUT_IN, CLOSE_CALL)
    buckets = {"gpu-bucket": "gpu", "lake-bucket": "lake", "restricted-bucket": "restricted"}
    front = run_key("scenario", sid, "preview/front.mp4")
    assert ui._clip_file(front_uri(sid), buckets)["label"] == "scenario preview"
    nurec = run_key("nurec", R_DONE, "output/a/front.mp4")
    for uri in (
        f"s3://gpu-bucket/{nurec}",
        "s3://gpu-bucket/runs/stage=scenario2/x/front.mp4",
        "s3://gpu-bucket/datasets/scenarios/cut_in/0123456789ab/front.mp4",
        f"s3://gpu-bucket/{run_key('scenario', sid, 'preview/verdict.json')}",
        # only the artifacts bucket holds previews
        f"s3://lake-bucket/{front}",
        f"s3://restricted-bucket/{front}",
    ):
        assert ui._clip_file(uri, buckets) is None, uri
    t = run_key("transfer", ru("t"))
    for f in ({"b": "gpu", "key": "runs/stage=scenario/../stage=nurec/x.mp4"}, {"b": "lake", "key": front}):
        assert (
            ui.finish_results({"items": [{"name": "x", "files": [f]}]}, "gpu", t, set(), [])["items"][0]["files"] == []
        )
    doc = {"inputs": [{"uri": f"s3://gpu-bucket/{nurec}", "name": "clip"}, {"uri": f"s3://lake-bucket/{front}"}]}
    assert ui.input_videos(doc, "gpu", t, set(), buckets)["videos"] == []
    r, body = request(server, "GET", f"/api/object?b=gpu&key={front}")
    assert (r.status, body) == (200, b"mp4")


def test_the_spec_is_text_on_the_page_never_html(fake, server):
    # test_pipeline_ui.py checks every module for HTML
    sid, _ = preview(fake, "sc-text", ROUTE_A, CLOSE_CALL)
    r, body = request(server, "GET", f"/api/scenario?id={sid}")
    assert r.status == 200 and json.loads(body)["spec"]["text"].endswith("# <img src=x onerror=alert(1)>\n")
    r, body = request(server, "GET", "/api/scenarios")
    assert r.status == 200 and [x["run_id"] for x in json.loads(body)["runs"]] == [sid]
    assert request(server, "GET", "/api/scenario?id=../x")[0].status == 400


def test_a_preview_whose_files_do_not_read_shows_no_values_and_every_page_still_reads(fake, monkeypatch):
    """Bad JSON, an oversized file and a failed read: no value, never a guess."""
    bad, _ = preview(fake, "sc-bad", CUT_IN, CLOSE_CALL)
    failing, _ = preview(fake, "sc-fail", CUT_IN, CLOSE_CALL, hours=-2)
    g = fake.s3["gpu"].objects
    g[run_key("scenario", bad, "preview/verdict.json")] = b"{not json"
    g[run_key("scenario", bad, "input/scenario.json")] = b" " * (prefixes.TEXT_MAX + 1)
    denied, read = run_key("scenario", failing, "preview/verdict.json"), ui.App.read_json

    def read_json(self, where, key, max_bytes=None):
        if key == denied:
            raise RuntimeError("AccessDenied")
        return read(self, where, key, max_bytes)

    monkeypatch.setattr(ui.App, "read_json", read_json)
    app = ui.App(fake)
    rows = {r["run_id"]: r for r in app.scenarios()["runs"]}
    for rid in (bad, failing):
        assert (rows[rid]["name"], rows[rid]["verdict"], rows[rid]["keep"]) == (None, None, None)
    view = app.scenario(bad)
    assert view["scenario"] is None and view["verdict"] is None and view["next"] == []
    assert app.run("scenario", bad)["results"]["status"] == {"kind": "unknown", "word": "No verdict"}


def test_a_scene_preview_without_its_nurec_parent_is_tagged_on_every_page_as_by_scenario_show(fake, monkeypatch):
    """lib.scenario.confidential: tagged also when the scene is of operator data."""
    monkeypatch.setattr(lib_bench, "nurec_confidential", lambda _reader, run_id, rec=None: False)  # operator scenes
    named, _ = preview(fake, "sc-named", ROUTE_A, CLOSE_CALL)
    orphan, _ = preview(fake, "sc-orphan", ROUTE_A, CLOSE_CALL, hours=-2)
    key = run_key("scenario", orphan, "run.json")
    doc = json.loads(fake.s3["gpu"].objects[key])
    fake.s3["gpu"].objects[key] = json.dumps({**doc, "parents": []}).encode()
    app = ui.App(fake)
    assert {r["run_id"]: r["confidential"] for r in app.scenarios()["runs"]} == {named: False, orphan: True}
    assert app.scenario(orphan)["confidential"] is True and app.run("scenario", orphan)["confidential"] is True
    assert ui.App(fake).run("transfer", transfer_of(fake, "sc-orphan-xfer", orphan))["confidential"] is True


def test_each_value_of_the_view_that_can_name_the_bucket_goes_through_the_account_mask():
    # the bucket's name holds the account ID. Copy keeps the spec as written
    js = (ui.STATIC / "js" / "scenarios.js").read_text()
    assert "text: mask(s.text)" in js and "copyButton(s.text," in js
    assert 'm.kind === "xodr" ? fitName(mask(m.say)) : mask(m.say)' in js
    assert "fitName(d.prefix, mask(`${d.bucket_uri}${d.prefix}`))" in js


def test_a_preview_s_compiled_scenario_is_its_input_not_its_output(fake):
    # the Outcome reads input/scenario.json, but the preview took it
    sid, _files = preview(fake, "sc-io", CUT_IN, CLOSE_CALL)
    io = ui.App(fake).run("scenario", sid)["io"]
    head = next(x for x in io["output"] if x.get("head"))
    assert [f["key"] for f in head.get("files", [])] == [run_key("scenario", sid, "preview/verdict.json")]
    assert [x["item"]["key"] for x in io["input"] if x["k"] == "Input file"] == [
        run_key("scenario", sid, "input/scenario.json")
    ]
