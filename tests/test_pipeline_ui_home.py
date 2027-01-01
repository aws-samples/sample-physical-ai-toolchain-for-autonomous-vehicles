"""The pipeline UI's home line and its stations. Offline: fake AWS (tests/aws_fakes.py) and node on the page's JS."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from aws_fakes import P_GYM, R_GYM, R_XFER, ru, run_json, run_key
from helpers import ui_namespace

ui = ui_namespace()


def test_the_home_line_shows_what_runs_found_one_line_per_loop(fake):
    # Closed loop is the newest library's gate verdict, also behind a newer AlpaSim run. Open loop: its newest status
    gpu = fake.s3["gpu"].objects
    lib, edge, bench = ru("lib01", 0), ru("edge01", 0), ru("bench01", 0)
    gpu[run_key("alpasim-batch", lib, "run.json")] = run_json("alpasim-batch", lib, started="2026-10-30T07:30:00Z")
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps({"status": "FAIL"}).encode()
    gpu[run_key("alpamayo2edge", edge, "run.json")] = run_json("alpamayo2edge", edge, status="FAILED")
    # a failed bench is never Training's state (home gives it its own row)
    gpu[run_key("alpamayo15", bench, "run.json")] = run_json("alpamayo15", bench, "FAILED", "2026-10-30T08:45:00Z")
    app = ui.App(fake)
    lines = app.step("validation")["lines"]
    assert [x["id"] for x in lines] == ["closed", "open"]
    closed, opened = lines
    assert (closed["latest"]["id"], closed["state"], closed["word"]) == (lib, "negative", "Gates did not pass")
    assert (opened["latest"]["id"], opened["state"], opened.get("word")) == (edge, "failed", None)
    # negative, not failed: no job failed
    gpu[run_key("alpamayo2edge", edge, "run.json")] = run_json("alpamayo2edge", edge, started="2026-10-30T08:30:00Z")
    v = ui.App(fake).step("validation")
    assert (v["state"], v["word"], v["latest"]["id"]) == ("negative", "Gates did not pass", lib)
    assert v["latest_status"] == "SUCCEEDED"
    # an older verdict never hides a newer failure. A newer rerun clears it
    fail, live = ru("sim-fail", 0), ru("sim-live", 0)
    gpu[run_key("alpasim", fail, "run.json")] = run_json("alpasim", fail, "FAILED", "2026-10-30T08:40:00Z")
    closed = ui.App(fake).step("validation")["lines"][0]
    assert (closed["word"], closed["failed"], closed["failed_latest"]["id"]) == ("Gates did not pass", 1, fail)
    gpu[run_key("alpasim", live, "run.json")] = run_json("alpasim", live, "RUNNING", "2026-10-30T08:50:00Z")
    closed = ui.App(fake).step("validation")["lines"][0]
    assert (closed["latest"]["id"], closed["word"], closed["failed"], closed["running"]) == (
        lib,
        "Gates did not pass",
        0,
        1,
    )
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps({"status": "PASS"}).encode()
    gpu[run_key("alpasim", live, "run.json")] = run_json("alpasim", live, started="2026-10-30T08:50:00Z")
    v = ui.App(fake).step("validation")
    assert (v["lines"][0]["word"], v["lines"][0]["failed"], v["state"]) == ("Gates passed", 0, "ok")
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps({"status": "FAIL"}).encode()
    gym = app.step("training")
    assert (gym["state"], gym["latest"]["id"]) == ("ok", R_GYM)
    assert {r["run_id"]: r["group"] for r in gym["runs"]}[bench] == "benches"
    assert {d for _, d in next(s for s in ui.STEPS if s["id"] == "training")["dirs"]} - {"alpagym"} == set(
        ui.PERF_BENCH_DIRS
    )


def test_newer_runs_that_did_not_pass_behind_a_calm_verdict_make_the_line_not_pass():
    # Cautions alone only need a look
    from pipeline_cli.ui import app_stations  # noqa: PLC0415

    lib = {"id": "lib", "dir": app_stations.BATCH, "status": "SUCCEEDED", "time": "2026-10-30T07:00:00Z"}
    lib["result"] = {"kind": "ok", "word": "Gates passed"}

    def run(i: int, kind: str) -> dict:
        word = "Did not pass: off the logged path" if kind == "negative" else "Gates passed, advisory did not pass"
        return {
            "id": f"r{i}",
            "dir": "alpasim",
            "status": "SUCCEEDED",
            "time": f"2026-10-30T08:0{i}:00Z",
            "result": {"kind": kind, "word": word},
        }

    g = {"id": "closed", "title": "Closed loop"}
    line = app_stations.result_line(g, [run(2, "caution"), run(1, "negative"), lib], [])
    assert (line["state"], line["word"], line["look_latest"]["id"], line.get("look")) == (
        "negative",
        "1 newer run did not pass",
        "r1",
        None,
    )
    line = app_stations.result_line(g, [run(2, "caution"), run(1, "caution"), lib], [])
    assert (line["state"], line["word"], line["look"]) == ("caution", "2 newer runs need a look", True)


def test_a_training_run_whose_reward_fell_did_not_pass_and_the_head_counts_it_so(fake):
    steps = ("Step: 1/800, Reward Mean: 0.61, KL: 0.01", "Step: 800/800, Reward Mean: 0.48, KL: 0.02")
    log = "\n".join(f"[console] {x}, Iteration time: 3.1s." for x in steps)
    fake.s3["gpu"].objects[P_GYM + "alpagym.log"] = log.encode()
    gym = ui.App(fake).step("training")
    assert (gym["state"], gym["word"], gym["latest"]["id"]) == ("negative", "Reward did not rise", R_GYM)
    assert (gym["counts"].get("not_passed"), gym["counts"].get("look")) == (1, None)


def test_a_performance_bench_never_sets_training_and_has_its_own_home_row(fake):
    # A bench gets its own home rows, so billed work never goes unseen
    gpu = fake.s3["gpu"].objects
    bench = ru("bench01", 0)
    gpu[run_key("alpamayo15", bench, "run.json")] = run_json("alpamayo15", bench, "FAILED", "2026-10-30T08:45:00Z")
    gym = ui.App(fake).step("training")
    assert (gym["state"], gym["latest"]["id"], gym.get("word")) == ("ok", R_GYM, None)
    b = gym["benches"]
    assert ([(x["id"], x["step"]) for x in b["failed"]], b["running"], b["title"]) == (
        [(bench, "Alpamayo (1.5) SFT bench")],
        None,
        "Performance benches",
    )
    # a succeeded bench: no row
    gpu[run_key("alpamayo15", bench, "run.json")] = run_json("alpamayo15", bench, started="2026-10-30T08:45:00Z")
    gym = ui.App(fake).step("training")
    assert (gym["state"], gym["latest"]["id"], gym["benches"]["failed"]) == ("ok", R_GYM, [])
    # no training run: a running bench still does not count
    for k in [k for k in gpu if k.startswith(P_GYM)]:
        del gpu[k]
    gpu[run_key("alpamayo15", bench, "run.json")] = run_json("alpamayo15", bench, "RUNNING", "2026-10-30T08:45:00Z")
    gym = ui.App(fake).step("training")
    assert (gym["state"], gym["word"], gym["counts"]["running"]) == ("idle", "No training", 0)
    assert (gym["benches"]["running"]["id"], gym["benches"]["running_count"]) == (bench, 1)
    # pipeline() keeps benches for home's rows
    (line,) = [s for s in ui.App(fake).pipeline()["steps"] if s["id"] == "training"]
    assert line["state"] == "idle" and line["benches"]["running"]["id"] == bench
    # an Alpamayo 2 Edge SFT run on a recipe is training. Without one (the debug config) it is a bench
    sft, dbg = ru("sft01", 0), ru("sftdbg", 0)
    for rid, params in ((sft, {"recipe": "r1/" + "a" * 64}), (dbg, {"recipe": ""})):
        doc = {**json.loads(run_json("alpamayo2edgesft", rid, "FAILED", "2026-10-30T09:00:00Z")), "params": params}
        gpu[run_key("alpamayo2edgesft", rid, "run.json")] = json.dumps(doc).encode()
    gym = ui.App(fake).step("training")
    assert [(x["title"], x["state"]) for x in gym["lines"]] == [("RL", "idle"), ("SFT", "failed")]
    assert gym["latest"]["id"] == sft and {x["id"] for x in gym["benches"]["failed"]} == {dbg}
    # an SFT result is metres, not a verdict: the line shows the status, the row the result in words
    doc = {
        **json.loads(run_json("alpamayo2edgesft", sft, started="2026-10-30T09:00:00Z")),
        "params": {"recipe": "r1/x"},
    }
    gpu[run_key("alpamayo2edgesft", sft, "run.json")] = json.dumps(doc).encode()
    cmp_ = {"comparisons": {"checkpoint-10": {"sft_mean_min_ade": 0.26, "delta_sft_minus_baseline": -0.08}}}
    gpu[run_key("alpamayo2edgesft", sft, "outputs/comparison.json")] = json.dumps(cmp_).encode()
    gym = ui.App(fake).step("training")
    assert [(x["state"], x.get("word")) for x in gym["lines"] if x["title"] == "SFT"] == [("ok", None)]
    row = next(r for r in gym["runs"] if r["run_id"] == sft)
    assert (row["result"]["kind"], row["result"]["word"]) == ("idle", "Too few steps")
    assert row["result"]["said"] == (
        "10 training steps are too few to show learning. Checkpoint 10 has the lowest mean minADE, "
        "0.260\N{NO-BREAK SPACE}m: 0.080\N{NO-BREAK SPACE}m lower than the base model on the same events."
    )


def test_a_failed_bench_stays_until_a_newer_bench_of_its_own_step(fake):
    gpu = fake.s3["gpu"].objects
    a15, a1 = ru("bench15", 0), ru("bench1", 0)
    gpu[run_key("alpamayo15", a15, "run.json")] = run_json("alpamayo15", a15, "FAILED", "2026-10-30T08:45:00Z")
    gpu[run_key("alpamayo1", a1, "run.json")] = run_json("alpamayo1", a1, "RUNNING", "2026-10-30T08:50:00Z")
    b = ui.App(fake).step("training")["benches"]
    assert [(x["id"], x["step"]) for x in b["failed"]] == [(a15, "Alpamayo (1.5) SFT bench")]
    assert (b["running"]["id"], b["running_count"]) == (a1, 1)
    gpu[run_key("alpamayo1", a1, "run.json")] = run_json("alpamayo1", a1, "FAILED", "2026-10-30T08:50:00Z")
    b = ui.App(fake).step("training")["benches"]
    assert [x["step"] for x in b["failed"]] == ["Alpamayo (1) SFT bench", "Alpamayo (1.5) SFT bench"]
    again = ru("bench15b", 0)
    gpu[run_key("alpamayo15", again, "run.json")] = run_json("alpamayo15", again, "RUNNING", "2026-10-30T09:00:00Z")
    b = ui.App(fake).step("training")["benches"]
    assert [x["id"] for x in b["failed"]] == [a1] and b["running"]["id"] == again


# js/pipeline.js homeNeeds and homeSentence on /api/pipeline steps
HOME_NEEDS_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const line = (name) => js.split("\n").find((l) => l.startsWith(`const ${name} = `));
const part = js.slice(js.indexOf("// --- What needs you on home"), js.indexOf("// Home is the Overview"));
const said = js.slice(js.indexOf("function homeSentence("), js.indexOf("const LEGEND = ["));
const t = new Function("dom", `const {listJoin, countWord, cap, stateOf} = dom;
${line("linesOf")}
${line("lineFailed")}
${line("lateOf")}
${line("pastLimit")}
${part}
${said}
return {homeNeeds, homeSentence, homeRows};`)(dom);
const n = t.homeNeeds(JSON.parse(fs.readFileSync(0, "utf8")), false);
console.log(JSON.stringify({rows: n.attention.map((s) => [s.id, s.title, s.state, s.say || null, (s.latest || {}).id || null]),
  heading: t.homeSentence(n.attention, [], [], false, false, n.overdue, []),
  order: t.homeRows(n.attention, (s) => s.title, {drives: "Drives", setup: "Setup", setupBad: true, desks: ["GPU workbench"],
    deskErr: null})}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_home_has_a_row_for_each_failed_loop_and_bench_and_leads_with_runs_past_their_limit(fake, tmp_path):
    # Failed counts only what did not complete: gates that did not pass count as did not pass
    gpu = fake.s3["gpu"].objects
    lib, edge, bench = ru("lib01", 0), ru("edge01", 0), ru("bench01", 0)
    gpu[run_key("alpasim-batch", lib, "run.json")] = run_json("alpasim-batch", lib, started="2026-10-30T07:30:00Z")
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps({"status": "FAIL"}).encode()
    gpu[run_key("alpamayo2edge", edge, "run.json")] = run_json("alpamayo2edge", edge, status="FAILED")
    gpu[run_key("alpamayo15", bench, "run.json")] = run_json("alpamayo15", bench, "FAILED", "2026-10-30T08:45:00Z")
    steps = ui.App(fake).pipeline()["steps"]
    script = tmp_path / "home.mjs"
    script.write_text(HOME_NEEDS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(steps),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    rows = {x[1]: x for x in got["rows"]}
    assert got["rows"][0][:3] == ["reconstruction", "Reconstruction", "running"]
    assert rows["Validation · Closed loop"][2:] == ["negative", None, lib]
    assert rows["Validation · Open loop"][2:] == ["failed", None, edge]
    assert rows["Performance bench"] == [
        "training",
        "Performance bench",
        "failed",
        "Alpamayo (1.5) SFT bench failed",
        bench,
    ]
    assert "Training" not in rows
    # the 2 running are the 2 past their limit: one clause
    assert got["heading"] == "3 failed · 2 running, 2 past limit · 1 did not pass"
    # order: past their limit, then failed (with the drives and a failed check), then running
    failed = [x[1] for x in got["rows"][1:] if x[2] in ("failed", "negative", "caution")]
    running = [x[1] for x in got["rows"][1:] if x[2] == "running"]
    assert got["order"] == ["Reconstruction", *failed, "Drives", "Setup", *running, "GPU workbench"]


def _home_needs(tmp_path, steps) -> dict:
    script = tmp_path / "home.mjs"
    script.write_text(HOME_NEEDS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(steps),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_station_whose_newest_run_succeeded_but_whose_result_fell_needs_a_look(fake, tmp_path):
    # The gate rejects some variants: needs a look. All rejected: did not pass. None rejected: ok
    gpu = fake.s3["gpu"].objects
    rid = ru("xfer-fell", 0)
    doc = json.loads(gpu[run_key("transfer", R_XFER, "run.json")])
    doc.update(run_id=rid, started="2026-10-30T08:50:00Z", finished="2026-10-30T08:55:00Z")

    def gated(accept, reject):
        doc["params"] = {
            "quality_gate_status": "ok",
            "quality_counts": json.dumps({"accept": accept, "reject": reject}),
        }
        gpu[run_key("transfer", rid, "run.json")] = json.dumps(doc).encode()
        return next(s for s in ui.App(fake).pipeline()["steps"] if s["id"] == "augmentation")

    aug = gated(2, 1)
    assert (aug["latest"]["id"], aug["latest_status"], aug["latest"]["result"]["word"]) == (
        rid,
        "SUCCEEDED",
        "Some rejected",
    )
    assert (aug["state"], aug["word"]) == ("caution", "Needs a look")
    got = _home_needs(tmp_path, [aug])
    assert got["rows"] == [["augmentation", aug["title"], "caution", None, rid]]
    assert got["heading"] == "1 to look at"
    aug = gated(0, 2)
    assert (aug["state"], aug["word"], aug["latest"]["result"]["word"]) == ("negative", "All rejected", "All rejected")
    got = _home_needs(tmp_path, [aug])
    assert got["rows"] == [["augmentation", aug["title"], "negative", None, rid]] and got["heading"] == "1 did not pass"
    aug = gated(3, 0)
    assert (aug["state"], aug.get("word")) == ("ok", None)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_home_names_a_station_whose_line_failed_while_its_newest_item_runs(fake, tmp_path):
    # The running row also takes its line's title
    gpu = fake.s3["gpu"].objects
    edge, lib = ru("edge02", 0), ru("lib02", 0)
    gpu[run_key("alpamayo2edge", edge, "run.json")] = run_json("alpamayo2edge", edge, "FAILED", "2026-10-30T07:30:00Z")
    gpu[run_key("alpasim-batch", lib, "run.json")] = run_json("alpasim-batch", lib, "RUNNING", "2026-10-30T08:55:00Z")
    steps = ui.App(fake).pipeline()["steps"]
    assert next(s for s in steps if s["id"] == "validation")["state"] == "running"
    got = _home_needs(tmp_path, steps)
    rows = {x[1]: x for x in got["rows"]}
    assert rows["Validation · Open loop"][2:] == ["failed", None, edge]
    assert rows["Validation · Closed loop"][2:] == ["running", None, lib]
    assert got["heading"] == "2 failed · 2 past their time limit · 3 running"
    # both lines failed, an AlpaSim run runs and a bench failed: the heading counts each row once
    sim, bench = ru("sim02", 0), ru("bench02", 0)
    gpu[run_key("alpasim-batch", lib, "run.json")] = run_json("alpasim-batch", lib, started="2026-10-30T07:20:00Z")
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps({"status": "FAIL"}).encode()
    gpu[run_key("alpasim", sim, "run.json")] = run_json("alpasim", sim, "RUNNING", "2026-10-30T08:55:00Z")
    gpu[run_key("alpamayo15", bench, "run.json")] = run_json("alpamayo15", bench, "FAILED", "2026-10-30T08:45:00Z")
    steps = ui.App(fake).pipeline()["steps"]
    assert next(s for s in steps if s["id"] == "validation")["state"] == "running"
    got = _home_needs(tmp_path, steps)
    # the closed loop: a negative row and a running row of one title
    rows = {(x[1], x[2]): x for x in got["rows"]}
    assert rows["Validation · Closed loop", "negative"][3:] == [None, lib]
    assert rows["Validation · Closed loop", "running"][3:] == [None, sim]
    assert rows["Validation · Open loop", "failed"][3:] == [None, edge]
    assert got["heading"] == "3 failed · 2 past their time limit · 1 did not pass · 3 running"


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_home_counts_the_station_that_runs_on_both_lines_once(fake, tmp_path):
    # one row, but the heading counts both runs so that no billed run drops out
    gpu = fake.s3["gpu"].objects
    edge, sim = ru("edge04", 0), ru("sim04", 0)
    gpu[run_key("alpamayo2edge", edge, "run.json")] = run_json("alpamayo2edge", edge, "RUNNING", "2026-10-30T08:50:00Z")
    gpu[run_key("alpasim", sim, "run.json")] = run_json("alpasim", sim, "RUNNING", "2026-10-30T08:55:00Z")
    got = _home_needs(tmp_path, ui.App(fake).pipeline()["steps"])
    assert got["heading"].endswith(" · 4 running"), got["heading"]
    assert [x[1] for x in got["rows"] if x[0] == "validation"] == ["Validation"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_home_keeps_a_failed_bench_beside_a_later_one_and_leaves_a_drive_s_check_to_the_drives_row(fake, tmp_path):
    # Ingest's failed check is the newest drive's: the Drives row shows it, so Ingest has no row and no count
    from stacks import layout as L

    gpu, lake, restricted = fake.s3["gpu"].objects, fake.s3["lake"].objects, fake.s3["restricted"].objects
    a15, a1 = ru("bench15", 0), ru("bench1", 0)
    gpu[run_key("alpamayo15", a15, "run.json")] = run_json("alpamayo15", a15, "FAILED", "2026-10-30T08:45:00Z")
    gpu[run_key("alpamayo1", a1, "run.json")] = run_json("alpamayo1", a1, "RUNNING", "2026-10-30T08:50:00Z")
    lake[L.drive_key("rec-a")] = json.dumps(
        {"drive_id": "rec-a", "source": "own", "kind": "recording", "pii": "redacted"}
    ).encode()
    restricted[L.drive_prefix("raw", "own", "rec-a") + "x.mcap"] = b"m"
    verdict = L.extracted_record_key("own", "rec-a", "01jaaaaaaaaaaaaaaaaaaaaaaa", "verdict.json")
    restricted[verdict] = b'{"verdict": "FAIL"}'
    app = ui.App(fake)
    app.overview()  # the line's Ingest word reads this drive table
    steps = app.pipeline()["steps"]
    ingest = next(s for s in steps if s["id"] == "ingest")
    assert (ingest["state"], ingest["word"]) == ("negative", "Recording check did not pass")
    script = tmp_path / "home.mjs"
    script.write_text(HOME_NEEDS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(steps),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    benches = [x for x in got["rows"] if x[1] == "Performance bench"]
    assert benches == [
        ["training", "Performance bench", "failed", "Alpamayo (1.5) SFT bench failed", a15],
        ["training", "Performance bench", "running", "Alpamayo (1) SFT bench", a1],
    ]
    assert "ingest" not in [x[0] for x in got["rows"]]
    # failed: QC and the bench. Running: Reconstruction's two and the bench
    assert [x[2] for x in got["rows"]].count("failed") == 2
    assert got["heading"] == "2 failed · 2 past their time limit · 3 running"
    assert got["rows"][0][:3] == ["reconstruction", "Reconstruction", "running"]
    failed = [x[1] for x in got["rows"][1:] if x[2] in ("failed", "negative", "caution")]
    assert got["order"] == ["Reconstruction", *failed, "Drives", "Setup", "Performance bench", "GPU workbench"]


LINE_REGIONS_JS = r"""
import fs from "node:fs";
const [page, region, src] = process.argv.slice(2);
const js = fs.readFileSync(page, "utf8");
const line = (name) => js.split("\n").find((l) => l.startsWith(`const ${name} = `));
const t = new Function("CONFIG", `${line("regionOf")}
${line("partRegions")}
${line("movesHere")}
return {partRegions, movesHere};`)({region, src_region: src});
const parts = new Map();
for (const s of JSON.parse(fs.readFileSync(0, "utf8"))) {
  if (s.part) parts.set(s.part, [...(parts.get(s.part) || []), s]);
}
console.log(JSON.stringify(Object.fromEntries([...parts].map(([p, steps]) => [p, {
  regions: t.partRegions(steps), moves: steps.filter((s, i) => t.movesHere(steps, i)).map((s) => s.id)}]))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_line_names_each_part_s_regions_and_ticks_where_the_data_moves(fake, tmp_path):
    # the tick is on Labelling, the first GPU station
    steps = ui.App(fake).pipeline()["steps"]
    script = tmp_path / "regions.mjs"
    script.write_text(LINE_REGIONS_JS)

    def parts(region, src):
        r = subprocess.run(
            ["node", str(script), str(ui.STATIC / "js" / "pipeline.js"), region, src],
            input=json.dumps(steps),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    two = parts("us-east-2", "us-west-2")
    assert two["data"] == {"regions": ["us-west-2", "us-east-2"], "moves": ["labelling"]}
    assert all(two[p] == {"regions": ["us-east-2"], "moves": []} for p in two if p != "data")
    one = parts("us-east-2", "us-east-2")
    assert all(x == {"regions": ["us-east-2"], "moves": []} for x in one.values())


# js/pipeline.js buildLine and updateStation as paintStations calls them, on a stand-in DOM. selected: a run's station
LINE_PAINT_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath, region, src, parts, selected] = process.argv.slice(2);
class Node {}
class Text extends Node { constructor(t) { super(); this.t = String(t); } get textContent() { return this.t; } }
class El extends Node {
  constructor(tag) { super(); this.tag = tag; this.className = ""; this.attrs = {}; this.kids = []; this.dataset = {};
    this.title = ""; this.style = {props: {}, setProperty(k, v) { this.props[k] = v; }}; }
  setAttribute(k, v) {
    if (k === "class") this.className = v;
    else if (k.startsWith("data-")) this.dataset[k.slice(5).replace(/-(\w)/g, (m, c) => c.toUpperCase())] = v;
    else this.attrs[k] = v;
  }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener() {}
  append(...xs) { this.kids.push(...xs); }
  replaceChildren(...xs) { this.kids = xs.map((x) => (x instanceof Node ? x : new Text(x))); }
  get firstChild() { return this.kids[0] || null; }
  get textContent() { return this.kids.map((k) => k.textContent).join(""); }
  set textContent(v) { this.kids = [new Text(v)]; }
  get classList() { return {contains: (c) => this.className.split(/\s+/).includes(c),
    add: (c) => { this.className = `${this.className} ${c}`.trim(); },
    remove: (c) => { this.className = this.className.split(/\s+/).filter((x) => x !== c).join(" "); }}; }
  all() { return this.kids.flatMap((k) => (k instanceof El ? [k, ...k.all()] : [])); }
  querySelectorAll(sel) { const want = sel.split(".").filter(Boolean); return this.all().filter((e) => want.every((c) => e.classList.contains(c))); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}
globalThis.Node = Node;
globalThis.document = {createElement: (t) => new El(t), createElementNS: (ns, t) => new El(t), createTextNode: (t) => new Text(t),
  documentElement: {}};
globalThis.getComputedStyle = () => ({getPropertyValue: () => ""});
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const part = js.slice(js.indexOf("const GLYPH = {"), js.indexOf("// Read and Tab order is the line's"));
const late = js.split("\n").find((l) => l.startsWith("const pastLimit = "));
const t = new Function("dom", "CONFIG", `const {h, svg, mark, kindOf, stepLabel, isLive, statusPill, plural, sentence, cap,
  countsText, reasonText, gateOf, ago, forTime, whenLocal, listJoin, stepKind} = dom;
${late}
${part}
return {buildLine, updateStation, benchMarks};`)(dom, {region, src_region: src, parts: JSON.parse(parts)});
const steps = JSON.parse(fs.readFileSync(0, "utf8"));
const line = t.buildLine(steps);
for (const a of line.querySelectorAll(".station")) {
  t.updateStation(a, steps.find((s) => s.id === a.dataset.id), selected || null, null, !!selected);
}
const st = (id) => line.querySelectorAll(".station").find((a) => a.dataset.id === id);
const said = (id) => ({kids: st(id).kids.map((k) => k.className), name: st(id).querySelector(".name").textContent,
  mark: st(id).querySelector(".mk-slot").kids.map((k) => k.className), label: st(id).attrs["aria-label"],
  title: st(id).title, cls: st(id).className, current: st(id).attrs["aria-current"] || null});
console.log(JSON.stringify({ticks: line.querySelectorAll(".station.region-change").map((a) => a.dataset.id),
  groups: line.kids.filter((g) => g.classList.contains("group")).map((g) => [g.dataset.part, g.style.props["--n"]]),
  rows: line.kids.map((k) => (k.classList.contains("group") ? "group" : k.className)),
  // each station's icon (its first child): its class, aria-hidden and its drawing (each shape's tag, class, attributes)
  icons: line.querySelectorAll(".station").map((a) => [a.dataset.id, a.kids[0].className, a.kids[0].attrs["aria-hidden"],
    JSON.stringify(a.kids[0].kids.map((k) => [k.tag, k.className, k.attrs]))]),
  qcMark: st("qc").querySelector(".mk-slot").kids.map((k) => k.className),
  labelling: st("labelling").attrs["aria-label"], training: said("training"), validation: said("validation"),
  qc: st("qc").attrs["aria-label"], ingest: said("ingest")}));
"""


def _paint_line(tmp_path, steps, region="us-east-2", src="us-east-2", selected=""):
    script = tmp_path / "paint.mjs"
    script.write_text(LINE_PAINT_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "pipeline.js"), str(js / "dom.js"), region, src, json.dumps(ui.PARTS), selected],
        input=json.dumps(steps),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _bench_steps(fake) -> list[dict]:
    # a failed (1.5) bench and a running (1) bench beside a succeeded RL run
    gpu = fake.s3["gpu"].objects
    a15, a1 = ru("bench15", 0), ru("bench1", 0)
    gpu[run_key("alpamayo15", a15, "run.json")] = run_json("alpamayo15", a15, "FAILED", "2026-10-30T08:45:00Z")
    gpu[run_key("alpamayo1", a1, "run.json")] = run_json("alpamayo1", a1, "RUNNING", "2026-10-30T08:50:00Z")
    return ui.App(fake).pipeline()["steps"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_line_shows_each_station_s_mark_and_name_and_its_title_says_the_rest(fake, tmp_path):
    # Only mark and name, so the line takes little room. Lines and benches go in the title, never in the mark
    steps = _bench_steps(fake)
    qc = next(s for s in steps if s["id"] == "qc")
    qc.update(state="running", counts={**qc["counts"], "overdue": 2})
    two = _paint_line(tmp_path, steps, "us-east-2", "us-west-2")
    assert two["ticks"] == ["labelling"]
    assert two["labelling"].endswith("The data moves from us-west-2 to us-east-2 here")
    assert [n for _, n in two["groups"]] == ["5", "3", "2", "2", "1"]
    assert two["rows"] == [
        "group",
        "line-break in-3",
        "group",
        "line-break in-2",
        "group",
        "line-break in-3",
        "group",
        "group",
    ]
    assert two["qcMark"] == ["mk mk-running", "mk mk-caution mk-also"]
    # each station has its own icon, never a state's
    assert [x[:3] for x in two["icons"]] == [[s["id"], f"st-icon st-icon-{s['id']}", "true"] for s in ui.STEPS]
    assert all(x[3] != "[]" for x in two["icons"])
    assert len({x[3] for x in two["icons"]}) == len(ui.STEPS)
    for k in ("training", "validation", "ingest"):
        assert two[k]["kids"] == [f"st-icon st-icon-{k}", "mk-slot", "name"], two[k]
    assert (two["training"]["name"], two["training"]["mark"]) == ("Training", ["mk mk-ok", "mk mk-failed mk-also"])
    assert two["training"]["cls"].split()[:2] == ["station", "is-ok"]
    assert two["training"]["label"].startswith("Training, RL: Succeeded, ")
    assert any(x.startswith("RL: Succeeded") for x in two["training"]["title"].split("\n"))
    assert "Alpamayo (1.5) SFT bench failed, Alpamayo (1) SFT bench running" in two["training"]["label"]
    assert "Alpamayo (1.5) SFT bench failed." in two["training"]["title"].split("\n")
    assert "2 past their time limit" in two["qc"]
    assert _paint_line(tmp_path, steps)["ticks"] == []
    # a failed station's mark is the worse one: no second mark
    qc["state"] = "failed"
    assert _paint_line(tmp_path, steps)["qcMark"] == ["mk mk-failed"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_line_s_titles_say_the_whole_word_and_the_page_s_counts(fake, tmp_path):
    # Ingest has only an older raw/ drive: never "0 drives". Training counts runs and benches apart, as its page does
    steps = _bench_steps(fake)
    got = _paint_line(tmp_path, steps)
    ing = got["ingest"]
    assert (ing["kids"], ing["name"]) == (["st-icon st-icon-ingest", "mk-slot", "name"], "Ingest")
    assert ing["label"].startswith("Ingest, 1 drive without a record")
    title = ing["title"].split("\n")
    assert "1 drive without a record." in title
    assert any(x.startswith("No drive records, 1 older drive without a record") for x in title), title
    assert "1 run, 2 performance benches, 1 failed" in got["training"]["title"].split("\n")
    gym = next(s for s in steps if s["id"] == "training")
    gym["benches"]["running_count"] = 2
    two = _paint_line(tmp_path, steps)["training"]
    assert "2 performance benches running, the newest: Alpamayo (1) SFT bench" in two["label"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_stage_s_page_draws_home_s_line_with_its_station_marked(fake, tmp_path):
    # also its run, execution and job pages: home's line unchanged, with aria-current on the station
    steps = _bench_steps(fake)
    home = _paint_line(tmp_path, steps)
    page = _paint_line(tmp_path, steps, selected="training")
    for k in ("icons", "groups", "rows"):
        assert page[k] == home[k], k
    for k in ("training", "validation", "ingest"):
        assert page[k]["kids"] == home[k]["kids"] == [f"st-icon st-icon-{k}", "mk-slot", "name"], k
    assert (page["training"]["current"], page["validation"]["current"], home["training"]["current"]) == (
        "page",
        None,
        None,
    )


# js/overview.js stateFilter on a stand-in DOM: the chips not hidden after each draw
DRIVE_CHIPS_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
class Node {}
class Text extends Node { constructor(t) { super(); this.t = String(t); } get textContent() { return this.t; } }
class El extends Node {
  constructor(tag) { super(); this.tag = tag; this.className = ""; this.attrs = {}; this.kids = []; this.dataset = {};
    this.on = {}; this.hidden = false; }
  setAttribute(k, v) {
    if (k.startsWith("data-")) this.dataset[k.slice(5)] = v;
    else this.attrs[k] = v;
  }
  addEventListener(k, f) { this.on[k] = f; }
  append(...xs) { this.kids.push(...xs); }
  replaceChildren(...xs) { this.kids = xs; }
  set textContent(v) { this.kids = [new Text(v)]; }
  all() { return this.kids.flatMap((k) => (k instanceof El ? [k, ...k.all()] : [])); }
  querySelectorAll(tag) { return this.all().filter((e) => e.tag === tag); }
}
globalThis.Node = Node;
globalThis.document = {createElement: (t) => new El(t), createElementNS: (ns, t) => new El(t),
  createTextNode: (t) => new Text(t), documentElement: {dataset: {}}};
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const states = js.slice(js.indexOf("const OV_STATES = ["), js.indexOf("// The states of a step or a drive"));
const part = js.slice(js.indexOf("let OV_FILTER"), js.indexOf("// The ingest queues in one line"));
const t = new Function("dom", `const {h} = dom; const mark = () => h("i", {}); const note = () => h("p", {});
const fitIds = () => {};
${states}
${part}
return {stateFilter};`)(dom);
const board = () => dom.h("table", {}, dom.h("tbody", {"data-kind": "caution"}));
const shown = (g) => g.querySelectorAll("button").filter((b) => !b.hidden).map((b) => b.dataset.kind);
const [first] = t.stateFilter([{state: {kind: "caution"}}, {state: {kind: "caution"}}], board());
const was = shown(first);
first.querySelectorAll("button").find((b) => b.dataset.kind === "caution").on.click();
// the next draw (a 30 s redraw) has no stopped drive left: the pressed chip stays, so that it can be released
const [again] = t.stateFilter([{state: {kind: "ok"}}], board());
console.log(JSON.stringify({was, again: shown(again)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_drives_filter_leaves_out_a_state_without_drives_but_keeps_the_pressed_one(tmp_path):
    # A pressed chip stays at 0 so that the operator can release it
    script = tmp_path / "chips.mjs"
    script.write_text(DRIVE_CHIPS_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "overview.js"), str(js / "dom.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got == {"was": ["all", "caution"], "again": ["all", "caution", "ok"]}
