"""The pipeline UI's launches (pipeline_cli/ui/launches.py). Offline. A launch needs --operate and a passing dry run of
the same input, runs bin/pipeline-run.sh without a shell and passes only the caller's credential environment. A cache
fill runs bin/cache-fill.sh the same way, only while no fill runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

import cfn
import pytest
from aws_fakes import (
    ACCOUNT,
    LOOP_SM,
    MS,
    NUREC_SM,
    R_DIRECT,
    R_DONE,
    R_SFN,
    R_SIM,
    T0,
    ClientError,
    run_key,
    ulid_run,
)
from helpers import load_module, page_js, ui_namespace
from test_pipeline_ui_results import alpamayo_export_run, ax  # the Edge-LLM export run that a POST route promotes
from ui_fixtures import (
    CACHE_PROJECT,
    LAKE_CACHE_PROJECT,
    LAUNCHED,
    NR1,
    OWN_SCENE_START,
    OWN_SCENE_WORDS,
    SQ,
    FakePopen,
    bench_records,
    cache_aws,
    cache_build,
    ck,
    cli,
    final_record,
    flywheel_records,
    request,
    search_run,
    wait_done,
)

# monkeypatch targets: the module whose code reads the name
from pipeline_cli.core import hints, repo, runner
from pipeline_cli.lib import cache as cache_lib
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib import pins as lib_pins
from stacks import layout

ROOT = cfn.REPO_ROOT
CLI = hints.prog()  # the page's commands to copy start with it
ui = ui_namespace()


# --- launches -----------------------------------------------------------------------------------------------------
def test_launch_is_off_unless_operate(fake):
    with pytest.raises(ui.Forbidden):
        ui.App(fake).launch({"kind": "stage", "stage": "nurec", "params": {}, "dry_run": True})


def test_launch_needs_a_passing_dry_run_of_the_same_input(fake, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setenv("AWS_PROFILE", "operator")
    monkeypatch.setenv("CLIP_ID", "00000000-0000-0000-0000-00000000dead")  # a stray shell variable
    app = ui.App(fake, operate=True)
    clip = "01234567-89ab-cdef-0123-456789abcdef"
    req = {"kind": "stage", "stage": "nurec", "params": {"CLIP_ID": clip, "EPOCHS": "2"}, "dry_run": False}
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.launch(req)
    app.launch({**req, "dry_run": True})
    wait_done(app)
    with pytest.raises(ui.Forbidden):
        app.launch({**req, "params": {"CLIP_ID": clip, "EPOCHS": "3"}})  # another input
    app.launch(req)
    wait_done(app)
    dry, real = FakePopen.calls
    assert dry["cmd"] == real["cmd"] == ["bin/pipeline-run.sh", "stage", "nurec"]
    assert dry["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in real["env"]
    for c in (dry, real):
        assert c["shell"] is False and c["cwd"] == ROOT and c["start_new_session"] is True
        assert c["env"]["CLIP_ID"] == clip and c["env"]["WAIT"] == "0" and c["env"]["AWS_PROFILE"] == "operator"
        assert c["env"]["REGION"] == "us-east-2" and "HOME" in c["env"]
    assert app.launches.list()[0]["run_id"] == LAUNCHED


@pytest.mark.parametrize(
    "req",
    [
        {
            "kind": "stage",
            "stage": "alpasim",
            "params": {"WIZ_EXTRA": "wizard.run_mode=SERVER"},
            "dry_run": True,
        },  # AlpaSim's networking is fixed
        {"kind": "stage", "stage": "nurec", "params": {"CLIP_ID": "not-a-uuid"}, "dry_run": True},
        {"kind": "stage", "stage": "nurec", "params": {"NOPE": "1"}, "dry_run": True},
        {"kind": "stage", "stage": "nurec", "params": {}, "backend": "hyperpod", "dry_run": True},
        {"kind": "stage", "stage": "nurec", "params": {}, "types": "g6e.4xlarge; rm -rf /", "dry_run": True},
        {"kind": "stage", "stage": "nurec", "params": {}, "reservation": "cr-1; rm -rf /", "dry_run": True},
        # a reservation sets the type and runs on EC2 only (bin/pipeline-run.sh)
        {
            "kind": "stage",
            "stage": "nurec",
            "params": {},
            "reservation": "cr-0123456789abcdef0",
            "types": "g6e.4xlarge",
            "dry_run": True,
        },
        {
            "kind": "stage",
            "stage": "nurec",
            "params": {},
            "reservation": "cr-0123456789abcdef0",
            "backend": "batch",
            "dry_run": True,
        },
        {"kind": "stage", "stage": ["nurec"], "params": {}, "dry_run": True},
        {"kind": "improve", "params": {"SCENE_SPLIT": "/etc/passwd"}, "dry_run": True},
        # CLI-only: a search's scenes need the split (a local file)
        {"kind": "improve", "params": {"SEARCH_RUN": "01mcc5rm00000000000000001d"}, "dry_run": True},
        {"kind": "improve", "params": {"STEPS": "0"}, "dry_run": True},
        {"kind": "shell", "params": {}, "dry_run": True},
        {"kind": "stage", "stage": "nurec", "params": {}, "dry_run": "yes"},
    ],
)
def test_launch_input_is_checked_before_anything_runs(fake, monkeypatch, req):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    with pytest.raises(ui.BadKey):
        ui.App(fake, operate=True).launch(req)
    assert FakePopen.calls == []


def allocated_run(fake, stage: str = "alpasim", n: int = 401) -> str:
    """Put an allocated run (a status record, no compute) in the fake data lake."""
    rc, rid = repo.run_catalog(), ulid_run(n)
    reg = rc.register_record(
        rid,
        stage=stage,
        job=stage,
        region="us-east-2",
        launcher="bin/run-gpu.sh",
        command=f"launch {stage}",
        backend="ec2",
        wait_min=60,
    )
    fake.s3["lake"].objects[layout.status_key(stage, rid)] = json.dumps(rc.status_new(reg)).encode()
    return rid


def test_a_catalogued_run_row_has_its_params_and_model_for_the_input_column(fake):
    # the stage's model, not the SigLIP helper that the Transfer runner records first. Params: strings only
    rid = ulid_run(219, 0)
    final_record(fake, "transfer", rid, status="failed")
    fake.s3["gpu"].objects[run_key("transfer", rid, "run.json")] = json.dumps(
        {
            "status": "FAILED",
            "params": {"presets": "real2real_rain,real2real_snow", "quality_gate": "1", "bad": 35},
            "models": [
                {"name": "google/siglip-so400m-patch14-384", "source": "hf-main-at-start"},
                {"name": "nvidia/Cosmos-Transfer2.5-2B", "source": "hf-pinned-by-transfer2.5"},
                {"name": "nvidia/Cosmos-Guardrail1"},
            ],
        }
    ).encode()
    (row,) = [r for r in ui.App(fake).runs("transfer") if r["run_id"] == rid]
    assert row["catalogue_final"] and row["status"] == "FAILED"
    assert row["params"] == {"presets": "real2real_rain,real2real_snow", "quality_gate": "1"}
    assert row["model"] == "nvidia/Cosmos-Transfer2.5-2B"


def test_a_catalogued_reader_of_a_copy_is_in_its_source_s_lineage(fake):
    # a NuRec run read a Transfer run's NCore copy (data sync-ncore's datasets/)
    tid, nid = ulid_run(231, -2), ulid_run(232, -1)
    fake.s3["gpu"].objects[run_key("transfer", tid, "run.json")] = json.dumps({"status": "SUCCEEDED"}).encode()
    final_record(fake, "nurec", nid)
    seq = f"s3://gpu-bucket/datasets/ncore/seq1/{tid}/sequence/"
    fake.s3["gpu"].objects[run_key("nurec", nid, "run.json")] = json.dumps(
        {"status": "SUCCEEDED", "inputs": [{"uri": seq, "name": "ncore"}]}
    ).encode()
    readers = {(c["dir"], c["run_id"]): c for c in ui.App(fake).children("transfer", tid)}
    assert readers[("nurec", nid)]["via"]


def test_an_allocated_run_is_cancelled_from_its_run_page_after_its_plan(fake, monkeypatch):
    # an allocated run only: a running run's compute is cancelled from a terminal
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    rid = allocated_run(fake)
    req = {"dir": "alpasim", "id": rid, "dry_run": True}
    app = ui.App(fake, operate=True)
    for refused, x in (
        (ui.App(fake), req),
        (app, {"dir": "nurec", "id": R_SFN, "dry_run": True}),
        (app, {**req, "dry_run": False}),
    ):
        with pytest.raises(ui.Forbidden):
            refused.run_cancel(x)
    assert FakePopen.calls == []
    for dry in (True, False):
        app.run_cancel({**req, "dry_run": dry})
        wait_done(app)
    plan, start = FakePopen.calls
    assert plan["cmd"] == start["cmd"] == [sys.executable, "-I", "bin/runs_stop.py", "cancel"]
    assert plan["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in start["env"]
    assert (start["env"]["STAGE"], start["env"]["RUN_ID"]) == ("alpasim", rid)


def test_the_flywheel_page_lists_what_waits_for_the_owner_in_states_and_ids_only(fake, tmp_path, monkeypatch):
    """The band and page (lib.flywheel.overview) show no metric value (R-CONF). Then each Flywheel record's pages."""
    assert ui.App(fake).flywheel_view()["setup"] is False  # no [tools.flywheel] spec
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    app = ui.App(fake)
    v = app.flywheel_view()
    assert [(w["kind"], w.get("component") or w.get("mine_run")) for w in v["waiting"]] == [
        ("decide", "simulator"),
        ("review", f"flywheel-mine/{fw['mine']}"),
    ]
    assert v["waiting"][0]["gate"] == f"flywheel-gate/{fw['gate']}" and v["waiting"][1]["undecided"] == 1
    # a gate that waits for a decision: info, nothing broke
    assert {k: x["state"] for k, x in v["loops"].items()} == {"inner": "ok", "outer": "inactive", "meta": "info"}
    assert v["funnel"]["improved"] == {"ran": 1, "passed": 1} and '"gain"' not in json.dumps(v)
    d = app.flywheel_decision(fw["gate"])
    assert (d["verdict"], d["state"], d["approve"], d["reject"], d["override"], d["stale"]) == (
        "GO",
        "candidate",
        True,
        True,
        False,
        False,
    )
    # the Reject note is a stand-in to type over, quoted as one word
    assert " --note '<why>' " in d["commands"]["reject"]
    c = app.flywheel_component("simulator")
    assert {x["state"] for x in c["versions"]} == {"approved", "candidate"} and c["policy"]
    # the policy's metrics and statistics in words, their keys in the ⓘ
    p = next(x for x in c["policy"] if x["metric"] == "collision_at_fault")
    assert p["metric_say"]["text"] == "Collision at fault" and p["metric_say"]["title"].startswith(
        "collision_at_fault: "
    )
    assert p["stat_say"]["title"].startswith(f"{p['stat']}: ")
    r = app.flywheel_review_view(fw["mine"])
    assert [s["training"] for s in r["scenes"]] == [True, False]
    s0 = r["scenes"][0]
    assert len(s0["odd_say"]) == len(s0["odd"]) and all("=" not in t and "_" not in t for t in s0["odd_say"])
    assert len(s0["metric_say"]) == len(s0["metrics"]) and "collision_at_fault" not in s0["metric_say"]
    assert r["review"]["drop"] == [{"key": "clipgt-made-up-b", "reason": "map-problem"}]
    assert r["scenes"][0]["launches"][0]["videos"] == layout.run_prefix("alpasim", fw["launch"]) + "videos/"
    gate = app.run("flywheel-gate", fw["gate"])["results"]
    assert gate["status"] == {"kind": "ok", "word": "GO"} and [i["name"] for i in gate["items"]] == [
        "Collision at fault",
        "Wrong lane",
    ]
    # some launches recorded a warm-up and some did not: both said
    assert gate["warnings"] == [
        "Warm-up on the logged path: baseline 1.7 s; candidate 2 s on some launches, not recorded on others: they "
        "differ, so a delta can come from the warm-up (it sets the first scored step)."
    ]
    # no launch of a side recorded one: not recorded, and why
    none = {"warm_up": {"baseline": [1.7], "candidate": [], "same": None, "missing": ["candidate"]}}
    assert ui.read_flywheel_gate({"gate.json": none}, {})["warnings"] == [
        "Warm-up on the logged path: baseline 1.7 s; candidate not recorded: a wizard-config.yaml of the candidate has "
        "no force_gt_duration_us, so the record does not say which warm-up ran (a delta can come from it)."
    ]
    # a warm_up without its missing list is not read (bin/flywheel.py gate_warm_up)
    no_list = {"warm_up": {"baseline": [1.7], "candidate": [2.0], "same": False}}
    assert not any("Warm-up" in w for w in ui.read_flywheel_gate({"gate.json": no_list}, {})["warnings"])

    # the runs diff in words, never its raw keys (harness, request.ALPAGYM_RUN)
    def said(facts):
        return dict((f[0], f[1]) for f in facts)["Runs diff"]

    def of(d):
        return said(ui.read_flywheel_gate({"gate.json": {"diff": d}}, {})["facts"])

    assert said(gate["facts"]) == "Attributable: one change, the deployed scripts and pins"
    two = {"verdict": "confounded", "changes": ["request.ALPAGYM_RUN", "compute.instance_type"], "line": "confounded"}
    assert of(two) == "Confounded: 2 changes, the ALPAGYM_RUN parameter, the instance type"
    assert of({"verdict": "no change", "line": "no change"}) == "No change"
    # one run without a recorded request: run_diff writes the part alone
    one = {"verdict": "attributable", "changes": ["request"], "line": "attributable"}
    assert of(one) == "Attributable: one change, the recorded request"
    cyc = app.run("flywheel-cycle", fw["cycle"])["results"]
    # in the metric's direction, in points: a fallen collision rate is better, never "+0.1"
    assert cyc["status"]["word"] == "GO" and cyc["blocks"][0]["items"][0]["cells"][1] == "Better by 10 points"
    # a run of the Runs table is no fact too: its role says what it is
    listed = {it["name"] for it in cyc["items"]}
    assert listed and not listed & {f[1] for f in cyc["facts"]}
    assert "selection (failure set)" in {it["cells"][0] for it in cyc["items"]}
    with pytest.raises(ui.NotFound, match="has no gate.json: the gate ended before its verdict"):
        app.flywheel_decision(layout.new_run_id(ms=MS, rnd=60))  # a gate whose batch failed writes none
    gpu, videos = fake.s3["gpu"].objects, r["scenes"][0]["launches"][0]["videos"]
    gpu[videos + "clipgt-made-up-a/0/rollout.mp4"] = b"made up"  # run_alpasim.sh: videos/<scene>/<rollout>/<name>.mp4
    assert app.flywheel_video(videos)["key"] == videos + "clipgt-made-up-a/0/rollout.mp4"
    with pytest.raises(ui.BadKey):
        app.flywheel_video(layout.run_prefix("flywheel-mine", fw["mine"]))
    # failures are a count, never a ✓
    mined = app.run("flywheel-mine", fw["mine"])["results"]
    assert mined["status"] == {"kind": "idle", "word": "2 scenes with a failure"} and mined["review"]
    assert app.run("flywheel-review", fw["review"])["results"]["status"]["word"] == "1 undecided"
    # the marks under the video: the handover, then the event
    fail = {
        "run": "alpasim/x",
        "rollout": 1,
        "video": videos,
        "metric": "collision_at_fault",
        "at_s": 1.4,
        "video_s": 3.1,
        "fired": ["collision_at_fault"],
    }
    monkeypatch.setattr(lib_flywheel, "review_view", lambda *_: {"scenes": [{"rollouts": [fail]}]})
    (f,) = app.flywheel_review_view(fw["mine"])["scenes"][0]["rollouts"]
    assert f["metric_say"] == "Collision at fault" and [(m["kind"], m["at"]) for m in f["marks"]] == [
        ("handover", 1.7),
        ("event", 3.1),
    ]
    assert f["fired_say"] == ["Collision at fault"]  # the Rule that fired wrongly
    # Next in the strip's order: 3 Variants, then 4 Export
    done = {
        "mine_run": f"flywheel-mine/{fw['mine']}",
        "kept": [{"key": "a"}],
        "dropped": [{"key": "b", "reason": "map-problem"}],
        "undecided": [],
        "held_out": ["b", "c"],
        "complete": True,
    }
    res = ui.read_flywheel_review({"review.json": done}, {"prefix": layout.run_prefix("flywheel-review", fw["review"])})
    assert [(i["name"], i["status"]["word"], i["cells"]) for i in res["items"]] == [
        ("a", "Keep", [""]),
        ("b", "Drop", ["Map problem"]),
        ("c", "Held out", ["In the validation or gold set"]),
    ]
    assert [b["title"] for b in res["blocks"]] == [
        "Variants of the kept failures (optional)",
        "Export for a trainer of your own (optional)",
    ]
    assert res["blocks"][0]["commands"][0].startswith(f"{repo.cli_name()} flywheel generate --review flywheel-review/")

    def put(stage: str, rid: str, name: str, doc: dict) -> None:
        gpu[layout.run_prefix(stage, rid) + name] = json.dumps(doc).encode()

    put(
        "flywheel-candidate",
        fw["candidate"],
        "candidate.json",
        {
            "component": "simulator",
            "version_key": fw["version"],
            "state": "candidate",
            "live_version_key": fw["live"],
            "overrides": {"ALPASIM_REF": "made-up"},
            "git_sha": "a" * 40,
        },
    )
    cand = app.run("flywheel-candidate", fw["candidate"])
    # undecided is no pass
    assert cand["results"]["status"] == {"kind": "idle", "word": "Candidate, not decided"}
    assert f"flywheel-candidate/{fw['candidate']}" in json.dumps(cand)
    assert f"flywheel gate --candidate flywheel-candidate/{fw['candidate']} simulator" in json.dumps(cand["results"])
    # pins that no run can override (the NuRec images: a deploy changes them): no Next
    nre = layout.new_run_id(ms=MS, rnd=62)
    put(
        "flywheel-candidate",
        nre,
        "candidate.json",
        {
            "component": "reconstructor",
            "version_key": "e" * 64,
            "state": "candidate",
            "overrides": {"NUREC_SRC_REF": "e" * 40},
        },
    )
    got = app.run("flywheel-candidate", nre)["results"]
    assert not got.get("blocks") and "--harness" not in json.dumps(got)
    # the improve loop's verdict: its gain per criterion
    loop = layout.new_run_id(ms=MS, rnd=64)
    c = json.loads(gpu[layout.run_prefix("flywheel-cycle", fw["cycle"]) + "cycle.json"])
    put(
        "flywheel-cycle",
        loop,
        "cycle.json",
        {
            **c,
            "cycle_id": loop,
            "evaluation": {
                "batches": [],
                "runs": [],
                "gates": [],
                "verdict": "NO-GO",
                "improve": {"run": f"improve/{loop}", "overall": "FAIL"},
            },
            "gain": {
                "held": {
                    "metric": "collision_at_fault",
                    "scope": "heldout",
                    "baseline": 1 / 6,
                    "candidate": 0.3,
                    "delta": -0.1,
                    "n": 12,
                    "state": "FAIL",
                }
            },
        },
    )
    blk = app.run("flywheel-cycle", loop)["results"]["blocks"][0]
    assert blk["title"] == "Against the declared criteria" and blk["items"][0]["cells"][1] == "Worse by 0.1"
    assert blk["items"][0]["cells"][2:] == ["0.1667", "0.3"]  # 4 significant digits, as the other rates
    # all scenes held out: nothing to review
    held = layout.new_run_id(ms=MS, rnd=63)
    doc = json.loads(gpu[layout.run_prefix("flywheel-mine", fw["mine"]) + "failures.json"])
    put("flywheel-mine", held, "failures.json", {**doc, "scenes": [s for s in doc["scenes"] if s["training"] is False]})
    held_res = app.run("flywheel-mine", held)["results"]
    assert held_res["status"] == {"kind": "idle", "word": "1 scene with a failure, all held out"}
    assert not held_res.get("review")
    imp = layout.new_run_id(ms=MS, rnd=61)
    crit = lambda name, scope, status: {
        "name": name,
        "metric": "collision_at_fault",
        "scope": scope,  # noqa: E731
        "target": {"max": 0.5},
        "status": status,
    }
    put(
        "improve",
        imp,
        "verdict.json",
        {
            "kind": "verdict",
            "overall": "PENDING",
            "criteria": [crit("train", "train", "PASS"), crit("held", "heldout", "PENDING")],
        },
    )
    put(
        "improve",
        imp,
        "heldout.json",
        {"kind": "heldout", "overall": "FAIL", "criteria": [crit("held", "heldout", "FAIL")]},
    )
    verdict = app.run("improve", imp)["results"]
    # a verdict of a loop that ran, not a failure
    assert verdict["status"] == {"kind": "negative", "word": "Did not pass"}
    assert [(i["name"], i["status"]["word"]) for i in verdict["items"]] == [("train", "Pass"), ("held", "Did not pass")]


# js/flywheel.js: what a gate says (gateSays, gatePill), with dom.js's plural
FLYWHEEL_WORDS_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const t = new Function("dom", `const {plural} = dom; const mask = (x) => x; const status = (k, w) => [k, w];
const verdictPill = (v) => ["verdict", v];
${cut("const gradedWords", "// Waiting for you: the home attention grid")}
return {gateSays, gatePill};`)(dom);
const d = JSON.parse(fs.readFileSync(0, "utf8"));
const g = d.waiting.find((w) => w.kind === "decide");
console.log(JSON.stringify({says: t.gateSays(g), pill: t.gatePill(g), plain: t.gatePill({verdict: "GO", warnings: []})}));
"""

# js/flywheel.js bandLoops, bandMark and renderBand on a stand-in page, from /api/flywheel. Status is [kind, word]
BAND_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
class El {
  constructor(tag, a = {}, kids = []) {
    this.tag = tag; this.attrs = {}; this.dataset = {}; this.on = {}; this.hidden = false;
    for (const [k, v] of Object.entries(a || {})) if (v !== null && v !== undefined) this.attrs[k] = v;
    this.kids = kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== "");
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(k, f) { this.on[k] = f; }
  replaceChildren(...xs) { this.kids = xs; }
  get firstChild() { return this.kids[0] || null; }
  get text() { return (this.attrs.text || "") + this.kids.map((k) => (k instanceof El ? k.text : String(k))).join(""); }
  all() { return this.kids.flatMap((k) => (k instanceof El ? [k, ...k.all()] : [])); }
}
const h = (tag, a, ...kids) => new El(tag, a, kids);
const els = {"fw-toggle": h("button"), "fw-body": h("div"), "fw-info": h("span"), "fw-mark": h("span")};
const win = {};
globalThis.window = {addEventListener: (k, f) => { win[k] = f; }};
globalThis.location = {hash: "#/"};
let D = null;
const t = new Function("dom", "h", "$", "loadFlywheel", `const {plural, enc, cap} = dom; const mask = (x) => x;
const maskErr = mask, sentence = mask, code = mask; const status = (k, w) => [k, w];
const verdictPill = (v) => ["verdict", v]; const ago = () => "1 h ago";
const link = (href, text) => h("a", {href, text}); const note = (k, x) => h("p", {class: k}, x);
const settingCode = (x) => h("code", {text: x}); const infoButton = (label) => h("span", {class: "info", "aria-label": label});
const runHref = (b, dir, id) => "#/run/" + b + "/" + dir + "/" + id; const key12 = (k) => String(k || "").slice(0, 12);
${cut("const VERDICT = ", "const verdictPill")}
${cut("// The loops of the band in plain words", "// --- #/flywheel ---")}
${cut("const gradedWords", "// A held-out scene's line")}
${cut("// A gated version's way on from its verdict", "// Waiting for you: the home attention grid")}
return {bandLoops, bandMark, renderBand};`)(dom, h, (id) => els[id], async () => D);
const {view, more} = JSON.parse(fs.readFileSync(0, "utf8"));
const toggle = els["fw-toggle"], body = els["fw-body"];
const state = () => [toggle.attrs["aria-expanded"], body.hidden];
D = view;
await t.renderBand();
const closed = state();
toggle.on.click();
const opened = state(), drawn = body.firstChild;
await t.renderBand();
const kept = [...state(), body.firstChild === drawn];
const words = body.text, lamp = els["fw-mark"].kids;
location.hash = "#/step/qc";
win.hashchange();
const moved = state();
location.hash = "#/flywheel";
await t.renderBand();
const links = body.all().filter((e) => e.tag === "a").map((a) => [a.attrs.href, a.text]);
const marks = [view, {...view, waiting: []}, {error: "a rule"}, {setup: false}].map((x) => t.bandMark(x));
console.log(JSON.stringify({loops: t.bandLoops(view), more: more.map((d) => t.bandLoops({...view, ...d})),
  closed, opened, kept, moved, words, links, lamp, marks,
  info: els["fw-info"].firstChild && els["fw-info"].firstChild.attrs["aria-label"]}));
"""


def _band(tmp_path, view, *more):
    """BAND_JS on a view of /api/flywheel. more: views whose keys replace the view's."""
    script = tmp_path / "band.mjs"
    script.write_text(BAND_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "flywheel.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps({"view": view, "more": list(more)}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_a_live_version_that_is_not_approved_says_its_way_on():
    nxt = lib_flywheel.drift_next
    deploy = f"{CLI} infra deploy {lib_flywheel.DEPLOY}"
    assert nxt({"why": "pins.env holds no pin of it", "state": None})["cmd"].startswith(deploy)
    assert nxt({"why": "no record", "state": None})["cmd"].startswith(f"{CLI} flywheel registry init")
    # with records, init would approve the ungated live version with no evidence: gate it instead
    gated = {"why": "live version is not in the registry", "state": None, "versions": {"approved": 1}}
    assert nxt(gated)["cmd"] is None and "Gate the live version" in nxt(gated)["say"]
    assert nxt({"why": "not approved", "state": "candidate"})["cmd"] is None
    assert nxt({"why": "not approved", "state": "rejected"})["cmd"].startswith(deploy)


def test_a_gate_with_warnings_says_them_with_the_caution_lamp_and_the_band_says_what_waits_by_kind(
    fake, tmp_path, monkeypatch
):
    # Every place says the same few words (gateSays, gateWord), never a plain GO
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    app = ui.App(fake)
    v = app.flywheel_view()
    (wait,) = [w for w in v["waiting"] if w["kind"] == "decide"]
    assert (wait["verdict"], wait["warnings"], wait["checks"]) == (
        "GO",
        ["the warm-ups differ"],
        ["Wrong lane has too few pairs (8 of 10)"],
    )
    # the gate ran against the live version, so its evidence is not stale
    gate_ref = f"--evidence flywheel-gate/{fw['gate']} "
    assert wait["commands"]["approve"].startswith(f"{CLI} flywheel registry approve {gate_ref}simulator ")
    reject = wait["commands"]["reject"]
    assert reject.startswith(f"{CLI} flywheel registry reject {gate_ref}") and "--note" in reject
    assert wait["stale"] is False
    (gate,) = [g for g in app.flywheel_component("simulator")["gates"] if g["run_id"] == fw["gate"]]
    assert gate["warnings"] == ["the warm-ups differ"] and '"values"' not in json.dumps(v)
    says = "GO, 1 warning: the warm-ups differ; Wrong lane has too few pairs (8 of 10)"
    (row,) = [r for r in app.runs("flywheel-gate") if r["run_id"] == fw["gate"]]
    one = "GO, 1 warning, 1 metric with too few pairs"  # the warning's words would pass the list's 60 characters
    assert (row["result"]["kind"], row["result"]["word"]) == ("caution", one)
    # the row's title names what the word counts
    assert row["result"]["title"] == "the warm-ups differ; Wrong lane has too few pairs (8 of 10)"
    # Results says the warning's sentence once
    res = app.run("flywheel-gate", fw["gate"])["results"]
    assert res["headline"] == one and len(res["warnings"]) == 1
    wrong = next(x for x in res["items"] if x["name"] == "Wrong lane")
    assert wrong["status"]["word"] == "Few pairs · 8 of 10" and wrong["hint"].startswith("wrong_lane: ")
    # never a bare GO: too few pairs is no verdict
    checks_only = {"verdict": "GO", "metrics": [{"metric": "wrong_lane", "state": "INSUFFICIENT_EVIDENCE"}]}
    assert ui.read_flywheel_gate({"gate.json": checks_only}, {})["headline"] == "GO, 1 metric with too few pairs"
    both = {"verdict": "NO-GO", "metrics": [{"metric": "offroad", "state": "FAIL"}, *checks_only["metrics"]]}
    assert (
        ui.read_flywheel_gate({"gate.json": both}, {})["headline"]
        == "NO-GO, 1 metric did not pass, 1 with too few pairs"
    )
    err = {"verdict": "GO", "metrics": [{"metric": "offroad", "state": "ERROR"}]}
    assert ui.read_flywheel_gate({"gate.json": err}, {})["headline"] == "GO, 1 metric with an error"
    assert res["panel"]["title"] == "Gate facts" and "Library" in {k for k, *_ in res["panel"]["facts"]}
    assert not {"Library", "Metric contract"} & {k for k, *_ in res["facts"]} and res["about"][0].startswith(
        "Baseline → candidate"
    )
    assert not any("owner's" in n for n in res["notes"])  # the Decision panel's --operate note says it
    # no warning: the verdict as it is
    plain = {"component": "simulator", "version_key": "a" * 64, "verdict": "GO"}
    assert (ui.line_flywheel_gate(plain)["kind"], ui.line_flywheel_gate(plain)["word"]) == ("ok", "GO")
    confounded = {**plain, "state": "confounded", "verdict": "NO-GO"}
    assert ui.line_flywheel_gate(confounded)["word"] == "NO-GO, 1 warning (another component changed too)"
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    script = tmp_path / "words.mjs"
    script.write_text(FLYWHEEL_WORDS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "flywheel.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(v),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {
        "says": says,
        "pill": ["caution", "GO, 1 warning, 1 metric with too few pairs"],  # the page head's words
        "plain": ["verdict", "GO"],
    }
    # each loop says what waits in it, never one count in the head
    (review,) = [w for w in v["waiting"] if w["kind"] == "review"]
    inner, _, meta = _band(tmp_path, v)["loops"]
    assert inner["act"] == [f"#/flywheel/review/{review['mine_run'].split('/')[1]}", "Review 1 failure set", None]
    assert meta["lit"] == ["caution", f"Simulator gate: {one}"]
    assert meta["act"] == [f"#/run/gpu/flywheel-gate/{fw['gate']}", "Open gate to approve", None]


# js/flywheel.js gateHead: the first line of a gate's Decision panel
FLYWHEEL_SAYS_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const t = new Function("dom", `const {plural, countWord, cap} = dom; const mask = (x) => x; const status = (k, w) => [k, w];
const h = (tag, a) => (a.class ? a.class + ":" : "") + a.text; const code = (x) => "<" + x + ">";
const settingCode = (x) => "setting:" + x;
const key12 = (k) => String(k || "").slice(0, 12); const verdictPill = (v) => ["verdict", v];
${cut("const gradedWords", "// Waiting for you: the home attention grid")}
return {gateHead};`)(dom);
const {decision} = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify({head: t.gateHead(decision).join("")}));
"""


def test_the_flywheel_view_reads_each_record_and_run_file_once_for_each_write(fake, tmp_path, monkeypatch):
    """Every page polls the view. Only a record written again is read again, also past every TTL."""
    from pipeline_cli.lib import store as store_mod  # noqa: PLC0415

    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    clock = [1000.0]
    monkeypatch.setattr(store_mod, "time", type("Clock", (), {"monotonic": staticmethod(lambda: clock[0])}))
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    monkeypatch.setattr(s3, "get_object", lambda **kw: got.append(kw["Key"]) or real(**kw))
    files = lambda: [k for k in got if k.startswith(("registry/", "runs/stage=flywheel-"))]  # noqa: E731
    app = ui.App(fake, stale=0)
    app.flywheel_view()
    assert files() and lib_flywheel.FW.PINS_ENV_KEY in got
    clock[0] += 30  # within RARE_TTL: the view and the deployed pins.env are kept
    got.clear()
    app.flywheel_view()
    assert not files() and lib_flywheel.FW.PINS_ENV_KEY not in got
    with store_mod.fresh_reads():  # a decision's plan and start read the deployed pins from S3
        lib_flywheel.deployed(app)
    assert got.count(lib_flywheel.FW.PINS_ENV_KEY) == 1
    clock[0] += 7200  # past every TTL
    got.clear()
    app.flywheel_view()
    assert not files() and lib_flywheel.FW.PINS_ENV_KEY in got
    key = layout.registry_key("simulator", fw["version"])
    s3.objects[key] = json.dumps(json.loads(s3.objects[key]), indent=1).encode()  # written again: another ETag
    clock[0] += 7200
    got.clear()
    app.flywheel_view()
    assert files() == [key]
    # a second GPU region: one Reader of the registry's home region keeps its reads
    monkeypatch.setattr(lib_flywheel.FW, "home_region", lambda region: "us-west-2")
    monkeypatch.setattr(lib_flywheel.core_aws, "session", lambda env: fake)
    assert lib_flywheel.home(app) is lib_flywheel.home(app) is not app


def test_the_flywheel_band_is_kept_while_nothing_runs_and_read_again_when_a_launch_ends(fake, tmp_path, monkeypatch):
    # a rebuild lists the runs anew. A launch that ends drops the band, so that the next band shows its write
    from pipeline_cli.lib import store as store_mod  # noqa: PLC0415
    from pipeline_cli.ui import app_flywheel  # noqa: PLC0415

    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    clock = [1000.0]
    for mod in (store_mod, app_flywheel):
        monkeypatch.setattr(mod, "time", type("Clock", (), {"monotonic": staticmethod(lambda: clock[0])}))
    s3, calls = fake.s3["gpu"], []
    for name in ("get_object", "list_objects_v2"):
        real = getattr(s3, name)
        monkeypatch.setattr(s3, name, lambda real=real, **kw: calls.append(kw.get("Key") or kw["Prefix"]) or real(**kw))
    gate = layout.run_prefix("flywheel-gate", fw["gate"])

    def new_gate(n: int) -> None:  # a gate run from a terminal or a job: a copy of the fixture's
        rid = layout.new_run_id(ms=MS + n * 1000, rnd=90 + n)
        for name in ("run.json", "gate.json"):
            s3.objects[layout.run_prefix("flywheel-gate", rid) + name] = s3.objects[gate + name]

    def shows(n: int, inner: str | None = None) -> bool:  # once the background read that rebuilds the band is done
        for _ in range(250):
            v = app.flywheel_view()
            if len(v["gates"]) == n and inner in (None, v["loops"]["inner"].get("state")):
                return True
            time.sleep(0.02)
        return False

    writes = []

    class Popen:
        def __init__(self, cmd, **kw):
            self.pid, self.stdout = 999999, iter(())

        def wait(self):
            for write in writes:
                write()
            writes.clear()
            return 0

    monkeypatch.setattr(subprocess, "Popen", Popen)
    app = ui.App(fake)
    assert len(app.flywheel_view()["gates"]) == 1
    new_gate(1)
    clock[0] += store_mod.RARE_TTL - 1  # nine redraws of the line later
    calls.clear()
    assert len(app.flywheel_view()["gates"]) == 1
    assert not [c for c in calls if c.startswith(("registry/", "runs/stage=flywheel-"))]
    clock[0] += 2
    assert shows(2)
    # a loop from a terminal: the band is kept 20 s while it runs, RARE_TTL after it
    idle = lib_flywheel.running_now
    loop = {"name": "made-up", "arn": LOOP_SM.replace(":stateMachine:", ":execution:") + ":made-up", "started": None}
    monkeypatch.setattr(lib_flywheel, "running_now", lambda reader: {**idle(reader), "improve": [loop]})
    new_gate(2)
    clock[0] += 21
    assert shows(3, "running")
    monkeypatch.setattr(lib_flywheel, "running_now", idle)
    clock[0] += 1
    assert shows(3, "ok")
    new_gate(3)
    clock[0] += 21
    assert shows(4)
    # a decision from the UI: its plan writes nothing, its start writes the record
    key = layout.registry_key("simulator", fw["version"])
    rec = json.loads(s3.objects[key])
    evidence = [{"run": f"flywheel-gate/{fw['gate']}", "verdict": "GO"}]
    decided = lib_flywheel.FW.decide(rec, "rejected", evidence=evidence, at="2026-10-30T09:00:00Z", note="made up")
    for dry_run in (True, False):
        if not dry_run:
            writes.append(lambda: s3.objects.__setitem__(key, json.dumps(decided).encode()))
        app.launches.start(["true"], {}, app.aws.env, label="x", dry_run=dry_run)
        wait_done(app)
        clock[0] += 1
        assert app.flywheel_view()["states"].get("rejected") == (None if dry_run else 1)


def test_the_flywheel_says_a_gate_s_warnings_wherever_it_names_its_verdict(fake, tmp_path, monkeypatch):
    # the Decision panel's first line is its next step: the head names the upgrade, Outcome the verdict
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    app = ui.App(fake)
    d = app.flywheel_decision(fw["gate"])
    assert (d["warnings"], d["checks"]) == (["the warm-ups differ"], ["Wrong lane has too few pairs (8 of 10)"])
    script = tmp_path / "says.mjs"
    script.write_text(FLYWHEEL_SAYS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "flywheel.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps({"decision": d}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    says = "GO, 1 warning, 1 metric with too few pairs"
    assert json.loads(r.stdout) == {"head": "Approve it."}
    meta = _band(tmp_path, app.flywheel_view())["loops"][2]
    assert (meta["title"], meta["lit"], meta["act"][1:]) == (
        "Upgrade a tool",
        ["caution", f"Simulator gate: {says}"],
        ["Open gate to approve", None],
    )


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_flywheel_band_names_each_loop_with_one_state_and_the_one_thing_to_do(fake, tmp_path, monkeypatch):
    # a redraw keeps the band's body, so the focus stays. The open band has no Open flywheel link (☰ has the page)
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    v = ui.App(fake).flywheel_view()
    (gate,) = [w for w in v["waiting"] if w["kind"] == "decide"]
    no_go_lamp = lib_flywheel.VERDICT_LAMP["NO-GO"]
    no_go = {"inner": {"state": no_go_lamp, "word": "NO-GO", "cycle": "c1", "at": "2026-10-30T10:00:00Z", "cycles": 1}}
    more = [
        {"loops": {**v["loops"], **no_go}, "waiting": [{**gate, "verdict": "NO-GO"}]},
        {"waiting": [{**gate, "stale": True}]},
        {"waiting": [{**gate, "state": "confounded", "verdict": "GO"}]},
        {"waiting": [gate, {"kind": "drift", "component": "reconstructor"}]},
        {"waiting": [{"kind": "drift", "component": "reconstructor", "why": "not approved"}]},
        {"loops": {**v["loops"], "meta": {"state": "idle", "word": "No cycles yet", "ungated": 2}}, "waiting": []},
    ]
    got = _band(tmp_path, v, *more)
    assert [(x["k"], x["title"], x["short"]) for x in got["loops"]] == [
        ("inner", "Improve the driver", "Inner"),
        ("outer", "Scheduled reruns", "Outer"),
        ("meta", "Upgrade a tool", "Meta"),
    ]
    inner, outer, meta = got["loops"]
    assert inner["lit"] == [v["loops"]["inner"]["state"], f"Last cycle: {v['loops']['inner']['word']}"]
    assert inner["cycle"] == f"#/flywheel/cycle/{v['loops']['inner']['cycle']}"
    assert (outer["lit"], outer["gate"], outer["act"]) == (
        ["inactive", "Off"],
        "[tools.flywheel] schedule = true",
        None,
    )
    says = "1 warning, 1 metric with too few pairs"
    assert (meta["lit"], meta["cycle"]) == (["caution", f"Simulator gate: GO, {says}"], None)
    acts = [[x["act"] and x["act"][:2] for x in loops] for loops in got["more"]]
    gate_at = f"#/run/gpu/flywheel-gate/{fw['gate']}"
    assert acts[0][2] == [gate_at, "Open gate to reject"]
    assert got["more"][0][0]["lit"] == [no_go_lamp, "Last cycle: NO-GO"]
    assert got["more"][0][2]["lit"] == [no_go_lamp, f"Simulator gate: NO-GO, {says}"]
    assert got["more"][0][0]["cycle"] == "#/flywheel/cycle/c1"
    assert [a[2] for a in acts[1:]] == [
        [gate_at, "Open gate"],
        [gate_at, "Open gate to reject"],
        ["#/flywheel", "Decide on 2 versions"],
        ["#/flywheel/component/reconstructor", "Open reconstructor"],
        ["#/flywheel", "Gate 2 candidates"],
    ]
    assert [got["more"][n][2]["lit"] for n in (1, 2, 3, 4)] == [
        ["caution", "Simulator gate: evidence out of date"],
        ["caution", "Simulator gate: confounded"],
        ["info", "Waits for you"],
        ["info", "Waits for you"],
    ]
    assert all(a[0] is None for a in acts[1:]) and got["more"][-1][2]["lit"] == ["idle", "No cycles yet"]
    # closed, opened, kept by a redraw, closed by another page
    assert (got["closed"], got["opened"], got["kept"], got["moved"]) == (
        ["false", True],
        ["true", False],
        ["true", False, True],
        ["false", True],
    )
    assert "schedule = true" not in got["words"] and "Review 1 failure set" in got["words"]
    assert "Open flywheel" not in got["words"]
    assert got["info"] == "About the flywheel"
    # what waits takes (i): nothing is broken
    assert got["lamp"] == [["info", "Waits for you"]]
    assert got["marks"] == [["info", "Waits for you"], None, ["caution", "Spec breaks a rule"], None]
    assert "#/flywheel" not in [href for href, _ in got["links"]]


def test_a_pin_upgrade_is_named_by_its_tool_and_both_versions_wherever_the_flywheel_names_it(
    fake, tmp_path, monkeypatch
):
    # The registry holds no pin values: candidate.json names the values of both versions
    from stacks import pins as stack_pins  # noqa: PLC0415

    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    comp = lib_flywheel.SPEC.component(lib_flywheel.SPEC.load(fw["spec"], stack_pins), "simulator")
    old = lib_flywheel.SPEC.pin_values(comp, lib_flywheel.FW.pins_env(stack_pins.env_file()))["pins"]
    new = {**old, "ALPASIM_REF": "9b" * 20}
    fake.s3["gpu"].objects[layout.run_prefix("flywheel-candidate", fw["candidate"]) + "candidate.json"] = json.dumps(
        {
            "component": "simulator",
            "version_key": fw["version"],
            "live_version_key": fw["live"],
            "overrides": new,
            "live": old,
        }
    ).encode()
    tag = next(r for r in stack_pins.records() if r.name == "ALPASIM_REF").meta["tag"]
    words = f"AlpaSim {tag} → {'9b' * 6}"
    app = ui.App(fake)
    up = app.flywheel_decision(fw["gate"])["upgrade"]
    assert (up["text"], up["href"], up["changed"]) == (words, "#/flywheel/component/simulator", ["ALPASIM_REF"])
    assert app.run("flywheel-gate", fw["gate"])["upgrade"]["text"] == words
    view = app.flywheel_view()
    assert next(g for g in view["gates"] if g["run"] == f"flywheel-gate/{fw['gate']}")["upgrade"]["text"] == words
    assert next(w for w in view["waiting"] if w["kind"] == "decide")["upgrade"]["text"] == words
    assert next(c for c in view["components"] if c["component"] == "simulator")["named"]["text"] == f"AlpaSim {tag}"
    c = app.flywheel_component("simulator")
    assert c["tool"]["name"] == "AlpaSim"
    assert {v["version"]: v["named"]["text"] for v in c["versions"]} == {
        fw["live"]: f"AlpaSim {tag}",
        fw["version"]: f"AlpaSim at {'9b' * 6}",
    }
    # a model pin names its exact checkpoint, its variant too (nvidia/Cosmos-Embed1-448p)
    sel = next(c for c in view["components"] if c["component"] == "selector")["named"]["text"]
    assert sel.startswith("Cosmos Embed (Embed1 448p) at ")
    # the head names the upgrade and its version key, the Results neither
    page = app.run("flywheel-gate", fw["gate"])
    assert page["upgrade"]["version"] == fw["version"]
    assert not {"Component", "Version"} & {f[0] for f in page["results"]["facts"]}
    # stale evidence (the live version changed since the gate ran): the plan of the gate again
    gk = layout.run_prefix("flywheel-gate", fw["gate"]) + "gate.json"
    doc = json.loads(fake.s3["gpu"].objects[gk])
    fake.s3["gpu"].objects[gk] = json.dumps({**doc, "live_version_key": "e" * 64}).encode()
    again = ui.App(fake)
    want = shlex.split(again.flywheel_decision(fw["gate"])["commands"]["gate"])
    assert want[: len(cli("flywheel", "gate"))] == cli("flywheel", "gate")
    assert f"flywheel-candidate/{fw['candidate']}" in want and "simulator" in want
    row = next(w for w in again.flywheel_view()["waiting"] if w["kind"] == "decide")
    assert row["stale"] and shlex.split(row["commands"]["gate"]) == want


def _turn_view():
    """A made-up overview for lib.flywheel.turn_steps: M2 waits for its review, the older M1 has a complete review and a
    NO-GO cycle, and a simulator candidate has a GO gate with a warning."""
    rid = {k: ulid_run(500 + n) for n, k in enumerate(("m1", "m2", "r1", "c1", "t1", "b1", "b3", "g1", "k1", "b2"))}
    at, ver = "2026-10-30T10:00:00Z", "c" * 64
    mine = lambda m, rv: {
        "run": f"flywheel-mine/{rid[m]}",
        "run_id": rid[m],
        "scenes": 2,
        "candidates": 1,
        "review": rv,
        "at": at,
    }  # noqa: E731
    review = {
        "run": f"flywheel-review/{rid['r1']}",
        "complete": True,
        "kept": 1,
        "dropped": 0,
        "undecided": 0,
        "at": at,
    }
    d = {
        "waiting": [
            {
                "kind": "decide",
                "component": "simulator",
                "version": ver,
                "gate": f"flywheel-gate/{rid['g1']}",
                "at": at,
            },
            {"kind": "review", "mine_run": f"flywheel-mine/{rid['m2']}", "undecided": 1, "at": at},
        ],
        "mine_runs": [mine("m2", None), mine("m1", review)],
        "cycles": [
            {
                "cycle": rid["c1"],
                "loop": "inner",
                "verdict": "NO-GO",
                "stages": {"mined": True, "selected": True, "generated": None, "trained": False, "improved": False},
                "refs": {
                    "failure_set": f"flywheel-mine/{rid['m1']}",
                    "training": f"alpagym/{rid['t1']}",
                    "evaluation": f"alpasim-batch/{rid['b1']}",
                },
                "at": at,
            }
        ],
        "generate_runs": [],
        "gates": [
            {
                "run": f"flywheel-gate/{rid['g1']}",
                "component": "simulator",
                "version": ver,
                "verdict": "GO",
                "warnings": ["the warm-ups differ"],
                "checks": [],
                "candidate": f"flywheel-candidate/{rid['k1']}",
                "batch": f"alpasim-batch/{rid['b2']}",
                "at": at,
            }
        ],
        "components": [
            {"component": "simulator", "role": "simulator", "artefact": None, "live": "a" * 64},
            {"component": "policy", "role": "policy", "artefact": "alpagym_run", "live": None},
        ],
        "loops": {"outer": {"state": "inactive", "word": "Off"}},
    }
    recs = [
        {
            "component": "simulator",
            "version_key": ver,
            "state": "candidate",
            "events": [{"at": at, "evidence": [{"run": f"flywheel-candidate/{rid['k1']}"}]}],
        }
    ]
    running = {
        "improve": [],
        "outer": [],
        "library": [],
        "transfer": [],
        "batches": [{"run": f"alpasim-batch/{rid['b3']}"}],
    }
    return d, recs, running, rid


def test_each_step_of_a_turn_says_what_its_records_give_and_links_only_what_they_name():
    # The current turn is the newest that waits. A step without a record is Not started, never a negative. Next plans
    # need a complete review with a kept scene
    d, recs, running, rid = _turn_view()
    got = lib_flywheel.turn_steps(d, recs, [], running)
    say = lambda steps: {s["key"]: (s["state"], s["word"]) for s in steps}  # noqa: E731
    cur, (old,) = got["steps"]["inner"], got["turns"]["inner"]
    assert say(cur) == {
        "mine": ("done", "Done"),
        "review": ("waits", "Waits for you"),
        "variants": ("optional", "Optional"),
        "export": ("optional", "Optional"),
        "train": ("todo", "Not started"),
        "test": ("todo", "Not started"),
        "decide": ("todo", "Not started"),
        "registry": ("todo", "Not started"),
        "cycle": ("todo", "Not started"),
    }
    by = {s["key"]: s for s in cur}
    assert by["review"]["href"] == f"#/flywheel/review/{rid['m2']}" and by["review"]["sub"] == "1 undecided scene"
    assert "href" not in by["test"] and [x["name"] for x in got["steps"]["running"]] == ["Library batch"]
    assert got["steps"]["running"][0]["href"] == f"#/run/gpu/alpasim-batch/{rid['b3']}"
    assert not any(s.get("plan") or (s.get("href") and s["state"] == "todo") for s in cur)
    assert [(s["n"], s["optional"]) for s in cur][2:4] == [(3, True), (4, True)]
    assert {k: say(old)[k] for k in ("review", "train", "test", "decide", "cycle")} == {
        "review": ("done", "Complete"),
        "train": ("failed", "Failed"),
        # a gate that said no, not a failed job
        "test": ("negative", "NO-GO"),
        "decide": ("todo", "Not decided"),
        "cycle": ("negative", "NO-GO"),
    }
    plans = {s["key"]: s["plan"] for s in old if s.get("plan")}
    assert set(plans) == {"variants", "export"} and "--yes" not in json.dumps(got)
    # a GO cycle closed with no training and a scene undecided: nothing waits in its turn
    d2 = json.loads(json.dumps(d))
    d2["cycles"][0].update(verdict="GO")
    del d2["cycles"][0]["refs"]["training"]
    d2["waiting"].append(
        {"kind": "review", "mine_run": f"flywheel-mine/{rid['m1']}", "undecided": 1, "at": d2["waiting"][0]["at"]}
    )
    (closed,) = lib_flywheel.turn_steps(d2, recs, [], running)["turns"]["inner"]
    assert {k: say(closed)[k] for k in ("review", "train", "decide", "registry")} == {
        "review": ("optional", "Closed with 1 undecided"),
        "train": ("todo", "Not run"),
        "decide": ("optional", "Nothing to approve"),
        "registry": ("optional", "Nothing to approve"),
    }
    assert f"flywheel export policy --review flywheel-review/{rid['r1']}" in plans["export"]
    meta = {s["key"]: s for s in got["steps"]["meta"]}
    assert (meta["gate"]["state"], meta["gate"]["word"]) == ("caution", "GO, 1 warning")
    assert (meta["decide"]["state"], meta["decide"]["jump"]) == ("waits", "run-decision")
    assert meta["decide"]["href"] == meta["gate"]["href"] == f"#/run/gpu/flywheel-gate/{rid['g1']}"
    assert meta["candidate"]["ref"] == f"flywheel-candidate/{rid['k1']}" and meta["deploy"]["word"] == "After approval"
    # no record before a later step's record: a gap (the page reads the newest runs)
    gap = lib_flywheel._number(
        [
            {"state": "done", "word": "Done"},
            {"state": "todo", "word": "Not recorded"},
            {"state": "failed", "word": "NO-GO"},
        ],
        (("a", "A"), ("b", "B"), ("c", "C")),
    )
    assert gap[1]["word"] == "Not recorded"
    # no turn's record names the running batch: it stays the rail's head
    d["mine_runs"] = d["mine_runs"][1:]
    assert lib_flywheel.turn_steps(d, recs, None, running)["steps"]["running"][0]["name"] == "Library batch"
    assert {s["key"]: s["word"] for s in lib_flywheel.turn_steps(d, recs, None, running)["steps"]["inner"]}[
        "export"
    ] == "Not read"
    # approved: Decide opens the component's Versions. The deploy is due (a plan), then live
    d["waiting"] = d["waiting"][1:]
    recs[0] = {**recs[0], "state": "approved"}
    meta = {s["key"]: s for s in lib_flywheel.turn_steps(d, recs, [], running)["steps"]["meta"]}
    assert (meta["decide"]["state"], meta["decide"]["jump"]) == ("done", "fw-versions")
    assert meta["deploy"]["word"] == "Deploy due" and meta["deploy"]["plan"].endswith("infra deploy PhysicalAiAutoBase")
    d["components"][0]["live"] = "c" * 64
    assert {s["key"]: s["word"] for s in lib_flywheel.turn_steps(d, recs, [], running)["steps"]["meta"]}[
        "deploy"
    ] == "Live"
    # a driver plugin's decision waits in the Decide step of the turn that tested its batch
    view = lib_flywheel.decide_waits(
        {"steps": {"inner": old}, "turns": {"inner": []}},
        [{"batch": f"alpasim-batch/{rid['b1']}", "verdict": "PASS", "at": None}],
    )
    decide = next(s for s in view["steps"]["inner"] if s["key"] == "decide")
    assert (decide["state"], decide["href"], decide["n"]) == ("waits", f"#/run/gpu/alpasim-batch/{rid['b1']}", 7)


def test_the_flywheel_view_holds_each_loop_s_steps_from_its_records(fake, tmp_path, monkeypatch):
    # states, counts and IDs only (R-CONF: no gain, delta or metric value)
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    v = ui.App(fake).flywheel_view()
    inner, meta = ({s["key"]: s for s in v["steps"][k]} for k in ("inner", "meta"))
    assert v["cycles"][0]["refs"] == {
        "failure_set": f"flywheel-mine/{fw['mine']}",
        "evaluation": f"alpasim-batch/{fw['batch']}",
    }
    # the cycle closed on the review as it was: its undecided scene waits no more
    assert (inner["review"]["state"], inner["review"]["word"], inner["test"]["ref"], inner["cycle"]["ref"]) == (
        "optional",
        "Closed with 1 undecided",
        f"alpasim-batch/{fw['batch']}",
        f"flywheel-cycle/{fw['cycle']}",
    )
    assert (meta["candidate"]["ref"], meta["gate"]["ref"], meta["decide"]["state"]) == (
        f"flywheel-candidate/{fw['candidate']}",
        f"flywheel-gate/{fw['gate']}",
        "waits",
    )
    assert v["steps"]["outer"] == {"state": "inactive", "word": "Off"}
    assert not re.search(r'"(gain|delta|values)"', json.dumps({k: v[k] for k in ("steps", "turns")}))


# js/flywheel.js fwStepOf, stepRail and pagerRow with parts.js storySteps. text() reads as a screen reader does
FLYWHEEL_RAIL_JS = r"""
import fs from "node:fs";
const [page, parts] = process.argv.slice(2);
const js = fs.readFileSync(page, "utf8"), pjs = fs.readFileSync(parts, "utf8");
const cut = (src, a, b) => src.slice(src.indexOf(a), src.indexOf(b));
const t = new Function(`const h = (tag, a, ...kids) => ({tag, a: a || {}, kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== false && k !== "")});
const status = (k, w) => h("status", {k}, w); const jumpTo = () => null; const location = {hash: "#/x"};
const when = (iso) => (iso ? "<when>" : "");
${cut(pjs, "// How a page's work goes", "function crumbs")}
${cut(js, "// --- The step navigator", "// The pager of a record page")}
${cut(js, "function pagerRow", "// The Steps section of #/flywheel")}
return {fwStepOf, stepRail, pagerRow, turnId};`)();
const text = (n) => (typeof n === "string" ? n : (n.a.text || "") + n.kids.map(text).join(""));
const all = (n, f) => (typeof n === "string" ? [] : [...(f(n) ? [n] : []), ...n.kids.flatMap((k) => all(k, f))]);
const d = JSON.parse(fs.readFileSync(0, "utf8"));
const rail = t.stepRail(d, {loop: "inner"});
const at = t.fwStepOf(d, {ref: d.steps.meta[1].ref, keys: ["gate"]});
const pg = t.pagerRow(at);
const decide = t.pagerRow({...at, step: at.steps[2]});
// the same steps as a turn that is not the loop's current one: its name in the title of the pager's line and in the
// nav's name
const old = t.pagerRow({...at, current: false});
const line = (p) => all(p, (n) => (n.a.class || "") === "fw-pg-loop")[0];
const moves = (p) => all(p, (n) => n.a.rel).map((n) => [n.a.rel, n.a.href, text(n)]);
const here = {hash: at.step.href, key: "decide", turn: t.turnId(at.steps)};
const compact = all(pg, (n) => (n.a.class || "").includes("fw-steps-compact"))[0];
console.log(JSON.stringify({
  label: rail.a["aria-label"],
  links: all(rail, (n) => n.tag === "a").map((n) => [n.a.href, text(n)]),
  plain: all(rail, (n) => n.tag === "span" && n.a.class === "story-at").map(text),
  waits: all(rail, (n) => n.tag === "li" && n.a.class.includes("is-waits")).length,
  found: [at.loop, at.step.key, t.fwStepOf(d, {href: d.steps.meta[3].href, keys: ["registry", "deploy"]}).step.key,
    t.fwStepOf(d, {ref: "flywheel-mine/nope", keys: ["mine"]}), t.fwStepOf(d, {ref: at.step.ref, keys: ["gate"]}, here).step.key],
  decide: moves(decide),
  pager: pg.a["aria-label"],
  turn: [[text(line(pg)), line(pg).a["aria-hidden"]], [text(line(old)), line(old).a.title, old.a["aria-label"]]],
  skip: pg.a["data-skip"],
  current: all(compact, (n) => n.a["aria-current"] === "step").map(text),
  prev: all(pg, (n) => n.a.rel === "prev").map((n) => [n.a.href, text(n)]),
  next: all(pg, (n) => n.a.rel === "next").map((n) => [n.a.href, text(n), typeof n.a.onclick]),
}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_step_rail_and_the_record_pager_name_each_step_and_link_its_record(tmp_path):
    # A record page finds its turn by its run, or its address in its keys' order. Previous and Next link the nearest
    # step at another place
    d, recs, running, rid = _turn_view()
    view = lib_flywheel.turn_steps(d, recs, [], running)
    script = tmp_path / "rail.mjs"
    script.write_text(FLYWHEEL_RAIL_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "flywheel.js"), str(ui.STATIC / "js" / "parts.js")],
        input=json.dumps(view),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    gate = f"#/run/gpu/flywheel-gate/{rid['g1']}"
    assert got["label"] == "Flywheel steps, Inner loop" and got["waits"] == 1
    assert got["links"][:2] == [
        [f"#/run/gpu/flywheel-mine/{rid['m2']}", "Step 1 of 9, Mine, Done, 2 scenes"],
        [f"#/flywheel/review/{rid['m2']}", "Step 2 of 9, Review, Waits for you, 1 undecided scene"],
    ]
    assert "Step 3 of 9, Variants (optional), Optional" in got["plain"]
    assert got["found"] == ["meta", "gate", "deploy", None, "decide"]
    # a short turn name, so that the line fits beside the steps. A screen reader hears the turn in the nav's name
    assert got["pager"] == "Flywheel steps, Meta loop, this turn"
    cand, gate_step = view["steps"]["meta"][0], view["steps"]["meta"][1]
    # one name on the navigator, the run pages and the Runs table
    named = f"{cand['sub']} · Upgrade gate {gate_step['word']}"
    assert got["turn"] == [
        ["Flywheel · Meta · this turn", "true"],
        ["Flywheel · Meta · earlier turn", named, f"Flywheel steps, Meta loop, {named.replace(' · ', ', ')}"],
    ]
    assert got["current"] == ["Step 2 of 5, Upgrade gate, GO, 1 warning"] and got["skip"] is True
    assert got["prev"] == [[f"#/run/gpu/flywheel-candidate/{rid['k1']}", "‹Previous: 1 Candidate"]]
    assert got["next"] == [[gate, "Next: 3 Decide›", "function"]]
    assert got["decide"] == [
        ["prev", gate, "‹Previous: 2 Upgrade gate"],
        ["next", "#/flywheel/component/simulator", "Next: 4 Deploy›"],
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_meta_loop_names_a_gate_s_words_only_for_a_gated_decision_never_a_plugin_s_batch_wait(tmp_path):
    # a plugin's decision on a library batch is no gate result. While it waits, the lamp is not the newest cycle's
    # verdict and has no link to it
    gated = {
        "kind": "decide",
        "component": "simulator",
        "verdict": "GO",
        "graded": "my_driver",
        "gate": "flywheel-gate/g1",
    }
    batch = {"kind": "decide", "component": "driver", "batch": "alpasim-batch/lib-1", "verdict": "GO"}
    view = {
        "setup": True,
        "loops": {"meta": {"state": "info", "word": "Waits for you", "decide": 1, "cycle": "c9", "cycles": 1}},
        "waiting": [gated],
    }
    got = _band(tmp_path, view, {"waiting": [batch]}, {"waiting": [gated, batch]})
    meta = got["loops"][2]
    assert (meta["lit"], meta["act"], meta["cycle"]) == (
        ["ok", "Simulator gate: GO, graded by the plugin my_driver"],
        ["#/run/gpu/flywheel-gate/g1", "Open gate to approve", None],
        None,
    )
    assert got["more"][0][2]["act"] == ["#/run/gpu/alpasim-batch/lib-1", "Decide on driver", None]
    assert got["more"][0][2]["lit"] == ["info", "Waits for you"]
    assert got["more"][1][2]["act"] == ["#/flywheel", "Decide on 2 versions", None]


def test_benchmarks_pages_and_the_flywheel_badges(fake, tmp_path, monkeypatch):
    """A board's reference is the batch that an approval names as evidence. A PhysicalAI-AV suite is confidential."""
    b = bench_records(fake)
    app = ui.App(fake)
    base, cand = (f"alpasim-batch/{b[k]}" for k in ("base", "cand"))
    d = app.bench_suites()
    core, nv = (next(s for s in d["suites"] if s["name"] == n) for n in ("core@3", "nv@3"))
    assert (core["approved"], core["confidential"], nv["confidential"]) == (["simulator"], False, True)
    assert core["newest_status"] == "SUCCEEDED" and core["newest_result"]["kind"] in ("ok", "caution", "failed")
    assert next(k for k in d["kinds"] if k["kind"] == "library")["count"] >= 2
    board = app.bench_board(core["id"])
    assert (board["reference"], board["approved"]) == (base, ["simulator"])  # the approved batch, though older
    assert [(r["run"], r["reference"]) for r in board["rows"]] == [(base, True), (cand, False)]
    assert board["rows"][1]["against"] == {"run": base, "verdict": "GO", "approved": ["simulator"]}
    # the compare command works as pasted
    assert shlex.split(board["commands"][1])[:6] == [*cli("flywheel", "bench", "compare"), base, cand]
    # lib.bench LICENCE tags only a research-only model (VaVAM): Alpamayo's rows carry no licence tag
    assert board["rows"][0]["tags"] == [] and board["rows"][0]["values"]["progress"]["mean"] > 0
    # the approved batch is the current version's, the newer one neither
    assert [r["role"] for r in board["rows"]] == ["current", None] and not any("_doc" in r for r in board["rows"])
    assert app.bench_board(nv["id"])["rows"][0]["values"]["progress"]["mean"] > 0  # values in the UI (R-CONF: CLI only)

    h2h = app.bench_compare(base, cand)
    assert h2h["comparable"] and [x["kind"] for x in h2h["strip"]] == ["ok", "ok", "ok", "idle", "ok"]
    col = next(m for m in h2h["metrics"] if m["metric"] == "collision_at_fault")
    assert col["policy"] == {"tier": "required", "stat": "new_events", "max_drop": 0, "state": "PASS"}
    assert [(c["odd"], c["pairs"], c["flips"]) for c in col["by_condition"]] == [("weather=rain", 6, 1)]
    flip = col["flips"]["pass_to_fail"][0]
    assert (flip["scenario"], flip["launch_b"]) == ("s1", b["launch"](2, 1))
    assert flip["videos_a"] == layout.run_prefix("alpasim", b["launch"](1, 1)) + "videos/"
    assert next(m for m in h2h["metrics"] if m["metric"] == "progress")["policy"]["max_drop"] == 0.05
    other = app.bench_compare(base, f"alpasim-batch/{b['nv']}")
    assert not other["comparable"] and other["strip"][0]["kind"] == "negative"

    run = app.run("alpasim-batch", b["cand"])
    assert run["vs"] == {"verdict": "GO", "baseline": base, "approved": ["simulator"]} and run["confidential"] is False
    assert app.run("alpasim-batch", b["nv"])["confidential"] is True
    gpu = fake.s3["gpu"].objects
    doc = json.loads(gpu[run_key("alpasim-batch", b["cand"], "run.json")])
    gpu[run_key("alpasim-batch", b["cand"], "run.json")] = json.dumps(
        {**doc, "harness": {**doc["harness"], "candidate": b["nurec"]}}
    ).encode()
    assert ui.App(fake).run("alpasim-batch", b["cand"])["harness"]["candidate"] == b["nurec"]
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    assert [(c["component"], c["state"]) for c in ui.App(fake).flywheel_of("validation")] == [("simulator", "approved")]
    # an artefact has no live version: current is its newest approved run, never Not deployed
    from test_flywheel import FW, SPEC  # noqa: PLC0415  test_flywheel imports the fakes

    from stacks import pins  # noqa: PLC0415

    assert ui.App(fake).flywheel_of("training")[0]["current"] is None  # no approved run yet
    sp, key = SPEC.load(fw["spec"], pins), "e" * 64
    rec = FW.new_record(SPEC.component(sp, "policy"), key, {"from": "candidate"}, sp)
    fake.s3["gpu"].objects[layout.registry_key("policy", key)] = json.dumps(
        FW.decide(rec, "approved", evidence=[], at="2026-10-30T09:00:00Z", note=FW.INIT_NOTE, init=True)
    ).encode()
    (pol,) = ui.App(fake).flywheel_of("training")
    assert (pol["artefact"], pol["live"], pol["current"]) == ("alpagym_run", None, key)
    # an artefact's version reads as the model that its run trained, linked to the run
    trained, newer = layout.new_run_id(ms=MS, rnd=88), "f" * 64
    gpu[run_key("alpagym", trained, "run.json")] = json.dumps(
        {"stage": "alpagym", "run_id": trained, "status": "SUCCEEDED", "models": [{"name": "nvidia/Alpamayo-1.5-10B"}]}
    ).encode()
    rec = FW.new_record(SPEC.component(sp, "policy"), newer, {"run": f"alpagym/{trained}"}, sp)
    gpu[layout.registry_key("policy", newer)] = json.dumps(
        FW.decide(rec, "approved", evidence=[], at="2026-10-30T10:00:00Z", note=FW.INIT_NOTE, init=True)
    ).encode()
    named = {"text": f"Alpamayo (1.5) from AlpaGym …{trained[-6:]}", "href": f"#/run/gpu/alpagym/{trained}"}
    c = ui.App(fake).flywheel_component("policy")
    assert c["tool"] == {"name": "Alpamayo (1.5)", "kind": "model"}
    (v,) = (v for v in c["versions"] if v["version"] == newer)
    assert {k: v["named"][k] for k in named} == named
    row = next(c for c in ui.App(fake).flywheel_view()["components"] if c["component"] == "policy")
    assert row["current"] == newer and {k: row["named"][k] for k in named} == named
    # a harness gate: the head-to-head of its batches, the tag for PhysicalAI-AV data
    key = layout.run_prefix("flywheel-gate", fw["gate"]) + "gate.json"
    g = json.loads(gpu[key])
    gpu[key] = json.dumps(
        {**g, "baseline": {**g["baseline"], "run": base}, "candidate_batch": {**g["candidate_batch"], "run": cand}}
    ).encode()
    page = ui.App(fake).run("flywheel-gate", fw["gate"])
    assert (page["head_to_head"], page["confidential"]) == ({"suite": core["id"], "a": base, "b": cand}, False)
    # an undecided gate's batches on the board: the baseline is current, the candidate batch the candidate's
    app = ui.App(fake)
    board = app.bench_board(core["id"])
    rows = {r["run"]: r for r in (*board["rows"], *board["not_comparable"])}
    assert (rows[base]["role"], rows[cand]["role"]) == ("current", "candidate")
    assert rows[base]["version"]["text"].startswith("AlpaSim ")
    h2h = app.bench_compare(base, cand)
    assert (h2h["a"]["role"], h2h["b"]["role"], h2h["a"]["version"]) == ("current", "candidate", rows[base]["version"])
    gpu[key] = json.dumps(
        {**g, "candidate_batch": {**g["candidate_batch"], "run": f"alpasim-batch/{b['nv']}"}}
    ).encode()
    assert ui.App(fake).run("flywheel-gate", fw["gate"])["confidential"] is True
    # a cycle with a PhysicalAI-AV batch: the tag
    ckey = layout.run_prefix("flywheel-cycle", fw["cycle"]) + "cycle.json"
    assert ui.App(fake).run("flywheel-cycle", fw["cycle"])["confidential"] is False
    c = json.loads(gpu[ckey])
    gpu[ckey] = json.dumps(
        {**c, "runs": [*c["runs"], {"run": f"alpasim-batch/{b['nv']}", "role": "evaluation"}]}
    ).encode()
    assert ui.App(fake).run("flywheel-cycle", fw["cycle"])["confidential"] is True
    # an improve loop's verdict run (the input's run_ids verdict), in states
    crit = lambda name, scope, status: {"name": name, "scope": scope, "status": status}  # noqa: E731
    vid, name = layout.new_run_id(ms=MS, rnd=63), f"improve-loop-{layout.new_run_id(ms=MS, rnd=64)}"
    gpu[layout.run_prefix("improve", vid) + "verdict.json"] = json.dumps(
        {
            "kind": "verdict",
            "overall": "PENDING",
            "criteria": [crit("a", "train", "PASS"), crit("b", "heldout", "PENDING")],
        }
    ).encode()
    gpu[layout.run_prefix("improve", vid) + "heldout.json"] = json.dumps(
        {"kind": "heldout", "overall": "PASS", "criteria": [crit("b", "heldout", "PASS")]}
    ).encode()
    fake.others["stepfunctions"].executions[LOOP_SM] = [
        {
            "name": name,
            "status": "SUCCEEDED",
            "startDate": T0,
            "input": json.dumps(
                {
                    "nurec_run": "n0",
                    "criteria": "c.json",
                    "run_ids": {
                        **{k: layout.new_run_id(ms=MS, rnd=65 + i) for i, k in enumerate(("alpasim_base", "alpagym"))},
                        "alpasim_trained": R_SIM,
                        "verdict": vid,
                    },
                }
            ),
            "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-improve-loop:{name}",
        }
    ]
    verdict = {"run": f"improve/{vid}", "overall": "PASS", "passed": 2, "criteria": 2}
    assert ui.App(fake).step("training")["loops"][0]["verdict"] == verdict
    assert ui.App(fake).step("validation")["evaluations"][0]["verdict"] == verdict
    # the tag when the loop's AlpaSim run read an NVIDIA scene, or has no record (the walk fails closed)
    sim = layout.new_run_id(ms=MS, rnd=67)
    gpu[layout.run_prefix("improve", vid) + "run.json"] = json.dumps(
        {"stage": "improve", "run_id": vid, "inputs": [], "parents": [{"stage": "alpasim", "run_id": sim}]}
    ).encode()
    assert ui.App(fake).run("improve", vid)["confidential"] is True
    own = layout.new_run_id(ms=MS, rnd=69)  # a NuRec run of the operator's own sequence
    gpu[layout.run_prefix("nurec", own) + "run.json"] = json.dumps(
        {"stage": "nurec", "run_id": own, "inputs": [{"name": "dataset", "uri": "s3://gpu-bucket/datasets/ncore/a/"}]}
    ).encode()
    gpu[layout.run_prefix("alpasim", sim) + "run.json"] = json.dumps(
        {
            "stage": "alpasim",
            "run_id": sim,
            "inputs": [
                {"name": "scene_usdz", "uri": f"s3://gpu-bucket/{layout.run_prefix('nurec', own)}output/a/last.usdz"}
            ],
        }
    ).encode()
    assert ui.App(fake).run("improve", vid)["confidential"] is False
    gpu[layout.run_prefix("alpasim", sim) + "run.json"] = json.dumps(
        {
            "stage": "alpasim",
            "run_id": sim,
            "inputs": [
                {"name": "scene", "uri": "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec/made-up.usdz"}
            ],
        }
    ).encode()
    assert ui.App(fake).run("improve", vid)["confidential"] is True
    # improve --clip-id: its AlpaSim runs name only the NuRec run's USDZ, so the NuRec run's sources decide
    nid = layout.new_run_id(ms=MS, rnd=68)
    gpu[layout.run_prefix("alpasim", sim) + "run.json"] = json.dumps(
        {
            "stage": "alpasim",
            "run_id": sim,
            "inputs": [
                {
                    "name": "scene_usdz",
                    "uri": f"s3://gpu-bucket/{layout.run_prefix('nurec', nid)}output/artifacts/last.usdz",
                }
            ],
            "parents": [{"stage": "nurec", "run_id": nid}],
        }
    ).encode()
    for name, uri, tagged in (
        ("dataset", "s3://gpu-bucket/datasets/ncore/drive-a/seq-1/", False),
        ("clip:a1b2c3d4-0000-0000-0000-000000000000", "s3://gpu-bucket/clips/c.mp4", True),
    ):
        gpu[layout.run_prefix("nurec", nid) + "run.json"] = json.dumps(
            {"stage": "nurec", "run_id": nid, "inputs": [{"name": name, "uri": uri}]}
        ).encode()
        gpu[ckey] = json.dumps({**c, "runs": [*c["runs"], {"run": f"nurec/{nid}", "role": "reconstruction"}]}).encode()
        assert ui.App(fake).run("improve", vid)["confidential"] is tagged
        assert ui.App(fake).run("flywheel-cycle", fw["cycle"])["confidential"] is tagged


def test_a_board_row_and_a_gate_say_graded_by_plugin_when_their_batch_ran_the_driver_as_a_plugin(
    fake, tmp_path, monkeypatch
):
    """From gates.json graded_by. A name that is not a driver's is left out, and no state changes."""
    b, gpu = bench_records(fake), fake.s3["gpu"].objects
    key = run_key("alpasim-batch", b["cand"], "gates.json")
    gpu[key] = json.dumps({**json.loads(gpu[key]), "graded_by": {"alpamayo1_5": "plugin", "../x": "plugin"}}).encode()
    app = ui.App(fake)
    core = next(s for s in app.bench_suites()["suites"] if s["name"] == "core@3")
    rows = app.bench_board(core["id"])["rows"]
    assert [(r["run"].split("/")[1], r.get("graded_by")) for r in rows] == [(b["base"], None), (b["cand"], "plugin")]
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    gkey = layout.run_prefix("flywheel-gate", fw["gate"]) + "gate.json"
    by = {"baseline": {"alpamayo2_edge": "plugin"}, "candidate": {"vavam": "plugin", "../x": "plugin"}}
    gpu[gkey] = json.dumps({**json.loads(gpu[gkey]), "graded_by": by}).encode()
    app = ui.App(fake)
    wait = app.flywheel_view()["waiting"][0]
    assert (wait["kind"], wait["graded"], wait["verdict"]) == ("decide", "vavam", "GO")
    assert [g.get("graded") for g in app.flywheel_component("simulator")["gates"]] == ["vavam"]
    gpu[gkey] = json.dumps({**json.loads(gpu[gkey]), "graded_by": None}).encode()
    assert "graded" not in ui.App(fake).flywheel_view()["waiting"][0]


def test_a_library_board_says_what_its_suite_holds_and_where_a_trained_driver_started(fake, tmp_path, monkeypatch):
    """A trained driver's row names its init_alpagym_run and its Policy version. A base driver has neither."""
    b, gpu = bench_records(fake), fake.s3["gpu"].objects
    gym, init = (layout.new_run_id(ms=MS, rnd=90 + i) for i in range(2))
    gpu[run_key("alpagym", gym, "run.json")] = json.dumps(
        {"stage": "alpagym", "run_id": gym, "status": "SUCCEEDED", "params": {"init_alpagym_run": init}}
    ).encode()
    key = run_key("alpasim-batch", b["cand"], "runs.json")
    gpu[key] = json.dumps([{**x, "driver": f"alpamayo1_5@alpagym:{gym}"} for x in json.loads(gpu[key])]).encode()
    app = ui.App(fake)
    core = next(s for s in app.bench_suites()["suites"] if s["name"] == "core@3")
    board = app.bench_board(core["id"])
    odd = [{"tag": "weather=rain", "say": "Weather: rain", "n": 3}]
    assert board["holds"] == {"scenarios": 6, "set": "validation", "odd": odd}
    assert [(r["subject"], r.get("trained_from")) for r in board["rows"]] == [
        ("alpamayo1_5", None),
        (f"alpamayo1_5@alpagym:{gym}", f"alpagym/{init}"),
    ]
    from test_flywheel import FW, SPEC  # noqa: PLC0415  test_flywheel imports the fakes

    from stacks import pins  # noqa: PLC0415

    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    sp, vkey = SPEC.load(fw["spec"], pins), "e" * 64
    rec = FW.new_record(SPEC.component(sp, "policy"), vkey, {"run": f"alpagym/{gym}"}, sp)
    gpu[layout.registry_key("policy", vkey)] = json.dumps(
        FW.decide(rec, "approved", evidence=[], at="2026-10-30T10:00:00Z", note=FW.INIT_NOTE, init=True)
    ).encode()
    rows = ui.App(fake).bench_board(core["id"])["rows"]
    assert [r.get("version") for r in rows] == [
        None,
        {"text": "e" * 12, "title": f"policy {vkey}", "href": "#/flywheel/component/policy"},
    ]


# js/bench.js resultPair and resultLine on stand-ins for the page's helpers
BENCH_RESULT_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const h = (tag, a, ...kids) => ({tag, a: a || {}, kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== "")});
const t = new Function("dom", "h", `const {plural, listJoin} = dom; const mask = (x) => x; const code = (x) => h("code", {text: x});
const runHref = (b, dir, id) => "#/run/" + b + "/" + dir + "/" + id; const stageWord = (s) => (s === "alpagym" ? "AlpaGym" : s);
const refLink = (ref) => h("a", {href: "#/run/" + ref, text: ref}); const nvidiaModel = () => null;
const driverName = (v) => (v === "alpamayo1_5" ? "Alpamayo (1.5)" : v);
${cut("// The kinds whose subject is a driver", "const KIND_LABEL")}
${cut("const roleVersion", "// The role line under a subject")}
${cut("const mname", "const mtip")}
${cut("const VS_REF", "// What one row's measures say against its reference")}
${cut("// The board's result under its title", "function boardPage")}
return {resultPair, resultLine};`)(dom, h);
const text = (n) => (typeof n === "string" ? n : (n.a.text || "") + n.kids.map(text).join(""));
const all = (n, f) => (typeof n === "string" ? [] : [...(f(n) ? [n] : []), ...n.kids.flatMap((k) => all(k, f))]);
const line = (b) => {
  const p = t.resultLine(b, b.metrics, t.resultPair(b, () => b.rows.find((x) => x.reference)));
  return p && {text: text(p), links: all(p, (n) => n.tag === "a").map((n) => [n.a.href, text(n)]),
    marks: all(p, (n) => /key-dot/.test(n.a.class || "")).map((n) => n.a.class)};
};
const boards = JSON.parse(fs.readFileSync(0, "utf8"));
const d = boards.library;
console.log(JSON.stringify({two: line(d), one: line({...d, rows: [{...d.rows[1], reference: true, state: "FAIL"}]}),
  harness: line(boards.harness), single: line(boards.single), transfer: line(boards.transfer)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_board_s_result_line_names_the_model_its_training_and_how_it_compares(tmp_path):
    # A lone row says its gates as a negative verdict, never failed. A lone row of another kind has no line
    gym, base, ref, cand = (layout.new_run_id(ms=MS, rnd=95 + i) for i in range(4))
    v = lambda m, lo, hi: {"mean": m, "lower95": lo, "upper95": hi, "n": 20}  # noqa: E731
    policy = lambda k: {"text": k * 12, "title": f"policy {k * 64}", "href": "#/flywheel/component/policy"}  # noqa: E731
    sim = "#/flywheel/component/simulator"
    metrics = [
        {"metric": "collision_at_fault", "label": "Collision at fault", "direction": "lower"},
        {"metric": "progress", "label": "Progress", "direction": "higher"},
        {"metric": "offroad", "label": "Off road", "direction": "lower"},
    ]
    row = lambda run, subject, values, **kw: {  # noqa: E731
        "run": run,
        "subject": subject,
        "state": "PASS",
        "n": 20,
        "reference": False,
        "values": dict(zip(("collision_at_fault", "progress", "offroad"), values)),
        **kw,
    }
    old, new = (v(0.3, 0.2, 0.4), v(0.9, 0.88, 0.92), v(0.0, 0.0, 0.1)), (v(0.05, 0.0, 0.1), v(0.8, 0.78, 0.82))
    library = {
        "suite": {"id": "s1", "kind": "library", "name": "core@3", "parts": []},
        "metrics": metrics,
        "holds": {
            "scenarios": 4,
            "set": "gold",
            "odd": [
                {"tag": "road_type=intersection", "say": "Road type: intersection", "n": 4},
                {"tag": "ego_maneuver=left_turn", "say": "Ego maneuver: left turn", "n": 3},
                {"tag": "weather=rain", "say": "Weather: rain", "n": 1},
            ],
        },
        "rows": [
            row(
                f"alpasim-batch/{ref}",
                f"alpamayo1_5@alpagym:{base}",
                old,
                reference=True,
                role="current",
                version=policy("a"),
            ),
            row(
                f"alpasim-batch/{cand}",
                f"alpamayo1_5@alpagym:{gym}",
                (*new, old[2]),
                role="candidate",
                version=policy("b"),
                trained_from=f"alpagym/{base}",
            ),
        ],
    }
    upgrade = {"text": "AlpaSim v1 → 9b9b9b9b9b9b", "tool": "AlpaSim", "from": "v1", "to": "9b9b9b9b9b9b", "href": sim}
    harness = {
        **library,
        "holds": None,
        "rows": [
            row(
                f"alpasim-batch/{ref}",
                "alpamayo1_5",
                old,
                reference=True,
                role="current",
                version={"text": "AlpaSim v1", "tool": "AlpaSim", "at": "v1", "href": sim},
            ),
            row(f"alpasim-batch/{cand}", "alpamayo1_5", old, role="candidate", upgrade=upgrade),
        ],
    }
    one = {"mean": 0.5, "lower95": None, "upper95": None, "n": None}
    single = {
        "suite": {"id": "s2", "kind": "autolabel", "name": "al", "parts": []},
        "metrics": [{"metric": "map", "label": "mAP@0.5", "direction": "higher"}],
        "rows": [
            {
                "run": f"autolabel-train/{ref}",
                "subject": s,
                "reference": True,
                "n": 120,
                "state": "SUCCEEDED",
                "values": {"map": {**one, "mean": m}},
            }
            for s, m in (("baseline", 0.4), ("finetuned", 0.6))
        ],
    }
    transfer = {
        "suite": {"id": "s3", "kind": "transfer", "name": "tr", "parts": [["clips", "1 (2ba481e63641)"]]},
        "metrics": [{"metric": "rejected", "label": "Rejected", "direction": "lower"}],
        "rows": [
            {
                "run": f"transfer/{ref}",
                "subject": "rain",
                "reference": True,
                "n": 1,
                "state": "SUCCEEDED",
                "values": {"rejected": {"mean": 0.0, "lower95": 0.0, "upper95": 0.79, "n": 1}},
            }
        ],
    }
    script = tmp_path / "result.mjs"
    script.write_text(BENCH_RESULT_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "bench.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps({"library": library, "harness": harness, "single": single, "transfer": transfer}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    trained = f"trained with RL in AlpaGym …{gym[-6:]}, starting from AlpaGym …{base[-6:]}"
    holds = (
        "The library holds 4 scenarios of the gold set, most often tagged Road type: intersection (4) and Ego "
        "maneuver: left turn (3)."
    )
    assert got["two"]["text"] == (
        f"Alpamayo (1.5): the candidate version bbbbbbbbbbbb ({trained}) is better on Collision at fault and worse on "
        f"Progress than the current approved version aaaaaaaaaaaa (trained with RL in AlpaGym …{base[-6:]}), and is the "
        f"same on Off road. {holds}"
    )
    pol, gyms = "#/flywheel/component/policy", [f"#/run/gpu/alpagym/{x}" for x in (gym, base)]
    assert [href for href, _ in got["two"]["links"]] == [pol, *gyms, pol, gyms[1]]
    assert got["two"]["marks"] == ["key-dot vs-better", "key-dot vs-worse"]
    assert got["one"]["text"] == (
        f"Alpamayo (1.5), the candidate version bbbbbbbbbbbb ({trained}), did not pass the library's gates. {holds}"
    )
    assert got["harness"]["text"] == (
        "Alpamayo (1.5) on the AlpaSim candidate (v1 → 9b9b9b9b9b9b) is the same on all 3 measures as the current "
        "AlpaSim (v1)."
    )
    assert got["single"]["text"] == (
        "finetuned has one value per run, so no interval tells it from baseline: on these runs it scores better on "
        "mAP@0.5."
    )
    assert got["transfer"] is None


def test_the_pins_page_is_pins_status_with_each_plan_in_the_region_of_its_stack(server, fake, monkeypatch):
    """GET /api/pins is lib.pins.status, kept until refresh=1. No plan has --yes."""
    fake.src_region = "us-west-2"  # the data lake in a region of its own
    copy = {"key": "code/scripts/pins.env", "status": lib_pins.USES, "differs": ["PIN_ALPASIM_REF"]}
    gate = {
        "component": "simulator",
        "overridable": True,
        "built": True,
        "commands": [hints.cmd("flywheel candidate create simulator")],
    }
    head = {
        "name": "ALPASIM_PATCHES",
        "kind": "git",
        "pinned": "a" * 40,
        "release": "v0.2.0",
        "gate": gate,
        "show": hints.cmd("pins show ALPASIM_PATCHES"),
    }
    report = {
        "deployed": {
            "error": None,
            "rows": [
                {
                    **copy,
                    "stack": "PhysicalAiAutoBase",
                    "region": "us-east-2",
                    "launches_stop": True,
                    "deploy": hints.cmd("infra deploy PhysicalAiAutoBase"),
                    "desktop": hints.cmd("desktop refresh"),
                },
                {
                    **copy,
                    "stack": "PhysicalAiAutoIngest",
                    "region": "us-west-2",
                    "key": "pipeline/ingest/pins.env",
                    "deploy": hints.cmd("infra deploy PhysicalAiAutoIngest"),
                },
                {
                    **copy,
                    "stack": "PhysicalAiAutoSearch",
                    "region": "us-west-2",
                    "key": "pipeline/search/pins.env",
                    "status": lib_pins.UNUSED,
                    "differs": ["PIN_FLASHDREAMS_REF"],
                    "deploy": None,
                },
            ],
        },
        "upstream": {
            "releases": [],
            "heads": [head],
            "not_checked": [],
            "current_pins": [{"name": "FLASHDREAMS_GRPC_REF", "kind": "git", "hold": "the last commit"}],
            "current": 3,
            "no_lookup": 1,
            "error": None,
        },
        "recommended": [
            {
                "name": "ALPASIM_REF",
                "kind": "git",
                "pinned": "v0.1.0",
                "release": "v0.2.0",
                "url": None,
                "compare": None,
                "licence": "THIRD_PARTY_LICENSES.md:1 names NVlabs/alpasim",
                "gate": gate,
                "stacks": ["PhysicalAiAutoBase", "PhysicalAiAutoIngest"],
                "deploy": [
                    {"region": r, "stacks": [st], "command": hints.cmd(["infra", "deploy", st], region=r)}
                    for r, st in (("us-east-2", "PhysicalAiAutoBase"), ("us-west-2", "PhysicalAiAutoIngest"))
                ],
                "desktop": hints.cmd("desktop refresh"),
                "cache": None,
                "show": hints.cmd("pins show ALPASIM_REF"),
            },
            {  # a data-lake pin: lib's fill names its keys and the region's placeholder
                "name": "GUARDRAIL1_REV",
                "kind": "hf",
                "pinned": "a" * 40,
                "release": "b" * 40,
                "url": None,
                "compare": None,
                "licence": None,
                "gate": None,
                "stacks": ["PhysicalAiAutoIngest"],
                "deploy": [],
                "desktop": None,
                "cache": hints.cmd(["cache", "fill"], models="cosmos_guardrail1_lists")
                + " --src-region <data-lake-region>",
                "show": hints.cmd("pins show GUARDRAIL1_REV"),
            },
        ],
        "dependabot": {"pins": {"pip": 2}, "note": "Dependabot", "blocks": [], "error": None},
        "spec_error": None,
        "security": {
            "accepted": [
                {
                    "id": "CVE-2025-0001",
                    "expired_at": "2026-12-01",
                    "days_left": 8,
                    "state": "expires soon",
                }
            ],
            "error": None,
            "pages": ["docs/pinned-dependencies.md#known-vulnerabilities"],
            "scan": ["python3 -I tools/vuln_scan.py pins --trivy /tmp/trivy-bin/trivy"],
        },
    }
    reads = []
    monkeypatch.setattr(lib_pins, "status", lambda aws, mod: reads.append(aws) or report)
    r, body = request(server, "GET", "/api/pins")
    d = json.loads(body)
    assert r.status == 200 and "--yes" not in body.decode()
    assert {k: d[k] for k in ("dependabot", "spec_error", "security")} == {
        k: report[k] for k in ("dependabot", "spec_error", "security")
    }
    flagged = [hints.cmd("flywheel candidate create simulator") + " --region us-east-2"]
    assert d["upstream"] == {**report["upstream"], "heads": [{**head, "gate": {**gate, "commands": flagged}}]}
    # a listed pin's description is the comment above it in pins/
    assert d["notes"]["FLASHDREAMS_GRPC_REF"]["say"].startswith(
        "FlashDreams at the last commit with the OmniDreams gRPC server"
    )
    assert "ALPASIM_REF" not in d["notes"]  # only the listed pins
    assert d["commands"] == [hints.cmd("pins status", region="us-east-2")] and d["deployed"]["stale"] is True
    rows = d["deployed"]["rows"]
    assert [x["copy"] for x in rows] == [0, 1, 2]
    # a due deploy is a caution, not a failure. Pins that no reader uses need nothing
    assert [x["lamp"] for x in rows] == ["caution", "caution", "idle"]
    assert [x["deploy"] for x in rows] == [
        hints.cmd("infra deploy PhysicalAiAutoBase", region="us-east-2"),
        hints.cmd("infra deploy PhysicalAiAutoIngest", region="us-west-2"),
        None,
    ]
    assert rows[0]["desktop"] == hints.cmd("desktop refresh", region="us-east-2")
    rec = d["recommended"][0]
    assert rec["deploy"] == [
        hints.cmd("infra deploy PhysicalAiAutoBase", region="us-east-2"),
        hints.cmd("infra deploy PhysicalAiAutoIngest", region="us-west-2"),
    ]
    assert rec["gate"]["commands"] == flagged
    # --src-region is this session's data-lake region
    assert d["recommended"][1]["cache"] == hints.cmd(
        "cache fill", models="cosmos_guardrail1_lists", src_region=server.app.aws.src_region, region="us-east-2"
    )
    request(server, "GET", "/api/pins")
    assert len(reads) == 1  # kept: it reads the internet
    request(server, "GET", "/api/pins?refresh=1")
    assert len(reads) == 2


def test_a_deployed_pins_env_copy_is_read_only_by_its_row_and_marks_what_differs(server, fake, monkeypatch):
    """n is a row of lib.pins.DEPLOYED, so no bucket or key comes from the page."""
    from stacks import pins as stack_pins  # noqa: PLC0415

    moved = "PIN_ALPASIM_REF='" + "9" * 40 + "'"
    text = re.sub(r"^PIN_ALPASIM_REF='[^']*'$", moved, stack_pins.env_file(), flags=re.M)
    s3, got = fake.s3["gpu"], []
    s3.objects["code/scripts/pins.env"], s3.objects["code/scripts/other.env"] = text.encode(), b"x"
    real = s3.get_object
    monkeypatch.setattr(s3, "get_object", lambda **kw: got.append((kw["Bucket"], kw["Key"])) or real(**kw))
    for n in ("3", "-1", "00", "x", "../other.env", "code/scripts/other.env", ""):
        r, _ = request(server, "GET", f"/api/pins/copy?n={n}")
        assert r.status == 400, n
    assert not got
    r, body = request(server, "GET", "/api/pins/copy?n=0")
    d = json.loads(body)
    assert r.status == 200 and got == [("gpu-bucket", "code/scripts/pins.env")]
    assert (d["stack"], d["key"], d["absent"]) == ("PhysicalAiAutoBase", "code/scripts/pins.env", [])
    assert [x for x in d["lines"] if "checkout" in x] == [
        {"text": moved, "checkout": stack_pins.env()["PIN_ALPASIM_REF"]}
    ]
    assert request(server, "GET", "/api/pins/copy?n=2")[0].status == 404  # the Search stack's copy is missing
    # unreadable with these credentials: a refusal (403), not missing
    monkeypatch.setattr(s3, "get_object", lambda **kw: (_ for _ in ()).throw(ClientError("AccessDenied")))
    r, body = request(server, "GET", "/api/pins/copy?n=0")
    assert r.status == 403 and b"before pins/" not in body


# js/pins.js UP_STATE … pinAdvice and rowHidden, with dom.js's MARKS, ICONS and kindOf
PINS_UP_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const {kindOf, sentence} = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8"), dom = fs.readFileSync(domPath, "utf8");
const svg = (tag, a) => `${tag}:${JSON.stringify(a)}`;
const marks = new Function("svg", `${dom.slice(dom.indexOf("const MARKS"), dom.indexOf("// The state of a stage or a row"))}
${dom.slice(dom.indexOf("const ring"), dom.indexOf("function mark(kind)"))} return [MARKS, ICONS];`)(svg);
const [UP_STATE, pinAdvice] = new Function("sentence", "nameParts", `${js.slice(js.indexOf("const UP_STATE"),
  js.indexOf("// The state, then what to do"))} return [UP_STATE, pinAdvice];`)(sentence, (x) => x);
const rowHidden = new Function(`${js.slice(js.indexOf("const rowHidden"), js.indexOf("// A section head's filter"))}
return rowHidden;`)();
const kind = kindOf(UP_STATE.head[0]);
const draw = (set, k) => JSON.stringify(set[k] && set[k]());
const row = (state, step) => pinAdvice({state, step, kind: "git", name: "X_REF"});
const rows = [["release", false, false], ["current", true, false], ["current", false, true]];
console.log(JSON.stringify({kind, own: marks.map((set) => !!set[kind] && draw(set, kind) !== draw(set, "idle")),
  advice: [row("head"), row("release", "major"), row("release", null), row("release", "minor")].map((a) => a && a[3]),
  shown: ["all", "current"].map((k) => [false, true].map((open) => rows.map(([s, f, fr]) => !rowHidden(s, f, fr, k, open))))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_pins_upstream_shows_what_needs_a_look_first_and_says_why_to_read_first(tmp_path):
    # The default view folds the up to date rows into their closed group
    script = tmp_path / "pins_up.mjs"
    script.write_text(PINS_UP_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pins.js"), str(ui.STATIC / "js" / "dom.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert (out["kind"], out["own"]) == ("moved", [True, True])
    assert out["advice"] == ["The pin is at no release", "A major version step", "Compatibility unknown", None]
    # rows: an out of date row, an up to date row in the group, the group's head row
    assert out["shown"] == [
        [[True, False, True], [True, True, True]],  # All: closed, then open
        [[False, True, False], [False, True, False]],  # Up to date: its rows only, open or not
    ]


def test_a_retrieval_evaluation_shows_its_metrics_each_query_and_its_bench(fake):
    """bin/search_eval.py's result.json. The PhysicalAI-AV tag follows the bench's rule."""
    rid = layout.new_run_id(ms=MS, rnd=62)
    q = lambda text, rank: {
        "key": "q000",
        "query": text,
        "relevant": 2,
        "unjudged": 1,
        "found_rank": rank,  # noqa: E731
        "recall_at_k": 1.0 if rank else 0.0,
        "mrr": 1 / rank if rank else 0.0,
        "ndcg": 0.5,
        "hits": [layout.clip_file("own", "drv1", 1, "front")],
    }
    fake.s3["lake"].objects[layout.run_prefix("search-eval", rid) + "result.json"] = json.dumps(
        {
            "stage": "search-eval",
            "run_id": rid,
            "eval_set": {"name": "made-up", "version": "v001", "manifest_sha256": "a" * 64, "queries": 2},
            "index": "clips-made-up",
            "k": 10,
            "relevance": "class",
            "unjudged_at_k": 2,
            "metrics": {
                "recall_at_1": 0.5,
                "recall_at_k": 0.5,
                "mrr": 0.5,
                "ndcg": 0.25,
                "total_queries": 2,
                "top_k": 10,
            },
            "per_query": [q("a wet junction", 1), q("a night road", None)],
        }
    ).encode()
    res = ui.App(fake).run("search-eval", rid, "lake")["results"]
    assert res["status"]["word"] == "2 queries" and [i["name"] for i in res["items"]] == [
        "Recall@1",
        "Recall@10",
        "MRR",
        "NDCG@10",
    ]
    each = next(b for b in res["blocks"] if b["title"] == "Each query")
    assert [i["status"]["word"] for i in each["items"]] == ["Rank 1", "Not found"]
    assert f"{CLI} flywheel bench show made-up@v001" in json.dumps(ui.App(fake).run("search-eval", rid, "lake"))
    tagged = layout.new_run_id(ms=MS, rnd=64)
    fake.s3["lake"].objects[layout.run_prefix("search-eval", tagged) + "result.json"] = json.dumps(
        {
            **json.loads(fake.s3["lake"].objects[layout.run_prefix("search-eval", rid) + "result.json"]),
            "run_id": tagged,
            "confidential": True,
        }
    ).encode()
    assert [ui.App(fake).run("search-eval", r, "lake")["confidential"] for r in (rid, tagged)] == [False, True]
    # two indexes on one eval set: the strip says what the records do not hold
    other = layout.new_run_id(ms=MS, rnd=63)
    doc = json.loads(fake.s3["lake"].objects[layout.run_prefix("search-eval", rid) + "result.json"])
    fake.s3["lake"].objects[layout.run_prefix("search-eval", other) + "result.json"] = json.dumps(
        {**doc, "run_id": other, "index": "clips-made-up-2"}
    ).encode()
    h2h = ui.App(fake).bench_compare(f"search-eval/{rid}", f"search-eval/{other}", ("clips-made-up", "clips-made-up-2"))
    assert h2h["comparable"] and [(x["part"], x["kind"]) for x in h2h["strip"]] == [
        ("Suite", "ok"),
        ("Index", "ok"),
        ("Not recorded", "caution"),
    ]
    assert h2h["strip"][1]["word"].startswith("another on each side") and "not recorded: " in h2h["line"]
    assert h2h["strip"][2]["word"] == h2h["line"].split("; not recorded: ", 1)[1]


def _steps_run(gpu: dict, rnd: int, scene_uri: str, rollout: str = "r0") -> tuple[str, str, bytes]:
    """An AlpaSim --keep-steps run: one rollout, one refused, a frame in SHA256SUMS and one not. Returns (run ID, the
    rollout's folder, the frame's bytes)."""
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    lines = lambda rows: "".join(json.dumps(r) + "\n" for r in rows).encode()  # noqa: E731
    pose = lambda x: [x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]  # noqa: E731
    rid = layout.new_run_id(ms=MS, rnd=rnd)
    base = layout.run_prefix("alpasim", rid)
    roll, frame = base + f"steps/clip-a/{rollout}/", b"\xff\xd8\xff" + b"frame"
    gpu[roll + "frames/cam_front/100.jpg"] = gpu[roll + "frames/cam_front/999.jpg"] = frame
    cam = {"camera": "cam_front", "frame_start_us": 100, "frame_end_us": 110, "file": "frames/cam_front/100.jpg"}
    gpu[roll + "steps.jsonl"] = lines(
        [
            {
                "step": 0,
                "time_now_us": 100,
                "time_query_us": 100,
                "warmup": True,
                "frames": [cam, {**cam, "file": "../../../run.json"}],
                "route": {"timestamp_us": 100, "waypoints": [[1.0, 0.0, 0.0]]},
                "plan": [{"timestamp_us": 200, "pose": pose(2.0)}],
            },
            {"step": 1, "time_now_us": 200, "time_query_us": 200, "warmup": False, "frames": [], "plan": []},
        ]
    )
    gpu[roll + "ego.jsonl"] = lines([{"timestamp_us": t, "pose": pose(t / 20)} for t in (100, 200)])
    gpu[roll + "logged.jsonl"] = lines([{"timestamp_us": t, "pose": pose(t / 10)} for t in (100, 200)])
    gpu[roll + "calibration.json"] = json.dumps(
        {"v": 1, "session": {"scene_id": "s1"}, "cameras": [{"camera": "cam_front", "model": "ftheta"}]}
    ).encode()
    sums = gpu[roll + "SHA256SUMS"] = f"{'a' * 64}  frames/cam_front/100.jpg\n{'b' * 64}  steps.jsonl\n".encode()
    entry = {"clipgt_id": "clip-a", "rollout_id": rollout, "steps": 2, "frames": 1, "cameras": 1, "sha256": sha(sums)}
    index = gpu[base + "steps/index.json"] = json.dumps(
        {"v": 1, "rollouts": [entry], "refused": [{"clipgt_id": "clip-b", "rollout_id": "r1", "why": "no rollout.asl"}]}
    ).encode()
    gpu[base + "run.json"] = json.dumps(
        {
            "stage": "alpasim",
            "run_id": rid,
            "status": "SUCCEEDED",
            "params": {},
            "request": {"params": {"KEEP_STEPS": "1"}},
            "inputs": [{"name": "scene_usdz", "uri": scene_uri}],
            "outputs": [{"name": "rollout_steps", "uri": f"s3://gpu-bucket/{base}steps/", "sha256": sha(index)}],
        }
    ).encode()
    return rid, roll, frame


def test_an_alpasim_run_shows_its_kept_steps_and_frames_only_of_operator_data(server, fake):
    """A frame streams only by a key that SHA256SUMS names. A PhysicalAI-AV scene gets the counts only (R-CONF)."""
    gpu = fake.s3["gpu"].objects
    own = layout.new_run_id(ms=MS, rnd=96)  # the operator's own sequence
    gpu[layout.run_prefix("nurec", own) + "run.json"] = json.dumps(
        {"stage": "nurec", "run_id": own, "inputs": [{"name": "dataset", "uri": "s3://gpu-bucket/datasets/ncore/a/"}]}
    ).encode()
    rid, roll, frame = _steps_run(gpu, 91, f"s3://gpu-bucket/{layout.run_prefix('nurec', own)}output/a/last.usdz")
    app = server.app
    st = app.alpasim_steps(rid)
    assert (st["state"], st["confidential"], st["totals"]) == (
        "ok",
        False,
        {"rollouts": 1, "steps": 2, "frames": 1, "refused": 1},
    )
    assert st["refused"] == [{"clipgt_id": "clip-b", "rollout_id": "r1", "why": "no rollout.asl"}]
    ro = app.alpasim_rollout(rid, "clip-a", "r0")
    s0, s1 = ro["steps"]
    # the route's waypoint is 1 m ahead of the ego pose of its time (x 5)
    assert (s0["warmup"], s0["at"], s0["plan"], s0["route"], s1["warmup"]) == (
        True,
        [5.0, 0.0],
        [[2.0, 0.0]],
        [[6.0, 0.0]],
        False,
    )
    assert [f["key"] for f in s0["frames"]] == [roll + "frames/cam_front/100.jpg"] and ro["logged"] == [
        [10.0, 0.0],
        [20.0, 0.0],
    ]
    r, body = request(server, "GET", f"/api/object?b=gpu&key={roll}frames/cam_front/100.jpg")
    assert (r.status, body, r.getheader("Content-Type"), r.getheader("X-Content-Type-Options")) == (
        200,
        frame,
        "image/jpeg",
        "nosniff",
    )
    for key in (f"{roll}frames/cam_front/999.jpg", f"{roll}steps.jsonl"):  # not named in SHA256SUMS, or not a frame
        assert request(server, "GET", f"/api/object?b=gpu&key={key}")[0].status == 403
    assert request(server, "GET", f"/api/text?b=gpu&key={roll}steps.jsonl")[0].status == 200
    # not the index that run.json records: no steps
    gpu[layout.run_prefix("alpasim", rid) + "steps/index.json"] += b" "
    app.cache.clear()
    assert app.alpasim_steps(rid)["state"] == "none"
    nv, roll, _ = _steps_run(gpu, 92, "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec/made-up.usdz")
    st = app.alpasim_steps(nv)
    assert (st["state"], st["confidential"], st["totals"]["steps"]) == ("ok", True, 2) and st["conf_why"]
    for path in (
        f"/api/alpasim/rollout?id={nv}&clip=clip-a&rollout=r0",
        f"/api/object?b=gpu&key={roll}frames/cam_front/100.jpg",
        f"/api/text?b=gpu&key={roll}steps.jsonl",
    ):
        assert request(server, "GET", path)[0].status == 403, path
    # an @ in a rollout ID: the writers take it, the layout's path rule does not
    nv, roll, _ = _steps_run(gpu, 95, "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec/made-up.usdz", "r@0")
    for path in (f"/api/object?b=gpu&key={roll}frames/cam_front/100.jpg", f"/api/text?b=gpu&key={roll}steps.jsonl"):
        assert request(server, "GET", path)[0].status == 403, path


def test_the_flywheel_lists_its_exports_and_reads_a_policy_version_as_its_trainer_does(fake):
    """A policy-failures version opens with the trainer's reader (policy_failures.open_version). Its rows
    name the metrics that triggered, never their values."""
    gpu = fake.s3["gpu"].objects
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    launch, nid = layout.new_run_id(ms=MS, rnd=93), layout.new_run_id(ms=MS, rnd=94)
    row = {
        "schema": ui.PF.SCHEMA,
        "scene": f"nurec:{nid}",
        "scenario": None,
        "nurec_run": f"nurec/{nid}",
        "start_us": 2000000,
        "scene_source": "own",
        "drive_ids": ["drive-one"],
        "clip_ids": [],
        "sources": [],
        "pii": "unredacted",
        "split": "train",
        "driver": {"name": "own_student", "driver_plugin_sha256": "c" * 64},
        "failure": {"launch": f"alpasim/{launch}", "metrics": {"collision_at_fault": 0.73}, "at_s": 3.5},
        "review": {"run": "flywheel-review/x", "kept": True, "note": "near misses"},
        "steps": {"prefix": layout.run_prefix("alpasim", launch) + "steps/clip-a/r0/", "sums_sha256": "d" * 64},
        "harness": {},
    }
    manifest = (json.dumps(row) + "\n").encode()
    crit = json.dumps(
        {"criteria": [{"name": "no-collision", "metric": "collision_at_fault", "scope": "train", "target": {"max": 0}}]}
    ).encode()
    p1, p2 = (layout.dataset_prefix(ui.PF.KIND, "own", n) for n in (1, 2))
    version = {
        "kind": ui.PF.KIND,
        "schema": ui.PF.SCHEMA,
        "dataset": "own",
        "version": "v001",
        "rows": 1,
        "refused": 2,
        "criteria_sha256": sha(crit),
        "manifest_sha256": sha(manifest),
    }
    gpu |= {
        p1 + "version.json": json.dumps(version).encode(),
        p1 + "criteria.json": crit,
        p1 + "manifest.jsonl": manifest,
        p1 + "COMPLETE": (sha(manifest) + "\n").encode(),
        p2 + "version.json": json.dumps({**version, "version": "v002"}).encode(),  # an export that did not end
    }
    app = ui.App(fake)
    ref = f"policy-failures/own@v001#sha256:{sha(manifest)}"
    assert [(v["version"], v["state"], v["ref"]) for v in app.flywheel_exports()["versions"]] == [
        ("v002", "open", None),
        ("v001", "complete", ref),
    ]
    x = app.flywheel_export("own@v001")
    assert (x["state"], x["ref"], x["scenes"], x["criteria"]["criteria"][0]["target"]) == (
        "complete",
        ref,
        1,
        "at most 0",
    )
    r = x["rows"][0]
    assert (r["launch"], r["clipgt_id"], r["rollout_id"], r["metrics"]) == (
        launch,
        "clip-a",
        "r0",
        ["collision_at_fault"],
    )
    assert "0.73" not in json.dumps(x)
    assert (app.flywheel_export("own@v002")["state"], app.flywheel_export("own@v002")["ref"]) == ("open", None)


def test_approve_and_save_review_start_bin_flywheel_after_their_plan(fake, tmp_path, monkeypatch):
    """The body names the gate, and its gate.json gives the component and version. A reject needs a note."""
    fw = flywheel_records(fake, tmp_path)  # before FakePopen: its first import of aws_cdk starts Node
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    app, approve = ui.App(fake, operate=True), {"gate": fw["gate"], "decision": "approve", "dry_run": True}
    for refused, req in ((ui.App(fake), approve), (app, {**approve, "dry_run": False})):
        with pytest.raises(ui.Forbidden):
            refused.flywheel_decide(req)
    for bad in ({**approve, "decision": "reject"}, {**approve, "component": "selector"}):
        with pytest.raises(ui.BadKey):
            app.flywheel_decide(bad)
    assert FakePopen.calls == []
    for dry in (True, False):
        app.flywheel_decide({**approve, "dry_run": dry})
        wait_done(app)
    plan, start = FakePopen.calls
    assert plan["cmd"] == start["cmd"] == [sys.executable, "-I", "bin/flywheel.py", "approve"]
    assert plan["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in start["env"]
    assert (start["env"]["COMPONENT"], start["env"]["VERSION"], start["env"]["EVIDENCE"]) == (
        "simulator",
        fw["version"],
        f"flywheel-gate/{fw['gate']}",
    )
    # only the page checks these: stale evidence, a pair not comparable, a non-GO approval without its override
    key = layout.run_prefix("flywheel-gate", fw["gate"]) + "gate.json"
    good = json.loads(fake.s3["gpu"].objects[key])
    for change, refusal, why in (
        ({"live_version_key": "f" * 64}, ui.Forbidden, "live version changed"),
        ({"diff": {"verdict": "not comparable"}}, ui.Forbidden, "not comparable"),
        ({"verdict": "NO-GO"}, ui.BadKey, "override: the verdict is NO-GO"),
    ):
        fake.s3["gpu"].objects[key] = json.dumps({**good, **change}).encode()
        with pytest.raises(refusal, match=why):
            app.flywheel_decide(approve)
    assert len(FakePopen.calls) == 2
    # base: the newest review, which the page's state started from
    review = {
        "mine_run": fw["mine"],
        "keep": ["clipgt-made-up-a"],
        "drop": ["clipgt-made-up-b:map-problem"],
        "base": f"flywheel-review/{fw['review']}",
    }
    for refused, req in ((ui.App(fake), {**review, "dry_run": True}), (app, {**review, "dry_run": False})):
        with pytest.raises(ui.Forbidden):
            refused.flywheel_review(req)
    assert len(FakePopen.calls) == 2
    for dry in (True, False):
        app.flywheel_review({**review, "dry_run": dry})
        wait_done(app)
    plan, start = FakePopen.calls[2:]
    assert plan["cmd"] == start["cmd"] == [sys.executable, "-I", "bin/flywheel.py", "review"]
    assert plan["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in start["env"]
    assert (start["env"]["KEEP"], start["env"]["DROP"]) == ("clipgt-made-up-a", "clipgt-made-up-b:map-problem")
    # Labels (review --labels) go as JSONL on the launcher's stdin, never in a file or the env. Values made up
    key = layout.run_prefix("flywheel-mine", fw["mine"]) + "failures.json"
    doc = json.loads(fake.s3["gpu"].objects[key])
    doc["scenes"][0]["failures"][0]["video_len_s"] = 20.0
    doc["scenes"][1]["failures"][0]["rollout"] = 1  # one failure per rollout
    fake.s3["gpu"].objects[key] = json.dumps(doc).encode()
    launch = f"alpasim/{fw['launch']}"
    label = {"launch": launch, "rollout": 0, "outcome": "fail", "mode": "collision", "fault": "ego", "video_s": 12.4}
    for bad, why in (
        ({**label, "mode": None}, f"the label of {launch} rollout 0: a fail needs its mode"),
        ({**label, "video_s": 21.0}, f"the label of {launch} rollout 0: video_s is after the end"),
        ({**label, "trigger": "collision_at_fault"}, "fired wrongly: on a rollout labelled pass or of a drop"),
        ({**label, "rollout": 7}, "rollout 7 is not a failure of this failure set"),
        ({**label, "key": "clipgt-made-up-a"}, "an object with launch"),
    ):
        with pytest.raises(ui.BadKey, match=re.escape(why)):
            app.flywheel_review({**review, "labels": [bad], "dry_run": True})
    with pytest.raises(ui.BadKey, match=r"at most 200 from this page.* --labels FILE"):
        app.flywheel_review({**review, "labels": [label] * 201, "dry_run": True})
    assert len(FakePopen.calls) == 4
    # a pass in the dropped scene names the rule that fired wrongly
    wrong = {"launch": launch, "rollout": 1, "outcome": "pass", "trigger": "collision_at_fault"}
    for dry in (True, False):
        app.flywheel_review({**review, "labels": [label, wrong], "dry_run": dry})
        wait_done(app)
    plan, start = FakePopen.calls[4:]
    assert plan["env"]["LABELS_FILE"] == start["env"]["LABELS_FILE"] == "/dev/stdin"
    for c in (plan, start):
        for _ in range(100):  # the runner's own thread writes it
            if c.get("closed"):
                break
            time.sleep(0.02)
        assert c["stdin"] == subprocess.PIPE
        assert [(x["rollout"], x["outcome"]) for x in map(json.loads, c["input"].splitlines())] == [
            (0, "fail"),
            (1, "pass"),
        ]
    assert "12.4" not in json.dumps(start["env"])
    # other labels than the plan's: the save needs a plan of its own
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.flywheel_review({**review, "labels": [label], "dry_run": False})
    # a newer review (another tab, a terminal) refuses the plan, which would undo its decisions and labels
    gpu = fake.s3["gpu"].objects
    newer = layout.new_run_id(ms=MS, rnd=70)
    gpu[layout.run_prefix("flywheel-review", newer) + "review.json"] = gpu[
        layout.run_prefix("flywheel-review", fw["review"]) + "review.json"
    ]
    for base in (review["base"], None):
        with pytest.raises(
            ui.BadKey, match=re.escape(f"a newer review (flywheel-review/{newer})") + ".*reload the page"
        ):
            app.flywheel_review({**review, "base": base, "dry_run": True})
    assert len(FakePopen.calls) == 6


def test_a_policy_candidate_waits_and_is_decided_on_the_library_batch_that_ran_it(fake, tmp_path, monkeypatch):
    """A driver plugin's version waits on its newest PASS batch, not as an ungated Meta candidate (byo-models D6-D7)."""
    from test_flywheel import FW, GOOD, SPEC, spec_file  # noqa: PLC0415  test_flywheel imports the fakes

    from stacks import pins  # noqa: PLC0415

    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    path = spec_file(tmp_path, GOOD.replace("artefact: alpagym_run", "artefact: driver_plugin"))
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": path}))
    gpu, sp = fake.s3["gpu"].objects, SPEC.load(path, pins)
    gpu[FW.PINS_ENV_KEY] = pins.env_file().encode()

    def put(key: str, doc) -> None:
        gpu[key] = json.dumps(doc).encode()

    cid, bid, newer = (layout.new_run_id(ms=MS - 3600_000 * n, rnd=80 + n) for n in (3, 2, 1))
    values = {"driver_plugin": "a" * 64, "driver": "my_driver", "driver_weights": "b" * 64, "driver_data": None}
    values["requirements"], key = None, SPEC.version_key({**values, "requirements": None})
    ref = f"policy-failures/student@v001#sha256:{'c' * 64}"
    put(
        layout.run_prefix("flywheel-candidate", cid) + "candidate.json",
        {
            "component": "policy",
            "artefact": "driver_plugin",
            "version_key": key,
            "state": "candidate",
            "values": values,
            "plugin": {"DRIVER_PLUGIN": "s3://gpu-bucket/models/alpasim/my-driver/my_driver-1.0-py3-none-any.whl"},
            "types": ["g6e.2xlarge"],
            "wheel": {"dist": "my_driver", "version": "1.0", "license": "Apache-2.0", "models": {"my_model": "x:M"}},
            "trained_on": {
                "ref": ref,
                "rows": 3,
                "criteria_sha256": "d" * 64,
                "complete_at": "2026-10-30T08:00:00+00:00",
            },
        },
    )
    ev = [{"run": f"flywheel-candidate/{cid}", "verdict": None}]
    rec = FW.new_record(SPEC.component(sp, "policy"), key, {"from": "candidate", "run": ev[0]["run"]}, sp)
    put(layout.registry_key("policy", key), FW.decide(rec, "candidate", evidence=ev, at="2026-10-30T09:00:00Z"))
    label = f"my_driver@candidate:{cid}"
    for rid, verdict in ((bid, "PASS"), (newer, "FAIL")):  # the newest batch failed: the PASS one waits
        prefix = layout.run_prefix("alpasim-batch", rid)
        put(
            prefix + "run.json",
            {
                "stage": "alpasim-batch",
                "run_id": rid,
                "status": "SUCCEEDED",
                "exit_code": 0,
                "results": [{"scenario": "s1", "driver": d, "runs": []} for d in ("vavam", label)],
            },
        )
        put(
            prefix + "gates.json",
            {"status": verdict, "checks": [{"driver": label, "mark": "required", "status": verdict}]},
        )
    app = ui.App(fake)
    cand = app.run("flywheel-candidate", cid)
    got = {f[0]: f[1:] for f in cand["results"]["facts"]}
    assert got["Trained on"] == ["student@v001", {"export": "student@v001"}]
    assert got["Instance types"] == ["g6e.2xlarge"]
    assert ui.GRADED_PLUGIN in cand["results"]["notes"] and f"flywheel-candidate/{cid}" in json.dumps(cand["results"])
    assert [(c["component"], c["state"]) for c in cand["candidates"]] == [("policy", "candidate")]
    batch = app.run("alpasim-batch", bid)
    assert [(c["label"], c["component"], c["state"]) for c in batch["candidates"]] == [(label, "policy", "candidate")]
    linked = ["Policy candidate", label, {"b": "gpu", "dir": "flywheel-candidate", "run_id": cid}]
    assert linked in batch["results"]["facts"]
    v = app.flywheel_view()
    assert [(w["component"], w.get("batch"), w["verdict"]) for w in v["waiting"] if w["kind"] == "decide"] == [
        ("policy", f"alpasim-batch/{bid}", "PASS")
    ]
    assert "ungated" not in v["loops"]["meta"]
    assert app.flywheel_component("policy")["plugin_waits"][0]["candidate"] == f"flywheel-candidate/{cid}"
    d = app.flywheel_plugin_decision(bid, cid)
    assert (d["component"], d["version"], d["verdict"], d["approve"], d["override"], d["graded_by"]) == (
        "policy",
        key,
        "PASS",
        True,
        False,
        "plugin",
    )
    assert shlex.split(d["commands"]["approve"]) == cli(
        "flywheel", "registry", "approve", "--evidence", f"alpasim-batch/{bid}", "policy", f"flywheel-candidate/{cid}"
    )
    # a training batch is never an approval's evidence, also with --override (bin/flywheel.py)
    rj_key = layout.run_prefix("alpasim-batch", bid) + "run.json"
    kept = gpu[rj_key]
    put(rj_key, {**json.loads(kept), "params": {"split_set": "train"}})
    t = app.flywheel_plugin_decision(bid, cid)
    assert (t["train"], t["approve"], t["reject"]) == (True, False, True)
    gpu[rj_key] = kept
    with pytest.raises(ui.NotFound, match="ran no driver of"):
        app.flywheel_plugin_decision(bid, newer)
    approve = {"batch": bid, "candidate": cid, "decision": "approve", "dry_run": True}
    operate = ui.App(fake, operate=True)
    for refused, req, why in (
        (app, approve, ui.Forbidden),
        (operate, {**approve, "dry_run": False}, ui.Forbidden),
        (operate, {**approve, "gate": bid}, ui.BadKey),
    ):
        with pytest.raises(why):
            refused.flywheel_decide(req)
    for dry in (True, False):
        operate.flywheel_decide({**approve, "dry_run": dry})
        wait_done(operate)
    plan, start = FakePopen.calls
    assert plan["cmd"] == start["cmd"] == [sys.executable, "-I", "bin/flywheel.py", "approve"]
    assert plan["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in start["env"]
    assert (start["env"]["COMPONENT"], start["env"]["VERSION"], start["env"]["EVIDENCE"]) == (
        "policy",
        f"flywheel-candidate/{cid}",
        f"alpasim-batch/{bid}",
    )


# What the server starts, nothing else (a .py one under this Python with -I)
LAUNCHERS = {
    "bin/pipeline-run.sh",
    "bin/data_upload.py",
    "bin/search.sh",
    "bin/cache-fill.sh",
    "bin/lineage.sh",
    "bin/promote-export.sh",
    "bin/desktop.sh",
    "bin/desktop_app.py",
    "bin/setup.sh",
    "bin/preflight.sh",
    "bin/status.sh",
    "bin/smoke.sh",
    "bin/runs_stop.py",
    "bin/search_save.py",
    "bin/flywheel.py",
}


def test_every_post_route_starts_only_a_launcher(server, desktop_aws, local_drive, monkeypatch, tmp_path):
    """With --operate and a fake runner.spawn. GET /api/desktop/status (runner.capture) runs bin/desktop.sh status."""
    started, captured = [], []

    class Proc:
        pid = 999999

        def __init__(self):
            self.stdout = iter(())

        def wait(self):
            return 0

    def spawn(argv, options=None, env=None, *, base=None, stdin=None):
        started.append((path, list(argv)))
        return Proc()

    def capture(argv, options=None, env=None, *, timeout, base=None):
        captured.append(list(argv))
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(runner, "spawn", spawn)
    monkeypatch.setattr(runner, "capture", capture)
    desktop_aws.ssm.params["/pai-auto/lineage/table-bucket-arn"] = "arn:aws:s3tables:us-east-2:x:bucket/l"
    export = ax("70")
    alpamayo_export_run(
        desktop_aws, tmp_path, export, clips=("0a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d",), write_plugin=True
    )
    server.app.operate = True
    desktop_aws.ssm.ping[R_DIRECT] = "Online"
    (tmp_path / "fw").mkdir()
    fw = flywheel_records(desktop_aws, tmp_path / "fw")
    # an external Training stage (test_flywheel EXTERNAL): Next round starts the Spec's own command
    from test_flywheel import EXTERNAL  # noqa: PLC0415

    with open(fw["spec"], "a") as f:
        f.write(EXTERNAL)
    # continue refuses a Spec that group or others can write: set modes, not the umask's (002 too)
    (tmp_path / "fw").chmod(0o700)
    os.chmod(fw["spec"], 0o600)
    acme = tmp_path / "bin" / "acme"  # the external CLI on PATH: the argv names its full path
    acme.parent.mkdir()
    acme.write_text("#!/bin/sh\n")
    acme.chmod(0o755)
    monkeypatch.setenv("PATH", f"{acme.parent}:{os.environ.get('PATH', '/usr/bin:/bin')}")
    ext = ulid_run(320, 0)
    desktop_aws.s3["gpu"].objects[run_key("ext7-acme-train", ext, "run.json")] = json.dumps(
        {"schema": "physical-ai/run-manifest", "stage": "ext7-acme-train", "run_id": ext, "status": "SUCCEEDED"}
    ).encode()
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    nurec = {"kind": "stage", "stage": "nurec", "params": {"CLIP_ID": "01234567-89ab-cdef-0123-456789abcdef"}}
    bodies = {
        "/api/launch": [
            {**nurec, "dry_run": True},
            {**nurec, "dry_run": False},
            {**nurec, "path": "ec2", "dry_run": True},
            {"kind": "improve", "params": {}, "dry_run": True},
        ],
        "/api/launch/stop": [{"id": 1}],
        "/api/ingest": [
            {"path": str(local_drive / "front_cam.mp4"), "source": "own", "camera": "front", "dry_run": True},
            {"path": str(local_drive / "rec"), "source": "own", "vehicle": "van01", "dry_run": True},
        ],
        "/api/search": [{"query": "rain", "dry_run": True}],
        # a start needs a passed Check of the same options
        "/api/desktop": [{"action": "start", "dry_run": True}]
        + [{"action": a, "confirm": True} for a in ("start", "stop", "connect")]
        + [
            {"action": "app", "app": "fiftyone", "confirm": True},
            {"action": "app", "app": "ncore", "file": "/mnt/runs/nurec/r1/pai_0123abcd.json", "confirm": True},
        ],
        "/api/checks/run": [{"name": n} for n in ui.CHECKS],
        "/api/cache/fill": [{"models": "default", "fill": "all", "dry_run": True}],
        "/api/lineage": [{"dry_run": True}],
        "/api/export/promote": [{"run": export, "dry_run": True}],
        "/api/desktop/open": [{"app": "nurec-view", "run": R_DONE, "dry_run": True}],
        "/api/runs/cancel": [{"dir": "alpasim", "id": allocated_run(desktop_aws), "dry_run": True}],
        "/api/search/save": [{"name": "rainy-nights", "from": ["01mcc5rm000000000000000001:1,2"], "dry_run": True}],
        "/api/flywheel/decide": [
            {"gate": fw["gate"], "decision": d, "note": "made up", "dry_run": True} for d in ("approve", "reject")
        ],
        "/api/flywheel/review/save": [
            {
                "mine_run": fw["mine"],
                "keep": ["clipgt-made-up-a"],
                "drop": [],
                "base": f"flywheel-review/{fw['review']}",
                "dry_run": True,
            }
        ],
        "/api/flywheel/continue": [{"run": f"ext7-acme-train/{ext}", "options": ["--mode=cutoff"], "dry_run": True}],
    }
    assert set(bodies) == set(ui.POST)  # every POST route is driven
    headers = {"Origin": f"http://127.0.0.1:{server.port}", "Content-Type": "application/json"}
    for path, reqs in bodies.items():
        for req in reqs:
            # a start is refused on a running workbench, the other actions need a running one
            desktop_aws.others["ec2"].state = "stopped" if req.get("action") == "start" else "running"
            server.app.cache.clear()
            r, body = request(server, "POST", path, headers, json.dumps(req).encode())
            assert r.status == 200, (path, req, body)
            wait_done(server.app)
            while server.app.checks.running():
                time.sleep(0.02)
    assert {p for p, _ in started} == set(bodies) - {"/api/launch/stop"}
    for p, argv in started:
        launcher = argv[2] if argv[:2] == [sys.executable, "-I"] else argv[0]
        # or the external tool's command of the owner's Spec (Next round), never one from S3
        assert launcher in LAUNCHERS or (p == "/api/flywheel/continue" and argv[:3] == [str(acme), "train", "next"]), (
            p,
            argv,
        )
    assert [argv for p, argv in started if p == "/api/checks/run"] == [[c["script"]] for c in ui.CHECKS.values()]
    r, _ = request(server, "GET", "/api/desktop/status")
    assert r.status == 200 and captured == [["bin/desktop.sh", "status"]]


def test_a_launched_run_shows_as_starting_before_its_folder(fake, monkeypatch):
    # before the runner writes runs/<dir>/<id>/ it is starting, not missing: else the user starts a second billed run
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    app = ui.App(fake, operate=True)
    req = {
        "kind": "stage",
        "stage": "nurec",
        "params": {"CLIP_ID": "01234567-89ab-cdef-0123-456789abcdef"},
        "dry_run": True,
    }
    app.launch(req)
    wait_done(app)
    app.launch({**req, "dry_run": False})
    wait_done(app)
    started = app.launches.list()[0]
    r = app.run("nurec", LAUNCHED)  # the FakePopen launch prints RUN_ID=<LAUNCHED>
    assert r["info"]["status"] == "RUNNING" and r["info"]["starting"] is True and r["files"] == []
    assert r["launch"] == {"id": started["id"], "label": started["label"], "started": started["started"]}
    name = ulid_run(311, 0)
    fake.others["stepfunctions"].executions[NUREC_SM].append(
        {
            "name": name,
            "status": "RUNNING",
            "startDate": T0,
            "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-stage-nurec:{name}",
        }
    )
    x = ui.App(fake).run("nurec", name)
    assert x["info"]["starting"] is True and x["info"]["execution_arn"].endswith(f":{name}") and "launch" not in x
    assert x["execution"]["status"] == "RUNNING"
    # counted with the two running runs, so that nobody launches it again
    rec = ui.App(fake).step("reconstruction")
    assert [x["name"] for x in rec["folderless"] if x.get("starting")] == [name] and rec["counts"]["running"] == 3
    # a mistyped ID matches neither
    typo = ui.App(fake).run("nurec", ulid_run(312, 0))
    assert not typo["info"]["status"] and "launch" not in typo and "execution" not in typo


# --- Launch paths: Step Functions and Direct EC2 (bin/pipeline-run.sh stage <stage>, ORCH=0) ----------------------
def test_direct_ec2_runs_pipeline_run_sh_with_orch_0(fake, monkeypatch):
    """The CLI line has the session's --region and --profile: a terminal on another profile runs it on this account."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setenv("AWS_PROFILE", "operator")
    app = ui.App(fake, operate=True)
    req = {"kind": "stage", "stage": "alpasim", "path": "ec2", "params": OWN_SCENE_START, "types": "g7e.4xlarge"}
    shown = app.launch_preview(req)
    assert shlex.split(shown["command"]) == cli(
        "launch",
        "alpasim",
        "--orch",
        "ec2",
        *OWN_SCENE_WORDS,
        "--types",
        "g7e.4xlarge",
        "--region",
        "us-east-2",
        "--profile",
        "operator",
    )
    assert shown["params"] == OWN_SCENE_START
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.launch({**req, "dry_run": False})
    assert app.launch({**req, "dry_run": True})["command"] == shown["command"]
    wait_done(app)
    app.launch({**req, "dry_run": False})
    wait_done(app)
    dry, real = FakePopen.calls
    assert dry["cmd"] == real["cmd"] == ["bin/pipeline-run.sh", "stage", "alpasim"]
    assert dry["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in real["env"]
    for c in (dry, real):
        assert c["shell"] is False and c["cwd"] == ROOT and c["start_new_session"] is True
        assert c["env"]["AWS_PROFILE"] == "operator" and c["env"]["REGION"] == "us-east-2"
        assert {k: c["env"].get(k) for k in (*OWN_SCENE_START, "ORCH", "TYPES", "WAIT")} == {
            **OWN_SCENE_START,
            "ORCH": "0",
            "TYPES": "g7e.4xlarge",
            "WAIT": None,
        }  # followed to its end
    assert app.launches.list()[0]["run_id"] == LAUNCHED and app.launches.list()[0]["command"] == shown["command"]


def test_a_direct_ec2_launch_s_output_withholds_alpasim_result_lines_of_a_confidential_run(fake, monkeypatch):
    """A result block is one withheld line, also when reads split it. The decision is that of `pai runs logs` for the
    run of the RUN_ID= line: it fails closed before run.json, and a later RUN_ID= line (a plugin's hook can print one)
    changes neither the run nor the decision. A row after a \\r counts as in the CLI (flywheel-ops D9)."""
    from pipeline_cli.lib import bench as lib_bench
    from pipeline_cli.ui import common as ui_common

    record_line = "runtime-0-1  | 08:00:02.000 INFO:\tEval tables"
    reads = [  # the reads of bin/run-gpu.sh's log, one after the other
        ["runtime-0-1  | 08:00:01.000 INFO:\tAggregated metrics for r-1: {'offroad': '0.4242',"],
        ["runtime-0-1  |  'score': '0.4243'}", record_line, "runtime-0-1  | ┏━━┓"],
        ["runtime-0-1  | 50%\r│ offroad │ 0.4242 │", "runtime-0-1  | └──┘"],
    ]
    lines = [x for read in reads for x in read]
    record = run_key("alpasim", LAUNCHED, "run.json")
    spoof = f"RUN_ID={ulid_run(311, 0)}"  # in the runner log, after the launcher's declared line

    class Follow(FakePopen):
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            if kw["env"].get("DRY_RUN") != "1":
                self.stdout = iter(f"{x}\n" for x in (f"RUN_ID={LAUNCHED}", spoof, *lines, "instance i-0: terminated"))

    FakePopen.calls, said = [], []
    monkeypatch.setattr(subprocess, "Popen", Follow)
    req = {"kind": "stage", "stage": "alpasim", "path": "ec2", "params": OWN_SCENE_START}
    shown = [x.replace("\r", "") for x in lines]
    withheld = [ui_common.WITHHELD, record_line, ui_common.WITHHELD]
    for confidential, written, want, asked in (
        (False, False, withheld, []),
        (True, True, withheld, [f"alpasim/{LAUNCHED}"]),
        (False, True, shown, [f"alpasim/{LAUNCHED}"]),
    ):
        said.clear()
        fake.s3["gpu"].objects.pop(record, None)
        if written:
            fake.s3["gpu"].objects[record] = json.dumps({"stage": "alpasim", "run_id": LAUNCHED}).encode()
        monkeypatch.setattr(
            lib_bench,
            "lineage_confidential",
            lambda _r, d, rid, _doc=None, c=confidential: said.append(f"{d}/{rid}") or c,
        )
        app = ui.App(fake, operate=True)
        app.launch({**req, "dry_run": True})
        wait_done(app)
        app.launch({**req, "dry_run": False})
        wait_done(app)
        assert app.launches.list()[0]["lines"] == [f"RUN_ID={LAUNCHED}", spoof, *want, "instance i-0: terminated"]
        assert app.launches.list()[0]["run_id"] == LAUNCHED
        assert said == asked  # at most once per launch


def test_step_functions_takes_the_direct_ec2_keys_and_shows_its_cli_line(fake, monkeypatch):
    """No --orch in the CLI line: auto is the default. pipeline-run.sh returns after the start (WAIT=0)."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    app = ui.App(fake, operate=True)
    req = {"kind": "stage", "stage": "alpasim", "params": OWN_SCENE_START, "dry_run": True, "backend": "ec2"}
    for path in ("sfn", None):
        shown = app.launch_preview({**req, "path": path})
        assert shlex.split(shown["command"]) == cli(
            "launch", "alpasim", *OWN_SCENE_WORDS, "--backend", "ec2", "--region", "us-east-2"
        )
    app.launch(req)
    wait_done(app)
    (dry,) = FakePopen.calls
    assert dry["cmd"] == ["bin/pipeline-run.sh", "stage", "alpasim"]
    assert {k: dry["env"].get(k) for k in (*OWN_SCENE_START, "BACKEND", "WAIT", "ORCH")} == {
        **OWN_SCENE_START,
        "BACKEND": "ec2",
        "WAIT": "0",
        "ORCH": None,
    }
    # Validate's rules stop the launch before anything runs, on both paths
    FakePopen.calls = []
    for path in ("sfn", "ec2"):
        with pytest.raises(ui.BadKey, match="set the rollout start of a scene from your drives with START_OFFSET_US"):
            app.launch_preview(
                {
                    **req,
                    "path": path,
                    "backend": None if path == "ec2" else "ec2",
                    "params": {**OWN_SCENE_START, "WIZ_EXTRA": "++runtime.simulation_config.start_time_offset_us=1"},
                }
            )
    assert FakePopen.calls == []
    # the improve loop has no Direct EC2 path
    with pytest.raises(ui.BadKey, match="a stage only"):
        app.launch_preview({"kind": "improve", "path": "ec2", "params": {}})


def test_direct_ec2_takes_the_stage_keys_only(fake, monkeypatch):
    """The same keys as Step Functions (stages.OPERATOR_ONLY_ENV is empty), never the launcher's own switches."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    app = ui.App(fake, operate=True)
    spec = app.launch_spec()["stages"]
    assert not any("operator_only" in spec[stage] for stage in ui.stages.STAGES)
    direct = lambda params, **kw: app.launch_preview(
        {
            "kind": "stage",
            "stage": "alpasim",
            "path": "ec2",  # noqa: E731
            "params": params,
            **kw,
        }
    )["params"]
    every = {
        "NUREC_RUN": NR1,
        "WIZ_EXTRA": "a=1",
        "OPENSCENARIO": "s3://gpu-bucket/datasets/s/a.xosc",
        "OPENSCENARIO_TRACKS": "Lead:4",
        "DRIVER_CKPT_S3": "s3://gpu-bucket/datasets/drivers/sft-1/",
    }
    assert direct(every) == every
    rid = repo.layout().new_run_id(ms=1_800_000_000_000, rnd=5)  # a run reference as `launch alpasim` takes it
    assert direct({"NUREC_RUN": f"nurec/{rid.upper()}"}) == {"NUREC_RUN": rid}
    assert set(every) <= set(spec["alpasim"]["env"])
    for params, kw, err in (
        ({"ORCH": "1"}, {}, "unknown parameter"),
        ({"SCENE_SPLIT": "x.csv"}, {}, "unknown parameter"),
        ({"ALPASIM_DCGM_EXPORTER": "1"}, {}, "unknown parameter"),
        ({"DRIVER": "nope!"}, {}, "DRIVER="),
        ({"WIZ_EXTRA": "a\nb"}, {}, "control characters"),
        ({}, {"backend": "batch"}, "EC2 only"),
    ):
        with pytest.raises(ui.BadKey, match=err):
            direct(params, **kw)
    with pytest.raises(ui.BadKey, match="unknown parameter"):  # WIZ_EXTRA is AlpaSim's, not NuRec's
        app.launch_preview({"kind": "stage", "stage": "nurec", "path": "ec2", "params": {"WIZ_EXTRA": "a=1"}})
    assert FakePopen.calls == []


def test_the_form_has_no_field_for_a_key_that_only_the_launcher_sets(fake, monkeypatch):
    """PRESET_FILES (<name>=<sha256> of each --preset-file): a value sent anyway is refused before any process."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    app = ui.App(fake, operate=True)
    transfer = app.launch_spec()["stages"]["transfer"]
    assert "PRESET_FILES" in ui.stages.STAGES["transfer"]["env"]
    assert "PRESET_FILES" not in transfer["env"] and "PRESET" in transfer["env"]
    assert "PRESET_FILES" not in transfer["formats"] and "PRESET_FILES" not in transfer["lookups"]
    params = {"CLIPS": "s3://gpu-bucket/clips/a.mp4", "PRESET": "mine", "PRESET_FILES": "mine=" + "a" * 64}
    with pytest.raises(ui.BadKey, match="only the launcher sets it"):
        app.launch_preview({"kind": "stage", "stage": "transfer", "path": "ec2", "params": params})
    assert FakePopen.calls == []


def test_direct_ec2_is_refused_without_operate(fake, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    app = ui.App(fake)
    req = {"kind": "stage", "stage": "alpasim", "path": "ec2", "params": OWN_SCENE_START, "dry_run": True}
    with pytest.raises(ui.Forbidden, match="^read-only"):
        app.launch(req)
    assert FakePopen.calls == []


@pytest.mark.parametrize(
    "req",
    [
        {
            "kind": "stage",
            "stage": "nurec",
            "backend": "ec2",
            "types": "g6e.4xlarge g6e.8xlarge",
            "params": {"CLIP_ID": "01234567-89ab-cdef-0123-456789abcdef", "RESUME": "0", "HARVEST": "1"},
        },
        {"kind": "stage", "stage": "alpasim", "path": "ec2", "types": "g7e.4xlarge", "params": OWN_SCENE_START},
        # the Capacity reservation field: --reservation, sent as RESERVATION
        {
            "kind": "stage",
            "stage": "nurec",
            "reservation": "cr-0123456789abcdef0",
            "params": {"CLIP_ID": "01234567-89ab-cdef-0123-456789abcdef"},
        },
        # none: without one, also with instance types (RESERVATION=none)
        {
            "kind": "stage",
            "stage": "nurec",
            "reservation": "none",
            "types": "g6e.4xlarge",
            "params": {"CLIP_ID": "01234567-89ab-cdef-0123-456789abcdef"},
        },
        {
            "kind": "improve",
            "params": {"CLIP_ID": "01234567-89ab-cdef-0123-456789abcdef", "EPOCHS": "2", "NUREC_BACKEND": "batch"},
        },
    ],
)
def test_the_launch_form_s_command_starts_what_the_page_starts(fake, monkeypatch, cli_calls, req):
    """Through the CLI with a fake runner. WAIT=0 aside: the page follows a Step Functions run on the run's page."""
    from click.testing import CliRunner

    from pipeline_cli import cli as cli_root

    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    app = ui.App(fake, operate=True)
    words = shlex.split(app.launch_preview(req)["command"])[len(cli()) :]  # it carries the session's --region
    sent = app.launch({**req, "dry_run": True})["env"]
    wait_done(app)
    (page,) = FakePopen.calls
    r = CliRunner().invoke(cli_root.root, words)
    assert r.exit_code == 0, r.output
    (run,) = cli_calls
    assert run["argv"] == page["cmd"] and run["region"] == page["env"]["REGION"]
    want = {k: v for k, v in sent.items() if k != "WAIT"}
    assert run["options"] == {**want, "DRY_RUN": "1"} == {k: page["env"][k] for k in run["options"]}
    assert sent.get("RESERVATION") == req.get("reservation")


def test_a_start_in_a_capacity_reservation_names_it_and_no_default_types(fake, tmp_path, monkeypatch):
    """[global] gpu_reservation is the field's default. A reservation sets the type with no Spot: no default types."""
    rid = "cr-0123456789abcdef0"
    toml = tmp_path / "pai.toml"
    toml.write_text(f'[global]\ngpu_reservation = "{rid}"\n')
    monkeypatch.setenv("PAI_CONFIG", str(toml))
    app = ui.App(fake, operate=True)
    assert app.launch_spec()["reservation"] == rid
    req = {"kind": "stage", "stage": "nurec", "params": {"CLIP_ID": "01234567-89ab-cdef-0123-456789abcdef"}}
    preview = app.launch_preview(req)
    assert preview["reservation"] == rid and preview["types"] == []
    preview = app.launch_preview({**req, "reservation": "none"})
    assert preview["reservation"] == "" and preview["types"] and "--reservation none" in preview["command"]


# --- Ingest: the upload commands and an upload from a path on this computer (--operate) ---------------------------
def test_the_ingest_station_s_upload_commands_carry_the_contract_bucket_and_region(fake, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "operator")
    fake.src_region = "us-west-2"
    up = ui.App(fake).step("ingest")["upload"]
    cmds = up["video"] + up["recording"]
    # no aws s3 cp line: an upload goes only with its records
    assert all(c.startswith(CLI) and c.endswith(" --profile operator") and "us-west-2" in c for c in cmds), cmds
    # only what the operator alone knows stays a placeholder
    assert {p for c in cmds for p in re.findall(r"<[^>]+>", c)} == {
        "<camera>",
        "<rig.yaml>",
        "<vehicle>",
        "<video.mp4>",
        "<dir>",
    }


@pytest.fixture
def local_drive(tmp_path):
    """A video, a recording folder, a text file, an empty folder, a PhysicalAI-AV download and three symbolic links."""
    (tmp_path / "front_cam.mp4").write_bytes(b"v")
    (tmp_path / "rec/bag").mkdir(parents=True)
    (tmp_path / "rec/bag/bag.db3").write_bytes(b"d")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "empty").mkdir()
    (tmp_path / "datasets--nvidia--PhysicalAI-Autonomous-Vehicles").mkdir()
    (tmp_path / "datasets--nvidia--PhysicalAI-Autonomous-Vehicles/front_cam.mp4").write_bytes(b"v")
    (tmp_path / "link.mp4").symlink_to(tmp_path / "front_cam.mp4")
    (tmp_path / "links").mkdir()
    (tmp_path / "links/bag.db3").symlink_to(tmp_path / "rec/bag/bag.db3")
    (tmp_path / "via").symlink_to(tmp_path / "rec")
    return tmp_path


def test_ingest_uploads_a_local_path_after_a_passing_dry_run(fake, monkeypatch, local_drive):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    fake.src_region = "us-west-2"
    app = ui.App(fake, operate=True)
    video = {
        "path": str(local_drive / "front_cam.mp4"),
        "source": "own",
        "camera": "front",
        "drive": "d2-own",
        "dry_run": False,
    }
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.ingest(video)
    app.ingest({**video, "dry_run": True})
    wait_done(app)
    app.ingest(video)
    wait_done(app)
    rec = {"path": str(local_drive / "rec"), "source": "own", "vehicle": "van01", "dry_run": True}
    app.ingest(rec)
    wait_done(app)
    dry, real, rec_dry = FakePopen.calls
    assert dry["cmd"] == real["cmd"] == rec_dry["cmd"] == [sys.executable, "-I", "bin/data_upload.py"]
    assert dry["env"]["DRY_RUN"] == rec_dry["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in real["env"]
    for c in (dry, real, rec_dry):  # values in the environment, the data lake's region, no shell
        assert (
            c["shell"] is False
            and c["cwd"] == ROOT
            and c["env"]["SOURCE"] == "own"
            and c["env"]["REGION"] == "us-west-2"
        )
    assert (real["env"]["FILE"], real["env"]["CAMERA"], real["env"]["DRIVE"]) == (video["path"], "front", "d2-own")
    assert (rec_dry["env"]["DIR"], rec_dry["env"]["VEHICLE"], rec_dry["env"]["FILE"]) == (rec["path"], "van01", "")
    # the rig check runs on the UI's own Python (it has rosbags and apsw), not any python3 on PATH
    assert rec_dry["env"]["PYTHON"] == sys.executable
    started = [x for x in app.launches.list() if not x["dry_run"]]
    assert [(x["label"], x["ingest"], x["drive"]) for x in started] == [(f"{CLI} data upload", "video", "d2-own")]
    assert fake.calls == []  # the launcher does the upload: the page calls no AWS API for it


@pytest.mark.parametrize(
    "req",
    [
        {"path": "front_cam.mp4", "source": "own", "camera": "front", "dry_run": True},  # a relative path
        {"path": "LOCAL/front_cam.mp4", "source": "own", "camera": "front", "drive": "bad.drive", "dry_run": True},
        {"path": "LOCAL/front_cam.mp4", "source": "own", "camera": "front", "drive": "-d2", "dry_run": True},
        {"path": "LOCAL/front_cam.mp4", "camera": "front", "rig": "LOCAL/notes.txt", "dry_run": True},
        {"path": "LOCAL/front_cam.mp4", "source": "own", "dry_run": True},  # no camera
        {"path": "LOCAL/front_cam.mp4", "source": "own", "camera": "front", "start": "today", "dry_run": True},
        {"path": "LOCAL/none.mp4", "source": "own", "camera": "front", "dry_run": True},  # no such file
        {"path": "LOCAL/notes.txt", "source": "own", "camera": "front", "dry_run": True},  # not an .mp4
        {"path": "LOCAL/front_cam.mp4", "source": "own", "camera": "front", "mount": "kit-m001", "dry_run": True},
        {"path": "LOCAL/empty", "source": "own", "vehicle": "van01", "dry_run": True},  # no recording file
        {"path": "LOCAL/rec", "dry_run": True},  # no rig, vehicle or mount
        {"path": "LOCAL/rec", "rig": "LOCAL/none.yaml", "dry_run": True},
        {"path": "LOCAL/rec", "source": "own", "vehicle": "van01", "camera": "front", "dry_run": True},
        {"path": "LOCAL/rec", "source": "physicalai-av", "vehicle": "van01", "dry_run": True},
        {
            "path": "LOCAL/datasets--nvidia--PhysicalAI-Autonomous-Vehicles/front_cam.mp4",
            "source": "own",
            "camera": "front",
            "dry_run": True,
        },
        {"path": "LOCAL/link.mp4", "source": "own", "camera": "front", "dry_run": True},  # links are not followed
        {"path": "LOCAL/links", "source": "own", "vehicle": "van01", "dry_run": True},
        {"path": "LOCAL/via/bag", "source": "own", "vehicle": "van01", "dry_run": True},  # nor a linked folder above
        {"path": "LOCAL/front_cam.mp4\n", "source": "own", "camera": "front", "dry_run": True},
        {"path": "LOCAL/front_cam.mp4", "source": "own", "camera": "front", "dry_run": "yes"},
        {
            "path": "LOCAL/front_cam.mp4",
            "source": "own",
            "camera": "front",
            "dry_run": True,
            "env": {"AWS_PROFILE": "x"},
        },
    ],
)
def test_ingest_input_is_checked_before_anything_runs(fake, monkeypatch, local_drive, req):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    req = {k: v.replace("LOCAL", str(local_drive)) if isinstance(v, str) else v for k, v in req.items()}
    with pytest.raises(ui.BadKey) as e:
        ui.App(fake, operate=True).ingest(req)
    assert FakePopen.calls == []
    if "PhysicalAI" in req["path"]:  # PhysicalAI-AV gets the documented route instead
        assert "launch nurec --clip-id <uuid>" in str(e.value)


def test_the_ingest_route_keeps_the_page_s_checks_and_needs_operate(server, monkeypatch, local_drive):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    body = json.dumps(
        {"path": str(local_drive / "front_cam.mp4"), "source": "own", "camera": "front", "dry_run": True}
    ).encode()
    origin, js = f"http://127.0.0.1:{server.port}", "application/json"
    for headers in (
        {"Content-Type": js},
        {"Origin": "http://evil.example", "Content-Type": js},
        {"Origin": origin, "Content-Type": "text/plain"},
        {"Origin": origin, "Content-Type": js, "Sec-Fetch-Site": "cross-site"},
        {"Origin": origin, "Content-Type": js, "Host": "evil.example:8765"},
        {"Origin": origin, "Content-Type": js},
    ):  # the last: the UI without --operate
        r, data = request(server, "POST", "/api/ingest", headers, body)
        assert r.status == 403, headers
    assert b"read-only" in data and FakePopen.calls == []
    server.app.operate = True
    r, data = request(server, "POST", "/api/ingest", {"Origin": origin, "Content-Type": js}, body)
    assert r.status == 200 and json.loads(data)["launch"]["label"] == f"{CLI} data upload (dry run)"


# --- Search: search query from the Search station (--operate) ----------------------------------------------------
SEARCH_RT = ulid_run(313, 0)  # a search on the search runtime


class SearchPopen(FakePopen):
    """bin/search.sh query's output: the first line names the path. RUN_ID= comes only from a real run."""

    def __init__(self, cmd, **kw):
        super().__init__(cmd, **kw)
        e = kw["env"]
        path, rid = ("instance", R_DIRECT) if e.get("QUERY_CLIP") else ("runtime", SEARCH_RT)
        self.stdout = iter(
            [f"search ({path}): k={e['K']} mode={e['MODE']}\n"]
            + ([] if e.get("DRY_RUN") == "1" else [f"RUN_ID={rid}\n"])
        )


def test_the_search_station_s_commands_carry_the_data_lake_region_and_profile(fake, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "operator")
    fake.src_region = "us-west-2"
    s = ui.App(fake).step("search")["search"]
    assert s["text"] == f"{CLI} search query '<text>' --src-region us-west-2 --profile operator"
    assert s["example"] == (
        f"{CLI} search query --query-clip {shlex.quote(s['example_placeholder'])} "
        "--src-region us-west-2 --profile operator"
    )
    # the form's rules are search query's own (containers/search/query.py), not a copy
    assert (s["max_query"], s["max_k"], s["modes"]) == (ui.QS.MAX_QUERY, ui.QS.MAX_K, list(ui.QS.MODES))
    assert re.fullmatch(s["example_re"], ck(1, 3)) and not re.fullmatch(s["example_re"], "clips/d1/a/c.mp4")
    assert s["guard_min"] == ui.RECORDLESS[("lake", "search-query")][2]
    # the index's setup fields, cameras in a rig's order (front first)
    assert [f["field"] for f in s["setup"]] == list(ui.QS.clip_index.SETUP_FIELDS)
    assert s["setup"][0]["values"] == list(ui.QS.clip_index.NCORE_CAMERAS)


def test_the_search_station_warns_while_the_search_runtime_is_not_deployed(fake):
    """Without search-runtime/runtime-arn, search query falls back to a billed search instance."""
    fake.src_region = "us-west-2"
    s = ui.App(fake).step("search")["search"]
    assert s["runtime"] is False and s["runtime_steps"] == [
        f"{CLI} cache fill --models cosmos_embed1_448p --region us-east-2",
        f"{CLI} infra deploy PhysicalAiAutoSearchRuntime --region us-west-2",
    ]
    assert {"Name": "/pai-auto/search-runtime/runtime-arn"} in fake.ssm.calls
    fake.ssm.params["/pai-auto/search-runtime/runtime-arn"] = (
        f"arn:aws:bedrock-agentcore:us-west-2:{ACCOUNT}:runtime/pai_auto_clip_search-AbCdE12345"
    )
    assert ui.App(fake).step("search")["search"]["runtime"] is True
    assert {name for _, name in fake.calls} <= {
        "get_parameter",
        "list_objects_v2",
        "get_object",
        "head_object",
        "describe_instances",
        "get_caller_identity",
    }


def test_the_search_station_says_when_there_is_no_index_yet(fake):
    """bin/search.sh's mark: a search_result.json of `search embed` that names the live index. Nothing else counts."""
    search_run(fake, ulid_run(81), d="search")
    search_run(fake, SQ, {"query": "rain", "hits": []})
    search_run(
        fake, ulid_run(82), {"query": "a vehicle", "hits": [], "timing": {"clips": 3, "embedded": 3}}, d="search"
    )
    assert ui.App(fake).step("search")["search"]["indexed"] is False
    rid = ulid_run(83)
    search_run(fake, rid, {"query": "a vehicle", "hits": [], "index": ui.LIVE_INDEX}, d="search")
    # from its final status record: its result file is its record
    final_record(fake, "search", rid)
    app = ui.App(fake)
    assert app.step("search")["search"]["indexed"] is True
    info = app.run("search", rid, "lake")["info"]
    assert (info["record"], info.get("record_written")) == ("search_result.json", True)
    del fake.s3["lake"].objects[layout.status_key("search", rid)]  # the same run from its folder alone
    assert ui.App(fake).step("search")["search"]["indexed"] is True


def test_a_text_search_runs_search_query_after_a_passing_dry_run(fake, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", SearchPopen)
    fake.src_region = "us-west-2"
    app = ui.App(fake, operate=True)
    req = {"query": 'rain "at" $night', "k": 5, "mode": "keyword", "filter": "tag_weather=rain|snow", "dry_run": False}
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.search(req)
    app.search({**req, "dry_run": True})
    wait_done(app)
    # DRY_RUN=1 to the script, no AWS call from the page
    assert fake.calls == [] and FakePopen.calls[0]["env"]["DRY_RUN"] == "1"
    dry = app.launches.list()[0]
    assert (dry["backend"], dry["run_id"]) == ("runtime", None)  # the confirmation names the dry run's path
    app.search(req)
    wait_done(app)
    d, real = FakePopen.calls
    assert d["cmd"] == real["cmd"] == ["bin/search.sh", "query"] and "DRY_RUN" not in real["env"]
    for c in (d, real):
        assert c["shell"] is False and c["cwd"] == ROOT and c["env"]["REGION"] == "us-west-2"
    assert {k: real["env"].get(k) for k in ("QUERY", "QUERY_CLIP", "K", "MODE", "FILTER", "SAME_DRIVE")} == {
        "QUERY": 'rain "at" $night',
        "QUERY_CLIP": None,
        "K": "5",
        "MODE": "keyword",
        "FILTER": "tag_weather=rain|snow",
        "SAME_DRIVE": None,
    }
    started = app.launches.list()[0]
    assert (started["label"], started["search"], started["backend"], started["run_id"]) == (
        f"{CLI} search query",
        True,
        "runtime",
        SEARCH_RT,
    )
    assert fake.calls == []


def test_an_example_search_goes_as_query_clip_in_vector_mode(fake, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", SearchPopen)
    app = ui.App(fake, operate=True)
    req = {"example": ck(2, 0), "same_drive": True, "k": 3, "dry_run": True}
    app.search(req)
    wait_done(app)
    app.search({**req, "dry_run": False})
    wait_done(app)
    _, real = FakePopen.calls
    assert {k: real["env"].get(k) for k in ("QUERY", "QUERY_CLIP", "K", "MODE", "SAME_DRIVE")} == {
        "QUERY": None,
        "QUERY_CLIP": req["example"],
        "K": "3",
        "MODE": "vector",
        "SAME_DRIVE": "1",
    }
    started = app.launches.list()[0]
    assert (started["backend"], started["run_id"]) == ("instance", R_DIRECT)


def test_search_runs_its_check_first_and_asks_before_a_search_instance():
    """Every path but the search runtime asks first, also one that the check did not name."""
    js = page_js(ui)
    run = js[js.index("async function runSearch(") :]
    run = run[: run.index("\n}\n")]
    check, ask = run.index("dry_run: true})"), run.index('if (chk.backend !== "runtime") {')
    assert check < run.index("chk.exit_code !== 0") < ask < run.index("confirmDialog(") < run.index("dry_run: false})")
    assert run.index("if (!ok) {") < run.index("dry_run: false})")
    sec = js[js.index("function searchSection(") : js.index("function syncLaunches(")]
    assert "goBtn.disabled = ro ||" in sec and "const dis = off || ro;" in sec and "disabled: dis || null" in sec
    # the chip's × changes only the page: read-only keeps it on, so that a Find similar clip never sticks
    x_btn = sec[sec.index('class: "quiet se-x"') :]
    assert "disabled" not in x_btn[: x_btn.index("}}")]


@pytest.mark.parametrize(
    "req",
    [
        {"query": "rain", "example": "clips/d1/a/c.mp4", "dry_run": True},  # both
        {"dry_run": True},  # neither
        {"query": "", "example": "", "dry_run": True},
        {"query": "rain", "k": 0, "dry_run": True},  # K out of range
        {"query": "rain", "k": ui.QS.MAX_K + 1, "dry_run": True},
        {"query": "rain", "k": "10", "dry_run": True},
        {"query": "rain", "k": 1.5, "dry_run": True},
        {"example": "clips/d1/a/c.mp4", "mode": "keyword", "dry_run": True},  # an example is vector only
        {"query": "rain", "same_drive": True, "dry_run": True},  # SAME_DRIVE without an example
        {"query": "x" * (ui.QS.MAX_QUERY + 1), "dry_run": True},  # an over-long query
        {"query": "rain\nRUN_ID=" + ulid_run(1, 0), "dry_run": True},  # no line breaks
        {"query": "rain", "mode": "fuzzy", "dry_run": True},
        {"example": "raw/d1/a.mp4", "dry_run": True},  # a data lake clips/ key only
        {"example": "clips/d1/../a/c.mp4", "dry_run": True},
        {"query": "rain", "filter": "nope=1", "dry_run": True},  # tag_schema's filter syntax
        {"query": "rain", "dry_run": "yes"},
        {"query": "rain", "dry_run": True, "runtime": "0"},  # nothing but the form's keys
        {"filter": " , ", "dry_run": True},  # a filter alone needs a condition: never a listing of every clip
        {
            "filter": "camera=camera_front_wide_120fov",
            "mode": "keyword",
            "dry_run": True,
        },  # a filter alone: filter only
        {"filter": "camera=camera_front_wide_120fov", "same_drive": True, "dry_run": True},
    ],
)
def test_search_input_is_checked_before_anything_runs(fake, monkeypatch, req):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", SearchPopen)
    with pytest.raises(ui.BadKey):
        ui.App(fake, operate=True).search(req)
    assert FakePopen.calls == [] and fake.calls == []


def test_a_filter_on_a_field_of_the_tag_extension_is_taken_as_add_filter_offers_it(tmp_path, monkeypatch):
    # the command and Dry run check by the same schema: they take its values and refuse another
    ext = tmp_path / "tags.extension.json"
    zone = {"kind": "enum", "description": "where on the site", "values": {"gate": "the gate"}}
    ext.write_text(json.dumps({"fields": {"x_site_zone": zone}}))
    toml = tmp_path / "pai.toml"
    toml.write_text(f'[stages.search]\ntags_extension = "{ext}"\n')
    monkeypatch.setenv("PAI_CONFIG", str(toml))
    assert [f["values"] for f in ui.search_tags()["tags"] if f["field"] == "x_site_zone"] == [["gate", "unknown"]]
    assert ui.search_env({"query": "rain", "filter": "x_site_zone=gate"})["FILTER"] == "x_site_zone=gate"
    with pytest.raises(ui.BadKey):
        ui.search_env({"query": "rain", "filter": "x_site_zone=lava"})
    # a filter alone is mode filter: no QUERY, and no text in its command
    alone = ui.search_env({"filter": "x_site_zone=gate,camera=camera_front_wide_120fov"})
    assert alone == {"K": "10", "MODE": "filter", "FILTER": "x_site_zone=gate,camera=camera_front_wide_120fov"}
    assert ui.search_words(alone) == ["--filter", "x_site_zone=gate", "--camera", "camera_front_wide_120fov"]


def test_the_search_route_keeps_the_page_s_checks_and_needs_operate(server, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", SearchPopen)
    body = json.dumps({"query": "rainy night", "dry_run": True}).encode()
    origin, js = f"http://127.0.0.1:{server.port}", "application/json"
    for headers in (
        {"Content-Type": js},
        {"Origin": "http://evil.example", "Content-Type": js},
        {"Origin": origin, "Content-Type": "text/plain"},
        {"Origin": origin, "Content-Type": js, "Sec-Fetch-Site": "cross-site"},
        {"Origin": origin, "Content-Type": js, "Host": "evil.example:8765"},
        {"Origin": origin, "Content-Type": js},
    ):
        r, data = request(server, "POST", "/api/search", headers, body)
        assert r.status == 403, headers
    assert b"read-only" in data and FakePopen.calls == []
    server.app.operate = True
    r, data = request(server, "POST", "/api/search", {"Origin": origin, "Content-Type": js}, body)
    assert r.status == 200 and json.loads(data)["launch"]["label"] == f"{CLI} search query (dry run)"


# --- Cache: cache fill's builds, the manifest entries' state and the fill form (--operate) ------------------------
@pytest.mark.parametrize(
    "builds,want",
    [
        ([cache_build(3, "SUCCEEDED"), cache_build(2, "FAILED")], ("ok", "Succeeded", "Completed")),
        (
            [cache_build(3, "IN_PROGRESS", "BUILD", end=False), cache_build(2, "SUCCEEDED")],
            ("running", "Running", "Build"),
        ),
        ([cache_build(3, "FAILED", "BUILD")], ("failed", "Failed", "Build")),
        ([], None),
    ],
)
def test_the_cache_page_shows_the_newest_build_or_one_picked_by_id(monkeypatch, builds, want):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    app = ui.App(cache_aws(builds))
    v = app.cache_view()
    if want is None:
        assert v["build"] is None and v["builds"] == [] and v["project"] == CACHE_PROJECT
        return
    b = v["build"]
    assert (b["lamp"], b["word"], b["phase"]) == want and b["id"] == builds[0]["id"]
    assert b["params"] == {"MODELS": "default", "FILL": "all"}  # never the secret variable
    assert b["logs_url"] == builds[0]["logs"]["deepLink"] and b["build_url"].startswith(
        "https://us-east-2.console.aws.amazon.com/codesuite/codebuild/projects/pai-auto-cache-fill/build/"
    )
    assert [x["id"] for x in v["builds"]] == [x["id"] for x in builds]
    assert f"{CLI} cache status --build {b['id']} --region us-east-2" in [c["cmd"] for c in v["commands"]]
    assert app.cache_view(builds[-1]["id"])["build"]["id"] == builds[-1]["id"]
    # another project's build or a non-ID is refused before any read
    for bad in ("other-project:00000003-0000-4000-8000-000000000000", "pai-auto-cache-fill:x; rm -rf /"):
        with pytest.raises(ui.BadKey):
            app.cache_view(bad)


def test_cache_contents_are_cached_stale_or_missing_from_the_fill_markers_and_the_ecr_tags(monkeypatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    m, tags = cache_lib.manifest(), ui.alpasim_cache_tags()
    # the tags that the runners pull and the ECR lifecycle keeps (stacks/base_stack.py)
    from stacks import base_stack

    assert sorted(tags.values()) == sorted(base_stack.alpasim_pinned_tags())
    curator = base_stack.curator_pinned_tags()  # the tags run_curate.sh pulls
    scenario = m["images"]["scenario"]  # FakeECR gives its repository the tags of alpasim-base
    aws = cache_aws(
        markers=[f"alpamayo1_5@{m['models']['alpamayo1_5']['revision']}", "instant_nurec@" + "0" * 40],
        tags=[tags["run_alpasim"], m["alpasim_images"]["run_alpagym"][:12] + "-nodcgm", scenario["tag"]],
        curator=curator,
    )
    v = ui.App(aws).cache_view()
    models = {x["key"]: x for x in v["contents"]["models"]}
    assert models["alpamayo1_5"]["state"] == "cached" and models["alpamayo1_5"]["filled"]
    assert models["instant_nurec"]["state"] == "stale" and models["instant_nurec"]["found"] == ["0" * 40]
    assert models["cosmos_reason2_8b"]["state"] == "missing" and set(models) == set(m["models"])
    images = {x["name"]: x for x in v["contents"]["images"]}
    assert images["run_alpasim"]["state"] == "cached" and images["run_alpasim"]["size"] == 5 << 30
    assert images["run_alpagym"]["state"] == "stale"
    (cur,) = v["contents"]["curator"]
    assert (cur["name"], cur["state"], cur["tag"], cur["ref"]) == (
        "run_curate",
        "cached",
        curator[0],
        m["curator_images"]["run_curate"]["ref"],
    )
    # the scenario image at its stacks/pins.py tag. Only another tag is stale
    (sc,) = v["contents"]["scenario"]
    assert (sc["name"], sc["state"], sc["tag"]) == ("scenario", "cached", scenario["tag"])
    assert v["contents"]["scenario_repo"] == scenario["repo"]
    (old,) = ui.App(cache_aws(tags=["0" * 12])).cache_view()["contents"]["scenario"]
    assert (old["state"], old["found"]) == ("stale", ["0" * 12])
    # the fill lines fill only what is not at its pin
    missing = [k for k in m["models"] if k != "alpamayo1_5"]
    cmds = [c["cmd"] for c in v["commands"]]
    assert f"{CLI} cache fill --models {','.join(missing)} --fill models --region us-east-2" in cmds
    assert not any("--fill curator" in c or "--fill scenario" in c for c in cmds)
    # no ECR repository: every image is missing and the page says why
    v = ui.App(cache_aws(tags=None, curator=None)).cache_view()
    c = v["contents"]
    states = {x["state"] for x in c["images"] + c["curator"] + c["nurec"]}
    assert states == {"missing"} and len(c["nurec"]) == 2
    # the scenario stack has its own gate ([stages.scenario] enabled = true): no repository gives no row and no error
    assert c["scenario"] == [] and not any(scenario["repo"] in e for e in c["errors"])
    # each NuRec image names who pulls it: an AlpaSim-only operator fills the run image too
    run, tools = (x["used_by"] for x in c["nurec"])
    assert "run_alpasim.sh (`launch alpasim`)" in run and "`launch alpasim-env`" in run and "alpasim-drive" in run
    assert tools == "run_nurec.sh (`launch nurec`)"
    # the stage pages name them. AlpaSim pulls the run image for a NuRec scene only
    from pipeline_cli.ui import app_launch

    assert any(x.endswith("(built from NuRec's source, for a NuRec scene)") for x in app_launch.stage_images("alpasim"))
    assert any(x.endswith("(built from NuRec's source)") for x in app_launch.stage_images("nurec"))
    assert f"ECR {ui.CURATOR_REPO} does not exist: deploy PhysicalAiAutoBase" in v["contents"]["errors"]
    # an image fill stops without its repository (bin/cache_fill.py), so the page offers the deploy instead
    cmds = [c["cmd"] for c in v["commands"]]
    assert not any(f"--fill {f}" in x for x in cmds for f in ("curator", "nurec", "scenario"))
    assert all(x["no_repo"] for x in c["nurec"])
    # empty repositories: the images are missing and their fills are offered
    cmds = [c["cmd"] for c in ui.App(cache_aws(tags=(), curator=())).cache_view()["commands"]]
    assert f"{CLI} cache fill --fill curator --region us-east-2" in cmds
    assert f"{CLI} cache fill --fill nurec --region us-east-2" in cmds
    assert f"{CLI} cache fill --fill scenario --region us-east-2" in cmds


def test_the_cache_page_says_how_to_deploy_the_fill_stack(monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "operator")
    aws = cache_aws(deployed=False)
    v = ui.App(aws).cache_view()
    assert v["project"] is None and v["build"] is None and v["commands"] == []
    assert v["deploy"]["commands"] == [
        f"{CLI} infra deploy PhysicalAiAutoCacheFill --region us-east-2 --profile operator"
    ]
    assert not any(s == "codebuild" for s, _ in aws.calls)


def test_the_cache_page_shows_the_data_lake_side_and_opens_its_builds(monkeypatch):
    """The data-lake side (PhysicalAiAutoLakeCacheFill in --src-region): word lists by fill marker, the caption image at
    the deployed tag, and its builds. The newest build of either side is the Last fill."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    lake_m = cache_lib.manifest()["lake"]
    (key,) = lake_m["models"]
    img = lake_m["images"]["caption"]
    gpu_b, lake_b = cache_build(3, "SUCCEEDED"), cache_build(5, "SUCCEEDED", project=LAKE_CACHE_PROJECT, models=key)
    side = {"builds": [lake_b], "markers": [f"{key}@{lake_m['models'][key]['revision']}"], "tag": img["tag"]}
    app = ui.App(cache_aws([gpu_b], lake={**side, "caption": [img["tag"]]}))
    v = app.cache_view()
    lake = v["lake"]
    assert (lake["project"], lake["region"], [b["id"] for b in lake["builds"]]) == (
        LAKE_CACHE_PROJECT,
        "us-east-2",
        [lake_b["id"]],
    )
    (m,) = lake["models"]
    assert (m["key"], m["state"], m["tar"]) == (key, "cached", lake_m["models"][key]["key"])
    assert (lake["image"]["state"], lake["image"]["tag"], lake["image"]["pinned"]) == ("cached", img["tag"], img["tag"])
    cmds = [c["cmd"] for c in v["commands"]]
    assert f"{CLI} cache fill --region us-east-2 --src-region us-east-2" in cmds
    # the newest build leads (the data-lake #5 after the GPU #3), with its status line in --src-region
    assert (v["side"], v["build"]["id"], v["last"]["id"], v["last"]["label"]) == (
        "lake",
        lake_b["id"],
        lake_b["id"],
        "Data-lake side",
    )
    assert f"{CLI} cache status --build {lake_b['id']} --region us-east-2 --src-region us-east-2" in cmds
    assert app.cache_view(lake_b["id"])["build"]["id"] == lake_b["id"]
    # a GPU side build opens by its ID. The Last fill stays the newest
    w = app.cache_view(gpu_b["id"])
    assert (w["side"], w["build"]["id"], w["last"]["id"]) == ("gpu", gpu_b["id"], lake_b["id"])
    assert f"{CLI} cache status --build {gpu_b['id']} --region us-east-2" in [c["cmd"] for c in w["commands"]]
    # nothing filled and no image at the deployed tag: a fill line of that side's keys only
    v = ui.App(cache_aws([gpu_b], lake={"tag": "0123456789ab", "caption": []})).cache_view()
    assert (v["lake"]["models"][0]["state"], v["lake"]["image"]["state"]) == ("missing", "missing")
    assert f"{CLI} cache fill --models {key} --region us-east-2 --src-region us-east-2" in [
        c["cmd"] for c in v["commands"]
    ]
    # not deployed: the side's deploy, no build read
    v = ui.App(cache_aws([gpu_b])).cache_view()
    assert v["lake"]["project"] is None and v["lake"]["builds"] == [] and v["lake"]["image"] is None
    assert v["lake"]["deploy"]["commands"] == [f"{CLI} infra deploy PhysicalAiAutoLakeCacheFill --region us-east-2"]
    # its page line names no setting, so its fix does
    assert v["lake"]["deploy"]["text"] == f"It needs {cache_lib.SIDES['lake']['setting']}; then deploy it."
    assert not any("--src-region" in c["cmd"] for c in v["commands"])


def test_with_only_the_data_lake_side_the_cache_page_leads_with_its_build(monkeypatch):
    """The GPU side is off by default (-c cacheFill): it gives only its deploy. A data-lake side that cannot be read
    shows its error, and the GPU side still shows."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    (key,) = cache_lib.manifest()["lake"]["models"]
    lake_b = cache_build(5, "SUCCEEDED", project=LAKE_CACHE_PROJECT, models=key)
    aws = cache_aws(deployed=False, lake={"builds": [lake_b]})
    aws.src_region = "us-west-2"
    v = ui.App(aws).cache_view()
    assert (v["project"], v["side"], v["build"]["id"], v["lake"]["region"]) == (None, "lake", lake_b["id"], "us-west-2")
    assert v["deploy"]["commands"] == [f"{CLI} infra deploy PhysicalAiAutoCacheFill --region us-east-2"]
    cmds = [c["cmd"] for c in v["commands"]]
    assert f"{CLI} cache fill --models {key} --region us-east-2 --src-region us-west-2" in cmds
    assert f"{CLI} cache status --build {lake_b['id']} --region us-east-2 --src-region us-west-2" in cmds
    # the data-lake side cannot be read: its error, not the page's
    gpu_b = cache_build(3, "SUCCEEDED")
    app = ui.App(cache_aws([gpu_b], lake={}))
    either = app.fill_project

    def denied(side):
        if side == "lake":
            raise ClientError("AccessDeniedException")
        return either(side)

    monkeypatch.setattr(app, "fill_project", denied)
    v = app.cache_view()
    assert v["side"] == "gpu" and v["build"]["id"] == gpu_b["id"]
    assert v["lake"]["unread"] is True and v["lake"]["deploy"] is None
    assert v["lake"]["errors"] == ["AccessDeniedException: could not read the data-lake side of the cache in us-east-2"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_missing_cache_entry_that_runs_need_is_a_caution():
    # the head and Cache facts count it so. Another missing entry is idle, and Not deployed on an undeployed side
    js = (ui.STATIC / "js" / "ops.js").read_text()
    fn = js[js.index("const CACHE_STATE = ") : js.index("const CACHE_MODE = ")]
    prog = f"const cacheState = new Function('IMAGE_DIFFERS', {json.dumps(fn + '; return cacheState;')})('differs');"
    prog += "console.log(JSON.stringify([['missing', false, true], ['missing', false, false], ['missing', true, true],"
    prog += " ['cached', false, true]].map((x) => cacheState(...x))));"
    got = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert got == [["caution", "Missing"], ["idle", "Missing"], ["inactive", "Not deployed"], ["ok", "Cached"]]
    rows = js[js.index("const rows0 = ") : js.index("const order = rows0")]
    assert "state(m.state, off, m.default)" in rows and rows.count("state(i.state, off, true)") == 2  # images, NuRec


def test_the_cache_page_puts_the_deployed_sides_first_and_bills_only_them(monkeypatch):
    """An undeployed GPU side names its pai.toml setting, never a -c gate. Each head counts its side's missing entries
    that runs need. A checkout that pins another caption tag than the deployed one is a caution with two lines: deploy
    PhysicalAiAutoIngest in the data-lake region, then a data-lake fill (FILL=all builds the caption image)."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    lake_m = cache_lib.manifest()["lake"]
    (key,) = lake_m["models"]
    pinned = lake_m["images"]["caption"]["tag"]
    lake_b = cache_build(5, "SUCCEEDED", project=LAKE_CACHE_PROJECT, models=key)
    marks = [f"{key}@{lake_m['models'][key]['revision']}"]
    full = {"builds": [lake_b], "markers": marks, "tag": pinned, "caption": [pinned]}
    aws = cache_aws(deployed=False, lake=full)
    aws.src_region = "us-west-2"
    v = ui.App(aws).cache_view()
    assert v["order"] == ["lake", "gpu"]
    assert v["heads"] == [
        {"side": "lake", "label": "Data-lake side", "kind": "ok", "word": "Everything pinned is cached"},
        {"side": "gpu", "label": "GPU side", "kind": "inactive", "word": "Not deployed"},
    ]
    assert v["setting"] == cache_lib.SIDES["gpu"]["setting"] and v["deploy"]["text"] == "Set it, then deploy it:"
    assert v["deploy"]["commands"] == [f"{CLI} infra deploy PhysicalAiAutoCacheFill --region us-east-2"]
    assert v["billed"] == (
        "Each fill starts a billed CodeBuild build that writes to the data lake's models/ and ECR in us-west-2."
    )
    assert [c["kind"] for c in v["commands"]] == ["read"]  # the build's cache status only: no fill line
    assert v["nothing"] == "Nothing to fill: every data-lake entry is cached."
    # both sides: the GPU side misses its defaults, the data-lake side has every entry
    v = ui.App(cache_aws([cache_build(3, "SUCCEEDED")], lake=full)).cache_view()
    c = v["contents"]
    # the NuRec images count: the NuRec stages and AlpaSim on a NuRec scene pull them
    need = sum(m["default"] and m["state"] == "missing" for m in c["models"]) + sum(
        i["state"] == "missing" for i in c["images"] + c["nurec"]
    )
    assert v["order"] == ["gpu", "lake"] and need
    assert [(x["side"], x["kind"], x["word"]) for x in v["heads"]] == [
        ("gpu", "caution", f"{need} missing that runs need"),
        ("lake", "ok", "Everything pinned is cached"),
    ]
    assert v["billed"] == (
        "Each fill starts a billed CodeBuild build on each side that it fills: they write to the artifacts bucket's "
        "cache/ and ECR in us-east-2, and to the data lake's models/ and ECR in us-east-2."
    )
    assert v["nothing"] is None and v["commands"][0]["kind"] == "fill"
    # the deployed tag is cached, but the checkout pins another
    moved = cache_aws(deployed=False, lake={**full, "tag": "0123456789ab", "caption": ["0123456789ab"]})
    moved.src_region = "us-west-2"
    v = ui.App(moved).cache_view()
    assert v["lake"]["image"]["state"] == "differs"
    assert v["heads"][0] == {
        "side": "lake",
        "label": "Data-lake side",
        "kind": "caution",
        "word": ui.CACHE_IMAGE_DIFFERS,
    }
    assert ui.CACHE_IMAGE_DIFFERS == "Caption image: checkout differs"
    # the row and the side's count say it as the head does
    assert f'const IMAGE_DIFFERS = "{ui.CACHE_IMAGE_DIFFERS}";' in (ui.STATIC / "js" / "ops.js").read_text()
    deploy, fill = [x for x in v["commands"] if x["kind"] != "read"]
    assert (deploy["kind"], fill["kind"]) == ("deploy", "fill") and v["nothing"] is None
    assert deploy["say"] == (
        f"Data-lake side: deploy PhysicalAiAutoIngest first. It moves the caption job to the checkout's tag {pinned}; "
        "until the fill below ends, caption jobs store nothing"
    )
    assert deploy["cmd"] == f"{CLI} infra deploy PhysicalAiAutoIngest --region us-west-2"
    assert fill["say"] == (
        "Then fill the data-lake side: its word lists are cached and skipped, so the build makes only the caption "
        "image at that tag"
    )
    assert fill["cmd"] == f"{CLI} cache fill --models {key} --region us-east-2 --src-region us-west-2"
    assert "--yes" not in deploy["cmd"] + fill["cmd"]
    # bin/cache_fill.py: the key selects the data-lake side only, where FILL=all (no --fill) builds the image
    launcher = load_module("pai_cache_fill", ROOT / "bin/cache_fill.py")
    words = shlex.split(fill["cmd"])
    assert "--fill" not in words
    assert launcher.selection(launcher.lists(), words[words.index("--models") + 1], "all")[0] == {"lake": key}


# js/ops.js fillSteps (the Fill section's lines) on the server's commands
FILL_STEPS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("function fillSteps");
const fillSteps = new Function("RUN_SAY", `${js.slice(at, js.indexOf("\n}\n", at) + 3)}; return fillSteps;`)("Run it.");
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((cmds) => fillSteps(cmds))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_fill_section_gives_the_deploy_first_and_one_fill_that_names_its_sides(monkeypatch, tmp_path):
    """Lines in run order. A caption image pinned at another tag gives the PhysicalAiAutoIngest deploy, then one fill of
    both sides when the GPU side misses entries too (a data-lake build would wait for the GPU side's). The GPU side's
    own lines come last. The billing note comes just before the fill line, and no line says how a plan runs (the ⓘ)."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    lake_m = cache_lib.manifest()["lake"]
    (key,) = lake_m["models"]
    marks = [f"{key}@{lake_m['models'][key]['revision']}"]
    moved = {"markers": marks, "tag": "0123456789ab", "caption": ["0123456789ab"]}
    pinned = lake_m["images"]["caption"]["tag"]
    view = lambda **kw: ui.App(cache_aws([cache_build(3, "SUCCEEDED")], **kw)).cache_view()  # noqa: E731
    v = view(lake=moved)
    c = v["contents"]
    defaults = [*(m for m in c["models"] if m["default"]), *c["images"]]
    assert {x["state"] for x in defaults} == {"missing"}
    both = v["commands"]
    # the GPU side holds its defaults: only the data-lake side has a fill
    w = view(
        lake=moved,
        markers=[f"{m['key']}@{m['revision']}" for m in c["models"] if m["default"]],
        tags=list(ui.alpasim_cache_tags().values()),
    )
    assert {x["state"] for x in (*(m for m in w["contents"]["models"] if m["default"]), *w["contents"]["images"])} == {
        "cached"
    }
    done = w["commands"]
    lake = ui.App(cache_aws(deployed=False, lake=moved)).cache_view()["commands"]
    plain = view(lake={**moved, "tag": pinned, "caption": [pinned]})["commands"]
    assert not any(x["kind"] == "deploy" for x in plain)
    deploy = f"{CLI} infra deploy PhysicalAiAutoIngest --region us-east-2"
    fill_both = f"{CLI} cache fill --region us-east-2 --src-region us-east-2"
    fill_lake = f"{CLI} cache fill --models {key} --region us-east-2 --src-region us-east-2"
    assert [x["cmd"] for x in both[:2]] == [deploy, fill_both]
    assert both[1]["say"] == (
        f"Then fill both sides: the GPU side's {len(defaults)} missing entries and the caption image at that tag"
    )
    assert fill_lake not in [x["cmd"] for x in both]
    assert [x["cmd"] for x in done[:2]] == [deploy, fill_lake] and fill_both not in [x["cmd"] for x in done]
    # the default fill gives its download size as the every-model line does, of the default models of both sides
    m = cache_lib.manifest()
    sizes = lambda keys, models: sum(models[k].get("approx_gb") or 0 for k in keys)  # noqa: E731
    took = sizes(m["default_models"], m["models"]) + sizes(lake_m["default_models"], lake_m["models"])
    every = sizes(m["models"], m["models"]) + sizes(lake_m["models"], lake_m["models"])
    # a whole fill also starts the Curator, NuRec and scenario builds that ECR lacks, named as in the dialog
    own = ", and in builds of their own the Curator image, the NuRec images and the scenario preview image"
    assert plain[0] == {
        "say": f"Both sides: the default models (about {took:g} GB), the word lists and the images{own}",
        "cmd": fill_both,
        "kind": "fill",
    }
    (all_line,) = [x for x in plain if "--models all" in x["cmd"]]
    assert all_line["say"].startswith(f"Both sides: every model of the manifest (about {every:g} GB")
    assert all_line["say"].endswith(f") and the images{own}")
    # each fill line names its side, and the GPU side's own lines (no --src-region) come last
    sides = (
        "Both sides: ",
        "GPU side: ",
        "Data-lake side only: ",
        "Then fill both sides: ",
        "Then fill the data-lake side: ",
    )
    for cmds in (both, done, lake, plain):
        fills = [x for x in cmds if x["kind"] == "fill"]
        gpu = ["--src-region" not in x["cmd"] for x in fills]
        assert all(x["say"].startswith(sides) for x in fills) and gpu == sorted(gpu)
        assert [x["say"].startswith("GPU side: ") for x in fills] == gpu
    assert any("--src-region" not in x["cmd"] for x in both if x["kind"] == "fill")
    script = tmp_path / "fill.mjs"
    script.write_text(FILL_STEPS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "ops.js")],
        input=json.dumps([both, done, lake, plain]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    on_both, on_done, on_lake, on_plain = json.loads(r.stdout)
    assert [(x["cmd"], x["billed"]) for x in on_both] == [(deploy, False), (fill_both, True)]
    assert [x["say"] for x in on_both] == [f"{both[0]['say']}.", f"{both[1]['say']}."]
    assert [(x["cmd"], x["billed"]) for x in on_done] == [(deploy, False), (fill_lake, True)]
    # only the data-lake side: the deploy, then the billing note and the fill
    assert [(x["cmd"].split()[1], x["billed"]) for x in on_lake] == [("infra", False), ("cache", True)]
    assert not any("Run it" in x["say"] for x in on_lake)
    # a caption image at the pinned tag: the first fill line alone
    assert on_plain == [{"say": f"{plain[0]['say']}.", "cmd": fill_both, "billed": True}]


class CacheFillPopen(FakePopen):
    """bin/cache-fill.sh as it prints: the start-build request on a dry run, else the build ID."""

    def __init__(self, cmd, **kw):
        super().__init__(cmd, **kw)
        dry = kw["env"].get("DRY_RUN") == "1"
        self.stdout = iter(
            ["project: pai-auto-cache-fill\n"]
            + (
                ["[dry-run] aws codebuild start-build --cli-input-json '{}'\n"]
                if dry
                else [f"started: {CACHE_PROJECT}:00000009-0000-4000-8000-000000000000\n"]
            )
        )


def test_a_cache_fill_runs_cache_fill_after_a_passing_dry_run(monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", CacheFillPopen)
    aws = cache_aws([cache_build(3, "SUCCEEDED")])
    app = ui.App(aws, operate=True)
    req = {"models": "alpamayo1,instant_nurec", "fill": "models", "force": True, "dry_run": False}
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.cache_fill(req)
    aws.calls.clear()
    app.cache_fill({**req, "dry_run": True})
    wait_done(app)
    # the dry run: DRY_RUN=1 to the script, no AWS call from the page, no build ID
    assert aws.calls == [] and FakePopen.calls[0]["env"]["DRY_RUN"] == "1"
    assert app.launches.list()[0].get("build_id") is None
    app.cache_fill(req)
    wait_done(app)
    dry, real = FakePopen.calls
    assert dry["cmd"] == real["cmd"] == ["bin/cache-fill.sh", "run"] and "DRY_RUN" not in real["env"]
    assert {k: real["env"].get(k) for k in ("MODELS", "FILL", "FORCE", "REGION", "ALPASIM_DCGM_EXPORTER")} == {
        "MODELS": "alpamayo1,instant_nurec",
        "FILL": "models",
        "FORCE": "1",
        "REGION": "us-east-2",
        "ALPASIM_DCGM_EXPORTER": None,
    }
    assert real["shell"] is False and real["cwd"] == ROOT
    started = app.launches.list()[0]
    assert (started["label"], started["build_id"]) == (
        f"{CLI} cache fill",
        f"{CACHE_PROJECT}:00000009-0000-4000-8000-000000000000",
    )
    assert {name for _, name in aws.calls} <= {"get_parameter", "list_builds_for_project", "batch_get_builds"}
    # no start while a fill build runs
    aws.others["codebuild"].builds.insert(0, cache_build(4, "IN_PROGRESS", "BUILD", end=False))
    app.cache.clear()
    app.cache_fill({**req, "dry_run": True})
    wait_done(app)
    with pytest.raises(ui.Forbidden, match="still running"):
        app.cache_fill(req)
    # one fill at a time on both sides: a data-lake build that runs holds a start too
    lake_run = cache_build(6, "IN_PROGRESS", "BUILD", end=False, project=LAKE_CACHE_PROJECT)
    app = ui.App(cache_aws([cache_build(3, "SUCCEEDED")], lake={"builds": [lake_run]}), operate=True)
    app.cache_fill({**req, "dry_run": True})
    wait_done(app)
    with pytest.raises(ui.Forbidden, match=f"build {re.escape(lake_run['id'])} is still running"):
        app.cache_fill(req)
    # FILL=curator (the Curator image, never part of all) passes bin/cache-fill.sh's rules: no model keys
    app.cache_fill({"models": "default", "fill": "curator", "force": False, "dry_run": True})
    wait_done(app)
    assert FakePopen.calls[-1]["env"]["FILL"] == "curator" and app.launches.list()[0]["models"] == []


@pytest.mark.parametrize(
    "req",
    [
        {"models": "nope", "fill": "all", "dry_run": True},  # not a manifest key
        {"models": "default,alpamayo1", "fill": "all", "dry_run": True},  # default only on its own
        {"models": "alpamayo1;rm", "fill": "all", "dry_run": True},
        {"models": "default", "fill": "everything", "dry_run": True},  # FILL=all|models|image|curator
        {"models": "default", "fill": "all", "force": "1", "dry_run": True},  # FORCE is a boolean
        {"models": "default", "fill": "all", "dry_run": True, "ALPASIM_DCGM_EXPORTER": "1"},  # the form's keys only
        {"models": "default", "fill": "all"},
    ],
)
def test_cache_fill_input_is_checked_before_anything_runs(monkeypatch, req):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", CacheFillPopen)
    aws = cache_aws()
    with pytest.raises(ui.BadKey):
        ui.App(aws, operate=True).cache_fill(req)
    assert FakePopen.calls == [] and aws.calls == []


def test_the_cache_fill_route_keeps_the_page_s_checks_and_needs_operate(server, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", CacheFillPopen)
    server.app = ui.App(cache_aws())
    body = json.dumps({"models": "default", "fill": "all", "dry_run": True}).encode()
    origin, js = f"http://127.0.0.1:{server.port}", "application/json"
    for headers in (
        {"Content-Type": js},
        {"Origin": "http://evil.example", "Content-Type": js},
        {"Origin": origin, "Content-Type": "text/plain"},
        {"Origin": origin, "Content-Type": js, "Sec-Fetch-Site": "cross-site"},
        {"Origin": origin, "Content-Type": js, "Host": "evil.example:8765"},
        {"Origin": origin, "Content-Type": js},
    ):  # the last: the UI without --operate
        r, data = request(server, "POST", "/api/cache/fill", headers, body)
        assert r.status == 403, headers
    assert b"read-only" in data and FakePopen.calls == []
    r, data = request(server, "GET", "/api/cache")  # the read works without --operate
    assert r.status == 200 and json.loads(data)["project"] == CACHE_PROJECT and ACCOUNT not in data.decode()
    server.app.operate = True
    r, data = request(server, "POST", "/api/cache/fill", {"Origin": origin, "Content-Type": js}, body)
    assert r.status == 200 and json.loads(data)["launch"]["label"] == f"{CLI} cache fill (dry run)"


class LineagePopen(FakePopen):
    """bin/lineage.sh as it prints: the dry run's line, the instance ID after run-instances."""

    def __init__(self, cmd, **kw):
        super().__init__(cmd, **kw)
        dry = kw["env"].get("DRY_RUN") == "1"
        self.stdout = iter(
            ["dry run: run-instances would start the runner (nothing was launched)\n"]
            if dry
            else ["started: i-0lineage\n"]
        )


def test_lineage_build_runs_from_the_page_after_a_passing_dry_run_and_one_at_a_time(fake, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", LineagePopen)
    with pytest.raises(ui.Forbidden, match="^read-only"):
        ui.App(fake).lineage_build({"dry_run": True})
    app = ui.App(fake, operate=True)
    with pytest.raises(ui.Forbidden, match="not deployed"):
        app.lineage_build({"dry_run": True})
    fake.ssm.params["/pai-auto/lineage/table-bucket-arn"] = "arn:aws:s3tables:us-east-2:x:bucket/l"
    app = ui.App(fake, operate=True)  # the contract read is cached
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.lineage_build({"dry_run": False})
    app.lineage_build({"dry_run": True})
    wait_done(app)
    item = app.lineage_build({"dry_run": False})["launch"]
    wait_done(app)
    assert [c["cmd"] for c in FakePopen.calls] == [["bin/lineage.sh"]] * 2
    assert FakePopen.calls[0]["env"]["DRY_RUN"] == "1" and "DRY_RUN" not in FakePopen.calls[1]["env"]
    assert item["label"] == f"{CLI} lineage build" and item["lineage"] is True
    # a runner still building the graph: no second one
    fake.others["ec2"].describe_launch_templates = lambda LaunchTemplateNames: {
        "LaunchTemplates": [{"LaunchTemplateId": "lt-0abc"}]
    }
    fake.others["ec2"].describe_instances = lambda Filters: {"Reservations": [{"Instances": [{"InstanceId": "i-0x"}]}]}
    app = ui.App(fake, operate=True)
    app.lineage_build({"dry_run": True})
    wait_done(app)
    with pytest.raises(ui.Forbidden, match="one at a time"):
        app.lineage_build({"dry_run": False})


def test_every_launch_key_with_a_format_gets_its_format_as_a_browser_regexp(fake):
    # the Launch page tests values against /api/config's formats before a dry run. The server's check decides
    spec = ui.App(fake, operate=True).launch_spec()
    # stages.FORMATS, else the form's narrower FORM_ONE (NuRec's one lidar: the server also refuses a list)
    one = lambda s: {k: f for (st, k), (f, _) in ui.FORM_ONE.items() if st == s}  # noqa: E731
    # a key that only the launcher sets has no field, so no format (lib/launch.py LAUNCHER_KEYS)
    keys = lambda v: [k for k in v["env"] if k not in ui.lib_launch.LAUNCHER_KEYS]  # noqa: E731
    pairs = [(spec["stages"][s]["formats"], keys(v), one(s)) for s, v in ui.stages.STAGES.items()]
    pairs.append((spec["improve_formats"], ui.IMPROVE_ENV, {}))
    for formats, env, own in pairs:
        assert formats == {**{k: ui.stages.FORMATS[k] for k in env if k in ui.stages.FORMATS}, **own}
        for k, f in formats.items():
            # the page tests values with a browser RegExp: no Python-only syntax
            assert not re.search(r"\(\?P|\(\?[aiLmsux]|\\[AZ]", f), (k, f)


FORMAT_SAY_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const orJoin = "), js.indexOf("const mustBe = "));
const [say, table] = new Function(part + "; return [sayFormat, FORMAT_SAY];")();
const formats = JSON.parse(fs.readFileSync(0, "utf8"));
const used = new Set(Object.values(formats).map((f) => table.findIndex(([re]) => re.test(f))));
console.log(JSON.stringify({says: Object.fromEntries(Object.entries(formats).map(([k, f]) => [k, (say(f) || {}).noun])),
  dead: table.filter((e, i) => !used.has(i)).map(([re]) => String(re))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_every_launch_format_has_its_words_and_every_format_word_has_a_key(fake, tmp_path):
    # the must-be sentence and the not-set note say a key's format in words (ops.js FORMAT_SAY). No entry is dead
    spec = ui.App(fake, operate=True).launch_spec()
    formats = {f"{s}:{k}": f for s, v in spec["stages"].items() for k, f in v["formats"].items()}
    formats |= {f"improve:{k}": f for k, f in spec["improve_formats"].items()}
    script, page = tmp_path / "say.mjs", tmp_path / "page.js"
    script.write_text(FORMAT_SAY_JS)
    page.write_text(page_js(ui))
    r = subprocess.run(
        ["node", str(script), str(page)], input=json.dumps(formats), capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert [k for k, v in out["says"].items() if not v] == [] and out["dead"] == []
    # an NCore camera ID of PhysicalAI-AV (camera_…) or Argoverse 2 (ring_…, stereo_…): the rule, not camera_ alone
    assert out["says"]["transfer:NCORE_CAMERA"] == "an ID of lower-case letters, digits and _, starting with a letter"


def test_a_nurec_run_on_the_recipe_s_default_overrides_credits_no_launch_key():
    # nre_overrides_given false (run_nurec.sh: the recipe's defaults): a relaunch or Continue sends no NRE_OVERRIDES,
    # else the new run records them as given, and the start credits the recipe's default. True or no record credits
    # NRE_OVERRIDES
    over = "logger=dummy;model/gaussians/initialization@model.layers.background.initialization=random"
    params = {"cameras": "camera_front_wide_120fov", "lidar": "none", "depth": "none", "init": "random"}
    for given, sent in (("false", False), ("true", True), (None, True)):
        p = {**params, "nre_overrides": over, **({"nre_overrides_given": given} if given else {})}
        rl = ui.relaunch("nurec", {"params": p})
        assert any(x["key"] == "NRE_OVERRIDES" for x in rl["named"]) is sent, given
        assert ("NRE_OVERRIDES" in rl.get("empty", [])) is not sent, given
        init = next(f for f in ui.nurec_start({"params": p}) if f["key"] == "init")
        assert (init.get("from"), init.get("default", False)) == (("NRE_OVERRIDES", False) if sent else (None, True))
    # no InstantNuRec seed (init lidar_rig_trajectory, given false): the runner's fallback, not instant_nurec_ply
    p = {**params, "lidar": "lidar_top", "init": "lidar_rig_trajectory", "nre_overrides_given": "false"}
    init = next(f for f in ui.nurec_start({"params": {**p, "instant_nurec": "1"}}) if f["key"] == "init")
    assert "default" not in init and "from" not in init and "InstantNuRec gave no seed" in init["note"]


def test_a_gate_page_shows_each_metric_s_baseline_and_candidate_from_its_candidate_batch(fake, tmp_path, monkeypatch):
    # the gate record holds states and flips only: its values key names the candidate batch's gate.json
    fw = flywheel_records(fake, tmp_path)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    gpu = fake.s3["gpu"].objects
    key = layout.run_prefix("flywheel-gate", fw["gate"]) + "gate.json"
    rel = layout.run_prefix("alpasim-batch", fw["batch"]) + "gate.json"
    gpu[key] = json.dumps({**json.loads(gpu[key]), "values": f"s3://gpu-bucket/{rel}"}).encode()
    gpu[rel] = json.dumps(
        {
            "metrics": [
                {"metric": "collision_at_fault", "rate": {"k": {"baseline": 3, "candidate": 2}, "n": 48}},
                # a value of another comparison (8 pairs in the record) is left out
                {"metric": "wrong_lane", "pairs": 9, "delta": {"mean": -0.031}},
            ]
        }
    ).encode()
    res = ui.App(fake).run("flywheel-gate", fw["gate"])["results"]
    assert res["columns"][1] == "Baseline \u2192 candidate"
    # an event's counts (a rounded rate would read 0 % for a rare one), the rule under the metric's name
    assert [i["cells"][0] for i in res["items"]] == ["3 \u2192 2 of 48 pairs", ""]
    assert res["columns"][2] == "Pairs worse / better"
    # no metric has its scene count: no empty Scenarios column
    assert res["items"][0]["note"] == "required \u00b7 New events" and "Scenarios" not in res["columns"]
    # only a batch's gate.json is read, never a key that climbs out of it
    assert ui.gate_values_key({"gate.json": {"values": "s3://gpu-bucket/raw/source=a/gate.json"}}) == {}
    assert (
        ui.gate_values_key({"gate.json": {"values": "s3://gpu-bucket/runs/stage=alpasim-batch/../x/gate.json"}}) == {}
    )
    # and only from the run's own bucket
    gpu[key] = json.dumps({**json.loads(gpu[key]), "values": f"s3://other-bucket/{rel}"}).encode()
    other = ui.App(fake).run("flywheel-gate", fw["gate"])["results"]
    assert "Baseline \u2192 candidate" not in other["columns"]
    # values of another comparison only (every metric's pairs differ): no column of dashes
    gpu[key] = json.dumps({**json.loads(gpu[key]), "values": f"s3://gpu-bucket/{rel}"}).encode()
    gpu[rel] = json.dumps({"metrics": [{"metric": "wrong_lane", "pairs": 9, "delta": {"mean": 0.1}}]}).encode()
    assert "Baseline \u2192 candidate" not in ui.App(fake).run("flywheel-gate", fw["gate"])["results"]["columns"]
    # counts that its flips do not give (a rise of 1, the record has 0 worse and 1 better): not the same comparison
    rose = {
        "metric": "collision_at_fault",
        "stat": "new_events",
        "max_drop": 1,
        "rate": {"k": {"baseline": 2, "candidate": 3}, "n": 48},
    }
    gpu[rel] = json.dumps({"metrics": [rose]}).encode()
    assert "Baseline \u2192 candidate" not in ui.App(fake).run("flywheel-gate", fw["gate"])["results"]["columns"]
    # a Pass whose count rose passed by its limit: its word and rule say so, never a bare Pass
    rec = json.loads(gpu[key])
    rec["metrics"][0].update(pass_to_fail=1, fail_to_pass=0)
    gpu[key] = json.dumps(rec).encode()
    row = ui.App(fake).run("flywheel-gate", fw["gate"])["results"]["items"][0]
    assert row["cells"][:2] == ["2 \u2192 3 of 48 pairs", "1 / 0"] and row["status"]["word"] == "Pass, within its limit"
    assert (
        row["status"]["kind"] == "ok" and row["note"] == "required \u00b7 New events \u00b7 at most 1 new event allowed"
    )
    # without its values, the event's flips say that the candidate side is worse
    gpu[rel] = json.dumps({"metrics": []}).encode()
    row = ui.App(fake).run("flywheel-gate", fw["gate"])["results"]["items"][0]
    assert row["cells"][0] == "1 / 0" and row["status"]["word"] == "Pass, within its limit"


def test_a_wsm_run_of_your_own_sequence_relaunches_with_the_sequence_and_its_map():
    # without NCORE_S3 and SCENE_MAP, Validate refuses the relaunch (the runner records wsm_v3 "0" for a sequence)
    seq, xodr = "s3://gpu-bucket/datasets/ncore/own/", "s3://gpu-bucket/datasets/ncore/own/map.xodr"
    params = {"mode": "wsm", "ncore_s3": seq, "scene_map": xodr, "ncore_start_s": "2", "views": "front_wide"}
    own = ui.relaunch(
        "cosmos3",
        {
            "params": {**params, "wsm_v3": "0"},
            "inputs": [{"uri": seq, "name": "ncore"}, {"uri": xodr, "name": "map"}],
        },
    )
    assert own["stage"] == "cosmos3-wsm" and own["params"] == {
        "NCORE_S3": seq,
        "SCENE_MAP": xodr,
        "NCORE_START_S": "2",
        "MV_VIEWS": "front_wide",
        "WSM_V3": "0",
    }
    ui.stages.validate_params("cosmos3-wsm", own["params"])
    ui.stages.check_locations("cosmos3-wsm", own["params"], "gpu-bucket")
