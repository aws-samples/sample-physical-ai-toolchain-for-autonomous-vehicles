"""External stages: runs of a tool that another repository deploys, in runs/stage=ext<N>-<name>/ (stacks/layout.py
ext_stage). Offline (docs/design/external-stages.md).

These paths make `pai dev test --changed` run this file: pipeline_cli/lib/runs.py, pipeline_cli/ui/app.py,
pipeline_cli/ui/app_stations.py, pipeline_cli/ui/results.py, scripts/run_catalog.py, bin/runs_stop.py."""

from __future__ import annotations

import json
import shlex
import shutil

import pytest
from aws_fakes import FakeAws, run_json, run_key, ru
from helpers import load_module, ui_namespace
from test_run_catalog import NOW, RID, VALUES, FakeStore, rc, record
from test_run_stop import Clients, launcher

import cfn
from pipeline_cli.lib import flywheel as flywheel_lib
from stacks import layout

ui = ui_namespace()
EXT = "ext8-acme-sim"


@pytest.mark.parametrize(
    "stage,n",
    [
        (EXT, 8),
        ("ext1-x", 1),
        ("ext5-cosmos-own", 5),
        ("ext8-" + "a" * 27, 8),  # 32 characters: the longest stage value of a key
        ("ext8-" + "a" * 28, None),
        ("ext9-x", None),
        ("ext-x", None),
        ("ext8-", None),
    ],
)
def test_the_name_of_an_external_stage_gives_its_reference_stage(stage, n):
    assert layout.ext_stage(stage) == n
    assert layout.run_dir_ok("artifacts", stage) is (n is not None)
    assert not layout.run_dir_ok("datalake", stage) and not layout.run_dir_ok("restricted", stage)
    if n is not None:  # every name that the family takes builds its keys
        rid = ru(f"name-{stage}")
        assert layout.run_prefix(stage, rid) and layout.status_key(stage, rid)


def test_an_external_stage_has_run_folders_and_status_records_in_the_artifacts_bucket_only():
    rid = ru("ext")
    prefix = layout.run_prefix(EXT, rid)
    assert prefix == f"runs/stage={EXT}/dt={layout.run_dt(rid)}/run_id={rid}/"
    assert layout.stage_bucket(EXT) == "artifacts"
    got = layout.parse_run_folder("artifacts", prefix + "result.json")
    assert (got["stage"], got["run_id"], got["path"]) == (EXT, rid, "result.json")
    assert layout.parse_run_folder("datalake", prefix + "result.json") is None
    assert layout.status_key(EXT, rid) == f"catalog/status/stage={EXT}/dt={layout.run_dt(rid)}/{rid}.json"
    # the built-in stages keep their lists; a name outside both is refused
    assert EXT not in layout.STATUS_STAGES and not layout.status_stage_ok("ext9-x")
    with pytest.raises(ValueError):
        layout.run_prefix("ext9-x", rid)


def test_an_external_run_gets_its_records_and_a_cancel_stops_it(monkeypatch):
    """D1: as for any run. A name outside the family gets no record."""
    store = FakeStore()
    reg = rc.register_record(RID, **{**VALUES, "stage": EXT, "job": EXT})
    assert reg["bucket"] == "artifacts"
    rc.create_status(store, reg)
    rc.claim(store, EXT, RID, compute={"instance_id": "i-a"}, now=NOW)
    calls, env = Clients(), {"STAGE": EXT, "RUN_ID": RID, "REGION": "us-east-1", "DRY_RUN": "0"}
    assert launcher(monkeypatch).main(["cancel"], env, calls, lambda bucket, region: store) == 0
    assert record(store, layout.status_key(EXT, RID))["status"] == "cancelled" and calls.calls == [("ec2", "i-a")]
    with pytest.raises(rc.BadRecord):
        rc.register_record(RID, **{**VALUES, "stage": "ext9-x", "job": "ext9-x"})


def test_the_lineage_puts_an_external_run_in_its_reference_stage():
    bl = load_module("build_lineage_ext_test", cfn.REPO_ROOT / "containers/lineage/build_lineage.py")
    assert bl.stage_number(EXT) == 8 and bl.stage_number("alpasim") == 8 and bl.stage_number("ext9-x") is None


def _result(**over) -> bytes:
    doc = {
        "schema": "physical-ai/result",
        "version": 1,
        "status": {"kind": "caution", "word": "Margin below 1.5 s"},
        "line": {"kind": "caution", "word": "0.8 s", "text": "time to impact at the pass"},
        "facts": [["Scenario", "cut-in, fog 150 m"], ["Time to impact", "0.8 s"]],
        "files": [{"name": "dashboard.mp4", "button": "Play"}, {"name": "../other.mp4"}],
        "next": [{"stage": "transfer"}],  # not a key of an external result: dropped
        **over,
    }
    return json.dumps(doc).encode()


def test_result_json_is_the_results_section_of_an_external_run():
    spec = ui.results_spec(EXT, {})
    assert spec is ui.EXTERNAL and ui.results_spec("ext9-x", {}) is None
    raw = spec["read"]({"result.json": json.loads(_result())}, {})
    assert raw["status"] == {"kind": "caution", "word": "Margin below 1.5 s"} and "next" not in raw
    rid = ru("ext-result")
    out = ui.finish_results(raw, "gpu", run_key(EXT, rid), {"dashboard.mp4"}, [])
    assert [f["key"] for f in out.get("files", [])] == [run_key(EXT, rid, "dashboard.mp4")]  # listed names only
    assert ui.finish_line(spec["line"](json.loads(_result()))) == {
        "kind": "caution",
        "word": "0.8 s",
        "text": "time to impact at the pass",
    }
    other = spec["read"]({"result.json": json.loads(_result(schema="acme/result"))}, {})
    assert other["status"]["kind"] == "unknown" and spec["line"](json.loads(_result(schema="acme/result"))) is None
    assert spec["line"](json.loads(_result(version=2))) is None
    # commands to copy and a place in Next come only from this repository's readers
    blk = {"title": "Next", "commands": ["<command>"], "place": "next", "notes": ["text"]}
    got = ui.finish_results(spec["read"]({"result.json": json.loads(_result(blocks=[blk]))}, {}), "gpu", "", set(), [])
    assert [(b["title"], b["notes"], "commands" in b, "place" in b) for b in got["blocks"]] == [
        ("Next", ["text"], False, False)
    ]
    assert spec["read"]({}, {})["status"]["word"] == "No result.json"


def test_an_external_stage_is_a_step_of_its_station_and_not_an_other_folder(monkeypatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    rid, queued = ru("ext-run"), ru("ext-queued", 0)
    # queued: a status record only, no folder yet
    reg = rc.register_record(queued, **{**VALUES, "stage": EXT, "job": EXT, "region": "us-east-2"})
    fake = FakeAws(
        gpu={run_key(EXT, rid, "run.json"): run_json(EXT, rid)},
        lake={layout.status_key(EXT, queued): json.dumps(rc.status_new(reg)).encode()},
    )
    app = ui.App(fake)
    steps = {s["id"]: s for s in app.steps()}
    assert ["gpu", EXT] in steps["validation"]["dirs"]
    assert [x["id"] for x in steps["validation"]["substeps"]][-1] == EXT
    assert not any(["gpu", EXT] in s["dirs"] for sid, s in steps.items() if sid != "validation")
    assert EXT not in app.other_dirs()["gpu"]
    assert sorted(r["run_id"] for r in app.runs(EXT)) == sorted([rid, queued])
    page = app.step("validation")
    assert [r["substep"] for r in page["runs"] if r.get("dir") == EXT] == [EXT, EXT]
    assert ui.App(FakeAws()).steps() is ui.STEPS

    # expired credentials: the built-in steps, so that the pages still answer
    def fails(where):
        raise RuntimeError("ExpiredToken")

    monkeypatch.setattr(app, "run_dirs", fails)
    assert app.steps() is ui.STEPS


@pytest.mark.parametrize("parent", ["alpamayo2edgesft", "ext7-acme-train"])
def test_a_training_run_lists_the_external_runs_that_read_it(monkeypatch, parent):
    """The Lineage and the readers link both ways, for a built-in and an external Training stage."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    train, drive = ru(f"train-{parent}", -3), ru(f"drive-{parent}", -1)
    fake = FakeAws(
        gpu={
            run_key(parent, train, "run.json"): run_json(parent, train),
            run_key(EXT, drive, "run.json"): run_json(EXT, drive, parents=[(parent, train)]),
        }
    )
    app = ui.App(fake)
    assert EXT in app.child_dirs() and set(ui.GPU_DIRS) <= set(app.child_dirs())
    runs_of = lambda lin, side: [(r["dir"], r["run_id"]) for st in lin[side] for r in st["runs"]]  # noqa: E731
    assert runs_of(app.lineage("gpu", EXT, drive), "up") == [(parent, train)]
    assert runs_of(app.lineage("gpu", parent, train), "down") == [(EXT, drive)]
    assert [(c["dir"], c["run_id"]) for c in app.children(parent, train)] == [(EXT, drive)]


TRAIN = "ext7-acme-train"


def _train_run(fake: FakeAws, rid: str, request: dict, rewards: list[str]) -> None:
    """A made-up external Training run: run.json with its request, result.json with one block to compare."""
    doc = {
        "schema": "physical-ai/run-manifest",
        "stage": TRAIN,
        "run_id": rid,
        "status": "SUCCEEDED",
        "request": {"stage": TRAIN, "params": request},
        "models": [{"name": f"acme/policy-{rid[-4:]}", "revision": "sha256:" + "a" * 64, "source": "s3"}],
    }
    rounds = {
        "title": "Reward by round",
        "compare": True,
        "columns": ["round", "mean reward"],
        "items": [{"name": f"round {n}", "cells": [r]} for n, r in enumerate(rewards)],
        "commands": ["acme train start"],  # a command from S3: the page never offers it (D4)
    }
    result = {"schema": "physical-ai/result", "version": 1, "status": {"kind": "ok", "word": "done"}}
    result["blocks"] = [rounds, {"title": "Drives", "items": [{"name": "d1", "cells": ["x"]}]}]
    fake.s3["gpu"].objects[run_key(TRAIN, rid, "run.json")] = json.dumps(doc).encode()
    fake.s3["gpu"].objects[run_key(TRAIN, rid, "result.json")] = json.dumps(result).encode()


# js/flywheel.js nextRound with stubs, from its text only (no module import)
NEXT_ROUND_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const t = new Function(`const CONFIG = {operate: true}, CONTINUE_IN = new Map(), CONTINUE_ST = new Map(), CONTINUE_ITEMS = new Map();
const el = () => ({replaceChildren() {}, addEventListener() {}});
const h = el, code = (x) => x, note = (...a) => a, mask = (x) => x, sentence = (x) => x, flagged = (x) => x;
const statusPill = (x) => ({textContent: x});
const operateNote = (x) => x, location = {hash: ""}, confirmDialog = (title, rows) => rows, out = {};
const dryRunForm = (o) => { out.o = o; return {actions: 0, msg: 0, list: 0}; };
${cut("function nextRound", "function extComparePage")}
return {nextRound, out};`)();
const d = JSON.parse(fs.readFileSync(0, "utf8"));
t.nextRound(d.view);
const o = t.out.o;
o.st.dry = {sig: "", id: d.plan, done: true, ok: true, start_words: d.start_words};
const sent = {}, command = o.confirm(sent, o.st.dry).find((r) => r[0] === "Command")[1];
const held = o.hold();
o.st.dry.start_words = null;
console.log(JSON.stringify({command, held, idle: o.hold(), plan: sent.plan}));
"""


def test_two_runs_of_an_external_training_stage_compare_and_the_next_round_runs_the_spec_s_command(
    fake, server, tmp_path, monkeypatch
):
    """A request's <x>_sha256 follows its <x>. The Spec's continue: command plans without --yes. With --operate, after
    that plan passed, the start runs the words of the plan's own start line."""
    import subprocess  # noqa: PLC0415

    real_popen = subprocess.Popen  # the node check below runs for real; the launches get fakes
    node = shutil.which("node")  # before the test sets its own PATH

    from test_flywheel import EXTERNAL, GOOD, spec_file  # noqa: PLC0415
    from ui_fixtures import FakePopen, request, wait_done  # noqa: PLC0415

    tmp_path.chmod(0o700)
    acme = tmp_path / "bin" / "acme"  # found on PATH once: its full path goes into the argv
    acme.parent.mkdir()
    acme.write_text("#!/bin/sh\n")
    acme.chmod(0o755)
    monkeypatch.setenv("PATH", f"{acme.parent}:/usr/bin:/bin")
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": spec_file(tmp_path, GOOD + EXTERNAL)}))
    (tmp_path / "flywheel.yaml").chmod(0o600)  # a mode of the test's own, not of the umask (002 too)
    a, b = ru("train-a", -2), ru("train-b", -1)
    _train_run(fake, a, {"trial": "t1", "trial_sha256": "1" * 64}, ["-0.19", "-0.18"])
    _train_run(fake, b, {"trial": "t2", "trial_sha256": "2" * 64}, ["-0.19", "-0.17"])
    app = ui.App(fake)
    d = app.flywheel_compare(f"{TRAIN}/{a}", f"{TRAIN}/{b}")
    assert d["line"] == "attributable: yes (1 change: request.trial)"
    # a rerun: its models are an output, not the cause of a difference
    c = ru("train-c", -1)
    _train_run(fake, c, {"trial": "t2", "trial_sha256": "2" * 64}, ["-0.19", "-0.16"])
    assert app.flywheel_compare(f"{TRAIN}/{b}", f"{TRAIN}/{c}")["verdict"] == "no change"
    rd = load_module("run_diff_ext_test", cfn.REPO_ROOT / "scripts/lineage/run_diff.py")
    assert rd._EXT_STAGE.pattern == layout.EXT_STAGE_RE.pattern  # its own copy of the rule (it runs without layout)
    assert d["titles"] == ["Reward by round"] and [x["title"] for x in d["b"]["blocks"]] == ["Reward by round"]
    assert [i["cells"] for i in d["b"]["blocks"][0]["items"]] == [["-0.19"], ["-0.17"]]
    assert "commands" not in d["b"]["blocks"][0]  # D4: no command from a run folder to copy
    assert d["next"]["argv"] == [str(acme), "train", "next", "--run", b] and d["next"]["options"] == ["--mode=cutoff"]
    assert d["next"]["status"] == "SUCCEEDED"
    # the page's own request (b is every route's bucket, gpu or lake)
    r, body = request(server, "GET", f"/api/flywheel/compare?run_a={TRAIN}/{a}&run_b={TRAIN}/{b}")
    assert r.status == 200 and json.loads(body)["line"] == d["line"], body
    # no result.json: a note, not an error
    c = ru("train-c", -1)
    _train_run(fake, c, {"trial": "t3", "trial_sha256": "3" * 64}, ["-0.2"])
    del fake.s3["gpu"].objects[run_key(TRAIN, c, "result.json")]
    e = app.flywheel_compare(f"{TRAIN}/{a}", f"{TRAIN}/{c}")
    assert e["b"]["blocks"] == [] and any("has no result.json" in n for n in e["notes"]), e["notes"]
    del fake.s3["gpu"].objects[run_key(TRAIN, c, "run.json")]  # the run list below holds a and b
    with pytest.raises(ui.BadKey, match="two runs of one external stage"):
        app.flywheel_compare(f"{TRAIN}/{a}", f"ext8-other/{b}")
    runs = app.flywheel_component("own-policy")["external"]["runs"]
    assert [(r["run_id"], r["compare"]) for r in runs] == [(b, f"#/flywheel/compare/{TRAIN}/{a}/{b}"), (a, None)]

    class PlanPopen(FakePopen):  # the external plan prints its own start line
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            if kw["env"].get("DRY_RUN") == "1":
                self.stdout = iter([f"start it: /opt/bin/acme {shlex.join(cmd[1:])} --step train --round 2 --yes\n"])

    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", PlanPopen)
    req = {"run": f"{TRAIN}/{b}", "options": ["--mode=cutoff"], "dry_run": True}
    with pytest.raises(ui.Forbidden):
        app.flywheel_continue(req)  # read-only
    operate = ui.App(fake, operate=True)

    def go(dry: bool, plan: int | None = None):
        # by default the newest plan launch, as the form sends it
        if dry:
            return operate.flywheel_continue(req)
        plans = [i["id"] for i in operate.launches.list() if i["dry_run"]]
        return operate.flywheel_continue({**req, "dry_run": False, "plan": plan or (plans[0] if plans else 0)})

    with pytest.raises(ui.BadKey, match="not an option"):
        operate.flywheel_continue({**req, "options": ["--yes"]})
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        go(False)
    for dry in (True, False):
        go(dry)
        wait_done(operate)
    plan, start = (c["cmd"] for c in FakePopen.calls)
    assert plan == [str(acme), "train", "next", "--run", b, "--mode=cutoff"] and start == [
        *plan,
        "--step",
        "train",
        "--round",
        "2",
        "--yes",
    ]
    # the confirm shows the plan launch's start_words, and Start unlocks on them
    assert [i["start_words"] for i in operate.launches.list() if i["dry_run"]] == [start]
    # the billed confirm shows exactly what the server spawned, and holds Start on a plan that starts nothing
    if node:
        script = tmp_path / "next_round.mjs"
        script.write_text(NEXT_ROUND_JS)
        view = operate.continue_view(f"{TRAIN}/{b}")
        argv = [node, str(script), str(ui.STATIC / "js" / "flywheel.js")]
        with real_popen(argv, stdin=-1, stdout=-1, stderr=-1, text=True) as p:
            out, err = p.communicate(json.dumps({"view": view, "start_words": start, "plan": 7}), timeout=60)
        assert p.returncode == 0, err
        got = json.loads(out)
        assert got["command"] == " ".join(start) and got["held"] is None and "starts nothing now" in got["idle"]
        assert got["plan"] == 7  # the start names the plan that the confirm shows
    assert flywheel_lib.planned_from(["start it: acme train next --run other --step 7 --yes"], plan) is None
    with pytest.raises(ui.BadKey):
        flywheel_lib.planned_from([f"start it: {shlex.join(plan)} --step \x27\x241\x27 --yes"], plan)

    # two tabs: a start runs only the newest plan of the round
    older = operate.launches.list()[1]["id"]  # the plan before the start above
    go(True)
    wait_done(operate)
    with pytest.raises(ui.Forbidden, match="older plan"):
        go(False, plan=older)
    with pytest.raises(ui.BadKey, match="plan"):
        operate.flywheel_continue({**req, "dry_run": False})

    # the tool refuses a start whose step moved on: nothing starts until a new plan passes
    class MovedPopen(PlanPopen):
        def wait(self):
            return 0 if "--yes" not in FakePopen.calls[-1]["cmd"] else 1

    monkeypatch.setattr(subprocess, "Popen", MovedPopen)
    for dry in (True, False):
        go(dry)
        wait_done(operate)
    with pytest.raises(ui.Forbidden, match="Plan again"):
        go(False)
    operate.flywheel_continue(req)
    wait_done(operate)
    monkeypatch.setattr(subprocess, "Popen", PlanPopen)
    go(False)
    wait_done(operate)
    assert FakePopen.calls[-1]["cmd"][-1] == "--yes"

    # a plan without a start line (a step at work, or done) starts nothing
    class IdlePopen(FakePopen):
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            if kw["env"].get("DRY_RUN") == "1":
                self.stdout = iter(["wait: round 2 still drives\n"])

    monkeypatch.setattr(subprocess, "Popen", IdlePopen)
    operate.flywheel_continue(req)
    wait_done(operate)
    n = len(FakePopen.calls)
    assert operate.launches.list()[0]["start_words"] is None  # the form keeps Start locked on it
    with pytest.raises(ui.Forbidden, match="starts nothing now"):
        go(False)
    assert len(FakePopen.calls) == n
    monkeypatch.setattr(subprocess, "Popen", PlanPopen)

    # A trial stays RUNNING between its rounds and continues; a failed run does not
    key = run_key(TRAIN, a, "run.json")
    for status, ok in (("RUNNING", True), ("FAILED", False)):
        fake.s3["gpu"].objects[key] = json.dumps({**json.loads(fake.s3["gpu"].objects[key]), "status": status}).encode()
        if ok:
            assert flywheel_lib.continue_argv(ui.App(fake), f"{TRAIN}/{a}")["status"] == status
        else:
            with pytest.raises(ui.BadKey, match="SUCCEEDED or RUNNING"):
                flywheel_lib.continue_argv(ui.App(fake), f"{TRAIN}/{a}")

    # The Spec names a program that runs with the operator's credentials: refused when others can change the file
    (tmp_path / "flywheel.yaml").chmod(0o666)
    with pytest.raises(ui.Forbidden, match="others can write it"):
        operate.flywheel_continue(req)
