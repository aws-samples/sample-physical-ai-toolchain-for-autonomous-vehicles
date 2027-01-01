"""The CLI's `ui` (pipeline_cli/ui): the local pipeline UI, offline with fake AWS clients
(tests/aws_fakes.py: no boto3, no network).

  - It listens on 127.0.0.1 only and refuses requests from other sites: a foreign Host (DNS rebinding), a
    cross-site Sec-Fetch-Site, a POST without the UI's own Origin or without a JSON body. It sends no CORS headers.
  - It only reads AWS (an allowlist of client calls; SSM by name, never decrypted, never by path).
  - Status merges run.json, Step Functions executions and EC2 instance states; the ingest view follows one
    recording through raw/ -> validated/ | quarantine/ -> anonymised/ -> clips/.
  - Objects stream with Cache-Control: no-store; only video and images stream raw, text comes back with tokens
    redacted, S3 HTML gets a CSP sandbox. Desktop backups are never listed or read.
  - The Checks page runs only `preflight` / status / smoke (the read-only scripts of tests/test_scripts.py), one at
    a time, without a shell or --operate, reads bin/lib/checks.sh's lines and offers fixes as text, commands to copy
    and links, never as a button that writes.

The launches, the Cache page's fill and the Flywheel, Benchmarks and Pins pages are in tests/test_pipeline_ui_launch.py,
the run page's readers of Transfer, NCore (V4), search, Cosmos 3 and the Edge-LLM export in
tests/test_pipeline_ui_results.py, the Checks page in tests/test_pipeline_ui_checks.py, the kept reads in
tests/test_pipeline_ui_reads.py, a run's title, subject and short form in tests/test_pipeline_ui_names.py and the
home line in tests/test_pipeline_ui_home.py.
"""

from __future__ import annotations

import ast
import datetime as dt
import ipaddress
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.parse

import cfn
import pytest
from aws_fakes import (
    P_DIRECT,
    P_DONE,
    P_GYM,
    P_SIM,
    ru,
    ulid_run,
    run_key,
    R_ANON,
    R_BATCH,
    R_DIRECT,
    R_DONE,
    R_GYM,
    R_SFN,
    R_SIM,
    R_XFER,
    ACCOUNT,
    AKID,
    HF,
    LOOP_SM,
    MS,
    NUREC_SM,
    T0,
    ClientError,
    FakeAws,
    FakeEC2,
    FakeS3,
    run_json,
    sample_aws,
)
from click.testing import CliRunner
from helpers import (
    UI_PY,
    checkout_files,
    css_rules,
    load_module,
    page_js,
    ui_namespace,
    ui_source,
)
from test_pipeline_ui_home import LINE_PAINT_JS  # its DOM shim: the page's modules load in node
from ui_fixtures import (
    CACHE_PARAM,
    CACHE_PROJECT,
    NC_RUN,
    OWN_SCENE_START,
    OWN_SCENE_WORDS,
    SQ,
    FakeCodeBuild,
    FakeECR,
    FakePopen,
    cache_build,
    ck,
    cli,
    final_record,
    flywheel_records,
    lake_clips,
    request,
    search_hit,
    search_result,
    search_run,
    wait_done,
)

# monkeypatch targets: the module whose code reads the name
from pipeline_cli.commands import search as search_cmd
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import hints, repo
from pipeline_cli.core.env import Env
from pipeline_cli.lib import desktop as desktop_lib
from pipeline_cli.lib import pins as lib_pins
from pipeline_cli.lib import runs as runs_lib
from pipeline_cli.lib import search as lib_search
from pipeline_cli.lib import store as store_lib
from pipeline_cli.ui import media as ui_media
from pipeline_cli.ui import server as ui_server
from stacks import layout, pins

N1, S2, S3, G2, _, N_TR, S_EDGE, X1 = (ulid_run(n) for n in range(11, 19))  # the runs the lineage tests add
ROOT = cfn.REPO_ROOT
CLI = hints.prog()  # the CLI's name, as the page's commands to copy start
# The text check's pass on a caption entry (caption.py captions_doc): a caption counts only with it (layout.caption_text)
CAPTION_PASS = {"verdict": "pass", "framework_ref": "a" * 40, "guardrail1_rev": "b" * 40, "qwen3guard_rev": "c" * 40}
ui = ui_namespace()
UI_SRC = ui_source()  # the source scans read pipeline_cli/ui and the library under it


# --- reads --------------------------------------------------------------------------------------------------------
def test_run_status_merges_run_json_step_functions_and_ec2(fake):
    app = ui.App(fake)
    runs = {r["run_id"]: r for r in app.runs("nurec")}
    assert runs[R_DONE]["status"] == "SUCCEEDED" and runs[R_DONE]["has_run_json"]
    sfn = runs[R_SFN]
    assert sfn["status"] == "RUNNING" and sfn["execution_arn"].endswith(f":{R_SFN}")
    assert runs[R_DIRECT]["status"] == "RUNNING"  # direct EC2, no run.json yet
    assert [r["run_id"] for r in app.runs("nurec")][
        -1
    ] == R_DONE  # newest first: run.json started 08:00, the rest 09:00


def test_run_detail_has_files_lineage_and_execution_history(fake):
    app = ui.App(fake)
    gym = app.run("alpagym", R_GYM)
    # The runs that read it list every stage: the page's Lineage section reads them after the run (/api/lineage)
    assert "children" not in gym
    assert app.children("alpagym", R_GYM) == [
        {"dir": "alpasim", "run_id": R_SIM, "status": "SUCCEEDED", "time": "2026-10-30T08:00:00Z"}
    ]
    sim = app.run("alpasim", R_SIM)
    assert sim["info"]["parents"] == [{"stage": "alpagym", "run_id": R_GYM}]
    assert {o["key"]: o["kind"] for o in sim["files"]}[f"{P_SIM}aggregate/video.mp4"] == "video"
    running = app.run("nurec", R_SFN)
    states = running["execution"]["states"]
    assert [s["state"] for s in states] == ["Launch", "Poll"]
    assert states[1]["error"]["error"] == "RunnerFailed" and HF not in json.dumps(running)


def test_a_page_that_left_before_its_answer_is_dropped_without_a_traceback(server, capsys):
    class Gone:
        def write(self, _b):
            raise BrokenPipeError(32, "Broken pipe")

    h = ui.Handler.__new__(ui.Handler)  # a request whose page closed: every write fails
    h.server, h.wfile, h.command, h.path = server, Gone(), "GET", "/api/run"
    h.request_version, h.requestline = "HTTP/1.1", "GET /api/run HTTP/1.1"
    h._error(502, "ThrottlingException: Rate exceeded")  # its error answer: no exception
    try:
        raise ConnectionResetError(54, "Connection reset by peer")
    except ConnectionResetError:
        server.handle_error(None, ("127.0.0.1", 1))  # one that escapes the handler: dropped
    err = capsys.readouterr().err
    assert "error: GET /api/run: ThrottlingException" in err and "Traceback" not in err


def test_the_answer_says_how_many_kept_values_a_read_replaces_and_a_start_or_plan_reads_fresh(server, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    app = server.app

    def refreshing(path):
        r, _ = request(server, "GET", path)
        assert r.status == 200
        return int(r.getheader("X-Pai-Refreshing"))

    assert refreshing("/api/pipeline") == 0 and app.last_request > -math.inf  # read fresh; the page is in use
    now[0] += 3600
    assert refreshing("/api/pipeline") > 0  # the kept line at once, its reads in flight
    end = time.monotonic() + 5
    while app.cache._reading and time.monotonic() < end:
        time.sleep(0.01)
    assert refreshing("/api/pipeline") == 0  # read again: the page draws it in place
    seen = {}
    monkeypatch.setattr(
        ui.App,
        "launch_preview",
        lambda self, req: (
            seen.update(plan=store_lib._FRESH.get(), pool=self.step_pool.submit(store_lib._FRESH.get).result()) or {}
        ),
    )
    monkeypatch.setattr(ui.App, "check_run", lambda self, req: seen.update(post=store_lib._FRESH.get()) or {})
    request(server, "GET", "/api/launch/command?req=%7B%7D")
    request(
        server,
        "POST",
        "/api/checks/run",
        {"Origin": f"http://127.0.0.1:{server.port}", "Content-Type": "application/json"},
        b"{}",
    )
    assert seen == {"plan": True, "pool": True, "post": True}  # in its parallel reads too
    assert app.health(fresh=False)["connected"] and app.cache.get(("sts",), 60, lambda: 0, stale=False) != 0


def test_the_keep_warm_loop_reads_while_the_page_is_in_use_and_stops_after_keep_warm_s(fake, monkeypatch):
    app, reads = ui.App(fake), []
    monkeypatch.setattr(app, "pipeline", lambda: reads.append(1))
    assert not app.keep_warm_tick(5000.0) and reads == []  # the page never asked: no read
    app.last_request = 1000.0
    assert app.keep_warm_tick(1060.0) and reads == [1]  # in use: what the line reads
    assert not app.keep_warm_tick(1000.0 + ui.KEEP_WARM_S) and reads == [1]  # unused for KEEP_WARM_S: stops

    def down():
        raise RuntimeError("throttled")

    monkeypatch.setattr(app, "pipeline", down)
    assert app.keep_warm_tick(1120.0)  # a failure is skipped
    app.cache.note_throttle()
    assert not app.keep_warm_tick(1180.0)  # AWS throttles: no turn until the back-off ends


def test_a_read_of_a_key_that_another_thread_reads_waits_for_it_and_a_failed_read_is_not_kept():
    cache, gate, calls = store_lib.Ttl(stale=600), threading.Event(), []

    def slow():
        calls.append(1)
        gate.wait(5)
        return 1

    first = threading.Thread(target=cache.get, args=("k", 10, slow))
    first.start()
    while not calls:
        time.sleep(0.01)
    second = []
    waiter = threading.Thread(target=lambda: second.append(cache.get("k", 10, slow)))
    waiter.start()
    gate.set()
    first.join(5), waiter.join(5)
    assert second == [1] and calls == [1]  # the warm-up's read and the first page's read are one read

    def boom():
        calls.append(2)
        gate.wait(5)
        raise RuntimeError("throttled")

    gate.clear()
    failing = threading.Thread(target=lambda: pytest.raises(RuntimeError, cache.get, "f", 10, boom))
    failing.start()
    while calls[-1] != 2:
        time.sleep(0.01)
    late = []
    waiter = threading.Thread(target=lambda: late.append(cache.get("f", 10, lambda: 3)))
    waiter.start()
    gate.set()
    failing.join(5), waiter.join(5)
    assert late == [3]  # the other read failed: nothing kept, so it read the key itself


def test_pai_ui_warms_the_line_in_the_background_and_a_failure_is_not_kept(fake, monkeypatch):
    listed, real = [], {k: s3.list_objects_v2 for k, s3 in fake.s3.items()}

    def counted():
        for k, s3 in fake.s3.items():
            s3.list_objects_v2 = lambda Prefix, lst=real[k], **kw: listed.append(Prefix) or lst(Prefix=Prefix, **kw)

    counted()
    app = ui.App(fake)
    app.warm()
    assert "runs/stage=alpasim/" in listed
    listed.clear()
    app.pipeline(), app.children("nurec", R_DONE)
    assert not listed  # the line and a run's Lineage find every stage's runs kept

    def down(**kw):
        raise RuntimeError("throttled")

    broken = ui.App(fake)
    for s3 in fake.s3.values():
        s3.list_objects_v2 = down
    broken.warm()  # no exception
    counted()
    broken.children("nurec", R_DONE)
    assert "runs/stage=alpasim/" in listed  # nothing of the failed warm-up was kept: the page reads again


def test_the_strip_follows_the_plan_stages(fake):
    # every run directory sits in the stage the lineage builder gives it (containers/lineage/build_lineage.py)
    lineage = (ROOT / "containers/lineage/build_lineage.py").read_text()
    run_stages = ast.literal_eval(re.search(r"^RUN_STAGES = (\{.*?\})$", lineage, re.M | re.S).group(1))
    stage_of = {d: int(s["stage"]) for s in ui.STEPS if s["stage"].isdigit() for _, d in s["dirs"]}
    for d, n in run_stages.items():
        if d in stage_of:
            assert stage_of[d] == n, d
    assert set(run_stages) - set(stage_of) <= {"alpamayo"}  # run.json stage "alpamayo": the bench folders below
    training = next(s for s in ui.STEPS if s["id"] == "training")
    assert {"alpamayo1", "alpamayo15", "alpamayo2super"} <= {d for _, d in training["dirs"]}
    # every folder a launchable stage writes sits on a station (runs/cosmos3/ holds more than one stage)
    assert {ui.stages.runs_dir(s) for s in ui.stages.STAGES} <= ui.STEP_DIRS["gpu"]
    # a run's children are looked for in every GPU folder a station shows; Compare and decide's gate runs are the
    # Flywheel's records, outside the lineage of the GPU folders (as when they were an other run folder)
    assert set(ui.GPU_DIRS) == ui.STEP_DIRS["gpu"] - {"flywheel-gate"}


def test_every_state_machine_of_the_contract_is_read_and_sits_on_its_folder():
    # a stage machine the console does not know shows its runs as UNKNOWN, lists no folderless failures and refuses
    # its executions (403) on the Launch page's own Execution link
    from stacks.ssm_contract import CONTRACT

    orch = {k for k in CONTRACT["orchestration"] if k.endswith("state-machine-arn")}
    assert orch <= set(ui.MACHINE_KEYS), orch - set(ui.MACHINE_KEYS)
    for s in ui.stages.STAGES:
        assert f"{s}-stage-state-machine-arn" in ui.DIR_MACHINES[ui.stages.runs_dir(s)], s
    assert ui.DIR_MACHINES["cosmos3"] == (
        "cosmos3-stage-state-machine-arn",
        "cosmos3-wsm-stage-state-machine-arn",
        "cosmos3-auto-stage-state-machine-arn",
        "cosmos3-caption-stage-state-machine-arn",
        "cosmos3-transfer-stage-state-machine-arn",
    )


def test_every_gpu_stage_is_one_step_of_one_station(fake):
    # a station's steps come from stages.py STAGES: each stage sits on exactly one station (its stage_tag, the export
    # station names its own), with its launch command, run folder and stage machine
    app = ui.App(fake)
    owners = {st: [s for s in ui.STEPS if st in [x["id"] for x in s["substeps"]]] for st in ui.stages.STAGES}
    assert {st: len(ss) for st, ss in owners.items()} == {st: 1 for st in ui.stages.STAGES}
    for st, v in ui.stages.STAGES.items():
        s = owners[st][0]
        sub = next(x for x in s["substeps"] if x["id"] == st)
        assert s["stage"] == v["stage_tag"] or (s["id"], st) == ("export", "alpamayo-export"), st
        assert shlex.split(sub["cmd"])[:3] == cli("launch", st), st
        assert sub["dir"] == ["gpu", ui.stages.runs_dir(st)] and sub["dir"] in s["dirs"], st
        assert sub["machine"] == f"{st}-stage-state-machine-arn" and sub["machine"] in app.step_machines(s), st
    # the folders outside STAGES keep their own step (the Alpamayo benchmarks, the scenario library, the captions)
    assert {x["id"] for s in ui.STEPS for x in s["substeps"]} - set(ui.stages.STAGES) == {d for _, d in ui.EXTRA_STEPS}


def test_each_alpamayo_bench_step_has_a_plan_line_for_each_version_of_its_folder():
    # A bench step is never a dead end ("No command of its own"): its lines are launch alpamayo-bench, one for each
    # --alpamayo-version whose runs go into its folder (lib/launch.py ALPAMAYO_STAGES; 2 and 2sft share alpamayo2super)
    benches = {d for _, d in ui.EXTRA_STEPS if d in ui.lib_launch.ALPAMAYO_STAGES.values()}
    assert benches == set(ui.lib_launch.ALPAMAYO_STAGES.values())
    for d in benches:
        lines = [shlex.split(x) for x in ui.EXTRA_STEPS[("gpu", d)]["cmd"].split("\n")]
        assert all(w[:3] == cli("launch", "alpamayo-bench") and "--yes" not in w for w in lines), d
        got = [w[w.index("--alpamayo-version") + 1] for w in lines]
        assert got == [v for v, st in ui.lib_launch.ALPAMAYO_STAGES.items() if st == d], d
    training = next(s for s in ui.STEPS if s["id"] == "training")
    assert all(x["cmd"] for x in training["substeps"])
    super_ = ui.explain_here("run:alpamayo2super", "us-east-2", "us-east-2")["rows"]
    assert next(v for k, v in super_ if k == "Commands").count("`") == 4  # each version's line as its own code


def test_a_station_run_list_tags_each_run_with_its_step(fake):
    gpu = fake.s3["gpu"].objects
    doc = lambda params: json.dumps(
        {
            "status": "SUCCEEDED",
            "started": "2026-10-30T08:00:00Z",  # noqa: E731
            "params": params,
        }
    ).encode()
    gpu[run_key("transfer", ru("mv1"), "run.json")] = doc(
        {"multiview_checkpoint": "nvidia/Cosmos-Transfer2.5-2B/auto/multiview"}
    )
    gpu[run_key("cosmos3", ru("w1"), "run.json")] = doc({"mode": "wsm"})
    gpu[run_key("cosmos3", ru("a1"), "run.json")] = doc({"mode": "auto"})
    gpu[run_key("cosmos3", ru("x1"), "cosmos3.log")] = (
        b"no run.json yet"  # more than one stage writes runs/cosmos3/: not told apart yet
    )
    gpu[run_key("nurec-render", ru("nr1"), "run.json")] = doc({"nurec_run": R_DONE})
    gpu[run_key("alpamayo15", ru("run01"), "train.log")] = b"bench"
    # a run that its final status record lists (no run.json or execution read): the record's job tells the stage
    final_record(fake, "cosmos3", ru("ct1"), job="cosmos3-transfer")
    app = ui.App(fake)
    step = lambda sid: {r["run_id"]: r["substep"] for r in app.step(sid)["runs"]}  # noqa: E731
    assert step("augmentation") == {
        R_XFER: "transfer",
        ru("mv1"): "transfer-mv",
        ru("w1"): "cosmos3-wsm",
        ru("a1"): "cosmos3-auto",
        ru("x1"): None,
        ru("ct1"): "cosmos3-transfer",
    }
    # a direct EC2 or Step Functions run without run.json yet: one stage writes runs/nurec/
    assert step("reconstruction") == {R_DONE: "nurec", R_SFN: "nurec", R_DIRECT: "nurec", ru("nr1"): "nurec-render"}
    assert step("training") == {R_GYM: "alpagym", ru("run01"): "alpamayo15"}
    assert step("validation") == {R_SIM: "alpasim", R_BATCH: "alpasim-batch"}


def test_validation_holds_the_open_loop_bench_and_puts_each_run_in_one_loop_group(fake, monkeypatch):
    # the Alpamayo 2 Edge bench (open loop, direct EC2) sits on Validation; its SFT recipe stays on Training. An
    # AlpaSim run on the logged path (run.json params ego=logged) is in Open loop only
    station = {d: s["id"] for s in ui.STEPS for _, d in s["dirs"]}
    assert station["alpamayo2edge"] == "validation"
    assert {station[d] for d in ("alpamayo1", "alpamayo15", "alpamayo2super", "alpamayo2edgesft")} == {"training"}
    # a running AlpaSim run has no run.json yet, and an execution without a run folder has no params: Closed loop
    assert ui.loop_group({"dir": "alpasim", "params": {}}) == ui.loop_group({"dir": "alpasim"}) == "closed"
    gpu = fake.s3["gpu"].objects
    doc = lambda stage, params: json.dumps(  # noqa: E731
        {"stage": stage, "status": "SUCCEEDED", "started": "2026-10-30T08:00:00Z", "params": params}
    ).encode()
    gpu[run_key("alpasim", ru("log01"), "run.json")] = doc("alpasim", {"ego": "logged"})
    gpu[run_key("alpamayo2edge", ru("edge01"), "run.json")] = doc("alpamayo2edge", {"tag": "edge01"})
    app = ui.App(fake)
    s = app.step("validation")
    assert {r["run_id"]: r["group"] for r in s["runs"]} == {
        R_SIM: "closed",
        R_BATCH: "closed",
        ru("log01"): "open",
        ru("edge01"): "open",
    }
    assert s["group_counts"] == {"closed": 2, "open": 2}
    # the logged-path AlpaSim run names the open loop as its Step; the closed-loop runs keep the stage's step
    labels = {r["run_id"]: r.get("step_label") for r in s["runs"]}
    assert labels[ru("log01")] == ui.OPEN_LOOP_STEP and labels[R_SIM] is None
    assert ru("edge01") not in {r["run_id"] for r in app.step("training")["runs"]}
    # each part keeps its own newest rows: a large Closed loop cannot push the open runs out of the page
    monkeypatch.setattr("pipeline_cli.ui.app_stations.STEP_ROWS", 1)
    assert sorted(r["group"] for r in ui.App(fake).step("validation")["runs"]) == ["closed", "open"]


def test_each_station_s_tooltip_is_one_plain_sentence(fake):
    # A station's tooltip on the line starts with its one sentence (tip): no folder, stack or gate in it (its About
    # text on its page has them), and it reaches the line's read
    for s in ui.STEPS:
        say = s["tip"]
        assert say.endswith(".") and ". " not in say and len(say) <= 120, s["id"]
        assert not re.search(r"/|PhysicalAiAuto|\[stages\.|=", say), s["id"]
    assert all(s.get("tip") for s in ui.App(fake).pipeline()["steps"])


def test_narrow_cells_wrap_or_keep_their_whole_words():
    # The open Flywheel band has a cell for each loop, side by side and in one column on a narrow screen: a loop's lamp
    # (a gate's words: Simulator gate: GO, 1 warning, …) wraps after its mark, which stays on its first line. The line's
    # names are 12 px on a phone (560 px and less), on every page, so each one shows whole in its unit from 360 px.
    # The masthead's solution name keeps its whole name in its title; a phone shows its first words whole (the rest
    # hides below 600 px), not the whole name cut by an ellipsis
    css = (ui.STATIC / "app.css").read_text()
    rule = lambda name: " ".join(b for s, b in re.findall(r"([^{}]+)\{([^{}]*)\}", css) if name in s)  # noqa: E731
    assert "white-space: normal" in rule(".fw-bl-state .status") and "flex: none" in rule(".fw-bl-state .status > .mk")
    phone = css[css.index("@media (max-width: 560px) {\n  /* The masthead does not stick") :]
    phone = phone[: phone.index("\n}\n")]
    assert re.search(r"\n  \.station \.name \{[^}]*font-size: 12px; line-height: 16px;", phone)
    assert "grid-template-columns: repeat(3, minmax(0, 1fr))" in rule(".fw-loops")
    narrow = re.search(r"@media \(max-width: 759px\) \{ \.fw-loops \{ ([^}]*) \} \}", css)
    assert narrow and "grid-template-columns: minmax(0, 1fr)" in narrow[1]
    html = (ui.STATIC / "index.html").read_text()
    name = re.search(r'<span class="wordmark"([^>]*)>([^<]+)<span class="wordmark-rest">([^<]+)</span></span>', html)
    assert name and f'title="{name[2]}{name[3]}"' in name[1] and name[2] == "Physical AI Toolchain"
    assert "display: none" in rule(".wordmark-rest")


NO_DRIVES_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("const noDrivesText = ");
const link = (href, text) => text;
const t = new Function("link", `${js.slice(at, js.indexOf(";\n", at) + 1)} return noDrivesText;`)(link);
const say = (x) => x.join("");
console.log(JSON.stringify([say(t({drives: [], older: ["d1"]})), say(t({drives: [], older: []})), say(t({drives: []}))]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_home_s_drives_board_says_no_drive_record_yet_above_drives_without_one(tmp_path):
    # Home's Drives board without a drive record (js/overview.js noDrivesText): with drives listed under it as without
    # a record, No drive record yet, never No drive yet above them; else No drives yet, plural as everywhere else
    script = tmp_path / "drives.mjs"
    script.write_text(NO_DRIVES_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "overview.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    older, none, unread = json.loads(r.stdout)
    assert older == "No drive record yet. Upload a drive on Ingest, or import a public dataset on Datasets."
    assert none == unread == "No drives yet. Upload a drive on Ingest, or import a public dataset on Datasets."


TITLE_WRAP_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const cutOf = (from, to) => js.slice(js.indexOf(from), js.indexOf(to, js.indexOf(from)) + to.length);
const h = (tag, a) => `<${a.class}>${a.text}`, breakable = (t) => t;
const shownOf = new Function("h", "breakable", "title", "o",
  `${cutOf("const cut = !o.mono", "] : title;")} return shown;`);
const headWords = new Function("h", `${cutOf("const headWords = ", ": t);")} return headWords;`)(h);
console.log(JSON.stringify({
  titles: ["Cosmos 3 (Nano Transfer-Auto)", "NuRec runs", "a (b) c"].map((t) => shownOf(h, breakable, t, {})),
  mono: shownOf(h, breakable, "runs/nurec/ (x)", {mono: true}),
  heads: ["Off-road", "At-fault collision", "Scene", null].map(headWords)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_title_s_variant_is_one_piece_and_a_column_head_keeps_its_hyphenated_words(tmp_path):
    # js/parts.js pageHeader: a title that ends in a bracketed variant puts the variant in its own span (app.css
    # .title-part: it moves to the next line whole); a mono title (a key) and a title with words after the brackets stay
    # as they are. table(): a column head keeps each hyphenated word in a nowrap span, so Off-road never breaks at "-"
    script = tmp_path / "title_wrap.mjs"
    script.write_text(TITLE_WRAP_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["titles"] == [["Cosmos 3 ", "<title-part>(Nano Transfer-Auto)"], "NuRec runs", "a (b) c"]
    assert got["mono"] == "runs/nurec/ (x)"
    assert got["heads"] == [["<nowrap>Off-road"], ["<nowrap>At-fault", " collision"], "Scene", None]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_pai_toml_setting_in_text_is_one_code_that_breaks_only_between_table_and_key(tmp_path):
    # A pai.toml setting in a sentence (dom.js prose) and in a `…` span (parts.js codeSpans) is one code element of two
    # unbreakable pieces, its [table] and its key = value, so a narrow box breaks it only between them (never at the
    # hyphen of a table name, never before "true"); a one-word literal (DRY_RUN=1) stays on one line
    head = LINE_PAINT_JS[: LINE_PAINT_JS.index("const dom = await import")]
    script = tmp_path / "prose.mjs"
    script.write_text(
        head
        + """const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const def = js.slice(js.indexOf("const codeSpans = "), js.indexOf("const explainDl = "));
const codeSpans = new Function("h", "settingCode", `${def}\nreturn codeSpans;`)(dom.h, dom.settingCode);
const codes = (xs) => xs.filter((x) => x instanceof El).map((x) => [x.textContent, x.className,
  x.kids.filter((k) => k instanceof El).map((k) => [k.textContent, k.className])]);
console.log(JSON.stringify({prose: codes(dom.prose("Set [stages.dataset-import] enabled = true in pai.toml, then DRY_RUN=1.")),
  spans: codes(codeSpans("Needs `[tools.flywheel] schedule = true` and `DRY_RUN=1`."))}));
"""
    )
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "parts.js"), str(js / "dom.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["prose"] == [
        [
            "[stages.dataset-import] enabled = true",
            "",
            [["[stages.dataset-import]", "nowrap"], ["enabled = true", "nowrap"]],
        ],
        ["DRY_RUN=1", "nowrap", []],
    ]
    assert got["spans"] == [
        ["[tools.flywheel] schedule = true", "", [["[tools.flywheel]", "nowrap"], ["schedule = true", "nowrap"]]],
        ["DRY_RUN=1", "nowrap", []],
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_command_breaks_a_long_argument_only_after_its_slash_or_colon(tmp_path):
    # A plan line on a phone (parts.js cmdWords): an argument longer than the line may wrap after its / or :, so a
    # run ID in it stays whole
    head = LINE_PAINT_JS[: LINE_PAINT_JS.index("const dom = await import")]
    script = tmp_path / "cmd.mjs"
    script.write_text(
        head
        + """const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const def = js.slice(js.indexOf("function cmdWords(text, keys) {"), js.indexOf("// Commands live in two places."));
const cmdWords = new Function("h", "mask", "PROFILE_TITLE", `${def}\\nreturn cmdWords;`)(dom.h, (x) => x, "");
const toks = cmdWords("pai flywheel review flywheel-mine/01m65fdtg0000000000000001c --drop scene-b:map-problem")
  .filter((x) => x instanceof El);
console.log(JSON.stringify(toks.map((t) => t.kids.filter(Boolean).map((k) => (k instanceof El ? `<${k.tag}>` : k.textContent)))));
"""
    )
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "parts.js"), str(js / "dom.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        ["pai"],
        ["flywheel"],
        ["review"],
        ["flywheel-mine/", "<wbr>", "01m65fdtg0000000000000001c"],
        ["--drop"],
        ["scene-b:", "<wbr>", "map-problem"],
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_registry_key_in_an_approve_plan_says_what_it_is_in_its_title(tmp_path):
    # The approve plan shows the registry key by its first 12 characters beside a version named by its pin (AlpaSim
    # v2026.12 → 9b9b9b9b9b9b): its title names it, so a reader knows which hash is which
    head = LINE_PAINT_JS[: LINE_PAINT_JS.index("const dom = await import")]
    script = tmp_path / "key.mjs"
    script.write_text(
        head
        + """const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const def = js.slice(js.indexOf("function cmdWords(text, keys) {"), js.indexOf("// Commands live in two places."));
const cmdWords = new Function("h", "mask", "PROFILE_TITLE", `${def}\\nreturn cmdWords;`)(dom.h, (x) => x, "");
const key = "c".repeat(64);
const tok = cmdWords(`pai flywheel registry approve simulator ${key}`, {[key]: "Registry key of AlpaSim v2026.12"})
  .filter((x) => x instanceof El).pop();
console.log(JSON.stringify([tok.textContent, tok.attrs.title]));
"""
    )
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "parts.js"), str(js / "dom.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        "c" * 12 + "…",
        f"Registry key of AlpaSim v2026.12: {'c' * 64}. Copy copies it whole",
    ]


def test_the_search_station_s_example_clip_key_is_one_that_search_takes():
    # The Search hint's query by example names the clip key of the layout (bin/search.sh refuses an older form)
    from stacks import layout as L

    (step,) = [s for s in ui.STEPS if s["id"] == "search"]
    key = re.search(r"--query-clip (\S+)", step["hint"]).group(1).strip("'")
    real = (
        key.replace("<source>", "own")
        .replace("<drive>", "dr-a")
        .replace("<NNNNNN>", "000001")
        .replace("<camera>", "front")
    )
    assert real == L.clip_file("own", "dr-a", 1, "front") and L.parse_clip_file("datalake", real)


def test_compare_and_decide_counts_what_waits_and_is_never_green_without_a_decision(fake, monkeypatch):
    gpu = fake.s3["gpu"].objects
    gate = ru("gate01", 0)
    gpu[run_key("flywheel-gate", gate, "run.json")] = run_json("flywheel-gate", gate)
    waiting = [{"kind": "decide"}, {"kind": "drift"}, {"kind": "review"}]  # a mining review is not a decision
    monkeypatch.setattr(ui.App, "flywheel_view", lambda self: {"setup": True, "waiting": waiting})
    s = ui.App(fake).step("decide")
    assert (s["state"], s["word"], s["waiting"]) == ("caution", "2 to decide", 2)
    # nothing waits: a neutral mark with the newest gate's time, though the gate run succeeded
    waiting[:] = [{"kind": "review"}]
    s = ui.App(fake).step("decide")
    assert (s["state"], s["word"], s["latest"]["id"]) == ("idle", "Nothing waits", gate) and s["latest_time"]
    # a decided gate whose verdict fell (NO-GO: a gate that completed and said no, ⊘, not a failure) needs no look:
    # its verdict is the head's Outcome, not the station's word
    nogo = {"component": "simulator", "version_key": "0" * 12, "verdict": "NO-GO"}
    gpu[run_key("flywheel-gate", gate, "gate.json")] = json.dumps(nogo).encode()
    s = ui.App(fake).step("decide")
    assert (s["latest"]["result"]["kind"], s["state"], s["word"]) == ("negative", "idle", "Nothing waits"), s
    monkeypatch.setattr(ui.App, "flywheel_view", lambda self: {"setup": False, "error": "x"})  # a Spec breaks a rule
    assert ui.App(fake).step("decide")["state"] == "unknown"

    def unread(self):
        raise RuntimeError("AccessDenied")

    monkeypatch.setattr(ui.App, "flywheel_view", unread)
    assert ui.App(fake).step("decide")["state"] == "unknown"
    # a failed gate run (billed) keeps its state before what waits: home's row, never hidden behind N to decide
    waiting[:] = [{"kind": "decide"}]
    monkeypatch.setattr(ui.App, "flywheel_view", lambda self: {"setup": True, "waiting": waiting})
    bad = ru("gate02", 0)
    gpu[run_key("flywheel-gate", bad, "run.json")] = run_json("flywheel-gate", bad, "FAILED", "2026-10-30T09:00:00Z")
    s = ui.App(fake).step("decide")
    assert (s["state"], s["latest"]["id"], s["waiting"], s.get("word")) == ("failed", bad, 1, None)
    # also when the Flywheel cannot be read or its Spec breaks a rule
    for view in (unread, lambda self: {"setup": False, "error": "x"}):
        monkeypatch.setattr(ui.App, "flywheel_view", view)
        assert ui.App(fake).step("decide")["state"] == "failed"


def test_labelling_holds_the_label_stages_and_ext3_stays_on_curation(fake):
    steps = {s["id"]: s for s in ui.STEPS}
    assert steps["labelling"]["stages"] == ["autolabel", "annotation", "autolabel-train"]
    assert steps["curation"]["stages"] == ["curate"]
    assert {p for _, p in steps["labelling"]["data"]} == {"datasets/labels/", "runs/desktop/labels/"}
    # the reference stage stays data: Labelling shares 3 with Curation, and an external ext3 stage is on Curation
    assert steps["labelling"]["stage"] == steps["curation"]["stage"] == "3"
    ext = "ext3-acme-label"
    rid = ru("ext3run")
    fake.s3["gpu"].objects[run_key(ext, rid, "run.json")] = run_json(ext, rid)
    got = {s["id"]: s for s in ui.App(fake).steps()}
    assert ["gpu", ext] in got["curation"]["dirs"] and ["gpu", ext] not in got["labelling"]["dirs"]


def test_steps_and_pipeline_strip(fake):
    app = ui.App(fake)
    steps = {s["id"]: s for s in app.pipeline()["steps"]}
    # the one drive is an older raw/ drive without a record: the Drives table has none, so the word counts that drive
    # (never No drives yet beside its probe job) with the idle lamp, and the counts name it apart; the line has the
    # short form, which fits a station
    ing = steps["ingest"]
    assert (ing["state"], ing["word"], ing["drives_count"]) == ("idle", "1 drive without a record", 1)
    assert ing["short_word"] == "1 raw drive"
    assert (ing["counts"]["drives"], ing["counts"]["unrecorded"]) == (0, 1)
    assert steps["ingest"]["summary"] == "1 drive(s), 1 decoded, 0 run(s), 1 job(s); latest SUCCEEDED"
    qc = steps["qc"]
    assert qc["state"] == "failed" and qc["jobs_count"] == 1 and qc["runs_count"] == 1  # the QC job, not split
    # -c recordings=true adds the recording queue (the recording and NCore jobs); off in this fixture
    assert qc["notes"] == [
        "Recording jobs are off: set [stages.recordings] enabled = true in pai.toml, then deploy",
        "Anonymise jobs are off: set [stages.anonymise] enabled = true in pai.toml, then deploy",
    ]
    assert qc["summary"] == "1 run(s), 1 job(s); latest FAILED"
    # no page read the drive table yet: Curation's word has no lamp colour, never its split job's Succeeded
    cur = steps["curation"]
    assert (
        (cur["state"], cur["word"]) == ("idle", "—")
        and cur["jobs_count"] == 1
        and cur["notes"] == ["Caption jobs are off: set [stages.captions] enabled = true in pai.toml, then deploy"]
    )
    assert steps["search"]["state"] == "idle"
    assert steps["augmentation"]["state"] == "ok" and steps["augmentation"]["runs_count"] == 1
    assert steps["reconstruction"]["state"] == "running" and steps["reconstruction"]["runs_count"] == 3
    # both NuRec runs that are running (direct EC2 and Step Functions) count, not only the newest one
    assert steps["reconstruction"]["counts"]["running"] == 2 and qc["counts"]["running"] == 0
    assert steps["training"]["state"] == "ok" and steps["training"]["loops_count"] == 0
    assert steps["validation"]["runs_count"] == 2 and steps["validation"]["evaluations_count"] == 1
    assert steps["lineage"]["state"] == "off"
    # the export station is built (`launch alpamayo-export`): with no runs, the station is idle, not planned
    assert steps["export"]["state"] == "idle" and steps["export"]["summary"] == "0 run(s)"
    assert "runs" not in steps["reconstruction"]  # the strip carries counts, the step view the lists
    assert app.other_dirs() == {
        "gpu": [],
        "lake": [],
    }  # a folder outside runs/stage=<dir>/ is no stage; stage folders not repeated


def test_a_dataset_import_is_the_ingest_stations_latest_and_counts_once(fake):
    # the import's queue is off here: no note and no error without a run, and the newest probe job is the latest
    ing = ui.App(fake).step("ingest")
    assert ing["latest"]["kind"] == "job" and ing["counts"]["runs"] == 0 and not ing.get("missing")
    assert "import" not in str(ing["notes"])
    # one array job runs all shards of an import: its two runs count, not the job
    ids = [ulid_run(120), ulid_run(121)]
    fake.ssm.params["/pai-auto/ingest/dataset-import-job-queue"] = "pai-auto-dataset-import"
    fake.others["batch"].jobs.append(
        {
            "jobId": "imp-1",
            "jobName": "dataset-import-nuscenes",
            "status": "SUCCEEDED",
            "createdAt": MS + 48 * 3600_000,
            "_queue": "pai-auto-dataset-import",
            "_env": [{"name": "IMPORT_RUN_IDS", "value": ",".join(ids)}],
        }
    )
    for n, rid in enumerate(ids):
        fake.s3["lake"].objects[run_key("dataset-import", rid, "run.json")] = run_json(
            "dataset-import", rid, started=f"2027-10-30T1{n}:00:00Z"
        )
    ing = ui.App(fake).step("ingest")
    assert (ing["latest"]["kind"], ing["latest"]["bucket"], ing["latest"]["dir"]) == ("run", "lake", "dataset-import")
    assert ing["latest"]["id"] == ids[1] and ing["latest_time"] == ing["latest"]["time"]
    assert {r["run_id"] for r in ing["runs"]} == set(ids)
    assert (ing["counts"]["runs"], ing["counts"]["jobs"]) == (2, 1)  # the job is the probe's
    # a failed import has no failure in its run.json: its first reason, else its first failed scene, says why
    for n, (params, why) in enumerate(
        [
            ({"reasons": ["no source record"], "failed": {"s1": "x"}}, "no source record"),
            ({"reasons": [], "failed": {"s1": "no camera", "s2": "y"}}, "scene s1: no camera (and 1 more)"),
        ]
    ):
        rid = ulid_run(122 + n)
        doc = {"stage": "dataset-import", "status": "FAILED", "started": f"2027-10-31T1{n}:00:00Z", "params": params}
        fake.s3["lake"].objects[run_key("dataset-import", rid, "run.json")] = json.dumps(doc).encode()
        ing = ui.App(fake).step("ingest")
        assert (ing["state"], ing["latest"]["id"], ing["latest"]["reason"]) == ("failed", rid, why)


def test_ingest_says_no_drives_yet_only_without_a_record_and_without_a_raw_drive(fake):
    # no drive record and no raw/ drive: No drives yet, though a probe job ran; two raw/ drives: their count
    lake = fake.s3["lake"].objects
    for k in [k for k in lake if k.startswith("raw/")]:
        del lake[k]
    ing = ui.App(fake).step("ingest", page=False)
    assert (ing["state"], ing["word"], ing["counts"].get("unrecorded")) == ("idle", "No drives yet", None)
    lake["raw/d1/a.mp4"] = lake["raw/d2/a.mp4"] = b"a"
    ing = ui.App(fake).step("ingest", page=False)
    assert (ing["word"], ing["short_word"]) == ("2 drives without a record", "2 raw drives")


# The narrowest station is 89 px wide (a 768 px window). At the station's 14 px a word takes about 6.5 px a character
# (1 drive without a record is about 156 px), so 13 characters fit
LINE_WORD_CHARS = 13


def test_each_station_word_of_the_server_fits_the_line_or_has_a_short_form(fake, monkeypatch):
    # Each word that the server builds for the line (Ingest's and Curation's output, the idle words, Compare and
    # decide's), with counts of two and three digits: the line shows its short_word, else its word, on one line
    def table(*steps, older=()):
        drives = [{"name": f"d{i}", "source": "own", "steps": x} for i, x in enumerate(steps)]
        return {"drives": drives, "older": [*older]}

    app = ui.App(fake)
    monkeypatch.setattr(ui.App, "_clip_count", lambda self, row: 999)
    cases = [
        ("ingest", table([{"id": "extracted", "state": "failed"}]), {"drives": 1}),
        ("ingest", table([{"id": "extracted", "state": "negative"}]), {"drives": 1}),
        ("ingest", table([{"id": "extracted", "state": "done"}]), {"drives": 1}),
        ("ingest", table([]), {"drives": 99}),
        ("ingest", table(older=["d1"]), {"drives": 0, "unrecorded": 99}),
        ("ingest", table(), {"drives": 0}),
        ("curation", table([{"id": "index", "state": "done"}]), {}),
        ("curation", table(older=["d1"]), {}),
        ("curation", table(), {}),
        ("curation", None, {}),
    ]
    words = []
    for sid, rows, counts in cases:
        monkeypatch.setattr(ui.App, "drive_rows", lambda self, rows=rows: rows)
        words.append(app.output_word(sid, {"counts": counts}, page=True))
    for waiting in ([{"kind": "decide"}] * 99, []):
        monkeypatch.setattr(ui.App, "flywheel_view", lambda self, w=waiting: {"setup": True, "waiting": w})
        words.append(ui.App(fake).step("decide"))
    words += [{"word": s["idle"]} for s in ui.STEPS if s.get("idle")]
    assert {w["word"] for w in words} == {
        "Recording check failed",
        "Recording check did not pass",
        "Check passed",
        "99 drives",
        "99 drives without a record",
        "No drives yet",
        "999 clips",
        "No clip index",
        "No clips yet",
        "—",
        "99 to decide",
        "Nothing waits",
        "No training",
    }
    for w in words:
        assert len(w.get("short_word") or w["word"]) <= LINE_WORD_CHARS, w["word"]


def test_a_quarantine_or_a_run_without_run_json_needs_a_look_and_is_not_a_failure(fake):
    # FAIL (QC quarantined) and NO_RUN_JSON are the yellow triangle on every page; the strip once called them failed,
    # so the line showed a coral cross and the home sentence said the stage failed
    assert {ui.state(x) for x in ("FAIL", "NO_RUN_JSON")} == {"caution"}
    assert {ui.state(x) for x in ("FAILED", "TIMED_OUT", "ABORTED")} == {"failed"}
    fake.s3["gpu"].objects[run_key("transfer", ru("t2"), "run.json")] = run_json(
        "transfer", ru("t2"), status="FAIL", started="2026-10-30T09:30:00Z"
    )
    gone = ru("gone")  # a direct EC2 run that ended before it wrote run.json (its log is newer than g1)
    fake.s3["gpu"].objects[run_key("alpagym", gone, "alpagym.log")] = b"ended"
    fake.others["ec2"].describe_instances = lambda Filters: {
        "Reservations": [
            {
                "Instances": [
                    {
                        "InstanceId": "i-0gone001",
                        "State": {"Name": "terminated" if i == gone else "running"},
                        "Tags": [{"Key": "RunId", "Value": i}],
                    }
                    for i in Filters[0]["Values"]
                ]
            }
        ]
    }
    steps = {s["id"]: s for s in ui.App(fake).pipeline()["steps"]}
    assert (steps["augmentation"]["state"], steps["augmentation"]["latest_status"]) == ("caution", "FAIL")
    assert (steps["training"]["state"], steps["training"]["latest_status"]) == ("caution", "NO_RUN_JSON")
    assert steps["qc"]["state"] == "failed" and steps["reconstruction"]["state"] == "running"  # unchanged


def test_each_stage_names_its_newest_item_for_the_attention_list(fake):
    steps = {s["id"]: s for s in ui.App(fake).pipeline()["steps"]}
    assert steps["qc"]["latest"] == {
        "time": "2026-10-30T11:00:00Z",
        "status": "FAILED",
        "kind": "job",
        "id": "j-1",
        "name": "qc-auto",
        "reason": None,
    }
    latest = steps["reconstruction"]["latest"]
    assert (latest["kind"], latest["bucket"], latest["dir"], latest["status"]) == ("run", "gpu", "nurec", "RUNNING")
    assert "latest" not in steps["export"] and steps["export"]["latest_status"] is None
    assert ui.App(fake, operate=True).launch_spec()["stages"]["nurec"]["types"] == ui.stages.STAGES["nurec"]["types"]


def test_qc_and_split_jobs_share_a_queue_and_are_told_apart(fake):
    app = ui.App(fake)
    assert [(j["id"], j["kind"]) for j in app.step("qc")["jobs"]] == [("j-1", "qc")]
    assert [(j["id"], j["kind"]) for j in app.step("curation")["jobs"]] == [("j-2", "split")]  # by job definition
    assert [(j["id"], j["kind"]) for j in app.step("ingest")["jobs"]] == [("j-3", "probe")]  # the probe-auto job


# The run ID that `data ncore` allocated (its job's RUN_ID)


def recording_aws() -> FakeAws:
    """sample_aws with -c recordings=true: the recording queue with a recording-auto job and a `data ncore` job, and the
    NCore run that job wrote in the restricted bucket (its run ID is the job's RUN_ID)."""
    aws = sample_aws()
    aws.ssm.params.update(
        {
            "/pai-auto/ingest/recording-job-queue": "pai-auto-recording",
            "/pai-auto/ingest/ncore-job-definition": f"arn:aws:batch:us-east-2:{ACCOUNT}:job-definition/pipeline-ncore:1",
        }
    )
    aws.others["batch"].jobs += [
        {
            "jobId": "rec-1",
            "jobName": "recording-auto",
            "status": "RUNNING",
            "createdAt": MS + 3 * 3600_000,
            "_queue": "pai-auto-recording",
        },
        {
            "jobId": "ncore-job-1",
            "jobName": "ncore-d1",
            "status": "SUCCEEDED",
            "createdAt": MS + 3600_000,
            "jobDefinition": f"arn:aws:batch:us-east-2:{ACCOUNT}:job-definition/pipeline-ncore:1",
            "_queue": "pai-auto-recording",
            "_env": [{"name": "RUN_ID", "value": NC_RUN}],
        },
    ]
    aws.s3["restricted"].objects[layout.run_prefix("ncore", NC_RUN, "restricted") + "run.json"] = run_json(
        "ncore", NC_RUN, started="2026-10-30T10:00:00Z"
    )
    return aws


def test_recording_and_ncore_jobs_sit_in_ingest_and_qc():
    app = ui.App(recording_aws())
    assert [(j["id"], j["kind"]) for j in app.step("ingest")["jobs"]] == [("rec-1", "recording"), ("j-3", "probe")]
    qc = app.step("qc")
    assert [(j["id"], j["kind"]) for j in qc["jobs"]] == [("j-1", "qc"), ("ncore-job-1", "ncore")]
    assert {r["run_id"] for r in qc["runs"]} == {R_ANON, NC_RUN} and "recording jobs off" not in str(qc["notes"])
    assert app.step("ingest")["counts"]["running"] == 1  # a billed six-hour recording job counts
    # the job page knows both jobs, with the queue and kind the page maps to a station
    rec, nc = app.job("rec-1"), app.job("ncore-job-1")
    assert (rec["queue"], rec["kind"], nc["queue"], nc["kind"]) == ("recording", "recording", "recording", "ncore")
    assert (app.job("j-1")["queue"], app.job("j-1")["kind"]) == ("ingest", "qc")
    # one conversion is one job and one run folder: the activity charts count it once
    a = app.activity(14, now=T0 + dt.timedelta(days=1))
    at_ten = [(i["kind"], i["dir"]) for i in a["items"] if i["stage"] == "qc" and i["time"] == "2026-10-30T10:00:00Z"]
    assert at_ten == [("run", "ncore")]  # the run folder, not also its job ncore-job-1
    # the job page opens the restricted bucket's run of the job (its RUN_ID)
    assert nc["run"] == {"b": "restricted", "dir": "ncore", "id": NC_RUN} and "run" not in rec


def test_alpasim_and_alpagym_pages_name_track_log_when_tracking_is_deployed(fake):
    assert ui.App(fake).run("alpasim", R_SIM)["tracking"] is None  # no PhysicalAiAutoTracking
    fake.ssm.params["/pai-auto/tracking/tracking-uri"] = f"arn:aws:sagemaker:us-east-2:{ACCOUNT}:mlflow-app/x"
    page = ui.App(fake).run("alpasim", R_SIM)
    assert page["tracking"] == {
        "track": f"{CLI} track log --run alpasim/{R_SIM} --region us-east-2",
        "ui": f"{CLI} track ui --region us-east-2",
    }
    assert "mlflow-app" not in json.dumps(page)  # the App's ARN is not sent
    assert ui.App(fake).run("nurec", R_DONE)["tracking"] is None  # track log indexes the stages of STAGES only
    track = (ROOT / "scripts/track.py").read_text()
    stages = next(
        ast.literal_eval(n.value)
        for n in ast.parse(track).body
        if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["STAGES"]
    )
    assert set(stages) == set(ui.TRACKED_DIRS)


def test_export_checksums_and_openscenario_files_read_as_text(fake):
    assert (
        ui.kind_of(run_key("alpamayo-export", ru("r1"), "onnx/SHA256SUMS")) == "text"
    )  # the export's integrity record
    assert ui.kind_of(f"{P_SIM}openscenario/resolved.xosc") == "text"
    assert ui.kind_of("runs/x/SHA256SUMS.bin") == "other"
    # the licence files next to a model made from Alpamayo weights (scripts/lineage/model_licence.py)
    for name in ("NOTICE", "LICENSE.OpenMDW-1.1"):
        assert ui.kind_of(run_key("alpagym", ru("r1"), f"driver/{name}")) == "text", name


def test_reviewed_label_sets_are_shown_but_desktop_folders_stay_hidden(fake):
    fake.s3["gpu"].objects["runs/desktop/labels/set1/labels.json"] = b"{}"
    app = ui.App(fake)
    app.check_key("gpu", "runs/desktop/labels/set1/labels.json")
    assert [o["key"] for o in app.browse("gpu", "runs/desktop/labels/")["objects"]] == []
    assert app.browse("gpu", "runs/desktop/labels/")["prefixes"] == ["runs/desktop/labels/set1/"]
    for key in ("runs/desktop/", "runs/desktop/i-0123456789abcdef0/workspace/notes.txt", "runs/desktop/labelsx/a.json"):
        with pytest.raises(ui.Forbidden):
            app.check_key("gpu", key)
    assert "desktop" not in app.other_dirs()["gpu"]


def test_the_page_plays_no_original_and_names_the_spot_note():
    js = page_js(ui)
    assert "Play original" not in js and "DenyRawReads" not in js  # an original is a payload
    assert "On the direct EC2 path a Spot reclaim after this is not relaunched" in js
    assert "if Spot reclaims it, it is not relaunched" in (ROOT / "bin/run-gpu.sh").read_text()
    # FiftyOne review's billed operators ask on the desktop display (pai-fiftyone confirm_billed): the page says so
    assert (
        '"Billed actions"' in js
        and "no desktop display to confirm on" in (ROOT / "scripts/desktop/bin/pai-fiftyone").read_text()
    )


def test_the_lineage_deploy_names_the_data_lakes_region(fake):
    """Before PhysicalAiAutoLineage is there, the station's deploy is in the stack's region, the data lake's: the
    page's flags then add only --profile."""
    fake.src_region = "us-west-2"
    s = ui.App(fake).step("lineage")
    assert (
        s["state"] == "off"
        and s["hint"].split("\n")[0] == f"{CLI} infra deploy PhysicalAiAutoLineage --region us-west-2"
    )
    # also when the data lake is missing (the stage is unavailable: its hint comes after the data lake's deploy)
    del fake.ssm.params["/pai-auto/datalake/bucket"]
    s = ui.App(fake).step("lineage")
    assert s["state"] == "unavailable" and f"{CLI} infra deploy PhysicalAiAutoLineage --region us-west-2" in s["hint"]


def test_an_io_row_s_kind_keeps_a_tool_s_own_name():
    # a run.json input or output name in words: a tool's name in its own form, the other words in lower case
    names = ("alpasim_patch:x", "ncore_clip", "nurec-usdz", "accuracy/summary.json", "wsm_controls")
    assert [ui.io_kind(n) for n in names] == ["AlpaSim patch", "NCore clip", "NuRec USDZ", "Accuracy", "WSM controls"]


def test_lineage_step_shows_the_runner_brief(fake):
    fake.ssm.params["/pai-auto/lineage/table-bucket-arn"] = "arn:aws:s3tables:us-east-2:x:bucket/l"
    fake.s3["lake"].objects["lineage/brief/latest.json"] = json.dumps(
        {"ts": "2026-10-30T10:00:00Z", "nodes": 12, "edges": 30, "runs": 4}
    ).encode()
    s = ui.App(fake).step("lineage")
    assert s["state"] == "ok" and s["summary"] == "graph: 12 nodes, 30 edges, 4 runs"
    assert s["latest_time"] == "2026-10-30T10:00:00Z"


def test_a_deployed_lineage_stack_says_the_graph_is_not_built_and_shows_its_runner_and_log(fake):
    fake.ssm.params["/pai-auto/lineage/table-bucket-arn"] = "arn:aws:s3tables:us-east-2:x:bucket/l"
    s = ui.App(fake).step("lineage")
    assert (
        s["state"] == "idle" and s["summary"] == "PhysicalAiAutoLineage is deployed; the graph has not been built yet"
    )
    assert s["hint"].startswith(f"{CLI} lineage build\n") and s["lineage"] == {
        "runner": None,
        "log_key": None,
        "log_modified": None,
    }
    # a runner from the launch template (EC2's aws:ec2launchtemplate:id tag) is running and has written its log
    fake.others["ec2"].describe_launch_templates = lambda LaunchTemplateNames: (
        {"LaunchTemplates": [{"LaunchTemplateId": "lt-0abc"}]}
        if LaunchTemplateNames == ["pai-auto-lineage-runner"]
        else {}
    )
    fake.others["ec2"].describe_instances = lambda Filters: (
        {"Reservations": [{"Instances": [{"InstanceId": "i-0lineage", "LaunchTime": T0}]}]}
        if Filters[0] == {"Name": "tag:aws:ec2launchtemplate:id", "Values": ["lt-0abc"]}
        else {}
    )
    fake.s3["lake"].objects["lineage/brief/runner.log"] = b"+ dnf install -y python3.11\n"
    s = ui.App(fake).step("lineage")
    assert s["state"] == "running" and "i-0lineage" in s["summary"]
    assert (
        s["lineage"]["runner"]["instance_id"] == "i-0lineage" and s["lineage"]["log_key"] == "lineage/brief/runner.log"
    )


def test_training_and_validation_link_trained_weights(fake):
    # an improve loop's children: the run IDs of its input (bin/pipeline-run.sh improve), each with its step
    ids = {k: layout.new_run_id(ms=MS, rnd=n) for n, k in enumerate(("alpasim_base", "alpagym", "alpasim_trained"))}
    name = f"improve-loop-{layout.new_run_id(ms=MS, rnd=9)}"
    fake.others["stepfunctions"].executions[LOOP_SM] = [
        {
            "name": name,
            "status": "SUCCEEDED",
            "startDate": T0,
            "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-improve-loop:{name}",
            "input": json.dumps({"nurec_run": "n0", "run_ids": ids}),
        }
    ]
    app = ui.App(fake)
    loop = app.step("training")["loops"][0]
    assert [(c["step"], c["run_id"]) for c in loop["children"]] == [
        ("alpasim-base", ids["alpasim_base"]),
        ("alpagym", ids["alpagym"]),
        ("alpasim-trained", ids["alpasim_trained"]),
    ]
    assert app.step("validation")["evaluations"] == [
        {"alpasim": R_SIM, "alpagym": R_GYM, "status": "SUCCEEDED", "time": "2026-10-30T08:00:00Z"}
    ]


def test_without_the_stacks_the_steps_say_so():
    app = ui.App(FakeAws(params={"/pai-auto/artifacts/bucket": "", "/pai-auto/datalake/bucket": ""}))
    steps = {s["id"]: s for s in app.pipeline()["steps"]}
    assert steps["ingest"]["state"] == steps["reconstruction"]["state"] == "unavailable"
    # the stack and its real region come first, and the deploy command (a plan) is the page's first step
    assert steps["reconstruction"]["summary"] == "PhysicalAiAutoBase is not deployed in us-east-2"
    assert steps["ingest"]["summary"].startswith("PhysicalAiAutoDataLake is not deployed in us-east-2: ")
    assert "infra deploy PhysicalAiAutoBase --region us-east-2" in steps["reconstruction"]["deploy"]
    assert "infra deploy PhysicalAiAutoDataLake --region us-east-2" in steps["ingest"]["deploy"]
    with pytest.raises(ui.NotFound, match="^PhysicalAiAutoDesktop is not deployed in us-east-2$"):
        app.desktops()


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_page_names_the_stack_of_a_sentence_that_it_is_not_deployed():
    # the strip and home's Setup row show the stack's name (dom.js reasonText), never the server's whole sentence
    app = ui.App(FakeAws(params={"/pai-auto/artifacts/bucket": "", "/pai-auto/datalake/bucket": ""}))
    steps = {s["id"]: s for s in app.pipeline()["steps"]}
    got = [{"state": "unavailable", "summary": steps[k]["summary"]} for k in ("reconstruction", "ingest")]
    js = (
        f"const m = await import({json.dumps((ui.STATIC / 'js' / 'dom.js').as_uri())});"
        f"console.log(JSON.stringify({json.dumps(got)}.map(m.reasonText)));"
    )
    r = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["PhysicalAiAutoBase", "PhysicalAiAutoDataLake"]


def test_drive_follows_each_recording_through_the_lake(fake):
    files = {f["raw"]["key"]: f for f in ui.App(fake).drive("d1")["files"]}
    a, b = files["raw/d1/a.mp4"], files["raw/d1/b.mp4"]
    assert (a["qc"], a["anonymised_key"], a["clips_prefix"]) == ("PASS", "anonymised/d1/a.mp4", "clips/d1/a/")
    assert (b["qc"], b["qc_key"], b["anonymised_key"], b["clips_prefix"]) == (
        "FAIL",
        "quarantine/d1/b.mp4.qc.json",
        None,
        None,
    )
    d = ui.App(fake).drive("d1")  # an MCAP recording and its drive verdict in extracted/
    assert [(o["key"], o["manifest_key"]) for o in d["recordings"]] == [
        ("raw/d1/rec.mcap", "extracted/d1/manifest/rec.mcap.json")
    ]
    # only the verdict's fields the page shows (containers/recording/recording.py), with empty lists while it runs
    assert d["recording_verdict"] == {
        "verdict": "RUNNING",
        "run": "r1",
        "reasons": [],
        "warnings": [],
        "ncore_ready": False,
        "ncore_blockers": [],
        "finished": None,
    }


def test_a_drive_s_access_fix_deploys_in_the_data_lake_s_region(fake, monkeypatch):
    # an AccessDenied drive's How to fix deploys the data lake and ingest stacks: in a split layout that is the data
    # lake's region (a deploy in the GPU region would make a second data lake), and the new drive's upload and follow
    # go there
    monkeypatch.setenv("AWS_PROFILE", "operator")
    fake.src_region = "us-west-2"
    fix = ui.App(fake).drive("d1")["fix_cmds"]
    stacks = "PhysicalAiAutoDataLake PhysicalAiAutoIngest --region us-west-2 --profile operator"
    new = "--drive '<new-drive-id>' --src-region us-west-2 --region us-east-2 --profile operator"
    assert fix == {
        "diff": f"{CLI} infra diff {stacks}",
        "deploy": f"{CLI} infra deploy {stacks}",
        "upload": {
            "video": f"{CLI} data upload '<video.mp4>' --camera '<camera>' {new}",
            "recording": f"{CLI} data upload '<dir>' --rig '<rig.yaml>' {new}",
        },
        "follow": f"{CLI} data status {new}",
    }


def test_a_drive_shows_the_recording_job_s_cameras_and_its_verdict(fake):
    # the recording job writes validated/<drive>/<camera>.mp4.qc.json for each passed camera (its video is in
    # extracted/<drive>/<run>/, not raw/), which goes on to anonymised/ and clips/ as a QC manifest does
    lake = fake.s3["lake"].objects
    lake.update(
        {
            "validated/d1/camera_front_wide_120fov.mp4.qc.json": b"{}",
            "validated/d1/r1.recording.json": b"{}",
            "anonymised/d1/camera_front_wide_120fov.mp4": b"blur",
            "anonymised/d1/camera_front_wide_120fov.mp4.anon.json": b"{}",
            "clips/d1/camera_front_wide_120fov/clip_000.mp4": b"c",
            "extracted/d1/verdict.json": json.dumps(
                {
                    "verdict": "PASS",
                    "run": "r1",
                    "reasons": [],
                    "warnings": [f"gnss: few fixes in account {ACCOUNT}"],
                    "ncore_ready": True,
                    "ncore_blockers": [],
                    "checks": {"limits": {}},
                    "finished": "2026-10-30T10:00:00Z",
                    "sources": [{"key": "raw/d1/rec.mcap"}],
                }
            ).encode(),
        }
    )
    d = ui.App(fake).drive("d1")
    cam = next(f for f in d["files"] if f["raw"] is None)
    assert (cam["name"], cam["qc"], cam["anonymised_key"], cam["clips_prefix"], cam["camera"]) == (
        "camera_front_wide_120fov.mp4",
        "PASS",
        "anonymised/d1/camera_front_wide_120fov.mp4",
        "clips/d1/camera_front_wide_120fov/",
        True,
    )
    assert [f["name"] for f in d["files"]] == ["a.mp4", "b.mp4", "camera_front_wide_120fov.mp4"]  # one row per video
    v = d["recording_verdict"]
    assert (v["verdict"], v["ncore_ready"], v["warnings"]) == ("PASS", True, [f"gnss: few fixes in account {ACCOUNT}"])
    assert "checks" not in v and "sources" not in v  # only what the page shows
    js = page_js(ui)
    drive = js[js.index("async function viewDrive(name) {") : js.index("async function viewJob(id) {")]
    assert "maskErr(x)" in drive


def test_batch_job_log_and_environment_are_redacted(fake):
    j = ui.App(fake).job("j-1")
    env = {e["name"]: e["value"] for e in j["environment"]}
    assert env.pop("HF_TOKEN") == "…(redacted)" and env == {"QC_KEY": "raw/d1/a.mp4"}
    assert HF not in j["log"] and "HF_TOKEN=…(redacted)" in j["log"]
    assert (
        "#logsV2:log-groups/log-group/$252Faws$252Fbatch$252Fjob/log-events/qc$252Fdefault$252Fabc"
        in j["console"]["logs"]
    )


def test_a_job_log_comes_from_its_job_definition_s_log_group(fake):
    # The stack's job log group (the job definition's awslogs-group); a job without one keeps the Batch default group
    fake.others["batch"].jobs[0]["_log_group"] = "/pai-auto/batch/ingest"
    j = ui.App(fake).job("j-1")
    assert j["log_group"] == "/pai-auto/batch/ingest" and "start" in j["log"]
    assert "#logsV2:log-groups/log-group/$252Fpai-auto$252Fbatch$252Fingest/log-events/" in j["console"]["logs"]
    assert ui.App(fake).job("j-3")["log_group"] == "/aws/batch/job"
    assert fake.others["logs"].groups == ["/pai-auto/batch/ingest", "/aws/batch/job"]


def test_text_is_redacted_and_html_is_only_served_sandboxed(fake):
    app = ui.App(fake)
    t = app.text("gpu", f"{P_DONE}nurec.log", tail=True)
    assert HF not in t["text"] and AKID not in t["text"] and "line" in t["text"]
    assert ui.redact(f"HF_TOKEN={HF}") == "HF_TOKEN=…(redacted)"
    with pytest.raises(ui.Forbidden):
        app.text("gpu", f"{P_SIM}aggregate/video.mp4", tail=False)
    with pytest.raises(ui.Forbidden):
        app.open_object("gpu", f"{P_SIM}report.html", None)  # HTML never streams raw


# AlpaSim log lines in the pinned AlpaSim's format, with made-up values: the runtime's result line after its log
# record's time and level, an eval table (a row after a colour escape, a row after a \r) and the lines around them
ALPASIM_LOG = (
    "runtime-0-1     | 08:00:01.000 INFO:\tSaved 12 metric rows to /mnt/log_dir/rollouts\n"
    "runtime-0-1     | 08:00:01.000 INFO:\tAggregated metrics for r-1: {'offroad': '0.4242'}\n"
    "runtime-0-1     | ───────── Results ─────────\n"
    "runtime-0-1     | ┏━━━━━━━━━┳━━━━━━━━┓\n"
    "\x1b[36mruntime-0-1     |\x1b[0m │ offroad │ 0.4242 │\n"
    "runtime-0-1     | 50%\r│ collide │ 0.4242 │\n"
    "runtime-0-1     | └─────────┴────────┘\n"
    "[PHASE +90s] SUCCESS: simulation completed\n"
)
ALPASIM_LINES = ALPASIM_LOG.rstrip("\n").split("\n")  # a log event, a line of a followed output: \r stays in it


def test_a_run_s_log_text_withholds_alpasim_result_lines_of_a_confidential_run(server, fake, monkeypatch):
    """R-CONF (flywheel-ops D9): /api/text of a text in a run's folder (its log, txt-logs/) of a run on PhysicalAI-AV
    data, when that decision does not read or while the run has no run.json (the decision of `pai runs logs`; one that
    read is kept an hour for every text of the run, Refresh asks again): one withheld line for each block of result
    lines. A tail read that starts inside a line starts at its first whole line, and one that starts inside a table
    withholds its rows. An operator-data run's text is as it is."""
    from pipeline_cli.core import prefixes
    from pipeline_cli.lib import bench as lib_bench
    from pipeline_cli.lib import follow as lib_follow
    from pipeline_cli.ui import common as ui_common

    log, txt, record = f"{P_SIM}alpasim.log", f"{P_SIM}txt-logs/runtime-0.txt", f"{P_SIM}run.json"
    fake.s3["gpu"].objects.update({log: ALPASIM_LOG.encode(), txt: ALPASIM_LOG.encode()})
    said = []

    def decide(value):
        def run(_reader, d, run_id, doc=None):
            said.append(f"{d}/{run_id}")
            if isinstance(value, Exception):
                raise value
            return value

        return run

    def text(key, tail="0"):
        r, body = request(server, "GET", f"/api/text?b=gpu&key={urllib.parse.quote(key)}&tail={tail}")
        assert r.status == 200, body
        return json.loads(body)["text"]

    def withheld(t):
        assert "0.4242" not in t and "Aggregated metrics" not in t and lib_follow.WITHHELD not in t, t
        assert t.count(ui_common.WITHHELD) == 2 and "Results" in t and "Saved 12" in t and "SUCCESS" in t, t

    def refresh():  # Refresh: everything is read again, also a kept decision
        r, body = request(server, "GET", "/api/pipeline?refresh=1")
        assert r.status == 200, body

    # a decision that does not read is asked again on the next read; one that read answers every text of the run
    for value, asked in ((OSError("no read"), 2), (True, 1)):
        monkeypatch.setattr(lib_bench, "lineage_confidential", decide(value))
        for key in (log, txt):
            withheld(text(key))
        assert said == [f"alpasim/{R_SIM}"] * asked
        said.clear()
    refresh()
    monkeypatch.setattr(lib_bench, "lineage_confidential", decide(False))
    doc = fake.s3["gpu"].objects.pop(record)  # a running run: no walk (fail closed), nothing kept
    withheld(text(log))
    fake.s3["gpu"].objects[record] = doc
    assert said == [] and text(log) == ALPASIM_LOG and said == [f"alpasim/{R_SIM}"]
    # a tail read that starts after the marker of a result line: its values do not show; one that starts inside a
    # table: its rows are the table's (core.mask.Results inside), as in `pai runs logs --tail`
    end = "offroad │ 0.4242 │\nstep 9\n"
    fake.s3["gpu"].objects[log] = ("x\nruntime-0-1     | │ " + end).encode()
    monkeypatch.setattr(prefixes, "TEXT_MAX", len(end.encode()))
    for value in (True, False):
        refresh()
        monkeypatch.setattr(lib_bench, "lineage_confidential", decide(value))
        assert text(log, "1") == "step 9\n"
    # (a row without a decimal number: a │ row counts only inside a table)
    end = "x │\nruntime-0-1     | │ rollouts │ 12 │\nruntime-0-1     | └──┘\nstep 9\n"
    fake.s3["gpu"].objects[log] = ("runtime-0-1     | ┏━━┓\nruntime-0-1     | │ offroad │ " + end).encode()
    monkeypatch.setattr(prefixes, "TEXT_MAX", len(end.encode()))
    refresh()
    monkeypatch.setattr(lib_bench, "lineage_confidential", decide(True))
    assert text(log, "1") == f"{ui_common.WITHHELD}\nstep 9\n"
    # a CSV's rows are whole records: the tail read of a run's gpu.csv (the run page's chart) keeps its rows
    rows = "30, 0, 45 %\n60, 0, 47 %\n"
    fake.s3["gpu"].objects[f"{P_SIM}gpu.csv"] = ("timestamp, index, utilization.gpu [%]\n" + rows).encode()
    monkeypatch.setattr(prefixes, "TEXT_MAX", len(rows.encode()))
    assert text(f"{P_SIM}gpu.csv", "1") == rows


def test_a_batch_job_s_log_withholds_alpasim_result_lines_as_pai_runs_job(monkeypatch):
    """R-CONF (flywheel-ops D9): the log of a Batch job of a run as its run decides (lib.follow.confidential_run, as
    `pai runs job`); a job without a run withholds them always (lib.follow.JOB_WITHHELD, fail closed), and asks
    nothing."""
    from pipeline_cli.lib import bench as lib_bench
    from pipeline_cli.lib import follow as lib_follow
    from pipeline_cli.ui import common as ui_common

    aws = recording_aws()  # rec-1: a recording job without a run; ncore-job-1: data ncore's, of the run of its RUN_ID
    aws.others["logs"].get_log_events = lambda **kw: {"events": [{"message": x} for x in ALPASIM_LINES]}
    said = []
    for confidential in (True, False):
        monkeypatch.setattr(
            lib_bench,
            "lineage_confidential",
            lambda _r, d, rid, _doc=None, c=confidential: said.append(f"{d}/{rid}") or c,
        )
        app = ui.App(aws)
        t = app.job("rec-1")["log"]
        assert "0.4242" not in t and t.count(lib_follow.JOB_WITHHELD) == 2 and "SUCCESS" in t, t
        t = app.job("ncore-job-1")["log"]
        if confidential:
            assert "0.4242" not in t and t.count(ui_common.WITHHELD) == 2, t
        else:
            assert t == "\n".join(ALPASIM_LINES)
    assert said == [f"ncore/{NC_RUN}"] * 2


@pytest.mark.parametrize(
    "where,key",
    [
        ("gpu", "runs/desktop/i-0123456789abcdef0/workspace/notes.txt"),  # desktop backups
        ("gpu", "models/alpasim/p/w.bin"),  # not a prefix the UI reads
        ("gpu", "scripts/run_nurec.sh"),
        ("lake", "lineage/other.json"),  # only lineage/brief/
        ("other", "runs/x"),
    ],
)
def test_hidden_and_unlisted_prefixes_are_refused(fake, where, key):
    with pytest.raises((ui.Forbidden, ui.BadKey)):
        ui.App(fake).check_key(where, key)


def test_executions_of_other_state_machines_are_refused(fake):
    app = ui.App(fake)
    with pytest.raises(ui.Forbidden):
        app.execution(f"arn:aws:states:us-east-2:{ACCOUNT}:execution:someone-else:x")
    with pytest.raises(ui.BadKey):
        app.execution("arn:aws:states:us-east-2:bad")


def test_aws_access_is_read_only(fake, tmp_path, monkeypatch):
    app = ui.App(fake)
    fw = flywheel_records(fake, tmp_path)  # the Flywheel band and page, a component, a gate's Decision, a review
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    app.flywheel_view(), app.flywheel_component("simulator"), app.flywheel_decision(fw["gate"])
    app.flywheel_review_view(fw["mine"])
    app.pipeline()
    app.run("nurec", R_SFN)
    app.drive("d1")
    app.job("j-1")
    app.text("gpu", f"{P_DONE}nurec.log", tail=False)
    app.statemachine("nurec-stage-state-machine-arn")
    app.activity(14)
    fake.ssm.params[CACHE_PARAM] = CACHE_PROJECT  # the Cache page: CodeBuild builds, fill markers, ECR images
    fake.others.update(codebuild=FakeCodeBuild([cache_build(3, "SUCCEEDED")]), ecr=FakeECR([]))
    app.cache_view()
    for kind in sorted(ui.LOOKUP_KINDS):  # the Launch form's Browse lists
        app.lookup(kind)
    # the Pins page: the deployed pins.env copies through the session; its upstream reads (the internet) stand in here
    monkeypatch.setattr(lib_pins, "_ls_remote", lambda url: {})
    monkeypatch.setattr(lib_pins, "_get_json", lambda url: {"_http": 404})
    monkeypatch.setattr(lib_pins, "_registry_read", lambda value: {"_http": 404})  # the image pins' registries
    assert app.pins_view()["deployed"]["rows"]
    # describe-images on the cache's image repositories only
    repos = {ui.ALPASIM_REPO, ui.CURATOR_REPO, *(r for _, r in ui.NUREC_REPOS), ui.SCENARIO_REPO}
    assert set(fake.others["ecr"].repos) == repos
    allowed = {
        "get_parameter",
        "get_parameters",
        "list_objects_v2",
        "get_object",
        "head_object",
        "list_executions",
        "describe_execution",
        "get_execution_history",
        "list_jobs",
        "describe_jobs",
        "get_log_events",
        "describe_instances",
        "get_caller_identity",
        "describe_state_machine",
        "list_builds_for_project",
        "batch_get_builds",
        "describe_images",
        "list_vectors",  # lib.coverage, through containers/search/vector_index.py listed()
    }
    assert {name for _, name in fake.calls} <= allowed
    assert all(set(c) in ({"Name"}, {"Names"}) for c in fake.ssm.calls)  # by name, no WithDecryption
    # the UI and the library it shares with the CLI
    src = UI_SRC + "".join(f.read_text() for f in sorted((ROOT / "pipeline_cli/lib").glob("*.py")))
    calls = set(re.findall(r"\)\.([a-z_]+)\(", src)) | set(re.findall(r"\b(?:s3|sfn|batch|ec2|ecr)\.([a-z_]+)\(", src))
    aws_calls = {
        c
        for c in calls
        if c in allowed
        or re.match(
            r"(create|put|update|delete|start|stop|send|"
            r"terminate|run|submit|cancel|tag)_",
            c,
        )
    }
    assert aws_calls <= allowed, aws_calls - allowed
    assert "get_parameters_by_path" not in src and "WithDecryption" not in src


# --- HTTP ---------------------------------------------------------------------------------------------------------
def test_listens_on_loopback_only(server):
    assert ui.HOST == "127.0.0.1" and server.server_address[0] == "127.0.0.1"
    server = (ROOT / "pipeline_cli/ui/server.py").read_text()
    src = UI_SRC + (ROOT / "pipeline_cli/commands/ui.py").read_text()
    every_interface = str(ipaddress.IPv4Address(0))  # 0.0.0.0, the unspecified address
    assert (
        every_interface not in src and "[::]" not in src and server.count("Server((") == 1 and "Server((HOST," in server
    )


def test_pai_ui_serves_on_loopback_with_the_read_only_session_and_operates_only_with_yes(monkeypatch):
    """`pai ui` runs serve() in its own process: it binds 127.0.0.1 (no address option), reads through
    core.aws.session, and --operate serves the start buttons only with --yes; without it nothing listens."""
    sessions, bound = [], []

    class Bound:  # stands in for the HTTP server: records the address and returns at once (Ctrl-C)
        def __init__(self, address, handler):
            bound.append(address)

        def serve_forever(self):
            bound.append(self.app.operate)

        def server_close(self):
            pass

    monkeypatch.setattr(core_aws, "session", lambda env: sessions.append(env.region) or sample_aws())
    monkeypatch.setattr(ui_server, "Server", Bound)
    warmed = []  # the warm-up runs in its own thread: serve() does not wait for it
    monkeypatch.setattr(ui.App, "warm", lambda self: warmed.append(threading.current_thread().name))
    monkeypatch.setenv("OPERATE", "1")  # never read
    from pipeline_cli import cli as pai

    assert not {"--host", "--bind", "--address"} & {o for p in pai.root.commands["ui"].params for o in p.opts}
    run = lambda *a: CliRunner().invoke(pai.root, ["ui", "--port", "8799", "--region", "us-east-2", *a])  # noqa: E731
    assert run().exit_code == 0 and bound == [("127.0.0.1", 8799), False] and sessions == ["us-east-2"]
    end = time.monotonic() + 5
    while not warmed and time.monotonic() < end:
        time.sleep(0.01)
    assert warmed == ["warm"]
    r = run("--operate")
    assert r.exit_code == 0 and "start it:" in r.stderr and len(bound) == 2, r.output  # the plan: nothing listens
    assert run("--operate", "--yes").exit_code == 0 and bound[2:] == [("127.0.0.1", 8799), True]


def test_page_has_a_strict_csp_and_no_cors(server):
    r, body = request(server, "GET", "/")
    assert r.status == 200 and b'src="/app.js"' in body
    csp = r.getheader("Content-Security-Policy")
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe" not in csp
    assert r.getheader("Cache-Control") == "no-store" and r.getheader("Access-Control-Allow-Origin") is None


@pytest.mark.parametrize(
    "method,headers,body",
    [
        ("GET", {"Host": "evil.example:8765"}, None),  # DNS rebinding
        ("GET", {"Sec-Fetch-Site": "cross-site"}, None),
        ("POST", {"Content-Type": "application/json"}, b"{}"),  # no Origin
        ("POST", {"Origin": "http://evil.example", "Content-Type": "application/json"}, b"{}"),
        ("POST", {"Origin": "ORIGIN", "Content-Type": "text/plain"}, b"{}"),  # simple cross-site form body
    ],
)
def test_requests_from_other_sites_are_refused(server, method, headers, body):
    headers = {k: (f"http://127.0.0.1:{server.port}" if v == "ORIGIN" else v) for k, v in headers.items()}
    r, _ = request(server, method, "/api/pipeline" if method == "GET" else "/api/launch", headers, body)
    assert r.status == 403


def test_the_page_opens_from_a_link_on_another_site_but_its_api_does_not(server):
    r, body = request(server, "GET", "/", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})
    assert r.status == 200 and b'src="/app.js"' in body and r.getheader("X-Frame-Options") == "DENY"
    for path in ("/api/pipeline", "/app.js", f"/api/object?b=gpu&key={P_SIM}aggregate/video.mp4"):
        r, _ = request(server, "GET", path, {"Sec-Fetch-Site": "cross-site"})
        assert r.status == 403, path
    r, _ = request(server, "GET", "/", {"Host": "evil.example:8765", "Sec-Fetch-Site": "cross-site"})
    assert r.status == 403  # DNS rebinding is still refused


FRAGMENT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const parse = js.slice(js.indexOf("const paramLines"), js.indexOf("\n}\n", js.indexOf("function parseParams")) + 3);
const part = js.slice(js.indexOf("const fragmentParams"), js.indexOf("async function viewLaunch"));
const [fragmentParams, parseParams] = new Function(parse + part + "; return [fragmentParams, parseParams];")();
const [text, freeForm] = JSON.parse(fs.readFileSync(0, "utf8"));
const filled = fragmentParams(text, freeForm);
console.log(JSON.stringify([filled, parseParams(filled), parseParams(text)]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_launch_link_fills_free_form_keys_only_as_lines_to_uncomment(server, tmp_path):
    # any site can link to #/launch/<stage>/<lines>: a line with a free-form key (the server's list) becomes a #
    # line the operator must uncomment, the other lines are filled; and the opener keeps no handle on the page.
    # A CR or CRLF separates lines too: the textarea reads both as LF, so a key behind a CR must not pass as one line
    _, body = request(server, "GET", "/api/config")
    free = json.loads(body)["launch"]["free_form"]
    assert free == list(ui.RELAUNCH_FREE_FORM)
    script, page = tmp_path / "fragment.mjs", tmp_path / "page.js"
    script.write_text(FRAGMENT_JS)
    page.write_text(page_js(ui))
    text = (
        "SCENE_IDS=clipgt-a\n WIZ_EXTRA=runtime.x=1\nwiz_extra=y\n# AUX_ARGS=z: named, not filled\n"
        "SEED=1\rWIZ_EXTRA=evil\r\nNRE_OVERRIDES=x"
    )
    r = subprocess.run(
        ["node", str(script), str(page)], input=json.dumps([text, free]), capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    filled, sent, unfiltered = json.loads(r.stdout)
    assert filled.split("\n") == [
        "SCENE_IDS=clipgt-a",
        "# WIZ_EXTRA=runtime.x=1",
        "# wiz_extra=y",
        "# AUX_ARGS=z: named, not filled",
        "SEED=1",
        "# WIZ_EXTRA=evil",
        "# NRE_OVERRIDES=x",
    ]
    # the sender reads lines and keys by the same rule as the link: what it sends is what the screen shows as filled
    assert sent == {"SCENE_IDS": "clipgt-a", "SEED": "1"}
    assert unfiltered["SEED"] == "1" and unfiltered["WIZ_EXTRA"] == "evil"  # a CR ends a line for the sender too
    r, _ = request(server, "GET", "/", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"})
    assert r.status == 200 and r.getheader("Cross-Origin-Opener-Policy") == "same-origin"


SOURCE_NOTES_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const parse = js.slice(js.indexOf("const paramLines"), js.indexOf("\n}\n", js.indexOf("function parseParams")) + 3);
const part = js.slice(js.indexOf("const fragmentParams"), js.indexOf("async function viewLaunch"));
const line = js.slice(js.indexOf("const namedLines"), js.indexOf("function launchLike"));
const [namedLines, sourceNotes] = new Function(parse + part + line + "; return [namedLines, sourceNotes];")();
const [named, freeForm, inputs, refused] = JSON.parse(fs.readFileSync(0, "utf8"));
const text = ["CAMERAS=camera_front_wide_120fov", ...named.flatMap(namedLines)].join("\n");
console.log(JSON.stringify(Object.fromEntries(sourceNotes(text, freeForm, inputs, refused))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_launch_names_what_the_source_run_had_under_an_empty_field_without_a_free_form_value(fake, tmp_path):
    # the run page's # lines (namedLines) on Launch: under the empty field, a named input (a checked S3 key) gives the
    # source run's value; a free-form key says only that the run set it, never its value
    spec = ui.App(fake).launch_spec()
    assert spec["named_inputs"] == list(ui.RELAUNCH_NAMED_INPUTS) and spec["free_form"] == list(ui.RELAUNCH_FREE_FORM)
    aux, over, cfg = "s3://gpu-bucket/datasets/aux/a/", "logger=dummy;x.initialization=random", "configs/apps/x.yaml"
    doc = {"params": {"nre_overrides": over, "nre_config": cfg}, "inputs": [{"uri": aux, "name": "aux"}]}
    named = ui.relaunch("nurec", doc)["named"]
    script, page = tmp_path / "notes.mjs", tmp_path / "page.js"
    script.write_text(SOURCE_NOTES_JS)
    page.write_text(page_js(ui))

    def notes_of(entries):
        r = subprocess.run(
            ["node", str(script), str(page)],
            input=json.dumps([entries, spec["free_form"], spec["named_inputs"], spec["named_refused"]]),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    notes = notes_of(named)
    free = "Source run: set (see Parameters); free text, so it is not filled in."
    assert notes == {
        "NRE_OVERRIDES": free,
        "NRE_CONFIG": free,
        "AUX_S3": f"Source run: {aux}, not filled in: check it first.",
    }
    # aux data that a launch refuses (App.run's note of a location outside the allowed ones): the field says so, not
    # only the value, so it does not read as a value to set; the server's words, which a link can only switch on
    assert spec["named_refused"] == ui.NAMED_REFUSED
    far = "s3://other-bucket/aux/b/"
    no = {"key": "AUX_S3", "value": far, "note": f"{ui.REFUSED_WHAT['AUX_S3']} {ui.NAMED_REFUSED}", "refused": True}
    assert notes_of([no]) == {"AUX_S3": f"Source run: {far}, outside the allowed locations: a launch refuses it."}
    assert notes_of([{**no, "note": "given aux data, made up"}])["AUX_S3"].endswith("not filled in: check it first.")
    assert not any(over in t or cfg in t for t in notes.values())


FREE_FORM_LINES_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const parse = js.slice(js.indexOf("const paramLines"), js.indexOf("\n}\n", js.indexOf("function parseParams")) + 3);
const line = js.slice(js.indexOf("const namedLines"), js.indexOf("function launchLike"));
const [namedLines, parseParams] = new Function(parse + line + "; return [namedLines, parseParams];")();
// each entry's lines in Launch's text, and what parseParams reads once "# " is deleted from its last line
const named = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(named.map((n) => {
  const ls = namedLines(n);
  return [ls, parseParams(ls[ls.length - 1].replace(/^# /, ""))];
})));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_free_form_value_shows_commented_out_under_its_reason_and_only_as_one_line(tmp_path):
    # A free-form value is never filled. Under Copy CLI command (relaunch_notes) a sentence says
    # why, and the flag with the shell-quoted value is a copy box of its own; on Launch (namedLines) the reason is a #
    # line of its own above the value line, so the value line without its "#" is the bare value for parseParams. A
    # value that is not one line of printable characters gets no copy box and shows as <copy it from Parameters> on
    # Launch: a # line never ends inside the value
    quote, long = "logger=dummy;x.note='it is'", "configs/apps/" + "a-" * 900 + "b.yaml"
    rl = ui.relaunch("nurec", {"params": {"nre_overrides": quote, "nre_config": long}})
    assert rl["params"] == {} and [(n["key"], n["shown"]) for n in rl["named"]] == [
        ("NRE_OVERRIDES", quote),
        ("NRE_CONFIG", long),
    ]
    # a value with a newline, a CR or another control character is no launch value: the relaunch neither fills nor
    # names it. Its # lines, if a named entry held it, show the placeholder
    for bad in ("a=1\nNRE_CONFIG=x", "a=1\rb", "a=1\x1bb"):
        assert "NRE_OVERRIDES" not in str(ui.relaunch("nurec", {"params": {"nre_overrides": bad}}))
        assert ui.free_form_shown(bad) == ui.FREE_FORM_COPY == "<copy it from Parameters>"
    multi = {"key": "NRE_OVERRIDES", "value": "a=1\nNRE_CONFIG=x", "why": ui.FREE_FORM_WHY, "note": ui.FREE_FORM_NOTE}
    named = [*rl["named"], {**multi, "shown": ui.free_form_shown(multi["value"])}]

    # under Copy CLI command: a sentence with the reason, then the flag and the shell-quoted value, whole; a value that
    # is not one line has no copy box and sends to Parameters
    notes = ui.relaunch_notes({**rl, "named": named}, {})
    keys = ("NRE_OVERRIDES", "NRE_CONFIG", "NRE_OVERRIDES")
    # (a key by the flag that the line under it takes)
    assert [n["say"].split(":")[0] for n in notes] == [
        f"This command leaves out --{k.lower().replace('_', '-')}" for k in keys
    ]
    assert all(ui.FREE_FORM_SAY in n["say"] and "#" not in n["say"] for n in notes)
    assert [shlex.split(n["copy"]) for n in notes[:2]] == [["--nre-overrides", quote], ["--nre-config", long]]
    assert "copy" not in notes[2] and "Copy it from Parameters" in notes[2]["say"] and "…" not in notes[1]["copy"]

    # on Launch: "# KEY from the source run (<reason>): …", then "# KEY=VALUE", whose line without "# " reads as
    # exactly the value
    script, page = tmp_path / "lines.mjs", tmp_path / "page.js"
    script.write_text(FREE_FORM_LINES_JS)
    page.write_text(page_js(ui))
    r = subprocess.run(
        ["node", str(script), str(page)], input=json.dumps(named), capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    for (lines, parsed), n, want in zip(got, named, (quote, long, ui.FREE_FORM_COPY), strict=True):
        assert lines == [
            f"# {n['key']} from the source run ({ui.FREE_FORM_NOTE}): check it, then remove the # to use it",
            f"# {n['key']}={want}",
        ]
        assert parsed == {n["key"]: want}
    # every line of the text is a comment (paramLines splits on CR, CRLF and LF)
    assert all(x.startswith("# ") for lines, _ in got for x in re.split(r"\r\n?|\n", "\n".join(lines)))


NAMED_LINES_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const parse = js.slice(js.indexOf("const paramLines"), js.indexOf("\n}\n", js.indexOf("function parseParams")) + 3);
const line = js.slice(js.indexOf("const namedLines"), js.indexOf("function launchLike"));
const [namedLines, withoutKeys, parseParams] = new Function(parse + line +
  "; return [namedLines, withoutKeys, parseParams];")();
// each entry's lines, what parseParams reads once "# " is deleted from its value line, what the whole text sends, and
// Continue's lines without the keys that it sends
const [named, lead, sent] = JSON.parse(fs.readFileSync(0, "utf8"));
const text = [...lead, ...named.flatMap(namedLines)];
console.log(JSON.stringify({lines: named.map((n) => [namedLines(n), parseParams(namedLines(n)[1].replace(/^# /, ""))]),
  sends: parseParams(text.join("\n")), cont: withoutKeys(text, sent)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_each_left_out_key_shows_commented_out_under_its_reason(tmp_path):
    # every key that a relaunch leaves out, free-form (NRE_OVERRIDES) or not (AUX_S3 of given aux
    # data), has its reason: under Copy CLI command a sentence and its flag with the value in a copy box; on Launch a #
    # line of its own above its value line, whose line without its "#" is exactly the value, never the reason.
    # Continue sends AUX_S3, so its lines drop both of the key's # lines
    aux, over = "s3://gpu-bucket/datasets/aux/a/", "logger=dummy;x.initialization=random"
    doc = {
        "params": {"cameras": "camera_front_wide_120fov", "nre_overrides": over},
        "inputs": [{"uri": aux, "name": "aux"}],
    }
    rl = ui.relaunch("nurec", doc)
    values = {"NRE_OVERRIDES": over, "AUX_S3": aux}
    assert {n["key"]: n["value"] for n in rl["named"]} == values
    notes = ui.relaunch_notes(rl, doc)
    flags = {"NRE_OVERRIDES": "--nre-overrides", "AUX_S3": "--aux-s3"}
    whys = {"NRE_OVERRIDES": ui.FREE_FORM_NOTE, "AUX_S3": ui.RELAUNCH_NOTE_WHY["AUX_S3"]}
    keys = [n["key"] for n in rl["named"]]
    says = {"NRE_OVERRIDES": ui.FREE_FORM_SAY, "AUX_S3": ui.RELAUNCH_NOTE_WHY["AUX_S3"]}
    assert [n["say"] for n in notes] == [
        f"This command leaves out {flags[k]}: {says[k]}. Check it, then add it:" for k in keys
    ]
    assert [shlex.split(n["copy"]) for n in notes] == [[flags[k], values[k]] for k in keys]
    script, page = tmp_path / "named.mjs", tmp_path / "page.js"
    script.write_text(NAMED_LINES_JS)
    page.write_text(page_js(ui))
    lead = [f"{k}={v}" for k, v in rl["params"].items()]
    r = subprocess.run(
        ["node", str(script), str(page)],
        input=json.dumps([rl["named"], lead, ["AUX_S3"]]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    # the reason in the same words as under Copy CLI command (the short note, never Parameters' whole why)
    for (lines, parsed), n in zip(got["lines"], rl["named"], strict=True):
        assert lines == [
            f"# {n['key']} from the source run ({whys[n['key']]}): check it, then remove the # to use it",
            f"# {n['key']}={values[n['key']]}",
        ]
        assert parsed == {n["key"]: values[n["key"]]}
    assert got["sends"] == rl["params"] == {"CAMERAS": "camera_front_wide_120fov"}  # the # lines send nothing
    over_lines = next(lines for lines, _ in got["lines"] if lines[1].startswith("# NRE_OVERRIDES="))
    assert got["cont"] == [*lead, *over_lines]
    # a value that a launch refuses (App.run's refused: outside the allowed locations, its note in place of how to set
    # it) has that one reason on Launch and under Copy CLI command, and no value to add: no line reads "use it" or
    # "add it" next to "refuses it"
    refused = "given aux data outside the allowed locations: a launch refuses it"
    far = {**next(n for n in rl["named"] if n["key"] == "AUX_S3"), "value": "s3://other-bucket/aux/b/"}
    far.update(refused=ui.NAMED_REFUSED, note=refused)
    r = subprocess.run(
        ["node", str(script), str(page)], input=json.dumps([[far], [], []]), capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["lines"][0][0] == [
        f"# AUX_S3 from the source run: {refused}",
        "# AUX_S3=s3://other-bucket/aux/b/",
    ]
    assert ui.relaunch_notes({**rl, "named": [far]}, {}) == [{"say": f"This command leaves out --aux-s3: {refused}."}]


AGAIN_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const againSay"), js.indexOf("\n\n", js.indexOf("const againSay")));
const againSay = new Function(part + "; return againSay;")();
console.log(JSON.stringify([againSay({named: [{key: "NRE_OVERRIDES"}]}), againSay({named: []}), againSay({}),
  againSay({named: [{key: "AUX_S3", refused: "outside"}]}),
  againSay({named: [{key: "AUX_S3", refused: "outside"}, {key: "NRE_OVERRIDES"}]})]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_relaunch_line_that_leaves_out_keys_does_not_say_same_parameters(tmp_path):
    # the label over Copy CLI command's line: with # lines of left-out keys, the line is the same start only with them
    # (keys that a launch refuses are none to add)
    script, page = tmp_path / "again.mjs", tmp_path / "page.js"
    script.write_text(AGAIN_JS)
    page.write_text(page_js(ui))
    r = subprocess.run(["node", str(script), str(page)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        "run it again (add the keys below for the same start)",
        "run it again with the same parameters",
        "run it again with the same parameters",
        # every left-out key refused: nothing below to add, and not the same start either; one that can be set still
        # calls for the clause
        "run it again (a launch refuses the key below, so it won't start the same way)",
        "run it again (add the keys below for the same start)",
    ]


CAMS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const [views, pool, shown] = JSON.parse(fs.readFileSync(0, "utf8"));
const order = /^const VIEW_ORDER = .*$/m.exec(js)[0];
const part = js.slice(js.indexOf("// --- Which videos"), js.indexOf("// --- The player"));
const camSet = new Function("VIEWS", `const views = () => VIEWS; ${order}\n${part}; return camSet;`)(views);
console.log(JSON.stringify(shown.map((x) => camSet(x, [], pool))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_output_player_finds_the_other_cameras_of_a_video(server, tmp_path):
    # Output's camera chips (js/cams.js) come from the run's own files: the videos whose key differs only in the
    # camera, front wide first. A multiview grid has the views of its name, each beside its input in inputs/mv/; a
    # control video has no camera, so no chips. A layout drive's videos are named by their camera ID (data upload
    # front.mp4 --camera front), so its blurred copies are a set too
    _, body = request(server, "GET", "/api/config")
    views = json.loads(body)["camera_views"]
    # the hit cards name a camera against the clip index's cameras, the Search station's chips
    assert json.loads(body)["cameras"] == list(ui.QS.clip_index.NCORE_CAMERAS)
    assert views == ui.C3.VIEWS  # the runner's views and their cameras: one table
    run, rend = "runs/stage=transfer/dt=d/run_id=r/", "runs/stage=nurec-render/dt=d/run_id=r/video/"
    grid, edge = f"{run}outputs/rain/c_rain_grid.mp4", f"{run}outputs/rain/c_rain_control_edge.mp4"
    drive = "anonymised/source=own/drive_id=d1/"
    keys = [
        f"{drive}rear.mp4",
        f"{drive}front.mp4",
        *(f"{run}outputs/rain/c_rain_{v}.mp4" for v in ("rear", "front_wide")),
        *(f"{run}inputs/mv/{views[v]}.mp4" for v in ("rear", "front_wide")),
        grid,
        edge,
        f"{rend}camera_cross_left_120fov.mp4",
        f"{rend}camera_front_wide_120fov.mp4",
    ]
    script = tmp_path / "cams.mjs"
    script.write_text(CAMS_JS)
    shown = [{"b": "gpu", "key": k} for k in (grid, f"{rend}camera_cross_left_120fov.mp4", edge, f"{drive}rear.mp4")]
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "cams.js")],
        input=json.dumps([views, [{"b": "gpu", "key": k} for k in keys], shown]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    mv, render, control, own = json.loads(r.stdout)
    assert [(m["cam"], m["key"], m["input"]["key"]) for m in mv] == [
        (views[v], f"{run}outputs/rain/c_rain_{v}.mp4", f"{run}inputs/mv/{views[v]}.mp4")
        for v in ("front_wide", "rear")
    ]
    assert [m["cam"] for m in render] == ["camera_front_wide_120fov", "camera_cross_left_120fov"]
    assert control is None
    assert [(m["cam"], m["key"]) for m in own] == [("front", f"{drive}front.mp4"), ("rear", f"{drive}rear.mp4")]


INDEX_CAM_JS = r"""
import fs from "node:fs";
const [cams, hits] = process.argv.slice(2).map((f) => fs.readFileSync(f, "utf8"));
const part = cams.slice(cams.indexOf("const shortCam"), cams.indexOf("// --- Which videos"));
const words = /^const camWords = .*$/m.exec(hits)[0];
const [cameras, names] = JSON.parse(fs.readFileSync(0, "utf8"));
const name = new Function("CONFIG", "mask", "cap", `${words}\n${part}; return indexCamName;`)(
  {cameras}, (x) => x, (s) => s[0].toUpperCase() + s.slice(1));
console.log(JSON.stringify(names.map((c) => name(c, [...new Set([...cameras, ...names])]))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_an_own_camera_never_reads_like_the_ncore_camera_of_the_same_words(tmp_path):
    # The Search station's chips and the hit cards (js/cams.js indexCamName): an NCore camera by its plain name, an own
    # video's camera (data upload --camera front) by its ID and marked, so front and camera_front read apart
    script = tmp_path / "index_cam.mjs"
    script.write_text(INDEX_CAM_JS)
    names = ["camera_front", "camera_front_wide_120fov", "front"]
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "cams.js"), str(ui.STATIC / "js" / "hits.js")],
        input=json.dumps([list(ui.QS.clip_index.NCORE_CAMERAS), names]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["Front", "Front wide", "front (own camera)"]


# js/ops.js's search words and the station's state of a search (the block from SETUP_INPUTS to searchBilling: no DOM),
# with js/cams.js indexCamName; js/hits.js hitRows (the Table's columns)
SEARCH_SAY_JS = r"""
import fs from "node:fs";
const [ops, cams, hits] = process.argv.slice(2).map((f) => fs.readFileSync(f, "utf8"));
const [cameras, cases, rows] = JSON.parse(fs.readFileSync(0, "utf8"));
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const part = cams.slice(cams.indexOf("const shortCam"), cams.indexOf("// --- Which videos"));
const words = /^const camWords = .*$/m.exec(hits)[0];
const indexCamName = new Function("CONFIG", "mask", "cap", `${words}\n${part}; return indexCamName;`)({cameras}, (x) => x, cap);
const block = ops.slice(ops.indexOf("const SETUP_INPUTS = "), ops.indexOf("function searchBilling("));
const m = new Function("CONFIG", "indexCamName", "cap",
  `${block}\nreturn {SETUP_INPUTS, condsWords, stationOf, noHitsSay, searchCamWords, exampleWords};`)({cameras}, indexCamName, cap);
const grid = /^const gridCams = .*$/m.exec(hits)[0];
const hitRows = new Function("CONFIG", "indexCamName",
  `${grid}\n${hits.slice(hits.indexOf("function hitRows("), hits.indexOf("function hitGrid("))}\nreturn hitRows;`)({cameras}, indexCamName);
const s = cases[0][0].search;
console.log(JSON.stringify({
  say: cases.map(([res, o]) => m.noHitsSay(res, o)),
  fresh: m.stationOf(s, {fresh: true}),
  cam: m.searchCamWords(cases[0][0]),
  example: ["camera_front_wide_120fov", "front"].map((c) => m.exampleWords(`clips/source=own/drive_id=d1/window=4s/clip=000020/${c}.mp4`)),
  inputs: m.SETUP_INPUTS.map(([k, , ph, , what]) => [k, ph, what]),
  rows: rows.map((r) => hitRows(r)),
}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_search_without_hits_names_its_conditions_and_searches_again_without_each(tmp_path):
    # A search with no hits (js/ops.js noHitsSay, from results.py's search and nohits) gets, for each condition, a
    # search again without it that names the condition in plain words (cameras as the chips name them, a rig revision
    # as it is, a quick chip's values by its name, other tags by their label), as the station's state (stationOf), with
    # the status line's words. The page names the conditions and No hits already (the run page's head, the Latest
    # search's asked line): the sentence says only what Meaning adds, after Words only, and read-only it names the
    # search again (no button does). After Both, Meaning finds nothing more: no sentence and no Meaning, even from a
    # result that offers it. A search that the station cannot hold (whole false, a camera_set part with two cameras)
    # gets no search again that keeps that part
    conds = [
        {"field": "camera", "values": ["camera_rear_tele_30fov"]},
        {"field": "rig", "values": ["rig1-r01"]},
        {"field": "has_cyclists", "values": ["true"], "label": "Cyclists", "name": "Cyclists"},
        {"field": "weather", "values": ["rain", "fog"], "label": "Weather"},
        {"field": "camera_set", "values": ["camera_front_wide_120fov"]},
    ]
    s = {"query": "cyclist", "example": None, "mode": "keyword", "k": 20, "same_drive": False, "whole": True}
    two = {"field": "camera_set", "values": ["camera_front_wide_120fov", "camera_cross_left_120fov"]}
    cases = [
        [{"search": {**s, "conditions": conds}, "nohits": {"meaning": True}}, {}],
        [{"search": {**s, "conditions": conds}, "nohits": {"meaning": True}}, {"ro": True}],
        [{"search": {**s, "conditions": conds, "whole": False}, "nohits": {"meaning": False}}, {}],
        [{"search": {**s, "conditions": [two, conds[1]]}, "nohits": {"meaning": False}}, {}],
        [{"search": {**s, "mode": "vector", "conditions": []}, "nohits": {"meaning": False}}, {}],
        [{"search": {**s, "mode": "hybrid", "conditions": conds}, "nohits": {"meaning": True}}, {}],
    ]
    hit = {"name": "k", "cells": ["1", "0.9000", "drv1"], "camera": "camera_front_wide_120fov", "rig": "rig1-r01"}
    rows = [
        {"columns": ["Clip", "Rank", "Score", "Drive"], "items": [hit, {**hit, "camera": "front", "rig": None}]},
        {"columns": ["Clip", "Rank", "Score", "Drive"], "items": [{"name": "k", "cells": ["1", "0.9000", "drv1"]}]},
    ]
    script = tmp_path / "search_say.mjs"
    script.write_text(SEARCH_SAY_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "ops.js"), str(js / "cams.js"), str(js / "hits.js")],
        input=json.dumps([list(ui.QS.clip_index.NCORE_CAMERAS), cases, rows]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    named = "Rear tele · rig1-r01 · Cyclists · Weather: rain or fog · Recorded with Front wide"
    first = out["say"][0]
    # the Meaning button has a short name: the note says what Meaning adds, and never the conditions or No hits again
    assert first["text"] == "Meaning also finds clips without a caption."
    meaning = "Search again with Meaning: it also finds clips without a caption"
    assert [a["label"] for a in first["again"]] == [
        *(f"Search again without {w}" for w in named.split(" · ")),
        "Search again with Meaning",
    ]
    # the status line once it is in the controls: the condition's own name
    assert [a["said"] for a in first["again"]] == [
        *(f"{w} removed. Press Search to run it." for w in named.split(" · ")),
        "Match set to Meaning. Press Search to run it.",
    ]
    state = {
        "query": "cyclist",
        "example": "",
        "mode": "keyword",
        "k": "20",
        "same": False,
        "source": "",
        "vehicle": "",
    }
    assert first["again"][0]["st"] == {
        **state,
        "camera": [],
        "camera_set": ["camera_front_wide_120fov"],
        "rig": "rig1-r01",
        "filters": [["has_cyclists", ["true"]], ["weather", ["rain", "fog"]]],
    }
    assert first["again"][1]["st"]["rig"] == "" and first["again"][1]["st"]["camera"] == ["camera_rear_tele_30fov"]
    assert first["again"][-1]["st"] == {**first["again"][1]["st"], "mode": "vector", "rig": "rig1-r01"}
    ro = out["say"][1]
    assert ro["text"] == f"{meaning}."
    # whole false: the server left a filter part out, so no search again can keep the whole filter
    assert out["say"][2] == {"text": "", "again": []}
    held = out["say"][3]
    assert held["text"] == ""
    assert [a["label"] for a in held["again"]] == ["Search again without Recorded with Front wide or Cross left"]
    assert out["say"][4] == {"text": "", "again": []}
    # Both ran the Meaning side already: no sentence and no Meaning, though the result offers it
    both = out["say"][5]
    assert both["text"] == ""
    assert [a["label"] for a in both["again"]] == [f"Search again without {w}" for w in named.split(" · ")]
    # Search with these conditions: the conditions, the match and k, no text
    assert out["fresh"] == {
        **state,
        "query": "",
        "camera": ["camera_rear_tele_30fov"],
        "camera_set": ["camera_front_wide_120fov"],
        "rig": "rig1-r01",
        "filters": [["has_cyclists", ["true"]], ["weather", ["rain", "fog"]]],
    }
    assert out["cam"] == "Rear tele"  # the station's Results head: '…' · Rear tele · Words · No hits (the search ran)
    assert out["example"] == ["d1 · clip 000020 · Front wide", "d1 · clip 000020 · front (own camera)"]
    # the Setup row: Rig, Vehicle and Source, placeholders that read as no value, and Browse named by what it lists
    assert out["inputs"] == [
        ["rig", "Any rig, such as rig1 or rig1-r01", "rigs"],
        ["vehicle", "Any vehicle", "vehicles"],
        ["source", "Any source", "sources"],
    ]
    # the Table of a search's hits: Camera (named as the cards name it) and Rig after Rank (before Score, for a narrow
    # plate), each on one line; hits without either keep the columns
    assert out["rows"][0]["columns"] == ["Clip", "Rank", "Camera", "Rig", "Score", "Drive"]
    assert out["rows"][0]["nowrap"] == ["Camera", "Rig"]
    assert [i["cells"] for i in out["rows"][0]["items"]] == [
        ["1", "Front wide", "rig1-r01", "0.9000", "drv1"],
        ["1", "front (own camera)", "", "0.9000", "drv1"],
    ]
    assert out["rows"][1] == rows[1]


FOCUS_JS = r"""
import fs from "node:fs";
const [router, parts] = process.argv.slice(2).map((f) => fs.readFileSync(f, "utf8"));
const inUse = router.slice(router.indexOf("const formInUse = "), router.indexOf("// The server answered kept values"));
const target = router.slice(router.indexOf("function focusTarget("), router.indexOf("function snapshot("));
const open = /^const openPopover = [\s\S]*?^};$/m.exec(parts)[0];
// A page: the view holds a Browse button, its popover (open or not) with its filter and an item, a table's filter and a
// form field; the masthead holds a lamp's popover
const el = (tag, o) => ({tagName: tag, id: o.id || "", isConnected: true, hidden: !o.open,
  classList: {contains: (c) => (o.cls || []).includes(c)}, matches: (q) => q === ":popover-open" && !!o.open,
  closest: (q) => (q === ".popover" ? o.pop || null : null)});
function run(openIn, focused) {
  const pop = el("DIV", {id: "pop-7", open: openIn === "view"}), lamp = el("DIV", {id: "pop-1", open: openIn === "masthead"});
  const p = {pop, filter: el("INPUT", {cls: ["filter"], pop}), item: el("BUTTON", {pop}), browse: el("BUTTON", {}),
    tableFilter: el("INPUT", {cls: ["filter"]}), field: el("INPUT", {})};
  const inView = new Set(Object.values(p));
  p.view = {contains: (x) => inView.has(x), querySelector: (q) => (q === '[aria-controls="pop-7"]' ? p.browse : null)};
  p.detail = {contains: () => false};
  const OPEN_POP = openIn === "view" ? [p.browse, pop] : openIn === "masthead" ? [null, lamp] : null;
  const f = new Function("document", "$", "OPEN_POP", "HAS_POPOVER", "CSS", `${open}\n${inUse}\n${target}\nreturn {formInUse, focusTarget};`)(
    {activeElement: p[focused]}, (id) => p[id], OPEN_POP, true, {escape: (x) => x});
  const to = f.focusTarget(p[focused], p.view);
  return [f.formInUse(), Object.keys(p).find((k) => p[k] === to)];
}
console.log(JSON.stringify([run(null, "tableFilter"), run(null, "field"), run("view", "filter"), run("view", "item"),
  run("view", "tableFilter"), run("masthead", "tableFilter"), run(null, "browse")]));
"""


OLD_ADDRESS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const OLD_OVERVIEW = "), js.indexOf("// --- Routing (#/…)"));
const go = (href) => {
  const location = {href}, html = {dataset: {mode: "auto"}};
  const history = {state: null, replaceState: (st, t, url) => { location.href = String(url); }};
  const f = new Function("location", "history", "document", "$", "paintLook", `${part}
return () => { oldOverview(); return TO_DRIVES; };`)(location, history, {documentElement: html}, () => ({hidden: true}), () => {});
  const drives = f();
  return [location.href.replace("http://127.0.0.1:8765", ""), html.dataset.mode, drives];
};
console.log(JSON.stringify([go("http://127.0.0.1:8765/#/search"), go("http://127.0.0.1:8765/#/step/search?mode=dark"),
  go("http://127.0.0.1:8765/?mode=light#/overview"), go("http://127.0.0.1:8765/#/run/gpu/nurec/x?mode=nope"),
  go("http://127.0.0.1:8765/#/step/qc")]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_short_and_old_addresses_open_their_page(tmp_path):
    # js/router.js: #/search opens the Search station, a ?mode= after the # moves before it (where the server reads it)
    # and sets the mode at once, a value that is not a mode only goes, #/overview opens home at its Drives board, and
    # any other address stays as it is
    script = tmp_path / "old_address.mjs"
    script.write_text(OLD_ADDRESS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "router.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        ["/#/step/search", "auto", False],
        ["/?mode=dark#/step/search", "dark", False],
        ["/?mode=light#/", "auto", True],
        ["/#/run/gpu/nurec/x", "auto", False],
        ["/#/step/qc", "auto", False],
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_redraw_waits_for_an_open_browse_list_and_gives_the_focus_back_to_its_button(tmp_path):
    # A background redraw (the catch-up after X-Pai-Refreshing, the 30 s reload) closes an open popover. formInUse
    # (js/router.js) counts an open popover of the view as in use, so the redraw waits; a table's filter alone does not
    # hold it, nor a masthead lamp's popover. When a redraw does happen with the focus in a popover (its filter or an
    # item), the focus goes back to the button that opens it (focusTarget), not to the page's body
    script = tmp_path / "focus.mjs"
    script.write_text(FOCUS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "router.js"), str(ui.STATIC / "js" / "parts.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        [False, "tableFilter"],
        [True, "field"],
        [True, "browse"],
        [True, "browse"],
        [True, "tableFilter"],
        [False, "tableFilter"],
        [False, "browse"],
    ]


CATCH_JS = r"""
import fs from "node:fs";
const [router, parts] = process.argv.slice(2).map((f) => fs.readFileSync(f, "utf8"));
// js/router.js: the catch-up after X-Pai-Refreshing, from its constants to popoverClosed, on a run page whose reads
// answer at once and say nothing more. An open popover holds it (formInUse); timers wait in a list until run
const catchPart = router.slice(router.indexOf('const CATCH = "catch";'), router.indexOf("// --- Light and dark"));
function page() {
  let n = 0;
  const timers = new Map(), routes = [], waits = [], state = {pop: false, media: false, behind: false};
  const env = {setTimeout: (fn, ms) => { timers.set(++n, fn); waits.push(ms); return n; },
    clearTimeout: (id) => { timers.delete(id); },
    document: {visibilityState: "visible"}, throttled: () => false, setUpdating() {}, stripAgain() {},
    mediaInUse: () => state.media, formInUse: () => state.pop, openPopover: () => (state.pop ? {} : null),
    hashParts: () => ["run"], route: async (r) => { routes.push(r); if (state.behind) f.catchUp(); },
    renderStrip: async () => {},
    KEPT_VIEWS: new Set(["run"])};
  const f = new Function(...Object.keys(env), `${catchPart}\nreturn {catchUp, popoverClosed};`)(...Object.values(env));
  // run the waiting timers in order, and the ones that they set
  const run = async (max = 100) => {
    for (let i = 0; i < max && timers.size; i++) {
      const [id, fn] = timers.entries().next().value;
      timers.delete(id);
      await fn();
    }
  };
  return {...f, state, routes, timers, waits, run};
}
const out = {};
// a catch-up that gives up while a popover is open, then the popover closes (twice)
let p = page();
p.state.pop = true;
p.catchUp();
await p.run();
const whileOpen = p.routes.length;
p.state.pop = false;
p.popoverClosed();
await p.run();
p.popoverClosed();
out.gaveUp = [whileOpen, p.routes, p.timers.size];
// a catch-up that a playing video held gives up (no popover held it: a close starts nothing); then, with a popover
// open, an answer says "read again" and the catch-up is skipped (its tries are used up), then the popovers close
p = page();
p.state.media = true;
p.catchUp();
await p.run();
p.state.media = false;
p.popoverClosed();
const byMedia = p.timers.size + p.routes.length;
p.state.pop = true;
p.catchUp();
const skipped = p.timers.size;
p.popoverClosed();   // another popover is still open
const stillOpen = p.timers.size;
p.state.pop = false;
p.popoverClosed();
await p.run();
out.skipped = [byMedia, skipped, stillOpen, p.routes];
// the popover closes before the catch-up gives up: it draws on its own, once
p = page();
p.state.pop = true;
p.catchUp();
await p.run(2);
p.state.pop = false;
p.popoverClosed();
await p.run();
out.inTime = p.routes;
// nothing held: a catch-up without a popover, then a popover's close; and a close with no catch-up at all
p = page();
p.catchUp();
await p.run();
p.popoverClosed();
out.free = [p.routes, p.timers.size];
p = page();
p.popoverClosed();
out.none = [p.routes, p.timers.size];
// js/parts.js: the close of the open popover (its toggle event) calls what onPopoverClosed set, a close of another not
const popPart = parts.slice(parts.indexOf("let POP_N = 0;"), parts.indexOf("// ctx-default"));
const node = () => { const on = {}; return {on, addEventListener: (k, fn) => { on[k] = fn; }, setAttribute() {},
  matches: () => false, isConnected: true}; };
const pp = new Function("HTMLElement", "svg", `${popPart}\nreturn {wirePopover, onPopoverClosed, openPopover};`)(
  {prototype: {showPopover() {}}}, () => null);
let closed = 0;
pp.onPopoverClosed(() => { closed += 1; });
const [a, pa, b, pb] = [node(), node(), node(), node()];
pp.wirePopover(a, pa);
pp.wirePopover(b, pb);
pa.on.toggle({newState: "open"});
pb.on.toggle({newState: "closed"});
const other = closed;
pa.on.toggle({newState: "closed"});
out.parts = [other, closed];
// reads behind the answers that take long: each answer says "read again", and the catch-up gives up after its waits
p = page();
p.state.behind = true;
p.catchUp();
await p.run();
out.behind = [p.routes.length, p.waits];
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_catch_up_held_by_a_popover_runs_once_when_the_popover_closes(tmp_path):
    # An open popover holds the catch-up redraw after X-Pai-Refreshing (formInUse), which gives up after its waits.
    # Held longer, the page would keep the older answers after the popover closes: so the close of the last popover
    # starts one catch-up (popoverClosed), also for one that an answer asked for after it gave up. One that still waits
    # draws on its own, and a close starts nothing when no catch-up was held
    script = tmp_path / "catch.mjs"
    script.write_text(CATCH_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "router.js"), str(ui.STATIC / "js" / "parts.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {
        "gaveUp": [0, ["catch"], 0],
        "skipped": [0, 0, 0, ["catch"]],
        "inTime": ["catch"],
        "free": [["catch"], 0],
        "none": [[], 0],
        "parts": [0, 1],
        "behind": [3, [2000, 4000, 8000]],  # three reads in 14 s, not one every 2 s
    }


# js/router.js: the answer of a kept view's second read (route's reread(hash).then), with stand-ins for its names
KEPT_READ_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("reread(hash).then(");
const body = js.slice(js.indexOf("(changed) =>", at), js.indexOf("\n    });", at) + "\n    }".length);
const run = (s) => {
  const out = {routes: []};
  const f = new Function("s", "out", `let CATCH_HELD = false; const hash = "#/step/search";
const location = {hash: s.hash}; const formInUse = () => s.pop; const mediaInUse = () => s.media;
const route = (r) => out.routes.push(r); const KEPT_DRAW = "kept";
(${body})(s.changed); out.held = CATCH_HELD; return out;`);
  return f(s, out);
};
console.log(JSON.stringify([
  run({hash: "#/step/search", changed: true, pop: false, media: false}),
  run({hash: "#/step/search", changed: true, pop: true, media: false}),
  run({hash: "#/step/search", changed: false, pop: true, media: false}),
  run({hash: "#/cache", changed: true, pop: true, media: false}),
]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_kept_view_s_newer_answer_held_by_a_popover_is_caught_up_when_it_closes(tmp_path):
    # A view drawn from its kept answers reads them again; a newer answer draws in place, or, while a popover is open,
    # marks the catch-up as held, so the close of the last popover draws it (popoverClosed). Nothing when the answer is
    # the same or the page moved on
    script = tmp_path / "kept.mjs"
    script.write_text(KEPT_READ_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "router.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        {"routes": ["kept"], "held": False},
        {"routes": [], "held": True},
        {"routes": [], "held": False},
        {"routes": [], "held": False},
    ]


def _theme_colours() -> dict[str, dict[str, str]]:
    """The value of each app.css theme variable in each theme and mode (cloudscape light and dark, instrument), as
    #rrggbb: the themes' declarations, var() resolved"""
    themes = ui.STATIC / "themes"
    decls = lambda text: dict(re.findall(r"(--[\w-]+):\s*([^;]+);", text))  # noqa: E731
    blocks = re.findall(r"([^{}]+)\{([^{}]*)\}", (themes / "cloudscape-tokens.css").read_text())
    light = decls(next(b for sel, b in blocks if sel.strip().endswith("*/\n:root, .ctx-default")))
    dark = decls(next(b for sel, b in blocks if sel.strip().startswith(':root[data-mode="dark"],')))
    cs, inst = decls((themes / "cloudscape.css").read_text()), decls((themes / "instrument.css").read_text())

    def resolve(scope):
        def one(v):
            while (m := re.fullmatch(r"var\((--[\w-]+)\)", v.strip())) and m.group(1) in scope:
                v = scope[m.group(1)]
            return v.strip().lower()

        return {k: one(v) for k, v in scope.items()}

    return {
        "cloudscape light": resolve({**light, **cs}),
        "cloudscape dark": resolve({**dark, **cs}),
        "instrument": resolve(inst),
    }


def _contrast(a: str, b: str) -> float:
    def lum(h):
        c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_the_search_controls_meet_the_contrast_and_target_size_rules():
    # WCAG 1.4.11: a chip's edge has 3:1 or more on the plate in each theme and mode; a pressed chip differs by more
    # than the edge's hue (a fill and a thicker ring); the chosen Match (and Grid or Table) is the strongest text of
    # its toggle. An empty count shows no "()"; an off Browse of the Setup row has no dashed box; the cards' Find
    # similar and the Results head's Open its run are 24 px high to tap (WCAG 2.5.8)
    css = (ui.STATIC / "app.css").read_text()
    rule = lambda sel: re.search(re.escape(sel) + r"\s*\{([^}]*)\}", css).group(1)  # noqa: E731
    var = lambda body, prop: re.search(rf"(?:^|[;\s]){prop}:[^;]*var\((--[\w-]+)\)", body).group(1)  # noqa: E731
    chip, pressed = rule(".se-chip, .cam-chip"), rule('.se-chip[aria-pressed="true"], .cam-chip[aria-pressed="true"]')
    toggle = rule('.view-toggle button[aria-pressed="true"]')
    for name, c in _theme_colours().items():
        assert _contrast(c[var(chip, "border")], c["--plate"]) >= 3, name
        assert _contrast(c[var(toggle, "color")], c["--plate"]) > _contrast(c["--quiet"], c["--plate"]), name
        assert _contrast(c[var(pressed, "color")], c["--plate"]) > _contrast(c[var(chip, "color")], c["--plate"]), name
    assert "background:" in pressed and "box-shadow: inset" in pressed
    assert "display: none" in rule("summary > .count:empty")
    assert ".se-setup .lookup-btn:disabled" in css
    assert "min-height: 24px" in rule(".hit-acts > a.quiet, .newest-hits .section-head .tools > a.quiet")


def test_the_failure_review_s_dropped_cards_and_fields_meet_the_contrast_rules():
    # WCAG 1.4.3: a dropped card dims its lines with a colour that keeps 4.5:1 on the card (--well), and so does the
    # drop's idle word, so no opacity takes them below it. WCAG 1.4.11: the reason, note and label fields' edge has 3:1
    # or more on the card and the viewer (--well) and on the tray (--raised). In each theme and mode
    css = (ui.STATIC / "app.css").read_text()
    rule = lambda sel: re.search(re.escape(sel) + r"\s*\{([^}]*)\}", css).group(1)  # noqa: E731
    var = lambda body, prop: re.search(rf"(?:^|[;\s]){prop}:[^;]*var\((--[\w-]+)\)", body).group(1)  # noqa: E731
    dropped = var(rule(".fw-card.fw-dropped .hit-body :is(.hit-title, .hit-sub, .hit-cap, .hit-tags li)"), "color")
    word = var(rule(".status.is-idle .word, .status.is-unknown .word, .status.is-inactive .word"), "color")
    edge = var(
        rule(
            ".fw-reason:not(:focus, :disabled), .fw-tray input:not(:focus, :disabled),\n"
            ".fw-label :is(input, select):not(:focus, :disabled)"
        ),
        "border-color",
    )
    assert not re.search(r"\.fw-(card|dropped)[^{]*\{[^}]*opacity", css)
    for name, c in _theme_colours().items():
        assert min(_contrast(c[dropped], c["--well"]), _contrast(c[word], c["--well"])) >= 4.5, name
        assert min(_contrast(c[edge], c["--well"]), _contrast(c[edge], c["--raised"])) >= 3, name


def test_the_search_station_marks_a_wrong_setup_value_at_its_field_and_shows_the_command_with_operate():
    # A Rig, Vehicle or Source value that is not of its field's form: its text under the field, with aria-invalid and
    # aria-describedby (as the Launch form), not in the status line. Each Browse names what it lists. With --operate the
    # command for these settings is the server's search_preview (GET /api/search/command) of the controls' request;
    # read-only, one line names pai ui --operate instead (never --yes)
    js = page_js(ui)
    sec = js[js.index("function searchSection(") : js.index("// The launch note (the same form")]
    assert 'input.setAttribute("aria-invalid", "true"); input.setAttribute("aria-describedby", err.id);' in sec
    # when the text shows: test_a_wrong_setup_value_shows_after_the_field_loses_the_focus_or_takes_enter
    assert "for (const s of setupIns) s.check();" in sec
    assert 'pick.btn.setAttribute("aria-label", `Browse ${what}`);' in sec
    assert (
        'api("/api/search/command", {req: sig})' in sec
        and "const sig = ro || blank() ? null : JSON.stringify(searchReq());" in sec
    )
    assert (
        "ro ? null : liveCmd" in sec
        and '${cli("ui --operate")}' in sec
        and "--yes" not in sec.split("const roLine")[1][:300]
    )


# A small DOM for the harnesses below: h() makes elements that keep their attributes, children and listeners
JS_DOM = r"""
const h = (tag, attrs, ...kids) => ({tag, attrs: {...(attrs || {})}, value: (attrs || {}).value || "", on: {},
  kids: kids.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false),
  addEventListener(t, f) { this.on[t] = f; }, setAttribute(k, v) { this.attrs[k] = v; },
  removeAttribute(k) { delete this.attrs[k]; }, replaceChildren(...k) { this.kids = k; }});
const textOf = (el) => (typeof el === "string" ? el : el.attrs.text || (el.kids || []).map(textOf).join(""));
"""

# js/ops.js searchSection's Rig, Vehicle and Source inputs (setupForm and the setupIns block), with the DOM above
SETUP_CHECK_JS = (
    r"""
import fs from "node:fs";
const ops = fs.readFileSync(process.argv[2], "utf8");
const fields = JSON.parse(fs.readFileSync(0, "utf8"));
"""
    + JS_DOM
    + r"""
const inputs = ops.slice(ops.indexOf("const SETUP_INPUTS = "), ops.indexOf("const SEARCH_ITEMS = "));
const form = ops.slice(ops.indexOf("  const setupForm = "), ops.indexOf("  const badSetup = "));
const ins = ops.slice(ops.indexOf("  const setupIns = SETUP_INPUTS"), ops.indexOf("  const setupRow = "));
function draw(rig) {
  const SEARCH = {setup: {rig, vehicle: "", source: ""}};
  const setupBy = new Map(fields.map((f) => [f.field, f]));
  const formOf = (k) => (setupBy.has(k) ? new RegExp(`^(?:${setupBy.get(k).pattern})$`) : null);
  let all = [];
  const changed = () => all.forEach((s) => s.check());
  all = new Function("SEARCH", "setupBy", "formOf", "h", "mark", "lookupPicker", "closePopovers", "changed", "dis", "ro",
    "RO_TITLE", `${inputs}\n${form}\n${ins}\nreturn setupIns;`)(SEARCH, setupBy, formOf, h, (k) => h("span", {text: ""}),
    () => ({btn: {setAttribute() {}}}), () => {}, () => changed(), false, false, "");
  const [, input, , err] = all[0].el.kids;
  const seen = () => [textOf(err), input.attrs["aria-invalid"] || null];
  const type = (v) => { input.value = v; input.on.input(); return seen(); };
  return {all, input, seen, type};
}
const d = draw(""), out = [];
out.push(d.type("Rig1"), d.type("Rig1-"), (d.input.on.blur(), d.seen()), d.type("Rig1-r"), d.type("rig1-r01"), d.type("Rig1-"));
const ev = {key: "Enter", isComposing: false, preventDefault() {}};
out.push((d.input.on.keydown(ev), d.seen()));
// a wrong value from before this draw (a redraw while it was in the field): its text at once
const e = draw("Rig1");
e.all.forEach((s) => s.check());
out.push(e.seen());
// a right value that leaves the field, then an edit on the way to another one: no text at each key either
const g = draw("rig1-r01");
out.push((g.input.on.blur(), g.seen()), g.type("rig1-r0"));
console.log(JSON.stringify(out));
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_wrong_setup_value_shows_after_the_field_loses_the_focus_or_takes_enter(tmp_path):
    # A wrong value (Rig1: a rig ID is lower case) shows no text under Rig at each key. The text (Use <form>, under the value;
    # Search's title names the field) and aria-invalid come when the field loses the focus or takes Enter; a fix clears
    # them at once, and the next wrong value waits again. A wrong value from before a redraw shows at once; a right one
    # that loses the focus does not make the next edit show its text at each key
    script = tmp_path / "setup_check.mjs"
    script.write_text(SETUP_CHECK_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "ops.js")],
        input=json.dumps(ui.lib_search.setup_fields()),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    wrong = ["Use a rig, such as rig1 (any revision) or rig1-r01.", "true"]
    assert json.loads(r.stdout) == [
        ["", None],
        ["", None],
        wrong,
        wrong,
        ["", None],
        ["", None],
        wrong,
        wrong,
        ["", None],
        ["", None],
    ]


# js/ops.js searchSection's command for these settings (drawCmd) with the setup checks before it, the DOM above and a
# server that answers at once
LIVE_WAIT_JS = (
    r"""
import fs from "node:fs";
const ops = fs.readFileSync(process.argv[2], "utf8");
const fields = JSON.parse(fs.readFileSync(0, "utf8"));
"""
    + JS_DOM
    + r"""
const inputs = ops.slice(ops.indexOf("const SETUP_INPUTS = "), ops.indexOf("const SEARCH_ITEMS = "));
const checks = ops.slice(ops.indexOf("  const setupForm = "), ops.indexOf("  const goBtn = "));
const live = ops.slice(ops.indexOf("  const liveCmd = "), ops.indexOf("  const runLink = "));
const SEARCH = {query: "cyclist", example: "", setup: {rig: "", vehicle: "", source: ""}};
const setupBy = new Map(fields.map((f) => [f.field, f]));
const formOf = (k) => (setupBy.has(k) ? new RegExp(`^(?:${setupBy.get(k).pattern})$`) : null);
const asked = [];
const api = (path, q) => { asked.push(JSON.parse(q.req)); return Promise.resolve({command: "pai search query cyclist"}); };
const m = new Function("SEARCH", "setupBy", "formOf", "h", "api", "nextCmd", "RUN_SAY", "CMD_WAIT_MS", "searchReq", "off",
  "isEx", "exOk", "ro", "searchAlone", "filterText", `${inputs}\n${checks}\n${live}\nreturn {liveCmd, drawCmd};`)(SEARCH,
  setupBy, formOf, h, api, (say, cmd) => h("div", {class: "next-cmd", text: cmd}), "", 0,
  () => ({query: SEARCH.query, rig: SEARCH.setup.rig}), false, () => false, () => true, false,
  () => !SEARCH.query.trim(), () => "");
const seen = () => m.liveCmd.kids.map((k) => [k.attrs.class, textOf(k)]);
const nap = () => new Promise((ok) => setTimeout(ok, 20));
const out = [];
for (const rig of ["Rig1-", "rig1-r01"]) {
  SEARCH.setup.rig = rig;
  m.drawCmd();
  out.push(seen());
  await nap();
  out.push(seen());
}
// Search is off for another reason (no text): no line
SEARCH.query = "";
m.drawCmd();
out.push(seen());
console.log(JSON.stringify({out, asked}));
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_setup_value_on_its_way_says_what_the_command_waits_for(tmp_path):
    # With --operate, a Rig value that is not a rig yet (Rig1-) turns Search off and takes the command for these settings away:
    # the command's line says at once what it waits for (the text under the field waits for the blur). A complete
    # value takes that line away at once and reads the command; Search off for another reason shows no line
    script = tmp_path / "live_wait.mjs"
    script.write_text(LIVE_WAIT_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "ops.js")],
        input=json.dumps(ui.lib_search.setup_fields()),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    wait = [
        ["se-wait", "The command for these settings shows when Rig is a rig, such as rig1 (any revision) or rig1-r01."]
    ]
    assert out["out"] == [wait, wait, [], [["next-cmd", "pai search query cyclist"]], []]
    assert out["asked"] == [{"query": "cyclist", "rig": "rig1-r01"}]


# js/ops.js: a search without hits in the page (noHitsParts), Search again (searchWith) and the focus after the draw
# (takeFocus), with the DOM above and a page of two controls in page order: the query box, then Search
NOHITS_FOCUS_JS = (
    r"""
import fs from "node:fs";
const [ops, cams, hits] = process.argv.slice(2).map((f) => fs.readFileSync(f, "utf8"));
const [cameras, res] = JSON.parse(fs.readFileSync(0, "utf8"));
"""
    + JS_DOM
    + r"""
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const part = cams.slice(cams.indexOf("const shortCam"), cams.indexOf("// --- Which videos"));
const words = /^const camWords = .*$/m.exec(hits)[0];
const indexCamName = new Function("CONFIG", "mask", "cap", `${words}\n${part}; return indexCamName;`)({cameras}, (x) => x, cap);
const block = ops.slice(ops.indexOf("const SEARCH = {"), ops.indexOf("const searchHere = "));
const focus = ops.slice(ops.indexOf("function takeFocus("), ops.indexOf("// What a desktop is and how"));
function page(operate, goOff) {
  const log = {focus: null, scrolled: [], said: [], hash: "#/run/lake/search-query/r1"};
  const ctl = {scrollIntoView: (o) => log.scrolled.push(["controls", o])};
  const el = (name, off) => ({name, off, closest: (q) => (q === ".se-controls" ? ctl : null),
    focus: (o) => { log.focus = [name, o]; }, scrollIntoView: (o) => log.scrolled.push([name, o])});
  const box = el("box", false), go = el("search", goOff), order = [box, go];
  const ok = {"#stage-form #se-query:not(:disabled)": box, "#stage-form .se-go:not(:disabled)": go};
  const document = {querySelector: (q) => order.find((x) => q.split(",").some((one) => ok[one.trim()] === x && !x.off)) || null};
  const location = {get hash() { return log.hash; }, set hash(v) { log.hash = v; }};
  const m = new Function("CONFIG", "indexCamName", "cap", "h", "mask", "prose", "cli", "route", "location", "announce",
    "document", "$", "DESK_CMD", "DESK_FOCUS", `${block}\n${focus}\nreturn {SEARCH, noHitsParts, takeFocus};`)(
    {cameras, operate}, indexCamName, cap, h, (x) => x, (x) => x, (w) => `pai ${w}`, () => Promise.resolve(), location,
    (t) => log.said.push(t), document, () => null, null, null);
  return {m, log};
}
const parts = (p, o) => { const x = p.m.noHitsParts(res, o); return {text: x.text, fix: x.fix, kids: x.kids}; };
const buttons = (x) => (x.kids[0] && x.kids[0].tag === "ul" ? x.kids[0].kids.map((li) => li.kids[0]) : []);
const p = page(true, false), here = parts(p, {here: true}), station = parts(p, {});
// after Both, no Meaning: the first is the primary
const both = p.m.noHitsParts({...res, search: {...res.search, mode: "hybrid"}}, {here: true});
buttons(here)[0].attrs.onclick();
const after = {hash: p.log.hash, flow: p.m.SEARCH.flow, camera: [...p.m.SEARCH.setup.camera], focusGo: p.m.SEARCH.focusGo};
p.m.takeFocus();
const q = page(true, true);
buttons(parts(q, {here: true}))[0].attrs.onclick();
q.m.takeFocus();
const ro = page(false, false);
console.log(JSON.stringify({
  here: {fix: here.fix, buttons: buttons(here).map((b) => [b.attrs.class, textOf(b)])},
  here_both: buttons(both).map((b) => [b.attrs.class, textOf(b)]),
  station: buttons(station).map((b) => b.attrs.class), after, log: p.log, box: q.log.focus,
  ro: [parts(ro, {}).kids.map(textOf), parts(ro, {here: true}).kids.map(textOf), parts(ro, {here: true}).fix],
}));
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_search_again_puts_the_search_in_the_controls_and_the_focus_on_search(tmp_path):
    # On the run's page of a search without hits, one Search again of the note is the page's primary action (a search
    # is the fix): Search again with Meaning after Words (it widens the most), else the first; the others, and all of
    # them on the Search station, are quiet. Search again puts the search without
    # that condition in the controls, opens the station and says what changed in the status line (the condition's own
    # name). After the draw the focus goes to Search (not the query box before it in the page), the controls and
    # Search scroll into view, and the line is said. With Search off (no text), the focus goes to the query box.
    # Read-only, the station's controls name --operate already, so the note adds no line; the run's page has one
    res = {
        "search": {
            "query": "cyclist",
            "example": None,
            "mode": "keyword",
            "k": 10,
            "same_drive": False,
            "whole": True,
            "conditions": [
                {"field": "camera", "values": ["camera_rear_tele_30fov"]},
                {"field": "has_cyclists", "values": ["true"], "label": "Cyclists", "name": "Cyclists"},
            ],
        },
        "nohits": {"meaning": True},
    }
    script = tmp_path / "nohits_focus.mjs"
    script.write_text(NOHITS_FOCUS_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "ops.js"), str(js / "cams.js"), str(js / "hits.js")],
        input=json.dumps([list(ui.QS.clip_index.NCORE_CAMERAS), res]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    # after Words, Search again with Meaning widens the most: it is the primary
    assert out["here"] == {
        "fix": True,
        "buttons": [
            ["quiet", "Search again without Rear tele"],
            ["quiet", "Search again without Cyclists"],
            ["primary", "Search again with Meaning"],
        ],
    }
    assert out["here_both"] == [
        ["primary", "Search again without Rear tele"],
        ["quiet", "Search again without Cyclists"],
    ]
    assert out["station"] == ["quiet", "quiet", "quiet"]
    said = "Rear tele removed. Press Search to run it."
    assert out["after"]["hash"] == "#/step/search" and out["after"]["camera"] == [] and out["after"]["focusGo"] is True
    assert out["after"]["flow"]["phase"] == "idle" and out["after"]["flow"]["said"] == said
    assert out["log"]["focus"] == ["search", {"preventScroll": True}]
    assert out["log"]["scrolled"] == [["controls", {"block": "nearest"}], ["search", {"block": "nearest"}]]
    assert out["log"]["said"] == [said]
    assert out["box"] == ["box", {"preventScroll": True}]
    assert out["ro"] == [
        [],
        [
            "To search again without a condition, start pai ui --operate (the Read-only button at the top shows the command)."
        ],
        False,
    ]


# js/run.js searchAgain (the run head's search actions), with the DOM above
SEARCH_AGAIN_JS = (
    r"""
import fs from "node:fs";
const run = fs.readFileSync(process.argv[2], "utf8");
const res = JSON.parse(fs.readFileSync(0, "utf8"));
"""
    + JS_DOM
    + r"""
const fn = run.slice(run.indexOf("function searchAgain("), run.indexOf("// The AWS console links of a page head"));
const link = (href, text, cls) => h("a", {href, class: cls, text});
const searchAgain = new Function("CONFIG", "h", "link", "enc", "stationOf", "searchWith", "CONDS_SAID",
  `${fn}\nreturn searchAgain;`)({operate: true}, h, link, (x) => x, (s) => ((s.conditions || []).length ? {} : null),
  () => {}, "");
const say = (xs) => xs.filter(Boolean).map((x) => [textOf(x), x.attrs.class || null]);
const bare = {...res, search: {...res.search, conditions: []}};
console.log(JSON.stringify([say(searchAgain(res, null)), say(searchAgain(res, {fix: true})), say(searchAgain(res, {fix: false})),
  say(searchAgain(bare, {fix: false}))]));
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_search_without_hits_has_a_search_as_its_primary_action(tmp_path):
    # The run head of a search: New search, and with --operate Search with these conditions (a short name, so the
    # head fits at 768 px). Without hits a search is the fix: the note's first Search again is the primary (fix), else
    # Search with these conditions, else New search; Open log is quiet then (runActions)
    script = tmp_path / "search_again.mjs"
    script.write_text(SEARCH_AGAIN_JS)
    res = {"files": [], "search": {"conditions": [{"field": "rig", "values": ["rig1-r01"]}]}}
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")],
        input=json.dumps(res),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    plain = [["New search", "btn"], ["Search with these conditions", None]]
    assert json.loads(r.stdout) == [
        plain,
        plain,
        [["New search", "btn"], ["Search with these conditions", "primary"]],
        [["New search", "btn primary"]],
    ]
    js = (ui.STATIC / "js" / "run.js").read_text()
    # Open log leads only a failed run that is no search without hits; an ended run's log is quiet
    assert 'class: failedRun && !nohit ? "primary" : running ? null : "quiet"' in js


def test_the_search_layout_keeps_its_rows_and_names_in_place():
    # The Setup fields: a fixed label column (stacked fields line up, Camera's chips too, and a second row of chips
    # starts under the first chip), the wrong value's text under the value on a line kept free, one label line high,
    # in the label's size and of no width of its own (the row does not move), and a gap between stacked fields. The
    # no-hits note has a gap under it and takes the plate's width, its text and its buttons alike; its
    # Search again buttons have the quiet style (no underline of a link). The run ID and its Copy wrap as one. A hit's
    # Camera and Rig stay on one line in a tight table. Read-only, a pressed chip keeps a primary edge. The label of a
    # search's Query or Conditions in the run head is over its value, so a value that wraps comes back to its edge
    css = (ui.STATIC / "app.css").read_text()
    rule = lambda sel: re.search(re.escape(sel) + r"\s*\{([^}]*)\}", css).group(1)  # noqa: E731
    field = rule(".se-setup-field")
    assert "grid-template-columns: 4rem " in field and "column-gap: 8px" in field
    label = rule(".se-cams > .se-label")
    assert "width: 4rem" in label and "margin-left: calc(-4rem - 8px)" in label
    assert "padding-left: calc(4rem + 8px)" in rule(".se-cams")
    err = rule(".se-setup-field > .field-error")
    assert "grid-column: 2 / -1" in err and "contain: inline-size" in err
    assert "min-height: var(--line-label)" in err and "line-height: var(--line-label)" in err
    assert "font-size: var(--size-label)" in err and "margin-top: 0" in err
    assert "gap: 8px 24px" in rule(".se-setup-row")
    nohits = rule(".se-nohits")
    assert "margin-bottom: 16px" in nohits and "max-width" not in nohits
    assert ".se-nohits > :not(.se-again)" not in css and ".empty:has(> .se-again) > .empty-text" not in css
    assert "max-width: none" in rule(".empty:has(> .se-again)")
    assert "text-decoration" not in rule(".se-again button.quiet")
    assert "inline-flex" in rule(".head-id-copy")
    assert "white-space: nowrap" in rule("table.cols-tight td.nowrap")
    assert "var(--primary)" in rule('.se-chip[aria-pressed="true"]:disabled, .cam-chip[aria-pressed="true"]:disabled')
    group = css_rules(css)[".lamp-group"]
    assert (group["flex-direction"], group["align-items"]) == ("column", "flex-start")
    run_js = (ui.STATIC / "js" / "run.js").read_text()
    assert 'lampGroup("Conditions", h("span", {class: "head-query"' in run_js


def test_a_run_head_keeps_its_id_on_one_line_beside_a_wrapped_cluster():
    # A run's ID never breaks inside beside the head's buttons: a head with the ID and Copy keeps 19.5rem for its title
    # column (the ID, the gap and Copy: Copy stays in the column, clear of the buttons) above a 600 px plate (a wrapped
    # cluster keeps its unwrapped width); at 600 px or less it is one column, with the actions under it as below
    # 520 px, and only a plate of about 320 px breaks the ID. A title word longer than its column breaks inside (a
    # NuRec run's camera name). Every other head keeps its columns
    css = (ui.STATIC / "app.css").read_text()
    rule = lambda sel: re.search(re.escape(sel) + r"\s*\{([^}]*)\}", css).group(1)  # noqa: E731
    within = lambda cond, sel: re.search(  # noqa: E731
        re.escape(f"@container readout ({cond})") + r"\s*\{\s*" + re.escape(sel) + r"\s*\{([^}]*)\}", css
    ).group(1)
    block = lambda cond: re.search(  # noqa: E731
        re.escape(f"@container readout ({cond})") + r"\s*\{(.*?)\n\}", css, re.S
    ).group(1)
    in_block = lambda cond, sel: re.search(re.escape(sel) + r"\s*\{([^}]*)\}", block(cond)).group(1)  # noqa: E731
    assert "overflow-wrap: normal" in rule(".head-sub .head-id")
    assert "overflow-wrap: anywhere" in within("max-width: 320px", ".head-sub .head-id")
    assert "overflow-wrap: anywhere" in rule(".title-row h1")
    assert "grid-template-columns: minmax(min(100%, 19.5rem), 1fr) auto" in within(
        "min-width: 601px", ".page-head:has(.head-id-copy)"
    )
    assert "grid-template-columns: minmax(0, 1fr) auto" in rule(".page-head")
    assert "max-width: min(66cqi, 720px)" in rule(".page-head.head-short .head-actions")
    # the one-column plate (520 px or less) is the same for every head
    small = in_block("max-width: 520px", ".page-head .head-actions, .page-head.head-short .head-actions")
    assert "grid-template-columns: minmax(0, 1fr)" in within("max-width: 520px", ".page-head")
    # a run's head takes it from 600 px down, with the same rules for its actions
    run_head = within("max-width: 600px", ".page-head:has(.head-id-copy)")
    assert run_head.strip() == "grid-template-columns: minmax(0, 1fr);"
    norm = lambda s: sorted(" ".join(s.split()).rstrip(";").split("; "))  # noqa: E731
    assert norm(in_block("max-width: 600px", ".page-head:has(.head-id-copy) .head-actions")) == norm(small)
    assert ".page-head:has(.head-id-copy)" not in block("max-width: 520px")


# js/parts.js markScroll (the fade and keyboard region of a table or Overview box that scrolls sideways) on a fake box
# 600 px wide whose content is over px wider
MARK_SCROLL_JS = r"""
import fs from "node:fs";
const parts = fs.readFileSync(process.argv[2], "utf8");
const atEnd = /^const atEnd = .*$/m.exec(parts)[0];
const fn = parts.slice(parts.indexOf("const SCROLL_SLACK = "), parts.indexOf("function markScrollers("));
const {markScroll} = new Function(`${atEnd}\n${fn}\nreturn {markScroll};`)();
const fake = (over, cls, attrs) => ({scrollWidth: 600 + over, clientWidth: 600, scrollLeft: 0, dataset: {},
  addEventListener() {}, set tabIndex(v) { attrs.tabindex = String(v); },
  classList: {toggle: (c, on) => (on ? cls.add(c) : cls.delete(c))},
  closest: (q) => (q === "section" ? {querySelector: () => ({textContent: "Hits"})} : null),
  setAttribute: (k, v) => { attrs[k] = v; }, removeAttribute: (k) => { delete attrs[k]; }});
const box = (over, label) => {
  const cls = new Set(), attrs = {};
  markScroll(fake(over, cls, attrs), label);
  return [cls.has("scrolls"), attrs.role || null, attrs["aria-label"] || null, attrs.tabindex || null];
};
console.log(JSON.stringify({tables: [box(0), box(3), box(8), box(9), box(40), box(40, "drive1")]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_table_that_overflows_by_a_few_pixels_gets_no_fade(tmp_path):
    # The 40 px fade at the right edge of a table that scrolls sideways (and its keyboard region) comes only when more
    # than 8 px (SCROLL_SLACK) overflow: an overflow of a few pixels (a border, a rounding) would cover the last
    # column's text (Find similar in a search's Table) for nothing. .table-wrap has those 8 px more padding at its end
    # (its negative margin keeps the table in place), so that overflow and the last column's focus ring show whole. An
    # Overview box takes its own name
    parts = ui.STATIC / "js" / "parts.js"
    script = tmp_path / "mark_scroll.mjs"
    script.write_text(MARK_SCROLL_JS)
    r = subprocess.run(["node", str(script), str(parts)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    none = [False, None, None, None]
    assert got["tables"] == [
        none,
        none,
        none,
        [True, "region", "Hits", "0"],
        [True, "region", "Hits", "0"],
        [True, "region", "drive1", "0"],
    ]
    slack = int(re.search(r"^const SCROLL_SLACK = (\d+);$", parts.read_text(), re.M).group(1))
    wrap = re.search(r"\n\.table-wrap \{([^}]*)\}", (ui.STATIC / "app.css").read_text()).group(1)
    assert "padding: 4px;" in wrap and "margin: -4px;" in wrap
    assert f"padding-inline-end: {4 + slack}px;" in wrap and f"margin-inline-end: -{4 + slack}px;" in wrap


def test_config_and_health_never_carry_the_full_account_id(server):
    for path in ("/api/config", "/api/health"):
        r, body = request(server, "GET", path)
        doc = json.loads(body)
        assert r.status == 200 and ACCOUNT not in body.decode(), path
        assert doc["connected"] is True and doc["account_masked"] == "••••••••9012" and doc["role"] == "Operator"


# js/router.js paintAccount on a stand-in for the masthead's account slot: its text, the text a screen reader hears
# and its title, for each masked account in turn
ACCOUNT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("function paintAccount(");
const slot = {dataset: {}, title: "", kids: [], replaceChildren(...xs) { this.kids = xs; }};
const h = (tag, a) => ({...a});
const paint = new Function("h", "$", `${js.slice(at, js.indexOf("\n}\n", at) + 3)} return paintAccount;`)(h, () => slot);
const text = (ks) => ks.map((k) => (typeof k === "string" ? k : k.text)).join("");
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((m) => {
  paint(m);
  const ks = slot.kids;
  return [text(ks.filter((k) => k.class !== "sr-only")), text(ks.filter((k) => !k["aria-hidden"])), slot.title];
})));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_masthead_shows_the_account_s_last_4_digits_only(tmp_path):
    # Beside the regions the masthead shows the account as two dots and its last 4 digits, never more of it, also
    # from a whole ID; a screen reader hears "AWS account ending" and the digits. No account: nothing
    script = tmp_path / "account.mjs"
    script.write_text(ACCOUNT_JS)
    whole = ACCOUNT[6:] + ACCOUNT[:6]  # another whole ID, unmasked
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "router.js")],
        input=json.dumps([f"••••••••{ACCOUNT[-4:]}", whole, None]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        ["••9012", "AWS account ending 9012", "AWS account ••••••••9012"],
        ["••3456", "AWS account ending 3456", "AWS account ••••••••3456"],
        ["", "", ""],
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_page_masks_the_account_id_in_a_bucket_name_as_in_an_arn():
    # the page never shows the full account ID: a bucket name (pai-auto-<purpose>-<account>-<region>-an) carries it, as
    # an ARN does. The last 12 digits of a UUID are not an account ID
    text = (
        "s3://pai-auto-artifacts-123456789012-us-east-2-an/x arn:aws:states:us-east-2:123456789012:execution:y "
        "12345678-1234-1234-1234-123456789012"
    )
    js = f"const m = await import({json.dumps((ui.STATIC / 'js' / 'dom.js').as_uri())}); console.log(m.mask({json.dumps(text)}));"
    r = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == (
        "s3://pai-auto-artifacts-••••••••9012-us-east-2-an/x "
        "arn:aws:states:us-east-2:••••••••9012:execution:y 12345678-1234-1234-1234-123456789012"
    )


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_time_that_does_not_parse_reads_as_no_time_and_never_throws():
    # A record's time that does not parse (a hand-edited or cut run.json: hour -1) is no time: each time helper gives ""
    # (the cells show a dash), where toISOString would throw and stop the whole page; a good time still reads
    bad, good = "2026-10-30T0-1:00:00Z", "2026-10-30T09:00:00Z"
    js = (
        f"const m = await import({json.dumps((ui.STATIC / 'js' / 'dom.js').as_uri())});"
        f"const bad = {json.dumps(bad)}, good = {json.dumps(good)};"
        "console.log(JSON.stringify([m.okTime(bad), m.when(bad), m.local(bad), m.whenLocal(bad), m.ago(bad),"
        " m.forTime(bad), m.between(bad, good), m.soFar(bad), m.okTime(good), m.when(good)]));"
    )
    r = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [False, "", "", "", "", "", "", "", True, "2026-10-30 09:00 UTC"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_duration_keeps_each_number_with_its_unit():
    # a no-break space between number and unit: "30 min" never wraps between "30" and "min"; a time limit drops its
    # zero part (11 h, not 11 h 0 min). An age (ago: 34 d ago) holds its number to its unit the same way
    js = (
        f"const m = await import({json.dumps((ui.STATIC / 'js' / 'dom.js').as_uri())});"
        "const at = (s) => new Date(Date.now() - s * 1000).toISOString();"
        "console.log(JSON.stringify([m.dur(1800), m.dur(3720), m.dur(65), m.dur(200000), m.limitText(660),"
        " m.ago(at(90)), m.ago(at(600)), m.ago(at(3 * 3600 + 60)), m.ago(at(34 * 86400 + 60)), m.ago(at(5))]));"
    )
    r = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    nb = chr(0xA0)  # a no-break space
    assert json.loads(r.stdout) == [
        f"30{nb}min",
        f"1{nb}h 2{nb}min",
        f"1{nb}min 5{nb}s",
        f"2{nb}d 7{nb}h",
        f"11{nb}h",
        f"1{nb}min ago",
        f"10{nb}min ago",
        f"3{nb}h ago",
        f"34{nb}d ago",
        "just now",
    ]


PLAN_COLS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const PROSE_COL"), js.indexOf("function shut("));
const planCols = new Function(part + "; return planCols;")();
const th = (cls) => ({classList: {contains: (c) => cls.includes(c)},
  matches: (sel) => sel.split(",").some((s) => cls.includes(s.trim().slice(1)))});
// Status, Step, Run (a ULID), Input (prose; its start line kept whole: keep), When and Outcome (the grow column)
const ths = [th(["shrink"]), th([]), th([]), th(["input-col"]), th(["shrink"]), th(["wrap", "grow"])];
const nat = [116, 156, 219, 600, 180, 106], least = [116, 100, 219, 150, 110, 106], tl = [100, 90, 219, 150, 100, 106];
// line: the Run ID is the line under the row's subject (idCopy), not the row's link
const [room, keep, line] = JSON.parse(fs.readFileSync(0, "utf8"));
const r = {pad: [16, 16, 16, 16, 16, 16], name: [0, 0, 219, 0, 0, 0], sub: [false, false, true, false, true, false],
  val: [[100], [140], [203], [584], [164], [90]], ids: [[], [], [[{}, 203, 0, line]], [], [], []], rows: 1, lines: [],
  keep: [0, 0, 0, keep, 0, 0], part: [0, 0, line ? 166 : 0, 0, 0, 0]};
let p = planCols({ths, room, nat, least, r});
if (p.remeasure) p = planCols({ths, room, nat, least, r, tl});
console.log(JSON.stringify(p.w));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_line_that_input_keeps_whole_takes_its_width_from_the_run_ids(tmp_path):
    # a NuRec row's start line in Input (KEEP_SEL) is the column's floor: the Run IDs give their width (a middle cut),
    # where 8rem of Input alone would keep them whole and wrap the line
    script, page = tmp_path / "plan.mjs", tmp_path / "page.js"
    script.write_text(PLAN_COLS_JS)
    page.write_text(page_js(ui))

    def widths(keep, line=False):
        r = subprocess.run(
            ["node", str(script), str(page)],
            input=json.dumps([768, keep, line]),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    status, step, run, inp, when, outcome = widths(0)
    assert run == 219 and inp < 190
    status, step, run, inp, when, outcome = widths(190)
    assert inp >= 190 and run < 219 and status + step + run + inp + when + outcome <= 768
    # a line wider than 12rem (192 px: depth supplied · init random) is the floor too: the IDs give, the line stays
    # whole
    status, step, run, inp, when, outcome = widths(208)
    assert inp >= 208 and run < 219 and status + step + run + inp + when + outcome <= 768
    # a run ID that is the line under its row's subject gives its width (a middle cut, with Copy) before the quarter goes
    # down; the subject's widest part stays whole
    status, step, run, inp, when, outcome = widths(0, line=True)
    assert inp >= 768 // 4 and 166 <= run < 219 and status + step + run + inp + when + outcome <= 768


def test_the_explanation_s_how_it_runs_here_comes_from_the_code_and_takes_only_a_known_key(server):
    # "How it runs here" is built from the code, not the JSON: the stage's instance types and billing guard
    r, body = request(server, "GET", "/api/explain?key=stage:reconstruction")
    nurec = ui.stages.STAGES["nurec"]
    rows = {k: v for st in json.loads(body)["here"]["steps"] if st["title"] == nurec["step"] for k, v in st["rows"]}
    assert r.status == 200 and all(f"`{t}`" in rows["Instance types"] for t in nurec["types"])
    assert f"`shutdown -h +{nurec['ud_guard_min']}`" in rows["Billing guard"]
    assert request(server, "GET", "/api/explain?key=stage:nope")[0].status == 404
    assert request(server, "GET", "/api/explain?key=../run.json")[0].status == 400


def test_responses_mask_a_bare_account_id_but_keep_arns_for_links(server, fake):
    # a Batch reason, a log and an HTML report that name the account outright; ARNs (links, Copy ARN) stay whole
    fake.others["batch"].jobs[0]["statusReason"] = f"Role in account {ACCOUNT} cannot pull the image"
    fake.s3["gpu"].objects[f"{P_DONE}nurec.log"] = f"assumed role in {ACCOUNT}\nsize 123456789012345\n".encode()
    fake.s3["gpu"].objects[f"{P_SIM}report.html"] = (
        f"<p>account {ACCOUNT}</p><p>arn:aws:iam::{ACCOUNT}:role/x</p>".encode()
    )  # the report links nothing: ARNs too
    r, body = request(server, "GET", "/api/jobs?queue=ingest")
    text = body.decode()
    assert r.status == 200 and f"account {ACCOUNT}" not in text and "account ••••••••9012" in text
    assert f"arn:aws:batch:us-east-2:{ACCOUNT}:job-definition/pipeline-split:2" in text  # inside an ARN: kept
    r, body = request(server, "GET", f"/api/text?b=gpu&key={P_DONE}nurec.log")
    log = json.loads(body)["text"]
    assert f"in {ACCOUNT}" not in log and "in ••••••••9012" in log and "123456789012345" in log  # only this ID
    r, body = request(server, "GET", f"/api/html?b=gpu&key={P_SIM}report.html")
    assert ACCOUNT.encode() not in body and "••••••••9012".encode() in body
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=nurec&id={R_SFN}")
    assert NUREC_SM.replace(":stateMachine:", ":execution:") in body.decode()  # the execution ARN for its link


def test_error_messages_mask_the_account_id_and_missing_resources_are_404(server, fake, capsys):
    # AWS error text often quotes an ARN; the page shows it as it comes, so the server masks it before sending
    old = f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-stage-nurec:pai-nurec-20260701T100000Z-old"
    path = "/api/execution?arn=" + urllib.parse.quote(old, safe="")
    sfn = fake.others["stepfunctions"]

    def gone(executionArn):
        raise ClientError("ExecutionDoesNotExist", f"Execution Does Not Exist: '{executionArn}'")

    sfn.describe_execution = gone
    r, body = request(server, "GET", path)
    assert r.status == 404 and ACCOUNT not in body.decode()  # Refresh cannot bring it back
    assert "no longer exists" in json.loads(body)["error"]

    def failing(executionArn):
        raise ClientError("InternalFailure", f"Failed for {executionArn} in account {ACCOUNT}")

    sfn.describe_execution = failing
    r, body = request(server, "GET", path)
    msg = json.loads(body)["error"]
    assert r.status == 502 and ACCOUNT not in body.decode()
    assert msg.count("InternalFailure") == 1 and msg.count("••••••••9012") == 2, msg
    assert f"in account {ACCOUNT}" in capsys.readouterr().err  # the terminal keeps the full text

    def throttled(executionArn):
        raise ClientError("ThrottlingException", f"Rate exceeded for {executionArn} in account {ACCOUNT}")

    sfn.describe_execution = throttled
    r, body = request(server, "GET", path)
    assert r.status == 503 and ACCOUNT not in body.decode()  # a throttled read says so; nothing kept to show
    assert json.loads(body)["error"].startswith("AWS throttled this read (ThrottlingException")

    def no_machine(stateMachineArn):
        raise ClientError("StateMachineDoesNotExist", f"State Machine Does Not Exist: '{stateMachineArn}'")

    sfn.describe_state_machine = no_machine
    r, body = request(server, "GET", "/api/statemachine?key=nurec-stage-state-machine-arn")
    assert r.status == 404 and ACCOUNT not in body.decode() and "no longer exists" in json.loads(body)["error"]
    # a UUID's last group stays as it is, even when it is all digits
    assert ui.mask_account("clip 0123abcd-0123-4567-89ab-012345678901") == "clip 0123abcd-0123-4567-89ab-012345678901"


def test_health_reports_a_lost_connection_instead_of_failing(fake):
    def expired():
        raise ClientError("ExpiredToken")

    fake.others["sts"].get_caller_identity = expired
    h = ui.App(fake).health()
    assert h == {"connected": False, "error": "ExpiredToken", "message": "ExpiredToken"}


def test_health_fresh_skips_the_sts_cache(server, fake):
    # a page read that fails on expired credentials asks again with fresh=1, so the header lamp flips at once
    calls = []
    real = fake.others["sts"].get_caller_identity

    def counted():
        calls.append(1)
        return real()

    fake.others["sts"].get_caller_identity = counted
    for path in ("/api/health", "/api/health", "/api/health?fresh=1"):
        r, body = request(server, "GET", path)
        assert r.status == 200 and json.loads(body)["connected"] is True and ACCOUNT not in body.decode()
    assert len(calls) == 2

    def expired():
        raise ClientError("ExpiredToken")

    fake.others["sts"].get_caller_identity = expired
    r, body = request(server, "GET", "/api/health")
    assert json.loads(body)["connected"] is True  # still the cached answer
    r, body = request(server, "GET", "/api/health?fresh=1")
    assert json.loads(body) == {"connected": False, "error": "ExpiredToken", "message": "ExpiredToken"}


def test_read_only_config_carries_the_launch_keys_but_launches_stay_refused(server, monkeypatch):
    # the read-only Launch page shows each stage's keys and formats and builds the command to copy (a GET that only
    # checks the values); the server still refuses to start anything
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    r, body = request(server, "GET", "/api/config")
    doc = json.loads(body)
    assert r.status == 200 and doc["operate"] is False
    assert doc["launch"]["stages"]["nurec"]["env"] == ui.stages.STAGES["nurec"]["env"]
    assert doc["launch"]["improve"] == list(ui.IMPROVE_ENV)
    assert doc["machine_labels"] == ui.MACHINE_LABELS  # the page's only names for the state machines
    assert doc["cli"] == repo.cli_name()  # the name the page's commands start with
    want = {"kind": "stage", "stage": "alpasim", "path": "ec2", "params": OWN_SCENE_START}
    r, body = request(server, "GET", "/api/launch/command?" + urllib.parse.urlencode({"req": json.dumps(want)}))
    assert r.status == 200 and shlex.split(json.loads(body)["command"]) == cli(
        "launch", "alpasim", "--orch", "ec2", *OWN_SCENE_WORDS, "--region", "us-east-2"
    ), body
    bad = {**want, "params": {"WIZ_EXTRA": "a\nb"}}
    r, body = request(server, "GET", "/api/launch/command?" + urllib.parse.urlencode({"req": json.dumps(bad)}))
    assert r.status == 400, body
    assert FakePopen.calls == [] and server.app.launches.list() == []
    origin = f"http://127.0.0.1:{server.port}"
    for path, req in (
        ("/api/launch", {"kind": "stage", "stage": "nurec", "params": {}, "dry_run": True}),
        ("/api/launch", {**want, "dry_run": True}),
        ("/api/desktop", {"action": "start", "confirm": True}),
        ("/api/launch/stop", {"id": 1}),
    ):
        r, body = request(
            server, "POST", path, {"Origin": origin, "Content-Type": "application/json"}, json.dumps(req).encode()
        )
        assert r.status == 403, (path, body)
        assert b"read-only" in body, (path, body)


KEY_ERROR_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("function keyError("), js.indexOf("function launchError(msg)"));
const keyError = new Function("mustBe", "sentence", part + "; return keyError;")(() => "", (s) => s);
console.log(JSON.stringify(keyError(fs.readFileSync(0, "utf8"))));
"""


FORM_FORMAT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const orJoin = "), js.indexOf("function launchError(msg)"));
const keyError = new Function("sentence", part + "; return keyError;")((s) => s);
const [msg, fs_] = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(keyError(msg, fs_).text));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_key_error_says_the_form_s_own_format_where_it_is_narrower(tmp_path):
    # NuRec's lidar: the stage check takes a list, the form one ID; its error must not ask for a list under the hint
    (fmt, _), wide = ui.FORM_ONE[("nurec", "LIDAR")], ui.stages.FORMATS["LIDAR"]
    script, page = tmp_path / "fmt.mjs", tmp_path / "page.js"
    script.write_text(FORM_FORMAT_JS)
    page.write_text(page_js(ui))
    msg = json.dumps([f"LIDAR=lidar-top: expected {wide}", {"LIDAR": fmt}])
    r = subprocess.run(["node", str(script), str(page)], input=msg, capture_output=True, text=True, timeout=60)
    assert (
        r.returncode == 0 and json.loads(r.stdout) == "LIDAR must be one ID of letters, digits and _, like lidar_top."
    ), r.stderr


NO_CMD_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const uriText = "), js.indexOf("// The one key that an error names"));
const text = (k) => (typeof k === "string" ? k : k.textContent);
const h = (tag, a, ...kids) => ({tag, kids: kids.flat(), get textContent() { return this.kids.map(text).join(""); }});
const pathCode = (t) => ({path: t, textContent: t});
const code = (t) => ({textContent: t});
const [uriText, noCmd] = new Function("h", "pathCode", part + "; return [uriText, noCmd];")(h, pathCode);
const box = {replaceChildren(p) { this.p = p; }}, copy = {title: "Choose a step and fill in its keys first"};
noCmd(box, copy, "No command yet: fix ", code("AUX_S3"), " under Parameters.");
const msg = fs.readFileSync(0, "utf8");
console.log(JSON.stringify({title: copy.title, line: box.p.textContent,
  error: uriText(msg).map((p) => (typeof p === "string" ? p : {path: p.path}))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_launch_s_field_error_wraps_its_s3_uris_after_a_slash_and_copy_says_why_there_is_no_command(tmp_path):
    # The error under a key's field shows each s3:// URI as a path (pathCode: it wraps only after a "/", never at the
    # hyphen of gpu-bucket), its full stop outside it. With no command for a field error, the disabled Copy command
    # (read-only) has the line's own words as its title, not the hint for a page without a step
    script, page = tmp_path / "no_cmd.mjs", tmp_path / "page.js"
    script.write_text(NO_CMD_JS)
    page.write_text(page_js(ui))
    msg = "AUX_S3 must be under s3://gpu-bucket/datasets/ or s3://gpu-bucket/runs/stage=nurec/."
    r = subprocess.run(["node", str(script), str(page)], input=msg, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["title"] == got["line"] == "No command yet: fix AUX_S3 under Parameters."
    assert got["error"] == [
        "AUX_S3 must be under ",
        {"path": "s3://gpu-bucket/datasets/"},
        " or ",
        {"path": "s3://gpu-bucket/runs/stage=nurec/"},
        ".",
    ]


# js/dom.js listJoin and pathCode, with a stand-in document for h
DOM_TEXT_JS = r"""
import {pathToFileURL} from "node:url";
class Node {}
class El extends Node {
  constructor(tag) { super(); this.tag = tag; this.className = ""; this.kids = []; this.text = ""; }
  set textContent(v) { this.text = String(v); }
  append(k) { this.kids.push(k); }
  setAttribute() {}
}
globalThis.Node = Node;
globalThis.document = {createElement: (t) => new El(t), createTextNode: (t) => String(t)};
const {listJoin, pathCode} = await import(pathToFileURL(process.argv[2]));
const lists = [[], ["a"], ["a", "b"], ["a", "b", "c"], ["Compare and decide", "Validation"],
  ["Preparation", "Validation's closed and open loops", "the Alpamayo (1.5) SFT bench"]];
const paths = ["s3://gpu-bucket/runs/stage=nurec/", "s3://gpu-bucket", "runs/nurec/x.json", "/mnt/runs/a",
  "nvcr.io/nvidia/pytorch:25.10-py3@sha256:0123456789ab…"];
console.log(JSON.stringify({join: lists.map(listJoin), segs: paths.map((p) => pathCode(p).kids.map((k) => k.text))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_list_whose_item_holds_and_takes_a_serial_comma_and_no_line_ends_in_s3_scheme(tmp_path):
    # listJoin: in a list of three or more, an item that holds " and " gets a comma before the last "and", so the items
    # read apart; other lists keep "a, b and c". pathCode: a path breaks only after a "/", never right after "://",
    # so a line never ends in "s3://"; an image reference also breaks after its "@" (Pins at 390 px), with the same text
    script = tmp_path / "dom_text.mjs"
    script.write_text(DOM_TEXT_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "dom.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["join"] == [
        "",
        "a",
        "a and b",
        "a, b and c",
        "Compare and decide and Validation",  # two items take no comma
        "Preparation, Validation's closed and open loops, and the Alpamayo (1.5) SFT bench",
    ]
    assert got["segs"] == [
        ["s3://gpu-bucket/", "runs/", "stage=nurec/"],
        ["s3://gpu-bucket"],
        ["runs/", "nurec/", "x.json"],
        ["/", "mnt/", "runs/", "a"],
        ["nvcr.io/", "nvidia/", "pytorch:25.10-py3@", "sha256:0123456789ab…"],
    ]


# js/pins.js: the lamp of an accepted finding of the vulnerability scan (secState), with dom.js's cap
PINS_SEC_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const {cap} = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const secState = new Function("cap", `${js.slice(js.indexOf("const SEC_STATE"), js.indexOf("function pinsSecurity"))}
return secState;`)(cap);
console.log(JSON.stringify(["accepted", "expires soon", "expired", "no end", "odd"].map((state) =>
  secState({state, expired_at: state === "no end" ? null : "2027-03-01"}))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_an_accepted_finding_reads_as_a_risk_until_its_date_not_as_healthy(tmp_path):
    # Pins' Security: an accepted finding is a risk taken until its date, so its lamp is neutral (idle, never the ok
    # mark; its end is in the row's Accepted until column); the other states keep their caution lamps, and an expired
    # acceptance is a negative mark (a risk to act on, not a job that did not complete)
    script = tmp_path / "pins_sec.mjs"
    script.write_text(PINS_SEC_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pins.js"), str(ui.STATIC / "js" / "dom.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        ["idle", "Accepted"],  # its date is in the row's Accepted until column
        ["caution", "Expires soon"],
        ["negative", "Expired"],
        ["caution", "No end date"],
        ["unknown", "Odd"],
    ]


TEXT_FADE_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("function textFade");
const textFade = new Function(js.slice(at, js.indexOf("\n}\n", at) + 3) + "return textFade;")();
// a 600 x 130 px field with a 1 px border and 15 px scroll bars; its text 1200 px wide (over) or as wide as the field
const field = (left, over, open = true) => {
  const c = new Set(), vars = {};
  textFade({offsetHeight: open ? 130 : 0, clientHeight: 113, clientTop: 1, offsetWidth: 600, clientWidth: 583,
    clientLeft: 1, scrollWidth: over ? 1200 : 583, scrollLeft: left,
    classList: {toggle: (k, on) => (on ? c.add(k) : c.delete(k))},
    parentElement: {style: {setProperty: (k, v) => { vars[k] = v; }}}});
  return [[...c].sort(), vars];
};
console.log(JSON.stringify([field(0, true), field(617, true), field(0, false), field(0, true, false)]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_launch_s_parameters_text_fades_its_right_edge_while_a_line_goes_on_past_it(tmp_path):
    # Parameters as text does not wrap its lines, so the end of a long # line (a launch's refusal) can be past the
    # right edge: textFade marks it .scrolls until its right end shows (.at-end), and app.css then lays a fade in the
    # field's colour over that edge, as the # lines under a command fade, inside the border and the scroll bars, and
    # not while the field has the focus. A closed Parameters as text is left alone. The fade ends 14 px above the
    # bottom border, so the field's resize grip shows also where the system hides the scroll bars
    script = tmp_path / "text_fade.mjs"
    script.write_text(TEXT_FADE_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "ops.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    bars = {"--fade-right": "16px", "--fade-bottom": "16px"}
    assert json.loads(r.stdout) == [[["scrolls"], bars], [["at-end", "scrolls"], bars], [["at-end"], bars], [[], {}]]
    css = (ui.STATIC / "app.css").read_text()
    m = re.search(r"(?m)^\.ta-fade:has\(> textarea\.scrolls:not\(\.at-end\):not\(:focus\)\)::after \{([^}]*)\}", css)
    assert m, "no fade rule for Parameters as text"
    rule = dict(re.findall(r"([\w-]+):\s*([^;]+);", m.group(1)))
    assert rule["background"] == "linear-gradient(to right, transparent, var(--field-bg))"
    assert (rule["width"], rule["pointer-events"]) == ("40px", "none")
    assert (rule["right"], rule["bottom"]) == ("var(--fade-right, 1px)", "max(var(--fade-bottom, 1px), 15px)")
    assert re.search(r'h\("div", \{class: "block-4 ta-fade"\}, paramsTa\)', page_js(ui))


def test_the_command_to_copy_checks_the_s3_locations_as_a_launch_does(server, fake, monkeypatch, tmp_path):
    # GET /api/launch/command runs the checks of a launch (_launch_plan): an S3 location key outside the places that the
    # stage's roles read (stages.check_locations, the rule of the dry run and of Validate) is a 400 that names its key,
    # which the page shows under that key's field, never a command to copy. A launch refuses it before anything starts
    clip, aux = "01234567-89ab-cdef-0123-456789abcdef", "s3://gpu-bucket/datasets/aux/a/"
    req = lambda v: {"kind": "stage", "stage": "nurec", "params": {"CLIP_ID": clip, "AUX_S3": v}}  # noqa: E731
    get = lambda v: request(server, "GET", "/api/launch/command?" + urllib.parse.urlencode({"req": json.dumps(req(v))}))  # noqa: E731
    want = "nurec: AUX_S3 must be under s3://gpu-bucket/datasets/ or s3://gpu-bucket/runs/stage=nurec/"
    for bad in ("not-a-uri", "s3://other-bucket/datasets/aux/a/", "s3://gpu-bucket/runs/stage=alpasim/x/"):
        r, body = get(bad)
        assert (r.status, json.loads(body)) == (400, {"error": want}), (bad, body)
    r, body = get(aux)
    words = shlex.split(json.loads(body)["command"])
    assert r.status == 200 and words[words.index("--aux-s3") + 1] == aux, body
    if shutil.which("node"):  # the page's keyError puts the error under the AUX_S3 field
        script, page = tmp_path / "key.mjs", tmp_path / "page.js"
        script.write_text(KEY_ERROR_JS)
        page.write_text(page_js(ui))
        r = subprocess.run(["node", str(script), str(page)], input=want, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and json.loads(r.stdout)["key"] == "AUX_S3", r.stderr
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    with pytest.raises(ui.BadKey) as e:
        ui.App(fake, operate=True).launch({**req("not-a-uri"), "dry_run": True})
    assert str(e.value) == want and FakePopen.calls == []
    # an uncommented # line of a relaunch that holds the placeholder of a value it cannot show is no value
    held = {"kind": "stage", "stage": "nurec", "params": {"CLIP_ID": clip, "NRE_OVERRIDES": ui.FREE_FORM_COPY}}
    with pytest.raises(ui.BadKey, match=r"^launch: NRE_OVERRIDES must be the value in the source run's Parameters"):
        ui.App(fake).launch_preview(held)
    # the run page's line to copy has the same check: a recorded location that the dry run refuses gives no line
    again = lambda v: ui.App(fake).relaunch_cmds({"stage": "nurec", "params": {"CLIP_ID": clip, "AUX_S3": v}})  # noqa: E731
    assert again("s3://other-bucket/datasets/aux/a/") == {
        "cmd_refused": True,
        "refused_why": "nurec: AUX_S3 must be under s3://gpu-bucket/datasets/ or s3://gpu-bucket/runs/stage=nurec/",
        # the page's line: the flag of the launch, no stage name
        "refused_say": "--aux-s3 must be under s3://gpu-bucket/datasets/ or s3://gpu-bucket/runs/stage=nurec/",
    }
    assert "--aux-s3" in shlex.split(again(aux)["cmd"])

    # without the bucket's name (not published, or not readable) the dry run decides
    def expired(**kw):
        raise ClientError("ExpiredToken")

    fake.ssm.get_parameter = expired
    assert "--aux-s3" in shlex.split(ui.App(fake).launch_preview(req("not-a-uri"))["command"])
    del fake.ssm.get_parameter, fake.ssm.params["/pai-auto/artifacts/bucket"]
    assert "--aux-s3" in shlex.split(ui.App(fake).launch_preview(req("not-a-uri"))["command"])


def test_the_search_controls_command_is_the_checked_search_query_with_only_what_differs_from_the_defaults(
    server, monkeypatch
):
    # GET /api/search/command, read-only too: the controls as search query's command (quoted words, the data lake's
    # region, the UI's profile), with the default k and mode left out and the filter's names as a person types them;
    # a filter the schema refuses is a 400, and nothing starts
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setenv("AWS_PROFILE", "operator")
    get = lambda req: request(server, "GET", "/api/search/command?" + urllib.parse.urlencode({"req": json.dumps(req)}))  # noqa: E731
    r, body = get(
        {"query": "cyclist's turn", "k": 10, "mode": "hybrid", "filter": "tag_weather=rain|snow,junction=roundabout"}
    )
    assert r.status == 200 and shlex.split(json.loads(body)["command"]) == [
        *cli("search", "query", "--filter", "weather=rain|snow,junction=roundabout"),
        "--src-region",
        "us-east-2",
        "--profile",
        "operator",
        "--",
        "cyclist's turn",
    ], body
    # A text that looks like an option is still the text: Click reads it after `--` (no --yes, no --k)
    for text in ("--yes", "-k 5"):
        r, body = get({"query": text})
        words = shlex.split(json.loads(body)["command"])
        ctx = search_cmd.query.make_context("query", words[3:])
        assert (ctx.params["text"], ctx.params["yes"], ctx.params["K"]) == (text, False, None), body
        assert (ctx.params["src_region"], ctx.params["profile"]) == ("us-east-2", "operator"), body
    ex = "clips/source=own/drive_id=drv1/window=4s/clip=000005/front.mp4"
    r, body = get({"example": ex, "k": 20, "mode": "vector", "same_drive": True})
    assert r.status == 200 and shlex.split(json.loads(body)["command"])[3:8] == [
        "--query-clip",
        ex,
        "--k",
        "20",
        "--same-drive",
    ], body
    for bad in ({"query": "a", "filter": "weather=lava"}, {"query": "a", "dry_run": True}, {"query": ""}):
        assert get(bad)[0].status == 400, bad
    assert FakePopen.calls == [] and server.app.launches.list() == []


def test_the_search_command_names_the_camera_chips_as_camera_and_checks_the_setup_as_the_index_does(server):
    # The camera chips are one camera part: the line to copy names each camera as search query --camera, which adds
    # the same part back (lib.search.with_cameras); the other setup fields stay in --filter. The filter is checked as
    # the index takes it (lib.search.parse_filter): a camera_ value that is no NCore camera is a 400
    get = lambda req: request(server, "GET", "/api/search/command?" + urllib.parse.urlencode({"req": json.dumps(req)}))  # noqa: E731
    flt = "camera=camera_front_wide_120fov|camera_cross_left_120fov,camera_set=camera_rear_tele_30fov,rig=rig1-r01,has_cyclists=true"
    r, body = get({"query": "a cyclist", "filter": flt})
    words = shlex.split(json.loads(body)["command"])
    assert r.status == 200 and words[3:9] == [
        "--filter",
        "camera_set=camera_rear_tele_30fov,rig=rig1-r01,has_cyclists=true",
        "--camera",
        "camera_front_wide_120fov",
        "--camera",
        "camera_cross_left_120fov",
    ], body
    p = search_cmd.query.make_context("query", words[3:]).params
    same = lambda f: sorted(json.dumps(c, sort_keys=True) for c in lib_search.parse_filter(f)["$and"])  # noqa: E731
    assert (p["text"], same(lib_search.with_cameras(p["FILTER"], p["cameras"]))) == ("a cyclist", same(flt))
    for bad in ("camera=Camera_X", "rig=Rig1", "camera_set=Front"):
        assert get({"query": "a", "filter": bad})[0].status == 400, bad
    # Any camera name of the clip key's rule filters: an own rig's camera_ name too
    assert get({"query": "a", "filter": "camera=camera_roof"})[0].status == 200


def test_a_post_body_is_one_json_object_of_at_most_64_kib(server):
    """Another JSON value as the body, a negative Content-Length (it would read until the client closes) or one over
    64 KiB: 400 before any route runs."""
    headers = {"Origin": f"http://127.0.0.1:{server.port}", "Content-Type": "application/json"}
    for body in (b"[]", b'[{"id": 1}]', b"3", b'"x"', b"null"):
        r, data = request(server, "POST", "/api/launch/stop", headers, body)
        assert r.status == 400 and b"body must be a JSON object" in data, (body, data)
    for n in ("-1", "65537"):
        r, data = request(server, "POST", "/api/launch/stop", {**headers, "Content-Length": n}, b"")
        assert r.status == 400 and b"Content-Length must be 0-65536" in data, (n, data)


def test_statemachine_definition_for_the_graph(fake):
    app = ui.App(fake)
    sm = app.statemachine("nurec-stage-state-machine-arn")
    assert sm["arn"] == NUREC_SM and sm["definition"]["StartAt"] == "Defaults"
    assert sm["console"].endswith(f"#/statemachines/view/{NUREC_SM}")
    assert sm["deployed"] is True
    # not deployed is a normal state, answered with 200 (a 404 is logged as an error in the browser on every visit)
    off = app.statemachine("alpasim-stage-state-machine-arn")
    assert (
        off["key"] == "alpasim-stage-state-machine-arn"
        and off["deployed"] is False
        and "not deployed" in off["message"]
    )
    assert "arn" not in off and "definition" not in off
    with pytest.raises(ui.BadKey):
        app.statemachine("someone-elses-machine")
    assert app.step("reconstruction")["machines"] == [
        "nurec-stage-state-machine-arn",
        "loop-state-machine-arn",
        "nurec-render-stage-state-machine-arn",
        "nurec-serve-stage-state-machine-arn",
    ]
    assert app.step("training")["machines"][0] == "improve-loop-state-machine-arn"


def test_activity_lists_recent_runs_and_jobs_for_the_charts(fake):
    a = ui.App(fake).activity(14, now=T0 + dt.timedelta(days=1, hours=3))
    kinds = {(i["stage"], i["kind"]) for i in a["items"]}
    assert ("reconstruction", "run") in kinds and ("qc", "job") in kinds and ("ingest", "job") in kinds
    assert all(i["time"] >= a["since"] for i in a["items"]) and a["since"] == "2026-10-17T12:00:00Z"
    assert [i["time"] for i in a["items"]] == sorted(i["time"] for i in a["items"])
    assert ui.App(fake).activity(1, now=T0 + dt.timedelta(days=30))["items"] == []
    with pytest.raises(ui.BadKey):
        ui.App(fake).activity(0)


def test_activity_reads_its_stations_at_once(fake):
    """/api/activity read each station's runs and jobs after the one before: it maps the stations on step_pool, as
    pipeline() does, so the first station's read waits here until another station reads too. The answer is the
    same."""
    app, seen, other = ui.App(fake), [], threading.Event()
    real = app.runs

    def runs(d, where="gpu", *a, **kw):
        seen.append(d)
        if len(seen) == 1:
            assert other.wait(5), "the stations are read one after another"
        else:
            other.set()
        return real(d, where, *a, **kw)

    app.runs = runs
    now = T0 + dt.timedelta(days=1, hours=3)
    assert app.activity(14, now=now) == ui.App(fake).activity(14, now=now) and len(seen) > 1


def test_vendored_libraries_and_fonts_are_pinned_licensed_and_served(server):
    import hashlib

    base = ROOT / "bin/pipeline-ui"
    sums = dict(reversed(line.split(None, 1)) for line in (base / "SHA256SUMS").read_text().splitlines() if line)
    expected = {f"vendor/{n}" for n in ui.VENDOR_JS} | {f"fonts/{n}" for n in ui.FONTS}
    assert set(sums) == expected
    for rel, digest in sums.items():
        assert hashlib.sha256((base / rel).read_bytes()).hexdigest() == digest, rel
    for lic in (
        "NOTICE",
        "vendor/LICENSE-chart.js.md",
        "vendor/LICENSE-kurkle-color.md",
        "vendor/LICENSE-cytoscape.txt",
        "vendor/LICENSE-cytoscape-dagre.txt",
        "vendor/LICENSE-dagre.txt",
        "fonts/LICENSE-ibm-plex.txt",
        "fonts/LICENSE-open-sans.txt",
        "themes/LICENSE-cloudscape.txt",
    ):
        assert (base / lic).is_file(), lic
    r, _ = request(server, "GET", "/vendor/cytoscape.min.js")
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/javascript")
    for font in ("ibm-plex-sans-latin-400-normal.woff2", "open-sans-700-normal.woff2"):
        r, _ = request(server, "GET", f"/fonts/{font}")
        assert r.status == 200 and r.getheader("Content-Type") == "font/woff2"
    r, _ = request(server, "GET", "/themes/cloudscape.css")
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/css")
    r, _ = request(server, "GET", "/")
    assert "font-src 'self'" in r.getheader("Content-Security-Policy")
    r, _ = request(server, "GET", "/vendor/../app.js")
    assert r.status == 404
    r, body = request(server, "GET", "/favicon.svg")  # the tab icon: no 404 logged on every page load
    assert r.status == 200 and r.getheader("Content-Type") == "image/svg+xml" and body.startswith(b"<svg")
    # no file of the console or the notices holds a path or an entry of the AWS logo
    for rel in (
        "bin/pipeline-ui/index.html",
        "bin/pipeline-ui/app.css",
        "pipeline_cli/ui/server.py",
        "bin/pipeline-ui/NOTICE",
        "NOTICE",
        "THIRD_PARTY_LICENSES.md",
    ):
        text = (ROOT / rel).read_text()
        assert not re.search(r"AWS_logo|logo-smile|M273\.5,143\.7|the AWS logo", text, re.I), rel


def test_the_agent_guard_page_reads_the_profile_and_audit_log_and_writes_nothing(server, monkeypatch, tmp_path):
    """#/agent reads /api/agent: lib.agent_profile's status and audit (the CLI's `agent profile`, `agent audit`). The
    home folder shows as ~, an audit line keeps only its decision (no transcript path, working folder or tool ID), and
    every command to copy is a plan (no --yes: only the operator writes the profile)."""
    from pipeline_cli.lib import agent_profile as agent_lib

    home = os.path.expanduser("~")
    st = {k: f"{home}/.config/pai/agent-guard/{k}" for k in ("profile", "state", "audit")}
    monkeypatch.setattr(
        agent_lib,
        "status",
        lambda env=None: {
            **st,
            "valid": True,
            "error": None,
            "profile_data": {
                "version": 1,
                "max_job_hours": 6,
                "otherwise": "ask",
                "allow": [{"command": "launch transfer", "regions": ["us-east-1"], "max_starts": 3, "job_hours": 1.0}],
            },
            "sessions": {
                "s-1": {"starts": {"launch transfer": 1}, "job_hours": 1.0, "updated": "2000-01-01T10:00:00Z"},
                "s-2": "not a session",
            },
        },
    )
    monkeypatch.setattr(
        agent_lib,
        "audit",
        lambda path, last, session=None: [
            {
                "time": "2000-01-01T10:00:00Z",
                "mode": "auto",
                "decision": "allow",
                "why": f"listed (in {home})",
                "session_id": "s-1",
                "tool_use_id": "toolu-1",
                "transcript_path": f"{home}/.claude/projects/x/s-1.jsonl",
                "cwd": f"{home}/repo",
                "command": "pai launch transfer"
                + " --clip-ids 0" * 30
                + f" --path {home}/drive/a.mp4 --region us-east-1 --yes",
                "path": "launch transfer",
            }
        ],
    )
    monkeypatch.setenv("AWS_PROFILE", "op-dev")
    dotenv = tmp_path / ".env"
    dotenv.write_text("export AWS_PROFILE='op-env'\n")
    monkeypatch.setenv("DOTENV", str(dotenv))
    r, body = request(server, "GET", "/api/agent")
    d = json.loads(body)
    assert r.status == 200 and d["valid"] and d["paths"]["profile"] == "~/.config/pai/agent-guard/profile"
    # the start lines name the profile of .env, else the UI's: in auto mode the guard refuses every start when the
    # agent's AWS_PROFILE is not the one that .env sets, also when this UI runs with another one
    assert (d["dotenv_profile"], d["aws_profile"]) == ("op-env", "op-dev")
    assert home not in body.decode() and not {"transcript_path", "cwd", "tool_use_id"} & set(d["audit"][0])
    # a long command stays whole (the guard's log limit), its home folder masked past any page cut
    assert d["audit"][0]["command"].endswith(" --path ~/drive/a.mp4 --region us-east-1 --yes")
    assert d["audit"][0]["decision"] == "allow" and d["profile"]["allow"][0]["command"] == "launch transfer"
    assert list(d["sessions"]) == ["s-1"]  # a state that the guard refuses does not stop the page
    assert all("--yes" not in c for c in d["commands"] + d["writes"]) and d["commands"][0] == f"{CLI} agent profile"
    # the setup example: plan lines only, and what it says holds in the guard itself: its profile is valid, and in
    # auto mode the start that the page names is allowed, the fifth start of a session is not
    su = d["setup"]
    lines = [*su["allow"], su["set"], su["check"], su["start"]]
    assert all(c.startswith(f"{CLI} ") and "--yes" not in c for c in lines)
    auto = agent_lib.autonomy()
    profile = auto.validate(su["profile"])
    words = shlex.split(su["start"].replace("<clip>", "c1")) + ["--yes"]
    facts = {
        "words": words,
        "path": ["launch", "transfer"],
        "kind": "run",
        "desktop": False,
        "hits": [{"what": "--yes starts it", "kind": "run"}],
    }

    def judge(used: int) -> str:
        usage = {"starts": {"launch transfer": used}, "job_hours": 0}
        return auto.judge("auto", facts, "default", profile, usage, "s-1", None).decision  # None: a clean checkout

    assert (judge(0), judge(4)) == ("allow", "ask")


def test_the_datasets_page_reads_the_sources_as_the_cli_does(server, fake, monkeypatch):
    """#/data reads /api/data/sources: lib.sources.sources (the CLI's `data sources --json`, a read), kept 60 s, with
    the plan lines of that read and of a re-tag (no --yes: the operator starts a re-tag)."""
    from pipeline_cli.lib import sources as sources_lib

    fake.src_region = "us-west-2"  # the data lake in a region of its own: the Ingest stack and the HF token are there
    doc = json.loads((ROOT / "tests/fixtures/data_sources.example.json").read_text())
    calls = []
    monkeypatch.setattr(sources_lib, "sources", lambda reader, now=None: calls.append(reader) or doc)
    r, body = request(server, "GET", "/api/data/sources")
    d = json.loads(body)
    assert r.status == 200 and d["sources"] == doc["sources"] and d["tag_schema"] == doc["tag_schema"]
    assert d["commands"] == [f"{CLI} data sources"] and d["retag"] == f"{CLI} search tags --drive '<drive>'"
    # the sources and importable datasets whose data is PhysicalAI-AV's: their rows and pages carry the tag
    assert d["confidential_sources"] == ["physicalai-av"]
    request(server, "GET", "/api/data/sources")
    assert len(calls) == 1
    # Import a public dataset: every source with an adapter in this checkout, each with its own steps as plan lines
    # that the import takes as they are: the records of the checkout's example file; on the raw/ route (boreas, not
    # blurred) the anonymise gate and a first import without --ncore, then one with it (bin/data_import.py refuses
    # --ncore before the scene's blurred video); a blurred source with NCore imports with --ncore at once
    adapters = load_module("dataset_adapters", ROOT / "containers/dataset_import/dataset_adapters.py").ADAPTERS
    rows = {x["source"]: x for x in d["importable"]}
    assert list(rows) == list(adapters)
    # what decides whether a source suits NuRec and auto-labels, from the adapter's declared profile (None: it does not
    # say), and the licence of the checkout's example records with its https terms
    assert (rows["zod"]["lidars"], rows["zod"]["labels_3d"]) == (3, None) and rows["nuscenes"]["labels_3d"] is True
    assert rows["zod"]["licence"] == {"id": "CC-BY-SA-4.0", "url": "https://zod.zenseact.com/license/"}
    assert all(x["licence"]["id"] and x["licence"]["url"].startswith("https://") for x in rows.values())
    cmds = {s: [c for st in x["steps"] for c in st["cmds"]] for s, x in rows.items()}
    # each step says what it does (js/data.js reads say), not only its commands
    assert all(isinstance(st.get("say"), str) and st["say"] for x in rows.values() for st in x["steps"])
    assert all(
        f"{CLI} data catalog import containers/dataset_import/{s}.records.example.yaml" in c for s, c in cmds.items()
    )
    imports = {s: [c for c in cs if c.startswith(f"{CLI} data import {s} ")] for s, cs in cmds.items()}
    assert imports["boreas"] == [f"{CLI} data import boreas --limit 1", f"{CLI} data import boreas --limit 1 --ncore"]
    assert any("[stages.anonymise]" in (st.get("toml") or "") for st in rows["boreas"]["steps"])
    assert imports["physicalai-av"] == [f"{CLI} data import physicalai-av --limit 1 --ncore"]
    assert f"{CLI} secrets set hf --region us-west-2" in cmds["physicalai-av"]
    assert f"{CLI} data stage zod '/abs/path/<dir>'" in cmds["zod"]
    # a staged source's download step names the guide that says how (a file of this checkout)
    (say,) = [st["say"] for st in rows["zod"]["steps"] if st["say"].startswith("Download zod ")]
    guide = re.search(r"\((\S+\.md) says how\)", say).group(1)
    assert (ROOT / guide).is_file()
    assert all(
        c == f"{CLI} infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest --region us-west-2"
        for cs in cmds.values()
        for c in cs
        if "infra" in c
    )
    assert all("--yes" not in c for cs in cmds.values() for c in cs)


def test_the_page_carries_the_theme_and_mode_that_pai_ui_chose(server, monkeypatch):
    from pipeline_cli.commands.ui import ui as ui_cmd

    r, body = request(server, "GET", "/")
    assert r.status == 200 and b'<html lang="en" data-theme="cloudscape" data-mode="auto">' in body
    # the address's ?mode= picks a known mode only: any other value is not written into the page
    _, body = request(server, "GET", "/?mode=dark#/bench")
    assert b'data-theme="cloudscape" data-mode="dark">' in body
    _, body = request(server, "GET", "/?mode=%22%3E%3Cscript%3E")
    assert b'data-mode="auto">' in body and b"<script>" not in body
    assert b'data-theme="instrument" data-mode="dark"' in ui.page_html("instrument", "dark")
    # the workbench page's Open Virtual Engineering Workbench: pai.toml [ui] vew_url, an https:// address only; with
    # none, no button
    for ctx, want in (
        ({"vewUrl": "https://vew.example.com/"}, "https://vew.example.com/"),
        ({}, None),
        ({"vewUrl": "http://vew.example.com/"}, None),
        ({"vewUrl": "https://vew.example.com/\n"}, None),
    ):
        monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps(ctx))
        assert ui.vew_url() == want
    for bad in (("plain", "auto"), ("cloudscape", 'auto" onload="x')):
        with pytest.raises(ValueError):
            ui.page_html(*bad)
    choices = {p.name: tuple(p.type.choices) for p in ui_cmd.params if p.name in ("theme", "mode")}
    assert choices == {"theme": ui.THEMES, "mode": ui.MODES} and ui.DEFAULT_THEME == "cloudscape"


def test_the_page_s_modules_are_served_as_javascript_and_nothing_else_is(server):
    # type="module" scripts load only with a JavaScript Content-Type (nosniff); the server serves its fixed list only
    assert sorted(ui.UI_MODULES) == sorted(p.name for p in (ui.STATIC / "js").glob("*.js"))  # none unlisted or unserved
    for path in ("/app.js", *(f"/js/{n}" for n in ui.UI_MODULES)):
        r, body = request(server, "GET", path)
        assert r.status == 200 and r.getheader("Content-Type").startswith("text/javascript"), path
        assert (
            r.getheader("X-Content-Type-Options") == "nosniff" and r.getheader("Content-Security-Policy") == ui.PAGE_CSP
        )
        assert body == (ui.STATIC / path.lstrip("/")).read_bytes()
    for path in (
        "/js/",
        "/js",
        "/js/nope.js",
        "/js/../app.js",
        "/js/%2E%2E/app.js",
        "/js/dom.js/",
        "/index.html",
        "/bin/setup.sh",
        "/js/../../setup.sh",
    ):
        r, _ = request(server, "GET", path)
        assert r.status == 404, path
    r, _ = request(server, "GET", "/js/dom.js", {"Sec-Fetch-Site": "cross-site"})
    assert r.status == 403


JS_WORD, JS_NUMBER = re.compile(r"[A-Za-z_$][\w$]*"), re.compile(r"[\w.]+")
JS_REGEX_AFTER = {"", "return", "typeof", "case", "of", "in", "=>", *"(,=:[!&|?{};+-*%<>~^"}


def js_names(text):
    """The identifiers a JavaScript module's code uses: outside comments, strings, template text and regex literals,
    and not a property (.x) or an object key ({x: or , x:). A small scanner for the page's own modules, not a parser."""
    names, i, n, braces, prev = set(), 0, len(text), [], ""
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif text.startswith("//", i):
            i = text.find("\n", i) + 1 or n
        elif text.startswith("/*", i):
            i = text.index("*/", i) + 2
        elif c in "'\"`" or (c == "}" and braces and braces[-1] == 0):
            quote = c if c != "}" else "`"
            if c == "}":
                braces.pop()
            j = i + 1
            while text[j] != quote and not (quote == "`" and text.startswith("${", j)):
                j += 2 if text[j] == "\\" else 1
            if text[j] == quote:
                i, prev = j + 1, "str"
            else:  # ${ … } inside a template: code again until its closing brace
                braces.append(0)
                i, prev = j + 2, "("
        elif c == "/" and prev in JS_REGEX_AFTER:
            j, in_class = i + 1, False
            while in_class or text[j] != "/":
                in_class = (in_class or text[j] == "[") and text[j] != "]"
                j += 2 if text[j] == "\\" else 1
            i, prev = j + 1, "regex"
            while i < n and text[i].isalpha():
                i += 1
        elif m := JS_WORD.match(text, i):
            name, i = m.group(), m.end()
            key = prev in ("{", ",") and text[i : i + 40].lstrip().startswith(":")
            if prev != "." and not key:
                names.add(name)
            prev = name
        elif c.isdigit():
            i = JS_NUMBER.match(text, i).end()
            prev = "number"
        else:
            if text.startswith(("...", "=>"), i):
                prev = text[i : i + 3] if text[i] == "." else "=>"
                i += len(prev)
                continue
            if c == "{" and braces:
                braces[-1] += 1
            elif c == "}" and braces:
                braces[-1] -= 1
            i, prev = i + 1, c
    return names


def test_ui_py_names_every_python_module_of_the_ui_each_after_the_modules_it_imports():
    # the tests' namespace (ui) and the source scans (UI_SRC) read helpers.UI_PY, lowest first: a module left out
    # escapes the scans, and a name must come from the module that defines it, not from one that imports it
    mods = {p.stem for p in checkout_files(ROOT / "pipeline_cli/ui", recursive=False) if p.suffix == ".py"}
    assert sorted(UI_PY) == sorted(mods - {"__init__"})
    for i, m in enumerate(UI_PY):
        body = ast.parse((ROOT / f"pipeline_cli/ui/{m}.py").read_text()).body
        ui_imports = [
            n for n in body if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("pipeline_cli.ui.")
        ]
        uses = {n.module.rpartition(".")[2] for n in ui_imports}
        assert uses <= set(UI_PY[:i]), (m, sorted(uses - set(UI_PY[:i])))


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_page_s_modules_load(tmp_path):
    # every import resolves to a served module that exports the name, and no module writes a name it imports: an import
    # binding is read-only, a TypeError only when that path runs (node --check does not see it)
    files = {"/app.js": ui.STATIC / "app.js", **{f"/js/{n}": ui.STATIC / "js" / n for n in ui.UI_MODULES}}
    src = {u: p.read_text() for u, p in files.items()}
    exports = {
        u: set(re.findall(r"[\w$]+", "".join(re.findall(r"^export \{([^}]*)\};", t, flags=re.M))))
        for u, t in src.items()
    }
    for u, text in src.items():
        code = re.sub(r"^\s*//.*$", "", text, flags=re.M)
        for names, spec in re.findall(r'^import \{([^}]*)\} from "([^"]+)";', code, flags=re.M):
            target = urllib.parse.urljoin(f"http://page{u}", spec)[len("http://page") :]
            assert spec.startswith("./") and target in ui.STATIC_FILES and target in files, (u, spec)
            for x in re.findall(r"[\w$]+", names):
                assert x in exports[target], (u, x, target)
                n = re.escape(x)  # x = …, x += …, x ??= …, ++x, x++ (not a declaration, comparison, property or arrow)
                # x-- is not followed by a name in valid code: "data status --drive" in a command string is no write
                write = (
                    rf"(?<![\w$.])(?<!const )(?<!let )(?<!var )(?:{n}\s*(?:\?\?|\|\||&&|\*\*|[-+*/%])?=(?![=>])"
                    rf"|(?:\+\+|--){n}\b|{n}\s*(?:\+\+|--)(?![\w$]))"
                )
                assert not re.search(write, code), (u, x)
    # a module that uses another module's top-level name imports it: a forgotten import is a ReferenceError only when
    # that path runs (a click handler, an error branch), and neither node --check nor the load below sees it. The
    # allowlist holds the local variables that share another module's top-level name
    top = {
        u: set(re.findall(r"^(?:async function|function|const|let|class) ([\w$]+)", t, flags=re.M))
        | set(re.findall(r"^let [\w$]+ = [^,;]*, ([\w$]+) = ", t, flags=re.M))
        for u, t in src.items()
    }
    shadows = {
        ("/js/dom.js", "start"),
        ("/js/pipeline.js", "start"),
        ("/js/pipeline.js", "failed"),
        ("/js/ops.js", "atEnd"),
    }
    for u, text in src.items():
        imported = {
            x
            for names in re.findall(r'^import \{([^}]*)\} from "[^"]+";', text, flags=re.M)
            for x in re.findall(r"[\w$]+", names)
        }
        body = re.sub(r'^(?:import \{[^}]*\} from "[^"]+"|export \{[^}]*\});', "", text, flags=re.M)
        others = set().union(*(top[v] for v in src if v != u)) - top[u]
        assert sorted(x for x in js_names(body) & others if x not in imported and (u, x) not in shadows) == [], u
        assert {x for v, x in shadows if v == u} <= js_names(body), u  # an allowed local that is gone leaves the list
    # before Node 22 a .js file with import syntax is CommonJS: check and load .mjs copies, with a stubbed window
    (tmp_path / "js").mkdir()
    for u, text in src.items():
        (tmp_path / u.lstrip("/")).with_suffix(".mjs").write_text(re.sub(r'(from "[^"]+)\.js";', r'\1.mjs";', text))
    for f in [tmp_path / "app.mjs", *(tmp_path / "js").glob("*.mjs")]:
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, (f.name, r.stderr)
    load = tmp_path / "load.mjs"
    load.write_text(
        "globalThis.window = globalThis; globalThis.addEventListener = () => {};\n"
        "globalThis.document = {addEventListener: () => {}};\n"
        + "".join(f'await import("./js/{n[:-3]}.mjs");\n' for n in ui.UI_MODULES)
        + 'console.log("loaded");\n'
    )
    r = subprocess.run(["node", str(load)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "loaded", r.stderr


def test_objects_stream_with_ranges_and_no_store(server):
    r, body = request(
        server,
        "GET",
        f"/api/object?b=gpu&key={P_SIM}aggregate/video.mp4",
        {"Range": "bytes=2-5", "Sec-Fetch-Site": "same-origin"},
    )
    assert (r.status, body) == (206, b"2345")
    assert r.getheader("Content-Range") == "bytes 2-5/10" and r.getheader("Cache-Control") == "no-store"
    assert r.getheader("Content-Type") == "video/mp4" and r.getheader("Content-Security-Policy").startswith("sandbox")
    r, _ = request(server, "GET", f"/api/object?b=gpu&key={P_DONE}run.json")
    assert r.status == 403
    r, body = request(server, "GET", f"/api/html?b=gpu&key={P_SIM}report.html")
    assert r.status == 200 and r.getheader("Content-Security-Policy").startswith("sandbox; default-src 'none'")
    r, _ = request(server, "GET", "/api/object?b=gpu&key=runs/desktop/i-0123456789abcdef0/workspace/x.png")
    assert r.status == 403


def test_a_video_answers_each_range_with_one_part_of_at_most_video_part_bytes(server, monkeypatch):
    # The browser asks for the next part itself, so a playing video holds no connection between parts. A request
    # without a Range (a Download) gets the whole object; another kind of object, the Range it asks
    monkeypatch.setattr(ui_media, "VIDEO_PART", 4)
    url, same = f"/api/object?b=gpu&key={P_SIM}aggregate/video.mp4", {"Sec-Fetch-Site": "same-origin"}  # 0123456789
    for asked, part, got in (
        ("bytes=0-", b"0123", "0-3"),
        ("bytes=8-", b"89", "8-9"),
        ("bytes=0-1", b"01", "0-1"),  # Safari's first ask
        ("bytes=2-9", b"23", "2-3"),  # to the end of the part that holds its start
        ("bytes=5-", b"567", "5-7"),
    ):
        r, body = request(server, "GET", url, {"Range": asked, **same})
        assert (r.status, body, r.getheader("Content-Range")) == (206, part, f"bytes {got}/10"), asked
    r, body = request(server, "GET", url, same)
    assert (r.status, body) == (200, b"0123456789")
    assert ui_media.video_part("runs/x.png", "bytes=0-") == "bytes=0-"


# --- run lists that say what is missing or stuck ------------------------------------------------------------------
class PagedS3(FakeS3):
    """FakeS3 that honours MaxKeys and continuation tokens, as S3 does."""

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000, Delimiter=None, ContinuationToken=None):
        r = super().list_objects_v2(Bucket, Prefix, MaxKeys, Delimiter)
        items = sorted(
            [(p["Prefix"], "p", p) for p in r["CommonPrefixes"]] + [(o["Key"], "o", o) for o in r["Contents"]]
        )
        start = int(ContinuationToken or 0)
        page, more = items[start : start + MaxKeys], start + MaxKeys < len(items)
        return {
            "CommonPrefixes": [v for _, k, v in page if k == "p"],
            "Contents": [v for _, k, v in page if k == "o"],
            "IsTruncated": more,
            **({"NextContinuationToken": str(start + MaxKeys)} if more else {}),
        }


def nurec_execution(name, status, start, stop=None):
    return {
        "name": name,
        "status": status,
        "startDate": start,
        **({"stopDate": stop} if stop else {}),
        "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-stage-nurec:{name}",
    }


def test_a_run_list_says_when_it_stops_at_the_folder_limit(server, fake):
    fake.s3["gpu"] = PagedS3(
        {
            **fake.s3["gpu"].objects,
            **{run_key("curate", ulid_run(1000 + n), "curate.log"): b"x" for n in range(ui.MAX_RUNS + 1)},
        }
    )
    app = server.app
    assert app.runs_truncated("curate") and len(app.runs("curate")) == ui.MAX_RUNS
    assert app.list_notes("curate", "gpu") == [
        "More than 1,000 run folders in runs/stage=curate/: this list holds 1,000, from the newest day back, so older "
        "runs may be missing"
    ]
    r, body = request(server, "GET", "/api/runs?b=gpu&dir=curate")
    doc = json.loads(body)
    assert r.status == 200 and doc["truncated"] is True and doc["notes"][0].startswith("More than 1,000 run folders")
    assert not app.runs_truncated("nurec") and app.list_notes("nurec", "gpu") == []
    assert "limits" in app.step("reconstruction") and app.step("reconstruction")["limits"] == []


def test_a_run_folder_s_rows_carry_their_drives_from_the_register_on_copies(server, monkeypatch):
    # the folder page's Runs table groups by drive as a station's does: /api/runs adds each run's drive_ids (masked, at
    # most 4) to copies of the rows, so the kept listing stays as the runs read made it. Only the page that asks
    # (drives=1) gets them: the other callers of the list read no register record per run
    app = server.app
    rid = app.runs("nurec")[0]["run_id"]
    ids = {rid: ["dr-a", "dr-b\nx", 7, "dr-c", "dr-d", "dr-e"]}
    reads = []
    monkeypatch.setattr(
        type(app), "run_register", lambda self, d, r: reads.append(r) or {"record": {"drive_ids": ids.get(r)}}
    )
    plain = json.loads(request(server, "GET", "/api/runs?b=gpu&dir=nurec")[1])["runs"]
    assert reads == [] and all("drives" not in x for x in plain)
    got = json.loads(request(server, "GET", "/api/runs?b=gpu&dir=nurec&drives=1")[1])["runs"]
    rows = {x["run_id"]: x for x in got}
    assert rows[rid]["drives"] == ["dr-a", "dr-b x", "dr-c"] and "drives" not in app.runs("nurec")[0]
    assert all("drives" not in x for k, x in rows.items() if k != rid)


def test_a_failed_run_whose_reason_names_its_log_says_the_log_s_last_error_line(fake):
    # "INCOMPLETE: rc=1 (see infer.log)" says only an exit code: the run page reads the tail of infer.log once and
    # gives its last error line (masked) as the reason; a log without an error line leaves the recorded reason alone
    rid, gpu = ru("al-fail"), fake.s3["gpu"].objects
    doc = json.loads(run_json("autolabel", rid, status="FAILED"))
    doc["failure"] = {"phase": "INCOMPLETE: rc=1 (see infer.log)"}
    gpu[run_key("autolabel", rid, "run.json")] = json.dumps(doc).encode()
    gpu[run_key("autolabel", rid, "infer.log")] = (
        f"frame 0\nValueError: an earlier one\nRuntimeError: no frames processed (token {HF})\ndone, 0 error(s)\n".encode()
    )
    info = ui.App(fake).run("autolabel", rid)["info"]
    assert info["failure_phase"] == "Incomplete: exit code 1 (see infer.log)"
    assert info["reason_log"]["log"] == "infer.log" and info["reason_log"]["line"].startswith("RuntimeError: no frames")
    assert HF not in info["reason_log"]["line"]
    # a reason that names an env key says the flag of `launch autolabel` (run.json keeps the key)
    doc["failure"] = {"phase": "FAIL: CHECKPOINT_S3 holds no checkpoint.pth"}
    gpu[run_key("autolabel", rid, "run.json")] = json.dumps(doc).encode()
    assert ui.App(fake).run("autolabel", rid)["info"]["failure_phase"] == "--checkpoint-s3 holds no checkpoint.pth"
    doc["failure"] = {"phase": "INCOMPLETE: rc=1 (see infer.log)"}
    gpu[run_key("autolabel", rid, "run.json")] = json.dumps(doc).encode()
    gpu[run_key("autolabel", rid, "infer.log")] = b"frame 0\n0 error(s)\nno error found\n"
    assert "reason_log" not in ui.App(fake).run("autolabel", rid)["info"]
    gpu[run_key("autolabel", rid, "infer.log")] = (
        b"ERROR: retry 1 of 3\nTraceback\nAssertionError\nException ignored in: <function _at_exit>\n"
    )
    assert ui.App(fake).run("autolabel", rid)["info"]["reason_log"]["line"] == "AssertionError"


def test_a_run_that_read_several_files_of_one_run_names_that_run_once_in_its_input(fake):
    # A cycle reads a batch's run.json, gates.json and gate.json: one Input row names the batch, with its other files
    rid, batch, gpu = ru("cy-in"), ru("cy-batch"), fake.s3["gpu"].objects
    doc = json.loads(run_json("flywheel-cycle", rid))
    uri = f"s3://gpu-bucket/{run_key('alpasim-batch', batch)}"
    doc["inputs"] = [{"name": "evaluation", "uri": uri + f} for f in ("run.json", "gates.json", "gate.json")]
    doc["parents"] = [{"stage": "alpasim-batch", "run_id": batch}]
    gpu[run_key("flywheel-cycle", rid, "run.json")] = json.dumps(doc).encode()
    rows = [x for x in ui.App(fake).run("flywheel-cycle", rid)["io"]["input"] if x.get("run")]
    assert [x["run"]["id"] for x in rows] == [batch]
    assert [m["uri"] for m in rows[0]["more"]] == [uri + "gates.json", uri + "gate.json"]


def test_a_cut_run_listing_still_lists_the_files_and_folders_past_the_cut(fake):
    """A render whose raw frames fill the listing (MAX_LIST): the files at the top of its folder and each folder after
    the cut are listed too, each once, and the listing stays cut. The Outcome says that the Harmonizer skipped."""
    rid = ru("render-cut")
    key = lambda path: run_key("nurec-render", rid, path)  # noqa: E731
    why = "the pinned weights could not be fetched and checked"
    doc = {
        "status": "SUCCEEDED",
        "started": "2026-10-30T08:00:00Z",
        "params": {"harmonize": "temporal", "harmonize_state": "skipped", "harmonize_reason": why},
    }
    cams = ("camera_front_wide_120fov", "camera_cross_left_120fov")
    fake.s3["gpu"] = PagedS3(
        {
            **fake.s3["gpu"].objects,
            **{key(f"raw/{cams[0]}/{n:06d}.png"): b"p" for n in range(ui.MAX_LIST + 5)},
            **{key(f"video/{c}.mp4"): b"v" for c in cams},
            key("scene/rig.json"): b"{}",
            key("run.json"): json.dumps(doc).encode(),
            key("render.log"): b"log",
        }
    )
    app = ui.App(fake)
    r = app.run("nurec-render", rid)
    names = [o["key"][len(r["prefix"]) :] for o in r["files"]]
    assert r["files_truncated"] is True and len(names) == len(set(names))
    assert {"run.json", "render.log", "scene/rig.json", *(f"video/{c}.mp4" for c in cams)} <= set(names)
    assert r["results"]["status"] == {"kind": "caution", "word": "Harmonizer skipped"}
    assert r["results"]["notes"] == [f"The raw renders are kept: {why}"]
    row = next(x for x in app.runs("nurec-render") if x["run_id"] == rid)
    assert row["result"] == {"kind": "caution", "word": "Harmonizer skipped", "text": f"raw renders kept: {why}"}
    # the Cosmos video guardrail of each harmonized camera (harmonize.json) is a fact
    hz = {"guardrail": {"video": {cams[0]: "pass", cams[1]: "blocked"}}}
    assert ui.read_nurec_render({"run.json": doc, "harmonize.json": hz}, {})["facts"][-1] == [
        "Cosmos guardrail",
        "Did not pass: cross left (raw kept); passed: front wide",
    ]


def test_a_cut_nurec_listing_still_lists_its_validation_renders(fake):
    """A NuRec run whose validation frames fill the listing inside quality/val/: its pred_* videos there are listed
    too, each once, and no other file of that folder."""
    rid = ru("nurec-cut")
    key = lambda path: run_key("nurec", rid, path)  # noqa: E731
    preds = [f"quality/val/pred_{k}-camera_front_wide.mp4" for k in ("distance", "opacity", "rgb")]
    fake.s3["gpu"] = PagedS3(
        {
            **fake.s3["gpu"].objects,
            **{key(f"quality/val/input_rgb-camera_front_wide/{n:06d}.png"): b"p" for n in range(ui.MAX_LIST + 5)},
            **{key(p): b"v" for p in preds},
            key("quality/val/pred_rgb-camera_front_wide.json"): b"{}",
            key("run.json"): json.dumps({"status": "SUCCEEDED", "started": "2026-10-30T08:00:00Z"}).encode(),
        }
    )
    r = ui.App(fake).run("nurec", rid)
    names = [o["key"][len(r["prefix"]) :] for o in r["files"]]
    assert r["files_truncated"] is True and len(names) == len(set(names))
    assert set(preds) <= set(names) and "quality/val/pred_rgb-camera_front_wide.json" not in names


def test_runs_say_when_only_the_newest_executions_were_matched(fake):
    sfn = fake.others["stepfunctions"]
    real = sfn.list_executions
    sfn.list_executions = lambda stateMachineArn, maxResults: {**real(stateMachineArn, maxResults), "nextToken": "t"}
    app = ui.App(fake)
    runs = {r["run_id"]: r for r in app.runs("nurec")}
    # a run the newest 100 executions do not name may have an older one; a direct EC2 run never has one
    assert runs[R_DONE]["executions_checked"] == {"newest": 100, "machines": ["nurec-stage-state-machine-arn"]}
    assert "executions_checked" not in runs[R_DIRECT]
    assert "executions_checked" not in runs[R_SFN]  # matched
    # the machines go to the page as contract keys: it names them with machineLabel, in a plain note (no caution mark)
    rec = app.step("reconstruction")
    assert rec["limits"] == [] and rec["executions_more"] == {
        "newest": 100,
        "machines": ["nurec-stage-state-machine-arn"],
    }
    assert app.run("nurec", R_DONE)["info"]["executions_checked"]["newest"] == 100
    sfn.list_executions = real  # one page only: nothing to say
    assert "executions_checked" not in {r["run_id"]: r for r in ui.App(fake).runs("nurec")}[R_DONE]
    assert ui.App(fake).step("reconstruction")["executions_more"] is None


def test_a_running_run_past_its_stage_limit_is_flagged(fake, tmp_path, monkeypatch):
    now = dt.datetime.now(dt.timezone.utc)
    fake.others["stepfunctions"].executions[NUREC_SM] = [
        nurec_execution(ru("old"), "RUNNING", now - dt.timedelta(hours=12)),
        nurec_execution(ru("new"), "RUNNING", now - dt.timedelta(minutes=5)),
    ]
    fake.s3["gpu"].objects.update(
        {run_key("nurec", ru("old"), "nurec.log"): b"x", run_key("nurec", ru("new"), "nurec.log"): b"x"}
    )

    class LaunchedEC2(FakeEC2):  # a direct EC2 run: its time runs from the instance launch, not the last log upload
        def describe_instances(self, Filters):
            ids = ["i-0abcdef1"] if Filters[0]["Name"] == "tag:RunId" else Filters[0]["Values"]  # R_DIRECT's instance
            return {
                "Reservations": [
                    {
                        "Instances": [
                            {
                                "InstanceId": i,
                                "State": {"Name": "running"},
                                "LaunchTime": now - dt.timedelta(hours=11, minutes=30),
                                "Tags": [{"Key": "RunId", "Value": R_DIRECT}],
                            }
                            for i in ids
                        ]
                    }
                ]
            }

    fake.others["ec2"] = LaunchedEC2()
    app = ui.App(fake)
    runs = {r["run_id"]: r for r in app.runs("nurec")}
    limit = ui.stages.max_wait_min("nurec")
    assert ui.folder_limits(ui.stage_limits())["nurec"] == limit == 690  # with the quality phase
    old, new, direct = runs[ru("old")], runs[ru("new")], runs[R_DIRECT]
    assert old["overdue"] is True and old["limit_min"] == limit and old["running_s"] >= 12 * 3600 - 60
    assert new["overdue"] is False and new["running_s"] < 600
    # a run past its limit (it may be stuck and bills) carries its stop plan to Running now; one on time does not
    assert old["cancel_cmd"].split()[1:4] == ["runs", "cancel", f"nurec/{ru('old')}"] and "cancel_cmd" not in new
    # and its log when it is in S3, as on the station's rows (Open log under its time)
    rows = [dict(r) for r in (old, new, direct)]
    app.add_logs(rows)
    assert [r.get("log_key") for r in rows] == [
        run_key("nurec", ru("old"), "nurec.log"),
        None,
        run_key("nurec", R_DIRECT, "nurec.log"),
    ]
    assert direct["overdue"] is True and direct["instance_launched"]
    assert "limit_min" not in runs[R_DONE]  # finished
    assert app.step("reconstruction")["counts"]["overdue"] == 2
    # the execution page says it too (the run's own row of the stage list)
    arn = nurec_execution(ru("old"), "RUNNING", now)["executionArn"]
    assert app.execution(arn)["run"] == {
        "b": "gpu",
        "dir": "nurec",
        "id": ru("old"),
        "overdue": True,
        "limit_min": limit,
    }
    assert app.execution(arn.replace(ru("old"), ru("new")))["run"]["overdue"] is False
    # the stage machines' limits: every stage's longest wait (HyperPod adds its queue wait, as stage_timeout does)
    folders = ui.folder_limits(ui.stage_limits())
    assert folders["alpagym"] == ui.stages.max_wait_min("alpagym") + ui.stages.HYPERPOD_QUEUE_MIN
    assert folders["transfer"] == max(ui.stages.max_wait_min(s) for s in ("transfer", "transfer-mv"))
    assert "alpamayo1" not in folders and "anonymise" not in folders  # no stages.py stage writes them
    # the limit follows the deployment's guard ([stages.nurec] guard_min of pai.toml): 12 h is not past it then
    toml = tmp_path / "pai.toml"
    toml.write_text("[stages.nurec]\nguard_min = 900\n")
    monkeypatch.setenv("PAI_CONFIG", str(toml))
    assert ui.stage_limits()["nurec"] == ui.stages.max_wait_min("nurec", ui.stages.guards({"nurecGuardMin": 900}))
    runs = {r["run_id"]: r for r in ui.App(fake).runs("nurec")}
    assert runs[ru("old")]["overdue"] is False and runs[ru("old")]["limit_min"] == ui.stage_limits()["nurec"]


def test_failed_executions_that_wrote_no_folder_are_listed(fake):
    fake.others["stepfunctions"].executions[NUREC_SM] += [
        nurec_execution(
            "pai-nurec-20261030T120000Z-gone01", "FAILED", T0 + dt.timedelta(hours=3), T0 + dt.timedelta(hours=4)
        ),
        nurec_execution("pai-nurec-20261030T110000Z-gone02", "TIMED_OUT", T0 + dt.timedelta(hours=2)),
        nurec_execution("pai-nurec-20261030T100500Z-ok0003", "SUCCEEDED", T0 + dt.timedelta(hours=1)),
    ]
    fake.ssm.params["/pai-auto/orchestration/loop-state-machine-arn"] = (
        f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-loop"
    )
    fake.others["stepfunctions"].executions[f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-loop"] = [
        {
            "name": "pai-loop-1",
            "status": "ABORTED",
            "startDate": T0,
            "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-loop:pai-loop-1",
        }
    ]
    app = ui.App(fake)
    rec = app.step("reconstruction")
    assert [(x["name"], x["status"]) for x in rec["folderless"]] == [
        ("pai-nurec-20261030T120000Z-gone01", "FAILED"),
        ("pai-nurec-20261030T110000Z-gone02", "TIMED_OUT"),
        ("pai-loop-1", "ABORTED"),
    ]  # newest first; the succeeded one and the running one (it has a folder) are not
    assert (
        rec["state"] == "failed" and rec["latest"]["kind"] == "execution" and rec["latest"]["name"].endswith("gone01")
    )
    assert "folderless" not in app.step("validation")  # the loop's executions count once, in its first folder
    strip = {s["id"]: s for s in app.pipeline()["steps"]}["reconstruction"]
    assert strip["folderless_count"] == 3 and "folderless" not in strip


def test_a_cut_folder_list_claims_no_execution_wrote_no_folder(fake):
    # past MAX_RUNS the listing keeps the newest days, so a failed execution with no listed folder may simply have its
    # folder beyond the cut: it is not reported as one that never wrote a folder
    fake.others["stepfunctions"].executions[NUREC_SM] += [
        nurec_execution(
            "pai-nurec-20261030T120000Z-gone01", "FAILED", T0 + dt.timedelta(hours=3), T0 + dt.timedelta(hours=4)
        )
    ]
    fake.s3["gpu"] = PagedS3(
        {
            **fake.s3["gpu"].objects,
            **{run_key("nurec", ulid_run(2000 + n), "nurec.log"): b"x" for n in range(ui.MAX_RUNS + 1)},
        }
    )
    app = ui.App(fake)
    assert app.runs_truncated("nurec")
    assert app.folderless("nurec", app.runs("nurec")) == []
    assert "folderless" not in app.step("reconstruction")


def test_runs_of_a_loop_or_a_map_are_not_held_to_their_stage_limit(fake):
    now = dt.datetime.now(dt.timezone.utc)
    at = lambda hours: (now - dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    loop = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-loop"
    batch = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-transfer"
    fake.ssm.params["/pai-auto/orchestration/loop-state-machine-arn"] = loop
    fake.ssm.params["/pai-auto/orchestration/transfer-state-machine-arn"] = batch
    # the run IDs are made just before each execution starts (a pipeline allocates them before its start)
    made = lambda hours, n: ui.layout.new_run_id(
        ms=int((now - dt.timedelta(hours=hours)).timestamp() * 1000) - 1000, rnd=n
    )  # noqa: E731
    n_run, s_run, t0, t1 = made(5, 31), made(5, 32), made(30, 33), made(30, 34)

    def running(sm, name, hours, inp):
        return {
            "name": name,
            "status": "RUNNING",
            "startDate": now - dt.timedelta(hours=hours),
            "input": json.dumps(inp),
            "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:{sm.rsplit(':', 1)[1]}:{name}",
        }

    fake.others["stepfunctions"].executions[loop] = [
        running(loop, f"loop-{ulid_run(35)}", 5, {"run_ids": {"nurec": n_run, "alpasim": s_run}})
    ]
    fake.others["stepfunctions"].executions[batch] = [
        running(
            batch,
            f"transfer-{ulid_run(36)}",
            30,
            {
                "jobs": [
                    {"clips": "s3://gpu-bucket/clips/d1/a.mp4", "run_id": t0},
                    {"clips": "s3://gpu-bucket/clips/d1/b.mp4", "run_id": t1},
                ]
            },
        )
    ]
    fake.s3["gpu"].objects.update(
        {
            # the loop's NuRec finished after 4.5 h; its AlpaSim started since and has only a log (no run.json while it runs)
            run_key("nurec", n_run, "run.json"): json.dumps(
                {"stage": "nurec", "status": "SUCCEEDED", "started": at(5), "duration_s": 16200}
            ).encode(),
            run_key("alpasim", s_run, "alpasim.log"): b"x",
            # a Map item that finished while the Map runs on (30 h, past one transfer's limit), and one still running
            run_key("transfer", t0, "run.json"): json.dumps(
                {"stage": "transfer", "status": "SUCCEEDED", "started": at(29), "finished": at(28), "duration_s": 3600}
            ).encode(),
            run_key("transfer", t1, "transfer.log"): b"x",
        }
    )
    app = ui.App(fake)
    sim = {r["run_id"]: r for r in app.runs("alpasim")}[s_run]
    assert sim["status"] == "RUNNING" and sim["execution_parent"] is True and "overdue" not in sim
    nurec = {r["run_id"]: r for r in app.runs("nurec")}[n_run]
    assert (
        nurec["status"] == "RUNNING" and "overdue" not in nurec
    )  # the loop runs on, but its run.json says it finished
    items = {r["run_id"]: r for r in app.runs("transfer")}
    for rid_ in (t0, t1):
        item = items[rid_]
        assert item["execution_parent"] is True and "overdue" not in item and "limit_min" not in item
    assert app.step("validation")["counts"]["overdue"] == 0 and app.step("augmentation")["counts"]["overdue"] == 0
    # a stage execution of the same AlpaSim folder name is the run's own, and its clock counts: half an hour past the
    # stage's limit (the longest guard of any AlpaSim run, the world-model renderer's included)
    late = (ui.stages.max_wait_min("alpasim") + 30) / 60
    own_id = made(late, 37)
    fake.others["stepfunctions"].executions[
        f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-stage-alpasim"
    ] = [running("x:pai-auto-stage-alpasim", own_id, late, {})]
    fake.ssm.params["/pai-auto/orchestration/alpasim-stage-state-machine-arn"] = (
        f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-stage-alpasim"
    )
    fake.s3["gpu"].objects[run_key("alpasim", own_id, "alpasim.log")] = b"x"
    own = {r["run_id"]: r for r in ui.App(fake).runs("alpasim")}[own_id]
    assert own["overdue"] is True and "execution_parent" not in own


# --- relaunch with the run's inputs -------------------------------------------------------------------------------
ALPASIM_DOC = {
    "stage": "alpasim",
    "run_id": "s2",
    "status": "FAILED",
    "params": {
        "driver": "alpamayo1_5",
        "topology": "1gpu",
        "harmonizer": "0",
        "traffic": "replay",
        "start_offset_us": "1500000",
        "scene_has_map": "0",
    },
    "inputs": [
        {"uri": f"s3://gpu-bucket/{P_DONE}output/a/artifacts/last.usdz", "name": "scene_usdz"},
        {"uri": f"s3://gpu-bucket/{P_GYM}driver/", "name": "alpagym_driver"},
        {"uri": "s3://gpu-bucket/datasets/maps/a.xodr", "name": "scene_map"},
    ],
}


def test_relaunch_fills_the_recorded_inputs_with_keys_the_stage_takes(fake):
    rl = ui.relaunch("alpasim", ALPASIM_DOC)
    # traffic=replay is the runner's default: not filled, so the relaunch also passes on the Batch backend, whose env has
    # no TRAFFIC (stages.BATCH_ENV); the run is the same
    assert rl == {
        "stage": "alpasim",
        "params": {
            "DRIVER": "alpamayo1_5",
            "HARMONIZER": "0",
            "SCENE_USDZ": f"s3://gpu-bucket/{P_DONE}output/a/artifacts/last.usdz",
            "ALPAGYM_RUN": R_GYM,
            "SCENE_MAP": "s3://gpu-bucket/datasets/maps/a.xodr",
            "START_OFFSET_US": "1500000",
        },
        "named": [],
    }
    ui.stages.validate_params("alpasim", rl["params"])  # the Launch page's dry run starts from a valid input
    # AlpaGym's own scene is the parent NuRec run; a NuRec clip comes from its input's name
    gym = ui.relaunch(
        "alpagym",
        {
            "params": {"experiment": "x", "steps": "20", "reward": "progress_safety"},
            "inputs": [
                {"uri": f"s3://gpu-bucket/{run_key('nurec', N1)}output/x/artifacts/last.usdz", "name": "scene_usdz"},
                {"uri": "hf://nvidia/Alpamayo-1.5-10B", "name": "initial_weights"},
            ],
        },
    )
    assert gym["params"] == {"EXPERIMENT": "x", "STEPS": "20", "NUREC_RUN": N1}
    clip = "01234567-89ab-cdef-0123-456789abcdef"
    over, aux = "logger=dummy;x.initialization=random", {"uri": "s3://gpu-bucket/datasets/aux/a/", "name": "aux"}
    recipe = {"depth": "supplied", "init": "random", "nre_overrides": over}
    nurec = ui.relaunch(
        "nurec",
        {
            "params": {"epochs": "default", "cameras": "camera_front_wide_120fov", "lidar": "none", **recipe},
            "inputs": [{"uri": f"hf://datasets/nvidia/x/clips/{clip}/", "name": f"clip:{clip}"}, aux],
        },
    )
    assert nurec["params"] == {
        "CAMERAS": "camera_front_wide_120fov",
        "LIDAR": "none",
        "CLIP_ID": clip,
    }  # EPOCHS=default: not a value; depth and init are facts the runner derives
    ui.stages.validate_params("nurec", nurec["params"])
    # the overrides (free-form) and the given aux data are named, not filled; aux data that the runner reused by
    # its aux identity is left out (the relaunch finds it again; AUX_S3 would make its depth supplied)
    assert [(n["key"], n["value"]) for n in nurec["named"]] == [("NRE_OVERRIDES", over), ("AUX_S3", aux["uri"])]
    reused = ui.relaunch("nurec", {"params": {"cameras": "c", "aux_reused_from": N1}, "inputs": [aux]})
    assert reused == {"stage": "nurec", "params": {"CAMERAS": "c"}, "named": []}
    # values that are not one KEY=VALUE line, or not in the key's format, are never filled
    bad = ui.relaunch(
        "alpasim",
        {
            "params": {"driver": "x\nWIZ_EXTRA=evil", "suite": "a b"},
            "inputs": [{"uri": "s3://b/runs/alpagym/../driver/", "name": "alpagym_driver"}],
        },
    )
    assert bad["params"] == {}
    assert (
        ui.relaunch("transfer", {"params": {"multiview_checkpoint": "nvidia/x", "presets": "a"}})["stage"]
        == "transfer-mv"
    )
    assert ui.relaunch("alpasim", None) == {"stage": "alpasim", "params": {}, "named": []}  # no run.json yet
    assert ui.relaunch("scratch", ALPASIM_DOC) is None and ui.relaunch("alpamayo1", {}) is None
    # every mapped input lands on a key the stage's allowlist has (Step Functions and Direct EC2 take the same keys:
    # stages.OPERATOR_ONLY_ENV is empty); a free-form key is never filled, only named: a run.json with every mapped
    # input proves it
    assert ui.stages.OPERATOR_ONLY_ENV == {}
    for stage, names in ui.RELAUNCH_INPUTS.items():
        for key, _ in names.values():
            assert key in ui.stages.STAGES[stage]["env"], (stage, key)
        doc = {
            "params": {"mode": ui.stages.STAGES[stage].get("fixed_env", {}).get("MODE", "")},
            "inputs": [{"uri": "s3://gpu-bucket/datasets/x/a.xosc", "name": n} for n in names],
        }
        rl = ui.relaunch(ui.stages.runs_dir(stage), doc) if stage != "transfer-mv" else None
        if rl:
            assert not set(rl["params"]) & set(ui.RELAUNCH_FREE_FORM), (stage, rl)
    s2 = ulid_run(21)
    failed = {**ALPASIM_DOC, "params": {**ALPASIM_DOC["params"], "wiz_extra": "x=1"}}
    fake.s3["gpu"].objects[run_key("alpasim", s2, "run.json")] = json.dumps(failed).encode()
    rl = ui.App(fake).run("alpasim", s2)["relaunch"]
    assert rl["params"]["ALPAGYM_RUN"] == R_GYM
    # a failed run's fix step runs it again: a plan line to copy (no --yes) with the launch keys, never a free-form key
    assert " launch alpasim " in rl["cmd"] and "--driver alpamayo1_5" in rl["cmd"] and "--yes" not in rl["cmd"]
    assert [n["key"] for n in rl["named"]] == ["WIZ_EXTRA"] and "x=1" not in rl["cmd"]
    assert ui.App(fake).run("anonymise", R_ANON, "restricted")["relaunch"] is None


def test_a_transfer_run_with_a_preset_file_offers_no_relaunch_and_says_why(fake):
    """A relaunch line sends a preset name as a deployed preset only: a run that took a preset file of its own (run.json
    preset_source <name>=preset-file, PRESET_FILES in its request, or a preset_source that is not text) gets no
    relaunch, and its page says how to run it again, also when it succeeded (the head's short line, no_relaunch_say); a
    run of deployed presets keeps its relaunch."""
    deployed = {"params": {"presets": "real2real_snow", "preset_source": "real2real_snow=deployed"}}
    assert ui.relaunch("transfer", deployed)["stage"] == "transfer"
    own = {"params": {"presets": "real2real_snow,mine", "preset_source": "real2real_snow=deployed,mine=preset-file"}}
    for doc in (
        own,
        {"params": {"presets": "mine"}, "request": {"params": {"PRESET_FILES": "mine=" + "a" * 64}}},
        {"params": {"preset_source": ["mine=preset-file"]}},
    ):
        assert ui.relaunch("transfer", doc) is None, doc
    for n, status in ((23, "FAILED"), (24, "SUCCEEDED")):
        rid = ulid_run(n)
        run = {"stage": "transfer", "run_id": rid, "status": status, **own}
        fake.s3["gpu"].objects[run_key("transfer", rid, "run.json")] = json.dumps(run).encode()
        page = ui.App(fake).run("transfer", rid)
        assert page["relaunch"] is None and page["no_relaunch"] == ui.PRESET_FILE_SAY, status
        assert page["no_relaunch_say"] == ui.PRESET_FILE_HEAD, status


def lost_record(fake, stage: str, rid: str) -> None:
    """A claimed run's status record (running, attempt 1) whose deadline passed (the ID's time plus 60 min), with no
    run.json: Lost, unless its compute still runs."""
    rc = repo.run_catalog()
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
    at = {"started_at": "2026-10-30T08:05:00Z", "attempt_started_at": "2026-10-30T08:05:00Z"}
    fake.s3["lake"].objects[layout.status_key(stage, rid)] = json.dumps(
        {**rc.status_new(reg), "status": "running", "attempt": 1, **at, "updated_at": at["started_at"]}
    ).encode()


def test_a_run_without_run_json_has_no_line_that_runs_it_again(fake):
    # a failed run's fix runs it again with what its run.json recorded. Without run.json (a lost run, an end before the
    # runner wrote it) the line would launch the stage defaults (another scene or input, billed): there is none, also
    # with a saved state, and a lost run offers only its cancel
    rid = ulid_run(243)
    lost_record(fake, "nurec", rid)
    fake.s3["gpu"].objects[run_key("nurec", rid, "resume/state.json")] = b'{"phase": "train"}'
    page = ui.App(fake).run("nurec", rid)
    assert page["info"]["status"] == "LOST" and page["relaunch"]["stage"] == "nurec"
    assert not {"cmd", "resume_cmd"} & set(page["relaunch"]) and list(page["stop_cmds"]) == ["cancel"]


def test_a_failed_loop_whose_input_holds_criteria_offers_no_line_without_them(fake, monkeypatch):
    """A loop started with --criteria (or --search-run) from the operator's files: the page cannot pass those on, so it
    offers no "the same input" line (it would start the GPU stages with no Verdict) and says why."""
    from pipeline_cli.lib.sfn import IMPROVE_MACHINE

    inp = {"clip_id": "clip-1", "criteria": {"min_score": 0.5}, "run_ids": {}, "label": "x"}
    monkeypatch.setattr(
        ui.Reader,
        "execution",
        lambda self, arn: {"machine": IMPROVE_MACHINE, "status": "FAILED", "input": json.dumps(inp), "error": ""},
    )
    monkeypatch.setattr(ui.App, "_execution_runs", lambda self, key, x: {})
    x = ui.App(fake).execution(f"arn:aws:states:us-east-2:{ACCOUNT}:execution:loop:e1")
    assert "again" not in x and "criteria" in x["again_note"] and "--criteria" in x["again_note"]


def test_a_live_instance_beats_lost(fake):
    # a direct EC2 launch that waited for capacity can pass its record's deadline while its instance runs: the run is
    # running and overdue (past its deadline), with its stop; only without a live instance is it Lost
    rid = ulid_run(244)
    lost_record(fake, "nurec", rid)
    late = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=10)  # well inside the stage's time limit
    fake.others["ec2"] = FakeEC2(
        tagged={rid: [{"InstanceId": "i-0aaaaaa4", "State": {"Name": "running"}, "LaunchTime": late}]}
    )
    page = ui.App(fake).run("nurec", rid)
    assert (page["info"]["status"], page["info"]["past_deadline"], page["info"]["overdue"]) == ("RUNNING", True, True)
    assert list(page["stop_cmds"]) == ["cancel"] and "cmd" not in page["relaunch"]
    fake.others["ec2"] = FakeEC2()
    assert ui.App(fake).run("nurec", rid)["info"]["status"] == "LOST"


def test_a_run_page_names_its_instance_and_the_prompt_that_its_launch_set(fake):
    # The run facts say what the run's instance is (type, market, zone of its newest launch) beside its state, and the
    # prompt that the launch set (PROMPT_TEXT: a free text, never an Input row), from the execution while it runs
    rid = ulid_run(245)
    lost_record(fake, "nurec", rid)
    now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
    fake.others["ec2"] = FakeEC2(
        tagged={
            rid: [
                {
                    "InstanceId": "i-0aaaaaa5",
                    "State": {"Name": "running"},
                    "LaunchTime": now,
                    "InstanceType": "g6e.2xlarge",
                    "InstanceLifecycle": "spot",
                    "Placement": {"AvailabilityZone": "us-east-2b"},
                }
            ]
        }
    )
    info = ui.App(fake).run("nurec", rid)["info"]
    assert (info["instance_type"], info["instance_market"], info["instance_zone"]) == (
        "g6e.2xlarge",
        "spot",
        "us-east-2b",
    )
    prompt = "A rainy street at dusk"
    running = {"input": json.dumps({"params": {"PROMPT_TEXT": prompt, "PRESET": "real2real_rain"}})}
    assert ui.launch_prompt({}, running) == prompt
    # run.json's record wins; a blank one is no prompt
    assert ui.launch_prompt({"params": {"prompt_text": "From the record"}}, running) == "From the record"
    assert ui.launch_prompt({"params": {"prompt_text": " "}}, None) is None


def _recorded_params(runner: str) -> set[str]:
    """The run.json params a runner records: `run_record param <name>`, its `for v in …; run_record param "${v,,}"` loops
    (`[ -n … ] &&` or `[ -z … ] ||`), and those of the helper scripts it sources (`source /opt/<name>.sh`, copied from
    scripts/: run_alpasim.sh records openscenario_tracks through scripts/openscenario.sh)."""
    text = (ROOT / "scripts" / runner).read_text()
    for helper in sorted(set(re.findall(r"source /opt/([a-z_]+\.sh)\b", text))):
        if (ROOT / "scripts" / helper).is_file():
            text += (ROOT / "scripts" / helper).read_text()
    names = set(re.findall(r"run_record param ([a-z][a-z0-9_]*) ", text))
    for group in re.findall(
        r'for v in ([A-Z0-9_ ]+); do \[ -(?:n "\$\{!v:-\}" \] &&|z "\$\{!v:-\}" \] \|\|) '
        r'run_record param "\$\{v,,\}"',
        text,
    ):
        names |= {v.lower() for v in group.split()}
    return names


def test_relaunch_maps_only_the_param_names_the_runners_record():
    assert set(ui.RELAUNCH_PARAMS) == set(ui.stages.STAGES)
    for stage, table in ui.RELAUNCH_PARAMS.items():
        spec = ui.stages.STAGES[stage]
        recorded = _recorded_params(spec["runner"])
        assert recorded, spec["runner"]
        # every name the table maps is one its runner records, onto a key the stage takes
        assert set(table) <= recorded, (stage, set(table) - recorded)
        for name, key in table.items():
            assert key in spec["env"], (stage, name, key)
        # a run.json with every name the runner records fills only keys the table maps (never by upper-casing). One folder
        # can hold several stages: transfer-mv records multiview_checkpoint, and the three runs/cosmos3/ stages record
        # their fixed MODE as params.mode, which is how the relaunch picks the stage
        names = recorded - ({"multiview_checkpoint"} if stage == "transfer" else set())
        mode = spec.get("fixed_env", {}).get("MODE")
        doc = {
            "params": {n: "1" for n in names}
            | ({"multiview_checkpoint": "x"} if stage == "transfer-mv" else {})
            | ({"mode": mode} if mode else {})
        }
        rl = ui.relaunch(ui.stages.runs_dir(stage), doc)
        assert rl["stage"] == stage
        assert set(rl["params"]) | {n["key"] for n in rl["named"]} <= set(table.values()) | {"CAPTION"}, stage
        # a free-form key (WIZ_EXTRA: raw Hydra overrides; run.json can be written by the run's containers) is
        # named in a `#` line, never filled
        assert not set(rl["params"]) & set(ui.RELAUNCH_FREE_FORM), (stage, rl["params"])
        if "wiz_extra" in table:
            assert "WIZ_EXTRA" in {n["key"] for n in rl["named"]}, stage
    # recorded facts and outputs are not inputs: the trained weights' hash is not the input checkpoint's pin
    assert "checkpoint_sha256" in _recorded_params("run_autolabel_train.sh")
    for fact in (
        "checkpoint_sha256",
        "quality_gate_status",
        "guardrails",
        "ncore_sdk",
        "data_licence",
        "scene_has_map",
        "multiview_checkpoint",
        "topology",
        "dcgm_exporter",
        "scene_edit_patch_sha256",
        "map_entries",
        "guardrail_coverage",
        "eval_settings",
        "export_options",
        "mode",
        # a world-model run's set-up and the IMDS drop: what the runner chose, never a launch key
        "container_imds",
        "driver_preset",
        "renderer_seed",
        "renderer_pipeline_config",
        "renderer_prompt",
        "renderer_prompt_sha256",
        "guardrail",
        "nvidia_driver",
        # a NuRec run's start, which the runner derives from AUX_ARGS, AUX_S3 and NRE_OVERRIDES
        "depth",
        "init",
        # an AlpaGym run's step count from its composed config: a relaunch or a resume sends only the requested STEPS
        "config_steps",
    ):
        assert all(fact not in t for t in ui.RELAUNCH_PARAMS.values()), fact
    # renderer is AlpaSim's RENDERER choice (nurec | recorded) and a recorded fact of AlpaGym (run_alpagym.sh writes
    # renderer nurec): it maps on AlpaSim only
    assert ui.RELAUNCH_PARAMS["alpasim"]["renderer"] == "RENDERER" and "renderer" not in ui.RELAUNCH_PARAMS["alpagym"]
    assert "run_record param renderer nurec" in (ROOT / "scripts/run_alpagym.sh").read_text()
    # the free-form keys are named, never filled
    assert set(ui.RELAUNCH_FREE_FORM) == {
        "NRE_OVERRIDES",
        "AUX_ARGS",
        "NRE_CONFIG",
        "CURATE_ARGS",
        "CURATOR_REF",
        "WIZ_EXTRA",
    }


def test_the_relaunch_defaults_are_the_runners_defaults():
    # a value equal to the runner's default is left out of a relaunch (so it passes on backends that do not take the key);
    # if the runner's default changes (for example TRAFFIC, replay by default), the table must follow, or a
    # relaunch of a replay run silently becomes a run with the new default
    for stage, defaults in ui.RELAUNCH_DEFAULTS.items():
        runner = (ROOT / "scripts" / ui.stages.STAGES[stage]["runner"]).read_text()
        for key, value in defaults.items():
            m = re.search(rf'^\s*{key}="\$\{{{key}:-([^}}]*)\}}"', runner, re.M)
            assert m, (stage, key)
            assert m.group(1) == value, (stage, key, m.group(1))


def test_relaunch_fills_a_checkpoint_only_with_its_recorded_pin():
    ck = "s3://gpu-bucket/runs/autolabel-train/t1/checkpoint.pth"
    sha = "b" * 64
    doc = {
        "params": {"epochs": "20", "batch_size": "4", "checkpoint_sha256": "a" * 64},  # "a…": the output's hash
        "inputs": [
            {"uri": ck, "name": "initial_checkpoint"},
            {"uri": "s3://gpu-bucket/datasets/ncore/x/", "name": "ncore"},
        ],
        "models": [{"name": "centerpoint:checkpoint.pth", "revision": f"sha256:{sha}", "source": "s3"}],
    }
    rl = ui.relaunch("autolabel-train", doc)
    assert rl == {
        "stage": "autolabel-train",
        "named": [],
        "params": {
            "EPOCHS": "20",
            "BATCH_SIZE": "4",
            "CHECKPOINT_S3": ck,
            "CHECKPOINT_SHA256": sha,
            "DATASET_S3": "s3://gpu-bucket/datasets/ncore/x/",
        },
    }
    ui.stages.validate_params("autolabel-train", rl["params"])
    # without a recorded pin the checkpoint is named, not filled (the runner's default and its .sha256 apply)
    unpinned = ui.relaunch(
        "autolabel",
        {
            "inputs": [{"uri": ck, "name": "checkpoint"}],
            "models": [{"name": "centerpoint:checkpoint.pth", "revision": "", "source": "s3"}],
        },
    )
    assert unpinned["params"] == {}
    assert unpinned["named"] == [
        {"key": "CHECKPOINT_S3", "value": ck, "why": "no sha256 pin is recorded for it, so it is not filled in"}
    ]
    other = ui.relaunch(
        "autolabel",
        {
            "inputs": [{"uri": ck, "name": "checkpoint"}],
            "models": [{"name": "centerpoint:other.pth", "revision": f"sha256:{sha}", "source": "s3"}],
        },
    )
    assert "CHECKPOINT_SHA256" not in other["params"] and "CHECKPOINT_S3" not in other["params"]
    # the environment API keeps its reward terms file with that file's recorded pin, and its map
    reward, mp = "s3://gpu-bucket/datasets/reward.yaml", "s3://gpu-bucket/datasets/maps/a.xodr"
    env = ui.relaunch(
        "alpasim-env",
        {
            "params": {"nurec_runs": N1, "idle_minutes": "30"},
            "inputs": [
                {"uri": reward, "name": "reward_file", "sha256": sha},
                {"uri": mp, "name": "scene_map", "sha256": "c" * 64},
            ],
        },
    )
    assert env["params"] == {
        "NUREC_RUNS": N1,
        "IDLE_MINUTES": "30",
        "REWARD_FILE": reward,
        "REWARD_FILE_SHA256": sha,
        "SCENE_MAP": mp,
    }
    ui.stages.validate_for("alpasim-env", "ec2", env["params"])


def test_runs_cosmos3_pick_their_stage_from_the_recorded_mode():
    # cosmos3, cosmos3-wsm and cosmos3-auto write runs/cosmos3/ with one runner; run.json's mode names the stage
    clip = "01234567-89ab-cdef-0123-456789abcdef"
    wsm = ui.relaunch(
        "cosmos3",
        {
            "params": {
                "mode": "wsm",
                "clip_id": clip,
                "ncore_start_s": "2",
                "views": "front_wide",
                "wsm_v3": "1",
                "map_align_max_m": "0.5",
            }
        },
    )
    assert wsm == {
        "stage": "cosmos3-wsm",
        "named": [],
        "params": {"CLIP_ID": clip, "NCORE_START_S": "2", "MV_VIEWS": "front_wide", "WSM_V3": "1"},
    }
    ui.stages.validate_params("cosmos3-wsm", wsm["params"])
    auto = ui.relaunch(
        "cosmos3",
        {
            "params": {
                "mode": "auto",
                "wsm_run": "01mcc5rm0000000000000000fm",
                "clip_id": clip,
                "views": "front_wide",
                "presets": "night_rain",
                "lidar_out": "1",
                "offload_guardrail": "0",
                "seed": "7",
            },
            "inputs": [
                {"uri": "s3://gpu-bucket/runs/cosmos3/01mcc5rm0000000000000000fm/controls/", "name": "wsm-controls"},
                {"uri": "s3://gpu-bucket/datasets/captions/set1/", "name": "captions"},
            ],
        },
    )
    assert auto["stage"] == "cosmos3-auto" and auto["params"] == {
        "WSM_RUN": "01mcc5rm0000000000000000fm",
        "PRESET": "night_rain",
        "LIDAR_OUT": "1",
        "OFFLOAD_GUARDRAIL": "0",
        "SEED": "7",
        "CAPTIONS_S3": "s3://gpu-bucket/datasets/captions/set1/",
    }
    ui.stages.validate_params("cosmos3-auto", auto["params"])  # clip_id and views come from WSM_RUN: not keys
    pred = ui.relaunch(
        "cosmos3",
        {
            "params": {
                "mode": "predict",
                "presets": "cut_in",
                "context_end_s": "5",
                "ncore_camera": "camera_front_wide_120fov",
                "quality_gate": "1",
            },
            "inputs": [{"uri": "s3://gpu-bucket/datasets/ncore/c1/", "name": "ncore"}],
        },
    )
    assert pred["stage"] == "cosmos3" and pred["params"] == {
        "PRESET": "cut_in",
        "CONTEXT_END_S": "5",
        "NCORE_CAMERA": "camera_front_wide_120fov",
        "QUALITY_GATE": "1",
        "NCORE_S3": "s3://gpu-bucket/datasets/ncore/c1/",
    }
    ui.stages.validate_params("cosmos3", pred["params"])
    # a CLIPS run records its clips as clip:<id> mp4s: they are not CLIP_IDs
    clips = ui.relaunch(
        "cosmos3",
        {
            "params": {"mode": "predict", "presets": "cut_in"},
            "inputs": [{"uri": "s3://gpu-bucket/clips/d1/a.mp4", "name": "clip:d1_a"}],
        },
    )
    assert clips["params"] == {"PRESET": "cut_in"}
    # no run.json yet, or a mode no stage has: no button rather than the wrong stage
    assert ui.relaunch("cosmos3", None) is None and ui.relaunch("cosmos3", {"params": {"mode": "other"}}) is None
    assert ui.run_stage("cosmos3", {"mode": "wsm"}) == "cosmos3-wsm" and ui.run_stage("nurec", {}) == "nurec"


def made_id(minutes_ago: int, n: int) -> str:
    """A run ID of a run that started that many minutes ago (a pipeline or runner allocates it just before its start)."""
    now = dt.datetime.now(dt.timezone.utc)
    return layout.new_run_id(ms=int((now - dt.timedelta(minutes=minutes_ago)).timestamp() * 1000), rnd=n)


def test_a_running_cosmos3_run_is_held_to_its_own_stage_limit(fake):
    now = dt.datetime.now(dt.timezone.utc)
    wsm_sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-stage-cosmos3-wsm"
    fake.ssm.params["/pai-auto/orchestration/cosmos3-wsm-stage-state-machine-arn"] = wsm_sm
    name = made_id(200, 1)
    fake.others["stepfunctions"].executions[wsm_sm] = [
        {
            "name": name,
            "status": "RUNNING",
            "startDate": now - dt.timedelta(minutes=200),
            "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-stage-cosmos3-wsm:{name}",
        }
    ]
    fake.s3["gpu"].objects[run_key("cosmos3", name, "cosmos3.log")] = b"x"
    run = {r["run_id"]: r for r in ui.App(fake).runs("cosmos3")}[name]
    # 200 min: past cosmos3-wsm's 190, not the folder's 435 (cosmos3-auto)
    assert ui.folder_limits(ui.stage_limits())["cosmos3"] == ui.stages.max_wait_min("cosmos3-auto") == 435
    assert run["limit_min"] == ui.stages.max_wait_min("cosmos3-wsm") == 190 and run["overdue"] is True
    steps = {s["id"]: s for s in ui.App(fake).pipeline()["steps"]}
    assert steps["augmentation"]["counts"]["running"] == 1 and steps["augmentation"]["state"] == "running"


def test_a_bench_run_is_held_to_its_script_s_own_billing_guard():
    # no stages.py stage writes a bench folder: a bench run's time limit is its script's own billing guard
    from pipeline_cli.lib import runs as lib_runs

    limits = lib_runs.bench_limits()
    assert set(limits) == set(lib_runs.BENCH_SCRIPTS) and all(m > 2 for m in limits.values())
    assert lib_runs.limit_min("alpamayo1", {}) == limits["alpamayo1"]


def test_alpasim_relaunch_keeps_the_log_replay_requirements_and_names_wiz_extra():
    usdz = f"s3://gpu-bucket/{run_key('nurec', N1)}output/x/artifacts/last.usdz"
    free = "free text, so it is not filled in: check it before you add it"
    doc = {
        "params": {
            "driver": "alpamayo1_5",
            "ego": "logged",
            "renderer": "recorded",
            "traffic": "replay",
            "requirement": "REQ-1,REQ-2",
            "reasoning_overlay": "1",
            "topology": "1gpu",
            "wiz_extra": "runtime.simulation_config.n_rollouts=2",
        },
        "inputs": [{"uri": usdz, "name": "scene_usdz"}],
    }
    rl = ui.relaunch("alpasim", doc)
    assert rl["params"] == {
        "DRIVER": "alpamayo1_5",
        "EGO": "logged",
        "RENDERER": "recorded",
        "REQUIREMENT": "REQ-1,REQ-2",
        "REASONING_OVERLAY": "1",
        "SCENE_USDZ": usdz,
    }
    ui.stages.validate_params("alpasim", rl["params"])  # a log replay with recorded frames, as recorded
    # WIZ_EXTRA is a Step Functions parameter too, but free-form and from a run.json the run's containers can
    # write: named with its value (shown: the value of its # line on Launch; note: its reason there), never filled
    wiz = "runtime.simulation_config.n_rollouts=2"
    assert rl["named"] == [{"key": "WIZ_EXTRA", "value": wiz, "why": free, "note": ui.FREE_FORM_NOTE, "shown": wiz}]
    # an OpenSCENARIO run: the file (the operator's datasets/) and its typed binding are filled on both paths
    osc = {
        "params": {"driver": "alpamayo1_5", "openscenario_tracks": "Cutter:4", "wiz_extra": "runtime.x=1"},
        "inputs": [
            {"uri": usdz, "name": "scene_usdz"},
            {"uri": "s3://gpu-bucket/datasets/scenarios/cut_in.xosc", "name": "openscenario", "sha256": "c" * 64},
        ],
    }
    rl = ui.relaunch("alpasim", osc)
    assert rl["params"] == {
        "DRIVER": "alpamayo1_5",
        "SCENE_USDZ": usdz,
        "OPENSCENARIO_TRACKS": "Cutter:4",
        "OPENSCENARIO": "s3://gpu-bucket/datasets/scenarios/cut_in.xosc",
    }
    ui.stages.validate_params("alpasim", rl["params"])
    assert rl["named"] == [
        {"key": "WIZ_EXTRA", "value": "runtime.x=1", "why": free, "note": ui.FREE_FORM_NOTE, "shown": "runtime.x=1"}
    ]
    # the defaults (closed loop, NuRec frames, replayed traffic) are not filled: the relaunch passes on Batch too
    vavam = ui.relaunch(
        "alpasim",
        {"params": {"driver": "vavam", "ego": "closed", "renderer": "nurec", "traffic": "replay", "harmonizer": "0"}},
    )
    assert vavam["params"] == {"DRIVER": "vavam", "HARMONIZER": "0"}
    ui.stages.validate_for("alpasim", "batch", vavam["params"])
    # --keep-steps: the runner records no param, so the relaunch takes KEEP_STEPS from what the launch asked (the
    # request block); KEEP_STEPS=0 is the default and is not filled
    asked = lambda v: {"params": {"driver": "vavam"}, "request": {"params": {"KEEP_STEPS": v}}}  # noqa: E731
    assert ui.relaunch("alpasim", asked("1"))["params"] == {"DRIVER": "vavam", "KEEP_STEPS": "1"}
    assert ui.relaunch("alpasim", asked("0"))["params"] == {"DRIVER": "vavam"}


def test_autolabel_training_on_a_reviewed_label_set_relaunches_on_that_set():
    sets = "s3://gpu-bucket/datasets/labels/set1/"
    doc = {
        "params": {"epochs": "5"},
        "inputs": [
            {"uri": f"{sets}labels.json", "name": "reviewed-labels", "sha256": "d" * 64},
            {
                "uri": "hf://datasets/nvidia/x/clips/01234567-89ab-cdef-0123-456789abcdef/",
                "name": "train:01234567-89ab-cdef-0123-456789abcdef",
            },
            {"uri": "s3://gpu-bucket/datasets/ncore/own/", "name": "eval:own-seq"},
            {"uri": "s3://gpu-bucket/datasets/models/cp.pth", "name": "initial_checkpoint"},
        ],
        "models": [{"name": "centerpoint:cp.pth", "revision": "sha256:" + "b" * 64, "source": "s3"}],
    }
    rl = ui.relaunch("autolabel-train", doc)
    # the set's own train: / eval: rows are not TRAIN_CLIPS / EVAL_CLIPS (LABELS_S3 does not combine with them)
    assert rl["params"] == {
        "EPOCHS": "5",
        "LABELS_S3": sets,
        "CHECKPOINT_S3": "s3://gpu-bucket/datasets/models/cp.pth",
        "CHECKPOINT_SHA256": "b" * 64,
    }
    ui.stages.validate_params("autolabel-train", rl["params"])
    # explicit clip lists come back as the lists, in their order
    a, b, c = ("01234567-89ab-cdef-0123-45678900000%d" % n for n in (1, 2, 3))
    lists = ui.relaunch(
        "autolabel-train",
        {
            "inputs": [
                {"uri": f"hf://datasets/nvidia/x/clips/{x}/", "name": f"{split}:{x}"}
                for split, x in (("train", a), ("train", b), ("eval", c))
            ]
        },
    )
    assert lists["params"] == {"TRAIN_CLIPS": f"{a} {b}", "EVAL_CLIPS": c}
    ui.stages.validate_params("autolabel-train", lists["params"])


def test_an_alpamayo_export_relaunch_keeps_the_checkpoint_pin_and_the_eval_clips(monkeypatch):
    ck, sha = "s3://gpu-bucket/datasets/alpamayo/ft1/", "e" * 64
    a, b, rev = "01234567-89ab-cdef-0123-456789abcde1", "01234567-89ab-cdef-0123-456789abcde2", "f" * 40
    doc = {
        "params": {"seed": "3", "checkpoint_sha256": sha, "export_precision": "fp16"},
        "inputs": [
            {"uri": ck, "name": "checkpoint", "revision": f"sha256:{sha}", "sha256": sha},
            {"uri": f"hf://datasets/nvidia/x#clip={a}", "name": f"eval:{a}", "revision": rev},
            {"uri": f"hf://datasets/nvidia/x#clip={b}", "name": f"eval:{b}", "revision": rev},
        ],
        "models": [{"name": "alpamayo-r1-finetune:ft1", "revision": f"sha256:{sha}", "source": "s3"}],
    }
    rl = ui.relaunch("alpamayo-export", doc)
    assert rl == {
        "stage": "alpamayo-export",
        "named": [],
        "params": {
            "SEED": "3",
            "ALPAMAYO_CHECKPOINT": ck,
            "ALPAMAYO_CHECKPOINT_SHA256": sha,
            "EVAL_CLIPS": f"{a} {b}",
            "HF_DATASET_REV": rev,
        },
    }
    # The stage refuses every launch while the pin step's licence blockers are open (design D10,
    # stages.ALPAMAYO_EXPORT_BLOCKED / ALPAMAYO_REFERENCE_BLOCKED), so the relaunch's dry run names them; with the
    # blockers cleared the mapped keys still pass every format and pairing check
    if ui.stages.ALPAMAYO_EXPORT_BLOCKED:
        with pytest.raises(ui.stages.InvalidInput, match="waits on the pin step"):
            ui.stages.validate_params("alpamayo-export", rl["params"])
    monkeypatch.setattr(ui.stages, "ALPAMAYO_EXPORT_BLOCKED", "")
    monkeypatch.setattr(ui.stages, "ALPAMAYO_REFERENCE_BLOCKED", "")
    ui.stages.validate_params("alpamayo-export", rl["params"])
    # the pin comes from the input or models[]; never from params.checkpoint_sha256 (a fact of the run); without one the
    # checkpoint is named, not filled
    bare = ui.relaunch(
        "alpamayo-export", {"params": {"checkpoint_sha256": sha}, "inputs": [{"uri": ck, "name": "checkpoint"}]}
    )
    assert bare["params"] == {} and [n["key"] for n in bare["named"]] == ["ALPAMAYO_CHECKPOINT"]
    pinned = ui.relaunch("alpamayo-export", {"inputs": [{"uri": ck, "name": "checkpoint"}], "models": doc["models"]})
    assert pinned["params"] == {"ALPAMAYO_CHECKPOINT": ck, "ALPAMAYO_CHECKPOINT_SHA256": sha}


def test_an_alpamayo_export_on_the_stage_defaults_still_gets_its_relaunch_line(fake, monkeypatch):
    # run_alpamayo_export.sh records every key that it was given once it records checkpoint_source: a run on the
    # Hugging Face checkpoint with no other key maps to no launch key, and its relaunch is the stage's defaults. A run
    # that recorded no checkpoint_source (a failure before the runner wrote it) gets no line
    monkeypatch.setattr(ui.stages, "ALPAMAYO_EXPORT_BLOCKED", "")
    monkeypatch.setattr(ui.stages, "ALPAMAYO_REFERENCE_BLOCKED", "")
    rid, gpu = ru("ax-defaults"), fake.s3["gpu"].objects
    doc = json.loads(run_json("alpamayo-export", rid, status="FAILED"))
    gpu[run_key("alpamayo-export", rid, "run.json")] = json.dumps(
        {**doc, "params": {"checkpoint_source": "hf"}}
    ).encode()
    rl = ui.App(fake).run("alpamayo-export", rid)["relaunch"]
    assert rl["params"] == {} and rl["named"] == [] and rl["cmd"].startswith("pai launch alpamayo-export")
    gpu[run_key("alpamayo-export", rid, "run.json")] = json.dumps({**doc, "params": {}}).encode()
    rl = ui.App(fake).run("alpamayo-export", rid)["relaunch"]
    assert not rl or "cmd" not in rl


def test_a_relaunch_carries_write_plugin_and_a_negative_prompt_override(monkeypatch):
    """The keys the newer runners record: alpamayo-export's write_plugin (WRITE_PLUGIN=1 filled, the default 0 left out)
    and Cosmos 3's negative-prompt input (NEGATIVE_PROMPT_S3, both modes); the filled keys pass the stage's checks, and a
    value outside the key's format is not filled."""
    monkeypatch.setattr(ui.stages, "ALPAMAYO_EXPORT_BLOCKED", "")
    monkeypatch.setattr(ui.stages, "ALPAMAYO_REFERENCE_BLOCKED", "")
    clip, rev = "01234567-89ab-cdef-0123-456789abcde1", "f" * 40
    evals = [{"uri": f"hf://datasets/nvidia/x#clip={clip}", "name": f"eval:{clip}", "revision": rev}]
    rl = ui.relaunch(
        "alpamayo-export", {"params": {"seed": "3", "write_plugin": "1", "alpasim_ref": "a" * 40}, "inputs": evals}
    )
    assert rl["params"] == {"SEED": "3", "WRITE_PLUGIN": "1", "EVAL_CLIPS": clip, "HF_DATASET_REV": rev}
    ui.stages.validate_params("alpamayo-export", rl["params"])
    assert "WRITE_PLUGIN" not in ui.relaunch("alpamayo-export", {"params": {"write_plugin": "0"}})["params"]
    neg = {"uri": "s3://gpu-bucket/datasets/bench/negative.txt", "name": "negative-prompt", "sha256": "c" * 64}
    ncore = {"uri": "s3://gpu-bucket/datasets/ncore/x/", "name": "ncore"}
    rl = ui.relaunch(
        "cosmos3",
        {
            "params": {"mode": "predict", "presets": "cut_in", "negative_prompt_source": "override"},
            "inputs": [ncore, neg],
        },
    )
    assert rl["stage"] == "cosmos3" and rl["params"]["NEGATIVE_PROMPT_S3"] == neg["uri"]
    ui.stages.validate_params("cosmos3", rl["params"])
    rl = ui.relaunch(
        "cosmos3",
        {
            "params": {"mode": "auto", "wsm_run": "01mcc5rm0000000000000000fm"},
            "inputs": [{"uri": "s3://gpu-bucket/datasets/captions/c1/", "name": "captions"}, neg],
        },
    )
    assert rl["stage"] == "cosmos3-auto" and rl["params"]["NEGATIVE_PROMPT_S3"] == neg["uri"]
    ui.stages.validate_params("cosmos3-auto", rl["params"])
    bad = ui.relaunch("cosmos3", {"params": {"mode": "predict"}, "inputs": [{**neg, "uri": neg["uri"][:-4] + ".json"}]})
    assert "NEGATIVE_PROMPT_S3" not in bad["params"]


def test_the_recipe_keys_of_a_nurec_row_are_params_that_its_runner_records():
    # parts.js RECIPE shows each key on every NuRec row ("—" when not recorded): a name that run_nurec.sh never records
    # would read "—" on every run
    parts = (ui.STATIC / "js" / "parts.js").read_text()
    keys = json.loads(re.search(r"^const RECIPE = \{nurec: (\[[^\]]*\])\};$", parts, re.M).group(1))
    recorded = set(re.findall(r"run_record param ([a-z_]+) ", (ROOT / "scripts/run_nurec.sh").read_text()))
    assert keys and set(keys) <= recorded, (keys, recorded)


def test_each_class_of_a_nurec_run_s_start_is_set_by_one_part_of_the_page():
    # a class that two parts of the page set takes the styles of both: the Input cell's clip took the flex row of the
    # Search set panel (set-clip), so the Runs table overflowed. Each class of a NuRec run's start, its How it started
    # and the Input clip is set in one top-level function of one module (a selector that reads it, .start-line, is no
    # set)
    own = (
        "input-clip",
        "start-line",
        "start-fact",
        "start-key",
        "start-value",
        "start-dot",
        "start-facts",
        "params-sub-note",
        "head-start",
    )
    where: dict[str, set] = {}
    for path in sorted((ui.STATIC / "js").glob("*.js")):
        top = None
        for line in path.read_text().splitlines():
            if m := re.match(r"(?:async )?function (\w+)|(?:const|let) (\w+) =", line):
                top = m.group(1) or m.group(2)
            if line.lstrip().startswith("//"):
                continue
            for cls in own:
                if re.search(rf"(?<![\w.-]){re.escape(cls)}(?![\w-])", line):
                    where.setdefault(cls, set()).add((path.name, top))
    assert {cls: len(where.get(cls, ())) for cls in own} == dict.fromkeys(own, 1), where


def test_a_nurec_row_leads_input_with_its_start_and_a_hash_line_never_wraps():
    css = (ui.STATIC / "app.css").read_text()

    def rule(sel):
        m = re.search(rf"(?m)^{re.escape(sel)} \{{([^}}]*)\}}", css)
        assert m, sel
        return dict(re.findall(r"([\w-]+):\s*([^;]+);", m.group(1)))

    # the start line tells the rows apart: larger than the clip line under it, in the value colour (theme tokens only).
    # The clip line is in the label colour: Legend 2 is Legend in a dark Cloudscape, so it would differ by size only
    start, clip = rule("td.input-cell > .start-line"), rule("td.input-cell .input-clip")
    assert int(start["font-size"].removesuffix("px")) > int(clip["font-size"].removesuffix("px"))
    assert start["color"] == "var(--legend)" and clip["color"] == "var(--scale)"
    # under the run ID (a narrow plate, where the table scrolls sideways) one fact a line, with no dot between them
    assert rule(".start-line.narrow-only > .start-fact")["display"] == "block"
    assert rule(".start-line.narrow-only .start-dot")["display"] == "none"
    # a # line in Launch's text stays one line: a wrapped line would go on without its "#"
    assert re.search(r'h\("textarea", \{id: "params", [^}]*wrap: "off"', page_js(ui))
    # what a command leaves out takes the whole row of a Commands row
    assert rule(".sc-row > .cmd-notes")["grid-column"] == "1 / -1"


RUN_LIST_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
// the text from a up to b; whole: a top-level function from its name to its closing brace
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b, js.indexOf(a)));
const whole = (a) => js.slice(js.indexOf(a), js.indexOf("\n}\n", js.indexOf(a)) + 3);
// dom.js h as plain objects; say gives an element's text (a br is a new line; the dot that app.css hides under the
// run ID is left out)
const h = (tag, a, ...kids) => ({tag, cls: (a || {}).class || "", text: (a || {}).text || "", title: (a || {}).title,
  kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== "")});
const say = (x) => (typeof x === "string" ? x : x.tag === "br" ? "\n" : x.cls === "start-dot" ? ""
  : x.text + x.kids.map(say).join(""));
// Input of runsTable: its parameters (a label and a value each), then each run and dataset that the run read
const box = new Function("h", "keys", "mk", "cw", "ps", "ds", "r", "text", "parentEl", "setEl", "breakable", "keyWord", "tokVal",
  "clampBox", cut("    const pairs = keys.length", "    box.firstElementChild.title") + "; return box;")(h,
  [["cameras", "a"], ["lidar", "none"]], "", "", [{run_id: "01mcc5rm0000000000000000fm"}], [{clip: "01234567"}], {run_id: "x"},
  "", (p) => h("span", {text: p.run_id}), (d) => h("span", {text: `PhysicalAI-AV ${d.clip}`}), (s) => s,
  (k) => k[0].toUpperCase() + k.slice(1), (k, v) => v, (t, o) => h("span", {}, o.kids));
const input = say(box);
// a search's Input: its text in the clamp, its conditions whole under it; a search of tags alone has them in the clamp
const searchIn = (mk, cw) => {
  const [b, c] = new Function("h", "keys", "mk", "cw", "ps", "ds", "r", "text", "parentEl", "setEl", "breakable", "keyWord",
    "tokVal", "clampBox", cut("    const pairs = keys.length", "    box.firstElementChild.title") + "; return [box, conds];")(h,
    [], mk, cw, [], [], {run_id: "y"}, "", String, String, (x) => x, String, String, (t, o) => h("span", {}, o.kids));
  return [say(b), c ? say(c) : null];
};
// a NuRec row's start (recipeLine) in Input, and under the run ID (a narrow plate)
const [startKey, startWord] = new Function(cut("const START_KEY = ", "// The sensor lists of a run") +
  "return [startKey, startWord];")();
const recipeLine = new Function("h", "mask", "listJoin", "RECIPE", "IDENTITY", "made", "startKey", "startWord",
  cut("  const has = (r, k)", "  // KEY=VALUE shows the whole value") + "; return recipeLine;")(h, (s) => s,
  (xs) => xs.join(" and "), {nurec: ["depth", "init"]}, {}, () => "", startKey, startWord);
const facts = (cls, params = {cameras: "a"}) => recipeLine({dir: "nurec", params}, cls).kids.filter((k) => k.tag).map(say);
const said = recipeLine({dir: "nurec", params: {depth: "none", init: "lidar_rig_trajectory"}}).kids.filter((k) => k.tag)
  .map((k) => [say(k), k.title]);
// the Step column (stepCol) of a station's own runs and of runs of two steps, and each row's step (a folder by the
// word of its run page)
const stageWord = new Function("cap", cut("const STAGE_WORD = ", "// An identity key") + "return stageWord;")(
  (s) => s[0].toUpperCase() + s.slice(1));
const stepCol = new Function("rows", "machineLabel", "stepOf", "mixed", "stageWord", "jobOf",
  cut("  const stepWord", "  // Input: the runs it read") + "; return [stepCol, rows.map(stepWord)];");
const col = (dirs) => stepCol(dirs.map((dir) => ({dir})), () => "", new Map(), false, stageWord, new Map());
// a box that scrolls sideways (fadeEdge): its classes at the start and at the end
const fadeEdge = new Function(cut("const atEnd", "\n") + "\n" + cut("const SCROLL_SLACK", "\n") + "\n" +
  whole("function fadeEdge") + "return fadeEdge;")();
const marks = (left) => {
  const c = new Set(), w = {scrollWidth: 900, clientWidth: 600, scrollLeft: left, dataset: {}, addEventListener() {},
    classList: {toggle: (k, on) => (on ? c.add(k) : c.delete(k))}};
  return [fadeEdge(w), [...c].sort()];
};
console.log(JSON.stringify({input, search: [searchIn("“cyclist”", "Rig: r1 · Cyclists"), searchIn("", "Weather: rain")],
  inInput: facts(), narrow: facts("cell-sub narrow-only"), said,
  steps: [col(["nurec", "nurec"]), col(["nurec", "nurec-render"]), col(["search", "foo-bar"])],
  fade: [marks(0), marks(300)]}));
"""


RUN_REASON_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b, js.indexOf(a)));
const h = (tag, a, ...kids) => ({tag, title: (a || {}).title || null, text: (a || {}).text || "",
  onclick: (a || {}).onclick, kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== "")});
const say = (x) => (typeof x === "string" ? x : x.text + x.kids.map(say).join(""));
let opened = null;
const reason = new Function("h", "maskErr", "cap", "clamp", "openViewer",
  cut("  const logButton = ", "  // Capitalise the reason") + "; return reason;")(h, (s) => s,
  (s) => s[0].toUpperCase() + s.slice(1), (t) => h("span", {text: t}), (b, key) => { opened = key; });
// the row's words, its title and the key that its button opens
const out = (r) => {
  const x = reason(r), btn = typeof x === "string" ? null : x.kids.find((k) => k.tag === "button");
  opened = null;
  if (btn) btn.onclick();
  return [say(x), x.title, opened];
};
const told = "Incomplete: exit code 1 (see infer.log)";
console.log(JSON.stringify([
  out({failure_phase: told, log_key: "runs/x/run_id=a/infer.log", run_id: "a", bucket: "gpu"}),
  out({failure_phase: told, log_key: "runs/x/run_id=a/autolabel.log", run_id: "a", bucket: "gpu"}),
  out({failure_phase: told, prefix: "runs/x/run_id=a/", run_id: "a", bucket: "gpu"}),
  out({failure_phase: told, run_id: "a"}),
  out({failure_phase: "nurec: train", run_id: "a"})]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_run_list_says_a_failed_run_s_reason_without_its_log_file_name(tmp_path):
    # js/parts.js reason: "(see infer.log)" goes from the row's words (the reason in full is its title) only where the
    # row offers that log: Open the log when the row's log is the one that the reason names, else Open infer.log, the
    # runner's file in the run's folder (run_autolabel.sh uploads infer.log beside run.json); a row without its
    # folder keeps the name
    script = tmp_path / "reason.mjs"
    script.write_text(RUN_REASON_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    full = "Incomplete: exit code 1 (see infer.log)"
    assert json.loads(r.stdout) == [
        ["Incomplete: exit code 1 Open the log", full, "runs/x/run_id=a/infer.log"],
        ["Incomplete: exit code 1 Open infer.log", full, "runs/x/run_id=a/infer.log"],
        ["Incomplete: exit code 1 Open infer.log", full, "runs/x/run_id=a/infer.log"],
        [full, None, None],
        ["Nurec: train", None, None],
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_run_list_starts_no_line_with_a_dot_and_shows_a_step_column_only_for_two_steps(tmp_path):
    # Input: the parameters come first, on a line of their own (3 lines, then Show all: the clamp cuts the IDs of what
    # it read, not the settings), then each run or dataset that a run read starts a line (an ID is one box, so a line
    # could break between it and a "·" after it). A NuRec row's start that the run did not
    # record is one fact in Input and one fact a line under the run ID, so it fits a narrow plate. A station's own runs
    # (one step) have no Step column; a folder without a step of its own reads as its run page names it (search: Clip
    # index). A box that scrolls sideways fades until its end shows. A search's conditions
    # (Rig, Tags) stay whole under its text, outside the clamp that a long query fills
    parts = ui.STATIC / "js" / "parts.js"
    script = tmp_path / "list.mjs"
    script.write_text(RUN_LIST_JS)
    r = subprocess.run(["node", str(script), str(parts)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    lines = got["input"].split("\n")
    assert lines == ["Cameras a\N{NO-BREAK SPACE}· Lidar none", "01mcc5rm0000000000000000fm", "PhysicalAI-AV 01234567"]
    assert got["search"] == [["“cyclist”", "Rig: r1 · Cyclists"], ["Weather: rain", None]]
    assert got["inInput"] == ["start not recorded"]
    assert got["narrow"] == ["camera depth not recorded", "background not recorded"]
    # a recorded start in words, each fact as recorded in its title
    assert got["said"] == [
        ["camera depth off", "depth none"],
        ["background lidar along the rig path", "init lidar_rig_trajectory"],
    ]
    assert got["steps"] == [
        [False, ["NuRec", "NuRec"]],
        [True, ["NuRec", "NuRec render"]],
        [True, ["Clip index", "Foo bar"]],
    ]
    assert got["fade"] == [[True, ["scrolls"]], [True, ["at-end", "scrolls"]]]
    # what a command leaves out is a block of its own in a Commands row
    assert 'copyCmd(x.cmd, {raw: x.where === "workbench", keys: x.keys}), cmdNotes(x.notes)];' in parts.read_text()


def test_how_it_started_says_that_the_runner_derives_its_facts_from_the_launch_keys():
    # each fact names the launch key that set it (START_FROM): the heading and the explanation of Parameters say that
    # the runner derives the facts from the launch keys, never that no launch key sets them
    note = re.search(r'class: "params-sub-note", text: "([^"]+)"', page_js(ui)).group(1)
    assert note == "(the runner derives these from the launch keys; no key of their own)"
    explain = (ui.STATIC / "explain.json").read_text()
    assert "The runner derives them from the launch keys" in explain and "no launch key takes them" not in explain


def test_a_reclaimed_run_with_saved_state_can_be_continued(fake):
    # spot resume (docs/design/spot-resume.md): a run whose attempts are used up keeps resume/state.json; a released
    # state is {} (2 bytes). RESUME_FROM continues it; AlpaGym saves state only with RESUME_CKPT=1
    for d, rid, status, state in (
        ("nurec", ru("n-lost"), "FAILED", b'{"schema": "physical-ai/spot-resume"}'),
        ("nurec", ru("n-ok"), "SUCCEEDED", b'{"schema": "physical-ai/spot-resume"}'),
        ("nurec", ru("n-released"), "FAILED", b"{}"),
        ("alpagym", ru("g-lost"), "FAILED", b'{"schema": "physical-ai/spot-resume"}'),
    ):
        fake.s3["gpu"].objects[run_key(d, rid, "run.json")] = run_json(d, rid, status=status)
        fake.s3["gpu"].objects[run_key(d, rid, "resume/state.json")] = state
    app = ui.App(fake)
    assert app.run("nurec", ru("n-lost"))["relaunch"]["resume"] == {"RESUME_FROM": ru("n-lost")}
    assert "resume" not in app.run("nurec", ru("n-ok"))["relaunch"]  # succeeded: nothing to continue
    assert "resume" not in app.run("nurec", ru("n-released"))["relaunch"]  # its state was released
    assert app.run("alpagym", ru("g-lost"))["relaunch"]["resume"] == {"RESUME_FROM": ru("g-lost"), "RESUME_CKPT": "1"}
    # aux data given with AUX_S3 is a # line of the relaunch but in the saved identity: Continue sends it
    aux = "s3://gpu-bucket/datasets/aux/a/"
    doc = {**json.loads(run_json("nurec", ru("n-aux"), status="FAILED")), "inputs": [{"uri": aux, "name": "aux"}]}
    fake.s3["gpu"].objects[run_key("nurec", ru("n-aux"), "run.json")] = json.dumps(doc).encode()
    fake.s3["gpu"].objects[run_key("nurec", ru("n-aux"), "resume/state.json")] = (
        b'{"schema": "physical-ai/spot-resume"}'
    )
    assert app.run("nurec", ru("n-aux"))["relaunch"]["resume"] == {"RESUME_FROM": ru("n-aux"), "AUX_S3": aux}
    # the input record ends in "/", the saved identity holds AUX_S3 as given: Continue sends the request's value
    doc = {
        **json.loads(run_json("nurec", ru("n-aux2"), status="FAILED")),
        "inputs": [{"uri": aux, "name": "aux"}],
        "request": {"stage": "nurec", "params": {"AUX_S3": aux.rstrip("/")}},
    }
    fake.s3["gpu"].objects[run_key("nurec", ru("n-aux2"), "run.json")] = json.dumps(doc).encode()
    fake.s3["gpu"].objects[run_key("nurec", ru("n-aux2"), "resume/state.json")] = (
        b'{"schema": "physical-ai/spot-resume"}'
    )
    assert app.run("nurec", ru("n-aux2"))["relaunch"]["resume"]["AUX_S3"] == aux.rstrip("/")
    # identity keys that run.json does not record cannot be filled: the page names them (a different value passes the
    # dry run but stops the billed instance at its identity check, scripts/resume.sh). A free-form key counts only by
    # its # line: a run that ended early records no nre_config, an older one no nre_overrides
    assert app.run("nurec", ru("n-lost"))["relaunch"]["resume_unrecorded"] == [
        "NRE_CONFIG",
        "NRE_OVERRIDES",
        "AUX_ARGS",
        "INSTANT_NUREC_MODEL",
    ]
    assert app.run("alpagym", ru("g-lost"))["relaunch"]["resume_unrecorded"] == []
    assert ui.unrecorded_identity({"stage": "autolabel-train", "params": {}, "named": []}) == [
        "TRAIN_CLASS_MAP",
        "INTENSITY_SCALE",
        "WORKERS",
        "HF_REVISION",
    ]
    named = [{"key": "AUX_ARGS"}, {"key": "NRE_CONFIG"}]
    assert ui.unrecorded_identity({"stage": "nurec", "params": {}, "named": named}) == [
        "NRE_OVERRIDES",
        "INSTANT_NUREC_MODEL",
    ]
    ui.stages.validate_params("alpagym", {"RESUME_FROM": ru("g-lost"), "RESUME_CKPT": "1"})
    assert ui.relaunch("nurec", {"params": {"resume_ckpt": "1"}})["params"] == {"RESUME_CKPT": "1"}
    # a run that records init but no nre_overrides had no overrides: Continue asks for none
    rl = ui.relaunch("nurec", {"params": {"init": "default", "depth": "none"}})
    assert "NRE_OVERRIDES" not in ui.unrecorded_identity(rl)


def test_a_nurec_run_page_gives_its_start_and_each_left_out_key_as_its_flag(fake):
    # depth and init come with the launch key that set each (run_nurec.sh nurec_recipe_params). Under the relaunch
    # line, a sentence names each key that it leaves out with its reason, then its launch flag to add: the given aux
    # data with its folder, the free-form overrides, and aux data that the runner reused
    aux, over = "s3://gpu-bucket/datasets/aux/a/", "logger=dummy;x.initialization=random"
    clip, src = "01234567-89ab-cdef-0123-456789abcdef", ru("n-src")

    def put(name, params, inputs=(), status="SUCCEEDED", state=None):
        doc = {**json.loads(run_json("nurec", ru(name), status=status)), "params": params, "inputs": list(inputs)}
        fake.s3["gpu"].objects[run_key("nurec", ru(name), "run.json")] = json.dumps(doc).encode()
        if state:
            fake.s3["gpu"].objects[run_key("nurec", ru(name), "resume/state.json")] = state
        return ui.App(fake).run("nurec", ru(name))

    sensors = {"cameras": "camera_front_wide_120fov", "lidar": "none"}
    given = [{"uri": f"hf://datasets/nvidia/x/clips/{clip}/", "name": f"clip:{clip}"}, {"uri": aux, "name": "aux"}]
    out = put("n-start", {**sensors, "depth": "supplied", "init": "random", "nre_overrides": over}, given)
    assert out["start"] == [
        {"key": "depth", "value": "supplied", "from": "AUX_S3", "uri": aux},
        {"key": "init", "value": "random", "from": "NRE_OVERRIDES"},
    ]
    # Input's Start row (a stage page shows it; the run page's head says it) in words, as recorded in its title
    row = next(x for x in out["io"]["input"] if x["k"] == "Start")
    assert (row["v"], row["title"]) == ("camera depth supplied · background random", "depth supplied · init random")
    add = "Check it, then add it:"
    assert out["relaunch"]["cmd_notes"] == [
        {
            "say": f"This command leaves out --nre-overrides: its value is free text, so it is not filled in. {add}",
            "copy": f"--nre-overrides {shlex.quote(over)}",
        },
        {
            "say": f"This command leaves out --aux-s3: given aux data, for the same start with depth supplied. {add}",
            "copy": f"--aux-s3 {aux}",
        },
    ]
    # no Continue on this run, so no reason says that Continue sends the aux data
    assert not any("Continue" in n["why"] for n in out["relaunch"]["named"])
    # a failed run with saved state: Continue sends the given aux data, so Parameters' why and the reason under the
    # continue line to copy say so. Launch's # line (note) does not: Launch with these parameters offers no continue
    state = b'{"schema": "physical-ai/spot-resume"}'
    out = put("n-cont", {**sensors, "depth": "supplied", "init": "default"}, given, "FAILED", state)
    assert out["relaunch"]["resume_cmd"]
    assert [n["why"] for n in out["relaunch"]["named"]] == [
        f"{ui.RELAUNCH_NAMED_INPUTS['AUX_S3']}. Continue this run sends it"
    ]
    note = "given aux data, for the same start with depth supplied"
    assert [n["note"] for n in out["relaunch"]["named"]] == [note]
    assert out["relaunch"]["cmd_notes"][0]["say"].startswith(
        f"This command leaves out --aux-s3: {note}; continuing this run sends it."
    )
    # given aux data outside the places that the NuRec role reads: a launch refuses it, so Launch's # line and the
    # sentence under the relaunch line say that in place of how to set it, with no value to add (and there is no
    # continue line); inside them, no reason says it
    far = "s3://other-bucket/aux/b/"
    out = put("n-far", {**sensors, "depth": "supplied", "init": "default"}, [given[0], {"uri": far, "name": "aux"}])
    (n,) = out["relaunch"]["named"]
    refused = "given aux data outside the allowed locations: a launch refuses it"
    assert (n["value"], n["refused"], n["note"]) == (far, ui.NAMED_REFUSED, refused)
    assert n["why"] == refused  # Parameters' row says the refusal too, never how to set it
    assert out["relaunch"]["cmd_notes"] == [{"say": f"This command leaves out --aux-s3: {refused}."}]
    assert not any("refused" in n for n in put("n-start", {**sensors, "depth": "supplied"}, given)["relaunch"]["named"])
    # another depth comes from the depth backend of AUX_ARGS; none and default are the runner's own
    out = put("n-backend", {**sensors, "depth": "moge", "init": "default", "aux_reused_from": src})
    assert out["start"] == [
        {"key": "depth", "value": "moge", "from": "AUX_ARGS"},
        {"key": "init", "value": "default"},
        {"key": "aux", "reused_from": src},
    ]
    assert out["relaunch"]["cmd_notes"] == [
        {"say": f"Aux data: reused from nurec/{src} by its aux identity. A relaunch looks for it again."}
    ]
    # an older runner recorded neither; a run without params has no start
    assert put("n-old", sensors)["start"] == [{"key": "depth"}, {"key": "init"}]
    assert ui.nurec_start({"params": {}}) == []
    # each key of START_FROM is the one that sets that value in the runner: the aux data of AUX_S3 is supplied depth,
    # and a seed of INSTANT_NUREC is init instant-nurec. Another init than default is the one that NRE_OVERRIDES sets
    text = (ROOT / "scripts/run_nurec.sh").read_text()
    runner = text.splitlines()
    assert any("$AUX_S3" in line and "depth=supplied" in line for line in runner)
    assert '[ "$INSTANT_NUREC" = 1 ]' in text and "run_record param init instant-nurec" in text
    assert 'local rest=";$NRE_OVERRIDES"' in text and 'run_record param init "${init:-default}"' in text
    assert set(ui.START_FROM) == {("depth", "supplied"), ("init", "instant-nurec")}
    assert [ui.start_from("init", v) for v in ("default", "instant-nurec", "random", "zeros")] == [
        None,
        "INSTANT_NUREC",
        "NRE_OVERRIDES",
        "NRE_OVERRIDES",
    ]
    assert [ui.start_from("depth", v) for v in ("none", "supplied", "depth-pro")] == [None, "AUX_S3", "AUX_ARGS"]
    # given aux data that run.json records with a line separator: no copy box holds it, and Launch's # lines stay one
    # line each
    odd = aux + "x\u2028AUX_ARGS=--y/"
    out = put("n-odd", {**sensors, "depth": "supplied", "init": "default"}, [given[0], {"uri": odd, "name": "aux"}])
    assert [n.get("shown") for n in out["relaunch"]["named"]] == [ui.FREE_FORM_COPY]
    assert "\u2028" not in json.dumps(out["relaunch"]["cmd_notes"], ensure_ascii=False)
    assert "copy" not in out["relaunch"]["cmd_notes"][0]


# js/run.js runFailure's step 2 (What went wrong) with the real launchLike and uriText, and stand-ins for the DOM
CONTINUE_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, opsPath, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8"), ops = fs.readFileSync(opsPath, "utf8");
const cut = (s, a, b) => s.slice(s.indexOf(a), s.indexOf(b, s.indexOf(a)));
const CONFIG = {launch: {stages: {nurec: {}}}, operate: true};
const runFailure = new Function("dom", "CONFIG", `const {stateOf, mask, maskErr, cap, sentence, ago, enc} = dom;
const h = (tag, a, ...kids) => { const cls = new Set(((a || {}).class || "").split(" ").filter(Boolean));
  return {tag, a: a || {}, cls, classList: {remove: (c) => cls.delete(c), add: (c) => cls.add(c)},
    kids: kids.flat(9).filter((k) => k !== null && k !== undefined && k !== "")}; };
const pathCode = (x) => ({path: x}); const ROLAUNCH = "";
const plainWhy = () => ({say: "", log: ""}); const failedChecks = () => ""; const cli = (x) => "pai " + x;
${js.split("\n").find((l) => l.startsWith("const isObj = "))}
const relaunchNotes = () => []; const relaunchAbout = () => null; const code = (x) => x; const link = (href, x) => x;
const whenEl = (x) => x; const fixSection = (o, lead, steps) => ({lead, steps}); const statusPill = (x) => ({textContent: x});
const jumpTo = () => {}; const isCmd = () => false; const viewButton = () => "log"; const monoLink = (href, x) => x;
${js.split("\n").find((l) => l.startsWith("const BAD = ["))}
${cut(ops, "const uriText = ", "\n")}
${cut(js, "const launchHref = ", "// Copy CLI command:")}
${cut(js, "const againSay = ", "\n\n")}
${cut(js, "const FAIL_STATES = ", "// What each retrying state")}
return runFailure;`)(dom, CONFIG);
// Each element of step 2's actions: a text, or its tag, classes, state, accessible description and words (a path
// as {path})
const words = (k) => (typeof k === "string" ? k : k.path ? {path: k.path} : k.kids.map(words));
const el = (k) => (typeof k === "string" ? k : {tag: k.tag, cls: [...k.cls], disabled: !!k.a.disabled,
  id: k.a.id || null, describedby: k.a["aria-describedby"] || null, href: k.a.href || null, words: k.kids.map(words)});
const step = (r, operate) => {
  CONFIG.operate = operate;
  const [sec] = runFailure("gpu", "nurec", r.info.run_id, r, null, null, null, null);
  const s = sec.steps.filter(Boolean).find((x) => x.el);
  return {say: s.say, cmds: s.cmds, el: [s.el].flat(9).map(el)};
};
const {off, on} = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify({off: step(off, true), ro: step(off, false), on: step(on, true), onro: step(on, false)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_folder_of_an_empty_required_input_is_never_called_refused(fake):
    # A required input that Launch leaves empty gets a # line with the common folder of the run's inputs, to check and
    # fill in. That folder is no value (a value under it can pass), so the location check never calls it refused
    rid = ru("auto-folder")
    inputs = [
        {"uri": "s3://gpu-bucket/runs/stage=cosmos3/a/control.mp4", "name": "control"},
        {"uri": "s3://gpu-bucket/runs/stage=transfer/b/control.mp4", "name": "control"},
    ]
    # the prediction (MODE=predict) takes one of CLIPS, CLIP_ID and NCORE_S3, and CLIPS only under clips/ or datasets/
    doc = {**json.loads(run_json("cosmos3", rid, status="FAILED")), "params": {"mode": "predict"}, "inputs": inputs}
    fake.s3["gpu"].objects[run_key("cosmos3", rid, "run.json")] = json.dumps(doc).encode()
    named = ui.App(fake).run("cosmos3", rid)["relaunch"]["named"]
    (hint,) = [n for n in named if n["key"] == "CLIPS"]
    assert hint["folder"] and hint["value"] == "s3://gpu-bucket/runs/" and "refused" not in hint
    assert hint["why"].endswith("check it and fill it in")
    # the sentence under a relaunch line says to add the inputs under the folder, not to add the folder as it is
    (say,) = [x["say"] for x in ui.relaunch_notes({"stage": "cosmos3", "named": [hint]}, doc)]
    assert say.endswith("Add it with the inputs to use under this folder:")


def test_continue_stays_disabled_with_its_reason_when_a_launch_refuses_its_aux_data(fake, tmp_path):
    # A failed NuRec run with saved state whose given aux data is outside the allowed locations: a launch refuses the
    # continue, so the relaunch data says that Continue is off and why (resume_off), and there is no continue line.
    # What went wrong keeps Continue this run (read-only: Build command: continue), disabled, with that reason as text
    # next to it, and Launch with these parameters as a link. With aux data inside them, Continue works as before
    clip, state = "01234567-89ab-cdef-0123-456789abcdef", b'{"schema": "physical-ai/spot-resume"}'
    far, near = "s3://other-bucket/aux/b/", "s3://gpu-bucket/datasets/aux/a/"
    params = {"cameras": "camera_front_wide_120fov", "lidar": "none", "depth": "supplied", "init": "default"}

    def put(name, aux):
        inputs = [{"uri": f"hf://datasets/nvidia/x/clips/{clip}/", "name": f"clip:{clip}"}, {"uri": aux, "name": "aux"}]
        doc = {**json.loads(run_json("nurec", ru(name), status="FAILED")), "params": params, "inputs": inputs}
        fake.s3["gpu"].objects[run_key("nurec", ru(name), "run.json")] = json.dumps(doc).encode()
        fake.s3["gpu"].objects[run_key("nurec", ru(name), "resume/state.json")] = state
        return ui.App(fake).run("nurec", ru(name))

    off, on = put("c-far", far), put("c-near", near)
    why = f"Continue is off: its aux data {far} is outside the allowed locations, so a launch refuses it."
    assert off["relaunch"]["resume"] == {"RESUME_FROM": ru("c-far"), "AUX_S3": far}
    assert off["relaunch"]["resume_off"] == why
    assert "resume_cmd" not in off["relaunch"] and off["relaunch"]["cmd"]
    assert "resume_off" not in on["relaunch"]
    words = shlex.split(on["relaunch"]["resume_cmd"])
    assert words[words.index("--aux-s3") + 1] == near and ru("c-near") in words

    script = tmp_path / "continue.mjs"
    script.write_text(CONTINUE_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "run.js"), str(js / "ops.js"), str(js / "dom.js")],
        input=json.dumps({"off": off, "on": on}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    reason = ["Continue is off: its aux data ", {"path": far}, why.split(far)[1]]
    labels = {
        "off": ("Launch with these parameters", "Continue this run"),
        "ro": ("Build command", "Build command: continue"),
    }
    for mode, (launch, cont) in labels.items():
        link, dot, button, gap, note = got[mode]["el"]
        assert (link["tag"], link["cls"], link["disabled"], link["words"]) == ("a", ["quiet-link"], False, [launch])
        assert link["href"].startswith("#/launch/nurec/")
        assert (dot, gap) == (" \u00b7 ", " ")
        assert (button["tag"], button["disabled"], button["words"]) == ("button", True, [cont])
        assert (note["tag"], note["cls"], note["words"]) == ("span", ["why"], reason)
        assert button["describedby"] == note["id"] and note["id"]
        # the line to copy runs it again from the start; there is none that continues
        assert got[mode]["cmds"] == [off["relaunch"]["cmd"]]
    # allowed aux data: Continue this run is a link to Launch with RESUME_FROM, and both lines are there to copy
    link, dot, cont = got["on"]["el"]
    assert [x["words"] for x in (link, cont)] == [["Launch with these parameters"], ["Continue this run"]]
    assert not cont["disabled"] and cont["tag"] == "a" and "RESUME_FROM" in urllib.parse.unquote(cont["href"])
    assert got["on"]["cmds"] == [on["relaunch"]["resume_cmd"], on["relaunch"]["cmd"]]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_only_a_continue_line_that_the_page_gives_says_that_it_sends_the_aux_data(fake, tmp_path):
    # Saved state and given aux data: Parameters' why and the reason under the lines to copy say that the continue
    # sends the aux data only when the page gives that continue line. A refused aux has none (Continue is off), so no
    # reason says it, and the reason says only that a launch refuses it. A fresh launch (Launch with these parameters;
    # read-only: Build command) offers no continue, so its # line on Launch never says it
    clip, state = "01234567-89ab-cdef-0123-456789abcdef", b'{"schema": "physical-ai/spot-resume"}'
    params = {"cameras": "camera_front_wide_120fov", "lidar": "none", "depth": "supplied", "init": "default"}

    def put(name, aux):
        inputs = [{"uri": f"hf://datasets/nvidia/x/clips/{clip}/", "name": f"clip:{clip}"}, {"uri": aux, "name": "aux"}]
        doc = {**json.loads(run_json("nurec", ru(name), status="FAILED")), "params": params, "inputs": inputs}
        fake.s3["gpu"].objects[run_key("nurec", ru(name), "run.json")] = json.dumps(doc).encode()
        fake.s3["gpu"].objects[run_key("nurec", ru(name), "resume/state.json")] = state
        return ui.App(fake).run("nurec", ru(name))

    off, on = put("s-far", "s3://other-bucket/aux/b/"), put("s-near", "s3://gpu-bucket/datasets/aux/a/")
    (n,) = off["relaunch"]["named"]
    assert off["relaunch"]["resume_off"] and "resume_cmd" not in off["relaunch"]
    assert n["note"] == "given aux data outside the allowed locations: a launch refuses it"
    assert n["why"] == n["note"]  # Parameters' row says the refusal too, with no continue suffix
    assert off["relaunch"]["cmd_notes"][0] == {"say": f"This command leaves out --aux-s3: {n['note']}."}
    assert not any("continu" in x["say"] for x in off["relaunch"]["cmd_notes"])
    (n,) = on["relaunch"]["named"]
    assert on["relaunch"]["resume_cmd"] and n["why"].endswith(". Continue this run sends it")
    assert on["relaunch"]["cmd_notes"][0]["say"].startswith(
        f"This command leaves out --aux-s3: {ui.RELAUNCH_NOTE_WHY['AUX_S3']}; continuing this run sends it."
    )

    script = tmp_path / "continue.mjs"
    script.write_text(CONTINUE_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "run.js"), str(js / "ops.js"), str(js / "dom.js")],
        input=json.dumps({"off": off, "on": on}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    for mode, label in (("on", "Launch with these parameters"), ("onro", "Build command")):
        fresh = got[mode]["el"][0]
        assert fresh["words"] == [label]
        lines = urllib.parse.unquote(fresh["href"].split("/")[3]).split("\n")
        assert (
            f"# AUX_S3 from the source run ({ui.RELAUNCH_NOTE_WHY['AUX_S3']}): check it, then remove the # to use it"
            in lines
        )
        assert not any("continu" in x.lower() for x in lines), lines


def test_a_direct_ec2_run_relaunched_after_a_spot_reclaim_shows_as_running(fake):
    # bin/run-gpu.sh relaunches a lost instance once under the same run ID; the new instance has the same RunId tag.
    # Attempt 1 may have written a FAILED run.json; the run is running again on the new instance
    first, second = "i-0aaaaaa1", "i-0bbbbbb2"  # 8-hex IDs (the hygiene scan flags 17-hex ones)
    run_id = ru("relaunched")
    fake.s3["gpu"].objects[run_key("nurec", run_id, "run.json")] = json.dumps(
        {
            "stage": "nurec",
            "run_id": run_id,
            "status": "FAILED",
            "started": "2026-10-30T08:00:00Z",
            "finished": "2026-10-30T08:20:00Z",
            "duration_s": 1200,
            "params": {},
            "compute": {"attempt": 1},
            "failure": {"phase": "nurec: train"},
        }
    ).encode()
    tags = [{"Key": "RunId", "Value": run_id}, {"Key": "Component", "Value": "nurec"}]

    class RelaunchEC2:
        def describe_instances(self, Filters):
            assert Filters[0]["Name"] == "tag:RunId"
            own = FakeEC2(
                tagged={
                    R_DIRECT: [
                        {
                            "InstanceId": "i-0abcdef1",
                            "State": {"Name": "running"},  # the sample's
                            "LaunchTime": T0,
                        }
                    ]
                }
            ).describe_instances(Filters)["Reservations"]
            return {
                "Reservations": own
                + [
                    {
                        "Instances": [
                            {
                                "InstanceId": first,
                                "State": {"Name": "terminated"},
                                "StateReason": {"Code": "Server.SpotInstanceTermination"},
                                "StateTransitionReason": "Service initiated (2026-10-30 09:24:00 GMT)",
                                "LaunchTime": T0,
                                "Tags": tags,
                            },
                            {
                                "InstanceId": second,
                                "State": {"Name": "running"},
                                "LaunchTime": T0 + dt.timedelta(minutes=25),
                                "Tags": tags,
                            },
                        ]
                    }
                ]
            }

    fake.others["ec2"] = RelaunchEC2()
    app = ui.App(fake)
    run = {r["run_id"]: r for r in app.runs("nurec")}[run_id]
    assert run["status"] == "RUNNING" and run["relaunched_as"] == second
    assert run["relaunch_reason"] == "Server.SpotInstanceTermination" and run["failure_phase"] == "nurec: train"
    page = app.run("nurec", run_id)
    assert page["console"]["ec2_relaunch"].endswith(f"instanceId={second}")
    # attempt 1's failure.phase is not the reason of a run that is running again (home row, home panel, stage Latest)
    for k in [k for k in fake.s3["gpu"].objects if k.startswith("runs/stage=nurec/") and f"run_id={run_id}/" not in k]:
        del fake.s3["gpu"].objects[k]
    # without its folder the sample's running execution would be a newer starting item: leave it out too
    fake.others["stepfunctions"].executions[NUREC_SM] = []
    app = ui.App(fake)
    step = app.step("reconstruction")
    assert step["latest"]["id"] == run_id and step["latest_status"] == "RUNNING" and "reason" not in step["latest"]
    # not a reclaim (the runner failed): the first instance is the only one, and the run stays FAILED
    fake.others["ec2"] = FakeEC2()
    fake.others["ec2"].describe_instances = lambda Filters: {
        "Reservations": [
            {
                "Instances": [
                    {
                        "InstanceId": first,
                        "State": {"Name": "terminated"},
                        "StateReason": {"Code": "Client.UserInitiatedShutdown"},
                        "Tags": tags,
                    }
                ]
            }
        ]
    }
    assert {r["run_id"]: r for r in ui.App(fake).runs("nurec")}[run_id]["status"] == "FAILED"


def test_a_failed_run_s_recorded_phase_is_its_reason(fake):
    # run_manifest.py writes failure.phase for a run that did not succeed; the home page's attention row and the stage's
    # Latest show it as the reason (masked by the page like every reason)
    fake.s3["gpu"].objects[run_key("alpagym", ru("g2"), "run.json")] = json.dumps(
        {
            "stage": "alpagym",
            "run_id": ru("g2"),
            "status": "FAILED",
            "started": "2026-10-30T10:00:00Z",
            "params": {},
            "failure": {"phase": f"FAIL: cosmos-rl exited 1 (token {HF})"},
            "compute": {"attempt": 2},
        }
    ).encode()
    # the log's "FAIL:" prefix is dropped next to the Failed lamp (it took the room of the reason on the home row);
    # "INCOMPLETE:" reads "Incomplete:". run.json and the log keep the raw phase
    step = ui.App(fake).step("training")
    assert step["latest"]["id"] == ru("g2") and step["latest"]["reason"] == "cosmos-rl exited 1 (token hf_…(redacted))"
    info = ui.App(fake).run("alpagym", ru("g2"))["info"]
    assert info["attempt"] == 2 and HF not in json.dumps(info)
    assert ui.failure_text("INCOMPLETE: lost on attempt 2") == "Incomplete: lost on attempt 2"
    assert ui.failure_text("INCOMPLETE: rc=1 (see infer.log)") == "Incomplete: exit code 1 (see infer.log)"
    assert ui.failure_text("nurec: train") == "nurec: train" and ui.failure_text("FAIL:") == "FAIL:"
    js = page_js(ui)
    # the run page's reason (its head line and What went wrong), masked, also its words at a phase name
    assert 'const raw = maskErr(i.failure_phase || ex || "");' in js and 'maskErr(i.failure_phase) : ""' in js
    assert "plainWhy(phase ? maskErr(ex) : raw)" in js


def test_a_stage_machine_whose_gate_is_off_says_so(fake, monkeypatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    fake.ssm.params["/pai-auto/orchestration/loop-state-machine-arn"] = (
        f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-loop"
    )
    off = ui.App(fake).statemachine("cosmos3-wsm-stage-state-machine-arn")
    # the sentence names the gate PhysicalAiAutoOrchestration was deployed without, and the deploy that adds the machine
    # (infra deploy also keeps the gates of the stacks already deployed: bin/deploy.sh)
    assert off["deployed"] is False and off["gate_off"] is True and off["gate"] == "[stages.cosmos3] enabled = true"
    assert "set it in pai.toml" in off["message"] and "-c " not in off["message"]
    assert off["command"] == f"{CLI} infra deploy PhysicalAiAutoOrchestration --region us-east-2"
    assert (
        ui.App(fake).statemachine("transfer-stage-state-machine-arn")["command"]
        == f"{CLI} infra deploy PhysicalAiAutoOrchestration --region us-east-2"
    )
    del fake.ssm.params["/pai-auto/orchestration/loop-state-machine-arn"]
    none = ui.App(fake).statemachine("cosmos3-wsm-stage-state-machine-arn")
    assert none["deployed"] is False and "gate_off" not in none


def test_a_stage_that_waits_on_its_pin_step_says_so_from_the_code(fake, monkeypatch):
    # the station and the Launch page take the pin step's state from stages.py and the checkout, not from prose:
    # the export's open blockers (design D10) and the renderer's lock that cosmos3-wsm and cosmos3-auto need
    waits = ui.pin_waits()
    if ui.stages.ALPAMAYO_EXPORT_BLOCKED:
        assert any(ui.stages.ALPAMAYO_EXPORT_BLOCKED in w and "D10" in w for w in waits["alpamayo-export"])
    if ui.stages.ALPAMAYO_REFERENCE_BLOCKED:
        assert any(
            w.startswith("With EVAL_CLIPS") and ui.stages.ALPAMAYO_REFERENCE_BLOCKED in w
            for w in waits["alpamayo-export"]
        )
    wsm = (ROOT / ui.stages.repo_path(ui.stages.COSMOS3_WSM_RUNNER_SCRIPT)).is_file()
    for st in ("cosmos3-wsm", "cosmos3-auto"):
        assert any(ui.stages.COSMOS3_WSM_RUNNER_SCRIPT in w for w in waits.get(st, [])) is not wsm, st
    assert (
        ROOT / ui.stages.repo_path(ui.stages.COSMOS3_INTERFACE_SCRIPT)
    ).is_file() and "cosmos3" not in waits  # the prediction launches
    app = ui.App(fake)
    spec = app.launch_spec()["stages"]
    assert spec["alpamayo-export"]["waits"] == waits.get("alpamayo-export", [])
    assert [w["stage"] for w in app.step("augmentation")["waits"]] == [
        st for st in ui.stages.STAGES for _ in waits.get(st, []) if ui.stages.runs_dir(st) in ("transfer", "cosmos3")
    ]
    # once the blockers are cleared and the files exist, the lines go
    monkeypatch.setattr(ui.stages, "ALPAMAYO_EXPORT_BLOCKED", "")
    monkeypatch.setattr(ui.stages, "ALPAMAYO_REFERENCE_BLOCKED", "")
    real = ui.Path.is_file
    monkeypatch.setattr(
        ui.Path, "is_file", lambda p: True if p.name in ("wsm-requirements.txt", "export-requirements.txt") else real(p)
    )
    assert ui.pin_waits() == {}
    js = page_js(ui)  # a wait's sentence is shown through the account mask
    assert "maskErr(sentence(t))" in js and "maskErr(sentence(w))" in js
    # the list keys without a regex say how to write them
    assert spec["alpamayo-export"]["lists"]["EVAL_CLIPS"].endswith(
        f"at most {ui.stages.ALPAMAYO_EXPORT_MAX_EVAL_CLIPS}"
    )
    assert set(spec["autolabel-train"]["lists"]) == {"TRAIN_CLIPS", "EVAL_CLIPS"}
    # NuRec's lidar: one ID or none, in words (the format alone would read as a list)
    assert set(spec["nurec"]["lists"]) == {"LIDAR"} and spec["nurec"]["formats"]["LIDAR"] == r"[A-Za-z0-9_]+"
    assert all(k not in ui.stages.FORMATS for _, k in ui.CLIP_LISTS)


def test_the_stage_gates_match_pipeline_run():
    # STAGE_GATES is bin/pipeline-run.sh's GATE case (the -c flag that adds a stage's machine to PhysicalAiAutoOrchestration)
    text = (ROOT / "bin/pipeline-run.sh").read_text()
    case = text[text.index('case "$STAGE" in curate|autolabel)') :]
    case = case[: case.index("esac")]
    want = {}
    for pats, gate in re.findall(r"([a-z0-9|-]+)\) GATE=\" (-c [^\"]+)\"", case):
        for st in pats.split("|"):
            want[st] = gate.replace("$STAGE", st)
    assert want == ui.STAGE_GATES and set(want) <= set(ui.stages.STAGES)
    # the stage page lists the gate-off machines on one quiet line instead of as buttons
    js = page_js(ui)
    assert 'h("p", {class: "sfn-off"}' in js and "val(k).status !== 404" in js


def test_the_launch_spec_names_required_keys_and_no_terminal_only_keys(fake):
    spec = ui.App(fake, operate=True).launch_spec()["stages"]
    # one Batch attempt ends at its job timeout (stacks/gpu_batch_stack.py), below the longest EC2 wait
    for s in ("nurec", "alpasim"):
        assert spec[s]["batch_wait_min"] == ui.stages.batch_timeout_min(s) < spec[s]["max_wait_min"]
    for s, v in ui.stages.STAGES.items():
        assert spec[s]["required"] == v["required"] and "operator_only" not in spec[s]
        assert spec[s]["max_wait_min"] == ui.stage_limits()[s]
        assert ("batch_wait_min" in spec[s]) == ("batch" in v["backends"])
        # the value rules the form groups its fields by are the ones validate_params checks
        assert [spec[s][k] for k in ("one_of", "excludes", "needs")] == [
            v.get("one_of", []),
            v.get("excludes", []),
            v.get("needs", {}),
        ]
    # CAPTIONS_S3 is not required: a scenario's WSM run has its own text (Validate asks for it for a clip's run)
    assert spec["cosmos3-auto"]["required"] == ["WSM_RUN"] and spec["cosmos3-wsm"]["one_of"] == [
        ["CLIP_ID", "SCENARIO_RUN", "NCORE_S3"]
    ]
    # NuRec's Input row: Default, Clip ID or Dataset (one at most), and its Default reads a PhysicalAI-AV sample clip
    # (the form's hint says so); AlpaSim's choice rows keep their own hint
    assert ["CLIP_ID", "DATASET_S3"] in spec["nurec"]["excludes"] and spec["nurec"]["pav_default"] == ["CLIP_ID"]
    assert spec["alpasim"]["pav_default"] == []
    # no key is make-only: Step Functions takes what Direct EC2 takes, AlpaSim's WIZ_EXTRA and OpenSCENARIO included
    assert {"WIZ_EXTRA", "OPENSCENARIO", "OPENSCENARIO_TRACKS", "DRIVER_CKPT_S3"} <= set(spec["alpasim"]["env"])
    js = page_js(ui)
    err = js[js.index("function launchError(msg)") :]
    err = err[: err.index("\n}\n")]
    # stages.validate_params' raw "cosmos3-auto: ['WSM_RUN'] required" becomes a sentence
    assert "] required/" in err and "only on the direct EC2 path" not in err and 'are" : "is' not in err
    try:
        ui.stages.validate_params("cosmos3-auto", {})
    except ui.stages.InvalidInput as e:
        assert re.match(r"^(.+?): \[(.*?)\] required", str(e)), str(e)
    with pytest.raises(ui.stages.InvalidInput, match="OPENSCENARIO and OPENSCENARIO_TRACKS go together"):
        ui.stages.validate_params("alpasim", {"OPENSCENARIO": "s3://gpu-bucket/datasets/a.xosc"})


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_launch_default_names_what_the_step_reads_on_a_row_of_its_own(fake):
    """A choice row's Default that names what runs (PICK_DEFAULT) is an optional choice row of its step, by the first
    key of the group, and a step's Input row (INPUT_DEFAULT) holds its own keys, in no choice row, with the PhysicalAI-AV
    default of the stage. What reads PhysicalAI-AV, the default or another of its clips, says that its outputs are
    confidential; your own data does not."""
    spec = ui.App(fake).launch_spec()["stages"]
    js = (ui.STATIC / "js" / "ops.js").read_text()
    block = lambda name: js[js.index(f"const {name} = {{") : js.index("\n};\n", js.index(f"const {name} = {{")) + 3]
    out = subprocess.run(
        [
            "node",
            "-e",
            f"{block('PICK_DEFAULT')}{block('INPUT_DEFAULT')}"
            "console.log(JSON.stringify({PICK_DEFAULT, INPUT_DEFAULT}))",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    first = lambda g: g[0] if isinstance(g[0], str) else first(g[0])
    keys_of = lambda g: [k for i in g for k in (keys_of(i) if isinstance(i, list) else [i.split("=")[0]])]
    for st, keys in got["PICK_DEFAULT"].items():
        assert set(keys) <= {first(g) for g in spec[st]["excludes"]}, st
        # a Default that reads PhysicalAI-AV says that its outputs are confidential
        assert all("confidential" in t for t in keys.values() if "PhysicalAI-AV" in t), st
    for st, n in got["INPUT_DEFAULT"].items():
        keys, grouped = n["pav"] + list(n["own"]), set(keys_of(spec[st]["one_of"] + spec[st]["excludes"]))
        assert set(keys) <= set(spec[st]["env"]) and not set(keys) & grouped, st
        # the keys that read PhysicalAI-AV (stages.HF_REPOS_SOME_INPUTS) are among the clip keys, never your own data
        assert spec[st]["pav_default"] and set(spec[st]["pav_default"]) <= set(n["pav"]), st
        assert all("PhysicalAI-AV" in n[k] and "confidential" in n[k] for k in ("says", "pavSays")), st
        assert n["own"]["DATASET_S3"] == "your own data", st
        assert all("confidential" in t for t in n["own"].values() if "PhysicalAI-AV" in t), st


def test_every_lookup_key_is_a_stage_key_of_a_known_kind(fake):
    envs = {k for v in ui.stages.STAGES.values() for k in v["env"]}
    assert set(ui.stages.LOOKUP) <= envs and set(ui.stages.LOOKUP_LISTS) <= set(ui.stages.LOOKUP)
    spec = ui.App(fake).launch_spec()
    kinds = [kind for st in spec["stages"].values() for kind in st["lookups"].values()] + list(
        spec["improve_lookups"].values()
    )
    assert set(kinds) <= ui.LOOKUP_KINDS and spec["stages"]["nurec"]["lookups"]["RESUME_FROM"] == "run:nurec"


def test_a_clips_folder_shows_each_clips_caption_next_to_its_video(fake):
    """Browsing a clip folder clip=<NNNNNN>/ with <camera>.captions.json files (Stage 3b, caption.py) lists one row
    per camera with its caption and time range, the clip's key only when the video is in the folder; a file's entry
    for another clip, and an unreadable file, give no row."""
    lake, p = fake.s3["lake"].objects, layout.clip_dir("own", "drv1", 3)
    lake[p + "front.mp4"] = b"v"
    doc = lambda name, cap: json.dumps(
        {
            "schema_version": layout.CAPTION_SCHEMA,
            "model": "nvidia/Cosmos-Reason1-7B",
            "clips": [  # noqa: E731
                {"name": name, "start_s": 12.0, "end_s": 16.0, "caption": cap, "text_guardrail": CAPTION_PASS}
            ],
        }
    ).encode()
    lake[p + "front.captions.json"] = doc("front.mp4", "A car turns left.")
    lake[p + "rear.captions.json"] = doc("rear.mp4", "x" * 9000)
    lake[p + "side.captions.json"] = doc("front.mp4", "another clip's")
    c = ui.App(fake).browse("lake", p)["captions"]
    assert c["model"] == "nvidia/Cosmos-Reason1-7B" and [x["name"] for x in c["clips"]] == ["front.mp4", "rear.mp4"]
    assert c["clips"][0] == {
        "name": "front.mp4",
        "key": p + "front.mp4",
        "start_s": 12.0,
        "end_s": 16.0,
        "caption": "A car turns left.",
    }
    # a caption is whole up to the clip card's limit (the table clamps it to 4 lines), not the search hit's line
    assert c["clips"][1]["key"] is None and len(c["clips"][1]["caption"]) == ui.CLIP_CAPTION_MAX
    for k in ("front", "rear"):
        lake[p + f"{k}.captions.json"] = b"not json"
    assert ui.App(fake).browse("lake", p)["captions"] == {"key": p + "*.captions.json", "unreadable": True, "clips": []}
    assert "captions" not in ui.App(fake).browse("lake", layout.clips_prefix("own", "drv1"))


def test_a_caption_run_shows_the_captions_it_wrote_beside_their_clips(fake, monkeypatch):
    """A data-lake caption run (Stage 3b) writes each caption beside its clip, not in its run folder: its page reads the
    run.json outputs named captions, one row each with Play and its clip folder; another camera's caption file in that
    folder is not this run's, and the run folder stays as it is. Over CAPTION_RUN_MAX, it says that it cut the list."""
    lake, rid = fake.s3["lake"].objects, ru("cap1")
    p = run_key("caption", rid)
    keys = [layout.clip_file("own", "drv1", n, "front", "captions.json") for n in (0, 1)]
    doc = json.loads(run_json("caption", rid))
    doc["outputs"] = [{"name": "captions", "uri": f"s3://lake-bucket/{k}"} for k in keys]
    # three clips read, two captioned: caption.py exits 0, so the run succeeded, and its Outcome says how many
    doc["inputs"] = [
        {"name": "clip", "uri": f"s3://lake-bucket/{layout.clip_file('own', 'drv1', n, 'front')}"} for n in (0, 1, 2)
    ]
    lake[p + "run.json"], lake[p + "caption.log"] = json.dumps(doc).encode(), b"log"
    cap = lambda cam, n: json.dumps(
        {
            "schema_version": layout.CAPTION_SCHEMA,
            "model": "nvidia/Cosmos-Reason1-7B",
            "clips": [  # noqa: E731
                {
                    "name": f"{cam}.mp4",
                    "start_s": 4.0 * n,
                    "end_s": 4.0 * n + 4,
                    "caption": f"Window {n}.",
                    "text_guardrail": CAPTION_PASS,
                }
            ],
        }
    ).encode()
    for n, k in enumerate(keys):
        lake[layout.clip_file("own", "drv1", n, "front")], lake[k] = b"v", cap("front", n)
    lake[layout.clip_file("own", "drv1", 0, "rear", "captions.json")] = cap("rear", 0)
    r = ui.App(fake).run("caption", rid, "lake")
    assert r["results"]["status"] == {"kind": "caution", "word": "2 of 3 clips captioned"}
    assert r["captions"]["model"] == "nvidia/Cosmos-Reason1-7B"
    assert [(x["key"], x["folder"], x["caption"]) for x in r["captions"]["clips"]] == [
        (layout.clip_file("own", "drv1", n, "front"), layout.clip_dir("own", "drv1", n), f"Window {n}.") for n in (0, 1)
    ]
    assert {o["key"][len(p) :] for o in r["files"]} == {"run.json", "caption.log"}
    assert "truncated" not in r["captions"]
    monkeypatch.setattr("pipeline_cli.ui.app_data.CAPTION_RUN_MAX", 1)
    c = ui.App(fake).run("caption", rid, "lake")["captions"]
    assert (len(c["clips"]), c["truncated"], c["shown"], c["total"]) == (1, True, 1, 2)


def test_a_caption_run_counts_and_shows_what_the_text_check_withheld(fake, monkeypatch):
    """caption.py names a caption that the Cosmos text check did not pass captions-withheld (and its tags
    tags-withheld): the Outcome counts it apart from a clip that got no caption and says that search still finds the
    clip by its video, and its row shows that it was withheld, never a text, with its verdict and the caption run that
    wrote it; a verdict error gives the plan that captions the drive again, with its drive and clip. When every caption
    is withheld, the run stored none: a caution (the check at work), not a failure. A run that stored none with a clip
    that failed is a failure, also with captions withheld: the caution never hides the failed clips."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    lake, rid = fake.s3["lake"].objects, ru("cap2")
    p = run_key("caption", rid)
    key = lambda n, kind="captions.json": layout.clip_file("own", "drv1", n, "front", kind)  # noqa: E731
    uri = lambda k: f"s3://lake-bucket/{k}"  # noqa: E731
    doc = json.loads(run_json("caption", rid))
    doc["inputs"] = [{"name": "clip", "uri": uri(layout.clip_file("own", "drv1", n, "front"))} for n in (0, 1, 2)]
    doc["outputs"] = [
        {"name": "captions", "uri": uri(key(0))},
        {"name": "captions-withheld", "uri": uri(key(1))},
        {"name": "tags", "uri": uri(key(0, "tags.json"))},
        {"name": "tags-withheld", "uri": uri(key(1, "tags.json"))},
    ]
    lake[p + "run.json"] = json.dumps(doc).encode()
    entry = {"name": "front.mp4", "start_s": 0.0, "end_s": 4.0}
    v2 = lambda e: json.dumps(  # noqa: E731
        {"schema_version": layout.CAPTION_SCHEMA, "run_id": rid, "clips": [{**entry, **e}]}
    ).encode()
    lake[key(0)] = v2({"caption": "A dry road.", "text_guardrail": {"verdict": "pass"}})
    lake[key(1)] = v2({"caption": None, "withheld": layout.TEXT_WITHHELD, "text_guardrail": {"verdict": "blocked"}})
    for n in (0, 1):
        lake[layout.clip_file("own", "drv1", n, "front")] = b"v"
    app = ui.App(fake)
    r = app.run("caption", rid, "lake")
    res = r["results"]
    assert res["status"] == {"kind": "caution", "word": "1 of 3 clips captioned · 1 withheld"}
    facts = {f[0]: f[1] for f in res["facts"]}
    # the withheld tags are those of the withheld caption's clip: its fact says their verdict, so no Tags withheld
    assert (facts["Captions"], facts["Withheld by the text check"], facts["Tags"]) == ("1", "1", "1")
    assert "Tags withheld" not in facts
    # tags withheld of a stored caption count, and only those (not the withheld caption's tags again)
    more = {**doc, "outputs": [*doc["outputs"], {"name": "tags-withheld", "uri": uri(key(2, "tags.json"))}]}
    assert dict((f[0], f[1]) for f in ui.read_caption({"run.json": more}, {})["facts"])["Tags withheld"] == "1"
    assert res["warnings"] == ["1 of 3 clips got no caption: the job's log names each clip's error"]
    # the index keeps the clip's video (containers/search/clip_index.py): only the caption and its tags drop out. The
    # Outcome and the facts give the count, Output the verdict: the note says only what it means for search
    assert res["notes"] == ["Search finds this clip by its video only: word search and tag filters skip it"]
    rows = {x["folder"]: x for x in r["captions"]["clips"]}
    assert rows[layout.clip_dir("own", "drv1", 0)]["caption"] == "A dry road."
    assert "verdict" not in rows[layout.clip_dir("own", "drv1", 0)]
    held = rows[layout.clip_dir("own", "drv1", 1)]
    assert held["caption"] is None and held["withheld"] is True
    assert (held["verdict"], held["run_id"]) == ("blocked", rid) and "plan" not in held  # a block: no plan helps
    # every caption withheld: none stored (caption.py exits 0 with its warning), a caution. A text that the check
    # could not check (verdict error) is withheld too, with the plan that captions its drive again
    doc["outputs"] = [{"name": "captions-withheld", "uri": uri(key(n))} for n in (0, 1)]
    doc["inputs"] = doc["inputs"][:2]
    lake[p + "run.json"] = json.dumps(doc).encode()
    lake[key(0)] = v2({"caption": "A dry road.", "text_guardrail": {"verdict": "error"}})
    r = ui.App(fake).run("caption", rid, "lake")
    res = r["results"]
    assert res["status"] == {"kind": "caution", "word": "All withheld by the text check: none stored"}
    assert not res.get("warnings") and res["notes"] == [
        "Search finds these clips by their video only: word search and tag filters skip them"
    ]
    error = {x["folder"]: x for x in r["captions"]["clips"]}[layout.clip_dir("own", "drv1", 0)]
    assert error["caption"] is None and error["verdict"] == "error"
    assert error["plan"] == hints.cmd("launch caption", drive="drv1", src_region=app.aws.src_region)
    assert (error["drive"], error["clip"]) == ("drv1", 0)
    # none stored, 1 withheld and 2 clips that got no caption: a failure, which names both counts
    doc["inputs"] = [{"name": "clip", "uri": uri(layout.clip_file("own", "drv1", n, "front"))} for n in (0, 1, 2)]
    doc["outputs"] = [{"name": "captions-withheld", "uri": uri(key(1))}]
    lake[p + "run.json"] = json.dumps(doc).encode()
    res = ui.App(fake).run("caption", rid, "lake")["results"]
    assert res["status"] == {"kind": "failed", "word": "None stored: 2 failed, 1 withheld by the text check"}
    assert res["warnings"] == ["2 of 3 clips got no caption: the job's log names each clip's error"]
    # no clip captioned and none withheld: the job failed
    doc["outputs"] = []
    lake[p + "run.json"] = json.dumps(doc).encode()
    assert ui.App(fake).run("caption", rid, "lake")["results"]["status"] == {"kind": "failed", "word": "None captioned"}


def test_a_caption_run_whose_every_caption_was_withheld_succeeded_and_its_outcome_gives_the_runners_warning(
    fake, monkeypatch
):
    """caption.py stores none, exits 0 and records its warning (params.warning, ALL_WITHHELD) when the text check
    withheld every caption and no clip failed. The run lamp says Succeeded, as the run lists do, and the Outcome is a
    caution with the runner's own warning. A clip that got no caption (exit 1) keeps the run and its Outcome failed."""
    monkeypatch.setenv("MODEL_REVISION", "a" * 40)  # caption.py reads its pin when it loads
    caption = load_module("caption_outcome", ROOT / "containers/curation/caption.py")
    lake, rid = fake.s3["lake"].objects, ru("cap3")
    p = run_key("caption", rid)
    uri = lambda n, kind: f"s3://lake-bucket/{layout.clip_file('own', 'drv1', n, 'front', kind)}"  # noqa: E731
    doc = json.loads(run_json("caption", rid, status="SUCCEEDED"))
    doc["exit_code"] = 0
    doc["params"] = {**doc.get("params", {}), "warning": caption.ALL_WITHHELD}
    doc["inputs"] = [{"name": "clip", "uri": uri(n, "mp4")} for n in (0, 1)]
    doc["outputs"] = [{"name": "captions-withheld", "uri": uri(n, "captions.json")} for n in (0, 1)]

    def page():
        lake[p + "run.json"] = json.dumps(doc).encode()
        r = ui.App(fake).run("caption", rid, "lake")
        return r["info"]["status"], r["results"]

    status, res = page()
    assert (status, res["status"]["kind"]) == ("SUCCEEDED", "caution")
    assert res["warnings"] == [caption.ALL_WITHHELD]
    # a clip that got no caption: the job failed (exit 1), and so does its Outcome
    doc["status"], doc["exit_code"] = "FAILED", 1
    doc["params"].pop("warning")
    doc["inputs"].append({"name": "clip", "uri": uri(2, "mp4")})
    status, res = page()
    assert (status, res["status"]["kind"]) == ("FAILED", "failed")
    assert res["warnings"] == ["1 of 3 clips got no caption: the job's log names each clip's error"]


# js/run.js: which run pages get What went wrong (failRun), and runFailure on the pages that do not
FAIL_BLOCK_JS = r"""
import fs from "node:fs";
const dom = await import(process.argv[3]);
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("function runFailure");
const t = new Function("stateOf", `${js.slice(js.indexOf("const FAIL_STATES"), js.indexOf("const PHASE_NAME"))}
${js.slice(at, js.indexOf("\n}\n", at) + 3)}; return {failRun, runFailure};`)(dom.stateOf);
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((r) => [t.failRun(r),
  t.failRun(r) ? null : t.runFailure("lake", "caption", r.info.run_id, r)])));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_an_all_withheld_caption_run_never_gets_what_went_wrong(server, fake, tmp_path):
    """A caption run whose Outcome is the all-withheld caution (results no_fault: the text check at work) gets no What
    went wrong on its run page (js/run.js failRun, runFailure): not when it succeeded, as caption.py records it, and
    not when its record says failed. A caption run with a clip that got no caption keeps it."""
    lake, rid = fake.s3["lake"].objects, ru("cap4")
    p = run_key("caption", rid)
    uri = lambda n, kind: f"s3://lake-bucket/{layout.clip_file('own', 'drv1', n, 'front', kind)}"  # noqa: E731
    doc = json.loads(run_json("caption", rid, status="SUCCEEDED"))
    doc["exit_code"] = 0
    doc["inputs"] = [{"name": "clip", "uri": uri(n, "mp4")} for n in (0, 1)]
    doc["outputs"] = [{"name": "captions-withheld", "uri": uri(n, "captions.json")} for n in (0, 1)]

    def page(**kw):
        lake[p + "run.json"] = json.dumps({**doc, **kw}).encode()
        server.app.cache.clear()  # the page reads the new record
        r, body = request(server, "GET", f"/api/run?b=lake&dir=caption&id={rid}")
        assert r.status == 200
        return json.loads(body)

    held, held_failed = page(), page(status="FAILED", exit_code=1)
    failed = page(status="FAILED", exit_code=1, inputs=[*doc["inputs"], {"name": "clip", "uri": uri(2, "mp4")}])
    assert (held["info"]["status"], held["results"]["status"]["kind"], held["results"]["no_fault"]) == (
        "SUCCEEDED",
        "caution",
        True,
    )
    assert held_failed["results"]["no_fault"] is True and "no_fault" not in failed["results"]
    script = tmp_path / "fail.mjs"
    script.write_text(FAIL_BLOCK_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), (ui.STATIC / "js" / "dom.js").as_uri()],
        input=json.dumps([held, held_failed, failed]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [[False, [None, []]], [False, [None, []]], [True, None]]


def test_a_curate_run_shows_curators_window_captions_next_to_its_clips(fake):
    """A `launch curate` run's output/v0/all_window_captions.json (Cosmos Curator: input video -> clip uuid -> "<first>_<last>"
    frame window -> caption) becomes one row per window, in frame order, with Play for clips under output/clips/."""
    gpu, p = fake.s3["gpu"].objects, run_key("curate", ru("c1"))
    u1, u2 = "0f0e0d0c-0b0a-4908-8706-050403020100", "1f0e0d0c-0b0a-4908-8706-050403020100"
    gpu[p + "run.json"] = run_json("curate", ru("c1"))
    gpu[p + f"output/clips/{u1}.mp4"] = b"v"
    gpu[p + "output/v0/all_window_captions.json"] = json.dumps(
        {
            "s3://gpu-bucket/datasets/own/drive.mp4": {
                u1: {"256_512": "Then it stops.", "0_256": "A car turns left."},
                u2: {"0_256": "Rain."},
                "not-a-uuid": {"0_256": "dropped"},
                u1.upper(): {"x": "dropped"},
            }
        }
    ).encode()
    c = ui.App(fake).run("curate", ru("c1"))["captions"]
    assert [(x["name"], x["frames"], x["caption"]) for x in c["clips"]] == [
        (f"{u1}.mp4", [0, 256], "A car turns left."),
        (f"{u1}.mp4", [256, 512], "Then it stops."),
        (f"{u2}.mp4", [0, 256], "Rain."),
    ]
    assert c["clips"][0]["key"] == p + f"output/clips/{u1}.mp4" and c["clips"][2]["key"] is None
    assert c["clips"][0]["source"] == "s3://gpu-bucket/datasets/own/drive.mp4"
    assert "captions" not in ui.App(fake).run("alpasim", R_SIM)


def test_a_run_page_lineage_shows_what_it_read_and_wrote_and_the_runs_around_it(fake, monkeypatch):
    """/api/lineage: inputs, models and images from run.json, the parent runs before it and the runs that read it, up
    to LINEAGE_HOPS each way, each level newest first with its total before the cut; S3 locations in the known buckets
    carry their bucket alias and key (and a file its kind) for the page's links."""
    gpu = fake.s3["gpu"].objects
    gpu[f"{run_key('nurec', N1)}run.json"] = run_json("nurec", N1)
    doc = json.loads(run_json("alpagym", R_GYM, parents=[("nurec", N1)]))
    doc.update(
        inputs=[
            {"name": "scene", "uri": f"s3://gpu-bucket/{run_key('nurec', N1)}"},
            {"name": "clip", "uri": "s3://lake-bucket/clips/d1/cam/clip_0000.mp4"},
            {"name": "other", "uri": "s3://someone-else/x"},
        ],
        outputs=[{"name": "run_prefix", "uri": f"s3://gpu-bucket/{P_GYM}"}],
        models=[{"name": "nvidia/Alpamayo-R1-10B", "revision": "a" * 40, "source": "hf"}],
        containers=[{"ref": "nvcr.io/nvidia/x@sha256:" + "b" * 64}],
    )
    gpu[f"{P_GYM}run.json"] = json.dumps(doc).encode()
    app = ui.App(fake)
    g = app.lineage("gpu", "alpagym", R_GYM)
    assert [[(x["dir"], x["run_id"], x["time"]) for x in lv["runs"]] for lv in g["up"]] == [
        [("nurec", N1, "2026-10-30T08:00:00Z")]
    ]
    assert g["down"] == [
        {
            "runs": [
                {
                    "b": "gpu",
                    "dir": "alpasim",
                    "run_id": R_SIM,
                    "status": "SUCCEEDED",
                    "time": "2026-10-30T08:00:00Z",
                    "to": [{"id": f"gpu/alpagym/{R_GYM}", "role": None}],  # its run.json names no input of g1's
                    "brief": {},
                    "id": f"gpu/alpasim/{R_SIM}",
                }
            ],
            "total": 1,
        }
    ]
    # the graph: a parent's line to this run names the input that this run read from it, in the words of Input and
    # output; the inputs that no parent wrote are the graph's sources; this run's node names its model and revision
    assert g["up"][0]["runs"][0]["to"] == [{"id": f"gpu/alpagym/{R_GYM}", "role": "scene", "say": "Scene"}]
    assert [x["name"] for x in g["sources"]] == ["clip", "other"]
    assert g["self"]["brief"] == {"model": "nvidia/Alpamayo-R1-10B", "revision": "a" * 12}
    assert g["inputs"][1] == {
        "name": "clip",
        "uri": "s3://lake-bucket/clips/d1/cam/clip_0000.mp4",
        "b": "lake",
        "key": "clips/d1/cam/clip_0000.mp4",
        "kind": "video",
    }
    assert "kind" not in g["inputs"][0]  # a folder
    assert g["inputs"][2] == {"name": "other", "uri": "s3://someone-else/x"}  # not one of ours: no link
    assert g["models"] == [{"name": "nvidia/Alpamayo-R1-10B", "revision": "a" * 40}] and len(g["images"]) == 1
    # two steps up from AlpaSim: AlpaGym, then NuRec
    s = app.lineage("gpu", "alpasim", R_SIM)
    assert [[(x["dir"], x["run_id"]) for x in lv["runs"]] for lv in s["up"]] == [[("alpagym", R_GYM)], [("nurec", N1)]]
    # a level past LINEAGE_PER_LEVEL keeps the newest and says how many there were
    gpu[f"{run_key('alpasim', S2)}run.json"] = run_json(
        "alpasim", S2, started="2026-10-31T08:00:00Z", parents=[("alpagym", R_GYM)]
    )
    monkeypatch.setattr(runs_lib, "LINEAGE_PER_LEVEL", 1)
    assert [
        ([x["run_id"] for x in lv["runs"]], lv["total"]) for lv in ui.App(fake).lineage("gpu", "alpagym", R_GYM)["down"]
    ] == [([S2], 2)]
    monkeypatch.undo()
    del gpu[f"{run_key('alpasim', S2)}run.json"]
    # the run that links two levels comes first in its level (the page shows each level's first three): NuRec n1's
    # newer direct reader s3 does not hide g1, the parent of the next level's s1
    gpu[f"{run_key('alpasim', S3)}run.json"] = run_json(
        "alpasim", S3, started="2026-10-31T09:00:00Z", parents=[("nurec", N1)]
    )
    assert [[x["run_id"] for x in lv["runs"]] for lv in ui.App(fake).lineage("gpu", "nurec", N1)["down"]] == [
        [R_GYM, S3],
        [R_SIM],
    ]
    del gpu[f"{run_key('alpasim', S3)}run.json"]
    with pytest.raises(ui.BadKey):
        app.lineage("gpu", "../x", R_GYM)
    # run.json is written by run roles: a parent under a hidden prefix is neither read nor shown
    gpu["runs/desktop/i-1/run.json"] = run_json("desktop", "i-1")
    gpu[f"{run_key('alpagym', G2)}run.json"] = run_json("alpagym", G2, parents=[("nurec", N1)])
    doc = json.loads(gpu[f"{run_key('alpagym', G2)}run.json"])
    doc["parents"].insert(0, {"stage": "desktop", "run_id": "i-1", "run_uri": "s3://gpu-bucket/runs/desktop/i-1/"})
    gpu[f"{run_key('alpagym', G2)}run.json"] = json.dumps(doc).encode()
    read, get = [], fake.s3["gpu"].get_object
    fake.s3["gpu"].get_object = lambda Bucket, Key, Range=None: read.append(Key) or get(Bucket, Key, Range)
    h = app.lineage("gpu", "alpagym", G2)
    assert [[(x["dir"], x["run_id"]) for x in lv["runs"]] for lv in h["up"]] == [[("nurec", N1)]]
    assert not [k for k in read if k.startswith("runs/desktop/")]


def test_a_run_that_leads_to_two_runs_of_one_chain_keeps_both_lines_one_stage_beyond_the_farther(fake, monkeypatch):
    """A NuRec scene that an AlpaGym run read and the AlpaSim run that drove AlpaGym's weights read too: NuRec keeps
    its line to each, and each run sits one stage beyond the farthest run that it leads to (AlpaSim, AlpaGym, NuRec),
    both ways. The runs that a cut left out count where the runs of their walk stage went, which lead that stage."""
    gpu = fake.s3["gpu"].objects
    gpu[f"{run_key('nurec', N1)}run.json"] = run_json("nurec", N1)
    gpu[f"{run_key('alpagym', G2)}run.json"] = run_json("alpagym", G2, parents=[("nurec", N1)])
    gpu[f"{run_key('alpasim', S2)}run.json"] = run_json("alpasim", S2, parents=[("nurec", N1), ("alpagym", G2)])
    app = ui.App(fake)
    nurec, gym, sim = f"gpu/nurec/{N1}", f"gpu/alpagym/{G2}", f"gpu/alpasim/{S2}"
    shape = lambda levels: [  # noqa: E731
        ([(x["id"], sorted(t["id"] for t in x["to"])) for x in lv["runs"]], lv["total"]) for lv in levels
    ]
    assert shape(app.lineage("gpu", "alpasim", S2)["up"]) == [([(gym, [sim])], 1), ([(nurec, sorted([gym, sim]))], 1)]
    assert shape(app.lineage("gpu", "nurec", N1)["down"]) == [([(gym, [nurec])], 1), ([(sim, sorted([gym, nurec]))], 1)]
    # NuRec's parent and AlpaGym's two more parents: one walk stage, cut to 2 of 3, whose kept runs move past NuRec or
    # join it; either way the stage that holds the cut starts with a run of that walk stage, never with NuRec
    gpu[f"{run_key('nurec', N1)}run.json"] = run_json("nurec", N1, parents=[("autolabel", N_TR)])
    gpu[f"{run_key('alpagym', G2)}run.json"] = run_json(
        "alpagym", G2, parents=[("nurec", N1), ("transfer", X1), ("transfer", S3)]
    )
    for stage, x in (("autolabel", N_TR), ("transfer", X1), ("transfer", S3)):
        gpu[f"{run_key(stage, x)}run.json"] = run_json(stage, x)
    monkeypatch.setattr(runs_lib, "LINEAGE_PER_LEVEL", 2)
    up = ui.App(fake).lineage("gpu", "alpasim", S2)["up"]
    cut = [lv for lv in up if lv["total"] > len(lv["runs"])]
    assert len(cut) == 1 and cut[0]["total"] == len(cut[0]["runs"]) + 1
    assert cut[0]["runs"][0]["dir"] in {"autolabel", "transfer"}


def test_a_lineage_node_names_its_drive_and_where_on_it_its_model_and_its_driver():
    """run_brief: what a lineage graph's node shows of a run, from its run.json: the drive and the clip of an input, the
    seconds of params (a NuRec run's NCore window), the first model with its revision, the driver; a value of another
    form shows nothing."""
    doc = {
        "params": {"driver": "alpamayo1_5", "ncore_start_s": "30", "ncore_seconds": 20},
        "inputs": [
            {"name": "clip", "uri": "s3://lake-bucket/clips/source=own/drive_id=dr-a/window=4s/clip=000009/f.mp4"}
        ],
        "models": [{"name": "nvidia/Alpamayo-1.5-10B", "revision": "refs/pr/1:" + "c" * 40}],
    }
    assert runs_lib.run_brief(doc) == {
        "drive": "dr-a",
        "clip": 9,
        "start_s": 30.0,
        "end_s": 50.0,
        "model": "nvidia/Alpamayo-1.5-10B",
        "revision": "c" * 12,
        "driver": "alpamayo1_5",
    }
    assert (
        runs_lib.run_brief({"params": {"driver": "x; rm -rf", "start_s": -1, "duration_s": 4}, "models": ["x"]}) == {}
    )
    # a Transfer run lists the guardrail's SigLIP first (checked against main on the Hub): the node names Transfer
    transfer = [
        {"name": "google/siglip-so400m-patch14-384", "revision": "a" * 40, "source": "hf-main-at-start"},
        {"name": "nvidia/Cosmos-Transfer2.5-2B", "revision": "b" * 40, "source": "hf-pinned-by-transfer2.5"},
    ]
    assert runs_lib.run_brief({"models": transfer}) == {"model": "nvidia/Cosmos-Transfer2.5-2B", "revision": "b" * 12}
    assert runs_lib.run_brief({"models": transfer[:1]})["model"] == "google/siglip-so400m-patch14-384"
    # a run that read a drive's folder and another drive's clip: the clip is never paired with the first drive
    two = [{"uri": "s3://lake-bucket/raw/dr-a/"}, {"uri": "s3://lake-bucket/clips/drive_id=dr-b/clip=000003/f.mp4"}]
    assert runs_lib.run_brief({"inputs": two}) == {"drive": "dr-a"}


LINEAGE_GRAPH_JS = r"""
import fs from "node:fs";
const run = fs.readFileSync(process.argv[2], "utf8");
const part = (a, b) => run.slice(run.indexOf(a), run.indexOf(b));
const el = (tag, a = {}, ...kids) => {
  const e = {tag, cls: a.class || "", attrs: {}, hidden: false, dataset: {}, textContent: a.text || "",
    kids: kids.flat(9).filter((k) => k !== null && k !== undefined && k !== false && k !== ""),
    classList: {toggle() {}, contains: () => false}, setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] ?? null; }, append(...k) { this.kids.push(...k.flat(9).filter(Boolean)); },
    addEventListener() {}, querySelector: () => null};
  for (const [k, v] of Object.entries(a)) if (k !== "class" && k !== "text") e.attrs[k] = v;
  return e;
};
const stub = {h: el, svg: el, mask: (x) => x, keep: (xs) => xs.flat(9).filter((x) => x !== null && x !== undefined && x !== false && x !== ""),
  cap: (s) => s, stageWord: (d) => d, runLamp: () => el("span"), runHref: (b, d, id) => `#/run/${b}/${d}/${id}`,
  policyWord: (x) => x, when: (x) => x, ago: (x) => x, fitName: (t) => el("span", {text: t}), lfLink: (e, t) => el("a", {text: t}),
  link: (href, t) => el("a", {text: t}), stepOfDir: () => null, jumpTo() {}, markScroll() {}, fitIds() {},
  LINEAGE_OPEN: new Set(), LF_SHOW: 3, KIND_NAME: /^([\w.-]{1,24}):(.+)$/};
const m = new Function(...Object.keys(stub), `${part("// --- The lineage graph", "// The graph of a run's Lineage and the")}
return {lineageGraph};`)(...Object.values(stub));
const r = (dir, id, to) => ({b: "gpu", dir, run_id: id, id: `gpu/${dir}/${id}`, status: "SUCCEEDED",
  to: to.map(([t, say]) => ({id: t, say})), brief: {}});
const S = "gpu/alpasim/s";
const l = {self: {b: "gpu", dir: "alpasim", run_id: "s", id: S, brief: {driver: "alpamayo1_5"}},
  sources: [{name: "map", say: "Map", b: "gpu", key: "maps/x.xodr"}],
  up: [{runs: [r("nurec", "n", [[S, "Scene"]]), r("alpagym", "g", [[S, "Weights"]])], total: 2},
    {runs: [r("ncore", "c", [["gpu/nurec/n", "Dataset"]])], total: 1}],
  down: [{runs: ["d1", "d2", "d3", "d4", "d5"].map((x) => r("alpasim-batch", x, [[S, "Launch"]])), total: 5},
    {runs: [["e1", "d5"], ["e2", "d2"], ["e3", "d4"], ["e4", "d1"]].map(([x, d]) => r("flywheel", x, [[`gpu/alpasim-batch/${d}`, "Runs"]])), total: 4}]};
const out = (g) => {
  const ids = new Map([...g.lgNodes].map(([id, li]) => [li, id]));
  const lis = (n, o = []) => { if (n && n.kids) { if (n.tag === "li") o.push(n); n.kids.forEach((k) => lis(k, o)); } return o; };
  const grid = g.kids[1].kids[0];
  return {
    cols: grid.kids.slice(2).map((c) => lis(c).map((li) => `${ids.get(li).split("/").pop()}${li.hidden ? " (more)" : ""}`)),
    edges: g.lgEdges.map((e) => `${e.from.split("/").pop()} > ${e.to.split("/").pop()}${e.say ? ` ${e.say}` : ""}`),
    skips: grid.cls.includes("has-skips"),
  };
};
// NCore that NuRec and this run both read: a line that skips NuRec's column
const l2 = {...l, up: [l.up[0], {runs: [r("ncore", "c", [["gpu/nurec/n", "Dataset"], [S, "Sequence"]])], total: 1}]};
console.log(JSON.stringify([out(m.lineageGraph(l, "k", {files: 17})), out(m.lineageGraph(l2, "k", {}))]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_lineage_graph_reads_left_to_right_and_joins_each_run_to_the_run_that_read_from_it(tmp_path):
    # js/run.js lineageGraph: the farthest parents left, this run's parents with its sources, this run, the runs that
    # read it with All N files; each line from the earlier run to the later one, named by what the later one read. A
    # column past 3 shows first the runs joined to a node that shows, in the order of those nodes, so few lines cross
    # (e4 and e2 read d1 and d2, e1 and e3 the closed d5 and d4). A line that skips a column keeps room round them
    script = tmp_path / "graph.mjs"
    script.write_text(LINEAGE_GRAPH_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got, skip = json.loads(r.stdout)
    assert got["cols"] == [
        ["c"],
        ["n", "g", "source:0"],
        ["s"],
        ["d1", "d2", "d3", "d4 (more)", "d5 (more)", "files"],
        ["e4", "e2", "e1", "e3 (more)"],
    ]
    assert got["edges"] == [
        "n > s Scene",
        "g > s Weights",
        "source:0 > s",
        "c > n Dataset",
        "s > files",
        *(f"s > d{i} Launch" for i in range(1, 6)),
        "d5 > e1 Runs",
        "d2 > e2 Runs",
        "d4 > e3 Runs",
        "d1 > e4 Runs",
    ]
    assert not got["skips"]
    assert skip["skips"] and "c > s Sequence" in skip["edges"]


def test_a_run_page_lineage_lists_as_written_only_what_lineage_accepts(fake):
    # runner code writes run.json: an output in another run's folder or elsewhere in a bucket is not this run's write
    # (build_lineage.py own_output)
    doc = json.loads(run_json("alpagym", R_GYM))
    doc["outputs"] = [
        {"name": "mine", "uri": f"s3://gpu-bucket/{P_GYM}output/"},
        {"name": "theirs", "uri": f"s3://gpu-bucket/{P_SIM}aggregate/"},
        {"name": "models", "uri": "s3://gpu-bucket/models/alpasim/x/"},
        {"name": "lake", "uri": "s3://lake-bucket/clips/d1/cam/clip_0000.mp4"},
    ]
    fake.s3["gpu"].objects[f"{P_GYM}run.json"] = json.dumps(doc).encode()
    assert [x["name"] for x in ui.App(fake).lineage("gpu", "alpagym", R_GYM)["outputs"]] == ["mine"]


def test_a_restricted_run_lineage_lists_the_writes_of_its_job_outside_its_run_folder(fake):
    # anonymise writes the data lake's anonymised/, an NCore conversion its drive's ncore/…/run_id=<run>/, an export the
    # copy of its NCore parent in the artifacts bucket; another run's drive folder is not the run's write
    drive = "source=own/drive_id=drv1/"
    own, other = (f"{drive}run_id={r}/" for r in (NC_RUN, R_ANON))
    cases = {
        "anonymise": (
            R_ANON,
            [],
            [
                ("video", f"s3://lake-bucket/anonymised/{drive}front.mp4"),
                ("x", f"s3://lake-bucket/clips/{drive}window=4s/clip=000001/front.mp4"),
            ],
        ),
        "ncore": (
            NC_RUN,
            [],
            [("seq", f"s3://restricted-bucket/ncore/{own}"), ("x", f"s3://restricted-bucket/ncore/{other}")],
        ),
        "ncore-export": (
            X1,
            [("ncore", NC_RUN)],
            [("copy", f"s3://gpu-bucket/ncore/{own}"), ("x", f"s3://gpu-bucket/ncore/{other}")],
        ),
    }
    for d, (rid, parents, outs) in cases.items():
        doc = json.loads(run_json(d, rid, parents=parents))
        doc["outputs"] = [{"name": n, "uri": u} for n, u in outs]
        fake.s3["restricted"].objects[layout.run_prefix(d, rid, "restricted") + "run.json"] = json.dumps(doc).encode()
        assert [x["name"] for x in ui.App(fake).lineage("restricted", d, rid)["outputs"]] == [outs[0][0]], d


def test_lineage_follows_a_copy_step_to_its_source_run(fake):
    """Copy steps leave no run.json parent: `data sync-ncore`'s datasets/ncore/<x>/<run>/ resolves to the Transfer run and
    the export's models/alpasim/alpamayo-edge/<run>/ to the export run, only when that run's run.json exists. Back
    down, an export run lists the runs that read its copy; without run.json inputs, a search read its example and hits."""
    gpu = fake.s3["gpu"].objects

    def reader(d, rid_, *uris):
        doc = json.loads(run_json(d, rid_))
        doc["inputs"] = [{"name": "dataset", "uri": u} for u in uris]
        gpu[f"{run_key(d, rid_)}run.json"] = json.dumps(doc).encode()

    reader(
        "nurec",
        N_TR,
        f"s3://gpu-bucket/datasets/ncore/seq0/{R_XFER}/",
        f"s3://gpu-bucket/datasets/ncore/seq0/{ulid_run(90)}/",
    )
    reader("alpasim", S_EDGE, f"s3://gpu-bucket/models/alpasim/alpamayo-edge/{X1}/alpamayo_edge.whl")
    gpu[f"{run_key('alpamayo-export', X1)}run.json"] = run_json("alpamayo-export", X1)
    app = ui.App(fake)
    up = lambda d, rid: [(x["b"], x["dir"], x["run_id"], x["via"]) for x in app.lineage("gpu", d, rid)["up"][0]["runs"]]  # noqa: E731
    assert up("nurec", N_TR) == [
        ("gpu", "transfer", R_XFER, f"{CLI} data sync-ncore")
    ]  # the other has no run.json: no parent
    assert up("alpasim", S_EDGE) == [("gpu", "alpamayo-export", X1, "copied to models/alpasim/")]
    # the page cannot open models/ (not an allowed prefix): the location is text, not a link
    assert app.lineage("gpu", "alpasim", S_EDGE)["inputs"] == [
        {"name": "dataset", "uri": f"s3://gpu-bucket/models/alpasim/alpamayo-edge/{X1}/alpamayo_edge.whl"}
    ]
    # its reader's line names what it read from the copy
    assert [(x["run_id"], x["to"]) for x in app.lineage("gpu", "alpamayo-export", X1)["down"][0]["runs"]] == [
        (S_EDGE, [{"id": f"gpu/alpamayo-export/{X1}", "role": "dataset", "say": "Dataset"}])
    ]
    # a search: the example clip in and the hits that pass pipeline run's check out
    ex, hit = ck(2, 0, "front"), ck(3, 1, "rear")
    lake_clips(fake, ex, hit)
    search_run(fake, SQ, search_result(example=ex, hits=[search_hit("raw/d3/x.mp4", 0.9), search_hit(hit, 0.8)]))
    sq = ui.App(fake).lineage("lake", "search-query", SQ)
    assert [(x["key"], x["kind"]) for x in sq["inputs"]] == [(ex, "video")]
    assert [(x["name"], x["key"]) for x in sq["outputs"]] == [("hit:2", hit)]


def test_the_browse_lookup_lists_existing_ids_read_only(server, fake):
    """GET /api/lookup (without --operate) lists what the console already reads, newest first, in the form the key
    takes."""

    def entries(kind):
        r, body = request(server, "GET", f"/api/lookup?kind={kind}")
        assert r.status == 200, body
        return [e["value"] for e in json.loads(body)["entries"]]

    clip = ck(1, 0)
    fake.s3["lake"].objects[clip] = b"clip"
    nurec = entries("run:nurec")
    assert set(nurec) == {R_DONE, R_SFN, R_DIRECT} and nurec[-1] == R_DONE
    assert entries("scene") == [f"s3://gpu-bucket/{P_DONE}output/a/artifacts/last.usdz"]
    # Search's example clip: a lake key of the layout's clip form only, as QUERY_CLIP= takes it
    assert set(entries("clip")) == {"s3://lake-bucket/clips/d1/a/clip_000.mp4", f"s3://lake-bucket/{clip}"}
    assert entries("search-clip") == [clip]
    # Search's setup inputs: the sources of clips/, the vehicle and rig revision IDs of the catalogue (key names), in
    # the setup field's form only
    for key in ("catalog/vehicles/van-01.json", "catalog/rig-revisions/rig1-r02.json", "catalog/rig-revisions/x.json"):
        fake.s3["lake"].objects[key] = b"{}"
    assert (entries("search-source"), entries("search-vehicle"), entries("search-rig")) == (
        ["own"],
        ["van-01"],
        ["rig1-r02"],
    )
    assert ui.RUNNER_CLIPS["nurec"] in entries("clip-id")  # the runner's default clip (run_nurec.sh)
    # NCore: an ncore-export copy is listed; a sample set of `data samples --sequence-s3` under ncore/datasets/ is not
    copy, rid = "ncore/source=own/drive_id=d1/", ulid_run(5)
    fake.s3["gpu"].objects[f"{copy}run_id={rid}/sequence/seq.json"] = b"{}"
    fake.s3["gpu"].objects[f"{copy}run_id={rid}/checks/checks.json"] = b"{}"
    fake.s3["gpu"].objects["ncore/datasets/set1/seqA/sequence/seq.json"] = b"{}"
    assert entries("dataset:ncore") == [f"s3://gpu-bucket/{copy}run_id={rid}/sequence/"]
    ui.stages.validate_params("alpasim", {"NUREC_RUN": nurec[-1]})
    r, _ = request(server, "GET", "/api/lookup?kind=raw")
    assert r.status == 400
    allowed = {
        "get_parameter",
        "get_parameters",
        "list_objects_v2",
        "get_object",
        "head_object",
        "list_executions",
        "describe_instances",
        "list_jobs",
        "get_caller_identity",
    }  # the last: the account ID the responses mask
    assert {name for _, name in fake.calls} <= allowed


def test_browse_rigs_lists_only_rig_revisions_when_a_rig_filter_takes_a_rig_id(fake, monkeypatch):
    # Every key of catalog/rig-revisions/ is a revision: Browse rigs lists the key names of the revision rule
    # (clip_index.RIG_RE), also when the rig field's pattern takes a rig ID alone (rig1). Vehicle keeps its pattern
    for key in (
        "catalog/rig-revisions/rig1-r01.json",
        "catalog/rig-revisions/xy.json",
        "catalog/rig-revisions/rig1.json",
    ):
        fake.s3["lake"].objects[key] = b"{}"
    fake.s3["lake"].objects["catalog/vehicles/van-01.json"] = b"{}"
    wide = r"[a-z0-9][a-z0-9-]{1,31}(?:-r[0-9]{2})?"
    fields = [{**f, "pattern": wide} if f["field"] == "rig" else f for f in ui.lib_search.setup_fields()]
    monkeypatch.setattr(ui.lib_search, "setup_fields", lambda: fields)
    app = ui.App(fake)
    assert [e["value"] for e in app.lookup("search-rig")["entries"]] == ["rig1-r01"]
    assert [e["value"] for e in app.lookup("search-vehicle")["entries"]] == ["van-01"]


def test_relaunch_maps_transfer_curate_and_free_text_values():
    clip = "01234567-89ab-cdef-0123-456789abcdef"
    hf = {"uri": f"hf://datasets/nvidia/x/clips/{clip}/", "name": f"clip:{clip}"}
    one = ui.relaunch(
        "transfer",
        {
            "params": {
                "presets": "real2real_rain",
                "ncore_start_s": "0",
                "prompt_text": "a wet road...",
                "ncore_camera": "camera_front_wide_120fov",
                "quality_gate_status": "passed",
                "guardrails": "on",
                "ncore_sdk": "nvidia-ncore==19.8.0",
            },
            "inputs": [hf],
        },
    )
    assert one["params"] == {
        "PRESET": "real2real_rain",
        "NCORE_START_S": "0",
        "PROMPT_TEXT": "a wet road...",
        "NCORE_CAMERA": "camera_front_wide_120fov",
        "CLIP_ID": clip,
        "INPUT": "ncore",
    }
    ui.stages.validate_params("transfer", one["params"])
    # a clips run (INPUT=clips) records its clips as clip:<id> too: they are not CLIP_IDs
    # an NCORE_OUT=1 run of an NCORE_S3 sequence from the operator's drives relaunches with NCORE_OUT=1; the default 0
    # is not filled
    own = {
        "params": {"presets": "a", "ncore_start_s": "40", "ncore_camera": "camera_front_wide_120fov", "ncore_out": "1"},
        "inputs": [{"uri": "s3://gpu-bucket/datasets/ncore/own/", "name": "ncore"}],
    }
    back = ui.relaunch("transfer", own)["params"]
    assert back["NCORE_OUT"] == "1" and back["NCORE_S3"] == "s3://gpu-bucket/datasets/ncore/own/"
    ui.stages.validate_params("transfer", back)
    own["params"]["ncore_out"] = "0"
    assert "NCORE_OUT" not in ui.relaunch("transfer", own)["params"]
    # the LiDAR of a LiDAR depth control goes back with its NCORE_S3 sequence; a PhysicalAI-AV CLIP_ID run records the
    # one LiDAR of its clip too, and NCORE_LIDAR does not apply to it
    lidar = {"ncore_control": "lidar", "ncore_lidar": "lidar_top_360fov"}
    back = ui.relaunch("transfer", {**own, "params": {**own["params"], **lidar}})["params"]
    assert back["NCORE_LIDAR"] == "lidar_top_360fov" and back["NCORE_CONTROL"] == "lidar"
    ui.stages.validate_params("transfer", back)
    hf_back = ui.relaunch("transfer", {"params": {"ncore_camera": "camera_front_wide_120fov", **lidar}, "inputs": [hf]})
    assert hf_back["params"]["CLIP_ID"] == clip and "NCORE_LIDAR" not in hf_back["params"]
    ui.stages.validate_params("transfer", hf_back["params"])
    # nor to an NCORE_S3 sequence whose control is not a LiDAR one
    preset = ui.relaunch("transfer", {**own, "params": {**own["params"], **lidar, "ncore_control": "preset"}})["params"]
    assert preset["NCORE_S3"] and "NCORE_LIDAR" not in preset
    ui.stages.validate_params("transfer", preset)
    c3 = {"params": {"mode": "transfer", **lidar}, "inputs": own["inputs"]}
    assert ui.relaunch("cosmos3", c3)["params"]["NCORE_LIDAR"] == "lidar_top_360fov"
    c3_hf = ui.relaunch("cosmos3", {"params": {"mode": "transfer", **lidar}, "inputs": [hf]})
    assert c3_hf["stage"] == "cosmos3-transfer" and "NCORE_LIDAR" not in c3_hf["params"]
    clips = ui.relaunch(
        "transfer",
        {"params": {"presets": "a"}, "inputs": [{"uri": "s3://gpu-bucket/clips/d1/a.mp4", "name": "clip:d1_a"}]},
    )
    assert clips["params"] == {"PRESET": "a"}
    mv = ui.relaunch(
        "transfer",
        {
            "params": {"multiview_checkpoint": "nvidia/x", "presets": "a", "mv_chunks": "1", "quality_gate": "1"},
            "inputs": [{"uri": "s3://gpu-bucket/datasets/ncore/c/", "name": "ncore"}],
        },
    )
    assert mv["stage"] == "transfer-mv"
    assert mv["params"] == {"PRESET": "a", "MV_CHUNKS": "1", "NCORE_S3": "s3://gpu-bucket/datasets/ncore/c/"}
    ui.stages.validate_params("transfer-mv", mv["params"])
    mv_lidar = {"multiview_checkpoint": "nvidia/x", "ncore_lidar": "lidar_top_360fov"}
    ncore_c = [{"uri": "s3://gpu-bucket/datasets/ncore/c/", "name": "ncore"}]
    mv_back = ui.relaunch("transfer", {"params": mv_lidar, "inputs": ncore_c})
    assert mv_back["stage"] == "transfer-mv" and mv_back["params"]["NCORE_LIDAR"] == "lidar_top_360fov"
    ui.stages.validate_params("transfer-mv", mv_back["params"])
    assert "NCORE_LIDAR" not in ui.relaunch("transfer", {"params": mv_lidar, "inputs": [hf]})["params"]
    cur = ui.relaunch(
        "curate",
        {
            "params": {
                "splitting_algorithm": "transnetv2",
                "embedding_algorithm": "cosmos-embed1-224p",
                "captioning_algorithm": "off",
                "limit": "0",
                "extra_args": "--x 1",
            }
        },
    )
    assert cur["params"] == {
        "SPLIT_ALGO": "transnetv2",
        "EMBED_ALGO": "cosmos-embed1-224p",
        "CAPTION": "0",
        "LIMIT": "0",
    }
    assert cur["named"] == [
        {
            "key": "CURATE_ARGS",
            "value": "--x 1",
            "why": "free text, so it is not filled in: check it before you add it",
            "note": ui.FREE_FORM_NOTE,
            "shown": "--x 1",
        }
    ]
    assert ui.relaunch("curate", {"params": {"captioning_algorithm": "cosmos_r2"}})["params"] == {
        "CAPTION_ALGO": "cosmos_r2"
    }
    nre = ui.relaunch("nurec", {"params": {"nre_config": "configs/apps/x.yaml"}})
    assert nre["params"] == {} and [n["key"] for n in nre["named"]] == ["NRE_CONFIG"]
    # '..' is refused only where it is a location (S3, paths, run references); free text keeps it
    sim = ui.relaunch("alpasim", {"params": {"nav_text": "turn left.. then stop", "scene_edit": "1"}})
    assert sim["params"] == {"NAV_TEXT": "turn left.. then stop", "SCENE_EDIT": "1"}
    assert ui.relaunch("alpagym", {"params": {"local_usdz_dir": "/mnt/../etc", "experiment": "a..b"}})["params"] == {
        "EXPERIMENT": "a..b"
    }
    # LOCAL_USDZ_DIR goes into the AlpaSim wizard's Hydra overrides: a run.json value with a space is not filled
    assert ui.relaunch("alpagym", {"params": {"local_usdz_dir": "/data/usdz wizard.run_mode=SERVER"}})["params"] == {}


def test_the_launch_link_names_terminal_only_keys_without_sending_them():
    js = page_js(ui)
    body = js[js.index("function launchLike(rl, src)") :]
    body = body[: body.index("\n}\n")]
    # filled keys as KEY=VALUE lines, terminal-only keys as comment lines, which parseParams skips: each key's value on
    # a # line of its own under its reason, so the note under the key's field on Launch can name it (sourceNotes; the
    # lines: test_each_left_out_key_shows_commented_out_under_its_reason)
    assert (
        "`${k}=${v}`" in body
        and "(rl.named || []).flatMap(namedLines)" in body
        and "launchLike(r.relaunch, [b, dir, id])" in js
    )
    assert 'if (!line || line.startsWith("#")) return;' in js


# --- chart a CSV with a step or time column -----------------------------------------------------------------------
GPU_CSV = (
    "timestamp, index, memory.used [MiB], memory.total [MiB], utilization.gpu [%]\n"
    "2026/10/30 09:00:00.123, 0, 1234 MiB, 46068 MiB, 87 %\n"
    "2026/10/30 09:00:00.125, 1, 1000 MiB, 46068 MiB, [N/A]\n"
)


def test_a_csv_with_a_step_or_time_column_can_be_charted():
    gpu = ui.csv_chart(GPU_CSV)
    assert gpu == {
        "x": 0,
        "time": True,
        "group": 1,
        "series": [2, 3, 4],
        "sep": ",",
        "header": ["timestamp", "index", "memory.used [MiB]", "memory.total [MiB]", "utilization.gpu [%]"],
    }
    lightning = ui.csv_chart("epoch,step,train_loss,val_loss\n0,0,1.5,\n0,10,1.2,\n0,10,,1.3\n")
    assert (lightning["x"], lightning["time"], lightning["group"], lightning["series"]) == (1, False, None, [2, 3])
    assert ui.csv_chart('"step"\t"reward"\n1\t0.5\n', "\t")["series"] == [1]
    for text in (
        "name,comment\na,b\n",  # no step or time column
        "step,phase\n1,warmup\n",  # nothing numeric
        "step,loss\n",  # header only
        "step,loss\n1,0.5",  # the only row is not finished (no newline yet)
        "",
    ):
        assert ui.csv_chart(text) is None, text


def test_run_files_carry_their_chart_columns_from_a_short_ranged_read(fake):
    fake.s3["gpu"].objects.update({f"{P_GYM}gpu.csv": GPU_CSV.encode(), f"{P_GYM}notes.csv": b"name,comment\na,b\n"})
    ranges = []
    real = fake.s3["gpu"].get_object

    def get_object(Bucket, Key, Range=None):
        ranges.append((Key, Range))
        return real(Bucket, Key, Range)

    fake.s3["gpu"].get_object = get_object
    app = ui.App(fake)
    files = {o["key"].rsplit("/", 1)[-1]: o for o in app.run("alpagym", R_GYM)["files"]}
    assert (
        files["gpu.csv"]["chart"]["x"] == 0 and "chart" not in files["notes.csv"] and "chart" not in files["run.json"]
    )
    assert (f"{P_GYM}gpu.csv", f"bytes=0-{ui.CHART_PEEK - 1}") in ranges
    listing = app.list_prefix("gpu", f"{P_GYM}", delimiter=False, limit=ui.MAX_LIST, ttl=10)
    assert all("chart" not in o for o in listing["objects"])  # the cached listing is not changed

    def refused(Bucket, Key, Range=None):
        raise ClientError("AccessDenied")

    fake.s3["gpu"].get_object = refused
    assert ui.App(fake).chart_header("gpu", f"{P_GYM}gpu.csv") is None  # no button, and the run page still loads


def test_a_running_run_says_its_runners_newest_phase_from_the_log_tail(fake):
    # Now: the last "[PHASE +Ns] <step>" line of the log's tail (redacted), only while the run runs
    log = f"{P_DIRECT}nurec.log"
    fake.s3["gpu"].objects[log] = (
        b"[PHASE +0s] start\n" + b"x" * ui.PHASE_PEEK + b"\n[PHASE +60s] setup: uv + deps\n"
        b"[PHASE +90s 10:01:30] fetch hf_" + b"a" * 24 + b"\npip output\n"
    )
    ranges = []
    real = fake.s3["gpu"].get_object

    def get_object(Bucket, Key, Range=None):
        ranges.append((Key, Range))
        return real(Bucket, Key, Range)

    fake.s3["gpu"].get_object = get_object
    app = ui.App(fake)
    assert app.run("nurec", R_DIRECT)["phase_now"] == "fetch hf_…(redacted)"
    assert (log, f"bytes=-{ui.PHASE_PEEK}") in ranges
    fake.s3["gpu"].objects[f"{P_DONE}nurec.log"] = b"[PHASE +5s] train\n"
    assert "phase_now" not in app.run("nurec", R_DONE)  # finished: nothing is read
    assert (f"{P_DONE}nurec.log", f"bytes=-{ui.PHASE_PEEK}") not in ranges


def test_a_csv_index_is_a_gpu_only_on_a_time_axis_with_few_values():
    # pandas' df.reset_index().to_csv(): 'index' is the row number, so it is neither a line per row nor a series
    pandas = ui.csv_chart("index,step,loss\n" + "".join(f"{i},{i * 10},{1 / (i + 1)}\n" for i in range(200)))
    assert (pandas["x"], pandas["group"], pandas["series"]) == (1, None, [2])
    many = ui.csv_chart("timestamp,index,util\n" + "".join(f"2026/10/30 09:00:{i:02d},{i},5\n" for i in range(40)))
    assert many["group"] is None and many["series"] == [2]
    assert ui.csv_chart(GPU_CSV)["group"] == 1
    # the number pattern does not backtrack on a long run of digits (a cell a run container wrote)
    t = time.monotonic()
    assert not ui._NUM_CELL.match("1" * 200_000 + "x")
    assert time.monotonic() - t < 0.5
    assert all(ui._NUM_CELL.match(v) for v in ("1", "1.", "1.5", ".5", "-2e3", "45 %", "100 MiB", "250W", "1500 MHz"))


def test_a_chart_header_is_read_only_for_a_key_the_text_api_takes_and_briefly_while_live(fake):
    fake.s3["gpu"].objects.update({f"{P_GYM}gpu.csv": GPU_CSV.encode(), f"{P_GYM}a\nb.csv": GPU_CSV.encode()})
    keys = []
    real = fake.s3["gpu"].get_object

    def get_object(Bucket, Key, Range=None):
        keys.append(Key)
        return real(Bucket, Key, Range)

    fake.s3["gpu"].get_object = get_object
    app = ui.App(fake)
    files = {o["key"]: o for o in app.run("alpagym", R_GYM)["files"]}
    assert "chart" not in files[f"{P_GYM}a\nb.csv"] and f"{P_GYM}a\nb.csv" not in keys
    assert files[f"{P_GYM}gpu.csv"]["chart"]["group"] == 1
    csv = files[f"{P_GYM}gpu.csv"]
    # a finished run's header: kept for good under the file's size and time
    assert app.cache._d[("chart", "gpu", csv["key"], csv["size"], csv["modified"])][2] == ui.KEEP
    app.chart_header("gpu", run_key("alpagym", ru("g2"), "gpu.csv"), live=True)
    fake.s3["gpu"].objects[run_key("alpagym", ru("g3"), "gpu.csv")] = GPU_CSV.encode()
    assert app.chart_header("gpu", run_key("alpagym", ru("g3"), "gpu.csv"), live=True)["x"] == 0
    assert (
        app.cache._d[("chart", "gpu", run_key("alpagym", ru("g3"), "gpu.csv"))][2] == 60
    )  # a CSVLogger may widen it mid-run


PARSE_CSV_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const CHART_OPEN"), js.indexOf("function dropCsvCharts"));
const {parseCsv} = new Function(part + "; return {parseCsv};")();
const out = {};
const pts = (p) => p.cols.map((c) => ({title: c.title, lines: c.lines.map((l) => ({name: l.name, n: l.points.length,
  nulls: l.points.filter((q) => q.y === null).length}))}));
// nvidia-smi gpu.csv: two GPUs, a sample every 30 s for 3 h
const gh = ["timestamp", "index", "memory.used [MiB]", "utilization.gpu [%]"];
let g = gh.join(", ") + "\n";
for (let s = 0; s < 360; s++) for (let i = 0; i < 2; i++) {
  const t = new Date(Date.UTC(2026, 9, 30, 9, 0, 0) + s * 30000).toISOString().slice(0, 19).replace("T", " ").replace(/-/g, "/");
  g += `${t}.123, ${i}, ${1000 + s + i} MiB, ${(s * 7 + i) % 100} %\n`;
}
let p = parseCsv(g, {x: 0, time: true, group: 1, series: [2, 3], header: gh, sep: ","}, false);
out.gpu = {cols: pts(p), xTitle: p.xTitle, group: p.group, xMax: p.xMax};
// PyTorch Lightning CSVLogger: train rows leave val_* empty, one validation row per epoch leaves train_loss empty
const lh = ["epoch", "step", "train_loss", "val_loss", "val_acc"];
let l = lh.join(",") + "\n";
for (let e = 0; e < 4; e++) {
  for (let s = 0; s < 5; s++) l += `${e},${e * 50 + s * 10 + 9},${(2 - e * 0.3 - s * 0.02).toFixed(3)},,\n`;
  l += `${e},${e * 50 + 49},,${(1.5 - e * 0.2).toFixed(3)},${(0.5 + e * 0.1).toFixed(2)}\n`;
}
p = parseCsv(l, {x: 1, time: false, group: null, series: [2, 3, 4], header: lh, sep: ","}, false);
out.lightning = pts(p);
// pandas' reset_index(): 'index' is the row number, sent as a group by an older server: one line, not one per row
const ih = ["index", "step", "loss"];
let ix = ih.join(",") + "\n";
for (let i = 0; i < 2000; i++) ix += `${i},${i * 10},${1 / (i + 1)}\n`;
let t0 = Date.now();
p = parseCsv(ix, {x: 1, time: false, group: 0, series: [2], header: ih, sep: ","}, false);
out.pandas = {cols: pts(p), group: p.group, ms: Date.now() - t0};
// a long run of digits in one cell, inside and past the line limit
t0 = Date.now();
p = parseCsv("step,loss\n1,0.5\n2,0.4\n3," + "9".repeat(3000) + "x\n4," + "9".repeat(200000) + "x\n",
  {x: 0, time: false, group: null, series: [1], header: ["step", "loss"], sep: ","}, false);
out.long = {rows: p.n, cols: pts(p), ms: Date.now() - t0};
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_page_parses_gpu_and_lightning_csvs_into_drawable_lines(tmp_path):
    script = tmp_path / "parse_csv.mjs"
    script.write_text(PARSE_CSV_JS)
    page = tmp_path / "page.js"  # the page's modules as one text (the CSV block sits in js/graphs.js)
    page.write_text(page_js(ui))
    r = subprocess.run(["node", str(script), str(page)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    gpu = out["gpu"]
    assert gpu["group"] == 1 and [c["title"] for c in gpu["cols"]] == ["memory.used [MiB]", "utilization.gpu [%]"]
    assert all(
        [x["name"] for x in c["lines"]] == ["0", "1"] and all(x["n"] == 360 for x in c["lines"]) for c in gpu["cols"]
    )
    assert 2.9 < gpu["xMax"] < 3  # past 2 h: hours
    # every value of an interleaved column is a point (no nulls between them), so each line is drawn joined
    lightning = {c["title"]: c["lines"][0] for c in out["lightning"]}
    assert lightning == {
        "train_loss": {"name": "", "n": 20, "nulls": 0},
        "val_loss": {"name": "", "n": 4, "nulls": 0},
        "val_acc": {"name": "", "n": 4, "nulls": 0},
    }
    # one line, thinned to CHART_POINTS
    assert out["pandas"]["group"] is None and out["pandas"]["cols"][0]["lines"] == [{"name": "", "n": 1001, "nulls": 0}]
    assert out["pandas"]["ms"] < 2000
    assert out["long"]["rows"] == 3 and out["long"]["cols"][0]["lines"][0]["n"] == 2 and out["long"]["ms"] < 1000


def test_a_chart_header_is_shown_through_the_account_mask():
    # the header the server peeked at is shown through the account mask, as the body is
    assert "header: o.chart.header.map((x) => mask(x))" in page_js(ui)


# --- 'Open in tracker' --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "https://mlflow.example.com/#/experiments/7?searchFilter=tags.%60pai.run_id%60%20%3D%20%27{run_id}%27",
        "https://tracker.example.com/acme/physical-ai/runs/{run_id}",
        "https://tracker.example.org/projects/*/experiments?q={dir}-{run_id}&a=1",
        # a self-hosted MLflow on this computer's loopback (`track log --tracking-uri http://127.0.0.1:<port>`, often an SSM
        # port forward: docs/deploy-and-run.md "Experiment tracking")
        "http://127.0.0.1:5000/#/experiments/1?searchFilter=tags.%60pai.run_id%60%20%3D%20%27{run_id}%27",
        "http://localhost:5000/runs/{run_id}",
    ],
)
def test_a_tracker_template_takes_https_and_the_run_s_folder_names_only(url):
    assert ui.tracker_template(url) == url
    link = ui.tracker_link(url, "nurec", R_SFN)
    assert "{" not in link and R_SFN in link
    assert link.startswith(("https://", "http://127.0.0.1:", "http://localhost:"))


@pytest.mark.parametrize(
    "url",
    [
        "http://mlflow.example.com/runs/{run_id}",  # https, or http on the loopback with a port only
        "http://127.0.0.1/runs/{run_id}",  # no port
        "http://127.0.0.1:5000@evil.example/{run_id}",
        "http://localhost.evil.example:5000/{run_id}",
        "http://127.0.0.1:99999/{run_id}",
        "https://mlflow.example.com/runs/",  # no placeholder
        "https://mlflow.example.com/runs/{run_uri}",  # a bucket name would go to the tracker's host
        "https://mlflow.example.com/{run_id}/{stage}",
        "https://{dir}.tracker.example.com/{run_id}",  # a folder name would choose the host
        "https://user:pass@tracker.example.com/{run_id}",  # pragma: allowlist secret  credentials in a URL: refused
        "https://tracker.example.com/{run_id} x",
        'https://tracker.example.com/{run_id}"onclick',
        "https://tracker.example.com/{run_id}}",
        "javascript:alert(1)//{run_id}",
    ],
)
def test_a_tracker_template_is_refused_at_start_up(url, monkeypatch):
    with pytest.raises(ValueError):
        ui.tracker_template(url)

    def never(*_a, **_k):  # were the template let through, serve() would make its session and listen
        raise AssertionError("serve() went past the template")

    monkeypatch.setattr(core_aws, "session", never)
    monkeypatch.setattr(ui_server, "Server", never)
    with pytest.raises(ValueError, match="^the template"):  # before any AWS call
        ui.serve(Env("us-east-2", "us-east-2", None), tracker=url)


def test_the_run_page_gets_a_tracker_link_only_when_pai_ui_has_a_template(fake):
    fake.s3["gpu"].objects[f"{P_SIM}run.json"] = json.dumps(
        {**json.loads(run_json("alpasim", R_SIM)), "tracker_url": "https://evil.example/{run_id}"}
    ).encode()
    assert ui.App(fake).run("alpasim", R_SIM)["tracker"] is None  # a URL in a run file is never used
    app = ui.App(fake, tracker=ui.tracker_template("https://tracker.example.com/acme/pai/runs/{run_id}?folder={dir}"))
    assert app.run("alpasim", R_SIM)["tracker"] == f"https://tracker.example.com/acme/pai/runs/{R_SIM}?folder=alpasim"


# --- desktop path and command -------------------------------------------------------------------------------------
def test_a_desktop_path_goes_into_a_command_only_in_the_letters_the_desktop_tools_take():
    # the path rule is pai-ui's and pai-usdz's, so a path goes into a command without quotes; a path outside it gets
    # no Copy and no command. The map warning goes with Lichtblick and rerun
    js = page_js(ui)
    bin_dir = ROOT / "scripts/desktop/bin"
    assert "[A-Za-z0-9._/@+=-]+" in js[js.index("const DESK_PATH_OK") : js.index("const DESK_FILES")]
    assert '[[ "$F" =~ ^[A-Za-z0-9._/@+=-]+$ ]]' in (bin_dir / "pai-ui").read_text()
    assert '[[ "$SRC" =~ ^s3://[a-z0-9.-]+/[A-Za-z0-9._/@+=-]+\\.usdz$ ]]' in (bin_dir / "pai-usdz").read_text()
    desk = js[js.index("function deskButton(b, o, name) {") :]
    desk = desk[: desk.index("\n}\n")]
    assert "safe ? copyCmd(path) :" in desk and "safe && f.cmds ?" in desk and desk.count("copyCmd(") == 3
    block = js[js.index("const DESK_FILES = [") :]
    assert block[: block.index("\n];")].count("do not use it over confidential drives") == 2


# --- packaging ----------------------------------------------------------------------------------------------------
def test_every_rendered_reason_goes_through_the_account_mask():
    # Batch and container reasons quote ARNs (ResourceInitializationError, AccessDenied); the server keeps ARNs whole for
    # links, so the page must mask a reason before it shows one
    js = page_js(ui)
    raw = re.findall(r"text: [\w.]*reason\b", js)
    assert not raw, raw
    assert re.search(r"maskErr\(j\.reason\)", js) and re.search(r"maskErr\(s\.latest\.reason\)", js)


def test_a_job_environment_value_goes_through_the_account_mask():
    # The server removes only secrets from a Batch job's environment; its bucket names and ARNs hold the account ID
    js = (ui.STATIC / "js" / "run.js").read_text()
    env = js[js.index("const envValue") : js.index("const envText")]
    assert "const shown = maskErr(e.shown ?? e.value);" in env
    assert "monoLink(href, shown)" in env and "code(shown)" in env


def test_a_job_environment_shows_the_account_id_masked_also_inside_a_name(fake, monkeypatch):
    """The operator's own bucket name holds the account ID inside a name, which mask_known keeps whole for links and
    Copy all: the server's shown form masks it there too."""
    own = f"acme-{ACCOUNT}-data"
    reader = ui.Reader  # lib.reader.Reader: the job that App.job adds the shown form to
    job = {"environment": [{"name": "OWN_BUCKET", "value": own}], "log": f"read s3://{own}/raw/a.mp4"}
    monkeypatch.setattr(reader, "job", lambda self, job_id: job)
    app = ui.App(fake)
    app.accounts.add(ACCOUNT)
    got = app.job("j-1")
    ((e,), log) = got["environment"], got["log"]
    assert e["value"] == own and e["shown"] == f"acme-••••••••{ACCOUNT[-4:]}-data"
    assert ACCOUNT not in log and f"acme-••••••••{ACCOUNT[-4:]}-data" in log  # the log is only shown


def test_static_page_builds_the_dom_without_html_strings():
    js = re.sub(r"^\s*//.*$", "", page_js(ui), flags=re.M)  # comment lines
    for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert bad not in js, bad
    # The page keeps nothing in browser storage and exports no chart image
    for bad in ("localStorage", "sessionStorage", "indexedDB", "caches.open", "serviceWorker", "toBase64Image"):
        assert bad not in js, bad
    html = (ROOT / "bin/pipeline-ui/index.html").read_text()
    # no inline script: the app.js module last, before it only the pinned bundled libraries (ui.VENDOR_JS), each at most once
    tags = re.findall(r"<script[^>]*>", html)
    assert tags[-1:] == ['<script type="module" src="/app.js">'] and len(tags) == len(set(tags))
    assert set(tags[:-1]) <= {f'<script src="/vendor/{n}" defer>' for n in ui.VENDOR_JS}, tags
    assert html.count("</script>") == len(tags) and not re.search(r"<script[^>]*>[^<]", html)
    assert "http://" not in html and "https://" not in html


def test_the_ui_installs_with_the_cli_at_the_boto3_pin():
    # the UI installs with the CLI (pip install -e .): boto3 at the pin of stacks/pins.py
    deps = re.search(r"^dependencies = \[(.*)\]$", (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert f'"{pins.BOTO3}"' in deps and not (ROOT / "requirements-ui.txt").exists()


# --- desktop and tracking hand-offs ---------------------------------------------------------------------------------
def test_run_pages_name_the_desktop_commands_that_take_the_run(fake):
    """On the desktop: the desktop tools that take a run (pai-fiftyone, pai-mcap, quality_gate.py calibrate), built from
    a run ID the tools take and the listed files only, on a finished run whose folder holds what the tool reads."""
    g = fake.s3["gpu"].objects
    for rid, status in (
        (ru("al1"), "SUCCEEDED"),
        (ru("al-pts"), "SUCCEEDED"),
        (ru("al-part"), "SUCCEEDED"),
        (ru("al-run"), "RUNNING"),
    ):
        g[run_key("autolabel", rid, "run.json")] = run_json("autolabel", rid, status=status)
        for f in ("manifest.json", "cuboids.json", "detections.jsonl")[: 2 if rid == ru("al-part") else 3]:
            g[run_key("autolabel", rid, f)] = b"{}"
    pts = json.loads(g[run_key("autolabel", ru("al-pts"), "run.json")])
    g[run_key("autolabel", ru("al-pts"), "run.json")] = json.dumps(
        {**pts, "inputs": [{"name": "points", "uri": "s3://gpu-bucket/datasets/p/"}]}
    ).encode()
    app = ui.App(fake)
    desk = app.run("autolabel", ru("al1"))["desktop"]
    assert [c for _, c in desk["cmds"]] == [f"pai-fiftyone load {ru('al1')}", f"pai-mcap {ru('al1')}"] and desk[
        "review"
    ]
    # pai-fiftyone load refuses a POINTS_S3 run; a file it reads is missing; still running
    assert [app.run("autolabel", r)["desktop"] for r in (ru("al-pts"), ru("al-part"), ru("al-run"))] == [None] * 3
    # overlay videos at the root of an annotation run; a search's result.json in the data lake
    g[run_key("annotation", ru("an1"), "run.json")] = run_json("annotation", ru("an1"))
    g[run_key("annotation", ru("an1"), "camera_front_wide_120fov.mp4")] = b"v"
    g[run_key("annotation", ru("an2"), "run.json")] = run_json("annotation", ru("an2"))
    assert app.run("annotation", ru("an1"))["desktop"]["cmds"][0][1] == f"pai-fiftyone videos {ru('an1')}"
    assert app.run("annotation", ru("an2"))["desktop"] is None
    search_run(fake, SQ, search_result(hits=[search_hit("clips/d2/f/c0.mp4", 0.9)]))
    desk = app.run("search-query", SQ, "lake")["desktop"]
    assert [c for _, c in desk["cmds"]] == [f"pai-fiftyone search-load {SQ}"]
    assert "[stages.search] enabled = true" in desk["note"] and "[storage] data_lake_read = true" in desk["note"]
    # a Transfer batch child: its variants (the batch's execution name) and the outputs of a run that the gate scored
    batch = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-transfer"
    fake.ssm.params["/pai-auto/orchestration/transfer-state-machine-arn"] = batch
    child = ulid_run(41, 0)
    name = f"transfer-{ulid_run(42, 0)}"
    fake.others["stepfunctions"].executions[batch] = [
        {
            "name": name,
            "status": "SUCCEEDED",
            "startDate": T0,
            "input": json.dumps({"jobs": [{"clips": "s3://gpu-bucket/clips/d1/a.mp4", "run_id": child}]}),
            "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-transfer:{name}",
        }
    ]
    g.update(
        {
            run_key("transfer", child, "run.json"): run_json("transfer", child),
            run_key("transfer", child, "scores/snow/c0.json"): b"{}",
            run_key("transfer", child, "outputs/snow/c0.mp4"): b"v",
        }
    )
    app = ui.App(fake)
    assert [c for _, c in app.run("transfer", child)["desktop"]["cmds"]] == [
        f"pai-fiftyone variants {name}",
        f"/mnt/runs/{run_key('transfer', child)[len('runs/') :]}outputs/",
    ]
    assert app.run("transfer", R_XFER)["desktop"] is None  # no scores/: the gate did not run
    # the commands are the tools' own: their sub-commands, argument rules and the variables the desktop's shell sets
    bin_dir = ROOT / "scripts/desktop/bin"
    fo, frames = (bin_dir / "pai-fiftyone").read_text(), (ROOT / "scripts/desktop/lib/frames.sh").read_text()
    assert all(re.search(rf"^  {c}\) shift; cmd_", fo, re.M) for c in ("load", "videos", "search-load", "variants"))
    assert "RUN_RE='^[A-Za-z0-9._-]{1,128}$'" in frames and ui.DESK_RUN.pattern == "[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
    assert (
        '[[ "$name" =~ ^[A-Za-z0-9_-]{1,80}$ ]]' in fo and ui.DESK_EXECUTION.pattern == "[A-Za-z0-9][A-Za-z0-9_-]{0,79}"
    )
    assert '"$1" == "s3://$BUCKET/datasets/"*' in frames and "[ $# = 1 ]" in (bin_dir / "pai-mcap").read_text()
    assert 'sp.add_parser("calibrate")' in (ROOT / "scripts/quality_gate.py").read_text()
    setup = (ROOT / "scripts/desktop_setup.sh").read_text()
    assert "PAI_REPO=$REPO" in setup and "export BUCKET=$BUCKET" in setup


def test_a_label_set_page_gives_the_copy_and_then_train_on_these_labels(fake, monkeypatch):
    # pai-fiftyone labels-export writes runs/desktop/labels/<set>/ (labels.json last); the training role reads only
    # datasets/labels/<set>/, which the operator copies. The page compares the two listings, never copies
    monkeypatch.setenv("AWS_PROFILE", "ops")
    g = fake.s3["gpu"].objects
    src, dst = "runs/desktop/labels/set-a/", "datasets/labels/set-a/"
    g.update({src + "labels.json": b'{"sequences": []}', src + "s1/cuboids.json": b"[1]"})
    app = ui.App(fake)
    assert app.browse("gpu", src)["label_set"] == {
        "set": "set-a",
        "dataset": dst,
        "next": [],
        "state": "not_copied",
        "files": 2,
        "copied": 0,
        "command": f"AWS_PROFILE=ops aws s3 cp --recursive s3://gpu-bucket/{src} s3://gpu-bucket/{dst} --region us-east-2",
    }
    g.update({dst + "labels.json": g[src + "labels.json"], dst + "s1/cuboids.json": b"[]"})  # one size differs
    app.cache.clear()
    x = app.browse("gpu", src)["label_set"]
    assert (x["state"], x["copied"], "command" in x, x["next"]) == ("partly", 1, True, [])
    g[dst + "s1/cuboids.json"] = b"[1]"
    app.cache.clear()
    x = app.browse("gpu", src)["label_set"]
    assert x["state"] == "copied" and "command" not in x
    [row] = x["next"]
    assert row == {
        "label": "Train on these labels",
        "stage": "autolabel-train",
        "named": [],
        "params": {"LABELS_S3": f"s3://gpu-bucket/{dst}"},
    }
    ui.stages.check_locations(
        "autolabel-train", ui.stages.validate_params("autolabel-train", row["params"]), "gpu-bucket"
    )
    # an export that stopped before labels.json gets no copy; a datasets/ listing that fails says so
    g["runs/desktop/labels/set-b/s1/cuboids.json"] = b"[1]"
    assert app.browse("gpu", "runs/desktop/labels/set-b/")["label_set"] == {
        "set": "set-b",
        "dataset": "datasets/labels/set-b/",
        "next": [],
        "state": "incomplete",
    }
    s3 = fake.s3["gpu"]
    listing = s3.list_objects_v2

    def denied(**kw):
        if kw["Prefix"].startswith("datasets/labels/"):
            raise ClientError("AccessDenied")
        return listing(**kw)

    s3.list_objects_v2 = denied
    app.cache.clear()
    assert app.browse("gpu", src)["label_set"]["state"] == "unknown"
    # only a set's own folder, with labels-export's names; the S3 calls are listings only
    assert "label_set" not in app.browse("gpu", "runs/desktop/labels/") and "label_set" not in app.browse(
        "gpu", src + "s1/"
    )
    assert not any(ui.LABEL_SET.fullmatch(f"runs/desktop/labels/{n}/") for n in ("..", ".", "a/b", "a b"))
    assert {n for s, n in fake.calls if s == "s3"} == {"list_objects_v2"}
    fo = (ROOT / "scripts/desktop/bin/pai-fiftyone").read_text()
    assert '[[ "$set" =~ ^[A-Za-z0-9._-]{1,128}$ ]] && [[ "$set" =~ [^.] ]]' in fo
    assert 'echo "  aws s3 cp --recursive s3://$BUCKET/$key/ s3://$BUCKET/datasets/labels/$set/"' in fo


def test_experiment_tracking_says_whether_results_go_in_and_stage_pages_carry_track_log(fake):
    # the owner's switch [tools.tracking] results (SSM tracking/results): metrics go into the App only when it reads
    # "true", as scripts/track.py decides; the page reads it by name and never calls MLflow
    p = "/pai-auto/tracking/"
    arn = f"arn:aws:sagemaker:us-east-2:{ACCOUNT}:mlflow-app/app-x"
    fake.ssm.params[p + "tracking-uri"] = arn
    g = fake.s3["gpu"].objects
    for rid, status in ((ru("g2"), "SUCCEEDED"), (ru("g3"), "FAILED")):
        uri = f"s3://gpu-bucket/{run_key('alpagym', rid)}"
        g[run_key("alpagym", rid, "run.json")] = json.dumps(
            {
                "schema": ui.TR.RM.SCHEMA,
                "schema_version": 2,
                "stage": "alpagym",
                "run_id": rid,
                "status": status,
                "started": "2026-10-30T08:00:00Z",
                "run_uri": uri,
                "inputs": [],
                "outputs": [{"name": "alpasim_driver", "uri": uri + "driver/"}],
            }
        ).encode()
    for value, want in (("true", "on"), ("false", "off"), ("True", "off"), (None, "off")):
        fake.ssm.params.pop(p + "results", None)
        if value is not None:
            fake.ssm.params[p + "results"] = value
        assert ui.App(fake).run("alpagym", ru("g2"))["tracking_results"]["switch"] == want
        assert (want == "on") == ui.TR.results_allowed(arn, False, lambda region, v=value: v)
    fake.ssm.params[p + "results"] = "true"
    app = ui.App(fake)
    assert app.run("alpagym", ru("g2"))["tracking_results"] == {"switch": "on"}
    assert app.run("alpagym", ru("g3"))["tracking_results"] == {"switch": "on"}
    assert app.run("alpasim", R_SIM)["tracking_results"] == {"switch": "on", "skip": "not a valid run manifest"}
    stage = {"track": f"{CLI} track log --region us-east-2", "ui": f"{CLI} track ui --region us-east-2", "switch": "on"}
    assert [app.step(s)["tracking"] for s in ("training", "validation", "qc")] == [stage, stage, None]
    body = json.dumps(app.run("alpagym", ru("g2"))) + json.dumps(app.step("training"))
    assert "mlflow-app" not in body and all(set(c) in ({"Name"}, {"Names"}) for c in fake.ssm.calls)
    # an unreadable switch is not a yes
    get = fake.ssm.get_parameter

    def denied(**kw):
        if kw["Name"] == p + "results":
            raise ClientError("AccessDeniedException")
        return get(**kw)

    fake.ssm.get_parameter = denied
    assert ui.App(fake).run("alpagym", ru("g2"))["tracking_results"]["switch"] == "unknown"


def test_the_checks_page_gives_the_anonymisation_setup_from_preflight_and_smoke():
    # `preflight`'s Anonymisation lines and `smoke`'s model line get the same setup: Meta's page, the licence,
    # the self-test images and the commands with the data lake's region (the bucket comes from the SSM contract)
    lines = [
        "== Anonymisation (EgoBlur Gen2, us-east-1)",
        "  FAIL  models/anonymise/egoblur-gen2/ in the data lake (us-east-1) lacks face.jit: each upload's "
        "anonymisation fails without it",
        "        1. Open https://www.projectaria.com/tools/egoblur/ …",
        "  SKIP  Anonymisation off: camera video reaches clips/ unblurred. To blur faces and licence plates, set …",
        "== PhysicalAiAutoIngest (us-east-1)",
        "  FAIL  PhysicalAiAutoIngest: models/anonymise/egoblur-gen2/lp.jit missing (model setup: docs/components.md)",
        "Summary: 0 pass, 0 warn, 1 skip, 2 fail",
    ]
    checks = [c for s in ui.parse_checks(lines, "us-east-2", "us-east-1")["sections"] for c in s["checks"]]
    assert checks[0]["detail"] == ["1. Open https://www.projectaria.com/tools/egoblur/ …"]
    fixes = [c["fix"] for c in checks]
    assert all(f and f["commands"] == fixes[0]["commands"] for f in fixes)
    assert "https://www.projectaria.com/tools/egoblur/" in fixes[0]["text"] and fixes[0]["docs"] == [
        "docs/components.md#face-and-licence-plate-anonymisation"
    ]
    cmds = fixes[0]["commands"]
    assert f"{CLI} data anonymise-upload --dir <folder> --src-region us-east-1" in cmds and f"{CLI} smoke" in cmds
    assert ACCOUNT not in json.dumps(fixes)


# --- The Reconstruction page's Open on the desktop (desktop open's core, --operate) -------------------------------
class FakeDesktops(FakeEC2):
    """The desktop's launch template lists these (id, state, persistent) instances."""

    def __init__(self, *rows):
        self.rows = rows

    def describe_instances(self, Filters):
        return {
            "Reservations": [
                {
                    "Instances": [
                        {
                            "InstanceId": i,
                            "State": {"Name": st},
                            "InstanceType": "g6.4xlarge",
                            "LaunchTime": T0,
                            "Tags": [{"Key": "Persistent", "Value": "true" if keep else "false"}],
                        }
                        for i, st, keep in self.rows
                    ]
                }
            ]
        }


IID = R_DIRECT


@pytest.mark.parametrize(
    "rows, ping, reason, fix",
    [
        ([(IID, "running", False)], "Online", None, None),
        ([(IID, "running", False)], "ConnectionLost", "SSM agent is not connected (ConnectionLost)", "desktop status"),
        ([(IID, "running", False)], None, "not connected (not registered yet)", "desktop status"),
        ([(IID, "stopped", True)], None, f"The desktop {IID} is stopped", "desktop launch --persist"),
        ([(IID, "pending", False)], None, f"The desktop {IID} is starting", "desktop status"),
        ([], None, "No desktop is running", "desktop launch"),
    ],
)
def test_the_open_buttons_show_only_for_a_desktop_online_else_why_and_the_fix(desktop_aws, rows, ping, reason, fix):
    """Reads only: the launch template's instances and the SSM agent's PingStatus; the DCV session is the plan's."""
    desktop_aws.others["ec2"] = FakeDesktops(*rows)
    if ping:
        desktop_aws.ssm.ping[IID] = ping
    v = ui.App(desktop_aws).desktop_online()
    assert v["online"] is (reason is None)
    if reason:
        assert reason in v["reason"] and v["fix"] == [f"{repo.cli_name()} {fix} --region us-east-2"], v
    else:
        assert v["instance"] == IID and "checked when you click" in v["session"]
    assert {(svc, op) for svc, op in desktop_aws.calls if svc in ("ec2", "ssm")} <= {
        ("ec2", "describe_instances"),
        ("ssm", "describe_instance_information"),
        ("ssm", "get_parameter"),
    }


def test_open_runs_the_cli_core_plan_first_then_follows_the_app(desktop_aws, monkeypatch):
    """A click resolves through lib.desktop.gui_words (the CLI's), runs bin/desktop.sh open with the words in its
    environment only: the plan (DRY_RUN=1) first, the start only after it passed with the same input, following the
    log. Refused without --operate, with a body other than {app, run, dry_run}, and while the desktop is offline."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    seen = []

    def words(reader, app, **kw):
        seen.append((app, kw))
        return ["--usdz", f"s3://gpu-bucket/{P_DONE}output/a/artifacts/last.usdz"], ["scene: …"]

    monkeypatch.setattr(desktop_lib, "gui_words", words)
    req = {"app": "alpasim-drive", "run": R_DONE, "dry_run": True}
    with pytest.raises(ui.Forbidden, match="^read-only"):
        ui.App(desktop_aws).desktop_open(req)
    app = ui.App(desktop_aws, operate=True)
    with pytest.raises(ui.Forbidden, match="SSM agent is not connected"):
        app.desktop_open(req)
    desktop_aws.ssm.ping[IID] = "Online"
    app.cache.clear()  # the agent's state is kept 10 s
    for bad in ({**req, "extra": 1}, {**req, "app": "lichtblick"}, {**req, "run": "../x"}, {**req, "dry_run": "1"}):
        with pytest.raises(ui.BadKey):
            app.desktop_open(bad)
    with pytest.raises(ui.Forbidden, match="Dry run first"):
        app.desktop_open({**req, "dry_run": False})
    assert FakePopen.calls == []
    r = app.desktop_open(req)
    wait_done(app)
    assert seen and set(map(repr, seen)) == {repr(("alpasim-drive", {"nurec_run": R_DONE}))}  # the CLI's core
    assert (
        r["plan"]["command"] == f"{repo.cli_name()} desktop open alpasim-drive --nurec-run {R_DONE} --region us-east-2"
    )
    assert r["plan"]["gui"] == f"pai-gui alpasim-drive --usdz s3://gpu-bucket/{P_DONE}output/a/artifacts/last.usdz"
    assert "holds off the workbench's idle stop" in r["plan"]["idle"]
    app.desktop_open({**req, "dry_run": False})
    wait_done(app)
    dry, start = FakePopen.calls
    want = desktop_lib.open_env("alpasim-drive", words(None, "")[0], follow=True)
    assert dry["cmd"] == start["cmd"] == ["bin/desktop.sh", "open"] and dry["shell"] is False
    assert {k: dry["env"].get(k) for k in (*want, "DRY_RUN")} == {**want, "DRY_RUN": "1"}
    assert {k: start["env"].get(k) for k in (*want, "DRY_RUN")} == {**want, "DRY_RUN": None}


def test_a_followed_drive_withholds_alpasim_result_lines_of_a_confidential_scene(desktop_aws, monkeypatch):
    """R-CONF (flywheel-ops D9): alpasim-drive's followed output (its AlpaSim wizard's) on a NuRec scene of
    PhysicalAI-AV data, or when that decision does not read (lib.bench.nurec_confidential), and on a scene whose ID
    names PhysicalAI-AV data (an NVIDIA scene, with or without a NuRec run) or that no NuRec run decides: one line for
    each block of result lines, in the run log's words; an operator scene's output is as it is."""
    from pipeline_cli.lib import bench as lib_bench
    from pipeline_cli.ui import common as ui_common

    nvidia = "clipgt-01234567-89ab-cdef-0123-456789abcdef"
    shown = [re.sub(r"\x1b\[\d*m|\r", "", x) for x in ALPASIM_LINES]  # the page's lines: no escape, no \r

    class Follow(FakePopen):
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            if kw["env"].get("DRY_RUN") != "1":
                self.stdout = iter(f"{x}\n" for x in ALPASIM_LINES)

    def decide(value):
        def run(_reader, run_id):
            assert run_id == R_DONE
            if isinstance(value, Exception):
                raise value
            return value

        return run

    monkeypatch.setattr(subprocess, "Popen", Follow)
    monkeypatch.setattr(desktop_lib, "gui_words", lambda *_a, **_kw: (["--usdz", "s3://gpu-bucket/x.usdz"], []))
    desktop_aws.ssm.ping[IID] = "Online"
    req = {"app": "alpasim-drive", "run": R_DONE, "dry_run": True}
    for value in (True, OSError("no read"), False):
        monkeypatch.setattr(lib_bench, "nurec_confidential", decide(value))
        app = ui.App(desktop_aws, operate=True)
        app.desktop_open(req)
        wait_done(app)
        app.desktop_open({**req, "dry_run": False})
        wait_done(app)
        lines = app.launches.list()[0]["lines"]
        if value is False:
            assert lines == shown
        else:
            assert lines.count(ui_common.DRIVE_WITHHELD) == 2 and "0.4242" not in "\n".join(lines), lines
    # an operator's NuRec run: the scene's ID decides first, a scene without a NuRec run withholds (fail closed)
    monkeypatch.setattr(desktop_lib, "gui_words", lambda *_a, **_kw: (["--scene", nvidia], []))
    app = ui.App(desktop_aws, operate=True)
    app.desktop_open(req)
    wait_done(app)
    app.desktop_open({**req, "dry_run": False})
    wait_done(app)
    assert app.launches.list()[0]["lines"].count(ui_common.DRIVE_WITHHELD) == 2
    assert [app.scene_confidential(None, s) for s in (nvidia, f"nurec:{R_DONE}", "datasets/own/scene")] == [
        True,
        False,
        True,
    ]


def test_open_lists_the_run_s_scenes_and_opens_the_one_picked(desktop_aws, monkeypatch):
    """The plan lists the run's scenes for the page's choice; a pick goes on as `desktop open --experiment`, which the
    CLI's core checks (a name that the run does not have is refused before anything starts)."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    desktop_aws.ssm.ping[IID] = "Online"
    desktop_aws.s3["gpu"].objects.update(
        {f"{P_DONE}output/a/artifacts/last.usdz": b"u", f"{P_DONE}experiments/with-ground/scene.usdz": b"u"}
    )
    app = ui.App(desktop_aws, operate=True)
    req = {"app": "nurec-view", "run": R_DONE, "dry_run": True}
    r = app.desktop_open(req)
    wait_done(app)
    assert r["plan"]["scenes"] == ["a", "with-ground"] and r["plan"]["experiment"] is None
    assert f"/run_id={R_DONE}/output/a/artifacts/last.usdz" in r["plan"]["gui"]
    r = app.desktop_open({**req, "experiment": "with-ground"})
    wait_done(app)
    assert (
        f"/run_id={R_DONE}/experiments/with-ground/scene.usdz" in r["plan"]["gui"]
        and r["plan"]["experiment"] == "with-ground"
    )
    assert r["plan"]["command"].endswith(f"--nurec-run {R_DONE} --experiment with-ground --region us-east-2")
    n = len(FakePopen.calls)
    for bad in ("", 1, "a\nb", "missing"):
        with pytest.raises(ui.BadKey):
            app.desktop_open({**req, "experiment": bad})
    assert len(FakePopen.calls) == n


def test_open_is_refused_from_another_site_and_its_reads_start_nothing(server, desktop_aws, monkeypatch):
    """POST /api/desktop/open goes through the write routes' Host / Origin / JSON checks; GET /api/desktop/online
    and the log panel's GET /api/launches read without --operate and start no process."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    desktop_aws.ssm.ping[IID] = "Online"
    body = json.dumps({"app": "nurec-view", "run": R_DONE, "dry_run": True}).encode()
    ok = {"Origin": f"http://127.0.0.1:{server.port}", "Content-Type": "application/json"}
    r, data = request(server, "POST", "/api/desktop/open", ok, body)
    assert r.status == 403 and b"read-only" in data  # without --operate
    server.app.operate = True
    for headers in (
        {**ok, "Origin": "https://evil.example"},
        {**ok, "Origin": None},
        {**ok, "Sec-Fetch-Site": "cross-site"},
        {**ok, "Content-Type": "text/plain"},
    ):
        r, _ = request(server, "POST", "/api/desktop/open", headers, body)
        assert r.status == 403, headers
    server.app.operate = False
    for path in ("/api/desktop/online", "/api/launches"):
        r, data = request(server, "GET", path)
        assert r.status == 200, (path, data)
    assert json.loads(request(server, "GET", "/api/desktop/online")[1])["online"] is True
    assert FakePopen.calls == []


def test_the_desktop_form_passes_only_its_keys_and_keeps_the_hard_limit(desktop_aws, monkeypatch):
    """Start takes persist, idle_stop and hours (1-168) only, apply (the running desktop's limits) idle_stop and hours;
    Keep running while idle is IDLE_STOP=0 and the hour limit DESKTOP_HOURS, never off."""
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    app = ui.App(desktop_aws, operate=True)
    for bad in (
        {"action": "start", "confirm": True, "types": "p5.48xlarge"},
        {"action": "stop", "confirm": True, "hours": 2},
        {"action": "start", "confirm": True, "hours": 0},
        {"action": "start", "confirm": True, "hours": 169},
        {"action": "start", "confirm": True, "hours": "24"},
        {"action": "start", "confirm": True, "idle_stop": "no"},
        {"action": "apply", "confirm": True},
    ):
        with pytest.raises(ui.BadKey):
            app.desktop_action(bad)
    assert FakePopen.calls == []
    app.desktop_action({"action": "apply", "dry_run": True, "idle_stop": False, "hours": 48})  # its Check first
    wait_done(app)
    r = app.desktop_action({"action": "apply", "confirm": True, "idle_stop": False, "hours": 48})  # one desktop runs
    wait_done(app)
    assert r["launch"]["label"] == f"{CLI} desktop launch --no-idle-stop --hours 48"
    _, call = FakePopen.calls
    assert call["cmd"] == ["bin/desktop.sh", "launch"] and call["env"]["IDLE_STOP"] == "0"
    assert call["env"]["DESKTOP_HOURS"] == "48" and "PERSIST" not in call["env"]
    desktop_aws.others["ec2"] = FakeDesktops()
    app.cache.clear()
    with pytest.raises(ui.Forbidden, match="no workbench is running"):
        app.desktop_action({"action": "apply", "confirm": True, "hours": 4})
    app.desktop_action({"action": "start", "dry_run": True, "persist": False})
    wait_done(app)
    app.desktop_action({"action": "start", "confirm": True, "persist": False})  # the defaults: no limit keys
    wait_done(app)
    assert not {"IDLE_STOP", "DESKTOP_HOURS", "DRY_RUN"} & set(FakePopen.calls[-1]["env"])


def test_the_drive_filter_route_reads_the_records_and_refuses_a_bad_month(server, fake):
    from stacks import layout

    fake.s3["lake"].objects[layout.drive_key("dr-a")] = json.dumps(
        {"drive_id": "dr-a", "source": "own", "vehicle_id": "van01", "month": "2026-11"}
    ).encode()
    assert json.loads(request(server, "GET", "/api/drives?vehicle=van01&month=2026-11")[1])["drives"] == ["dr-a"]
    assert json.loads(request(server, "GET", "/api/drives?vehicle=van02")[1])["drives"] == []
    assert request(server, "GET", "/api/drives?month=nov")[0].status == 400


def test_a_run_names_the_dataset_it_read_straight(fake):
    """Input: a run that read a PhysicalAI-AV clip (clip:<uuid>) names that dataset and clip, as a run it read."""
    clip = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
    doc = json.loads(run_json("nurec", R_DONE))
    doc["inputs"] = [{"name": f"clip:{clip}", "uri": "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles"}]
    fake.s3["gpu"].objects[run_key("nurec", R_DONE, "run.json")] = json.dumps(doc).encode()
    runs = {r["run_id"]: r for r in ui.App(fake).runs("nurec")}
    assert runs[R_DONE]["datasets"] == [{"source": "physicalai-av", "clip": clip}]


def test_a_drive_s_clip_window_shows_each_clip_with_its_caption_and_tags(server, fake):
    """A clip window folder as cards: the camera's video, its time, its whole caption and its tags as search chips, by
    the readers' rule (stacks/layout.py caption_text, tags_count): a caption that the text check withheld shows as
    withheld and its tags not at all, and tags count only beside a caption that counts. A folder that is not a clip
    window is refused."""
    from stacks import layout as L

    lake = fake.s3["lake"].objects
    prefix = L.clips_index_key("own", "dr-a")[: -len("clips.json")]
    cam, mp4 = "camera_front_wide", "camera_front_wide.mp4"
    lake[L.clips_index_key("own", "dr-a")] = json.dumps(
        {"cameras": [cam], "clips": [{"clip": n, "cameras": [cam]} for n in range(4)]}
    ).encode()
    passed, rain = CAPTION_PASS, {"tag_weather": "rain", "tag_has_pedestrians": True}
    v2 = lambda entry: json.dumps({"schema_version": L.CAPTION_SCHEMA, "clips": [{"name": mp4, **entry}]}).encode()  # noqa: E731
    tags = json.dumps({"clips": {mp4: {"tags": rain, "text_guardrail": passed}}}).encode()
    long = "A wet road at dusk. " * 30
    lake[f"{prefix}clip=000000/{cam}.captions.json"] = v2({"caption": long, "text_guardrail": passed})
    lake[f"{prefix}clip=000001/{cam}.captions.json"] = v2({"caption": "Rain.", "text_guardrail": passed})
    lake[f"{prefix}clip=000002/{cam}.captions.json"] = v2(
        {"caption": None, "withheld": L.TEXT_WITHHELD, "text_guardrail": {"verdict": "blocked"}}
    )
    for n in (1, 2, 3):
        lake[f"{prefix}clip={n:06d}/{cam}.tags.json"] = tags
    q = urllib.parse.quote(prefix, safe="")
    d = json.loads(request(server, "GET", f"/api/clips?prefix={q}")[1])
    a, b, held, bare = d["items"]
    assert d["camera"] == cam and d["total"] == 4
    assert a["cells"][0] == "0–4 s" and a["caption"].startswith("A wet road") and len(a["caption"]) > 200
    assert a["files"][0]["key"] == f"{prefix}clip=000000/{cam}.mp4"
    assert b["caption"] == "Rain." and {"rain", "pedestrians"} <= set(b["tags"])
    assert "caption" not in held and "tags" not in held and held["note"] == "Caption withheld by the text check"
    assert "caption" not in bare and "tags" not in bare and "note" not in bare  # tags without a caption that counts
    assert request(server, "GET", "/api/clips?prefix=clips%2Fsource%3Down%2F")[0].status == 400


def test_each_clip_window_card_has_one_caption_state_and_a_withheld_one_says_why(fake, monkeypatch):
    """Every card of a clip window has a state: tags (a caption and tags that count), caption (no tags), withheld or
    none (also a clip whose tags passed but that has no caption). A withheld caption has its verdict and the caption
    run that wrote the record (a run ID only); a verdict error, which the text check gives when it could not run, has
    the plan that captions the drive again, never with --yes, with the drive and the clip number that its sentence
    names."""
    from stacks import layout as L

    monkeypatch.delenv("AWS_PROFILE", raising=False)
    lake, rid = fake.s3["lake"].objects, ru("cap-window")
    prefix = L.clips_index_key("own", "dr-b")[: -len("clips.json")]
    cam, mp4 = "camera_front_wide", "camera_front_wide.mp4"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": [cam], "clips": [{"clip": n, "cameras": [cam]} for n in range(5)]}
    ).encode()
    passed = {"verdict": "pass"}
    doc = lambda e, run=rid: json.dumps(  # noqa: E731
        {"schema_version": L.CAPTION_SCHEMA, "run_id": run, "clips": [{"name": mp4, **e}]}
    ).encode()
    tags = json.dumps({"clips": {mp4: {"tags": {"tag_weather": "rain"}, "text_guardrail": passed}}}).encode()
    at = lambda n, kind: f"{prefix}clip={n:06d}/{cam}.{kind}"  # noqa: E731
    lake[at(0, "captions.json")] = doc({"caption": "Rain.", "text_guardrail": passed})
    lake[at(1, "captions.json")] = doc({"caption": "Dry.", "text_guardrail": passed})
    lake[at(2, "captions.json")] = doc(
        {"caption": None, "withheld": L.TEXT_WITHHELD, "text_guardrail": {"verdict": "blocked"}}
    )
    lake[at(3, "captions.json")] = doc({"caption": "Fog.", "text_guardrail": {"verdict": "error"}}, run="not-a-run")
    for n in (0, 4):
        lake[at(n, "tags.json")] = tags
    app = ui.App(fake)
    tagged, plain, blocked, error, bare = app.window_clips(prefix)["items"]
    states = [x["state"] for x in (tagged, plain, blocked, error, bare)]
    assert states == ["tags", "caption", "withheld", "withheld", "none"]
    assert (blocked["verdict"], blocked["run_id"]) == ("blocked", rid) and "plan" not in blocked
    assert error["verdict"] == "error" and "run_id" not in error and "caption" not in error
    assert error["plan"] == hints.cmd("launch caption", drive="dr-b", src_region=app.aws.src_region)
    assert "--yes" not in error["plan"] and (error["drive"], error["clip"]) == ("dr-b", 3)
    assert not any(k in blocked for k in ("drive", "clip"))  # a block has no plan to name them in
    assert not any(k in x for x in (tagged, plain, bare) for k in ("verdict", "run_id", "plan"))


CLIP_COUNTS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// --- A clip's caption and tags"), js.indexOf("// --- Cards"));
const clipCounts = new Function(`${part}; return clipCounts;`)();
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((items) => clipCounts(items))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_clip_window_counts_its_cards_by_their_caption_state(tmp_path):
    """The count line of a clip window and its preview (js/hits.js clipCounts): each caption state with its number, in
    one order, without the states that no card has; a card of an unknown state counts as one without a caption. A
    no-break space keeps each number with its words, so a narrow line never ends in a bare number, and the line wraps
    with no short last line (text-wrap: pretty)."""
    script = tmp_path / "counts.mjs"
    script.write_text(CLIP_COUNTS_JS)
    pages = [
        [{"state": s} for s in ("none", "withheld", "caption", "tags")],
        [{"state": "withheld"}, {"state": "withheld"}, {}],
    ]
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js")],
        input=json.dumps(pages),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    nb = "\N{NO-BREAK SPACE}"
    assert json.loads(r.stdout) == [
        f"1{nb}with caption and tags, 1{nb}with a caption, no tags, 1{nb}withheld by the Cosmos text check, "
        f"1{nb}without a caption",
        f"2{nb}withheld by the Cosmos text check, 1{nb}without a caption",
    ]
    assert css_rules((ui.STATIC / "app.css").read_text())[".clip-count"]["text-wrap"] == "pretty"


# js/hits.js's caption states with the page's helpers as small stand-ins: a node is its tag, class, link and words
HELD_JS = r"""
import fs from "node:fs";
const dom = await import(process.argv[3]);
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// --- A clip's caption and tags"), js.indexOf("// --- Cards"));
const h = (tag, a, ...kids) => ({tag, cls: (a || {}).class, href: (a || {}).href, text: (a || {}).text,
  aria: (a || {})["aria-label"], kids: kids.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false)});
const words = (n) => (typeof n === "string" ? n : n.text || n.kids.map(words).join(""));
const status = (kind, word) => h("span", {class: `status is-${kind}`, text: word});
const nextCmd = (say, cmds) => h("div", {class: "next-cmd", text: [say, ...cmds].join(" | ")});
const m = new Function("h", "status", "nextCmd", "plural", "listJoin", "runHref", "RUN_SAY",
  `${part}; return {CLIP_STATE, HELD_BLOCKED, stateWord, heldWhy, heldBlocked, heldPlans, clipState, clipMatch, matchSay};`)(
  h, status, nextCmd, dom.plural, dom.listJoin, dom.runHref, "Run it.");
const filter = /const CARD_WORDS = "([^"]+)"/.exec(js)[1].split(", ");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const why = ([x, own, name]) => { const n = m.heldWhy(x, "hit-why", own, name);
  return [words(n), n.kids.filter((k) => k.href).map((k) => [k.href, k.aria || null])]; };
const plan = (xs) => { const n = m.heldPlans(xs); return n ? [n.cls, words(n)] : null; };
console.log(JSON.stringify({
  words: Object.values(m.CLIP_STATE).map((s) => s[1]),
  aria: Object.keys(m.CLIP_STATE).map((state) => m.stateWord({state})),
  why: input.why.map(why),
  blocked: input.blocked.map((xs) => m.heldBlocked(xs)),
  plans: input.plans.map(plan),
  said: m.HELD_BLOCKED,
  // the state line is read by clipMatch, never as a card's words
  stateInWords: filter.includes(`.${m.clipState({state: "withheld", verdict: "blocked"}).cls}`),
  matched: input.match.map(([q, text]) => input.items.filter((x) => m.clipMatch(x, text, q)).map((x) => x.id)),
  says: input.says.map((x) => m.matchSay(...x)),
}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_withheld_caption_gives_its_verdict_in_a_few_words_and_its_plan_names_the_clips_and_drives(tmp_path):
    """js/hits.js: a card or captions row that the text check withheld says Blocked, or Could not run with a pointer to
    the plan above only when it has one, and links the caption run that wrote it unless it is the page's own run, by a
    name that names the clip. On a narrow card the middot keeps to the verdict, (above) to its words, and the link
    Caption run stays on one line (no-break spaces). A view says once
    what a block means and that it needs nothing, and the plan block names the clips and the drives that it captions
    again. The explanation of
    the folder page defines each state word and verdict, and a card's Play name ends with its state. The filter
    matches a card's words, or the start of one of its state's whole phrases or of its verdict, so "tags" does not find
    Caption, no tags; while it is set, the count line says how many of the cards shown match."""
    script = tmp_path / "held.mjs"
    script.write_text(HELD_JS)
    rid = ru("cap-held")
    plan = lambda d: hints.cmd("launch caption", drive=d)  # noqa: E731
    err = lambda d, n: {"verdict": "error", "plan": plan(d), "drive": d, "clip": n}  # noqa: E731
    case = {
        "why": [
            [{"verdict": "blocked", "run_id": rid}, None, "clip 4"],
            [{**err("dr-a", 4), "run_id": rid}, None, None],
            [{"verdict": "error"}, None, None],  # no drive to caption again: no pointer to a plan
            [{"verdict": "blocked", "run_id": rid}, rid, None],  # the run page's own run
        ],
        "items": [
            {"id": "tags", "state": "tags"},
            {"id": "caption", "state": "caption"},
            {"id": "blocked", "state": "withheld", "verdict": "blocked"},
            {"id": "error", "state": "withheld", "verdict": "error"},
            {"id": "none", "state": "none"},
        ],
        "match": [
            ["tags", ""],
            ["no t", ""],
            ["caption", ""],
            ["blocked", ""],
            ["could", ""],
            ["withh", ""],
            ["no caption", ""],
            ["rain", "clip 4 front a car in rain."],
            ["", ""],
        ],
        "says": [[2, 5, "rain", False], [1, 48, "Rain", True], [0, 5, "zzz", False], [0, 48, "zzz", True]],
        "blocked": [
            [{"state": "withheld", "verdict": "blocked"}],
            [{"withheld": True, "verdict": "blocked"}],
            [{"state": "withheld", "verdict": "error"}],
        ],
        "plans": [
            [err("dr-a", 4), {"verdict": "blocked"}],
            [err("dr-a", 4), err("dr-a", 4), err("dr-a", 2), err("dr-b", 10)],
            [{"verdict": "blocked"}],
        ],
    }
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js"), (ui.STATIC / "js" / "dom.js").as_uri()],
        input=json.dumps(case),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    run = f"#/run/lake/caption/{rid}"
    # no-break spaces (nb): the middot keeps to the verdict, (above) to its words, and Caption run stays one line
    nb = "\N{NO-BREAK SPACE}"
    assert out["why"] == [
        [f"Blocked{nb}· Caption{nb}run", [[run, "Caption run of clip 4"]]],
        [f"Could not run: caption the drive again{nb}(above){nb}· Caption{nb}run", [[run, None]]],
        ["Could not run", []],
        ["Blocked", []],
    ]
    assert out["blocked"] == [True, True, False]
    # what a block means, and that it needs nothing: the check worked
    assert out["said"] == (
        "Search finds a blocked clip by its video only; word search and tag filters skip it. Nothing to do: the check "
        "worked as it should."
    )
    a, b = plan("dr-a"), plan("dr-b")
    assert out["plans"] == [
        [
            "held-plans",
            f"The text check could not run on clip 000004. This plan captions drive dr-a again. | {a}",
        ],
        [
            "held-plans",
            "The text check could not run on clips 000002, 000004 and 000010. These plans caption drives dr-a and dr-b "
            f"again. | {a} | {b}",
        ],
        None,
    ]
    assert out["aria"] == [
        "caption and tags",
        "caption, no tags",
        "caption withheld by the text check",
        "no caption",
        "no video of this camera",
    ]
    assert out["stateInWords"] is False
    every = ["tags", "caption", "blocked", "error", "none"]
    assert out["matched"] == [
        ["tags"],  # not Caption, no tags
        ["caption"],
        ["tags", "caption", "blocked", "error"],
        ["blocked"],
        ["error"],
        ["blocked", "error"],
        ["none"],
        every,  # a word of each card (its caption): every card matches
        every,
    ]
    assert out["says"] == [
        "2 of 5 clips match “rain”.",
        "1 of the 48 clips shown matches “Rain”.",
        "No clip matches “zzz”.",
        "No clip shown matches “zzz”.",
    ]
    terms = {t for s in ui.EXPLAIN["page:browse"]["sections"] for t, _ in s.get("terms", [])}
    assert {*out["words"], "Blocked", "Could not run"} <= terms


# js/hits.js's clip window and js/router.js's redraw on a small document: elements with attributes, data-*, classes,
# children, text, events and the selectors that they use (a tag, a class, [attr], and lists of them). The page's other
# helpers are small stand-ins
REDRAW_JS = r"""
import fs from "node:fs";
class Node0 {
  remove() { const p = this.parentNode; if (p) p.childNodes.splice(p.childNodes.indexOf(this), 1); this.parentNode = null; }
}
class Text0 extends Node0 {
  constructor(s) { super(); this.parentNode = null; this.data = String(s); }
  get textContent() { return this.data; }
}
const camel = (s) => s.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
let ROOT = null;
class El extends Node0 {
  constructor(tag) {
    super();
    Object.assign(this, {tagName: tag.toUpperCase(), parentNode: null, childNodes: [], attrs: {}, dataset: {}, on: {},
      className: "", hidden: false, value: ""});
  }
  get children() { return this.childNodes.filter((n) => n instanceof El); }
  get classList() {
    const names = () => this.className.split(/\s+/).filter(Boolean);
    const put = (c, on) => { this.className = [...names().filter((x) => x !== c), ...(on ? [c] : [])].join(" "); };
    return {add: (c) => put(c, true), remove: (c) => put(c, false), toggle: (c, on) => put(c, !!on),
      contains: (c) => names().includes(c)};
  }
  get placeholder() { return this.attrs.placeholder; }
  setAttribute(k, v) { if (k.startsWith("data-")) this.dataset[camel(k.slice(5))] = String(v); else this.attrs[k] = String(v); }
  getAttribute(k) { return (k.startsWith("data-") ? this.dataset[camel(k.slice(5))] : this.attrs[k]) ?? null; }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(""); }
  set textContent(s) { this.replaceChildren(String(s)); }
  append(...xs) {
    for (const x of xs) { const n = x instanceof Node0 ? x : new Text0(x); n.remove(); n.parentNode = this; this.childNodes.push(n); }
  }
  replaceChildren(...xs) { for (const n of [...this.childNodes]) n.remove(); this.append(...xs); }
  replaceWith(n) { const p = this.parentNode; n.remove(); p.childNodes[p.childNodes.indexOf(this)] = n; n.parentNode = p; this.parentNode = null; }
  get isConnected() { let n = this; while (n.parentNode) n = n.parentNode; return n === ROOT; }
  matches(sel) {
    return sel.split(",").some((s) => {
      const m = /^([a-z]*)((?:\.[\w-]+)*)(?:\[([\w-]+)\])?$/.exec(s.trim());
      return !!m && (!m[1] || this.tagName === m[1].toUpperCase()) && (!m[3] || this.getAttribute(m[3]) !== null)
        && m[2].split(".").filter(Boolean).every((c) => this.classList.contains(c));
    });
  }
  querySelectorAll(sel) {
    const out = [], walk = (e) => { for (const c of e.children) { if (c.matches(sel)) out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  addEventListener(t, f) { (this.on[t] = this.on[t] || []).push(f); }
  dispatchEvent(e) { for (const f of this.on[e.type] || []) f(e); return true; }
}
globalThis.Node = Node0;
globalThis.document = {createElement: (t) => new El(t), createTextNode: (s) => new Text0(s), activeElement: null};
ROOT = new El("main");
const dom = await import(process.argv[4]);
const js = fs.readFileSync(process.argv[2], "utf8"), rt = fs.readFileSync(process.argv[3], "utf8");
const cut = (src, a, b) => src.slice(src.indexOf(a), src.indexOf(b));
const parts = [cut(js, "const objUrl", "// --- Posters"), cut(js, "// --- A clip's caption and tags", "// --- Cards"),
  cut(js, "// --- Cards", "// Arrow keys move"), cut(js, "// --- A drive's clip window", "// The first clips of a clip window")];
const h = dom.h, none = () => null;
const status = (kind, word) => h("span", {class: `status is-${kind}`}, h("span", {class: "word", text: word}));
const section = (title, o, ...kids) => h("section", {id: o.id}, ...(o.tools || []), ...kids);
const clipWindowSection = new Function("h", "enc", "mask", "plural", "code", "runHref", "cap", "listJoin", "status",
  "mark", "nextCmd", "RUN_SAY", "cli", "api", "section", "clampBox", "gridKeys", "canSet", "inSet", "setButton",
  "openViewer", "wantPoster", "playCard", "pauseCard", "CONFIG", "indexCamName",
  `${parts.join("\n")}; return clipWindowSection;`)(
  h, dom.enc, dom.mask, dom.plural, dom.code, dom.runHref, dom.cap, dom.listJoin, status, () => h("span", {}),
  (say, cmds) => h("div", {class: "next-cmd", text: [say, ...cmds].join(" | ")}), "Run it.", (s) => `pai ${s}`,
  async () => ({items: []}), section, (text) => h("div", {class: "clamp-text", text}), none, () => false, () => false,
  none, none, none, none, none, {cameras: []}, (c) => c);
const router = new Function("FOCUSABLE", "focusKey", "focusHead",
  `${cut(rt, "const summaryOf", "// On a new view, focus the heading")}; return {snapshot, keepMedia, restore};`)(
  "button", () => "", none);
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const draw = (d) => ROOT.replaceChildren(clipWindowSection("lake", input.prefix, d));
// A reload of the same view, as router.js route draws it: the snapshot, the new draw, the kept cards back, the filter
const redraw = (d) => { const snap = router.snapshot(ROOT); draw(d); router.keepMedia(ROOT, snap); router.restore(ROOT, snap); };
const cards = () => ROOT.querySelectorAll(".hit-card");
const filter = (q) => { const f = ROOT.querySelector("input.filter"); f.value = q; f.dispatchEvent(new Event("input")); };
const look = (first) => ({told: ROOT.querySelector(".clip-count").textContent,
  shown: cards().filter((li) => !li.hidden).map((li) => li.dataset.key), kept: cards().map((li, i) => li === first[i])});
draw(input.first);
filter("withheld");
const first = cards(), before = look(first);
redraw(input.first);
const after = look(first);
filter("no caption");
const bare = look(first);
filter("withheld");
redraw(input.second);
console.log(JSON.stringify({before, after, bare, changed: look(first)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_clip_window_s_filter_reads_each_card_s_state_after_the_view_redraws(fake, tmp_path):
    """js/hits.js on js/router.js's redraw of the same view (every 30 s): the redraw puts back the cards of the last
    draw (keepMedia), and the filter that it sends again (restore) still reads each card's state and verdict, which
    the card carries. A card whose state changed is drawn again (its state is part of its key), so the filter reads
    its new state."""
    from stacks import layout as L

    lake = fake.s3["lake"].objects
    prefix = L.clips_index_key("own", "dr-b")[: -len("clips.json")]
    cam, mp4 = "camera_front_wide", "camera_front_wide.mp4"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": [cam], "clips": [{"clip": n, "cameras": [cam]} for n in range(5)]}
    ).encode()
    passed, rid = {"verdict": "pass"}, ru("cap-redraw")
    doc = lambda e: json.dumps(  # noqa: E731
        {"schema_version": L.CAPTION_SCHEMA, "run_id": rid, "clips": [{"name": mp4, **e}]}
    ).encode()
    at = lambda n, kind: f"{prefix}clip={n:06d}/{cam}.{kind}"  # noqa: E731
    held = lambda v: doc({"caption": None, "withheld": L.TEXT_WITHHELD, "text_guardrail": {"verdict": v}})  # noqa: E731
    lake[at(0, "captions.json")] = doc({"caption": "Rain.", "text_guardrail": passed})
    lake[at(0, "tags.json")] = json.dumps(
        {"clips": {mp4: {"tags": {"tag_weather": "rain"}, "text_guardrail": passed}}}
    ).encode()
    lake[at(1, "captions.json")] = doc({"caption": "Dry.", "text_guardrail": passed})
    lake[at(2, "captions.json")], lake[at(3, "captions.json")] = held("blocked"), held("error")
    first = ui.App(fake).window_clips(prefix)
    assert [x["state"] for x in first["items"]] == ["tags", "caption", "withheld", "withheld", "none"]
    # a new caption run gives clip 2 a caption that the check passed
    lake[at(2, "captions.json")] = doc({"caption": "Snow.", "text_guardrail": passed})
    second = ui.App(fake).window_clips(prefix)
    assert second["items"][2]["state"] == "caption"
    script = tmp_path / "redraw.mjs"
    script.write_text(REDRAW_JS)
    r = subprocess.run(
        [
            "node",
            str(script),
            str(ui.STATIC / "js" / "hits.js"),
            str(ui.STATIC / "js" / "router.js"),
            (ui.STATIC / "js" / "dom.js").as_uri(),
        ],
        input=json.dumps({"prefix": prefix, "first": first, "second": second}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    name = [x["name"] for x in first["items"]]
    withheld = {"told": "2 of 5 clips match “withheld”.", "shown": name[2:4]}
    assert {k: out["before"][k] for k in withheld} == withheld
    # the redraw kept every card, and the filter still finds the withheld ones
    assert out["after"] == {**withheld, "kept": [True] * 5}
    assert {k: out["bare"][k] for k in ("told", "shown")} == {
        "told": "1 of 5 clips matches “no caption”.",
        "shown": [name[4]],
    }
    assert out["changed"] == {
        "told": "1 of 5 clips matches “withheld”.",
        "shown": [name[3]],
        "kept": [True, True, False, True, True],
    }


def test_a_clip_card_s_state_line_stays_inside_the_narrowest_card_and_plans_keep_a_gap():
    """app.css: the narrowest card of a clip grid is 232 px (.hit-grid). Its state line stays inside it: the line's one
    track can be narrower than its words (minmax(0, 1fr), not the width of a lamp word such as Caption withheld by the
    text check) and the lamp's word wraps (.status alone does not), in the theme's label size. A withheld row's lamp
    wraps in its column, the plan that captions a drive again and the GPU side's deploy fix keep a gap of the 8 px
    grid to what follows, and a lamp label in the head of a narrow screen stays on one line. A head lamp's word wider
    than the head (All withheld by the text check: none stored, on a phone) wraps in balanced lines, so the page does
    not get wider, and its mark keeps to the first line."""
    css = css_rules((ui.STATIC / "app.css").read_text())
    assert css[".hit-grid"]["grid-template-columns"] == "repeat(auto-fill, minmax(232px, 1fr))"
    assert css[".status"]["white-space"] == "nowrap"  # what the state line undoes
    line, lamp = css[".hit-state"], css[".hit-state .status"]
    assert line["grid-template-columns"] == "minmax(0, 1fr)"
    assert (line["font-size"], line["line-height"]) == ("var(--size-label)", "var(--line-label)")
    assert (lamp["white-space"], lamp["font-size"], lamp["line-height"]) == ("normal", "inherit", "inherit")
    assert css["td.caption-cell .status"]["white-space"] == "normal"
    for gap in (css[".held-plans"]["margin-bottom"], css[".disclosure > .fix"]["margin-bottom"]):
        assert gap.endswith("px") and int(gap[:-2]) % 8 == 0 and int(gap[:-2]) > 0
    assert css[".lamp-group > .lamp-label"]["white-space"] == "nowrap"
    group, head = css[".lamp-group"], css[".lamp-group > .status"]
    assert group["min-width"] == head["min-width"] == "0" and head["white-space"] == "normal"
    assert head["align-items"] == "flex-start" and css[".lamp-group > .status > .mk"]["height"] == "1lh"
    assert css[".lamp-group > .status > .word"]["text-wrap"] == "balance"


CAPTIONS_COUNT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const lines = ["heldCount", "captionsCount"].map((n) => new RegExp(`^const ${n} = .*$`, "m").exec(js)[0]).join("\n");
const captionsCount = new Function(`${lines}; return captionsCount;`)();
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((clips) => captionsCount({clips}))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_clip_card_s_meta_lines_share_one_theme_size_and_a_withheld_row_fits_a_phone(tmp_path):
    """app.css: a card's meta lines (camera, state, caption) all take the theme's label size, and its title the code
    size in the theme's strong weight, so no state word outranks the title in any theme, also where a theme gives
    code and labels one size and weight. A withheld state word balances its lines (no last word alone). On a
    phone-width plate the captions column can shrink below its 12rem, so Play stays on the plate. The folder's Captions
    head counts a withheld row apart (0 of 1)."""
    text = (ui.STATIC / "app.css").read_text()
    css = css_rules(text)
    for sel in (".hit-sub", ".hit-cap", ".hit-cap-all .clamp-text"):
        assert (css[sel]["font-size"], css[sel]["line-height"]) == ("var(--size-label)", "var(--line-label)"), sel
    weight, size = css[".hit-title"]["font"].split()[:2]
    assert weight == "var(--weight-strong)" and size.startswith("var(--size-code)/")
    for sel in (".hit-state .status > .word", "td.caption-cell .status > .word"):
        assert css[sel]["text-wrap"] == "balance"
    narrow = re.search(
        r"@container readout \(max-width: 480px\) \{\s*td\.caption-cell \{ min-width: (\d+)rem; \}", text
    )
    assert narrow and int(narrow.group(1)) < 12
    script = tmp_path / "count.mjs"
    script.write_text(CAPTIONS_COUNT_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")],
        input=json.dumps([[{"withheld": True}], [{"caption": "x"}, {"withheld": True}], [{"caption": "x"}]]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["0 of 1", "1 of 2", 1]


def test_the_overview_shows_each_camera_lane_with_the_job_on_its_way(server, fake):
    """A lane per camera, its step's newest job (waiting for capacity) as the drive's state, a QC FAIL as failed, the
    clip index as ready; the line's read every 30 s does not read the drive table."""
    from stacks import layout as L

    lake, restricted = fake.s3["lake"].objects, fake.s3["restricted"].objects
    for d in ("dr-a", "dr-b", "dr-c"):
        lake[L.drive_key(d)] = json.dumps(
            {"drive_id": d, "source": "own", "kind": "video", "pii": "unredacted"}
        ).encode()
        for cam in ("front", "rear"):
            restricted[L.drive_prefix("raw", "own", d) + f"{cam}.mp4"] = b"v"
    for d in ("dr-a", "dr-b"):
        restricted.update(
            {L.drive_prefix("validated", "own", d) + f"{c}.mp4.qc.json": b"{}" for c in ("front", "rear")}
        )
    lake[L.drive_prefix("anonymised", "own", "dr-a") + "front.mp4.anon.json"] = b"{}"
    lake.update({L.drive_prefix("anonymised", "own", "dr-b") + f"{c}.mp4.anon.json": b"{}" for c in ("front", "rear")})
    lake.update({L.clip_done_key("own", "dr-b", c): b"{}" for c in ("front", "rear")})
    lake[L.clips_index_key("own", "dr-b")] = b"{}"
    restricted[L.drive_prefix("quarantine", "own", "dr-c") + "rear.mp4.qc.json"] = b"{}"
    fake.ssm.params["/pai-auto/ingest/anonymise-job-queue"] = "pai-auto-anonymise"
    qc_key = L.drive_prefix("validated", "own", "dr-a") + "rear.mp4.qc.json"
    fake.others["batch"].jobs.append(
        {
            "jobId": "j-anon",
            "jobName": "anonymise-x",
            "status": "RUNNABLE",
            "createdAt": MS,
            "_queue": "pai-auto-anonymise",
            "_env": [{"name": "QC_KEY", "value": qc_key}],
        }
    )
    d = json.loads(request(server, "GET", "/api/overview")[1])
    rows = {x["name"]: x for x in d["drive_rows"]["drives"]}
    a = rows["dr-a"]
    assert a["state"] == {"kind": "running", "word": "Waiting for capacity: blurring"}
    assert [ln["camera"] for ln in a["flow"]["lanes"]] == ["front", "rear"]
    rear = {b["id"]: b for b in a["flow"]["lanes"][1]["steps"]}
    assert rear["blurred"]["state"] == "waiting" and rear["blurred"]["job"]["id"] == "j-anon"
    assert {s["id"]: (s["state"], s.get("done")) for s in a["steps"]}["blurred"] == ("waiting", 1)
    # dr-c's rear camera is quarantined: its QC ran and said no (did not pass, ⊘), not a QC job that failed
    assert rows["dr-b"]["state"]["word"] == "Ready" and (
        rows["dr-c"]["state"]["kind"],
        rows["dr-c"]["state"]["word"],
    ) == (
        "negative",
        "Did not pass QC",
    )
    assert {q["queue"]: q.get("waiting") for q in d["queues"]}["anonymise"] == 1
    line = json.loads(request(server, "GET", "/api/pipeline")[1])
    assert "drive_rows" not in next(s for s in line["steps"] if s["id"] == "ingest")
    # A ready drive's row is kept until its record changes (a new record time is a new key); the others are read again
    kept = lambda x: server.app.cache.peek(("ingest-row", x["name"], x["ingested"]))[0]  # noqa: E731
    assert kept(rows["dr-b"]) and not kept(rows["dr-a"]) and not kept(rows["dr-c"])


@pytest.mark.parametrize("kind", ["video", "recording"])
def test_the_overview_answers_with_more_drives_than_read_threads(fake, kind):
    """A drive row waits on the read pool for its own reads (its listings, a recording's extraction runs). A row that
    waits on its own pool would deadlock when the drives fill it (16 drives with the default 16 threads), so rows run
    on their own pool (row_pool): here 3 drives on 2 read threads answer."""
    from stacks import layout as L

    lake, restricted = fake.s3["lake"].objects, fake.s3["restricted"].objects
    for d in ("dr-a", "dr-b", "dr-c"):
        lake[L.drive_key(d)] = json.dumps({"drive_id": d, "source": "own", "kind": kind, "pii": "unredacted"}).encode()
        restricted[L.drive_prefix("raw", "own", d) + "front.mp4"] = b"v"
        if kind == "recording":
            verdict = L.extracted_record_key("own", d, "01jaaaaaaaaaaaaaaaaaaaaaaa", "verdict.json")
            restricted[verdict] = json.dumps({"verdict": "PASS"}).encode()
    app = ui.App(fake, pool_size=2)
    out: dict = {}
    t = threading.Thread(target=lambda: out.update(app.overview()), daemon=True)
    t.start()
    t.join(30)
    if t.is_alive():  # free the stuck rows, so the failure doesn't hang the test process
        app.pool.shutdown(wait=False, cancel_futures=True)
    assert not t.is_alive(), "the overview did not answer: a drive row waits on the pool it runs in"
    assert {x["name"] for x in out["drive_rows"]["drives"]} == {"dr-a", "dr-b", "dr-c"}


def test_a_map_from_a_task_of_the_same_pool_runs_in_that_task():
    """A pool task that waits on its own pool deadlocks when such tasks fill it (also the Overview with 16 recording
    drives): its map runs in the task. A map from another pool's task (a station's reads) stays parallel."""
    pool, other = store_lib.CtxPool(max_workers=1), store_lib.CtxPool(max_workers=1)
    me = threading.current_thread
    inner = lambda: (me(), list(pool.map(lambda _: me(), (1, 2))))  # noqa: E731
    try:
        mine, theirs = pool.submit(inner).result(timeout=10), other.submit(inner).result(timeout=10)
    finally:  # free a stuck task, so a failure doesn't hang the test process
        pool.shutdown(wait=False, cancel_futures=True)
        other.shutdown(wait=False, cancel_futures=True)
    assert mine[1] == [mine[0]] * 2
    assert theirs[0] not in theirs[1]


def test_ingest_and_curation_say_their_own_output(fake):
    """Ingest's word is the recording check of the newest drive, else the count of drive records (the Drives table's;
    the older raw/ drive is counted apart); Curation's the clips of the ready drives' clip indexes, else No clips yet.
    Their newest job's status shows only while it runs or after it failed. Before any page read the drive table, the
    line's word has no lamp colour."""
    from stacks import layout as L

    lake, restricted = fake.s3["lake"].objects, fake.s3["restricted"].objects
    lake[L.drive_key("rec-a")] = json.dumps(
        {"drive_id": "rec-a", "source": "own", "kind": "recording", "pii": "redacted"}
    ).encode()
    restricted[L.drive_prefix("raw", "own", "rec-a") + "x.mcap"] = b"m"
    verdict = L.extracted_record_key("own", "rec-a", "01jaaaaaaaaaaaaaaaaaaaaaaa", "verdict.json")
    restricted[verdict] = json.dumps({"verdict": "FAIL", "reasons": ["error:AccessDenied"]}).encode()
    app = ui.App(fake)
    line = app.step("ingest", page=False)  # no drive table read yet: the count of records, with no lamp colour
    assert (line["state"], line["word"]) == ("idle", "1 drive") and "drive" not in line
    assert (line["counts"]["drives"], line["counts"]["unrecorded"]) == (1, 1)  # rec-a; the older raw/d1
    page = app.step("ingest")
    assert (page["state"], page["word"], page["drive"], page["output"]) == (
        "failed",
        "Recording check failed",
        "rec-a",
        True,
    )
    (line,) = [s for s in app.pipeline()["steps"] if s["id"] == "ingest"]
    assert (line["state"], line["word"], line["short_word"]) == ("failed", "Recording check failed", "Check failed")
    restricted[verdict] = json.dumps({"verdict": "PASS"}).encode()
    assert ui.App(fake).step("ingest")["word"] == "Check passed"
    # a ready drive (QC, blurred, cut, its clip index): Curation counts its clips; the older raw/ drive has no index
    lake[L.drive_key("dr-b")] = json.dumps(
        {"drive_id": "dr-b", "source": "own", "kind": "video", "pii": "unredacted"}
    ).encode()
    for cam in ("front", "rear"):
        restricted[L.drive_prefix("raw", "own", "dr-b") + f"{cam}.mp4"] = b"v"
        restricted[L.drive_prefix("validated", "own", "dr-b") + f"{cam}.mp4.qc.json"] = b"{}"
        lake[L.drive_prefix("anonymised", "own", "dr-b") + f"{cam}.mp4.anon.json"] = b"{}"
        lake[L.clip_done_key("own", "dr-b", cam)] = b"{}"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": n, "cameras": ["front"]} for n in range(3)]}
    ).encode()
    app = ui.App(fake)
    assert (app.step("curation")["state"], app.step("curation")["word"]) == ("ok", "3 clips")
    # any drive whose newest recording check failed sets Ingest's word, whichever drive is newest
    restricted[verdict] = json.dumps({"verdict": "FAIL", "reasons": ["error:AccessDenied"]}).encode()
    s = ui.App(fake).step("ingest")
    assert (s["state"], s["word"], s["drives_failed"]) == ("failed", "Recording check failed", ["rec-a"])
    # a check that ran and said FAIL with its reasons (not an error): it did not pass (⊘), and drives_not_passed names
    # the drive
    restricted[verdict] = json.dumps({"verdict": "FAIL", "reasons": ["too_short"]}).encode()
    s = ui.App(fake).step("ingest")
    assert (s["state"], s["word"], s["drives_not_passed"]) == ("negative", "Recording check did not pass", ["rec-a"])
    restricted[verdict] = json.dumps({"verdict": "PASS"}).encode()
    assert "drives_failed" not in ui.App(fake).step("ingest")
    # the split job runs: its status, as long as it runs
    split = next(j for j in fake.others["batch"].jobs if j["jobId"] == "j-2")
    split["status"] = "RUNNING"
    s = ui.App(fake).step("curation")
    assert (s["state"], s.get("word"), s.get("output")) == ("running", None, None)
    split["status"] = "SUCCEEDED"
    # only the older raw/ drive (no clip index to count): No clip index, not the split job's Succeeded
    for k in [L.drive_key("rec-a"), L.drive_key("dr-b")]:
        del lake[k]
    s = ui.App(fake).step("curation")
    assert (s["state"], s["word"]) == ("idle", "No clip index")
    # no clip index and no older raw/ drive: No clips yet
    for k in [k for k in lake if k.startswith("raw/")] + [L.clips_index_key("own", "dr-b")]:
        del lake[k]
    s = ui.App(fake).step("curation")
    assert (s["state"], s["word"]) == ("idle", "No clips yet")


def test_a_cold_line_never_says_a_succeeded_job_for_ingest_or_curation(fake, tmp_path):
    """The line never reads the drive table. Before any page read it, Ingest and Curation have no lamp colour (never
    the newest job's Succeeded); after a page read it, the line keeps that table's word also past its 30 s, so the
    word does not flip between two loads."""
    from stacks import layout as L

    lake, restricted = fake.s3["lake"].objects, fake.s3["restricted"].objects
    lake[L.drive_key("dr-b")] = json.dumps(
        {"drive_id": "dr-b", "source": "own", "kind": "video", "pii": "unredacted"}
    ).encode()
    for cam in ("front", "rear"):
        restricted[L.drive_prefix("raw", "own", "dr-b") + f"{cam}.mp4"] = b"v"
        restricted[L.drive_prefix("validated", "own", "dr-b") + f"{cam}.mp4.qc.json"] = b"{}"
        lake[L.drive_prefix("anonymised", "own", "dr-b") + f"{cam}.mp4.anon.json"] = b"{}"
        lake[L.clip_done_key("own", "dr-b", cam)] = b"{}"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": n, "cameras": ["front"]} for n in range(3)]}
    ).encode()
    app = ui.App(fake)
    cold = {s["id"]: s for s in app.pipeline()["steps"]}
    assert cold["curation"]["latest_status"] == "SUCCEEDED"  # its newest job: the split of raw/d1/a.mp4
    assert (cold["curation"]["state"], cold["curation"]["word"]) == ("idle", "—")
    assert (cold["ingest"]["state"], cold["ingest"]["word"]) == ("idle", "1 drive")
    app.overview()  # home reads the drive table
    app.cache.expire(("ingest-rows",), 0)  # then its 30 s pass
    assert not app.cache.peek(("ingest-rows",))[0]
    warm = {s["id"]: s for s in app.pipeline()["steps"]}
    assert (warm["curation"]["state"], warm["curation"]["word"]) == ("ok", "3 clips")
    assert (warm["ingest"]["state"], warm["ingest"]["word"]) == ("ok", "1 drive")
    assert all(s.get("word") != "Succeeded" for s in [*cold.values(), *warm.values()] if s["id"] in ui.OUTPUT_STATIONS)
    # the station head: the output word has its own lamp, and Latest is the split job's own status
    page = app.step("curation")
    assert (page["output"], page["word"], page["latest"]["kind"]) == (True, "3 clips", "job")
    got = _station_head(tmp_path, page)
    assert got["lamps"] == [["Output", ["ok", "3 clips"]], ["ok", "SUCCEEDED"]]


# js/pipeline.js headLamps, parts.js whyOn (the stage head; the run head too) and dom.js countsText, with stand-ins for the
# DOM helpers
STATION_HEAD_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8") + fs.readFileSync(page.replace(/pipeline\.js$/, "parts.js"), "utf8");
const fn = (name) => { const at = js.indexOf(`function ${name}(`); return js.slice(at, js.indexOf("\n}\n", at) + 2); };
const t = new Function("dom", `const {stateOf, stepLabel, countsText} = dom;
const stepPill = (s) => [s.state, stepLabel(s)]; const statusPill = (st) => [stateOf(st), st];
const lampGroup = (label, x) => [label, x]; const runLamp = () => "runLamp"; const mask = (x) => x;
const h = (tag, a, ...kids) => ({id: (a || {}).id, hidden: (a || {}).hidden, text: (a || {}).text,
  kids: kids.flat(9).filter((k) => k !== null && k !== undefined)});
${js.split("\n").find((l) => l.startsWith("const benchWord = "))}
${fn("headLamps")}
${fn("benchCount")}
${fn("whyOn")}
return {headLamps, benchCount, whyOn, countsText};`)(dom);
const {step, reason} = JSON.parse(fs.readFileSync(0, "utf8"));
// a Latest lamp as the DOM gives it: its word, and what the lamp appends
const word = {cls: [], classList: {add: (c) => word.cls.push(c)}, setAttribute: (k, v) => { word[k] = v; }};
const added = [];
t.whyOn({querySelector: (q) => (q === ".word" ? word : null), append: (x) => added.push(x)}, reason);
console.log(JSON.stringify({lamps: step.latest ? t.headLamps(step, step.latest, null) : null,
  counts: t.countsText({counts: {drives: 0, unrecorded: 1}}),
  why: {cls: word.cls, title: word.title, tab: word.tabIndex, describedby: word["aria-describedby"], added},
  benches: t.benchCount({benches: {failed: [{step: "Alpamayo (1.5) SFT bench"}]}}, 2)}));
"""


def _station_head(tmp_path, step) -> dict:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    reason = "cosmos-rl exited 1: CUDA out of memory at step 212"
    script = tmp_path / "head.mjs"
    script.write_text(STATION_HEAD_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps({"step": step, "reason": reason}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_the_station_head_puts_a_failed_run_s_reason_on_its_lamp_and_counts_drives_without_a_record_apart(
    fake, tmp_path
):
    # A failed Latest item's reason is no line under the head that points elsewhere: it is the tooltip and the
    # accessible description of the lamp's Failed word, which takes the focus for it (the Latest box's Details have it
    # in full). Ingest's counts: the drive records (as Drives counts them; none: No drive records, never 0 drives),
    # then the older raw/ drives apart. Training's: its performance benches with the failed ones
    got = _station_head(tmp_path, {"state": "idle"})
    reason = "cosmos-rl exited 1: CUDA out of memory at step 212"
    assert got["why"] == {
        "cls": ["has-why"],
        "title": reason,
        "tab": 0,
        "describedby": "stage-latest-why",
        "added": [{"id": "stage-latest-why", "hidden": True, "text": reason, "kids": []}],
    }
    assert got["counts"] == "No drive records, 1 older drive without a record"
    assert got["benches"] == "2 performance benches, 1 failed"
    # a station without an output word: Latest is its word, and nothing leads
    qc = ui.App(fake).step("qc")
    assert _station_head(tmp_path, qc)["lamps"] == [None, ["failed", "Failed"]]


# js/pipeline.js stageCountRows (a stage page's counts, its Stage facts) as text: [a jump], kind:a lamp's word (a count
# has none: the line of stages and the Latest box give the states)
STAGE_COUNTS_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const fn = (name) => { const at = js.indexOf(`function ${name}(`); return js.slice(at, js.indexOf("\n}\n", at) + 2); };
const line = (start) => js.split("\n").find((l) => l.startsWith(start));
const t = new Function("dom", `const {stateOf, stepLabel, plural, drivesText, unrecordedText} = dom;
const h = (tag, a, ...kids) => ({tag, kids}); const jumpTo = () => null;
const status = (kind, text) => ({tag: "status", kind, kids: [text]}); const stepPill = (s) => status(s.state, stepLabel(s));
${line("const pastLimit = ")}
${line("const benchWord = ")}
${line("const asideRuns = ")}
${fn("benchCount")}
${fn("stageCountRows")}
return stageCountRows;`)(dom);
const say = (x) => (x === null || x === undefined ? "" : typeof x === "string" ? x : Array.isArray(x) ? x.map(say).join("")
  : x.tag === "button" ? `[${say(x.kids)}]` : x.tag === "status" ? `${x.kind}:${say(x.kids)}` : say(x.kids));
const out = JSON.parse(fs.readFileSync(0, "utf8")).map(([s, wordFact, running, opts]) =>
  t(s, wordFact, running, opts).filter(([k, v]) => k && v).map(([k, v]) => [k, say(v)]));
console.log(JSON.stringify(out));
"""


def test_a_stage_page_counts_each_subject_once_in_its_stage_facts(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    base = {"dirs": ["d"], "queues": ["q"], "jobs": [], "folderless": []}
    cases = [
        # Scenarios: what needs a look is counted in scenarios (the station's word), never again in runs
        [
            {
                **base,
                "state": "caution",
                "word": "2 of 5 need a look",
                "counts": {"runs": 7, "scenarios": 5, "scenarios_look": 2},
            },
            None,
            [],
            {"onlyLatest": False, "jobsClosed": False},
        ],
        # Ingest: its output word leads; a drive count that the word says already is not said again, and it jumps to
        # the drive list there
        [
            {
                **base,
                "state": "caution",
                "output": True,
                "word": "2 drives · 1 stopped",
                "drives": [{"id": "d1"}],
                "jobs": [{"status": "SUCCEEDED"}],
                "counts": {"drives": 2, "unrecorded": 1, "jobs": 1},
            },
            "Output",
            [],
            {"onlyLatest": False, "jobsClosed": False},
        ],
        # what runs now goes with its own count (a running job with the jobs) and jumps to Running now
        [
            {
                **base,
                "state": "running",
                "jobs": [{"status": "FAILED"}],
                "counts": {"runs": 6, "jobs": 1, "overdue": 2, "look": 1},
            },
            None,
            [{"href": "#/run/a"}, {"href": "#/job/b"}, {"href": "#/run/c"}],
            {"onlyLatest": False, "jobsClosed": True},
        ],
    ]
    script = tmp_path / "counts.mjs"
    script.write_text(STAGE_COUNTS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    scenarios, ingest, busy = json.loads(r.stdout)
    assert scenarios == [["Scenarios", "2 of 5 need a look"], ["Runs", "7 runs"]]
    assert ingest == [
        ["Output", "[2 drives] · 1 stopped · 1 older drive without a record"],
        ["Batch jobs", "1 job"],
    ]
    assert busy == [
        ["Runs", "6 runs · 1 needs a look · [2 running] · [2 past their time limit]"],
        ["Batch jobs", "[1 job, 1 failed] · [1 running]"],
    ]


RUN_WHEN_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const at = js.indexOf("function runWhen(");
const t = new Function("dom", `const {dur, soFar, stateOf, okTime} = dom;
const whenCell = (begin, end, took, about, sub) => ({begin, end, took, ...(sub ? {sub} : {})});
${js.split("\n").find((l) => l.startsWith("const runStart = "))}
${js.slice(at, js.indexOf("\n}\n", at) + 2)}
return runWhen;`)(dom);
const started = new Date(Date.now() - 2 * 3600 * 1000).toISOString();
const r = {started, duration_s: 1800, finished: "2026-10-30T09:20:00Z"};
console.log(JSON.stringify({started, live: t({...r, status: "RUNNING"}), ended: t({...r, status: "SUCCEEDED"}),
  badStart: t({...r, started: "2026-10-30T0-1:00:00Z", status: "SUCCEEDED"}),
  badLive: t({...r, started: "2026-10-30T0-1:00:00Z", execution_started: started, status: "RUNNING"})}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_running_run_s_when_cell_says_so_far_not_an_earlier_attempt_s_duration(tmp_path):
    # A run table's When (js/parts.js runWhen), as the stage head's Running now: a running run has no end and its
    # duration so far, also when its run.json holds an earlier attempt's duration_s and finish; an ended run keeps them
    script = tmp_path / "when.mjs"
    script.write_text(RUN_WHEN_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js"), str(ui.STATIC / "js" / "dom.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    # dur() keeps each number with its unit (a no-break space)
    assert got["live"] == {"begin": got["started"], "end": None, "took": "2\u00a0h 0\u00a0min so far"}
    assert got["ended"] == {"begin": got["started"], "end": "2026-10-30T09:20:00Z", "took": "30\u00a0min"}
    # a start that does not parse (a hand-edited run.json): the finish, marked as the finish
    assert got["badStart"] == {
        "begin": None,
        "end": "2026-10-30T09:20:00Z",
        "took": "30\u00a0min",
        "sub": "finished; start not readable",
    }
    # a start that does not parse does not hide the execution's start, also for the duration so far
    assert got["badLive"] == {"begin": got["started"], "end": None, "took": "2\u00a0h 0\u00a0min so far"}


WHEN_CELL_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const MONTHS = "), js.indexOf("// A run's When:"));
const h = (tag, a, ...kids) => ({cls: a.class || "", text: a.text ?? null, kids: kids.flat(Infinity).filter((k) => k !== null && k !== "")});
const whenCell = new Function("h", "dash", "when", "ago", "local", "okTime", part + "; return whenCell;")(h, () => "\u2014",
  (s) => s, () => "", () => "", (s) => !!s && !Number.isNaN(Date.parse(s)));
// the cell's parts: a nowrap span stays whole on its line, and a plain space between them is where a line can break
const parts = (el) => el.kids.map((k) => (typeof k === "string" ? ["", k] : [k.cls, k.text]));
const at = new Date(Date.now() - 3 * 3600 * 1000).toISOString();
console.log(JSON.stringify([parts(whenCell(at, null, "30 min")), parts(whenCell(at))]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_when_cell_keeps_its_dot_on_the_time_s_line(tmp_path):
    # A run list's When (js/parts.js whenCell): when the duration goes under the time, no line starts with "\u00b7" (the
    # "\u00b7" ends the time's unit); without a duration there is no "\u00b7"
    script = tmp_path / "when_cell.mjs"
    script.write_text(WHEN_CELL_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    took, alone = json.loads(r.stdout)
    (time_cls, time), gap, (took_cls, dur) = took
    assert "nowrap" in time_cls and time.endswith(" \u00b7") and gap == ["", " "], took
    assert "nowrap" in took_cls and dur == "30 min", took
    assert len(alone) == 1 and "\u00b7" not in alone[0][1], alone


# js/run.js runContext (the run head's line under Outcome) and runFailure (What went wrong), with stand-ins for the DOM
RUN_HEAD_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const t = new Function("dom", `const {stateOf, mask, maskErr, cap, sentence, ago, enc} = dom;
const h = (tag, a, ...kids) => ({text: (a || {}).text, kids: kids.flat(9).filter((k) => k !== null && k !== undefined && k !== "")});
const plainWhy = () => ({say: "", log: ""}); const failedChecks = () => ""; const cli = (x) => "pai " + x;
${js.split("\n").find((l) => l.startsWith("const isObj = "))}
const launchLike = () => null; const relaunchNotes = () => []; const relaunchAbout = () => null; const code = (x) => x; const link = (href, x) => x;
const fixSection = (o, lead, steps) => ({lead, steps}); const whenEl = (x) => x; const statusPill = (x) => ({textContent: x});
const jumpTo = () => {}; const isCmd = () => false; const viewButton = () => "log"; const monoLink = (href, x) => x;
${cut("const FAIL_STATES = ", "// What each retrying state")}
${cut("const BAD = [", "async function viewRun(")}
return {runContext, runFailure};`)(dom);
const {bench, gate, training, sup} = JSON.parse(fs.readFileSync(0, "utf8"));
const [fail] = t.runFailure("gpu", "alpamayo15", bench.info.run_id, bench, null, null, null, null);
// What went wrong's steps on the run page, where the run's station (Training) is known
const again = (dir, r) => t.runFailure("gpu", dir, r.info.run_id, r, null, null, null, training)[0].steps.filter(Boolean)
  .map((x) => [x.say, x.cmds || null]);
console.log(JSON.stringify({why: fail.lead[1] ? fail.lead[1].kids.join("") : null, lead: fail.lead[0],
  jump: t.runContext(bench, null), gate: t.runContext(gate, null),
  plain: t.runContext({...gate, results: {...gate.results, headline: undefined}}, null).kids[0].text,
  again: again("alpamayo15", bench), sup: again("alpamayo2super", sup)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_run_head_says_a_warning_once_and_a_failure_without_a_reason_says_where_to_look(fake, tmp_path):
    # A gate's Outcome lamp says its warning in a few words (the headline: GO, 1 warning: …): no line under it repeats
    # it, and Results says the sentence once; without a headline the line gives the warning. A failed bench that
    # recorded no reason and wrote no bench.log: What went wrong says so, and where its record is. Its next step is
    # its bench's plan line (Launch cannot fill a bench), never a dead end: Alpamayo 2 Super has one per version
    rid, sid = ru("benchnolog", 0), ru("supernolog", 0)
    fake.s3["gpu"].objects[run_key("alpamayo15", rid, "run.json")] = run_json("alpamayo15", rid, "FAILED")
    fake.s3["gpu"].objects[run_key("alpamayo2super", sid, "run.json")] = run_json("alpamayo2super", sid, "FAILED")
    app = ui.App(fake)
    bench, sup = app.run("alpamayo15", rid), app.run("alpamayo2super", sid)
    training = next(s for s in app.steps() if s["id"] == "training")
    assert bench["info"]["status"] == "FAILED" and not any(o["key"].endswith("bench.log") for o in bench["files"])
    warm = "The two batches ran other warm-ups on the logged path"
    gate = {
        "info": {"status": "SUCCEEDED"},
        "results": {
            "status": {"kind": "ok", "word": "GO"},
            "warnings": [warm],
            "headline": "GO, 1 warning: the warm-ups differ",
        },
    }
    script = tmp_path / "head.mjs"
    script.write_text(RUN_HEAD_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps({"bench": bench, "gate": gate, "training": training, "sup": sup}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["gate"] is None and got["plain"] == f"{warm}."
    assert got["why"] == "It recorded no reason and wrote no log: its record is under Files."
    # with no reason, phase or log, the head has no jump line that says its Run lamp again, and What went wrong no
    # lead that says Finished and Duration again
    assert got["jump"] is None and got["lead"] is None
    bench_cmd = f"{CLI} launch alpamayo-bench --alpamayo-version"
    follow = "Follow the new run: the launch prints its run ID."
    assert got["again"] == [
        ["Launch it again:", [f"{bench_cmd} 1.5"]],
        [follow, ["pai runs show alpamayo15/<run-id>"]],
    ]
    assert got["sup"] == [
        ["Launch it again with the line of its version:", [f"{bench_cmd} 2", f"{bench_cmd} 2sft"]],
        [follow, ["pai runs show alpamayo2super/<run-id>"]],
    ]


def test_a_failed_drive_says_why_it_failed():
    # the drive's state carries the reason of its first failed step and when it failed: the verdict's reasons and time,
    # else the failed job's reason and stop
    from pipeline_cli.lib import recording as R

    job = {
        "id": "j-1",
        "status": "FAILED",
        "reason": "Essential container in task exited",
        "stopped": "2026-01-02T03:04:05Z",
    }
    qc = R._merge("qc", [R._box("qc", True, False, None), R._box("qc", False, False, job)])
    assert R._drive_state([qc], 0) == {
        "kind": "failed",
        "word": "QC failed",
        "reason": job["reason"],
        "at": job["stopped"],
    }
    run = "01jaaaaaaaaaaaaaaaaaaaaaaa"
    # a FAIL verdict of an unexpected error (error:<type>, the recording job's error path): the check did not complete
    check = R._box("extracted", False, True, None, why=["error:AccessDenied"], at="2026-01-02T03:04:05+00:00", run=run)
    assert (check["state"], check["reason"], check["at"]) == ("failed", "error:AccessDenied", "2026-01-02T03:04:05Z")
    assert R._drive_state([check], 0)["run"] == run
    assert "reason" not in R._box("qc", True, False, None) and "at" not in R._box("qc", False, False, None, at="x")
    # a FAIL verdict with the check's reasons, a QC quarantine: the check ran and said no (negative, ⊘), its reason and
    # time kept; a step that failed outranks one that did not pass
    said = R._box("extracted", False, True, {"id": "j-2", "status": "FAILED"}, why=["too_short"], at=job["stopped"])
    assert (said["state"], said["reason"], said["at"]) == ("negative", "too_short", job["stopped"])
    assert R._drive_state([said], 0) == {
        "kind": "negative",
        "word": "Recording check did not pass",
        "reason": "too_short",
        "at": job["stopped"],
    }
    held = R._merge("qc", [R._box("qc", True, False, None), R._box("qc", False, True, None)])
    assert (held["state"], R._drive_state([held], 0)["word"]) == ("negative", "Did not pass QC")
    assert R._drive_state([said, qc], 0)["word"] == "QC failed"


def test_a_drive_stopped_before_a_step_whose_queue_is_off_says_why_and_what_turns_it_on():
    # "Stopped before recording check" alone sent the operator to wait for a job that is never queued
    from pipeline_cli.lib import recording as R

    check = R._box("extracted", False, False, None)
    late = R.INGEST_WAIT_S + 1
    assert "reason" not in R._drive_state([check], late)
    st = R._drive_state([check], late, {"recording": R.QUEUE_GATES["recording"]})
    assert st["kind"] == "caution" and st["reason"].startswith("Its recording check jobs are off: set ")
    assert R.QUEUE_GATES["recording"] in st["reason"]


# js/pipeline.js offJobsWhy (Home's drives row) with dom.js's own cap and sentence
OFF_JOBS_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [page, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const js = fs.readFileSync(page, "utf8");
const at = js.indexOf("const OFF_JOBS = ");
const t = new Function("dom", `const {cap, sentence} = dom; ${js.slice(at, js.indexOf("\n};\n", at) + 4)} return offJobsWhy;`)(dom);
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map(t)));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_home_s_drives_row_says_a_step_s_jobs_off_once_for_all_its_drives(tmp_path):
    # The row names two or more drives, so the reason that stops them all is plural and whole ("Its" named one drive),
    # and the setting is in it; any other reason keeps the row's own words (null)
    from pipeline_cli.lib import recording as R

    check = R._box("extracted", False, False, None)
    late = R.INGEST_WAIT_S + 1
    off = R._drive_state([check], late, {"recording": R.QUEUE_GATES["recording"]})["reason"]
    script = tmp_path / "off.mjs"
    script.write_text(OFF_JOBS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(
            [off, "Its blurring jobs are not deployed: deploy PhysicalAiAutoIngest", "error:AccessDenied"]
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        f"Recording checks are off: set {R.QUEUE_GATES['recording']} in pai.toml, then deploy.",
        "Blurring jobs are not deployed: deploy PhysicalAiAutoIngest.",
        None,
    ]


def test_a_failed_drive_whose_files_a_newer_drive_passed_is_replaced(server, fake):
    """The recording check's time is its verdict.json's; a failed drive whose files (files_sha256) a newer Ready drive
    of the same source and kind holds is Replaced, not failed; the rows carry no files_sha256."""
    from pipeline_cli.lib import recording as R
    from stacks import layout as L

    run, sha = "01jaaaaaaaaaaaaaaaaaaaaaaa", "a" * 64
    fake.s3["lake"].objects[L.drive_key("rec-a")] = json.dumps(
        {"drive_id": "rec-a", "source": "own", "kind": "recording", "pii": "redacted", "files_sha256": sha}
    ).encode()
    restricted = fake.s3["restricted"].objects
    restricted[L.drive_prefix("raw", "own", "rec-a") + "x.mcap"] = b"m"
    restricted[L.extracted_record_key("own", "rec-a", run, "verdict.json")] = json.dumps(
        {"verdict": "FAIL", "reasons": ["error:AccessDenied"], "finished": "2026-01-02T03:04:05Z"}
    ).encode()
    d = json.loads(request(server, "GET", "/api/overview")[1])
    a = next(x for x in d["drive_rows"]["drives"] if x["name"] == "rec-a")
    failed = {"kind": "failed", "word": "Recording check failed", "reason": "error:AccessDenied"}
    assert a["state"] == {**failed, "at": "2026-01-02T03:04:05Z", "run": run} and "files_sha256" not in a

    def row(name, ingested, files, state):
        head = [{"id": "raw"}, {"id": "extracted", "at": "2026-01-03T00:00:00Z"}]
        same = {"source": "own", "kind": "recording", "flow": {"head": head}}
        return {"name": name, "ingested": ingested, "files_sha256": files, "state": state, **same}

    ok = {"kind": "ok", "word": "Ready"}
    rows = R._replaced(
        [
            row("new", "2026-01-03T00:00:00Z", sha, ok),
            row("old", "2026-01-02T00:00:00Z", sha, failed),
            row("other", "2026-01-02T00:00:00Z", "b" * 64, failed),
            row("older", "2026-01-01T00:00:00Z", "b" * 64, ok),
        ]
    )
    state = {x["name"]: x["state"] for x in rows}
    by = {"name": "new", "at": "2026-01-03T00:00:00Z", "check": True}
    assert state["old"] == {"kind": "idle", "word": "Replaced", "by": by, "was": failed}
    assert state["other"] == failed  # a Ready drive that came in before the failure does not replace it
    assert not any("files_sha256" in x for x in rows)


def test_a_lambda_cause_shows_only_its_error_message():
    # a Lambda task's cause is its error as JSON: the request ID and stack trace are detail for the console
    raw = json.dumps(
        {
            "errorMessage": "VcpuLimitExceeded: raise the quota",
            "errorType": "LaunchFailed",
            "requestId": "r-1",
            "stackTrace": ["File handler.py"],
        }
    )
    assert ui.cause_text(raw) == "VcpuLimitExceeded: raise the quota"
    assert ui.cause_text("States.Timeout") == "States.Timeout" and ui.cause_text(None) == ""
    # a Batch task's cause is its job record: its name, exit code and reason, and its job ID for the job page's link
    job = json.dumps(
        {
            "JobId": "0b1c2d3e-aaaa-bbbb-cccc-1234567890ab",
            "JobName": "alpasim-x",
            "Status": "FAILED",
            "StatusReason": "Essential container in task exited",
            "Container": {"ExitCode": 1, "LogStreamName": "s/1"},
        }
    )
    assert ui.cause_text(job) == "alpasim-x exited 1: Essential container in task exited"
    assert ui.batch_job_id(job) == "0b1c2d3e-aaaa-bbbb-cccc-1234567890ab" and ui.batch_job_id(raw) is None
    # a nested execution's cause is its child's, with the child's ARN for the page's link
    child = "arn:aws:states:us-east-2:123456789012:execution:pai-auto-loop:run-1"
    nested = json.dumps({"Cause": raw, "Error": "Ec2LaunchFailed", "ExecutionArn": child})
    assert ui.cause_text(nested) == "Ec2LaunchFailed: VcpuLimitExceeded: raise the quota"
    assert ui.child_execution(nested) == child and ui.child_execution(raw) is None


def test_a_variant_shows_what_the_run_recorded_not_the_checkout_preset():
    # the model of run.json and each preset's conditions from summary.json; what it did not record stays None
    samples = [
        {
            "preset": "rain",
            "conditions": {
                "prompt": "wet road",
                "controls": {"depth": {"control_weight": 1.0}},
                "guidance": 6,
                "seed": None,
            },
        }
    ]
    v = ui._variant(samples, {"models": [{"name": "nvidia/Cosmos-Transfer2.5-2B"}]}, ["rain"])
    out = ui.finish_results({"status": {"kind": "ok", "word": "Accepted"}, "variant": v}, "gpu", "p/", set(), [])
    assert out["variant"] == {
        "model": "nvidia/Cosmos-Transfer2.5-2B",
        "presets": [
            {
                "name": "rain",
                "prompt": "wet road",
                "negative": None,
                "controls": "depth 1 (input video)",
                "guidance": 6,
                "seed": None,
                "steps": None,
            }
        ],
    }
    # each control names its source: the LiDAR depth of NCORE_CONTROL=lidar (run.json params), not the input video
    lidar = ui._variant(samples, {"params": {"ncore_control": "lidar"}}, ["rain"])
    assert lidar["presets"][0]["controls"] == "depth 1 (LiDAR)"
    # a seed or steps that summary.json leaves empty comes from the spec file that ran (its resolved value)
    spec = {"outputs/rain/c_rain.json": {"prompt": "other", "seed": 2025, "num_steps": 35}}
    both = ui._variant(samples, {}, ["rain"], spec)["presets"][0]
    assert (both["prompt"], both["seed"], both["steps"]) == ("wet road", 2025, 35)


def test_a_search_can_start_while_another_runs(fake, monkeypatch):
    # each search is its own run: one that bin/search.sh still follows (minutes on a search instance) does not hold off
    # the next; the cap of followed launches (Launches.start's MAX_FOLLOWED) still applies
    app = ui.App(fake, operate=True)
    seen = []
    monkeypatch.setattr(app.launches, "start", lambda *a, **k: seen.append(k) or {"id": 1})
    app.search({"query": "rain", "k": 5, "mode": "keyword", "filter": "tag_weather=rain", "dry_run": False})
    assert seen[0]["one_of"] is None and seen[0]["meta"]["search"] is True


def test_a_set_is_saved_by_search_save_after_its_dry_run(fake, monkeypatch):
    # NAME and FROM of bin/search_save.py from the page's set; read-only refuses, a bad name or source never starts
    app = ui.App(fake, operate=True)
    seen = []
    monkeypatch.setattr(
        app.launches, "start", lambda argv, options, env, **k: seen.append((argv, options, k)) or {"id": 1}
    )
    req = {"name": "rainy-nights", "from": [f"{SQ}:1,3"], "dry_run": True}
    app.search_save(req)
    argv, options, k = seen[0]
    assert argv == [sys.executable, "-I", "bin/search_save.py"] and options == {
        "NAME": "rainy-nights",
        "FROM": f"{SQ}:1,3",
    }
    assert k["dry_run"] is True and k["one_of"] == "search_save"
    for bad in ({"name": "rainy nights"}, {"from": [f"{SQ}:1", f"{SQ}:2"]}, {"from": ["x:1"]}, {"from": f"{SQ}:1"}):
        with pytest.raises(ui.BadKey):
            app.search_save({**req, **bad})
    with pytest.raises(ui.Forbidden, match="read-only"):
        ui.App(fake).search_save(req)


# js/parts.js fadeEdge on a stand-in box that scrolls sideways: 600 px wide, its rect from x 100 to 700, its content
# over px wider. Its focusin (focusInView) gets a control's rect as the page has it at that moment
FOCUS_VIEW_JS = r"""
import fs from "node:fs";
const parts = fs.readFileSync(process.argv[2], "utf8");
const atEnd = /^const atEnd = .*$/m.exec(parts)[0];
const fn = parts.slice(parts.indexOf("const SCROLL_SLACK = "), parts.indexOf("function markScroll("));
const {fadeEdge} = new Function(`${atEnd}\n${fn}\nreturn {fadeEdge};`)();
const box = (over, left = 0, slack) => {
  const on = {}, cls = new Set();
  const w = {scrollWidth: 600 + over, clientWidth: 600, scrollLeft: left, dataset: {},
    addEventListener: (k, f) => { on[k] = f; }, classList: {toggle: (c, v) => (v ? cls.add(c) : cls.delete(c))},
    getBoundingClientRect: () => ({left: 100, right: 700})};
  fadeEdge(w, slack);
  return {w, on, cls};
};
// key: a keyboard focus (:focus-visible); a mouse press focuses with key false
const focus = (left, l, r, key = true) => {
  const b = box(200, left);
  b.on.focusin({target: {getBoundingClientRect: () => ({left: l, right: r}), matches: (s) => s === ":focus-visible" && key}});
  return b.w.scrollLeft;
};
const self = box(200);
self.on.focusin({target: self.w});
// a box of 1 px slack that overflows by 2 px: it scrolls, so its fade shows until it reaches its end
const notes = box(2, 0, 1), start = [...notes.cls].sort();
notes.w.scrollLeft = 2;
notes.on.scroll();
console.log(JSON.stringify({ring: focus(0, 650, 698), part: focus(0, 680, 760), left: focus(100, 98, 150),
  inside: focus(0, 200, 300), self: self.w.scrollLeft, notes: [start, [...notes.cls].sort()],
  table: [...box(40, 38.5).cls].sort(), mouse: [focus(0, 680, 760, false), focus(100, 98, 150, false)]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_control_that_takes_the_focus_in_a_box_that_scrolls_shows_with_its_ring(tmp_path):
    # WCAG 2.4.11: Chrome does not scroll a focus target that shows in part inside a box that scrolls (Find similar
    # in a Table of hits, a Runs row's actions), so js/parts.js fadeEdge scrolls the box until the control and its
    # 4 px focus ring show, to the left, or clear of the 40 px fade on the right (a control under the fade moves out of
    # it); a control in sight and the box itself (a scroll region) move nothing. .at-end never takes more than the
    # box's slack: a box of 1 px slack that overflows by 2 px gets its fade until it reaches its end, and a
    # table 1.5 px short of its end is at its end. A mouse press (no :focus-visible) scrolls nothing, so its click
    # lands on the control it pressed
    script = tmp_path / "focus_view.mjs"
    script.write_text(FOCUS_VIEW_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert (got["ring"], got["part"], got["left"], got["inside"], got["self"]) == (38, 100, 94, 0, 0)
    assert got["notes"] == [["scrolls"], ["at-end", "scrolls"]]
    assert got["table"] == ["at-end", "scrolls"]
    assert got["mouse"] == [0, 100]  # the box stays where it was (scrollLeft 0 and 100)


def test_the_face_is_the_same_on_every_page_the_whole_line_and_the_flywheel_band_closed():
    # One face on every page and at every width, as home's: the whole line (no folded form, no toggle in its head
    # that moves), each station with its mark, its part labels and its names at one size; then the Flywheel band,
    # closed, with its toggle first in its head so that it never moves, then its ⓘ and the mark of what waits, which
    # the toggle names as its description. No rule of the face differs by the page (body[data-view]) or folds the line,
    # so the loading strip has one height for every page. The drawn icon over each station's mark (.st-icon) is in the
    # face: it shows on every page, not on home only. The current stage keeps its raised plate, which ends at the
    # station's edge above 560 px: the gap to the next station stays whole
    css = css_rules((ui.STATIC / "app.css").read_text())
    face = (".station", ".st-icon", ".part-label", ".line", "#strip", "#flywheel-band", ".fw-", ".face")
    assert not [s for s in css if "data-view" in s and any(k in s for k in face)]
    assert not [s for s in css if "is-folded" in s or "strip-fold" in s or "flywheel-fold" in s]
    plate = css['.station[aria-current="page"]::before']
    assert (plate["background"], plate["inset"]) == ("var(--raised)", "-4px 0 -4px -4px")
    html = (ui.STATIC / "index.html").read_text()
    part = html[html.index('<section class="face"') : html.index('<main id="view">')]
    head = re.search(
        r'<section id="flywheel-band"([^>]*)>\s*<div class="fw-head">\s*<button id="fw-toggle"([^>]*)>', part
    )
    assert (
        head and "hidden" not in head[1] and 'aria-expanded="false"' in head[2] and 'aria-controls="fw-body"' in head[2]
    )
    assert '<div id="fw-body" class="fw-body" hidden>' in part
    assert 'aria-describedby="fw-mark"' in head[2]
    assert re.search(r'<span id="fw-info"></span>\s*<span id="fw-mark" class="fw-mark"></span>\s*</div>', part)


# js/pipeline.js wireStripToggle on stand-ins for the caret and the line: each click calls every listener
STRIP_TOGGLE_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("function wireStripToggle()"), js.indexOf("const pastLimit = "));
class El {
  constructor() { this.attrs = {}; this.dataset = {}; this.on = []; this.hidden = false; this.title = ""; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(k, f) { if (k === "click") this.on.push(f); }
  click() { this.on.forEach((f) => f()); }
}
const els = {"strip-toggle": new El(), strip: new El()};
const wire = new Function("$", `${part}\nreturn wireStripToggle;`)((id) => els[id]);
wire();
wire();
const btn = els["strip-toggle"], strip = els.strip;
const state = () => [strip.hidden, btn.attrs["aria-expanded"], btn.title];
btn.click();
const hidden = state();
btn.click();
console.log(JSON.stringify({hidden, shown: state()}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_caret_at_the_face_s_top_right_hides_and_shows_the_whole_line_in_its_place(tmp_path):
    # Hide stages and Show stages: one caret, the last item of the face's head after a spacer (its top right) and
    # before the line that it controls, so it keeps its place whether the line shows or not, on every page. A click
    # hides the whole line (never a folded part of it), the next shows it again, and the caret says which in
    # aria-expanded and its title. The page wires it once
    html = (ui.STATIC / "index.html").read_text()
    head = html[html.index('<section class="face"') : html.index('<nav id="strip"')]
    last = re.search(
        r'<span class="spacer"></span>\s*<button id="strip-toggle"([^>]*)>.*?</button>\s*</div>\s*$', head, re.S
    )
    assert last and 'aria-controls="strip"' in last[1] and 'aria-expanded="true"' in last[1]
    script = tmp_path / "strip_toggle.mjs"
    script.write_text(STRIP_TOGGLE_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got == {"hidden": [True, "false", "Show stages"], "shown": [False, "true", "Hide stages"]}


# js/parts.js dockAbout on a stand-in for the page (#view) and its side panel (#detail): elements with classes,
# children, a parent, the display that app.css gives them and the focus (a move takes it off, as in a browser).
# aboutButton makes a new About for a key. Each step says where About is
DOCK_ABOUT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("function dockAbout()"), js.indexOf("// Name the panel from its group legends"));
globalThis.document = {activeElement: null};
globalThis.getComputedStyle = (e) => ({display: e.display});
class El {
  constructor(cls, kids = [], data = {}) {
    this.cls = cls.split(" "); this.kids = []; this.dataset = data; this.hidden = false; this.parent = null;
    this.display = "block";
    kids.forEach((k) => this.append(k));
  }
  get classList() { return {contains: (c) => this.cls.includes(c)}; }
  get children() { return this.kids; }
  get firstElementChild() { return this.kids[0] || null; }
  focus() { document.activeElement = this; }
  remove() {
    if (document.activeElement === this) document.activeElement = null;
    if (this.parent) this.parent.kids = this.parent.kids.filter((x) => x !== this);
    this.parent = null;
  }
  append(k) { k.remove(); k.parent = this; this.kids.push(k); }
  prepend(k) { k.remove(); k.parent = this; this.kids.unshift(k); }
  replaceChildren(...xs) { [...this.kids].forEach((k) => k.remove()); xs.forEach((x) => this.append(x)); }
  all() { return this.kids.flatMap((k) => [k, ...k.all()]); }
  querySelector(sel) {
    if (sel !== ".page-head[data-about]") throw new Error(sel);
    return this.all().find((e) => e.classList.contains("page-head") && e.dataset.about) || null;
  }
}
let made = 0;
const about = (key) => { made += 1; return new El("quiet about-btn", [], {key}); };
const view = new El("view"), aside = new El("plate plate-detail");
const dock = new Function("$", "aboutButton", `${part}\nreturn dockAbout;`)((id) => ({view, detail: aside})[id], about);
const head = (key, ...acts) => new El("page-head", [new El("head-main"), new El("head-actions", [about(key), ...acts])],
  key ? {about: key} : {});
const where = () => {
  const btns = [...view.all(), ...aside.all()].filter((e) => e.classList.contains("about-btn"));
  const cluster = view.all().find((e) => e.classList.contains("head-actions"));
  return {head: btns.filter((b) => view.all().includes(b)).length,
    panel: btns.filter((b) => aside.kids.includes(b)).length,
    first: aside.firstElementChild ? aside.firstElementChild.cls.join(" ") : null,
    cluster: cluster ? !cluster.hidden : null, key: btns.length === 1 ? btns[0].dataset.key : null};
};
const out = {};
// a page with a panel: its About moves to the panel's top; its head keeps no empty action group
view.replaceChildren(head("page:checks"));
aside.replaceChildren(new El("dgroup"), new El("dgroup cmds-group"));
const first = view.all().find((e) => e.classList.contains("about-btn"));
dock();
out.moved = {...where(), same: aside.firstElementChild === first};
// the panel alone drawn again: About comes back from the head's key, once
aside.replaceChildren(new El("dgroup"));
dock();
out.panelAgain = where();
// the page drawn again with the panel's About still there: still one About, in the panel
view.replaceChildren(head("page:checks"));
dock();
out.pageAgain = where();
// the panel goes: About is back in the head
aside.replaceChildren();
aside.hidden = true;
dock();
out.noPanel = where();
// only the panel's skeleton (no group yet): About stays in the head
aside.hidden = false;
view.replaceChildren(head("page:cache", new El("btn")));
aside.replaceChildren(new El("skel-detail"));
dock();
out.skeleton = where();
// a head with another action keeps it when About moves
aside.replaceChildren(new El("dgroup"));
dock();
out.withAction = where();
// below 960 px a run page's Run facts sit under its head, and app.css hides them in the panel: with no other group the
// panel shows nothing, so About, which had the focus in the panel, goes to the head and keeps the focus; at 960 px
// and more it is back in the panel, with the focus
const runFacts = new El("dgroup run-facts");
view.replaceChildren(head("run:nurec", new El("btn")));
aside.replaceChildren(runFacts);
dock();
aside.firstElementChild.focus();
runFacts.display = "none";
dock();
const focused = () => !!document.activeElement && document.activeElement.classList.contains("about-btn");
out.narrow = {...where(), focus: focused()};
runFacts.display = "block";
dock();
out.wide = {...where(), focus: focused()};
// a head without a key (home's) never moves
view.replaceChildren(head(null));
aside.replaceChildren(new El("dgroup"));
dock();
out.noKey = where();
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_about_this_page_opens_from_the_side_panel_on_a_page_that_has_one(tmp_path):
    # About this page (About this stage, About this step) leaves the page head on every page with a side panel and
    # heads the panel instead, before its first group: after each draw, also when only the panel or only the page is
    # drawn again, there is one About and it is in the panel. A page whose panel goes, shows only its skeleton, or
    # shows no group (below 960 px a run page with Run facts alone) has About in its head, and a move keeps About's
    # focus; a head that had no other action hides its action group, one with another keeps it
    script = tmp_path / "dock_about.mjs"
    script.write_text(DOCK_ABOUT_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    docked = {"head": 0, "panel": 1, "first": "quiet about-btn", "cluster": False, "key": "page:checks"}
    assert got["moved"] == {**docked, "same": True}
    assert got["panelAgain"] == got["pageAgain"] == docked
    assert got["noPanel"] == {"head": 1, "panel": 0, "first": None, "cluster": True, "key": "page:checks"}
    assert got["skeleton"] == {"head": 1, "panel": 0, "first": "skel-detail", "cluster": True, "key": "page:cache"}
    assert got["withAction"] == {
        "head": 0,
        "panel": 1,
        "first": "quiet about-btn",
        "cluster": True,
        "key": "page:cache",
    }
    narrow = {"head": 1, "panel": 0, "first": "dgroup run-facts", "cluster": True, "key": "run:nurec", "focus": True}
    assert got["narrow"] == narrow
    assert got["wide"] == {**narrow, "head": 0, "panel": 1, "first": "quiet about-btn"}
    assert got["noKey"] == {"head": 1, "panel": 0, "first": "dgroup", "cluster": True, "key": None}


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_clip_window_keeps_its_filter_after_back_and_names_its_camera_as_a_hit_card_does(fake, tmp_path):
    """js/hits.js clipWindowSection: Back from a card's caption run draws the window as a new view (no redraw keeps
    its filter), so the page keeps each window's filter text in its memory: the window comes back with it, and another
    window starts without one. A window card names its camera as a hit card does (indexCamName, with the clip index's
    and the window's cameras), not by the words of its key."""
    from stacks import layout as L

    lake = fake.s3["lake"].objects
    prefix = L.clips_index_key("own", "dr-b")[: -len("clips.json")]
    cam = "camera_front_wide"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": [cam], "clips": [{"clip": n, "cameras": [cam]} for n in range(3)]}
    ).encode()
    lake[f"{prefix}clip=000001/{cam}.captions.json"] = json.dumps(
        {
            "schema_version": L.CAPTION_SCHEMA,
            "run_id": ru("cap-back"),
            "clips": [
                {
                    "name": f"{cam}.mp4",
                    "caption": None,
                    "withheld": L.TEXT_WITHHELD,
                    "text_guardrail": {"verdict": "blocked"},
                }
            ],
        }
    ).encode()
    first = ui.App(fake).window_clips(prefix)
    script = tmp_path / "back.mjs"
    head = REDRAW_JS[: REDRAW_JS.index("draw(input.first);")]
    stand_in = "{cameras: []}, (c) => c);"
    assert stand_in in head
    script.write_text(
        head.replace(stand_in, '{cameras: []}, (c, names) => `${c} of ${names.join("+")}`);')
        + r"""
draw(input.first);
filter("withheld");
const before = look(cards());
ROOT.replaceChildren();
draw(input.first);
const back = {...look(cards()), value: ROOT.querySelector("input.filter").value};
ROOT.replaceChildren(clipWindowSection("lake", input.other, input.first));
console.log(JSON.stringify({before, back, other: ROOT.querySelector("input.filter").value,
  sub: ROOT.querySelector(".hit-sub").textContent}));
"""
    )
    r = subprocess.run(
        [
            "node",
            str(script),
            str(ui.STATIC / "js" / "hits.js"),
            str(ui.STATIC / "js" / "router.js"),
            (ui.STATIC / "js" / "dom.js").as_uri(),
        ],
        input=json.dumps({"prefix": prefix, "first": first, "other": prefix.replace("dr-b", "dr-c")}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    held = {"told": "1 of 3 clips matches “withheld”.", "shown": [first["items"][1]["name"]]}
    assert {k: got["before"][k] for k in held} == held
    assert {k: got["back"][k] for k in (*held, "value")} == {**held, "value": "withheld"}
    assert got["other"] == ""
    assert got["sub"] == f"{cam} of {cam}"


# js/hits.js heldPlans with HELD_JS's stand-ins: the plan block's parts, each its class, words and links
HELD_FIRST_JS = (
    HELD_JS[: HELD_JS.index("const filter = /const CARD_WORDS")]
    + r"""
const xs = JSON.parse(fs.readFileSync(0, "utf8"));
const links = (n) => (typeof n === "string" ? [] : [...(n.href ? [n.href] : []), ...n.kids.flatMap(links)]);
const parts = (n) => n.kids.map((k) => [k.cls || null, words(k), links(k)]);
console.log(JSON.stringify([parts(m.heldPlans(xs, true)), parts(m.heldPlans(xs))]));
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_clip_window_s_caption_plan_says_to_make_the_cache_ready_while_the_caption_image_differs(fake, tmp_path):
    # A card whose text check could not run gets the plan that captions its drive again. While the deployed caption
    # job's image tag differs from the checkout's (the Cache page's state differs), that launch refuses: /api/clips
    # says cache_first, and the plan block says to make the cache ready first, with a link to the Cache page. With the
    # pinned tag, or no published tag, the plan stands alone
    from stacks import layout as L

    lake = fake.s3["lake"].objects
    prefix = L.clips_index_key("own", "dr-b")[: -len("clips.json")]
    cam = "camera_front_wide"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": [cam], "clips": [{"clip": 0, "cameras": [cam]}]}
    ).encode()
    lake[f"{prefix}clip=000000/{cam}.captions.json"] = json.dumps(
        {
            "schema_version": L.CAPTION_SCHEMA,
            "run_id": ru("cap-first"),
            "clips": [
                {
                    "name": f"{cam}.mp4",
                    "caption": None,
                    "withheld": L.TEXT_WITHHELD,
                    "text_guardrail": {"verdict": "error"},
                }
            ],
        }
    ).encode()

    def clips(tag):
        if tag:
            fake.ssm.params["/pai-auto/ingest/caption-image-tag"] = tag
        fake.others["ecr"] = FakeECR((), caption=[tag] if tag else [])
        return ui.App(fake).window_clips(prefix)

    none = clips(None)
    assert none["items"][0]["plan"] and "cache_first" not in none
    moved = clips("0123456789ab")
    assert moved["cache_first"] is True
    assert "cache_first" not in clips(pins.caption_image()["tag"])
    # The pinned tag published but not in ECR (missing): the launch refuses with the fill's plan, so the line shows too
    fake.others["ecr"] = FakeECR((), caption=[])
    assert ui.App(fake).window_clips(prefix)["cache_first"] is True
    script = tmp_path / "held_first.mjs"
    script.write_text(HELD_FIRST_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js"), (ui.STATIC / "js" / "dom.js").as_uri()],
        input=json.dumps(moved["items"]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    first, alone = json.loads(r.stdout)
    assert first[0] == ["cmd-say held-first", "First make the cache ready (Cache).", ["#/cache"]]
    assert first[1:] == alone and [cls for cls, _, _ in alone] == ["next-cmd"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_an_all_withheld_caption_run_gives_no_head_line_that_repeats_its_outcome(fake, tmp_path):
    # A caption run whose captions the text check all withheld: the Outcome's word says it, and Results gives the
    # runner's warning once. The short form of the warnings is that word, so the line under the lamps (js/run.js
    # runContext) is left out; a caution with another short form keeps its line
    lake, rid = fake.s3["lake"].objects, ru("cap-once")
    uri = lambda n, kind: f"s3://lake-bucket/{layout.clip_file('own', 'drv1', n, 'front', kind)}"  # noqa: E731
    doc = json.loads(run_json("caption", rid, status="SUCCEEDED"))
    warning = "Every caption was withheld by the text check; none stored."
    doc.update(
        exit_code=0,
        params={"warning": warning},
        inputs=[{"name": "clip", "uri": uri(n, "mp4")} for n in (0, 1)],
        outputs=[{"name": "captions-withheld", "uri": uri(n, "captions.json")} for n in (0, 1)],
    )
    lake[run_key("caption", rid) + "run.json"] = json.dumps(doc).encode()
    held = ui.App(fake).run("caption", rid, "lake")
    res = held["results"]
    assert res["headline"] == res["status"]["word"] == "All withheld by the text check: none stored"
    assert res["warnings"] == [warning] and res["no_fault"] is True
    script = tmp_path / "head_once.mjs"
    script.write_text(
        RUN_HEAD_JS[: RUN_HEAD_JS.index("const {bench, gate, training, sup}")]
        + r"""
const held = JSON.parse(fs.readFileSync(0, "utf8"));
const other = t.runContext({...held, results: {...held.results, headline: "1 clip needs a look"}}, null);
console.log(JSON.stringify([t.runContext(held, null), other && other.kids[0].text]));
"""
    )
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(held),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [None, "1 clip needs a look"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_failed_result_with_its_own_headline_and_no_warning_heads_with_that_headline(tmp_path):
    # An agreement check that misses its limits in two strata of one check: the head says the reader's headline, not
    # the two rows' names ("Catches your fails · Catches your fails")
    miss = "2 checks miss their limit, 1 family below limit"
    row = {"title": "Catches your fails", "kind": "failed", "word": "Below limit"}
    run = {
        "info": {"status": "SUCCEEDED"},
        "results": {"status": {"kind": "failed", "word": "Does not agree"}, "headline": miss, "attention": [row, row]},
    }
    script = tmp_path / "own_headline.mjs"
    script.write_text(
        RUN_HEAD_JS[: RUN_HEAD_JS.index("const {bench, gate, training, sup}")]
        + r"""
console.log(JSON.stringify(t.runContext(JSON.parse(fs.readFileSync(0, "utf8")), null).kids[0].text));
"""
    )
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(run),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == miss


# js/parts.js runWhen with RUN_WHEN_JS's stand-in of whenCell; whenCell itself with a stand-in h that keeps the
# attributes; js/pipeline.js runningRows (Running now) with small stand-ins
RUN_UNREAD_JS = (
    RUN_WHEN_JS[: RUN_WHEN_JS.index("const started = new Date")]
    + r"""
const listed = new Date(Date.now() - 3600 * 1000).toISOString();
const bad = "2026-10-30T0-1:00:00Z";
const cellPart = js.slice(js.indexOf("const MONTHS = "), js.indexOf("// A run's When:"));
const el = (tag, a, ...kids) => ({cls: a.class || "", hidden: a["aria-hidden"] || null, text: a.text ?? null,
  kids: kids.flat(Infinity).filter((k) => k !== null && k !== "")});
const whenCell = new Function("h", "dash", "when", "ago", "local", "okTime", cellPart + "; return whenCell;")(el,
  () => "dash", (s) => s, () => "", () => "", dom.okTime);
const pipe = fs.readFileSync(process.argv[4], "utf8");
const rowsPart = pipe.slice(pipe.indexOf("function runningRows("), pipe.indexOf("function runningSection("));
const none = () => null;
const runningRows = new Function("stateOf", "runHref", "runsDir", "runStart", "logSlot", "machineLabel", "enc", "h",
  "CONFIG", "showOutput", "okTime", rowsPart + "; return runningRows;")(dom.stateOf, none, none,
  (r) => [r.started, r.execution_started, r.instance_launched, r.time].find(dom.okTime), none, none, (x) => x, none, {},
  none, dom.okTime);
const rows = runningRows({runs: [{status: "RUNNING", run_id: "a", started: bad}, {status: "RUNNING", run_id: "b",
  started: listed}], dirs: [["gpu", "nurec"]], substeps: []}, []);
console.log(JSON.stringify({listed, bare: t({started: bad, status: "RUNNING"}),
  estimated: t({started: bad, time: listed, status: "RUNNING"}),
  cell: whenCell(null, null, "", null, "running; start not readable"), rows: rows.map((x) => [x.text, x.unread])}));
"""
)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_running_run_whose_start_does_not_parse_says_so_in_its_when_cell(tmp_path):
    # A running run whose recorded start does not parse (a hand-edited or cut run.json) has no finish to show: its
    # When (js/parts.js runWhen) gives its list time as an estimate, else a dash, with a line that says "running; start
    # not readable", as a finished one says "finished; start not readable". The dash is for the eye only: the line is
    # what a screen reader reads. Running now (js/pipeline.js runningRows) marks such a run for the same line
    script = tmp_path / "unread.mjs"
    script.write_text(RUN_UNREAD_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "parts.js"), str(js / "dom.js"), str(js / "pipeline.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    sub = "running; start not readable"
    assert got["bare"] == {"end": None, "took": "", "sub": sub}
    assert got["estimated"] == {"begin": got["listed"], "end": None, "took": "1 h 0 min so far", "sub": sub}
    assert got["cell"] == {
        "cls": "when-cell",
        "hidden": None,
        "text": None,
        "kids": [
            {"cls": "missing", "hidden": "true", "text": "\N{EM DASH}", "kids": []},
            {"cls": "cell-sub", "hidden": None, "text": sub, "kids": []},
        ],
    }
    assert got["rows"] == [["b", False], ["a", True]]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_continue_is_off_with_its_reason_when_its_line_does_not_pass_the_launch_checks(fake, monkeypatch, tmp_path):
    # A failed NuRec run with saved state whose continue line does not pass the launch checks for another reason than a
    # refused location: the server gives no continue line and says that Continue is off and why (resume_off), so What
    # went wrong shows Continue this run disabled with that reason, never as a way to a launch that refuses. The line
    # that runs it again from the start stays
    real = ui.App._stage_plan

    def plan(req, path, params):
        if "RESUME_FROM" in params:
            raise KeyError("RESUME_FROM")  # made up: a check that the continue line does not pass
        return real(req, path, params)

    monkeypatch.setattr(ui.App, "_stage_plan", staticmethod(plan))
    clip, state = "01234567-89ab-cdef-0123-456789abcdef", b'{"schema": "physical-ai/spot-resume"}'
    params = {"cameras": "camera_front_wide_120fov", "lidar": "none", "depth": "supplied", "init": "default"}
    rid = ru("c-checks")
    inputs = [{"uri": f"hf://datasets/nvidia/x/clips/{clip}/", "name": f"clip:{clip}"}]
    doc = {**json.loads(run_json("nurec", rid, status="FAILED")), "params": params, "inputs": inputs}
    fake.s3["gpu"].objects[run_key("nurec", rid, "run.json")] = json.dumps(doc).encode()
    fake.s3["gpu"].objects[run_key("nurec", rid, "resume/state.json")] = state
    off = ui.App(fake).run("nurec", rid)
    why = "Continue is off: its recorded values do not pass the launch checks."
    assert off["relaunch"]["resume"] == {"RESUME_FROM": rid}
    assert off["relaunch"]["resume_off"] == why and "resume_cmd" not in off["relaunch"] and off["relaunch"]["cmd"]
    script = tmp_path / "continue.mjs"
    script.write_text(CONTINUE_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "run.js"), str(js / "ops.js"), str(js / "dom.js")],
        input=json.dumps({"off": off, "on": off}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    link, dot, button, gap, note = json.loads(r.stdout)["off"]["el"]
    assert (button["tag"], button["disabled"], button["words"]) == ("button", True, ["Continue this run"])
    assert (note["cls"], note["words"]) == (["why"], [why]) and button["describedby"] == note["id"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_state_machine_diagram_gives_cytoscape_a_font_family_that_it_takes(tmp_path):
    # Cytoscape refuses a single-quoted font-family (a console warning, and the default font); its rule takes names,
    # commas and double quotes: js/graphs.js fontStack gives it the theme's whole stack with double quotes, so the
    # fallbacks stay (Cloudscape's 'Open Sans', …; the instrument theme's "IBM Plex Sans", …)
    script = tmp_path / "family.mjs"
    script.write_text(
        r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const fontStack = new Function(`${/^const fontStack = .*$/m.exec(js)[0]}; return fontStack;`)();
// cytoscape.min.js's own rule for font-family
const rule = /^([\w- \"]+(?:\s*,\s*[\w- \"]+)*)$/;
const out = ["'Open Sans', 'Helvetica Neue', Roboto, Arial, sans-serif",
  '"IBM Plex Sans", "Hiragino Sans", system-ui, sans-serif', "system-ui"].map(fontStack);
console.log(JSON.stringify({out, ok: out.map((x) => rule.test(x))}));
"""
    )
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "graphs.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["out"] == [
        '"Open Sans", "Helvetica Neue", Roboto, Arial, sans-serif',
        '"IBM Plex Sans", "Hiragino Sans", system-ui, sans-serif',
        "system-ui",
    ]
    assert got["ok"] == [True, True, True]
    assert "fontFamily:{regex:'^([\\\\w- \\\\\"]+" in (ui.STATIC / "vendor" / "cytoscape.min.js").read_text()
    assert '"font-family": fontStack(tok("sans"))' in (ui.STATIC / "js" / "graphs.js").read_text()


SEARCH_FRESH_JS = r"""
import fs from "node:fs";
const ops = fs.readFileSync(process.argv[2], "utf8");
const block = ops.slice(ops.indexOf("const SETUP_INPUTS = "), ops.indexOf("function searchBilling("));
const said = ops.slice(ops.indexOf("const condsSaid = "), ops.indexOf("// A search without hits (noHitsSay) in the page"));
const m = new Function("CONFIG", "indexCamName", "cap", `${block}\n${said}\nreturn {stationOf, condsSaid};`)(
  {cameras: []}, (c) => c, (s) => s[0].toUpperCase() + s.slice(1));
const ex = {query: null, example: "clips/source=own/drive_id=d1/window=4s/clip=000020/front.mp4", mode: "vector", k: 10,
  same_drive: false, conditions: [{field: "rig", values: ["rig1"]}], whole: true};
const text = {...ex, query: "rain", example: null, mode: "keyword"};
const alone = {...text, query: null, mode: null, conditions: [...ex.conditions, {field: "weather", values: ["rain"]}]};
console.log(JSON.stringify({fresh: [m.stationOf(ex, {fresh: true}).mode, m.stationOf(text, {fresh: true}).mode],
  again: m.stationOf(ex).mode, said: [m.condsSaid(ex), m.condsSaid(text)],
  alone: [m.stationOf(alone, {drop: 0}), m.stationOf({...alone, conditions: ex.conditions}, {drop: 0}), m.stationOf(alone)]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_search_with_these_conditions_after_an_example_clip_sets_match_back_to_both(tmp_path):
    # An example clip searches by Meaning only (bin/search.sh), so its record cannot tell a Match set by hand. Search
    # with these conditions drops the example and has no text: the station's Match goes back to its default, Both, and
    # the status line says so (js/ops.js stationOf, condsSaid). A text search keeps its Match, and a search again with
    # the example keeps Meaning
    script = tmp_path / "fresh.mjs"
    script.write_text(SEARCH_FRESH_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "ops.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["fresh"] == ["hybrid", "keyword"] and got["again"] == "vector"
    assert got["said"] == [
        "Conditions set. Match: Both. Type what the scene shows, or press Search for these conditions alone.",
        "Conditions set. Type what the scene shows, or press Search for these conditions alone.",
    ]
    # a filter alone without hits: a search again without one condition keeps the others, never none
    kept, none, whole = got["alone"]
    assert kept["query"] == "" and kept["rig"] == "" and kept["filters"] == [["weather", ["rain"]]]
    assert none is None and whole is None
    assert "searchWith(st, condsSaid(s))" in (ui.STATIC / "js" / "run.js").read_text()


def test_a_lamp_label_is_over_its_value_so_the_value_lines_up_with_the_rows_around_it():
    # A lamp group (Run, Outcome, a stage's Models, a search's Query) is a label over its value: the value starts at
    # the edge of the rows around it, and a value that wraps (a search's Query) comes back to that edge (a label
    # beside it indented the value). A Latest item's step label is over its ID too, and a time's label (Started) and a
    # Latest drive's (Dataset) over theirs. In the Latest box the Outcome is a line of its own, its label over its word
    # from the box's edge, and the other facts wrap as the head's own items; a lamp without a label and a tag sit on
    # the values' line
    css = css_rules((ui.STATIC / "app.css").read_text())
    for sel in (".lamp-group", ".head-item:has(> .lamp-label)", ".head-time"):
        assert (css[sel]["flex-direction"], css[sel]["align-items"]) == ("column", "flex-start")
    assert ".lamp-group:has(> .status)" not in css and ".lamp-group:has(> .head-query)" not in css
    assert ".lb-facts > .lamp-group:has(> .lamp-label)" not in css
    assert css[".status-line"]["align-items"] == css[".head-subject"]["align-items"] == "last baseline"
    assert css[".lb-facts"]["display"] == "contents" and css[".lb-outcome"]["display"] == "flex"
    assert css[".lamp-group > .status > .word"]["align-self"] == "baseline"


def test_a_hit_caption_breaks_a_long_path_inside_its_two_lines():
    # A hit card's 2-line caption (a hit without a video names its key there) breaks a long path where it must, so the
    # clamp's ellipsis ends it, never a cut at the card's edge
    rule = css_rules((ui.STATIC / "app.css").read_text())[".hit-cap"]
    assert (rule["overflow-wrap"], rule["-webkit-line-clamp"], rule["overflow"]) == ("anywhere", "2", "hidden")


def test_a_field_s_error_and_hint_leave_no_word_alone_on_their_last_line():
    # A field's error and its hint (the source run's value: "Source run: …, not filled (check it in run.json).") wrap
    # with no word alone on their last line
    css = css_rules((ui.STATIC / "app.css").read_text())
    assert css[".field-error"]["text-wrap"] == css[".field-hint"]["text-wrap"] == "pretty"
