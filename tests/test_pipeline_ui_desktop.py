"""The GPU desktop's part of `pai ui`, offline with the fakes of tests/aws_fakes.py. The rest is in
tests/test_pipeline_ui.py.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import cfn
import pytest
from aws_fakes import (
    R_DIRECT,
    FakeAws,
)
from helpers import (
    SETTINGS_ENV,
    page_js,
    popen_python,
    ui_namespace,
)
from ui_fixtures import (
    DESKTOP_LT,
    FakePopen,
    wait_done,
)

from pipeline_cli.core import hints

ROOT = cfn.REPO_ROOT
CLI = hints.prog()  # the start of the page's commands to copy
ui = ui_namespace()


# --- GPU desktop --------------------------------------------------------------------------------------------------
def test_desktops_are_listed_by_their_launch_template(desktop_aws):
    d = ui.App(desktop_aws).desktops()
    assert d["desktops"] == [
        {
            "id": R_DIRECT,
            "state": "running",
            "type": "g6.4xlarge",
            "launched": "2026-10-30T09:00:00Z",
            "persistent": True,
            "az": "us-east-2a",
            "market": "on-demand",
        }
    ]
    assert desktop_aws.others["ec2"].filters == [
        {"Name": "tag:aws:ec2launchtemplate:id", "Values": [DESKTOP_LT]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped", "shutting-down"]},
    ]
    with pytest.raises(ui.NotFound, match="PhysicalAiAutoDesktop"):
        ui.App(FakeAws()).desktops()


def test_desktop_status_runs_the_read_only_status_command(desktop_aws, monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return type("R", (), {"returncode": 0, "stdout": "i-0123456789abcdef0 running\n", "stderr": ""})()

    monkeypatch.setattr(subprocess, "run", run)
    out = ui.App(desktop_aws).desktop_status()  # allowed without --operate
    assert out == {"exit_code": 0, "text": "i-0123456789abcdef0 running\n", "limits": {}}  # no limits line
    assert seen["cmd"] == ["bin/desktop.sh", "status"] and seen["shell"] is False and seen["cwd"] == ROOT


def test_desktop_actions_need_operate_and_a_confirmation(desktop_aws, monkeypatch):
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    with pytest.raises(ui.Forbidden, match="^read-only"):
        ui.App(desktop_aws).desktop_action({"action": "start", "confirm": True})
    app = ui.App(desktop_aws, operate=True)
    for bad in (
        {"action": "start"},
        {"action": "start", "confirm": "yes"},
        {"action": "terminate", "confirm": True},
        {"action": "image", "confirm": True},
        {"action": "start", "confirm": True, "persist": "1"},
    ):
        with pytest.raises(ui.BadKey):
            app.desktop_action(bad)
    # On a running or pending workbench, launch changes its limits: no start and no Check
    for state in ("running", "pending"):
        desktop_aws.others["ec2"].state = state
        app.cache.clear()
        for req in ({"action": "start", "dry_run": True}, {"action": "start", "confirm": True, "hours": 4}):
            with pytest.raises(ui.Forbidden, match="^a workbench is running: change its limits"):
                app.desktop_action(req)
    assert FakePopen.calls == []
    desktop_aws.others["ec2"].state = "stopped"
    app.cache.clear()
    app.desktop_action({"action": "start", "dry_run": True, "persist": True})  # its Check: a plan needs no confirm
    wait_done(app)
    app.desktop_action({"action": "start", "confirm": True, "persist": True})
    app.desktop_action({"action": "connect", "confirm": True})
    app.desktop_action({"action": "stop", "confirm": True})
    wait_done(app)
    plan, start, connect, stop = FakePopen.calls
    assert plan["cmd"] == start["cmd"] == ["bin/desktop.sh", "launch"] and start["env"]["PERSIST"] == "1"
    assert plan["env"]["DRY_RUN"] == "1" and plan["env"]["PERSIST"] == "1"
    assert connect["cmd"] == ["bin/desktop.sh", "connect"] and connect["env"]["OPEN"] == "1"
    assert stop["cmd"] == ["bin/desktop.sh", "stop"]
    for c in (start, connect, stop):
        assert c["shell"] is False and c["start_new_session"] is True and "DRY_RUN" not in c["env"]
        assert not {"DCV_AUTH", "LOCAL_PORT", "KEEP_ON_FAIL"} & set(c["env"])
    assert [x["desktop"] for x in app.launches.list()] == ["stop", "connect", "start", "plan"]


def test_the_dcv_token_in_the_connect_output_is_masked():
    line = "  browser:        https://localhost:8443/?authToken=" + "t" * 40 + "#console"
    assert ui.redact(line) == "  browser:        https://localhost:8443/?authToken=…(redacted)#console"


# --- the desktop's web apps (`desktop app`, bin/desktop_app.py) -----------------------------------------------
class RunningPopen:
    """bin/desktop_app.py while its forward is open: prints APP_URL= and keeps running until released."""

    calls: list[dict] = []
    release = threading.Event()

    def __init__(self, cmd, **kw):
        RunningPopen.calls.append({"cmd": cmd, **kw})
        self.pid = 999999
        url = kw["env"].get("FAKE_URL", "http://127.0.0.1:5151/")

        def out():
            yield "desktop i-0123456789abcdef0: starting the app …\n"
            yield f"APP_URL={url}\n"
            RunningPopen.release.wait(10)

        self.stdout = out()

    def wait(self):
        return 0


@pytest.mark.parametrize(
    "req",
    [
        {"action": "app", "app": "fiftyone"},  # no confirmation
        {"action": "app", "app": "fiftyone", "confirm": "yes"},
        {"action": "app", "app": "jupyter", "confirm": True},
        {"action": "app", "app": ["ncore"], "confirm": True},
        {"action": "app", "confirm": True},
        {"action": "app", "app": "ncore", "confirm": True},  # ncore needs a file
        {"action": "app", "app": "ncore", "confirm": True, "file": "/etc/passwd.json"},
        {"action": "app", "app": "ncore", "confirm": True, "file": "/mnt/runs/../../etc/pai_a.json"},
        {"action": "app", "app": "ncore", "confirm": True, "file": "/mnt/runs/a b/pai_a.json"},
        {"action": "app", "app": "ncore", "confirm": True, "file": "/mnt/runs/a/pai_$(id).json"},
        {"action": "app", "app": "ncore", "confirm": True, "file": "/mnt/runs/a/pai_a.json\n/mnt/runs/b.json"},
        {
            "action": "app",
            "app": "ncore",
            "confirm": True,
            "file": "/mnt/runs/nurec/r1/pai_x.json\n",
        },  # re's $ before a newline
        {"action": "app", "app": "ncore", "confirm": True, "file": "/mnt/runs/a/pai_a.yaml"},
        {"action": "app", "app": "ncore", "confirm": True, "file": 7},
        {
            "action": "app",
            "app": "fiftyone",
            "confirm": True,
            "file": "/mnt/runs/a/pai_a.json",
        },  # file is for ncore only
        {"action": "app", "app": "cds", "confirm": True, "file": "/mnt/runs/a/pai_a.json"},
    ],
)
def test_the_app_action_is_checked_before_anything_runs(desktop_aws, monkeypatch, req):
    RunningPopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", RunningPopen)
    with pytest.raises(ui.BadKey):
        ui.App(desktop_aws, operate=True).desktop_action(req)
    assert RunningPopen.calls == [] and desktop_aws.others["ec2"].filters is None  # AWS not read


def test_the_app_action_is_refused_read_only(desktop_aws, monkeypatch):
    RunningPopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", RunningPopen)
    with pytest.raises(ui.Forbidden, match="^read-only"):
        ui.App(desktop_aws).desktop_action({"action": "app", "app": "fiftyone", "confirm": True})
    assert RunningPopen.calls == []


def test_the_app_action_launches_desktop_app_py_one_per_local_port(desktop_aws, monkeypatch):
    RunningPopen.calls = []
    RunningPopen.release = threading.Event()
    monkeypatch.setattr(subprocess, "Popen", RunningPopen)
    monkeypatch.setenv("AWS_PROFILE", "operator")
    for stray in ("PORT", "FWD_PORT", "PAI_TEST_DESKTOP_SH", "APP_WAIT_S"):  # the UI's own PORT, a test override
        monkeypatch.setenv(stray, "1")
    app = ui.App(desktop_aws, operate=True)
    f = "/mnt/runs/nurec/r1/pai_0123abcd.json"
    try:
        r = app.desktop_action({"action": "app", "app": "fiftyone", "confirm": True})
        assert r["launch"]["label"] == f"{CLI} desktop app fiftyone"
        assert (r["launch"]["desktop"], r["launch"]["app"], r["launch"]["file"]) == ("app", "fiftyone", None)
        for twin in ("fiftyone", "fiftyone-review"):  # FiftyOne and FiftyOne review share 127.0.0.1:5151
            with pytest.raises(ui.Forbidden, match=r"desktop app fiftyone is already open on 127\.0\.0\.1:5151"):
                app.desktop_action({"action": "app", "app": twin, "confirm": True})
        app.desktop_action({"action": "app", "app": "ncore", "file": f, "confirm": True})  # another port
        with pytest.raises(ui.Forbidden, match="already open on 127.0.0.1:8888"):
            app.desktop_action(
                {"action": "app", "app": "ncore", "file": "/mnt/runs/nurec/r2/pai_b.json", "confirm": True}
            )
        fo, nc = RunningPopen.calls
        for c in (fo, nc):
            assert c["cmd"] == [sys.executable, "-I", "bin/desktop_app.py"] and c["shell"] is False
            assert c["cwd"] == ROOT and c["start_new_session"] is True and c["stdin"] == subprocess.DEVNULL
            assert (
                c["env"]["OPEN"] == "1" and c["env"]["AWS_PROFILE"] == "operator" and c["env"]["REGION"] == "us-east-2"
            )
            assert not {"PORT", "FWD_PORT", "PAI_TEST_DESKTOP_SH", "APP_WAIT_S", "DRY_RUN"} & set(c["env"])
        assert fo["env"]["APP"] == "fiftyone" and "FILE" not in fo["env"]
        assert nc["env"]["APP"] == "ncore" and nc["env"]["FILE"] == f
        for _ in range(100):  # wait for the APP_URL= links
            if all(x["app_url"] for x in app.launches.list()):
                break
            time.sleep(0.02)
        assert [(x["app"], x["file"], x["app_url"]) for x in app.launches.list()] == [
            ("ncore", f, "http://127.0.0.1:5151/"),
            ("fiftyone", None, "http://127.0.0.1:5151/"),
        ]
    finally:
        RunningPopen.release.set()
    wait_done(app)
    app.desktop_action({"action": "app", "app": "fiftyone-review", "confirm": True})  # Disconnected: free again
    RunningPopen.release.set()
    wait_done(app)


def test_the_app_action_opens_cds_through_the_same_launcher_one_at_a_time(desktop_aws, monkeypatch):
    RunningPopen.calls = []
    RunningPopen.release = threading.Event()
    monkeypatch.setattr(subprocess, "Popen", RunningPopen)
    app = ui.App(desktop_aws, operate=True)
    try:
        r = app.desktop_action({"action": "app", "app": "cds", "confirm": True})
        assert r["launch"]["label"] == f"{CLI} desktop app cds" and r["launch"]["app"] == "cds"
        with pytest.raises(ui.Forbidden, match=r"desktop app cds is already open on 127\.0\.0\.1:8890"):
            app.desktop_action({"action": "app", "app": "cds", "confirm": True})
        (c,) = RunningPopen.calls
        assert c["cmd"] == [sys.executable, "-I", "bin/desktop_app.py"] and c["env"]["APP"] == "cds"
        assert c["env"]["OPEN"] == "1" and "FILE" not in c["env"]
    finally:
        RunningPopen.release.set()
    wait_done(app)


def test_a_desktop_action_runs_once_at_a_time_whatever_its_options(desktop_aws, monkeypatch):
    """A Start with other options (another label) and Apply (bin/desktop.sh launch too) are refused; another action
    is not."""
    RunningPopen.calls = []
    RunningPopen.release = threading.Event()
    desktop_aws.others["ec2"].state = "stopped"
    app = ui.App(desktop_aws, operate=True)
    monkeypatch.setattr(subprocess, "Popen", FakePopen)  # the start's Check ends at once
    app.desktop_action({"action": "start", "dry_run": True, "persist": True})
    wait_done(app)
    monkeypatch.setattr(subprocess, "Popen", RunningPopen)
    try:
        app.desktop_action({"action": "start", "confirm": True, "persist": True})
        busy = rf"^{re.escape(CLI)} desktop launch --persist is already running \(launch #2\)"
        with pytest.raises(ui.Forbidden, match=busy):
            app.desktop_action({"action": "start", "confirm": True, "hours": 4})
        desktop_aws.others["ec2"].state = "running"  # the start's instance (Apply needs one)
        app.cache.clear()
        with pytest.raises(ui.Forbidden, match=busy):
            app.desktop_action({"action": "apply", "confirm": True, "hours": 4})
        with pytest.raises(ui.Forbidden, match=busy):  # nor a Check of the same launcher while it runs
            app.desktop_action({"action": "apply", "dry_run": True, "hours": 4})
        app.desktop_action({"action": "connect", "confirm": True})
    finally:
        RunningPopen.release.set()
    wait_done(app)
    assert [c["cmd"] for c in RunningPopen.calls] == [["bin/desktop.sh", "launch"], ["bin/desktop.sh", "connect"]]


def test_a_desktop_start_or_apply_needs_a_passed_check_of_the_same_options(desktop_aws, monkeypatch):
    """The Check's command to copy never has --yes. Only start and apply have a Check, with --operate only."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    FakePopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)

    class Refused(FakePopen):  # a plan that does not pass
        def wait(self):
            return 1

    with pytest.raises(ui.Forbidden, match="^read-only"):
        ui.App(desktop_aws).desktop_action({"action": "start", "dry_run": True})
    desktop_aws.others["ec2"].state = "stopped"
    app = ui.App(desktop_aws, operate=True)
    unchecked = "^check the same options first"
    with pytest.raises(ui.Forbidden, match=unchecked):
        app.desktop_action({"action": "start", "confirm": True, "hours": 4})
    for bad in (
        {"action": "stop", "dry_run": True},
        {"action": "connect", "dry_run": True},
        {"action": "app", "app": "fiftyone", "dry_run": True},
        {"action": "start", "dry_run": "yes"},
    ):
        with pytest.raises(ui.BadKey):
            app.desktop_action(bad)
    assert FakePopen.calls == []
    opts = {"persist": True, "idle_stop": False, "hours": 4}
    r = app.desktop_action({"action": "start", "dry_run": True, **opts})
    wait_done(app)
    cmd = f"{CLI} desktop launch --persist --no-idle-stop --hours 4 --region us-east-2"
    assert r["plan"] == {"command": cmd} and "--yes" not in cmd
    assert (r["launch"]["desktop"], r["launch"]["dry_run"], r["launch"]["command"]) == ("plan", True, cmd)
    (plan,) = FakePopen.calls
    assert plan["cmd"] == ["bin/desktop.sh", "launch"] and plan["shell"] is False and plan["env"]["DRY_RUN"] == "1"
    assert (plan["env"]["PERSIST"], plan["env"]["IDLE_STOP"], plan["env"]["DESKTOP_HOURS"]) == ("1", "0", "4")
    with pytest.raises(ui.Forbidden, match=unchecked):  # other hours than the Check's
        app.desktop_action({"action": "start", "confirm": True, **opts, "hours": 5})
    assert len(FakePopen.calls) == 1
    app.desktop_action({"action": "start", "confirm": True, **opts})
    wait_done(app)
    start = FakePopen.calls[-1]
    assert "DRY_RUN" not in start["env"] and start["env"]["DESKTOP_HOURS"] == "4"
    with pytest.raises(ui.Forbidden, match=unchecked):  # one Check, one start
        app.desktop_action({"action": "start", "confirm": True, **opts})
    # a Check that did not pass opens nothing
    monkeypatch.setattr(subprocess, "Popen", Refused)
    app.desktop_action({"action": "start", "dry_run": True, "hours": 6})
    wait_done(app)
    with pytest.raises(ui.Forbidden, match=unchecked):
        app.desktop_action({"action": "start", "confirm": True, "hours": 6})
    # Apply has its own Check: the start's does not open it
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    desktop_aws.others["ec2"].state = "running"
    app.cache.clear()
    with pytest.raises(ui.Forbidden, match=unchecked):
        app.desktop_action({"action": "apply", "confirm": True, "hours": 4})
    r = app.desktop_action({"action": "apply", "dry_run": True, "hours": 4})
    wait_done(app)
    assert r["plan"]["command"] == f"{CLI} desktop launch --hours 4 --region us-east-2"
    app.desktop_action({"action": "apply", "confirm": True, "hours": 4})
    wait_done(app)
    assert FakePopen.calls[-1]["env"]["DESKTOP_HOURS"] == "4" and "DRY_RUN" not in FakePopen.calls[-1]["env"]


def test_the_desktop_status_gives_each_running_desktop_s_hour_limit(desktop_aws, monkeypatch):
    """The stop time is the limits line of the workbench's watcher, as bin/desktop.sh status prints it."""
    watcher = (ROOT / "scripts/desktop/session-watcher.sh").read_text()
    status_sh = (ROOT / "bin/desktop.sh").read_text()
    # status drops the "[PHASE …] limits: " head and indents the rest by two spaces
    assert 'desktop_phase "limits: idle stop: off, hard limit at $LIMIT"' in watcher
    assert (
        'desktop_phase "limits: idle stop after $IDLE_MINUTES min without a DCV connection, hard limit at $LIMIT"'
        in watcher
    )
    assert "LIMIT=$(date -u -d \"@$(desktop_deadline)\" '+%F %T UTC'" in watcher
    assert "L=$(desktop_log \"$i\" | sed -n 's/^\\[PHASE [^]]*\\] limits: //p' | tail -1)" in status_sh
    assert '[ -z "$L" ] || echo "  $L"' in status_sh
    a, b = "i-0123456789abcdef0", "i-1234567890abcdef0"
    text = "\n".join(
        [
            f"{a} running g6.4xlarge spot 2026-10-30T09:00:00+00:00",
            "[PHASE 09:10:00] limits: idle stop: off, hard limit at 2026-10-30 10:00:00 UTC",
            "  idle stop after 30 min without a DCV connection, hard limit at 2026-10-30 17:00:00 UTC",
            f"{b} running g6.4xlarge None 2026-10-30T09:30:00+00:00 persistent",
            "  idle stop: off, hard limit at 2026-10-31 09:30:00 UTC",
            "i-0abc12345 running g6.4xlarge spot 2026-10-30T09:40:00+00:00",
            "i-0def67890 stopped persistent: pai desktop launch --persist starts it",
            "  idle stop: off, hard limit at 2026-10-31 11:00:00 UTC",
        ]
    )

    def run(cmd, **kw):
        return type("R", (), {"returncode": 0, "stdout": text + "\n", "stderr": ""})()

    monkeypatch.setattr(subprocess, "run", run)
    assert ui.App(desktop_aws).desktop_status()["limits"] == {
        a: {"idle_stop": True, "hard_limit": "2026-10-30T17:00:00Z"},
        b: {"idle_stop": False, "hard_limit": "2026-10-31T09:30:00Z"},
    }


# The page functions under test, cut out of js/ops.js, flywheel.js and run.js
DESK_WORDS_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [opsPath, flyPath, runPath, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const [ops, fly, run] = [opsPath, flyPath, runPath].map((p) => fs.readFileSync(p, "utf8"));
const part = (js, a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const line = (js, name) => js.split("\n").find((l) => l.startsWith(`const ${name} = `));
const CONFIG = {region: "us-east-2", src_region: "eu-west-1"};
const t = new Function("dom", "cli", "CONFIG", `const {okTime, when, dur, limitText, limitHours, plural, mask} = dom;
${part(ops, "// The Check of Start and of Apply", "// The confirm panel")}
${line(ops, "orJoin")}
${line(ops, "attemptMin")}
${line(ops, "attemptsOf")}
${line(ops, "worstText")}
const h = (tag, at, ...xs) => xs.flat(9).join(""), code = (x) => x, prose = (x) => [x], infoButton = (label, x) => x;
${part(ops, "const billingLine", "// In a capacity reservation")}
const billing = (st, backend) => billingLine(attemptMin(st, backend), null, backend).join("");
${line(ops, "LOOP_STEPS")}
${line(ops, "loopSteps")}
${line(ops, "loopMin")}
${line(fly, "key12")}
${part(fly, "const gradedWords", "// A gate's verdict lamp")}
${part(fly, "const decideTitle", "// The decision's plans")}
const lakeRegion = () => (CONFIG.src_region !== CONFIG.region ? \` --src-region \${CONFIG.src_region}\` : "");
${part(run, "// A Batch job page's commands", "async function viewJob")}
return {deskPlanOf, deskBilled, deskStopText, deskPassedOver, deskUntil, splitJobs, deskRunWord, deskRowAction, deskRowWhy, DESK_LIMITS,
  stopWords, keepsBilling, worstText, billing, loopMin, decideTitle, jobCmds};`)(
  dom, (w) => `pai ${w}`, CONFIG);
const [cases, iid, iid2] = JSON.parse(fs.readFileSync(0, "utf8"));
const plans = Object.fromEntries(Object.entries(cases).map(([k, [lines, exit]]) => [k, t.deskPlanOf(lines, exit)]));
const kept = {id: iid, type: "g6e.2xlarge"};
const until = (at) => { Object.assign(t.DESK_LIMITS, {at, limits: {[iid]: {hard_limit: "2026-10-30T17:00:00Z"}}}); return t.deskUntil(iid); };
const job = "0123abcd-0123-4567-89ab-0123456789ab";
// at: when the last read answered (0: none yet); hard: its hour limit for the workbench (null: it gave none)
const runWord = (at, failed, hard, launched, now) => {
  Object.assign(t.DESK_LIMITS, {at, failed, ids: iid, limits: hard ? {[iid]: {hard_limit: hard}} : {}});
  return t.deskRunWord(iid, launched, Date.parse(now));
};
const [five, six] = ["2026-10-30T17:00:00Z", "2026-10-31T06:00:00Z"];
console.log(JSON.stringify({plans, billed: [t.deskBilled(plans.spot, 8, null), t.deskBilled(plans.own, 4, kept),
  t.deskBilled(plans.apply, 4, null), t.deskBilled(plans.own, 8, kept, false), t.deskBilled(plans.last, 8, null)],
  until: [until(Date.now()), until(0)],
  run: [runWord(Date.now(), false, five, "2026-10-30T14:00:00Z", "2026-10-30T16:00:00Z"),
    runWord(Date.now(), false, five, "2026-10-30T14:00:00Z", "2026-10-30T18:00:00Z"),
    runWord(0, false, five, "2026-10-30T14:00:00Z", "2026-10-30T18:00:00Z"),
    runWord(0, false, six, "2026-10-30T07:00:00Z", "2026-10-30T17:00:00Z"),
    runWord(0, false, null, "2026-10-30T07:00:00Z", "2026-10-30T17:00:00Z"),
    runWord(Date.now(), false, null, "2026-10-30T07:00:00Z", "2026-10-30T17:00:00Z"),
    runWord(0, true, null, "2026-10-30T15:00:00Z", "2026-10-30T16:00:00Z")],
  stop: [t.stopWords([{id: iid, persistent: false}]), t.stopWords([{id: iid, persistent: true}])],
  stops: [t.deskStopText(8, false, false, true), t.deskStopText(8, true, false, true),
    t.deskStopText(4, false, false, false, Date.parse("2026-10-30T13:00:00Z"))],
  passed: [t.deskPassedOver(plans.never), t.deskPassedOver(plans.own)],
  rows: [["running", true, 1], ["running", false, 1], ["running", true, 2], ["stopped", true, 0], ["stopped", true, 1],
    ["stopped", false, 0], ["pending", true, 0], ["stopping", true, 0]]
    .map(([state, persistent, n]) => t.deskRowAction({state, persistent}, n)),
  rowWhy: [[plans.own, iid], [plans.own, iid2], [plans.never, iid2], [plans.never, iid]]
    .map(([p, id]) => t.deskRowWhy({id}, p)),
  keeps: [t.keepsBilling("2026-10-30 17:00 UTC", true, "this tab"), t.keepsBilling(null, true, "the DCV tab"),
    t.keepsBilling("2026-10-30 17:00 UTC", false, "this tab")],
  worst: [t.worstText(690, ["g6e.4xlarge", "g7e.4xlarge", "g6e.8xlarge"]), t.worstText(690, null), t.worstText(1563, null),
    dom.limitHours(t.loopMin({nurec: {max_wait_min: 690}, alpasim: {max_wait_min: 325}, alpagym: {max_wait_min: 370}})),
    t.loopMin({nurec: {max_wait_min: 690}, alpasim: {max_wait_min: 325}})],
  billing: ["", "batch"].map((b) => t.billing({max_wait_min: 690, batch_wait_min: 360}, b)),
  title: [t.decideTitle("approve", {component: "simulator", version: "c".repeat(64), verdict: "GO",
    warnings: ["indicative: 8 scenarios"], checks: ["wrong_lane has too few pairs"]}), t.decideTitle("reject", {component: "policy", version: "d".repeat(64), verdict: "NO-GO"})],
  jobs: [t.jobCmds(job, "drive-a"), t.jobCmds("a b", null), t.jobCmds(`${job}:3`, "a;b")],
  split: [{split_incomplete: ["rear"]}, {split_incomplete: ["rear"], clips_index: "clips.json"}, {}].map(t.splitJobs)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_workbench_check_and_the_billing_words_read_the_launcher_s_plan(tmp_path):
    """The Check's output is built from the launcher's own echo lines with DRY_RUN=1."""
    sh = (ROOT / "bin/desktop.sh").read_text() + (ROOT / "bin/lib/launch.sh").read_text()

    def said(template: str, **vals: str) -> str:  # a launcher's echo line with its variables set
        assert template in sh, template
        for k, v in vals.items():
            template = template.replace(f"${k}", v)
        return template

    iid, iid2 = "i-0123456789abcdef0", "i-1234567890abcdef0"
    tries = said(
        "DRY_RUN: would launch a desktop ($MARKETS; $TYPES); run-instances --dry-run checks the request:",
        MARKETS="spot on-demand",
        TYPES="g6.4xlarge gr6.4xlarge g5.4xlarge",
    )
    ok = said("DRY_RUN ok: request would have succeeded ($t, $market)", market="spot", t="g6.4xlarge")
    own = said(
        "DRY_RUN: would start the persistent desktop $PIID ($PST, disk kept) and wait for DESKTOP READY; nothing was "
        "started",
        PIID=iid,
        PST="stopped",
    )
    apply = said(
        "DRY_RUN: would apply$WHAT to the running desktop $RIID (SSM Run Command, as root); the hard limit stays; "
        "nothing was changed",
        WHAT=" DESKTOP_HOURS=4 (counted from now)",
        RIID=iid,
    )
    # --persist passes over a workbench whose first setup failed
    never = said(
        "note: the persistent desktop $i ($st) never finished its first setup — not starting it", i=iid2, st="stopped"
    )
    od = said(
        "DRY_RUN: would launch a desktop ($MARKETS; $TYPES); run-instances --dry-run checks the request:",
        MARKETS="on-demand",
        TYPES="g6.4xlarge g5.4xlarge",
    )
    assert 'die "no capacity for: $TYPES. Retry later."' in sh and 'die() { echo "ERROR: $*" >&2; exit 1; }' in sh
    cases = {
        "spot": [
            ["image: ami-0123abcd (desktop AMI)", tries, "try g6.4xlarge  us-east-2a  spot      → DryRunOperation", ok],
            0,
        ],
        "own": [[own], 0],
        "apply": [[apply], 0],
        "full": [[tries, "ERROR: no capacity for: g6.4xlarge gr6.4xlarge g5.4xlarge. Retry later."], 1],
        "quiet": [["note: a persistent desktop exists", "launching a new non-persistent desktop (PERSIST=0)."], 2],
        "never": [
            [
                never,
                od,
                said("DRY_RUN ok: request would have succeeded ($t, $market)", market="on-demand", t="g6.4xlarge"),
            ],
            0,
        ],
        "last": [
            [od, said("DRY_RUN ok: request would have succeeded ($t, $market)", market="on-demand", t="g5.4xlarge")],
            0,
        ],
    }
    js = ui.STATIC / "js"
    script = tmp_path / "desk.mjs"
    script.write_text(DESK_WORDS_JS)
    r = subprocess.run(
        ["node", str(script), str(js / "ops.js"), str(js / "flywheel.js"), str(js / "run.js"), str(js / "dom.js")],
        input=json.dumps([cases, iid, iid2]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    p = got["plans"]
    assert p["spot"] == {
        "ok": True,
        "type": "g6.4xlarge",
        "market": "spot",
        "markets": ["spot", "on-demand"],
        "types": ["g6.4xlarge", "gr6.4xlarge", "g5.4xlarge"],
        "start": None,
        "never": [],
        "apply": None,
        "why": None,
    }
    assert (p["own"]["ok"], p["own"]["start"], p["own"]["type"]) == (True, iid, None)
    assert (p["never"]["start"], p["never"]["never"], p["never"]["type"]) == (None, [iid2], "g6.4xlarge")
    assert p["apply"]["apply"] == {"what": "DESKTOP_HOURS=4 (counted from now)", "id": iid}
    assert (p["full"]["ok"], p["full"]["why"]) == (
        False,
        "no capacity for: g6.4xlarge gr6.4xlarge g5.4xlarge. Retry later.",
    )
    assert p["quiet"]["why"] == "launching a new non-persistent desktop (PERSIST=0)."
    # Hours, never a price. A persistent start without --hours keeps its own limit. A word joiner keeps On-Demand whole
    # at a wrap
    od = "On-\u2060Demand"
    assert got["billed"] == [
        f"Up to 8 h of g6.4xlarge (Spot), or of the next type or {od} if it has no capacity at the start.",
        f"Up to 4 h of g6e.2xlarge ({od}).",
        None,
        f"Up to its own hour limit of g6e.2xlarge ({od}).",
        f"Up to 8 h of g5.4xlarge ({od}).",
    ]
    # the Stops line names the same limit
    assert got["stops"] == [
        "Stops when idle, and at the latest at its own hour limit, from the start.",
        "Runs while idle and stops at the latest at its own hour limit, from the start.",
        "Stops when idle, and at the latest at 2026-10-30 17:00 UTC (its 4 h limit, from the start).",
    ]
    assert got["passed"] == [[[iid2, "its first setup did not finish."]], []]
    assert not any("$" in (b or "") for b in got["billed"])
    assert got["until"] == ["2026-10-30 17:00 UTC", None]  # an hour limit read long ago is not given
    # Past its hour limit, or past the default when a read gave none, is a caution. While the read is pending, a
    # workbench with a longer limit is not
    past = "Running, billed for 4\u00a0h 0\u00a0min\u00a0· past its hour limit (2026-10-30 17:00 UTC)"
    assert got["run"] == [
        ["running", "Running, billed for 2\u00a0h 0\u00a0min\u00a0· stops by 2026-10-30 17:00 UTC"],
        ["caution", past, "Running past its hour limit"],
        ["caution", past, "Running past its hour limit"],
        ["running", "Running, billed for 10\u00a0h 0\u00a0min"],
        ["running", "Running, billed for 10\u00a0h 0\u00a0min"],
        [
            "caution",
            "Running, billed for 10\u00a0h 0\u00a0min\u00a0· past the 8 h default limit: check its stop time",
            "Running past the 8 h default",
        ],
        ["running", "Running, billed for 1\u00a0h 0\u00a0min\u00a0· stop time not read"],
    ]
    # Stop only on the only running workbench (desktop stop stops all); Start on a stopped persistent one if none runs
    assert got["rows"] == ["stop", "stop", None, "start", None, None, None, None]
    # with Keep the disk, the row that the plan starts gives no reason
    assert got["rowWhy"] == [
        None,
        f"desktop launch --persist starts {iid} first.",
        "Its first setup did not finish, so it does not start.",
        "desktop launch --persist launches a new workbench.",
    ]
    terminate, keep = got["stop"]
    assert (terminate["title"], terminate["ok"]) == ("Stop and terminate the workbench?", "Stop and terminate")
    assert terminate["disk"] == [
        "Deleted with the instance. The workspace is saved to desktop/workspace/ in the artifacts bucket first; "
        f"pai desktop pull --iid {iid} gets it back."
    ]
    assert (keep["title"], keep["ok"], keep["disk"]) == (
        "Stop the workbench?",
        "Stop workbench",
        ["Kept. The workspace is saved first."],
    )
    assert got["keeps"] == [
        "Nothing new. While this tab is open, the workbench keeps billing until 2026-10-30 17:00 UTC (its hour limit).",
        "Nothing new. While the DCV tab is open, the workbench keeps billing until its hour limit (--hours).",
        "Nothing new. The workbench bills until it stops: after its idle minutes without a DCV connection, or at "
        "2026-10-30 17:00 UTC (its hour limit) at the latest.",
    ]
    nb = chr(0xA0)  # limitText holds each number to its unit with a no-break space
    assert " " == nb
    assert got["worst"] == [
        f"Worst case: 23{nb}h on g6e.4xlarge, g7e.4xlarge or g6e.8xlarge (two attempts).",
        f"Worst case: 23{nb}h (two attempts).",
        # two attempts of 26 h 3 min stay in hours (not 2 d 4 h next to 26 h 3 min)
        f"Worst case: 52{nb}h 6{nb}min (two attempts).",
        # the improve loop: NuRec, AlpaSim, AlpaGym, AlpaSim in series. Without a step's limit, none
        f"28{nb}h 30{nb}min",
        0,
    ]
    # Billing follows the backend: on Batch its own job timeout, and a retry on Spot, then one On-Demand
    ec2, on_batch = got["billing"]
    assert ec2.startswith(f"At most 11{nb}h 30{nb}min per attempt, 23{nb}h worst case ") and "shutdown -h" in ec2
    assert on_batch.startswith(f"At most 6{nb}h per attempt, 18{nb}h worst case ") and "shutdown -h" not in on_batch
    assert f"Worst case: 18{nb}h (three attempts)." in on_batch
    assert got["title"] == [  # every caveat of the gate, also its metric rows that did not pass
        "Approve simulator cccccccccccc (GO, 1 warning: indicative: 8 scenarios; wrong_lane has too few pairs)?",
        "Reject policy dddddddddddd (NO-GO)?",
    ]
    job = "0123abcd-0123-4567-89ab-0123456789ab"
    assert [c for _, c in got["jobs"][0]] == [
        f"pai runs job {job} --src-region eu-west-1",
        "pai data status --drive drive-a --src-region eu-west-1",
    ]
    # the jobs of every queue: with anonymisation on, an incomplete split can wait for the blurred copy
    assert got["split"][0][1] == "pai runs jobs --src-region eu-west-1" and got["split"][1:] == [None, None]
    assert got["jobs"][1] == [] and [c for _, c in got["jobs"][2]] == [f"pai runs job {job}:3 --src-region eu-west-1"]


@pytest.mark.parametrize(
    "desktop,line,want",
    [
        ("app", "APP_URL=http://127.0.0.1:8888/", "http://127.0.0.1:8888/"),
        ("app", "APP_URL=http://127.0.0.1:8890/v1/docs", "http://127.0.0.1:8890/v1/docs"),  # CDS's Swagger page
        ("app", "APP_URL=http://evil.example:8888/", None),  # only the loopback proxy
        ("app", "APP_URL=http://127.0.0.1:8888/x?a=b", None),
        ("app", "APP_URL=http://127.0.0.1:8890/v1/docs/x", None),  # that page only
        ("app", "  APP_URL=http://127.0.0.1:8888/", None),  # a line of its own
        ("connect", "APP_URL=http://127.0.0.1:8888/", None),  # only from `desktop app`
    ],
)
def test_only_the_app_launch_s_own_app_url_line_becomes_a_link(monkeypatch, desktop, line, want):
    class Popen:
        def __init__(self, cmd, **kw):
            self.pid = 999999
            self.stdout = iter([line + "\n"])

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Popen)
    launches = ui.Launches()
    launches.start(["true"], {}, FakeAws().env, label="x", desktop=desktop)
    for _ in range(100):
        if launches.list()[0]["exit_code"] is not None:
            break
        time.sleep(0.02)
    assert launches.list()[0]["app_url"] == want


def test_a_desktop_app_link_opens_only_the_loopback_proxy():
    # localhost too, when the UI runs there: 127.0.0.1 is another site for the proxy's Sec-Fetch-Site check
    js = page_js(ui)
    assert (
        r"const LOOPBACK_APP = /^http:\/\/(127\.0\.0\.1|localhost):\d{4,5}\/(v1\/docs)?$/;" in js
        and "LOOPBACK_APP.test(s)" in js
    )  # at / or at CDS's Swagger page


def test_sigterm_and_sighup_end_pai_ui_like_ctrl_c():
    """So serve's finally stops the launches: `desktop app`'s proxy and forward run in sessions of their own and get
    no SIGHUP."""
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        ui.stop_on_signals()
        for sig in saved:
            with pytest.raises(KeyboardInterrupt):
                os.kill(os.getpid(), sig)
                time.sleep(1)
    finally:
        for sig, h in saved.items():
            signal.signal(sig, h)


@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_the_ui_command_stops_cleanly_on_sigterm_and_sighup(tmp_path, signame):
    """The real command, offline: nothing is read before a request."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        **SETTINGS_ENV,  # no pai.toml or .env of the checkout
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "AWS_CONFIG_FILE": str(tmp_path / "none"),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "none"),
    }
    p = popen_python(
        "-m",
        "pipeline_cli",
        "ui",
        "--port",
        port,
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(200):  # the handlers are set just before serve_forever
            assert p.poll() is None, p.stderr.read()
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        time.sleep(0.5)
        p.send_signal(getattr(signal, signame))
        assert p.wait(20) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
