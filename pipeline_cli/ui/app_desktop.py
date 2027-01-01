"""The GPU desktop: its list, status, actions, apps and Open."""

from __future__ import annotations

import json
import re
import sys
from pipeline_cli.core import hints, mask, prefixes, runner
from pipeline_cli.core.errors import BadKey, Forbidden, NotDeployed, NotFound
from pipeline_cli.lib import desktop
from pipeline_cli.lib.store import console, iso
from pipeline_cli.ui.common import (
    DRIVE_WITHHELD,
    _ANSI,
    _CTRL,
    _VALUE_CTRL,
)


# Listed by the Launch Template's tag, as bin/desktop.sh does
DESKTOP_STATES = ["pending", "running", "stopping", "stopped", "shutting-down"]
DESKTOP_ACTIONS = {
    a: (sub, hints.cmd(["desktop", sub]))
    for a, sub in (("start", "launch"), ("apply", "launch"), ("stop", "stop"), ("connect", "connect"), ("app", "app"))
}
# Body keys besides action and confirm. apply is launch on the running desktop: it sets its limits over SSM Run Command
DESKTOP_KEYS = {
    "start": {"persist", "idle_stop", "hours", "dry_run"},
    "apply": {"idle_stop", "hours", "dry_run"},
    "stop": set(),
    "connect": set(),
}
# Actions with a Check, the CLI's plan (DRY_RUN=1). A start needs a passing plan of the same options first
# (Launches.start)
DESKTOP_PLANS = ("start", "apply")
DESKTOP_HOURS_MAX = 168
# bin/desktop.sh status: "<ID> <state>", then for a running desktop the limits line of
# scripts/desktop/session-watcher.sh without its "[PHASE …] limits: " head
_STATUS_IID = re.compile(r"(i-[0-9a-f]{8,17}) ([a-z-]+)\b.*")
_STATUS_LIMIT = re.compile(
    r"\s+(idle stop: off|idle stop after [0-9]{1,5} min[^,]*), hard limit at "
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}) ([0-9]{2}:[0-9]{2}:[0-9]{2}) UTC"
)


def status_limits(text: str) -> dict[str, dict]:
    """{instance ID: {idle_stop, hard_limit (ISO UTC)}} of each running desktop. One with no watcher yet is left out."""
    out: dict[str, dict] = {}
    iid = None
    for line in text.splitlines():
        if m := _STATUS_IID.fullmatch(line):
            iid = m[1] if m[2] == "running" else None
        elif iid and (m := _STATUS_LIMIT.fullmatch(line)):
            out[iid] = {"idle_stop": m[1] != "idle stop: off", "hard_limit": f"{m[2]}T{m[3]}Z"}
    return out


# The ncore app's FILE, as bin/desktop.sh APP_FILE_RE. A separate check refuses ".."
_APP_FILE = re.compile(r"^/mnt/(runs|cache)/[A-Za-z0-9._/@+=-]+\.json$")
DESKTOP_IDLE_NOTE = (
    "A running app holds off the workbench's idle stop (its GPU use and load count as busy), not its "
    "hour limit: close its window on the workbench when you are done."
)
DESKTOP_STATUS_TIMEOUT_S = 120


class DesktopPages:
    """The GPU desktop's methods of App."""

    def desktops(self) -> dict:
        """Desktop instances (terminated ones left out). Persistent=true keeps its EBS on stop."""
        lt = self.contract("desktop", "launch-template-id")
        if not lt:
            raise NotDeployed("PhysicalAiAutoDesktop", self.aws.region)

        def fetch():
            r = self.aws.client("ec2").describe_instances(
                Filters=[
                    {"Name": "tag:aws:ec2launchtemplate:id", "Values": [lt]},
                    {"Name": "instance-state-name", "Values": DESKTOP_STATES},
                ]
            )
            out = []
            for res in r.get("Reservations", []):
                for x in res.get("Instances", []):
                    tags = {t["Key"]: t["Value"] for t in x.get("Tags", [])}
                    out.append(
                        {
                            "id": x["InstanceId"],
                            "state": x["State"]["Name"],
                            "type": x.get("InstanceType"),
                            "launched": iso(x.get("LaunchTime")),
                            "persistent": tags.get("Persistent") == "true",
                            "az": x.get("Placement", {}).get("AvailabilityZone"),
                            "market": x.get("InstanceLifecycle") or "on-demand",
                        }
                    )
            out.sort(key=lambda d: d["launched"] or "", reverse=True)
            return out

        region = self.aws.region
        return {
            "desktops": self.cache.get(("desktops", lt), 10, fetch),
            "console": console(region, f"ec2/home?region={region}#Instances:tag:aws:ec2launchtemplate:id={lt}"),
        }

    def desktop_status(self) -> dict:
        """bin/desktop.sh status's output (read only) and each running desktop's limits (status_limits)."""
        self.desktops()  # 404 without the stack
        try:
            r = runner.capture(["bin/desktop.sh", "status"], {}, self.aws.env, timeout=DESKTOP_STATUS_TIMEOUT_S)
        except runner.TimeoutExpired:
            return {
                "exit_code": None,
                "text": f"{hints.cmd('desktop status')} did not finish in {DESKTOP_STATUS_TIMEOUT_S} s",
                "limits": {},
            }
        text = mask.redact(_CTRL.sub("", _ANSI.sub("", r.stdout + r.stderr)))
        return {"exit_code": r.returncode, "text": text[-200000:], "limits": status_limits(text)}

    def desktop_action(self, req: dict) -> dict:
        """A desktop action through bin/desktop.sh, or bin/desktop_app.py for app. Needs --operate and a confirm
        (launch and stop affect billing), except a dry_run Check. connect's script opens the token URL: the UI never
        shows it."""
        if not self.operate:
            raise Forbidden(
                f"read-only: start {hints.cmd('ui', operate=True)} to start, stop or connect to the workbench or to open "
                "its apps"
            )
        if not isinstance(req, dict) or req.get("action") not in DESKTOP_ACTIONS:
            raise BadKey(f"action must be one of {sorted(DESKTOP_ACTIONS)}")
        dry = req.get("dry_run", False)
        if not isinstance(dry, bool):
            raise BadKey("dry_run must be a boolean")
        if dry and req["action"] not in DESKTOP_PLANS:
            raise BadKey(f"dry_run is for {' and '.join(DESKTOP_PLANS)} only: {req['action']} has no plan here")
        if not dry and req.get("confirm") is not True:
            raise BadKey("confirm must be true")
        if req["action"] == "app":
            return self._desktop_app(req)
        extra = set(req) - {"action", "confirm"} - DESKTOP_KEYS[req["action"]]
        if extra:
            raise BadKey(f"{req['action']} takes no {', '.join(sorted(extra))}")
        found = self.desktops()["desktops"]
        sub, label = DESKTOP_ACTIONS[req["action"]]
        env: dict[str, str] = {}
        opts: dict = {}  # the CLI's options, for the Check's command to copy
        if req["action"] == "start":
            persist = req.get("persist", False)
            if not isinstance(persist, bool):
                raise BadKey("persist must be a boolean")
            env["PERSIST"] = "1" if persist else "0"
            label += " --persist" if persist else ""
            opts["persist"] = True if persist else None
        elif req["action"] == "connect":
            env["OPEN"] = "1"
        if req["action"] in ("start", "apply"):
            idle_stop, hours = req.get("idle_stop", True if req["action"] == "start" else None), req.get("hours")
            if not isinstance(idle_stop, bool) and not (req["action"] == "apply" and idle_stop is None):
                raise BadKey("idle_stop must be a boolean")
            if hours is not None and (type(hours) is not int or not 1 <= hours <= DESKTOP_HOURS_MAX):
                raise BadKey(f"hours must be a whole number 1-{DESKTOP_HOURS_MAX}: the hard limit always stays")
            if req["action"] == "apply":
                if idle_stop is None and hours is None:
                    raise BadKey("apply needs idle_stop or hours")
                if not any(d["state"] == "running" for d in found):
                    raise Forbidden("no workbench is running: Start one")
            if idle_stop is not None and (req["action"] == "apply" or not idle_stop):
                env["IDLE_STOP"] = "1" if idle_stop else "0"
                label += " --idle-stop" if idle_stop else " --no-idle-stop"
                opts["idle_stop"] = idle_stop
            if hours is not None:
                env["DESKTOP_HOURS"] = str(hours)
                label += f" --hours {hours}"
                opts["hours"] = hours
        # launch on a running workbench changes its limits, as Apply does: a Start from a stale page must not
        if req["action"] == "start" and any(d["state"] in ("pending", "running") for d in found):
            raise Forbidden("a workbench is running: change its limits with Check limits and Apply, or stop it first")
        # One run of each bin/desktop.sh command at a time (start and apply both run launch). A Check does not count
        running = [
            i
            for i in self.launches.list()
            if i["exit_code"] is None and DESKTOP_ACTIONS.get(i["desktop"], ("",))[0] == sub
        ]
        if running:
            raise Forbidden(f"{running[0]['label']} is already running (launch #{running[0]['id']})")
        if dry:
            # launches.start adds DRY_RUN=1, as the CLI's plan does (runner.launch)
            cmd = self.copy_cmd(["desktop", sub], **opts)
            item = self.launches.start(
                ["bin/desktop.sh", sub],
                env,
                self.aws.env,
                label=label,
                dry_run=True,
                desktop="plan",
                meta={"command": cmd, "plan_of": req["action"]},
            )
            return {"launch": item, "plan": {"command": cmd}}
        self.cache.clear()
        item = self.launches.start(
            ["bin/desktop.sh", sub],
            env,
            self.aws.env,
            label=label,
            desktop=req["action"],
            planned=req["action"] in DESKTOP_PLANS,
        )
        return {"launch": item}

    def _desktop_app(self, req: dict) -> dict:
        """desktop app <app> [--file …]. Checks the values before any AWS call. One app per local proxy port at a time
        (FiftyOne and FiftyOne review share one)."""
        app, file = req.get("app"), req.get("file")
        if not isinstance(app, str) or app not in desktop.APPS:
            raise BadKey(f"app must be one of {sorted(desktop.APPS)}")
        env = {"APP": app, "OPEN": "1"}
        if app == "ncore":
            # fullmatch: re.match's $ also matches before a trailing newline
            if not isinstance(file, str) or not _APP_FILE.fullmatch(file) or ".." in file or len(file) > 512:
                raise BadKey(
                    "file must be an NCore component group under /mnt/runs or /mnt/cache, e.g. "
                    "/mnt/runs/stage=<dir>/dt=<dt>/run_id=<run>/…/pai_<clip>.json (letters, digits and ._/@+=- only, no ..)"
                )
            env["FILE"] = file
        elif file not in (None, ""):
            raise BadKey("file is for app ncore only")
        self.desktops()
        port = desktop.APPS[app]
        busy = [
            i
            for i in self.launches.list()
            if i["exit_code"] is None and i["desktop"] == "app" and desktop.APPS.get(i.get("app")) == port
        ]
        if busy:
            raise Forbidden(
                f"{busy[0]['label']} is already open on 127.0.0.1:{port} (launch #{busy[0]['id']}): Disconnect it first"
            )
        # -I keeps the user's site and the working directory off sys.path, as the CLI does
        item = self.launches.start(
            [sys.executable, "-I", "bin/desktop_app.py"],
            env,
            self.aws.env,
            label=hints.cmd(["desktop", "app", app]),
            desktop="app",
            meta={"app": app, "file": env.get("FILE")},
        )
        return {"launch": item}

    def desktop_online(self) -> dict:
        """Whether Open can work: a running desktop with its SSM agent online, else the reason and the fix commands.
        Read only: the click's plan checks the DCV session, never a page load."""
        fix = self.copy_cmd
        try:
            found = self.desktops()["desktops"]
        except NotFound:
            return {
                "online": False,
                "instance": None,
                "reason": "PhysicalAiAutoDesktop is not deployed in this region",
                "fix": [fix("infra deploy PhysicalAiAutoDesktop")],
            }
        up = next((d for d in found if d["state"] == "running"), None)
        if not up:
            other = {d["state"]: d for d in reversed(found)}
            if "pending" in other:
                why, cmds = f"The desktop {other['pending']['id']} is starting", [fix("desktop status")]
            elif "stopping" in other or "shutting-down" in other:
                d = other.get("stopping") or other["shutting-down"]
                why, cmds = f"The desktop {d['id']} is stopping", [fix("desktop status")]
            elif any(d["state"] == "stopped" and d["persistent"] for d in found):
                d = next(d for d in found if d["state"] == "stopped" and d["persistent"])
                why, cmds = f"The desktop {d['id']} is stopped", [fix("desktop launch", persist=True)]
            else:
                why, cmds = "No desktop is running", [fix("desktop launch")]
            return {"online": False, "instance": None, "reason": why, "fix": cmds}

        def ping():
            r = self.aws.client("ssm").describe_instance_information(
                Filters=[{"Key": "InstanceIds", "Values": [up["id"]]}]
            )
            info = r.get("InstanceInformationList") or []
            return info[0].get("PingStatus") if info else None

        status = self.cache.get(("ssm-ping", up["id"]), 10, ping)
        if status != "Online":
            return {
                "online": False,
                "instance": up["id"],
                "reason": f"The workbench {up['id']} runs, but its SSM agent is not connected "
                f"({status or 'not registered yet'}): SSH and the apps go through SSM",
                "fix": [fix("desktop status")],
                "runbook": "docs/runbooks/desktop-not-reachable.md",
            }
        return {
            "online": True,
            "instance": up["id"],
            "reason": None,
            "fix": [],
            "session": "The DCV session is checked when you click: the plan runs pai-gui check on the workbench over "
            "SSH (EC2 Instance Connect and an SSM session with your credentials)",
        }

    def desktop_open(self, req: dict) -> dict:
        """`desktop open <app> --nurec-run <run>` through the CLI's core. Needs --operate and an online desktop.
        pai-gui's words go to bin/desktop.sh open in its environment only (desktop.open_env). dry_run is the plan
        (pai-gui check over SSH): a start needs a passing plan of the same input."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to open apps on the workbench")
        # experiment: a scene of the run. pick_scene refuses a name that the run does not have
        exp = req.get("experiment") if isinstance(req, dict) else None
        need = {"app", "run", "dry_run"}
        if (
            not isinstance(req, dict)
            or not need <= set(req) <= need | {"experiment"}
            or not isinstance(req["dry_run"], bool)
            or req["app"] not in desktop.SCENE_APPS
            or not isinstance(req["run"], str)
            or not prefixes.RUN_ID.fullmatch(req["run"])
            or (
                "experiment" in req
                and not (isinstance(exp, str) and 0 < len(exp) <= 1024 and not _VALUE_CTRL.search(exp))
            )
        ):
            raise BadKey(
                f'body must be {{"app": {" or ".join(map(json.dumps, desktop.SCENE_APPS))}, "run": <a NuRec '
                'run ID>, "dry_run": true|false}, optionally "experiment": <a scene of the run>, and nothing '
                "else"
            )
        on = self.desktop_online()
        if not on["online"]:
            raise Forbidden(f"refused: {on['reason']} ({'; '.join(on['fix'])})")
        app, run = req["app"], req["run"]
        gui, notes = desktop.gui_words(lambda: self, app, nurec_run=run, **({"experiment": exp} if exp else {}))
        words, cmd = ["desktop", "open", app], self.copy_cmd
        # fix_session: pai-gui check found no display (no DCV session). fix_refresh: stale tools
        plan = {
            "app": app,
            "run": run,
            "instance": on["instance"],
            "gui": desktop.gui_line(app, gui),
            "command": cmd(words, nurec_run=run, experiment=exp),
            "notes": [mask.redact(n) for n in notes],
            "scenes": list(desktop.scenes(self, run)),
            "experiment": exp,
            "idle": DESKTOP_IDLE_NOTE,
            "connect": cmd("desktop connect"),
            "logs": cmd("desktop logs", app=app, follow=True),
            "fix_session": [cmd("desktop status"), cmd("desktop connect")],
            "fix_refresh": [cmd("desktop refresh")],
        }
        # The app's scene decides confidential too: --scene (an NVIDIA scene) or --usdz (the run's)
        scene = next((b for a, b in zip(gui, gui[1:]) if a in ("--scene", "--usdz")), None)
        item = self.launches.start(
            list(desktop.OPEN_ARGV),
            desktop.open_env(app, gui, follow=True),
            self.aws.env,
            label=hints.cmd(words, nurec_run=run, experiment=exp),
            dry_run=req["dry_run"],
            one_of="gui_open",
            what="an app followed from this page",
            meta={"gui_open": app, "scene_run": run},
            confidential=lambda: self.scene_confidential(run, scene),
            marker=DRIVE_WITHHELD,  # the body always names a NuRec run (checked above)
        )
        return {"launch": item, "plan": plan}
