"""The --operate launches and the Checks page's script runs (core.runner.spawn: an argv, no shell, a cut environment).
Their output is redacted and kept in memory only."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import signal
import threading
import time

from pipeline_cli.core import hints, mask, prefixes, runner
from pipeline_cli.core.env import Env
from pipeline_cli.core.errors import Forbidden
from pipeline_cli.lib import cache, checks
from pipeline_cli.lib.store import iso
from pipeline_cli.ui.common import _ANSI, _CTRL, WITHHELD

DRY_RUN_VALID_S = 1800  # a passing dry run lets the same input start for this long
MAX_FOLLOWED = 3  # billed launches followed at once (dry runs and desktop actions aside)
# The Checks page's scripts. Each only reads (tests/test_scripts.py READ_ONLY_SCRIPTS), so they need no --operate.
# env: the UI's variables that only that script gets. HF_TOKEN goes to preflight in its environment only when the
# shell that started the UI exported it (the HF licence check; the page never asks for or receives a secret).
CHECKS = {
    name: {"script": script, "cmd": hints.cmd(name), "env": ("HF_TOKEN",) if name == "preflight" else ()}
    for name, script in checks.SCRIPTS.items()
}
CHECK_TIMEOUT_S = 300
CHECK_KILL_S = 10  # after the timeout's SIGTERM, SIGKILL to the group
CHECK_MAX_LINES = 5000
_BUILD_LINE = re.compile(rf"^started: ({cache.BUILD_ID.pattern})$")  # bin/cache-fill.sh run, after start-build
_RUN_ID_LINE = re.compile(r"^RUN_ID=(" + prefixes.RUN_ID.pattern.strip("^$") + r")$")  # a ULID
# bin/desktop_app.py: its proxy at / or at CDS's Swagger page (PAGES)
_APP_URL_LINE = re.compile(r"^APP_URL=(http://127\.0\.0\.1:\d{4,5}/(?:v1/docs)?)$")
_SEARCH_PATH_LINE = re.compile(r"^search \((runtime|instance)\): ")  # bin/search.sh query's first line


def _line(raw: str) -> str:
    return mask.redact(_CTRL.sub("", _ANSI.sub("", raw.rstrip("\n"))))[:2000]


class Launches:
    """The --operate launches. confidential(item) is asked at the first AlpaSim result line, as bin/run-gpu.sh prints
    the run's log on Direct EC2 (R-CONF). wrote() runs when a real launch ends, before its exit code shows."""

    def __init__(self, confidential=None, wrote=None):
        self._confidential = confidential
        self._wrote = wrote
        self._items: list[dict] = []
        self._procs: dict = {}
        self._dry_ok: dict[str, float] = {}
        self._lock = threading.Lock()
        self._next = 1

    def _followed(self) -> int:
        return sum(1 for i in self._items if i["exit_code"] is None and not i["dry_run"] and not i["desktop"])

    def running(self) -> int:
        with self._lock:
            return self._followed()

    def start(
        self,
        argv: list[str],
        options: dict[str, str],
        env: Env,
        *,
        label: str,
        dry_run: bool = False,
        stage: str | None = None,
        one_of: str | None = None,
        what: str = "",
        desktop: str | None = None,
        meta: dict | None = None,
        confidential=None,
        marker: str = WITHHELD,
        planned: bool = False,
        stdin: str | None = None,
        start_args: tuple = (),
        ended=None,
    ) -> dict:
        """Start argv and follow its output. A real start (not a desktop action, unless planned) needs a passing dry
        run of the same input and stdin within DRY_RUN_VALID_S and fewer than MAX_FOLLOWED followed launches, else
        Forbidden before anything starts. one_of: one launch of that kind at a time. start_args: words that only the
        start adds (--yes), outside the digest. ended(lines, code): its keys go into the launch."""
        given = [list(argv), options] + ([hashlib.sha256(stdin.encode()).hexdigest()] if stdin is not None else [])
        digest = hashlib.sha256(json.dumps(given, sort_keys=True).encode()).hexdigest()
        with self._lock:  # the gates and the start under one lock: two requests cannot both pass
            if not dry_run and (desktop is None or planned):
                passed = self._dry_ok.get(digest)
                if passed is None or time.time() - passed >= DRY_RUN_VALID_S:
                    raise Forbidden(
                        "run the same input with Dry run first (it must pass, within 30 minutes)"
                        if desktop is None
                        else "check the same options first (Check plan; it must pass, within 30 minutes)"
                    )
                # a workbench Check is good for one start or apply
                if planned:
                    del self._dry_ok[digest]
            if not dry_run and desktop is None:
                busy = one_of and next(
                    (i for i in self._items if i["exit_code"] is None and i.get(one_of) and not i["dry_run"]), None
                )
                if busy:
                    raise Forbidden(f"{what} is still running (launch #{busy['id']}): one at a time")
                if self._followed() >= MAX_FOLLOWED:
                    raise Forbidden(f"{MAX_FOLLOWED} launches are still being followed: stop one first")
            proc = runner.spawn(
                [*argv, *(() if dry_run else start_args)],
                {**options, **runner.DRY_RUN} if dry_run else options,
                env,
                stdin=stdin,
            )
            item = {
                "id": self._next,
                "label": label + (" (dry run)" if dry_run else ""),
                "stage": stage,
                "dry_run": dry_run,
                "desktop": desktop,
                "started": iso(dt.datetime.now(dt.timezone.utc)),
                "exit_code": None,
                "run_id": None,
                "execution_arn": None,
                "app_url": None,
                **(meta or {}),
                "lines": [],
            }
            self._next += 1
            self._items.append(item)
            self._procs[item["id"]] = proc
            done = [i for i in self._items if i["exit_code"] is not None]
            for old in done[: max(0, len(self._items) - 50)]:
                self._items.remove(old)
        # one Results for the whole output: a block that two log reads split gets one line
        decide = confidential or ((lambda: self._confidential(item)) if stage and self._confidential else None)
        results = mask.Results(decide, marker) if decide else None
        threading.Thread(target=self._read, args=(item, proc, digest, results, ended), daemon=True).start()
        return self.view(item)

    def _read(self, item: dict, proc, digest: str, results=None, ended=None) -> None:
        for raw in proc.stdout:
            line = _line(raw)
            # results judges the raw line, as pai runs logs does. Its decision reads AWS: outside the lock
            shown = [_line(x) for x in results([raw.rstrip("\n")])] if results else [line]
            with self._lock:
                item["lines"] += shown
                del item["lines"][:-3000]
                m = _RUN_ID_LINE.match(line)
                # the first only: the runner log can print a line of the same shape, which must not change the run
                # that decides the output (R-CONF)
                if m and not item["run_id"]:
                    item["run_id"] = m.group(1)
                if line.startswith("started: arn:"):
                    item["execution_arn"] = line.split(" ", 1)[1].strip()
                m = _APP_URL_LINE.match(line)
                if m and item["desktop"] == "app":
                    item["app_url"] = m.group(1)
                m = _SEARCH_PATH_LINE.match(line)
                if m and item.get("search") and not item.get("backend"):
                    item["backend"] = m.group(1)
                m = _BUILD_LINE.match(line)
                if m and item.get("cache_fill") and not item["dry_run"]:
                    item["build_id"] = m.group(1)
        code = proc.wait()
        if self._wrote and not item["dry_run"]:  # before the end shows, so the next read shows the write
            try:
                self._wrote()
            except Exception:  # noqa: BLE001  the launch's end is still published
                pass
        with self._lock:
            item["exit_code"] = code
            if ended:
                item.update(ended(list(item["lines"]), code))
            self._procs.pop(item["id"], None)
            if item["dry_run"] and code == 0:
                self._dry_ok[digest] = time.time()

    def view(self, item: dict, lines: int = 400) -> dict:
        with self._lock:
            return {**{k: v for k, v in item.items() if k != "lines"}, "lines": item["lines"][-lines:]}

    def list(self) -> list[dict]:
        with self._lock:
            items = list(reversed(self._items))
        return [self.view(i) for i in items]

    def stop(self, launch_id: int) -> bool:
        """Stop following (SIGINT): the instance stops under its own billing guard."""
        with self._lock:
            proc = self._procs.get(launch_id)
        if not proc:
            return False
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            return False
        return True

    def stop_all(self) -> None:
        with self._lock:
            ids = list(self._procs)
        for i in ids:
            self.stop(i)


class Checks:
    """The CHECKS scripts, one at a time. After CHECK_TIMEOUT_S the whole process group stops (the aws CLI too)."""

    def __init__(self):
        self._items: dict[str, dict] = {}
        self._procs: dict = {}
        self._lock = threading.Lock()

    def _busy(self) -> str | None:
        return next((n for n, i in self._items.items() if i["state"] == "running"), None)

    def running(self) -> str | None:
        with self._lock:
            return self._busy()

    def get(self, name: str) -> dict | None:
        """One snapshot (the lines copied)."""
        with self._lock:
            item = self._items.get(name)
            return None if item is None else {**item, "lines": list(item["lines"])}

    def start(self, name: str, options: dict[str, str], env: Env) -> None:
        """Run CHECKS[name]'s script, without arguments, with options in its environment."""
        spec = CHECKS[name]
        with self._lock:  # two requests at once: only one starts
            busy = self._busy()
            if busy:
                raise Forbidden(f"{CHECKS[busy]['cmd']} is still running: one check at a time")
            item = {
                "name": name,
                "cmd": spec["cmd"],
                "script": spec["script"],
                "started": iso(dt.datetime.now(dt.timezone.utc)),
                "finished": None,
                "state": "running",
                "exit_code": None,
                "timed_out": False,
                "lines": [],
            }
            self._items[name] = item
            try:
                proc = runner.spawn([spec["script"]], options, env)
            except OSError as e:
                item.update(state="error", finished=item["started"], lines=[f"cannot start {spec['script']}: {e}"])
                return
            self._procs[name] = proc
        threading.Thread(target=self._read, args=(item, proc), daemon=True).start()

    def _read(self, item: dict, proc) -> None:
        timer = threading.Timer(CHECK_TIMEOUT_S, self._expire, args=(item, proc))
        timer.daemon = True
        timer.start()
        try:
            for raw in proc.stdout:
                line = _line(raw)
                with self._lock:
                    if item["state"] == "running" and len(item["lines"]) < CHECK_MAX_LINES:
                        item["lines"].append(line)
            code = proc.wait()
        finally:
            timer.cancel()
        with self._lock:
            if item["state"] == "running":  # unless _kill ended it first
                item["finished"] = iso(dt.datetime.now(dt.timezone.utc))
                item["state"], item["exit_code"] = ("timeout", None) if item["timed_out"] else ("done", code)
                self._procs.pop(item["name"], None)

    def _expire(self, item: dict, proc) -> None:
        with self._lock:
            item["timed_out"] = True
        self._signal(proc)
        kill = threading.Timer(CHECK_KILL_S, self._kill, args=(item, proc))
        kill.daemon = True
        kill.start()

    def _kill(self, item: dict, proc) -> None:
        """SIGKILL to a group that ignored SIGTERM or keeps its pipe open, and end the check, so the next can start."""
        with self._lock:
            if item["state"] != "running":
                return
        self._signal(proc, signal.SIGKILL)
        with self._lock:
            if item["state"] == "running":
                item.update(state="timeout", exit_code=None, finished=iso(dt.datetime.now(dt.timezone.utc)))
                self._procs.pop(item["name"], None)

    @staticmethod
    def _signal(proc, sig: int = signal.SIGTERM) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def stop_all(self) -> None:
        with self._lock:
            procs = list(self._procs.values())
        for p in procs:
            self._signal(p)
