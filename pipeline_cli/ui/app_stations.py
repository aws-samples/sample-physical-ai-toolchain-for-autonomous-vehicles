"""The pipeline's stations: each station's state, steps, inputs and outputs, and the lineage station."""

from __future__ import annotations

import datetime as dt
import math
import time

from pipeline_cli.core import aws as core_aws, hints, mask, prefixes
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib import recording as lib_recording
from pipeline_cli.lib.jobs import QUEUE_GATES
from pipeline_cli.lib.runs import (
    RUN_SETTLE_S,
    age_s,
    log_key_of,
    run_step,
    state,
)
from pipeline_cli.lib.sfn import IMPROVE_MACHINE
from pipeline_cli.lib.store import KEEP, RARE_TTL, iso
from pipeline_cli.ui.common import (
    layout,
    stages,
)
from pipeline_cli.ui.app_common import (
    BATCH,
    EXTRA_STEPS,
    LOG_BY_PHASE,
    PIN_WAITS,
    STEPS,
    _lineage_hint,
    _lines,
    io_ref,
    step_name,
)
from pipeline_cli.ui.results import finish_line
from pipeline_cli.ui.results_cosmos import input_videos, line_pipeline_summary
from pipeline_cli.ui.results_nurec import HARVEST_STEP, harvest_kind
from pipeline_cli.ui.results_training import sft_mode
from pipeline_cli.ui.results_words import FOUND_KINDS


# Validation's open-loop run folders: they plan on logged events and move no car
OPEN_LOOP_DIRS = ("alpamayo2edge",)
# The Step of an AlpaSim run on the logged path (stages.py names the stage's step "AlpaSim closed loop")
OPEN_LOOP_STEP = "AlpaSim open loop"


def loop_group(r: dict) -> str:
    """The Validation group of a run: open for an open-loop folder or an AlpaSim run with ego=logged, else closed."""
    params = r.get("params") if isinstance(r.get("params"), dict) else {}
    logged = r.get("dir") == "alpasim" and params.get("ego") == "logged"
    return "open" if r.get("dir") in OPEN_LOOP_DIRS or logged else "closed"


# Training's performance benches: their part does not set the station's mark
PERF_BENCH_DIRS = ("alpamayo1", "alpamayo15", "alpamayo2super", "alpamayo2edgesft")
# The stations whose word is their own output, not their newest job's status (App.output_word)
OUTPUT_STATIONS = ("ingest", "curation")
# Needs a look is (i): nothing is broken. A success with a failed part reads With errors, △ (parts.js RUN_SHORT)
_NEEDS_A_LOOK = {"state": "caution", "word": "Needs a look", "look": True}
_WITH_ERRORS = {"state": "caution", "word": "With errors"}


def verdict_word(word) -> str:
    """A negative verdict's word without its reason, so home's cell stays short."""
    return str(word or "").split(":", 1)[0].strip() or "Did not pass"


def is_sft_training(r: dict) -> bool:
    """Whether an Alpamayo 2 Edge SFT run keeps and evaluates a model; else it is a speed bench (the debug config)."""
    params = r.get("params") if isinstance(r.get("params"), dict) else {}
    return r.get("dir") == "alpamayo2edgesft" and sft_mode(None, params) != "check"


def run_group(sid: str, r: dict) -> str:
    """The station-page group of a run or an execution: Training's sft, benches or runs, else loop_group."""
    if sid == "training":
        return "sft" if is_sft_training(r) else "benches" if r.get("dir") in PERF_BENCH_DIRS else "runs"
    return loop_group(r)


def result_line(g: dict, events: list[dict], items: list[dict]) -> dict:
    """One result line of a station (Validation's Closed loop): the mark and word of what its newest item found, else
    of its status. failed counts the newer failures, so an older verdict never hides one and a rerun clears them."""
    # the newest library with a recorded status
    e = (
        next((x for x in events if x.get("dir") == BATCH and state(x["status"]) != "unknown"), None)
        if g["id"] == "closed"
        else None
    )
    e = e or (events[0] if events else None)
    out = {"id": g["id"], "title": g["title"], "running": sum(state(x["status"]) == "running" for x in items)}
    if e is None:
        return {**out, "state": "idle", "failed": 0}
    # a library's own launches (scripts/alpasim_batch.py RUN_TAG)
    own = {x.get("run_id") for x in items if str(x.get("label") or "").startswith(f"{BATCH}:")}
    newer = []
    for x in events[: events.index(e)]:
        if x["id"] in own or x["status"] in STOPPED:
            continue
        if state(x["status"]) != "failed":
            break
        newer.append(x)
    out["failed"] = len(newer)
    if newer:  # the station's latest on home (App._step)
        out["failed_latest"] = newer[0]
    res = e.get("result")
    # a result on its station page (SFT: metres): the line says the status
    found = {"state": res["kind"], "word": res["word"]} if res and not g.get("result_on_page") else {}
    # Newer successes that found something: a run of another scene does not clear them, so a calm verdict never hides
    # them. More than one gives a count, of ⊘ first, else of (i)
    looks = [
        x
        for x in events[: events.index(e)]
        if x["id"] not in own
        and state(x["status"]) == "ok"
        and isinstance(x.get("result"), dict)
        and x["result"].get("kind") in FOUND_KINDS
    ]
    if looks and not newer and state(e["status"]) == "ok" and (found.get("state") or "ok") == "ok":
        n = len(looks)
        one = looks[0]["result"]
        no = [x for x in looks if x["result"].get("kind") == "negative"]
        if n == 1 and one.get("word"):
            found = {
                "state": "negative" if one.get("kind") == "negative" else "caution",
                "word": one["word"],
                "found": one.get("kind"),
            }
        elif no:
            found = {"state": "negative", "word": f"{len(no)} newer run{'s' if len(no) > 1 else ''} did not pass"}
        else:
            word = f"{n} newer runs need a look" if n > 1 else "1 newer run needs a look"
            found = {"state": "caution", "word": word, "look": True}
        out.update(looks=n, look_latest=(no or looks)[0])
    return {
        **out,
        "state": "stopped" if e["status"] in STOPPED else state(e["status"]),
        "status": e["status"],
        "time": e["time"] or None,
        "latest": e,
        **found,
    }


# The station of external stages ext<N>-<name>: the first station of N in line order, so ext3 is on Curation (D3)
EXT_STATIONS = {s["stage"]: s["id"] for s in reversed(STEPS) if s["stage"].isdigit()}
LINEAGE_BRIEF = "lineage/brief/latest.json"
LINEAGE_LOG = "lineage/brief/runner.log"  # written every 30 s while it runs (stacks/lineage_stack.py)
LINEAGE_LT = "pai-auto-lineage-runner"  # stacks/lineage_stack.py launch_template_name
STEP_ROWS = 300
# A stop that someone chose: the station is stopped, not failed
STOPPED = ("ABORTED", "CANCELLED")


def step_waits(step: dict) -> list[dict]:
    """The pin-step refusals of a station's stages, for the page's Waits on."""
    return [
        {"stage": st, "text": w}
        for st in stages.STAGES
        if ["gpu", stages.runs_dir(st)] in step["dirs"]
        for w in PIN_WAITS.get(st, [])
    ]


def lineage_block(s: dict, brief) -> dict:
    """The Lineage station's block: the runs that the last build read and the graph that it wrote."""
    io = {"reads": s.get("reads"), "writes": s.get("writes"), "kind": "lineage", "input": [], "output": []}
    if not isinstance(brief, dict):
        return {**io, "state": "idle"}
    n = lambda k: brief.get(k) if isinstance(brief.get(k), int) and not isinstance(brief.get(k), bool) else None  # noqa: E731
    graph = " · ".join(f"{n(k)} {k}" for k in ("nodes", "edges") if n(k) is not None)
    return {
        **io,
        "state": "ok",
        "input": [{"k": "Runs", "v": f"{n('runs')} run{'' if n('runs') == 1 else 's'}"}]
        if n("runs") is not None
        else [],
        "output": [
            *([{"k": "Lineage graph (Neptune)", "v": graph}] if graph else []),
            *([{"k": "Built", "time": brief["ts"]}] if isinstance(brief.get("ts"), str) else []),
        ],
    }


class StationPages:
    """The stations' methods of App."""

    _lineage_seen = -math.inf  # time.monotonic() of the last running lineage runner

    def steps(self) -> list[dict]:
        """STEPS with the external stages of the artifacts bucket, each as a step of its EXT_STATIONS station. STEPS
        itself when the bucket cannot be listed: /api/config and every page read it, also without credentials."""
        try:
            ext = sorted(d for d in self.run_dirs("gpu") if layout.ext_stage(d))
        except Exception:  # noqa: BLE001  the built-in steps are still shown (as child_dirs)
            ext = []
        if not ext:
            return STEPS
        out = []
        for s in STEPS:
            mine = [d for d in ext if EXT_STATIONS.get(str(layout.ext_stage(d))) == s["id"]]
            out.append(
                {
                    **s,
                    "dirs": [*s["dirs"], *(["gpu", d] for d in mine)],
                    "substeps": [
                        *s["substeps"],
                        *(
                            {
                                "id": d,
                                "step": f"{d.split('-', 1)[1]} (external)",
                                "about": f"The runs of an external stage: a tool that another repository deploys "
                                f"writes them to runs/stage={d}/, with run.json and result.json "
                                "(docs/design/external-stages.md).",
                                "cmd": None,
                                "dir": ["gpu", d],
                                "machine": None,
                            }
                            for d in mine
                        ),
                    ],
                }
                if mine
                else s
            )
        return out

    def step(self, sid: str, page: bool = True) -> dict:
        """A stage's page (page False: the line's read, without the page-only parts)."""
        s = next((x for x in self.steps() if x["id"] == sid), None)
        if not s:
            raise BadKey("no such stage")  # the page's word for step
        kinds = {"lineage": self._lineage_step, "decide": lambda: self._decide_step(s, page)}
        fn = kinds.get(s.get("kind"), lambda: self._step(s, page))
        got = self._guard(fn)
        if page and s.get("kind") == "lineage" and isinstance(got, dict):
            got = {**got, "io": lineage_block(s, got.get("brief"))}
        return {
            **s,
            "machines": self.step_machines(s),
            "waits": step_waits(s),
            "tracking": self.tracking_step(s),
            "flywheel": self.flywheel_of(sid),
            # the deploy line names the data lake's region also when the data lake is missing
            **({"hint": _lineage_hint(self.aws.src_region)} if s.get("kind") == "lineage" else {}),
            **got,
        }

    def add_drives(self, runs: list) -> None:
        """Each run's drives from its register record, as r["drives"], in place: the rows are the caller's copies."""

        def drives_of(r: dict) -> list[str]:
            ids = ((self.run_register(r["dir"], r["run_id"]) or {}).get("record") or {}).get("drive_ids")
            return [mask.one_line(x, 80) for x in ids[:4] if isinstance(x, str)] if isinstance(ids, list) else []

        for r, ds in zip(runs, self.pool.map(drives_of, runs)):
            if ds:
                r["drives"] = ds

    def _step(self, s: dict, page: bool = True) -> dict:
        """A step's executions and jobs. The state is the newest one's."""
        runs, jobs, notes, missing, sources = [], [], [], [], 0
        # what the listing drops silently: executions past prefixes.EXEC_PAGE, and those that wrote no run folder
        limits, cut, folderless = [], [], []
        folders = []
        ids = {x["id"] for x in s["substeps"]}
        for where, d in s["dirs"]:
            try:
                rs = self.runs(d, where)
                sources += 1
            except NotFound as e:
                missing.append(e)
                folders.append([where, d, f"runs/stage={d}/"])
                continue
            folders.append([where, d, self.run_dirs(where).get(d) or f"runs/stage={d}/"])
            # copy before adding
            for r in rs:
                own = (where, d) in EXTRA_STEPS or layout.ext_stage(d)
                st = d if own else run_step(d, r) if where == "gpu" else None
                harvest = d == "nurec" and harvest_kind(r.get("params"))
                runs.append(
                    {**r, "substep": st if st in ids else None, **({"step_label": HARVEST_STEP} if harvest else {})}
                )
            limits += self.list_notes(d, where)
            cut += self.executions_more(rs)
            if where == "gpu":
                folderless += self.folderless(d, rs)
        for queue, kind in s["queues"]:
            try:
                js = self.jobs(queue)
            except NotFound as e:
                missing.append(e)
                continue
            if js is None:  # one note for a queue of several job kinds (the recording queue)
                if (
                    note := f"{queue.capitalize()} jobs are off: set {QUEUE_GATES[queue]} in pai.toml, then deploy"
                ) not in notes:
                    notes.append(note)
                # what the station writes without these jobs (QC without anonymise: no blurred copy)
                if queue in (s.get("writes_off") or {}):
                    s = {**s, "writes": s["writes_off"][queue]}
                continue
            sources += 1
            jobs += [{**j, "kind": k} for j in js if (k := self.job_kind(queue, j)) and (kind is None or k == kind)]
        # the page only: the line's read every 30 s does not read the records
        if page:
            self.add_drives(runs)
        # A data-lake run's job links to the run, and only the run counts: one conversion never counts twice
        lake_runs = {r["run_id"]: (r["bucket"], r["dir"]) for r in runs if r["bucket"] in ("lake", "restricted")}
        jobs = [
            {**j, "run": {"bucket": lake_runs[rid][0], "dir": lake_runs[rid][1], "id": rid}}
            if (rid := j.get("run_id")) in lake_runs
            else j
            for j in jobs
        ]
        # an allocated run's Batch job says how far it got (waiting for capacity, starting, failed before its claim)
        job_of = {j["run"]["id"]: j for j in jobs if j.get("run")}
        for r in runs:
            if r["run_id"] in job_of:
                r["job_id"] = job_of[r["run_id"]]["id"]
            if r["status"] == "ALLOCATED" and r["run_id"] in job_of:
                r["status"] = job_of[r["run_id"]]["status"]
        others = [j for j in jobs if not j.get("run")]
        out: dict = {"runs": [], "jobs": []}
        # an aside part (the performance benches) does not set the station's mark and word
        aside = {g["id"] for g in s.get("groups") or [] if g.get("aside")}
        if s.get("groups"):
            for x in [*runs, *folderless]:
                x["group"] = run_group(s["id"], x)
                if x["group"] == "open" and x.get("dir") == "alpasim":
                    x["step_label"] = OPEN_LOOP_STEP
            out["group_counts"] = {
                g["id"]: sum(x["group"] == g["id"] for x in [*runs, *folderless]) for g in s["groups"]
            }
        # The failed phase is the reason of a failed or caution run only: a run again after a Spot interruption has the
        # previous attempt's run.json. A run that never started is no activity
        run_events = [
            {
                "time": r["time"] or "",
                "status": r["status"],
                "kind": "run",
                "bucket": r["bucket"],
                "dir": r["dir"],
                "id": r["run_id"],
                "prefix": r["prefix"],
                **(
                    {"reason": r["failure_phase"]}
                    if r.get("failure_phase") and state(r["status"]) in ("failed", "caution")
                    else {}
                ),
                **({"result": r["result"]} if r.get("result") else {}),
                **({"group": r["group"]} if r.get("group") else {}),
            }
            for r in runs
            if r["status"] != "ALLOCATED" and not (r["status"] == "CANCELLED" and not r.get("started"))
        ]
        # an aside part's billed work gets home rows of its own (benches below)
        events = [e for e in run_events if e.get("group") not in aside]
        side = [e for e in run_events if e.get("group") in aside]
        # ordered by creation time; running time counts from started
        events += [
            {
                "time": j["created"] or "",
                "status": j["status"],
                "kind": "job",
                "id": j["id"],
                "name": j["name"],
                "reason": j.get("reason"),
                **({"started": j["started"]} if j.get("started") else {}),
            }
            for j in others
        ]
        counts = []
        recorded, older = [], []
        if s["id"] == "ingest":
            # older raw/ drives without a record count apart
            recorded, older = self.drive_ids()
            drives = [*recorded, *older]
            # the lake's older extracted/<drive>/ and the restricted bucket's extracted/source=*/drive_id=*/
            extracted = self.list_prefix("lake", "extracted/")["prefixes"]
            try:
                for p in self.list_prefix("restricted", "extracted/")["prefixes"]:
                    extracted += self.list_prefix("restricted", p)["prefixes"]
            except (NotFound, BadKey):
                pass
            out.update(drives=drives, extracted_count=len(extracted), upload=self.upload_info())
            if page:
                out["drive_rows"] = self.drive_rows()
            sources += 1
            counts.append(f"{len(drives)} drive(s)")
            if extracted:
                counts.append(f"{len(extracted)} decoded")
        if s["id"] == "search":
            out["search"] = self.search_info()
            if out["search"]:
                # whether `search embed` built the live index (bin/search.sh checks it). A cut listing cannot tell:
                # assume it
                out["search"]["indexed"] = self.runs_truncated("search", "lake") or any(
                    r["dir"] == "search" and r.get("record_written") and self._names_live_index(r["prefix"])
                    for r in runs
                )
        if folderless:
            folderless.sort(key=lambda x: x["started"] or "", reverse=True)
            # the reason of the newest finished one only (one DescribeExecution)
            ended = next((x for x in folderless if not x.get("starting")), None)
            reason = self.execution_reason(ended["arn"]) if ended else None
            folderless = [{**x, "reason": reason} if x is ended and reason else x for x in folderless]
            out["folderless"] = folderless
            out["folderless_checked"] = prefixes.EXEC_PAGE
            events += [
                {
                    "time": x["started"] or "",
                    "status": x["status"],
                    "kind": "execution",
                    "id": x["arn"],
                    "name": x["name"],
                    **({"reason": x["reason"]} if x.get("reason") else {}),
                    **({"group": x["group"]} if x.get("group") else {}),
                }
                for x in folderless
                if x.get("group") not in aside
            ]
        if s.get("loops"):
            # a name of its own: `page` and `newest` are used below
            loops_page = self.newest_loops()

            def kids(x):
                try:
                    return [
                        {"dir": c["dir"], "run_id": c["run_id"], "step": c["step"]}
                        for c in (self.pipeline_children(IMPROVE_MACHINE, x["arn"]) or {}).get("runs", [])
                    ]
                except Exception:  # noqa: BLE001
                    return []

            loops = [
                {**x, "children": c} for x, c in zip(loops_page["items"], self.pool.map(kids, loops_page["items"]))
            ]
            # a loop's verdict (states only)
            for x, v in zip(loops, self.pool.map(lambda x: self.loop_verdict(x["children"]), loops)):
                if v:
                    x["verdict"] = v
            out["loops"] = loops  # copies (items is the cache's content)
            out["loops_more"] = loops_page["more"]
            # the loops' part, so its result line holds them (a loop has no run folder)
            loop_part = run_group(s["id"], {}) if s.get("groups") else None
            events += [
                {
                    "time": x["started"] or "",
                    "status": x["status"],
                    "kind": "execution",
                    "id": x["arn"],
                    "name": x["name"],
                    **({"group": loop_part} if loop_part else {}),
                }
                for x in loops
            ]
        # Map executions: Result from their pipeline record's summary, else the `pipeline summary` line to copy
        pending = {
            r["execution_arn"]: r
            for r in runs
            if r.get("execution_parent")
            and r["dir"] == "transfer"
            and r.get("execution_machine") == "transfer-state-machine-arn"
        }
        rows = []
        for arn, r in pending.items():
            name = arn.rsplit(":", 1)[-1]
            line = self._pipeline_line(arn)
            rows.append(
                {
                    "run_id": name,
                    "dir": "transfer",
                    "status": r.get("execution_status"),
                    "time": r.get("execution_started"),
                    "execution_arn": arn,
                    **({"result": line} if line else {"pending": True, "command": self.summary_cmd(name)}),
                }
            )
        if rows:
            out["batches"] = sorted(rows, key=lambda r: r["time"] or "", reverse=True)
        if s.get("evaluations"):
            out["evaluations"] = [
                {"alpasim": r["run_id"], "alpagym": p["run_id"], "status": r["status"], "time": r["time"]}
                for r in runs
                if r["dir"] == "alpasim"
                for p in r["parents"]
                if p.get("stage") == "alpagym"
            ]
            if out["evaluations"]:
                verdicts = self.evaluation_verdicts({e["alpasim"] for e in out["evaluations"]})
                for e in out["evaluations"]:
                    if e["alpasim"] in verdicts:
                        e["verdict"] = verdicts[e["alpasim"]]
        if not sources and missing:
            raise missing[0]  # a NotDeployed keeps its stack and region (the deploy command)
        runs.sort(key=lambda r: r["time"] or "", reverse=True)
        jobs.sort(key=lambda j: j["created"] or "", reverse=True)
        events.sort(key=lambda e: e["time"], reverse=True)
        # An aside part's billed work for home's rows. Only a newer bench of the same step clears a failure
        bench_failed: list[dict] = []
        if side:
            side.sort(key=lambda e: e["time"], reverse=True)
            step_of = {x["id"]: x["step"] for x in s["substeps"]}
            sub_of = {(r["dir"], r["run_id"]): r.get("substep") for r in runs}
            for e in side:
                e["step"] = step_of.get(sub_of.get((e["dir"], e["id"]))) or e["dir"]
            newest: dict[str, dict] = {}
            for e in side:  # newest first
                newest.setdefault(e["step"], e)
            bench_failed = [e for e in newest.values() if state(e["status"]) == "failed" and e["status"] not in STOPPED]
            live = [e for e in side if state(e["status"]) == "running"]
            late = [r for r in runs if r.get("group") in aside and r.get("overdue")]
            out["benches"] = {
                "title": next(g["title"] for g in s["groups"] if g.get("aside")),
                "label": next(g.get("label") or g["title"] for g in s["groups"] if g.get("aside")),
                "failed": bench_failed,
                "running": live[0] if live else None,
                "running_count": len(live),
                "overdue": len(late),
                **(
                    {"overdue_run": {"bucket": late[0]["bucket"], "dir": late[0]["dir"], "id": late[0]["run_id"]}}
                    if late
                    else {}
                ),
            }
        if s.get("lines"):  # a result line per part, never merged
            out["lines"] = [
                result_line(
                    g,
                    [e for e in events if e.get("group") == g["id"]],
                    [x for x in [*runs, *folderless] if x.get("group") == g["id"]]
                    + (out.get("loops", []) if g["id"] == run_group(s["id"], {}) and s.get("loops") else []),
                )
                for g in s["groups"]
                if not g.get("aside")
            ]
        # Open log: the key only when the log is in S3, else its name. Found is kept for good; missing 20 s, or
        # RARE_TTL once RUN_SETTLE_S after the end (the EXIT trap has uploaded it). The status in the key makes a
        # relaunch look again
        heads = [e for e in events[:1] if e["kind"] == "run"] + bench_failed
        finished = {(r["dir"], r["run_id"]): r.get("finished") for r in runs}
        now = dt.datetime.now(dt.timezone.utc)
        for x in heads + [r for r in runs if state(r["status"]) == "running"]:
            where, d, rid = x["bucket"], x["dir"], x.get("id") or x.get("run_id")
            key = log_key_of(where, d, rid, x["prefix"])
            end = finished.get((d, rid))
            settled = state(x["status"]) in ("ok", "failed", "caution") and (age_s(end, now) or 0) > RUN_SETTLE_S
            there = self.cache.get(  # a background read past its TTL runs after this loop: bind this key
                ("log-there", where, key, x["status"], end),
                lambda v, gone_ttl=RARE_TTL if settled else 20: KEEP if v else gone_ttl,
                lambda where=where, key=key: bool(self.head_now(where, key)),
            )
            if there:
                x["log_key"] = key
            else:
                x["log_name"] = key.rsplit("/", 1)[-1]
                if where == "gpu" and d in LOG_BY_PHASE:
                    x["log_by_phase"] = True
        shown = runs[:STEP_ROWS]
        if s.get("groups"):  # per part, so that a large part cannot push out another's runs
            shown = sorted(
                (r for g in s["groups"] for r in [x for x in runs if x["group"] == g["id"]][:STEP_ROWS]),
                key=lambda r: r["time"] or "",
                reverse=True,
            )
        out.update(runs=shown, jobs=jobs[:STEP_ROWS])
        counts += [f"{len(runs)} run(s)" if s["dirs"] else "", f"{len(others)} job(s)" if s["queues"] else ""]
        summary = ", ".join(x for x in counts if x)
        out["notes"] = notes
        if s.get("writes_off"):  # the words of the jobs that are on
            out["writes"] = s.get("writes")
        out["limits"] = limits
        out["folders"] = folders
        out["executions_more"] = {"newest": prefixes.EXEC_PAGE, "machines": sorted(set(cut))} if cut else None
        out["counts"] = {
            k: v
            for k, v in (
                ("runs", len(runs) if s["dirs"] else None),
                ("jobs", len(others) if s["queues"] else None),
                ("job_runs", len(jobs) - len(others) if s["queues"] and others != jobs else None),
                ("drives", len(recorded) if s["id"] == "ingest" else None),
                ("unrecorded", len(older) or None),
            )
            if v is not None
        }
        # the band shows only the newest: the count tells when two billed GPUs run
        own = [x for x in [*runs, *folderless] if x.get("group") not in aside]
        out["counts"]["running"] = sum(state(x["status"]) == "running" for x in [*own, *others, *out.get("loops", [])])
        out["counts"]["overdue"] = sum(bool(r.get("overdue")) for r in own)
        # successes whose result did not pass or needs a look
        found = [
            r["result"].get("kind")
            for r in own
            if state(r["status"]) == "ok"
            and isinstance(r.get("result"), dict)
            and r["result"].get("kind") in FOUND_KINDS
        ]
        if look := sum(k != "negative" for k in found):
            out["counts"]["look"] = look
        if no := found.count("negative"):
            out["counts"]["not_passed"] = no
        out["latest_status"] = events[0]["status"] if events else None
        if events:
            # a chosen stop needs no action; the runs keep their failed state for --status failed
            first = events[0]["status"]
            out.update(
                state="stopped" if first in STOPPED else state(first),
                latest_time=events[0]["time"] or None,
                latest=events[0],
                summary=f"{summary}; latest {events[0]['status']}",
            )
        elif s["id"] == "ingest" and out["drives"]:
            out.update(state="ok", summary=summary)
        else:
            out.update(state="idle", summary=summary or "nothing yet")
            if s.get("idle"):  # Training: No training
                out["word"] = s["idle"]
        # their newest job's status only while it runs or after it failed
        if s["id"] in OUTPUT_STATIONS and out["state"] not in ("running", "failed"):
            out.update(self.output_word(s["id"], out, page))
        # a failure on a result line is the station's, unless its newest item failed or runs
        bad = next((x for x in out.get("lines") or [] if x["state"] == "failed" or x["failed"]), None)
        if bad and out["state"] not in ("failed", "running"):
            e = bad["latest"] if bad["state"] == "failed" else bad["failed_latest"]
            out.update(state="failed", latest=e, latest_status=e["status"], latest_time=e["time"] or None)
            if state(e["status"]) != "failed":  # it ended and found the failure
                out["word"] = bad["word"]
        # a calm station takes a line's ⊘, else its need of a look; latest is that run, so home counts it
        lines = out.get("lines") or []
        neg = next((x for x in lines if x["state"] == "negative" and x.get("latest")), None)
        look = next((x for x in lines if x["state"] == "caution" and x.get("latest")), None)
        if (neg or look) and out["state"] == "ok":
            x = neg or look
            e = x.get("look_latest") or x["latest"]
            found = (
                {"state": "negative", "word": verdict_word(x["word"])}
                if neg
                else {"state": "caution", "word": x["word"], "look": True}
                if x.get("look")
                else _WITH_ERRORS
                if x.get("found") == "failed"
                else _NEEDS_A_LOOK
            )
            out.update(**found, latest=e, latest_status=e["status"], latest_time=e["time"] or None)
        # A station without lines takes its newest success's finding. Compare and decide's word is what waits
        # (_decide_step): a decided gate needs no look
        res = (out.get("latest") or {}).get("result")
        if (
            not out.get("lines")
            and s["id"] not in OUTPUT_STATIONS
            and s.get("kind") != "decide"
            and out["state"] == "ok"
            and out.get("latest_status") == "SUCCEEDED"
            and isinstance(res, dict)
            and res.get("kind") in FOUND_KINDS
        ):
            if res["kind"] == "negative":
                out.update(state="negative", word=verdict_word(res.get("word")))
            else:
                out.update(_NEEDS_A_LOOK if res["kind"] == "caution" else _WITH_ERRORS)
        # Scenarios: each scenario's newest ended preview is its verdict, also behind a newer run of another scenario.
        # A preview whose scenario does not read counts as a scenario of its own
        if s["id"] == "scenarios":
            newest: dict[str, dict] = {}
            for r in sorted(
                runs, key=lambda x: (str(x.get("time") or x.get("started") or ""), x["run_id"]), reverse=True
            ):
                res = r.get("result")
                if state(r["status"]) == "ok" and isinstance(res, dict):
                    name = res.get("subject")
                    newest.setdefault(name if isinstance(name, str) and name else f"run:{r['run_id']}", r)
            bad = sum(r["result"].get("kind") in FOUND_KINDS for r in newest.values())
            # a missed preview counts once, in scenarios
            out["counts"].pop("look", None)
            out["counts"].pop("not_passed", None)
            if newest:
                out["counts"]["scenarios"] = len(newest)
            if bad:
                out["counts"]["scenarios_look"] = bad
            if bad and out["state"] == "ok":  # a count to look at, nothing broken: (i)
                out.update(state="caution", look=True, word=f"{bad} of {len(newest)} need a look", word_of="Scenarios")
        if missing:
            out["missing"] = missing
        if page:
            out["io"] = self.step_io(s, out, runs, aside)
        return out

    def step_io(self, s: dict, out: dict, runs: list[dict], aside: set) -> dict:
        """A stage page's Input and output block for the head's Latest run, else the main group's newest. Ingest, QC
        and Curation show a drive (drive_io). An error reads as such, and the page still draws."""
        base = {"reads": s.get("reads"), "writes": s.get("writes"), "input": [], "output": [], "state": "idle"}
        try:
            if s["id"] in ("ingest", "qc", "curation"):
                return {**base, **self.drive_io(s, out, runs)}
            pool = [
                r
                for r in runs
                if r.get("group") not in aside
                and r["status"] != "ALLOCATED"
                and not (r["status"] == "CANCELLED" and not r.get("started"))
                and (s["id"] != "search" or r["dir"] == "search-query")
            ]
            e = out.get("latest") or {}
            at = (e.get("bucket"), e.get("dir"), e.get("id"))
            r = next((x for x in pool if e.get("kind") == "run" and (x["bucket"], x["dir"], x["run_id"]) == at), None)
            groups = [g["id"] for g in s.get("groups") or [] if not g.get("aside")]
            main = r.get("group") if r else next((g for g in groups if any(x.get("group") == g for x in pool)), None)
            if main:
                pool = [x for x in pool if x.get("group") == main]
            if not pool:
                return base
            r = r or pool[0]
            sub = {x["id"]: x["step"] for x in s["substeps"]}
            step = r.get("step_label") or sub.get(r.get("substep")) or step_name(r["dir"])
            ref = io_ref(r["bucket"], r["dir"], r["run_id"], step)
            if not ref:
                return base
            # Last output: the subject's own step only, none when unknown in a shared folder (never a guess)
            mine = lambda x: x["dir"] == r["dir"] and x.get("substep") == r.get("substep")  # noqa: E731
            several = sum(stages.runs_dir(k) == r["dir"] for k in stages.STAGES) > 1
            last = (
                next((x for x in pool if x is not r and x["status"] == "SUCCEEDED" and mine(x)), None)
                if r["status"] != "SUCCEEDED" and not (several and r.get("substep") is None)
                else None
            )
            lref = io_ref(last["bucket"], last["dir"], last["run_id"]) if last else None
            if lref:
                lref["step"] = last.get("step_label") or sub.get(last.get("substep")) or lref["step"]
            got = self._subject_io(r)
            if s["id"] == "labelling" and r["dir"] != "annotation":
                rv = next((x for x in runs if x["dir"] == "annotation" and x["status"] == "SUCCEEDED"), None)
                if rv and (rref := io_ref(rv["bucket"], rv["dir"], rv["run_id"], sub.get(rv.get("substep")))):
                    got["review"] = rref
                    got["output"].append({"k": "Review video", "run": rref})
            return {
                **base,
                **got,
                "subject": {**ref, "status": r["status"], "time": r.get("time"), "result": r.get("result")},
                "others": len(pool) - 1,
                "same": e.get("kind") == "run" and (r["bucket"], r["dir"], r["run_id"]) == at,
                **({"group": main} if main else {}),
                **({"last": {**lref, "time": last.get("time")}} if lref else {}),
            }
        except Exception as e:  # noqa: BLE001  the block says it could not be read; the rest of the page draws
            return {**base, "state": "unknown", "error": core_aws.code(e) or type(e).__name__}

    def _subject_io(self, r: dict) -> dict:
        """run_io of a stage page's subject, read as its run page reads it."""
        where, d, rid, prefix = r["bucket"], r["dir"], r["run_id"], r["prefix"]
        live = state(r["status"]) == "running"
        doc = self.get_json(where, prefix + "run.json")
        files = self.run_files(where, d, rid)
        objects = files["objects"]
        results = (
            self.ncore_results(rid, doc, live)
            if (where, d) == ("restricted", "ncore")
            else self.results(where, d, prefix, doc, objects, live)
        )
        names = {o["key"][len(prefix) :] for o in objects if o["key"].startswith(prefix)}
        media = None if live else input_videos(doc, where, prefix, names, self.bucket_names())
        conf = self.run_confidential(where, d, rid, doc)
        return self.run_io(where, d, rid, r, doc, objects, results, media, files["truncated"], conf)

    def _pipeline_line(self, arn: str) -> dict | None:
        """A line of counts from a Map execution's pipeline summary, or None before it or when unreadable."""
        try:
            got = self.pipeline_children("transfer-state-machine-arn", arn)
            rec = self.pipeline_record(got["pipeline_id"]) if got else None
        except Exception:  # noqa: BLE001
            return None
        return finish_line(line_pipeline_summary(rec.get("summary"))) if rec and rec.get("summary") else None

    def _lineage_runners(self) -> list[dict]:
        """Pending or running instances of LINEAGE_LT, by the tag that EC2 adds. Empty without the template."""

        def fetch():
            ec2 = self.aws.client("ec2", "lake")
            try:
                lts = ec2.describe_launch_templates(LaunchTemplateNames=[LINEAGE_LT]).get("LaunchTemplates") or []
            except Exception as e:  # noqa: BLE001
                if "NotFound" in (core_aws.code(e) or ""):
                    return []
                raise
            if not lts:
                return []
            r = ec2.describe_instances(
                Filters=[
                    {"Name": "tag:aws:ec2launchtemplate:id", "Values": [lts[0]["LaunchTemplateId"]]},
                    {"Name": "instance-state-name", "Values": ["pending", "running"]},
                ]
            )
            return [
                {"instance_id": y["InstanceId"], "launched": iso(y.get("LaunchTime"))}
                for res in r.get("Reservations", [])
                for y in res.get("Instances", [])
            ]

        return self.cache.get(("lineage-runners",), 20, fetch)

    def _decide_step(self, s: dict, page: bool = True) -> dict:
        """Compare and decide: the gate runs with a mark of what waits (decide and drift), never green without a
        decision. A failed gate run wins, as a failed billed run is home's row; a running one comes last."""
        out = self._step(s, page)
        why, n = None, 0
        try:
            v = self.flywheel_view()
        except Exception as e:  # noqa: BLE001  the station says it cannot tell (the Flywheel page says why)
            why = f"the Flywheel cannot be read: {core_aws.code(e) or str(e)[:200]}"
        else:
            if v.get("error"):  # the station cannot tell what waits (no Spec: nothing does)
                why = f"the Flywheel Spec breaks a rule: {str(v['error'])[:200]}"
            elif v.get("setup"):
                n = sum(w.get("kind") in ("decide", "drift") for w in v.get("waiting") or [])
        if out["state"] == "failed":
            return out if why else {**out, "waiting": n}
        if why:
            return {**out, "state": "unknown", "summary": why}
        if n:  # nothing is broken: (i), not △
            return {**out, "state": "caution", "look": True, "word": f"{n} to decide", "waiting": n}
        if out["state"] in ("running", "caution"):
            return out
        return {**out, "state": "idle", "word": "Nothing waits"}

    def _lineage_step(self) -> dict:
        """The lineage station: its runners, their log and the last brief. Only a runner writes the brief and log, so
        they are kept RARE_TTL, and read every 60 s while one runs and for RARE_TTL after."""
        self.bucket_or_404("lake")
        deployed = self.contract("lineage", "table-bucket-arn", where="lake")
        runners = self._lineage_runners() if deployed else []
        if runners:
            self._lineage_seen = time.monotonic()
        recheck = 60 if time.monotonic() - self._lineage_seen < RARE_TTL else None
        brief = self.get_json("lake", LINEAGE_BRIEF, ttl=RARE_TTL, missing_ttl=RARE_TTL, recheck=recheck)
        if not isinstance(brief, dict) or brief.get("_unreadable"):
            brief = None
        # the deploy in the data lake's region, not the page's GPU region
        extra: dict = {"hint": _lineage_hint(self.aws.src_region)}
        if deployed:
            log = self.head("lake", LINEAGE_LOG, ttl=RARE_TTL, recheck=recheck)
            extra = {
                "lineage": {
                    "runner": runners[0] if runners else None,
                    "log_key": LINEAGE_LOG if log else None,
                    "log_modified": log["modified"] if log else None,
                },
                "hint": _lines(
                    hints.cmd("lineage build"),
                    "Builds the graph on one runner instance from "
                    "PhysicalAiAutoLineage (billed, docs/deploy-and-run.md).",
                ),
            }
            if runners:
                return {
                    "state": "running",
                    "summary": f"the lineage runner {runners[0]['instance_id']} is building the graph",
                    **({"brief": brief, "brief_key": LINEAGE_BRIEF} if brief else {}),
                    **extra,
                }
        if brief:
            return {
                "state": "ok",
                "latest_time": brief.get("ts"),
                "brief": brief,
                "brief_key": LINEAGE_BRIEF,
                "summary": f"graph: {brief.get('nodes')} nodes, {brief.get('edges')} edges, "
                f"{brief.get('runs')} runs" + ("" if deployed else "; PhysicalAiAutoLineage not deployed"),
                **extra,
            }
        if deployed:
            return {
                "state": "idle",
                "summary": "PhysicalAiAutoLineage is deployed; the graph has not been built yet",
                **extra,
            }
        return {
            "state": "off",
            "summary": "off ([stages.lineage] enabled = true)",
            "notes": [
                "every run page still shows its record, with the runs it read from and the runs that read from it"
            ],
            **extra,
        }

    def drive_rows(self) -> dict:
        """The drive table of the Ingest page and the Overview's board (recording.ingest_rows), kept 30 s."""
        return self.cache.get(("ingest-rows",), 30, lambda: lib_recording.ingest_rows(self))

    def output_word(self, sid: str, out: dict, page: bool) -> dict:
        """The word of Ingest or Curation from its own output in the drive table, never a job's status. The line uses
        the table that a page read last, also an old one, so the word does not flip between reads. A word fits the
        narrowest station, about 13 characters, or has a short_word."""
        if page:
            table = self.drive_rows()
        else:
            hit, table = self.cache.peek(("ingest-rows",))
            table = table if hit else self.cache.last(("ingest-rows",))
        table = table if isinstance(table, dict) else None
        rows = [x for x in (table or {}).get("drives") or [] if isinstance(x, dict)]
        if sid == "ingest":
            check = lambda x: next((b.get("state") for b in x.get("steps") or [] if b.get("id") == "extracted"), None)  # noqa: E731
            failed = [x["name"] for x in rows if check(x) == "failed" and isinstance(x.get("name"), str)]
            if failed:
                return {
                    "state": "failed",
                    "word": "Recording check failed",
                    "short_word": "Check failed",
                    "drive": failed[0],
                    "drives_failed": failed,
                    "output": True,
                }
            no = [x["name"] for x in rows if check(x) == "negative" and isinstance(x.get("name"), str)]
            if no:
                return {
                    "state": "negative",
                    "word": "Recording check did not pass",
                    "short_word": "Did not pass",
                    "drive": no[0],
                    "drives_not_passed": no,
                    "output": True,
                }
            if rows and check(rows[0]) == "done":
                return {"state": "ok", "word": "Check passed", "drive": rows[0]["name"], "output": True}
            n = out["counts"].get("drives") or 0
            if not n:
                # raw/ drives without a record are drives too
                u = out["counts"].get("unrecorded") or 0
                if not u:
                    return {"state": "idle", "word": "No drives yet", "output": True}
                s = "" if u == 1 else "s"
                return {
                    "state": "idle",
                    "word": f"{u} drive{s} without a record",
                    "short_word": f"{u} raw drive{s}",
                    "output": True,
                }
            # stopped drives (a step that never ran) are a caution, so the line does not read green
            k = sum(1 for x in rows if (x.get("state") or {}).get("kind") == "caution")
            if k:
                return {
                    "state": "caution",
                    "word": f"{n} drive{'' if n == 1 else 's'} · {k} stopped",
                    "short_word": f"{k} stopped",
                    "drives_stopped": k,
                    "output": True,
                }
            return {"state": "ok" if table else "idle", "word": f"{n} drive{'' if n == 1 else 's'}", "output": True}
        if table is None:
            return {"state": "idle", "word": "—", "output": True}
        indexed = lambda x: any(b.get("id") == "index" and b.get("state") == "done" for b in x.get("steps") or [])  # noqa: E731
        ready = [x for x in rows if indexed(x)]
        n = sum(self.pool.map(self._clip_count, ready))
        if n:
            return {"state": "ok", "word": f"{n} clip{'' if n == 1 else 's'}", "output": True}
        only_older = table.get("older") and not rows
        return {"state": "idle", "word": "No clip index" if only_older else "No clips yet", "output": True}

    def _clip_count(self, row: dict) -> int:
        """The clips of a ready drive's clip index, 0 when it cannot be read."""
        src, name = row.get("source"), row.get("name")
        if not (isinstance(src, str) and layout.SOURCE_RE.fullmatch(src) and isinstance(name, str)):
            return 0
        if not layout.DRIVE_ID_RE.fullmatch(name):
            return 0
        try:
            idx = self.get_json("lake", layout.clips_index_key(src, name), ttl=600)
        except (NotFound, BadKey, ValueError):
            return 0
        clips = idx.get("clips") if isinstance(idx, dict) and not idx.get("_unreadable") else None
        if not isinstance(clips, list):
            return 0
        return sum(1 for c in clips if isinstance(c, dict) and type(c.get("clip")) is int)
