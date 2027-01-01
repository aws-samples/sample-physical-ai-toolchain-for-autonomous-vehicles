"""Follow a run to its end on any path, as bin/run-gpu.sh follow() does on the direct EC2 one: Range reads of the runner
log (each runner uploads it about every 60 s) and the run's status, as typed events (Event) that the text follow,
`runs watch` and the UI share. Read-only. A status not known yet (UNKNOWN) counts as running."""

from __future__ import annotations

import codecs
import collections
import datetime as dt
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from botocore.exceptions import BotoCoreError, ClientError

from pipeline_cli.core import hints, mask, prefixes, repo
from pipeline_cli.core.errors import BadKey, Forbidden
from pipeline_cli.lib import runs as lib_runs
from pipeline_cli.lib.sfn import (
    CAUSE_MAX,
    LAKE_MACHINES,
    MACHINE_STAGE,
    PIPELINE_MACHINES,
    SUFFIX,
    cause_text,
    clock_state,
)
from pipeline_cli.lib.store import iso

stages = repo.stages()
POLL_S = 20  # s, as bin/run-gpu.sh follow()
MAX_ERRORS = 10  # failed polls in a row (bin/pipeline-run.sh FOLLOW_MAX_ERRORS)
# Exit codes of Ctrl-C, of MAX_ERRORS (bin/pipeline-run.sh's 3) and of --timeout (GNU timeout's). The run goes on
INTERRUPTED, STOPPED, TIMEOUT = 130, 3, 124
TRANSFER_MACHINE = "transfer" + SUFFIX
PROGRESS = "%|"  # a tqdm progress line
UNKNOWN_NOTE = (
    "(the status is not known yet: no run.json, and no execution, instance or job found for it; following "
    "the log until its run.json is written or a status ends, Ctrl-C stops following)"
)
_DROP = re.compile(r"^\++ |WARNING: Running pip")  # follow()'s grep: set -x lines, pip's root warning
PHASE = re.compile(r"\[PHASE [^\]]*\] ")  # phase() of scripts/run_<stage>.sh
TEXT = "text"  # text follow only: a log line, a header, the end's status lines
# the events of `runs watch`
WATCH = ("attach", "state", "phase", "progress", "wait", "relaunch", "child", "warn", "end")
RELAUNCH_STATES = ("Ec2Relaunch",)  # after a lost instance (orchestration_stack._ec2_branch)
WAIT_ERRORS = ("GpuCapacityExhausted", "TooManyRunners")  # the state machine tries these again later
# A capacity clock's start and cancel, each said once as a wait; its ticks are not (sfn.clock_state)
CLOCK_WAITS = {
    "Clock": "waiting for capacity on {q}; the clock moves the job on after the queue's capacity wait",
    "Cancel": "no capacity on {q} in the queue's capacity wait: the clock cancelled the job, {then}",
}
CLOCK_THEN = {"Spot": "it moves to on-demand", "on-demand": "the state machine moves it on"}
DETAIL_MAX = 200  # characters
CAUSE_WORDS = 120  # characters


def _now() -> str:
    return iso(dt.datetime.now(dt.timezone.utc))


@dataclass(frozen=True)
class Event:
    """One thing a poll saw. text: its text-follow line (None: none). detail: its watch-line words. ts: ISO UTC
    (None: when read)."""

    kind: str
    text: str | None = None
    detail: str = ""
    status: str | None = None
    exit: int | None = None
    next: str | None = None
    ts: str | None = None
    progress: dict | None = None  # a search embed's progress (Reader.embed_progress)


def _quoted(name: str, value) -> str:
    v = mask.one_line(value, CAUSE_WORDS).replace('"', "'").strip()
    return f'{name}="{v}"' if re.search(r"\s", v) else f"{name}={v}"


def line(ref: str, e: Event) -> str:
    """A watch line: `<HH:MM:SSZ> <ref> <event> [<status>] [exit=<code>] [<detail>] [next="<command>"]`."""
    words = [
        (e.ts or _now())[11:],
        mask.one_line(ref, 100),
        e.kind,
        mask.one_line(e.status or "", 40),
        "" if e.exit is None else f"exit={e.exit}",
        mask.one_line(e.detail, DETAIL_MAX),
        f'next="{e.next}"' if e.next else "",
    ]
    return " ".join(w for w in words if w)


def record(ref: str, e: Event) -> str:
    """A watch line as JSON (--json). Keys are only ever added, never renamed."""
    return json.dumps(
        {
            "ts": e.ts or _now(),
            "ref": mask.one_line(ref, 100),
            "event": e.kind,
            "status": mask.one_line(e.status, 40) if e.status else None,
            "detail": mask.one_line(e.detail, DETAIL_MAX),
            "exit": e.exit,
            "next": e.next,
            "progress": e.progress,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


class Lines:
    """A log's bytes as lines. A line cut at the end of a read waits for the next, except a tqdm line (written
    whole)."""

    def __init__(self, skip_first: bool = False):
        self._decode = codecs.getincrementaldecoder("utf-8")(errors="replace").decode
        self._rest = ""
        self._skip = skip_first  # a read from inside the log starts inside a line

    def feed(self, data: bytes, final: bool = False) -> list[str]:
        text = (self._rest + self._decode(data, final)).replace("\r\n", "\n").replace("\r", "\n")
        if self._skip:
            if "\n" not in text:
                return []
            text, self._skip = text.split("\n", 1)[1], False
        *lines, self._rest = text.split("\n")
        if final or PROGRESS in self._rest:
            lines.append(self._rest)
            self._rest = ""
        out, bar = [], None
        for line in map(mask.for_terminal, lines):
            if not line.strip() or _DROP.search(line):
                continue
            if PROGRESS in line:
                bar = line
                continue
            if bar:
                out.append(bar)
                bar = None
            out.append(line)
        return out + ([bar] if bar else [])


# Stands for a block of AlpaSim result lines of a confidential run (core.mask.Results)
WITHHELD = (
    "[result lines withheld: the run is on PhysicalAI-AV data, or its sources do not read, or it has no run.json yet; "
    f"Results on the run's page in {hints.cmd('ui')} show them]"
)
# For a Batch job's log: a job without a run has no run page
JOB_WITHHELD = (
    "[result lines withheld: the job has no run, or its run is on PhysicalAI-AV data or its sources do not read; "
    f"{hints.cmd('ui')} shows them on the job's page]"
)
# For a desktop app's log: no run decides it, so it fails closed
DESKTOP_WITHHELD = "[result lines withheld: a desktop app's log belongs to no run; its results stay on the desktop]"


def confidential_run(reader, where: str, d: str, run_id: str) -> bool:
    """Whether a run's result lines stay out of the terminal: its data came from PhysicalAI-AV. Fails closed on a
    decision that does not read and on a run without run.json, which alone names an AlpaSim run's NVIDIA scenes
    (flywheel-ops D9)."""
    try:
        return lineage_decision(reader, where, d, run_id)
    except Exception:  # noqa: BLE001 - any failure of the decision keeps the lines out (fail closed)
        return True


def lineage_decision(reader, where: str, d: str, run_id: str) -> bool:
    """confidential_run's decision, raising where it fails closed, so pai ui keeps only a decision that read. It reads
    run.json now, not a kept copy: the scenes are there only at the run's end."""
    doc = reader.run_json(where, d, run_id)
    from pipeline_cli.lib import bench as lib_bench  # the walk's modules load only for a log with a result line

    return lib_bench.lineage_confidential(reader, d, run_id, doc)


# Logs besides the runner log that `pai runs logs --file` reads on a confidential run: they hold no value in a form
# that the line rules miss. Any other file is refused (fail closed): it can hold such values (quality.json)
CONFIDENTIAL_LOGS = {
    "nurec": ("train.log", "aux.log", "aux2.log"),
    "alpasim": ("image-build.log", "renderer-image-build.log"),
}
# A launch's traces before its runner log (stacks/layout.py _BOOT_LOG, stacks/transfer_stack.py)
LAUNCH_LOGS = re.compile(r"(?:boot|launch-trace)-[0-9]{1,4}\.log")


def confidential_logs(where: str, d: str) -> tuple[str, ...]:
    """The runner log and CONFIDENTIAL_LOGS."""
    return (lib_runs.log_name(where, d), *CONFIDENTIAL_LOGS.get(d, ()))


def log_target(reader, where: str, d: str, run_id: str, name: str | None = None) -> tuple[str, object]:
    """(key, confidential decision or False) of the runner log or NAME, a text file in the run's folder. BadKey for a
    NAME outside the folder. Forbidden for one not text, or not in confidential_logs on a confidential run (R-CONF)."""
    decide = lambda: confidential_run(reader, where, d, run_id)  # noqa: E731
    if name is None:
        return reader.log_key(where, d, run_id), decide
    if "\\" in name or any(p in ("", ".", "..") for p in name.split("/")):
        raise BadKey(
            f"--file {name[:80]!r}: a path in the run's folder, as {hints.cmd(['runs', 'files', f'{d}/{run_id}'])} lists it"
        )
    key = reader.run_base(where, d, run_id) + name
    reader.check_key(where, key)
    if prefixes.kind_of(key) != "text":
        raise Forbidden(
            f"{name} is not a text file ({prefixes.kind_of(key)}); the run's page in {hints.cmd('ui')} shows it"
        )
    listed = confidential_logs(where, d)
    if name in listed or LAUNCH_LOGS.fullmatch(name):
        return key, decide
    if decide():
        raise Forbidden(
            f"{name}: the run is on PhysicalAI-AV data, or its sources do not read, or it has no run.json yet, so --file "
            f"reads only the logs without result values ({', '.join(listed)}, boot-<n>.log, launch-trace-<n>.log); the "
            f"run's page in {hints.cmd('ui')} shows this file"
        )
    return key, False


class Log:
    """One run's runner log in S3, read from the last offset. An object shorter than what was read is a relaunch's
    new log. base: the folder of the launcher's RUN_URI=, else stacks/layout.py's."""

    def __init__(self, reader, where: str, d: str, run_id: str, tail: int = 0, base: str | None = None):
        self.r, self.where, self.ref, self.tail = reader, where, f"{d}/{run_id}", tail
        self.key = lib_runs.log_key_of(where, d, run_id, base)
        reader.check_key(where, self.key)
        self.seen: int | None = None
        self.lines = Lines()
        # R-CONF, decided at the first result line
        self.results = mask.Results(lambda: confidential_run(reader, where, d, run_id), WITHHELD)

    def size(self) -> int | None:
        h = self.r.head_now(self.where, self.key)  # None for a 403 too: no log yet without s3:ListBucket
        return None if h is None else int(h["size"] or 0)

    def read(self, final: bool = False, size: int | None = None) -> list[Event]:
        """The events of the lines since the last read. size: the length that the caller just read, else a
        HeadObject."""
        size = self.size() if size is None else size
        if size is None:
            return []
        out, lines = [], []
        if self.seen is None:
            self.seen = max(0, size - self.tail) if self.tail else 0
            self.lines = Lines(skip_first=self.seen > 0)
            if self.seen:
                self.results.inside()  # a follow from the last MiB may start inside a table
                out.append(Event(TEXT, f"(the last {size - self.seen:,} of {size:,} bytes)"))
        elif size < self.seen:
            self.seen, self.lines = 0, Lines()
            note = "the log starts again: a new attempt under the same run ID"
            out.append(Event("relaunch", f"({note})", note))
        s3, bucket = self.r.aws.client("s3", self.where), self.r.bucket_or_404(self.where)
        while self.seen < size:
            end = min(size, self.seen + prefixes.TEXT_MAX) - 1
            body = s3.get_object(Bucket=bucket, Key=self.key, Range=f"bytes={self.seen}-{end}")["Body"].read()
            if not body:
                break
            self.seen += len(body)
            lines += self.lines.feed(body)
        lines += self.lines.feed(b"", final=True) if final else []
        lines = self.results(lines)
        return out + [Event("phase", x, x) if PHASE.match(x) else Event(TEXT, x) for x in lines]


class Execution:
    """A Step Functions execution of this deployment."""

    def __init__(self, reader, arn: str):
        self.r, self.arn = reader, arn
        self.key: str | None = None  # its machine's contract key, read at the first poll
        self.name = arn.rsplit(":", 1)[-1]
        self.state: str | None = None  # entered last
        self._last, self._entered = 0, set()

    def read(self) -> tuple[dict, list[Event]]:
        """DescribeExecution and the events since the last read."""
        d = self.r.sfn_client(self.arn).describe_execution(executionArn=self.arn)
        new = self.r.history(self.arn, after=self._last)  # past one page too
        self._last = max([self._last, *(e["id"] for e in new)])
        out = []
        for e in new:
            ts, kind = iso(e.get("timestamp")), e.get("type", "")
            name = (e.get("stateEnteredEventDetails") or {}).get("name")
            if kind.endswith("StateEntered") and name:
                seen, clock = name in self._entered, clock_state(name)
                self._entered.add(name)
                if clock:  # beside a Batch submit (CLOCK_WAITS), not a state
                    q, step = clock
                    detail = CLOCK_WAITS.get(step, "").format(q=q, then=CLOCK_THEN[q])
                    if detail and not seen:
                        out.append(Event("wait", mask.one_line(f"{(ts or '')[11:]} {detail}"), detail, ts=ts))
                    continue
                self.state = mask.one_line(name, 80)
                text = None if seen else mask.one_line(f"{(ts or '')[11:]} state {name}")
                if name in RELAUNCH_STATES:
                    out.append(Event("relaunch", text, f"{self.state}: the instance was lost, a new one starts", ts=ts))
                elif text:
                    out.append(Event("state", text, self.state, ts=ts))
            elif kind.endswith("Failed"):
                det = next((v for k, v in e.items() if k.endswith("FailedEventDetails") and isinstance(v, dict)), {})
                if det.get("error") in WAIT_ERRORS:
                    out.append(
                        Event("wait", None, f"{det['error']}: no capacity yet, the state machine tries again", ts=ts)
                    )
        return d, out


class Follow:
    """What one follow reads on every poll: an execution (None: a run's merged status), the logs in turn and a
    Transfer Map's children. label: the REF of `runs watch`."""

    def __init__(
        self,
        reader,
        where: str,
        children: list[tuple[str, str, str | None]],
        execution: Execution | None = None,
        tail: int = 0,
        parent: str | None = None,
        run_uri: str | None = None,
        label: str | None = None,
    ):
        self.r, self.where, self.x, self.tail = reader, where, execution, tail
        self.parent = parent  # a loop's or Map's child: its parent execution's ARN
        self.run_uri = run_uri  # the launcher's RUN_URI= line (prefixes.started)
        self.logs = [Log(reader, where, d, rid, tail, base) for d, rid, base in children]
        self.label = label or (self.logs[0].ref if self.logs else execution.name if execution else "-")
        self.current: int | None = None
        self.map: str | None = None  # a Transfer Map execution's name
        self.map_ids: list[str] = []  # in job order
        self.children: dict[str, str] = {}  # run ID → status
        self.unknown = False  # said once
        self.status: str | None = None
        self.phase: str | None = None
        self.doc: dict = {}  # the last DescribeExecution, or run_status
        self.relaunched: str | None = None  # said once
        self.progress: dict | None = None  # a search embed's last progress.json

    @classmethod
    def execution(cls, reader, arn: str, tail: int = 0, run_uri: str | None = None, label: str | None = None) -> Follow:
        """Reads nothing: the first poll reads the machine inside follow()'s retries, so a throttle or an expired
        token right after a start fails as any poll does."""
        return cls(
            reader,
            "gpu",
            [],
            Execution(reader, arn),
            tail,
            run_uri=run_uri,
            label=label or prefixes.started_ref({"run_uri": run_uri or "", "arn": arn}),
        )

    def _declared(self, d: str, run_id: str) -> str | None:
        """The RUN_URI= folder, when it is this run's in this side's bucket."""
        bucket, _, key = (self.run_uri or "").removeprefix("s3://").partition("/")
        if not (self.run_uri or "").startswith("s3://") or bucket != self.r.bucket(self.where):
            return None
        got = lib_runs.layout.parse_run_folder(lib_runs.LAYOUT_BUCKET[self.where], key)
        return got["prefix"] if got and not got["path"] and (got["stage"], got["run_id"]) == (d, run_id) else None

    def _attach(self) -> None:
        """The execution's machine (NotOurExecution for another's) and the runs it writes."""
        x = self.x
        x.key = self.r.our_execution(x.arn)
        if x.key in PIPELINE_MACHINES:  # the runs of its input (or that the runner Lambda derived)
            runs = [(r["dir"], r["run_id"]) for r in (self.r.pipeline_children(x.key, x.arn) or {}).get("runs", [])]
            children = [] if x.key == TRANSFER_MACHINE else [(d, rid, None) for d, rid in runs]
            if x.key == TRANSFER_MACHINE:
                self.map, self.map_ids = x.name, [rid for _d, rid in runs]
        elif x.key in LAKE_MACHINES:  # an S3 event's execution has its own name, no run ID
            d = LAKE_MACHINES[x.key][1]
            self.where = lib_runs.run_where(d, lake=True)
            named = lib_runs.layout.RUN_ID_RE.fullmatch(x.name)
            children = [(d, x.name, self._declared(d, x.name))] if named else []
        else:
            d = stages.runs_dir(MACHINE_STAGE[x.key])
            children = [(d, x.name, self._declared(d, x.name))]
        self.logs = [Log(self.r, self.where, d, rid, self.tail, base) for d, rid, base in children]

    @classmethod
    def run(cls, reader, where: str, d: str, run_id: str, tail: int = 0) -> Follow:
        """`runs logs --follow`: a run of its own execution follows it, any other run its merged status. The execution
        is looked for once, here, not at each poll."""
        info = reader.run_status(where, d, run_id)
        if info.get("execution_arn") and not info.get("execution_parent"):
            return cls.execution(reader, info["execution_arn"], tail, label=f"{d}/{run_id}")
        if where == "lake" and (arn := reader.lake_execution(d, run_id)):
            return cls.execution(reader, arn, tail, label=f"{d}/{run_id}")
        return cls(reader, where, [(d, run_id, None)], tail=tail, parent=info.get("execution_arn"))

    @property
    def ref(self) -> str:
        """The run shown, or the Map execution's name."""
        return self.logs[self.current or 0].ref if self.logs else self.map

    def _logs(self, final: bool) -> list[Event]:
        out, size = [], None
        start = 0 if self.current is None else self.current + 1
        for i in range(len(self.logs) - 1, start - 1, -1):  # the newest later child whose log is there
            if (size := self.logs[i].size()) is not None:
                if self.current is not None:
                    out += self.logs[self.current].read(final=True)
                self.current = i
                out.append(
                    Event(
                        "child" if len(self.logs) > 1 else TEXT, f"== {self.logs[i].key}", f"{self.logs[i].ref} running"
                    )
                )
                break
        # the HeadObject that picked a new log serves its first read
        return out + (self.logs[self.current].read(final, size) if self.current is not None else [])

    def _map_children(self, final: bool) -> list[Event]:
        """The Map's children that wrote run.json since the last poll; at the end every child, NO_RUN_JSON without
        one."""
        out = []
        running = [rid for rid in self.map_ids if self.children.get(rid, "RUNNING") == "RUNNING"]
        docs = self.r.pool.map(
            lambda rid: self.r.read_json("gpu", self.r.run_base("gpu", "transfer", rid) + "run.json"), running
        )
        for rid, doc in zip(running, docs):
            st = doc.get("status") if isinstance(doc, dict) and not doc.get("_unreadable") else None
            if st is None and not final:
                continue
            st = mask.one_line(st or "NO_RUN_JSON", 40)
            if st != self.children.get(rid):
                self.children[rid] = st
                out.append(Event("child", f"transfer/{rid}  {st}", f"transfer/{rid} {st}"))
        if final and self.children:
            counts = collections.Counter(self.children.values())
            text = "children: " + ", ".join(f"{n} {s}" for s, n in counts.items())
            out.append(Event("child", text, text))
        return out

    def _progress(self) -> list[Event]:
        """A search embed's progress.json, when its words changed (a group of clips ended, or the run did)."""
        log = self.logs[self.current or 0] if len(self.logs) == 1 else None
        if log is None or (log.where, log.ref.split("/", 1)[0]) not in lib_runs.EMBED_PROGRESS_RUNS:
            return []
        try:
            p = self.r.embed_progress(log.where, *log.ref.split("/", 1), self.status)
        except (BotoCoreError, ClientError):  # the display only: the status reads decide the follow
            return []
        if not p or (self.progress and p["say"] == self.progress["say"]):
            return []
        self.progress = p
        return [Event("progress", None, f"embed: {p['say']}", progress=p)]

    @property
    def lake(self) -> bool | None:
        return self.where in ("lake", "restricted") or None

    def poll(self) -> tuple[Event | None, list[Event]]:
        """One read: (the end or None, the events before it)."""
        if self.x:
            if self.x.key is None:
                self._attach()
            d, events = self.x.read()
            status, running = d.get("status"), d.get("status") == "RUNNING"
        else:
            d = self.r.run_status(self.where, *self.logs[0].ref.split("/", 1), poll=True)
            written = d["has_run_json"] and not d.get("relaunched_as")  # a loop's or Map's child ends here
            status = d.get("record_status") if written else self._parent_status()
            status, events = status or d["status"], []
            # UNKNOWN (such as an execution older than the newest EXEC_PAGE) is followed as running
            running = not written and lib_runs.state(status) in ("running", "waiting", "unknown")
            if running and lib_runs.state(status) == "unknown" and not self.unknown:
                self.unknown = True
                events.append(
                    Event(
                        "warn",
                        UNKNOWN_NOTE,
                        "the status is not known yet (no run.json, execution, "
                        "instance or job found): watched until run.json is written",
                    )
                )
            if running and status != self.status:
                kind = "wait" if lib_runs.state(status) == "waiting" else "state"
                events.append(Event(kind, None, mask.one_line(status, 40)))
            if d.get("relaunched_as") and d["relaunched_as"] != self.relaunched:
                self.relaunched = d["relaunched_as"]
                events.append(
                    Event(
                        "relaunch",
                        None,
                        mask.one_line(
                            f"relaunched as {d['relaunched_as']} ({d.get('relaunch_reason') or 'the instance was lost'})"
                        ),
                    )
                )
        self.doc, self.status = d, status
        events += self._logs(final=not running)
        events += self._progress()
        if self.map:
            events += self._map_children(final=not running)
        for i, e in enumerate(events):  # a phase event only when the phase changes
            if e.kind == "phase":
                if e.detail == self.phase:
                    events[i] = Event(TEXT, e.text)
                self.phase = e.detail
        if running:
            return None, events
        texts, end = self._end(status or "UNKNOWN", d)
        return end, events + [Event(TEXT, t) for t in texts]

    def _end(self, status: str, d: dict) -> tuple[list[str], Event]:
        """The text follow's status lines and the end event (exit 0 on success, else 1)."""
        ok = lib_runs.state(status) == "ok"
        if self.x:
            texts = [f"status: {status}"] + [
                f"{k}: " + mask.for_terminal(str(d[k]))[:CAUSE_MAX].strip() for k in ("error", "cause") if d.get(k)
            ]
            facts = (
                ("phase", None if ok else self.phase),
                ("error", d.get("error")),
                ("cause", cause_text(d.get("cause"))),
            )
        else:
            texts = [
                f"status: {mask.one_line(status, 40)}" + (f" ({d['failure_phase']})" if d.get("failure_phase") else "")
            ]
            facts = (("phase", None if ok else d.get("failure_phase") or self.phase),)
        if len(self.logs) == 1:
            texts.append("next: " + hints.cmd("runs show", self.ref, lake=self.lake))
        return texts, self.end_event(status, 0 if ok else 1, " ".join(_quoted(k, v) for k, v in facts if v))

    def end_event(self, status: str, code: int, detail: str = "") -> Event:
        """The end, with the next read: the same watch after a stop of watching."""
        if code in (STOPPED, TIMEOUT, INTERRUPTED):
            nxt = hints.cmd("runs watch", self.label, lake=self.lake)
        elif len(self.logs) == 1:
            nxt = (
                hints.cmd("runs show", self.ref, lake=self.lake)
                if code == 0
                else hints.cmd("runs logs", self.ref, tail=True, lake=self.lake)
            )
        elif self.map:
            nxt = hints.cmd("pipeline summary", self.map)
        else:
            nxt = hints.cmd("pipeline show", self.x.name) if self.x else None
        return Event("end", None, detail, status=status, exit=code, next=nxt, progress=self.progress)

    def attach(self, end: Event | None) -> Event:
        """The first watch line: the status now. No history, so a watch started again says nothing twice."""
        d, parts = self.doc, []
        age = lib_runs.age_s(iso(d.get("startDate")), dt.datetime.now(dt.timezone.utc)) if self.x else None
        if self.status == "RUNNING" and age is not None:
            limit = lib_runs.stage_limits().get(MACHINE_STAGE.get(self.x.key or ""))
            parts.append(f"{int(age // 60)} of {limit} min" if limit else f"{int(age // 60)} min")
        elif not self.x and d.get("running_s") is not None and d.get("limit_min"):
            parts.append(f"{d['running_s'] // 60} of {d['limit_min']} min")
        if self.x and self.x.state:
            parts.append(f"state {self.x.state}")
        if self.phase:
            parts.append(_quoted("phase", self.phase))
        if self.progress:
            parts.append(self.progress["say"])
        if self.map:
            parts.append(f"children: {len(self.children)} of {len(self.map_ids)} ended")
        elif len(self.logs) > 1 and self.current is not None:
            parts.append(f"run {self.ref}")
        if self.unknown:
            parts.append("the status is not known yet")
        return Event("attach", None, "; ".join(parts), status=end.status if end else self.status)

    def _parent_status(self) -> str | None:
        """A child's status before run.json: its parent execution's, as runs() merges it."""
        if not self.parent:
            return None
        return self.r.aws.client("stepfunctions").describe_execution(executionArn=self.parent).get("status")

    def follow(
        self,
        say: Callable[[Event], None],
        poll_s: float = POLL_S,
        *,
        timeout: float | None = None,
        attach: bool = False,
    ) -> Event:
        """Say each event and return the end (not said). attach: the first poll's events become one attach event.
        timeout: seconds, 0 for one poll. KeyboardInterrupt goes to the caller."""
        errors, start = 0, time.monotonic()
        while True:
            try:
                end, events = self.poll()
                errors = 0
                if attach:
                    events, attach = [self.attach(end)], False
            except (BotoCoreError, ClientError) as e:
                errors += 1
                why = mask.one_line(e, DETAIL_MAX)
                if errors >= MAX_ERRORS:
                    text = f"{errors} reads failed in a row (credentials / network?): {why}"
                    say(Event("warn", text, text))
                    return self.end_event("UNKNOWN", STOPPED)
                end, events = None, [Event("warn", None, f"a read failed, trying again: {why}")] if errors == 1 else []
            for e in events:
                say(e)
            if end:
                return end
            left = None if timeout is None else timeout - (time.monotonic() - start)
            if left is not None and left <= 0:
                return self.end_event(self.status, TIMEOUT) if self.status else self.end_event("UNKNOWN", STOPPED)
            time.sleep(poll_s if left is None else min(poll_s, left))

    def stopped(self) -> list[str]:
        """What a stop of following says: the run goes on."""
        if self.x:
            region = self.x.arn.split(":")[3]
            out = [
                f"stopped following; {self.x.name} keeps running. Stop it with: aws stepfunctions stop-execution "
                f"--execution-arn {self.x.arn} --region {region}"
            ]
        else:
            out = [
                f"stopped following; {self.ref} keeps running (a direct EC2 instance ends itself at its billing guard)"
            ]
        if self.x and len(self.logs) != 1:  # a loop, a Map or a machine not read yet
            out.append("status: " + hints.cmd("pipeline show", self.x.name))
        if self.map:
            return out + ["results after it ends: " + hints.cmd("pipeline summary", self.map)]
        if not self.logs:  # the machine was never read, so its run is not known
            return out
        return out + ["follow it again: " + hints.cmd("runs logs", self.ref, follow=True, lake=self.lake)]


def target(reader, ref: str, lake: bool = False) -> Follow:
    """The follow of `runs watch REF`: a run, or an execution by its name or ARN (a bare run ID names its stage's)."""
    if "/" in ref:
        d, run_id = prefixes.parse_ref(ref)
        return Follow.run(reader, lib_runs.run_where(d, lake), d, run_id, prefixes.TEXT_MAX)
    return Follow.execution(reader, reader.find_execution(ref), prefixes.TEXT_MAX)


def until_end(f: Follow, say: Callable[[str], None]) -> Event:
    """The text follow of f. Ctrl-C stops following only: the run goes on."""

    def text(e: Event) -> None:
        if e.text is not None:
            say(e.text)

    try:
        end = f.follow(text)
    except KeyboardInterrupt:
        say("")
        end = f.end_event(f.status or "UNKNOWN", INTERRUPTED)
    if end.exit in (STOPPED, INTERRUPTED):
        for line in f.stopped():
            say(line)
    return end


def watch(f: Follow, say: Callable[[Event], None], timeout: float | None = None) -> int:
    """`runs watch`: attach first and the end last on every path. Returns the exit code."""

    def event(e: Event) -> None:
        if e.kind in WATCH:
            say(e)

    try:
        end = f.follow(event, timeout=timeout, attach=True)
    except KeyboardInterrupt:
        end = f.end_event(f.status or "UNKNOWN", INTERRUPTED)
    say(end)
    return end.exit
