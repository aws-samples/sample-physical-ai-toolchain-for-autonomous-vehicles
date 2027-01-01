"""This deployment's Step Functions state machines and executions, for `pipeline list|show` and the UI. Read-only. The
machines come from the SSM contract, by name with GetParameters, never by path.
"""

from __future__ import annotations

import datetime as dt
import json
import re

from pipeline_cli.core import aws as core_aws, mask, prefixes, repo
from pipeline_cli.core.errors import BadKey, NotFound, NotOurExecution
from pipeline_cli.lib.store import KEEP, console, iso

stages = repo.stages()
layout = repo.layout()
RC = repo.run_catalog()  # the rules only: it writes nothing
SUFFIX = "-state-machine-arn"  # orchestration/<name>-state-machine-arn (stacks/ssm_contract.py)
IMPROVE_MACHINE = "improve-loop" + SUFFIX
LIBRARY_MACHINE = "alpasim-library" + SUFFIX  # a scenario library's batch (`pipeline library`)
OUTER_MACHINE = "flywheel-outer" + SUFFIX  # the scheduled Outer loop (-c flywheelSchedule=true): it starts a library
# Pipeline machines (key -> run_catalog.py kind). An execution's name is not a run ID: its input names each child's
# run. The improve loop's and the library's children are stage executions named by their run IDs
PIPELINE_MACHINES = {
    "loop" + SUFFIX: "loop",
    "transfer" + SUFFIX: "transfer",
    IMPROVE_MACHINE: "improve-loop",
    LIBRARY_MACHINE: "alpasim-library",
}
# Pipelines with children that are not executions: such a child's row finds its execution through the input
PREFIX_MACHINES = {"loop" + SUFFIX, "transfer" + SUFFIX, LIBRARY_MACHINE}
MACHINE_STAGE = {f"{s}-stage{SUFFIX}": s for s in stages.STAGES}
# The data-lake region's machines (key -> component, run folder family), shared with runs cancel
LAKE_MACHINES = RC.LAKE_MACHINES
# The improve loop's children: (input run_ids key, stage), in order
IMPROVE_CHILDREN = RC.PIPELINE_STEPS["improve-loop"]
NAME = re.compile(r"[A-Za-z0-9_-]{1,80}")  # an execution name
CAUSE_MAX = 4000  # characters of an error cause
HISTORY_MAX = 2000  # events of one execution's history
HISTORY_KEEP_S = 3600  # seconds that a running execution's events are kept
# The capacity clock's states, <sid><queue><suffix> (stage_machine.py _clock, which the CLI cannot import).
# tests/test_cache_supplychain.py checks them against every synthesized machine
CLOCK_QUEUES = {"Spot": "Spot", "OnDemand": "on-demand"}
CLOCK_STATES = ("Clock", "Tick", "JobState", "QueueState", "Stalled?", "Cancel", "ClockOff")


def clock_state(name: str) -> tuple[str, str] | None:
    """(queue name, suffix) of a capacity clock state, else None."""
    return next(((q, s) for k, q in CLOCK_QUEUES.items() for s in CLOCK_STATES if name.endswith(k + s)), None)


BATCH_JOB_ID = re.compile(r"[A-Za-z0-9:-]{1,80}")  # a Batch job ID (an array child has :<index>)


def _cause_doc(cause) -> dict | None:
    text = str(cause or "")
    try:
        doc = json.loads(text) if text.startswith("{") else None
    except ValueError:
        doc = None
    return doc if isinstance(doc, dict) else None


def batch_job_id(cause) -> str | None:
    """The job ID in a Batch task's cause (its DescribeJobs record), else None."""
    doc = _cause_doc(cause)
    jid = doc.get("JobId") if doc and ("Container" in doc or "StatusReason" in doc) else None
    return jid if isinstance(jid, str) and BATCH_JOB_ID.fullmatch(jid) else None


EXECUTION_ARN = re.compile(r"arn:aws[a-z-]*:states:[a-z0-9-]+:\d{12}:execution:[A-Za-z0-9_-]{1,80}:[A-Za-z0-9_-]{1,80}")


def child_execution(cause, depth: int = 0) -> str | None:
    """The innermost child execution in a nested execution's cause (startExecution.sync), else None."""
    doc = _cause_doc(cause)
    if not doc or depth > 4:
        return None
    arn = doc.get("ExecutionArn") if isinstance(doc.get("ExecutionArn"), str) else None
    inner = child_execution(doc.get("Cause"), depth + 1) if isinstance(doc.get("Cause"), str) else None
    return inner or (arn if arn and EXECUTION_ARN.fullmatch(arn) else None)


def cause_text(cause, depth: int = 0) -> str:
    """An error cause as text: a Lambda's errorMessage, a Batch job's name, exit code and reason, or a nested child's
    cause."""
    text = str(cause or "")
    doc = _cause_doc(text)
    if doc and depth < 5 and isinstance(doc.get("Cause"), str) and ("ExecutionArn" in doc or "Error" in doc):
        inner = cause_text(doc["Cause"], depth + 1)
        err = doc.get("Error") if isinstance(doc.get("Error"), str) else ""
        return f"{err}: {inner}" if err and inner and not inner.startswith(err) else inner or err or text
    msg = doc.get("errorMessage") if doc else None
    if isinstance(msg, str) and msg.strip():
        return msg
    if doc and batch_job_id(text):
        c = doc.get("Container") if isinstance(doc.get("Container"), dict) else {}
        name, code = str(doc.get("JobName") or "The Batch job"), c.get("ExitCode")
        # The container's reason first: it names an OOM kill, where the job's reason only says the container exited
        why = str(c.get("Reason") or doc.get("StatusReason") or "").strip()
        head = (
            f"{name} exited {code}" if isinstance(code, int) else f"{name} {str(doc.get('Status') or 'failed').lower()}"
        )
        return f"{head}: {why}" if why else head
    return text


def _epoch(when) -> float | None:
    """A listed time in epoch seconds, else None."""
    try:
        return dt.datetime.fromisoformat(str(when).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _dir_machines() -> dict[str, tuple[str, ...]]:
    """run folder family <dir> → the machines whose executions write there."""
    out: dict[str, tuple[str, ...]] = {}
    for key, s in MACHINE_STAGE.items():
        out[stages.runs_dir(s)] = out.get(stages.runs_dir(s), ()) + (key,)
    for d, key in (
        ("transfer", "transfer" + SUFFIX),
        ("nurec", "loop" + SUFFIX),
        ("alpasim", "loop" + SUFFIX),
        ("alpasim-batch", LIBRARY_MACHINE),
    ):
        out[d] = out.get(d, ()) + (key,)
    return out


DIR_MACHINES = _dir_machines()
# The orchestration contract's machine keys (tests/test_cli_core.py compares them with stacks/ssm_contract.py)
MACHINE_KEYS = tuple(sorted({k for ks in DIR_MACHINES.values() for k in ks} | {IMPROVE_MACHINE, OUTER_MACHINE}))
for _key, (_component, _d) in LAKE_MACHINES.items():
    DIR_MACHINES[_d] = DIR_MACHINES.get(_d, ()) + (_key,)


class Executions:
    """The Step Functions reads of the Reader."""

    def machine_arn(self, key: str) -> str | None:
        """One machine's ARN, None while it is not published."""
        return self.state_machines().get(key)

    def state_machines(self) -> dict[str, str]:
        """{key: ARN} of every published machine, the data lake's from the data-lake region's contract."""
        found = self.contracts("orchestration", MACHINE_KEYS)
        for component in sorted({c for c, _d in LAKE_MACHINES.values()}):
            found.update(
                self.contracts(
                    component, tuple(k for k, (c, _d) in LAKE_MACHINES.items() if c == component), where="lake"
                )
            )
        return {k: arn for k, arn in found.items() if arn and arn.startswith("arn:")}

    def sfn_client(self, arn: str):
        """The Step Functions client of an ARN's region (the data lake's or this reader's)."""
        lake = arn.split(":")[3:4] == [self.aws.src_region] and self.aws.src_region != self.aws.region
        return self.aws.client("stepfunctions", "lake" if lake else "gpu")

    def lake_execution(self, d: str, run_id: str) -> str | None:
        """The execution of a data-lake run that the CLI started (bin/lake_machine.py names it by the run ID). None for
        an S3 event's run."""
        for key, (_c, family) in LAKE_MACHINES.items():
            arn = self.state_machines().get(key) if family == d else None
            if not arn or not NAME.fullmatch(run_id or ""):
                continue
            x = arn.replace(":stateMachine:", ":execution:") + ":" + run_id
            try:
                self.sfn_client(x).describe_execution(executionArn=x)
            except Exception as e:  # noqa: BLE001  no execution of that name: an event's run
                if core_aws.code(e) != "ExecutionDoesNotExist":
                    raise
                continue
            return x
        return None

    def execution_page(self, key: str, limit: int = prefixes.EXEC_PAGE) -> dict:
        """The newest `limit` executions and whether there are more (one page, never followed)."""
        arn = self.machine_arn(key)
        if not arn:
            return {"items": [], "more": False}

        def fetch():
            r = self.sfn_client(arn).list_executions(stateMachineArn=arn, maxResults=limit)
            return {
                "items": [
                    {
                        "name": x["name"],
                        "arn": x["executionArn"],
                        "status": x["status"],
                        "started": iso(x.get("startDate")),
                        "stopped": iso(x.get("stopDate")),
                        "machine": key,
                    }
                    for x in r.get("executions", [])
                ],
                "more": bool(r.get("nextToken")),
            }

        return self.cache.get(("exec", key, limit), 15, fetch)

    def executions(self, key: str, limit: int = prefixes.EXEC_PAGE) -> list[dict]:
        return self.execution_page(key, limit)["items"]

    def our_execution(self, arn: str) -> str:
        """The contract key of an execution's machine. NotOurExecution for any other machine."""
        if not prefixes.EXEC_ARN.fullmatch(arn or ""):
            raise BadKey("bad execution ARN")
        parts = arn.split(":")
        machine = ":".join(parts[:5] + ["stateMachine", parts[6]])
        key = next((k for k, a in self.state_machines().items() if a == machine), None)
        if key is None:
            raise NotOurExecution("not an execution of a pai-auto state machine")
        return key

    def find_execution(self, ref: str) -> str:
        """The ARN of one of this deployment's executions, by its ARN or name."""
        if ref.startswith("arn:"):
            self.our_execution(ref)
            return ref
        if not NAME.fullmatch(ref):
            raise BadKey(f"{ref[:80]!r} is not an execution name or ARN")
        machines = self.state_machines()
        for arn in machines.values():
            x = arn.replace(":stateMachine:", ":execution:") + ":" + ref
            try:
                self.sfn_client(x).describe_execution(executionArn=x)
            except Exception as e:  # noqa: BLE001  not in this state machine: try the next one
                if core_aws.code(e) != "ExecutionDoesNotExist":
                    raise
                continue
            return x
        raise NotFound(f"no execution {ref!r} in {', '.join(k.removesuffix(SUFFIX) for k in machines) or '-'}")

    def execution(self, arn: str) -> dict:
        """One execution with its redacted input and its states. Kept for good, on disk too, once it cannot run again
        (a failed one only when not redrivable)."""
        key = self.our_execution(arn)

        def fetch():
            d = self.sfn_client(arn).describe_execution(executionArn=arn)
            states: list[dict] = []
            for ev in self.events_of(arn):
                t = ev.get("type", "")
                if t.endswith("StateEntered"):
                    states.append(
                        {
                            "state": ev.get("stateEnteredEventDetails", {}).get("name"),
                            "entered": iso(ev.get("timestamp")),
                            "exited": None,
                            "error": None,
                        }
                    )
                elif t.endswith("StateExited") and states:
                    name = ev.get("stateExitedEventDetails", {}).get("name")
                    for s in reversed(states):
                        if s["state"] == name and not s["exited"]:
                            s["exited"] = iso(ev.get("timestamp"))
                            break
                elif t.endswith("Failed") or t.endswith("TimedOut") or t == "ExecutionAborted":
                    det = next((v for k, v in ev.items() if k.endswith("EventDetails") and isinstance(v, dict)), {})
                    err = {
                        "type": t,
                        "error": det.get("error"),
                        "cause": mask.redact(cause_text(det.get("cause")))[:CAUSE_MAX],
                    }
                    if jid := batch_job_id(det.get("cause")):
                        err["job_id"] = jid
                    if child := child_execution(det.get("cause")):
                        err["execution_arn"] = child
                    if states and not states[-1]["exited"]:
                        states[-1]["error"] = err
                    else:
                        states.append({"state": t, "entered": iso(ev.get("timestamp")), "exited": None, "error": err})
            region = arn.split(":")[3]
            return {
                "name": d.get("name"),
                "arn": arn,
                "machine": key,
                "status": d.get("status"),
                "started": iso(d.get("startDate")),
                "stopped": iso(d.get("stopDate")),
                "error": d.get("error"),
                "cause": mask.redact(cause_text(d.get("cause")))[:CAUSE_MAX] or None,
                "job_id": batch_job_id(d.get("cause")),
                "child_arn": child_execution(d.get("cause")),
                "input": mask.redact(d.get("input") or ""),
                "states": states,
                "console": console(region, f"states/home?region={region}#/v2/executions/details/{arn}"),
                "redrive_status": d.get("redriveStatus"),
            }

        def final(v) -> bool:
            ended = v["status"] in ("FAILED", "TIMED_OUT", "ABORTED")
            return v["status"] == "SUCCEEDED" or (ended and v.get("redrive_status") == "NOT_REDRIVABLE")

        return self.cache.get(
            ("execution", arn),
            lambda v: KEEP if final(v) else 60 if v["status"] in ("FAILED", "TIMED_OUT", "ABORTED") else 10,
            fetch,
            disk=final,
        )

    def events_of(self, arn: str) -> list[dict]:
        """An execution's history events, oldest first: the kept ones and only those after them, so a page read every
        15 s does not read the whole history again. Event IDs count up by one: a read that does not join reads it all."""
        found, old = self.cache.peek(("history", arn))
        last = old[-1].get("id") if found and old else None
        if isinstance(last, int) and len(old) >= HISTORY_MAX:
            return old
        if isinstance(last, int):
            new = self.history(arn, after=last)
            events = old + new if not new or new[0].get("id") == last + 1 else self.history(arn)
        else:
            events = self.history(arn)
        self.cache.put(("history", arn), HISTORY_KEEP_S, events)
        return events

    def history(self, arn: str, after: int | None = None) -> list[dict]:
        """An execution's history, oldest first, at most HISTORY_MAX. after: only later events, read newest first."""
        kw = {"executionArn": arn, "maxResults": 1000, "includeExecutionData": False}
        if after is not None:
            kw.update(maxResults=100, reverseOrder=True)
        sfn, events = self.sfn_client(arn), []
        while len(events) < HISTORY_MAX:
            r = sfn.get_execution_history(**kw)
            page = r.get("events", [])
            events += page if after is None else [e for e in page if e.get("id", 0) > after]
            if not r.get("nextToken") or (after is not None and any(e.get("id", 0) <= after for e in page)):
                break
            kw["nextToken"] = r["nextToken"]
        return events if after is None else sorted(events, key=lambda e: e["id"])

    def pipeline_children(self, key: str, arn: str) -> dict | None:
        """The pipeline ID and child runs of a pipeline execution, from its input (which never changes). None for
        another machine or a bad input."""
        kind = PIPELINE_MACHINES.get(key)
        if kind is None:
            return None

        def fetch():
            d = self.aws.client("stepfunctions").describe_execution(executionArn=arn)
            start = d.get("startDate")
            ms = int(round(start.timestamp() * 1000)) if hasattr(start, "timestamp") else None
            try:
                inp = json.loads(d.get("input") or "{}")
                pid, runs = RC.execution_children(kind, d.get("name") or "", arn, ms, inp)
            except (ValueError, TypeError, AttributeError):
                return None
            return {
                "pipeline_id": pid,
                "runs": [
                    {"dir": r["stage"], "run_id": r["run_id"], "step": r["step"], "iteration": r["iteration"]}
                    for r in runs
                ],
                "search_run": inp.get("search_run"),  # not a child: bin/pipeline-run.sh improve took its hits
            }

        return self.cache.get(("pipeline-children", arn), 86400, fetch)

    def pipeline_execution(self, pipeline_id: str) -> dict:
        """A pipeline ID's execution among each machine's newest EXEC_PAGE: named <kind>-<pipeline ID>, or started in
        the ID's second."""
        start = layout.run_id_ms(pipeline_id) / 1000
        pages = {key: self.execution_page(key) for key in PIPELINE_MACHINES}
        named = (
            x
            for key, p in pages.items()
            for x in p["items"]
            if x["name"] == RC.execution_name(PIPELINE_MACHINES[key], pipeline_id)
        )
        # The runner Lambda derived the pipeline ID from the start time
        derived = (
            x
            for p in pages.values()
            for x in p["items"]
            if not layout.RUN_ID_RE.fullmatch(x["name"].rsplit("-", 1)[-1])
            and abs((_epoch(x["started"]) or 0) - start) < 1.5
        )
        return {"execution": next(named, None) or next(derived, None), "more": any(p["more"] for p in pages.values())}

    def execution_reason(self, arn: str) -> str | None:
        """An ended execution's error and cause in one line, None when it does not read."""

        def fetch():
            d = self.sfn_client(arn).describe_execution(executionArn=arn)
            text = ": ".join(x for x in (d.get("error"), mask.for_terminal(cause_text(d.get("cause"))).strip()) if x)
            return text[:300] or None

        try:
            return self.cache.get(("exec-reason", arn), 3600, fetch)
        except Exception:  # noqa: BLE001
            return None

    def state_machine(self, key: str) -> dict | None:
        """A deployed machine's definition and console link, None while not deployed."""
        if key not in MACHINE_KEYS and key not in LAKE_MACHINES:
            raise BadKey("unknown state machine")
        arn = self.machine_arn(key)
        if not arn:
            return None

        def fetch():
            d = self.sfn_client(arn).describe_state_machine(stateMachineArn=arn)
            region = arn.split(":")[3]
            return {
                "key": key,
                "deployed": True,
                "name": d.get("name"),
                "arn": arn,
                "type": d.get("type"),
                "definition": json.loads(d.get("definition") or "{}"),
                "console": console(region, f"states/home?region={region}#/statemachines/view/{arn}"),
            }

        return self.cache.get(("statemachine", key), 300, fetch)
