"""scripts/run_stop.py: `pai runs cancel` and `pai runs repair`, with the operator's credentials (bin/runs_stop.py).
Standard library. The stores and the AWS clients are injected, so a test runs it offline. The register is write-once,
so repair never changes it."""

from __future__ import annotations

import importlib.util
import os
import time
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("_pai_run_catalog", os.path.join(HERE, "run_catalog.py"))
L = RC.L

ROUNDS = 3  # a claim can start new compute after the first read
WAIT_S = 600  # seconds, for one backend to end
POLL_S = 5
REASON = "pai runs cancel"
CANCEL_DIR = "state/hyperpod/cancel/"  # scripts/hyperpod/sfn_inbox.sh
# A backend that no longer knows the compute: it has ended
_GONE = ("InvalidInstanceID.NotFound", "ExecutionDoesNotExist")
# The execution first, before the tasks that it starts
_COMPUTE = ("sfn_execution", "batch_job_id", "instance_id", "slurm_job_id")
# The SSM contract key of pai-auto-stage-<stage> (stacks/ssm_contract.py)
STAGE_MACHINE_KEY = "{}-stage-state-machine-arn"


class Manual(RC.Refused):
    """A step that only the operator can do (the HyperPod cancel marker)."""


def _code(e: BaseException) -> str:
    resp = getattr(e, "response", None)
    return str((resp or {}).get("Error", {}).get("Code", "")) if isinstance(resp, dict) else ""


def compute_of(rec: dict) -> list:
    """[(key, value)] of the record's compute, in stop order."""
    return [(k, rec[k]) for k in _COMPUTE if rec.get(k)]


def stage_execution(rec: dict, contract) -> Optional[str]:
    """The ARN of an sfn-* run's execution (named the run ID), or None.
    contract(component, key, region) returns the value or ''."""
    if contract is None or not str(rec.get("backend") or "").startswith("sfn-") or rec.get("sfn_execution"):
        return None
    component, key = next(
        ((c, k) for k, (c, family) in RC.LAKE_MACHINES.items() if family == rec["stage"]),
        ("orchestration", STAGE_MACHINE_KEY.format(rec["job"])),
    )
    machine = contract(component, key, rec["region"]) or ""
    return (
        f"{machine.replace(':stateMachine:', ':execution:', 1)}:{rec['run_id']}"
        if ":stateMachine:" in machine
        else None
    )


def _running_execution(rec: dict, contract, clients) -> list:
    """[("sfn_execution", ARN)] while the run's execution runs, else []."""
    arn = stage_execution(rec, contract)
    return [("sfn_execution", arn)] if arn and not _ended("sfn_execution", arn, rec, clients, None) else []


def _ended(key: str, value: str, rec: dict, clients, hyperpod) -> bool:
    """Whether its own backend shows the compute in a final state."""
    region = rec["region"]
    if key == "sfn_execution":
        try:
            out = clients("stepfunctions", region).describe_execution(executionArn=value)
        except Exception as e:  # noqa: BLE001
            if _code(e) in _GONE:
                return True
            raise
        return out["status"] in RC.SFN_FINAL
    if key == "batch_job_id":
        jobs = clients("batch", region).describe_jobs(jobs=[value]).get("jobs") or []
        return not jobs or jobs[0].get("status") in RC.BATCH_FINAL  # an unlisted job has ended
    if key == "instance_id":
        try:
            out = clients("ec2", region).describe_instances(InstanceIds=[value])
        except Exception as e:  # noqa: BLE001
            if _code(e) in _GONE:
                return True
            raise
        states = [
            (i.get("State") or {}).get("Name") for r in out.get("Reservations") or [] for i in r.get("Instances") or []
        ]
        return not states or states[0] in RC.EC2_STOPPED
    got = hyperpod() if hyperpod else None  # the job record that sfn_inbox.sh writes
    return bool(got) and str(got.get("slurm_job_id")) == str(value) and got.get("state") in RC.SLURM_FINAL


def _stop(key: str, value: str, rec: dict, clients) -> None:
    """Stops one compute; a compute that its backend no longer knows needs no stop."""
    region = rec["region"]
    try:
        if key == "sfn_execution":
            clients("stepfunctions", region).stop_execution(executionArn=value, error="Cancelled", cause=REASON)
        elif key == "batch_job_id":
            clients("batch", region).terminate_job(jobId=value, reason=REASON)
        elif key == "instance_id":
            clients("ec2", region).terminate_instances(InstanceIds=[value])
    except Exception as e:  # noqa: BLE001
        if _code(e) not in _GONE:
            raise


def _hyperpod(run_store, run_id: str):
    def read():
        key = f"{RC.HYPERPOD_JOBS}{run_id}.json"
        got = run_store.get(key) if run_store is not None else None
        return None if got is None else RC._loads(got[0], key)

    return read


def cancel_plan(rec: dict, contract=None, clients=None) -> list:
    """What cancel would do to this record, as lines (reads only)."""
    if rec["status"] in L.FINAL_STATUSES:
        return [f"{rec['stage']}/{rec['run_id']} is {rec['status']}: nothing to cancel"]
    out = [f"{rec['stage']}/{rec['run_id']}: {rec['status']}, attempt {rec['attempt']}"]
    out += [
        f"would stop sfn_execution {v} ({rec['region']}: StopExecution of the run's execution, first), then "
        "wait until it ended"
        for _k, v in (_running_execution(rec, contract, clients) if clients else [])
    ]
    out += [f"would stop {k} {v} ({rec['region']}), then wait until it ended" for k, v in compute_of(rec)]
    if rec["status"] == "running" and not compute_of(rec):
        out.append("the record names no compute: cancel refuses a running run that it cannot stop")
    out.append("then write the status cancelled (If-Match on the attempt that it stopped)")
    return out


def cancel(
    store,
    run_store,
    stage: str,
    run_id: str,
    clients,
    *,
    contract=None,
    sleep=time.sleep,
    clock=time.monotonic,
    wait_s: float = WAIT_S,
    poll_s: float = POLL_S,
    say=print,
) -> dict:
    """Stops the run's compute (its execution first), then writes `cancelled`; returns the new status record.
    Raises Refused or LostClaim. The record can be a final one that the run's own end or the runner Lambda wrote."""
    # Each round reads the record again: a claim that came in between is stopped, never left under `cancelled`
    for _ in range(ROUNDS):
        rec, _etag = RC.read_status(store, stage, run_id)
        if rec["status"] in L.FINAL_STATUSES:
            raise RC.Refused(f"{stage}/{run_id} is {rec['status']}: nothing to cancel")
        found = compute_of(rec)
        if rec["status"] == "running" and not found:
            raise RC.Refused(
                f"{stage}/{run_id} is running and its record names no compute (instance, Batch job, "
                "execution or HyperPod job): stop its work by hand, then write nothing here"
            )
        hyper = _hyperpod(run_store, run_id)
        # Not stopped, an sfn-* execution would fail on its lost compute or keep a queued Batch job
        stops = _running_execution(rec, contract, clients) + found
        for key, value in stops:
            if key == "slurm_job_id" and not _ended(key, value, rec, clients, hyper):
                raise Manual(
                    f"{stage}/{run_id} runs as HyperPod job {value}: write the cancel marker "
                    f"{CANCEL_DIR}{run_id}.json to the artifacts bucket of "
                    "its Region (the inbox then runs scancel), and run this again once its job record at "
                    f"{RC.HYPERPOD_JOBS}{run_id}.json shows a final state"
                )
            if key != "slurm_job_id":
                _stop(key, value, rec, clients)
                say(f"stopping {key} {value}")
        for key, value in stops:
            stop_at = clock() + wait_s
            while not _ended(key, value, rec, clients, hyper):
                if clock() > stop_at:
                    raise RC.Refused(f"{key} {value} has not ended after {int(wait_s)} s: run this again")
                sleep(poll_s)
        again, _ = RC.read_status(store, stage, run_id)
        if again["status"] in L.FINAL_STATUSES:
            return again
        if again["attempt"] == rec["attempt"] and compute_of(again) == found:
            new, _etag = RC.transition(store, stage, run_id, "cancelled", attempt=rec["attempt"], reason=REASON)
            return new
        say("another attempt took the run while it was stopped: stopping its compute too")
    raise RC.LostClaim(f"{stage}/{run_id}: a new attempt took the run in each of {ROUNDS} rounds: run this again")


def _folders(stage: str, run_id: str) -> list:
    """The run folder and its checkpoints."""
    return [L.run_prefix(stage, run_id, "artifacts"), L.checkpoint_prefix(stage, run_id)]


def repair_plan(store, run_store, stage: str, run_id: str) -> list:
    """What repair would do (reads only)."""
    rec, _etag = RC.read_status(store, stage, run_id)
    out = [f"{stage}/{run_id}: {rec['status']}, tagged {rec.get('tagged')}"]
    if rec["status"] not in L.FINAL_STATUSES:
        got = run_store.get(RC.run_json_key(stage, run_id), limit=RC.RUN_JSON_MAX_BYTES) if run_store else None
        out.append(
            "run.json is there: would complete the final status from it"
            if got
            else "no run.json: the status stays (cancel it if its compute is gone)"
        )
    elif L.stage_bucket(stage) == "artifacts" and rec.get("tagged") is not True:
        out.append(
            f"would tag every version under {', '.join(_folders(stage, run_id))} with pai-pii="
            f"{rec['pii_out']}, then set tagged"
        )
    return out


def repair(store, run_store, stage: str, run_id: str, *, say=print) -> list:
    """Completes a run's final status from run.json and the tags of its objects; returns what it did."""
    done = []
    try:
        fixed = RC.repair(store, run_store, stage, run_id) if run_store is not None else None
    except RC.Refused as e:
        say(f"not repaired: {e}")
        fixed = None
    if fixed is not None:
        done.append(f"status completed from run.json: {fixed['status']}")
    rec, etag = RC.read_status(store, stage, run_id)
    if (
        rec["status"] in L.FINAL_STATUSES
        and rec.get("tagged") is not True
        and L.stage_bucket(stage) == "artifacts"
        and run_store is not None
    ):
        count, complete = RC.tag_run(run_store, _folders(stage, run_id), rec["pii_out"])
        if complete:
            RC.mark_tagged(store, stage, run_id)
            done.append(f"tagged {count} object version(s)")
        else:
            done.append(
                f"tagged {count} object version(s), not all: a call was denied or failed, or the time ran "
                "out; run this again"
            )
    return done or ["nothing to repair"]


def run_store_of(bucket: Optional[str], region: str, factory=None):
    """The store of the run's bucket, or None."""
    return None if not bucket else (factory or RC.Boto3Store)(bucket, region)
