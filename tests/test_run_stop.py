"""scripts/run_stop.py, bin/runs_stop.py: `runs cancel` stops the compute before it writes `cancelled`. Offline."""

import json

import pytest
from test_run_catalog import MS, NOW, RID, VALUES, FakeStore, VersionedRuns, rc, record, started

from helpers import ROOT, load_module
from stacks import layout as L

rs = load_module("run_stop", ROOT / "scripts/run_stop.py")
rs.RC, rs.L = rc, rc.L  # so that the errors match the in-memory bucket's
KEY = L.status_key("nurec", RID)


class Clients:
    """Fake EC2, Batch and Step Functions: a stopped compute reads as ended on the next describe."""

    def __init__(self, on_stop=None):
        self.calls, self.ended, self.on_stop = [], set(), on_stop

    def __call__(self, service, region):
        assert region == "us-west-2"  # the run's own Region, from its record
        return self

    def terminate_instances(self, InstanceIds):
        self._stop(("ec2", InstanceIds[0]))

    def terminate_job(self, jobId, reason):
        self._stop(("batch", jobId))

    def stop_execution(self, executionArn, error, cause):
        self._stop(("sfn", executionArn))

    def _stop(self, what):
        self.calls.append(what)
        self.ended.add(what)
        if self.on_stop:
            self.on_stop(what)

    def describe_instances(self, InstanceIds):
        gone = ("ec2", InstanceIds[0]) in self.ended
        return {"Reservations": [{"Instances": [{"State": {"Name": "terminated" if gone else "running"}}]}]}

    def describe_jobs(self, jobs):
        return {"jobs": [{"status": "FAILED" if ("batch", jobs[0]) in self.ended else "RUNNING"}]}

    def describe_execution(self, executionArn):
        return {"status": "ABORTED" if ("sfn", executionArn) in self.ended else "RUNNING"}


def cancel(store, clients, run_store=None):
    return rs.cancel(store, run_store, "nurec", RID, clients, sleep=lambda s: None, say=lambda *a: None)


def launcher(monkeypatch, machines: dict | None = None):
    """bin/runs_stop.py. SSM reads give `machines` {(component, key, region): ARN}, else <component>-<key>."""
    mod = load_module("runs_stop_launcher", ROOT / "bin/runs_stop.py")
    mod.RS.RC, mod.RS.L = rc, rc.L
    mod.RC, mod.L = rc, rc.L
    found = machines or {}
    monkeypatch.setattr(mod, "contract", lambda c, k, region: found.get((c, k, region), f"{c}-{k}"))
    return mod


def test_cancel_stops_every_compute_the_record_names_then_writes_cancelled():
    store = started(instance_id="i-a", batch_job_id="job-1", batch_attempt=1, sfn_execution="arn:exec")
    clients = Clients()
    new = cancel(store, clients)
    assert clients.calls == [("sfn", "arn:exec"), ("batch", "job-1"), ("ec2", "i-a")]  # the execution first
    rec = record(store, KEY)
    assert rec["status"] == "cancelled" and rec["reason"] == "pai runs cancel" and rec["ended_at"] and new == rec
    with pytest.raises(rc.Refused, match="cancelled: nothing to cancel"):
        cancel(store, clients)


def test_cancel_refuses_a_running_run_with_no_compute_and_a_hyperpod_job_without_its_marker():
    with pytest.raises(rc.Refused, match="names no compute"):
        cancel(started(), Clients())
    store = started(slurm_job_id="77")
    with pytest.raises(rs.Manual, match="state/hyperpod/cancel/" + RID):
        cancel(store, Clients(), FakeStore())
    assert record(store, KEY)["status"] == "running"
    # after scancel, the job record's final state lets the status follow
    jobs = FakeStore()
    jobs.put(f"state/hyperpod/jobs/{RID}.json", json.dumps({"slurm_job_id": "77", "state": "CANCELLED"}).encode())
    cancel(store, Clients(), jobs)
    assert record(store, KEY)["status"] == "cancelled"


def test_cancel_stops_the_compute_of_an_attempt_that_took_the_run_while_it_stopped_the_first():
    store = started(instance_id="i-a")

    def relaunch(what):  # the first instance dies; the run claims the next attempt on i-b
        if what == ("ec2", "i-a"):
            rc.interrupt(store, "nurec", RID, attempt=1, exit_code=143, reason="spot reclaim", now=NOW)
            rc.claim(store, "nurec", RID, compute={"instance_id": "i-b"}, now=NOW)

    clients = Clients(relaunch)
    cancel(store, clients)
    assert clients.calls == [("ec2", "i-a"), ("ec2", "i-b")]
    assert record(store, KEY)["status"] == "cancelled"


def test_repair_completes_the_status_from_run_json_and_tags_the_objects():
    store = started(instance_id="i-a")
    folder = L.run_prefix("nurec", RID)
    runs = VersionedRuns([folder + "run.json", folder + "out/a.usdz"])
    runs.put(
        rc.run_json_key("nurec", RID),
        json.dumps({"run_id": RID, "status": "SUCCEEDED", "finished": rc.iso(MS + 60_000)}).encode(),
    )
    assert "would complete" in " ".join(rs.repair_plan(store, runs, "nurec", RID))
    done = rs.repair(store, runs, "nurec", RID, say=lambda *a: None)
    assert done[0].startswith("status completed from run.json: succeeded") and "tagged 4 object version(s)" in done[1]
    cls = record(store, KEY)["pii_out"]
    assert len(runs.tags) == 4 and all(t == {"pai-pii": cls} for t in runs.tags.values())
    assert record(store, KEY)["tagged"] is True
    assert rs.repair(store, runs, "nurec", RID) == ["nothing to repair"]
    assert rs.repair_plan(store, runs, "nurec", RID) == [f"nurec/{RID}: succeeded, tagged True"]


def test_the_launcher_plans_with_reads_only_and_refuses_a_bad_run(monkeypatch, capsys):
    stop = launcher(monkeypatch)
    store = started(instance_id="i-a")
    env = {"STAGE": "nurec", "RUN_ID": RID, "REGION": "us-east-1", "DRY_RUN": "1"}
    calls = Clients()

    assert stop.main(["cancel"], env, calls, lambda bucket, region: store) == 0
    out = capsys.readouterr().out
    assert "would stop instance_id i-a" in out and "dry run: nothing was changed" in out and calls.calls == []
    assert record(store, KEY)["status"] == "running"
    assert stop.main(["cancel"], {**env, "RUN_ID": "i-0abc"}, calls, lambda bucket, region: store) == 2
    assert stop.main(["cancel"], {**env, "DRY_RUN": "0"}, calls, lambda bucket, region: store) == 0
    assert record(store, KEY)["status"] == "cancelled" and calls.calls == [("ec2", "i-a")]


MACHINE = "arn:aws:states:us-west-2:123456789012:stateMachine:pai-auto-stage-nurec"
EXECUTION = f"arn:aws:states:us-west-2:123456789012:execution:pai-auto-stage-nurec:{RID}"


class Gone(Exception):
    response = {"Error": {"Code": "ExecutionDoesNotExist"}}


def test_cancel_of_a_stage_machine_run_stops_its_execution_before_its_instance(monkeypatch, capsys):
    """The execution goes first, so it ends ABORTED, not FAILED on a lost instance."""
    # the machine of the run's Region, not of REGION
    stop = launcher(monkeypatch, {("orchestration", "nurec-stage-state-machine-arn", "us-west-2"): MACHINE})
    env = {"STAGE": "nurec", "RUN_ID": RID, "REGION": "us-east-1", "DRY_RUN": "1"}
    store, calls = started(backend="sfn-ec2", instance_id="i-a"), Clients()

    assert stop.main(["cancel"], env, calls, lambda bucket, region: store) == 0
    assert f"would stop sfn_execution {EXECUTION}" in capsys.readouterr().out and calls.calls == []
    assert stop.main(["cancel"], {**env, "DRY_RUN": "0"}, calls, lambda bucket, region: store) == 0
    assert calls.calls == [("sfn", EXECUTION), ("ec2", "i-a")] and record(store, KEY)["status"] == "cancelled"

    def gone(executionArn):
        raise Gone()

    for ended in (True, False):
        store, calls = started(backend="sfn-batch", batch_job_id="job-1", batch_attempt=1), Clients()
        if ended:
            calls.ended.add(("sfn", EXECUTION))
        else:
            calls.describe_execution = gone
        assert stop.main(["cancel"], {**env, "DRY_RUN": "0"}, calls, lambda bucket, region: store) == 0
        assert calls.calls == [("batch", "job-1")] and record(store, KEY)["status"] == "cancelled"


EMBED_MACHINE = "arn:aws:states:us-west-2:123456789012:stateMachine:pai-auto-embed"
EMBED_EXECUTION = f"arn:aws:states:us-west-2:123456789012:execution:pai-auto-embed:{RID}"


def test_cancel_of_an_embed_run_stops_its_data_lake_execution_first(monkeypatch, capsys):
    """While its job waits for capacity, an embed run names no compute."""
    stop = launcher(monkeypatch, {("search", "embed-state-machine-arn", "us-west-2"): EMBED_MACHINE})
    env = {"STAGE": "search", "RUN_ID": RID, "REGION": "us-west-2", "DRY_RUN": "1"}
    for ended in (False, True):
        store, calls = FakeStore(), Clients()
        rc.create_status(
            store,
            rc.register_record(
                RID, **{**VALUES, "stage": "search", "job": "embed", "backend": "sfn-batch", "command": "search embed"}
            ),
        )
        if ended:
            calls.ended.add(("sfn", EMBED_EXECUTION))
        assert stop.main(["cancel"], env, calls, lambda bucket, region: store) == 0
        assert (f"would stop sfn_execution {EMBED_EXECUTION}" in capsys.readouterr().out) is not ended
        assert stop.main(["cancel"], {**env, "DRY_RUN": "0"}, calls, lambda bucket, region: store) == 0
        assert calls.calls == ([] if ended else [("sfn", EMBED_EXECUTION)])
        assert record(store, L.status_key("search", RID))["status"] == "cancelled"
