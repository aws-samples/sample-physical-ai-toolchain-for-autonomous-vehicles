"""scripts/run_catalog.py: run IDs, the register and the status records, on an in-memory bucket. Offline."""

import ast
import email.utils
import io
import json
import sys
import time
import types

import pytest

from helpers import ROOT, fake_aws_cli, load_module, write_exe
from stacks import cost_tags
from stacks import layout as L
from stacks.sfn_runner import stages

rc = load_module("run_catalog", ROOT / "scripts/run_catalog.py")

MS = 1_800_000_000_000
NOW = MS / 1000
RID = L.new_run_id(ms=MS, rnd=1)
UUID = "25cd4769-5dcf-4b53-a351-bf2c5deb6124"  # a PhysicalAI-AV clip ID
REV = "a" * 40
DRIVE = "dq7m2k9x4c8"
VALUES = dict(
    stage="nurec",
    job="nurec",
    region="us-west-2",
    launcher="bin/run-gpu.sh",
    command="launch nurec",
    backend="ec2",
    wait_min=60,
)


class FakeStore:
    """One bucket with S3's conditional writes: If-None-Match * refuses an existing key, If-Match a changed ETag
    (412)."""

    def __init__(self, server_time=None, deny=None):
        self.objects, self.puts, self.time, self.deny, self.n = {}, [], server_time, deny, 0

    def get(self, key, limit=None):
        o = self.objects.get(key)
        return None if o is None else (o[0], o[1])

    def put(self, key, body, *, if_none_match=False, if_match=None, tags=None, meta=None):
        self.puts.append(key)
        if self.deny:
            raise self.deny
        cur = self.objects.get(key)
        if (if_none_match and cur) or (if_match is not None and (cur is None or cur[1] != if_match)):
            raise rc.PreconditionFailed(key)
        self.n += 1
        self.objects[key] = (body, f'"e{self.n}"', tags)
        return f'"e{self.n}"'

    def server_time(self):
        if self.time is None:
            raise rc.Unavailable("no S3 time")
        return self.time


class Stale:
    """A second attempt that read the store before the first one wrote."""

    def __init__(self, store, snapshot):
        self.store, self.snapshot = store, snapshot

    def get(self, key, limit=None):
        o = self.snapshot.get(key)
        return None if o is None else (o[0], o[1])

    def put(self, key, body, **kw):
        return self.store.put(key, body, **kw)


def ids(*rnd):
    return iter([L.new_run_id(ms=MS, rnd=r) for r in rnd]).__next__


def record(store, key):
    return json.loads(store.objects[key][0])


def started(backend="ec2", **compute):
    """A store with the run's status record, claimed by attempt 1."""
    store = FakeStore()
    rc.create_status(store, rc.register_record(RID, **{**VALUES, "backend": backend}))
    rc.claim(store, "nurec", RID, compute=compute, now=NOW)
    return store


def test_allocate_checks_the_clock_then_writes_the_register_record_then_the_status_record_once():
    skewed = FakeStore(server_time=NOW - 120)
    with pytest.raises(rc.ClockSkew, match="set the clock"):
        rc.allocate(skewed, **VALUES, max_skew_s=60, clock=lambda: NOW, new_id=ids(1))
    assert skewed.puts == []
    store = FakeStore(server_time=NOW)
    args = dict(VALUES, params={"CLIP_ID": UUID}, label="bench-a", max_skew_s=60, clock=lambda: NOW)
    got = rc.allocate(store, **args, new_id=ids(1))
    status_key = L.status_key("nurec", RID)
    assert got == rc.Allocation(RID, L.register_key(RID), True) and store.puts == [L.register_key(RID), status_key]
    st = record(store, status_key)
    assert (st["status"], st["attempt"], st["attempts"], st["clip_ids"], st["pii"]) == (
        "allocated",
        0,
        [],
        [UUID],
        "redacted",
    ) and rc.status_errors(st, status_key) == []
    rec = record(store, got.key)
    assert (rec["stage"], rec["job"], rec["bucket"], rec["dt"], rec["pii"], rec["label"]) == (
        "nurec",
        "nurec",
        "artifacts",
        L.run_dt(RID),
        "redacted",
        "bench-a",
    )
    assert rec["clip_ids"] == [UUID] and rec["allocator"]["backend"] == "ec2" and rec["pipeline"] is None
    assert rc.parse_time(rec["deadline_at"]) - rc.parse_time(rec["allocated_at"]) == 3600
    assert store.objects[got.key][2] == {L.PII_TAG: "none"}
    # a retried write that landed counts as done. A taken ID gets a new one, three times.
    assert rc.allocate(store, **args, new_id=ids(1)) == got and len(store.objects) == 2
    for r in (2, 3):
        store.objects[L.register_key(L.new_run_id(ms=MS, rnd=r))] = (b"{}", '"x"', None)
    other = dict(args, label="bench-b")
    assert rc.allocate(store, **other, new_id=ids(1, 2, 4)).run_id == L.new_run_id(ms=MS, rnd=4)
    with pytest.raises(rc.Refused, match="3 tries"):
        rc.allocate(store, **other, new_id=ids(1, 2, 3))
    # the register is required by default. Only required=False gives a warning and no record.
    for broken in (FakeStore(server_time=NOW, deny=rc.AccessDenied("AccessDenied: no PutObject")), FakeStore()):
        with pytest.raises(rc.Refused, match="register is required"):
            rc.allocate(broken, **args, new_id=ids(1))
        got = rc.allocate(broken, **args, new_id=ids(1), required=False)
        assert not got.registered and got.warning and broken.objects == {}


def test_a_given_run_id_is_registered_once_kept_on_a_retry_and_never_replaced(monkeypatch, capsys):
    """allocate --run-id: the auto captions' ID from the event, or a launcher's own ID. A retry has another
    allocated_at."""
    rid = L.derive_run_id(MS, "event-1")
    store = FakeStore(server_time=NOW)
    args = dict(
        VALUES,
        backend="batch",
        params={"CLIP_ID": UUID},
        max_skew_s=60,
        run_id=rid,
        new_id=lambda: pytest.fail("a new ID"),
    )
    got = rc.allocate(store, **args, clock=lambda: NOW)
    assert got == rc.Allocation(rid, L.register_key(rid), True) and record(store, got.key)["allocated_at"] == rc.iso(MS)
    assert rc.allocate(store, **args, clock=lambda: NOW + 30) == got and len(store.objects) == 2
    # a Batch retry after the first attempt's claim keeps the status record
    rc.claim(store, "nurec", rid, compute={"batch_job_id": "j1", "batch_attempt": 1}, now=NOW)
    assert rc.allocate(store, **args, clock=lambda: NOW + 60) == got
    assert record(store, L.status_key("nurec", rid))["status"] == "running"
    with pytest.raises(rc.Refused, match="never replaced"):
        rc.allocate(store, **dict(args, label="another-run"), clock=lambda: NOW)
    assert record(store, got.key)["label"] is None
    # the command: one event gives one ID
    assert rc.main(["derive", "--time", rc.iso(MS), "--seed", "event-1"]) == 0
    assert capsys.readouterr().out.strip() == rid
    lake = FakeStore(server_time=time.time())
    monkeypatch.setattr(rc, "host_store", lambda bucket, region: lake)
    monkeypatch.setattr(rc, "_code", lambda: (None, None))
    argv = (
        f"allocate --run-id {rid} --bucket lake --lake-region us-east-2 --region us-east-2 --job caption "
        "--wait-min 120 --launcher containers/curation/run_caption.sh --command caption-auto --backend batch"
    ).split()
    assert rc.main(argv) == 0 and capsys.readouterr().out.strip() == rid
    assert record(lake, L.register_key(rid))["stage"] == "caption" and len(lake.objects) == 2
    assert record(lake, L.status_key("caption", rid))["status"] == "allocated"


def test_a_given_run_id_registers_through_the_aws_cli_of_a_host(tmp_path, monkeypatch, capsys):
    """A HyperPod node (sbatch_curator.sh): AwsCliStore has no S3 time, and a given ID has its starter's time, so no
    clock check refuses it. An ID that the allocator makes still needs the S3 time."""
    env, s3, _log = fake_aws_cli(tmp_path)
    aws = env["PATH"].split(":")[0] + "/aws"
    for k, v in {**env, "PAI_AWS_V2": aws}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(rc, "boto3_if_match", lambda: False)
    monkeypatch.setattr(rc, "_code", lambda: (None, None))
    rid = L.derive_run_id(MS, "pai/77")
    argv = (
        f"allocate --run-id {rid} --bucket lake --lake-region us-east-2 --region us-east-2 --job caption "
        "--wait-min 120 --launcher scripts/hyperpod/sbatch_curator.sh --command sbatch --backend hyperpod "
        "--require-register"
    ).split()
    assert rc.main(argv) == 0 and capsys.readouterr().out.strip() == rid
    for key in (L.register_key(rid), L.status_key("caption", rid)):
        assert json.loads((s3 / "lake" / key).read_text())["run_id"] == rid, key
    with pytest.raises(rc.Refused, match="register is required"):
        rc.allocate(rc.AwsCliStore("lake", "us-east-2", aws=aws), **VALUES, max_skew_s=60)


@pytest.mark.parametrize(
    "params,want",
    [
        (
            {"CLIP_ID": UUID.upper(), "HF_DATASET_REV": REV},
            {"clip_ids": [UUID], "sources": ["physicalai-av"], "dataset": "physicalai-av@" + REV, "pii": "redacted"},
        ),
        ({"SCENE_IDS": "clipgt-a,clipgt-b"}, {"scene_ids": ["clipgt-a", "clipgt-b"], "pii": "redacted"}),
        # any other stored data, a parent run or a drive makes the class unredacted
        ({"CLIP_ID": UUID, "MV_CONTROL_S3": "s3://b/datasets/own-controls/"}, {"pii": "unredacted"}),
        ({"CLIP_ID": UUID, "RESUME_FROM": RID.upper()}, {"parents": ["nurec/" + RID], "pii": "unredacted"}),
        # a run word that is no ULID names no run and keeps the class unredacted
        (
            {"CLIP_ID": UUID, "NUREC_RUN": "i-0abc", "WSM_RUN": "pai-x"},
            {"parents": [], "sources": ["physicalai-av"], "pii": "unredacted"},
        ),
        # a catalogue drive ID, or a scene split row's label (the Flywheel mine and cycle records)
        ({"DRIVE": f"{DRIVE} Drive_A"}, {"drive_ids": sorted([DRIVE, "Drive_A"]), "pii": "unredacted"}),
        # a DRIVE word that inputs_of does not keep names no drive
        ({"CLIP_ID": UUID, "DRIVE": "site:a"}, {"drive_ids": [], "sources": ["physicalai-av"], "pii": "unredacted"}),
        # a key outside the layout templates (clips/<drive>/, runs/<job>/<id>/) names no drive or run
        (
            {
                "CLIP_ID": UUID,
                "CLIPS": "s3://b/clips/drive001/front/clip_0001.mp4 clips/drive002/",
                "SCENE_USDZ": "s3://b/runs/nurec/i-0abc/last.usdz",
            },
            {"drive_ids": [], "parents": [], "sources": ["physicalai-av"], "pii": "unredacted"},
        ),
        (
            {"CLIP_S3": "s3://b/" + L.clip_dir("own", DRIVE, 3) + "front_wide.mp4"},
            {"sources": ["own"], "drive_ids": [DRIVE], "clip_ids": [L.clip_id(DRIVE, 3)], "pii": "unredacted"},
        ),
        ({"SCENE_USDZ": "s3://b/" + L.run_prefix("nurec", RID) + "output/last.usdz"}, {"parents": ["nurec/" + RID]}),
        ({}, {"sources": [], "pii": "unredacted"}),
    ],
)
def test_the_register_reads_the_inputs_and_its_pii_class_fails_closed(params, want):
    inputs = rc.inputs_of(params, "nurec")
    got = {**inputs, "pii": rc.pii_of(inputs, params)}
    assert {k: got[k] for k in want} == want


def test_the_register_carries_pii_out_and_only_the_stages_that_lower_the_class_may_lower_it():
    """pii_out is the outputs' class (layout.PII_OUT). Only the anonymise run may lower it, and no stage raises it. A
    record without it breaks the rules."""
    own = {"INGEST_KEY": "validated/source=own/drive_id=" + DRIVE + "/cam.mp4.qc.json"}
    anon = dict(VALUES, stage="anonymise", job="anonymise", backend="batch", params=own)
    reg = rc.register_record(RID, **anon)
    assert (reg["pii"], reg["pii_out"]) == ("unredacted", "unredacted")
    reg = rc.register_record(RID, **anon, pii_out="redacted")
    assert (reg["pii"], reg["pii_out"], rc.status_new(reg)["pii_out"]) == ("unredacted", "redacted", "redacted")
    assert rc.register_record(RID, **anon, pii_out="unredacted")["pii_out"] == "unredacted"  # private_places
    with pytest.raises(ValueError, match="pii_out"):
        rc.register_record(RID, **anon, pii_out="none")
    with pytest.raises(ValueError, match="pii_out"):
        rc.register_record(RID, **VALUES, params=own, pii_out="redacted")  # nurec does not blur anything
    with pytest.raises(ValueError, match="pii_out"):
        rc.register_record(RID, **VALUES, params={"CLIP_ID": UUID}, pii_out="unredacted")  # no raise
    reg = rc.register_record(RID, **VALUES)
    without = {k: v for k, v in reg.items() if k != "pii_out"}
    assert rc.register_errors(without, L.register_key(RID)) == [
        "pii_out None: breaks its rule (scripts/run_catalog.py)"
    ]
    status = {k: v for k, v in rc.status_new(reg).items() if k != "pii_out"}
    assert "pii_out None: breaks its rule (scripts/run_catalog.py)" in rc.status_errors(
        status, L.status_key("nurec", RID)
    )


@pytest.mark.parametrize(
    "params,want",
    [
        ({"NCORE_S3": "s3://b/datasets/ncore/seq-A/run_1/"}, "ncore/seq-A@run_1"),
        ({"DATASET_S3": "s3://b/" + L.dataset_prefix("train", "own-set", 3)}, "train/own-set@v003"),
        ({"LABELS_S3": "s3://b/datasets/labels/set-a/"}, "labels/set-a"),
        # several folders give the path that they share
        ({"CLIPS": "s3://b/datasets/own/front/a.mp4 datasets/own/front/b.mp4"}, "own/front"),
        ({"CLIPS": "s3://b/datasets/own/front/a.mp4 datasets/own/rear/b.mp4"}, "own"),
        # a segment outside the key rule ends the path, so the start goes on
        ({"DATASET_S3": "s3://b/datasets/own/.x/scene/"}, "own"),
        ({"CLIP_ID": UUID, "HF_DATASET_REV": REV}, "physicalai-av@" + REV),
    ],
)
def test_a_dataset_input_is_the_records_dataset_with_its_revision(params, want):
    """For provenance and the erasure lookup of a dataset's runs. The class stays unredacted for any of them."""
    rec = rc.register_record(RID, **VALUES, params=params)
    assert rec["dataset"] == want and rec["pii"] == ("redacted" if "CLIP_ID" in params else "unredacted")


def test_two_claims_on_one_etag_one_wins_and_a_stale_attempt_is_fenced():
    store = FakeStore()
    reg = rc.register_record(RID, **VALUES)
    rc.create_status(store, reg)
    rc.create_status(store, reg)  # equal content: a retried allocation resumes
    snapshot = dict(store.objects)
    rc.claim(store, "nurec", RID, compute={"instance_id": "i-a"}, now=NOW)
    with pytest.raises(rc.LostClaim):
        rc.claim(Stale(store, snapshot), "nurec", RID, compute={"instance_id": "i-b"}, now=NOW)
    rec = record(store, L.status_key("nurec", RID))
    assert (rec["status"], rec["attempt"], rec["instance_id"]) == ("running", 1, "i-a")
    with pytest.raises(rc.LostClaim, match="names attempt 1, not 2"):
        rc.interrupt(store, "nurec", RID, attempt=2, now=NOW)
    with pytest.raises(rc.Refused, match="holds another status record"):
        rc.create_status(store, reg)
    # the operator cancels after stopping the backend, with no attempt. A final status takes no claim.
    assert rc.transition(store, "nurec", RID, "cancelled", reason="operator", now=NOW)[0]["status"] == "cancelled"
    with pytest.raises(rc.Refused, match="is cancelled"):
        rc.claim(store, "nurec", RID, compute={"instance_id": "i-c"}, now=NOW)


def test_a_reclaim_needs_the_previous_attempt_stopped_and_a_batch_retry_goes_by_job_attempt():
    store = started(instance_id="i-a")
    for check in (None, rc.stopped_check(ec2_state={"i-a": "shutting-down"}.get), rc.stopped_check()):
        with pytest.raises(rc.Refused, match="has not stopped"):
            rc.claim(store, "nurec", RID, compute={"instance_id": "i-b"}, previous_stopped=check, now=NOW)
    rec, _ = rc.claim(
        store,
        "nurec",
        RID,
        compute={"instance_id": "i-b"},
        now=NOW + 60,
        previous_stopped=rc.stopped_check(ec2_state={"i-a": "terminated"}.get),
    )
    assert (rec["attempt"], rec["instance_id"]) == (2, "i-b")
    assert [(a["attempt"], a["outcome"], a["instance_id"]) for a in rec["attempts"]] == [(1, "lost", "i-a")]
    rec, _ = rc.interrupt(store, "nurec", RID, attempt=2, exit_code=143, reason="spot", now=NOW + 120)
    assert rec["status"] == "interrupted" and [a["outcome"] for a in rec["attempts"]] == ["lost", "interrupted"]
    assert rc.claim(store, "nurec", RID, compute={"instance_id": "i-c"}, now=NOW + 180)[0]["attempt"] == 3
    # Batch's own retry: the same job and a later attempt
    store = started("sfn-batch", batch_job_id="j1", batch_attempt=1)
    for compute in ({"batch_job_id": "j1", "batch_attempt": 1}, {"batch_job_id": "j2", "batch_attempt": 2}):
        with pytest.raises(rc.Refused, match="has not stopped"):
            rc.claim(store, "nurec", RID, compute=compute, now=NOW)
    assert rc.claim(store, "nurec", RID, compute={"batch_job_id": "j1", "batch_attempt": 2}, now=NOW)[0]["attempt"] == 2
    # Step Functions and HyperPod: a final status of the execution or the job record
    assert rc.stopped_check(sfn_status=lambda arn: "ABORTED")({"sfn_execution": "arn:x"})
    assert not rc.stopped_check(sfn_status=lambda arn: "RUNNING")({"sfn_execution": "arn:x"})
    assert not rc.stopped_check(slurm_state=lambda rid, jid: None)({"slurm_job_id": "7", "run_id": RID})
    assert rc.stopped_check(slurm_state=lambda rid, jid: "PREEMPTED" if jid == "7" else None)(
        {"slurm_job_id": "7", "run_id": RID}
    )


def test_a_batch_attempt_claims_after_one_that_ended_before_its_claim_and_only_one_attempt_writes(monkeypatch):
    """Attempt 2 was reclaimed during its start, so the record still names attempt 1. Batch starts attempt 3 only after
    both stopped: to ask for "the last claimed attempt plus one" refused attempt 3, and every later one, for good."""
    job = lambda n: {"batch_job_id": "j1", "batch_attempt": n}  # noqa: E731
    store = started("sfn-batch", **job(1))
    rec, _ = rc.claim(store, "nurec", RID, compute=job(3), now=NOW)
    assert (rec["attempt"], rec["batch_attempt"], [a["outcome"] for a in rec["attempts"]]) == (2, 3, ["lost"])
    # an earlier attempt neither claims the run back nor writes its end
    for n in (1, 2, 3):
        with pytest.raises(rc.Refused, match="has not stopped"):
            rc.claim(store, "nurec", RID, compute=job(n), now=NOW)
    with pytest.raises(rc.LostClaim):
        rc.conclude(store, "nurec", RID, attempt=1, succeeded=True, now=NOW)
    # two claims that read the same record: the second write loses
    store, read = started("sfn-batch", **job(1)), rc.read_status

    def read_then_lose(*args):
        got = read(*args)
        monkeypatch.setattr(rc, "read_status", read)
        rc.claim(store, "nurec", RID, compute=job(2), now=NOW)
        return got

    monkeypatch.setattr(rc, "read_status", read_then_lose)
    with pytest.raises(rc.LostClaim):
        rc.claim(store, "nurec", RID, compute=job(3), now=NOW)
    assert record(store, L.status_key("nurec", RID))["batch_attempt"] == 2


def test_a_relaunch_claim_waits_while_ec2_shows_the_reclaimed_instance_shutting_down(capsys):
    """Only terminated counts as stopped. The claim tries again each poll up to its limit. Another state refuses at
    once."""

    def relaunch(*states):
        store, t, left = started(instance_id="i-a"), [0.0], list(states)

        def sleep(s):
            t[0] += s

        kw = dict(
            compute={"instance_id": "i-b"},
            ec2_state=lambda iid: left.pop(0) if len(left) > 1 else left[0],
            wait_s=600,
            poll_s=20,
            clock=lambda: t[0],
            sleep=sleep,
        )
        return store, t, kw

    store, t, kw = relaunch("shutting-down", "shutting-down", "terminated")
    rec, _ = rc.claim_waiting(store, "nurec", RID, **kw)
    assert (rec["attempt"], rec["instance_id"], t[0]) == (2, "i-b", 40)
    assert [(a["attempt"], a["outcome"], a["instance_id"]) for a in rec["attempts"]] == [(1, "lost", "i-a")]
    assert capsys.readouterr().err.count("i-a is shutting-down: claim again in 20 s") == 2
    store, t, kw = relaunch("shutting-down")
    with pytest.raises(rc.Refused, match="has not stopped.*i-a shutting-down after 600 s"):
        rc.claim_waiting(store, "nurec", RID, **kw)
    assert t[0] == 600 and record(store, L.status_key("nurec", RID))["attempt"] == 1
    store, t, kw = relaunch("running")
    with pytest.raises(rc.Refused, match="has not stopped"):
        rc.claim_waiting(store, "nurec", RID, **kw)
    assert t[0] == 0


def test_finish_writes_run_json_once_then_the_final_status_and_repair_completes_a_crash():
    store, runs = started(instance_id="i-a"), FakeStore()
    rj = {"run_id": RID, "status": "SUCCEEDED", "finished": rc.iso(MS + 60_000)}
    with pytest.raises(rc.LostClaim):
        rc.finish(store, runs, "nurec", RID, attempt=2, run_json=rj, verdict="pass", now=NOW)
    assert runs.puts == []
    rec, _ = rc.finish(store, runs, "nurec", RID, attempt=1, run_json=rj, verdict="pass", now=NOW)
    assert rec["status"] == "succeeded" and rec["verdict"] == "pass"
    assert list(runs.objects) == [L.run_prefix("nurec", RID) + "run.json"]
    with pytest.raises(rc.Refused, match="succeeded"):
        rc.claim(store, "nurec", RID, compute={"instance_id": "i-b"}, now=NOW)
    # a crash after run.json: readers take run.json as final
    store, runs = started(instance_id="i-a"), FakeStore()
    rj = dict(rj, status="FAILED")
    runs.put(rc.run_json_key("nurec", RID), json.dumps(rj).encode())
    status = record(store, L.status_key("nurec", RID))
    assert rc.view(status=status, run_json=rj, now=NOW)["status"] == "failed"
    rec = rc.repair(store, runs, "nurec", RID, now=NOW)
    assert (rec["status"], rec["ended_at"]) == ("failed", rj["finished"])
    assert rc.repair(store, runs, "nurec", RID, now=NOW) is None
    # no verdict for a run on PhysicalAI-AV data (its terms)
    store, runs = FakeStore(), FakeStore()
    rc.create_status(store, rc.register_record(RID, **VALUES, params={"CLIP_ID": UUID}))
    rc.claim(store, "nurec", RID, compute={"instance_id": "i-a"}, now=NOW)
    assert rc.finish(store, runs, "nurec", RID, attempt=1, run_json=rj, verdict="fail", now=NOW)[0]["verdict"] is None


def test_readers_work_out_lost_and_refuse_a_record_that_disagrees_with_its_key():
    reg = rc.register_record(RID, **VALUES)
    st = rc.status_new(reg)
    end = rc.parse_time(reg["deadline_at"])
    assert rc.view(reg, st, now=end - 1)["status"] == "allocated"
    assert rc.view(reg, st, now=end + 1)["status"] == "lost"
    assert rc.view(reg, dict(st, status="succeeded"), now=end + 1)["status"] == "succeeded"
    assert rc.view(reg, st, run_json={"run_id": RID, "status": "SUCCEEDED"}, now=end + 1)["status"] == "succeeded"
    # without a status record, never lost
    assert rc.view(reg, None, now=end + 1) == {
        "run_id": RID,
        "stage": "nurec",
        "status": "unknown",
        "basis": "register",
    }
    assert rc.view(reg, None, run_json={"run_id": RID, "status": "FAILED"}, now=end + 1)["status"] == "failed"
    # readers trust keys over records
    assert rc.register_errors(reg, L.register_key(RID)) == [] and rc.status_errors(st, L.status_key("nurec", RID)) == []
    assert rc.register_errors(reg, L.register_key(L.new_run_id(ms=MS, rnd=2)))
    assert rc.status_errors(st, L.status_key("transfer", RID))
    assert rc.register_errors(dict(reg, dt="2000-01-01"))
    # an older record's parent that is no ULID stays readable, since the erasure refuses a record that breaks the
    # rules. A parent without its stage does not.
    older = dict(st, parents=["nurec/pai-older-run_1"])
    assert rc.status_errors(older, L.status_key("nurec", RID)) == []
    assert rc.status_errors(dict(st, parents=["pai-older-run_1"]), L.status_key("nurec", RID))


def test_the_stores_send_conditional_writes_and_map_the_s3_errors():
    calls, answers = [], []

    def run(argv, **kw):
        calls.append(argv)
        code, out, err = answers.pop(0)
        if code == 0 and "get-object" in argv:
            with open(argv[-1], "wb") as f:
                f.write(b'{"a": 1}')
        return types.SimpleNamespace(args=argv, returncode=code, stdout=out, stderr=err)  # a CompletedProcess

    cli = rc.AwsCliStore("lake", "us-east-2", run=run)
    answers.append((0, '{"ETag": "\\"e2\\""}', ""))
    assert cli.put("catalog/x.json", b"{}", if_match='"e1"', tags={L.PII_TAG: "none"}, meta={L.RUN_META: RID}) == '"e2"'
    argv = calls[-1]
    assert argv[:7] == ["aws", "--region", "us-east-2", "--output", "json", "s3api", "put-object"]
    assert argv[argv.index("--if-match") + 1] == '"e1"' and "--if-none-match" not in argv
    assert argv[argv.index("--tagging") + 1] == "pai-pii=none"
    assert argv[argv.index("--metadata") + 1] == f"pai-run={RID}"
    for err, exc in (
        ("(PreconditionFailed) when calling the PutObject operation", rc.PreconditionFailed),
        ("(ConditionalRequestConflict) when calling the PutObject operation", rc.Conflict),
        ("(AccessDenied) when calling the PutObject operation", rc.AccessDenied),
        ("(NoSuchBucket) when calling the PutObject operation", rc.NoBucket),
    ):
        answers.append((254, "", "\nAn error occurred " + err + ": text\n"))
        with pytest.raises(exc):
            cli.put("k", b"{}", if_none_match=True)
    assert calls[-1][calls[-1].index("--if-none-match") + 1] == "*"
    answers.append((252, "", "\nUnknown options: --if-none-match, *\n"))  # AWS CLI v1: never an unconditional write
    with pytest.raises(rc.Unavailable, match="AWS CLI v2"):
        cli.put("k", b"{}", if_none_match=True)
    answers.append((0, '{"ETag": "\\"e3\\""}', ""))
    assert cli.get("k") == (b'{"a": 1}', '"e3"')
    answers.append((254, "", "An error occurred (NoSuchKey) when calling the GetObject operation: no key"))
    assert cli.get("k") is None
    with pytest.raises(rc.Unavailable):
        cli.server_time()
    # exists() of layout.find_run_folder(): a failed LIST raises, so a runner never takes the older form for a folder
    # that it could not read
    answers.extend(
        [
            (0, '{"Contents": [{"Key": "runs/nurec/r1/run.json"}]}', ""),
            (0, "{}", ""),
            (254, "", "An error occurred (AccessDenied) when calling the ListObjectsV2 operation: no"),
        ]
    )
    assert cli.exists("runs/nurec/r1/") and not cli.exists("runs/nurec/r2/")
    assert calls[-1][6:] == "list-objects-v2 --bucket lake --prefix runs/nurec/r2/ --max-items 1 --page-size 1".split()
    with pytest.raises(rc.AccessDenied):
        cli.exists("runs/nurec/r3/")
    # boto3: a 403 HeadBucket still gives the S3 time
    from botocore.exceptions import ClientError

    class Client:
        def head_bucket(self, **kw):
            date = email.utils.formatdate(NOW, usegmt=True)
            meta = {"HTTPStatusCode": 403, "HTTPHeaders": {"date": date}}
            raise ClientError({"Error": {"Code": "403"}, "ResponseMetadata": meta}, "HeadBucket")

        def put_object(self, **kw):
            self.kw = kw
            raise ClientError(
                {"Error": {"Code": "PreconditionFailed"}, "ResponseMetadata": {"HTTPStatusCode": 412}}, "PutObject"
            )

        def list_objects_v2(self, **kw):
            assert kw["MaxKeys"] == 1
            return {"KeyCount": int(kw["Prefix"].startswith("runs/stage="))}

    b3 = rc.Boto3Store("lake", "us-east-2", client=Client())
    assert b3.server_time() == NOW
    with pytest.raises(rc.PreconditionFailed):
        b3.put("k", b"{}", if_none_match=True, tags={L.PII_TAG: "none"})
    assert b3._c.kw["IfNoneMatch"] == "*" and b3._c.kw["Tagging"] == "pai-pii=none"
    assert L.find_run_folder("nurec", RID, "artifacts", b3.exists) == L.run_prefix("nurec", RID)


def test_host_store_takes_boto3_then_an_aws_cli_v2_with_if_match_and_refuses_v1(tmp_path, monkeypatch):
    """A host writes records only with conditional writes. The Batch shim installs $PAI_AWS_V2, and some DLAMIs keep an
    aws2 next to a v1 aws."""
    assert rc.boto3_if_match() and isinstance(rc.host_store("lake", "us-east-2"), rc.Boto3Store)
    monkeypatch.setattr(rc, "boto3_if_match", lambda: False)
    on_path, local = tmp_path / "bin", tmp_path / "local"
    on_path.mkdir()
    local.mkdir()
    monkeypatch.setenv("PATH", f"{on_path}:/usr/bin:/bin")
    monkeypatch.setattr(rc, "HOST_CLIS", ("aws", "aws2", str(local / "aws2")))  # not this computer's /usr/local/bin

    def cli(where, version, name="aws"):
        return write_exe(where, name, f'echo "aws-cli/{version} Python/3.12.6 Linux/6.8 exe/x86_64.ubuntu.22"\n')

    v2 = cli(tmp_path, "2.40.1")
    cli(on_path, "1.22.34")
    store = rc.host_store("lake", "us-east-2", env={"PAI_AWS_V2": str(v2)})
    assert isinstance(store, rc.AwsCliStore) and store._aws == str(v2) and store.bucket == "lake"
    with pytest.raises(rc.CatalogError, match=rf"no AWS CLI v2 2\.22\.5 or newer \(aws, aws2, {local}/aws2\)"):
        rc.host_store("lake", "us-east-2", env={})
    for where, name, want in ((local, "aws2", str(local / "aws2")), (on_path, "aws2", "aws2")):
        cli(where, "2.40.1", name)
        assert rc.host_store("lake", "us-east-2", env={})._aws == want
    (on_path / "aws2").unlink()
    (local / "aws2").unlink()
    cli(on_path, "2.22.4")  # --if-none-match only
    with pytest.raises(rc.CatalogError):
        rc.host_store("lake", "us-east-2", env={"PAI_AWS_V2": str(tmp_path / "missing")})
    cli(on_path, "2.22.5")
    assert rc.host_store("lake", "us-east-2", env={})._aws == "aws"
    monkeypatch.setattr(rc, "boto3_if_match", lambda: True)  # the client that the host names comes first
    assert rc.host_store("lake", "us-east-2", env={"PAI_AWS_V2": str(v2)})._aws == str(v2)


def test_the_runner_commands_claim_interrupt_and_finish_through_the_aws_cli(tmp_path, monkeypatch, capsys):
    """Without stages.py. finish writes run.json once into the run's own folder, then the final status. Every status
    write is an If-Match put-object."""
    env, s3, log = fake_aws_cli(tmp_path)
    aws = env["PATH"].split(":")[0] + "/aws"
    for k, v in {**env, "PAI_AWS_V2": aws, "AWS_REGION": "us-west-2"}.items():
        monkeypatch.setenv(k, v)
    for k in ("AWS_BATCH_JOB_ID", "SLURM_JOB_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(rc, "stages", lambda: pytest.fail("a runner command loads stages.py"))
    imds = {"instance-id": "i-a", "instance-type": "g6e.4xlarge"}
    monkeypatch.setattr(rc.Imds, "get", lambda self, path: imds.get(path))
    rc.create_status(rc.AwsCliStore("lake", "us-east-2", aws=aws), rc.register_record(RID, **VALUES))

    def status():
        return json.loads((s3 / "lake" / L.status_key("nurec", RID)).read_text())

    cat = ["--stage", "nurec", "--run-id", RID, "--bucket", "lake", "--lake-region", "us-east-2"]
    assert rc.main(["claim", *cat, "--run-bucket", "art"]) == 0 and capsys.readouterr().out == "1\n"
    put = [ln for ln in log.read_text().splitlines() if "put-object" in ln][-1]
    assert "--region us-east-2" in put and "--if-match" in put and "--tagging pai-pii=none" in put, put
    assert (status()["status"], status()["instance_id"], status()["instance_type"]) == ("running", "i-a", "g6e.4xlarge")
    imds["instance-id"] = "i-b"
    (s3 / "_ec2").mkdir()
    (s3 / "_ec2/i-a").write_text("shutting-down")
    monkeypatch.setattr(rc, "CLAIM_WAIT_S", 0)  # the test above covers the wait
    assert rc.main(["claim", *cat]) == 1
    err = capsys.readouterr().err  # claim_waiting's refusal, not claim()'s
    assert "has not stopped" in err and "EC2 still shows i-a shutting-down" in err, err
    (s3 / "_ec2/i-a").write_text("terminated")
    assert rc.main(["claim", *cat]) == 0 and capsys.readouterr().out == "2\n"
    assert [(a["attempt"], a["outcome"], a["instance_id"]) for a in status()["attempts"]] == [(1, "lost", "i-a")]
    # no stop from outside: the caller finishes (exit 4)
    assert rc.main(["interrupt", *cat, "--attempt", "2", "--exit-code", "1"]) == 4
    imds["spot/instance-action"] = '{"action": "terminate", "time": "2027-01-15T08:22:00Z"}'
    assert rc.main(["interrupt", *cat, "--attempt", "2", "--exit-code", "143"]) == 0
    assert "spot interruption notice: terminate" in capsys.readouterr().out and status()["status"] == "interrupted"
    del imds["spot/instance-action"]
    imds["instance-id"] = "i-c"
    assert rc.main(["claim", *cat]) == 0 and capsys.readouterr().out == "3\n"
    rj = tmp_path / "run.json"
    rj.write_text(json.dumps({"run_id": RID, "status": "SUCCEEDED"}))
    uri = f"s3://art/{L.run_prefix('nurec', RID)}"
    fin = ["finish", *cat, "--exit-code", "0", "--run-json", str(rj), "--run-uri", uri]
    assert rc.main([*fin, "--attempt", "3"]) == 0 and status()["status"] == "succeeded"
    assert (s3 / "art" / (L.run_prefix("nurec", RID) + "run.json")).read_bytes() == rj.read_bytes()
    put = [ln for ln in log.read_text().splitlines() if "put-object" in ln and "run.json" in ln]
    assert len(put) == 1 and "--if-none-match *" in put[0] and f"--metadata pai-run={RID}" in put[0], put
    assert rc.main([*fin, "--attempt", "3"]) == 1  # a final status takes no second end
    rj.write_text(json.dumps({"run_id": RID, "status": "FAILED"}))
    capsys.readouterr()
    assert rc.main(fin) == 1 and "another run.json" in capsys.readouterr().err  # without a claim: never over it
    other = L.new_run_id(ms=MS, rnd=2)
    assert rc.main([*fin[:-1], f"s3://art/runs/nurec/{other}/"]) == 1  # the folder of another run
    # the HyperPod job record proves that a SLURM job stopped
    assert rc.compute_ids({"AWS_BATCH_JOB_ID": "j1", "AWS_BATCH_JOB_ATTEMPT": "2"}, rc.Imds({})) == {
        "batch_job_id": "j1",
        "batch_attempt": 2,
        "instance_type": "g6e.4xlarge",
    }
    assert rc.compute_ids({"SLURM_JOB_ID": "7"}, rc.Imds({}))["slurm_job_id"] == "7"
    (s3 / "art/state/hyperpod/jobs").mkdir(parents=True)
    (s3 / f"art/state/hyperpod/jobs/{RID}.json").write_text(
        json.dumps({"run_id": RID, "slurm_job_id": "7", "state": "COMPLETED"})
    )
    reads = rc.HostReads("us-west-2", "art", aws=aws)
    assert reads.slurm_state(RID, "7") == "COMPLETED" and reads.slurm_state(RID, "8") is None


def test_a_pipeline_record_is_created_once_summarised_once_and_read_only_under_its_own_key():
    pid, kids = L.new_run_id(ms=MS, rnd=7), [L.new_run_id(ms=MS, rnd=r) for r in (8, 9)]
    steps = [
        {"step": "nurec", "stage": "nurec", "run_id": kids[0]},
        {"step": "alpasim", "stage": "alpasim", "run_id": kids[1]},
    ]
    plan = dict(kind="loop", steps=steps, launcher="bin/pipeline-run.sh", command="pipeline run", region="us-west-2")
    store, key = FakeStore(), L.pipeline_key(pid)
    rec = rc.pipeline_record(pid, **plan)
    assert rc.create_pipeline(store, rec) == rec and rc.create_pipeline(store, rec) == rec  # a retried start
    assert list(store.objects) == [key] and store.objects[key][2] == {L.PII_TAG: rc.RECORD_PII}
    assert record(store, key)["steps"][0] == {"step": "nurec", "iteration": None, "stage": "nurec", "run_id": kids[0]}
    with pytest.raises(rc.Refused, match="another pipeline record"):
        rc.create_pipeline(store, rc.pipeline_record(pid, **dict(plan, label="other")))
    # a step twice, an older run ID or an unknown kind
    for bad in (dict(steps=steps + steps[:1]), dict(steps=[dict(steps[0], run_id="i-0abc")]), dict(kind="x")):
        with pytest.raises(rc.BadRecord):
            rc.pipeline_record(pid, **dict(plan, **bad))
    # the summary names every run once. The same summary again counts as done.
    end, runs = rc.iso(MS + 3_600_000), {kids[0]: "succeeded", kids[1]: "failed"}
    with pytest.raises(rc.BadRecord, match="summary"):
        rc.add_summary(store, pid, status="failed", runs={kids[0]: "succeeded"}, ended_at=end)
    got, _ = rc.add_summary(store, pid, status="failed", runs=runs, ended_at=end)
    assert record(store, key)["summary"] == got["summary"] == {"status": "failed", "ended_at": end, "runs": runs}
    assert rc.add_summary(store, pid, status="failed", runs=runs, ended_at=end)[0] == got
    with pytest.raises(rc.Refused, match="summarised once"):
        rc.add_summary(store, pid, status="succeeded", runs=dict(runs, **{kids[1]: "succeeded"}), ended_at=end)
    # readers trust keys over records
    other = L.pipeline_key(L.new_run_id(ms=MS, rnd=10))
    assert rc.pipeline_errors(got, key) == [] and rc.pipeline_errors(got, other)
    assert rc.pipeline_errors(got, L.register_key(pid))
    store.objects[other] = store.objects[key]
    with pytest.raises(rc.BadRecord, match="not its key"):
        rc.read_pipeline(store, L.parse_key("datalake", other)["pipeline_id"])


def _wait(job, backend):
    return rc.run_wait_min(stages, job, backend)


# as bin/pipeline-run.sh calls it, with the loop's input on stdin
PIPELINE = [
    *"pipeline --kind loop --bucket lake --lake-region us-east-2 --region us-west-2".split(),
    *["--launcher", "bin/pipeline-run.sh", "--command", "pipeline run"],
]


def test_a_pipeline_allocates_its_id_then_each_run_with_its_records_then_the_pipeline_record(monkeypatch, capsys):
    """A refused write stops the start and leaves the rest unwritten."""
    store = FakeStore(server_time=time.time())
    monkeypatch.setattr(rc, "_code", lambda: (None, None))
    monkeypatch.setattr(rc, "Boto3Store", lambda bucket, region: store)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"clip_id": UUID, "driver": "vavam"})))
    argv = [*PIPELINE, "--label", "bench-a"]
    assert rc.main(argv) == 0
    pid, line = capsys.readouterr().out.strip().split("\n")
    inp = json.loads(line)
    nurec, sim = inp["run_ids"]["nurec"], inp["run_ids"]["alpasim"]
    assert L.run_id_ms(pid) <= L.run_id_ms(nurec) <= L.run_id_ms(sim)  # allocated in this order
    assert (inp["label"], inp["clip_id"]) == ("bench-a", UUID)
    assert store.puts == [
        L.register_key(nurec),
        L.status_key("nurec", nurec),
        L.register_key(sim),
        L.status_key("alpasim", sim),
        L.pipeline_key(pid),
    ]
    reg = record(store, L.register_key(sim))
    assert reg["pipeline"] == {"pipeline_id": pid, "step": "alpasim", "iteration": None}
    assert (reg["parents"], reg["label"], reg["allocator"]["backend"]) == ([f"nurec/{nurec}"], "bench-a", "sfn-batch")
    assert record(store, L.status_key("nurec", nurec))["pipeline"]["pipeline_id"] == pid
    rec = record(store, L.pipeline_key(pid))
    assert [(s["step"], s["stage"], s["run_id"]) for s in rec["steps"]] == [
        ("nurec", "nurec", nurec),
        ("alpasim", "alpasim", sim),
    ]
    # every child's deadline covers the whole pipeline
    assert round(rc.parse_time(reg["deadline_at"]) * 1000) - L.run_id_ms(sim) == 60_000 * (
        _wait("nurec", "sfn-batch") + _wait("alpasim", "sfn-batch")
    )
    # a store that refuses: no record is tried past the refusal
    denied = FakeStore(server_time=time.time(), deny=rc.AccessDenied("AccessDenied"))
    with pytest.raises(rc.Refused, match="register is required"):
        rc.allocate_pipeline(
            denied,
            "transfer",
            {"jobs": [{"clips": "s3://b/clips/d/a.mp4"}] * 2},
            pipeline_id=pid,
            ids={0: nurec, 1: sim},
            region="us-west-2",
            launcher="bin/pipeline-run.sh",
            command="pipeline run",
            wait_of=_wait,
            max_skew_s=60,
        )
    assert denied.puts == [L.register_key(nurec)]
    argv_denied = argv[:4] + ["denied"] + argv[5:] + ["--require-register"]
    monkeypatch.setattr(rc, "Boto3Store", lambda bucket, region: denied if bucket == "denied" else store)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"clip_id": UUID})))
    assert rc.main(argv_denied) == 1 and "register is required" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", io.StringIO(line))
    assert rc.main(argv) == 1 and "has run IDs already" in capsys.readouterr().err


def test_cancel_unstarted_closes_the_allocated_steps_of_a_pipeline_that_did_not_start(monkeypatch, capsys):
    """After a failed StartExecution. A step that an attempt claimed in the meantime keeps its status."""
    store = FakeStore(server_time=time.time())
    monkeypatch.setattr(rc, "_code", lambda: (None, None))
    monkeypatch.setattr(rc, "Boto3Store", lambda bucket, region: store)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"clip_id": UUID})))
    assert rc.main(PIPELINE) == 0
    pid, line = capsys.readouterr().out.strip().split("\n")
    nurec, sim = json.loads(line)["run_ids"]["nurec"], json.loads(line)["run_ids"]["alpasim"]
    rc.claim(store, "nurec", nurec, compute={"instance_id": "i-0abc1234"})
    argv = [
        *f"cancel-unstarted --bucket lake --lake-region us-east-2 --pipeline-id {pid}".split(),
        "--reason",
        "never started: StartExecution failed",
    ]
    assert rc.main(argv) == 0 and capsys.readouterr().out == f"alpasim/{sim} cancelled (it never started)\n"
    assert [record(store, L.status_key(s, r))["status"] for s, r in (("nurec", nurec), ("alpasim", sim))] == [
        "running",
        "cancelled",
    ]
    assert record(store, L.status_key("alpasim", sim))["reason"] == "never started: StartExecution failed"
    assert rc.main(argv) == 0 and capsys.readouterr().out == ""  # a final record stays as it is


def test_derived_ids_are_stable_and_the_readers_find_the_children_of_either_start():
    """A console start has no IDs, so the runner Lambda derives them from the execution's start and ARN.
    pipeline-run.sh names them in its input and its name."""
    arn = "arn:aws:states:us-west-2:123456789012:execution:pai-auto-improve-loop:console-1"
    inp = {"nurec_run": "n0", "nurec_backend": "batch"}
    pid, ids = rc.derived_ids("improve-loop", inp, arn, MS)
    assert (pid, ids) == rc.derived_ids("improve-loop", inp, arn, MS) and set(ids) == {
        "alpasim_base",
        "alpagym",
        "alpasim_trained",
    }
    assert rc.derived_ids("improve-loop", inp, arn.replace("console-1", "console-2"), MS) != (pid, ids)
    assert all(L.run_id_ms(r) == MS for r in (pid, *ids.values()))
    got = rc.execution_children("improve-loop", "console-1", arn, MS, inp)
    # a name not of the form <kind>-<pipeline ID> is a start without IDs
    assert rc.execution_children("improve-loop", "pai-loop-20261010T101010Z-abcdef", arn, MS, inp) == got
    assert got == (
        pid,
        [
            {"step": s, "iteration": None, "stage": st, "run_id": ids[k]}
            for k, s, st in (
                ("alpasim_base", "alpasim-base", "alpasim"),
                ("alpagym", "alpagym", "alpagym"),
                ("alpasim_trained", "alpasim-trained", "alpasim"),
            )
        ],
    )
    given = rc.with_run_ids("improve-loop", inp, {k: L.new_run_id(ms=MS, rnd=n) for n, k in enumerate(ids)})
    name = rc.execution_name("improve-loop", RID)
    assert rc.execution_children("improve-loop", name, arn, None, given)[0] == RID  # no start needed
    assert [r["run_id"] for r in rc.execution_children("improve-loop", name, arn, None, given)[1]] == list(
        given["run_ids"].values()
    )
    for bad in ({**given, "run_ids": {"alpagym": RID}}, {**given, "run_ids": dict.fromkeys(ids, RID)}):
        with pytest.raises(ValueError, match="one lower-case ULID for each"):
            rc.run_ids_of("improve-loop", bad)
    # a stage execution: the input's ULID, else derived when the run ID is its own name
    assert rc.stage_run_id(RID, "x", arn, MS, "nurec") == RID
    assert rc.stage_run_id("my-run", "my-run", arn, MS, "nurec") == rc.stage_run_id(None, "my-run", arn, MS, "nurec")
    with pytest.raises(ValueError):
        rc.stage_run_id("other", "my-run", arn, MS, "nurec")


def test_children_of_a_console_start_take_its_start_from_a_computer_in_another_time_zone(capsys, tmp_path):
    """The AWS CLI prints startDate with the computer's time zone offset."""
    arn = "arn:aws:states:us-west-2:123456789012:execution:pai-auto-improve-loop:console-1"
    inp = {"nurec_run": "n0", "nurec_backend": "batch"}
    pid, _ = rc.derived_ids("improve-loop", inp, arn, MS)
    local = "2027-01-15T09:00:00.000000+01:00"  # MS, 08:00 UTC
    assert rc.aws_time(local) * 1000 == MS
    d = tmp_path / "describe.json"
    d.write_text(json.dumps({"name": "console-1", "executionArn": arn, "startDate": local, "input": json.dumps(inp)}))
    assert rc.main(["children", "--kind", "improve-loop", "--describe", str(d)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == pid


def test_the_summary_command_writes_each_runs_status_once_and_creates_the_fan_out_record(monkeypatch, capsys, tmp_path):
    """Each status comes from run.json, else the status record, else unknown. --create is for bin/transfer-fanout.sh,
    whose runs named the pipeline."""
    store = FakeStore(server_time=time.time())
    monkeypatch.setattr(rc, "_code", lambda: (None, None))
    monkeypatch.setattr(rc, "Boto3Store", lambda bucket, region: store)
    pid, a, b = L.new_run_id(ms=MS, rnd=7), L.new_run_id(ms=MS, rnd=8), L.new_run_id(ms=MS, rnd=9)
    rj = tmp_path / "run.json"
    rj.write_text(json.dumps({"run_id": a, "status": "SUCCEEDED"}))
    argv = [
        *f"pipeline-summary --bucket lake --lake-region us-east-2 --pipeline-id {pid} --status failed".split(),
        *["--ended-at", rc.iso(MS + 60_000), "--run-json", f"{a}={rj}"],
    ]
    create = [
        *"--create --kind transfer-fanout --region us-west-2 --launcher bin/transfer-fanout.sh".split(),
        "--command",
        "launch transfer",
        *f"--step transfer:0:transfer:{a} --step transfer:1:transfer:{b}".split(),
    ]
    assert rc.main(argv + create) == 0
    assert json.loads(capsys.readouterr().out)["runs"] == {a: "succeeded", b: "unknown"}
    rec = record(store, L.pipeline_key(pid))
    assert rec["kind"] == "transfer-fanout" and [s["iteration"] for s in rec["steps"]] == [0, 1]
    assert rc.main(argv) == 0, "the same summary again counts as done"
    assert rc.main(argv[:-4] + ["--status", "SUCCEEDED", "--ended-at", rc.iso(MS + 60_000)]) == 1
    assert "summarised once" in capsys.readouterr().err


def test_the_command_allocates_with_the_stage_table_and_new_reads_nothing(monkeypatch, capsys):
    stores = []

    def lake(bucket, region, deny=None, skew=0):
        stores.append((bucket, region, FakeStore(server_time=time.time() - skew, deny=deny)))
        return stores[-1][2]

    monkeypatch.setattr(rc, "_code", lambda: ("b" * 40, False))
    monkeypatch.setattr(rc, "Boto3Store", lake)
    argv = [
        *"allocate --bucket lake --lake-region us-east-2 --region us-west-2 --job transfer-mv".split(),
        *["--launcher", "bin/run-gpu.sh", "--command", "launch transfer-mv", "--backend", "ec2"],
        *f"--param CLIP_ID={UUID} --label bench/a".split(),
    ]
    assert rc.main(argv) == 0
    rid = capsys.readouterr().out.strip()
    bucket, region, store = stores[-1]
    rec = record(store, L.register_key(rid))
    assert (bucket, region, rec["stage"], rec["job"], rec["region"], rec["allocator"]["code_sha"]) == (
        "lake",
        "us-east-2",
        "transfer",
        "transfer-mv",
        "us-west-2",
        "b" * 40,
    )
    # deadline_at covers every attempt: a Spot relaunch or a Batch retry
    minutes = (rc.parse_time(rec["deadline_at"]) - rc.parse_time(rec["allocated_at"])) / 60
    assert minutes == stages.max_wait_min("transfer-mv") * (1 + stages.SPOT_RELAUNCHES)
    monkeypatch.setattr(rc, "Boto3Store", lambda b, r: lake(b, r, deny=rc.AccessDenied("AccessDenied")))
    assert rc.main(argv) == 0
    out = capsys.readouterr()
    assert L.RUN_ID_RE.fullmatch(out.out.strip()) and out.err.startswith("WARNING: the run starts without a register")
    assert rc.main(argv + ["--require-register"]) == 1 and "ERROR:" in capsys.readouterr().err
    monkeypatch.setattr(rc, "Boto3Store", lambda b, r: lake(b, r, skew=3600))
    assert rc.main(["clock", "--bucket", "lake", "--region", "us-east-2"]) == 1
    assert capsys.readouterr().out.startswith("FAIL\t")
    stores.clear()
    assert rc.main(["new"]) == 0 and L.RUN_ID_RE.fullmatch(capsys.readouterr().out.strip()) and stores == []


def test_allocate_takes_the_launch_variables_from_the_environment_and_keeps_only_what_the_register_reads(
    monkeypatch, capsys
):
    """A --param wins. Free text and the other values change neither the inputs nor the class, so they cannot refuse
    a start."""
    store = FakeStore(server_time=time.time())
    monkeypatch.setattr(rc, "_code", lambda: (None, None))
    monkeypatch.setattr(rc, "Boto3Store", lambda bucket, region: store)
    clip = {d: f"s3://b/{L.clip_dir('own', d, n)}front.mp4" for n, d in enumerate(("drive001", "drive002", "drive009"))}
    monkeypatch.setenv("CLIPS", clip["drive009"])
    monkeypatch.setenv("CLIP_ID", UUID)
    monkeypatch.setenv("PROMPT_TEXT", "line one\nline two")
    argv = [
        *"allocate --bucket lake --lake-region us-east-2 --region us-west-2 --job transfer".split(),
        *["--launcher", "bin/run-gpu.sh", "--command", "launch transfer", "--backend", "ec2", "--params-from-env"],
        *["--param", f"CLIPS={clip['drive001']}\n{clip['drive002']}"],
    ]
    assert rc.main(argv) == 0
    rec = record(store, L.register_key(capsys.readouterr().out.strip()))
    clip_ids = sorted([UUID, L.clip_id("drive001", 0), L.clip_id("drive002", 1)])
    assert (rec["drive_ids"], rec["clip_ids"], rec["pii"]) == (["drive001", "drive002"], clip_ids, "unredacted")
    assert rc.launch_params(
        {"PROMPT_TEXT": "a\x1bb", "PRESET": "snow", "NEGATIVE_PROMPT_S3": "s3://b/datasets/n.txt", "CLIP_ID": " "}
    ) == {"NEGATIVE_PROMPT_S3": "s3://b/datasets/n.txt"}


def test_the_input_table_covers_every_run_reference_and_the_file_loads_by_path_on_python_3_8():
    for key, kind in stages.LOOKUP.items():
        assert key in rc.INPUT_KEYS, key
        if kind.startswith("run:"):
            assert rc.INPUT_KEYS[key] == "run:" + stages.runs_dir(kind[4:]), key
        elif kind == "run":
            assert rc.INPUT_KEYS[key] == "run", key
    refs = {
        k for k, rule in stages.FORMATS.items() if rule == stages._RUN_REF or k.endswith("_RUN") or k == "RESUME_FROM"
    }
    assert refs <= set(rc.INPUT_KEYS) and {v.partition(":")[2] for v in rc.INPUT_KEYS.values()} - {""} <= set(
        L.RUN_DIRS["artifacts"]
    )
    assert rc.LABEL_RE.pattern == cost_tags.VALUE_RE.pattern
    assert {"redacted", "unredacted", rc.RECORD_PII} <= set(L.PII_CLASSES)
    tree = ast.parse((ROOT / "scripts/run_catalog.py").read_text(), feature_version=(3, 8))
    top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert top <= set(sys.stdlib_module_names) | {"__future__"}, top  # boto3 only inside Boto3Store and boto3_if_match


def test_records_are_one_line_each():
    """Athena's JSON SerDe reads one record per line."""
    pid, kid = L.new_run_id(ms=MS, rnd=7), L.new_run_id(ms=MS, rnd=8)
    store = FakeStore(server_time=NOW)
    args = dict(VALUES, params={"CLIP_ID": UUID}, max_skew_s=60, clock=lambda: NOW)
    got = rc.allocate(store, **args, new_id=ids(1))
    rc.create_pipeline(
        store,
        rc.pipeline_record(
            pid,
            kind="loop",
            launcher="bin/pipeline-run.sh",
            command="pipeline run",
            region="us-west-2",
            steps=[{"step": "nurec", "stage": "nurec", "run_id": kid}],
        ),
    )
    for body, *_ in store.objects.values():
        assert body.endswith(b"\n") and body.count(b"\n") == 1
    assert rc.allocate(store, **args, new_id=ids(1)) == got and len(store.objects) == 3 and store.n == 3
    rc.claim(store, "nurec", RID, compute={}, now=NOW)
    body = store.objects[L.status_key("nurec", RID)][0]
    assert body.count(b"\n") == 1 and record(store, L.status_key("nurec", RID))["status"] == "running"


class VersionedRuns(FakeStore):
    """A versioned run bucket. A delete marker is not listed as a version."""

    def __init__(self, keys, fail=()):
        super().__init__()
        self.versions_of, self.tags, self.fail = {k: ["v1", "v2"] for k in keys}, {}, set(fail)

    def versions(self, prefix):
        for key, vs in self.versions_of.items():
            if key.startswith(prefix):
                yield from ((key, v) for v in vs)

    def tag_version(self, key, version_id, tags):
        if key in self.fail:
            raise rc.Unavailable("denied")
        self.tags[(key, version_id)] = tags


def test_tag_run_tags_every_version_under_the_folder_and_the_status_gets_tagged_once_final():
    folder = L.run_prefix("nurec", RID)
    runs = VersionedRuns([folder + "run.json", folder + "output/a.usdz", "runs/stage=other/x"])
    assert rc.tag_run(runs, [folder], "unredacted") == (4, True)
    assert all(t == {"pai-pii": "unredacted"} for t in runs.tags.values())
    assert not any(k.startswith("runs/stage=other") for k, _ in runs.tags)
    with pytest.raises(ValueError):
        rc.tag_run(runs, [folder], "secret")
    # a failed tag raises nothing
    bad = VersionedRuns([folder + "a", folder + "b"], fail=[folder + "b"])
    assert rc.tag_run(bad, [folder], "none") == (2, False)
    ticks = iter(range(100))
    assert rc.tag_run(VersionedRuns([folder + "a"]), [folder], "none", seconds=0, clock=lambda: next(ticks))[1] is False
    # tagged=true only on a final status record
    store = started(instance_id="i-a")
    rc.mark_tagged(store, "nurec", RID, now=NOW)
    assert record(store, L.status_key("nurec", RID))["tagged"] is False
    rj = {"run_id": RID, "status": "SUCCEEDED", "finished": rc.iso(MS + 60_000)}
    rc.finish(store, FakeStore(), "nurec", RID, attempt=1, run_json=rj, now=NOW)
    rc.mark_tagged(store, "nurec", RID, now=NOW)
    done = record(store, L.status_key("nurec", RID))
    assert done["tagged"] is True and done["status"] == "succeeded"
    assert rc.status_errors(done, L.status_key("nurec", RID)) == []


def test_boto3_store_lists_the_versions_page_by_page_and_tags_each_one_whole():
    class Client:
        def __init__(self):
            self.calls = []

        def list_object_versions(self, **kw):
            self.calls.append(kw)
            if "KeyMarker" not in kw:
                return {
                    "Versions": [{"Key": "p/a", "VersionId": "1"}],
                    "DeleteMarkers": [{"Key": "p/a"}],
                    "IsTruncated": True,
                    "NextKeyMarker": "p/a",
                    "NextVersionIdMarker": "1",
                }
            return {"Versions": [{"Key": "p/b", "VersionId": "2"}], "IsTruncated": False}

        def put_object_tagging(self, **kw):
            self.calls.append(kw)

    c = Client()
    store = rc.Boto3Store("b", "us-east-1", client=c)
    assert list(store.versions("p/")) == [("p/a", "1"), ("p/b", "2")]
    store.tag_version("p/a", "1", {"pai-pii": "none"})
    assert (
        c.calls[-1]["Tagging"] == {"TagSet": [{"Key": "pai-pii", "Value": "none"}]} and c.calls[-1]["VersionId"] == "1"
    )
