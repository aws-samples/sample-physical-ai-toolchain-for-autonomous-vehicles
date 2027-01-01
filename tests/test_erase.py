"""scripts/erase.py and bin/data_erase.py (`pai data erase DRIVE`) on in-memory versioned buckets. Offline."""

import json

import pytest
from test_run_catalog import MS, NOW, VALUES
from test_run_stop import Clients

from helpers import ROOT, load_module
from stacks import layout as L

er = load_module("erase", ROOT / "scripts/erase.py")
de = load_module("data_erase", ROOT / "bin/data_erase.py")
rc = er.RC  # the run catalogue of erase.py and its run_stop.py: the errors of the in-memory buckets
de.ER, de.RC, de.L = er, rc, rc.L  # the launcher on the same modules

DRIVE, SRC = "lab03", "own"
BASE = f"source={SRC}/drive_id={DRIVE}/"
OTHER = f"source={SRC}/drive_id=lab04/"


class Bucket:
    """One versioned bucket: every put adds a version; a delete marker is a version of kind 'd'."""

    def __init__(self):
        self.v, self.opened, self.n, self.on_put, self.on_delete = {}, [], 0, None, None

    def _cur(self, key):
        vs = self.v.get(key)
        return vs[-1] if vs and not vs[-1]["d"] else None

    def add(self, key, body=b"x", versions=1, marker=False):
        for _ in range(versions):
            self.n += 1
            self.v.setdefault(key, []).append({"id": f"v{self.n}", "d": False, "body": body, "etag": f'"e{self.n}"'})
        if marker:
            self.n += 1
            self.v[key].append({"id": f"v{self.n}", "d": True})

    def get(self, key, limit=rc.RECORD_MAX_BYTES):
        """(body, etag), at most limit + 1 bytes of the body, as run_catalog.py reads it."""
        c = self._cur(key)
        return None if c is None else (c["body"][: limit + 1], c["etag"])

    def put(self, key, body, *, if_none_match=False, if_match=None, tags=None, meta=None):
        if self.on_put:
            self.on_put(key, body)
        cur = self._cur(key)
        if (if_none_match and cur) or (if_match is not None and (cur is None or cur["etag"] != if_match)):
            raise rc.PreconditionFailed(key)
        self.add(key, body)
        return self.v[key][-1]["etag"]

    def keys(self, prefix, limit=1000):
        return [k for k in sorted(self.v) if k.startswith(prefix) and self._cur(k)][:limit]

    def folders(self, prefix):
        rest = [k[len(prefix) :] for k in self.keys(prefix, len(self.v))]
        return sorted({prefix + r.split("/", 1)[0] + "/" for r in rest if "/" in r})

    def all_versions(self, prefix, exact=False):
        for k in sorted(self.v):
            if k.startswith(prefix) and (not exact or k == prefix):
                last = len(self.v[k]) - 1
                for i, x in enumerate(list(self.v[k])):
                    yield k, x["id"], "d" if x["d"] else "v", i == last

    def delete_versions(self, pairs):
        for k, vid in pairs:
            self.v[k] = [x for x in self.v[k] if x["id"] != vid]
            if not self.v[k]:
                del self.v[k]
        if self.on_delete:
            self.on_delete()

    def uploads(self, prefix, exact=False):
        yield from [u for u in list(self.opened) if u[0].startswith(prefix) and (not exact or u[0] == prefix)]

    def abort(self, key, upload_id):
        self.opened.remove((key, upload_id))

    def count(self, prefix=""):
        return sum(1 for _ in self.all_versions(prefix)) + sum(1 for _ in self.uploads(prefix))


def make_run(lake, stage, n, status=None, **over):
    rid = L.new_run_id(ms=MS + n * 1000, rnd=n)
    reg = rc.register_record(rid, **{**VALUES, "stage": stage, "job": stage})
    reg = {**reg, **{k: v for k, v in over.items() if k in ("drive_ids", "parents", "dataset")}}
    rc._put(lake, L.register_key(rid), reg, if_none_match=True)
    rc.create_status(lake, reg)
    if status == "running":
        rc.claim(lake, stage, rid, compute={"instance_id": f"i-{n}"}, now=NOW)
    elif status == "cancelled":
        rc.transition(lake, stage, rid, "cancelled")
    return rid


@pytest.fixture
def world():
    b = {"restricted": Bucket(), "datalake": Bucket(), "artifacts": Bucket()}
    rs, lk, ar = b["restricted"], b["datalake"], b["artifacts"]
    rs.add(f"raw/{BASE}a.mcap", versions=2)
    rs.add(f"raw/{BASE}upload.json")
    rs.add(f"private/drives/{DRIVE}.json")
    rs.add(f"raw/{OTHER}b.mcap")
    lk.add(
        L.drive_key(DRIVE),
        json.dumps({"drive_id": DRIVE, "source": SRC, "status": "active", "vehicle_id": "van"}).encode(),
        versions=2,
    )
    lk.add(f"anonymised/{BASE}a.mp4", marker=True)
    lk.add(f"anonymised/{OTHER}b.mp4")
    lk.opened.append((f"anonymised/{BASE}big.mp4", "u1"))
    ar.add(f"clips/{BASE}window=4s/clip=000001/cam.mp4")  # the replica of clips/
    first = make_run(lk, "extract", 1, "cancelled", drive_ids=[DRIVE])
    child = make_run(lk, "nurec", 2, "running", parents=[f"extract/{first}"])
    stranger = make_run(lk, "nurec", 3, "running", drive_ids=["lab04"])
    rs.add(L.run_prefix("extract", first, "restricted") + "run.json")
    ar.add(L.run_prefix("nurec", child, "artifacts") + "run.json", versions=2)
    ar.add(L.checkpoint_prefix("nurec", child) + "step=0000000001/w.pt")
    ar.add(L.run_prefix("nurec", stranger, "artifacts") + "run.json")
    ar.add("state/reuse/stage=nurec/name=a/" + "a" * 64 + ".json", json.dumps({"run_id": child}).encode())
    ar.add("state/reuse/stage=nurec/name=b/" + "b" * 64 + ".json", json.dumps({"run_id": stranger}).encode())
    b["ids"] = (first, child, stranger)
    return b


def erasure(b, now=None):
    clock = now if now is not None else [NOW + 100]
    clients = Clients()
    return (
        er.Erasure(
            DRIVE,
            {k: v for k, v in b.items() if k != "ids"},
            clients,
            sleep=lambda s: clock.__setitem__(0, clock[0] + s),
            clock=lambda: clock[0],
            say=lambda *a: None,
        ),
        clients,
        clock,
    )


def drive_left(b):
    keep = L.drive_key(DRIVE)
    return {
        w: sorted(
            {
                k
                for k, *_ in b[w].all_versions("")
                if k != keep
                and not k.startswith("catalog/erasures/")
                and (DRIVE in k or "run_id=" in k or k.startswith("catalog/status/"))
            }
        )
        for w in ("restricted", "datalake", "artifacts")
    }


def test_the_plan_counts_every_version_and_names_the_active_work(world):
    first, child, stranger = world["ids"]
    plan = erasure(world)[0].plan()
    # 3 versions of the drive's objects (a.mcap twice), run.json and the private record
    assert plan["stores"]["restricted"] == {"objects": 5, "markers": 0}
    assert plan["stores"]["datalake"]["markers"] == 1 and plan["uploads"] == 1
    assert plan["runs"] == sorted([f"extract/{first}", f"nurec/{child}"])
    assert list(plan["active"]) == [f"nurec/{child}"] and plan["active"][f"nurec/{child}"] == [("instance_id", "i-2")]
    assert len(plan["digest"]) == 16 and plan["digest"] == erasure(world)[0].plan()["digest"]
    world["restricted"].add(f"raw/{BASE}new.mcap")
    assert erasure(world)[0].plan()["digest"] != plan["digest"]


def test_the_plan_names_the_other_drives_of_a_run_that_the_erase_deletes_whole(world):
    # a run of two drives, or below runs of both, is deleted whole, so the plan names lab04
    first, _, stranger = world["ids"]
    both = make_run(world["datalake"], "nurec", 6, drive_ids=[DRIVE, "lab04"])
    mixed = make_run(world["datalake"], "nurec", 7, parents=[f"extract/{first}", f"nurec/{stranger}"])
    plan = erasure(world)[0].plan()
    assert plan["shared"] == {f"nurec/{both}": ["lab04"], f"nurec/{mixed}": ["lab04"]}  # not the child of lab03 only
    assert f"  nurec/{both} also holds other drives, and the erase deletes it whole: lab04" in er.Erasure.plan_lines(
        plan
    )


def test_erase_fences_stops_the_work_deletes_every_version_and_closes(world):
    first, child, stranger = world["ids"]
    e, clients, clock = erasure(world)
    counts = e.erase(e.plan()["digest"])
    assert clients.calls == [("ec2", "i-2")]  # stopped on its backend, the other drive's run left
    assert clock[0] >= NOW + 100 + er.FENCE_WAIT_S - 60  # waited out the guard cache and the Lambda timeouts
    assert drive_left(world) == {
        "restricted": [],
        "datalake": [f"catalog/status/stage=nurec/dt={L.run_dt(stranger)}/{stranger}.json"],
        "artifacts": [L.run_prefix("nurec", stranger, "artifacts") + "run.json"],
    }
    assert world["restricted"].count(f"raw/{OTHER}") == 1 and world["datalake"].count(f"anonymised/{OTHER}") == 1
    assert [k for k in world["artifacts"].keys("state/reuse/")] == [
        "state/reuse/stage=nurec/name=b/" + "b" * 64 + ".json"
    ]
    rec = json.loads(world["datalake"].get(L.drive_key(DRIVE))[0])
    assert rec == {"drive_id": DRIVE, "erasure_id": f"drive-{DRIVE}", "status": "erased"}
    assert len(world["datalake"].v[L.drive_key(DRIVE)]) == 1  # the older versions of the record are gone
    tomb = json.loads(world["datalake"].get(L.drive_tombstone_key(DRIVE))[0])
    assert tomb["status"] == "done" and tomb["run_ids"] == sorted([first, child]) and tomb["counts"] == counts
    assert (
        counts["stopped"] == 1 and counts["runs"] == 2 and counts["uploads"] == 1 and counts["late"]["versions"] == {}
    )
    left = {x["store"]: x["expires"] for x in tomb["leftovers"]}
    assert (
        left["MLflow runs (soft delete)"]
        == left["the artifacts buckets of other GPU regions ([global] gpu_regions)"]
        == "manual"
    )
    # the job logs (search jobs print clip keys and captions) and restore events expire only with the log retention
    from stacks.log_groups import JOB_LOG_GROUPS

    groups = {*JOB_LOG_GROUPS.values(), "/aws/events/pai-auto/restore"}
    assert {s[len("log group ") :] for s, e in left.items() if e == "log retention"} == groups
    # a second erase (for another GPU region) is refused: erase-verify --region lists what is left there
    with pytest.raises(rc.Refused, match="erased already.*erase-verify lab03 --region"):
        erasure(world)[0].plan()


def test_a_changed_plan_is_refused_before_anything_is_written(world):
    e = erasure(world)[0]
    with pytest.raises(rc.Refused, match="plan digest"):
        e.erase("0" * 16)
    assert L.drive_tombstone_key(DRIVE) not in world["datalake"].v
    assert json.loads(world["datalake"].get(L.drive_key(DRIVE))[0])["status"] == "active"


@pytest.mark.parametrize("step", er.STEPS)
def test_a_crash_before_each_step_resumes_from_the_tombstone(world, step):
    lake, armed = world["datalake"], [True]

    def crash(key, body):
        if armed[0] and key == L.drive_tombstone_key(DRIVE) and json.loads(body)["step"] == step:
            armed[0] = False
            raise RuntimeError("crash")

    lake.on_put = crash
    e = erasure(world)[0]
    with pytest.raises(RuntimeError):
        e.erase(e.plan()["digest"])
    again = erasure(world)[0]
    again.erase(again.plan()["digest"])
    assert not armed[0]
    assert (
        drive_left(world)["restricted"] == []
        and drive_left(world)["artifacts"][0].endswith("run.json")
        and len(drive_left(world)["artifacts"]) == 1
    )
    assert json.loads(lake.get(L.drive_tombstone_key(DRIVE))[0])["status"] == "done"
    assert json.loads(lake.get(L.drive_key(DRIVE))[0])["status"] == "erased"


def test_a_crash_after_a_register_record_is_deleted_resumes(world):
    # A status record without its register record stops the plan, so the runs step deletes the register records last
    _, child, _ = world["ids"]
    lake, armed, real = world["datalake"], [True], world["datalake"].delete_versions

    def delete(pairs):
        real(pairs)
        if armed[0] and any(k == L.register_key(child) for k, _ in pairs):
            armed[0] = False
            assert L.status_key("nurec", child) not in lake.v
            raise RuntimeError("crash")

    lake.delete_versions = delete
    e = erasure(world)[0]
    with pytest.raises(RuntimeError):
        e.erase(e.plan()["digest"])
    again = erasure(world)[0]
    again.erase(again.plan()["digest"])
    assert not armed[0] and world["artifacts"].count(L.run_prefix("nurec", child, "artifacts")) == 0
    assert json.loads(lake.get(L.drive_tombstone_key(DRIVE))[0])["status"] == "done"


def test_an_object_that_arrives_late_is_found_by_the_next_scan_and_counted(world):
    rs, ar, late = world["restricted"], world["artifacts"], []

    def arrive():
        if not late and not ar.count("clips/"):  # the first sweep has deleted the replica, the last thing it does
            late.append(1)
            rs.add(f"raw/{BASE}late.mcap")
            ar.opened.append((f"clips/{BASE}window=4s/x.mp4", "u2"))

    ar.on_delete = arrive
    e = erasure(world)[0]
    counts = e.erase(e.plan()["digest"])
    assert counts["late"]["versions"] == {"restricted": 1} and counts["late"]["uploads"] == 1
    assert rs.count(f"raw/{BASE}") == 0 and ar.count("clips/") == 0


def test_the_launcher_plans_with_reads_only_and_a_start_needs_the_digest(world, monkeypatch, capsys):
    monkeypatch.setattr(de, "contract", lambda component, key, region: f"{component}-{key}")
    made = {
        "datalake-bucket": world["datalake"],
        "datalake-restricted-bucket": world["restricted"],
        "artifacts-bucket": world["artifacts"],
    }
    env = {"DRIVE": DRIVE, "REGION": "us-east-2", "SRC_REGION": "us-east-1"}
    run = lambda **extra: de.main(
        {**env, **extra},
        clients=Clients(),
        store_factory=lambda name, region: setattr(made[name], "region", region) or made[name],
    )
    assert run(DRY_RUN="1") == 0
    out = capsys.readouterr().out
    assert "plan digest: " in out and "dry run: nothing was changed" in out
    # one artifacts bucket, and the other GPU regions as a manual step
    assert "the artifacts bucket of us-east-2 only" in out and "other GPU regions ([global] gpu_regions)" in out
    assert L.drive_tombstone_key(DRIVE) not in world["datalake"].v
    assert run() == 2 and "PLAN_DIGEST" in capsys.readouterr().err
    assert L.drive_tombstone_key(DRIVE) not in world["datalake"].v
    assert de.main({**env, "DRIVE": "Bad_ID"}, store_factory=lambda *a: None) == 2


def test_a_stale_running_record_without_compute_is_marked_cancelled_and_a_capped_listing_stops_the_erase(world):
    stale = make_run(world["datalake"], "nurec", 5, drive_ids=[DRIVE])
    rc.claim(world["datalake"], "nurec", stale, compute={}, now=NOW)
    e, clients, clock = erasure(world)
    with pytest.raises(rc.Refused, match="stop its work by hand"):
        e.stop_work()
    clock[0] += er.STALE_RUNNING_S
    assert e.stop_work() >= 1 and ("ec2", "i-2") in clients.calls
    assert rc.read_status(world["datalake"], "nurec", stale)[0]["status"] == "cancelled"
    with pytest.raises(rc.Refused, match="more than 1 keys"):
        er.Erasure._listed(world["datalake"], "catalog/status/", 1)


def test_a_status_record_that_cannot_be_read_stops_the_erase(world):
    key = L.status_key("nurec", world["ids"][1])
    world["datalake"].add(key, b"{not json")
    with pytest.raises(rc.Refused, match=key):
        erasure(world)[0].plan()


def test_the_register_record_decides_which_runs_hold_the_drive_and_the_plan_names_each(world):
    # A runtime role can rewrite its status records, not the write-once register, so an edited drive_ids or parents
    # moves no run
    first, child, stranger = world["ids"]
    lake = world["datalake"]

    def rewrite(stage, run_id, **fields):
        rec = rc.read_status(lake, stage, run_id)[0]
        lake.add(L.status_key(stage, run_id), json.dumps({**rec, **fields}).encode())

    rewrite("extract", first, drive_ids=[])
    rewrite("nurec", child, parents=[])
    rewrite("nurec", stranger, drive_ids=[DRIVE])
    plan = erasure(world)[0].plan()
    assert plan["runs"] == sorted([f"extract/{first}", f"nurec/{child}"])
    assert f"  run nurec/{child}  via parent extract/{first}" in er.Erasure.plan_lines(plan)
    orphan = L.new_run_id(ms=MS + 9000, rnd=9)
    reg = rc.register_record(orphan, **{**VALUES, "stage": "nurec", "job": "nurec"})
    lake.add(L.status_key("nurec", orphan), json.dumps(rc.status_new({**reg, "drive_ids": [DRIVE]})).encode())
    with pytest.raises(rc.Refused, match="no register record"):
        erasure(world)[0].plan()


def test_an_older_register_record_stops_the_erase_only_for_a_field_that_decides_the_drive(world):
    """The register is write-once, so an older record can lack a later field (pii_out)."""
    lake, key = world["datalake"], L.register_key(world["ids"][1])
    reg = json.loads(lake.get(key)[0])
    lake.add(key, json.dumps({k: v for k, v in reg.items() if k != "pii_out"}).encode())
    assert f"nurec/{world['ids'][1]}" in erasure(world)[0].plan()["runs"]
    for bad in (
        {**reg, "drive_ids": "x"},
        {k: v for k, v in reg.items() if k != "parents"},
        {**reg, "stage": "extract"},
    ):
        lake.add(key, json.dumps(bad).encode())
        with pytest.raises(rc.Refused, match="cannot prove which runs hold the drive"):
            erasure(world)[0].plan()


def test_the_datasets_copies_of_the_runs_and_the_runs_that_read_them_are_erased(world):
    # no parents: NuRec reads a sync-ncore copy, training a label set that names the autolabel run
    _, _, stranger = world["ids"]
    lk, ar = world["datalake"], world["artifacts"]
    xfer = make_run(lk, "transfer", 10, "cancelled", drive_ids=[DRIVE])
    auto = make_run(lk, "autolabel", 11, "cancelled", drive_ids=[DRIVE])
    recon = make_run(lk, "nurec", 12, "cancelled", dataset=f"ncore/seqa@{xfer}")
    train = make_run(lk, "autolabel-train", 13, "cancelled", dataset="labels/set1")
    ar.add(f"datasets/ncore/seqa/{xfer}/seqa.json", versions=2)
    ar.add(f"datasets/ncore/seqb/{stranger}/seqb.json")
    for top in er.LABEL_SETS:
        ar.add(f"{top}set1/labels.json", json.dumps({"sequences": [{"autolabel_run": auto}]}).encode())
        ar.add(f"{top}set1/seqa/cuboids.json")
        ar.add(f"{top}set2/labels.json", json.dumps({"sequences": [{"autolabel_run": stranger}]}).encode())
    e = erasure(world)[0]
    plan = e.plan()
    assert {f"nurec/{recon}", f"autolabel-train/{train}"} <= set(plan["runs"])
    assert plan["via"][f"nurec/{recon}"] == f"dataset ncore/seqa@{xfer}"
    assert plan["copies"] == sorted(
        [f"datasets/ncore/seqa/{xfer}/", "datasets/labels/set1/", "runs/desktop/labels/set1/"]
    )
    e.erase(plan["digest"])
    assert (
        ar.count("datasets/ncore/seqa/") == 0
        and ar.count("datasets/labels/set1/") == 0
        and ar.count("runs/desktop/labels/set1/") == 0
    )
    assert ar.count("datasets/ncore/seqb/") == 1 and ar.count("datasets/labels/set2/") == 1
    assert L.register_key(recon) not in lk.v and L.register_key(train) not in lk.v


def test_a_cycle_record_and_the_flywheel_exports_that_name_the_drive_are_erased(world):
    # a cycle (bin/flywheel.py cycle) has its runs as parents; an export names cycles and drives
    _, child, stranger = world["ids"]
    lk, ar = world["datalake"], world["artifacts"]
    cyc = make_run(lk, "flywheel-cycle", 20, "cancelled", parents=[f"nurec/{child}"])
    other = make_run(lk, "flywheel-cycle", 21, "cancelled", parents=[f"nurec/{stranger}"])
    ar.add(L.run_prefix("flywheel-cycle", cyc, "artifacts") + "cycle.json")
    by_cycle, by_row, kept = (
        L.dataset_prefix(k, "flywheel", n)
        for k, n in (("selector-pairs", 1), ("verifier-labels", 1), ("verifier-labels", 2))
    )
    ar.add(by_cycle + "version.json", json.dumps({"cycles": [cyc]}).encode())
    ar.add(by_cycle + "COMPLETE")
    for folder, drive in ((by_row, DRIVE), (kept, "lab04")):
        ar.add(folder + "version.json", json.dumps({"cycles": [other]}).encode())
        ar.add(folder + "manifest.jsonl", (json.dumps({"drive_ids": [drive]}) + "\n").encode())
    e = erasure(world)[0]
    plan = e.plan()
    assert plan["via"][f"flywheel-cycle/{cyc}"] == f"parent nurec/{child}"
    assert f"flywheel-cycle/{other}" not in plan["runs"]
    assert {by_cycle, by_row} <= set(plan["copies"]) and kept not in plan["copies"]
    e.erase(plan["digest"])
    assert ar.count(by_cycle) == 0 and ar.count(by_row) == 0 and ar.count(kept) == 2
    assert ar.count(L.run_prefix("flywheel-cycle", cyc, "artifacts")) == 0 and L.register_key(cyc) not in lk.v


def test_a_policy_export_is_erased_by_the_nurec_run_of_its_rows(world):
    # A scene that no split names gives the row no drive_ids, only its NuRec run
    _, child, stranger = world["ids"]
    ar = world["artifacts"]
    mine, kept = (L.dataset_prefix("policy-failures", "own", n) for n in (1, 2))
    for folder, run in ((mine, child), (kept, stranger)):
        ar.add(folder + "version.json", json.dumps({"kind": "policy-failures"}).encode())
        ar.add(folder + "manifest.jsonl", (json.dumps({"drive_ids": [], "nurec_run": f"nurec/{run}"}) + "\n").encode())
    plan = erasure(world)[0].plan()
    assert mine in plan["copies"] and kept not in plan["copies"]


def test_the_erase_reads_a_whole_export_manifest_or_stops(world, monkeypatch):
    # the drive's row is past a read's record limit; a file over MAX_MANIFEST stops the plan
    stranger = world["ids"][2]
    ar, folder = world["artifacts"], L.dataset_prefix("policy-failures", "large", 1)
    other = json.dumps({"drive_ids": ["lab04"], "nurec_run": f"nurec/{stranger}"}) + "\n"
    rows = (other * (rc.RECORD_MAX_BYTES // len(other) + 1) + json.dumps({"drive_ids": [DRIVE]}) + "\n").encode()
    assert rows.index(DRIVE.encode()) > rc.RECORD_MAX_BYTES and er.SET_FILE_MAX >= er.PF.MAX_MANIFEST
    ar.add(folder + "version.json", json.dumps({"kind": "policy-failures"}).encode())
    ar.add(folder + "manifest.jsonl", rows)
    assert folder in erasure(world)[0].plan()["copies"]
    monkeypatch.setattr(er, "SET_FILE_MAX", len(rows) - 1)
    with pytest.raises(rc.Refused, match=r"manifest\.jsonl: larger than .* bytes, so the erase cannot prove"):
        erasure(world)[0].plan()


@pytest.mark.parametrize("where", ["copy", "staged-drive", "staged-sequence", "labels"])
def test_the_erase_reads_a_whole_set_file_or_stops(world, monkeypatch, where):
    # A sample set of about 25 samples with display frames, or a large label set, has a manifest above the record limit
    # of a read, with the drive's name at its end. The erase reads it whole and takes the set (and a copy that only the
    # sha256 of the staged manifest names). A larger file stops the plan with its reason.
    _, child, _ = world["ids"]
    ar = world["artifacts"]
    folder = f"datasets/ncore/{DRIVE}_t0_d20/{child}/"
    body = json.dumps({"samples": ["x" * rc.RECORD_MAX_BYTES], "source": {"drive_id": DRIVE}}).encode()
    assert body.index(DRIVE.encode()) > rc.RECORD_MAX_BYTES
    copy = er.synced_folder("own01", body)
    key, found = {
        "copy": (copy + "manifest.json", copy),
        "staged-drive": (L.ncore_samples_prefix(SRC, DRIVE, child, "own01") + "manifest.json", copy),
        "staged-sequence": (L.sequence_samples_prefix(folder, "own01") + "manifest.json", copy),
        "labels": ("datasets/labels/big/labels.json", "datasets/labels/big/"),
    }[where]
    ar.add(key, body)
    if found == copy:
        ar.add(copy + "t004000/sample.json")
    assert found in erasure(world)[0].plan()["copies"]
    monkeypatch.setattr(er, "SET_FILE_MAX", len(body) - 1)
    with pytest.raises(rc.Refused, match=r"json: larger than .* bytes, so the erase cannot prove"):
        erasure(world)[0].plan()


def test_a_policy_candidate_of_an_erased_policy_export_stays_and_is_a_manual_step(world):
    # the model is no run below the drive; it stays a manual step also when a resume finds no export
    _, child, stranger = world["ids"]
    lk, ar = world["datalake"], world["artifacts"]
    mine, kept = (L.dataset_prefix("policy-failures", "own", n) for n in (1, 2))
    for folder, run in ((mine, child), (kept, stranger)):
        ar.add(folder + "version.json", json.dumps({"kind": "policy-failures"}).encode())
        ar.add(folder + "manifest.jsonl", (json.dumps({"drive_ids": [], "nurec_run": f"nurec/{run}"}) + "\n").encode())
    models = "models/alpasim/my-driver/"
    wheel, weights = models + "my_driver-1.0.0-py3-none-any.whl", models + "w.safetensors"
    ar.add(wheel)
    ar.add(weights)

    def candidate(n: int, folder: str) -> str:
        rid = make_run(lk, "flywheel-candidate", n, "cancelled")
        plugin = {
            "DRIVER_PLUGIN": f"s3://gpu-bucket/{wheel}",
            "DRIVER_WEIGHTS": f"s3://gpu-bucket/{weights}",
            "DRIVER_PLUGIN_REQUIREMENTS_SHA256": "a" * 64,
        }
        doc = {"artefact": "driver_plugin", "plugin": plugin, "trained_on": {"dataset": f"s3://gpu-bucket/{folder}"}}
        ar.add(L.run_prefix("flywheel-candidate", rid, "artifacts") + "candidate.json", json.dumps(doc).encode())
        return rid

    trained, _ = candidate(30, mine), candidate(31, kept)
    armed = [True]

    def crash(key, body):  # after the first sweep deleted the export
        if armed[0] and key == L.drive_tombstone_key(DRIVE) and json.loads(body)["step"] == "verify":
            armed[0] = False
            raise RuntimeError("crash")

    lk.on_put = crash
    e = erasure(world)[0]
    plan = e.plan()
    assert [c["run"] for c in plan["policy_candidates"]] == [f"flywheel-candidate/{trained}"]
    with pytest.raises(RuntimeError):
        e.erase(plan["digest"])
    assert ar.count(mine) == 0 and not armed[0]
    again = erasure(world)[0]
    plan = again.plan()
    line = next(x for x in again.plan_lines(plan) if "Policy candidate" in x)
    assert f"flywheel-candidate/{trained} trained on {mine}" in line and "requirements.txt" in line, line
    again.erase(plan["digest"])
    assert ar.count(L.run_prefix("flywheel-candidate", trained, "artifacts")) == 1 and ar.count(models) == 2
    tomb = json.loads(lk.get(L.drive_tombstone_key(DRIVE))[0])
    assert [x["expires"] for x in tomb["leftovers"] if trained in x["store"]] == ["manual"]


def test_a_sample_set_copy_without_its_manifest_is_erased_by_the_staged_set_of_the_drive(world):
    # a stopped sync-samples or erase leaves no manifest.json; the staged set names the copy and its sha256
    lk, ar = world["datalake"], world["artifacts"]
    ncore = make_run(lk, "ncore-export", 30, "cancelled", drive_ids=[DRIVE])
    staged = L.ncore_samples_prefix(SRC, DRIVE, ncore, "own01") + "manifest.json"
    ar.add(staged, b'{"schema": 1}')
    copy, kept = er.synced_folder("own01", b'{"schema": 1}'), f"{er.SAMPLE_SETS}own01/{'c' * 64}/"
    for folder in (copy, kept):
        ar.add(folder + "t004000/sample.json")
    bench = make_run(lk, "alpamayo2edge", 31, "cancelled", dataset=copy[len("datasets/") : -1])
    e = erasure(world)[0]
    plan = e.plan()
    assert copy in plan["copies"] and kept not in plan["copies"]
    assert plan["via"][f"alpamayo2edge/{bench}"] == f"sample set {copy[len(er.SAMPLE_SETS) : -1]}"
    e.erase(plan["digest"])
    assert ar.count(copy) == 0 and ar.count(staged) == 0 and ar.count(kept) == 1
    assert L.register_key(bench) not in lk.v


@pytest.mark.parametrize("left", ["complete", "staged-frames", "copy-frames"])
def test_a_set_from_a_sequence_folder_that_names_a_run_of_the_drive_is_erased_with_its_staged_set(world, left):
    # data samples --sequence-s3 stages outside the drive's prefixes. staged-frames is what a stopped samples job or
    # erase leaves, copy-frames what a stopped sync leaves
    _, child, _ = world["ids"]
    ar = world["artifacts"]
    folder, own = f"datasets/ncore/{DRIVE}_t0_d20/{child}/", "datasets/own/bag01/"

    def manifest(f: str) -> bytes:
        source = {"sequence": f, "sha256": "a" * 64}
        return json.dumps({"schema": 1, "samples": [], "source": source}, sort_keys=True).encode()

    staged, kept = (L.sequence_samples_prefix(f, "own01") for f in (folder, own))
    copy = er.synced_folder("own01", manifest(folder))
    ar.add(staged + "t004000/sample.json")
    if left != "staged-frames":
        ar.add(staged + "manifest.json", manifest(folder))
        ar.add(copy + "t004000/sample.json")
    if left == "complete":
        ar.add(copy + "manifest.json", manifest(folder))
    for key in ("manifest.json", "t004000/sample.json"):
        ar.add(kept + key, manifest(own))
    e = erasure(world)[0]
    plan = e.plan()
    assert {staged, *([copy] if left != "staged-frames" else [])} <= set(plan["copies"]), plan["copies"]
    assert kept not in plan["copies"]
    e.erase(plan["digest"])
    assert ar.count(staged) == 0 and ar.count(copy) == 0 and ar.count(kept) == 2


def test_a_labelling_package_and_a_recipe_from_a_sequence_folder_of_a_run_of_the_drive_are_erased(world):
    # found by the key, also the package of a stopped job that has no batch.json
    _, child, _ = world["ids"]
    ar = world["artifacts"]
    folder, own = f"datasets/ncore/{DRIVE}_t0_d20/{child}/", "datasets/own/bag01/"
    package, kept = (L.sequence_labelling_prefix(f, "lab01") for f in (folder, own))
    recipe = L.sequence_recipe_prefix(folder, "sft01")
    for prefix in (package, kept):
        ar.add(prefix + "package/lidar/" + "a" * 32 + "/000000.pcd")
    ar.add(kept + "batch.json", json.dumps({"sequence": {"uri": f"s3://b/{own}"}}).encode())
    ar.add(recipe + "recipe.json", b"{}")
    e = erasure(world)[0]
    plan = e.plan()
    assert {package, recipe} <= set(plan["copies"]) and kept not in plan["copies"], plan["copies"]
    e.erase(plan["digest"])
    assert ar.count(package) == 0 and ar.count(recipe) == 0 and ar.count(kept) == 2


def test_a_resume_deletes_the_child_run_whose_parent_status_record_is_gone(world):
    first, child, _ = world["ids"]
    lake = world["datalake"]
    e, _, _ = erasure(world)
    e._fence(SRC)
    e.save(run_ids=[first, child])
    del lake.v[L.status_key("extract", first)]  # the parent's record went before the crash
    again = erasure(world)[0]
    again.erase(again.plan()["digest"])
    assert world["artifacts"].count(L.run_prefix("nurec", child, "artifacts")) == 0
    assert world["artifacts"].count(L.checkpoint_prefix("nurec", child)) == 0


def test_a_desktop_label_set_selects_only_its_own_folder(world):
    # the desktop role can write runs/desktop/labels/, only the operator datasets/: a desktop file selects no operator
    # folder or run
    _, _, stranger = world["ids"]
    lk, ar = world["datalake"], world["artifacts"]
    train = make_run(lk, "autolabel-train", 14, "cancelled", dataset="labels/setx")
    ar.add("runs/desktop/labels/setx/labels.json", f"s3://b/ncore/source={SRC}/drive_id={DRIVE}/x".encode())
    ar.add("datasets/labels/setx/labels.json", json.dumps({"sequences": [{"autolabel_run": stranger}]}).encode())
    plan = erasure(world)[0].plan()
    assert plan["copies"] == ["runs/desktop/labels/setx/"]
    assert f"autolabel-train/{train}" not in plan["runs"]


def test_the_manual_steps_name_each_folder_where_the_cli_writes_a_drives_files_on_this_computer():
    """The erase reaches S3 only."""
    import re

    from helpers import checkout_files

    code = [p for d in ("bin", "pipeline_cli", "scripts") for p in checkout_files(ROOT / d) if p.suffix == ".py"]
    pattern = r'(?:(?:ROOT|REPO) / "build" / "|"build/)([a-z0-9_-]+)'
    written = {w for p in code for w in re.findall(pattern, p.read_text())}
    assert written and {f"build/{w}/" for w in written} <= set(er.LOCAL_COPIES)
    others = {
        "desktop-workspace/",
        "${TMPDIR:-/tmp}/transfer-fanout-*/",
        "${TMPDIR:-/tmp}/pai-summary-*.json",
        "${TMPDIR:-/tmp}/pai-summary.*/",
        "~/Downloads/*-nvmap.usdz",
    }
    assert others <= set(er.LOCAL_COPIES)
    (local,) = [m for m in er.MANUAL if m.startswith("this computer")]
    assert all(c in local for c in er.LOCAL_COPIES)


def test_the_erase_and_find_name_the_copy_at_an_external_labelling_tool_as_a_manual_step(world):
    """scripts/partner/ sends a package outside the account, which no erase reaches."""
    from pipeline_cli.lib import erasure as find

    (tool,) = [m for m in er.MANUAL if m.startswith("an external labelling tool")]
    assert "scripts/partner/" in tool and tool in "\n".join(er.Erasure.plan_lines(erasure(world)[0].plan()))
    assert tool in find._manual(DRIVE, [])
