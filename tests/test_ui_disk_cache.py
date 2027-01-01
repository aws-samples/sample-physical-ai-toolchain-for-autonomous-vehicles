"""The disk cache of `pai ui` (pipeline_cli/lib/diskcache.py and the Ttl of pipeline_cli/lib/store.py), offline.

Only what no longer changes goes on the disk. A final run with tagged false stays off it, so `runs repair` shows on its
page. fresh_reads() (a start, a plan, a check) never takes a disk value.
"""

from __future__ import annotations

import json
import math
import os
import stat
import time
import types

from aws_fakes import MS, FakeAws

from pipeline_cli.core import repo
from pipeline_cli.lib import bench, diskcache, runs, store as store_lib
from pipeline_cli.lib.reader import Reader
from pipeline_cli.lib.store import KEEP, fresh_reads

layout, rc = repo.layout(), repo.run_catalog()
DAY_MS = 86_400_000
END = {"started_at": "2026-10-27T08:00:00Z", "ended_at": "2026-10-27T08:30:00Z", "updated_at": "2026-10-27T08:30:00Z"}


def _register(run_id, stage="nurec") -> dict:
    return rc.register_record(
        run_id,
        stage=stage,
        job=stage,
        region="us-east-2",
        launcher="bin/run-gpu.sh",
        command=f"launch {stage}",
        backend="ec2",
        wait_min=60,
    )


def _status(run_id, status="succeeded", stage="nurec", **over):
    """A status record (key, bytes), with fields set over it."""
    rec = {**rc.status_new(_register(run_id, stage)), "status": status, **over}
    return layout.status_key(stage, run_id), json.dumps(rec).encode()


def test_entries_are_written_at_once_private_and_a_bad_or_old_file_is_a_miss(tmp_path):
    root = tmp_path / "pai" / "ui"
    folder = root / "account" / "us-east-2"
    dc = diskcache.DiskCache(folder, root=root)
    dc.prune()  # no background prune while the test writes
    key = ("json", "lake", "catalog/status/stage=nurec/dt=2026-10-30/r.json")
    assert dc.get(key) is None
    assert dc.put(key, {"status": "succeeded"}, math.inf)
    assert dc.get(key)[0] == {"status": "succeeded"} and dc.get(key)[2] == math.inf
    files = [p for p in folder.rglob("*.json")]
    assert len(files) == 1 and not list(folder.rglob("*.tmp"))
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    assert {stat.S_IMODE(p.stat().st_mode) for p in (root, folder.parent, folder, files[0].parent)} == {0o700}
    files[0].write_bytes(b'{"v": 1, "key": ')  # a part of a file: a miss, and it goes
    assert dc.get(key) is None and not files[0].exists()
    diskcache.DiskCache(folder, root=root, clock=lambda: time.time() - diskcache.AGE_MAX_S - 1).put(key, 1, KEEP)
    assert dc.get(key) is None  # older than the age cap
    assert not dc.put(("big",), "x" * diskcache.ENTRY_MAX, KEEP)  # too large: memory only

    # Past the size cap the oldest files go, down to PRUNE_TO of it
    now = time.time()
    for n in range(10):
        assert dc.put(("k", n), "x" * 300, KEEP)
        os.utime(dc._path(diskcache._key_text(("k", n))), (now - 100 + n, now - 100 + n))
    dc.size_max = 9 * dc._path(diskcache._key_text(("k", 0))).stat().st_size
    dc.prune()
    assert [n for n in range(10) if dc.get(("k", n)) is not None] == list(range(3, 10))


def test_a_run_that_is_not_final_is_never_answered_from_the_disk(tmp_path):
    done = layout.new_run_id(MS - 3 * DAY_MS)  # succeeded and tagged, its day long over
    live = layout.new_run_id(MS)
    lake = dict(
        [
            _status(done, tagged=True, **END),
            _status(live, status="running", deadline_at="2099-01-01T00:00:00Z"),
        ]
    )
    fake = FakeAws(lake=lake)
    got, get_object = [], fake.s3["lake"].get_object
    fake.s3["lake"].get_object = lambda **kw: got.append(kw["Key"]) or get_object(**kw)
    rec = {rid: layout.status_key("nurec", rid) for rid in (done, live)}

    def reader() -> Reader:  # one pai ui process on the same disk
        r = Reader(fake, stale=KEEP)
        r.cache.disk = diskcache.DiskCache(tmp_path / "cache")
        return r

    r = reader()
    assert {i["run_id"] for i in r.catalogue_runs("nurec")} == {done, live}
    on_disk = lambda key: r.cache.disk.get(key) is not None  # noqa: E731
    part = {rid: ("closed", "lake", rec[rid].rsplit("/", 1)[0] + "/") for rid in (done, live)}
    assert on_disk(("json", "lake", rec[done])) and on_disk(part[done])  # settled, and its partition closed
    assert not on_disk(("json", "lake", rec[live])) and not on_disk(part[live])  # running: memory only, open

    # A restart reads the settled ones from the disk, the running one's from AWS
    fake.calls.clear()
    got.clear()
    assert {i["run_id"] for i in reader().catalogue_runs("nurec")} == {done, live}
    assert rec[live] in got and rec[done] not in got
    # the register's days, catalog/status/, the stage's partitions and the running run's partition. Not the closed one
    assert fake.calls.count(("s3", "list_objects_v2")) == len(runs.register_days()) + 3

    fresh = reader()
    got.clear()
    with fresh_reads():
        assert fresh.status_record(rec[done])["status"] == "succeeded"
    assert got == [rec[done]]


def test_a_final_artifacts_run_is_settled_only_once_tagged(tmp_path):
    rid = layout.new_run_id(MS - 3 * DAY_MS)
    key, raw = _status(rid, **END)  # nurec ended long ago, its tag pass did not finish: tagged false
    r = Reader(FakeAws(lake={key: raw}), stale=KEEP)
    r.cache.disk = diskcache.DiskCache(tmp_path / "cache")
    r.catalogue_runs("nurec")
    assert r.run_tagged("nurec", rid) is False  # the run page says: runs repair
    assert r.cache.disk.get(("json", "lake", key)) is None  # read again, not kept for good
    assert r.cache.disk.get(("closed", "lake", key.rsplit("/", 1)[0] + "/")) is None  # its partition stays open
    assert runs.settled({**json.loads(raw), "tagged": True})  # repaired: settled
    assert runs.settled(json.loads(_status(rid, stage="caption", **END)[1]))  # a data-lake stage has no tag pass
    # No tag pass follows these ends either: alpasim_batch.py, flywheel.py, the improve loop's verdict Lambda, and a
    # cancel before any start (cancel_unstarted)
    for stage in ("alpasim-batch", "flywheel-mine", "improve"):
        assert stage in runs.NO_TAG_PASS and runs.settled(json.loads(_status(rid, stage=stage, **END)[1]))
    assert runs.settled(json.loads(_status(rid, status="cancelled", updated_at=END["updated_at"])[1]))
    assert not {"alpamayo1", "alpamayo2edge"} & runs.NO_TAG_PASS  # bench runners tag at their end


def test_a_stage_is_listed_again_when_the_register_shows_a_new_run_of_it(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    old = {s: layout.new_run_id(MS - 3 * DAY_MS) for s in ("nurec", "alpasim")}  # settled, their days closed
    lake = dict(_status(rid, stage=s, tagged=True, **END) for s, rid in old.items())
    fake = FakeAws(lake=lake)
    r = Reader(fake)  # no stale answers: a read past its TTL waits for AWS
    for s in old:
        r.catalogue_runs(s)  # the first look: every stage is listed
    listed, real = [], fake.s3["lake"].list_objects_v2
    fake.s3["lake"].list_objects_v2 = lambda Prefix, **kw: listed.append(Prefix) or real(Prefix=Prefix, **kw)
    register = [f"catalog/runs/dt={day}/" for day in runs.register_days()]

    now[0] += 60  # past the register's TTL, well inside the stages' safety net
    assert {i["run_id"] for i in r.catalogue_runs("alpasim")} == {old["alpasim"]}
    assert listed == register  # no new run: the register only

    new = layout.new_run_id(int(time.time() * 1000))  # an allocation: register record, then status record
    lake[layout.key_for("register", run_id=new)] = json.dumps(_register(new)).encode()
    lake.update([_status(new, status="allocated")])
    now[0] += 60
    listed.clear()
    assert new in {i["run_id"] for i in r.catalogue_runs("nurec")}
    assert layout.status_key("nurec", new).rsplit("/", 1)[0] + "/" in listed  # its day's partition, at once
    listed.clear()
    r.catalogue_runs("alpasim")
    assert listed == []  # no new run of alpasim: not listed again


def test_a_run_that_ends_shows_its_run_json_at_once(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    rid = layout.new_run_id(MS)
    lake = dict([_status(rid, status="running", deadline_at="2099-01-01T00:00:00Z")])
    fake = FakeAws(lake=lake)
    r = Reader(fake)
    assert r.run_row("gpu", "nurec", rid)["has_run_json"] is False  # on its way: the EXIT trap writes run.json
    run_json = r.run_base("gpu", "nurec", rid) + "run.json"
    fake.s3["gpu"].objects[run_json] = json.dumps({"status": "SUCCEEDED"}).encode()  # the end: run.json, then final
    lake.update([_status(rid, tagged=True, **END)])
    now[0] += 16  # past the record's 15 s, within the 20 s of the missing run.json
    r.run_row("gpu", "nurec", rid)
    assert r.get_json("gpu", run_json) == {"status": "SUCCEEDED"}


def test_what_may_hold_physicalai_av_values_or_restricted_data_never_goes_on_the_disk(tmp_path):
    """A final run.json goes there only when runs.local_ok accepts it. A cache folder that is a link or not a folder
    is Unsafe."""
    rid = layout.new_run_id(MS - 3 * DAY_MS)
    base = f"runs/stage=nurec/dt=2026-10-27/run_id={rid}/"
    docs = {
        "own": {"status": "SUCCEEDED", "inputs": {"clip": "raw/source=own/drive_id=d1/front.mp4"}},
        "av": {"status": "SUCCEEDED", "inputs": {"dataset": "physicalai-av"}},
        "parent": {"status": "SUCCEEDED", "parents": [f"nurec/{rid}"]},
        "licence": {"status": "SUCCEEDED", "notes": {"data_licence": "see NOTICE"}},
    }
    gpu = {f"{base}{name}/run.json": json.dumps(doc).encode() for name, doc in docs.items()}
    restricted = {f"anonymise/{rid}/run.json": json.dumps(docs["own"]).encode()}
    r = Reader(FakeAws(gpu=gpu, restricted=restricted), stale=KEEP)
    r.cache.disk = diskcache.DiskCache(tmp_path / "cache")
    on_disk = lambda where, key: r.cache.disk.get(("json", where, key)) is not None  # noqa: E731
    for name in docs:
        assert r.get_json("gpu", f"{base}{name}/run.json", ttl=KEEP, disk=runs.local_ok) == docs[name]
    assert {name for name in docs if on_disk("gpu", f"{base}{name}/run.json")} == {"own"}
    key = f"anonymise/{rid}/run.json"
    assert r.get_json("restricted", key, ttl=KEEP, disk=lambda v: True) == docs["own"]
    assert not on_disk("restricted", key)  # DISK_BUCKETS: the restricted bucket stays in memory

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "linked").symlink_to(elsewhere, target_is_directory=True)
    (tmp_path / "plain").write_text("")
    for folder in (tmp_path / "linked", tmp_path / "plain"):
        try:
            diskcache.DiskCache(folder / "us-east-2", root=folder)
        except diskcache.Unsafe:
            continue
        raise AssertionError(f"{folder}: a link or a file is no cache folder")


def test_a_bench_takes_a_final_suite_run_s_record_from_the_disk_after_a_restart(tmp_path):
    """Only a final run that names no PhysicalAI-AV data goes on the disk. Others stay in memory."""
    stage = bench.KINDS["library"]["stage"]
    past = {"started": "2026-10-27T08:00:00Z", "finished": "2026-10-27T08:30:00Z"}
    rids = {name: layout.new_run_id(MS - (3 + i) * DAY_MS) for i, name in enumerate(("own", "av", "running"))}
    docs = {
        "own": {"status": "SUCCEEDED", **past},
        "av": {"status": "SUCCEEDED", **past, "inputs": {"dataset": "physicalai-av"}},
        "running": {"status": "RUNNING", "started": past["started"]},
    }
    key = {name: layout.run_prefix(stage, rid, "artifacts") + "run.json" for name, rid in rids.items()}
    own = lambda n: {"schema": bench.RM.SCHEMA, "stage": stage, "run_id": rids[n]}  # noqa: E731  this folder's record
    gpu = {key[n]: json.dumps({**own(n), **docs[n]}).encode() for n in docs}
    fake = FakeAws(gpu=gpu)
    got, get_object = [], fake.s3["gpu"].get_object
    fake.s3["gpu"].get_object = lambda **kw: got.append(kw["Key"]) or get_object(**kw)

    def reader() -> Reader:
        r = Reader(fake, stale=KEEP)
        r.cache.disk = diskcache.DiskCache(tmp_path / "cache")
        return r

    assert {rid for rid, _ in bench._docs(reader(), stage, None)[0]} == set(rids.values())
    got.clear()
    assert {rid for rid, _ in bench._docs(reader(), stage, None)[0]} == set(rids.values())
    assert sorted(got) == sorted([key["av"], key["running"]])
