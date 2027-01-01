"""pai ui's kept reads (pipeline_cli/lib/store.py Ttl): what it keeps, how long, and what it reads again. Offline."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import math
import shutil
import subprocess
import threading
import time
import types

import pytest
from aws_fakes import (
    LOOP_SM,
    MS,
    P_DONE,
    P_SIM,
    R_DIRECT,
    R_DONE,
    R_SFN,
    R_SIM,
    R_XFER,
    T0,
    ClientError,
    ru,
    run_json,
    run_key,
    ulid_run,
)
from helpers import ui_namespace
from ui_fixtures import (
    LAKE_CACHE_PROJECT,
    SQ,
    cache_aws,
    cache_build,
    flywheel_records,
    request,
    search_run,
)

# monkeypatch targets: the module whose code reads the name
from pipeline_cli.core.errors import Forbidden
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import cache as cache_lib
from pipeline_cli.lib import recording as lib_recording
from pipeline_cli.lib import runs as runs_lib
from pipeline_cli.lib import sfn as sfn_lib
from pipeline_cli.lib import store as store_lib
from pipeline_cli.ui import common as ui_common
from pipeline_cli.ui import media as ui_media
from pipeline_cli.ui import server as ui_server
from stacks import layout

ui = ui_namespace()
# AlpaSim's result block: core.mask.Results withholds it on a confidential run
RESULT_LOG = (
    "runtime-0-1     | ───────── Results ─────────\n"
    "runtime-0-1     | ┏━━━━━━━━━┳━━━━━━━━┓\n"
    "runtime-0-1     | │ offroad │ 0.4242 │\n"
    "runtime-0-1     | └─────────┴────────┘\n"
    "[PHASE +90s] SUCCESS: simulation completed\n"
)


def test_an_ended_run_s_own_folder_is_kept_and_what_other_runs_add_is_read_again(fake, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    read = []
    for s3 in fake.s3.values():
        lst, get = s3.list_objects_v2, s3.get_object
        s3.list_objects_v2 = lambda Prefix, lst=lst, **kw: read.append(("list", Prefix)) or lst(Prefix=Prefix, **kw)
        s3.get_object = lambda Key, get=get, **kw: read.append(("get", Key)) or get(Key=Key, **kw)
    app = ui.App(fake, stale=0)  # no stale answers: a read past its TTL waits for AWS
    app.run("nurec", R_DONE)
    app.run("nurec", R_SFN)
    now[0] += 3600  # past every short TTL
    read.clear()
    app.run("nurec", R_DONE)
    assert ("list", P_DONE) not in read and ("get", P_DONE + "run.json") not in read
    assert ("list", "runs/stage=alpasim/") not in read  # the run page lists no other stage
    app.children("nurec", R_DONE)
    assert ("list", "runs/stage=alpasim/") in read  # its Lineage: read again
    read.clear()
    app.run("nurec", R_SFN)
    assert ("list", run_key("nurec", R_SFN)) in read  # running: read again


def test_a_kept_value_answers_at_once_past_its_ttl_while_one_background_read_replaces_it(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))

    def settled(c):
        end = time.monotonic() + 5
        while c._reading and time.monotonic() < end:
            time.sleep(0.01)

    cache = store_lib.Ttl(stale=ui.STALE_S)  # the UI's: as long as the value is kept
    assert cache.get("k", 10, lambda: 1) == 1
    now[0] += 3600
    gate, calls = threading.Event(), []

    def slow():
        calls.append(1)
        gate.wait(5)
        return 2

    with store_lib.count_stale() as served:
        assert cache.get("k", 10, slow) == 1 and cache.get("k", 10, slow) == 1  # at once: the kept value
    assert served == {"k"}  # X-Pai-Refreshing: a read in flight replaces it
    gate.set()
    settled(cache)
    with store_lib.count_stale() as served:
        assert calls == [1] and cache.get("k", 10, slow) == 2  # one background read replaced it
    assert not served

    now[0] += 11
    with store_lib.fresh_reads():  # a start, a plan or a check: never a value past its TTL
        assert cache.get("k", 10, lambda: 3) == 3
    now[0] += 11
    assert cache.get("k", 10, lambda: 4, stale=False) == 4  # the connection lamp: the same

    def boom():
        raise RuntimeError("throttled")

    now[0] += 11
    assert cache.get("k", 10, boom) == 4  # at once; its background read fails
    settled(cache)
    with pytest.raises(RuntimeError):  # the failed read dropped the old value
        cache.get("k", 10, boom)


def test_a_throttled_read_keeps_the_kept_value_and_the_ui_reads_less_for_a_minute(server, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    cache, calls = server.app.cache, []

    def settled():
        end = time.monotonic() + 5
        while cache._reading and time.monotonic() < end:
            time.sleep(0.01)

    def throttled():
        calls.append(1)
        raise ClientError("ThrottlingException", "Rate exceeded")

    assert cache.get("k", 10, lambda: 1) == 1
    now[0] += 11
    assert cache.get("k", 10, throttled) == 1  # its background read is throttled
    settled()
    assert calls == [1] and cache.backoff() == store_lib.BACKOFF_S
    with store_lib.count_stale() as served:
        assert cache.get("k", 10, throttled) == 1  # the kept value stays, and the back-off reads nothing
    assert calls == [1] and not served  # nor does it tell the page to read again
    r, _ = request(server, "GET", "/api/checks")
    assert (r.getheader("X-Pai-Refreshing"), r.getheader("X-Pai-Throttled")) == ("0", "60")
    with pytest.raises(ClientError):  # nothing kept: AWS's error is the answer
        cache.get("new", 10, throttled)
    monkeypatch.setattr(ui.App, "other_dirs", lambda self: throttled())
    r, body = request(server, "GET", "/api/other")
    assert r.status == 503 and "AWS throttled this read (ThrottlingException" in json.loads(body)["error"]
    now[0] += store_lib.BACKOFF_S + 1
    assert cache.get("k", 10, lambda: 2) == 1  # the back-off ended: read again in the background
    settled()
    assert cache.get("k", 10, throttled) == 2


def test_refresh_reads_again_what_can_change_and_shift_refresh_reads_everything(server, monkeypatch):
    """While AWS throttles, Refresh only puts a changing value past its TTL, so that it still answers."""
    app, cache, forgot = server.app, server.app.cache, []
    monkeypatch.setattr(app, "forget_videos", lambda: forgot.append(1))
    kept = lambda: {k for k in ("changing", "final") if cache.peek(k)[0]}  # noqa: E731

    def refresh(kind):
        cache.put("changing", 60, 1)
        cache.put("final", store_lib.KEEP, 2)
        assert request(server, "GET", f"/api/pipeline?refresh={kind}")[0].status == 200

    refresh("light")
    assert kept() == {"final"} and not forgot
    refresh("1")
    assert kept() == set() and forgot == [1]
    cache.put("changing", 60, 1)
    cache._calm_at = time.monotonic() + 60
    assert cache.expire_changing() >= 1 and not cache.peek("changing")[0] and cache._d["changing"][1] == 1
    home = store_lib.Ttl()
    home.put("contract", 60, 3)
    cache.put("home", store_lib.KEEP, types.SimpleNamespace(cache=home))
    cache._d["from-disk"] = (time.monotonic(), 4, 60, True)
    cache.expire_changing()
    assert cache.peek("from-disk") == (True, 4) and not home.peek("contract")[0]


def test_every_tab_s_redraw_of_the_line_shares_one_read_of_each_key(server, fake, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    request(server, "GET", "/api/pipeline")
    read = len(fake.calls)
    now[0] += ui.SHARED_S - 1  # past the short TTLs
    for _ in range(3):  # the other tabs and redraws
        r, _ = request(server, "GET", "/api/pipeline")
        assert r.getheader("X-Pai-Refreshing") == "0"
    assert len(fake.calls) == read
    now[0] += 2
    r, _ = request(server, "GET", "/api/pipeline")
    assert int(r.getheader("X-Pai-Refreshing")) > 0  # past SHARED_S: reads in the background


def test_the_threads_that_need_the_state_machines_at_once_share_one_ssm_read(fake, monkeypatch):
    def ssm_reads(app, threads):
        before = sum(name == "get_parameters" for _, name in fake.calls)
        ts = [threading.Thread(target=app.state_machines) for _ in range(threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(5)
        return sum(name == "get_parameters" for _, name in fake.calls) - before

    one = ssm_reads(ui.App(fake), 1)
    gate, real = threading.Event(), fake.ssm.get_parameters
    monkeypatch.setattr(fake.ssm, "get_parameters", lambda **kw: gate.wait(5) and real(**kw))
    threading.Timer(0.2, gate.set).start()  # all of them ask while the first read is in flight
    assert ssm_reads(ui.App(fake), 8) == one


def test_a_read_of_the_line_lists_each_state_machine_once(fake, tmp_path, monkeypatch):
    fw = flywheel_records(fake, tmp_path)  # the Flywheel band reads whether an improve loop runs
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": fw["spec"]}))
    sfn, listed = fake.others["stepfunctions"], []
    real = sfn.list_executions
    monkeypatch.setattr(sfn, "list_executions", lambda **kw: listed.append(kw["stateMachineArn"]) or real(**kw))
    ui.App(fake).pipeline()
    assert LOOP_SM in listed and len(listed) == len(set(listed))  # the improve loops too


def test_a_contract_value_stays_an_hour_and_a_missing_one_five_minutes(fake, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    app = ui.App(fake, stale=0)
    app.bucket("gpu"), app.contract("desktop", "launch-template-id")
    read = len(fake.ssm.calls)
    now[0] += store_lib.CONTRACT_MISSING_TTL
    app.bucket("gpu")
    assert len(fake.ssm.calls) == read  # a published value stays: it changes only on a deploy
    app.contract("desktop", "launch-template-id")
    assert len(fake.ssm.calls) == read + 1  # a missing one is looked for again, so a new deploy shows soon


def test_a_station_s_open_log_is_looked_for_until_it_is_there_then_kept(fake, monkeypatch):
    # The EXIT trap writes run.json before the log: a missing log is looked for after 20 s, after RARE_TTL once settled
    from pipeline_cli.ui import app_stations  # noqa: PLC0415

    now, since_end = [1000.0], [60.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(app_stations, "age_s", lambda when, at: since_end[0])
    s3, heads = fake.s3["gpu"], []
    real = s3.head_object
    monkeypatch.setattr(s3, "head_object", lambda **kw: heads.append(kw["Key"]) or real(**kw))
    log = run_key("transfer", R_XFER, "transfer.log")
    app = ui.App(fake, stale=0)
    latest = lambda: app.step("augmentation")["latest"]  # noqa: E731
    assert latest()["log_name"] == "transfer.log" and heads.count(log) == 1
    # what is not deployed (missing) stays a list: js/pipeline.js maps it
    for s in app.steps():
        assert isinstance(app.step(s["id"]).get("missing", []), list), s["id"]
    now[0] += 30  # ended a minute ago: looked for again
    assert latest()["log_name"] == "transfer.log" and heads.count(log) == 2
    since_end[0] = runs_lib.RUN_SETTLE_S + 1
    now[0] += 30
    assert latest()["log_name"] == "transfer.log" and heads.count(log) == 3
    now[0] += 60  # settled: not looked for until RARE_TTL
    s3.objects[log] = b"uploaded"
    assert latest()["log_name"] == "transfer.log" and heads.count(log) == 3
    now[0] += store_lib.RARE_TTL
    assert latest()["log_key"] == log and heads.count(log) == 4
    now[0] += 7200
    assert latest()["log_key"] == log and heads.count(log) == 4


def test_ec2_is_asked_for_a_run_past_every_attempt_s_limit_every_net_s(fake, monkeypatch):
    # A failed run.json may have a running relaunch, and an instance past its limit still bills. A run without
    # run.json (a pipeline's later step) is asked every 20 s
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    recent, old, nojson = layout.new_run_id(rnd=71), ulid_run(72), ulid_run(73)
    for rid in (recent, old):
        fake.s3["gpu"].objects[run_key("transfer", rid, "run.json")] = json.dumps(
            {"stage": "transfer", "run_id": rid, "status": "FAILED", "started": "2026-10-30T08:00:00Z"}
        ).encode()
    fake.s3["gpu"].objects[run_key("transfer", nojson, "transfer.log")] = b"started"
    ec2, asked = fake.others["ec2"], []
    real = ec2.describe_instances
    monkeypatch.setattr(
        ec2, "describe_instances", lambda Filters: asked.append(set(Filters[0]["Values"])) or real(Filters=Filters)
    )
    app = ui.App(fake, stale=0)
    ours = lambda: [v & {recent, old, nojson} for v in asked if v & {recent, old, nojson}]  # noqa: E731
    app.runs("transfer")
    assert sorted(ours(), key=len) == [{old}, {recent, nojson}]  # in calls of their own
    now[0] += 30
    asked.clear()
    app.runs("transfer")
    assert ours() == [{recent, nojson}]
    now[0] += runs_lib.NET_S
    asked.clear()
    app.runs("transfer")
    assert sorted(ours(), key=len) == [{old}, {recent, nojson}]


def test_a_final_batch_s_gates_json_and_a_search_s_result_are_kept_once_read(fake, monkeypatch):
    # What a final run wrote does not change. A search has no run.json: its result means success
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    gpu, lake, rid = fake.s3["gpu"], fake.s3["lake"], ulid_run(74)
    base = run_key("alpasim-batch", rid)
    gpu.objects.update({base + "run.json": run_json("alpasim-batch", rid), base + "gates.json": b'{"graded_by": {}}'})
    got, heads = [], []
    real_get, real_head = gpu.get_object, lake.head_object
    monkeypatch.setattr(gpu, "get_object", lambda **kw: got.append(kw["Key"]) or real_get(**kw))
    monkeypatch.setattr(lake, "head_object", lambda **kw: heads.append(kw["Key"]) or real_head(**kw))
    search_run(fake)  # a log, no result
    result = run_key("search-query", SQ, "result.json")
    app = ui.App(fake, stale=0)
    for _ in range(2):
        app.batch_vs(base)  # run.json not read: read each time
    assert got.count(base + "gates.json") == 2
    app.runs("alpasim-batch")  # keeps its run.json
    got.clear()
    for _ in range(2):
        app.batch_vs(base)
        app.batch_graded(f"alpasim-batch/{rid}")
    assert got.count(base + "gates.json") == 1
    app.runs("search-query", "lake")
    now[0] += 30
    search_run(fake, result={"hits": []})
    assert [r["status"] for r in app.runs("search-query", "lake") if r["run_id"] == SQ] == ["SUCCEEDED"]
    now[0] += 7200
    app.runs("search-query", "lake")
    assert heads.count(result) == 2


def test_only_a_read_of_pipeline_state_keeps_the_keep_warm_loop_reading(server):
    # A tab polls /api/launches also while hidden, so local reads leave the keep-warm clock alone
    app = server.app
    app.last_request = -math.inf
    query = {"/api/object/ahead": f"?b=gpu&key={P_SIM}aggregate/video.mp4"}  # a video's read-ahead: its key
    for path in ui_server.LOCAL_GETS - {"/api/agent"}:  # the agent page reads this computer's files
        r, _ = request(server, "GET", path + query.get(path, ""))
        assert r.status == 200
    assert app.last_request == -math.inf
    # an idle tab's redraw (js/api.js idle) also leaves the clock alone
    r, _ = request(server, "GET", "/api/pipeline", {ui_server.IDLE_HEADER: "1"})
    assert r.status == 200 and app.last_request == -math.inf
    r, _ = request(server, "GET", "/api/pipeline")
    assert r.status == 200 and app.last_request > -math.inf


def test_a_run_is_final_only_once_it_succeeded_more_than_run_settle_s_ago():
    # the runner's EXIT trap still copies logs and gpu.csv after the final status
    done, t = {"status": "SUCCEEDED", "finished": "2026-10-30T09:00:00Z"}, T0.timestamp()
    assert not runs_lib.run_done(done, now=t + 60)
    assert runs_lib.run_done(done, now=t + runs_lib.RUN_SETTLE_S + runs_lib.stages.CLOCK_SKEW_S + 1)
    assert not runs_lib.run_done({**done, "status": "FAILED"}, now=t + 86400)


def test_a_final_run_s_text_is_read_once_and_masked_on_each_answer(server, fake, monkeypatch):
    # R-CONF masks on each answer, so that a new decision shows without a new read
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    monkeypatch.setattr(s3, "get_object", lambda **kw: got.append(kw["Key"]) or real(**kw))
    log, running = f"{P_SIM}alpasim.log", run_key("nurec", R_SFN, "nurec.log")
    s3.objects[log] = RESULT_LOG.encode()
    server.app = app = ui.App(fake, stale=0)
    monkeypatch.setattr(lib_bench, "lineage_confidential", lambda *_a: True)
    withheld = lambda: app.text("gpu", log, False)["text"].count(ui_common.WITHHELD) == 1  # noqa: E731
    assert withheld()  # run.json not read
    app.runs("alpasim")  # keeps its run.json: SUCCEEDED long ago
    assert withheld() and withheld() and got.count(log) == 2
    now[0] += 3601
    monkeypatch.setattr(lib_bench, "lineage_confidential", lambda *_a: False)
    assert app.text("gpu", log, False)["text"] == RESULT_LOG and got.count(log) == 2
    for _ in range(2):
        app.text("gpu", running, False)
    assert got.count(running) == 2
    r, body = request(server, "GET", "/api/pipeline?refresh=1")
    assert r.status == 200, body
    app.runs("alpasim")
    assert app.text("gpu", log, False)["text"] == RESULT_LOG and got.count(log) == 3


def test_a_log_s_r_conf_decision_walks_the_run_json_of_now_and_keeps_a_confidential_one_a_minute(fake, monkeypatch):
    # The run.json read now names a SUITE's NVIDIA scenes. A confidential answer, also from a walk whose records did
    # not read, is asked again after a minute
    now = [1000.0]
    monkeypatch.setattr(store_lib, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    app, docs, answer = ui.App(fake, stale=0), [], [True]
    monkeypatch.setattr(lib_bench, "lineage_confidential", lambda _r, _d, _id, doc=None: docs.append(doc) or answer[0])
    want = json.loads(fake.s3["gpu"].objects[P_SIM + "run.json"])
    assert app.log_confidential("gpu", "alpasim", R_SIM) and docs == [want]
    app.log_confidential("gpu", "alpasim", R_SIM)
    now[0] += 61
    answer[0] = False
    assert not app.log_confidential("gpu", "alpasim", R_SIM) and len(docs) == 2
    now[0] += 3000
    assert not app.log_confidential("gpu", "alpasim", R_SIM) and len(docs) == 2


def test_a_failed_drive_s_row_is_kept_while_its_jobs_and_reads_stay_the_same(fake):
    """A row that is not Ready costs about 20 reads per drive table, each 30 s. A job that ended less than
    JOB_SETTLED_S + CLOCK_SKEW_S ago builds it again: a listing can be older than its output."""
    lake, restricted = fake.s3["lake"].objects, fake.s3["restricted"].objects
    lake[layout.drive_key("dr-c")] = json.dumps(
        {"drive_id": "dr-c", "source": "own", "kind": "video", "pii": "unredacted"}
    ).encode()
    for cam in ("front", "rear"):
        restricted[layout.drive_prefix("raw", "own", "dr-c") + f"{cam}.mp4"] = b"v"
    front_qc = layout.drive_prefix("validated", "own", "dr-c") + "front.mp4.qc.json"
    rear_qc = layout.drive_prefix("quarantine", "own", "dr-c") + "rear.mp4.qc.json"
    restricted.update({front_qc: b"{}", rear_qc: b"{}"})
    fake.ssm.params["/pai-auto/ingest/anonymise-job-queue"] = "pai-auto-anonymise"
    app = ui.App(fake)
    held = lambda: {k for k in app.cache._d if k[:2] == ("ingest-row", "dr-c")}  # noqa: E731
    row = lambda: lib_recording.ingest_rows(app)["drives"][0]  # noqa: E731
    listed = []
    real = fake.s3["restricted"].list_objects_v2
    fake.s3["restricted"].list_objects_v2 = lambda **kw: (listed.append(kw["Prefix"]), real(**kw))[1]

    # the rear camera is quarantined: kept as a failed drive is
    assert row()["state"]["word"] == "Did not pass QC" and len(held()) == 1
    listed.clear()
    assert row()["state"]["word"] == "Did not pass QC" and listed == []  # kept: no listing of the drive's tiers
    env = [{"name": "QC_KEY", "value": front_qc}]
    job = {"jobId": "j-anon", "jobName": "anonymise-x", "createdAt": MS, "_queue": "pai-auto-anonymise", "_env": env}
    fake.others["batch"].jobs.append(job)
    ends = (("RUNNABLE", None, False), ("FAILED", 10, False), ("FAILED", 90, False), ("FAILED", 200, True))
    for status, ago_s, keep in ends:
        job.update(status=status, stoppedAt=int((time.time() - ago_s) * 1000) if ago_s else None)
        app.cache.drop(("jobs", "anonymise"))
        before = held()
        # a failed blur job outranks a QC that did not pass
        assert row()["state"]["kind"] == ("negative" if status == "RUNNABLE" else "failed")
        assert (len(held()) == len(before) + 1) is keep, (status, ago_s)
    # The rear camera passes QC, on listings read before the job ended: that row is not kept
    del restricted[rear_qc]
    restricted[layout.drive_prefix("validated", "own", "dr-c") + "rear.mp4.qc.json"] = b"{}"
    lists = [k for k in app.cache._d if k[0] == "list" and k[1] == "restricted"]
    for k in lists:
        read_at, *rest = app.cache._d[k]
        app.cache._d[k] = (read_at - 400, *rest)  # read 400 s ago
        app.cache.expire(k, 0)
    job.update(stoppedAt=int((time.time() - 300) * 1000))
    app.cache.drop(("jobs", "anonymise"))
    before = held()
    stale = row()  # the rear camera still quarantined
    assert {s["id"]: s["state"] for s in stale["steps"]}["qc"] == "negative" and held() == before
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not all(app.cache.peek(k)[0] for k in lists):
        time.sleep(0.01)
    fresh = row()
    assert {s["id"]: s["state"] for s in fresh["steps"]}["qc"] == "done" and fresh["state"]["kind"] == "failed"
    assert len(held()) == len(before) + 1
    # listings read after the job ended: kept
    for k in held():
        app.cache.drop(k)
    for k in lists:
        app.cache.expire(k, 0)
    assert row()["state"]["kind"] == "failed" and len(held()) == 1


def test_a_final_run_s_video_answers_from_its_parts_in_memory(server, fake, monkeypatch):
    """Each request still gets its checks. A video that can change, or a cache smaller than a part, streams from S3."""
    monkeypatch.setattr(ui_media, "VIDEO_PART", 4)
    monkeypatch.setattr(ui_media, "VIDEO_AHEAD", 0)
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    video = lambda **kw: kw["Key"].endswith(".mp4") and got.append(kw.get("Range"))  # noqa: E731
    monkeypatch.setattr(s3, "get_object", lambda **kw: video(**kw) or real(**kw))
    live = run_key("nurec", R_SFN, "render.mp4")
    s3.objects[live] = b"abcdef"
    server.app = app = ui.App(fake, stale=0)
    same = {"Sec-Fetch-Site": "same-origin"}
    ask = lambda rng, key=f"{P_SIM}aggregate/video.mp4": request(  # noqa: E731  b"0123456789"
        server, "GET", f"/api/object?b=gpu&key={key}", {"Range": rng, **same}
    )
    before = {rng: ask(rng)[0].status for rng in ("bytes=10-", "bytes=12-")}  # run.json not read
    assert before == {"bytes=10-": 502, "bytes=12-": 502} and got == ["bytes=10-11", "bytes=12-15"]
    app.runs("alpasim")  # keeps run.json
    got.clear()
    assert {rng: ask(rng)[0].status for rng in before} == before
    assert got == ["bytes=8-11", "bytes=10-11", "bytes=12-15", "bytes=12-15"]  # a part past the end is not kept
    got.clear()
    for rng, part, rnge in (
        ("bytes=2-", b"23", "2-3"),
        ("bytes=0-1", b"01", "0-1"),
        ("bytes=1-", b"123", "1-3"),
        ("bytes=9-", b"9", "9-9"),
        ("bytes=8-20", b"89", "8-9"),
    ):
        r, body = ask(rng)
        assert (r.status, body, r.getheader("Content-Range")) == (206, part, f"bytes {rnge}/10"), rng
        assert r.getheader("Content-Length") == str(len(part))
    assert got == ["bytes=0-3"]  # part 2 was kept above
    r, body = ask("bytes=-3")  # a suffix: from S3, as before
    assert (r.status, body, got[-1]) == (206, b"789", "bytes=-3")

    def refuse(*_a):
        raise Forbidden("no")

    with monkeypatch.context() as m:
        m.setattr(app, "check_stream", refuse)
        assert ask("bytes=0-")[0].status == 403
    got.clear()
    assert request(server, "GET", "/api/pipeline?refresh=1")[0].status == 200
    app.runs("alpasim")
    assert ask("bytes=0-")[1] == b"0123" and got == ["bytes=0-3"]
    got.clear()
    for _ in range(2):
        assert ask("bytes=0-", live)[1] == b"abcd"
    app.video_parts.budget = 3
    assert ask("bytes=4-")[1] == b"4567"
    assert got == ["bytes=0-3", "bytes=0-3", "bytes=4-7"]


class Later(concurrent.futures.Executor):
    """A pool whose reads run on run(). Each one has started, as on a pool with free threads."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, /, *args, **kwargs):
        f = concurrent.futures.Future()
        f.set_running_or_notify_cancel()
        self.jobs.append((f, lambda: fn(*args, **kwargs)))
        return f

    def run(self):
        jobs, self.jobs = self.jobs, []
        for f, fn in jobs:
            try:
                f.set_result(fn())
            except Exception as e:  # noqa: BLE001
                f.set_exception(e)


def test_a_playing_video_reads_its_next_parts_ahead_and_answers_them_from_memory(server, fake, monkeypatch):
    """A live run reads ahead If-Match the ETag of the answer before, so that a new play gets no part of a changed file.
    A Range from 0 (a page that only loads the start) reads nothing ahead."""
    monkeypatch.setattr(ui_media, "VIDEO_PART", 4)
    monkeypatch.setattr(ui_media, "VIDEO_AHEAD", 2)
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    video = lambda **kw: kw["Key"].endswith(".mp4") and got.append((kw.get("Range"), "IfMatch" in kw))  # noqa: E731
    monkeypatch.setattr(s3, "get_object", lambda **kw: video(**kw) or real(**kw))
    done, live = f"{P_SIM}aggregate/video.mp4", run_key("nurec", R_SFN, "render.mp4")  # b"0123456789"
    s3.objects[live] = b"abcdefghijkl"
    server.app = app = ui.App(fake, stale=0)
    app.video_ahead.pool = pool = Later()
    app.runs("alpasim")  # keeps run.json
    same = {"Sec-Fetch-Site": "same-origin"}
    ask = lambda rng, key=done: request(server, "GET", f"/api/object?b=gpu&key={key}", {"Range": rng, **same})[1]  # noqa: E731
    assert ask("bytes=0-") == b"0123" and not pool.jobs
    assert ask("bytes=4-") == b"4567"
    pool.run()
    assert ask("bytes=8-") == b"89" and app.video_parts.has(("gpu", done, 2))
    assert got == [("bytes=0-3", False), ("bytes=4-7", False), ("bytes=8-11", False)]
    got.clear()
    assert ask("bytes=2-", live) == b"cd"  # to the end of its part
    s3.objects[live] = b"ABCDEFGHIJKL"
    pool.run()  # If-Match the first file: refused
    assert ask("bytes=4-", live) == b"EFGH"
    pool.run()
    assert ask("bytes=8-", live) == b"IJKL"
    assert got == [("bytes=2-3", False), ("bytes=4-7", True), ("bytes=8-11", True), ("bytes=4-7", False)] + [
        ("bytes=8-11", True)
    ]
    # the file changes: a new play's first read (from 0) drops the parts held
    assert ask("bytes=2-", live) == b"CD"
    pool.run()
    s3.objects[live] = b"zyxwvutsrqpo"
    assert ask("bytes=0-", live) == b"zyxw" and ask("bytes=6-", live) == b"ts"
    assert [k[2] for k in app.video_ahead._d if k[1] == live] == [8]
    assert ask("bytes=3-", live) == b"w"  # a seek before the parts held keeps them
    assert sorted(k[2] for k in app.video_ahead._d if k[1] == live) == [4, 8]
    pool.run()
    got.clear()
    assert ask("bytes=9-", live) == b"qpo" and got == []  # a seek into a part held answers from it
    # at most AHEAD_OPEN reads of one video at once, the part asked for next first
    app.video_ahead.clear()
    monkeypatch.setattr(ui_media, "AHEAD_OPEN", 1)
    assert ask("bytes=2-", live) == b"xw" and len(pool.jobs) == 1
    pool.run()  # the read that ends starts the next one, before the browser asks for it
    assert len(pool.jobs) == 1
    assert ask("bytes=4-", live) == b"vuts" and len(pool.jobs) == 1
    pool.run()
    assert got == [("bytes=2-3", False), ("bytes=4-7", True), ("bytes=8-11", True)]


def test_a_part_read_ahead_answers_its_range_also_while_aws_throttles(server, fake, monkeypatch):
    """Nothing new is read ahead until the back-off ends."""
    monkeypatch.setattr(ui_media, "VIDEO_PART", 4)
    monkeypatch.setattr(ui_media, "VIDEO_AHEAD", 2)
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    video = lambda **kw: kw["Key"].endswith(".mp4") and got.append(kw.get("Range"))  # noqa: E731
    monkeypatch.setattr(s3, "get_object", lambda **kw: video(**kw) or real(**kw))
    done, live = f"{P_SIM}aggregate/video.mp4", run_key("nurec", R_SFN, "render.mp4")  # b"0123456789"
    s3.objects[live] = b"abcdefghijkl"
    server.app = app = ui.App(fake, stale=0)
    app.video_ahead.pool = pool = Later()
    app.runs("alpasim")  # keeps run.json
    same = {"Sec-Fetch-Site": "same-origin"}
    ask = lambda rng, key=done: request(server, "GET", f"/api/object?b=gpu&key={key}", {"Range": rng, **same})[1]  # noqa: E731
    assert ask("bytes=4-") == b"4567" and ask("bytes=2-", live) == b"cd"
    while pool.jobs:
        pool.run()
    got.clear()
    app.cache.note_throttle()
    assert ask("bytes=8-") == b"89" and ask("bytes=6-", live) == b"gh"
    assert got == [] and not pool.jobs


def test_a_shown_video_reads_ahead_before_its_play_and_the_page_polls_what_is_held(server, fake, monkeypatch):
    """/api/object/ahead (media.ahead_view) says how much is held, never the bytes, with the checks of /api/object."""
    monkeypatch.setattr(ui_media, "VIDEO_PART", 4)
    monkeypatch.setattr(ui_media, "AHEAD_OPEN", 1)
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    video = lambda **kw: kw["Key"].endswith(".mp4") and got.append(kw.get("Range"))  # noqa: E731
    monkeypatch.setattr(s3, "get_object", lambda **kw: video(**kw) or real(**kw))
    done, live = f"{P_SIM}aggregate/video.mp4", run_key("nurec", R_SFN, "render.mp4")
    s3.objects[done], s3.objects[live] = b"0123456789abcdefghij", b"abcdefghijkl"
    server.app = app = ui.App(fake, stale=0)
    app.video_ahead.pool = pool = Later()
    same = {"Sec-Fetch-Site": "same-origin"}
    poll = lambda key=done, start=True: json.loads(  # noqa: E731
        request(server, "GET", f"/api/object/ahead?b=gpu&key={key}{'&start=1' if start else ''}", same)[1]
    )
    ask = lambda rng: request(server, "GET", f"/api/object?b=gpu&key={done}", {"Range": rng, **same})[1]  # noqa: E731
    nothing = {"size": None, "held": None, "reading": False}
    assert poll() == nothing and not pool.jobs  # run.json not read: not known to be final
    app.runs("alpasim")  # keeps run.json
    assert ask("bytes=0-") == b"0123" and got == ["bytes=0-3"]
    assert poll() == {"size": 20, "held": 4, "reading": True} and len(pool.jobs) == 1  # part 0 is kept: from part 1
    pool.run()  # the read that ends starts the next one
    assert poll(start=False) == {"size": 20, "held": 8, "reading": True} and len(pool.jobs) == 1
    app.video_ahead._v[("gpu", done)]["seen"] -= ui_media.AHEAD_IDLE_S + 1
    pool.run()  # idle: no next read
    assert not pool.jobs
    assert poll(start=False) == {"size": 20, "held": 12, "reading": True} and len(pool.jobs) == 1  # a poll starts it
    pool.run()
    pool.run()
    assert poll(start=False) == {"size": 20, "held": 20, "reading": False} and not pool.jobs  # all held: no read runs
    assert [ask(f"bytes={a}-") for a in (4, 8, 12, 16)] == [b"4567", b"89ab", b"cdef", b"ghij"]
    assert got == [f"bytes={a}-{a + 3}" for a in (0, 4, 8, 12, 16)]  # each part read once
    # no page: the tick reads nothing, and drops a video idle for AHEAD_KEEP_S
    app.last_request = -math.inf
    assert not app.keep_warm_tick(time.monotonic()) and app.video_ahead.tracks(("gpu", done))
    assert not app.keep_warm_tick(time.monotonic() + ui_media.AHEAD_KEEP_S + 1)
    assert not app.video_ahead.tracks(("gpu", done))
    assert poll(key=live) == nothing and not pool.jobs
    r = request(server, "GET", f"/api/object/ahead?b=gpu&key={P_SIM}aggregate/metrics.json", same)[0]
    assert r.status == 403
    assert (
        request(server, "GET", f"/api/object/ahead?b=gpu&key={done}", {"Sec-Fetch-Site": "cross-site"})[0].status == 403
    )
    # turn=: the video's turn on the page (media.TURNS). Any other word is first
    request(server, "GET", f"/api/object/ahead?b=gpu&key={done}&start=1&turn=wait", same)
    assert app.video_ahead._v[("gpu", done)]["turn"] == "wait"
    request(server, "GET", f"/api/object/ahead?b=gpu&key={done}&turn=x", same)
    assert app.video_ahead._v[("gpu", done)]["turn"] == "first"


def test_a_shown_video_that_can_still_change_reads_ahead_from_the_end_of_its_first_answer(server, fake, monkeypatch):
    """The first answer (a Range from 0) sets where the read ahead starts, If-Match its ETag."""
    monkeypatch.setattr(ui_media, "VIDEO_PART", 4)
    monkeypatch.setattr(ui_media, "VIDEO_AHEAD", 2)
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    video = lambda **kw: kw["Key"].endswith(".mp4") and got.append((kw.get("Range"), "IfMatch" in kw))  # noqa: E731
    monkeypatch.setattr(s3, "get_object", lambda **kw: video(**kw) or real(**kw))
    live = run_key("nurec", R_SFN, "render.mp4")
    s3.objects[live] = b"abcdefghijkl"
    server.app = app = ui.App(fake, stale=0)
    app.video_ahead.pool = pool = Later()
    same = {"Sec-Fetch-Site": "same-origin"}
    poll = lambda: json.loads(  # noqa: E731
        request(server, "GET", f"/api/object/ahead?b=gpu&key={live}&start=1", same)[1]
    )
    ask = lambda rng: request(server, "GET", f"/api/object?b=gpu&key={live}", {"Range": rng, **same})[1]  # noqa: E731
    assert poll() == {"size": None, "held": None, "reading": False} and not pool.jobs  # no first answer
    assert ask("bytes=0-") == b"abcd" and not pool.jobs  # a Range from 0 only loads the start
    assert poll() == {"size": 12, "held": 4, "reading": True} and len(pool.jobs) == 2
    pool.run()
    assert poll() == {"size": 12, "held": 12, "reading": False}
    # the browser kept less of its first answer (metadata only): its Range ends where the parts held start
    assert ask("bytes=3-") == b"d" and ask("bytes=4-") == b"efgh"
    assert ask("bytes=6-") == b"gh"  # the browser stopped that read and asks again: the part taken answers again
    assert ask("bytes=9-") == b"jkl" and not pool.jobs
    assert got == [("bytes=0-3", False), ("bytes=4-7", True), ("bytes=8-11", True), ("bytes=3-3", False)]
    # shown for close to AHEAD_FIRST_S, then hidden past AHEAD_KEEP_S: each poll kept where the first answer ended
    ahead, v = app.video_ahead, ("gpu", live)
    ahead._first[v] = (*ahead._first[v][:3], ahead._first[v][3] - ui_media.AHEAD_FIRST_S + 1)
    poll()
    ahead._v[v]["seen"] -= ui_media.AHEAD_KEEP_S + 1
    ahead._first[v] = (*ahead._first[v][:3], ahead._first[v][3] - ui_media.AHEAD_KEEP_S - 1)
    ahead.sweep(time.monotonic())
    assert not ahead.tracks(v)
    assert poll() == {"size": 12, "held": 4, "reading": True} and len(pool.jobs) == 2
    pool.run()
    assert got[-2:] == [("bytes=4-7", True), ("bytes=8-11", True)]
    # Safari's first ask (bytes=0-1): the read ahead starts at the part after it
    ahead.clear()
    got.clear()
    assert ask("bytes=0-1") == b"ab" and poll() == {"size": 12, "held": 4, "reading": True}
    pool.run()
    assert got == [("bytes=0-1", False), ("bytes=4-7", True), ("bytes=8-11", True)]
    # the file changes after the first answer: If-Match refuses the reads ahead
    app.video_ahead.clear()
    got.clear()
    assert ask("bytes=0-") == b"abcd"
    s3.objects[live] = b"ABCDEFGHIJKL"
    poll()
    pool.run()
    assert poll() == {"size": 12, "held": 4, "reading": False}  # nothing past the first answer, and no read runs
    assert ask("bytes=4-") == b"EFGH"
    assert got == [("bytes=0-3", False), ("bytes=4-7", True), ("bytes=8-11", True), ("bytes=4-7", False)]
    # final after a relaunch under its ID wrote the file again: the Range reads S3, not the part read ahead
    pool.run()  # the part after, If-Match the answer before: held
    s3.objects[live] = b"0123456789ab"
    monkeypatch.setattr(app, "run_final", lambda where, key: True)
    assert ask("bytes=8-") == b"89ab" and app.video_parts.get(("gpu", live, 2))[0] == b"89ab"
    # then the read ahead starts at 0, without If-Match, also with parts of the file before held
    monkeypatch.setattr(app, "run_final", lambda where, key: False)
    app.video_ahead.clear()
    assert ask("bytes=0-") == b"0123" and poll() == {"size": 12, "held": 4, "reading": True}
    pool.run()
    monkeypatch.setattr(app, "run_final", lambda where, key: True)
    got.clear()
    poll()
    pool.run()
    assert got == [("bytes=0-3", False)]


def test_the_videos_read_ahead_share_the_budget():
    """A video that nothing asked for in AHEAD_IDLE_S gives up all of its parts."""
    part = ui_media.VIDEO_PART
    ahead = ui_media.Ahead(4 * part, Later())
    read = lambda s: (b"x" * part, 8 * part, None)  # noqa: E731
    held = lambda v: sorted(k[2] // part for k in ahead._d if k[:2] == v)  # noqa: E731
    a, b = ("gpu", "a.mp4"), ("gpu", "b.mp4")
    ahead.play(a, 0, 8 * part, None, read)
    assert held(a) == [0, 1, 2, 3]
    ahead.play(b, 0, 8 * part, None, read)
    assert held(a) == [0, 1] and held(b) == [0, 1]
    ahead._v[a]["seen"] -= ui_media.AHEAD_IDLE_S + 1
    ahead.play(b, 2 * part, 8 * part, None, read)
    assert held(a) == [] and held(b) == [0, 1, 2, 3]


def test_a_video_read_in_turn_takes_only_the_room_left_and_gives_way_to_the_others():
    """turn="more" is parts.js PREFETCH_MORE. A video that waits reads nothing ahead until a poll gives it a turn."""
    part = ui_media.VIDEO_PART
    ahead = ui_media.Ahead(4 * part, Later())
    sized = lambda n: lambda s: (b"x" * part, n * part, None)  # noqa: E731
    held = lambda v: sorted(k[2] // part for k in ahead._d if k[:2] == v)  # noqa: E731
    a, b, c, d = ("gpu", "a.mp4"), ("gpu", "b.mp4"), ("gpu", "c.mp4"), ("gpu", "d.mp4")
    ahead.play(d, 0, 8 * part, None, sized(8), turn="wait")
    ahead.play(d, part, 8 * part, None, sized(8))  # its browser's Range: it still waits
    assert held(d) == [] and ahead._v[d]["turn"] == "wait"
    ahead.play(a, 0, 2 * part, None, sized(2))
    ahead.play(b, 0, 8 * part, None, sized(8), turn="more")
    assert held(a) == [0, 1] and held(b) == [0, 1]  # the room that a leaves
    ahead.play(c, 0, part, None, sized(1))
    assert held(c) == [0] and held(b) == [0] and held(a) == [0, 1]  # b's last part gave way
    ahead.progress(b, "more")
    assert held(b) == [0] and held(a) == [0, 1] and held(c) == [0]  # no room left: it takes none of theirs
    ahead.progress(d)  # it plays: first, with its share
    assert held(d) and held(a) == [0, 1]
    # a seek gives up the parts before it for the read there
    e, f, pool = ("gpu", "e.mp4"), ("gpu", "f.mp4"), Later()
    ahead = ui_media.Ahead(4 * part, pool)
    ahead.play(e, 0, part, None, sized(1))
    ahead.play(f, 0, 8 * part, None, sized(8), turn="more")
    pool.run()  # read: the budget is full
    assert held(e) == [0] and held(f) == [0, 1, 2] and not pool.jobs
    ahead.play(f, 5 * part, 8 * part, None, sized(8))  # the Range keeps its turn
    assert held(f) == [5, 6, 7] and held(e) == [0]


def test_the_part_last_taken_counts_in_the_budget_and_gives_way_to_a_read_ahead():
    """A Range from inside that part answers from it again. It goes when its video is idle or swept."""
    part, pool = ui_media.VIDEO_PART, Later()
    ahead = ui_media.Ahead(2 * part, pool)
    read = lambda s: (b"x" * part, 8 * part, "E")  # noqa: E731
    a, b = ("gpu", "a.mp4"), ("gpu", "b.mp4")
    ahead.play(a, part, 8 * part, "E", read)
    pool.run()
    assert ahead.take((*a, part)) and ahead.take((*a, part))  # taken, then once more from the part last taken
    ahead.play(a, 2 * part, 8 * part, "E", read)  # parts 2 (held) and 3 (to read) in a budget of 2
    assert len(pool.jobs) == 1 and a not in ahead._last
    pool.run()
    assert ahead.take((*a, 2 * part)) and a in ahead._last
    ahead._v[a]["seen"] -= ui_media.AHEAD_IDLE_S + 1
    ahead.play(b, 0, 8 * part, "E", read)  # a is idle: its parts and its part last taken go
    assert a not in ahead._last
    pool.run()
    assert ahead.take((*b, 0)) and b in ahead._last
    ahead.sweep(time.monotonic() + ui_media.AHEAD_KEEP_S + 1)
    assert not ahead._last and not ahead._d


def test_the_video_cache_holds_its_budget_and_reads_its_size_from_the_environment():
    parts = ui_media.Parts(6)
    parts.put("a", b"1234", 10)
    parts.put("b", b"5678", 10)
    assert parts.get("a") is None and parts.get("b") == (b"5678", 10)
    parts.put("c", b"1234567")  # larger than the budget: not kept
    assert parts.get("c") is None and parts.get("b")
    env = ui_media.VIDEO_CACHE_ENV
    assert [ui_media.video_cache_mb(e) for e in ({}, {env: "0"}, {env: " 64 "}, {env: "lots"}, {env: "-1"})] == [
        ui_media.VIDEO_CACHE_MB,
        0,
        64,
        ui_media.VIDEO_CACHE_MB,
        ui_media.VIDEO_CACHE_MB,
    ]


# run.js outputVideos and the player's choice (driveResult, outputSection): the video it starts on, {b, key}
LEAD_VIDEO_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const one = (re) => { const m = re.exec(js); if (!m) throw new Error(`not in run.js: ${re}`); return m[0]; };
const code = [/^const isObj = .*$/m, /^const objs = .*$/m, /^const isLamp = .*$/m, /^const rowNote = [\s\S]*?;$/m,
  /^function outputVideos\(b, r, dir\) \{[\s\S]*?\n\}$/m].map(one).join("\n");
const outputVideos = new Function(`${code}; return outputVideos;`)();
const drive = [/^  const rel = \(x\) => \(x\.key\.startsWith\(prefix\).*$/m,
  /^  const v = \(st\.first && .*$/m].map(one);
const gym = [/^  const gym = \(x\) => \(dir === "alpagym".*$/m, /^  if \(vids\.some\(gym\)\) vids = .*$/m].map(one);
const pick = new Function("outputVideos", `return (b, r, dir) => {
  let vids = outputVideos(b, r, dir);
  const st = r.results && r.results.stats, prefix = r.prefix || "";
  if (st) { ${drive.join("\n")}; return v; }
  ${gym.join("\n")}
  return vids[0];
};`)(outputVideos);
const first = (b, r, d) => { const v = pick(b, r, d); return v ? {b: v.b, key: v.key} : null; };
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map(([b, r, d]) => first(b, r, d))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_warm_picks_the_lead_video_that_the_run_page_plays_first(fake, tmp_path):
    """Inputs and context never lead, rejected/ comes last, the front camera and the colour render come first."""
    app = ui.App(fake)
    app.runs("alpasim")
    v = lambda key: {"key": key, "kind": "video"}  # noqa: E731
    base = "runs/stage=x/run_id=r/"
    cases = [
        ["gpu", app.run("alpasim", R_SIM), "alpasim"],
        [
            "gpu",
            {
                "files": [v(base + "a.mp4"), v(base + "b.mp4")],
                "run_json": {"outputs": [{"uri": f"s3://bkt/{base}b.mp4"}, {"uri": "s3://bkt/elsewhere.mp4"}]},
            },
            "x",
        ],
        [
            "gpu",
            {
                "files": [v(base + "in.mp4"), v(base + "out.mp4")],
                "results": {
                    "blocks": [
                        {
                            "items": [
                                {
                                    "files": [
                                        {**v(base + "in.mp4"), "button": "Play input"},
                                        {**v(base + "out.mp4"), "button": "Play output"},
                                    ],
                                    "status": {"word": "Pass"},
                                }
                            ]
                        }
                    ]
                },
            },
            "transfer",
        ],
        ["gpu", {"files": [v(base + "c.mp4")], "captions": {"clips": [{"key": base + "c.mp4"}]}}, "curate"],
        ["restricted", {"files": [], "main_video": {"b": "lake", "key": "anonymised/d/a.mp4"}}, "anonymise"],
        [
            "gpu",
            {
                "files": [
                    v(base + "quality/val/input_rgb-cam.mp4"),
                    v(base + "quality/val/pred_distance-cam.mp4"),
                    v(base + "quality/val/pred_rgb-cam.mp4"),
                ]
            },
            "nurec",
        ],
        [
            "gpu",
            {
                "files": [
                    v(base + "inputs/a.mp4"),
                    v(base + "rejected/b.mp4"),
                    v(base + "camera_front_wide.mp4"),
                    v(base + "d.mp4"),
                ]
            },
            "alpagym",
        ],
        [
            "gpu",
            {
                "prefix": base,
                "files": [v(base + "videos/s/r0/a.mp4"), v(base + "videos/s/r1/a.mp4")],
                "results": {"stats": {"first": "videos/s/r1/a.mp4"}},
            },
            "alpasim",
        ],
        ["gpu", {"prefix": base, "files": [v(base + "videos/s/r0/a.mp4")], "results": {"stats": {}}}, "alpasim"],
        [
            "gpu",
            {
                "files": [
                    v(base + "step_000100/rollout_0.mp4"),
                    v(base + "step_000800/rollout_0.mp4"),
                    v(base + "step_000800/rollout_1.mp4"),
                ]
            },
            "alpagym",
        ],
        ["gpu", {"files": [v(base + "inputs/a.mp4"), {"key": base + "x.json", "kind": "text"}]}, "alpagym"],
    ]
    want = [ui_media.lead_video(b, r, d) for b, r, d in cases]
    assert want[0] == {"b": "gpu", "key": f"{P_SIM}aggregate/video.mp4"} and want[-1] is None
    assert want[5] == {"b": "gpu", "key": base + "quality/val/pred_rgb-cam.mp4"}
    assert want[6] == {"b": "gpu", "key": base + "camera_front_wide.mp4"}
    assert want[7] == {"b": "gpu", "key": base + "videos/s/r1/a.mp4"}  # the worst rollout, the review's first row
    assert want[8] == {"b": "gpu", "key": base + "videos/s/r0/a.mp4"}
    assert want[9] == {"b": "gpu", "key": base + "step_000800/rollout_0.mp4"}  # the last training step
    script = tmp_path / "lead.mjs"
    script.write_text(LEAD_VIDEO_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == want


def test_moov_at_reads_the_top_level_boxes_of_a_video_s_start():
    box = lambda kind, size, body=b"": size.to_bytes(4, "big") + kind + body  # noqa: E731
    ftyp = box(b"ftyp", 16, b"isom" + bytes(4))
    head = ftyp + box(b"mdat", 1000) + bytes(8)
    assert ui_media.moov_at(head, 2000) == 16 + 1000  # mdat first: moov after it
    assert ui_media.moov_at(ftyp + box(b"moov", 100), 2000) is None  # moov first
    assert ui_media.moov_at(head, 1016) is None  # mdat to the end: no moov after it
    large = ftyp + (1).to_bytes(4, "big") + b"mdat" + (5000).to_bytes(8, "big")
    assert ui_media.moov_at(large, 9000) == 16 + 5000  # a 64-bit size
    for bad in (ftyp + box(b"mdat", 0), ftyp + box(b"free", 4), box(b"ftyp", 400), ftyp[:12], b""):
        assert ui_media.moov_at(bad, 9000) is None


def test_the_keep_warm_tick_warms_the_lead_video_of_the_newest_final_runs(fake, monkeypatch):
    """A warm reads part 0 of the lead video and, when mdat comes first, the part with moov. It takes at most half of
    the video cache, and nothing with the cache off or while AWS throttles."""
    monkeypatch.setattr(ui_media, "VIDEO_PART", 32)
    s3, got, pages = fake.s3["gpu"], [], []
    real = s3.get_object
    video = lambda **kw: kw["Key"].endswith(".mp4") and got.append((kw["Key"], kw.get("Range")))  # noqa: E731
    monkeypatch.setattr(s3, "get_object", lambda **kw: video(**kw) or real(**kw))
    box = lambda kind, size, body=b"": size.to_bytes(4, "big") + kind + body  # noqa: E731
    tail = box(b"ftyp", 16, b"isom" + bytes(4)) + box(b"mdat", 48, bytes(40)) + box(b"moov", 16, bytes(8))  # 80 bytes
    lead = f"{P_SIM}aggregate/video.mp4"
    s3.objects[lead] = tail
    app = ui.App(fake)
    real_run = app.run
    monkeypatch.setattr(app, "run", lambda d, rid, where="gpu": pages.append((d, rid)) or real_run(d, rid, where))
    ranges = lambda key=lead: [r for k, r in got if k == key]  # noqa: E731
    tick = lambda: app.keep_warm_tick(time.monotonic())  # noqa: E731
    assert not tick() and got == [] and pages == []  # the page never asked
    app.touch()
    assert tick()
    assert ("alpasim", R_SIM) in pages and sorted(ranges()) == ["bytes=0-31", "bytes=64-95"]
    assert app.video_parts.get(("gpu", lead, 0)) and app.video_parts.get(("gpu", lead, 2))
    warmed = len(pages)
    tick()
    assert len(pages) == warmed  # none again
    rid = ru("warm-later", 0)
    s3.objects[run_key("alpasim", rid, "run.json")] = run_json("alpasim", rid)
    s3.objects[run_key("alpasim", rid, "aggregate/video.mp4")] = tail
    app.cache.clear()  # the stage's listing read again
    tick()
    assert pages[warmed:] == [("alpasim", rid)] and ranges(run_key("alpasim", rid, "aggregate/video.mp4"))
    app.forget_videos()
    assert app.video_parts.get(("gpu", lead, 0)) is None
    del s3.objects[run_key("alpasim", rid, "aggregate/video.mp4")]
    for budget, want in ((64, ["bytes=0-31"]), (0, [])):  # half of 64: part 0 only. Off: no run page either
        app.video_parts = ui_media.Parts(budget)
        app.forget_videos()
        got.clear()
        n = len(pages)
        tick()
        assert ranges() == want and (len(pages) > n) == bool(budget), budget
    app.video_parts = ui_media.Parts(1 << 20)
    app.forget_videos()
    app.cache.note_throttle()
    n = len(pages)
    assert not tick() and app.warm_videos() == 0 and len(pages) == n


def test_the_video_warm_stops_when_the_page_closes_during_a_tick(fake, monkeypatch):
    """Use in KEEP_WARM_S is checked before each run. A run that it skips is not a try: the next tick in use warms it."""
    app, pages = ui.App(fake), []
    app.warm_pool = store_lib.CtxPool(max_workers=1)  # one run after the other
    real_run = app.run

    def closes(d, rid, where="gpu"):
        pages.append((d, rid))
        app.last_request = -math.inf  # the page closes while the first run page is read
        return real_run(d, rid, where)

    monkeypatch.setattr(app, "run", closes)
    app.touch()
    assert app.keep_warm_tick(time.monotonic()) and len(pages) == 1 and app.video_warm.tries == {}
    monkeypatch.setattr(app, "run", lambda d, rid, where="gpu": pages.append((d, rid)) or real_run(d, rid, where))
    app.touch()
    app.keep_warm_tick(time.monotonic())
    assert len(pages) > 2 and len(set(pages)) == len(pages) and app.video_warm.runs == set(pages)


def test_a_lineage_walk_takes_each_stage_s_run_list_once(fake):
    """A pass over every list for each run costs hundreds of ms of CPU on a busy account."""
    gpu = fake.s3["gpu"].objects
    root = ru("lin-root", -5)
    gpu[run_key("nurec", root, "run.json")] = run_json("nurec", root)
    for i in range(3):
        g, a = ru(f"lin-g{i}", -4), ru(f"lin-a{i}", -3)
        gpu[run_key("alpagym", g, "run.json")] = run_json("alpagym", g, parents=[("nurec", root)])
        gpu[run_key("alpasim", a, "run.json")] = run_json("alpasim", a, parents=[("alpagym", g)])
    app = ui.App(fake)
    listed, real = [], app.runs
    app.runs = lambda d, *a, **kw: listed.append(d) or real(d, *a, **kw)
    down = app.lineage("gpu", "nurec", root)["down"]
    assert [sorted({r["dir"] for r in lv["runs"]}) for lv in down] == [["alpagym"], ["alpasim"]]
    assert [len(lv["runs"]) for lv in down] == [3, 3]
    assert "alpasim" in listed and len(listed) == len(set(listed))


def test_a_running_execution_s_history_is_read_once_then_only_what_follows(fake, monkeypatch):
    """Its page reads it every 10 s. New events that do not join the kept ones read the whole history."""
    events, calls = [], []

    def history(executionArn, maxResults, includeExecutionData, reverseOrder=False, nextToken=None):
        calls.append("new" if reverseOrder else "all")
        evs, start = events[::-1] if reverseOrder else events, int(nextToken or 0)
        more = start + maxResults < len(evs)
        return {"events": evs[start : start + maxResults], **({"nextToken": str(start + maxResults)} if more else {})}

    def enter(*names):
        n = len(events)
        events.extend(
            {"id": n + i, "type": "TaskStateEntered", "timestamp": T0, "stateEnteredEventDetails": {"name": s}}
            for i, s in enumerate(names, 1)
        )

    sfn = fake.others["stepfunctions"]
    monkeypatch.setattr(sfn, "get_execution_history", history)
    arn = next(x["executionArn"] for xs in sfn.executions.values() for x in xs if x["name"] == R_SFN)
    app = ui.App(fake, stale=0)

    def states():
        app.cache.expire(("execution", arn), 0)  # past its 10 s
        calls.clear()
        return [s["state"] for s in app.execution(arn)["states"]]

    enter("Launch", "Poll")
    assert states() == ["Launch", "Poll"] and calls == ["all"]
    enter("Wait")
    assert states() == ["Launch", "Poll", "Wait"] and calls == ["new"]
    assert states() == ["Launch", "Poll", "Wait"] and calls == ["new"]  # nothing new: one short read
    enter(*(f"S{i}" for i in range(150)))
    got = states()
    assert len(got) == 153 and got[3] == "S0" and calls == ["new", "new"]  # 100 for each page, newest first
    monkeypatch.setattr(sfn_lib, "HISTORY_MAX", 200)
    enter(*(f"T{i}" for i in range(300)))  # more than HISTORY_MAX new: the newest 200 do not join the kept 153
    assert len(states()) == 453 and calls == ["new", "new", "all"]
    assert len(states()) == 453 and calls == []  # HISTORY_MAX or more: not read again


def test_a_run_page_reads_its_result_files_at_once(fake):
    """On page_pool: the first file's read waits here until another file reads too."""
    fake.s3["gpu"].objects[run_key("nurec", R_DONE, "quality.json")] = json.dumps({"psnr": 30.0}).encode()
    app, seen, waited, other = ui.App(fake), [], [], threading.Event()
    real = app.read_result

    def read(where, key):
        seen.append(key.rsplit("/", 1)[-1])
        if len(seen) == 1:
            waited.append(other.wait(5))
        else:
            other.set()
        return real(where, key)

    app.read_result = read
    assert app.run("nurec", R_DONE)["results"] and sorted(seen) == ["quality.json", "run.json"] and waited == [True]


def test_an_ended_run_s_csv_that_cannot_be_charted_is_read_once(fake, monkeypatch):
    """The Chart button reads each CSV's head. A running run's CSV is read again after a minute."""
    s3, got = fake.s3["gpu"], []
    real = s3.get_object
    is_csv = lambda **kw: kw["Key"].endswith(".csv") and got.append(kw["Key"])  # noqa: E731
    monkeypatch.setattr(s3, "get_object", lambda **kw: is_csv(**kw) or real(**kw))
    flat = run_key("nurec", R_DONE, "notes.csv")
    s3.objects[flat] = b"only one column\nno numbers\n"
    app = ui.App(fake, stale=0)

    def page(rid=R_DONE):
        app.run("nurec", rid)
        with app.cache._lock:  # a minute later
            for k, v in list(app.cache._d.items()):
                if k[0] == "chart":
                    app.cache._d[k] = (v[0] - 61, *v[1:])

    page()
    assert got == [flat]
    page()
    assert got == [flat]  # kept
    assert app.chart_header("gpu", flat, live=True, sig=(1,)) is None and got == [flat, flat]
    assert app.chart_header("gpu", flat, live=True, sig=(1,)) is None and got == [flat, flat]  # within the minute
    with app.cache._lock:
        k = next(k for k in app.cache._d if k[0] == "chart" and k[-1] == 1)
        app.cache._d[k] = (app.cache._d[k][0] - 61, *app.cache._d[k][1:])
    assert app.chart_header("gpu", flat, live=True, sig=(1,)) is None and got == [flat, flat, flat]  # running: a minute


def test_a_running_run_s_page_takes_the_line_s_list_of_its_stage(fake, monkeypatch):
    """The page reloads every 15 s. Last output and the execution's run take the line's copy (shared_reads)."""
    seen = []
    for s3 in (fake.s3["gpu"], fake.s3["lake"]):
        for op in ("list_objects_v2", "get_object", "head_object"):
            real = getattr(s3, op)
            log = lambda real: lambda **kw: seen.append(kw.get("Prefix") or kw["Key"]) or real(**kw)  # noqa: E731
            monkeypatch.setattr(s3, op, log(real))
    app = ui.App(fake)

    def page(later):
        with app.cache._lock:  # later seconds after the reads before
            for k, v in list(app.cache._d.items()):
                app.cache._d[k] = (v[0] - later, *v[1:])
        seen.clear()
        last = app.run("nurec", R_SFN)["io"]["last"]["id"]
        end = time.monotonic() + 5
        while app.cache._reading and time.monotonic() < end:  # the reads in the background
            time.sleep(0.01)
        # only the stage's run list reads these: the catalogue's days and a direct running run
        return last, sum(k.startswith("catalog/runs/") and k.endswith("/") or R_DIRECT in k for k in seen)

    first = page(0)
    assert first[0] == R_DONE and first[1] > 0
    assert page(20) == (R_DONE, 0) and page(20) == (R_DONE, 0)
    assert page(20) == first  # 60 s after its read, past SHARED_S


def test_the_cache_page_reads_both_sides_at_once_and_keeps_their_images_until_a_newer_build_ends():
    """Only a fill pushes the Curator, NuRec and scenario images: their answers stay until a newer build of their side
    ends. AlpaSim runs push and PhysicalAiAutoIngest makes the caption repository: those answers stay 30 s."""
    img = cache_lib.manifest()["lake"]["images"]["caption"]
    gpu_b, lake_b = cache_build(3, "SUCCEEDED"), cache_build(5, "SUCCEEDED", project=LAKE_CACHE_PROJECT)
    aws = cache_aws([gpu_b], lake={"builds": [lake_b], "tag": img["tag"], "caption": [img["tag"]]})
    cb, ecr = aws.others["codebuild"], aws.others["ecr"]
    # each side's listing waits for the other's: read in turn, the page fails
    both, listed = threading.Barrier(2, timeout=5), cb.list_builds_for_project
    cb.list_builds_for_project = lambda **kw: (both.wait(), listed(**kw))[1]
    app = ui.App(aws, stale=0)
    app.cache_view()
    cb.list_builds_for_project = listed
    gpu = {ui.ALPASIM_REPO, ui.CURATOR_REPO, *(r for _, r in ui.NUREC_REPOS), ui.SCENARIO_REPO}
    assert set(ecr.repos) == {*gpu, img["repo"]}

    def reads():  # a minute later: the repositories described again
        with app.cache._lock:
            for k, v in list(app.cache._d.items()):
                app.cache._d[k] = (v[0] - 61, *v[1:])
        ecr.repos.clear()
        app.cache_view()
        return set(ecr.repos)

    every, gpu = {ui.ALPASIM_REPO, img["repo"]}, {*gpu, img["repo"]}  # read again each 30 s, and the GPU side's
    assert reads() == every
    cb.builds.insert(0, cache_build(4, "IN_PROGRESS", "BUILD", end=False))  # a fill of the GPU side runs
    assert reads() == gpu and reads() == gpu
    cb.builds[0] = cache_build(4, "SUCCEEDED")  # it ends
    assert reads() == gpu and reads() == every
    # FILL=all (started last, so the newest) ends while its NuRec build runs
    cb.builds[0:0] = [cache_build(7, "SUCCEEDED"), cache_build(6, "IN_PROGRESS", "BUILD", end=False)]
    assert reads() == gpu and reads() == gpu
    cb.builds[1] = cache_build(6, "SUCCEEDED")  # the NuRec build ends after it
    assert reads() == gpu and reads() == every


def test_qc_says_what_it_writes_with_the_jobs_that_are_off(fake):
    # the fixture's anonymise queue is off
    qc = ui.App(fake).step("qc")
    assert "Anonymise jobs are off" in " ".join(qc["notes"]) and "blurred" not in qc["writes"]
    assert qc["hint"].startswith("Runs by itself when a camera video lands in raw/.")
    fake.ssm.params["/pai-auto/ingest/anonymise-job-queue"] = "pai-auto-anonymise"
    assert "a blurred copy" in ui.App(fake).step("qc")["writes"]


def test_activity_reads_only_its_window_gives_a_running_run_s_last_update_and_no_500_without_credentials(
    fake, monkeypatch
):
    """A running run's last update is its newest run.json timing. No credentials: it answers as /api/health does."""
    import botocore.exceptions

    now = T0 + dt.timedelta(days=1, hours=3)
    old, live = ulid_run(41, hours=-24 * 40), ulid_run(42, hours=-2)
    fake.s3["gpu"].objects[run_key("nurec", old, "run.json")] = run_json("nurec", old)
    doc = {
        **json.loads(run_json("nurec", live, "RUNNING", started="2026-10-31T07:00:00Z")),
        # the newest, not the last, and in UTC: the page reads a time without an offset as local time
        "timings": [{"at": "2026-10-31T12:00:00+01:00"}, {"t_s": 0, "at": "2026-10-31T07:00:00Z", "phase": "start"}],
    }
    fake.s3["gpu"].objects[run_key("nurec", live, "run.json")] = json.dumps(doc).encode()
    s3, seen = fake.s3["gpu"], []
    for name in ("list_objects_v2", "get_object", "head_object"):
        real = getattr(s3, name)
        monkeypatch.setattr(
            s3, name, lambda *a, _r=real, **kw: (seen.append(kw.get("Prefix") or kw.get("Key") or ""), _r(*a, **kw))[1]
        )
    a = ui.App(fake).activity(14, now=now)
    assert seen and not [k for k in seen if old in k or f"dt={layout.run_dt(old)}" in k], seen
    item = next(i for i in a["items"] if i["status"] == "RUNNING" and i["time"] == doc["started"])
    assert item["updated"] == "2026-10-31T11:00:00Z"

    for err, said in (
        (botocore.exceptions.NoCredentialsError(), "NoCredentialsError"),
        (botocore.exceptions.ProfileNotFound(profile="nope"), "ProfileNotFound"),
        (ClientError("InvalidAccessKeyId"), "InvalidAccessKeyId"),  # S3's answer to a deleted access key
    ):

        def no_creds(*_a, _e=err, **_k):
            raise _e

        app = ui.App(fake)
        monkeypatch.setattr(app, "runs", no_creds)
        a = app.activity(14, now=now)
        assert a["connected"] is False and a["items"] == [] and a["error"] == said
    monkeypatch.setattr(app, "runs", lambda *_a, **_k: 1 / 0)  # any other failure stays an error
    with pytest.raises(ZeroDivisionError):
        app.activity(14, now=now)


RUNNING_NOTE_JS = r"""
import fs from "node:fs";
const dom = await import(process.argv[3]);
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("function runningNote");
const seriesOf = new Function("stateOf", `${/^const seriesOf = .*$/m.exec(js)[0]}; return seriesOf;`)(dom.stateOf);
const note = new Function("seriesOf", "ago", `${js.slice(at, js.indexOf("\n}\n", at) + 3)}; return runningNote;`)(
  seriesOf, dom.ago);
const items = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify([note(items), note(items.slice(0, 1)), note([]), note(items.slice(1, 2))]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_activity_count_says_how_many_run_and_their_newest_and_oldest_update(tmp_path):
    """js/graphs.js runningNote: the range shows a run gone quiet. It sorts by time: as strings, mixed offsets (Z,
    +00:00, -05:00) sort wrong."""
    now = dt.datetime.now(dt.timezone.utc)
    iso = lambda m: (now - dt.timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    at = lambda m, tz: (now - dt.timedelta(minutes=m)).astimezone(tz).isoformat(timespec="seconds")  # noqa: E731
    items = [
        {"status": "RUNNING"},
        {"status": "RUNNING", "updated": at(5, dt.timezone(dt.timedelta(hours=-5)))},
        {"status": "RUNNING", "updated": iso(50)},
        {"status": "RUNNING", "updated": at(30, dt.timezone.utc)},  # +00:00
        {"status": "SUCCEEDED", "updated": iso(1)},
    ]
    script = tmp_path / "note.mjs"
    script.write_text(RUNNING_NOTE_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "graphs.js"), (js / "dom.js").as_uri()],
        input=json.dumps(items),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        ", 4 running, last updates 5\u00a0min to 50\u00a0min ago",
        ", 1 running",
        "",
        ", 1 running, last update 5\u00a0min ago",
    ]


def test_a_published_run_s_page_reads_now_from_its_log_and_lists_its_workers_logs(fake):
    """Now is the last [PHASE +Ns] line of <stage>.log. Worker logs under logs/<run>/ are the page's Other logs."""
    d, rid = "ext7-grpo", ulid_run(43)
    base = layout.run_prefix(d, rid, "artifacts")
    gpu = fake.s3["gpu"].objects
    gpu[base + "run.json"] = run_json(d, rid, "RUNNING")
    gpu[base + f"{d}.log"] = b"header\n[PHASE +60s] round 1: training\n[PHASE +900s] round 2: held-out 31/40\n"
    gpu[base + "logs/train-0/cmd-1.log"] = b"step 7\n"
    view = ui.App(fake).run(d, rid)
    assert view["phase_now"] == "round 2: held-out 31/40"
    others = [o["key"] for o in view["files"] if o["kind"] == "text" and o["key"].endswith(".log")]
    assert base + "logs/train-0/cmd-1.log" in others and view["log_key"] == base + f"{d}.log"
