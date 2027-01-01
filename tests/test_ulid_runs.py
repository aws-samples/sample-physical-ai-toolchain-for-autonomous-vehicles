"""ULID run IDs in the readers of the CLI and the UI, offline with fake AWS clients (tests/aws_fakes.py)."""

from __future__ import annotations

import datetime as dt
import json
import re

from aws_fakes import ACCOUNT, MS, NUREC_SM, T0, FakeAws, FakeEC2, run_json, sample_aws, P_DONE, R_DIRECT, R_DONE
from click.testing import CliRunner
from helpers import ui_namespace

from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws, hints, prefixes, repo
from pipeline_cli.lib import desktop
from pipeline_cli.lib.reader import Reader

ui = ui_namespace()
layout, rc = repo.layout(), repo.run_catalog()


def ulids(n: int) -> list[str]:
    """n run IDs of T0, one ms apart (their time is T0 to the second)."""
    return [layout.new_run_id(int(T0.timestamp() * 1000) + i) for i in range(n)]


def _register(run_id, stage="nurec", **kw) -> dict:
    """The register record of a `launch <stage>` run on EC2. kw replaces a value."""
    values = dict(
        stage=stage,
        job=stage,
        region="us-east-2",
        launcher="bin/run-gpu.sh",
        command=f"launch {stage}",
        backend="ec2",
        wait_min=60,
    )
    return rc.register_record(run_id, **{**values, **kw})


def _pai(*words):
    return CliRunner().invoke(cli.root, [*words, "--region", "us-east-2"])


def test_a_ulid_run_is_merged_from_the_instances_of_its_run_id_tag():
    # The newest running instance is the relaunch. The SfnExecution tag: Step Functions launched it
    fake = sample_aws()
    live, again, task = ulids(3)
    first, second = "i-0aaaaaa1", "i-0bbbbbb2"  # 8-hex IDs (the hygiene scan flags 17-hex ones)
    gpu = fake.s3["gpu"].objects
    gpu[layout.run_prefix("nurec", live) + "output/a.txt"] = b"x"
    gpu[layout.run_prefix("nurec", again) + "run.json"] = json.dumps(
        {
            "stage": "nurec",
            "run_id": again,
            "status": "FAILED",
            "started": "2026-10-30T09:00:00Z",
            "params": {},
            "compute": {"attempt": 1},
        }
    ).encode()
    gpu[layout.run_prefix("nurec", task) + "nurec.log"] = b"x"
    fake.others["ec2"] = FakeEC2(
        tagged={
            live: [{"InstanceId": "i-0ccccc03", "State": {"Name": "running"}}],
            R_DIRECT: [{"InstanceId": "i-0eeeeee5", "State": {"Name": "running"}}],
            again: [
                {"InstanceId": second, "State": {"Name": "running"}, "LaunchTime": T0 + dt.timedelta(minutes=25)},
                {
                    "InstanceId": first,
                    "State": {"Name": "terminated"},
                    "LaunchTime": T0,
                    "StateReason": {"Code": "Server.SpotInstanceTermination"},
                },
            ],
            task: [
                {
                    "InstanceId": "i-0dddddd4",
                    "State": {"Name": "running"},
                    "Tags": [
                        {
                            "Key": "SfnExecution",
                            "Value": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-stage-nurec:{task}",
                        }
                    ],
                }
            ],
        }
    )
    app = ui.App(fake)
    runs = {r["run_id"]: r for r in app.runs("nurec")}
    r = runs[live]
    assert (r["status"], r["backend"], r["instance_id"], r["time"]) == (
        "RUNNING",
        "ec2",
        "i-0ccccc03",
        "2026-10-30T09:00:00Z",
    )
    r = runs[again]
    assert (r["status"], r["instance_id"], r["relaunched_as"], r["relaunch_reason"]) == (
        "RUNNING",
        first,
        second,
        "Server.SpotInstanceTermination",
    )
    assert runs[task]["backend"] == "sfn" and runs[R_DIRECT]["backend"] == "ec2"
    page = app.run("nurec", again)
    assert page["console"]["ec2"].endswith(f"instanceId={first}") and page["console"]["ec2_relaunch"].endswith(second)
    assert prefixes.parse_ref(f"nurec/{live.upper()}") == ("nurec", live)  # the CLI takes any letter case


def test_the_run_page_shows_the_register_record_and_refuses_one_that_names_another_run():
    # Readers trust keys: a record whose run or stage is not its key and folder is not used
    fake = sample_aws()
    rid, other, wrong = ulids(3)
    for run_id, rec in (
        (rid, _register(rid, label="exp-1")),
        (other, _register(rid)),  # the record of another run
        (wrong, _register(wrong, "alpasim")),  # of another stage
    ):
        fake.s3["gpu"].objects[layout.run_prefix("nurec", run_id) + "run.json"] = run_json("nurec", run_id)
        fake.s3["lake"].objects[layout.key_for("register", run_id=run_id)] = json.dumps(rec).encode()
    app = ui.App(fake)
    page = app.run("nurec", rid)
    reg = page["register"]
    assert (reg["record"]["label"], reg["record"]["allocator"]["command"]) == ("exp-1", "launch nurec")
    assert reg["uri"] == f"s3://lake-bucket/{reg['key']}" and page["info"]["backend"] == "ec2"  # Via from the record
    for run_id, why in ((other, "which is not its key"), (wrong, "not runs/nurec/")):
        reg = app.run("nurec", run_id)["register"]
        assert "record" not in reg and why in reg["error"], reg
    assert "register" not in app.run("nurec", R_DONE)  # a run without a register record


def test_the_copies_of_the_ulid_rule_are_the_layout_s():
    # These files cannot load stacks/layout.py. A run ID goes into S3 keys: each copy matches a whole ID only
    rule = layout.RUN_ID_RE.pattern.removeprefix("^").removesuffix("$")
    assert repo.load("bin/lib/search_generate.py").SEARCH_RUN_ID.pattern == rule  # its tests run it alone
    copy = re.compile(r"(?:\[[^\]\s]+\])+\{2[56]\}")  # a ULID-shaped run of character classes
    r = re.escape(rule)
    # ^ID$, a pipeline name ^(<name>-)ID$, or a Python fullmatch of the ID
    whole = re.compile(rf'\^{r}\$|\^\(\[a-z\]\[a-z-\]\*-\)\(?{r}\)?\$|fullmatch\(r?"{r}"')
    # One check less is an ID that reaches a key, a path or a request unchecked
    checks = {
        "bin/pipeline-ui/js/parts.js": 2,  # a run ID, a pipeline execution name
        "bin/pipeline-ui/js/router.js": 1,  # a pipeline execution name
        "bin/search.sh": 1,  # SEARCH_RUN_RE
        "bin/pipeline-run.sh": 3,  # SEARCH_RUN_RE, the pipeline ID, the run ID
        "scripts/desktop/bin/pai-fiftyone": 2,  # the RUN_ID= line of bin/search.sh, a pipeline's child run IDs
        "scripts/hyperpod/sfn_inbox.sh": 3,  # the cancel, request and job file names
        "scripts/hyperpod/sbatch_alpagym.sh": 2,  # the PAI_REQUEST name, the request's run_id
    }
    for path, n in checks.items():
        text = (repo.ROOT / path).read_text()
        copies = copy.findall(text)
        assert copies == [rule] * n, f"{path}: {n} checks of the layout's ULID rule expected, found {copies}"
        assert len(whole.findall(text)) == n, f"{path}: a check of the ULID rule matches part of an ID"


def test_pipeline_show_lists_the_child_runs_that_the_execution_input_names(monkeypatch):
    """The pipeline ID is the end of its name and gives its time."""
    from pipeline_cli.lib import runs as lib_runs

    fake = sample_aws()
    pid, r0, r1 = ulids(3)
    name = f"transfer-{pid}"
    sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-transfer"
    fake.ssm.params["/pai-auto/orchestration/transfer-state-machine-arn"] = sm
    fake.others["stepfunctions"].executions[sm] = [
        {
            "name": name,
            "status": "SUCCEEDED",
            "startDate": T0,
            "executionArn": sm.replace(":stateMachine:", ":execution:") + f":{name}",
            "input": json.dumps(
                {
                    "jobs": [
                        {"clips": "s3://gpu-bucket/clips/d1/a.mp4", "run_id": r0},
                        {"clips": "s3://gpu-bucket/clips/d1/b.mp4", "run_id": r1},
                    ]
                }
            ),
        }
    ]
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    arn = sm.replace(":stateMachine:", ":execution:") + f":{name}"
    r = _pai("pipeline", "show", arn)
    assert r.exit_code == 0, r.output
    assert f"pipeline_id: {pid}" in r.output and [ln for ln in r.output.splitlines() if ln.startswith("  run  ")] == [
        f"  run  transfer 0  transfer/{r0}",
        f"  run  transfer 1  transfer/{r1}",
    ]
    assert lib_runs.name_time(name) == "2026-10-30T09:00:00Z"


def test_a_ulid_search_takes_its_status_from_its_result_or_the_instance_of_its_run_id_tag():
    # Without result.json a search runs while its instance runs, and has no result once it terminated. A runtime
    # search's Started via comes from its register record
    fake = sample_aws()
    live, gone, rt = ulids(3)
    lake, now = fake.s3["lake"].objects, dt.datetime.now(dt.timezone.utc)
    for rid in (live, gone):
        lake[layout.run_prefix("search-query", rid) + "query.log"] = b"[PHASE +2s] fetch search code\n"
    lake[layout.run_prefix("search-query", rt) + "result.json"] = json.dumps(
        {"query": "rain", "k": 3, "mode": "hybrid", "hits": [], "run_id": rt, "backend": "runtime"}
    ).encode()
    rec = _register(
        rt, "search-query", launcher="bin/search.sh", command="search query", backend="runtime", wait_min=10
    )
    lake[layout.key_for("register", run_id=rt)] = json.dumps(rec).encode()
    head = fake.s3["lake"].head_object  # logs written minutes ago, inside the billing guard
    fake.s3["lake"].head_object = lambda Bucket, Key: {
        **head(Bucket, Key),
        "LastModified": now - dt.timedelta(minutes=5),
    }
    fake.others["ec2"] = FakeEC2(
        tagged={
            live: [{"InstanceId": "i-0aaaaaa1", "State": {"Name": "running"}}],
            gone: [{"InstanceId": "i-0bbbbbb2", "State": {"Name": "terminated"}}],
        }
    )
    app = ui.App(fake)
    runs = {r["run_id"]: r for r in app.runs("search-query", "lake")}
    assert (runs[live]["status"], runs[live]["backend"], runs[live]["instance_id"]) == ("RUNNING", "ec2", "i-0aaaaaa1")
    assert (runs[gone]["status"], runs[rt]["status"]) == ("NO_RESULT", "SUCCEEDED")
    page = app.run("search-query", rt, "lake")
    assert page["info"]["backend"] == "runtime" and page["register"]["record"]["allocator"]["command"] == "search query"


def test_a_stage_lists_its_run_folders_newest_first():
    # One dt partition at a time. A folder whose dt is not its ID's date is no run folder
    day = 86_400_000
    old, new, newer = (layout.new_run_id(MS + n * day) for n in (-1, 0, 1))
    folders = {r: layout.run_prefix("nurec", r, "artifacts") for r in (old, new, newer)}
    started = dict(zip(folders, ("2026-10-29T09:00:00Z", "2026-10-30T09:00:00Z", "2026-10-31T09:00:00Z")))
    stray = layout.new_run_id(MS + 5)
    gpu = {p + "run.json": run_json("nurec", rid, started=started[rid]) for rid, p in folders.items()}
    gpu[f"runs/stage=nurec/dt=2026-10-01/run_id={stray}/run.json"] = run_json("nurec", stray)
    reader = Reader(FakeAws(gpu=gpu))
    assert [(r["run_id"], r["prefix"]) for r in reader.runs("nurec")] == [(r, folders[r]) for r in (newer, new, old)]
    (row,) = reader.overview()
    assert (row["dir"], row["runs"], row["truncated"]) == ("nurec", 3, False)
    assert reader.run_base("gpu", "nurec", new) == folders[new]


def test_a_run_json_with_values_of_another_type_does_not_stop_its_stage_s_listing():
    # runner code writes run.json: each value counts only in its own type
    good, bad = (layout.new_run_id(MS + n) for n in (0, 1))
    gpu = {
        layout.run_prefix("nurec", good, "artifacts") + "run.json": run_json("nurec", good),
        layout.run_prefix("nurec", bad, "artifacts") + "run.json": json.dumps(
            {
                "stage": "nurec",
                "run_id": bad,
                "status": 5,
                "started": 7,
                "finished": [],
                "duration_s": "x",
                "params": ["a"],
                "parents": 3,
            }
        ).encode(),
    }
    rows = {r["run_id"]: r for r in Reader(FakeAws(gpu=gpu)).runs("nurec")}
    assert rows[good]["status"] == "SUCCEEDED" and rows[good]["duration_s"] == 1800
    b = rows[bad]
    assert (b["started"], b["finished"], b["duration_s"], b["params"], b["parents"]) == (None, None, None, {}, [])
    assert isinstance(b["status"], str) and isinstance(b["time"], str)


def test_runs_show_files_and_logs_reach_a_layout_form_run_from_its_ref_its_folder_or_its_uri(monkeypatch):
    fake = sample_aws()
    (rid,) = ulids(1)
    base = layout.run_prefix("nurec", rid, "artifacts")
    scene = base + "output/a/artifacts/last.usdz"
    fake.s3["gpu"].objects.update(
        {base + "run.json": run_json("nurec", rid), base + "nurec.log": b"PHASE train ok\n", scene: b"usd"}
    )
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    for ref in (f"nurec/{rid.upper()}", base, f"s3://gpu-bucket/{base}"):
        r = _pai("runs", "show", ref)
        assert r.exit_code == 0 and json.loads(r.output)["run_id"] == rid, (ref, r.output)
    r = _pai("runs", "files", f"s3://gpu-bucket/{base}")
    assert [line.split()[-1] for line in r.output.splitlines()] == ["nurec.log", scene[len(base) :], "run.json"], (
        r.output
    )
    assert _pai("runs", "logs", f"nurec/{rid}").output == "PHASE train ok\n"
    assert desktop.pick_scene(Reader(fake), rid, None) == ("a", scene)  # desktop open --nurec-run
    r = _pai("runs", "show", f"runs/stage=nurec/dt=2026-10-01/run_id={rid}/")  # a dt that is not the ID's date
    assert r.exit_code != 0 and "is not STAGE/RUN_ID" in r.output


def test_runs_show_and_logs_find_a_layout_form_search_in_the_data_lake_by_its_stage(monkeypatch):
    # A search has no run.json (RECORDLESS: the result file is the record). The stage names its bucket: no --lake
    fake = sample_aws()
    rid, cap = ulids(2)
    base, cbase = layout.run_prefix("search", rid, "datalake"), layout.run_prefix("caption", cap, "datalake")
    fake.s3["lake"].objects.update(
        {
            base + "embed.log": b"[PHASE +9s] SUCCESS\n",
            base + "search_result.json": json.dumps({"query": "q", "hits": []}).encode(),
            cbase + "run.json": run_json("caption", cap),
        }
    )
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    r = _pai("runs", "show", f"search/{rid}")
    doc = json.loads(r.output)
    assert (doc["status"], doc["record"], doc["result"]["query"]) == (
        "SUCCEEDED",
        f"s3://lake-bucket/{base}search_result.json",
        "q",
    ), r.output
    assert _pai("runs", "logs", f"search/{rid}", "--tail").output == "[PHASE +9s] SUCCESS\n"
    assert json.loads(_pai("runs", "show", f"caption/{cap}").output)["run_id"] == cap


def test_the_ui_s_run_page_folder_page_and_lineage_use_a_layout_form_run_s_own_folder():
    # The server gives the page each run's folder: the page builds no run key itself
    fake = sample_aws()
    nr, sim = ulids(2)
    nbase, sbase = layout.run_prefix("nurec", nr, "artifacts"), layout.run_prefix("alpasim", sim, "artifacts")
    g = fake.s3["gpu"].objects
    g.update(
        {
            nbase + "run.json": run_json("nurec", nr),
            nbase + "nurec.log": b"ok\n",
            nbase + "output/a/artifacts/last.usdz": b"usd",
        }
    )
    g[sbase + "run.json"] = json.dumps(
        {
            "stage": "alpasim",
            "run_id": sim,
            "status": "SUCCEEDED",
            "params": {},
            "inputs": [{"name": "nurec_run", "uri": f"s3://gpu-bucket/{nbase}"}],
        }
    ).encode()
    app = ui.App(fake)
    page = app.run("nurec", nr)
    assert (page["prefix"], page["log_key"]) == (nbase, nbase + "nurec.log")
    assert page["info"]["uri"] == f"s3://gpu-bucket/{nbase}"
    assert {"NUREC_RUN": nr} in [n["params"] for n in page["next"]]  # the scene is found under the run's own folder
    assert app.browse("gpu", nbase + "output/")["place"] == {"kind": "run", "dir": "nurec", "id": nr, "prefix": nbase}
    assert app.browse("gpu", nbase.split("run_id=")[0])["place"] == {"kind": "stage", "dir": "nurec"}
    assert app.browse("gpu", f"{P_DONE}")["place"]["prefix"] == f"{P_DONE}"
    assert app.lineage("gpu", "alpasim", sim)["inputs"][0]["run"] == {"dir": "nurec", "id": nr}
    assert [f["prefix"] for f in app.dir_folders("gpu", "nurec")] == ["runs/stage=nurec/"]
    assert [f["prefix"] for f in app.dir_folders("gpu", "alpagym")] == ["runs/stage=alpagym/"]
    assert [p for b, d, p in app.step("reconstruction")["folders"] if d == "nurec"] == ["runs/stage=nurec/"]


def test_a_transfer_batch_has_the_runs_of_its_input_and_the_summary_of_its_pipeline_record(monkeypatch):
    """Child runs: jobs[i].run_id of the input. With no summary, the row gives the command that writes it."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)  # the commands to copy name the UI's profile
    fake = sample_aws()
    batch = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-transfer"
    fake.ssm.params["/pai-auto/orchestration/transfer-state-machine-arn"] = batch
    pid, r0 = layout.new_run_id(ms=MS, rnd=7), layout.new_run_id(ms=MS - 5000)
    name = f"transfer-{pid}"
    exe = lambda n: f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-transfer:{n}"
    fake.others["stepfunctions"].executions[batch] = [
        {
            "name": name,
            "status": "SUCCEEDED",
            "startDate": T0,
            "executionArn": exe(name),
            "input": json.dumps({"jobs": [{"clips": "s3://gpu-bucket/clips/d1/a.mp4", "run_id": r0}]}),
        }
    ]
    fake.s3["gpu"].objects[layout.run_prefix("transfer", r0) + "run.json"] = run_json("transfer", r0)
    aug = ui.App(fake).step("augmentation")
    child = {r["run_id"]: r for r in aug["runs"]}[r0]
    assert child["execution_parent"] is True and child["execution_arn"] == exe(name)
    rows = {b["run_id"]: b for b in aug["batches"]}
    assert set(rows) == {name} and rows[name]["pending"] is True
    assert rows[name]["command"] == f"{hints.prog()} pipeline summary {name} --region us-east-2"
    rec = rc.pipeline_record(
        pid,
        kind="transfer",
        launcher="bin/pipeline-run.sh",
        command="pipeline run",
        region="us-east-2",
        steps=[{"step": "transfer", "iteration": 0, "stage": "transfer", "run_id": r0}],
    )
    rec["summary"] = {"status": "succeeded", "ended_at": "2026-10-30T10:00:00.000Z", "runs": {r0: "succeeded"}}
    fake.s3["lake"].objects[layout.pipeline_key(pid)] = json.dumps(rec).encode()
    rows = {b["run_id"]: b for b in ui.App(fake).step("augmentation")["batches"]}
    assert rows[name]["result"]["kind"] == "ok" and "pending" not in rows[name]


def _status(run_id, stage="nurec", status="succeeded", **over):
    rec = {**rc.status_new(_register(run_id, stage)), "status": status, **over}
    return layout.status_key(stage, run_id), json.dumps(rec).encode()


def test_a_stage_lists_its_status_records_by_day_and_a_final_record_needs_no_run_json():
    # A final record is the answer: its run.json says FAILED here and is not read. A run with no status record is
    # listed from run.json
    day = 86_400_000
    old, mid, new, live, s2a = (layout.new_run_id(MS + n * day + n) for n in (-3, -2, 0, 0, -9))
    end = {
        "started_at": "2026-10-30T08:00:00Z",
        "ended_at": "2026-10-30T08:30:00Z",
        "updated_at": "2026-10-30T08:30:00Z",
    }
    lake = dict(
        [
            _status(old, **end),
            _status(mid, status="failed", reason="OOM", **end),
            _status(new, **end),
            _status(live, status="running", deadline_at="2099-01-01T00:00:00Z"),
        ]
    )
    gpu = {layout.run_prefix("nurec", r) + "run.json": run_json("nurec", r, status="FAILED") for r in (new, s2a)}
    gpu[layout.run_prefix("nurec", s2a) + "run.json"] = run_json("nurec", s2a)
    gpu[layout.run_prefix("nurec", live) + "nurec.log"] = b"x"
    lake[layout.register_key(s2a)] = json.dumps(_register(s2a, wait_min=1)).encode()
    reader = Reader(FakeAws(gpu=gpu, lake=lake))
    rows = {r["run_id"]: r for r in reader.runs("nurec")}
    assert [rows[r]["status"] for r in (old, mid, new, live, s2a)] == [
        "SUCCEEDED",
        "FAILED",
        "SUCCEEDED",
        "RUNNING",
        "SUCCEEDED",
    ]
    assert rows[mid]["failure_phase"] == "OOM" and rows[mid]["backend"] == "ec2" and len(rows) == 5
    since = layout.run_dt(mid)
    assert {r["run_id"] for r in reader.runs("nurec", since=since)} == {mid, new, live}
    assert [r["run_id"] for r in reader.runs("nurec", status="failed")] == [mid]
    # the run page does read it: it is there, not "Not yet"
    assert rows[new]["has_run_json"] is False
    assert ui.App(FakeAws(gpu=gpu, lake=lake)).run("nurec", new)["info"]["has_run_json"] is True


def test_runs_list_takes_since_and_status_with_a_stage_only(monkeypatch):
    seen = {}

    class Fake:
        def __init__(self, *_):
            pass

        def runs(self, d, where, since, status):
            seen.update(d=d, since=since, status=status)
            return []

        def list_notes(self, d, where, since=None):
            seen["notes_since"] = since  # the cut note reads the same days as the list
            return []

    monkeypatch.setattr("pipeline_cli.commands.runs.Reader", Fake)
    monkeypatch.setattr("pipeline_cli.commands.runs.aws.session", lambda env: None)
    res = _pai("runs", "list", "nurec", "--since", "2026-10-30", "--status", "failed")
    assert res.exit_code == 0 and seen == {
        "d": "nurec",
        "since": "2026-10-30",
        "status": "failed",
        "notes_since": "2026-10-30",
    }, res.output
    res = _pai("runs", "list", "--status", "failed")
    assert res.exit_code == 2 and "need a DIR" in res.output
    res = _pai("runs", "list", "--param", "renderer=sim-auto")
    assert res.exit_code == 2 and "need a DIR" in res.output


def test_runs_list_param_keeps_the_runs_with_that_run_json_param_also_of_a_final_record():
    # A final record's row has no params: --param reads its run.json. A non-string value compares as JSON
    final, live = (layout.new_run_id(MS + n) for n in (1, 2))
    end = {
        "started_at": "2026-10-30T08:00:00Z",
        "ended_at": "2026-10-30T08:30:00Z",
        "updated_at": "2026-10-30T08:30:00Z",
    }
    doc = lambda rid, **p: json.dumps({"stage": "nurec", "run_id": rid, "status": "SUCCEEDED", "params": p}).encode()
    gpu = {
        layout.run_prefix("nurec", final) + "run.json": doc(final, renderer="sim-auto", repeats=2),
        layout.run_prefix("nurec", live) + "run.json": doc(live, renderer="nurec"),
    }
    reader = Reader(FakeAws(gpu=gpu, lake=dict([_status(final, **end)])))
    rows = reader.runs("nurec")
    assert {r["run_id"]: r["params"] for r in rows}[final] == {}
    pick = lambda **want: [r["run_id"] for r in reader.with_params(rows, "gpu", want)]  # noqa: E731
    assert pick(renderer="sim-auto") == [final] and pick(renderer="nurec") == [live]
    assert pick(renderer="sim-auto", repeats="2") == [final] and pick(repeats="3") == pick(other="x") == []
    assert reader.with_params(rows, "gpu", {"repeats": "2"})[0]["params"]["renderer"] == "sim-auto"
    assert reader.with_params(rows, "gpu", [("renderer", "sim-auto"), ("renderer", "nurec")]) == []
    res = _pai("runs", "list", "nurec", "--param", "renderer")
    assert res.exit_code == 1 and "KEY=VALUE" in res.output, res.output


def test_an_allocated_run_is_not_running_and_says_what_it_waits_for():
    # An improve loop allocates its children up front: an unclaimed child has no time limit. A run cancelled before
    # its start is not the stage's latest item: cleaning up must not make a stage look failed
    ended, live, alone, gone = ulids(4)
    pid_ended, pid_live = layout.new_run_id(MS - 5), layout.new_run_id(MS - 6)

    def child(run_id, pid, step):
        return _status(
            run_id,
            stage="alpasim",
            status="allocated",
            backend="sfn-ec2",
            pipeline={"pipeline_id": pid, "step": step, "iteration": None},
        )

    lake = dict(
        [
            child(ended, pid_ended, "alpasim-trained"),
            child(live, pid_live, "alpasim-base"),
            _status(alone, stage="alpasim", status="allocated"),
            _status(
                gone,
                stage="alpasim",
                status="cancelled",
                reason="pai runs cancel",
                ended_at="2026-11-01T00:00:00Z",
                updated_at="2026-11-01T00:00:00Z",
            ),
        ]
    )
    sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-improve-loop"
    exe = lambda pid, st: {
        "name": f"improve-loop-{pid}",
        "status": st,
        "startDate": T0,
        "executionArn": sm.replace(":stateMachine:", ":execution:") + f":improve-loop-{pid}",
    }
    app = ui.App(FakeAws(lake=lake, executions={sm: [exe(pid_ended, "FAILED"), exe(pid_live, "RUNNING")]}))
    rows = {r["run_id"]: r for r in app.runs("alpasim")}
    assert rows.pop(gone)["time"] == "2026-10-30T09:00:00Z"
    assert {r["status"] for r in rows.values()} == {"ALLOCATED"} and ui.state("ALLOCATED") == "waiting"
    assert (
        rows[ended]["waiting"] == f"Will not start: improve-loop-{pid_ended} ended FAILED" and rows[ended]["unstarted"]
    )
    assert rows[live]["waiting"] == f"Waiting to start (the earlier steps of improve-loop-{pid_live} run)"
    assert "unstarted" not in rows[live]
    assert rows[alone]["waiting"] == "Not started: its launch did not start it" and rows[alone]["unstarted"]
    assert not any("limit_min" in r or "overdue" in r for r in rows.values())  # never past a time limit
    assert all(r["cancel_cmd"].startswith(f"{hints.prog()} runs cancel alpasim/") for r in rows.values())
    step = app.step("validation")
    assert step["counts"]["running"] == 0 and step["counts"]["overdue"] == 0
    assert step["state"] != "running" and {r["run_id"] for r in step["runs"]} >= {ended, live, alone, gone}
    assert (step.get("latest") or {}).get("id") not in (ended, live, alone, gone)


def test_a_final_record_s_run_keeps_its_result_line_in_the_list():
    # The Result still comes from the first result file, as for a run listed from its folder
    rid = layout.new_run_id(MS, 3)
    end = {
        "started_at": "2026-10-30T08:00:00Z",
        "ended_at": "2026-10-30T08:00:09Z",
        "updated_at": "2026-10-30T08:00:09Z",
    }
    key, rec = _status(rid, stage="search-query", **end)
    hits = [{"key": f"clips/source=own/drive_id=d1/window=4s/clip={n:06d}/cam.mp4", "score": 0.5} for n in range(2)]
    lake = {
        key: rec,
        layout.run_prefix("search-query", rid) + "result.json": json.dumps(
            {"query": "firetruck", "hits": hits}
        ).encode(),
    }
    row = next(r for r in ui.App(FakeAws(lake=lake)).runs("search-query", "lake") if r["run_id"] == rid)
    assert row["catalogue_final"] and row["result"]["word"] == "2 hits" and row["result"]["text"] == "“firetruck”"


def test_a_failed_final_record_without_a_reason_takes_the_phase_of_its_run_json():
    # the row says where the run failed (run.json failure.phase), not "No reason recorded"
    rid = layout.new_run_id(MS, 5)
    end = {
        "started_at": "2026-10-30T08:00:00Z",
        "ended_at": "2026-10-30T08:00:09Z",
        "updated_at": "2026-10-30T08:00:09Z",
    }
    lake = dict([_status(rid, status="failed", **end)])
    doc = {"status": "FAILED", "failure": {"phase": "INCOMPLETE: videos=0/1"}}
    gpu = {layout.run_prefix("nurec", rid) + "run.json": json.dumps(doc).encode()}
    row = next(r for r in Reader(FakeAws(gpu=gpu, lake=lake)).runs("nurec") if r["run_id"] == rid)
    assert row["catalogue_final"] and row["failure_phase"] == "Incomplete: videos=0/1"


def test_an_execution_whose_run_has_only_a_final_record_is_that_run_s_row():
    # The execution name is the run ID: with no run.json (no execution_arn), the run is still its row, not a second
    # "No run folder" row
    rid = layout.new_run_id(MS, 4)
    end = {
        "started_at": "2026-10-30T08:00:00Z",
        "ended_at": "2026-10-30T08:00:09Z",
        "updated_at": "2026-10-30T08:00:09Z",
    }
    lake = dict([_status(rid, status="cancelled", **end)])
    arn = NUREC_SM.replace(":stateMachine:", ":execution:") + f":{rid}"
    exe = {"name": rid, "status": "ABORTED", "startDate": T0, "stopDate": T0, "executionArn": arn}
    app = ui.App(FakeAws(lake=lake, executions={NUREC_SM: [exe]}))
    assert app.folderless("nurec", app.runs("nurec")) == []
    step = app.step("reconstruction")
    # a cancel is a stop that someone chose: the station is stopped, not failed (its run still matches --status failed)
    assert "folderless" not in step and step["state"] == "stopped"
    assert [r["run_id"] for r in app.runs("nurec", status="failed")] == [rid]
    assert app.execution(arn)["run"] == {"b": "gpu", "dir": "nurec", "id": rid}
