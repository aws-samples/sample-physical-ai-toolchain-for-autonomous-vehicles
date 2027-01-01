"""The scenario-library state machine (`pai pipeline library`), from the plan to the Report job. Offline, with fakes
of the runner Lambda and run_catalog's store. All data is made up."""

from __future__ import annotations

import json
import shutil
import types

import pytest

import cfn
from helpers import load_module, run_python
from sfn_fakes import FakeCatalog, FakeEc2, FakeS3, use
from stacks import layout as L
from stacks import orchestration_stack as orch
from stacks import pins, ssm_contract
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
AB = load_module("alpasim_batch_library_test", ROOT / "scripts/alpasim_batch.py")
RC = H.catalog()
KIND = S.LIBRARY_KIND
REPORT_KEY = f"{KIND}-report-sha256"  # orchestration/<key>: the Report code's digest
START, START_MS = "2027-01-15T08:00:00.123Z", 1_800_000_000_123
PID, BATCH, L0, L1, OLD = (L.new_run_id(ms=START_MS, rnd=n) for n in (40, 41, 42, 43, 44))
# run.json's harness block, with the digests of the deployed _build.json
HARNESS = {
    "pins_sha256": "a" * 64,
    "scripts_sha256": "b" * 64,
    "alpasim_patches": [],
    "metric_contract": None,
    "candidate": None,
}
LIB = (
    "library:\n  name: core\n  version: 1\ndefaults:\n  drivers: [vavam]\n  rollouts: 2\n"
    "gates:\n  - metric: collision_at_fault\n    max: 0\n"
    "runs:\n  - id: left-turn\n    scenes: [clipgt-a]\n    odd: [weather=clear]\n"
    "  - id: merge\n    scenes: [clipgt-b]\n    odd: [weather=clear]\n"
)


def _plan(tmp_path, text: str = LIB) -> tuple[list[dict], dict]:
    """(runs, input without run IDs) as bin/pipeline_library.py makes them."""
    path = tmp_path / "lib.yaml"
    path.write_text(text)
    runs = AB.expand(AB.load_batch(path))
    inp = {
        "batch_file": "batch.yaml",
        "baseline": "",
        "canary": True,
        "max_parallel": 2,
        "launches": [{"params": AB.launch_env(r), "types": r["types"].split()} for r in runs],
    }
    return runs, inp


def test_the_plan_s_launches_pass_the_stage_rules_and_name_one_run_each(tmp_path):
    runs, inp = _plan(tmp_path)
    out = S.validate_pipeline(KIND, inp)
    assert [v["params"]["SCENE_IDS"] for v in out["launches"]] == ["clipgt-a", "clipgt-b"]
    assert (out["max_parallel"], out["rounds"], out["canary"]) == (2, 2, True)
    kids = RC.pipeline_children(KIND, inp)
    assert [(c["key"], c["job"], c["backend"]) for c in kids] == [
        ("batch", "alpasim-batch", "sfn-batch"),
        (0, "alpasim", "sfn-ec2"),
        (1, "alpasim", "sfn-ec2"),
    ]
    with_ids = RC.with_run_ids(KIND, inp, {"batch": BATCH, 0: L0, 1: L1})
    assert with_ids["run_ids"] == {"batch": BATCH} and [x["run_id"] for x in with_ids["launches"]] == [L0, L1]
    assert RC.run_ids_of(KIND, with_ids) == {"batch": BATCH, 0: L0, 1: L1} and RC.run_ids_of(KIND, inp) is None
    world = {**inp["launches"][0]["params"], "RENDERER": "omnidreams", "DRIVER": "alpamayo1_5_1cam"}
    for bad, err in (
        ({"launches": [{**inp["launches"][0], "env": {}}]}, "unknown keys"),
        ({"launches": [{"params": world, "types": []}]}, "a library scenario renders with nurec"),
        ({"launches": inp["launches"] * 20, "max_parallel": 1}, "more than the execution"),
        ({"batch_file": "other.yaml"}, "batch_file"),
        ({"reuse": {"batch": OLD, "reused": [{"n": 1, "run_id": L0}], "skipped": []}}, "reuse"),
        ({"reuse": {"batch": OLD, "reused": [], "skipped": [{"n": 1, "cause": "no_capacity"}]}}, "reuse"),
    ):
        with pytest.raises(S.InvalidInput, match=err):
            S.validate_pipeline(KIND, {**inp, **bad})
    assert S.REUSE_SKIPPED_CAUSES == AB.L.SCENE_DATA_CAUSES
    # the rounds take a NuRec launch's wait: the world model's longer one never applies in a library
    limit, each = S.LIBRARY_EXECUTION_HOURS * 60 - S.LIBRARY_REPORT_MIN, S.max_wait_min("alpasim", world_model=False)
    n = limit // each
    assert n * S.max_wait_min("alpasim") > limit  # with the world model's wait, these rounds would not fit
    S.validate_pipeline(KIND, {**inp, "launches": [inp["launches"][0]] * n, "max_parallel": 1})


def _expand(args: dict, execution: str) -> dict:
    return H.handler(
        {"action": "expand_library", "args": {"label": "", **args}, "label": "", "execution": execution, "start": START}
    )


def test_expand_starts_only_the_launches_of_the_batch_s_plan_and_splits_off_the_canary(sfn_env, tmp_path):
    """A reused launch must be the SUCCEEDED run whose files the plan read."""
    _, inp = _plan(tmp_path)
    cat, ids = FakeCatalog(), {"batch": BATCH, 0: L0, 1: L1}
    # as `pai pipeline library` does before StartExecution
    RC.allocate_pipeline(
        RC.Boto3Store("lake", "us-east-2", client=cat),
        KIND,
        inp,
        pipeline_id=PID,
        ids=ids,
        region="us-east-2",
        launcher="bin/pipeline_library.py",
        command="pipeline library",
        wait_of=lambda job, backend: 60,
        max_skew_s=60,
    )
    arn = f"arn:aws:states:us-east-2:123456789012:execution:{orch.LIBRARY_NAME}:{RC.execution_name(KIND, PID)}"
    args = RC.with_run_ids(KIND, inp, ids)
    folder = L.run_prefix("alpasim-batch", BATCH, "artifacts")
    plan = {"batch_file": "batch.yaml", "baseline": "", "launches": args["launches"]}
    s3 = FakeS3({folder + H.LIBRARY_PLAN: (json.dumps(plan).encode(), None)})
    use(FakeEc2(), s3, catalog=cat)
    out = _expand(args, arn)
    assert [x["run_id"] for x in out["canary"]] == [L0] and [x["run_id"] for x in out["rest"]] == [L1]
    assert (out["run_id"], out["max_parallel"], out["launches"]) == (BATCH, 2, 2)
    assert _expand({**args, "canary": False}, arn)["canary"] == [], "no canary: every launch in the one Map"
    validated = H.handler(
        {
            "action": "validate",
            "stage": "alpasim",
            "backend": "ec2",
            "run_id": L0,
            "params": out["canary"][0]["params"],
            "execution": f"arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-alpasim:{L0}",
        }
    )
    assert validated["run_id"] == L0
    other = {
        **plan,
        "launches": [
            {**plan["launches"][0], "params": {**plan["launches"][0]["params"], "SCENE_IDS": "clipgt-c"}},
            plan["launches"][1],
        ],
    }
    for body, err in ((json.dumps(other).encode(), "another plan"), (None, "not there")):
        use(FakeEc2(), FakeS3({folder + H.LIBRARY_PLAN: (body, None)} if body else {}), catalog=cat)
        with pytest.raises(S.InvalidInput, match=err):
            _expand(args, arn)
    with pytest.raises(S.InvalidInput, match="start it with `pipeline library`"):
        _expand(inp, arn.rsplit(":", 1)[0] + ":console-start")
    with pytest.raises(S.InvalidInput, match="more than the 4 runner slots"):  # MAX_RUNNING of sfn_env
        _expand({**args, "max_parallel": 5}, arn)
    run_json, summary = {"stage": "alpasim", "run_id": OLD, "status": "SUCCEEDED"}, {"metrics_results": [{"kpi": 1.0}]}
    f = L.run_prefix("alpasim", OLD, "artifacts")
    reuse = {
        "batch": L.new_run_id(ms=START_MS, rnd=45),
        "skipped": [],
        "reused": [
            {
                "n": 3,
                "run_id": OLD,
                "run_json_sha256": S.content_sha256(run_json),
                "summary_sha256": S.content_sha256(summary),
            }
        ],
    }
    objects = {
        folder + H.LIBRARY_PLAN: (json.dumps({**plan, "reuse": reuse}).encode(), None),
        f + "run.json": (json.dumps(run_json).encode(), None),
        f + "aggregate/results-summary.json": (json.dumps(summary).encode(), None),
    }
    use(FakeEc2(), FakeS3(objects), catalog=cat)
    assert _expand({**args, "reuse": reuse}, arn)["launches"] == 2
    use(
        FakeEc2(),
        FakeS3({**objects, f + "run.json": (json.dumps({**run_json, "status": "FAILED"}).encode(), None)}),
        catalog=cat,
    )
    with pytest.raises(S.InvalidInput, match="reused launch 3"):
        _expand({**args, "reuse": reuse}, arn)


def test_the_other_launches_start_only_after_a_canary_with_metrics(sfn_env):
    """A canary without metrics means that AlpaSim dropped every rollout."""
    key = L.run_prefix("alpasim", L0, "artifacts") + "aggregate/results-summary.json"
    for summary, status, go in (
        ({"metrics_results": [{"collision_at_fault": 0.0}]}, "SUCCEEDED", True),
        ({"metrics_results": [], "rollouts": []}, "SUCCEEDED", False),
        ({"metrics_results": [{"collision_at_fault": 0.0}]}, "FAILED", False),
    ):
        use(FakeEc2(), FakeS3({key: (json.dumps(summary).encode(), None)}))
        got = H.handler({"action": "library_canary", "canary": [{"run_id": L0, "status": status}]})
        assert got == {"go": go, "launched": "all" if go else "canary"}
    assert H.handler({"action": "library_canary", "canary": []}) == {"go": True, "launched": "all"}


def test_the_report_job_gates_the_launches_that_ran_from_the_library_s_copy(tmp_path, monkeypatch):
    """--collect gates only the launches of the library's copy, each by its own run.json."""
    runs, inp = _plan(tmp_path)
    folder = f"s3://gpu-bucket/{AB.batch_folder(BATCH)}"
    plan = {
        "batch_file": "batch.yaml",
        "baseline": "",
        "launches": [dict(x, run_id=r) for x, r in zip(inp["launches"], (L0, L1))],
    }
    docs, texts = {}, {}
    for rid, x in zip((L0, L1), inp["launches"]):
        f = f"s3://gpu-bucket/{L.run_prefix('alpasim', rid, 'artifacts')}"
        # what a vavam launch ran: run.json's params and wizard-config.yaml
        docs[f + "run.json"] = {
            "stage": "alpasim",
            "run_id": rid,
            "status": "SUCCEEDED",
            "harness": HARNESS,
            "duration_s": 1500,
            "request": json.loads(S.request("alpasim", S.validate_params("alpasim", x["params"]))),
            "params": {
                "traffic": "replay",
                "renderer": "nurec",
                "driver": "vavam",
                "harmonizer": "0",
                "wiz_extra": x["params"]["WIZ_EXTRA"],
                "planner_delay_ms": "0",
            },
        }
        texts[f + "wizard-config.yaml"] = (
            "runtime:\n  simulation_config:\n    n_rollouts: 2\n    n_sim_steps: 100\n"
            "    control_timestep_us: 500000\n    planner_delay_us: 0\n"
            "eval:\n  parse_unstructured_debug_info: false\n"
        )
        docs[f + "aggregate/results-summary.json"] = {
            "metrics_results": [{"collision_at_fault": 0.0}],
            "rollouts": [{"metrics": {"collision_at_fault": 0.0}}, {"metrics": {"collision_at_fault": 0.0}}],
        }
    uploaded: dict = {}

    def aws(*a, region):  # s3 cp from or into the batch's folder
        src, dest = a[2], a[3]
        if src.startswith("s3://"):
            open(dest, "w").write(LIB)
        else:
            uploaded[dest] = open(src).read()

    clients = {"lake": FakeCatalog(), "gpu-bucket": FakeCatalog()}
    b3 = AB.RC.Boto3Store
    monkeypatch.setattr(AB.RC, "Boto3Store", lambda b, r: b3(b, r, client=clients[b]))
    monkeypatch.setattr(AB, "aws", aws)
    monkeypatch.setattr(AB.L, "read_json_s3", lambda uri, region: json.loads(json.dumps(docs.get(uri))))
    monkeypatch.setattr(AB.L, "read_text_s3", lambda uri, region: texts.get(uri))
    monkeypatch.setattr(AB.L, "read_tail_s3", lambda uri, region, size: texts.get(uri))
    monkeypatch.setattr(AB.RM, "resolve_s3", lambda uri, region=None: {"resolved": False})
    for k, v in {"BUCKET": "gpu-bucket", "CATALOG_BUCKET": "lake", "CATALOG_REGION": "us-east-2"}.items():
        monkeypatch.setenv(k, v)

    def collect(launched: str, out: str) -> tuple[int, str]:
        store = b3("lake", "us-east-2", client=clients["lake"])
        AB.RC.create_status(
            store,
            AB.RC.register_record(
                BATCH,
                stage="alpasim-batch",
                job="alpasim-batch",
                region="us-east-2",
                launcher="bin/pipeline_library.py",
                command="pipeline library",
                backend="sfn-batch",
                wait_min=60,
            ),
        )
        args = types.SimpleNamespace(
            collect=BATCH,
            region="us-east-2",
            launched=launched,
            out=tmp_path / out,
            metrics="collision_at_fault",
            baseline=None,
            harness=None,
        )
        rc = AB.collect(args)
        status = json.loads(clients["lake"].objects[L.status_key("alpasim-batch", BATCH)][0])["status"]
        clients["lake"].objects.clear()
        clients["gpu-bucket"].objects.clear()
        return rc, status

    docs[folder + AB.LIBRARY_PLAN] = plan
    assert collect("all", "all") == (0, "succeeded")
    gates = json.loads(uploaded[folder + "gates.json"])
    assert gates["status"] == "PASS" and gates["run_id"] == BATCH and folder + "runs.json" in uploaded
    assert [r["run_id"] for r in json.loads(uploaded[folder + "runs.json"])] == [L0, L1]
    asked = [dict(x, params={**x["params"], "CPU_DECODE": "1"}) for x in plan["launches"]]
    docs[folder + AB.LIBRARY_PLAN] = {**plan, "launches": asked}  # --cpu-decode: the same library expansion
    assert collect("all", "decode") == (0, "succeeded")
    docs[folder + AB.LIBRARY_PLAN] = plan
    assert collect("canary", "canary") == (1, "failed"), "launch 2 never started"
    second = f"s3://gpu-bucket/{L.run_prefix('alpasim', L1, 'artifacts')}run.json"
    docs[second] = {**docs[second], "status": "FAILED"}  # its execution failed after its results-summary.json
    texts[second.replace("run.json", "wizard-output.log")] = (
        "1 jobs failed:\n  Scene clipgt-a: INVALID_SCENE: Scene 'clipgt-a' is invalid: too short\n"
    )
    assert collect("all", "failed") == (1, "failed"), "a launch is OK only by its own run.json"
    ran = json.loads(uploaded[folder + "runs.json"])
    assert [(r["status"], r.get("cause")) for r in ran] == [("OK", None), ("FAIL", "scene_invalid")]
    assert [r["time"]["duration_s"] for r in ran] == [1500, 1500], "each launch's time, a failed one's too"
    assert json.loads(uploaded[folder + "gates.json"])["launch_causes"] == {"scene_invalid": 1}
    docs[folder + AB.LIBRARY_PLAN] = {**plan, "launches": plan["launches"][:1]}
    uploaded.clear()
    assert collect("all", "other") == (1, "failed") and uploaded == {}, "not the copy's launches: no evidence"
    docs[second] = {**docs[second], "status": "SUCCEEDED"}
    first = second.replace(L1, L0).replace("run.json", "")
    bound = {
        "n": 1,
        "run_id": L0,
        "run_json_sha256": S.content_sha256(docs[first + "run.json"]),
        "summary_sha256": S.content_sha256(docs[first + "aggregate/results-summary.json"]),
    }
    docs[folder + AB.LIBRARY_PLAN] = {
        **plan,
        "launches": plan["launches"][1:],
        "reuse": {"batch": OLD, "reused": [bound], "skipped": []},
    }
    assert collect("all", "reuse") == (0, "succeeded")
    assert [(r["run_id"], r.get("reused_from")) for r in json.loads(uploaded[folder + "runs.json"])] == [
        (L0, OLD),
        (L1, None),
    ]
    record = json.loads((tmp_path / "reuse" / "run.json").read_text())
    assert record["params"]["reused_from"] == OLD and [x["run_id"] for x in record["reused"]] == [L0]
    assert {p["run_id"] for p in record["parents"]} == {L0, L1}
    assert record["launch_harness"] == [{k: v for k, v in HARNESS.items() if k != "metric_contract"}]
    kept = docs[second]  # a deploy after the plan: another harness than the reused launch's
    docs[second] = {**kept, "harness": {**HARNESS, "scripts_sha256": "c" * 64}}
    assert collect("all", "harness") == (1, "failed")
    assert "another harness" in json.loads(uploaded[folder + "runs.json"])[0]["cause_line"]
    docs[second] = kept
    docs[folder + AB.LIBRARY_PLAN]["reuse"] = {
        "batch": OLD,
        "reused": [],
        "skipped": [{"n": 1, "cause": "scene_invalid"}],
    }
    assert collect("all", "skipped") == (1, "failed"), "a skipped launch: the batch is not complete"
    ran = json.loads(uploaded[folder + "runs.json"])
    r = ran[0]
    assert (r["n"], r["status"], r["cause"], r["skipped_from"], r["run_id"]) == (1, "FAIL", "scene_invalid", OLD, "")
    assert json.loads(uploaded[folder + "gates.json"])["launch_causes"] == {"scene_invalid": 1}
    assert json.loads((tmp_path / "skipped" / "run.json").read_text())["params"]["reused_from"] == OLD
    docs[folder + AB.LIBRARY_PLAN]["reuse"] = {"batch": OLD, "reused": [bound], "skipped": []}
    docs[first + "aggregate/results-summary.json"]["rollouts"][0]["metrics"]["collision_at_fault"] = 1.0
    assert collect("all", "changed") == (1, "failed"), "a reused launch whose results changed after the plan"
    assert json.loads(uploaded[folder + "runs.json"])[0]["cause_line"].startswith("reused: ")


def test_reuse_keeps_the_launches_that_ended_ok_and_refuses_another_library_or_harness(tmp_path, monkeypatch):
    """An OK launch with a collision is reused. A failed rollout or another request runs again, and a FAIL of the
    scene's data is skipped."""
    text = LIB + "  - id: cut-in\n    scenes: [clipgt-c]\n    odd: [weather=clear]\n"
    path = tmp_path / "lib.yaml"
    path.write_text(text)
    items = AB.load_batch(path)
    runs = AB.expand(items)
    library = AB.load_library(path, items, runs)
    ids = [L.new_run_id(ms=START_MS, rnd=n) for n in (50, 51, 52)]
    build = "s3://gpu-bucket/" + AB.BUILD_KEY
    docs = {build: {"pins_sha256": "a" * 64, "scripts_sha256": "b" * 64}}
    for r, rid in zip(runs, ids):
        f = f"s3://gpu-bucket/{L.run_prefix('alpasim', rid, 'artifacts')}"
        docs[f + "run.json"] = {
            "stage": "alpasim",
            "run_id": rid,
            "status": "SUCCEEDED",
            "harness": HARNESS,
            "request": json.loads(S.request("alpasim", S.validate_params("alpasim", AB.launch_env(r)))),
        }
        docs[f + "aggregate/results-summary.json"] = {
            "metrics_results": [{"collision_at_fault": 0.5}],
            "rollouts": [
                {"metrics": {"collision_at_fault": 1.0}, "status": "fail", "failure_reason": "collision_at_fault"},
                {"metrics": {"collision_at_fault": 0.0}, "status": "pass"},
            ],
        }
    docs[f"s3://gpu-bucket/{L.run_prefix('alpasim', ids[1], 'artifacts')}aggregate/results-summary.json"]["rollouts"][
        1
    ]["metrics"] = {"error": "rollout failed"}
    old = [
        {**r, "status": s, "run_id": rid, "per_rollout": [], "record": None, **({"cause": c} if c else {})}
        for r, rid, s, c in zip(runs, ids, ("OK", "OK", "FAIL"), (None, None, "scene_invalid"))
    ]
    copy = [text]

    def fetch(run_id, bucket, region, dest):  # the earlier batch's folder, read only
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "batch.yaml").write_text(copy[0])
        (dest / "runs.json").write_text(json.dumps(old))
        (dest / "gates.json").write_text(json.dumps({"contract": {"version": AB.L.CONTRACT["version"]}}))
        (dest / "run.json").write_text(json.dumps({"stage": "alpasim-batch", "run_id": run_id}))
        return dest

    monkeypatch.setattr(AB, "fetch_baseline", fetch)
    monkeypatch.setattr(AB.L, "read_json_s3", lambda uri, region: json.loads(json.dumps(docs.get(uri))))

    def plan(**kw):
        return AB.plan_reuse(OLD, runs, library, AB._sha256(path), bucket="gpu-bucket", region=None, harness=None, **kw)

    got = plan()
    assert ([x["n"] for x in got["reused"]], got["run"]) == ([1], [2])
    assert got["skipped"] == [{"n": 3, "cause": "scene_invalid"}]
    assert got["reused"][0]["run_id"] == ids[0] and "a failed rollout" in got["why"][2]
    assert AB.reuse_lines(got, runs)[0].startswith(
        f"reuse alpasim-batch/{OLD}: 1 of 3 launches reused, 1 to run, 1 skipped"
    )
    assert plan(include_deterministic=True)["run"] == [2, 3]
    with pytest.raises(ValueError, match="pair those runs with themselves"):  # the batch it reuses as its baseline
        AB.check_independent({"results": old}, [x["run_id"] for x in got["reused"]], OLD)
    kept = old[:]  # a later --reuse of the new batch skips launch 3 again
    old[:] = [{**x, "per_rollout": [], "record": None} for x in AB.reused_results(runs, got)]
    assert [(x["n"], x["status"], x.get("skipped_from")) for x in old] == [(1, "OK", None), (3, "FAIL", OLD)]
    assert plan()["skipped"] == [{"n": 3, "cause": "scene_invalid"}]
    old[:] = kept
    copy[0] = text + "# another file\n"
    with pytest.raises(ValueError, match="another library file"):
        plan()
    copy[0] = text
    first = f"s3://gpu-bucket/{L.run_prefix('alpasim', ids[0], 'artifacts')}run.json"
    # the refusal names the keys only: run.json's values are the launch's claim
    other = {**HARNESS, "scripts_sha256": "c" * 64}
    for doc, err in (
        ({**docs[first], "harness": other}, r"\(another scripts_sha256\)"),
        ({**docs[first], "harness": None}, r"\(another pins_sha256, scripts_sha256\)"),
    ):
        docs[first], kept = doc, docs[first]
        with pytest.raises(ValueError, match=err):
            plan()
        docs[first] = kept
    req = docs[first]["request"]  # another request (a shell variable): the launch runs again
    docs[first] = {**docs[first], "request": {**req, "params": {**req["params"], "REASONING_OVERLAY": "1"}}}
    got = plan()
    assert got["run"] == [1, 2] and "is not this launch's" in got["why"][1]
    del docs[build]
    with pytest.raises(ValueError, match="no scripts and pins digests"):
        plan()


def test_reuse_takes_a_launch_only_with_the_steps_that_the_new_batch_keeps(tmp_path, monkeypatch):
    """--keep-steps sets KEEP_STEPS=1 in the batch's environment."""
    path = tmp_path / "lib.yaml"
    path.write_text(LIB)
    run = AB.expand(AB.load_batch(path))[0]
    plain, steps = (
        {"request": json.loads(S.request("alpasim", S.validate_params("alpasim", {**AB.launch_env(run), **more})))}
        for more in ({}, {"KEEP_STEPS": "1"})
    )
    monkeypatch.delenv("KEEP_STEPS", raising=False)
    assert AB.same_request(run, plain, None) and not AB.same_request(run, steps, None)
    monkeypatch.setenv("KEEP_STEPS", "1")
    assert AB.same_request(run, steps, None) and not AB.same_request(run, plain, None)


def test_the_library_machine_runs_the_launches_as_stage_executions_then_a_cpu_report_job():
    """The Report job writes only the batch's folder and status."""
    asm = cfn.synth({"orchestration": "true"})
    asl = cfn.state_machines(asm)[orch.LIBRARY_NAME]["asl"]
    st = dict(cfn.iter_states(asl))
    assert [st[s]["Next"] for s in ("Expand", "CanaryLaunches", "CanaryCheck")] == [
        "CanaryLaunches",
        "CanaryCheck",
        "CanaryPassed?",
    ]
    assert (
        st["CanaryLaunches"]["MaxConcurrency"] == 1 and st["RestLaunches"]["MaxConcurrencyPath"] == "$.v.max_parallel"
    )
    assert st["RestLaunch"]["Resource"].endswith(":states:startExecution.sync:2")
    assert st["RestLaunch"]["Parameters"]["Input"]["backend"] == "ec2"
    assert st["Report"]["Resource"].endswith(":batch:submitJob.sync") and st["RestLaunches"]["Next"] == "Report"
    assert asl["TimeoutSeconds"] == S.LIBRARY_EXECUTION_HOURS * 3600
    [job] = asm.resources("PhysicalAiAutoOrchestration", "AWS::Batch::JobDefinition").values()
    props = job["Properties"]["ContainerProperties"]
    assert props["Image"] == pins.PYTHON_312_SLIM and job["Properties"]["PlatformCapabilities"] == ["FARGATE"]
    assert "alpasim_batch.py --collect" in props["Command"][-1]
    writes = {
        cfn.render(r)
        for s in cfn.allow_statements_for_role(asm, "PhysicalAiAutoOrchestration", "LibraryReportJobRole")
        if "s3:PutObject" in cfn.as_list(s["Action"])
        for r in cfn.as_list(s["Resource"])
    }
    assert {w.split(":::", 1)[1].split("/", 1)[1] for w in writes} == {
        "runs/stage=alpasim-batch/*",
        "catalog/status/stage=alpasim-batch/*",
    }
    [digest] = [
        r["Properties"]["Value"]
        for r in asm.resources("PhysicalAiAutoOrchestration", "AWS::SSM::Parameter").values()
        if r["Properties"]["Name"] == ssm_contract.param_name("orchestration", REPORT_KEY)
    ]
    assert digest == S.library_report_sha256(ROOT), "the plan compares the checkout's Report code with it"


def test_the_launcher_plans_without_a_write_and_starts_after_the_batch_s_files(tmp_path, monkeypatch, capsys):
    """The start writes the records, then the batch's files (If-None-Match), then StartExecution."""
    lp = load_module("pipeline_library_test", ROOT / "bin/pipeline_library.py")
    path = tmp_path / "lib.yaml"
    path.write_text(LIB)
    contract = {
        ("artifacts", "bucket"): "gpu-bucket",
        ("datalake", "bucket"): "lake",
        (
            "orchestration",
            f"{KIND}-state-machine-arn",
        ): f"arn:aws:states:us-east-2:123456789012:stateMachine:{orch.LIBRARY_NAME}",
        ("orchestration", REPORT_KEY): S.library_report_sha256(ROOT),
    }
    monkeypatch.setattr(lp.LM, "find", lambda c, k, region: contract.get((c, k)))
    monkeypatch.setattr(lp.LM, "checkout_pins_sha", lambda: "a" * 64)
    calls: list = []

    class S3:
        def get_object(self, Bucket, Key):
            return {"Body": types.SimpleNamespace(read=lambda: f"PIN_SOURCE_SHA256='{'a' * 64}'\n".encode())}

        def put_object(self, **kw):
            calls.append(("put", kw["Key"].rsplit("/", 1)[1], kw["IfNoneMatch"]))
            return {}

    class Sfn:
        def start_execution(self, **kw):
            calls.append(("start", kw["name"], json.loads(kw["input"])["run_ids"]))
            return {"executionArn": f"arn:aws:states:us-east-2:123456789012:execution:{orch.LIBRARY_NAME}:{kw['name']}"}

    clients = lambda service, region: S3() if service == "s3" else Sfn()  # noqa: E731
    env = {"LIBRARY": str(path), "REGION": "us-east-2", "DRY_RUN": "1", "PAI_CONTEXT_JSON": "{}"}  # 4 slots
    assert lp.main([], env, clients) == 0 and calls == []
    assert "dry run: would allocate" in capsys.readouterr().out
    for given, want in (({}, None), ({"CPU_DECODE": "1"}, "1")):  # --cpu-decode goes to every launch
        _, _, inp = lp.library_plan({**env, **given}, "gpu-bucket", "us-east-2")
        assert [x["params"].get("CPU_DECODE") for x in inp["launches"]] == [want, want]
    capsys.readouterr()

    def allocate(inp, lake, lake_region, region, label):
        calls.append(("records", lake))
        return PID, RC.with_run_ids(KIND, inp, {"batch": BATCH, 0: L0, 1: L1})

    monkeypatch.setattr(lp, "allocate", allocate)
    monkeypatch.setattr(lp, "require_licences", lambda env, region, launches: calls.append(("licences", len(launches))))
    assert lp.main([], {**env, "DRY_RUN": ""}, clients) == 0
    assert calls == [
        ("licences", 2),
        ("records", "lake"),
        ("put", "batch.yaml", "*"),
        ("put", H.LIBRARY_PLAN, "*"),
        ("start", RC.execution_name(KIND, PID), {"batch": BATCH}),
    ]
    assert f"started: arn:aws:states:us-east-2:123456789012:execution:{orch.LIBRARY_NAME}" in capsys.readouterr().out
    plain, policy = tmp_path / "plain.yaml", tmp_path / "policy.yaml"
    plain.write_text("runs:\n  - scenes: [clipgt-a]\n")
    policy.write_text(
        LIB.replace(
            "runs:\n", "gate_policy:\n  version: 1\n  metrics:\n    collision_at_fault: {stat: new_events}\nruns:\n"
        )
    )
    for bad, err in (
        ({"LIBRARY": str(plain)}, "has no library: block"),
        ({"LIBRARY": str(policy), "BASELINE": str(tmp_path)}, "the run ID of a batch"),
        (
            {"MAX_PARALLEL": "3", "PAI_CONTEXT_JSON": json.dumps({"orchestrationMaxRunning": 2})},
            "more than the 2 runner slots",
        ),
    ):
        assert lp.main([], {**env, **bad}, clients) == 2 and err in capsys.readouterr().err
    contract[("orchestration", REPORT_KEY)] = "b" * 64
    assert lp.main([], env, clients) == 2 and "the Report job's code" in capsys.readouterr().err


def test_a_library_start_checks_the_licences_of_each_different_launch_before_any_record(tmp_path, monkeypatch):
    """A single launch's check runs once for each different renderer, driver and scene input."""
    lp = load_module("pipeline_library_licences", ROOT / "bin/pipeline_library.py")
    checks, stop = [], []

    def run(argv, cwd, env):
        assert argv[-2:] == [f"{lp.CLI} pipeline library", "alpasim"] and "pai_launch_check" in argv[2] and cwd == ROOT
        assert env["PAI_REGION"] == env["AWS_REGION"] == "us-east-2"
        checks.append((env["RENDERER"], env["DRIVER"], env["SCENE_IDS"]))
        return types.SimpleNamespace(returncode=1 if env["DRIVER"] in stop else 0)

    monkeypatch.setattr(lp.subprocess, "run", run)
    launches = [
        {"params": {"DRIVER": "vavam", "SCENE_IDS": "clipgt-a"}},
        {"params": {"DRIVER": "vavam", "SCENE_IDS": "clipgt-b"}},  # the same licences as the first
        {"params": {"DRIVER": "vavam", "NUREC_RUN": "r1"}},
        {"params": {"DRIVER": "alpamayo1_5", "SCENE_IDS": "clipgt-a"}},
        {"params": {"DRIVER": "vavam", "SCENE_IDS": "clipgt-a", "RENDERER": "omnidreams"}},
    ]
    shell = {"DRIVER": "alpamayo2", "RENDERER": "omnidreams", "SCENE_IDS": "x"}  # the shell's values decide nothing
    lp.require_licences(shell, "us-east-2", launches)
    assert checks == [
        ("", "vavam", "clipgt-a"),
        ("", "vavam", ""),
        ("", "alpamayo1_5", "clipgt-a"),
        ("omnidreams", "vavam", "clipgt-a"),
    ]
    stop.append("alpamayo1_5")
    with pytest.raises(lp.Refused, match="driver alpamayo1_5"):
        lp.require_licences({}, "us-east-2", launches)


def test_the_report_job_s_code_asset_runs_without_the_checkout(tmp_path):
    """REPORT_FILES must hold every file that alpasim_batch.py loads."""
    code = tmp_path / "code"
    shutil.copytree(orch.report_code(), code)
    for name in ("alpasim_library.example.yaml", "alpasim_split.example.csv"):
        shutil.copyfile(ROOT / "scripts" / name, tmp_path / name)
    r = run_python(
        "-I",
        code / "scripts/alpasim_batch.py",
        tmp_path / "alpasim_library.example.yaml",
        "--plan",
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
    )
    assert r.returncode == 0 and "gate_policy v1" in r.stdout, r.stderr
