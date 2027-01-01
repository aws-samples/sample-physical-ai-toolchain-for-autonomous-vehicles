"""The scheduled Outer loop (scripts/flywheel/outer.py): the approved Policy's library again, against its approval's
evidence. Offline, on made-up records."""

import json
import re
import shutil
import subprocess
import time
import uuid

import pytest

import cfn
from helpers import ROOT, fake_aws_env, load_module, run_python
from test_flywheel import ListStore
from test_run_catalog import rc

from stacks import layout as L
from stacks import orchestration_stack as orch

REGION, BUCKET = "us-east-2", "gpu-bucket"
EVID, GYM = (L.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (60, 61))
NV = "clipgt-a1b2c3d4-0000-0000-0000-000000000000"
LIB = (
    "library:\n  name: core\n  version: 1\ndefaults:\n  drivers: [alpamayo1_5]\n  rollouts: 2\n"
    "gates:\n  - metric: collision_at_fault\n    max: 0\n"
    "gate_policy:\n  version: 1\n  metrics:\n    collision_at_fault: {stat: new_events}\n"
    "runs:\n  - id: left-turn\n    scenes: [clipgt-a]\n    odd: [weather=clear]\n"
    f"  - id: ped\n    scenes: [{NV}]\n    odd: [weather=rain]\n"
)
# made-up gate values: the notice and the logs must not print them
GATE_VALUES = ("0.4321", "0.5678")


def _put(store, key: str, doc) -> None:
    store.objects[key] = (doc if isinstance(doc, bytes) else json.dumps(doc).encode(), '"x"', None)


@pytest.fixture
def outer(monkeypatch, tmp_path):
    mod = load_module("flywheel_outer_test", ROOT / "scripts/flywheel/outer.py")
    mod.RC = mod.FLY.RC = rc  # so that the store's exceptions match

    def fetch(run_id, bucket, region, dest):  # the evidence batch's copy that ran
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "batch.yaml").write_text(LIB)
        return dest

    monkeypatch.setattr(mod.B, "fetch_baseline", fetch)
    monkeypatch.setattr(mod.B, "load_baseline", lambda d: {"identity": "of the copy"})
    mod.compared = []
    monkeypatch.setattr(mod.B, "check_baseline", lambda base, lib, sha, src: mod.compared.append(src))
    return mod


def _registry(store, fw) -> None:
    """Five records; only the version that EVID approved is the Outer loop's."""
    comp = {"name": "policy", "role": "policy", "pins": [], "artefact": "alpagym_run"}
    spec = {"name": "my-flywheel", "version": 1, "sha256": "f" * 64}

    def record(key: str, comp: dict, *decisions) -> None:
        rec = fw.new_record(comp, key, {"run": f"alpagym/{GYM}", "digest": "d" * 64}, spec)
        for new, kw in decisions:
            rec = fw.decide(rec, new, **kw)
        _put(store, L.registry_key(comp["name"], key), rec)

    ev = lambda rid, **x: [{"run": f"alpasim-batch/{rid}", "uri": "s3://x/", "verdict": "PASS", **x}]
    record(
        "1" * 64,
        comp,
        ("approved", {"evidence": ev(L.new_run_id(ms=1_800_000_000_000, rnd=65)), "at": "2027-01-05T00:00:00Z"}),
    )
    record("5" * 64, comp, ("approved", {"evidence": ev(EVID), "at": "2027-01-10T00:00:00Z"}))
    record(
        "2" * 64,
        comp,
        (
            "approved",
            {
                "evidence": ev(L.new_run_id(ms=1_800_000_000_000, rnd=62), other="a batch of another file"),
                "at": "2027-01-12T00:00:00Z",
                "override": "a made-up reason",
            },
        ),
    )
    record(
        "3" * 64,
        comp,
        ("approved", {"evidence": ev(L.new_run_id(ms=1_800_000_000_000, rnd=63)), "at": "2027-01-13T00:00:00Z"}),
        ("rejected", {"evidence": [], "at": "2027-01-14T00:00:00Z", "note": "a made-up reason"}),
    )
    record(
        "4" * 64,
        {**comp, "name": "simulator", "role": "simulator"},
        ("approved", {"evidence": ev(L.new_run_id(ms=1_800_000_000_000, rnd=64)), "at": "2027-01-15T00:00:00Z"}),
    )


def _main(outer, store, verb: str, capsys, sns=None, **env) -> tuple[int, str]:
    code = outer.main(
        [verb],
        {
            "BUCKET": BUCKET,
            "REGION": REGION,
            "CATALOG_BUCKET": BUCKET,
            "CATALOG_REGION": REGION,
            "MAX_LAUNCHES": "20",
            "MAX_PARALLEL": "2",
            **env,
        },
        lambda b, r: store,
        sns,
    )
    out = capsys.readouterr()
    return code, out.out + out.err


def test_the_schedule_starts_the_outer_machine_whose_job_writes_only_its_own_runs():
    """Off by default, and without retry. The job never writes the registry."""
    asm = cfn.synth({"orchestration": "true", "flywheelSchedule": "true", "flywheelScheduleCron": "cron(0 4 * * ? *)"})
    [sched] = asm.resources("PhysicalAiAutoOrchestration", "AWS::Scheduler::Schedule").values()
    p = sched["Properties"]
    assert (p["ScheduleExpression"], p["ScheduleExpressionTimezone"], p["State"]) == (
        "cron(0 4 * * ? *)",
        "UTC",
        "ENABLED",
    )
    assert p["Target"]["RetryPolicy"]["MaximumRetryAttempts"] == 0
    starts = list(cfn.allow_statements_for_role(asm, "PhysicalAiAutoOrchestration", "OuterSchedulerRole"))
    assert [cfn.as_list(s["Action"]) for s in starts] == [["states:StartExecution"]]
    target = cfn.render(starts[0]["Resource"])
    assert orch.OUTER_NAME in target or "OuterStateMachine" in target, target
    asl = cfn.state_machines(asm)[orch.OUTER_NAME]["asl"]
    st = dict(cfn.iter_states(asl))
    assert [st[s]["Next"] for s in ("OuterId", "Overlap", "Plan", "ReadPlan", "Library")] == [
        "Overlap",
        "AnotherRunning?",
        "ReadPlan",
        "Library",
        "Conclude",
    ]
    assert st["Library"]["Resource"].endswith(":states:startExecution.sync:2")
    assert st["Library"]["Catch"][0]["Next"] == "Conclude" and st["Conclude"]["Next"] == "LibrarySucceeded?"
    assert st["Plan"]["Resource"].endswith(":batch:submitJob.sync")
    assert st["Plan"]["Parameters"]["ContainerOverrides"]["Environment"][0] == {"Name": "VERB", "Value": "plan"}
    writes = {
        cfn.render(r).split(":::", 1)[1].split("/", 1)[1]
        for s in cfn.allow_statements_for_role(asm, "PhysicalAiAutoOrchestration", "OuterJobRole")
        if "s3:PutObject" in cfn.as_list(s["Action"])
        for r in cfn.as_list(s["Resource"])
    }
    assert writes == {
        "runs/stage=alpasim-batch/*",
        "runs/stage=flywheel-mine/*",
        "runs/stage=flywheel-cycle/*",
        "state/flywheel-outer/*",
        "catalog/runs/*",
        "catalog/pipelines/*",
        *(f"catalog/status/stage={s}/*" for s in ("alpasim-batch", "alpasim", "flywheel-mine", "flywheel-cycle")),
    }, writes
    assert not cfn.synth({"orchestration": "true"}).resources("PhysicalAiAutoOrchestration", "AWS::Scheduler::Schedule")
    with pytest.raises(RuntimeError, match=re.escape("needs [stages.orchestration] enabled = true")):
        cfn.synth({"flywheelSchedule": "true"})
    with pytest.raises(RuntimeError, match=re.escape("[tools.flywheel] schedule_cron = ")):
        cfn.synth({"orchestration": "true", "flywheelSchedule": "true", "flywheelScheduleCron": "every day"})


def test_the_plan_runs_the_approved_policy_s_library_against_its_evidence_then_the_end_closes_an_outer_cycle(
    outer, capsys
):
    """A plan above MAX_LAUNCHES is refused before any write. The notice holds IDs and counts, never a value."""
    store = ListStore(server_time=time.time())
    oid = str(uuid.UUID(int=7))
    code, out = _main(outer, store, "plan", capsys, OUTER_ID=oid)
    assert code == 2 and "no approved Policy" in out and store.puts == []
    _registry(store, outer.FW)
    code, out = _main(outer, store, "plan", capsys, OUTER_ID=oid, MAX_LAUNCHES="1")
    assert code == 2 and "schedule_max_launches 1" in out and store.puts == [], out
    code, out = _main(outer, store, "plan", capsys, OUTER_ID=oid)
    assert code == 0 and outer.compared == [EVID, EVID], out
    plan = json.loads(store.objects[outer.state_key(oid)][0])
    inp, batch, pid = plan["input"], plan["batch"], plan["pipeline"]
    assert (
        plan["policy"]["component"],
        plan["policy"]["version_key"],
        plan["policy"]["batch"],
        plan["policy"]["alpagym_run"],
    ) == ("policy", "5" * 64, EVID, f"alpagym/{GYM}")
    assert (inp["baseline"], inp["run_ids"], inp["label"], inp["canary"]) == (
        EVID,
        {"batch": batch},
        "flywheel-outer",
        True,
    )
    assert plan["name"] == rc.execution_name(orch.gpu_stages.LIBRARY_KIND, pid) and len(inp["launches"]) == 2
    folder = L.run_prefix("alpasim-batch", batch)
    assert store.objects[folder + "batch.yaml"][0].decode() == LIB
    assert json.loads(store.objects[folder + "launches.json"][0]) == {
        "batch_file": "batch.yaml",
        "baseline": EVID,
        "launches": inp["launches"],
    }
    rec, _ = rc.read_pipeline(store, pid)
    assert (rec["label"], rec["allocator"]["launcher"]) == ("flywheel-outer", "scripts/flywheel/outer.py")
    assert store.puts.index(outer.state_key(oid)) == len(store.puts) - 1, "the machine's input comes last"
    code, out = _main(outer, store, "plan", capsys, OUTER_ID=oid)
    assert code == 2 and "planned already" in out

    # the library machine ran, and its gate against the evidence is GO
    lid = [x["run_id"] for x in inp["launches"]]
    _put(
        store,
        folder + "run.json",
        {
            "stage": "alpasim-batch",
            "run_id": batch,
            "exit_code": 0,
            "params": {"library": "core", "library_version": "1", "library_sha256": "a" * 64},
            "results": [{"driver": "alpamayo1_5"}],
            "harness": {"scripts_sha256": "2" * 64},
            "scenarios": [{"key": "core@1/ped", "odd": ["weather=rain"]}],
        },
    )
    _put(
        store,
        folder + "runs.json",
        [
            {
                "n": n + 1,
                "scenario": sc,
                "scene": scene,
                "driver": "alpamayo1_5",
                "repeat": 1,
                "status": "OK",
                "run_id": rid,
                "s3": f"s3://{BUCKET}/{L.run_prefix('alpasim', rid)}",
                "scene_env": {},
                "record": {},
                "per_rollout": [{"metrics": {"collision_at_fault": hit}, "error": False}],
            }
            for n, (sc, scene, rid, hit) in enumerate(
                (("left-turn", "clipgt-a", lid[0], 0.0), ("ped", NV, lid[1], 1.0))
            )
        ],
    )
    _put(store, folder + "gates.json", {"status": "PASS", "checks": [], "baseline": {"run_id": EVID, "verdict": "GO"}})
    _put(
        store,
        folder + "gate.json",
        {
            "verdict": "GO",
            "baseline": {"run_id": EVID},
            "candidate": {"run_id": batch},
            "metrics": [
                {
                    "metric": "collision_at_fault",
                    "pairs": 12,
                    "state": "PASS",
                    "delta": {"mean": 0.4321},
                    "rate": {"baseline": 0.5678},
                }
            ],
        },
    )
    evid = L.run_prefix("alpasim-batch", EVID)
    _put(
        store,
        evid + "run.json",
        {
            "stage": "alpasim-batch",
            "run_id": EVID,
            "exit_code": 0,
            "params": {"library": "core", "library_version": "1", "library_sha256": "a" * 64},
            "results": [{"driver": "alpamayo1_5"}],
            "harness": {"scripts_sha256": "1" * 64},
        },
    )
    _put(store, evid + "gates.json", {"status": "PASS", "checks": []})

    class Sns:
        sent: list = []

        def publish(self, **kw):
            self.sent.append(kw)

    sns = Sns()
    code, out = _main(outer, store, "conclude", capsys, sns, OUTER_ID=oid, TOPIC_ARN="arn:aws:sns:us-east-2:0:t")
    assert code == 0, out
    [mine] = [k for k in store.objects if k.endswith("/failures.json")]
    failures = json.loads(store.objects[mine][0])
    assert [s["scene"] for s in failures["scenes"]] == [NV]
    [ck] = [k for k in store.objects if k.endswith("/cycle.json")]
    cy = json.loads(store.objects[ck][0])
    roles = {r["run"]: r["role"] for r in cy["runs"]}
    mid = L.parse_run_folder("artifacts", mine)["run_id"]
    assert (cy["loop"], cy["pipeline"], cy["evaluation"]["verdict"], cy["diff"]) == ("outer", pid, "GO", "attributable")
    assert roles == {
        f"alpasim-batch/{batch}": "evaluation",
        f"flywheel-mine/{mid}": "selection",
        f"alpasim-batch/{EVID}": "baseline",
    }
    assert outer.FLY.CY.stages(cy)["improved"] is None, "a check of the approved Policy improves nothing"
    reg = json.loads(store.objects[L.register_key(cy["cycle_id"])][0])
    assert (reg["allocator"]["launcher"], reg["allocator"]["backend"]) == ("scripts/flywheel/outer.py", "sfn-batch")
    [note] = sns.sent
    assert (
        note["Subject"] == "pai-auto Flywheel Outer loop: GO" and f"flywheel-mine/{mid}: 1 scene(s)" in note["Message"]
    )
    assert f"flywheel review flywheel-mine/{mid}" in note["Message"] and "--yes" not in note["Message"]
    assert not any(v in note["Message"] or v in out for v in GATE_VALUES), "R-CONF: IDs, states and counts only"


def test_the_outer_job_s_code_asset_loads_without_the_checkout(tmp_path):
    """OUTER_FILES hold every file that outer.py loads (bin/flywheel.py without pins/, pyproject.toml)."""
    code = tmp_path / "code"
    shutil.copytree(orch.report_code(orch.OUTER_FILES, "pai-test-outer-"), code)
    assert not (code / "pins").exists()
    r = run_python(
        "-I",
        code / "scripts/flywheel/outer.py",
        "plan",
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert r.returncode == 2 and "needs BUCKET, REGION, CATALOG_BUCKET and CATALOG_REGION" in r.stderr, r.stderr


@pytest.mark.parametrize("state,warned", [("ENABLED", True), ("DISABLED", False)])
def test_status_warns_of_the_schedule_while_it_is_on(tmp_path, state, warned):
    """An enabled schedule is a standing cost, as a deployed Neptune cluster is."""
    env = fake_aws_env(
        tmp_path,
        f"""case "$*" in
      "sts get-caller-identity"*) echo arn:aws:sts::123456789012:assumed-role/Operator/me ;;
      *"list-stacks"*) printf 'PhysicalAiAutoOrchestration\\tUPDATE_COMPLETE\\n' ;;
      *"scheduler get-schedule"*"--name {orch.OUTER_NAME}"*) printf '{state}\\tcron(0 3 * * ? *)\\n' ;;
      *) exit 254 ;;
    esac
    """,
    )
    r = subprocess.run(
        ["bash", "bin/status.sh"], cwd=ROOT, env={**env, "REGIONS": REGION}, capture_output=True, text=True, timeout=120
    )
    assert (
        f"WARN  the Flywheel Outer loop's schedule {orch.OUTER_NAME} is on (cron(0 3 * * ? *))" in r.stdout
    ) is warned, r.stdout
    assert "get-schedule" not in r.stdout, "the schedule was read"
