"""The Inner loop on many scenes: AlpaGym's reward file (scripts/flywheel/reward.py), ALPAGYM_OVERRIDES, the scenes of
a review or a search, and a second round from earlier weights. Offline, on made-up records."""

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from aws_fakes import ulid_run
from helpers import ROOT, SETTINGS_ENV, load_module, run_gpu_ud_block, stage_sandbox, write_exe
from sfn_fakes import FakeCatalog, FakeEc2, FakeS3, use
from test_flywheel import ListStore
from test_flywheel_verdict import BASE, EXAMPLE, SFN_AWS, TRAINED, V, pipeline_improve
from test_orchestration_backends import _direct_launch
from test_run_catalog import rc

from pipeline_cli.lib import runs as lib_runs
from stacks import layout as L
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S

REWARD = load_module("fw_reward_test", ROOT / "scripts/flywheel/reward.py")
CYCLE = load_module("fw_cycle_improve_test", ROOT / "scripts/flywheel/cycle.py")
REGION, BUCKET = "us-east-2", "gpu-bucket"
MINE, OLD, NEW, LATER, SEARCH, GYM, NR1, NR2 = (ulid_run(n) for n in range(90, 98))
NV1, NV2 = "clipgt-a1b2c3d4-0000-0000-0000-000000000001", "clipgt-a1b2c3d4-0000-0000-0000-000000000002"


def test_a_reward_file_becomes_its_checked_terms_only(tmp_path):
    text = (
        "# @package reward\nterms:\n  - kind: metric\n    metric_name: collision_any\n    scale: -20\n"
        "  - kind: distance_to_gt\n    scale: 1e-5\n"
    )
    src, out = tmp_path / "mine.yaml", tmp_path / "group.yaml"
    src.write_text(text)
    assert REWARD.main(["group", str(src), hashlib.sha256(text.encode()).hexdigest(), str(out)]) == 0
    terms = [
        {"kind": "metric", "metric_name": "collision_any", "scale": -20.0},
        {"kind": "distance_to_gt", "scale": 1e-5},
    ]
    assert REWARD.check(REWARD.parse(out.read_bytes())) == terms
    assert "defaults" not in out.read_text() and out.read_text().startswith("# @package reward\n")
    for doc in (
        {"terms": [{"kind": "metric", "metric_name": "made_up_metric", "scale": 1}]},
        {"terms": [{"kind": "distance_to_gt", "scale": -0.01}], "defaults": ["/policy: x"]},
        {"terms": [{"kind": "distance_to_gt", "scale": -0.01, "metric_name": "progress"}]},
        {"terms": [{"kind": "metric", "metric_name": "progress", "scale": "nan"}]},
        {"terms": []},
    ):
        with pytest.raises(REWARD.Refused):
            REWARD.check(doc)
    assert REWARD.main(["group", str(src), "0" * 64, str(tmp_path / "x.yaml")]) == 2
    assert not (tmp_path / "x.yaml").exists()


def test_the_alpagym_keys_are_checked_alike_on_every_path():
    ok = "cosmos.train.train_policy.kl_beta=0.05,cosmos.train.optm_lr=1.0e-6,cosmos.rollout.n_generation=8"
    assert S.validate_params("alpagym", {"ALPAGYM_OVERRIDES": ok}) == {"ALPAGYM_OVERRIDES": ok}
    for bad, msg in (
        ("policy.model.path=1", "not one of"),
        ("cosmos.rollout.n_generation=0.5", "expected"),
        ("cosmos.train.optm_lr=1,cosmos.train.optm_lr=2", "twice"),
        ("a=b c", "expected"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params("alpagym", {"ALPAGYM_OVERRIDES": bad})
    with pytest.raises(S.InvalidInput, match="REWARD_FILE_SHA256"):
        S.validate_params("alpagym", {"REWARD_FILE": f"s3://{BUCKET}/datasets/rewards/r.yaml"})
    with pytest.raises(S.InvalidInput, match="only one of REWARD"):
        S.validate_params(
            "alpagym",
            {"REWARD": "metrics", "REWARD_FILE": f"s3://{BUCKET}/datasets/r.yaml", "REWARD_FILE_SHA256": "a" * 64},
        )
    # NUREC_RUNS names every scene. SCENE_IDS selects scenes of the operator's LOCAL_USDZ_DIR
    assert S.validate_params("alpagym", {"SCENE_IDS": NV1, "LOCAL_USDZ_DIR": "/home/ubuntu/usdz"})
    for other in ({"SCENE_IDS": NV1}, {"NUREC_RUN": NR2}, {"LOCAL_USDZ_DIR": "/home/ubuntu/usdz"}):
        with pytest.raises(S.InvalidInput, match="NUREC_RUNS names every scene"):
            S.validate_params("alpagym", {"NUREC_RUNS": NR1, **other})
    gym = (ROOT / "scripts/run_alpagym.sh").read_text()
    assert re.search(r"^ALPAGYM_OVERRIDE_KEYS=\(([^)]*)\)", gym, re.M).group(1).split() == list(S.ALPAGYM_OVERRIDE_KEYS)
    # run-gpu.sh hands on every AlpaGym key; ALPASIM_DCGM_EXPORTER is an opt-in of the direct EC2 path only
    passed = set(re.findall(r"ARGS\+=\(([A-Z][A-Z0-9_]*)=", run_gpu_ud_block("alpagym"))) - {"ALPASIM_DCGM_EXPORTER"}
    assert passed == set(S.STAGES["alpagym"]["env"]), sorted(passed ^ set(S.STAGES["alpagym"]["env"]))

    def record(overrides: str) -> dict:
        params = S.validate_params("alpagym", {"SCENE_IDS": NV1, "ALPAGYM_OVERRIDES": overrides})
        return {
            "stage": "alpagym",
            "run_id": GYM,
            "request": json.loads(S.request("alpagym", params)),
            "params": {"alpagym_overrides": overrides},
            "harness": {"scripts_sha256": "b" * 64},
        }

    d = lib_runs.diff_records(
        record("cosmos.train.train_policy.kl_beta=0"), record("cosmos.train.train_policy.kl_beta=0.1")
    )
    assert d["line"] == "attributable: yes (1 change: request.ALPAGYM_OVERRIDES)", d


def test_the_improve_loop_trains_on_scenes_that_exist_without_a_nurec_child():
    """The baseline drives the init_alpagym_run weights too."""
    inp = {
        "mine_run": MINE,
        "review_run": NEW,
        "scene_ids": f"{NV1},{NV2}",
        "init_alpagym_run": GYM,
        "reward": "metrics",
        "alpagym_overrides": "cosmos.train.train_policy.kl_beta=0.05",
    }
    p = {c: v["params"] for c, v in S.validate_improve(inp).items()}
    assert set(p) == {"alpasim_base", "alpagym", "alpasim_trained"}
    assert {p[c]["SCENE_IDS"] for c in p} == {f"{NV1},{NV2}"}
    assert p["alpasim_base"]["ALPAGYM_RUN"] == GYM and p["alpagym"]["INIT_ALPAGYM_RUN"] == GYM
    assert (p["alpagym"]["REWARD"], p["alpagym"]["ALPAGYM_OVERRIDES"]) == ("metrics", inp["alpagym_overrides"])
    assert [c["key"] for c in rc.pipeline_children("improve-loop", inp)] == [
        "alpasim_base",
        "alpagym",
        "alpasim_trained",
    ]
    own = {c: v["params"] for c, v in S.validate_improve({"search_run": SEARCH, "nurec_runs": f"{NR1},{NR2}"}).items()}
    assert own["alpagym"]["NUREC_RUNS"] == f"{NR1},{NR2}" and "NUREC_RUN" not in own["alpagym"]
    assert own["alpasim_base"]["NUREC_RUN"] == own["alpasim_trained"]["NUREC_RUN"] == NR1
    for bad, msg in (
        ({"mine_run": MINE}, "need their scenes"),
        ({"scene_ids": NV1, "nurec_run": NR1}, "only one of"),
        ({"scene_ids": NV1, "init_alpagym_run": GYM, "baseline_driver": "vavam"}, "baseline_driver"),
        ({"nurec_runs": f"{NR1},{NR1}"}, "different nurec runs"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_improve(bad)


def _put(store, key: str, doc) -> None:
    store.objects[key] = ((doc if isinstance(doc, bytes) else json.dumps(doc).encode()), '"x"', None)


def _review(store, rid: str, kept: list, complete: bool = True) -> None:
    _put(
        store,
        L.run_prefix("flywheel-review", rid) + "review.json",
        {
            "v": 1,
            "mine_run": f"flywheel-mine/{MINE}",
            "kept": [{"scene": k, "key": k} for k in kept],
            "dropped": [],
            "undecided": [] if complete else [NV2],
            "complete": complete,
        },
    )


@pytest.fixture
def scenes(monkeypatch, capsys, tmp_path):
    mod = load_module("flywheel_improve_launcher_test", ROOT / "bin/flywheel.py")
    mod.RC = rc
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    store = ListStore(server_time=time.time())

    def run(env: dict) -> tuple[int, dict, str]:
        code = mod.main(["scenes"], {"REGION": REGION, **env}, lambda bucket, region: store)
        out = capsys.readouterr()
        return code, dict(x.split("=", 1) for x in out.out.splitlines() if "=" in x), out.err

    return store, run, tmp_path


def test_the_scenes_come_from_the_newest_complete_review_or_the_train_set_of_a_search(scenes):
    """NVIDIA scenes and this pipeline's NuRec scenes together are refused."""
    store, run, tmp = scenes
    _review(store, OLD, [NV1])
    _review(store, NEW, [f"nurec:{NR1}", f"nurec:{NR2}"])
    _put(
        store,
        L.run_prefix("flywheel-review", LATER) + "review.json",
        {"v": 1, "mine_run": f"flywheel-mine/{ulid_run(99)}", "kept": [], "complete": True},
    )
    code, got, _ = run({"MINE_RUN": f"flywheel-mine/{MINE}"})
    assert code == 0 and got == {"NUREC_RUNS": f"{NR1},{NR2}", "MINE_RUN": MINE, "REVIEW_RUN": NEW}, got
    _review(store, ulid_run(98), [NV1], complete=False)
    code, got, err = run({"MINE_RUN": MINE})
    assert code == 2 and not got and "not complete" in err
    split = tmp / "split.csv"
    split.write_text(f"drive,set,scene\ndrive-t,train,{NV1}\ndrive-t,train,{NV2}\ndrive-g,gold,nurec:{NR1}\n")
    hits = [{"id": L.clip_file("own", d, 1, "front"), "score": 0.5} for d in ("drive-g", "drive-t", "drive-t")]
    _put(store, L.run_prefix("search-query", SEARCH, "datalake") + "result.json", {"query": "q", "hits": hits})
    code, got, err = run({"SEARCH_RUN": SEARCH, "SCENE_SPLIT": str(split)})
    assert code == 0 and got == {"SCENE_IDS": f"{NV1},{NV2}", "SEARCH_RUN": SEARCH} and "gold set" in err, (got, err)
    split.write_text(f"drive,set,scene\ndrive-t,train,{NV1}\ndrive-g,train,nurec:{NR1}\n")
    code, got, err = run({"SEARCH_RUN": SEARCH, "SCENE_SPLIT": str(split)})
    assert code == 2 and "one kind" in err


def test_the_plan_of_a_mine_run_starts_the_loop_on_its_reviewed_scenes(tmp_path):
    repo, env = stage_sandbox(tmp_path, SFN_AWS)
    # a stand-in of bin/flywheel.py scenes (tested above)
    write_exe(
        repo / "bin",
        "flywheel.py",
        f'print("NUREC_RUNS={NR1},{NR2}")\nprint("MINE_RUN={MINE}")\nprint("REVIEW_RUN={NEW}")\n',
        shebang="",
        plain=True,
    )
    # the held-out check refuses a kept scene of the gold set: nothing starts
    split = tmp_path / "split.csv"
    split.write_text(f"drive,set,scene\ndrive-t,train,nurec:{NR1}\ndrive-g,gold,nurec:{NR2}\n")
    r = pipeline_improve(repo, env, MINE_RUN=MINE, SCENE_SPLIT=str(split))
    assert r.returncode != 0 and f"nurec:{NR2}: nurec:{NR2} is in the gold set" in r.stderr, r.stdout + r.stderr
    assert not (Path(env["HOME"]) / "sfn-input.json").exists()
    r = pipeline_improve(repo, env, MINE_RUN=f"flywheel-mine/{MINE}", REWARD="metrics", INIT_ALPAGYM_RUN=GYM)
    assert r.returncode == 0, r.stdout + r.stderr
    inp = json.loads((Path(env["HOME"]) / "sfn-input.json").read_text())
    assert {k: inp[k] for k in ("mine_run", "review_run", "nurec_runs", "reward", "init_alpagym_run")} == {
        "mine_run": MINE,
        "review_run": NEW,
        "nurec_runs": f"{NR1},{NR2}",
        "reward": "metrics",
        "init_alpagym_run": GYM,
    }
    assert set(inp["run_ids"]) == {"alpasim_base", "alpagym", "alpasim_trained"} and "nurec_run" not in inp
    assert f"nurec:{NR1} nurec:{NR2}" in r.stdout and "no NuRec child" in r.stdout


def test_the_plan_names_what_alpagym_trains_and_warns_on_the_smoke_experiment(tmp_path):
    """The runner's default is a one-step smoke experiment: a warning, not a refusal."""
    repo, env = stage_sandbox(tmp_path, SFN_AWS)

    def direct(name: str, **more):
        (tmp_path / name).mkdir()
        return _direct_launch(tmp_path / name, "alpagym", **more)[0]

    smoke = "AlpaGym trains: experiment alpamayo_1_5_local_2gpu_smoke (the runner's default), steps 1 "
    for r in (pipeline_improve(repo, env, NUREC_RUN=NR1), direct("ec2")):
        assert r.returncode == 0 and smoke in r.stdout, r.stdout + r.stderr
        assert "is a smoke test of the flow" in r.stderr and "To train for real: --steps <N>" in r.stderr, r.stderr
    loop, ec2 = pipeline_improve(repo, env, NUREC_RUN=NR1, STEPS="200"), direct("own", EXPERIMENT="my_experiment")
    assert loop.returncode == 0 and "alpamayo_1_5_local_2gpu_smoke (the runner's default), steps 200" in loop.stdout
    assert ec2.returncode == 0 and "experiment my_experiment (--experiment), steps the experiment's own" in ec2.stdout
    assert "smoke test" not in loop.stderr + ec2.stderr


def test_the_loop_refuses_a_scene_that_it_would_reconstruct_for_alpagym(tmp_path):
    """The refusal comes before any step bills."""
    repo, env = stage_sandbox(tmp_path, SFN_AWS)
    for given in ({"CLIP_ID": "100ae358-f548-49b8-af4d-c0afdbcfe9ed"}, {"DATASET_S3": "s3://gpu-bucket/datasets/a/"}):
        r = pipeline_improve(repo, env, **given)
        assert r.returncode != 0, r.stdout
        assert "trains AlpaGym on NVIDIA scenes only, not on a scene that the loop reconstructs" in r.stderr, r.stderr


@pytest.mark.parametrize(
    "run_json,rc",
    [
        ('{"params": {"nurec_ref": "ffce3667841691c7"}}', 1),  # pragma: allowlist secret  a NuRec commit ID
        ('{"params": {}}', 0),
        ("", 0),
    ],
)
def test_the_plan_refuses_a_nurec_run_of_this_pipeline_for_alpagym(tmp_path, run_json, rc):
    """params.nurec_ref marks this pipeline's run. A run.json without it, or that cannot be read, passes: the runner
    reads the scene itself."""
    write_exe(tmp_path, "aws", 'case "$*" in *run.json*) printf %s "$FAKE_RUN" ;; esac\n')
    r = subprocess.run(
        ["bash", "-c", '. bin/lib/alpagym.sh; pai_alpagym_own_scene_check b "$1"', "_", NR1],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**SETTINGS_ENV, "PATH": f"{tmp_path}:/usr/bin:/bin", "PYTHON": sys.executable, "FAKE_RUN": run_json},
    )
    refused = f"ERROR: NuRec run {NR1} is a scene of this pipeline's NuRec" in r.stderr
    assert r.returncode == rc and refused == bool(rc), r.stdout + r.stderr


def test_validate_improve_takes_the_alpagym_keys_and_refuses_weights_without_their_driver(sfn_env):
    """A second round's verdict names the starting weights as its baseline."""

    def improve(args, s3, cat=None):
        use(FakeEc2(), s3, cat or FakeCatalog())
        return H.handler(
            {
                "action": "validate_improve",
                "args": args,
                "start": "2027-01-15T08:00:00.123Z",
                "execution": "arn:aws:states:us-east-2:123456789012:execution:pai-auto-improve-loop:x",
                "backends": {"nurec": ["ec2"], "alpagym": ["ec2"]},
            }
        )

    for args in (
        {"nurec_runs": f"{NR1},{NR2}"},
        {"scene_ids": NV1, "init_alpagym_run": GYM},
        {"scene_ids": NV1, "alpagym_overrides": "cosmos.train.optm_lr=1.0e-6"},
    ):
        out = improve(args, FakeS3())
        assert out["params"] == {c: v["params"] for c, v in S.validate_improve(args, out["run_ids"]).items()}
    with pytest.raises(S.InvalidInput, match="no driver/"):
        improve(
            {"scene_ids": NV1, "init_alpagym_run": GYM}, FakeS3(missing=(L.run_prefix("alpagym", GYM) + "driver/",))
        )

    s3, cat = FakeS3(), FakeCatalog()
    args = {"scene_ids": NV1, "init_alpagym_run": GYM, "criteria": V.canonical(V.criteria(EXAMPLE))}
    ids = improve(args, s3, cat)["run_ids"]
    folder = L.run_prefix("improve", ids["verdict"])
    s3.objects[folder + "criteria.json"] = (s3.put.pop(folder + "criteria.json"), None)
    for key, summary in (("alpasim_base", BASE), ("alpasim_trained", TRAINED)):
        s3.objects[L.run_prefix("alpasim", ids[key]) + "aggregate/results-summary.json"] = (
            json.dumps(summary).encode(),
            None,
        )
    H.handler({"action": "verdict", "run_ids": ids, "args": args})
    assert json.loads(s3.put[folder + "verdict.json"])["baseline"] == {
        "run": f"alpasim/{ids['alpasim_base']}",
        "driver": S.ALPAGYM_DRIVER,
        "alpagym_run": GYM,
    }


def test_a_cycle_lists_every_scene_of_a_long_failure_set():
    """A request value above REQUEST_VALUE_MAX is its sha256, so the scenes come from the runner's params."""
    ids = ",".join(f"clipgt-a1b2c3d4-0000-0000-0000-{n:012}" for n in range(8))
    rec = {
        "stage": "alpagym",
        "run_id": GYM,
        "status": "SUCCEEDED",
        "params": {"scene_ids": ids},
        "request": json.loads(S.request("alpagym", S.validate_params("alpagym", {"SCENE_IDS": ids}))),
    }
    assert rec["request"]["params"]["SCENE_IDS"].startswith("sha256:")
    doc = CYCLE.build(
        [
            {
                "ref": f"alpagym/{GYM}",
                "stage": "alpagym",
                "run_id": GYM,
                "uri": f"s3://{BUCKET}/x/",
                "files": {"run.json": rec},
            }
        ]
    )
    assert doc["training"]["scenes"] == ids.split(",")
