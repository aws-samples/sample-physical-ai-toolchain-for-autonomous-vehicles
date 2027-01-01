"""The improve loop's verdict against criteria declared before training (scripts/flywheel/verdict.py, bin/flywheel.py
verdict). R-CONF: the verdict holds states, no value. Offline, on made-up values."""

import datetime as dt
import json
import shutil
import subprocess
import tempfile
import types
from pathlib import Path

import pytest
from aws_fakes import ACCOUNT, T0, sample_aws
from click.testing import CliRunner
from helpers import ROOT, load_module, stage_sandbox
from sfn_fakes import FakeCatalog, FakeEc2, FakeS3, use
from test_alpasim_batch import AB, _batch_dir, _library, _report
from test_run_catalog import FakeStore, rc

import cfn
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.lib import flywheel as lib_flywheel
from stacks import layout as L
from stacks import orchestration_stack as orch
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S

V = load_module("fw_verdict_test", ROOT / "scripts/flywheel/verdict.py")
CY = load_module("fw_cycle_verdict_test", ROOT / "scripts/flywheel/cycle.py")
EXAMPLE = ROOT / "scripts/flywheel/criteria.example.yaml"
SCENE = L.new_run_id(ms=1_800_000_000_000, rnd=30)
ARN = "arn:aws:states:us-east-2:123456789012:execution:pai-auto-improve-loop:my-console-start"
START = "2027-01-15T08:00:00.123Z"
NOW = dt.datetime.now(dt.timezone.utc)


def _summary(*rows) -> dict:
    """results-summary.json of one scene, one rollout per row; {"error": True} is a failed rollout."""
    return {
        "metrics_results": [{"n_rollouts": len(rows), "n_clips": 1}],
        "rollouts": [{"scene_key": "clipgt-a", "metrics": {**r, "error": bool(r.get("error"))}} for r in rows],
    }


# the trained run: an at-fault collision (FAIL), more progress (PASS), a long enough evaluated share (PASS)
BASE = _summary(
    {"collision_at_fault": 0.0, "progress_clipped_rel": 0.4, "duration_frac_20s": 0.9},
    {"collision_at_fault": 0.0, "progress_clipped_rel": 0.5, "duration_frac_20s": 0.8},
)
TRAINED = _summary(
    {"collision_at_fault": 1.0, "progress_clipped_rel": 0.7, "duration_frac_20s": 0.6},
    {"collision_at_fault": 0.0, "progress_clipped_rel": 0.9, "duration_frac_20s": 0.7},
    {"error": True},
)
IDS = {
    "run_id": "v",
    "baseline": {"run": "alpasim/b", "driver": "alpamayo1_5"},
    "trained": {"run": "alpasim/t", "alpagym_run": "g", "driver": "alpamayo1_5"},
}
HELD = (
    "criteria:\n  - name: no-new-collision\n    metric: collision_at_fault\n    scope: heldout\n"
    "    target: {vs: baseline}\n"
)
# a start writes its --input to $HOME/sfn-input.json
SFN_AWS = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-improve-loop ;;
  *"stepfunctions start-execution"*) for a in "$@"; do [ "$prev" = --input ] && printf '%s' "$a" > "$HOME/sfn-input.json"; prev="$a"; done
    echo arn:aws:states:us-east-2:123456789012:execution:pai-auto-improve-loop:x ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


def pipeline_improve(repo: Path, env: dict, **more) -> subprocess.CompletedProcess:
    """bin/pipeline-run.sh improve of a stage_sandbox copy."""
    return subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "improve"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "WAIT": "0", **more},
    )


# scripts/alpasim_batch.py and its imports: the improve plan checks the held-out library with it
BATCH_FILES = (
    *(
        f"scripts/{f}"
        for f in (
            "alpasim_batch.py",
            "driver_plugin.py",
            "openscenario.py",
            "map_check.py",
            "scene_edit_usdz.py",
            "recorded_frames.py",
            "lineage",
        )
    ),
    "containers/search_tags/tag_schema_v1.json",
)


def test_the_guide_s_regression_library_is_a_held_out_library_that_its_criterion_takes(tmp_path):
    """The templates of docs/flywheel-ops.md."""
    lib = ROOT / "scripts/flywheel/regression.example.yaml"
    items = AB.load_batch(lib)
    assert AB.load_library(lib, items, AB.expand(items))["policy"]["metrics"]
    copy = tmp_path / "criteria.yaml"
    copy.write_text(EXAMPLE.read_text().replace("  # - ", "  - ").replace("  #   ", "    "))
    doc = V.criteria(copy, lib)
    assert doc["eval_library"] == V.eval_library(lib) and doc["eval_library"]["set"] == "gold"
    assert [c["scope"] for c in doc["criteria"]].count("heldout") == 1


@pytest.mark.parametrize(
    "name, profile",
    [
        ("own-path.example.yaml", ("no map", "0 tracks")),
        ("own-map.example.yaml", ("map", "0 tracks")),
        ("own-actors.example.yaml", ("no map", "tracks")),
    ],
)
def test_the_starter_libraries_for_own_scenes_load_with_one_evidence_profile_each(tmp_path, name, profile):
    """The templates of docs/flywheel-ops.md; without tracks a collision gate is declared only."""
    for f in (name, "own-split.example.csv"):  # the operator puts the artifacts bucket in map:
        (tmp_path / f).write_text((ROOT / "scripts/flywheel" / f).read_text().replace("<artifacts-bucket>", "bucket-a"))
    lib = tmp_path / name
    items = AB.load_batch(lib)
    library = AB.load_library(lib, items, AB.expand(items))
    assert library["split"]["set"] == "gold"
    tracks = {f"01hz8q3m7k9v2x4n6p5r1s0w{d}{n}": 0 if n == 1 else 2 for d in "cd" for n in (1, 2)}
    assert {AB.L.plan_profile(sc, tracks) for sc in library["scenarios"] if not sc["consistency"]} == {profile}
    events = [r for r in library["policy"]["metrics"].values() if r["kind"] == "event"]
    assert events and all(r["stat"] == "rate_delta" and r["max_drop"] > 0 for r in events)
    assert not [
        g["metric"]
        for g in library["gates"]
        if g["mark"] == "required"
        and g["stat"] == "mean"
        and AB.L.MC.entry(AB.L.CONTRACT, g["metric"])["kind"] == "event"
    ]
    if profile[1] == "0 tracks":
        assert {g["mark"] for g in library["gates"] if g["metric"] in AB.L.ACTOR_METRICS} == {"not_evaluated"}


def test_a_failed_criterion_stays_fail_while_the_others_pass_and_the_lines_hold_no_value():
    doc = V.criteria(EXAMPLE)
    got = V.evaluate(doc, BASE, TRAINED, ids=IDS, criteria_sha256="0" * 64)
    rows = {r["name"]: r for r in got["criteria"]}
    assert {k: r["status"] for k, r in rows.items()} == {
        "no-at-fault-collision": "FAIL",
        "progress-not-worse": "PASS",
        "evaluated-share": "PASS",
    }
    assert (
        rows["no-at-fault-collision"]["measured"] == 0.5 and rows["no-at-fault-collision"]["n"] == 2
    )  # the error left out
    assert (
        rows["progress-not-worse"]["baseline"] == pytest.approx(0.45) and rows["progress-not-worse"]["n_baseline"] == 2
    )
    assert got["overall"] == "FAIL" and got["counts"] == {"PASS": 2, "FAIL": 1}  # nosec B105  # verdict counts, no secret
    text = "\n".join(V.lines(got))
    assert "verdict: FAIL (2 PASS, 1 FAIL)" in text and "N 2" in text
    assert "0.5" not in text and "0.45" not in text and "0.8" not in text  # R-CONF
    # no readable summary of the trained run: MISSING, never a pass
    assert V.evaluate(doc, BASE, None, ids=IDS, criteria_sha256="0" * 64)["counts"] == {"MISSING": 3}


def _scenes(*rows) -> dict:
    """results-summary.json with failed rollouts, one per (scene_key, metrics); metrics None is a failed rollout."""
    return {
        "rollouts": [
            {"scene_key": c, "rollout_id": f"r{n}", "status": "pass", "metrics": m}
            if m is not None
            else {"scene_key": c, "rollout_id": f"r{n}", "status": "fail", "metrics": {"scene_key": c, "error": "x"}}
            for n, (c, m) in enumerate(rows)
        ]
    }


GOOD = {"collision_at_fault": 0.0, "progress_clipped_rel": 0.5, "duration_frac_20s": 0.9}
BEST = {**GOOD, "progress_clipped_rel": 0.9}  # a baseline scene that would hide a worse trained run


def test_a_scene_that_one_run_left_without_a_rollout_is_named_and_in_no_measure():
    """A scene that only the trained run lost fails the verdict: the trained driver is the change under test."""
    doc = V.criteria(EXAMPLE)
    base = _scenes(("clipgt-a", GOOD), ("clipgt-b", BEST), ("clipgt-c", None), ("clipgt-d", BEST))
    trained = _scenes(("clipgt-a", GOOD), ("clipgt-b", None), ("clipgt-c", None))
    got = V.evaluate(doc, base, trained, ids=IDS, criteria_sha256="0" * 64)
    assert got["scenes"] == {
        "paired": 1,
        "left_out": [
            {"scene": "clipgt-b", "baseline": "ok", "trained": "failed"},
            {"scene": "clipgt-c", "baseline": "failed", "trained": "failed"},
            {"scene": "clipgt-d", "baseline": "ok", "trained": "absent"},
        ],
        "failed": {"baseline": 1, "trained": 2},
    }
    rows = {r["name"]: r for r in got["criteria"]}
    assert {r["n"] for r in rows.values()} == {1} and rows["progress-not-worse"]["n_baseline"] == 1
    assert rows["progress-not-worse"]["baseline"] == 0.5  # clipgt-a against clipgt-a
    # clipgt-a passes, but the trained run lost clipgt-b and clipgt-d
    assert got["overall"] == "FAIL" and got["counts"] == {"FAIL": 3}  # nosec B105  # verdict counts, no secret
    lost = "the trained run did not end a scene that the baseline ended: clipgt-b, clipgt-d"
    assert {r["reason"] for r in rows.values()} == {lost}
    text = "\n".join(V.lines(V.states(got)))  # what pipeline show prints
    assert "scenes: 1 paired, 3 left out (in no measure); failed rollouts: baseline 1, trained 2" in text
    assert "left out clipgt-b: baseline ok, trained failed" in text and "0.5" not in text and "0.9" not in text
    # only the baseline failed clipgt-b, and both failed clipgt-c: clipgt-a decides
    base = _scenes(("clipgt-a", GOOD), ("clipgt-b", None), ("clipgt-c", None))
    trained = _scenes(("clipgt-a", GOOD), ("clipgt-b", BEST), ("clipgt-c", None))
    got = V.evaluate(doc, base, trained, ids=IDS, criteria_sha256="0" * 64)
    assert got["overall"] == "PASS" and got["scenes"]["paired"] == 1 and len(got["scenes"]["left_out"]) == 2
    assert {r["n"] for r in got["criteria"]} == {1} and {r["reason"] for r in got["criteria"]} == {None}

    none = V.evaluate(doc, _scenes(("clipgt-a", None)), _scenes(("clipgt-a", GOOD)), ids=IDS, criteria_sha256="0" * 64)
    assert none["overall"] == "FAIL" and none["counts"] == {"MISSING": 3}
    assert {r["reason"] for r in none["criteria"]} == {V.NO_PAIRED_REASON}
    # a failed rollout without an error text has metrics.error None
    quiet = _scenes(("clipgt-a", GOOD), ("clipgt-b", None))
    quiet["rollouts"][1]["metrics"]["error"] = None  # the row's own dict, not GOOD
    got = V.evaluate(doc, _scenes(("clipgt-a", GOOD), ("clipgt-b", BEST)), quiet, ids=IDS, criteria_sha256="0" * 64)
    assert got["scenes"]["paired"] == 1 and got["scenes"]["left_out"][0] == {
        "scene": "clipgt-b",
        "baseline": "ok",
        "trained": "failed",
    }
    # a rollout row without a scene ID fails closed
    blind = {"rollouts": [{"metrics": GOOD}]}
    got = V.evaluate(doc, blind, _scenes(("clipgt-a", GOOD)), ids=IDS, criteria_sha256="0" * 64)
    assert got["overall"] == "FAIL" and got["counts"] == {"MISSING": 3} and got["scenes"]["no_scene_id"] is True
    assert (
        {r["reason"] for r in got["criteria"]} == {V.NO_SCENE_REASON} == {"a rollout row has no scene ID: no pairing"}
    )
    assert "scenes: a rollout row has no scene ID: no pairing, so no measure" in "\n".join(V.lines(got))


def test_a_scene_that_the_trained_run_lost_fails_a_verdict_of_heldout_criteria_only():
    """No train row can fail, so the overall rule does: FAIL, never PENDING, also after heldout.json's PASS rows."""
    doc = {
        "criteria": [{"name": "h", "metric": "collision_at_fault", "scope": "heldout", "target": {"vs": "baseline"}}],
        "eval_library": {"name": "regression", "version": 1},
    }
    base = _scenes(("clipgt-a", GOOD), ("clipgt-b", GOOD))
    got = V.evaluate(doc, base, _scenes(("clipgt-a", GOOD), ("clipgt-b", None)), ids=IDS, criteria_sha256="0" * 64)
    assert got["counts"] == {"PENDING": 1} and got["overall"] == "FAIL"
    held = {"kind": "heldout", "overall": "PASS", "criteria": [{**doc["criteria"][0], "status": "PASS"}]}
    loop = {"stage": "improve", "files": {"verdict.json": got, "heldout.json": held}}
    assert CY.loop_verdict(loop)[0] == "NO-GO" and CY.loop_verdict(loop)[2] == "FAIL"
    assert lib_flywheel.verdict_summary({"run": "improve/v", "verdict": got, "heldout": held})["overall"] == "FAIL"
    # also with no readable criterion row (the Improve loops list of pai ui)
    rowless = {**got, "criteria": []}
    assert lib_flywheel.verdict_summary({"run": "improve/v", "verdict": rowless, "heldout": {}})["overall"] == "FAIL"
    # only the baseline lost clipgt-b: the held-out verdict decides
    ok = V.evaluate(doc, _scenes(("clipgt-a", GOOD)), base, ids=IDS, criteria_sha256="0" * 64)
    assert ok["overall"] == "PENDING"
    assert CY.loop_verdict({**loop, "files": {"verdict.json": ok, "heldout.json": held}})[0] == "GO"


def test_a_collision_criterion_without_other_road_users_has_no_evidence():
    """NO_ACTORS fails the verdict, in the loop and held out."""
    empty = {
        "collision_at_fault": 0.0,
        "min_distance_to_obstacle_m": None,
        "progress_clipped_rel": 0.5,
        "duration_frac_20s": 0.9,
    }
    seen = {**empty, "collision_at_fault": 1.0, "min_distance_to_obstacle_m": 3.0}
    doc = V.criteria(EXAMPLE)
    got = V.evaluate(doc, _summary(empty, empty), _summary(empty, empty), ids=IDS, criteria_sha256="0" * 64)
    assert {r["name"]: r["status"] for r in got["criteria"]} == {
        "no-at-fault-collision": "NO_ACTORS",
        "progress-not-worse": "PASS",
        "evaluated-share": "PASS",
    }
    assert got["overall"] == "FAIL" and "NO_ACTORS no-at-fault-collision" in "\n".join(V.lines(got))
    mixed = V.evaluate(doc, BASE, _summary(empty, seen), ids=IDS, criteria_sha256="0" * 64)["criteria"][0]
    assert (mixed["status"], mixed["measured"], mixed["n"]) == ("FAIL", 1.0, 1)  # the empty rollout left out
    fw = load_module("fw_verdict_actors_test", ROOT / "bin/flywheel.py")
    runs = [
        {
            "driver": d,
            "status": "OK",
            "per_rollout": [{"metrics": {"collision_at_fault": 0.0}, "error": False, "actors_seen": False}],
        }
        for d in ("base", "trained")
    ]
    held = {
        "criteria": [
            {
                "name": "no-new-collision",
                "metric": "collision_at_fault",
                "scope": "heldout",
                "target": {"vs": "baseline"},
            }
        ],
        "eval_library": None,
    }
    out = V.heldout(held, fw._rollouts(runs, "base"), fw._rollouts(runs, "trained"), ids={}, criteria_sha256="0" * 64)
    assert out["overall"] == "FAIL" and out["counts"] == {"NO_ACTORS": 1}


def test_a_metric_outside_the_contract_is_refused_at_plan_time(tmp_path):
    """Good criteria add a fifth run ID, the verdict."""
    repo, env = stage_sandbox(tmp_path, SFN_AWS)
    sent = Path(env["HOME"]) / "sfn-input.json"
    bad = tmp_path / "bad.yaml"
    bad.write_text("criteria:\n  - name: speed\n    metric: top_speed\n    scope: train\n    target: {max: 1}\n")
    r = pipeline_improve(repo, env, NUREC_RUN=SCENE, CRITERIA=str(bad))
    assert r.returncode != 0 and "top_speed' is not in the metric contract" in r.stderr and not sent.exists(), r.stderr
    r = pipeline_improve(repo, env, NUREC_RUN=SCENE, CRITERIA=str(EXAMPLE))
    assert r.returncode == 0, r.stderr
    inp = json.loads(sent.read_text())
    assert json.loads(inp["criteria"]) == V.criteria(EXAMPLE) and set(inp["run_ids"]) == {
        "alpasim_base",
        "alpagym",
        "alpasim_trained",
        "verdict",
    }


def test_the_loop_never_trains_on_a_scene_of_the_held_out_library(tmp_path):
    """Also under another --scene-split."""
    # the NuRec run of drive-a, reconstructed from its clip
    clip = "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/00000000-0000-4000-8000-00000000000a/"
    doc = {
        "stage": "nurec",
        "run_id": "01hz8q3m7k9v2x4n6p5r1s0wtd",
        "status": "SUCCEEDED",
        "params": {},
        "inputs": [{"name": "clip", "uri": clip}],
        "parents": [],
    }
    records = SFN_AWS.replace(" in\n", f""" in\n  *"s3 cp"*run.json*) echo '{json.dumps(doc)}' ;;\n""", 1)
    repo, env = stage_sandbox(tmp_path, records, extra=BATCH_FILES)
    lib = ROOT / "scripts/alpasim_library.example.yaml"  # set gold of scripts/alpasim_split.example.csv
    held = tmp_path / "held.yaml"
    held.write_text(HELD)
    other = tmp_path / "other.csv"  # a split that puts the gold drive into train
    other.write_text("drive,set,scene\ndrive-c,train,clip:a1b2c3d4-0000-0000-0000-000000000000\n")
    started, crit = Path(env["HOME"]) / "sfn-input.json", {"CRITERIA": str(held), "EVAL_LIBRARY": str(lib)}
    for more in ({}, {"SCENE_SPLIT": str(other)}):
        r = pipeline_improve(repo, env, CLIP_ID="a1b2c3d4-0000-0000-0000-000000000000", **crit, **more)
        assert r.returncode != 0 and "do not train on validation or gold scenes" in r.stderr, r.stdout + r.stderr
        assert not started.exists()
    r = pipeline_improve(repo, env, NUREC_RUN="01hz8q3m7k9v2x4n6p5r1s0wtd", **crit)  # drive-a, train
    assert r.returncode == 0 and started.exists(), r.stdout + r.stderr


def test_the_loop_writes_its_criteria_before_any_child_and_its_verdict_after_the_trained_run(sfn_env, monkeypatch):
    """A FAIL verdict does not fail the execution."""
    s3, cat = FakeS3(), FakeCatalog()
    use(FakeEc2(), s3, cat)
    at_records = []  # the artifacts that ValidateImprove had written when it wrote the records
    register = H._register_pipeline
    monkeypatch.setattr(H, "_register_pipeline", lambda *a: (at_records.append(sorted(s3.put)), register(*a))[1])
    doc = V.criteria(EXAMPLE)
    args = {"nurec_run": SCENE, "criteria": V.canonical(doc)}
    event = {
        "action": "validate_improve",
        "args": args,
        "execution": ARN,
        "start": START,
        "backends": {"nurec": ["ec2"], "alpagym": ["ec2"]},
    }
    bad = {**doc, "criteria": [{**doc["criteria"][0], "metric": "top_speed"}]}
    with pytest.raises(S.InvalidInput, match="not in the metric contract"):
        H.handler({**event, "args": {**args, "criteria": json.dumps(bad)}})
    assert s3.put == {} and cat.order == [], "a refused start writes nothing"
    ids = H.handler(event)["run_ids"]
    folder = L.run_prefix("improve", ids["verdict"])
    assert json.loads(s3.put[folder + "criteria.json"]) == doc
    assert at_records == [[]], "the records first, then criteria.json"

    s3.objects[folder + "criteria.json"] = (s3.put.pop(folder + "criteria.json"), NOW)
    for key, summary in (("alpasim_base", BASE), ("alpasim_trained", TRAINED)):
        s3.objects[L.run_prefix("alpasim", ids[key]) + "aggregate/results-summary.json"] = (
            json.dumps(summary).encode(),
            NOW,
        )
    got = H.handler({"action": "verdict", "run_ids": ids, "args": {**args, "baseline_driver": "alpamayo1_5"}})
    assert got == {
        "run_id": ids["verdict"],
        "uri": f"s3://{H.os.environ['BUCKET']}/{folder}verdict.json",
        "overall": "FAIL",
    }
    v = json.loads(s3.put[folder + "verdict.json"])
    assert [r["status"] for r in v["criteria"]] == ["FAIL", "PASS", "PASS"]
    assert v["trained"] == {
        "run": f"alpasim/{ids['alpasim_trained']}",
        "alpagym_run": ids["alpagym"],
        "driver": S.ALPAGYM_DRIVER,
    }
    status = json.loads(cat.objects[L.status_key("improve", ids["verdict"])][0])
    assert status["status"] == "succeeded" and status["verdict"] is None, "no result word in the catalogue"
    run = json.loads(s3.put[folder + "run.json"])  # `runs show` reads it: no verdict word, no value
    assert (run["stage"], run["run_id"], run["status"]) == ("improve", ids["verdict"], "SUCCEEDED")
    assert {p["run_id"] for p in run["parents"]} == {ids["alpasim_base"], ids["alpasim_trained"]}
    assert "FAIL" not in json.dumps(run) and "0.5" not in json.dumps(run)


def test_the_improve_loop_judges_after_the_trained_alpasim_run(full_asm):
    st = cfn.state_machines(full_asm)[orch.IMPROVE_LOOP_NAME]["asl"]["States"]
    assert st["AlpaSimTrained"]["Next"] == "HaveCriteria?" and st["ImproveDefaults"]["Result"]["criteria"] == ""
    choice = st["HaveCriteria?"]
    assert choice["Choices"][0]["Next"] == "NoCriteria" and choice["Default"] == "Verdict"
    assert st["Verdict"]["Parameters"]["action"] == "verdict" and st["Verdict"]["Next"] == "Summary"
    assert st["Verdict"]["Catch"][0]["Next"] == "VerdictFailed" and st["NoCriteria"]["Next"] == "Summary"
    assert st["Summary"]["Parameters"]["verdict.$"] == "$.verdict.overall"


def test_a_scene_that_fails_in_an_alpasim_run_still_gives_the_loop_its_verdict(sfn_env, full_asm):
    """Each AlpaSim child aggregates with failed rollouts, so one scene's driver error still gives a verdict."""
    st = cfn.state_machines(full_asm)[orch.IMPROVE_LOOP_NAME]["asl"]["States"]
    s3, cat = FakeS3(), FakeCatalog()
    use(FakeEc2(), s3, cat)
    args = {"nurec_run": SCENE, "criteria": V.canonical(V.criteria(EXAMPLE))}
    out = H.handler(
        {
            "action": "validate_improve",
            "args": args,
            "execution": ARN,
            "start": START,
            "backends": {"nurec": ["ec2"], "alpagym": ["ec2"]},
        }
    )
    for state, key in (("AlpaSimBaseline", "alpasim_base"), ("AlpaSimTrained", "alpasim_trained")):
        assert st[state]["Parameters"]["Input"]["params.$"] == f"$.v.params.{key}"
        assert out["params"][key]["WIZ_EXTRA"] == S.IMPROVE_ALPASIM_WIZ_EXTRA
        S.validate_for("alpasim", "ec2", out["params"][key])
    assert "WIZ_EXTRA" not in out["params"]["alpagym"]

    ids, folder = out["run_ids"], L.run_prefix("improve", out["run_ids"]["verdict"])
    s3.objects[folder + "criteria.json"] = (s3.put.pop(folder + "criteria.json"), NOW)
    for key, summary in (
        ("alpasim_base", _scenes(("clipgt-a", GOOD), ("clipgt-b", GOOD))),
        ("alpasim_trained", _scenes(("clipgt-a", GOOD), ("clipgt-b", None))),
    ):
        s3.objects[L.run_prefix("alpasim", ids[key]) + "aggregate/results-summary.json"] = (
            json.dumps(summary).encode(),
            NOW,
        )
    assert H.handler({"action": "verdict", "run_ids": ids, "args": args})["overall"] == "FAIL"
    v = json.loads(s3.put[folder + "verdict.json"])
    assert v["scenes"]["paired"] == 1 and v["scenes"]["left_out"][0]["trained"] == "failed"
    assert {r["reason"] for r in v["criteria"]} == {V.LOST_REASON + "clipgt-b"}


def test_pipeline_show_prints_the_verdict_states_and_the_ui_its_values(monkeypatch):
    fake = sample_aws()
    ids = {
        k: L.new_run_id(ms=int(T0.timestamp() * 1000), rnd=n)
        for n, k in enumerate(("alpasim_base", "alpagym", "alpasim_trained", "verdict"), 60)
    }
    pid = L.new_run_id(ms=int(T0.timestamp() * 1000), rnd=59)
    name = f"improve-loop-{pid}"
    sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-improve-loop"
    arn = sm.replace(":stateMachine:", ":execution:") + f":{name}"
    fake.ssm.params["/pai-auto/orchestration/improve-loop-state-machine-arn"] = sm
    fake.others["stepfunctions"].executions[sm] = [
        {
            "name": name,
            "status": "SUCCEEDED",
            "startDate": T0,
            "executionArn": arn,
            "input": json.dumps({"nurec_run": SCENE, "criteria": V.canonical(V.criteria(EXAMPLE)), "run_ids": ids}),
        }
    ]
    v = V.evaluate(
        V.criteria(EXAMPLE),
        BASE,
        TRAINED,
        criteria_sha256="0" * 64,
        ids={
            "run_id": ids["verdict"],
            "baseline": {"run": "alpasim/b", "driver": "alpamayo1_5"},
            "trained": {"run": "alpasim/t", "alpagym_run": ids["alpagym"], "driver": "alpamayo1_5"},
        },
    )
    fake.s3["gpu"].objects[L.run_prefix("improve", ids["verdict"]) + "verdict.json"] = json.dumps(v).encode()
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    r = CliRunner().invoke(cli.root, ["pipeline", "show", arn, "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    assert f"  run  verdict  improve/{ids['verdict']}" in r.output and "verdict: FAIL (2 PASS, 1 FAIL)" in r.output
    assert "FAIL    no-at-fault-collision  collision_at_fault  train  N 2" in r.output
    assert "0.5" not in r.output and "0.45" not in r.output  # R-CONF
    from pipeline_cli.ui import app as ui_app

    page = ui_app.App(fake).execution(arn)["verdict"]
    assert page["run"] == f"improve/{ids['verdict']}" and page["verdict"]["criteria"][0]["measured"] == 0.5
    # the execution page says what the verdict run's page says
    from pipeline_cli.ui import results as ui_results

    run_page = ui_results.read_improve({"verdict.json": v}, {})
    assert page["says"]["status"] == run_page["status"] == {"kind": "negative", "word": "Did not pass"}
    assert page["says"]["lead"] == run_page["lead"] and page["says"]["headline"] == "Fell short on collision at fault"


def test_a_final_verdict_run_s_files_are_read_once_and_a_missing_heldout_again(monkeypatch):
    # a run that ended RUN_SETTLE_S ago no longer changes; `flywheel verdict` writes heldout.json later
    from aws_fakes import FakeAws

    from pipeline_cli.lib.reader import Reader

    rid = L.new_run_id(ms=int(T0.timestamp() * 1000), rnd=63)
    base, kids = L.run_prefix("improve", rid), [{"dir": "improve", "run_id": rid}]
    end = {"stage": "improve", "run_id": rid, "status": "SUCCEEDED", "finished": "2026-10-30T08:30:00Z"}
    objs = {base + "criteria.json": b'{"criteria": []}', base + "verdict.json": b'{"kind": "verdict"}'}
    aws = FakeAws(gpu=objs)
    got, s3 = [], aws.s3["gpu"]
    real = s3.get_object
    monkeypatch.setattr(s3, "get_object", lambda **kw: got.append(kw["Key"].rsplit("/", 1)[1]) or real(**kw))
    for doc, files in (({**end, "finished": None}, 2), (end, 1)):
        objs[base + "run.json"] = json.dumps(doc).encode()
        got.clear()
        reader = Reader(aws)
        for _ in range(2):
            assert lib_flywheel.improve_verdict(reader, kids)["heldout"] is None
        assert [got.count(f"{n}.json") for n in lib_flywheel.VERDICT_FILES] == [files, files, 2]
    objs[base + "heldout.json"] = b'{"kind": "heldout"}'
    got.clear()
    for _ in range(2):
        assert lib_flywheel.improve_verdict(reader, kids)["heldout"] == {"kind": "heldout"}
    assert got == ["heldout.json"]


def test_flywheel_verdict_runs_the_declared_library_only(tmp_path, monkeypatch, capsys):
    """A second round's baseline drives its starting weights."""
    for f in ("alpasim_library.example.yaml", "alpasim_split.example.csv"):
        shutil.copy(ROOT / "scripts" / f, tmp_path / f)
    lib = tmp_path / "alpasim_library.example.yaml"
    held = tmp_path / "held.yaml"
    held.write_text(HELD)
    doc = V.criteria(held, lib)
    vid, gym, old = (L.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (70, 71, 72))
    folder = L.run_prefix("improve", vid)
    store = FakeStore(server_time=0)
    store.objects[folder + "criteria.json"] = ((V.canonical(doc) + "\n").encode(), '"c"', None)
    loop = V.evaluate(
        doc,
        BASE,
        TRAINED,
        criteria_sha256="0" * 64,
        ids={
            "run_id": vid,
            "baseline": {"run": "alpasim/b", "driver": "alpamayo1_5"},
            "trained": {"run": "alpasim/t", "alpagym_run": gym, "driver": "alpamayo1_5"},
        },
    )
    store.objects[folder + "verdict.json"] = (json.dumps(loop).encode(), '"v"', None)
    fw = load_module("fw_verdict_launcher_test", ROOT / "bin/flywheel.py")
    fw.RC = rc
    monkeypatch.setattr(fw, "contract", lambda component, key, region: "gpu-bucket")
    env = {"REGION": "us-east-2", "VERDICT_RUN": vid, "LIBRARY": str(lib), "EXECUTION": "improve-loop-x"}
    scratch = tmp_path / "tmp"  # a dry run leaves no pai-verdict-* in it
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    other = tmp_path / "other.yaml"
    other.write_text(lib.read_text().replace("version: 3", "version: 4"))
    assert fw.main(["verdict"], {**env, "LIBRARY": str(other), "DRY_RUN": "1"}, lambda b, r: store) == 2
    assert "not the held-out library that the criteria declared" in capsys.readouterr().err
    assert fw.main(["verdict"], {**env, "DRY_RUN": "1"}, lambda b, r: store) == 0, capsys.readouterr().err
    assert store.puts == [] and f"drivers alpamayo1_5 and alpamayo1_5@alpagym:{gym}" in capsys.readouterr().out
    # a second round (INIT_ALPAGYM_RUN): each set of weights under its own driver label
    second = {**loop, "baseline": {**loop["baseline"], "alpagym_run": old}}
    store.objects[folder + "verdict.json"] = (json.dumps(second).encode(), '"v"', None)
    assert fw.main(["verdict"], {**env, "DRY_RUN": "1"}, lambda b, r: store) == 0, capsys.readouterr().err
    assert f"drivers alpamayo1_5@alpagym:{old} and alpamayo1_5@alpagym:{gym}" in capsys.readouterr().out
    with monkeypatch.context() as m:
        m.setattr(fw, "run_batch", lambda argv: 2)
        assert fw.main(["verdict"], {**env, "DRY_RUN": "1"}, lambda b, r: store) == 2
    assert "the batch's plan refused it" in capsys.readouterr().err
    assert not list(scratch.glob("pai-verdict-*")), "each dry run removes its copy of the batch file"
    start = {"driver": "alpamayo1_5", "alpagym_run": old}
    assert fw.heldout_batch(lib, start, gym)["defaults"]["drivers"] == [start, {**start, "alpagym_run": gym}]
    store.objects[folder + "verdict.json"] = (json.dumps(loop).encode(), '"v"', None)

    exits = [1, 3]  # a batch that did not run every launch, then one that did

    def batch(argv, cwd, env=None):  # the trained launch has a new at-fault collision
        assert "--no-values" in argv, "the batch prints no mean (R-CONF)"
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "runs.json").write_text(
            json.dumps(
                [
                    {
                        "driver": d,
                        "status": "OK",
                        "per_rollout": [{"metrics": {"collision_at_fault": c}, "error": False}],
                    }
                    for d, c in (("alpamayo1_5", 0.0), (f"alpamayo1_5@alpagym:{gym}", 1.0))
                ]
            )
        )
        (out / "gates.json").write_text(json.dumps({"run_id": "01mcc5rm000000000000000009"}))
        return types.SimpleNamespace(returncode=exits.pop(0))

    monkeypatch.setattr(fw, "ROOT", tmp_path)  # the batch's copy goes to tmp_path/build/
    monkeypatch.setattr(fw.subprocess, "run", batch)
    assert fw.main(["verdict"], env, lambda b, r: store) == 1
    assert folder + "heldout.json" not in store.objects, "partial evidence writes nothing"
    assert "the batch did not complete (exit 1)" in capsys.readouterr().err
    assert fw.main(["verdict"], env, lambda b, r: store) == 0
    out = capsys.readouterr().out
    got = json.loads(store.objects[folder + "heldout.json"][0])
    assert got["overall"] == "FAIL" and got["batch"]["run"] == "alpasim-batch/01mcc5rm000000000000000009"
    assert "held-out verdict: FAIL (1 FAIL)" in out and "1.0" not in out
    assert fw.main(["verdict"], env, lambda b, r: store) == 2, "heldout.json is written once"


def test_the_held_out_batch_prints_where_its_summary_is_not_its_values(tmp_path):
    """summary.md keeps the values; the output names only its path (R-CONF)."""
    d = _batch_dir(tmp_path, _library(), [{"collision_at_fault": 0.25}] * 2)
    r, gates = _report(tmp_path, d, None, "--no-values")
    assert r.returncode == 3 and gates["status"] == "FAIL", r.stdout + r.stderr
    assert "| 0.25 |" in (tmp_path / "out/summary.md").read_text()
    assert "0.25" not in r.stdout and "summary.md (not printed: --no-values)" in r.stdout
