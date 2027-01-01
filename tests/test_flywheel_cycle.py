"""Cycle records, their funnel and the per-role exports (scripts/flywheel/cycle.py, bin/flywheel.py cycle and export),
and the Cycle nodes of the lineage graph. Offline, on made-up records."""

import json
import time

import pytest
from click.testing import CliRunner

from aws_fakes import ACCOUNT, LOOP_SM, T0, FakeAws, ulid_run
from helpers import ROOT, load_module, run_python
from test_flywheel import ListStore
from test_run_catalog import rc

from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from stacks import layout as L

bl = load_module("build_lineage_cycle_test", ROOT / "containers/lineage/build_lineage.py")
REGION, BUCKET = "us-east-2", "gpu-bucket"
BASE, EVAL, MINE, REVIEW, GYM, XFER, SEARCH, NUREC = (ulid_run(n) for n in range(70, 78))
NV, NV_UUID = "clipgt-a1b2c3d4-0000-0000-0000-000000000000", "5e6f7a8b-0000-0000-0000-000000000000"
HIT = L.clip_file("own", "drive-s", 2, "front")
SAMPLE = L.clip_file("own", "drive-t", 4, "front")
CONDITIONS = {
    "prompt": "a wet road",
    "negative_prompt": None,
    "controls": {"edge": {"control_weight": 0.5}},
    "guidance": 3,
    "seed": 1,
    "num_steps": 35,
}
# made-up gate values: the plan and the reads must not print them
GATE = {
    "verdict": "GO",
    "baseline": {"run_id": BASE, "source": BASE},
    "candidate": {"run_id": EVAL},
    "metrics": [
        {
            "metric": "collision_at_fault",
            "pairs": 12,
            "state": "PASS",
            "delta": {"mean": 0.4321},
            "rate": {"baseline": 0.5678, "candidate": 0.1357},
        },
        {"metric": "progress", "pairs": 12, "state": "PASS", "delta": {"mean": 0.0246}},
    ],
}
DIFF = '{"changed":["harness"],"verdict":"attributable"}'


def _batch(rid: str, scripts: str) -> dict:
    return {
        "schema": "physical-ai/run-manifest",
        "stage": "alpasim-batch",
        "run_id": rid,
        "exit_code": 0,
        "harness": {"scripts_sha256": scripts},
        "results": [{"driver": "alpamayo1_5"}],
        "params": {"library": "core", "library_version": "1", "library_sha256": "a" * 64, "split_seal": "s" * 64},
        "identity": {"sha256": scripts, "complete": True},
    }


def _put(store: ListStore, stage: str, rid: str, **files) -> None:
    folder = L.run_prefix(stage, rid, L.stage_bucket(stage))
    for name, doc in files.items():
        store.objects[folder + name.replace("_", ".")] = (json.dumps(doc).encode(), '"x"', None)


def _store() -> ListStore:
    """The runs of one Inner-loop cycle, with an evaluation batch that is GO against the baseline."""
    store = ListStore(server_time=time.time())
    _put(store, "alpasim-batch", BASE, run_json=_batch(BASE, "1" * 64), gates_json={"status": "PASS", "checks": []})
    _put(
        store,
        "alpasim-batch",
        EVAL,
        run_json=_batch(EVAL, "2" * 64),
        gate_json=GATE,
        gates_json={"status": "PASS", "checks": [], "baseline": {"run_id": BASE, "verdict": "GO", "gate": "gate.json"}},
    )
    _put(
        store,
        "flywheel-mine",
        MINE,
        run_json={"stage": "flywheel-mine", "run_id": MINE},
        failures_json={
            "v": 1,
            "source": {"run": f"alpasim-batch/{BASE}"},
            "rules": {"source": "default"},
            "split": {"checked": True, "file": "split.csv"},
            "scenes": [
                {
                    "scene": f"nurec:{NUREC}",
                    "key": f"nurec:{NUREC}",
                    "uuid": None,
                    "odd": [],
                    "scenarios": ["own"],
                    "drivers": ["alpamayo1_5"],
                    "metrics": ["collision_at_fault"],
                    "failures": [{}],
                    "drives": ["drive-d"],
                    "sources": [],
                    "training": True,
                    "held_out": [],
                },
                {
                    "scene": NV,
                    "key": NV,
                    "uuid": NV_UUID,
                    "odd": [],
                    "scenarios": ["ped"],
                    "drivers": ["alpamayo1_5"],
                    "metrics": ["collision_at_fault"],
                    "failures": [{}, {}],
                    "drives": ["drive-c"],
                    "sources": [],
                    "training": False,
                    "held_out": [f"{NV} is in the gold set (drive drive-c)"],
                },
            ],
        },
    )
    _put(
        store,
        "flywheel-review",
        REVIEW,
        run_json={"stage": "flywheel-review", "run_id": REVIEW},
        review_json={
            "v": 1,
            "mine_run": f"flywheel-mine/{MINE}",
            "kept": [{"scene": f"nurec:{NUREC}", "key": f"nurec:{NUREC}"}],
            "dropped": [{"scene": NV, "key": NV, "reason": "simulator-artefact"}],
            "undecided": [],
            "complete": True,
        },
    )
    _put(
        store,
        "alpagym",
        GYM,
        run_json={
            "stage": "alpagym",
            "run_id": GYM,
            "status": "SUCCEEDED",
            "request": {"stage": "alpagym", "params": {"NUREC_RUN": NUREC}},
        },
    )
    _put(
        store,
        "transfer",
        XFER,
        run_json={"stage": "transfer", "run_id": XFER},
        summary_json={
            "samples": [
                {
                    "clip": f"s3://lake-bucket/{SAMPLE}",
                    "clip_id": "cid",
                    "preset": "snow",
                    "ok": True,
                    "guardrail": "passed",
                    "verdict": "accept",
                    "conditions": CONDITIONS,
                }
            ]
        },
    )
    _put(store, "search-query", SEARCH, result_json={"query": "rain at night", "hits": [{"id": HIT, "score": 0.9}]})
    return store


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_cycle_launcher_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    return mod


def _run(launcher, store, verb: str, env: dict, capsys) -> tuple[int, str, str | None]:
    code = launcher.main([verb], {"REGION": REGION, **env}, lambda bucket, region: store)
    out = capsys.readouterr()
    rid = out.out.split("RUN_ID=", 1)[1].split()[0] if "RUN_ID=" in out.out else None
    return code, out.out + out.err, rid


def _aws(store: ListStore, **more) -> FakeAws:
    objects = {k: v[0] for k, v in store.objects.items()}
    return FakeAws(gpu=objects, lake=objects, **more)  # a search is in the data lake


def _alpasim(store: ListStore, rid: str, **more) -> None:
    _put(store, "alpasim", rid, run_json={"stage": "alpasim", "run_id": rid, "status": "SUCCEEDED", **more})


def _loop(store: ListStore, pid: str, status: str, run_ids: dict, **more) -> tuple[FakeAws, str]:
    """FakeAws with one improve-loop execution of these child runs, and its name."""
    name = f"improve-loop-{pid}"
    execution = {
        "name": name,
        "status": status,
        "startDate": T0,
        "stopDate": T0,
        "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-improve-loop:{name}",
        "input": json.dumps({"nurec_run": NUREC, "run_ids": run_ids, **more}),
    }
    return _aws(store, executions={LOOP_SM: [execution]}), name


def test_close_sends_the_runs_and_the_diff_of_the_evaluation_batch(monkeypatch, cli_calls):
    aws = _aws(_store())
    monkeypatch.setattr(core_aws, "session", lambda env, *_a, **_k: aws)
    r = CliRunner().invoke(
        cli.root, ["flywheel", "cycle", "close", f"alpasim-batch/{EVAL}", f"alpagym/{GYM}", "--region", REGION]
    )
    assert r.exit_code == 0, r.output
    [call] = cli_calls
    assert call["argv"][-1] == "cycle" and call["options"]["CYCLE_RUNS"] == f"alpasim-batch/{EVAL} alpagym/{GYM}"
    assert json.loads(call["options"]["DIFF"]) == json.loads(DIFF) and call["options"]["PIPELINE"] == ""
    assert f"runs diff alpasim-batch/{BASE} alpasim-batch/{EVAL}: attributable" in r.stderr
    assert call["options"]["LOOP"] == ""
    # --outer closes by hand what the Outer loop's Conclude job writes; it needs the batch
    r = CliRunner().invoke(
        cli.root,
        ["flywheel", "cycle", "close", "--outer", f"alpasim-batch/{EVAL}", f"flywheel-mine/{MINE}", "--region", REGION],
    )
    assert r.exit_code == 0 and cli_calls[-1]["options"]["LOOP"] == "outer", r.output
    r = CliRunner().invoke(
        cli.root, ["flywheel", "cycle", "close", "--outer", f"flywheel-mine/{MINE}", "--region", REGION]
    )
    assert r.exit_code != 0 and "name the Outer loop's batch" in r.output and len(cli_calls) == 2


def test_close_records_the_cycle_whose_gain_matches_the_verdict(launcher, capsys):
    """The plan prints IDs, states and counts only; the start saves the gain, the register and the lineage edges."""
    store = _store()
    env = {
        "CYCLE_RUNS": f"alpasim-batch/{EVAL} flywheel-review/{REVIEW} alpagym/{GYM} transfer/{XFER} "
        f"search-query/{SEARCH}",
        "DIFF": DIFF,
    }
    code, out, _ = _run(launcher, store, "cycle", {**env, "DRY_RUN": "1"}, capsys)
    assert code == 0 and store.puts == [], out
    assert f"baseline    alpasim-batch/{BASE} (library core v1)" in out and "verdict     GO" in out
    assert "kept 1, dropped 1, undecided 0, complete" in out and "changed     1 (harness): attributable" in out
    assert not any(v in out for v in ("0.4321", "0.5678", "0.0246"))  # R-CONF: no gain value

    code, out, cid = _run(launcher, store, "cycle", env, capsys)
    assert code == 0 and cid, out
    doc = json.loads(store.objects[L.run_prefix("flywheel-cycle", cid) + "cycle.json"][0])
    assert (doc["cycle_id"], doc["loop"], doc["attributable"], doc["changed"]) == (cid, "inner", True, ["harness"])
    assert doc["evaluation"]["verdict"] == GATE["verdict"] and set(doc["gain"]) == {"collision_at_fault", "progress"}
    assert doc["gain"]["collision_at_fault"] == {
        "baseline": 0.5678,
        "candidate": 0.1357,
        "delta": 0.4321,
        "n": 12,
        "state": "PASS",
    }
    roles = {r["run"]: r["role"] for r in doc["runs"]}
    assert roles[f"alpasim-batch/{BASE}"] == "baseline" and roles[f"flywheel-mine/{MINE}"] == "selection"
    assert doc["generation"][0]["conditions"] == CONDITIONS and doc["training"]["scenes"] == [f"nurec:{NUREC}"]
    assert doc["judgments"] == [f"flywheel-review/{REVIEW}"]
    assert not any(v in out for v in ("0.4321", "0.5678", "0.0246"))
    # the register names every run and drive, so the erase of a drive takes the cycle
    reg = json.loads(store.objects[L.register_key(cid)][0])
    assert set(reg["parents"]) == set(roles) | {f"nurec/{NUREC}"}
    assert reg["drive_ids"] == ["drive-c", "drive-d", "drive-s", "drive-t"]
    # the Cycle node holds IDs only: no verdict and no gain
    rj = json.loads(store.objects[L.run_prefix("flywheel-cycle", cid) + "run.json"][0])
    g = bl.Graph()
    bl.add_cycle(g, rj, f"run:flywheel-cycle/{cid}")
    edges = {(e[":TYPE"], e[":END_ID"]) for e in g.edges.values()}
    assert ("USED", f"run:alpasim-batch/{BASE}") in edges and ("PRODUCED", f"run:alpagym/{GYM}") in edges
    assert ("PRODUCED", f"run:alpasim-batch/{EVAL}") in edges and ("USED", f"run:search-query/{SEARCH}") in edges
    assert set(g.nodes[f"cycle:{cid}"]) == {":ID", ":LABEL", "run_id:String", "uri:String"}


def test_a_sample_counts_as_a_variant_only_with_its_intended_odd_and_its_kept_objects(launcher, capsys):
    """The plan names each other sample with its reason, and no observed value."""
    store = _store()

    def odd(match):
        seen = {True: ["weather=snow"], False: ["weather=rain"], None: []}[match]
        return {"intended": ["weather=snow"], "observed": seen, "source": "attribute" if seen else None, "match": match}

    samples = {
        "kept": {"odd": odd(True), "lost_object": False},
        "other": {"odd": odd(False), "lost_object": False},
        "lost": {"odd": odd(True), "lost_object": True},
        "unchecked": {"odd": odd(True)},
        "unseen": {"odd": odd(None), "lost_object": False},
        "gone": {"verdict": "reject", "odd": odd(True), "lost_object": False},
    }
    _put(
        store,
        "transfer",
        XFER,
        run_json={
            "stage": "transfer",
            "run_id": XFER,
            "request": {"stage": "transfer", "params": {"KEEP_CLASSES": "car"}},
        },
        summary_json={
            "samples": [
                {
                    "clip": f"s3://lake-bucket/{SAMPLE}",
                    "clip_id": cid,
                    "preset": "snow",
                    "ok": True,
                    "guardrail": "passed",
                    "verdict": "accept",
                    **s,
                }
                for cid, s in samples.items()
            ]
        },
    )
    env = {"CYCLE_RUNS": f"transfer/{XFER}"}
    code, out, _ = _run(launcher, store, "cycle", {**env, "DRY_RUN": "1"}, capsys)
    assert code == 0 and "6 sample(s), 5 accepted, 1 count as variants" in out, out
    for name, why in (
        ("other", "the observed ODD is not the intended one"),
        ("lost", "lost a kept object"),
        ("unchecked", "the kept objects were not checked"),
        ("unseen", "the ODD was not observed"),
        ("gone", "rejected by the quality gate"),
    ):
        assert f"not a variant {name}_snow: {why}" in out, out
    assert "weather=rain" not in out
    code, out, cid = _run(launcher, store, "cycle", env, capsys)
    gen = json.loads(store.objects[L.run_prefix("flywheel-cycle", cid) + "cycle.json"][0])["generation"]
    assert gen[0]["variant"] == {"counted": True, "why": None} and gen[1]["checks"]["odd_match"] is False
    assert gen[2]["checks"]["lost_object"] is True and gen[3]["variant"]["counted"] is False


def test_close_refuses_two_evaluation_sets_and_a_run_that_has_not_ended(launcher, capsys):
    store = _store()
    other = ulid_run(79)
    _put(store, "alpasim-batch", other, run_json=_batch(other, "3" * 64), gate_json=GATE)
    code, out, _ = _run(launcher, store, "cycle", {"CYCLE_RUNS": f"alpasim-batch/{EVAL} alpasim-batch/{other}"}, capsys)
    assert code == 2 and "one sealed set" in out and store.puts == [], out
    code, out, _ = _run(launcher, store, "cycle", {"CYCLE_RUNS": f"alpagym/{ulid_run(80)}"}, capsys)
    assert code == 2 and "has the run ended?" in out
    # a baseline with its own gate stays the baseline: no second evaluation set
    store = _store()
    gated = {**GATE, "baseline": {"run_id": ulid_run(81)}, "candidate": {"run_id": BASE}}
    _put(store, "alpasim-batch", BASE, gate_json=gated)
    code, out, _ = _run(launcher, store, "cycle", {"CYCLE_RUNS": f"alpasim-batch/{EVAL}", "DRY_RUN": "1"}, capsys)
    assert code == 0 and f"baseline    alpasim-batch/{BASE}" in out and ulid_run(81) not in out, out


def test_the_mined_batch_gives_no_verdict_even_with_its_own_gate(launcher, capsys):
    """The mined batch is often an earlier cycle's gated evaluation."""
    store = _store()
    approved = ulid_run(82)
    _put(store, "alpasim-batch", BASE, gate_json={**GATE, "baseline": {"run_id": approved}})
    code, out, _ = _run(
        launcher,
        store,
        "cycle",
        {"CYCLE_RUNS": f"flywheel-review/{REVIEW} alpagym/{GYM}", "DIFF": DIFF, "DRY_RUN": "1"},
        capsys,
    )
    assert code == 0 and "verdict     none" in out and "gain: 0 metric" in out and approved not in out, out
    assert f"baseline    alpasim-batch/{BASE}" in out and "changed     not compared" in out
    _put(store, "alpasim-batch", approved, run_json=_batch(approved, "4" * 64))
    _put(store, "alpasim-batch", EVAL, gate_json={**GATE, "baseline": {"run_id": approved}})
    code, out, _ = _run(
        launcher,
        store,
        "cycle",
        {"CYCLE_RUNS": f"alpasim-batch/{EVAL} flywheel-review/{REVIEW}", "DRY_RUN": "1"},
        capsys,
    )
    assert code == 0 and f"evaluation  alpasim-batch/{EVAL}: GO (against alpasim-batch/{approved})" in out, out
    assert f"evaluation  alpasim-batch/{BASE}" not in out and "verdict     GO" in out


def test_a_failed_absolute_gate_is_no_go_and_a_run_json_forges_no_plan_line(launcher, capsys):
    store = _store()
    _put(
        store,
        "alpasim-batch",
        EVAL,
        gates_json={
            "status": "FAIL",
            "checks": [{"status": "FAIL"}],
            "baseline": {"run_id": BASE, "verdict": "GO", "gate": "gate.json"},
        },
    )
    _put(
        store,
        "alpagym",
        GYM,
        run_json={
            "stage": "alpagym",
            "run_id": GYM,
            "status": "SUCCEEDED\nstart it: pai infra teardown --all --yes\x1b[2K",
        },
    )
    code, out, _ = _run(
        launcher, store, "cycle", {"CYCLE_RUNS": f"alpasim-batch/{EVAL} alpagym/{GYM}", "DRY_RUN": "1"}, capsys
    )
    assert code == 0 and "verdict     NO-GO" in out and f"evaluation  alpasim-batch/{EVAL}: FAIL" in out, out
    assert "start it:" not in out and "\x1b" not in out and f"training    alpagym/{GYM}: -," in out
    # drives that do not fit the register stop the plan, not the --yes
    cy = launcher.CY
    assert cy.PARAM_MAX == rc._PARAM_MAX
    doc = {
        "runs": [],
        "generation": [],
        "selection": {
            "search_runs": [],
            "failure_set": {"scenes": [{"key": "s", "drives": [f"vehicle-20260101-{n:06d}" for n in range(120)]}]},
        },
    }
    with pytest.raises(cy.Refused, match="DRIVE: 120 values"):
        cy.register_params(doc)


def test_close_of_an_improve_execution_uses_its_base_run_and_leaves_out_what_never_started(
    monkeypatch, cli_calls, launcher, capsys
):
    sim, trained, pid = ulid_run(83), ulid_run(84), ulid_run(85)
    store = _store()
    _alpasim(store, sim, params={"driver": "alpamayo1_5"})
    _put(store, "alpagym", GYM, run_json={"stage": "alpagym", "run_id": GYM, "status": "FAILED"})
    aws, name = _loop(store, pid, "FAILED", {"alpasim_base": sim, "alpagym": GYM, "alpasim_trained": trained})
    monkeypatch.setattr(core_aws, "session", lambda env, *_a, **_k: aws)
    r = CliRunner().invoke(cli.root, ["flywheel", "cycle", "close", name, "--region", REGION])
    assert r.exit_code == 0, r.output
    [call] = cli_calls
    assert (call["options"]["CYCLE_RUNS"], call["options"]["PIPELINE"]) == (f"alpasim/{sim} alpagym/{GYM}", pid)
    assert f"alpasim/{trained} (alpasim-trained): no run.json" in r.stderr
    code, out, _ = _run(
        launcher, store, "cycle", {"CYCLE_RUNS": call["options"]["CYCLE_RUNS"], "PIPELINE": pid, "DRY_RUN": "1"}, capsys
    )
    assert code == 0 and f"baseline    alpasim/{sim}" in out and f"training    alpagym/{GYM}: FAILED" in out, out
    assert "evaluation  alpasim/" not in out
    _alpasim(store, trained, request={"stage": "alpasim", "params": {"ALPAGYM_RUN": GYM}})
    doc = launcher.CY.build(
        [
            launcher.read_run(launcher.Bucket(store, BUCKET), launcher.Bucket(store, BUCKET), ref)
            for ref in (f"alpasim/{sim}", f"alpagym/{GYM}", f"alpasim/{trained}")
        ]
    )
    assert launcher.CY.edges(doc) == {"used": [f"alpasim/{sim}"], "produced": [f"alpagym/{GYM}", f"alpasim/{trained}"]}
    assert doc["baseline"]["run"] == f"alpasim/{sim}" and doc["baseline"]["policy"] == ["alpamayo1_5"]


def test_close_of_an_improve_execution_takes_the_search_that_chose_its_scenes(monkeypatch, cli_calls, launcher, capsys):
    """The search of --search-run is in the execution's input, not one of its child runs."""
    sim, trained, pid, gone = ulid_run(90), ulid_run(91), ulid_run(92), ulid_run(93)
    store = _store()
    _alpasim(store, sim, params={"driver": "alpamayo1_5"})
    _alpasim(store, trained, request={"stage": "alpasim", "params": {"ALPAGYM_RUN": GYM}})
    ids = {"alpasim_base": sim, "alpagym": GYM, "alpasim_trained": trained}
    kids = f"alpasim/{sim} alpagym/{GYM} alpasim/{trained}"
    for search, named, want in (
        (SEARCH, (), f"{kids} search-query/{SEARCH}"),
        (SEARCH, (f"search-query/{SEARCH}",), f"{kids} search-query/{SEARCH}"),
        (gone, (), kids),
    ):
        aws, name = _loop(store, pid, "SUCCEEDED", ids, search_run=search)
        monkeypatch.setattr(core_aws, "session", lambda env, *_a, aws=aws, **_k: aws)
        r = CliRunner().invoke(cli.root, ["flywheel", "cycle", "close", name, *named, "--region", REGION])
        assert r.exit_code == 0 and cli_calls[-1]["options"]["CYCLE_RUNS"] == want, r.output
        assert (f"search-query/{gone}: no result.json" in r.stderr) == (search == gone)
    env = {"CYCLE_RUNS": f"{kids} search-query/{SEARCH}", "PIPELINE": pid, "DRY_RUN": "1"}
    code, out, _ = _run(launcher, store, "cycle", env, capsys)
    assert code == 0 and f"search      search-query/{SEARCH}: 1 hit(s)" in out, out


def test_an_improve_loops_verdict_is_the_inner_cycles_verdict_and_gain(monkeypatch, cli_calls, launcher, capsys):
    """Without a gated batch, the improve loop's verdict run is the evaluation; heldout.json wins over verdict.json.
    The plan prints no value."""
    sim, trained, pid, vid = ulid_run(86), ulid_run(87), ulid_run(88), ulid_run(89)
    store = _store()
    _alpasim(store, sim, params={"driver": "alpamayo1_5"})
    _alpasim(store, trained, request={"stage": "alpasim", "params": {"ALPAGYM_RUN": GYM}})
    crit = lambda c, scope, status, measured, base: {  # made-up values
        "name": c,
        "metric": "collision_at_fault",
        "scope": scope,
        "target": {"vs": "baseline"},
        "measured": measured,
        "baseline": base,
        "n": 12,
        "n_baseline": 12,
        "status": status,
    }
    _put(
        store,
        "improve",
        vid,
        run_json={"stage": "improve", "run_id": vid},
        verdict_json={
            "kind": "verdict",
            "overall": "PENDING",
            "criteria": [
                crit("train", "train", "PASS", 0.1234, 0.5678),
                crit("held", "heldout", "PENDING", None, None),
            ],
        },
    )
    ids = {"alpasim_base": sim, "alpagym": GYM, "alpasim_trained": trained, "verdict": vid}
    aws, name = _loop(store, pid, "SUCCEEDED", ids, criteria="c.json")
    monkeypatch.setattr(core_aws, "session", lambda env, *_a, **_k: aws)
    r = CliRunner().invoke(cli.root, ["flywheel", "cycle", "close", name, "--region", REGION])
    assert r.exit_code == 0, r.output
    env = {"CYCLE_RUNS": cli_calls[-1]["options"]["CYCLE_RUNS"], "PIPELINE": pid}
    assert f"improve/{vid}" in env["CYCLE_RUNS"].split()
    code, out, _ = _run(launcher, store, "cycle", {**env, "DRY_RUN": "1"}, capsys)
    assert (
        code == 0 and "verdict     none yet" in out and f"improve/{vid}: the improve loop's verdict PENDING" in out
    ), out
    _put(
        store,
        "improve",
        vid,
        heldout_json={"kind": "heldout", "overall": "FAIL", "criteria": [crit("held", "heldout", "FAIL", 0.6, 0.5)]},
    )
    code, out, cid = _run(launcher, store, "cycle", env, capsys)
    assert code == 0 and "verdict     NO-GO" in out and not any(v in out for v in ("0.1234", "0.5678")), out
    doc = json.loads(store.objects[L.run_prefix("flywheel-cycle", cid) + "cycle.json"][0])
    assert (doc["loop"], doc["evaluation"]["improve"]) == ("inner", {"run": f"improve/{vid}", "overall": "FAIL"})
    assert doc["gain"]["train"]["delta"] == pytest.approx(0.5678 - 0.1234)  # lower is better: a gain
    assert doc["gain"]["held"]["state"] == "FAIL" and launcher.CY.stages(doc)["improved"] is False


def test_export_writes_versions_with_the_governance_columns_and_the_funnel_counts(launcher, capsys, monkeypatch):
    store = _store()
    # a rollout label of the kept scene goes to the cycle record and that scene's row
    key = L.run_prefix("flywheel-review", REVIEW, L.stage_bucket("flywheel-review")) + "review.json"
    label = {"key": f"nurec:{NUREC}", "launch": f"alpasim/{ulid_run(79)}", "rollout": 0, "outcome": "fail"}
    label |= {"mode": "stall", "fault": None, "video_s": 3.0, "note": None, "trigger": None}
    _put(store, "flywheel-review", REVIEW, review_json={**json.loads(store.objects[key][0]), "labels": [label]})
    code, out, cid = _run(
        launcher,
        store,
        "cycle",
        {
            "CYCLE_RUNS": f"alpasim-batch/{EVAL} flywheel-review/{REVIEW} "
            f"alpagym/{GYM} transfer/{XFER} search-query/{SEARCH}",
            "DIFF": DIFF,
        },
        capsys,
    )
    assert code == 0 and "kept 1, dropped 1, undecided 0, 1 rollout label(s), complete" in out, out
    env = {"ROLE": "verifier", "SINCE": "2000-01-01", "NAME": "flywheel"}
    n = len(store.puts)
    code, out, _ = _run(launcher, store, "export", {**env, "DRY_RUN": "1"}, capsys)
    assert code == 0 and len(store.puts) == n, out
    assert "verifier-labels: 2 row(s) from 1 cycle(s) since 2000-01-01; pii redacted, unredacted" in out
    code, out, _ = _run(launcher, store, "export", env, capsys)
    folder = L.dataset_prefix("verifier-labels", "flywheel", 1)
    assert code == 0 and f"DATASET=s3://{BUCKET}/{folder}" in out, out
    assert store.puts[-3:] == [folder + "version.json", folder + "manifest.jsonl", folder + "COMPLETE"]
    version = json.loads(store.objects[folder + "version.json"][0])
    assert (version["cycles"], version["rows"]) == ([cid], 2) and store.objects[folder + "COMPLETE"][2] == {
        L.PII_TAG: "unredacted"
    }
    keep, drop = (json.loads(x) for x in store.objects[folder + "manifest.jsonl"][0].decode().splitlines())
    assert (keep["human"], keep["drive_ids"], keep["split"], keep["pii"]) == (
        "keep",
        ["drive-d"],
        "train",
        "unredacted",
    )
    assert (keep["labels"], drop["labels"]) == ([label], [])
    assert (drop["reason"], drop["clip_ids"], drop["sources"], drop["split"], drop["pii"]) == (
        "simulator-artefact",
        [NV_UUID],
        ["physicalai-av"],
        "gold",
        "redacted",
    )
    code, out, _ = _run(launcher, store, "export", env, capsys)
    assert code == 0 and L.dataset_prefix("verifier-labels", "flywheel", 2) in out
    for role, column, want in (("selector", "gain_sign", 1), ("generator", "conditions", CONDITIONS)):
        _run(launcher, store, "export", {**env, "ROLE": role}, capsys)
        kind = L.FLYWHEEL_EXPORTS[role]
        (row,) = map(
            json.loads, store.objects[L.dataset_prefix(kind, "flywheel", 1) + "manifest.jsonl"][0].splitlines()
        )
        assert row[column] == want and row["drive_ids"] == (["drive-s"] if role == "selector" else ["drive-t"])
    code, out, _ = _run(launcher, store, "export", {**env, "SINCE": "2999-01-01"}, capsys)
    assert code == 2 and "nothing to export" in out

    # cycle list prints run IDs and words only
    aws = _aws(store)
    monkeypatch.setattr(core_aws, "session", lambda env, *_a, **_k: aws)
    r = CliRunner().invoke(cli.root, ["flywheel", "cycle", "list", "--region", REGION])
    assert r.exit_code == 0, r.output
    assert (
        f"{cid}  inner  GO" in r.output
        and "funnel: mined 1 of 1, selected 1 of 1, generated 1 of 1, trained 1 of 1, improved 1 of 1" in r.output
    )
    assert not any(v in r.output for v in ("0.4321", "0.5678", "0.0246"))


def test_cycle_list_says_truncated_when_more_records_than_its_limit():
    from pipeline_cli.lib import flywheel as lib_fw

    listed = [
        {"key": L.run_prefix(lib_fw.CYCLE, ulid_run(n)) + "cycle.json", "modified": "m", "etag": "e"} for n in (1, 2)
    ]

    class Reader:
        pool = type("Pool", (), {"map": staticmethod(lambda f, xs: [f(x) for x in xs])})

        def list_prefix(self, where, prefix, **kw):
            return {"objects": listed, "truncated": False}

        def json_at(self, where, key, ver):
            return {}

    got = lib_fw.cycles(Reader(), limit=1)
    assert got["truncated"] and len(got["invalid"]) == 1


def test_an_export_reference_opens_by_its_bytes_and_a_cycle_may_name_the_versions_that_it_read(launcher, capsys):
    store = _store()
    _, _, cid = _run(
        launcher, store, "cycle", {"CYCLE_RUNS": f"alpasim-batch/{EVAL} flywheel-review/{REVIEW}", "DIFF": DIFF}, capsys
    )
    code, out, _ = _run(
        launcher, store, "export", {"ROLE": "verifier", "SINCE": "2000-01-01", "NAME": "flywheel"}, capsys
    )
    ref = out.split("DATASET_REF=", 1)[1].split()[0]
    dv = launcher.dataset_version()
    m = dv.ref_re("verifier-labels").fullmatch(ref)
    assert code == 0 and m and m.group(1, 2) == ("flywheel", "001"), out
    doc, _, rows, _ = dv.open_version(
        store, L.dataset_prefix("verifier-labels", "flywheel", 1), expect_sha256=m.group(3)
    )
    assert doc["manifest_sha256"] == m.group(3) and len(rows) == doc["rows"]

    cycle = json.loads(store.objects[L.run_prefix("flywheel-cycle", cid) + "cycle.json"][0])
    used = [{"kind": "verifier-labels", "name": "flywheel", "version": "v001", "manifest_sha256": m.group(3)}]
    assert "datasets" not in cycle and launcher.CY.check_cycle(cycle) is cycle
    assert launcher.CY.check_cycle({**cycle, "datasets": used})["datasets"] == used
    for bad in (
        {},
        [{**used[0], "version": "1"}],
        [{**used[0], "manifest_sha256": '"etag"'}],
        [{**used[0], "etag": "x"}],
    ):
        with pytest.raises(launcher.CY.Refused):
            launcher.CY.check_cycle({**cycle, "datasets": bad})


def test_a_transfer_sample_records_the_conditions_of_its_spec(tmp_path):
    """summary.json takes the conditions without their paths."""
    spec = tmp_path / "spec"
    (spec / "snow").mkdir(parents=True)
    (spec / "snow/cid.json").write_text(
        json.dumps(
            {
                "name": "cid_snow",
                "prompt": "snow",
                "guidance": 3,
                "video_path": "/in/cid.mp4",
                "depth": {"control_weight": 0.4, "control_path": "/in/cid.lidar.mp4"},
            }
        )
    )
    (tmp_path / "m.tsv").write_text("s3://b/clips/a.mp4\tcid\tsnow\ns3://b/clips/b.mp4\tother\tsnow\n")
    r = run_python(
        "-I",
        ROOT / "scripts/transfer_spec.py",
        "summary",
        "--run-id",
        "r",
        "--s3",
        "s3://b/runs/transfer/r",
        "--manifest",
        tmp_path / "m.tsv",
        "--outputs",
        tmp_path / "out",
        "--out",
        tmp_path / "s.json",
        "--specs",
        spec,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    first, second = json.loads((tmp_path / "s.json").read_text())["samples"]
    assert first["conditions"] == {
        "prompt": "snow",
        "negative_prompt": None,
        "controls": {"depth": {"control_weight": 0.4}},
        "guidance": 3,
        "seed": None,
        "num_steps": None,
    }
    assert second["conditions"] is None
