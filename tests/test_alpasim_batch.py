"""`launch alpasim-batch`: libraries, gates, reports, and scene splits with the leakage check. Offline, on made-up
data."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import types

import pytest

import cfn
from helpers import (
    ALPASIM_PIN,
    CLI,
    alpasim_clone,
    batch_launch_env,
    code_only,
    load_module,
    run_bash,
    run_python,
    stage_sandbox,
    write_exe,
)
from sfn_fakes import FakeCatalog
from stacks import layout
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
AB = load_module("alpasim_batch_lib", ROOT / "scripts/alpasim_batch.py")
LIBRARY = "library:\n  name: core\n  version: 1\n"
DEFAULTS = "defaults:\n  drivers: [vavam]\n  rollouts: 2\n"
GATE = "  - metric: collision_at_fault\n    max: 0\n"
TAGS = "    odd: [weather=clear, critical_objects=pedestrian, critical_objects=cyclist]\n    requirements: [REQ-1]\n"
SCENARIO = "  - id: left-turn\n    scenes: [clipgt-a]\n" + TAGS


def _rid(n: int) -> str:
    return layout.new_run_id(ms=1_800_000_000_000, rnd=n)


NR1, NRG, NRT, NRO, NRX = (_rid(n) for n in (11, 12, 13, 14, 15))  # NuRec runs of the libraries and splits
GYM = _rid(16)  # AlpaGym weights that a library evaluates
TRAINED = f"{{driver: alpamayo1_5, alpagym_run: {GYM}}}"
SCENE_UUID = "0a1b2c3d-0000-4000-8000-000000000001"  # a made-up scene catalogue UUID
CONSISTENCY = f"  - id: realism\n    scenes: [nurec:{NR1}]\n    consistency: true\n    drivers: [alpamayo1_5]\n"
RUN = layout.new_run_id(ms=1_800_000_000_000, rnd=3)


def _library(runs: str = SCENARIO, gates: str | None = GATE, library: str = LIBRARY, defaults: str = DEFAULTS) -> str:
    """One scenario on an NVIDIA scene, two vavam rollouts and one gate, each part replaceable."""
    return library + defaults + (f"gates:\n{gates}" if gates is not None else "") + "runs:\n" + runs


# a relative gate: no new at-fault collision (required), progress within 0.1 (supporting) (D7)
POLICY = (
    "gate_policy:\n  version: 1\n  metrics:\n    collision_at_fault: {stat: new_events}\n"
    "    progress: {tier: supporting, max_drop: 0.1}\n"
)


def _policy_library(rollouts: int = 10, policy: str = POLICY) -> str:
    """No absolute gate: the relative verdict alone decides the exit code."""
    return _library(gates=None, defaults=f"defaults:\n  drivers: [vavam]\n  rollouts: {rollouts}\n") + policy


def _load(tmp_path, text: str, name: str = "lib.yaml"):
    """(runs, library) as main() reads a batch file. A ValueError is exit 2."""
    path = tmp_path / name
    path.write_text(text)
    items = AB.load_batch(path)
    runs = AB.expand(items)
    return runs, AB.load_library(path, items, runs)


def _ok(run: dict, *values: dict, n: int | None = None) -> dict:
    """An OK launch with one rollout row per mapping in `values`. {"error": True} marks a failed rollout."""
    rows = [{"metrics": {k: v for k, v in x.items() if k != "error"}, "error": bool(x.get("error"))} for x in values]
    return {
        **run,
        "n": run["n"] if n is None else n,
        "status": "OK",
        "run_id": _rid(100 + run["n"]),
        "instance": f"i-{run['n']}",
        "s3": f"s3://b/{layout.run_prefix('alpasim', _rid(100 + run['n']))}",
        "metrics": {"m": 0.0},
        "per_rollout": rows,
    }


def _record(run: dict, **kw) -> dict:
    """run.json params of a launch that ran what the batch asked for. `kw` replaces some."""
    return {
        "traffic": run["traffic"],
        "renderer": run["renderer"],
        "scene_has_map": None,
        "start_offset_us": run["start_us"] or None,
        "driver": AB.L.driver_parts(run["driver"])[0],
        "harmonizer": "1" if run["harmonizer"] else "0",
        "wiz_extra": run["wiz_extra"],
        "planner_delay_ms": "0",
        **kw,
    }


def _executed(run: dict, **kw) -> dict:
    """wizard-config.yaml values of such a launch: a 20 s rollout after a 1.7 s warm-up. `kw` replaces some."""
    return {
        "n_rollouts": run["requested_rollouts"],
        "n_sim_steps": 200,
        "control_timestep_us": 100_000,
        "planner_delay_us": 0,
        "start_us": int(run["start_us"]) if run["start_us"] else None,
        "parse_unstructured_debug_info": False,
        "force_gt_duration_us": 1_700_000,
        "skip_driver_during_force_gt": False,
        "min_traffic_duration_us": 3_000_000,
        **kw,
    }


def _batch_record(results: list[dict], runs: list[dict], library: dict | None) -> dict:
    """The run.json of batch RUN, with no S3 read."""
    return AB.batch_record(
        results,
        runs,
        library,
        bucket="b",
        run_id=RUN,
        started="2026-10-31T00:00:00Z",
        batch_file="lib.yaml",
        batch_copy="batch.yaml",
        batch_sha256="ab" * 32,
        region=None,
        resolve=False,
    )


def _batch_dir(
    tmp_path, text: str, rows: list[dict], rec: dict | None = None, ex: dict | None = None, name: str = "batch", **patch
):
    """OK launches whose record and wizard-config.yaml match. `rec`, `ex` and `patch` replace keys."""
    d = tmp_path / name
    d.mkdir()
    (d / "batch.yaml").write_text(text)
    results = [
        {**_ok(r, *rows), "record": _record(r, **(rec or {})), "executed": _executed(r, **(ex or {})), **patch}
        for r in AB.expand(AB.load_batch(d / "batch.yaml"))
    ]
    (d / "runs.json").write_text(json.dumps(results))
    return d


def _report(
    tmp_path, d, text: str | None = None, *extra: str, out: str = "out"
) -> tuple[subprocess.CompletedProcess, dict | None]:
    """`--report <d>` with an aws on PATH that fails the test if it is called."""
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    write_exe(stub, "aws", 'echo "aws called: $*" >&2; exit 99\n')
    lib, out = tmp_path / "lib.yaml", tmp_path / out
    lib.write_text(text or (d / "batch.yaml").read_text())
    r = run_python(
        ROOT / "scripts/alpasim_batch.py",
        lib,
        "--report",
        d,
        "--out",
        out,
        *extra,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert "aws called" not in r.stderr, r.stderr
    return r, (json.loads((out / "gates.json").read_text()) if (out / "gates.json").exists() else None)


def _csv(path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def test_stats_and_deltas_pair_scenarios(tmp_path):
    """A case is the mean over OK launches with no failed rollout. Deltas need both drivers. Traffic never pools."""
    runs = AB.expand(
        [
            {"label": "a", "scenes": ["clipgt-a"], "drivers": ["vavam", "alpamayo1_5"], "rollouts": 2},
            {
                "label": "a",
                "scenes": ["clipgt-a"],
                "drivers": ["vavam", "alpamayo1_5"],
                "rollouts": 2,
                "traffic": "catk",
            },
            {"label": "b", "scenes": ["clipgt-b"], "drivers": ["vavam"], "rollouts": 2},
        ]
    )
    values = {
        ("a", "replay", "vavam"): (0.0, 1.0),
        ("a", "replay", "alpamayo1_5"): (1.0, 1.0),
        ("a", "catk", "vavam"): (0.2, 0.2),
        ("a", "catk", "alpamayo1_5"): (0.4, 0.6),
        ("b", "replay", "vavam"): (0.0, 0.0),
    }
    results = [_ok(r, *({"m": v} for v in values[(r["label"], r["traffic"], r["driver"])])) for r in runs]
    # a launch with a failed rollout stays out of the statistics
    results.append(_ok(runs[0], {"m": 100.0}, {"m": 100.0, "error": True}, n=99))
    AB.write_reports(results, tmp_path, ["m"])
    got = {(r["driver"], r["traffic"]): r for r in _csv(tmp_path / "stats.csv") if r["metric"] == "m"}
    assert {
        k: (r["scenarios"], r["scenarios_with_value"], r["rollouts"], r["mean"], r["sd"]) for k, r in got.items()
    } == {
        ("vavam", "replay"): ("2", "2", "4", "0.250", "0.354"),
        ("alpamayo1_5", "replay"): ("1", "1", "2", "1.000", ""),
        ("vavam", "catk"): ("1", "1", "2", "0.200", ""),
        ("alpamayo1_5", "catk"): ("1", "1", "2", "0.500", ""),
    }
    d = {r["traffic"]: r for r in _csv(tmp_path / "deltas.csv") if r["metric"] == "m"}
    assert {
        k: (r["driver_a"], r["driver_b"], r["pairs"], r["only_a"], r["only_b"], r["mean_delta"]) for k, r in d.items()
    } == {
        "replay": ("alpamayo1_5", "vavam", "1", "0", "1", "-0.500"),
        "catk": ("alpamayo1_5", "vavam", "1", "0", "0", "-0.300"),
    }


def test_own_measures_have_their_own_table_over_cases_and_no_gate(tmp_path):
    """The own measures are the driver's comfort against the log. No gate reads them."""
    runs = AB.expand([{"label": "a", "scenes": ["clipgt-a", "clipgt-b"], "drivers": ["vavam"], "rollouts": 2}])

    def own(d: float, g: float) -> dict:
        def side(v: float) -> dict:
            return {"n": 10, "seconds": 1.0, **dict.fromkeys(AB.L.OWN_MEASURES), "acc_lon_rms_mps2": v}

        return {"driver": side(d), "log": side(g), "controller": side(d + 0.1)}

    results = [_ok(r, {"m": 0.0}, {"m": 0.0}) for r in runs]
    for r, pairs in zip(results, (((1.0, 0.5), (1.4, 0.5)), ((2.0, 1.0), (2.0, 1.0)))):
        for x, (d, g) in zip(r["per_rollout"], pairs):
            x["own"] = own(d, g)
    rows = AB.L.own_stats(results)
    assert [(r["measure"], r["scenarios"], r["rollouts"]) for r in rows] == [("acc_lon_rms_mps2", 2, 4)]
    (r,) = rows
    assert (r["driver_mean"], r["log_mean"], r["delta_mean"]) == (
        pytest.approx(1.6),
        pytest.approx(0.75),
        pytest.approx(0.85),
    )
    assert r["delta_lower95"] < 0.85 < r["delta_upper95"] and r["controller_mean"] == pytest.approx(1.7)
    AB.write_reports(results, tmp_path, ["m"])
    md, html = (tmp_path / "summary.md").read_text(), (tmp_path / "report.html").read_text()
    assert "## The batch's own measures (not AlpaSim's)" in md and "Advisory: no gate reads them" in md
    assert "The batch&#x27;s own measures (not AlpaSim&#x27;s)" in html
    assert "acc_lon_rms_mps2" not in (tmp_path / "summary.csv").read_text()  # never among AlpaSim's metrics
    AB.write_reports([_ok(r, {"m": 0.0}) for r in runs], tmp_path, ["m"])
    assert "The batch's own measures" not in (tmp_path / "summary.md").read_text()


def test_parse_summary_keeps_rollouts_and_filters_names():
    """actors_seen: a null obstacle distance means no road user, no distance means no scorer."""
    doc = {
        "metrics_results": [{"collision_at_fault": 0.5, "collision_at_fault_std": 0.1, "a<b": 1.0, "n": True}],
        "rollouts": [
            {"metrics": {"collision_at_fault": 1.0, "x<script>": 2.0, "progress": float("nan")}},
            {"metrics": {"collision_at_fault": 0.0, "error": "timeout"}},
            "junk",
            {"metrics": {"collision_at_fault": 0.0, "min_distance_to_obstacle_m": None}},
            {"metrics": {"collision_at_fault": 0.0, "min_distance_to_obstacle_m": 4.5}},
        ],
    }
    means, rows = AB.parse_summary(doc)
    assert means == {"collision_at_fault": 0.5}
    assert rows == [
        {"metrics": {"collision_at_fault": 1.0}, "error": False, "actors_seen": None},
        {"metrics": {"collision_at_fault": 0.0}, "error": True, "actors_seen": None},
        {"metrics": {}, "error": True, "actors_seen": None},
        {"metrics": {"collision_at_fault": 0.0}, "error": False, "actors_seen": False},
        {
            "metrics": {"collision_at_fault": 0.0, "min_distance_to_obstacle_m": 4.5},
            "error": False,
            "actors_seen": True,
        },
    ]
    assert AB.parse_summary({"metrics_results": []}) == (None, [])
    assert AB.parse_summary({"metrics_results": {"KPI": 1}, "rollouts": 3}) == (None, [])


def test_each_rollout_keeps_alpasim_s_ids_and_its_facts_from_the_host(monkeypatch):
    """failure_reason stays only as a word. read_results joins rollout-facts.json by the IDs."""
    summary = {
        "metrics_results": [{"collision_at_fault": 0.5}],
        "rollouts": [
            {
                "scene_key": "clipgt-a",
                "rollout_id": "r0",
                "status": "fail",
                "failure_reason": "collision_at_fault",
                "metrics": {"collision_at_fault": 1.0},
            },
            {
                "scene_key": "clipgt-a",
                "rollout_id": "../r1",
                "status": "fail",
                "failure_reason": "Traceback (most recent",
                "metrics": {"error": "Traceback"},
            },
        ],
    }
    _, rows = AB.parse_summary(summary)
    assert {k: rows[0][k] for k in ("clipgt_id", "rollout_id", "status", "failure_reason")} == {
        "clipgt_id": "clipgt-a",
        "rollout_id": "r0",
        "status": "fail",
        "failure_reason": "collision_at_fault",
    }
    assert "rollout_id" not in rows[1] and "failure_reason" not in rows[1] and rows[1]["status"] == "fail"
    side = {
        "n": 20,
        "seconds": 2.0,
        "acc_lon_rms_mps2": 1.2,
        "acc_lat_rms_mps2": 0.4,
        "decel_peak_mps2": 2.5,
        "jerk_lon_rms_mps3": 3.0,
        "yaw_reversals_per_min": None,
    }
    kin = {
        "v": 1,
        "estimator": "poses",
        "rms": "unweighted",
        "step_ms": 100.0,
        "window_us": [1_000_000, 3_500_000],
        "parts": 1,
        "driver": side,
        "log": {**side, "acc_lon_rms_mps2": 0.7},
        "controller": None,
    }
    facts = {
        "v": 1,
        "rollouts": [
            {
                "clipgt_id": "clipgt-a",
                "rollout_id": "r0",
                "motion": None,
                "events": {
                    "v": 2,
                    "first_us": 0,
                    "handover_us": 1_000_000,
                    "last_us": 3_500_000,
                    "step_us": 100_000,
                    "metrics": {"collision_at_fault": {"t_us": 3_500_000, "index": 35}},
                    "n_frames": 40,
                    "spans": {"collision_at_fault": [[35, 35, True]]},
                },
                "kinematics": kin,
            }
        ],
    }
    run = {"n": 1, "status": "OK", "bucket": "b", "run_id": _rid(101)}
    docs = {"aggregate/results-summary.json": summary, "rollout-facts.json": facts}
    monkeypatch.setattr(AB.L, "read_json_s3", lambda uri, region: docs.get(uri.rsplit(f"{run['run_id']}/", 1)[1]))
    monkeypatch.setattr(AB.L, "read_text_s3", lambda uri, region: None)
    results = [dict(run)]
    AB.read_results(results, "b", None)
    (one, two) = results[0]["per_rollout"]
    assert AB.FACTS.cue(one["facts"], "collision_at_fault") == {"at_s": 2.5, "video_s": 3.5} and "facts" not in two
    # comfort goes to the own measures only
    assert one["own"]["driver"]["acc_lon_rms_mps2"] == 1.2 and "kinematics" not in one["facts"]
    assert "own" not in two and set(one["metrics"]) == {"collision_at_fault"}
    del docs["rollout-facts.json"]
    results = [dict(run)]
    AB.read_results(results, "b", None)
    assert results[0]["status"] == "OK" and "facts" not in results[0]["per_rollout"][0]


def _failed(*phases: str) -> dict:
    """A run.json that failed at its last phase."""
    return {"status": "FAILED", "timings": [{"phase": p} for p in phases], "failure": {"phase": phases[-1]}}


WIZ = "wizard: tutorial (gpus=1; scene auto-DL + sim)"
RC1 = "INCOMPLETE: rc=1 aggregate_objects=0 (see txt-logs/ and alpasim.log)"
# a retried error (the first render of a new NRE process) gives no cause
RETRY = "sensorsim RPC render failed with DEADLINE_EXCEEDED; retrying in 0.5s: Stopped waiting for backend\n"


@pytest.mark.parametrize(
    "status,record,catalog,log,want",
    [
        ("OK", None, None, None, None),
        (
            "FAIL",
            None,
            {"status": "cancelled", "reason": "never started: no capacity for g6e.4xlarge"},
            None,
            ("no_capacity", "never started: no capacity for g6e.4xlarge"),
        ),
        (
            "FAIL",
            None,
            {"status": "interrupted", "reason": "spot interruption notice: terminate at <time>"},
            None,
            ("interrupted", "spot interruption notice: terminate at <time>"),
        ),
        (
            "FAIL",
            _failed("setup: deps + clone", "FAIL: Hugging Face token or licence (the hf lines above)"),
            None,
            None,
            ("setup", "FAIL: Hugging Face token or licence (the hf lines above)"),
        ),
        # a scene check before the wizard is the scene's data, not the setup
        (
            "FAIL",
            _failed("FAIL: map check of s3://b/m.xodr (rule and pose above)"),
            None,
            None,
            ("map_or_route", "FAIL: map check of s3://b/m.xodr (rule and pose above)"),
        ),
        (
            "FAIL",
            _failed("FAIL: own scene s1 has no ego box: add a vehicle"),
            None,
            None,
            ("scene_invalid", "FAIL: own scene s1 has no ego box: add a vehicle"),
        ),
        (
            "FAIL",
            _failed(WIZ, "INCOMPLETE: rc=124 aggregate_objects=0 (see txt-logs/)"),
            None,
            "1 jobs failed:\n",
            ("time_limit", "INCOMPLETE: rc=124 aggregate_objects=0 (see txt-logs/)"),
        ),
        ("DROPPED", None, None, "CUDA out of memory", ("black_frames", "")),
        # a vector map that does not load is an INVALID_SCENE too, and the map rule comes first
        (
            "FAIL",
            _failed(WIZ, RC1),
            None,
            "x\n  Scene c: INVALID_SCENE: Scene 'c' is invalid: failed to load vector map: e",
            ("map_or_route", "Scene c: INVALID_SCENE: Scene 'c' is invalid: failed to load vector map: e"),
        ),
        (
            "FAIL",
            _failed(WIZ, RC1),
            None,
            "No data source found for scene_id: c\n",
            ("scene_invalid", "No data source found for scene_id: c"),
        ),
        # the failed job's own line. Escapes and control characters go, 200 at most.
        (
            "FAIL",
            _failed(WIZ, RC1),
            None,
            "StatusCode.DEADLINE_EXCEEDED\n2 jobs failed:\n  Scene c: \x1b[31mtorch."
            "OutOfMemoryError: CUDA out of memory\x07 " + "x" * 300,
            ("gpu_memory", "Scene c: torch.OutOfMemoryError: CUDA out of memory " + "x" * 148),
        ),
        (
            "FAIL",
            _failed(WIZ, RC1),
            None,
            "grpc: StatusCode.DEADLINE_EXCEEDED\n",
            ("service_start", "grpc: StatusCode.DEADLINE_EXCEEDED"),
        ),
        (
            "FAIL",
            _failed(WIZ, RC1),
            None,
            "1 jobs failed:\n  Scene c: Ego trajectory ended early.\n",
            ("rollout_error", "Scene c: Ego trajectory ended early."),
        ),
        ("NO_METRICS", {"status": "SUCCEEDED"}, None, "", ("no_metrics", "")),
        # a retried error is no cause: a run that ended OK, a failed job's line, a recovered rollout
        ("NO_METRICS", {"status": "SUCCEEDED", "timings": [{"phase": WIZ}]}, None, RETRY, ("no_metrics", "")),
        (
            "FAIL",
            _failed(WIZ, RC1),
            None,
            RETRY + "1 jobs failed:\n  Scene c: Ego trajectory ended early.\n",
            ("rollout_error", "Scene c: Ego trajectory ended early."),
        ),
        (
            "FAIL",
            _failed(WIZ, RC1),
            None,
            RETRY + "Retrying failed rollout: scene=c retry=1/2 error=CUDA out of memory\n",
            ("unknown", RC1),
        ),
        ("FAIL", _failed(WIZ, RC1), None, None, ("unknown", RC1)),
        ("FAIL", None, None, None, ("unknown", "no run.json: it did not start, or it stopped before its record")),
    ],
)
def test_launch_cause_names_why_a_launch_did_not_end_ok(status, record, catalog, log, want):
    """Order: batch status, run.json phases, status record, wizard log tail. The first rule wins."""
    assert AB.launch_cause(status, record, catalog, log) == want


def test_html_report_is_static_and_escaped(tmp_path):
    """A CSP that loads nothing, no script, no URL, and the CATK licence warning."""
    (run,) = AB.expand([{"label": "<script>alert(1)</script>", "scenes": ["clipgt-a"], "traffic": "catk"}])
    summary_csv, _ = AB.write_reports([_ok(run, {"m": 1.0})], tmp_path, ["m"], [("batch file", "b<i>.yaml")])
    report = (summary_csv.parent / "report.html").read_text()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in report and "b&lt;i&gt;.yaml" in report
    assert "<script" not in report.lower() and "http://" not in report and "https://" not in report
    csp = "default-src 'none'; style-src 'unsafe-inline'"
    assert f'<meta http-equiv="Content-Security-Policy" content="{csp}">' in report
    assert (
        "dataset agreement (THIRD_PARTY_LICENSES.md)" in report
        and "CATK" in report
        and '<td class="st-ok">OK</td>' in report
    )


@pytest.mark.parametrize(
    "text,err",
    [
        (_library(SCENARIO.replace("weather=clear", "weather=sunny")), "tag_schema"),
        (_library(SCENARIO.replace("weather=clear", "weather=clear, weather=rain")), "single-valued"),
        (_library(SCENARIO + SCENARIO), "duplicate id"),
        (_library(SCENARIO.replace("id: left-turn", "id: 001")), "as a string"),
        (_library(SCENARIO.replace("[REQ-1]", "[001]")), "as strings"),
        (_library(SCENARIO.replace("[clipgt-a]", "[clipgt-a, clipgt-b]")), "exactly one scene"),
        (_library(SCENARIO.replace("[clipgt-a]", '["suite:public_2601"]')), "exactly one scene"),
        (_library(defaults="defaults:\n  drivers: [vavam]\n"), "rollouts >= 1"),
        (_library(gates=GATE.replace("max: 0", "max: .inf")), "finite number"),
        (_library(gates=GATE.replace("max: 0", 'max: "nan"')), "finite number"),  # v > nan is never true
        (_library(gates=GATE + "    min: 0\n"), "exactly one of max, min"),
        (_library(gates=GATE.replace("collision_at_fault", "offroad_or_collision")), "offroad at 0"),
        (_library(gates=GATE + "    mark: optional\n"), "mark must be"),
        (_library(gates=GATE.replace("max", "min") + "    stat: upper95\n"), "upper95"),
        (
            _library(gates=GATE.replace("collision_at_fault", "plan_deviation") + "    stat: upper95\n"),
            "not an event metric",
        ),
        (_library(gates=GATE + "    driver: alpamayo1_5\n"), "no scenario runs driver"),
        (_library(gates=GATE + "    requirement: REQ-9\n"), "no scenario lists requirement"),
        (_library(SCENARIO + "    wiz_extra: runtime.simulation_config.n_rollouts=3\n"), "may not set"),
        (_library(SCENARIO + "    wiz_extra: eval.parse_unstructured_debug_info=true\n"), "may not set"),
        (_library(SCENARIO + "    label: x\n"), "label is its id"),
        (_library(gates=None, library=""), "only with a library: block"),
        (_library(SCENARIO.replace(TAGS, ""), library=""), "gates: needs a library: block"),
        # consistency: true (D3): only what both passes can hold equal
        (_library(CONSISTENCY, gates=None, library=""), "only with a library: block"),
        (_library(SCENARIO + CONSISTENCY.replace("alpamayo1_5", "vavam")), r"Alpamayo \(1, 1\.5\)"),
        (_library(SCENARIO + CONSISTENCY.replace("alpamayo1_5", "alpamayo2")), r"Alpamayo \(1, 1\.5\)"),
        (_library(SCENARIO + CONSISTENCY.replace("    drivers: [alpamayo1_5]\n", "")), "names its own drivers"),
        (_library(SCENARIO + CONSISTENCY.replace(f"nurec:{NR1}", f"nurec:{NR1}:repackaged")), "nurec:<run-id> scene"),
        (_library(SCENARIO + CONSISTENCY.replace(f"nurec:{NR1}", "clipgt-a")), "nurec:<run-id> scene"),
        (_library(SCENARIO + CONSISTENCY + '    asset_swap: "4:12"\n'), "no asset_swap"),
        (_library(SCENARIO + CONSISTENCY + "    wiz_extra: a.b=1\n"), "takes no wiz_extra"),
        (_library(SCENARIO + CONSISTENCY + "    requirements: [REQ-1]\n"), "no requirements"),
        (_library(SCENARIO + CONSISTENCY + "    traffic: catk\n"), "traffic must be replay"),
        (_library(SCENARIO + CONSISTENCY.replace("true", "1")), "true or false"),
        (_library(SCENARIO + CONSISTENCY, gates=GATE + "    driver: alpamayo1_5\n"), "covers no scenario x driver"),
        # uuid: the artifact of an NVIDIA scene, one per scenario
        (_library(SCENARIO + "    uuid: 0A1B2C3D-0000-4000-8000-000000000001\n"), "uuid must be the artifact uuid"),
        (
            _library(SCENARIO.replace("clipgt-a", f"nurec:{NR1}") + f"    uuid: {SCENE_UUID}\n"),
            "uuid pins an NVIDIA scene",
        ),
        (_library(defaults=DEFAULTS + f"  uuid: {SCENE_UUID}\n"), "not a default"),
        # alpagym_run: alpamayo1_5 only, on a closed-loop library scenario
        (
            _library(defaults=DEFAULTS.replace("[vavam]", f"[{TRAINED.replace('alpamayo1_5', 'vavam')}]")),
            "driver entry",
        ),
        (
            _library(defaults=DEFAULTS.replace("[vavam]", "[{driver: alpamayo1_5, alpagym_run: r1}]")),
            "alpagym_run must",
        ),
        (_library(defaults=DEFAULTS.replace("[vavam]", f'["alpamayo1_5@alpagym:{GYM}"]')), "not the label"),
        (_library(SCENARIO + CONSISTENCY.replace("[alpamayo1_5]", f"[{TRAINED}]")), r"Alpamayo \(1, 1\.5\)"),
        (f"runs:\n  - scenes: [clipgt-a]\n    drivers: [{TRAINED}]\n", "driver entry of a library scenario"),
        # gate_policy needs a contract metric with a direction. A relative stat compares two batches, so gates: cannot
        # take one (D7)
        (_policy_library(policy=POLICY.replace("progress", "gt_dist_traveled_m")), "metric_contract.json"),
        (_policy_library(policy=POLICY.replace("collision_at_fault", "progress_rel")), "not an event metric"),
        (_library(gates=GATE + "    stat: new_events\n"), "give it in gate_policy"),
    ],
)
def test_library_refuses_bad_scenarios_and_gates(tmp_path, text, err):
    """All is checked before any launch: nothing is silently ignored."""
    with pytest.raises(ValueError, match=err):
        _load(tmp_path, text)


def test_start_us_and_library_launch_env(monkeypatch, tmp_path):
    """A scenario's start comes before the eval override. No start, weights or requirement from the operator's shell
    reaches a library launch."""
    runs, library = _load(
        tmp_path,
        _library(
            "  - id: own\n    scenes: [nurec:r1]\n    start_us: 3000000\n"
            "  - id: nvidia\n    scenes: [clipgt-a]\n    uuid: 0a1b2c3d-0000-4000-8000-000000000001\n"
            "    start_us: 3000000\n    wiz_extra: a.b=1\n",
            gates="",
        ),
    )
    own, nvidia = runs
    assert own["scene_env"] == {"NUREC_RUN": "r1", "START_OFFSET_US": "3000000"} and own["label"] == "own"
    assert own["wiz_extra"] == "runtime.simulation_config.n_rollouts=2;eval.parse_unstructured_debug_info=false"
    assert nvidia["wiz_extra"].split(";") == [
        "a.b=1",
        "runtime.simulation_config.n_rollouts=2",
        "eval.parse_unstructured_debug_info=false",
    ]
    assert nvidia["scene_env"]["SCENE_START_US"] == "3000000" and "START_OFFSET_US" not in nvidia["scene_env"]
    assert [sc["key"] for sc in library["scenarios"]] == ["core@1/own", "core@1/nvidia"]
    shell = {
        "START_OFFSET_US",
        "ALPAGYM_RUN",
        "DRIVER_CKPT_S3",
        "A2E_CHECKPOINT_RUN",
        "REQUIREMENT",
        "PLANNER_DELAY_MS",
    }
    for k in shell:
        monkeypatch.setenv(k, "x")
    monkeypatch.setenv("SCENE_START_US", "x")  # the item's own start replaces the shell's
    seen = batch_launch_env(AB, nvidia, tmp_path, monkeypatch)
    assert not shell & set(seen) and seen["SCENE_START_US"] == "3000000"
    # a plain batch item keeps the operator's values, but never a requirement
    (plain,) = AB.expand([{"scenes": ["clipgt-a"], "drivers": ["alpamayo1_5"]}])
    seen = batch_launch_env(AB, plain, tmp_path, monkeypatch)
    assert seen["ALPAGYM_RUN"] == seen["PLANNER_DELAY_MS"] == "x" and "REQUIREMENT" not in seen


def test_a_uuid_scenario_launches_its_artifact_and_a_scene_id_alone_warns(monkeypatch, tmp_path, capsys):
    """The shell's SCENE_UUID reaches no other item."""
    runs, library = _load(
        tmp_path, _library(SCENARIO.replace("left-turn", "pinned") + f"    uuid: {SCENE_UUID}\n" + SCENARIO, gates="")
    )
    pinned, newest = runs
    assert pinned["scene_env"] == {"SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID} and pinned["label"] == "pinned"
    assert newest["scene_env"] == {"SCENE_IDS": "clipgt-a"}
    assert [sc["uuid"] for sc in library["scenarios"]] == [SCENE_UUID, ""]
    assert batch_launch_env(AB, pinned, tmp_path, monkeypatch)["SCENE_UUID"] == SCENE_UUID
    monkeypatch.setenv("SCENE_UUID", SCENE_UUID)
    assert "SCENE_UUID" not in batch_launch_env(AB, newest, tmp_path, monkeypatch)
    AB.print_plan(runs, library, tmp_path / "lib.yaml")
    out = capsys.readouterr()
    assert f"scenario core@1/pinned: clipgt-a uuid {SCENE_UUID}" in out.out
    unpinned = (
        "has no sha256: the run records the sha256 of the bytes that it gets; not pinned (add sha256: from "
        "run.json of its NuRec or AlpaSim run)"
    )
    assert out.err.splitlines() == [
        "WARNING: scenario left-turn: clipgt-a has no uuid: the newest artifact of that "
        "scene ID; not reproducible (add uuid: from the pinned AlpaSim's "
        "data/scenes/clip_catalog.csv)",
        f"WARNING: scenario core@1/pinned: clipgt-a {unpinned}",
        f"WARNING: scenario core@1/left-turn: clipgt-a {unpinned}",
    ]


def test_a_scenario_pins_its_scene_bytes_and_the_batch_records_its_scene_set(monkeypatch, tmp_path):
    """The runner stops on other bytes. The scene set's sha256 needs the bytes of every scenario."""
    pin, other = "a1" * 32, "b2" * 32  # made-up scene sha256 values
    own = f"  - id: own\n    scenes: [nurec:{NR1}]\n    sha256: {pin}\n" + TAGS
    runs, library = _load(tmp_path, _library(own + SCENARIO))
    pinned, loose = runs
    assert pinned["scene_env"] == {"NUREC_RUN": NR1, "SCENE_SHA256": pin} and "SCENE_SHA256" not in loose["scene_env"]
    assert batch_launch_env(AB, pinned, tmp_path, monkeypatch)["SCENE_SHA256"] == pin
    monkeypatch.setenv("SCENE_SHA256", other)
    assert "SCENE_SHA256" not in batch_launch_env(AB, loose, tmp_path, monkeypatch)
    monkeypatch.undo()  # the stub of Popen: batch_record reads the checkout's git commit
    for bad, why in (
        (_library(own.replace(pin, pin.upper())), "64 lower-case hex"),
        (_library(defaults=DEFAULTS + f"  sha256: {pin}\n"), "not a default"),
    ):
        with pytest.raises(ValueError, match=why):
            _load(tmp_path, bad)
    # a launch's run.json records the one sha256 of its scene input
    assert AB.scene_sha256({"inputs": [{"name": "scene:clipgt-a", "sha256": other}, {"name": "batch_file"}]}) == other
    assert AB.scene_sha256({"inputs": [{"name": "scene_usdz", "uri": "s3://b/x.usdz", "etag": "e"}]}) is None
    ok = [{**_ok(r, {"m": 0.0}), "record": {"scene_sha256": s}} for r, s in zip(runs, (pin, other))]
    lines = sorted([f"own\tnurec:{NR1}\t{pin}", f"left-turn\tclipgt-a\t{other}"])
    got = AB.L.scene_set(library, ok)
    assert (got["sha256"], got["unpinned"]) == (hashlib.sha256("\n".join(lines).encode()).hexdigest(), ["left-turn"])
    m = _batch_record(ok, runs, library)
    assert m["params"]["scene_set_sha256"] == got["sha256"] and m["scene_set"] == got
    assert [sc["sha256"] for sc in m["scenarios"]] == [pin, None]
    # unknown: no recorded sha256, or other bytes than the pin
    for records in ((pin, None), (other, other)):
        ok = [{**x, "record": {"scene_sha256": s}} for x, s in zip(ok, records)]
        assert AB.L.scene_set(library, ok)["sha256"] is None
        assert "scene_set_sha256" not in _batch_record(ok, runs, library)["params"]


def _strings(doc) -> set[str]:
    """Every key and string value of a JSON document."""
    if isinstance(doc, dict):
        return {*doc, *(s for v in doc.values() for s in _strings(v))}
    if isinstance(doc, list):
        return {s for v in doc for s in _strings(v)}
    return {doc} if isinstance(doc, str) else set()


def test_batch_record_names_its_launches_without_verdicts(tmp_path):
    runs, library = _load(
        tmp_path,
        _library(SCENARIO + "  - id: own\n    scenes: [nurec:r1]\n    start_us: 3000000\n    odd: [weather=rain]\n"),
    )
    rows = ({"collision_at_fault": 1.0}, {"collision_at_fault": 0.0})
    ok = [_ok(r, *rows) for r in runs]
    m = _batch_record(ok, runs, library)
    prefix = f"s3://b/runs/stage=alpasim-batch/dt={layout.run_dt(RUN)}/run_id={RUN}/"  # the batch's own folder
    assert AB.RM.validate(m) == [] and (m["schema_version"], m["stage"], m["run_id"]) == (2, "alpasim-batch", RUN)
    assert m["exit_code"] == 0 and m["run_uri"] == prefix and set(m["code"]) >= {"git_sha", "git_dirty"}
    assert [p["run_id"] for p in m["parents"]] == [_rid(101), _rid(102)]
    assert [e["uri"] for e in m["inputs"]] == [
        prefix + "batch.yaml",
        f"s3://b/{layout.run_prefix('alpasim', _rid(101))}aggregate/results-summary.json",
        f"s3://b/{layout.run_prefix('alpasim', _rid(102))}aggregate/results-summary.json",
    ]
    assert m["params"] == {
        "batch_file": "lib.yaml",
        "batch_sha256": "ab" * 32,
        "library": "core",
        "library_version": "1",
        "library_sha256": library["sha256"],
    }
    assert m["scenarios"] == [
        {
            "key": "core@1/left-turn",
            "odd": ["weather=clear", "critical_objects=pedestrian", "critical_objects=cyclist"],
            "requirements": ["REQ-1"],
            "scene": "clipgt-a",
            "uuid": None,
            "sha256": None,
            "start_us": None,
        },
        {
            "key": "core@1/own",
            "odd": ["weather=rain"],
            "requirements": [],
            "scene": "nurec:r1",
            "uuid": None,
            "sha256": None,
            "start_us": "3000000",
        },
    ]
    assert m["results"] == [
        {"scenario": f"core@1/{s}", "driver": "vavam", "renderer": "nurec", "runs": [i], "uri": prefix + "gates.json"}
        for s, i in (("left-turn", _rid(101)), ("own", _rid(102)))
    ]
    strings = _strings(m)
    assert not strings & {*AB.L.STATUS_WORDS, "gates", "checks", "collision_at_fault"} - {"OK"}, strings
    # a failed or missing launch makes the exit code 1. A failed one stays a parent with no input
    failed = _batch_record([ok[0], {**ok[1], "status": "FAIL", "metrics": None}], runs, library)
    assert failed["exit_code"] == 1 and [p["run_id"] for p in failed["parents"]] == [_rid(101), _rid(102)]
    assert len(failed["inputs"]) == 2
    assert _batch_record(ok[:1], runs, library)["exit_code"] == 1
    # a plain batch: no scenarios or results
    plain = _batch_record(ok, runs, None)
    assert (
        "scenarios" not in plain and "results" not in plain and set(plain["params"]) == {"batch_file", "batch_sha256"}
    )


ZERO = [{"collision_at_fault": 0.0}] * 2


def _ade(*values) -> list[dict]:
    """Rows of min_ade at 0.5 s and 1.0 s, one (a, b) per rollout."""
    return [
        {"metrics": {"min_ade@0.5s(gt)": a, "min_ade@1.0s(gt)": b, "open_loop_collision": 0.0}, "error": False}
        for a, b in values
    ]


def _consistency_dir(tmp_path, record: dict | None = None, rollouts: int = 2, name: str = "batch"):
    """A closed-loop and a consistency scenario. The NuRec pass is in per_rollout_nurec."""
    text = _library(SCENARIO + CONSISTENCY, defaults=DEFAULTS.replace("rollouts: 2", f"rollouts: {rollouts}"))
    d = tmp_path / name
    d.mkdir()
    (d / "batch.yaml").write_text(text)
    real, nurec = _ade((0.25, 0.5), (0.15, 0.7))[:rollouts], _ade((0.2, 1.0), (0.3, 1.4))[:rollouts]
    results = []
    for r in AB.expand(AB.load_batch(d / "batch.yaml")):
        rec = _record(r, ego=r["ego"])
        if r["consistency"]:
            res = {
                **_ok(r),
                "per_rollout": real,
                "per_rollout_nurec": nurec,
                "record": {**rec, "recorded_frames": "120", "nre_frames": "0", **(record or {})},
                "executed": _executed(r),
            }
        else:
            res = {**_ok(r, *ZERO[:rollouts]), "record": rec, "executed": _executed(r)}
        results.append(res)
    (d / "runs.json").write_text(json.dumps(results))
    return d


def test_consistency_pairs_the_two_passes(tmp_path, monkeypatch):
    """Reported, never gated. A recorded pass without its positive check is ERROR."""
    r, out = _report(tmp_path, _consistency_dir(tmp_path))
    assert r.returncode == 0 and out["status"] == "PASS", r.stdout + r.stderr
    rows = _csv(tmp_path / "out/consistency.csv")
    assert [(x["scenario"], x["driver"], x["horizon_s"], x["status"]) for x in rows] == [
        ("realism", "alpamayo1_5", "0.500", "OK"),
        ("realism", "alpamayo1_5", "1.000", "OK"),
    ]
    near, far = rows
    assert (near["gap"], near["noise"], near["resolved"]) == ("0.050", "0.141", "False")
    assert (far["n_nurec"], far["n_real"], far["ade_nurec"], far["ade_real"]) == ("2", "2", "1.200", "0.600")
    assert (far["gap"], far["noise"], far["resolved"]) == ("0.600", "0.447", "True")
    assert far["open_loop_collision_nurec"] == "0.000" and far["log_offroad"] == ""
    assert "Log-to-sim consistency (reported, never gated)" in (tmp_path / "out/summary.md").read_text()
    assert "Log-to-sim consistency (reported, never gated)" in (tmp_path / "out/report.html").read_text()
    # only closed-loop evidence in summaries, stats, gates and coverage. runs.csv keeps every launch
    assert {x["label"] for x in _csv(tmp_path / "out/summary.csv")} == {"left-turn"}
    assert {x["driver"] for x in _csv(tmp_path / "out/stats.csv")} == {"vavam"}
    assert {g["scenario"] for g in out["groups"]} == {c["scenario"] for c in out["checks"]} == {"left-turn"}
    assert sum(c["scenarios"] for c in out["coverage"]) == 3  # left-turn's three tags
    assert [(x["label"], x["renderer"], x["ego"]) for x in _csv(tmp_path / "out/runs.csv")] == [
        ("left-turn", "nurec", "closed"),
        ("realism", "recorded", "logged"),
    ]
    # one rollout a side: no noise floor, never resolved
    (one := tmp_path / "one").mkdir()
    r, _ = _report(one, _consistency_dir(one, rollouts=1))
    assert r.returncode == 0 and {x["resolved"] for x in _csv(one / "out/consistency.csv")} == {"False"}
    assert {x["noise"] for x in _csv(one / "out/consistency.csv")} == {""}
    # the recorded pass: logged frames only, the recorded renderer, the logged path
    for n, record in enumerate(
        ({"nre_frames": "3"}, {"nre_frames": None}, {"recorded_frames": "0"}, {"renderer": "nurec"}, {"ego": None})
    ):
        (d := tmp_path / f"bad{n}").mkdir()
        r, _ = _report(d, _consistency_dir(d, record=record))
        assert r.returncode == 0, r.stdout + r.stderr
        assert [x["status"] for x in _csv(d / "out/consistency.csv")] == ["ERROR"], record
    # a library of consistency items alone has no required check
    (alone := tmp_path / "alone").mkdir()
    _, library = _load(alone, _library(CONSISTENCY, gates=None))
    assert AB.L.evaluate(library, [])["status"] == "NO_EVIDENCE"
    # the batch record names both passes, with the consistency result in consistency.csv
    (base := tmp_path / "base").mkdir()
    (closed, replay), library = _load(base, _library(SCENARIO + CONSISTENCY))
    m = _batch_record([_ok(closed), _ok(replay)], [closed, replay], library)
    assert f"s3://b/{layout.run_prefix('alpasim', _rid(102))}nurec/aggregate/results-summary.json" in [
        e["uri"] for e in m["inputs"]
    ]
    assert [x["uri"].rsplit("/", 1)[1] for x in m["results"]] == ["gates.json", "consistency.csv"]
    # EGO and RENDERER for consistency launches only, never from the shell
    assert AB.RECORDED_DRIVERS == S.RECORDED_DRIVERS
    monkeypatch.setenv("EGO", "logged")
    monkeypatch.setenv("RENDERER", "recorded")
    assert not {"EGO", "RENDERER"} & set(batch_launch_env(AB, closed, tmp_path, monkeypatch))
    seen = batch_launch_env(AB, replay, tmp_path, monkeypatch)
    assert (seen["EGO"], seen["RENDERER"], seen["NUREC_RUN"], seen["DRIVER"]) == (
        "logged",
        "recorded",
        NR1,
        "alpamayo1_5",
    )
    assert seen["WIZ_EXTRA"] == "runtime.simulation_config.n_rollouts=2;eval.parse_unstructured_debug_info=false"


UPPER95 = "  - metric: collision_at_fault\n    stat: upper95\n    max: 0.96\n    requirement: REQ-1\n"


@pytest.mark.parametrize(
    "gates,scene,rows,patch,want,rc,req",
    [
        (GATE, "clipgt-a", ZERO, {}, ["PASS"], 0, "PASS"),
        (GATE, "clipgt-a", [{"collision_at_fault": 0.0}, {"collision_at_fault": 1.0}], {}, ["FAIL"], 3, "FAIL"),
        (GATE, "clipgt-a", [{"progress": 1.0}] * 2, {}, ["MISSING"], 3, "FAIL"),
        # an advisory check decides neither the library nor a requirement
        (
            GATE + "  - metric: progress\n    min: 0.5\n    mark: advisory\n",
            "clipgt-a",
            ZERO,
            {},
            ["PASS", "MISSING"],
            0,
            "PASS",
        ),
        (GATE + "    mark: not_evaluated\n", "clipgt-a", ZERO, {}, ["NOT_EVALUATED"], 3, "NO_EVIDENCE"),
        (GATE, "clipgt-a", ZERO, {"status": "NO_METRICS", "per_rollout": []}, ["ERROR"], 1, "FAIL"),
        (GATE, "clipgt-a", ZERO[:1], {}, ["ERROR"], 3, "FAIL"),  # a rollout missing from rollouts[]
        (GATE, "clipgt-a", [{"collision_at_fault": 0.0}, {"error": True}], {}, ["ERROR"], 3, "FAIL"),
        (
            "  - metric: offroad\n    max: 0\n",
            "nurec:r1",
            [{"offroad": 0.0}] * 2,
            {"rec": {"scene_has_map": "0"}},
            ["NO_MAP"],
            3,
            "FAIL",
        ),
        (GATE, "clipgt-a", ZERO, {"rec": {"traffic": "catk"}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"record": None}, ["ERROR"], 3, "FAIL"),
        # reported equals executed: run.json must name what the batch asked for ...
        (GATE, "clipgt-a", ZERO, {"rec": {"driver": "alpamayo1_5"}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"rec": {"harmonizer": "1"}}, ["ERROR"], 3, "FAIL"),
        (
            GATE,
            "clipgt-a",
            ZERO,
            {"rec": {"wiz_extra": "runtime.simulation_config.n_rollouts=2"}},
            ["ERROR"],
            3,
            "FAIL",
        ),
        (GATE, "clipgt-a", ZERO, {"rec": {"planner_delay_ms": "100"}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"rec": {"driver": None}}, ["ERROR"], 3, "FAIL"),  # a missing value is no match
        # ... and so must wizard-config.yaml
        (GATE, "clipgt-a", ZERO, {"executed": None}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"n_rollouts": 1}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"n_rollouts": 3}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"planner_delay_us": 100_000}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"planner_delay_us": None}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"parse_unstructured_debug_info": True}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"start_us": 5_000_000}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"n_sim_steps": None}}, ["ERROR"], 3, "FAIL"),
        (GATE, "clipgt-a", ZERO, {"ex": {"start_us": 0}}, ["PASS"], 0, "PASS"),  # AlpaSim's own default
        (UPPER95, "clipgt-a", [{"collision_at_fault": 0.0}, {"collision_at_fault": 1.0}], {}, ["FAIL"], 3, "FAIL"),
        (UPPER95, "clipgt-a", ZERO, {}, ["PASS"], 0, "PASS"),
    ],
)
def test_gates_fail_closed(tmp_path, gates, scene, rows, patch, want, rc, req):
    """Partial evidence is never a pass. Exit 1 (a launch failed) wins over 3 (not PASS)."""
    d = _batch_dir(tmp_path, _library(SCENARIO.replace("clipgt-a", scene), gates=gates), rows, **patch)
    r, out = _report(tmp_path, d)
    assert r.returncode == rc, r.stdout + r.stderr
    assert [c["status"] for c in out["checks"]] == want and [q["status"] for q in out["requirements"]] == [req]
    assert out["status"] == ("PASS" if rc == 0 else "NO_EVIDENCE" if req == "NO_EVIDENCE" else "FAIL")
    for c in out["checks"]:
        if c["status"] == "FAIL" and c["stat"] == "mean":  # the launches whose videos show the failing rollouts
            assert c["review"] == [f"s3://b/{layout.run_prefix('alpasim', _rid(101))}videos/"]
        if c["stat"] == "upper95":
            assert (c["k"], c["n"]) == ((1 if want == ["FAIL"] else 0), 1)
    assert "## Gates: core@1" in (tmp_path / "out/summary.md").read_text()


def test_a_collision_gate_without_other_road_users_is_no_actors(tmp_path):
    """An unknown actors_seen keeps the state, with a note."""
    gates = GATE + "  - metric: min_distance_to_obstacle_m\n    min: 1\n"
    alone = [{"metrics": {"collision_at_fault": 0.0}, "error": False, "actors_seen": False}] * 2
    r, out = _report(tmp_path, _batch_dir(tmp_path, _library(gates=gates), [], per_rollout=alone))
    assert r.returncode == 3, r.stdout + r.stderr
    assert [c["status"] for c in out["checks"]] == ["NO_ACTORS"] * 2 and out["status"] == "FAIL"
    assert out["checks"][0]["reason"] == AB.L.NO_ACTORS_REASON and out["groups"][0]["no_actors"] is True
    assert "| NO_ACTORS |" in (tmp_path / "out/summary.md").read_text()
    (unknown := tmp_path / "unknown").mkdir()
    unseen = [{"metrics": {"collision_at_fault": 0.0}, "error": False, "actors_seen": None}] * 2
    r, out = _report(unknown, _batch_dir(unknown, _library(), [], per_rollout=unseen))
    assert r.returncode == 0 and out["checks"][0]["note"] == AB.L.ACTORS_UNKNOWN, r.stdout + r.stderr


def test_gates_json_names_the_evidence_profile_of_each_scenario(tmp_path):
    alone = [{"metrics": {"collision_at_fault": 0.0}, "error": False, "actors_seen": False}] * 2
    own = SCENARIO.replace("clipgt-a", f"nurec:{NR1}")
    d = _batch_dir(
        tmp_path,
        _library(own),
        [],
        rec={"scene_has_map": "0", "ground": "added", "cameras": "driver"},
        per_rollout=alone,
    )
    r, out = _report(tmp_path, d)
    assert r.returncode == 3, r.stdout + r.stderr  # its collision gate is NO_ACTORS
    assert out["evidence"] == {
        "left-turn": {
            "map": False,
            "actors": False,
            "ground": "added",
            "cameras": "driver",
            "recon_quality": None,
            "replay_offroad": None,
            "source": "nurec",
        }
    }


def test_the_library_plan_names_each_evidence_profile(tmp_path, monkeypatch, capsys):
    """Before the launches the plan knows a NuRec scene's map and track count. --plan reads nothing."""
    own = (
        f"  - id: own-map\n    scenes: [nurec:{NRG}]\n    map: s3://gpu-bucket/datasets/maps/a/map.xodr\n"
        f"  - id: own-bare\n    scenes: [nurec:{NRT}]\n"
    )
    runs, library = _load(tmp_path, _library(SCENARIO + own))
    docs = {
        NRG: {"stage": "nurec", "run_id": NRG, "params": {"scene_tracks": "3"}},
        NRT: {"stage": "nurec", "run_id": NRT, "params": {"scene_tracks": "0"}},
    }
    monkeypatch.setattr(AB.L, "run_json", lambda bucket, stage, rid, region: (None, docs.get(rid)))
    tracks = AB.scene_tracks(library, "gpu-bucket", None)
    assert tracks == {NRG: 3, NRT: 0} and AB.scene_tracks(library, None, None) is None
    AB.print_plan(runs, library, tmp_path / "lib.yaml", tracks)
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("  evidence: ")]
    assert line == (
        "  evidence: 1 scenario(s): map, actors at run time; 1 scenario(s): map, tracks; 1 scenario(s): "
        "no map, 0 tracks (map gates will be NO_MAP and collision and obstacle gates will be NO_ACTORS "
        "there: put them in a library of their own)"
    )
    assert AB.L.evidence_line(library).endswith(
        "; 1 scenario(s): no map, tracks not read (map gates will be NO_MAP there: put them in a library of their own)"
    )


def test_the_evidence_profile_takes_a_nurec_scene_in_any_form_as_one_scene(monkeypatch):
    uri = f"s3://gpu-bucket/{layout.run_prefix('nurec', NRT, 'artifacts')}output/x/artifacts/last.usdz"
    by_uri = {"id": "by-uri", "scene": uri, "own": True, "consistency": False, "map": ""}
    rep = {"id": "rep", "scene": f"nurec:{NRT}:repackaged", "own": True, "consistency": False, "map": ""}
    log = {"id": "log", "scene": f"nurec:{NRT}", "own": True, "consistency": True, "map": ""}
    assert AB.L.plan_profile(by_uri, {NRT: 0}) == ("no map", "0 tracks")
    monkeypatch.setattr(AB.L, "consistency", lambda library, results: [{"scene": log["scene"], "log_offroad": 0.5}])
    ev = AB.L.evidence({"scenarios": [by_uri, rep, log]}, [])
    assert ev["by-uri"]["source"] == "nurec" and ev["rep"]["replay_offroad"] is True


def test_a_rollout_that_alpasim_drops_marks_its_group_dropped_and_its_gate_error(tmp_path):
    """AlpaSim's own count must agree with rollouts[]."""
    summary = {
        "schema_version": 1,
        "rollouts": [{"scene_key": "clipgt-a", "rollout_id": "r0", "metrics": {"collision_at_fault": 0.0}}],
        "metrics_results": [
            {
                "collision_at_fault": 0.0,
                "collision_at_fault_std": None,
                "n_rollouts": 1,
                "n_clips": 1.0,
                "n_clips_std": None,
            }
        ],
    }
    means, rows = AB.parse_summary(summary)
    d = _batch_dir(tmp_path, _library(), [], metrics=means, per_rollout=rows)
    r, out = _report(tmp_path, d)
    assert r.returncode == 3, r.stdout + r.stderr
    (g,) = out["groups"]
    assert (g["mark"], g["n"], g["requested"], g["dropped"], g["alpasim_count"]) == ("DROPPED", 1, 2, 1, 1)
    assert [c["status"] for c in out["checks"]] == ["ERROR"] and "DROPPED 1 of 2" in out["checks"][0]["reason"]
    assert out["rollouts"] == {"expected": 2, "seen": 1, "dropped": 1} and out["status"] == "FAIL"
    md = (tmp_path / "out/summary.md").read_text()
    assert (
        "Rollouts: 1 of 2 evaluated" in md and "| left-turn | vavam | replay | nurec | 1 | 2 | 1 | 1 | DROPPED |" in md
    )
    assert '<td class="st-dropped">DROPPED</td>' in (tmp_path / "out/report.html").read_text()
    _, library = _load(tmp_path, _library())
    launch = json.loads((d / "runs.json").read_text())[0]
    assert AB.L.evaluate(library, [{**launch, "per_rollout": rows * 2}])["groups"][0]["mark"] == "ERROR"
    assert (
        AB.L.evaluate(library, [{**launch, "per_rollout": rows * 2, "metrics": {**means, "n_rollouts": 2}}])["groups"][
            0
        ]["mark"]
        == "OK"
    )
    # an empty rollouts[] is the launch status DROPPED, not NO_METRICS
    assert AB.parse_summary({"schema_version": 1, "rollouts": [], "metrics_results": []}) == ({}, [])
    out = AB.L.evaluate(library, [{**launch, "status": "DROPPED", "metrics": {}, "per_rollout": []}])
    assert (out["groups"][0]["mark"], out["groups"][0]["dropped"], out["rollouts"]["dropped"]) == ("DROPPED", 2, 2)
    assert [c["status"] for c in out["checks"]] == ["ERROR"] and "DROPPED 2 of 2" in out["checks"][0]["reason"]


def test_a_null_obstacle_distance_is_alpasim_s_rollout_without_other_road_users():
    """At the pin, a window without another actor scores +inf (MIN of its steps), and results-summary.json has null."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(p: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{p}"],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        ).stdout

    # consistency.csv reads the minADE name, whose target is the StrEnum's value
    assert re.search(
        r'class MinADEScorerTarget\(StrEnum\):(?:\n.*?)*?\n    GT = "gt"\n', show("src/eval/src/eval/schema.py")
    )
    assert AB.L.ADE_RE.fullmatch("min_ade@2.5s(gt)")
    scorer = show("src/eval/src/eval/scorers/min_distance_to_obstacle.py")
    assert '_NO_ELIGIBLE_ACTORS_SENTINEL = float("inf")' in scorer
    assert "_NO_ELIGIBLE_ACTORS_SENTINEL if min_dist is None else min_dist" in scorer
    # a step with valid=False keeps its +inf (only an unknown step becomes null)
    assert "invalid_is_unknown" not in scorer
    assert f'name="{AB.L.MC.OBSTACLE_METRIC}"' in scorer and "time_aggregation=AggregationType.MIN" in scorer
    assert AB.L.MC.entry(AB.L.CONTRACT, AB.L.MC.OBSTACLE_METRIC)["time_aggregation"] == "min"
    assert re.search(
        r"def _json_safe\(value: object\) -> object:\n.*\n    if isinstance\(value, float\) and "
        r"\(math\.isnan\(value\) or math\.isinf\(value\)\):\n        return None",
        show("src/eval/src/eval/aggregation/processing.py"),
    )


def test_the_metric_contract_checks_each_launch_s_time_aggregations(tmp_path):
    """A wrong or unreadable time aggregation makes the group ERROR. A launch without one is unchecked."""
    mc, c = AB.L.MC, AB.L.CONTRACT
    assert mc.METRIC_RE.pattern == AB.L.METRIC_RE.pattern  # two copies of one rule
    assert AB.L.MAP_METRICS == ("offroad", "wrong_lane", "min_distance_to_lane_boundary_m")
    assert AB.L.ACTOR_METRICS == (
        "collision_any",
        "collision_front",
        "collision_lateral",
        "collision_rear",
        "collision_at_fault",
        "min_distance_to_obstacle_m",
        "open_loop_collision",
    )
    assert mc.entry(c, "min_ade@1.0s(gt)")["time_aggregation"] == "mean" and mc.entry(c, "gt_dist_traveled_m") is None
    assert mc.mismatches(c, "collision_at_fault=max offroad=max gt_dist_traveled_m=last") == []
    assert mc.mismatches(c, None) is None and "unreadable" in mc.mismatches(c, "collision_at_fault")[0]
    # the runner's marker and an unknown aggregation are mismatches
    assert "could not read" in mc.mismatches(c, mc.UNREADABLE)[0]
    assert mc.mismatches(c, "collision_any=sum gt_dist_traveled_m=sum") == [
        f"metric contract v{c['version']}: AlpaSim aggregates collision_any over time with sum, the contract says max"
    ]
    runs, library = _load(tmp_path, _library())
    rec = {"time_aggregation": "collision_at_fault=mean progress=last"}

    def launches(**kw):
        return [
            {**_ok(run, *ZERO), "record": _record(run, **{**rec, **kw}), "executed": _executed(run)} for run in runs
        ]

    out = AB.L.evaluate(library, launches())
    msg = f"metric contract v{c['version']}: AlpaSim aggregates collision_at_fault over time with mean, the contract says max"
    assert [x["status"] for x in out["checks"]] == ["ERROR"] and msg in out["checks"][0]["reason"]
    assert out["contract"] == {"version": c["version"], "checked": 1, "unchecked": 0, "mismatches": [msg]}
    out = AB.L.evaluate(library, launches(time_aggregation="unreadable"))
    assert [x["status"] for x in out["checks"]] == ["ERROR"] and out["contract"]["checked"] == 1
    # only a launch without the param is unchecked (a runner before the contract, a plugin run with no time)
    out = AB.L.evaluate(library, launches(time_aggregation=None))
    assert [x["status"] for x in out["checks"]] == ["PASS"] and (
        out["contract"]["checked"],
        out["contract"]["unchecked"],
    ) == (0, 1)
    m = _batch_record([_ok(r, *ZERO) for r in runs], runs, library)
    assert m["harness"]["metric_contract"] == str(c["version"])
    # judge scores are advisory only. A stronger tier is refused, and a gate cannot name one (no closed-loop metric).
    assert {(e["direction"], tuple(e["range"])) for e in c["judge"]["metrics"].values()} == {("higher", (0, 1))}
    doc = json.loads(mc.PATH.read_text())
    doc["judge"]["tier"] = "supporting"
    (tmp_path / "contract.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="tier"):
        mc.load(tmp_path / "contract.json")
    assert mc.entry(c, "judge_rb_alignment") is None and mc.judge_entry(c, "judge_rb_alignment")


def test_the_runner_records_the_time_aggregations_of_alpasim_s_long_form_metrics(tmp_path):
    """The value is "unreadable" when the read fails. A plugin run reads it in its measure sandbox instead."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    agg = tmp_path / "tutorial/aggregate"
    agg.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "name": ["collision_any", "collision_any", "progress"],
                "timestamps_us": [0, 1, 0],
                "values": [0.0, 1.0, 0.5],
                "time_aggregation": ["max", "max", "last"],
            }
        ),
        agg / "metrics_unprocessed.parquet",
    )
    text = (ROOT / "scripts/run_alpasim.sh").read_text()
    fn = re.search(r"^record_time_aggregation\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    calls = [ln for ln in code_only(text).splitlines() if re.search(r"\brecord_time_aggregation\s+\w", ln)]
    assert calls and all(re.search(r'PLUGIN"?\s*!=\s*"?1\b', ln) for ln in calls), (
        "a plugin run does not run AlpaSim's venv on the host: its containers can write tutorial/ and the checkout"
    )
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(stub, "aws", "exit 0\n")
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    (tmp_path / ".local/bin").mkdir(parents=True)
    # uv run --no-sync python -I <file> aggregations <parquet>: this python runs the helper
    write_exe(
        tmp_path / ".local/bin",
        "uv",
        f'shift 5; exec "{sys.executable}" -I "{ROOT}/scripts/flywheel/metric_contract.py" "$@"\n',
    )
    script = f'phase() {{ echo "PHASE $*"; }}; run_record() {{ echo "RECORD $*"; }}; BUCKET=b\n{fn}record_time_aggregation tutorial'

    def run() -> str:
        r = run_bash(
            script,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path)},
        )
        assert r.returncode == 0, r.stderr
        return r.stdout

    assert run().splitlines() == ["RECORD param time_aggregation collision_any=max progress=last"]
    # an unknown aggregation is recorded, so that the batch names the metric
    pq.write_table(
        pa.table({"name": ["collision_any"], "time_aggregation": ["sum"]}), agg / "metrics_unprocessed.parquet"
    )
    assert run().splitlines() == ["RECORD param time_aggregation collision_any=sum"]
    # a renamed column, a link or no file: unreadable, never absent
    pq.write_table(pa.table({"name": ["collision_any"], "aggregation": ["max"]}), agg / "metrics_unprocessed.parquet")
    assert run().splitlines()[-1] == "RECORD param time_aggregation unreadable"
    (agg / "metrics_unprocessed.parquet").rename(agg / "real.parquet")
    (agg / "metrics_unprocessed.parquet").symlink_to(agg / "real.parquet")
    out = run()
    assert "PHASE WARNING: no tutorial/aggregate/metrics_unprocessed.parquet" in out
    assert out.splitlines()[-1] == "RECORD param time_aggregation unreadable"


def test_a_plugin_launch_is_checked_by_its_sandbox_measures_and_graded_by_plugin(tmp_path):
    """graded_by plugin shows in gates.json and gate.json and changes no state."""
    mc = AB.L.MC
    good = "collision_at_fault=max progress=last"
    f = tmp_path / "time_aggregation.txt"
    for text in (good + "\n", "progress=last collision_at_fault=max"):
        f.write_text(text)
        r = run_python(ROOT / "scripts/flywheel/metric_contract.py", "line", f, capture_output=True, text=True)
        assert (r.returncode, r.stdout) == (0, good + "\n"), r.stderr
    for bad in (b"", b"a=max\nb=last\n", b"a=MAX", b"a=max a=last", b"\xff=max", b"a=max " * (mc.LINE_MAX // 6 + 1)):
        f.write_bytes(bad)
        r = run_python(ROOT / "scripts/flywheel/metric_contract.py", "line", f, capture_output=True, text=True)
        assert (r.returncode, r.stdout) == (1, "") and r.stderr.startswith("ERROR: "), (bad[:20], r.stderr)
    assert "graded_by" in AB.RECORD_PARAMS  # fetch_record keeps the param
    runs, library = _load(tmp_path, _library())

    def launches(**kw):
        return [
            {**_ok(run, *ZERO), "record": _record(run, time_aggregation=good, **kw), "executed": _executed(run)}
            for run in runs
        ]

    out = AB.L.evaluate(library, launches(graded_by="plugin"))
    assert [x["status"] for x in out["checks"]] == ["PASS"] and out["graded_by"] == {"vavam": "plugin"}
    assert (out["contract"]["checked"], out["contract"]["unchecked"]) == (1, 0)
    assert f"Graded by plugin: vavam: {AB.L.GRADED_NOTE}." in AB.L.count_lines(out)
    plain = AB.L.evaluate(library, launches())
    assert plain["graded_by"] == {} and not [ln for ln in AB.L.count_lines(plain) if "Graded by" in ln]
    # without the param, the Alpamayo 2 Edge drivers and each wheel with a sha256 ran as plugins
    assert AB.L.PLUGIN_DRIVERS == AB.DP.BUILTIN_PLUGINS
    old = [{"driver": d, "record": {"driver": d}} for d in ("alpamayo2_edge", "vavam")]
    assert AB.L.graded_by(old) == {"alpamayo2_edge": "plugin"}
    label = "mine@candidate:" + RUN
    fetched = [
        {"driver": "alpamayo2_edge", "record": {"driver": "alpamayo2_edge", "graded_by": None}},
        {"driver": label, "record": {"driver": "mine", "graded_by": None, "driver_plugin_sha256": "a" * 64}},
        {"driver": "vavam", "record": {"driver": "vavam", "graded_by": None, "driver_plugin_sha256": None}},
    ]
    assert AB.L.graded_by(fetched) == {"alpamayo2_edge": "plugin", label: "plugin"}
    assert AB.L.graded_by([{"driver": ["x"], "record": {"graded_by": "plugin"}}]) == {}
    assert [x["status"] for x in plain["checks"]] == ["PASS"]
    # the relative gate names the plugin-graded drivers of each side, with the same verdict
    runs, library = _load(tmp_path, _policy_library(), name="policy.yaml")
    rows = [{"collision_at_fault": 0.0, "progress": 1.0}] * 10

    def side(**kw):
        return [{**_ok(r, *rows), "record": _record(r, **kw), "executed": _executed(r)} for r in runs]

    ids = {"baseline": {"run_id": RUN}, "candidate": {"run_id": RUN}}
    gate = AB.L.relative(library, side(), side(graded_by="plugin"), ids)
    assert gate["graded_by"] == {"baseline": {}, "candidate": {"vavam": "plugin"}} and gate["verdict"] == "GO"
    line = f"Graded by plugin: baseline none, candidate vavam: {AB.L.GRADED_NOTE}."
    assert AB.L.gate_lines(gate)[-1] == line and line in AB.L.gate_markdown(gate)
    same = AB.L.relative(library, side(), side(), ids)
    assert same["graded_by"] == {"baseline": {}, "candidate": {}} and AB.L.graded_line(same) == ""


def _gate_dir(tmp_path, name: str, text: str, rows: list[dict]):
    """A baseline: a batch folder with a gates.json of its run ID and contract."""
    d = _batch_dir(tmp_path, text, rows, name=name)
    (d / "gates.json").write_text(json.dumps({"run_id": RUN, "contract": {"version": AB.L.CONTRACT["version"]}}))
    return d


def test_a_relative_gate_pairs_two_batches_of_one_library(tmp_path):
    """Exits: a new collision NO-GO 3, the same batch GO 0, few pairs INCONCLUSIVE 6, another library refused 2."""
    text = _policy_library()
    rows = [{"collision_at_fault": 0.0, "progress": 1.0}] * 10
    base = _gate_dir(tmp_path, "base", text, rows)
    cand = _gate_dir(tmp_path, "cand", text, [*rows[:9], {"collision_at_fault": 1.0, "progress": 1.0}])
    r, _ = _report(tmp_path, cand, None, "--baseline", str(base), out="nogo")
    assert r.returncode == 3, r.stdout + r.stderr
    gate = json.loads((tmp_path / "nogo/gate.json").read_text())
    col, prog = gate["metrics"]
    assert gate["verdict"] == "NO-GO" and (col["state"], col["pairs"], col["new_events"]) == ("FAIL", 10, 1)
    assert gate["baseline"]["run_id"] == gate["candidate"]["run_id"] == RUN
    assert col["flips"] == {
        "fail_to_pass": [],
        "pass_to_fail": [
            {
                "scenario": "left-turn",
                "driver": "vavam",
                "repeat": 1,
                "rollout": 9,
                "odd": ["weather=clear", "critical_objects=pedestrian", "critical_objects=cyclist"],
            }
        ],
    }
    assert col["mcnemar_p"] == 1.0 and col["by_odd"]["weather=clear"] == {"pass_to_fail": 1, "fail_to_pass": 0}  # nosec B105  # McNemar counts of a gate, no secret
    assert (prog["tier"], prog["stat"], prog["state"]) == ("supporting", "mean_delta", "PASS")
    assert json.loads((tmp_path / "nogo/gates.json").read_text())["baseline"]["verdict"] == "NO-GO"
    assert "| collision_at_fault | required | new_events |" in (tmp_path / "nogo/gate.md").read_text()
    shown = r.stdout[r.stdout.index("relative gate") :]
    assert "collision_at_fault new_events (required): FAIL (10 pairs, 1 new event group(s)" in shown
    # the rollouts of one scene are not independent: indicative, the verdict stays
    assert (col["scenarios"], col["indicative"]) == (1, True) and "; 1 scenario, indicative)" in shown
    assert not re.search(r"\d\.\d", shown), shown  # R-CONF: no metric value in what the batch prints
    r, _ = _report(tmp_path, base, None, "--baseline", str(base), out="go")
    assert r.returncode == 0 and json.loads((tmp_path / "go/gate.json").read_text())["verdict"] == "GO", r.stderr
    few = _gate_dir(tmp_path, "few", _policy_library(rollouts=2), rows[:2])
    r, _ = _report(tmp_path, few, None, "--baseline", str(few), out="few-out")
    gate = json.loads((tmp_path / "few-out/gate.json").read_text())
    assert r.returncode == 6 and gate["verdict"] == "INCONCLUSIVE", r.stdout + r.stderr
    assert [m["state"] for m in gate["metrics"]] == ["INSUFFICIENT_EVIDENCE"] * 2
    other = _gate_dir(tmp_path, "other", text.replace("version: 1", "version: 2", 1), rows)
    r, _ = _report(tmp_path, cand, None, "--baseline", str(other), out="refused")
    assert r.returncode == 2 and "not comparable" in r.stderr and "library sha256" in r.stderr, r.stderr
    assert not (tmp_path / "refused/gate.json").exists()


def test_the_batch_prints_its_values_only_on_nurec_scenes_of_operator_data(tmp_path, capsys):
    """R-CONF: on other scenes the terminal gets the path only (fail closed). summary.md keeps the values (flywheel-ops
    D9)."""
    own = {
        "stage": "nurec",
        "run_id": NR1,
        "inputs": [{"name": "dataset", "uri": "s3://pai-bucket/datasets/own/drive-a/"}],
    }
    pai_key = f"ncore/source=physicalai-av/drive_id=physicalai-av-{SCENE_UUID}/run_id={_rid(20)}/sequence/"
    pai = {**own, "inputs": [{"name": "dataset", "uri": f"s3://pai-bucket/{pai_key}"}]}

    # a synced Transfer variant without a Transfer record: the walk fails closed
    synced = {**own, "inputs": [{"name": "dataset", "uri": f"s3://pai-bucket/datasets/ncore/seq/{_rid(21)}/"}]}

    def read_of(doc):
        return lambda stage, rid: (None, doc if (stage, rid) == ("nurec", NR1) else None)

    def failing(stage, rid):
        raise OSError("aws s3 cp: AccessDenied")

    def shown(scenes: list[str], read) -> str:
        (tmp_path / "b.yaml").write_text(f"runs:\n  - scenes: {scenes}\n    drivers: [vavam]\n")
        runs = AB.expand(AB.load_batch(tmp_path / "b.yaml"))
        results = [{**_ok(r, {"progress": 0.625}), "metrics": {"progress": 0.625}} for r in runs]
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        args = types.SimpleNamespace(metrics="progress", dry_run=False, no_values=False, baseline=None)
        AB.finish(results, runs, None, out, args, [("batch file", "b.yaml")], read=read)
        assert "0.625" in (out / "summary.md").read_text()
        return capsys.readouterr().out

    assert "0.625" in shown([f"nurec:{NR1}"], read_of(own))
    for scenes, read in (
        (["clipgt-a"], read_of(own)),  # an NVIDIA scene
        ([f"nurec:{NR1}", "clipgt-a"], read_of(own)),  # a mixed batch
        ([f"nurec:{NR1}"], read_of(pai)),  # an imported PhysicalAI-AV sequence
        ([f"nurec:{NR1}"], read_of(synced)),
        ([f"nurec:{NR1}"], read_of(None)),  # its run.json is not there
        ([f"nurec:{NR1}"], failing),  # its run.json does not read
        ([f"nurec:{NR1}"], read_of({**own, "inputs": []})),  # it names no dataset or clip
        ([f"nurec:{NR1}"], read_of({**own, "inputs": 5})),  # a run.json that breaks a reader: no traceback
        ([f"nurec:{NR1}"], None),  # --report: no AWS read
        (["s3://pai-bucket/datasets/own/scene.usdz"], read_of(own)),  # a USDZ whose source is not recorded
    ):
        out = shown(scenes, read)
        assert "0.625" not in out and "pai ui shows them" in out and "summary.md" in out, (scenes, out)
    assert AB.values_withheld([], read_of(own))  # no scene proves no operator data (bench.py _own_scenes)


def test_a_batch_that_prints_no_value_echoes_no_result_line_of_its_launches(tmp_path, monkeypatch, capsys):
    """R-CONF: with --parallel 1 the terminal gets one withheld line per block, and run-*.log keeps the lines."""
    log = (
        "RUN_ID=01m660k4m00000000000000001\n"
        "runtime-0-1  | 12:00:00.000 INFO:\tAggregated metrics for r-1: {'offroad': '0.4242'}\n"
        "runtime-0-1  | ┃ offroad │ 0.4242 │\n"
        "runtime-0-1  | └─────────┴────────┘\n"
        "[PHASE +90s] SUCCESS: simulation completed\n"
    )
    (tmp_path / "log.txt").write_text(log)
    gpu = write_exe(tmp_path, "run-gpu.sh", f'cat "{tmp_path / "log.txt"}"\n', plain=True)  # bash runs it by path
    monkeypatch.setattr(AB, "RUN_GPU", gpu)
    (tmp_path / "b.yaml").write_text("runs:\n  - scenes: [clipgt-a]\n    drivers: [vavam]\n")
    runs = AB.expand(AB.load_batch(tmp_path / "b.yaml"))
    monkeypatch.setenv("PIPELINE_CLI", "pai-x")  # the withheld line names the CLI that started the batch

    def echoed(parallel: int = 1, **decided) -> str:
        args = types.SimpleNamespace(parallel=parallel, dry_run=False, region=None, harness=None, **decided)
        assert AB.launch(runs[0], args, tmp_path, 1)["status"] == "OK"
        assert (tmp_path / "run-001.log").read_text() == log
        return capsys.readouterr().out

    withheld = AB.ECHO_WITHHELD.format(cli="pai-x")
    for out in (echoed(echo_withheld=True), echoed()):  # a launch without the batch's decision withholds too
        assert "0.4242" not in out and "Aggregated metrics" not in out and out.count(withheld) == 1, out
        assert "SUCCESS: simulation completed" in out and "RUN_ID=" in out
    assert "0.4242" in echoed(echo_withheld=False)  # operator data: the log as it is
    assert not re.search(r"RUN_ID=|0\.4242|SUCCESS", echoed(2, echo_withheld=False))  # --parallel 2 echoes none
    monkeypatch.setattr(AB, "REPO", tmp_path)  # no CLI next to the script: no echo
    assert not re.search(r"RUN_ID=|0\.4242|SUCCESS", echoed(echo_withheld=True))
    monkeypatch.delenv("PIPELINE_CLI")  # the Report job has no CLI name, so finish() names the place only
    assert AB.ui_name() == "the pipeline UI" and "the pipeline UI shows them" in AB.echo_withheld_line()
    # before the launches: an NVIDIA scene, --no-values and a failed read withhold
    args = types.SimpleNamespace(no_values=False, region=None)
    assert AB.echo_withheld(runs, args, None) and AB.echo_withheld(runs, types.SimpleNamespace(no_values=True), None)
    (tmp_path / "own.yaml").write_text(f"runs:\n  - scenes: [nurec:{NR1}]\n    drivers: [vavam]\n")
    own = AB.expand(AB.load_batch(tmp_path / "own.yaml"))
    uri = "s3://pai-bucket/datasets/own/drive-a/"
    doc = {"stage": "nurec", "run_id": NR1, "inputs": [{"name": "dataset", "uri": uri}]}
    read = lambda stage, rid: (None, doc if (stage, rid) == ("nurec", NR1) else None)  # noqa: E731
    monkeypatch.setattr(AB.L, "walk_read", lambda _b, _r: read)
    assert AB.values_withheld(own, read) is None and not AB.echo_withheld(own, args, "bucket")
    monkeypatch.setattr(AB.L, "walk_read", lambda _b, _r: (_ for _ in ()).throw(OSError("no read")))
    assert AB.echo_withheld(own, args, "bucket")


def test_absolute_gates_decide_first_and_a_re_gate_names_the_copy_that_ran(tmp_path):
    """gates: must PASS for exit 0, whatever the relative verdict. A re-gate with an edited policy records the sha256
    of the given file and of the copy that ran."""
    text = _library(defaults="defaults:\n  drivers: [vavam]\n  rollouts: 10\n") + POLICY
    rows = [{"collision_at_fault": 1.0, "progress": 1.0}] * 10
    base, cand = (_gate_dir(tmp_path, n, text, rows) for n in ("base", "cand"))
    r, gates = _report(tmp_path, cand, None, "--baseline", str(base), out="both")
    gate = json.loads((tmp_path / "both/gate.json").read_text())
    assert (r.returncode, gates["status"], gate["verdict"]) == (3, "FAIL", "GO"), r.stdout + r.stderr
    edited = text.replace("max_drop: 0.1", "max_drop: 0.2")
    r, gates = _report(tmp_path, cand, edited, "--baseline", str(base), out="edited")
    lib = json.loads((tmp_path / "edited/gate.json").read_text())["library"]
    ran = hashlib.sha256(text.encode()).hexdigest()
    assert lib["sha256"] == hashlib.sha256(edited.encode()).hexdigest() and lib["ran_sha256"] == ran, r.stderr
    assert (
        gates["library"]["ran_sha256"] == ran
        and f"both batches ran sha256 {ran}" in (tmp_path / "edited/gate.md").read_text()
    )


def test_pairs_statistics_signs_intervals_rates_and_tiers():
    P = AB.L.P
    assert [round(P.t_quantile(p, df), 4) for p, df in ((0.975, 9), (0.975, 1), (0.95, 9))] == [2.2622, 12.7062, 1.8331]
    assert (P.mcnemar_p(0, 5), P.mcnemar_p(1, 4), P.mcnemar_p(0, 0)) == (0.0625, 0.375, 1.0)

    def rule(direction, kind="continuous", stat="mean_delta", max_drop=0.1, tier="required"):
        return {"tier": tier, "stat": stat, "max_drop": max_drop, "direction": direction, "kind": kind}

    def pairs(b, cs):
        return [{"scenario": "s", "driver": "d", "repeat": 1, "rollout": i, "b": b, "c": c} for i, c in enumerate(cs)]

    worse = [0.8 + 0.01 * (i % 2) for i in range(10)]  # higher is better: the candidate drops by about 0.2
    m = P.evaluate("progress", rule("higher"), pairs(1.0, worse), {})
    d = [c - 1.0 for c in worse]
    half = P.t_quantile(0.975, 9) * statistics.stdev(d) / math.sqrt(10)
    assert m["state"] == "FAIL" and m["value"] == m["delta"]["lower95"]
    assert math.isclose(m["delta"]["lower95"], statistics.mean(d) - half)
    assert P.evaluate("progress", rule("higher", max_drop=0.3), pairs(1.0, worse), {})["state"] == "PASS"
    # lower is better: a rise of about 0.2 is the regression
    assert P.evaluate("dist", rule("lower"), pairs(1.0, [2 - c for c in worse]), {})["state"] == "FAIL"
    assert P.evaluate("dist", rule("lower", max_drop=0), pairs(1.0, worse), {})["state"] == "PASS"
    # rate_delta: 3 new events in 10 pairs, the one-sided 95 % upper bound of the rise
    rd = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    up = 0.3 + P.t_quantile(0.95, 9) * statistics.stdev(rd) / math.sqrt(10)
    ev = P.evaluate("offroad", rule("lower", "event", "rate_delta", 0.05), pairs(0.0, [float(x) for x in rd]), {})
    assert ev["state"] == "FAIL" and math.isclose(ev["value"], up) and ev["rate"]["delta"] == 0.3
    assert (
        P.evaluate("offroad", rule("lower", "event", "rate_delta", 0.6), pairs(0.0, [float(x) for x in rd]), {})[
            "state"
        ]
        == "PASS"
    )
    states = [{"tier": t, "state": s} for t, s in (("required", "PASS"), ("supporting", "FAIL"))]
    assert P.verdict(states) == "NO-GO"
    assert P.verdict([states[0], {"tier": "advisory", "state": "FAIL"}]) == "GO"
    assert P.verdict([{"tier": "advisory", "state": "PASS"}]) == "INCONCLUSIVE"
    assert P.verdict([states[0], {"tier": "supporting", "state": "INSUFFICIENT_EVIDENCE"}]) == "INCONCLUSIVE"


def test_rates_have_a_wilson_interval_and_indicative_changes_no_verdict():
    P = AB.L.P
    assert round(P.wilson(5, 5)[1], 3) == 0.566 and round(P.wilson(87, 100)[1], 3) == 0.790
    assert P.wilson(0, 0) == (None, None, None) and P.wilson(0, 12)[1] == 0.0
    assert P.rate_of(3, 12) == {"k": 3, "n": 12, "rate": 0.25, "wilson": list(P.wilson(3, 12)[1:]), "indicative": True}
    assert P.majority_baseline(["a", "a", "b"]) == ("a", 2 / 3) and P.majority_baseline([]) == (None, None)

    rule = {"tier": "required", "stat": "new_events", "max_drop": 0, "direction": "lower", "kind": "event"}

    def group(sid: str, b: list[int], c: list[int]) -> list[dict]:
        return [
            {"scenario": sid, "driver": "d", "repeat": 1, "rollout": i, "b": float(x), "c": float(y)}
            for i, (x, y) in enumerate(zip(b, c))
        ]

    worse = group("s1", [0] * 5, [0, 1, 1, 0, 0]) + group("s2", [1, 0, 0, 0, 0], [0] * 5)
    m = P.evaluate("collision_at_fault", rule, worse, {})
    assert (m["state"], m["new_events"], m["new_event_groups"][0]["scenario"], P.verdict([m])) == (
        "FAIL",
        1,
        "s1",
        "NO-GO",
    )
    assert (m["rate"]["k"], m["rate"]["n"]) == ({"baseline": 1, "candidate": 2}, 10)
    assert m["rate"]["wilson"]["candidate"] == list(P.wilson(2, 10)[1:])
    assert (m["scenarios"], m["indicative"]) == (2, True)  # under 10 scenarios: indicative, the state stays
    calm = P.evaluate(
        "collision_at_fault", rule, group("s1", [0] * 5, [0] * 5) + group("s2", [1, 0, 0, 0, 0], [0] * 5), {}
    )
    assert (calm["state"], calm["indicative"], P.verdict([calm])) == ("PASS", True, "GO")


def test_a_relative_gate_refuses_unusable_groups_and_flags_instance_types(tmp_path, monkeypatch):
    """Unusable groups give no pairs and never pass."""
    policy = POLICY + "    offroad: {tier: advisory, stat: rate_delta, max_drop: 0.5}\n"
    runs, library = _load(tmp_path, _policy_library(policy=policy))
    rows = [{"collision_at_fault": 0.0, "progress": 1.0, "offroad": 0.0}] * 10

    def side(rows, status="OK", **rec):
        return [
            {**_ok(r, *rows), "status": status, "record": _record(r, **rec), "executed": _executed(r)} for r in runs
        ]

    ids = {"baseline": {"run_id": RUN}, "candidate": {"run_id": RUN}}
    failed = AB.L.relative(library, side(rows), side(rows, "FAIL"), ids)
    assert [m["state"] for m in failed["metrics"]] == ["ERROR"] * 3 and failed["verdict"] == "INCONCLUSIVE"
    assert "candidate left-turn/vavam: launch 1 FAIL" in failed["metrics"][0]["reason"]
    # no map on the baseline (offroad needs one), no progress on the candidate
    gaps = AB.L.relative(
        library, side(rows, scene_has_map="0"), side([{"collision_at_fault": 0.0, "offroad": 0.0}] * 10), ids
    )
    assert [m["state"] for m in gaps["metrics"]] == ["PASS", "MISSING", "NO_MAP"] and gaps["verdict"] == "INCONCLUSIVE"
    assert gaps["instance_types"] == {"baseline": [], "candidate": [], "same": None}
    # no other road user in the candidate: NO_ACTORS, never GO
    alone = [{**r, "per_rollout": [{**x, "actors_seen": False} for x in r["per_rollout"]]} for r in side(rows)]
    empty = AB.L.relative(library, side(rows), alone, ids)
    assert [m["state"] for m in empty["metrics"]] == ["NO_ACTORS", "PASS", "PASS"]
    assert empty["verdict"] == "INCONCLUSIVE"
    assert (
        "  collision_at_fault new_events (required): NO_ACTORS (0 pairs): candidate left-turn/vavam: "
        + AB.L.NO_ACTORS_REASON
    ) in AB.L.gate_lines(empty)
    base, cand = side(rows, instance_type="g6e.4xlarge"), side(rows, instance_type="g6e.12xlarge")
    gate = AB.L.relative(library, base, cand, ids)
    assert gate["instance_types"] == {"baseline": ["g6e.4xlarge"], "candidate": ["g6e.12xlarge"], "same": False}
    assert AB.L.gate_lines(gate)[-1].startswith("WARNING: Instance types: baseline g6e.4xlarge, candidate g6e.12xlarge")
    m = _batch_record(cand, runs, library)
    assert m["compute"] == {"instance_type": "g6e.12xlarge"}
    rid = _rid(101)
    # the record carries the AlpaGym weights of run.json (a trained driver's identity)
    weights = {
        "uri": f"s3://b/{layout.run_prefix('alpagym', GYM)}driver/",
        "name": "alpagym_driver",
        "resolved": True,
        "objects": [{"key": "k", "etag": "e"}],
    }
    monkeypatch.setattr(
        AB.L,
        "read_json_s3",
        lambda uri, region: {
            "stage": "alpasim",
            "run_id": rid,
            "params": {},
            "compute": {"instance_type": "g6e.4xlarge"},
            "inputs": [weights],
        },
    )
    rec = AB.fetch_record("s3://b/x/", rid, None)
    assert rec["instance_type"] == "g6e.4xlarge" and rec["alpagym_driver"]["run_id"] == GYM


def test_main_refuses_a_run_id_baseline_before_any_launch(tmp_path, monkeypatch, capsys):
    """Another library version: exit 2, after the plan and before the run ID."""
    lib = tmp_path / "lib.yaml"
    lib.write_text(_policy_library())
    other = _gate_dir(
        tmp_path,
        "other",
        _policy_library().replace("version: 1", "version: 2", 1),
        [{"collision_at_fault": 0.0, "progress": 1.0}] * 10,
    )
    calls: list = []
    monkeypatch.setattr(AB, "gpu_bucket", lambda region: "gpu-bucket")
    monkeypatch.setattr(AB, "baseline_folder", lambda value, bucket, region, outdir: other)
    monkeypatch.setattr(AB, "batch_run_id", lambda args, launches: calls.append("run id") or RUN)
    monkeypatch.setattr(AB, "launch", lambda *a, **k: calls.append("launch"))
    monkeypatch.setattr(
        sys, "argv", ["alpasim_batch.py", str(lib), "--no-upload", "--baseline", RUN, "--out", str(tmp_path / "out")]
    )
    assert AB.main() == 2 and calls == []
    err = capsys.readouterr().err
    assert "not comparable" in err and "nothing launched" in err, err


def test_mini_yaml_reads_the_example_library_as_pyyaml_does():
    """Without PyYAML (a `pip install -e .` CLI). A float stays a string, which the policy accepts."""
    import yaml

    text = (ROOT / "scripts/alpasim_library.example.yaml").read_text()

    def norm(x):
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items()}
        return [norm(v) for v in x] if isinstance(x, list) else str(x) if isinstance(x, float) else x

    assert norm(AB.mini_yaml(text)) == norm(yaml.safe_load(text))
    assert AB.mini_yaml(text)["gate_policy"]["metrics"]["progress_clipped_rel"] == {
        "tier": "supporting",
        "max_drop": "0.02",
    }


def test_a_baseline_run_id_is_read_from_its_batch_folder(tmp_path, monkeypatch):
    """Its run.json must be that batch's. Its files are copied (read only) into <out>/baseline/."""
    src = _gate_dir(tmp_path, "src", _policy_library(), [{"collision_at_fault": 0.0, "progress": 1.0}] * 10)
    folder = f"s3://gpu-bucket/{AB.batch_folder(RUN)}"
    record = {
        "stage": "alpasim-batch",
        "run_id": RUN,
        "params": {},
        "inputs": [{"name": "batch_file", "uri": folder + "batch.yaml"}],
    }
    reads: list = []
    monkeypatch.setattr(AB.L, "read_json_s3", lambda uri, region: reads.append(uri) or dict(record))
    monkeypatch.setattr(
        AB,
        "aws",
        lambda *a, region: (
            reads.append(a[2])
            or (tmp_path / "out/baseline" / a[2].rsplit("/", 1)[1]).write_bytes(
                (src / a[2].rsplit("/", 1)[1]).read_bytes()
            )
        ),
    )
    d = AB.baseline_folder(RUN, "gpu-bucket", None, tmp_path / "out")
    assert d == tmp_path / "out/baseline" and reads == [
        folder + n for n in ("run.json", "runs.json", "gates.json", "batch.yaml")
    ]
    base = AB.load_baseline(d)
    _, library = _load(tmp_path, _policy_library())
    assert base["run_id"] == RUN and base["identity"] == AB.library_identity(library, library["sha256"])
    record["run_id"] = _rid(9)
    with pytest.raises(ValueError, match="names another run"):
        AB.fetch_baseline(RUN, "gpu-bucket", None, tmp_path / "x")


def test_with_parallel_launches_the_canary_runs_alone_first(tmp_path, monkeypatch):
    """A failed canary or one without metrics starts no other launch. --no-canary starts them all."""
    batch = tmp_path / "b.yaml"
    batch.write_text("runs:\n  - scenes: [clipgt-a, clipgt-b, clipgt-c, clipgt-d]\n    drivers: [vavam]\n")
    events: list = []
    canary, summary = ["OK"], [{"m": 1.0}]

    def launch(run, args, outdir, total, label=None):
        events.append(("start", run["n"]))
        status = canary[0] if run["n"] == 1 else "OK"
        events.append(("end", run["n"]))
        return {
            **run,
            "rc": int(status != "OK"),
            "status": status,
            "run_id": _rid(200 + run["n"]),
            "prefix": "",
            "instance": "",
            "bucket": "",
        }

    monkeypatch.setattr(AB, "launch", launch)
    monkeypatch.setattr(AB, "gpu_bucket", lambda region: "gpu-bucket")
    monkeypatch.setattr(AB, "batch_run_id", lambda args, launches: RUN)
    monkeypatch.setattr(AB, "batch_claim", lambda args, rid: ("lake", 1))
    monkeypatch.setattr(AB, "batch_end", lambda *a: True)
    monkeypatch.setattr(AB, "fetch_summary", lambda f, region: (summary[0], []))
    monkeypatch.setattr(AB, "fetch_record", lambda f, rid, region: None)
    monkeypatch.setattr(AB, "fetch_executed", lambda f, region: None)
    monkeypatch.setattr(AB, "fetch_failure", lambda f, rid, region: (None, None))
    monkeypatch.setattr(AB, "launch_status", lambda store, rid: None)

    def main(*extra: str) -> int:
        events.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "alpasim_batch.py",
                str(batch),
                "--no-upload",
                "--parallel",
                "3",
                "--out",
                str(tmp_path / f"out{len(extra)}{canary[0]}{len(summary[0])}"),
                *extra,
            ],
        )
        return AB.main()

    assert main() == 0 and events[:2] == [("start", 1), ("end", 1)]
    assert sorted(n for e, n in events if e == "start") == [1, 2, 3, 4]
    canary[0] = "FAIL"
    assert main() == 1 and events == [("start", 1), ("end", 1)]
    assert main("--no-canary") == 1 and sorted(n for e, n in events if e == "start") == [1, 2, 3, 4]
    canary[0], summary[0] = "OK", {}
    assert main() == 1 and events == [("start", 1), ("end", 1)]


def test_library_launches_of_alpamayo_drivers_ask_for_determinism(tmp_path):
    """force_determinism goes last, not on VaVAM or a consistency launch. wiz_extra may not set it."""
    runs, _ = _load(
        tmp_path, _library(SCENARIO + CONSISTENCY, defaults=DEFAULTS.replace("[vavam]", "[vavam, alpamayo1_5]"))
    )
    by = {(r["scenario"], r["driver"]): r["wiz_extra"].split(";")[-1] for r in runs}
    assert by == {
        ("left-turn", "vavam"): AB.LIBRARY_EVAL_OVERRIDE,
        ("left-turn", "alpamayo1_5"): AB.DETERMINISM_OVERRIDE,
        ("realism", "alpamayo1_5"): AB.LIBRARY_EVAL_OVERRIDE,
    }
    with pytest.raises(ValueError, match="may not set"):
        _load(tmp_path, _library(SCENARIO + "    wiz_extra: driver.model.force_determinism=false\n"))


def test_a_trained_policy_is_its_own_driver_group_with_the_identity_of_its_weights(tmp_path, monkeypatch):
    """A launch with no, other or incomplete weights makes its group ERROR."""
    label = f"alpamayo1_5@alpagym:{GYM}"
    text = _library(defaults=f"defaults:\n  drivers: [alpamayo1_5, {TRAINED}]\n  rollouts: 2\n")
    assert AB.mini_yaml(text)["defaults"]["drivers"] == ["alpamayo1_5", {"driver": "alpamayo1_5", "alpagym_run": GYM}]
    runs, library = _load(tmp_path, text)
    assert [r["driver"] for r in runs] == library["scenarios"][0]["drivers"] == ["alpamayo1_5", label]
    assert runs[1]["wiz_extra"].endswith(AB.DETERMINISM_OVERRIDE) and AB.ALPAGYM_DRIVER == S.ALPAGYM_DRIVER
    # the AlpaGym input of run.json, as run_alpasim.sh records it
    folder = f"s3://b/{layout.run_prefix('alpagym', GYM)}driver/"
    entry = {"uri": folder, "name": "alpagym_driver", "resolved": True, "objects": [{"key": "k", "etag": "e"}]}
    got = AB.alpagym_driver({"inputs": [entry]})
    assert got == {"run_id": GYM, "identity": AB.RM.input_version(entry)[0]} and got["identity"].startswith("list:")
    assert AB.alpagym_driver({"inputs": [{**entry, "truncated": True}]})["identity"] is None
    rows = ({"collision_at_fault": 0.0}, {"collision_at_fault": 0.0})
    results = [
        {
            **_ok(r, *rows),
            "record": _record(r, alpagym_driver=got if r["alpagym_run"] else None),
            "executed": _executed(r),
        }
        for r in runs
    ]
    d = tmp_path / "batch"
    d.mkdir()
    (d / "batch.yaml").write_text(text)
    (d / "runs.json").write_text(json.dumps(results))
    r, gates = _report(tmp_path, d)
    assert r.returncode == 0 and gates["status"] == "PASS", r.stdout + r.stderr
    assert [(g["driver"], g["mark"]) for g in gates["groups"]] == [("alpamayo1_5", "OK"), (label, "OK")]
    assert [c["driver"] for c in gates["checks"]] == ["alpamayo1_5", label]
    assert gates["drivers"] == [
        {
            "driver": label,
            "config": "alpamayo1_5",
            "alpagym_run": GYM,
            "launches": 1,
            "identity": got["identity"],
            "identities": 1,
        }
    ]
    assert {(x["driver_a"], x["driver_b"]) for x in _csv(tmp_path / "out/deltas.csv")} == {("alpamayo1_5", label)}
    # fail closed: no listing of that run, or AlpaGym weights on the built-in driver
    other = [
        {**results[0], "record": {**results[0]["record"], "alpagym_driver": got}},
        {**results[1], "record": {**results[1]["record"], "alpagym_driver": {**got, "run_id": _rid(17)}}},
    ]
    assert [g["mark"] for g in AB.L.evaluate(library, other)["groups"]] == ["ERROR", "ERROR"]
    # different or incomplete driver/ listings are ERROR, in a group and across a gate
    (tmp_path / "two").mkdir()
    two_runs, two = _load(
        tmp_path / "two",
        _library(gates=None, defaults=f"defaults:\n  drivers: [{TRAINED}]\n  rollouts: 2\n  repeats: 2\n") + POLICY,
    )
    moved = AB.alpagym_driver({"inputs": [{**entry, "objects": [{"key": "k", "etag": "f"}]}]})
    cut = AB.alpagym_driver({"inputs": [{**entry, "truncated": True}]})

    def side(*weights):
        return [
            {
                **_ok(r, *({"collision_at_fault": 0.0, "progress": 1.0},) * 2),
                "record": _record(r, alpagym_driver=w),
                "executed": _executed(r),
            }
            for r, w in zip(two_runs, weights)
        ]

    assert [[g["mark"] for g in AB.L.evaluate(two, side(got, w))["groups"]] for w in (got, moved, cut)] == [
        ["OK"],
        ["ERROR"],
        ["ERROR"],
    ]
    ids = {"baseline": {"run_id": RUN}, "candidate": {"run_id": RUN}}
    same, moved_gate = (AB.L.relative(two, side(got, got), side(w, w), ids) for w in (got, moved))
    assert "ERROR" not in {m["state"] for m in same["metrics"]}
    assert {m["state"] for m in moved_gate["metrics"]} == {"ERROR"}
    assert "recorded different driver/ listings" in moved_gate["metrics"][0]["reason"]
    m = _batch_record(results, runs, library)
    assert folder in [e["uri"] for e in m["inputs"]] and GYM in [p["run_id"] for p in m["parents"]]
    assert [x["driver"] for x in m["results"]] == ["alpamayo1_5", label]
    # last: batch_launch_env stubs subprocess.Popen for the rest of the test
    monkeypatch.setenv("ALPAGYM_RUN", _rid(17))
    base, trained = (batch_launch_env(AB, r, tmp_path, monkeypatch) for r in runs)
    assert (trained["DRIVER"], trained["ALPAGYM_RUN"]) == ("alpamayo1_5", GYM) and "ALPAGYM_RUN" not in base


NATIVE = {"vavam": (500_000, 100), "alpamayo1_5": (100_000, 200)}  # AB.DRIVER_TIMING: 50 s and 20 s


def _two_drivers(tmp_path, name: str, ran: dict, extra: str = ""):
    """`ran`: driver -> (control_timestep_us, n_sim_steps). Returns (exit, gates.json, deltas rows, summary.md)."""
    text = _library(SCENARIO.replace("[clipgt-a]\n", "[clipgt-a]\n    drivers: [vavam, alpamayo1_5]\n" + extra))
    (base := tmp_path / name).mkdir()
    d = base / "batch"
    d.mkdir()
    (d / "batch.yaml").write_text(text)
    results = [
        {
            **_ok(r, *ZERO),
            "record": _record(r),
            "executed": _executed(r, control_timestep_us=ran[r["driver"]][0], n_sim_steps=ran[r["driver"]][1]),
        }
        for r in AB.expand(AB.load_batch(d / "batch.yaml"))
    ]
    (d / "runs.json").write_text(json.dumps(results))
    r, out = _report(base, d)
    return r, out, _csv(base / "out/deltas.csv"), (base / "out/summary.md").read_text()


CAND = _rid(18)  # a flywheel-candidate run of a driver plugin (bin/flywheel.py candidate)


def test_a_policy_candidate_runs_the_plugin_of_its_record_as_its_own_driver_group(tmp_path, monkeypatch):
    """The plugin values come from candidate.json, never the library. Other plugin bytes make the group ERROR."""
    label = f"my_driver@candidate:{CAND}"
    entry = f"{{driver: my_driver, policy_candidate: {CAND}}}"
    runs, library = _load(tmp_path, _library(defaults=f"defaults:\n  drivers: [alpamayo1_5, {entry}]\n  rollouts: 2\n"))
    assert [r["driver"] for r in runs] == library["scenarios"][0]["drivers"] == ["alpamayo1_5", label]
    assert (runs[1]["policy_candidate"], runs[1]["plugin"]) == (CAND, {})
    plugin = {
        "DRIVER_PLUGIN": PLUGIN_WHL,
        "DRIVER_PLUGIN_SHA256": "a" * 64,
        "DRIVER": "my_driver",
        "DRIVER_WEIGHTS": "s3://gpu-bucket/models/alpasim/my-drv/student/w.safetensors",
        "DRIVER_WEIGHTS_SHA256": "b" * 64,
    }
    uri, docs = f"s3://gpu-bucket/{S.harness_doc_key(CAND)}", {}
    monkeypatch.setattr(AB.L, "read_json_s3", lambda u, region: docs.get(u))
    good = {"run_id": CAND, "artefact": "driver_plugin", "plugin": plugin}
    for doc, why in (
        (None, "is not the candidate.json"),
        ({**good, "artefact": "alpagym_run"}, "is not the candidate.json"),
        ({**good, "plugin": {**plugin, "DRIVER": "other_driver"}}, "not my_driver"),
        ({**good, "plugin": {**plugin, "DRIVER_PLUGIN": PLUGIN_WHL.replace("gpu-bucket", "other-bucket")}}, "under"),
    ):
        docs[uri] = doc
        with pytest.raises(ValueError, match=why):
            AB.resolve_candidates(runs, "gpu-bucket", "us-east-2")
    docs[uri] = good
    AB.resolve_candidates(runs, "gpu-bucket", "us-east-2")
    env = AB.launch_env(runs[1])
    assert (env["DRIVER"], env["DRIVER_PLUGIN"], env["DRIVER_WEIGHTS_SHA256"]) == ("my_driver", PLUGIN_WHL, "b" * 64)
    assert "DRIVER_PLUGIN" not in AB.launch_env(runs[0]) and "ALPAGYM_RUN" not in env
    pins = {"driver_plugin_sha256": "a" * 64, "driver_weights_sha256": "b" * 64}
    rows = ({"collision_at_fault": 0.0}, {"collision_at_fault": 0.0})
    results = [
        {**_ok(r, *rows), "record": _record(r, **(pins if r["policy_candidate"] else {})), "executed": _executed(r)}
        for r in runs
    ]
    assert [(g["driver"], g["mark"]) for g in AB.L.evaluate(library, results)["groups"]] == [
        ("alpamayo1_5", "OK"),
        (label, "OK"),
    ]
    # the gate reads the plugin pins from run.json params (fetch_record)
    docs["s3://b/x/run.json"] = {"stage": "alpasim", "run_id": CAND, "params": {"driver": "my_driver", **pins}}
    assert {k: AB.fetch_record("s3://b/x/", CAND, None)[k] for k in pins} == pins
    # the deltas pair the candidate with the baseline (its label names its plugin)
    (tmp_path / "rep").mkdir()
    AB.write_reports(results, tmp_path / "rep", ["collision_at_fault"])
    assert [(d["driver_b"], d["pairs"]) for d in _csv(tmp_path / "rep/deltas.csv")] == [(label, "1")]
    # gates.json names the candidate's label as plugin-graded, not the bare driver config
    docs["s3://b/x/run.json"]["params"]["graded_by"] = "plugin"
    results[1]["record"]["graded_by"] = AB.fetch_record("s3://b/x/", CAND, None)["graded_by"]
    graded = AB.L.evaluate(library, results)["graded_by"]
    assert graded == {label: "plugin"} and AB.L.graded_text(graded) == label
    results[1]["record"]["driver_weights_sha256"] = "c" * 64  # the launch ran other weights than the candidate's
    assert [g["mark"] for g in AB.L.evaluate(library, results)["groups"]] == ["OK", "ERROR"]
    # the candidate's instance types replace the item's for its launches only
    runs, _ = _load(
        tmp_path,
        _library(defaults=f"defaults:\n  drivers: [alpamayo1_5, {entry}]\n  rollouts: 2\n  types: g6e.12xlarge\n"),
    )
    for wrong, why in (("g7e.8xlarge", "is not the candidate.json"), (["m7i.large"], "are not allowed")):
        docs[uri] = {**good, "types": wrong}
        with pytest.raises(ValueError, match=why):
            AB.resolve_candidates(runs, "gpu-bucket", "us-east-2")
    docs[uri] = {**good, "types": ["g7e.8xlarge", "g7e.12xlarge"]}
    AB.resolve_candidates(runs, "gpu-bucket", "us-east-2")
    assert [r["types"] for r in runs] == ["g6e.12xlarge", "g7e.8xlarge g7e.12xlarge"]
    # the mapping is the one input form, in a library scenario only
    for drivers, why in (
        (f"[{label}]", "not the label"),
        (f"[{{driver: My-driver, policy_candidate: {CAND}}}]", "driver config name"),
        ("[{driver: my_driver, policy_candidate: r1}]", "a ULID"),
    ):
        with pytest.raises(ValueError, match=why):
            _load(tmp_path, _library(defaults=f"defaults:\n  drivers: {drivers}\n  rollouts: 2\n"))
    with pytest.raises(ValueError, match="go on a driver entry of a library scenario"):
        AB.expand([{"scenes": ["clipgt-a"], "drivers": [{"driver": "my_driver", "policy_candidate": CAND}]}])
    assert AB.L.DRIVER_RE.fullmatch(label) and AB.L.driver_parts(label) == ("my_driver", "")


def test_each_driver_is_gated_on_its_own_native_length(tmp_path):
    """Without length_s (vavam 50 s, Alpamayo 20 s), the deltas are comparable=no and the summary says why."""
    r, out, deltas, md = _two_drivers(tmp_path, "native", NATIVE)
    assert r.returncode == 0 and out["status"] == "PASS", r.stdout + r.stderr
    assert {(g["driver"], g["length_s"], g["native_length_s"]) for g in out["groups"]} == {
        ("vavam", 50.0, 50.0),
        ("alpamayo1_5", 20.0, 20.0),
    }
    assert {(x["length_a_s"], x["length_b_s"], x["comparable"]) for x in deltas} == {("20", "50", "no")}
    assert "Not comparable here: alpamayo1_5 20 s vs vavam 50 s." in md
    # one length on both sides: comparable, and no note
    same = {d: (100_000, 200) for d in NATIVE}
    r, out, deltas, md = _two_drivers(tmp_path, "same", same)
    assert {x["comparable"] for x in deltas} == {"yes"} and "Not comparable" not in md
    # a launch without wizard-config.yaml values: unknown, never yes
    assert AB.L.run_lengths([{"status": "OK", "executed": None}]) == set()


def test_length_s_runs_every_driver_at_that_length(tmp_path):
    """The gate requires that length to have run. A length that the step does not divide, or a plugin, is refused."""
    runs, _ = _load(
        tmp_path,
        _library(SCENARIO.replace("[clipgt-a]\n", "[clipgt-a]\n    drivers: [vavam, alpamayo1_5]\n    length_s: 20\n")),
    )
    by = {x["driver"]: x for x in runs}
    assert by["vavam"]["wiz_extra"].split(";") == [
        "runtime.simulation_config.n_rollouts=2",
        "runtime.simulation_config.n_sim_steps=40",
        "eval.parse_unstructured_debug_info=false",
    ]
    assert "runtime.simulation_config.n_sim_steps=200" in by["alpamayo1_5"]["wiz_extra"]
    assert AB.length_text(by["vavam"]) == "length 20 s (native 50 s, shortened by length_s)"
    assert AB.length_text(by["alpamayo1_5"]) == "length 20 s"
    (plain,) = AB.expand([{"scenes": ["clipgt-a"], "drivers": ["vavam"]}])
    assert AB.length_text(plain) == "length 50 s (native)" and plain["length_s"] is None
    # what ran is checked against length_s
    ok = {"vavam": (500_000, 40), "alpamayo1_5": (100_000, 200)}
    r, out, deltas, _ = _two_drivers(tmp_path, "set", ok, "    length_s: 20\n")
    assert r.returncode == 0 and {g["length_s"] for g in out["groups"]} == {20.0}, r.stdout + r.stderr
    assert {x["comparable"] for x in deltas} == {"yes"}
    r, out, _, _ = _two_drivers(tmp_path, "stale", NATIVE, "    length_s: 20\n")
    assert r.returncode == 3, r.stdout + r.stderr
    vavam = next(c for c in out["checks"] if c["driver"] == "vavam")
    assert vavam["status"] == "ERROR" and "length_s is 20 s" in vavam["reason"]
    # a length set in wiz_extra is checked the same way (alpamayo1_5 ran its own 200 steps)
    r, out, _, _ = _two_drivers(
        tmp_path, "by-hand", NATIVE, "    wiz_extra: runtime.simulation_config.n_sim_steps=100\n"
    )
    assert {c["driver"]: c["status"] for c in out["checks"]} == {"vavam": "PASS", "alpamayo1_5": "ERROR"}
    # refused at plan time
    for change, match in (
        ({"length_s": 20.3}, "whole number of vavam's 0.5 s steps"),
        ({"length_s": 0}, "above 0"),
        ({"length_s": "20s"}, "seconds"),
        ({"drivers": ["alpamayo2_edge"], "length_s": 20}, "step of driver alpamayo2_edge"),
        ({"length_s": 20, "wiz_extra": "runtime.simulation_config.n_sim_steps=10"}, "once"),
        (
            {
                "length_s": 20,
                "driver_plugin": "s3://b/models/alpasim/p/p-1.0-py3-none-any.whl",
                "driver_plugin_sha256": "a" * 64,
                "drivers": ["p"],
            },
            "built-in driver",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            AB.expand([{"scenes": ["clipgt-a"], "drivers": ["vavam"], **change}])
    with pytest.raises(ValueError, match="closed-loop"):
        AB.expand([{**OSC, "length_s": 20}])


WIZARD_CONFIG = """\
# AlpaSim wizard-config.yaml (shape of the resolved config; values as a launch records them)
defines:
  filesystem: /mnt/data
runtime:
  max_rollout_retries: 2
  endpoints:
    renderer:
      n_concurrent_rollouts: 1
  simulation_config:
    n_sim_steps: 200 # how many steps
    n_rollouts: 2
    force_gt_duration_us: 1_700_000
    skip_driver_during_force_gt: false # When true, force-GT warmup does not call driver.drive
    force_gt_frame_cache:
      enabled: false
    cameras:
    - height: 320
      n_rollouts: 99
      frame_interval_us: 100_000
    - height: 320
      logical_id: camera_front_tele_30fov
    control_timestep_us: 100_000
    planner_delay_us: 0
    min_traffic_duration_us: 3_000_000
    vehicle: null
eval:
  enabled: true
  parse_unstructured_debug_info: false
  scorers:
    min_ade:
      time_deltas: [0.5, 1.0]
"""


def test_the_executed_start_is_the_rollouts_policy_start_less_the_warm_up():
    """The t0 of <clip>@t0=<policy_start_us>, AUTO is 0. Several starts, none or an unknown warm-up give None, and
    the gate then fails closed."""

    def start(keys, fgt=1_700_000):
        ex = {"force_gt_duration_us": fgt}
        AB.executed_start(ex, [{"clipgt_id": k} for k in keys])
        return ex["start_us"]

    assert start(["clipgt-a@t0=AUTO", "clipgt-a@t0=AUTO"]) == 0
    assert start(["clipgt-a@t0=3700000", "clipgt-a@t0=3700000"]) == 2_000_000
    assert start(["clipgt-a@t0=3700000", "clipgt-a@t0=AUTO"]) is None
    assert start(["clipgt-a@t0=3700000", "clipgt-a@t0=4700000"]) is None
    assert start(["clipgt-a@t0=1000000"]) is None  # before the warm-up ends
    assert start(["clipgt-a@t0=3700000"], fgt=None) is None
    assert start(["clipgt-a"]) is None and start([]) is None  # a scene key without '@t0=' names no start
    AB.executed_start(None, [])  # no readable wizard-config.yaml: nothing to add


def test_wizard_values_read_the_config_that_ran(monkeypatch):
    """Mapping keys only, not list items. An unreadable file or one without n_rollouts gives None."""
    v = AB.wizard_values(WIZARD_CONFIG)
    assert v == {
        "n_rollouts": 2,
        "n_sim_steps": 200,
        "control_timestep_us": 100_000,
        "planner_delay_us": 0,
        "parse_unstructured_debug_info": False,
        "force_gt_duration_us": 1_700_000,
        "skip_driver_during_force_gt": False,
        "min_traffic_duration_us": 3_000_000,
    }
    # list items indented under their key
    indented = WIZARD_CONFIG
    for key in ("n_rollouts: 99", "frame_interval_us", "logical_id"):
        indented = indented.replace("      " + key, "        " + key)
    indented = indented.replace("    - height", "      - height")
    assert AB.wizard_values(indented) == v
    assert AB.wizard_values("runtime:\n  simulation_config:\n    vehicle: null\n") == dict.fromkeys(AB.EXECUTED_KEYS)
    # an escape in double quotes stays text, so the gates fail closed
    escaped = WIZARD_CONFIG.replace("    n_rollouts: 2\n", '    n_rollouts: "2\\t"\n', 1)
    assert AB.wizard_values(escaped)["n_rollouts"] == '"2\\t"'
    seen = []

    def read(uri, region):
        seen.append(uri)
        return {"good/": WIZARD_CONFIG, "empty/": "eval:\n  enabled: true\n"}.get(uri.rsplit("/", 2)[-2] + "/")

    monkeypatch.setattr(AB.L, "read_text_s3", read)
    assert AB.fetch_executed("s3://b/runs/good/", None) == v and seen == ["s3://b/runs/good/wizard-config.yaml"]
    assert AB.fetch_executed("s3://b/runs/empty/", None) is None
    assert AB.fetch_executed("s3://b/runs/missing/", None) is None


def test_repeats_that_ran_other_warm_ups_are_error_and_a_relative_gate_warns(tmp_path):
    """The gate warns, verdict unchanged, when the two warm-ups differ or one is unknown."""
    runs, library = _load(
        tmp_path, _library(gates=None, defaults="defaults:\n  drivers: [vavam]\n  rollouts: 5\n  repeats: 2\n") + POLICY
    )

    def side(*ex):  # one launch per repeat, each with these wizard-config.yaml values
        return [
            {
                **_ok(r, *({"collision_at_fault": 0.0, "progress": 1.0},) * 5),
                "record": _record(r),
                "executed": _executed(r, **x),
            }
            for r, x in zip(runs, ex)
        ]

    def warm(us: int) -> dict:
        return {"force_gt_duration_us": us, "skip_driver_during_force_gt": False, "min_traffic_duration_us": 3_000_000}

    (g,) = AB.L.evaluate(library, side(warm(1_700_000), warm(1_700_000)))["groups"]
    assert (g["mark"], g["warm_up_s"]) == ("OK", 1.7)
    for got, why in (
        (side(warm(1_700_000), warm(3_000_000)), "force_gt_duration_us in wizard-config.yaml (1700000, 3000000)"),
        (side(warm(1_700_000), {**warm(1_700_000), "min_traffic_duration_us": 0}), "min_traffic"),
    ):
        (g,) = AB.L.evaluate(library, got)["groups"]
        assert g["mark"] == "ERROR" and any(e.startswith("launches ran different " + why) for e in g["errors"]), g
    ids = {"baseline": {"run_id": RUN}, "candidate": {"run_id": RUN}}
    one, three = (warm(1_700_000),) * 2, (warm(3_000_000),) * 2
    renamed = AB.wizard_values(WIZARD_CONFIG.replace("force_gt_duration_us:", "force_gt_us:"))
    unknown = ({k: renamed[k] for k in AB.L.SAME_IN_GROUP},) * 2
    same, moved, missing = (
        AB.L.relative(library, side(*b), side(*c), ids) for b, c in ((one, one), (one, three), (one, unknown))
    )
    assert same["warm_up"] == {"baseline": [1.7], "candidate": [1.7], "same": True, "missing": []}
    assert moved["warm_up"] == {"baseline": [1.7], "candidate": [3.0], "same": False, "missing": []}
    assert moved["verdict"] == same["verdict"] == missing["verdict"] == "GO" and moved["metrics"] == same["metrics"]
    assert AB.L.gate_lines(moved)[-1] == (
        "WARNING: Warm-up on the logged path: baseline 1.7 s, candidate 3 s: they "
        "differ, so a delta can come from the warm-up (it sets the first scored step)."
    )
    assert not [x for x in AB.L.gate_lines(same) if x.startswith("WARNING")]
    assert missing["warm_up"] == {"baseline": [1.7], "candidate": [], "same": None, "missing": ["candidate"]}
    assert AB.L.gate_lines(missing)[-1] == (
        "WARNING: Warm-up on the logged path: baseline 1.7 s, candidate unknown: a wizard-config.yaml of the candidate "
        "has no force_gt_duration_us, so the record does not say which warm-up ran (a delta can come from it)."
    )
    # values without the warm-up keys are missing too
    bare = [
        {**r, "executed": {k: v for k, v in r["executed"].items() if k not in AB.L.SAME_IN_GROUP}} for r in side(*one)
    ]
    without = AB.L.relative(library, bare, side(*one), ids)
    assert without["warm_up"] == {"baseline": [], "candidate": [1.7], "same": None, "missing": ["baseline"]}
    assert without["verdict"] == "GO" and AB.L.gate_lines(without)[-1] == (
        "WARNING: Warm-up on the logged path: baseline unknown, candidate 1.7 s: a wizard-config.yaml of the baseline "
        "has no force_gt_duration_us, so the record does not say which warm-up ran (a delta can come from it)."
    )
    # an unreadable wizard-config.yaml gets no WARNING: its groups are ERROR
    unread = AB.L.relative(library, [{**r, "executed": None} for r in side(*one)], side(*one), ids)
    assert unread["warm_up"] == {"baseline": [], "candidate": [1.7], "same": None, "missing": []}
    assert unread["verdict"] != "GO" and {m["state"] for m in unread["metrics"]} == {"ERROR"}
    assert not [x for x in AB.L.gate_lines(unread) if x.startswith("WARNING: Warm-up")]


def test_upper95():
    """One-sided 95 % Clopper-Pearson bound, a scenario per trial. Large n does not overflow."""
    u = AB.L.upper95
    for n in (1, 20):
        assert math.isclose(u(0, n), 1 - 0.05 ** (1 / n), rel_tol=1e-9)
    assert math.isclose(u(1, 10), 0.39416, abs_tol=1e-5) and u(3, 3) == 1.0
    for n in (10**6, 10**7):
        assert math.isclose(u(0, n), -math.log(0.05) / n, rel_tol=1e-4)


def test_report_only_lets_gates_change(tmp_path):
    """REPORT= reads local files only. A changed scenario is refused (exit 2): the evidence is the batch that ran."""
    text = _library()
    d = _batch_dir(tmp_path, text, [{"collision_at_fault": 1.0}] * 2)
    r, out = _report(tmp_path, d)
    assert r.returncode == 3 and out["status"] == "FAIL", r.stdout + r.stderr
    looser = text.replace("max: 0", "max: 1").replace("version: 1", "version: 2")
    r, out = _report(tmp_path, d, looser)
    assert r.returncode == 0 and out["status"] == "PASS", r.stdout + r.stderr
    assert out["library"]["version"] == 2 and out["library"]["sha256"] != out["library"]["ran_sha256"]
    r, out = _report(tmp_path, d, text.replace("clipgt-a", "clipgt-b"))
    assert r.returncode == 2 and "only gates may change" in r.stderr, r.stdout + r.stderr


OSC = {
    "scenes": ["nurec:r1"],
    "openscenario": "s3://gpu-bucket/datasets/scenarios/lead_brake.xosc",
    "openscenario_tracks": "Lead:4",
}


def test_openscenario_items_and_library_scenarios(tmp_path, monkeypatch):
    """A library scenario whose run.json lacks the binding is ERROR."""
    (run,) = AB.expand([OSC])
    assert run["scene_env"] == {"NUREC_RUN": "r1"} and run["openscenario"] == {
        "OPENSCENARIO": OSC["openscenario"],
        "OPENSCENARIO_TRACKS": "Lead:4",
    }
    for change, match in (
        ({"scenes": ["nurec:r1", "nurec:r2"]}, "exactly one scene"),
        ({"scenes": ["clipgt-a"]}, "a scene of your own"),
        ({"traffic": "catk"}, "TRAFFIC=replay"),
        ({"wiz_extra": "runtime.simulation_config.n_sim_steps=50"}, "WIZ_EXTRA"),
        ({"openscenario_tracks": 252}, "quote it"),
        ({"exclude_objects": "4"}, "EXCLUDE_OBJECTS"),
    ):
        with pytest.raises(ValueError, match=match):
            AB.expand([{**OSC, **change}])
    text = _library(
        "  - id: lead-brake\n    scenes: [nurec:r1]\n"
        f'    openscenario: {OSC["openscenario"]}\n    openscenario_tracks: "Lead:4"\n' + TAGS
    )
    # the default start of this pipeline's NuRec scene
    record, executed = {"scene_has_map": "1", "start_offset_us": "200000"}, {"start_us": 200_000}
    for name, tracks, rc in (("bare", None, 3), ("bound", "Lead:4", 0)):
        (d := tmp_path / name).mkdir()
        r, out = _report(d, _batch_dir(d, text, ZERO, rec={**record, "openscenario_tracks": tracks}, ex=executed))
        assert r.returncode == rc, r.stdout + r.stderr
        errors = out["groups"][0]["errors"]
        assert bool(errors) == (tracks is None) and all("openscenario_tracks" in e for e in errors), errors
    # the launch environment (batch_launch_env stubs Popen: last)
    monkeypatch.setenv("OPENSCENARIO", "s3://gpu-bucket/datasets/scenarios/other.xosc")
    monkeypatch.setenv("OPENSCENARIO_TRACKS", "Other:9")
    (plain,) = AB.expand([{"scenes": ["nurec:r1"]}])
    assert not {"OPENSCENARIO", "OPENSCENARIO_TRACKS"} & set(batch_launch_env(AB, plain, tmp_path, monkeypatch))
    seen = batch_launch_env(AB, run, tmp_path, monkeypatch)
    assert (seen["OPENSCENARIO"], seen["OPENSCENARIO_TRACKS"]) == (OSC["openscenario"], "Lead:4")


PLUGIN_WHL = "s3://gpu-bucket/models/alpasim/my-drv/plugin/my_drv-0.1.0-py3-none-any.whl"
PLUGIN = {
    "scenes": ["nurec:r1"],
    "drivers": ["my_student"],
    "driver_plugin": PLUGIN_WHL,
    "driver_plugin_sha256": "a" * 64,
    "driver_weights": "s3://gpu-bucket/models/alpasim/my-drv/student/w.pt",
    "driver_weights_sha256": "b" * 64,
}


def test_plugin_items_launch_their_plugin_and_nothing_from_the_shell(tmp_path, monkeypatch):
    (run,) = AB.expand([PLUGIN])
    assert "driver_weights=w.pt@" + "b" * 12 in AB.variant(run)
    for change, match in (
        ({"driver_plugin_sha256": ""}, "DRIVER_PLUGIN_SHA256"),
        ({"drivers": ["vavam"]}, "built-in"),
        ({"drivers": []}, "names the plugin"),
        ({"driver_plugin": ""}, "need DRIVER_PLUGIN"),
        ({"driver_weights": "s3://gpu-bucket/models/alpasim/other/w.pt"}, "own directory"),
        ({"exclude_objects": "4"}, "SCENE_EDIT"),
    ):
        with pytest.raises(ValueError, match=match):
            AB.expand([{**PLUGIN, **change}])
    with pytest.raises(ValueError, match="two plugins"):
        AB.expand([PLUGIN, {**PLUGIN, "driver_weights_sha256": "c" * 64}])
    with pytest.raises(ValueError, match="built-in drivers"):
        _load(
            tmp_path,
            _library(
                "  - id: s\n    scenes: [nurec:r1]\n    drivers: [my_student]\n"
                f"    driver_plugin: {PLUGIN_WHL}\n    driver_plugin_sha256: {'a' * 64}\n" + TAGS
            ),
        )
    monkeypatch.setenv("DRIVER_PLUGIN", PLUGIN_WHL)
    monkeypatch.setenv("DRIVER_WEIGHTS", "s3://gpu-bucket/models/alpasim/my-drv/other.pt")
    (plain,) = AB.expand([{"scenes": ["nurec:r1"]}])
    assert not set(AB.PLUGIN_ENV) & set(batch_launch_env(AB, plain, tmp_path, monkeypatch))
    seen = batch_launch_env(AB, run, tmp_path, monkeypatch)
    assert (seen["DRIVER"], seen["DRIVER_PLUGIN"], seen["DRIVER_WEIGHTS"]) == (
        "my_student",
        PLUGIN_WHL,
        PLUGIN["driver_weights"],
    )


def test_a_launch_is_read_from_run_gpus_own_lines_in_the_contract_bucket(tmp_path, monkeypatch, capsys):
    """Later forged lines change nothing. The batch's RUN_ID= comes first. A batch without a run ID launches nothing."""
    batch = tmp_path / "b.yaml"
    batch.write_text("runs:\n  - scenes: [clipgt-a]\n    drivers: [vavam]\n")
    child, other = (layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (4, 5))
    folder = layout.run_prefix("alpasim", child)
    forged = [
        "job=x bucket=evil-bucket\n",
        "launched i-0bad (forged) RunId=y\n",
        "RUN_ID=forged\n",
        f"RUN_URI=s3://gpu-bucket/{folder}\n",
    ]
    reads: list = []
    envs: list = []

    def run(name: str, first_bucket: str, uri_key: str, lines: list | None = None, rc: int = 0) -> list[dict]:
        lines = lines or [
            f"job=alpasim region=us-east-2 bucket={first_bucket} lt=lt-1\n",
            f"launched i-0aa (g6e.4xlarge, spot) RunId={child}\n",
            f"RUN_ID={child}\n",
            f"RUN_URI=s3://{first_bucket}/{uri_key}\n",
            *forged,
        ]

        class Popen:
            def __init__(self, cmd, env, **kw):
                envs.append(env)
                self.stdout = iter(lines)

            def wait(self):
                return rc

        monkeypatch.setattr(AB.subprocess, "Popen", Popen)
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["alpasim_batch.py", str(batch), "--no-upload", "--out", str(out)])
        AB.main()
        return json.loads((out / "runs.json").read_text())

    monkeypatch.setattr(AB, "gpu_bucket", lambda region: "gpu-bucket")
    monkeypatch.setattr(AB, "batch_run_id", lambda args, launches: RUN)
    status: list = []  # the batch's status record: claimed before the launches, final after them
    monkeypatch.setattr(AB, "batch_claim", lambda args, rid: status.append(("claim", rid, len(envs))) or ("lake", 1))
    monkeypatch.setattr(AB, "batch_end", lambda claimed, rid, rc, *a: status.append(("end", rid, rc)) or True)
    monkeypatch.setattr(AB, "fetch_summary", lambda f, region: reads.append(f) or ({"m": 1.0}, []))
    monkeypatch.setattr(AB, "fetch_record", lambda f, rid, region: None)
    monkeypatch.setattr(AB, "fetch_executed", lambda f, region: reads.append(f + "wizard-config.yaml") and None)
    (r,) = run("ok", "gpu-bucket", folder)
    assert (r["run_id"], r["instance"], r["status"], r["s3"]) == (child, "i-0aa", "OK", f"s3://gpu-bucket/{folder}")
    out = capsys.readouterr().out  # the first RUN_ID= of a start is the run that a caller watches (pai's --json)
    assert out.split("RUN_ID=", 1)[1].split()[0] == RUN and f"RUN_ID={child}" in out
    # the summary and the config that ran (deltas.csv needs the rollout length)
    assert reads == [f"s3://gpu-bucket/{folder}", f"s3://gpu-bucket/{folder}wizard-config.yaml"]
    assert envs[-1]["RUN_TAG"] == f"alpasim-batch:{RUN}"
    assert status == [("claim", RUN, 0), ("end", RUN, 0)]
    (r,) = run("bad", "other-bucket", folder)
    assert r["status"] == "FAIL" and len(reads) == 2
    # an empty rollouts[] is DROPPED and fails the batch
    monkeypatch.setattr(AB, "fetch_summary", lambda f, region: reads.append(f) or ({}, []))
    (r,) = run("dropped", "gpu-bucket", folder)
    assert r["status"] == "DROPPED" and r["cause"] == "black_frames" and status[-1] == ("end", RUN, 1)
    monkeypatch.setattr(AB, "fetch_summary", lambda f, region: reads.append(f) or ({"m": 1.0}, []))
    # a RUN_URI= of another run's folder is not this launch's
    (r,) = run("other", "gpu-bucket", layout.run_prefix("alpasim", other))
    assert r["s3"] == reads[-2] == f"s3://gpu-bucket/{folder}"
    # no instance: the reason of run-gpu.sh before any RUN_ID= line is the cause
    (r,) = run(
        "unstarted",
        "gpu-bucket",
        folder,
        [
            "job=alpasim region=us-east-2 bucket=gpu-bucket lt=lt-1\n",
            "ERROR: no capacity for: g6e.4xlarge (last error: InsufficientInstanceCapacity). Retry later.\n",
        ],
        rc=1,
    )
    assert (r["status"], r["run_id"], r["cause"]) == ("FAIL", "", "no_capacity"), r
    monkeypatch.setattr(AB, "batch_run_id", lambda args, launches: None)
    n = len(envs)
    monkeypatch.setattr(sys, "argv", ["alpasim_batch.py", str(batch), "--no-upload", "--out", str(tmp_path / "x")])
    assert AB.main() == 1 and len(envs) == n


def test_the_batch_allocates_its_run_id_for_the_whole_batch_and_a_dry_run_only_previews_one(monkeypatch):
    """It uses --require-register. Without a data lake, or when allocate refuses, nothing starts."""
    calls: list = []
    no_lake, refused = [False], [False]

    def fake(argv, **kw):  # the batch reads returncode and stdout only
        calls.append(argv)
        if argv[0] == "bash":
            lake = argv[3] == "datalake"
            return types.SimpleNamespace(
                returncode=int(lake and no_lake[0]),
                stdout="" if lake and no_lake[0] else ("lake-bucket\n" if lake else "gpu-bucket\n"),
            )
        if "allocate" in argv and refused[0]:
            return types.SimpleNamespace(returncode=1, stdout="")
        return types.SimpleNamespace(returncode=0, stdout=(RUN if "allocate" in argv else "preview") + "\n")

    monkeypatch.setattr(AB.subprocess, "run", fake)
    monkeypatch.setenv("SRC_REGION", "us-east-2")
    args = types.SimpleNamespace(region="us-west-2", dry_run=False, parallel=2)
    assert AB.batch_run_id(args, 5) == RUN
    get, alloc = calls
    assert get[2:4] == ["get", "datalake"] and alloc[2].endswith("scripts/run_catalog.py") and alloc[3] == "allocate"
    opt = dict(zip(alloc[4::2], alloc[5::2]))
    assert (opt["--bucket"], opt["--lake-region"], opt["--region"], opt["--job"]) == (
        "lake-bucket",
        "us-east-2",
        "us-west-2",
        "alpasim-batch",
    ) and alloc[-1] == "--require-register"
    assert int(opt["--wait-min"]) == 3 * S.max_wait_min("alpasim")
    calls.clear()
    assert AB.batch_run_id(types.SimpleNamespace(region="us-west-2", dry_run=True, parallel=1), 5) == "preview"
    assert [c[3] for c in calls] == ["new"]
    refused[0] = True
    assert AB.batch_run_id(args, 5) is None
    no_lake[0] = True
    calls.clear()
    assert AB.batch_run_id(args, 5) is None and [c[0] for c in calls] == ["bash"]


def test_the_batch_claims_its_status_record_and_makes_it_final_once(monkeypatch):
    """run.json is written once. A final record gives no claim."""
    clients, b3 = {"lake": FakeCatalog(), "gpu-bucket": FakeCatalog()}, AB.RC.Boto3Store
    monkeypatch.setattr(AB.RC, "Boto3Store", lambda b, r: b3(b, r, client=clients[b]))
    monkeypatch.setattr(AB, "batch_lake", lambda args: ("lake", "us-east-2"))
    args, other = types.SimpleNamespace(region="us-west-2"), layout.new_run_id(ms=1_800_000_000_000, rnd=9)
    for rid in (RUN, other):
        AB.RC.create_status(
            b3("lake", "us-east-2", client=clients["lake"]),
            AB.RC.register_record(
                rid,
                stage="alpasim-batch",
                job="alpasim-batch",
                region="us-west-2",
                launcher="scripts/alpasim_batch.py",
                command="launch alpasim-batch",
                backend="ec2",
                wait_min=60,
            ),
        )

    def status(rid):
        return json.loads(clients["lake"].objects[layout.status_key("alpasim-batch", rid)][0])["status"]

    claimed = AB.batch_claim(args, RUN)
    assert claimed[1] == 1 and status(RUN) == "running"
    body = json.dumps({"run_id": RUN, "stage": "alpasim-batch", "status": "SUCCEEDED"}).encode()
    assert AB.batch_end(claimed, RUN, 0, body, "gpu-bucket", "us-west-2") and status(RUN) == "succeeded"
    assert clients["gpu-bucket"].objects[AB.batch_folder(RUN) + "run.json"][0] == body
    assert AB.batch_claim(args, RUN) is None
    assert AB.batch_end(AB.batch_claim(args, other), other, 1) and status(other) == "failed"


UUIDS = {s: f"{n}0000000-0000-4000-8000-000000000000" for n, s in enumerate(("train", "validation", "gold"), 1)}
SPLIT = (
    "# drive,set,scene: one drive in one set\ndrive,set,scene\n"
    f"d1,train,clipgt-t\nd1,train,clip:{UUIDS['train']}\nd1,train,nurec:{NRT}\n"
    f"d2,validation,clip:{UUIDS['validation']}\n"
    f"d3,gold,clipgt-g\nd3,gold,clip:{UUIDS['gold']}\nd3,gold,s3://gpu-bucket/{layout.run_prefix('nurec', NRG)}output/a/last.usdz\n"
)


def _nurec_record(run_id: str, *clips: str) -> dict:
    return {
        "stage": "nurec",
        "run_id": run_id,
        "inputs": [
            *(
                {"uri": f"hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/{c}/", "name": f"clip:{c}"}
                for c in clips
            ),
            {"uri": "s3://gpu-bucket/datasets/seq7/", "name": "dataset"},
        ],
    }


def test_split_rules_and_seals(tmp_path):
    """A drive is sealed in one set and a scene belongs to one drive. A set's seal changes only with its rows. A gold
    library lists only gold scenes, with sources in no other set."""
    L = AB.L
    (tmp_path / "split.csv").write_text(SPLIT)
    split = L.load_split(tmp_path / "split.csv")
    assert split["sets"][f"nurec:{NRG}"] == "gold" and split["drives"][f"clip:{UUIDS['gold']}"] == "d3"
    keys = (
        f"nurec:{NRX}:repackaged",
        f"s3://gpu-bucket/{layout.run_prefix('nurec', NRX)}output/a/last.usdz",
        "s3://gpu-bucket/datasets/q/",
        "clipgt-a",
    )
    assert [L.scene_key(k) for k in keys] == [f"nurec:{NRX}", f"nurec:{NRX}", "datasets/q", "clipgt-a"]
    # a NuRec run folder is the same scene, unless its dt is not its ID's date
    nr = layout.new_run_id(ms=1_800_000_000_000, rnd=6)
    new = f"s3://gpu-bucket/{layout.run_prefix('nurec', nr)}output/a/last.usdz"
    assert L.scene_key(new) == f"nurec:{nr}"
    with pytest.raises(ValueError, match="bad scene"):
        L.scene_key(new.replace(layout.run_dt(nr), "2000-01-01"))
    for bad, err in (
        (SPLIT + "d1,gold,clipgt-x\n", "two sets"),
        (SPLIT + "d4,train,clipgt-t\n", "two drives"),
        (SPLIT + "d4,test,clipgt-x\n", "set"),
        (SPLIT + "d4,train,suite:all\n", "bad scene"),
    ):
        (tmp_path / "bad.csv").write_text(bad)
        with pytest.raises(ValueError, match=err):
            L.load_split(tmp_path / "bad.csv")
    (tmp_path / "more.csv").write_text(SPLIT + "d5,train,clipgt-t2\n")
    more = L.load_split(tmp_path / "more.csv")
    assert (
        more["seals"]["gold"] == split["seals"]["gold"] and more["seals"]["validation"] == split["seals"]["validation"]
    )
    assert more["seals"]["train"] != split["seals"]["train"] and more["sha256"] != split["sha256"]
    gold = LIBRARY + "  split: split.csv\n  set: gold\n"
    runs, lib = _load(tmp_path, _library(SCENARIO.replace("clipgt-a", f"nurec:{NRG}"), library=gold))
    assert (lib["split"]["set"], lib["split"]["seal"]) == ("gold", split["seals"]["gold"])
    # the batch's run.json names the split, so `runs diff` refuses batches on another set
    m = _batch_record([], runs, lib)
    assert {k: m["params"][k] for k in ("split_sha256", "split_set", "split_seal")} == {
        "split_sha256": split["sha256"],
        "split_set": "gold",
        "split_seal": split["seals"]["gold"],
    }
    for scene, err in (("clipgt-t", "in the train set"), ("clipgt-new", "not in the split")):
        with pytest.raises(ValueError, match=err):
            _load(tmp_path, _library(SCENARIO.replace("clipgt-a", scene), library=gold))
    with pytest.raises(ValueError, match="set: train, validation or gold"):
        _load(tmp_path, _library(library=LIBRARY + "  split: split.csv\n  set: test\n"))
    # a NuRec record counts only when its prefix matches. A source in another set is refused
    assert L.nurec_sources(_nurec_record(NRG, UUIDS["gold"]), NRG) == {f"clip:{UUIDS['gold']}", "datasets/seq7"}
    assert L.nurec_sources(_nurec_record(NRO, UUIDS["gold"]), NRG) is None
    L.check_sources(lib, lambda rid: _nurec_record(rid, UUIDS["gold"]))
    for read, err in (
        (lambda rid: _nurec_record(rid, UUIDS["train"]), "in the train set"),
        (lambda rid: None, "cannot be checked"),
    ):
        with pytest.raises(ValueError, match=err):
            L.check_sources(lib, read)


def test_a_train_library_holds_only_train_scenes_and_has_no_gates(tmp_path):
    """Its NuRec sources are in train too. It has no gate_policy and no verdict."""
    L = AB.L
    (tmp_path / "split.csv").write_text(SPLIT)
    train = LIBRARY + "  split: split.csv\n  set: train\n"
    _, lib = _load(tmp_path, _library(SCENARIO.replace("clipgt-a", f"nurec:{NRT}"), gates=None, library=train))
    assert L.is_train(lib) and lib["split"]["seal"] == L.load_split(tmp_path / "split.csv")["seals"]["train"]
    L.check_sources(lib, lambda rid: _nurec_record(rid, UUIDS["train"]))
    with pytest.raises(ValueError, match="in the gold set"):
        L.check_sources(lib, lambda rid: _nurec_record(rid, UUIDS["gold"]))
    with pytest.raises(ValueError, match="in the gold set"):
        _load(tmp_path, _library(SCENARIO.replace("clipgt-a", "clipgt-g"), gates=None, library=train))
    on_train = SCENARIO.replace("clipgt-a", "clipgt-t")
    for text in (_library(on_train, library=train), _library(on_train, gates=None, library=train) + POLICY):
        with pytest.raises(ValueError, match="no gates: and no gate_policy:"):
            _load(tmp_path, text)


def test_a_train_batch_prints_no_value_and_has_no_verdict(tmp_path, capsys):
    """R-CONF, also on operator data. It ends 0 when every launch has results."""
    (tmp_path / "split.csv").write_text(SPLIT)
    own = {"stage": "nurec", "run_id": NRT, "inputs": [{"name": "dataset", "uri": "s3://pai-bucket/datasets/own/a/"}]}
    train = LIBRARY + "  split: split.csv\n  set: train\n"
    runs, lib = _load(tmp_path, _library(SCENARIO.replace("clipgt-a", f"nurec:{NRT}"), gates=None, library=train))
    row = {"progress": 0.625}
    results = [{**_ok(r, row, row), "metrics": row, "record": _record(r), "executed": _executed(r)} for r in runs]
    args = types.SimpleNamespace(metrics="progress", dry_run=False, no_values=False, baseline=None)
    read = lambda stage, rid: (None, own if (stage, rid) == ("nurec", NRT) else None)  # noqa: E731
    rc, _ = AB.finish(results, runs, lib, tmp_path, args, [("batch file", "lib.yaml")], run_id=RUN, read=read)
    out = capsys.readouterr().out
    assert rc == 0 and "0.625" in (tmp_path / "summary.md").read_text()
    assert "0.625" not in out and "a train batch prints no value" in out, out
    assert "1 of 1 launch(es) OK, 2 of 2 rollouts; no gates and no verdict" in out
    assert f"flywheel mine alpasim-batch/{RUN}" in out


def test_the_split_holds_each_catalogue_drive_in_one_set_and_a_variant_in_its_source_drive_s(tmp_path, monkeypatch):
    """The run.json files of the scene's data give its drive. The library and the improve loop take the same check."""
    L = AB.L
    w1, w2, xfer, a, b, v, copy, lost = (_rid(n) for n in range(60, 68))
    ncore = {w: f"s3://gpu-bucket/ncore/source=own/drive_id=drive-g/run_id={w}/sequence/" for w in (w1, w2)}
    variant = f"s3://gpu-bucket/datasets/ncore/seq1-snow/{xfer}/"  # the folder that data sync-ncore prints
    docs = {("transfer", xfer): {"run_id": xfer, "inputs": [{"name": "ncore", "uri": ncore[w1]}]}}
    for rid, data in (
        (a, ncore[w1]),
        (b, ncore[w2]),
        (v, variant),
        (copy, "s3://gpu-bucket/datasets/own/seq9/"),
        (lost, f"s3://gpu-bucket/datasets/ncore/seq2/{_rid(68)}/sequence/"),
    ):
        docs[("nurec", rid)] = {"stage": "nurec", "run_id": rid, "inputs": [{"name": "dataset", "uri": data}]}
    objects = {f"s3://gpu-bucket/{layout.run_prefix(s, r)}run.json": d for (s, r), d in docs.items()}
    monkeypatch.setattr(L, "fetch_json_s3", lambda uri, region: objects.get(uri))

    def split(rows: str):
        (tmp_path / "split.csv").write_text("drive,set,scene\n" + rows)
        return L.load_split(tmp_path / "split.csv")

    for rows, err in (
        (
            f"w1,gold,nurec:{a}\nw2,train,nurec:{b}\n",
            f"drive drive-g: scene nurec:{b} in train, scene nurec:{a} in gold",
        ),
        (
            f"drive-g,gold,nurec:{a}\ndrive-x,train,nurec:{v}\n",
            f"drive drive-g: scene nurec:{v} in train, scene nurec:{a} in gold",
        ),
        (f"drive-x,gold,nurec:{v}\n", "listed under drive drive-x, but its data came from drive drive-g"),
        (f"drive-g,gold,nurec:{a}\ndrive-l,train,nurec:{lost}\n", "do not read"),
    ):
        with pytest.raises(ValueError, match=re.escape(err)):
            L.split_drives(split(rows), L.walk_read("gpu-bucket", None))
    ok = split(f"drive-g,gold,nurec:{a}\ndrive-g,gold,nurec:{v}\ndrive-g,gold,{ncore[w1]}\ndrive-c,gold,nurec:{copy}\n")
    where, _, warns = L.split_drives(ok, L.walk_read("gpu-bucket", None))
    assert where == {"drive-g": "gold", "drive-c": "gold"}
    assert len(warns) == 1 and f"scene nurec:{copy} names no catalogue drive" in warns[0]
    # a gold library on a drive with a variant under train is refused
    gold = LIBRARY + "  split: split.csv\n  set: gold\n"
    _, lib = _load(tmp_path, _library(SCENARIO.replace("clipgt-a", f"nurec:{a}"), library=gold))
    assert L.evaluate(lib, [])["split"]["drives"] == {"left-turn": ["drive-g"]}
    split(f"drive-g,gold,nurec:{a}\ndrive-x,train,nurec:{v}\n")
    _, lib = _load(tmp_path, _library(SCENARIO.replace("clipgt-a", f"nurec:{a}"), library=gold))
    with pytest.raises(ValueError, match=f"scene nurec:{v} in train"):
        L.check_sources(lib, lambda rid: docs[("nurec", rid)], L.walk_read("gpu-bucket", None))
    # the improve loop: training on a variant or another window of a gold drive is refused
    held = split(f"drive-g,gold,nurec:{a}\n")
    for scene in (f"nurec:{v}", variant, ncore[w2]):
        assert L.training_problems(
            held, [scene], lambda rid: docs[("nurec", rid)], walk=L.walk_read("gpu-bucket", None)
        ) == [f"{scene}: its data came from drive drive-g, which is in the gold set"]


def test_a_nurec_run_json_is_read_in_the_run_folder(monkeypatch):
    """A value that is no run ID names no folder."""
    L = AB.L
    nr = layout.new_run_id(ms=1_800_000_000_000, rnd=6)
    new = layout.run_prefix("nurec", nr)
    objects = {f"s3://b/{new}run.json": _nurec_record(nr)}
    reads: list = []
    monkeypatch.setattr(L, "read_json_s3", lambda uri, region: reads.append(uri) or objects.get(uri))
    assert L.run_json("b", "nurec", nr, None) == (new, _nurec_record(nr))
    assert reads == [f"s3://b/{new}run.json"]
    assert L.run_json("b", "nurec", "nr-1", None) == L.run_json("b", "nurec", "..", None) == (None, None)
    assert reads == [f"s3://b/{new}run.json"]  # no read for either


_SPLIT_AWS = f"""echo "$*" >> "$HOME/aws.log"
case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/improve*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-improve-loop ;;
  *"ssm get-parameter"*) echo "An error occurred (ParameterNotFound) when calling GetParameter" >&2; exit 254 ;;
  *"s3 cp s3://gpu-bucket/{layout.run_prefix("nurec", NR1)}run.json -"*) cat "$HOME/nurec-run.json" ;;
  *"s3 cp s3://gpu-bucket/{layout.run_prefix("alpagym", GYM)}run.json -"*) cat "$HOME/alpagym-run.json" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""
# starting weights trained on a gold scene. A long request value is its sha256 (stages.REQUEST_VALUE_MAX), so the
# params hold the scenes
_GYM_RECORD = {
    "stage": "alpagym",
    "run_id": GYM,
    "request": {"stage": "alpagym", "params": {"SCENE_IDS": "sha256:" + "0" * 64}},
    "params": {"scene_ids": "clipgt-t,clipgt-g"},
}


@pytest.mark.parametrize(
    "mode,make_vars,ok,err",
    [
        ("stage alpagym", {"NUREC_RUN": NR1}, False, f"clip:{UUIDS['gold']} is in the gold set"),
        ("stage alpagym", {"SCENE_IDS": "clipgt-t,clipgt-other"}, True, ""),
        ("stage alpagym", {"SCENE_IDS": "clipgt-t,clipgt-g"}, False, "clipgt-g is in the gold set"),
        ("stage alpagym", {}, False, "explicit training scenes"),
        ("stage alpagym", {"NUREC_RUN": NR1, "LOCAL_USDZ_DIR": "/x"}, False, "LOCAL_USDZ_DIR"),
        ("stage alpagym", {"NUREC_RUNS": f"{NRT},{NR1}"}, False, f"clip:{UUIDS['gold']} is in the gold set"),
        # the scenes of the starting weights are training scenes too. An unreadable run is refused
        (
            "stage alpagym",
            {"SCENE_IDS": "clipgt-t", "INIT_ALPAGYM_RUN": GYM},
            False,
            f"alpagym:{GYM} (trained on clipgt-g): clipgt-g is in the gold set",
        ),
        ("stage alpagym", {"SCENE_IDS": "clipgt-t", "INIT_ALPAGYM_RUN": NRO}, False, "cannot be checked"),
        ("stage alpagym", {"INIT_ALPAGYM_RUN": GYM}, False, "explicit training scenes"),
        ("improve", {"CLIP_ID": UUIDS["validation"]}, False, "is in the validation set"),
        (
            "stage alpasim",
            {"SCENE_IDS": "clipgt-t"},
            False,
            f"SCENE_SPLIT applies to {CLI} launch alpagym and {CLI} pipeline improve",
        ),
    ],
)
def test_training_leakage_check(tmp_path, mode, make_vars, ok, err):
    """A training scene in validation or gold stops before any launch, on EC2 and Step Functions."""
    repo, env = stage_sandbox(tmp_path, _SPLIT_AWS)
    (tmp_path / "split.csv").write_text(SPLIT)
    (tmp_path / "nurec-run.json").write_text(json.dumps(_nurec_record(NR1, UUIDS["gold"])))
    (tmp_path / "alpagym-run.json").write_text(json.dumps(_GYM_RECORD))
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), *mode.split()],
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "SCENE_SPLIT": str(tmp_path / "split.csv"), **make_vars},
    )
    calls = (tmp_path / "aws.log").read_text() if (tmp_path / "aws.log").exists() else ""
    assert "start-execution" not in calls
    if ok:
        assert r.returncode == 0 and "launch <stage> --orch ec2" in r.stderr, r.stdout + r.stderr
        assert "none in validation or gold" in r.stdout
    else:
        assert r.returncode != 0 and err in r.stderr and "CLIPS=" not in r.stdout, r.stdout + r.stderr


def test_a_row_names_its_scene_by_alpasim_s_scene_key():
    """The row keeps scene_key as clipgt_id, so that rollout facts, mining and the judge join on one name."""
    row = {"rollout_id": "r0", "status": "pass", "metrics": {"collision_at_fault": 0.0}}
    got = AB.parse_summary({"rollouts": [{**row, "scene_key": "clipgt-a@t0=AUTO"}], "metrics_results": [{}]})[1][0]
    assert (got["clipgt_id"], got["rollout_id"]) == ("clipgt-a@t0=AUTO", "r0")
