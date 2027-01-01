"""Benchmarks (`pai flywheel bench`, pipeline_cli/lib/bench.py), offline, on made-up records.

R-CONF: no value of a suite on PhysicalAI-AV data."""

import json

import pytest
from click.testing import CliRunner

from aws_fakes import FakeAws, run_key, ulid_run
from test_run_catalog import rc
from ui_fixtures import approved_record

from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.lib import bench as lib_bench

NUREC, GYM = ulid_run(90), ulid_run(91)
B1, B2, B3, B4 = (ulid_run(80 + i, hours=-9 + i) for i in range(4))  # B4 is the newest
NV1, NV2 = ulid_run(85, hours=-3), ulid_run(86, hours=-2)
TRAINED = f"alpamayo1_5@alpagym:{GYM}"
PROGRESS = 0.7319  # a made-up value that the confidential reads must never print


def _batch(rid: str, *, lib="core", sha="a" * 64, contract="1", git="1", scene=f"nurec:{NUREC}") -> dict:
    return {
        "schema": "physical-ai/run-manifest",
        "stage": "alpasim-batch",
        "run_id": rid,
        "status": "SUCCEEDED",
        "run_uri": f"s3://gpu-bucket/{run_key('alpasim-batch', rid)}",
        "inputs": [],
        "params": {
            "batch_file": f"{lib}.yaml",
            "batch_sha256": sha,
            "library": lib,
            "library_version": "3",
            "library_sha256": sha,
            "split_sha256": "b" * 64,
            "split_set": "validation",
            "split_seal": "c" * 64,
        },
        "harness": {"metric_contract": contract},
        "code": {"git_sha": git * 40, "git_dirty": False},
        "compute": {"instance_type": "g6e.12xlarge"},
        "scenarios": [
            {"key": f"{lib}@3/s{i}", "odd": ["weather=rain"] if i % 2 else [], "scene": scene} for i in range(6)
        ],
    }


def _launches(collide: dict[str, set], drivers=("alpamayo1_5",)) -> list[dict]:
    """runs.json: 6 scenarios x 2 rollouts per driver (12 pairs); collide[driver] = the (scenario, rollout) with an
    at-fault collision."""
    return [
        {
            "scenario": f"s{i}",
            "driver": d,
            "repeat": 1,
            "status": "OK",
            "record": {},
            "per_rollout": [
                {
                    "error": False,
                    "metrics": {"collision_at_fault": float((f"s{i}", k) in collide.get(d, ())), "progress": PROGRESS},
                }
                for k in range(2)
            ],
        }
        for d in drivers
        for i in range(6)
    ]


def _put(objects: dict, stage: str, rid: str, **files) -> None:
    for name, doc in files.items():
        objects[run_key(stage, rid, name.replace("__", "/").replace("_", "."))] = (
            "\n".join(json.dumps(x) for x in doc) if name.endswith("jsonl") else json.dumps(doc)
        ).encode()


@pytest.fixture
def objects(monkeypatch):
    objs: dict[str, bytes] = {}
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(gpu=objs))
    # the library's NuRec scene: from an NCore sequence of the operator's drive
    _put(
        objs,
        "nurec",
        NUREC,
        run_json={
            "stage": "nurec",
            "run_id": NUREC,
            "inputs": [{"name": "dataset", "uri": "s3://gpu-bucket/datasets/ncore/drive-a/seq-1/"}],
        },
    )
    _put(
        objs,
        "alpasim-batch",
        B1,
        run_json=_batch(B1),
        runs_json=_launches({"alpamayo1_5": {("s2", 0)}}),
        gates_json={"status": "PASS"},
    )
    _put(
        objs,
        "alpasim-batch",
        B2,
        run_json=_batch(B2, git="2"),
        gates_json={"status": "PASS"},
        runs_json=_launches({"alpamayo1_5": {("s1", 0), ("s3", 1)}}, ("alpamayo1_5", TRAINED)),
    )
    _put(objs, "alpasim-batch", B3, run_json=_batch(B3, sha="d" * 64), runs_json=_launches({}))
    _put(objs, "alpasim-batch", B4, run_json=_batch(B4, contract="2"), runs_json=_launches({}))
    for rid in (NV1, NV2):  # an NVIDIA scene: PhysicalAI-AV
        _put(
            objs,
            "alpasim-batch",
            rid,
            run_json=_batch(rid, lib="nv", sha="e" * 64, scene="clipgt-a1b2c3d4-0000-0000-0000-000000000000"),
            runs_json=_launches({"alpamayo1_5": {("s1", 0)}} if rid == NV2 else {}),
            gates_json={"status": "PASS"},
        )
    return objs


def _pai(*words: str):
    r = CliRunner().invoke(cli.root, ["flywheel", "bench", *words, "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    return r.output


def _suite(name: str = "core@3", runs: int = 2) -> dict:
    """The `bench list` suite of this name and run count; a name can have several suites."""
    suites = json.loads(_pai("list", "--kind", "library", "--json"))["suites"]
    return next(s for s in suites if (s["name"], s["runs"]) == (name, runs))


def _scene_launch(n: int, sid: str, hits: list, progress: list | None = None, **more) -> dict:
    """A runs.json launch of driver a: an at-fault collision per hit, progress 0.9 by default."""
    return {
        "scenario": sid,
        "driver": "a",
        "repeat": 1,
        "status": "OK",
        "record": {},
        "run_id": ulid_run(120 + n),
        "per_rollout": [
            {
                "error": False,
                "clipgt_id": f"clip-{sid}",
                "rollout_id": f"r{k}",
                **more,
                "metrics": {"collision_at_fault": float(h), "progress": p},
            }
            for k, (h, p) in enumerate(zip(hits, progress or [0.9] * len(hits)))
        ],
    }


def test_every_contract_metric_has_a_name_in_words():
    """A pattern is named by one of its metrics."""
    unnamed = [
        k
        for k in lib_bench.CONTRACT["metrics"]
        if lib_bench.metric_words("library", key := k.replace("@*s(*)", "@2s(GT)"))["label"] == key
    ]
    assert unnamed == []
    assert lib_bench.metric_words("library", "min_ade@2s(GT)")["label"] == "minADE@2s(GT)"


def test_a_board_ranks_the_comparable_runs_and_compare_pairs_rollouts_with_their_flips(objects):
    """The newest batch is the reference. Two subjects of one batch pair, two on two harnesses do not."""
    # B3 and B4 ran other files of core@3: one name, three suites
    core = _suite()["id"]
    board = json.loads(_pai("show", core, "--json"))
    assert board["confidential"] is False and board["reference"] == f"alpasim-batch/{B2}"
    assert [(r["subject"], r["n"]) for r in board["rows"]] == [("alpamayo1_5", 12), (TRAINED, 12)]
    assert [(r["run"], r["why"]) for r in board["not_comparable"]] == [(f"alpasim-batch/{B1}", "harness")]
    # each library row names the renderer of its launches (next to a plugin's graded_by: generative-simulation D34)
    assert {r["renderer"] for r in board["rows"]} == {"nurec"} and "renderer " not in _pai("show", core)
    launches = _launches({}, ("alpamayo1_5", TRAINED))
    _put(objects, "alpasim-batch", B2, runs_json=[{**x, "renderer": "omnidreams"} if x["driver"] == TRAINED else x
                                                  for x in launches])  # fmt: skip
    rows = json.loads(_pai("show", core, "--json"))["rows"]
    assert [(r["subject"], r["renderer"]) for r in rows] == [("alpamayo1_5", "nurec"), (TRAINED, "omnidreams")]
    assert f"{TRAINED}  12" in _pai("show", core) and "renderer omnidreams" in _pai("show", core)
    _put(
        objects,
        "alpasim-batch",
        B2,
        runs_json=_launches({"alpamayo1_5": {("s1", 0), ("s3", 1)}}, ("alpamayo1_5", TRAINED)),
    )
    assert board["rows"][0]["values"]["progress"]["mean"] == pytest.approx(PROGRESS)
    # a window without its runs: an empty board, not an unknown suite
    empty = json.loads(_pai("show", core, "--since", "2099-01-01", "--json"))
    assert (empty["suite"]["id"], empty["reference"], empty["rows"], empty["not_comparable"]) == (core, None, [], [])
    assert "no run of this suite from 2099-01-01 on" in _pai("show", core, "--since", "2099-01-01")

    d = json.loads(_pai("compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}", "--json"))
    assert d["comparable"] and d["line"] == "attributable: yes (1 change: harness)", d
    col = next(m for m in d["metrics"] if m["metric"] == "collision_at_fault")
    assert col["pairs"] == 12 and col["state"] == "UNCLEAR"
    worse = [(f["scenario"], f["repeat"], f["rollout"], f["odd"]) for f in col["flips"]["pass_to_fail"]]
    assert worse == [("s1", 1, 0, ["weather=rain"]), ("s3", 1, 1, ["weather=rain"])]
    assert [f["scenario"] for f in col["flips"]["fail_to_pass"]] == ["s2"]
    text = _pai("compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}")
    assert "flips 2 pass->fail / 1 fail->pass" in text and f"A {PROGRESS}" in text

    subjects = ("--subject", "alpamayo1_5", "--subject", TRAINED, "--json")
    one = json.loads(_pai("compare", f"alpasim-batch/{B2}", *subjects))
    assert one["comparable"] and one["line"] == "attributable: yes (1 change: subject)"
    two = json.loads(_pai("compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}", *subjects))
    assert (two["comparable"], two["line"], two["metrics"]) == (False, "not comparable: harness", [])

    # the error names a result file that does not read
    del objects[run_key("alpasim-batch", B1, "runs.json")]
    r = CliRunner().invoke(
        cli.root,
        ["flywheel", "bench", "compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}", "--region", "us-east-2"],
    )
    assert r.exit_code != 0 and f"alpasim-batch/{B1}: no runs.json" in r.output, r.output


def test_a_board_reads_a_final_batch_s_results_once(objects, monkeypatch):
    # a batch that ended RUN_SETTLE_S ago is read once; one without its end, or over FINAL_ITEMS rollouts, each time
    from pipeline_cli.lib.reader import Reader

    key = run_key("alpasim-batch", B1, "run.json")
    objects[key] = json.dumps({**json.loads(objects[key]), "finished": "2026-10-30T08:30:00Z"}).encode()
    aws = core_aws.session()
    got, s3 = [], aws.s3["gpu"]
    real = s3.get_object
    monkeypatch.setattr(s3, "get_object", lambda **kw: got.append(kw["Key"]) or real(**kw))
    core = _suite()["id"]
    reads = lambda rid: got.count(run_key("alpasim-batch", rid, "runs.json"))  # noqa: E731
    for items, kept in ((12, True), (11, False)):  # B1: 6 scenarios x 2 rollouts
        monkeypatch.setattr(lib_bench, "FINAL_ITEMS", items)
        got.clear()
        reader = Reader(aws)
        boards = [lib_bench.board(reader, core) for _ in range(2)]
        assert boards[0] == boards[1] and (reads(B1), reads(B2)) == (1 if kept else 2, 2)


def test_the_batch_that_an_approval_names_is_the_reference(objects):
    """The registry's evidence is the reference also when it is older than the newest run."""
    approved_record(objects, f"alpasim-batch/{B1}")
    core = _suite()
    assert core["approved"] == ["simulator"]
    board = json.loads(_pai("show", core["id"], "--json"))
    assert (board["reference"], board["approved"]) == (f"alpasim-batch/{B1}", ["simulator"])
    assert [r["run"] for r in board["rows"]] == [f"alpasim-batch/{B1}"]
    assert [(r["run"], r["why"]) for r in board["not_comparable"]] == [(f"alpasim-batch/{B2}", "harness")] * 2
    assert f"reference: alpasim-batch/{B1} (approved: simulator)" in _pai("show", core["id"])


def test_an_approval_through_a_harness_gate_marks_its_batches(objects):
    """A gate run's candidate batch is the reference, with its verdict against the approved baseline."""
    gate, live = ulid_run(88), "d" * 64
    approved_record(objects, None, key=live)
    approved_record(objects, f"flywheel-gate/{gate}")
    _put(
        objects,
        "flywheel-gate",
        gate,
        gate_json={
            "run_id": gate,
            "component": "simulator",
            "version_key": "e" * 64,
            "live_version_key": live,
            "verdict": "GO",
            "baseline": {"run": f"alpasim-batch/{B1}"},
            "candidate_batch": {"run": f"alpasim-batch/{B2}"},
        },
    )
    _put(objects, "alpasim-batch", B2, gates_json={"status": "PASS", "baseline": {"run_id": B1, "verdict": "GO"}})
    core = _suite()
    board = json.loads(_pai("show", core["id"], "--json"))
    assert (core["approved"], board["reference"], board["approved"]) == (
        ["simulator"],
        f"alpasim-batch/{B2}",
        ["simulator"],
    )
    assert board["rows"][0]["against"] == {"run": f"alpasim-batch/{B1}", "verdict": "GO", "approved": ["simulator"]}


def test_one_run_on_physicalai_av_data_makes_the_suite_confidential(objects):
    """R-CONF fails closed: one such batch is enough, though neither the newest nor the reference."""
    approved_record(objects, f"alpasim-batch/{B1}")
    mixed = ulid_run(87, hours=-9)  # between B1 and B2, of B1's commit: comparable with the reference
    _put(
        objects,
        "alpasim-batch",
        mixed,
        run_json=_batch(mixed, scene="clipgt-a1b2c3d4-0000-0000-0000-000000000000"),
        runs_json=_launches({}),
        gates_json={"status": "PASS"},
    )
    core = _suite(runs=3)
    assert (core["newest"], core["confidential"]) == (f"alpasim-batch/{B2}", True)
    out = _pai("show", core["id"], "--json")
    board = json.loads(out)
    assert (board["confidential"], board["reference"]) == (True, f"alpasim-batch/{B1}")
    assert str(PROGRESS) not in out and '"mean' not in out, out


def test_another_library_file_or_metric_contract_is_not_comparable(objects):
    for other, part in ((B3, "library sha256"), (B4, "metric contract")):
        d = json.loads(_pai("compare", f"alpasim-batch/{B1}", f"alpasim-batch/{other}", "--json"))
        assert (d["comparable"], d["line"], d["metrics"]) == (False, f"not comparable: different suite ({part})", [])
    suites = json.loads(_pai("list", "--kind", "library", "--json"))["suites"]
    assert sorted((s["name"], s["runs"], s["confidential"]) for s in suites) == [
        ("core@3", 1, False),
        ("core@3", 1, False),
        ("core@3", 2, False),
        ("nv@3", 2, True),
    ]


def test_a_batch_of_a_train_library_is_no_suite(objects):
    """A training batch ranks no driver, also on operator scenes."""
    train = ulid_run(88, hours=-1)
    doc = _batch(train, lib="core-train", sha="f" * 64)
    doc["params"]["split_set"] = "train"
    _put(objects, "alpasim-batch", train, run_json=doc, runs_json=_launches({}))
    names = {s["name"] for s in json.loads(_pai("list", "--kind", "library", "--json"))["suites"]}
    assert "core@3" in names and "core-train@3" not in names
    words = ["flywheel", "bench", "compare", f"alpasim-batch/{B1}", f"alpasim-batch/{train}", "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, words)
    assert r.exit_code != 0 and "a batch of a train library is no suite" in r.output, r.output


def test_a_suite_on_physicalai_av_data_prints_no_value(objects):
    """R-CONF: also on NuRec scenes of a PhysicalAI-AV clip or of an unreadable NuRec run."""
    _put(
        objects,
        "alpasim-batch",
        NV2,
        gates_json={"status": "PASS", "baseline": {"run_id": NV1, "verdict": "GO"}},
        gate_json={
            "verdict": "GO",
            "metrics": [
                {
                    "metric": "collision_at_fault",
                    "tier": "required",
                    "stat": "new_events",
                    "max_drop": 0.0517,
                    "state": "PASS",
                }
            ],
        },
    )
    clip_nurec, gone_nurec = ulid_run(92), ulid_run(93)
    _put(
        objects,
        "nurec",
        clip_nurec,
        run_json={
            "stage": "nurec",
            "run_id": clip_nurec,
            "inputs": [{"name": "clip:a1b2c3d4-0000-0000-0000-000000000000", "uri": "s3://gpu-bucket/clips/c.mp4"}],
        },
    )
    for lib, nurec, rid in (("pv", clip_nurec, ulid_run(72)), ("gone", gone_nurec, ulid_run(73))):
        _put(
            objects,
            "alpasim-batch",
            rid,
            run_json=_batch(rid, lib=lib, sha="f" * 64, scene=f"nurec:{nurec}"),
            runs_json=_launches({}),
        )
    listed = {s["name"]: s["confidential"] for s in json.loads(_pai("list", "--kind", "library", "--json"))["suites"]}
    assert (listed["pv@3"], listed["gone@3"], listed["nv@3"]) == (True, True, True)
    outs = [
        _pai("show", "nv@3"),
        _pai("show", "nv@3", "--json"),
        _pai("show", "pv@3", "--json"),
        _pai("show", "gone@3"),
        _pai("compare", f"alpasim-batch/{NV1}", f"alpasim-batch/{NV2}"),
        _pai("compare", f"alpasim-batch/{NV1}", f"alpasim-batch/{NV2}", "--json"),
    ]
    for out in outs:
        assert str(PROGRESS) not in out and '"mean' not in out and "delta" not in out.replace("no deltas", ""), out
        assert "0.0517" not in out and "max_drop" not in out, out
        # k of n of an event measure is its value: no k, rate or Wilson interval
        assert '"k"' not in out and "wilson" not in out and " of 12" not in out, out
    d = json.loads(outs[5])
    col = next(m for m in d["metrics"] if m["metric"] == "collision_at_fault")
    assert d["confidential"] and col["pairs"] == 12 and len(col["flips"]["pass_to_fail"]) == 1
    assert col["policy"] == {"tier": "required", "stat": "new_events", "state": "PASS"}
    assert "flips 1 pass->fail / 0 fail->pass" in outs[4] and "confidential (PhysicalAI-AV)" in outs[0]
    assert (col["scenarios"], col["indicative"]) == (6, True) and "rate" not in col
    assert "12 pairs of 6 scenarios, indicative, UNCLEAR" in outs[4] and "  12 (6 scenarios, indicative)  " in outs[0]
    assert json.loads(outs[1])["rows"][0]["scenarios"] == 6
    # a rate as every report gives it: n and both Wilson bounds give k back, so only n and indicative stay
    shown = lib_bench.redact({"confidential": True, "r": lib_bench.P.rate_of(3, 12)})["r"]
    assert shown == {"n": 12, "indicative": True}


def test_imported_physicalai_av_copies_and_the_runs_made_from_them_are_confidential(objects, monkeypatch):
    """R-CONF: also a synced variant, a registered sequence and a retrieval hit. A variant of the operator's drive is
    not."""
    lake, restricted = {}, {}
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(gpu=objects, lake=lake, restricted=restricted))
    uuid = "a1b2c3d4-0000-4000-8000-000000000000"
    pv, own_ncore = ulid_run(40), ulid_run(41)
    pv_key = f"ncore/source=physicalai-av/drive_id=physicalai-av-{uuid}/run_id={pv}/sequence/"
    own_key = f"ncore/source=own/drive_id=drive-a/run_id={own_ncore}/sequence/"
    extracted = f"s3://restricted-bucket/extracted/source=own/drive_id=drive-a/run_id={ulid_run(39)}/"
    restricted[run_key("ncore", own_ncore, "run.json")] = json.dumps(
        {"stage": "ncore", "run_id": own_ncore, "inputs": [{"name": "extracted", "uri": extracted}]}
    ).encode()
    t_pv, t_own = ulid_run(42), ulid_run(43)
    for t, key in ((t_pv, pv_key), (t_own, own_key)):
        _put(
            objects,
            "transfer",
            t,
            run_json={
                "stage": "transfer",
                "run_id": t,
                "inputs": [{"name": "ncore", "uri": f"s3://gpu-bucket/{key}"}],
                "params": {"data_licence": "source data licence"},
            },
        )
    scenes = {
        "pv-ncore": f"s3://gpu-bucket/{pv_key}",
        "pv-variant": f"s3://gpu-bucket/datasets/ncore/seq-a-snow/{t_pv}/",
        "own-variant": f"s3://gpu-bucket/datasets/ncore/seq-b-snow/{t_own}/",
        "registered": "s3://gpu-bucket/datasets/ncore/seq-c/r1/",
    }
    for i, (lib, uri) in enumerate(scenes.items()):
        nurec = ulid_run(44 + i)
        _put(
            objects,
            "nurec",
            nurec,
            run_json={"stage": "nurec", "run_id": nurec, "inputs": [{"name": "dataset", "uri": uri}]},
        )
        if lib == "registered":  # the register reads its launch variables, not the runner's claim
            lake[rc.register_key(nurec)] = json.dumps(
                rc.register_record(
                    nurec,
                    stage="nurec",
                    job="nurec",
                    region="us-east-2",
                    launcher="bin/run-gpu.sh",
                    command="launch nurec",
                    backend="ec2",
                    wait_min=60,
                    params={"DATASET_S3": f"s3://gpu-bucket/{pv_key}"},
                )
            ).encode()
        rid = ulid_run(50 + i)
        _put(
            objects,
            "alpasim-batch",
            rid,
            run_json=_batch(rid, lib=lib, sha=str(i) * 64, scene=f"nurec:{nurec}"),
            runs_json=_launches({}),
        )
    listed = {s["name"]: s["confidential"] for s in json.loads(_pai("list", "--kind", "library", "--json"))["suites"]}
    assert {lib: listed[f"{lib}@3"] for lib in scenes} == {
        "pv-ncore": True,
        "pv-variant": True,
        "own-variant": False,
        "registered": True,
    }
    ev = ulid_run(55)
    lake[run_key("search-eval", ev, "result.json")] = json.dumps(
        {
            "stage": "search-eval",
            "run_id": ev,
            "index": "clips-cosmos-embed1-" + "1" * 12,
            "k": 10,
            "metrics": {},
            "eval_set": {"name": "imported", "version": "v001", "manifest_sha256": "a" * 64},
            "per_query": [
                {
                    "key": "q000",
                    "hits": [
                        f"clips/source=physicalai-av/drive_id=physicalai-av-{uuid}/window=4s/"
                        "clip=000001/camera_front.mp4"
                    ],
                    "recall_at_1": PROGRESS,
                }
            ],
        }
    ).encode()
    (suite,) = json.loads(_pai("list", "--kind", "retrieval", "--json"))["suites"]
    assert suite["confidential"] and str(PROGRESS) not in _pai("show", suite["id"], "--json")


def test_each_kind_reads_its_suite(objects):
    """A degraded Transfer sample is not scored, so it is no rejection."""

    def doc(stage, rid, inputs, params=None, models=()):
        return {
            "schema": "physical-ai/run-manifest",
            "stage": stage,
            "run_id": rid,
            "status": "SUCCEEDED",
            "inputs": inputs,
            "params": params or {},
            "models": list(models),
        }

    own, events, xfer, al, ex = (ulid_run(n) for n in range(60, 65))
    a2e = {"name": "nvidia/Alpamayo2-Edge", "revision": "f" * 40, "source": "hf"}
    rows = [{"sample_id": f"s{i}", "t0_us": 0, "min_ade_m": 1.0, "min_fde_m": 2.0} for i in range(3)]
    _put(
        objects,
        "alpamayo2edge",
        own,
        samples_jsonl=rows,
        run_json=doc(
            "alpamayo2edge",
            own,
            [{"name": "samples", "uri": "s3://gpu-bucket/datasets/alpamayo2edge/samples/set/", "sha256": "1" * 64}],
            {"samples": f"set/{'1' * 64}"},
            [a2e],
        ),
    )
    _put(
        objects,
        "alpamayo2edge",
        events,
        samples_jsonl=[{"clip_id": f"c{i}", "t0_us": 0, "min_ade_m": 1.0} for i in range(3)],
        run_json=doc(
            "alpamayo2edge",
            events,
            [{"name": "events", "uri": "https://example.com/events.json", "revision": "2" * 40}],
            models=[a2e],
        ),
    )
    _put(
        objects,
        "transfer",
        xfer,
        summary_json={
            "samples": [
                {
                    "clip_id": f"c{i}",
                    "preset": "snow",
                    "verdict": ("reject", "accept", "accept", "accept", "degraded")[i],
                }
                for i in range(5)
            ]
        },
        run_json=doc(
            "transfer",
            xfer,
            [{"name": f"clip:c{i}", "uri": f"s3://lake-bucket/clips/c{i}.mp4", "etag": "e"} for i in range(5)],
            {"quality_thresholds": "{}"},
        ),
    )
    _put(
        objects,
        "autolabel-train",
        al,
        metrics_json={"eval_frames": 40, **{s: {"per_iou": {"0.5": {"mAP": 0.5}}} for s in ("baseline", "finetuned")}},
        run_json=doc(
            "autolabel-train",
            al,
            [
                {
                    "name": "eval:c1",
                    "uri": "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/c1/",
                    "revision": "3" * 40,
                }
            ],
        ),
    )
    _put(
        objects,
        "alpamayo-export",
        ex,
        accuracy__summary_json={"n_delta": 4, "delta": {"ade_3s": {"abs_mean": 0.1}}},
        run_json=doc(
            "alpamayo-export",
            ex,
            [
                {
                    "name": "eval:c1",
                    "uri": "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles#clip=c1",
                    "revision": "4" * 40,
                }
            ],
            {"eval_settings": "{}", "seed": "1", "checkpoint_sha256": "5" * 64},
        ),
    )
    got = {
        (s["kind"], s["confidential"]): s
        for s in json.loads(_pai("list", "--json"))["suites"]
        if s["kind"] != "library"
    }
    assert sorted(got) == [
        ("autolabel", True),
        ("export", True),
        ("open-loop", False),
        ("open-loop", True),
        ("transfer", False),
    ]
    n = {
        k: [(r["subject"], r["n"]) for r in json.loads(_pai("show", s["id"], "--json"))["rows"]] for k, s in got.items()
    }
    assert n[("open-loop", False)] == [(f"nvidia/Alpamayo2-Edge@{'f' * 12}", 3)]
    assert n[("transfer", False)] == [("snow", 4)] and n[("autolabel", True)] == [("baseline", 40), ("finetuned", 40)]
    assert n[("export", True)] == [(f"checkpoint:{'5' * 12}", 4)]
    rate = json.loads(_pai("show", got[("transfer", False)]["id"], "--json"))["rows"][0]["values"]["rejected"]
    assert rate["mean"] == pytest.approx(0.25) and rate["n"] == 4


def test_two_alpamayo_2_edge_models_are_one_change_and_one_model_keeps_one_harness(objects):
    """A model's older run on another harness is listed apart."""
    old, mid, new = (ulid_run(50 + i, hours=-6 + i) for i in range(3))  # new is the newest: the reference
    for rid, model, scripts, pins in ((old, "f", "1", "1"), (mid, "f", "2", "1"), (new, "e", "3", "3")):
        # mid: a redeploy changed a script, not the model; new: the model pin moved
        rows = [{"sample_id": f"s{i}", "t0_us": 0, "min_ade_m": 1.0 + i, "min_fde_m": 2.0} for i in range(3)]
        _put(
            objects,
            "alpamayo2edge",
            rid,
            samples_jsonl=rows,
            run_json={
                "schema": "physical-ai/run-manifest",
                "stage": "alpamayo2edge",
                "run_id": rid,
                "status": "SUCCEEDED",
                "params": {"samples": f"set/{'1' * 64}"},
                "inputs": [
                    {
                        "name": "samples",
                        "uri": "s3://gpu-bucket/datasets/alpamayo2edge/samples/set/manifest.json",
                        "sha256": "1" * 64,
                    }
                ],
                "models": [{"name": "nvidia/Alpamayo2-Edge", "revision": model * 40, "source": "hf"}],
                "code": {
                    "components": [
                        {
                            "name": "alpamayo2-edge",
                            "ref": "https://github.com/NVlabs/alpamayo2-edge.git",
                            "git_sha": pins * 40,
                        }
                    ]
                },
                "harness": {"scripts_sha256": scripts * 64, "pins_sha256": pins * 64},
            },
        )
    old, mid, new = (f"alpamayo2edge/{r}" for r in (old, mid, new))
    f, e = (f"nvidia/Alpamayo2-Edge@{c * 12}" for c in "fe")

    d = json.loads(_pai("compare", mid, new, "--subject", f, "--subject", e, "--json"))
    assert (d["comparable"], d["line"]) == (True, "attributable: yes (1 change: subject)"), d
    suite = json.loads(_pai("list", "--kind", "open-loop", "--json"))["suites"][0]["id"]
    board = json.loads(_pai("show", suite, "--json"))
    assert [(r["run"], r["subject"]) for r in board["rows"]] == [(new, e), (mid, f)]
    assert [(r["run"], r["why"].split(" (")[0]) for r in board["not_comparable"]] == [(old, "harness")]


def test_judge_scores_pair_only_under_one_score_contract(objects):
    """The best candidate's scores. Another RB contract leaves the RB scores out, with a note."""
    rb_a, rb_b, rf_c = "a" * 64, "b" * 64, "c" * 64
    runs = [ulid_run(40 + i, hours=-5 + i) for i in range(4)]
    for rid, contracts in zip(runs, ({"rb": rb_a, "rf": rf_c}, {"rb": rb_a, "rf": rf_c}, {"rb": rb_b, "rf": rf_c}, {})):
        rows = [{"sample_id": f"s{i}", "t0_us": 0, "min_ade_m": 1.0, "min_fde_m": 2.0} for i in range(3)]
        judged = [
            {
                "sample_id": f"s{i}",
                "t0_us": 0,
                "best": 1,
                "rb": [0.9, 0.1 * (i + 1)],
                "rf": [None, {"overall": 0.5, "action": 0.4, "component": 0.6, "subscores": {"action_safe": 0.7}}],
            }
            for i in range(3)
        ]
        _put(
            objects,
            "alpamayo2edge",
            rid,
            samples_jsonl=rows,
            judge_jsonl=judged,
            run_json={
                "schema": "physical-ai/run-manifest",
                "stage": "alpamayo2edge",
                "run_id": rid,
                "status": "SUCCEEDED",
                "params": {"samples": f"set/{'1' * 64}", **{f"judge_{k}_contract": v for k, v in contracts.items()}},
                "inputs": [
                    {
                        "name": "samples",
                        "uri": "s3://gpu-bucket/datasets/alpamayo2edge/samples/set/manifest.json",
                        "sha256": "1" * 64,
                    }
                ],
                "models": [{"name": "nvidia/Alpamayo2-Edge", "revision": "f" * 40, "source": "hf"}],
            },
        )
    one, same, other, none = (f"alpamayo2edge/{r}" for r in runs)

    d = json.loads(_pai("compare", one, same, "--json"))
    by = {m["metric"]: m for m in d["metrics"]}
    assert by[f"judge_rb_alignment@{rb_a[:12]}"]["pairs"] == 3 and by[f"judge_rf_overall@{rf_c[:12]}"]["pairs"] == 3
    assert by[f"judge_rb_alignment@{rb_a[:12]}"]["mean_a"] == pytest.approx(0.2)  # the best candidate's, not 0.9
    d = json.loads(
        _pai("compare", one, other, "--json", "--metric", "judge_rb_alignment", "--metric", "judge_rf_action_safe")
    )
    assert [m["metric"] for m in d["metrics"]] == [f"judge_rf_action_safe@{rf_c[:12]}"]
    assert f"judge RB scores not compared: the score contracts differ ({rb_a[:12]}, {rb_b[:12]})" in d["notes"]
    d = json.loads(_pai("compare", one, none, "--json"))
    assert not any(m["metric"].startswith("judge_") for m in d["metrics"])
    assert any("judge scores left out" in n for n in d["notes"])


def test_a_head_to_head_answers_first_and_the_board_marks_the_best_mean(objects):
    """No mark on a tie. On PhysicalAI-AV data the summary has no leaning."""
    d = json.loads(_pai("compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}", "--json"))
    s = d["summary"]
    assert (d["newer"], s["pairs"], s["items"]) == ("b", 12, "rollouts")
    assert s["unclear"] == ["Collision at fault", "Progress"] and not (s["better"] or s["worse"] or s["too_few"])
    assert s["line"] == "No clear difference on Collision at fault and Progress."
    assert d["a"]["started"] < d["b"]["started"] and d["a"]["started"].endswith(" UTC")
    assert "verdict: No clear difference on Collision at fault and Progress." in _pai(
        "compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}"
    )

    core = _suite()["id"]
    rows = {r["subject"]: r["values"] for r in json.loads(_pai("show", core, "--json"))["rows"]}
    assert rows[TRAINED]["collision_at_fault"].get("best") and not rows["alpamayo1_5"]["collision_at_fault"].get("best")
    assert not any(v["progress"].get("best") for v in rows.values())  # every row has the same progress: no mark

    nv = json.loads(_pai("compare", f"alpasim-batch/{NV1}", f"alpasim-batch/{NV2}", "--json"))
    assert (
        nv["confidential"]
        and nv["summary"]["line"]
        and not {"lean", "leans_better", "leans_worse"} & set(nv["summary"])
    )


def test_a_board_ranks_event_rates_by_their_wilson_bound_and_marks_too_few_as_indicative(objects):
    """Best goes by the bound on the worse side (13 of 100 above 0 of 5). Under 30 rollouts or 10 scenarios is
    indicative."""
    rid = ulid_run(79, hours=-1)

    def runs(driver: str, scenarios: int, hits: int) -> list[dict]:
        return [
            {
                "scenario": f"s{i}",
                "driver": driver,
                "repeat": 1,
                "status": "OK",
                "record": {},
                "per_rollout": [
                    {"error": False, "metrics": {"collision_at_fault": float(i * 5 + k < hits), "progress": PROGRESS}}
                    for k in range(5)
                ],
            }
            for i in range(scenarios)
        ]

    _put(
        objects,
        "alpasim-batch",
        rid,
        run_json=_batch(rid, lib="rank", sha="9" * 64),
        runs_json=runs("few", 1, 0) + runs("many", 20, 13),
        gates_json={"status": "PASS"},
    )
    board = json.loads(_pai("show", "rank@3", "--json"))
    rows = {r["subject"]: r for r in board["rows"]}
    few, many = (rows[s]["values"]["collision_at_fault"] for s in ("few", "many"))
    assert (few["k"], few["n"], few["interval"], few["indicative"], few["scenarios"]) == (0, 5, "wilson", True, 1)
    assert (many["k"], many["n"], many["mean"]) == (13, 100, 0.13) and "indicative" not in many
    assert (many["lower95"], many["upper95"]) == pytest.approx(lib_bench.P.wilson(13, 100)[1:])
    assert many.get("best") and not few.get("best")  # by the upper bound, not the rate
    assert (rows["few"]["scenarios"], rows["few"]["indicative"]) == (1, True)
    assert rows["many"]["scenarios"] == 20 and "indicative" not in rows["many"]
    text = _pai("show", "rank@3")
    assert "  5 (1 scenario, indicative)  " in text and "(13 of 100) best" in text
    d = json.loads(_pai("compare", f"alpasim-batch/{rid}", "--subject", "few", "--subject", "many", "--json"))
    col = next(m for m in d["metrics"] if m["metric"] == "collision_at_fault")
    assert (col["rate"]["k"], col["rate"]["n"], col["indicative"]) == ({"baseline": 0, "candidate": 5}, 5, True)
    assert col["rate"]["wilson"]["candidate"] == list(lib_bench.P.wilson(5, 5)[1:])


def test_a_board_counts_collision_measures_only_on_rollouts_with_other_road_users(objects):
    """A rollout without one (actors_seen false) is no collision pass: NO_ACTORS, with no best mark."""
    runs = _launches({"alpamayo1_5": {("s1", 0)}}, ("alpamayo1_5", TRAINED))
    for r in runs:
        for x in r["per_rollout"] if r["driver"] == TRAINED else ():
            x["actors_seen"] = False
    _put(objects, "alpasim-batch", B2, runs_json=runs)
    core = _suite()["id"]
    board = json.loads(_pai("show", core, "--json"))
    rows = {r["subject"]: r["values"] for r in board["rows"]}
    assert not any("time aggregations" in n for n in board["notes"]), "no launch broke the metric contract"
    assert rows[TRAINED]["collision_at_fault"] == {
        "n": 0,
        "mean": None,
        "lower95": None,
        "upper95": None,
        "state": "NO_ACTORS",
    }
    assert rows[TRAINED]["progress"]["n"] == 12 and not rows["alpamayo1_5"]["collision_at_fault"].get("best")
    assert "NO_ACTORS" in _pai("show", core)
    words = ("compare", f"alpasim-batch/{B2}", "--subject", "alpamayo1_5", "--subject", TRAINED)
    d = json.loads(_pai(*words, "--json"))
    assert [(e["side"], e["state"], e["rollouts"], e["of"]) for e in d["evidence"]] == [("b", "NO_ACTORS", 12, 12)]
    assert {m["metric"]: m["pairs"] for m in d["metrics"]} == {"collision_at_fault": 0, "progress": 12}
    assert "evidence: B 12 of 12 rollouts NO_ACTORS: no other road user" in _pai(*words)


def test_the_scenes_view_puts_the_worst_scenario_first_and_counts_only_rollouts_with_evidence(objects):
    """By the Wilson lower bound of the failing rollouts, NO_ACTORS last."""
    old, new = ulid_run(76, hours=-2), ulid_run(77, hours=-1)
    gate = {"driver": "a", "metric": "progress", "stat": "mean", "mark": "required", "limit": {"min": 0.5}}
    _put(
        objects,
        "alpasim-batch",
        old,
        run_json=_batch(old, lib="scn", sha="8" * 64),
        runs_json=[
            _scene_launch(0, "s0", [0] * 4, [0.2, 0.3, 0.9, 0.9]),
            _scene_launch(1, "s1", [1, 0, 0, 0]),
            _scene_launch(2, "s2", [1] * 4),
            _scene_launch(3, "s3", [0] * 4, actors_seen=False),
        ],
        gates_json={"status": "FAIL", "checks": [{**gate, "scenario": "s0"}, {**gate, "scenario": "s1"}]},
    )
    _put(
        objects,
        "alpasim-batch",
        new,
        run_json=_batch(new, lib="scn", sha="8" * 64),
        runs_json=[_scene_launch(10, "s2", [0] * 4)],
    )
    d = json.loads(_pai("show", "scn@3", "--scenes", "--json"))
    assert (d["order"], d["runs"], d["subjects"]) == (
        "worst first",
        [f"alpasim-batch/{new}", f"alpasim-batch/{old}"],
        ["a"],
    )
    assert [r["scenario"] for r in d["rows"]] == ["s2", "s0", "s1", "s3"]
    s2, s0, s1, s3 = (r["subjects"]["a"] for r in d["rows"])
    col = s2["measures"]["collision_at_fault"]
    assert (col["k"], col["n"], col["interval"], col["indicative"], s2["n"]) == (4, 8, "wilson", True, 8)
    assert d["rows"][0]["worst"] == {
        "subject": "a",
        "measure": "collision_at_fault",
        "lower95": pytest.approx(lib_bench.P.wilson(4, 8)[1]),
    }
    assert [x["run"] for x in s2["launches"]] == [f"alpasim/{ulid_run(122)}", f"alpasim/{ulid_run(130)}"]
    assert [x["video"] for x in s2["failing"]][0] == run_key("alpasim", ulid_run(122), "videos/clip-s2/r0/")
    assert s2["failing"][0]["fails"] == ["collision_at_fault"] and len(s2["failing"]) == 4
    assert [(g["metric"], g["limit"], g["k"], g["n"]) for g in s0["gates"]] == [("progress", {"min": 0.5}, 2, 4)]
    assert (s1["measures"]["collision_at_fault"]["k"], s1["gates"][0]["k"]) == (1, 0)
    assert (s3["measures"]["collision_at_fault"], s3["left_out"], d["rows"][3]["worst"]) == (
        {"n": 0, "state": "NO_ACTORS"},
        {"NO_ACTORS": 4},
        None,
    )
    (rain,) = d["odd"]  # s1 and s3 carry weather=rain; s3's collisions have no evidence
    a = rain["subjects"]["a"]
    assert (rain["odd"], rain["scenarios"], a["n"], a["scenarios"]) == ("weather=rain", 2, 8, 2)
    assert (a["values"]["collision_at_fault"]["k"], a["values"]["collision_at_fault"]["n"]) == (1, 4)
    assert a["values"]["progress"]["mean"] == pytest.approx(0.9)
    text = _pai("show", "scn@3", "--scenes")
    assert (
        "(4 of 8, indicative)" in text and "progress mean gate min 0.5 " in text and "(left out: 4 NO_ACTORS)" in text
    )
    assert text.index("\n  s2") < text.index("\n  s0") < text.index("\n  s1") < text.index("\n  s3")


def test_the_scenes_view_counts_a_reused_launch_once_and_names_no_worst_cell_without_a_failing_rollout(objects):
    """A reused launch counts under the batch that ran it."""
    old, new = ulid_run(78, hours=-2), ulid_run(79, hours=-1)
    runs = [_scene_launch(0, "s0", [1, 1, 0, 0]), _scene_launch(1, "s1", [0] * 4)]
    _put(objects, "alpasim-batch", old, run_json=_batch(old, lib="scr", sha="9" * 64), runs_json=runs)
    doc = _batch(new, lib="scr", sha="9" * 64)
    doc["params"]["reused_from"] = old
    _put(objects, "alpasim-batch", new, run_json=doc, runs_json=[{**r, "reused_from": old} for r in runs])
    d = json.loads(_pai("show", "scr@3", "--scenes", "--json"))
    assert (len(d["runs"]), d["not_comparable"]) == (2, [])
    s0, s1 = d["rows"]
    col = s0["subjects"]["a"]["measures"]["collision_at_fault"]
    assert (s0["scenario"], col["k"], col["n"], s0["subjects"]["a"]["n"]) == ("s0", 2, 4, 4)
    assert [x["batch"] for x in s0["subjects"]["a"]["failing"]] == [f"alpasim-batch/{old}"] * 2
    assert (s1["scenario"], s1["worst"], s1["subjects"]["a"]["measures"]["collision_at_fault"]["k"]) == ("s1", None, 0)


def test_the_scenes_view_of_a_suite_on_physicalai_av_data_prints_no_value(objects):
    """R-CONF: by scenario ID, because worst first would rank by the values."""
    _put(
        objects,
        "alpasim-batch",
        NV2,
        gates_json={
            "status": "PASS",
            "checks": [
                {
                    "scenario": "s0",
                    "driver": "alpamayo1_5",
                    "metric": "progress",
                    "stat": "mean",
                    "mark": "required",
                    "limit": {"min": 0.6173},
                }
            ],
        },
    )
    outs = [_pai("show", "nv@3", "--scenes", "--json"), _pai("show", "nv@3", "--scenes")]
    for out in outs:
        assert str(PROGRESS) not in out and "0.6173" not in out and '"mean":' not in out and '"k"' not in out, out
        assert not any(w in out for w in ('"worst"', '"failing"', '"limit"', '"lower95"', " of 4")), out
    d = json.loads(outs[0])
    assert d["confidential"] and d["order"] == "scenario"
    assert [r["scenario"] for r in d["rows"]] == [f"s{i}" for i in range(6)]  # s1 had the collision
    s0 = d["rows"][0]["subjects"]["alpamayo1_5"]
    assert s0["n"] == 4 and s0["measures"]["collision_at_fault"] == {"n": 4, "interval": "wilson", "indicative": True}
    assert s0["gates"] == [
        {"metric": "progress", "stat": "mean", "mark": "required", "n": 4, "interval": "wilson", "indicative": True}
    ]
    assert [(o["odd"], o["scenarios"], o["subjects"]["alpamayo1_5"]) for o in d["odd"]] == [
        ("weather=rain", 3, {"n": 12, "scenarios": 3, "indicative": True})
    ]
    assert "by scenario ID" in outs[1] and "collision_at_fault n 4 (indicative)" in outs[1]
    assert f"#/run/gpu/alpasim-batch/{NV2}" in d["ui"] and f"#/run/gpu/alpasim-batch/{NV2}" in outs[1]


def test_the_own_measures_pair_apart_in_the_head_to_head_and_the_batch_page_and_hide_on_nvidia_scenes(objects):
    """runs.json own pairs by rollout, never among AlpaSim's metrics. On NVIDIA scenes the counts stay and every
    value goes (R-CONF)."""
    comfort = 0.6173  # a made-up value that the confidential reads must never print

    def with_own(runs: list[dict], d: float) -> list[dict]:
        side = lambda v: {"n": 30, "seconds": 3.0, "acc_lon_rms_mps2": v, "jerk_lon_rms_mps3": None}
        for r in runs:
            for x in r["per_rollout"]:
                x["own"] = {"driver": side(d), "log": side(comfort), "controller": None}
        return runs

    _put(objects, "alpasim-batch", B2, runs_json=with_own(_launches({}), comfort + 0.5))
    _put(objects, "alpasim-batch", B1, runs_json=with_own(_launches({}), comfort + 0.2))
    d = json.loads(_pai("compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}", "--json"))
    (own,) = d["own"]
    assert (own["measure"], own["pairs"]) == ("acc_lon_rms_mps2", 12) and "not AlpaSim's" in own["words"]
    assert (own["mean_a"], own["mean_b"], own["delta"]["mean"]) == (
        pytest.approx(0.2),
        pytest.approx(0.5),
        pytest.approx(0.3),
    )
    assert "acc_lon_rms_mps2" not in {m["metric"] for m in d["metrics"]}
    assert "own acc_lon_rms_mps2 (not AlpaSim's; advisory, lower is smoother): 12 pairs  A 0.2  B 0.5" in _pai(
        "compare", f"alpasim-batch/{B1}", f"alpasim-batch/{B2}"
    )
    r = CliRunner().invoke(cli.root, ["runs", "show", f"alpasim-batch/{B2}", "--own", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    page = json.loads(r.stdout)
    assert page["run"] == f"alpasim-batch/{B2}" and page["confidential"] is False
    (row,) = page["rows"]
    assert (row["driver"], row["measure"], row["scenarios"], row["rollouts"]) == (
        "alpamayo1_5",
        "acc_lon_rms_mps2",
        6,
        12,
    )
    assert row["values"]["log_mean"] == pytest.approx(comfort) and row["values"]["delta_mean"] == pytest.approx(0.5)
    # NVIDIA scenes: the counts stay, no value
    for rid, d_ in ((NV1, 0.1), (NV2, 0.3)):
        _put(objects, "alpasim-batch", rid, runs_json=with_own(_launches({}), comfort + d_))
    outs = [
        _pai("compare", f"alpasim-batch/{NV1}", f"alpasim-batch/{NV2}", "--json"),
        _pai("compare", f"alpasim-batch/{NV1}", f"alpasim-batch/{NV2}"),
    ]
    r = CliRunner().invoke(cli.root, ["runs", "show", f"alpasim-batch/{NV2}", "--own", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    for out in (*outs, r.stdout):
        assert str(comfort)[:5] not in out and '"mean' not in out and '"values"' not in out, out
    assert json.loads(outs[0])["own"][0]["pairs"] == 12 and json.loads(r.stdout)["rows"][0]["rollouts"] == 12
    assert (
        CliRunner().invoke(cli.root, ["runs", "show", f"alpasim/{B2}", "--own", "--region", "us-east-2"]).exit_code == 2
    )


def test_a_board_row_has_the_time_and_instance_hours_of_its_subject_s_launches(objects):
    """A time is no result value, so a confidential board keeps it."""

    def timed(r: dict, i: int, market="spot", minutes=30) -> dict:
        return {
            **r,
            "run_id": ulid_run(100 + i),
            "time": {
                "started": f"2026-10-30T08:0{i}:00Z",
                "finished": f"2026-10-30T08:{minutes + i:02d}:00Z",
                "duration_s": minutes * 60,
                "instance_type": "g6e.12xlarge",
                "market": market,
                "gpus": 4,
                "attempt": 1,
            },
        }

    runs = _launches({}, ("alpamayo1_5", TRAINED))
    runs = [timed(r, i) if r["driver"] == "alpamayo1_5" else r for i, r in enumerate(runs)]
    runs += [
        timed({"scenario": "s0", "driver": "alpamayo1_5", "repeat": 2, "status": "FAIL"}, 6, "on-demand", 10),
        {
            "scenario": "s1",
            "driver": "alpamayo1_5",
            "repeat": 2,
            "status": "OK",
            "record": {},
            "per_rollout": [],
            "run_id": ulid_run(107),
            "reused_from": B1,
        },
    ]
    _put(objects, "alpasim-batch", B2, runs_json=runs)
    core = _suite()["id"]
    rows = {r["subject"]: r for r in json.loads(_pai("show", core, "--json"))["rows"]}
    t = rows["alpamayo1_5"]["time"]
    assert t["instance_h"] == [
        {"type": "g6e.12xlarge", "market": "spot", "hours": 3.0, "runs": 6},
        {"type": "g6e.12xlarge", "market": "on-demand", "hours": 0.167, "runs": 1},
    ]
    assert (t["gpu_h"], t["runs"], t["reused"], t["wall_s"]) == (12.667, 7, 1, 35 * 60)
    assert rows[TRAINED]["time"]["runs"] == 0
    assert (
        "time: wall 35 min, 3.17 instance-h (g6e.12xlarge spot 3.00, g6e.12xlarge on-demand 0.17), 12.67 GPU-h, "
        "7 launches, 1 reused"
    ) in _pai("show", core)
    _put(objects, "alpasim-batch", NV2, runs_json=[timed(r, i) for i, r in enumerate(_launches({}))])
    nv = _suite("nv@3")["id"]
    board = json.loads(_pai("show", nv, "--json"))
    assert board["confidential"] and board["rows"][0]["time"]["instance_h"][0]["hours"] == 3.0


def test_a_reconstruction_suite_pairs_validation_frames_and_is_confidential_on_physicalai_av(objects):
    """Two NuRec commits on one sequence are one change. A PhysicalAI-AV clip prints no PSNR, SSIM or LPIPS value."""
    psnr = 23.4567  # a made-up value that the confidential reads must never print
    ecr = "123456789012.dkr.ecr.us-west-2.amazonaws.com/pai-auto/cache/nurec-run"

    def rec(rid, digest, pins, inputs):  # a deploy of another NuRec pin moves the harness
        return {
            "schema": "physical-ai/run-manifest",
            "stage": "nurec",
            "run_id": rid,
            "status": "SUCCEEDED",
            "inputs": inputs,
            "harness": {"pins_sha256": pins * 64, "scripts_sha256": "1" * 64},
            "request": {"params": {"CAMERAS": "cam_a", "LIDAR": "none"}},
            "params": {
                "recon_quality": "measured",
                "cameras": "cam_a",
                "lidar": "none",
                "epochs": "default",
                "nre_config": "configs/apps/x.yaml",
                "instant_nurec": "0",
            },
            "containers": [{"ref": f"{ecr}:{digest * 12}", "repo_digests": [f"{ecr}@sha256:{digest * 64}"]}],
        }

    def quality(base):
        return {
            "v": 1,
            "per_frame": [
                {"camera": "cam_a", "t_us": 1000 * i, "psnr_db": base + i / 8, "ssim": 0.8, "lpips": 0.2}
                for i in range(12)
            ],
        }

    own = [{"name": "dataset", "uri": "s3://gpu-bucket/datasets/ncore/drive-a/seq-1/", "sha256": "2" * 64}]
    uuid = "a1b2c3d4-0000-0000-0000-000000000000"
    clip = [
        {
            "name": f"clip:{uuid}",
            "revision": "3" * 40,
            "uri": f"hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/{uuid}/",
        }
    ]
    a, b, pv = ulid_run(30), ulid_run(31), ulid_run(32)
    _put(objects, "nurec", a, run_json=rec(a, "a", "4", own), quality_json=quality(psnr))
    _put(objects, "nurec", b, run_json=rec(b, "b", "5", own), quality_json=quality(psnr + 1))
    _put(objects, "nurec", pv, run_json=rec(pv, "a", "4", clip), quality_json=quality(psnr))
    suites = json.loads(_pai("list", "--kind", "reconstruction", "--json"))["suites"]
    assert sorted((s["runs"], s["confidential"]) for s in suites) == [(1, True), (2, False)]
    na, nb = (f"nurec-run:{c * 12}@{c * 12}" for c in "ab")
    d = json.loads(_pai("compare", f"nurec/{a}", f"nurec/{b}", "--subject", na, "--subject", nb, "--json"))
    assert (d["comparable"], d["line"]) == (True, "attributable: yes (1 change: subject)"), d
    m = {x["metric"]: x for x in d["metrics"]}
    assert (m["psnr_db"]["pairs"], m["psnr_db"]["state"]) == (12, "BETTER")
    assert m["psnr_db"]["delta"]["mean"] == pytest.approx(1.0)
    secret = next(s for s in suites if s["confidential"])["id"]
    outs = [_pai("show", secret), _pai("show", secret, "--json")]
    for out in outs:
        assert str(psnr)[:6] not in out and '"mean' not in out, out
    board = json.loads(outs[1])
    assert "confidential (PhysicalAI-AV)" in outs[0] and board["confidential"]
    assert [(r["subject"], r["n"], "values" in r) for r in board["rows"]] == [(na, 12, False)]  # redact() dropped them


def test_a_preset_file_is_a_transfer_subject_of_its_own_by_its_sha256():
    """One name with other bytes is two subjects. runs diff takes PRESET_FILES as the subject too, not as a change."""
    snow = "c" * 64

    def subjects(sha):
        doc = {
            "params": {
                "preset_source": "real2real_snow=deployed,mine=preset-file",
                "preset_sha256": f"real2real_snow={snow},mine={sha}",
            }
        }
        samples = [{"clip_id": "c1", "preset": p, "verdict": "accept"} for p in ("real2real_snow", "mine")]
        return sorted(lib_bench._transfer(doc, {"summary.json": {"samples": samples}})[0])

    assert [subjects("a" * 64), subjects("b" * 64)] == [
        [f"mine@{'a' * 12}", "real2real_snow"],
        [f"mine@{'b' * 12}", "real2real_snow"],
    ]
    assert {"request.PRESET", "request.PRESET_FILES"} <= lib_bench.SUBJECT_AXIS["transfer"]
