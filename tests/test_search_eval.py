"""Retrieval evaluation of the Stage 4 search (bin/search_eval.py), the index names of a contract and the bench's
retrieval kind. Offline, with made-up queries, clips and values."""

import json
import math
import re
import time

import pytest
from click.testing import CliRunner
from test_run_catalog import FakeStore, rc

from aws_fakes import FakeAws, run_key, ulid_run
from helpers import ROOT, load_module
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.lib import search as lib
from stacks import layout as L
from stacks import pins

LAKE = "lake-bucket"
ARN = "arn:aws:bedrock-agentcore:us-east-2:123456789012:runtime/pai_auto_clip_search-abc"
CLIPS = [L.clip_file("own", f"drv{d}", n, "front") for d in (1, 2) for n in (1, 2, 3)]
# The live index of the checkout's pins: the launcher accepts its labels
LIVE = load_module("index_version_live", ROOT / "containers/search/index_version.py").index_name(
    pins.EMBED_MODEL_ID, pins.HF_MODELS[pins.EMBED_MODEL_ID]
)
# Indexes of other contracts than LIVE's
I1, I2 = "clips-cosmos-embed1-" + "1" * 12, "clips-cosmos-embed1-" + "2" * 12


@pytest.fixture
def mod(monkeypatch):
    m = load_module("search_eval_launcher", ROOT / "bin/search_eval.py")
    m.RC, m.L = rc, rc.L  # so that the errors and the store's exceptions match
    deployed = {("datalake", "bucket"): LAKE, ("search-runtime", "runtime-arn"): ARN}
    monkeypatch.setattr(m, "contract", lambda component, key, region, find=False: deployed.get((component, key)))
    m.deployed = deployed
    m.indexes = {LIVE, f"{LIVE}-b"}  # the indexes that a search embed built
    monkeypatch.setattr(m, "built", lambda lake, region, index: index in m.indexes)
    return m


def _search(store, n: int, query, keys, **kw) -> str:
    """A search's folder with its result.json (the shape of containers/search/query.py)."""
    rid = L.new_run_id(ms=int(time.time() * 1000) - n * 1000, rnd=n)
    hits = [{"id": k, "clip_s3": f"s3://{LAKE}/{k}", "score": 0.9 - i / 10} for i, k in enumerate(keys)]
    store.objects[L.run_prefix("search-query", rid) + "result.json"] = (
        json.dumps(
            {
                "query": query,
                "k": 10,
                "mode": "hybrid",
                "filter": "",
                "index": "clips-cosmos-embed1-" + "0" * 12,
                "hits": hits,
                **kw,
            }
        ).encode(),
        '"r"',
        None,
    )
    return rid


def _eval_result(objs, rid, index, per, name="own-failures", **extra):
    objs[run_key("search-eval", rid, "result.json")] = json.dumps(
        {
            "stage": "search-eval",
            "run_id": rid,
            "index": index,
            "k": 10,
            "relevance": "class",
            "eval_set": {"name": name, "version": "v001", "manifest_sha256": "a" * 64},
            "per_query": per,
            "metrics": {},
            **extra,
        }
    ).encode()


def _bench(*words):
    r = CliRunner().invoke(cli.root, ["flywheel", "bench", *words, "--region", "us-east-2", "--json"])
    assert r.exit_code == 0, r.output
    return json.loads(r.output)


def test_judged_hits_are_a_dataset_version_and_an_eval_scores_an_index_with_the_cds_metrics(mod, capsys, monkeypatch):
    """COMPLETE is written last. The plans write and call nothing."""
    store = FakeStore(server_time=time.time())
    rain, night = _search(store, 1, "rain at night", CLIPS[:4]), _search(store, 2, "a cyclist", CLIPS[2:6])
    env = {
        "NAME": "own-failures",
        "RELEVANT": f"{rain}:2,3 {night}:1",
        "NOT_RELEVANT": f"{rain}:1",
        "REGION": "us-east-2",
    }
    factory = lambda bucket, region: store  # noqa: E731
    before = dict(store.objects)
    assert mod.main(["set"], {**env, "DRY_RUN": "1"}, factory) == 0 and store.objects == before
    assert mod.main(["set"], env, factory) == 0
    folder = L.eval_set_prefix("own-failures", 1)
    assert [k for k in store.puts if k.startswith(folder)] == [
        folder + f for f in ("version.json", "manifest.jsonl", "COMPLETE")
    ]
    rows = [json.loads(x) for x in store.objects[folder + "manifest.jsonl"][0].splitlines()]
    assert [(r["query"], r["relevant"], r["not_relevant"]) for r in rows] == [
        ("rain at night", CLIPS[1:3], CLIPS[:1]),
        ("a cyclist", CLIPS[2:3], []),
    ]
    assert rows[0]["drive_ids"] == ["drv1"] and store.objects[folder + "COMPLETE"][2] == {L.PII_TAG: "none"}
    # refused, nothing written
    saved = _search(store, 3, None, CLIPS[:2], set="picked")
    n = len(store.objects)
    for bad in (
        {"RELEVANT": f"{saved}:1"},
        {"RELEVANT": f"{rain}:5"},
        {"NOT_RELEVANT": f"{rain}:2"},
        {"RELEVANT": f"{night}:1", "NOT_RELEVANT": f"{rain}:1"},
        {"NAME": "Own failures"},
    ):
        assert mod.main(["set"], {**env, **bad}, factory) == 2
    assert len(store.objects) == n

    calls = []

    def runtime(arn, region, req):
        calls.append(req)
        top = [CLIPS[0], CLIPS[1], CLIPS[4]] if req.get("query") == "rain at night" else [CLIPS[5]]
        return {"index": req.get("index") or I1, "hits": [{"id": k} for k in top]}

    run = {"EVAL_SET": "own-failures@v001", "REGION": "us-east-2"}
    n = len(store.objects)
    assert mod.main(["run"], {**run, "DRY_RUN": "1"}, factory, runtime) == 0 and calls == [] and len(store.objects) == n
    assert mod.main(["run"], run, factory, runtime) == 0
    rid = capsys.readouterr().out.split("RUN_ID=", 1)[1].split()[0]
    doc = json.loads(store.objects[L.run_prefix("search-eval", rid) + "result.json"][0])
    assert [c["k"] for c in calls] == [10, 10] and "index" not in calls[0]
    # CDS's Recall@K is the share of queries with a relevant clip in the top K, and its NDCG takes the first relevant
    # rank against the ideal ranking
    m, (q0, q1) = doc["metrics"], doc["per_query"]
    assert (m["total_queries"], m["recall_at_1"], m["recall_at_k"], m["mrr"]) == (2, 0.0, 0.5, 0.25)
    assert q0["found_rank"] == 2 and q0["unjudged"] == 1 and q1["found_rank"] is None and q1["unjudged"] == 1
    assert math.isclose(q0["ndcg"], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert doc["eval_set"]["version"] == "v001" and doc["relevance"] == "class" and doc["index"].endswith("1" * 12)
    assert doc["metrics_code_sha256"] == mod.METRICS_CODE_SHA256 and len(doc["metrics_code_sha256"]) == 64
    assert json.loads(store.objects[L.status_key("search-eval", rid)][0])["status"] == "succeeded"
    # a labelled index goes to the runtime
    assert mod.main(["run"], {**run, "INDEX": f"{LIVE}-b"}, factory, runtime) == 0
    assert calls[-1]["index"] == f"{LIVE}-b"
    # an index that no search embed built would score 0: refused before a run ID
    mod.indexes.discard(f"{LIVE}-b")
    n, objs = len(calls), len(store.objects)
    for dry in ({"DRY_RUN": "1"}, {}):
        assert mod.main(["run"], {**run, "INDEX": f"{LIVE}-b", **dry}, factory, runtime) == 2
    assert "search embed --index-version b" in capsys.readouterr().err
    assert (len(calls), len(store.objects)) == (n, objs)
    mod.indexes.add(f"{LIVE}-b")
    # another contract's index: refused before any query
    n = len(calls)
    assert mod.main(["run"], {**run, "INDEX": I1 + "-b"}, factory, runtime) == 2
    assert len(calls) == n
    capsys.readouterr()
    assert (
        mod.main(
            ["run"],
            {**run, "INDEX": f"{LIVE}-b"},
            factory,
            lambda arn, region, req: {"index": I1, "hits": []},
        )
        == 1
    )
    failed = re.search(
        r"the run search-eval/(\S+) failed: \S+ runs show search-eval/\1", capsys.readouterr().err
    ).group(1)
    lake = {k: v[0] for k, v in store.objects.items()}
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(lake=lake))
    for ref, status in ((rid, "SUCCEEDED"), (failed, "FAILED")):
        r = CliRunner().invoke(cli.root, ["runs", "show", f"search-eval/{ref}", "--region", "us-east-2"])
        assert r.exit_code == 0 and json.loads(r.output)["status"] == status, r.output
        assert ("result" in json.loads(r.output)) is (ref == rid)
    mod.deployed.pop(("search-runtime", "runtime-arn"))
    assert mod.main(["run"], {**run, "DRY_RUN": "1"}, factory, runtime) == 2


def test_a_search_by_example_is_a_row_that_the_eval_sends_as_an_example(mod, capsys):
    store = FakeStore(server_time=time.time())
    ex = _search(store, 1, None, CLIPS[3:6], example=CLIPS[0], same_drive=True, mode="vector")
    factory = lambda bucket, region: store  # noqa: E731
    assert mod.main(["set"], {"NAME": "own-like", "RELEVANT": f"{ex}:2", "REGION": "us-east-2"}, factory) == 0
    (row,) = [json.loads(x) for x in store.objects[L.eval_set_prefix("own-like", 1) + "manifest.jsonl"][0].splitlines()]
    assert (row["query"], row["example"], row["same_drive"], row["mode"], row["relevant"]) == (
        "",
        CLIPS[0],
        True,
        "vector",
        [CLIPS[4]],
    )
    sent = []
    runtime = lambda arn, region, req: sent.append(req) or {"index": LIVE, "hits": [{"id": CLIPS[4]}]}  # noqa: E731
    assert mod.main(["run"], {"EVAL_SET": "own-like", "REGION": "us-east-2"}, factory, runtime) == 0
    assert sent == [{"example": CLIPS[0], "same_drive": True, "k": 10, "mode": "vector", "filter": ""}]
    rid = capsys.readouterr().out.split("RUN_ID=", 1)[1].split()[0]
    doc = json.loads(store.objects[L.run_prefix("search-eval", rid) + "result.json"][0])
    assert doc["metrics"]["recall_at_1"] == 1.0 and doc["per_query"][0]["example"] == CLIPS[0]


def test_an_eval_opens_the_version_that_its_reference_names_and_never_a_revoked_one(mod, capsys):
    """DATASET_REF= pins the manifest's sha256. By name, the eval takes the newest version that is not REVOKED."""
    store = FakeStore(server_time=time.time())
    rid = _search(store, 1, "a cyclist", CLIPS[:2])
    factory = lambda bucket, region: store  # noqa: E731
    refs = []
    for _ in (1, 2):
        assert mod.main(["set"], {"NAME": "own", "RELEVANT": f"{rid}:1", "REGION": "us-east-2"}, factory) == 0
        refs.append(capsys.readouterr().out.split("DATASET_REF=", 1)[1].split()[0])
    sha = json.loads(store.objects[L.eval_set_prefix("own", 2) + "version.json"][0])["manifest_sha256"]
    assert refs[1] == f"retrieval-eval/own@v002#sha256:{sha}" and lib.EVAL_REF.fullmatch(refs[1])
    plan = {"REGION": "us-east-2", "DRY_RUN": "1"}
    assert mod.main(["run"], {**plan, "EVAL_SET": refs[1]}, factory, None) == 0
    assert mod.main(["run"], {**plan, "EVAL_SET": refs[1][:-12] + "0" * 12}, factory, None) == 2
    assert "is not the one that the reference recorded" in capsys.readouterr().err
    store.objects[L.eval_set_prefix("own", 2) + "REVOKED"] = (b"\n", '"r"', None)
    assert mod.main(["run"], {**plan, "EVAL_SET": "own@v002"}, factory, None) == 2
    assert "revoked" in capsys.readouterr().err
    assert mod.main(["run"], {**plan, "EVAL_SET": "own"}, factory, None) == 0
    assert "eval set own@v001:" in capsys.readouterr().out


def test_an_eval_on_imported_physicalai_av_clips_prints_counts_only(mod, capsys, monkeypatch):
    """R-CONF: result.json says confidential, and `runs show` prints it without its scores."""
    store = FakeStore(server_time=time.time())
    pv = [
        L.clip_file("physicalai-av", "physicalai-av-a1b2c3d4-0000-4000-8000-000000000000", n, "front") for n in (1, 2)
    ]
    rid = _search(store, 1, "a cyclist", [CLIPS[0], *pv])
    factory = lambda bucket, region: store  # noqa: E731
    assert mod.main(["set"], {"NAME": "imported", "RELEVANT": f"{rid}:2", "REGION": "us-east-2"}, factory) == 0
    runtime = lambda arn, region, req: {"index": LIVE, "hits": [{"id": CLIPS[0]}, {"id": pv[0]}]}  # noqa: E731
    assert mod.main(["run"], {"EVAL_SET": "imported", "REGION": "us-east-2"}, factory, runtime) == 0
    out = capsys.readouterr().out
    ev = out.split("RUN_ID=", 1)[1].split()[0]
    doc = json.loads(store.objects[L.run_prefix("search-eval", ev) + "result.json"][0])
    assert doc["confidential"] is True and doc["metrics"]["recall_at_k"] == 1.0
    assert "1 queries" in out and "Recall" not in out and "MRR" not in out and "NDCG" not in out, out
    assert "runs show" not in out, out
    lake = {k: v[0] for k, v in store.objects.items()}
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(lake=lake))
    r = CliRunner().invoke(cli.root, ["runs", "show", f"search-eval/{ev}", "--region", "us-east-2"])
    shown = json.loads(r.output)["result"]
    assert r.exit_code == 0 and shown["metrics"]["total_queries"] == 1 and shown["per_query"][0]["hits"], r.output
    assert shown["k"] == doc["k"], r.output  # the top K is a setting, not the k of a rate
    assert not re.search(r'"(recall_at_\w+|precision_at_\w+|f1_at_k|mrr|ndcg|found_rank)"', r.output), r.output


def test_the_cli_checks_the_launchers_forms(mod):
    lake_machine = load_module("lake_machine_forms", ROOT / "bin/lake_machine.py")
    assert (lib.EVAL_NAME.pattern, lib.EVAL_REF.pattern, lib.SET_SOURCE.pattern, lib.EVAL_SOURCES) == (
        mod.NAME_RE.pattern,
        mod.REF_RE.pattern,
        mod.SOURCE_RE.pattern,
        mod.SOURCES_MAX,
    )
    assert lib.EVAL_NAME.pattern == L._FIELDS["dataset"] and lake_machine.INDEX_LABEL.pattern == mod.IV.LABEL_RE.pattern


def test_an_index_version_is_its_model_contract_and_a_label_is_a_second_index_of_it():
    """Another model revision gives another index name. The labels of [stages.search] index_versions are checked."""
    iv = load_module("index_version_under_test", ROOT / "containers/search/index_version.py")
    rev = pins.HF_MODELS[pins.EMBED_MODEL_ID]
    live, other = iv.index_name(pins.EMBED_MODEL_ID, rev), iv.index_name(pins.EMBED_MODEL_ID, "f" * 40)
    assert iv.INDEX_RE.fullmatch(live) and live != other
    assert iv.same_contract(live + "-v2", live) and not iv.same_contract(other, live)
    assert iv.names(live, iv.labels(["v2", "b-1"])) == [live, f"{live}-v2", f"{live}-b-1"]
    for bad in (["V2"], ["a", "a"], ["a", "b", "c", "d", "e"]):
        with pytest.raises(ValueError, match="index_versions"):
            iv.labels(bad)


def test_the_bench_compares_two_indexes_on_one_eval_set_version(monkeypatch):
    """compare pairs the queries, with no attribution. A hit that is no data lake clip key, or the confidential flag,
    hides the values (R-CONF, fail closed)."""
    objs = {}
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(lake=objs))

    def put(rid, index, found, name="own-failures", hits=(CLIPS[0],), **flag):
        scores = ("recall_at_1", "recall_at_k", "mrr", "ndcg")
        per = [{"key": f"q{i:03d}", "hits": list(hits), **{s: float(i in found) for s in scores}} for i in range(12)]
        _eval_result(objs, rid, index, per, name, **flag)

    put(ulid_run(74, hours=-6), I1, {0}, "flagged", confidential=True)
    a, b = ulid_run(70, hours=-3), ulid_run(71, hours=-2)
    put(a, I1, {0, 1})
    put(b, I2, set(range(12)))
    c, d = ulid_run(72, hours=-5), ulid_run(73, hours=-4)  # an eval whose hits are no data lake clips
    put(c, I1, {0}, "other", ["0a1b2c3d-0000-4000-8000-000000000000"])
    put(d, I2, {1}, "other", ["0a1b2c3d-0000-4000-8000-000000000000"])

    suites = {s["name"]: s for s in _bench("list", "--kind", "retrieval")["suites"]}
    suite = suites["own-failures@v001"]
    assert suite["runs"] == 2 and not suite["confidential"] and suites["other@v001"]["confidential"]
    assert suites["flagged@v001"]["confidential"]  # own-clip hits only: the flag decides
    for words in (
        ("show", "other@v001"),
        ("compare", f"search-eval/{c}", f"search-eval/{d}", "--subject", I1, "--subject", I2),
    ):
        hidden = json.dumps(_bench(*words))
        assert '"mean' not in hidden and '"delta"' not in hidden and '"redacted"' in hidden, words
    board = _bench("show", "own-failures@v001")
    assert {r["subject"] for r in board["rows"]} == {I1, I2}
    assert board["not_comparable"] == [] and board["ui"] == [f"#/run/lake/search-eval/{b}"]
    got = _bench("compare", f"search-eval/{a}", f"search-eval/{b}", "--subject", I1, "--subject", I2)
    recall = next(m for m in got["metrics"] if m["metric"] == "recall_at_1")
    assert got["comparable"] and recall["pairs"] == 12 and recall["state"] == "BETTER" and "mean" in recall["delta"]
    assert (
        got["line"].startswith("comparable: the same eval set, another index; not recorded: ")
        and "attributable" not in got["line"]
    )


def test_ndcg_counts_every_relevant_hit_at_class_relevance():
    """Several clips are relevant to one query, so a top K of only relevant clips scores 1.0."""
    mc = load_module("pai_metrics_calculator_t", ROOT / "containers/search/metrics_calculator.py")
    rel = mc.RelevanceManager("class")
    rel.build_label_mapping([("cone", "a"), ("cone", "b")])
    calc = mc.MetricsCalculator(rel)
    doc = lambda v: {"metadata": {"video_id": v}}  # noqa: E731
    assert math.isclose(calc.evaluate_batch([("cone", "a", [doc("a"), doc("b")])], 10).ndcg, 1.0)
    ideal = 1 + 1 / math.log2(3)
    got = calc.evaluate_batch([("cone", "a", [doc("x"), doc("a"), doc("b")])], 10).ndcg
    assert math.isclose(got, (1 / math.log2(3) + 1 / math.log2(4)) / ideal)
    one = mc.evaluate_single_query([doc("x"), doc("a"), doc("b")], {"a", "b"}, 10)["ndcg"]
    assert math.isclose(one, got)


def test_the_board_names_each_measure_keeps_intervals_in_range_and_parts_metric_code(monkeypatch):
    """A run scored by other metric code, or by code that it does not record, is not comparable."""
    objs = {}
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(lake=objs))
    per = [
        {"key": f"q{i:03d}", "hits": [CLIPS[0]], "recall_at_1": float(i < 3), "ndcg": float(i < 3)} for i in range(4)
    ]
    old, new = ulid_run(74, hours=-3), ulid_run(75, hours=-2)
    _eval_result(objs, old, I1, per, "own")
    _eval_result(objs, new, I1, per, "own", metrics_code_sha256="b" * 64)

    board = _bench("show", "own@v001")
    words = {m["metric"]: m for m in board["metrics"]}
    assert words["recall_at_1"]["label"] == "Recall@1" and "first hit" in words["recall_at_1"]["hint"]
    assert words["ndcg"]["label"] == "NDCG@10" and "queries" in board["columns"]["n"]
    (row,) = board["rows"]
    cell = row["values"]["recall_at_1"]
    assert row["run"] == f"search-eval/{new}" and 0.0 <= cell["lower95"] <= cell["mean"] <= cell["upper95"] <= 1.0
    assert cell["upper95"] == 1.0 and cell["small_n"] is True
    assert [(r["run"], r["why"]) for r in board["not_comparable"]] == [(f"search-eval/{old}", "metric code")]
    got = _bench("compare", f"search-eval/{old}", f"search-eval/{new}")
    assert not got["comparable"] and got["line"] == "not comparable: metric code"
