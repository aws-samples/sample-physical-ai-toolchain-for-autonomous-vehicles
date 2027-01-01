"""bin/search_save.py (`pai search save`): a named set is saved as a search of its own, so the readers of a search
take it. Offline: the in-memory bucket of test_run_catalog."""

import json
import time

from test_run_catalog import FakeStore, rc

from helpers import ROOT, load_module
from stacks import layout as L

LAKE = "lake-bucket"


def launcher(monkeypatch):
    mod = load_module("search_save_launcher", ROOT / "bin/search_save.py")
    mod.RC, mod.L = rc, rc.L  # so that the errors and the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: LAKE)
    return mod


def search(store, n, query, keys):
    """A search's folder with its result.json (the shape of containers/search/query.py)."""
    rid = L.new_run_id(ms=int(time.time() * 1000) - n * 1000, rnd=n)
    hits = [
        {
            "id": k,
            "clip_s3": f"s3://{LAKE}/{k}",
            "score": 0.9 - i / 10,
            "caption": f"Caption {i}",
            "tag_weather": "rain",
            "rig": "fleet-rig-r01",
            "vector_score": 0.5,
        }
        for i, k in enumerate(keys)
    ]
    store.objects[L.run_prefix("search-query", rid) + "result.json"] = (
        json.dumps({"query": query, "k": 10, "mode": "hybrid", "index": "clips-cosmos-embed1", "hits": hits}).encode(),
        '"r"',
        None,
    )
    return rid


def test_a_saved_set_is_a_search_that_pipeline_run_takes(monkeypatch, capsys):
    mod, store = launcher(monkeypatch), FakeStore(server_time=time.time())
    keys = [L.clip_file("own", f"drv{d}", n, "front") for d in (1, 2) for n in (1, 2)]
    a, b = search(store, 1, "rain", keys[:3]), search(store, 2, "night", [keys[2], keys[3], "clips/old/x.mp4"])
    env = {"NAME": "rainy-nights", "FROM": f"{a}:3,1 {b}:1,2", "REGION": "us-east-2"}

    before = dict(store.objects)
    assert mod.main(None, {**env, "DRY_RUN": "1"}, lambda bucket, region: store) == 0
    assert (
        store.objects == before
        and "would save the set 'rainy-nights': 3 clip(s) from 2 search(es)" in capsys.readouterr().out
    )

    assert mod.main(None, env, lambda bucket, region: store) == 0
    rid = capsys.readouterr().out.split("RUN_ID=", 1)[1].split()[0]
    doc = json.loads(store.objects[L.run_prefix("search-query", rid) + "result.json"][0])
    # FROM's order, a clip once (keys[2] is rank 1 of b too)
    assert [h["id"] for h in doc["hits"]] == [keys[2], keys[0], keys[3]] and doc["k"] == 3
    assert "vector_score" not in doc["hits"][0] and doc["hits"][0]["tag_weather"] == "rain"
    assert doc["hits"][0]["rig"] == "fleet-rig-r01"  # the setup fields that search show prints
    assert doc["set"] == {
        "name": "rainy-nights",
        "from": [
            {"run": a, "ranks": [3, 1], "query": "rain", "example": None},
            {"run": b, "ranks": [1, 2], "query": "night", "example": None},
        ],
    }
    status = json.loads(store.objects[L.status_key("search-query", rid)][0])
    assert status["status"] == "succeeded" and status["backend"] == "local"
    reg = json.loads(store.objects[rc.register_key(rid)][0])
    assert reg["label"] == "rainy-nights" and reg["allocator"]["command"] == "search save"
    uris, _ = mod.SG.plan(doc, 3, LAKE, "gpu-bucket", True)
    assert uris == [f"s3://{LAKE}/{k}" for k in (keys[2], keys[0], keys[3])]
    # no filter or index sync on its run page: no query ran
    from pipeline_cli.ui import results

    facts = {
        f[0]: f[1]
        for f in results.read_search_query(
            {"result.json": doc}, {"buckets": {}, "prefix": L.run_prefix("search-query", rid)}
        )["facts"]
    }
    assert facts.get("Saved set") == "rainy-nights" and "Filter" not in facts and "Index sync" not in facts

    # refused, nothing written
    n = len(store.objects)
    for bad in (
        {"FROM": f"{a}:4"},
        {"FROM": f"{b}:3"},
        {"NAME": "rainy nights"},
        {"FROM": f"{a}:1 {a}:2"},
        {"FROM": f"{a}:1,1"},
        {"FROM": "01abc:1"},
    ):
        assert mod.main(None, {**env, **bad}, lambda bucket, region: store) == 2
    assert len(store.objects) == n


def test_the_cli_checks_the_launcher_s_forms(monkeypatch):
    from pipeline_cli.lib import search as lib

    mod = launcher(monkeypatch)
    assert (lib.SET_NAME.pattern, lib.SET_SOURCE.pattern) == (mod.NAME_RE.pattern, mod.SOURCE_RE.pattern)
    assert lib.SET_SOURCES == mod.SET_SOURCES
