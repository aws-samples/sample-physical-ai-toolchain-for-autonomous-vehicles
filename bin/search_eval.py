#!/usr/bin/env python3
"""search_eval.py — the CLI's retrieval evaluation of the Stage 4 search: a judged eval set (pai search eval-set) and
an evaluation of an index on it (pai search eval)

  NAME=<name> RELEVANT="<run id>:<ranks> …" [NOT_RELEVANT="<run id>:<ranks> …"] [REGION=<data-lake region>] \
    [DRY_RUN=1] python3 -I bin/search_eval.py set
  EVAL_SET=<name>[@v<NNN>[#sha256:<hex64>]] [INDEX=<index>] [K=<n>] [RUN_TAG=<label>] \
    [REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/search_eval.py run

set: the operator's judgments of the hits of searches, by text or by example clip (the result.json of each in
  runs/stage=search-query/ of the data lake; RELEVANT and NOT_RELEVANT name the hits by their rank) as the next
  version of a retrieval eval set,
  datasets/retrieval-eval/dataset=<name>/version=v<NNN>/ of the data lake: version.json (If-None-Match), then
  manifest.jsonl, one row per query (its text or its example clip and same_drive, mode and filter, the relevant and
  the not-relevant clip keys, their drives), then COMPLETE with the manifest's sha256, last; it prints the version's
  reference DATASET_REF=retrieval-eval/<name>@v<NNN>#sha256:<manifest sha256>. People judge the hits,
  so the set does not come from the Selector that it evaluates. Searches with the same text or example, mode, filter
  and same_drive make one row. Refused (nothing written): a saved set, a rank that the search does not have, a hit
  that is no data lake clip, a clip judged both ways, a query without a relevant clip. A dataset version gets no run ID (as pai flywheel export).
run: each query of an eval set version (EVAL_SET: <name>, <name>@v<NNN> or that reference, which refuses other
  manifest bytes; scripts/dataset_version.py open_version: COMPLETE, no REVOKED, the sha256 of the manifest's bytes,
  never an ETag) through the search runtime (InvokeAgentRuntime, one session per query, the
  operator's credentials; seconds each), the same search as `search query` (query.py run: the weighted hybrid of one
  vector and one keyword call, vector, keyword, or the example clip's vector without itself and its drive), its top
  K hits (K=10, as the harness of Cosmos Dataset Search), then the metrics adapted from that harness
  (containers/search/metrics_calculator.py, Apache-2.0; NDCG@K over every relevant hit): Recall@1, Precision@1,
  Recall@K, Precision@K, F1@K, MRR and NDCG@K at class relevance (every clip judged relevant for a query is relevant;
  a hit that nobody judged counts as not relevant, and unjudged counts them), with the values of each query, in
  result.json of runs/stage=search-eval/dt=<dt>/run_id=<id>/ of the data lake (If-None-Match), with the index that
  answered and the hits that it gave. On an eval that holds PhysicalAI-AV data (an imported copy's clip,
  scripts/lineage/sources.py), result.json says confidential and the run prints counts only (R-CONF): pai ui shows
  the values. The index: the runtime's live index (that of its pinned model), or INDEX, a labelled index of the same
  contract that PhysicalAiAutoSearch declares (pai search embed --index-version fills it); the runtime refuses an
  index of another contract or one that is not declared. Refused before the run ID: an index that no finished search
  embed built (bin/lib/search_index.py built: no search_result.json of the data lake names it, as bin/search.sh
  checks), because an empty index answers no hits and would score 0. The run's
  register and status records come first (scripts/run_catalog.py allocate, claim and conclude, backend runtime); a
  query that the runtime refuses fails the run. The search runtime only: a few seconds of CPU per query is the small
  work that the compute ladder puts on AgentCore, not on a GPU instance.
DRY_RUN=1 (the plan): the reads (the searches or the eval set, the runtime's contract key, the embeds'
search_result.json) and S3's clock only.
It writes with the operator's credentials. Exit codes: 0 done (or the plan passed), 1 an AWS call failed, 2 refused.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import runpy
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("pai_run_catalog", "scripts/run_catalog.py")
L = RC.L
SG = _load("pai_search_generate", "bin/lib/search_generate.py")
MCALC = _load("pai_metrics_calculator", "containers/search/metrics_calculator.py")
# The sha256 of the metric code that scores a run (result.json metrics_code_sha256): `flywheel bench` ranks only runs
# of the same metric code, as runs of one instance type (a fix of a metric moves it)
METRICS_CODE_SHA256 = hashlib.sha256(Path(MCALC.__file__).read_bytes()).hexdigest()
IV = _load("pai_index_version", "containers/search/index_version.py")
SI = _load("pai_search_index", "bin/lib/search_index.py")  # built: whether a search embed filled an index
# clip_index imports tag_schema by name (the runners put both in one folder): the Cosmos attribution of a result
sys.modules.setdefault("tag_schema", _load("tag_schema", "containers/search_tags/tag_schema.py"))
CI = _load("pai_clip_index", "containers/search/clip_index.py")
PINS = _load("pai_pins", "stacks/pins.py")
# R-CONF: what PhysicalAI-AV data is (confidential_source: an imported copy's clip key under source=physicalai-av)
SRC = _load("pai_sources", "scripts/lineage/sources.py")
# The one reader of a dataset version (COMPLETE, no REVOKED, the manifest's sha256 from its bytes, never an ETag)
DV = _load("pai_dataset_version", "scripts/dataset_version.py")
# The command name in the hint lines (pipeline_cli/core/repo.py cli_name), by path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()

SOURCE_STAGE, STAGE = "search-query", "search-eval"
# An eval set's name (the layout's dataset value) and a reference to one of its versions: <name>, <name>@v<NNN> or
# [retrieval-eval/]<name>@v<NNN>#sha256:<hex64> (the form that `set` prints, bound to the manifest's bytes)
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
REF_RE = DV.ref_re(L.EVAL_SET_KIND)
# One source: a search's run ID (a lower-case ULID) and the ranks of its hits, from 1 (bin/search_save.py)
SOURCE_RE = re.compile(r"([0-7][0-9a-hjkmnp-tv-z]{25}):([1-9][0-9]{0,3}(?:,[1-9][0-9]{0,3})*)")
SOURCES_MAX = 50  # searches in RELEVANT, and in NOT_RELEVANT
QUERIES_MAX = 200  # rows of one eval set version
RESULT_MAX = 4 << 20  # bytes of a source's result.json that are read
MANIFEST_MAX = 4 << 20  # bytes of an eval set's manifest.jsonl
K_DEFAULT, K_MAX = 10, 100  # top K (the default of Cosmos Dataset Search's harness)
RELEVANCE = "class"
DONE = "COMPLETE"
MODES = ("vector", "keyword", "hybrid")
# The runtime ARN of the SSM contract (the form that bin/search.sh checks)
RT_ARN = re.compile(r"arn:aws[a-z-]*:bedrock-agentcore:[a-z0-9-]+:[0-9]{12}:runtime/[A-Za-z0-9_-]+")
READ_TIMEOUT_S = 120


def contract(component: str, key: str, region: str, find: bool = False) -> str | None:
    """A value of the SSM contract (bin/lib/contract.sh) in region. get: '' when it cannot be read. find: None when it
    is not published, RuntimeError for any other failure (fail closed)."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "find" if find else "get", component, key],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if not find:
        return got.stdout.strip() if got.returncode == 0 else ""
    if got.returncode == 1:
        return None
    if got.returncode != 0:
        raise RC.CatalogError(f"cannot read /pai-auto/{component}/{key}: {got.stderr.strip()[:300]}")
    return got.stdout.strip()


def invoke(arn: str, region: str, req: dict) -> dict:
    """One search on the runtime: InvokeAgentRuntime (the aws CLI, as bin/search.sh calls it; one session per call),
    its answer as a JSON object. RC.CatalogError when the call fails."""
    with tempfile.TemporaryDirectory() as d:
        body, out = Path(d) / "req.json", Path(d) / "resp.json"
        body.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
        env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
        got = subprocess.run(
            [
                "aws",
                "bedrock-agentcore",
                "invoke-agent-runtime",
                "--agent-runtime-arn",
                arn,
                "--qualifier",
                "DEFAULT",
                "--runtime-session-id",
                f"pai-search-eval-{secrets.token_hex(16)}",
                "--content-type",
                "application/json",
                "--accept",
                "application/json",
                "--payload",
                f"fileb://{body}",
                "--cli-read-timeout",
                str(READ_TIMEOUT_S),
                "--query",
                "statusCode",
                "--output",
                "text",
                str(out),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        if got.returncode != 0 or got.stdout.strip() != "200":
            raise RC.CatalogError(f"invoke-agent-runtime failed: {(got.stderr or got.stdout).strip()[:300]}")
        try:
            doc = json.loads(out.read_text(encoding="utf-8"))
        except ValueError:
            raise RC.CatalogError("the search runtime's answer is not JSON") from None
    if not isinstance(doc, dict):
        raise RC.CatalogError("the search runtime's answer is not a JSON object")
    return doc


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _what(row: dict, n: int = 80) -> str:
    """A row's query for the printed lines: its text, or its example clip (with same_drive)"""
    if row.get("example"):
        return _one_line("example " + row["example"] + (" (same drive)" if row.get("same_drive") else ""), n)
    return _one_line(row.get("query") or "", n)


def _one_line(text: str, n: int = 80) -> str:
    """A text without control characters or line breaks, at most n characters: for the printed lines."""
    t = re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", " ", text)
    return t if len(t) <= n else t[: n - 1] + "…"


# --- set ----------------------------------------------------------------------------------------------------------
def parse_sources(word: str, value: str) -> list[tuple[str, list[int]]]:
    """[(search run ID, ranks)] of RELEVANT or NOT_RELEVANT. Refused: another form, a search named twice, a rank
    named twice, more than SOURCES_MAX searches."""
    words, out = value.split(), []
    if len(words) > SOURCES_MAX:
        raise RC.Refused(f"{word}: at most {SOURCES_MAX} searches")
    for w in words:
        m = SOURCE_RE.fullmatch(w)
        if not m:
            raise RC.Refused(
                f"{word}: {w[:80]!r} is not <search run ID>:<rank>[,<rank>…] (a lower-case ULID, ranks from 1)"
            )
        ranks = [int(x) for x in m.group(2).split(",")]
        if len(set(ranks)) != len(ranks):
            raise RC.Refused(f"{word}: {m.group(1)} names a rank twice")
        out.append((m.group(1), ranks))
    if len({r for r, _ in out}) != len(out):
        raise RC.Refused(f"{word}: name each search once (all its ranks after one colon)")
    return out


def source_result(store, run_id: str) -> dict:
    """The result.json of a search by text or by example clip. Refused: none, no search result, a saved set."""
    key = L.run_folders(SOURCE_STAGE, run_id, "datalake")[0] + "result.json"
    got = store.get(key, limit=RESULT_MAX)
    if got is None:
        raise RC.Refused(f"search {run_id}: no {key} in the data lake ({CLI} search show {run_id})")
    if len(got[0]) > RESULT_MAX:
        raise RC.Refused(f"search {run_id}: result.json is larger than {RESULT_MAX >> 20} MiB")
    try:
        doc = json.loads(got[0].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise RC.Refused(f"search {run_id}: result.json is not JSON") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("hits"), list):
        raise RC.Refused(f"search {run_id}: result.json has no hits")
    text = isinstance(doc.get("query"), str) and doc["query"].strip() and not doc.get("example")
    example = isinstance(doc.get("example"), str) and doc["example"] and not doc.get("query")
    if doc.get("set") or not (text or example):
        raise RC.Refused(f"search {run_id}: an eval set takes searches by text or by example clip (not a saved set)")
    if doc.get("mode") not in MODES or not isinstance(doc.get("filter") or "", str):
        raise RC.Refused(f"search {run_id}: result.json has no mode and filter of a search")
    return doc


def build_rows(rel: list, notrel: list, results: dict, lake: str) -> list[dict]:
    """The manifest rows: one per (text, mode, filter), in the order that RELEVANT names the searches. Refused: a rank
    that the search does not have, a hit that is no data lake clip, a clip judged both ways, a rank in both lists, a
    query without a relevant clip, more than QUERIES_MAX rows."""
    rows: dict[tuple, dict] = {}
    for word, sources, side in (("RELEVANT", rel, "relevant"), ("NOT_RELEVANT", notrel, "not_relevant")):
        for rid, ranks in sources:
            r = results[rid]
            q = (
                r.get("query") or "",
                r.get("example") or "",
                bool(r.get("same_drive")),
                r["mode"],
                r.get("filter") or "",
            )
            row = rows.setdefault(
                q,
                {
                    "query": q[0],
                    "example": q[1],
                    "same_drive": q[2],
                    "mode": q[3],
                    "filter": q[4],
                    "relevant": [],
                    "not_relevant": [],
                    "searches": [],
                    "indexes": [],
                    "drive_ids": [],
                },
            )
            for rank in ranks:
                if rank > len(r["hits"]):
                    raise RC.Refused(f"{word}: search {rid} has {len(r['hits'])} hit(s), so no rank {rank}")
                h = r["hits"][rank - 1]
                try:
                    drive = SG.hit_drive(h, lake)
                except SG.PlanError as e:
                    raise RC.Refused(f"{word}: search {rid} rank {rank}: {e}") from None
                if h["id"] not in row[side]:
                    row[side].append(h["id"])
                if drive not in row["drive_ids"]:
                    row["drive_ids"].append(drive)
            row["searches"] += [rid] if rid not in row["searches"] else []
            index = r.get("index")
            row["indexes"] += [index] if isinstance(index, str) and index not in row["indexes"] else []
    out = list(rows.values())
    for row in out:
        both = set(row["relevant"]) & set(row["not_relevant"])
        if both:
            raise RC.Refused(f"query {_what(row, 60)!r}: {sorted(both)[0]} is judged relevant and not relevant")
        if not row["relevant"]:
            raise RC.Refused(
                f"query {_what(row, 60)!r}: no relevant clip (RELEVANT names none of its hits), so it measures nothing"
            )
        row["drive_ids"].sort()
    if len(out) > QUERIES_MAX:
        raise RC.Refused(f"an eval set holds at most {QUERIES_MAX} queries, not {len(out)}")
    return out


def next_version(store, name: str) -> int:
    """The first version of the eval set that has no version.json (a half-written version keeps its number)."""
    for n in range(1, 1000):
        if store.get(L.eval_set_prefix(name, n) + "version.json", limit=1 << 16) is None:
            return n
    raise RC.Refused(f"the eval set {name} has v999: give another name")


def cmd_set(environ, factory, dry: bool) -> int:
    name = environ.get("NAME", "")
    if not NAME_RE.fullmatch(name):
        raise RC.Refused(
            f"NAME={name[:80]!r}: lower-case letters, digits and . _ - (a letter or digit first), at most 64"
        )
    rel = parse_sources("RELEVANT", environ.get("RELEVANT", ""))
    notrel = parse_sources("NOT_RELEVANT", environ.get("NOT_RELEVANT", ""))
    if not rel:
        raise RC.Refused("RELEVANT: at least one <search run ID>:<rank>[,<rank>…]")
    region = environ.get("REGION", "")
    lake = _lake(region)
    store = factory(lake, region)
    results = {rid: source_result(store, rid) for rid, _ in rel + notrel}
    rows = build_rows(rel, notrel, results, lake)
    n = next_version(store, name)
    folder = L.eval_set_prefix(name, n)
    manifest = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    version = {
        "v": 1,
        "kind": L.EVAL_SET_KIND,
        "dataset": name,
        "version": f"v{n:03d}",
        "created_at": _now(),
        "queries": len(rows),
        "relevant": sum(len(r["relevant"]) for r in rows),
        "not_relevant": sum(len(r["not_relevant"]) for r in rows),
        "searches": sorted({s for r in rows for s in r["searches"]}),
        "drive_ids": sorted({d for r in rows for d in r["drive_ids"]}),
        "pii": [L.PII_CLASSES[-1]],
        "manifest": "manifest.jsonl",
        "manifest_sha256": _sha(manifest),
    }
    pre = "[dry-run] " if dry else ""
    print(
        f"{pre}eval set {name}@v{n:03d}: {len(rows)} quer(ies), {version['relevant']} relevant and "
        f"{version['not_relevant']} not-relevant clip(s), from {len(version['searches'])} search(es)"
    )
    for r in rows:
        print(
            f"{pre}  {_what(r)!r} mode={r['mode']} filter={r['filter'] or '-'}: "
            f"{len(r['relevant'])} relevant, {len(r['not_relevant'])} not relevant"
        )
    if dry:
        print(
            f"[dry-run] would write s3://{lake}/{folder}: version.json (If-None-Match), manifest.jsonl, then {DONE} "
            f"last, tagged {L.PII_TAG}={L.PII_CLASSES[-1]} (nothing was written)"
        )
        return 0
    tags = {L.PII_TAG: L.PII_CLASSES[-1]}  # clip keys only, no pixels
    try:
        store.put(
            folder + "version.json",
            (json.dumps(version, indent=1) + "\n").encode("utf-8"),
            if_none_match=True,
            tags=tags,
        )
    except (RC.PreconditionFailed, RC.Conflict):
        print(f"ERROR: another eval-set took {folder} meanwhile: run the plan again", file=sys.stderr)
        return 1
    try:
        store.put(folder + "manifest.jsonl", manifest, if_none_match=True, tags=tags)
        store.put(folder + DONE, (version["manifest_sha256"] + "\n").encode(), if_none_match=True, tags=tags)
    except RC.CatalogError as e:
        print(
            f"ERROR: {str(e)[:300]}; {folder} stays without {DONE}, so no eval reads it: run it again (it takes the "
            "next version)",
            file=sys.stderr,
        )
        return 1
    print(f"saved the eval set {name}@v{n:03d}")
    print(f"DATASET=s3://{lake}/{folder}")
    print(f"DATASET_REF={DV.ref(L.EVAL_SET_KIND, name, n, version['manifest_sha256'])}")
    print(f"next: {CLI} search eval {name}@v{n:03d} (the plan)")
    return 0


# --- run ----------------------------------------------------------------------------------------------------------
def read_set(store, ref: str) -> tuple[str, int, dict, list[dict]]:
    """(name, version, version.json, rows) of EVAL_SET: <name>@v<NNN>, its reference with #sha256:<hex64>, or <name>
    for its newest version with COMPLETE and no REVOKED, read by scripts/dataset_version.py open_version. Refused: no
    such version, no COMPLETE, a REVOKED version, a manifest whose sha256 is not COMPLETE's (or the reference's), a
    row of another shape."""
    m = REF_RE.fullmatch(ref)
    if not m:
        raise RC.Refused(
            f"EVAL_SET={ref[:80]!r}: <name>, <name>@v<NNN> or the reference that {CLI} search eval-set "
            f"printed ({L.EVAL_SET_KIND}/<name>@v<NNN>#sha256:<hex64>)"
        )
    name, sha = m.group(1), m.group(3)
    if m.group(2):
        n = int(m.group(2))
    else:
        last = next_version(store, name) - 1
        n = next((v for v in range(last, 0, -1) if DV.is_open(store, L.eval_set_prefix(name, v))), 0)
        if not n:
            raise RC.Refused(
                f"no complete version of the eval set {name} that is not revoked ({CLI} search eval-set "
                f"{name} … saves one)"
            )
    try:
        version, _, rows, warnings = DV.open_version(
            store, L.eval_set_prefix(name, n), expect_sha256=sha, manifest_max=MANIFEST_MAX
        )
    except DV.Refused as e:
        raise RC.Refused(str(e)) from None
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    ok = (
        rows is not None
        and 0 < len(rows) <= QUERIES_MAX
        and all(
            isinstance(r, dict)
            and isinstance(r.get("query"), str)
            and isinstance(r.get("example", ""), str)
            and bool(r["query"]) != bool(r.get("example"))
            and isinstance(r.get("same_drive", False), bool)
            and r.get("mode") in MODES
            and (r["query"] or r["mode"] == "vector")
            and isinstance(r.get("filter"), str)
            and isinstance(r.get("relevant"), list)
            and r["relevant"]
            and isinstance(r.get("not_relevant"), list)
            and all(isinstance(c, str) for c in r["relevant"] + r["not_relevant"])
            for r in rows
        )
    )
    if not ok:
        raise RC.Refused(f"{name}@v{n:03d}: manifest.jsonl holds no rows of {CLI} search eval-set")
    return name, n, version, rows


def check_answer(r: dict, want: str | None, seen: str | None) -> str:
    """The index of one runtime answer. Refused (the run fails): an error, no hits, no index, another index than
    asked for or than the answers before."""
    if r.get("error"):
        raise RC.Refused(f"search runtime: {r['error']}: {_one_line(str(r.get('message') or ''), 200)}")
    index = r.get("index")
    if not isinstance(r.get("hits"), list) or not isinstance(index, str) or not IV.INDEX_RE.fullmatch(index):
        raise RC.Refused("the search runtime's answer has no hits or no index")
    if index != (want or seen or index):
        raise RC.Refused(f"the search runtime answered from {index}, not {want or seen}")
    return index


def score(rows: list[dict], answers: list[dict], k: int) -> dict:
    """The harness's metrics over the queries (class relevance: a row's relevant clips) and each query's own."""
    rm = MCALC.RelevanceManager(RELEVANCE)
    keys = [f"q{i:03d}" for i in range(len(rows))]
    rm.build_label_mapping([(key, c) for key, r in zip(keys, rows) for c in r["relevant"]])
    docs = [[{"metadata": {"video_id": h.get("id")}} for h in a["hits"] if isinstance(h, dict)] for a in answers]
    total = (
        MCALC.MetricsCalculator(rm)
        .evaluate_batch([(key, r["relevant"][0], d) for key, r, d in zip(keys, rows, docs)], k)
        .to_dict()
    )
    per = []
    for key, r, d in zip(keys, rows, docs):
        got = MCALC.evaluate_single_query(d, set(r["relevant"]), k)
        hits = [x["metadata"]["video_id"] for x in d[:k]]
        judged = set(r["relevant"]) | set(r["not_relevant"])
        per.append(
            {
                "key": key,
                "query": r["query"],
                "example": r.get("example") or "",
                "mode": r["mode"],
                "filter": r["filter"],
                "relevant": len(r["relevant"]),
                "hits": hits,
                "unjudged": sum(h not in judged for h in hits),
                **got,
            }
        )
    return {"metrics": total, "per_query": per, "unjudged_at_k": sum(p["unjudged"] for p in per)}


def confidential(rows: list[dict], answers: list[dict]) -> bool:
    """R-CONF: whether an eval holds PhysicalAI-AV data: a judged, example or answered clip, or a drive, of an imported
    copy (sources.confidential_source). Its values then stay in result.json, for pai ui."""
    judged = [
        v for r in rows for v in (*r["relevant"], *r["not_relevant"], r.get("example"), *(r.get("drive_ids") or []))
    ]
    hits = [h.get("id") for a in answers for h in a.get("hits") or [] if isinstance(h, dict)]
    return any(SRC.confidential_source(v) for v in judged + hits)


def cmd_run(environ, factory, dry: bool, invoker) -> int:
    ref, want = environ.get("EVAL_SET", ""), environ.get("INDEX", "") or None
    if want and not IV.INDEX_RE.fullmatch(want):
        raise RC.Refused(f"INDEX={want[:80]!r}: {IV.INDEX_PREFIX}<12 hex>[-<label>] (an index of PhysicalAiAutoSearch)")
    k = environ.get("K") or str(K_DEFAULT)
    if not re.fullmatch(r"[1-9][0-9]{0,2}", k) or int(k) > K_MAX:
        raise RC.Refused(f"K={k[:10]!r}: 1-{K_MAX}")
    k = int(k)
    region = environ.get("REGION", "")
    lake = _lake(region)
    store = factory(lake, region)
    name, n, version, rows = read_set(store, ref)
    arn = contract("search-runtime", "runtime-arn", region, find=True)
    if not arn:
        raise RC.Refused(
            f"the search runtime is not deployed in {region or 'this region'}: {CLI} search eval runs its "
            f"queries there (`{CLI} infra deploy PhysicalAiAutoSearchRuntime`, after `{CLI} cache fill "
            "--models cosmos_embed1_448p`)"
        )
    if not RT_ARN.fullmatch(arn):
        raise RC.Refused(f"unexpected /pai-auto/search-runtime/runtime-arn: {arn[:120]}")
    live = IV.index_name(PINS.EMBED_MODEL_ID, PINS.HF_MODELS[PINS.EMBED_MODEL_ID])
    if want and not IV.same_contract(want, live):
        raise RC.Refused(
            f"INDEX={want}: not of the contract of the pinned model's live index {live} (a query vector "
            "compares only with vectors of its own model)"
        )
    if not built(lake, region, want or live):
        label = IV.INDEX_RE.fullmatch(want).group(2) if want else None
        raise RC.Refused(
            f"no finished search embed built {want or live} (no search_result.json under "
            f"s3://{lake}/{SI.PREFIX} names it): an empty index scores 0. Run the eval after "
            f"`{CLI} search embed{' --index-version ' + label if label else ''}` has ended"
        )
    what = want or f"the runtime's live index (with the checkout's pins: {live})"
    pre = "[dry-run] " if dry else ""
    print(
        f"{pre}eval set {name}@v{n:03d}: {len(rows)} quer(ies), {version.get('relevant')} relevant clip(s) "
        f"(manifest {version['manifest_sha256'][:12]})"
    )
    # Printed on a confidential run too, which prints counts only (R-CONF): so no metric name here. The NDCG@K
    # change is in the docstring, --help and containers/search/NOTICE
    print(
        f"{pre}index: {what}; top {k}, "
        f"{RELEVANCE} relevance (the metrics adapted from Cosmos Dataset Search's harness: "
        "containers/search/metrics_calculator.py)"
    )
    print(
        f"{pre}path: the search runtime {arn.rsplit('/', 1)[-1]}: one InvokeAgentRuntime per query (seconds each; "
        "the runtime's own cost, no instance)"
    )
    if dry:
        RC.check_clock(store, RC.stages().CLOCK_SKEW_S)
        print(
            f"[dry-run] then: a run ID from scripts/run_catalog.py allocate (the clock check, then the register "
            f"record in s3://{lake}/catalog/runs/), {len(rows)} search(es) on the runtime, "
            f"s3://{lake}/runs/stage={STAGE}/dt=<dt>/run_id=<run-id>/result.json and the final status record "
            "(nothing was called or written)"
        )
        return 0
    sha, dirty = RC._code()
    params = {"EVAL_SET": f"{name}@v{n:03d}", "K": str(k), **({"INDEX": want} if want else {})}
    got = RC.allocate(
        store,
        stage=STAGE,
        job=STAGE,
        region=region,
        launcher="bin/search_eval.py",
        command="search eval",
        backend="runtime",
        wait_min=5 + len(rows) // 10,
        max_skew_s=RC.stages().CLOCK_SKEW_S,
        label=environ.get("RUN_TAG") or None,
        params=params,
        code_sha=sha,
        dirty=dirty,
    )
    rid = got.run_id
    try:
        rec, _ = RC.claim(store, STAGE, rid, compute={})
    except RC.CatalogError:
        # A run that the register holds but no claim took would show as overdue: its cancel ends it
        print(f"The run {STAGE}/{rid} stays allocated: {CLI} runs cancel {STAGE}/{rid} ends it", file=sys.stderr)
        raise
    try:
        answers, index = [], None
        for r in rows:
            req = {
                **(
                    {"example": r["example"], "same_drive": bool(r.get("same_drive"))}
                    if r.get("example")
                    else {"query": r["query"]}
                ),
                "k": k,
                "mode": r["mode"],
                "filter": r["filter"],
                **({"index": want} if want else {}),
            }
            a = invoker(arn, region, req)
            index = check_answer(a, want, index)
            answers.append(a)
        scored = score(rows, answers, k)
        conf = confidential(rows, answers)
        doc = {
            "stage": STAGE,
            "run_id": rid,
            "backend": "runtime",
            "created_at": _now(),
            "eval_set": {
                "name": name,
                "version": f"v{n:03d}",
                "manifest_sha256": version["manifest_sha256"],
                "queries": len(rows),
            },
            "index": index,
            "k": k,
            "relevance": RELEVANCE,
            "confidential": conf,
            "harness": "Cosmos Dataset Search scripts/evals/accuracy/metrics_calculator.py "
            "(containers/search/metrics_calculator.py)",
            "metrics_code_sha256": METRICS_CODE_SHA256,
            **scored,
            **({"attribution": CI.COSMOS_ATTRIBUTION} if any(a.get("attribution") for a in answers) else {}),
        }
        key = L.run_folders(STAGE, rid, "datalake")[0] + "result.json"
        store.put(key, (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8"), if_none_match=True)
    except (RC.Refused, RC.CatalogError, ValueError) as e:
        RC.conclude(store, STAGE, rid, attempt=rec["attempt"], succeeded=False)
        print(f"ERROR: {e}", file=sys.stderr)
        print(f"the run {STAGE}/{rid} failed: {CLI} runs show {STAGE}/{rid}", file=sys.stderr)
        return 1
    RC.conclude(store, STAGE, rid, attempt=rec["attempt"], succeeded=True)
    m = scored["metrics"]
    counts = f"{m['total_queries']} queries; {scored['unjudged_at_k']} hit(s) in the top {k} that nobody judged"
    if conf:  # R-CONF: counts only; the values are in result.json, for pai ui
        print(f"index {index}: {counts}. PhysicalAI-AV data: the values are in {CLI} ui and on the desktop")
    else:
        print(
            f"index {index}: Recall@1 {m['recall_at_1']:.3f}  Recall@{k} {m['recall_at_k']:.3f}  "
            f"MRR {m['mrr']:.3f}  NDCG@{k} {m['ndcg']:.3f}  ({counts})"
        )
    print(f"RUN_ID={rid}")
    print(f"RUN_URI=s3://{lake}/{key.rsplit('/', 1)[0]}/")
    # R-CONF: on PhysicalAI-AV data the values are in pai ui (runs show prints the result without them)
    last = f"{CLI} ui" if conf else f"{CLI} runs show {STAGE}/{rid}"
    print(f"next: {CLI} flywheel bench show {name}@v{n:03d} | {last}")
    return 0


def built(lake: str, region: str, index: str) -> bool:
    """Whether a search embed built index (bin/lib/search_index.py built). RC.CatalogError when a list or a read
    fails."""
    try:
        return SI.built(lake, region, index) is not None
    except OSError as e:
        raise RC.CatalogError(f"cannot read the search embeds' {SI.RESULT}: {e}") from None


def _lake(region: str) -> str:
    lake = contract("datalake", "bucket", region)
    if not lake:
        raise RC.Refused(
            f"the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in "
            f"{region or 'the default region'}: PhysicalAiAutoDataLake is not deployed there, or AWS was "
            "not reached (the warning above)"
        )
    return lake


def main(argv=None, environ=None, store_factory=None, invoker=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    dry = environ.get("DRY_RUN") == "1"
    factory = store_factory or RC.Boto3Store
    verb = argv[0] if len(argv) == 1 else ""
    try:
        if verb == "set":
            return cmd_set(environ, factory, dry)
        if verb == "run":
            return cmd_run(environ, factory, dry, invoker or invoke)
        print("usage: search_eval.py set | run (the env of the module doc)", file=sys.stderr)
        return 2
    except RC.Refused as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except (RC.CatalogError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
