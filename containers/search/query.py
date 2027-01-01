#!/usr/bin/env python3
"""Stage 4: a text query or an example clip -> a search of the S3 Vectors index (run_query.sh runs it).

The sync of the captions and tags into the index is its only write. An index of another contract is refused. The
search runtime (containers/search_runtime/server.py) shares check and run.
"""

import argparse
import json
import os
import sys
import time

import clip_index
import index_version
import vector_index

# filter: a filter alone, with no query and no example (check() gives it)
MODES = ("vector", "keyword", "hybrid", "filter")
MAX_K = 100
MAX_QUERY = 1000  # characters (bin/search.sh has the same limit)


class NotIndexed(Exception):
    """The example clip is not in the index"""


def check(
    query: str = "",
    example: str = "",
    k=10,
    mode: str | None = None,
    filter: str = "",
    same_drive=False,
    index: str = "",
    live: str = "",
) -> dict:
    """Check the search input by bin/search.sh's rules -> run()'s arguments, else ValueError. index ("" = live) must
    be of live's contract. Without live (the pipeline UI's input check) it needs only the form of an index name"""
    query, example, filter, index = query or "", example or "", filter or "", index or ""
    if not all(isinstance(v, str) for v in (query, example, filter, index)):
        raise ValueError("query, example, filter and index must be strings")
    index = index or live
    if not live and index and not index_version.INDEX_RE.fullmatch(index):
        raise ValueError(f"index {index[:80]!r} is not an index name ({index_version.INDEX_PREFIX}<12 hex>[-<label>])")
    if live and not index_version.same_contract(index, live):
        raise ValueError(
            f"index {index[:80]!r} is not of the contract of this model's live index ({live or 'none'}"
            "[-<label>]): its vectors do not compare with this model's query vectors"
        )
    if query and example:
        raise ValueError("give exactly one of query and example")
    filters = clip_index.parse_filter(clip_index.SCHEMA, filter)
    if not (query or example):
        if filters is None:  # never a listing of every clip of the index
            raise ValueError("give a query, an example or a filter")
        if mode not in (None, "", "filter"):
            raise ValueError(f"a filter alone searches with mode filter only, not {str(mode)[:20]!r}")
        mode = "filter"
    elif mode == "filter":
        raise ValueError("mode filter takes a filter alone: no query and no example")
    if len(query) > MAX_QUERY:
        raise ValueError(f"query: at most {MAX_QUERY} characters")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be 1-{MAX_K}")
    if not isinstance(same_drive, bool):
        raise ValueError("same_drive must be true or false")
    if same_drive and not example:
        raise ValueError("same_drive applies to an example only")
    mode = mode or ("vector" if example else "hybrid")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    drive = None
    if example:
        drive = clip_index.example_drive(example)  # ValueError for a wrong form
        if mode != "vector":
            raise ValueError("an example searches with mode vector only")
    return {
        "query": query,
        "example": example,
        "drive": drive,
        "k": k,
        "mode": mode,
        "filter": filter,
        "filters": filters,
        "setup": clip_index.setup_conditions(filter),
        "same_drive": same_drive,
        "index": index,
    }


def run(v, vector_bucket: str, req: dict, bucket: str, embed_text, embed_model_id: str) -> dict:
    """Search only: QueryVectors and GetVectors, ListVectors for mode filter. req: check()'s value. bucket: the data
    lake, to leave out the example's drive. embed_text is called only for a vector or hybrid text search. Mode filter
    adds "matched" and gives hits score None. NotIndexed when the example is not in the index"""
    # The index holds Cosmos-Embed1 vectors and Cosmos-Reason1 captions (NVIDIA Open Model License 3.2: NOTICE).
    # Stage 4 writes no run.json, so the result file itself carries the attribution.
    q, ex, k, mode, flt, index = req["query"], req["example"], req["k"], req["mode"], req["filters"], req["index"]
    if not index:
        raise ValueError("no index: check() takes the live index that run() searches")
    out = {
        "query": q or None,
        "example": ex or None,
        "excluded_drive": None if req["same_drive"] else req["drive"],
        "same_drive": req["same_drive"],
        "k": k,
        "mode": mode,
        "filter": req["filter"],
        "setup": req.get("setup") or clip_index.setup_conditions(req["filter"]),
        "index": index,
    }
    t0 = time.time()
    # More candidates before the fusion, for clips that only one side returns
    n = max(k * 3, 30) if mode == "hybrid" else k
    vec_hits, kw_hits = [], []
    if mode == "filter":  # one listing of the index's metadata, no model
        vec_hits, matched = vector_index.filter_search(v, vector_bucket, index, flt, k)  # in key order, no score
        out["matched"] = matched
    elif ex:
        vec = vector_index.example_vector(v, vector_bucket, index, ex)
        if vec is None:
            raise NotIndexed(f"{ex} not indexed in {index}: run `search embed`")
        vec_hits = vector_index.vector_search(
            v,
            vector_bucket,
            index,
            vec,
            n,
            vector_index.both(flt, vector_index.example_filter(bucket, ex, req["same_drive"])),
        )
    elif mode in ("vector", "hybrid"):
        vec_hits = vector_index.vector_search(v, vector_bucket, index, embed_text(q), n, flt)
    if mode in ("keyword", "hybrid"):
        kw_hits = vector_index.keyword_search(v, vector_bucket, index, q, n, flt)
    hits = clip_index.fuse(vec_hits, kw_hits, k) if mode == "hybrid" else (vec_hits or kw_hits)[:k]
    out["elapsed_s"] = round(time.time() - t0, 2)
    out["hits"] = hits
    if clip_index.needs_cosmos_attribution(embed_model_id, mode in ("vector", "hybrid"), hits):
        out["attribution"] = clip_index.COSMOS_ATTRIBUTION
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="")
    ap.add_argument(
        "--example",
        default="",
        help="clips/source=<s>/drive_id=<drive>/window=4s/clip=<NNNNNN>/"
        "<camera>.mp4: search with this indexed clip's vector",
    )
    ap.add_argument(
        "--same-drive", action="store_true", help="--example: keep the example's drive (drop the example only)"
    )
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--mode", choices=MODES, default="hybrid")  # a filter alone: --mode=filter
    ap.add_argument("--filter", default="")
    ap.add_argument(
        "--index", default="", help="a labelled index of the live index's contract [default: the live index]"
    )
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    bucket, region = os.environ["BUCKET"], os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    vb = os.environ["VECTOR_BUCKET"]
    model_id = os.environ.get("EMBED_MODEL_ID", "nvidia/Cosmos-Embed1-448p")
    live = index_version.index_name(model_id, os.environ.get("EMBED_MODEL_REVISION", ""))
    try:
        req = check(a.query, a.example, a.k, a.mode, a.filter, a.same_drive, a.index, live)
    except ValueError as e:
        print(f"[query] FATAL: {e}")
        return 2
    v = vector_index.client(region)
    try:
        v.get_index(vectorBucketName=vb, indexName=req["index"])
    except v.exceptions.NotFoundException:
        print(
            f"[query] FATAL: index {vb}/{req['index']} not found: PhysicalAiAutoSearch declares the indexes of its "
            "pins (deploy it after a pin change), then run `search embed`"
        )
        return 3

    sync = None
    if not a.no_sync:
        import boto3

        docs = clip_index.load_metadata(boto3.client("s3"), bucket)
        if getattr(docs, "refused", 0):  # as in run_embed.sh: the index keeps no caption that this role may not read
            print(
                f"[sync] {docs.refused} sidecar(s) refused (their class is not readable here): their clips get no "
                "caption or tags"
            )
        sync = vector_index.sync_metadata(v, bucket, vb, req["index"], docs)
        print(f"[sync] {json.dumps(sync)}")

    def embed_text(q):
        import cosmos_embed

        cosmos_embed.load()
        return cosmos_embed.embed_text(q)

    try:
        out = run(v, vb, req, bucket, embed_text, model_id)
    except NotIndexed as e:
        print(f"[query] FATAL: {e}")
        return 3
    if sync is not None:
        out["sync"] = sync
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    hits = out["hits"]
    if a.query:
        what = f"'{a.query}'"
    elif a.example:
        what = f"example {a.example} (excluded drive: {out['excluded_drive'] or '-'})"
    else:
        what = "the filter alone"
    of = f" of {out['matched']} matching" if "matched" in out else ""
    print(f"[query] {what} mode={out['mode']} filter='{a.filter}' -> {len(hits)} hit(s){of}")
    for i, h in enumerate(hits, 1):
        score = "-" if h.get("score") is None else f"{h['score']:.4f}"
        print(f"  {i:2d}. {score:>6}  {h.get('clip_s3')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
