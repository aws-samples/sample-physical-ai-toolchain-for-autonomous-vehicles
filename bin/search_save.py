#!/usr/bin/env python3
"""The CLI's search save: NAME=<name> FROM="<run id>:<ranks> …" [REGION=<data-lake region>] [DRY_RUN=1].

The named hits become a search-query run of their own, so whatever reads a search reads the set. Only data lake
clips of the layout go in a set: pipeline run takes no other. result.json is written once (If-None-Match)."""

from __future__ import annotations

import importlib.util
import runpy
import json
import os
import re
import subprocess
import sys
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
# By path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()

STAGE = "search-query"
# Also the register record's label (LABEL_RE) and the UI's manifest file name
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
SOURCE_RE = re.compile(r"([0-7][0-9a-hjkmnp-tv-z]{25}):([1-9][0-9]{0,3}(?:,[1-9][0-9]{0,3})*)")
SET_MAX = 200  # clips in one set
SET_SOURCES = 20  # searches in one set
RESULT_MAX = 4 << 20  # bytes of a source's result.json that are read
WAIT_MIN = 5  # minutes for the save's one attempt (seconds in practice)
# The fields that the readers of a search take (pipeline run, the UI, FiftyOne, search show)
HIT_FIELDS = (
    "id",
    "clip_s3",
    "score",
    "caption",
    "caption_model",
    "clip_prefix",
    "camera",
    "camera_set",
    "source",
    "vehicle",
    "rig",
)


def contract(component: str, key: str, region: str) -> str:
    """The SSM contract value in region, or '' when it cannot be read."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def parse(environ) -> tuple[str, list[tuple[str, list[int]]]]:
    """(name, [(search run ID, ranks)]) of NAME and FROM. Refused: a bad name or source, a search or rank twice."""
    name = environ.get("NAME", "")
    if not NAME_RE.fullmatch(name):
        raise RC.Refused(f"NAME={name[:80]!r}: letters, digits and . _ - (a letter or digit first), at most 80")
    words = environ.get("FROM", "").split()
    if len(words) > SET_SOURCES:
        raise RC.Refused(f"FROM: at most {SET_SOURCES} searches in one set")
    if not words:
        raise RC.Refused("FROM: at least one <search run ID>:<rank>[,<rank>…]")
    out = []
    for w in words:
        m = SOURCE_RE.fullmatch(w)
        if not m:
            raise RC.Refused(
                f"FROM: {w[:80]!r} is not <search run ID>:<rank>[,<rank>…] (a lower-case ULID, ranks from 1)"
            )
        ranks = [int(x) for x in m.group(2).split(",")]
        if len(set(ranks)) != len(ranks):
            raise RC.Refused(f"FROM: {m.group(1)} names a rank twice")
        out.append((m.group(1), ranks))
    if len({r for r, _ in out}) != len(out):
        raise RC.Refused("FROM: name each search once (all its ranks after one colon)")
    return name, out


def source_result(store, run_id: str) -> dict:
    """A search's result.json in the data lake. Refused when there is none or it is no search result."""
    key = L.run_folders(STAGE, run_id, "datalake")[0] + "result.json"
    got = store.get(key, limit=RESULT_MAX)
    if got is None:
        raise RC.Refused(f"search {run_id}: no {key} in the data lake ({CLI} search show {run_id})")
    body = got[0]
    if len(body) > RESULT_MAX:
        raise RC.Refused(f"search {run_id}: result.json is larger than {RESULT_MAX >> 20} MiB")
    try:
        doc = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise RC.Refused(f"search {run_id}: result.json is not JSON") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("hits"), list):
        raise RC.Refused(f"search {run_id}: result.json has no hits")
    return doc


def _hit(h: dict) -> dict:
    """The fields of a hit that a set keeps: HIT_FIELDS and the index's tag_* fields."""
    return {k: v for k, v in h.items() if k in HIT_FIELDS or (isinstance(k, str) and k.startswith("tag_"))}


def build(sources: list[tuple[str, list[int]]], results: dict, lake: str, name: str) -> dict:
    """The set's result.json: the named hits in FROM order, a clip once. Refused: a missing rank, a hit that is no
    data lake clip of the layout, more than SET_MAX clips."""
    hits, seen, used = [], set(), []
    for rid, ranks in sources:
        r = results[rid]
        for rank in ranks:
            if rank > len(r["hits"]):
                raise RC.Refused(f"search {rid} has {len(r['hits'])} hit(s), so no rank {rank}")
            h = r["hits"][rank - 1]
            try:
                SG.hit_drive(h, lake)
            except SG.PlanError as e:
                raise RC.Refused(f"search {rid} rank {rank}: {e}") from None
            if h["id"] in seen:
                continue
            seen.add(h["id"])
            hits.append(_hit(h))
        used.append({"run": rid, "ranks": ranks, "query": r.get("query"), "example": r.get("example")})
    if len(hits) > SET_MAX:
        raise RC.Refused(f"the set holds at most {SET_MAX} clips, not {len(hits)}")
    first = results[sources[0][0]]
    return {
        "query": None,
        "example": None,
        "excluded_drive": None,
        "same_drive": False,
        "k": len(hits),
        "mode": None,
        "filter": "",
        "index": first.get("index"),
        "set": {"name": name, "from": used},
        "hits": hits,
        **({"attribution": first["attribution"]} if first.get("attribution") else {}),
    }


def main(argv=None, environ=None, store_factory=None) -> int:
    environ = os.environ if environ is None else environ
    dry = environ.get("DRY_RUN") == "1"
    factory = store_factory or RC.Boto3Store
    rid = rec = None
    try:
        name, sources = parse(environ)
        region = environ.get("REGION", "")
        lake = contract("datalake", "bucket", region)
        if not lake:
            raise RC.Refused(
                f"the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in "
                f"{region or 'the default region'}: PhysicalAiAutoDataLake is not deployed there, or AWS "
                "was not reached (the warning above)"
            )
        store = factory(lake, region)
        results = {rid: source_result(store, rid) for rid, _ in sources}
        doc = build(sources, results, lake, name)
        clips = len(doc["hits"])
        what = f"the set {name!r}: {clips} clip(s) from {len(sources)} search(es)"
        if dry:
            RC.check_clock(store, RC.stages().CLOCK_SKEW_S)
            print(f"[dry-run] would save {what} as a search of its own")
            for h in doc["hits"]:
                print(f"[dry-run]   {h['id']}")
            print(
                f"[dry-run] then: a run ID from scripts/run_catalog.py allocate (the clock check, then the register "
                f"record in s3://{lake}/catalog/runs/), s3://{lake}/runs/stage={STAGE}/dt=<dt>/run_id=<run-id>/"
                "result.json and the final status record (nothing was written)"
            )
            return 0
        sha, dirty = RC._code()
        got = RC.allocate(
            store,
            stage=STAGE,
            job=STAGE,
            region=region,
            launcher="bin/search_save.py",
            command="search save",
            backend="local",
            wait_min=WAIT_MIN,
            max_skew_s=RC.stages().CLOCK_SKEW_S,
            label=name,
            code_sha=sha,
            dirty=dirty,
        )
        rid = got.run_id
        rec, _ = RC.claim(store, STAGE, rid, compute={})
        key = L.run_folders(STAGE, rid, "datalake")[0] + "result.json"
        body = (json.dumps({**doc, "run_id": rid, "backend": "local"}, indent=1, ensure_ascii=False) + "\n").encode()
        try:
            store.put(key, body, if_none_match=True)
        except RC.CatalogError:
            RC.conclude(store, STAGE, rid, attempt=rec["attempt"], succeeded=False)
            raise
        RC.conclude(store, STAGE, rid, attempt=rec["attempt"], succeeded=True)
    except RC.Refused as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except (RC.CatalogError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        # A run that the register holds but no claim took would show as overdue: its cancel ends it
        if rid and rec is None:
            print(f"The run {STAGE}/{rid} stays allocated: {CLI} runs cancel {STAGE}/{rid} ends it", file=sys.stderr)
        return 1
    print(f"saved {what}")
    # A contract: the UI's launch list reads these lines
    print(f"RUN_ID={rid}")
    print(f"RUN_URI=s3://{lake}/{key.rsplit('/', 1)[0]}/")
    print(
        f"next: {CLI} search show {rid} | {CLI} pipeline run --search-run {rid} --k {clips} | on the desktop: "
        f"pai-fiftyone search-load {rid}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
