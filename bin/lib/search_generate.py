#!/usr/bin/env python3
"""search_generate.py — plan search-then-generate, and read a Transfer execution for its summary (stdlib only).

Search-then-generate is bin/pipeline-run.sh run with QUERY=… | QUERY_CLIP=… | SEARCH_RUN=… (the CLI's
pipeline run --search-run). The summary is pipeline summary. bin/pipeline-run.sh uses this file on the operator's
machine; it is not deployed to the artifacts bucket.

  search_generate.py plan --result result.json --k K --lake-bucket B --gpu-bucket G [--lake-readable]
      The top K hits of a search query result.json → the Transfer clip URIs in rank order, one per line (stdout).
      The search, and the rank, score, drive and key of each hit, go to stderr. With --lake-readable
      (-c dataLakeRead=true lets the GPU side read the data lake's clips/), the URIs are in the data lake; without it,
      they are the same keys in the artifacts bucket. If any hit is not valid, it prints its name and exits 1.

  search_generate.py keys --bucket B --max N < keys
      The keys of pipeline run --clips clips/…mp4 … (separated by spaces or newlines) →
      s3://B/<key>, one per line (same order; for a duplicate, only the first). bin/pipeline-run.sh picks B
      (docs/search-tools.md "Search, then generate"). A key that is not an .mp4 under clips/, a '..', or more than N
      keys: it prints the name and exits 1.

  search_generate.py execution --describe describe.json --out-dir DIR
      The output of aws stepfunctions describe-execution (pai-auto-transfer) → the name, status, presets, job
      count, search ID and search region, one per line (stdout); DIR/execution.json (for transfer_spec.py aggregate
      --execution); and the clip list of each job in DIR/clips-<i>.txt. It checks the form of every value before the
      value goes into an S3 path. The person who started the execution wrote the input, and the desktop with
      -c desktopTrigger=true can start one too.

bin/pipeline-run.sh runs head-object on the output URIs (does the copy exist?).
"""

import argparse
import functools
import importlib.util
import json
import os
import re
import sys

# CLIP_KEY of containers/search/clip_index.py (group 1: the drive ID). No space: it separates the Transfer CLIPS.
HIT_KEY = re.compile(
    r"clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=([a-z0-9][a-z0-9-]{2,62})/"
    r"window=[1-9][0-9]{0,3}s/clip=[0-9]{6}/[a-z0-9][a-z0-9_-]{0,63}\.mp4"
)
# A key of pipeline run --clips: a hit's form, or any other .mp4 under clips/ of the artifacts bucket
CLIPS_KEY = re.compile(r"clips/[A-Za-z0-9._-]+/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+\.mp4")


EXECUTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,80}")
# A search RUN_ID, as RUN_ID_RE of stacks/layout.py and SEARCH_RUN_RE of bin/search.sh. The tests run this file
# alone, so it does not load layout.py.
SEARCH_RUN_ID = re.compile(r"[0-7][0-9a-hjkmnp-tv-z]{25}")
REGION = re.compile(r"[a-z]{2}(-[a-z]+)+-[0-9]+")
PRESET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")  # as NAME_RE in scripts/transfer_spec.py
DEFAULT_PRESET = "real2real_snow"  # run_transfer.sh's default for an empty preset


class PlanError(Exception):
    pass


@functools.lru_cache(maxsize=1)
def _mask_lines():
    """bin/lib/mask_lines.py next to this file (standard library only)."""
    spec = importlib.util.spec_from_file_location(
        "_pai_search_generate_mask_lines", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mask_lines.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def for_terminal(text: str) -> str:
    """result.json text (an instance that runs the model's remote code writes it) before it reaches the terminal:
    escape sequences and C0 / C1 control characters removed, token-shaped values masked (mask_lines.py)."""
    return _mask_lines().for_terminal(text)


def hit_drive(hit: dict, lake: str) -> str:
    """Hit → drive. clip_s3 must be s3://<lake>/<id> in the data lake, and id must be an .mp4 under clips/."""
    key = hit.get("id") if isinstance(hit, dict) else None
    m = HIT_KEY.fullmatch(key) if isinstance(key, str) else None
    if not m or ".." in key or hit.get("clip_s3") != f"s3://{lake}/{key}":
        clip = hit.get("clip_s3") if isinstance(hit, dict) else hit
        raise PlanError(
            f"hit {key!r} ({clip!r}) is not a data lake clip s3://{lake}/clips/…/clip=<NNNNNN>/<camera>.mp4"
        )
    return m.group(1)


def plan(result: dict, k: int, lake: str, gpu: str, lake_readable: bool) -> tuple[list[str], list[str]]:
    """(the clip URIs, the lines to print).

    An instance that can run the model's remote code wrote result.json. A bad hit means that the result is broken or
    tampered with, so one bad hit stops the whole result.
    """
    hits = result.get("hits")
    if not isinstance(hits, list) or not hits:
        raise PlanError("the search has no hits")
    saved_k = result.get("k")
    if not isinstance(saved_k, int) or k > saved_k:
        raise PlanError(f"K={k} is above the saved search's k={saved_k}: search again with K={k} or more")
    example, excluded = result.get("example"), result.get("excluded_drive")
    seen, drives = set(), []
    for h in hits:
        d = hit_drive(h, lake)
        # Check again the rules that query.py applied.
        if h["id"] in seen or (example and h["id"] == example) or (excluded and d == excluded):
            raise PlanError(
                f"hit {h['id']!r} breaks the saved search (a duplicate, the example or its drive {excluded!r})"
            )
        seen.add(h["id"])
        drives.append(d)
    # mode filter has no ranking: its hits are the first matches in clip key order
    unranked = result.get("mode") == "filter"
    if result.get("query"):
        what = f"query {result.get('query')!r}"
    elif unranked:
        what = f"the filter alone ({result.get('matched')} matching, in clip key order)"
    else:
        what = f"example {example} (excluded drive: {excluded or '- (SAME_DRIVE=1)'})"
    lines = [
        f"search: {what}  mode={result.get('mode')}  filter={result.get('filter') or '-'}  k={saved_k}",
        "clips from "
        + ("the data lake ([storage] data_lake_read = true)" if lake_readable else f"s3://{gpu}/ (the same keys)")
        + ":",
    ]
    uris = []
    for rank, (h, d) in enumerate(zip(hits[:k], drives), 1):
        score = h.get("score")
        score = f"{score:.4f}" if isinstance(score, (int, float)) else "-"
        lines.append(f"  {rank:2d}. score={score}  drive={d}  {h['id']}")
        uris.append(f"s3://{lake if lake_readable else gpu}/{h['id']}")
    if len(hits) < k:
        lines.append(f"note: the search returned {len(hits)} hit(s), fewer than K={k}")
    if len(hits) > k:
        lines.append(f"note: {len(hits) - k} hit(s) {'after' if unranked else 'ranked below'} K={k} are not used")
    return uris, lines


def clip_keys(keys: list[str], bucket: str, k_max: int) -> list[str]:
    """CLIPS keys → s3://<bucket>/<key> (same order; for a duplicate, only the first).

    A key must have the form of a hit (HIT_KEY) or of CLIPS_KEY, with no '..'.
    """
    out: list[str] = []
    for key in keys:
        if not (HIT_KEY.fullmatch(key) or CLIPS_KEY.fullmatch(key)) or ".." in key:
            raise PlanError(f"CLIPS: {key!r} is not a clip key clips/<drive>/…/<clip>.mp4 (no s3://, no ..)")
        if key not in out:
            out.append(key)
    if not out:
        raise PlanError("CLIPS has no clip keys")
    if len(out) > k_max:
        raise PlanError(
            f"CLIPS takes at most {k_max} clip keys ({len(out)} given): pass a prefix CLIPS=clips/<drive>/ for more"
        )
    return [f"s3://{bucket}/{k}" for k in out]


def execution(desc: dict) -> tuple[dict, list[str], list[list[str]]]:
    """describe-execution → (the content of execution.json, the values to print, the clips of each job)."""
    name, status = desc.get("name"), desc.get("status")
    if not (
        isinstance(name, str)
        and EXECUTION_NAME.fullmatch(name)
        and isinstance(status, str)
        and re.fullmatch(r"[A-Z_]{1,32}", status)
    ):
        raise PlanError("describe-execution has no valid name / status")
    try:
        inp = json.loads(desc.get("input") or "{}")
    except ValueError as e:
        raise PlanError(f"{name}: the execution input is not JSON ({e})") from e
    jobs = inp.get("jobs") if isinstance(inp, dict) else None
    if not isinstance(jobs, list) or not all(isinstance(j, dict) for j in jobs):
        raise PlanError(f"{name}: the execution input has no job list (not a pai-auto-transfer input)")
    presets = [p for p in re.split(r"[,\s]+", str(inp.get("preset") or DEFAULT_PRESET)) if p]
    if not presets or not all(PRESET_NAME.fullmatch(p) for p in presets):
        raise PlanError(f"{name}: invalid preset in the execution input")
    search = inp.get("search")
    if search is not None:
        if not (
            isinstance(search, dict)
            and isinstance(search.get("run"), str)
            and SEARCH_RUN_ID.fullmatch(search["run"])
            and isinstance(search.get("region"), str)
            and REGION.fullmatch(search["region"])
        ):
            raise PlanError(
                f'{name}: the execution input\'s search must be {{"run": "<run-id>", "region": "<region>"}}'
            )
        search = {"run": search["run"], "region": search["region"]}
    clips = []
    for j in jobs:
        # An NCore job has one clip ID. The clip lists count the samples of the failed jobs.
        c = j.get("clip_id") if j.get("input") == "ncore" else j.get("clips")
        clips.append(c.split() if isinstance(c, str) else [])
    doc = {
        "name": name,
        "status": status,
        "start": desc.get("startDate"),
        "stop": desc.get("stopDate"),
        **({"search": search} if search else {}),
    }
    info = [
        name,
        status,
        ",".join(presets),
        str(len(jobs)),
        (search or {}).get("run", ""),
        (search or {}).get("region", ""),
    ]
    return doc, info, clips


def cmd_execution(a) -> int:
    with open(a.describe, encoding="utf-8") as f:
        desc = json.load(f)
    if not isinstance(desc, dict):
        raise PlanError("describe-execution output is not a JSON object")
    doc, info, clips = execution(desc)
    with open(f"{a.out_dir}/execution.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    for i, c in enumerate(clips):
        with open(f"{a.out_dir}/clips-{i}.txt", "w", encoding="utf-8") as f:
            f.writelines(f"{x}\n" for x in c)
    print("\n".join(info))
    return 0


def cmd_plan(a) -> int:
    with open(a.result, encoding="utf-8") as f:
        result = json.load(f)
    if not isinstance(result, dict):
        raise PlanError("result.json is not a JSON object")
    uris, lines = plan(result, a.k, a.lake_bucket, a.gpu_bucket, a.lake_readable)
    print("\n".join(for_terminal(x.replace("\n", " ")) for x in lines), file=sys.stderr)
    print("\n".join(uris))
    return 0


def cmd_keys(a) -> int:
    print("\n".join(clip_keys(sys.stdin.read().split(), a.bucket, a.max)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--result", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--lake-bucket", required=True)
    p.add_argument("--gpu-bucket", required=True)
    p.add_argument("--lake-readable", action="store_true")
    p.set_defaults(fn=cmd_plan)
    p = sp.add_parser("keys")
    p.add_argument("--bucket", required=True)
    p.add_argument("--max", type=int, required=True)
    p.set_defaults(fn=cmd_keys)
    p = sp.add_parser("execution")
    p.add_argument("--describe", required=True)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_execution)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (PlanError, OSError, ValueError) as e:
        print(f"ERROR: {for_terminal(str(e))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
