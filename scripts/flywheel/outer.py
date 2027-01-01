#!/usr/bin/env python3
"""The scheduled Outer loop of Flywheel Ops (docs/orchestration.md), run twice per execution by the machine's Fargate
job: `OUTER_ID=<execution ID> python3 -I scripts/flywheel/outer.py plan | conclude`. plan runs the approved Policy's
regression library again against its evidence batch. conclude mines that batch, closes the cycle (LOOP=outer) and
notifies the Ops topic. The review of the failures, reconstruction and training stay the operator's.

Env: OUTER_ID (the execution's UUID), BUCKET (artifacts), REGION (or AWS_REGION), CATALOG_BUCKET and CATALOG_REGION
(the data lake), MAX_LAUNCHES and MAX_PARALLEL (plan), TOPIC_ARN (conclude, optional). Standard library, boto3 and the
aws CLI. It prints IDs, states and counts only (R-CONF). Exit codes: 0 done, 1 an AWS call or a write failed,
2 refused (nothing was written).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load("_pai_outer_batch", "scripts/alpasim_batch.py")
FLY = _load("_pai_outer_flywheel", "bin/flywheel.py")  # mine_run and cycle_run: the operator's own runs
RC, FW, RD = FLY.RC, FLY.FW, FLY.RD
L, ST = FW.LAYOUT, RC.stages()
KIND, BATCH, MINE = ST.LIBRARY_KIND, "alpasim-batch", FLY.MINE
LABEL = "flywheel-outer"  # the launches' RunLabel cost tag and the pipeline record's label
LAUNCHER, COMMAND = "scripts/flywheel/outer.py", "flywheel outer"
STATE = "flywheel-outer"  # state/flywheel-outer/<id>.json: the plan that the machine reads
STATE_V = 1
ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")  # States.UUID()
RECORDS_MAX = 1000  # registry records that the plan reads
JSON_MAX = 1 << 20


class Refused(Exception):
    """A reason not to plan or conclude (nothing was written). The text is one line."""


def state_key(outer_id: str) -> str:
    """state/flywheel-outer/<id>.json of the artifacts bucket."""
    if not ID_RE.fullmatch(outer_id or ""):
        raise Refused(f"OUTER_ID={str(outer_id)[:80]!r}: the ID of the Outer loop's execution (a UUID)")
    return L.key_for("state", path=f"{STATE}/{outer_id}.json")


def _json(store, key: str):
    got = store.get(key, limit=JSON_MAX)
    if got is None:
        return None
    try:
        return json.loads(got[0])
    except ValueError:
        return None


def approved_policy(store) -> dict:
    """The newest approval of a Policy whose evidence is a PASS or GO alpasim-batch of its own library file (not
    "other"): the regression library that the Outer loop runs again. Refused when there is none."""
    best = None
    for key in store.keys(L.registry_prefix(), limit=RECORDS_MAX):
        if not key.endswith("/record.json"):
            continue
        rec = _json(store, key)
        if FW.record_errors(rec, key) or rec.get("role") != "policy" or rec.get("state") != "approved":
            continue
        for ev in rec["events"]:
            if not isinstance(ev, dict) or ev.get("state") != "approved":
                continue
            for e in ev.get("evidence") or []:
                stage, _, rid = str((e or {}).get("run") or "").partition("/")
                if (
                    stage == BATCH
                    and L.RUN_ID_RE.fullmatch(rid)
                    and e.get("verdict") in FW.PASSING
                    and not e.get("other")
                ):
                    got = (str(ev.get("at") or ""), rid, rec)
                    if best is None or got[:2] > best[:2]:
                        best = got
    if best is None:
        raise Refused(
            "no approved Policy has a PASS or GO batch of its library as its evidence: approve one with "
            f"`{FLY.CLI} flywheel registry approve COMPONENT VERSION --evidence {BATCH}/RUN_ID` (the plan)"
        )
    at, rid, rec = best
    ref = rec.get("values_ref") if isinstance(rec.get("values_ref"), dict) else {}
    return {
        "component": rec["component"],
        "version_key": rec["version_key"],
        "alpagym_run": ref.get("run"),
        "batch": rid,
        "approved_at": at,
    }


def _env_int(environ, name: str, low: int, high: int) -> int:
    v = environ.get(name, "")
    if not v.isdigit() or not low <= int(v) <= high:
        raise Refused(f"{name}={v[:20]!r}: a whole number of {low} to {high}")
    return int(v)


def plan(here, lake, region: str, environ) -> int:
    outer_id = environ.get("OUTER_ID", "")
    key = state_key(outer_id)
    most = _env_int(environ, "MAX_LAUNCHES", 1, ST.LIBRARY_MAX_LAUNCHES)
    par = _env_int(environ, "MAX_PARALLEL", 1, ST.LIBRARY_MAX_PARALLEL)
    if here.store.get(key) is not None:
        raise Refused(f"s3://{here.name}/{key} is there: this execution was planned already")
    pol = approved_policy(here.store)
    print(
        f"approved Policy {pol['component']} {pol['version_key'][:12]} ({pol['alpagym_run'] or 'no AlpaGym run'}): "
        f"its evidence {BATCH}/{pol['batch']} is the baseline"
    )
    with tempfile.TemporaryDirectory(prefix="pai-outer-") as d:
        try:
            src = B.fetch_baseline(pol["batch"], here.name, region, Path(d) / "approved")
            copies = [p for p in src.glob("batch.*") if p.suffix.lower() in B.BATCH_SUFFIXES]
            if len(copies) != 1:
                raise ValueError(f"{BATCH}/{pol['batch']}: expected one copy of the library that ran")
            copy, split = copies[0], (src / "split.csv" if (src / "split.csv").is_file() else None)
            items = B.load_batch(copy)
            runs = B.expand(items)
            library = B.load_library(copy, items, runs, split)
            B.resolve_candidates(runs, here.name, region)  # a Policy candidate's candidate.json
            if library is None or not library.get("policy"):
                raise ValueError(f"{BATCH}/{pol['batch']} ran no library with a gate_policy: no relative gate")
            B.print_plan(runs, library, copy)
            B.check_baseline(B.load_baseline(src), library, library["sha256"], pol["batch"])
            if len(runs) > most:
                raise ValueError(f"{len(runs)} launches, more than [tools.flywheel] schedule_max_launches {most}")
            B.check_scenes(library, here.name, region)
        except (OSError, ValueError) as e:
            raise Refused(str(e)) from None
        B.resolve_repackaged(runs, here.name)
        inp = {
            "batch_file": "batch" + copy.suffix.lower(),
            "baseline": pol["batch"],
            "canary": True,
            "max_parallel": par,
            "launches": [{"params": B.launch_env(r), "types": r["types"].split()} for r in runs],
        }
        try:
            checked = ST.validate_pipeline(KIND, inp)
        except ST.InvalidInput as e:
            raise Refused(str(e)) from None
        print(
            f"{len(runs)} launch(es) of pai-auto-stage-alpasim on ec2, {checked['max_parallel']} at a time after the "
            f"canary: {checked['rounds']} round(s)"
        )
        pid = L.new_run_id()  # the pipeline's first, then its runs' (their order in time)
        ids = {c["key"]: L.new_run_id() for c in RC.pipeline_children(KIND, inp)}
        sha, dirty = RC._code()
        RC.allocate_pipeline(
            lake.store,
            KIND,
            inp,
            pipeline_id=pid,
            ids=ids,
            region=region,
            launcher=LAUNCHER,
            command=COMMAND,
            wait_of=lambda job, backend: RC.run_wait_min(ST, job, backend),
            max_skew_s=ST.CLOCK_SKEW_S,
            label=LABEL,
            code_sha=sha,
            dirty=dirty,
        )
        sfn_inp = RC.with_run_ids(KIND, inp, ids, LABEL)
        folder = L.run_prefix(BATCH, ids["batch"], "artifacts")
        launches = {"batch_file": inp["batch_file"], "baseline": inp["baseline"], "launches": sfn_inp["launches"]}
        doc = {
            "v": STATE_V,
            "id": outer_id,
            "pipeline": pid,
            "batch": ids["batch"],
            "policy": pol,
            "name": RC.execution_name(KIND, pid),
            "input": sfn_inp,
        }
        try:  # the machine's input last
            here.store.put(folder + inp["batch_file"], copy.read_bytes(), if_none_match=True)
            if split is not None:
                here.store.put(folder + "split.csv", split.read_bytes(), if_none_match=True)
            here.store.put(
                folder + B.LIBRARY_PLAN, json.dumps(launches, separators=(",", ":")).encode(), if_none_match=True
            )
            here.store.put(key, json.dumps(doc, separators=(",", ":")).encode(), if_none_match=True)
        except Exception:
            rec, _ = RC.read_pipeline(lake.store, pid)
            RC.cancel_unstarted(
                lake.store, RC.pipeline_runs(pid, rec["steps"]), reason="never started: the Outer loop's plan failed"
            )
            raise
    print(f"pipeline {pid}: batch run {BATCH}/{ids['batch']}, s3://{here.name}/{folder}")
    print(f"plan: s3://{here.name}/{key} (the input of {RC.execution_name(KIND, pid)})")
    return 0


def notice(state: dict, mine: tuple, cycle: tuple) -> tuple[str, str]:
    """(subject, message) of the Ops topic's notice: run IDs, states and counts (R-CONF: no metric value)."""
    (mid, failures), (cid, cy) = mine, cycle
    scenes = failures["scenes"]
    train = sum(s.get("training") is True for s in scenes)
    ev = cy["evaluation"]
    verdict = ev["verdict"] or next((b["verdict"] for b in ev["batches"]), None) or "no verdict"
    pol, cli = state["policy"], FLY.CLI
    lines = [
        f"Flywheel Outer loop {state['id']}: {verdict}",
        f"Policy {pol['component']} {pol['version_key'][:12]} ({pol['alpagym_run'] or '-'}), "
        f"{len(state['input']['launches'])} launch(es)",
        f"batch {BATCH}/{state['batch']} against {BATCH}/{pol['batch']} (the approval's evidence): {verdict}",
        f"failures {MINE}/{mid}: {len(scenes)} scene(s) with a failure, {train} may train",
        f"cycle {FLY.CYCLE}/{cid}: {len(cy['changed'])} change(s) against the baseline ({cy['diff'] or '-'})",
        f"next: {cli} flywheel review {MINE}/{mid} --keep SCENE --drop SCENE:REASON (the plan) | {cli} ui (the values)",
    ]
    return f"pai-auto Flywheel Outer loop: {verdict}"[:100], "\n".join(lines)


def conclude(here, lake, region: str, environ, sns=None) -> int:
    outer_id = environ.get("OUTER_ID", "")
    key = state_key(outer_id)
    state = _json(here.store, key)
    if not (
        isinstance(state, dict)
        and state.get("v") == STATE_V
        and state.get("id") == outer_id
        and L.RUN_ID_RE.fullmatch(str(state.get("batch")))
        and L.RUN_ID_RE.fullmatch(str(state.get("pipeline")))
    ):
        raise Refused(f"s3://{here.name}/{key}: no plan of this execution")
    batch, pid = state["batch"], state["pipeline"]
    base = state["input"]["baseline"]
    got = FLY.mine_run(here, lake, region, {"SOURCE": f"{BATCH}/{batch}"}, False)
    records = [_json(here.store, L.run_prefix(BATCH, r, "artifacts") + "run.json") for r in (base, batch)]
    diff = ""
    if all(isinstance(r, dict) for r in records):
        d = RD.diff_records(*records)
        diff = json.dumps({"changed": d["changes"], "verdict": d["verdict"]}, separators=(",", ":"))
        print(f"runs diff {BATCH}/{base} {BATCH}/{batch}: {d['line']}")
    cy = FLY.cycle_run(
        here,
        lake,
        region,
        {"CYCLE_RUNS": f"{BATCH}/{batch} {MINE}/{got[0]}", "PIPELINE": pid, "DIFF": diff, "LOOP": "outer"},
        False,
    )
    subject, message = notice(state, got, cy)
    print(message)
    topic = environ.get("TOPIC_ARN", "")
    if topic:
        (sns or _client("sns", region)).publish(TopicArn=topic, Subject=subject, Message=message)
    return 0


def _client(service: str, region: str):
    import boto3

    return boto3.client(service, region_name=region)


def main(argv=None, environ=None, store_factory=None, sns=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    verb = argv[0] if len(argv) == 1 else ""
    if verb not in ("plan", "conclude"):
        print("usage: outer.py plan | conclude (the env of the module doc)", file=sys.stderr)
        return 2
    region = environ.get("REGION") or environ.get("AWS_REGION", "")
    bucket, lake_bucket = environ.get("BUCKET", ""), environ.get("CATALOG_BUCKET", "")
    lake_region = environ.get("CATALOG_REGION", "")
    if not (region and bucket and lake_bucket and lake_region):
        print("ERROR: outer.py needs BUCKET, REGION, CATALOG_BUCKET and CATALOG_REGION", file=sys.stderr)
        return 2
    factory = store_factory or FLY.Store
    here = FLY.Bucket(factory(bucket, region), bucket)
    lake = FLY.Bucket(factory(lake_bucket, lake_region), lake_bucket)
    # the mine and cycle records name this job, as the batch's do
    FLY.RUNNER = {"launcher": LAUNCHER, "backend": "sfn-batch", "compute": B._job_compute(environ)}
    try:
        if verb == "plan":
            return plan(here, lake, region, environ)
        return conclude(here, lake, region, environ, sns)
    except (Refused, RC.Refused, FW.Refused, FLY.CY.Refused, ValueError) as e:
        print(f"ERROR: {e} (nothing was written)", file=sys.stderr)
        return 2
    except (FLY.Unsaved, RC.CatalogError) as e:
        print(f"ERROR: {str(e)[:300]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
