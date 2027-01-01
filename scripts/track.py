#!/usr/bin/env python3
"""track.py: indexes run.json records in MLflow (the CLI's track log; it runs on the operator machine with the
operator's credentials).

  .venv-tracking/bin/python -I scripts/track.py log --bucket <artifacts-bucket> \
      --tracking-uri <MLflow App ARN | http(s)://127.0.0.1:<port>> [--run <stage>/<run-id>] [--region <gpu-region>] \
      [--lake-bucket <data-lake-bucket> [--lake-region <its-region>]] [--results]

S3 is the source of truth, and MLflow is an index (docs/deploy-and-run.md "Experiment tracking"). The
run.json of one run folder, runs/stage=<stage>/dt=<dt>/run_id=<run-id>/ (stacks/layout.py),
becomes one MLflow run (experiment pai-auto/<stage>, run name = run ID). The facts of the run (ID,
status, times, compute, code and model revisions, params, input and output URIs, attribution) go into tags and
params. Outputs are only S3 URIs (no log_artifact call, no model version). Only the stages in STAGES are tracked.
  - Results (metrics) are logged only when they are allowed. For the App, the owner's SSM
    contract tracking/results ([tools.tracking] results in pai.toml) decides, and --results is refused. For a
    self-hosted server (127.0.0.1 only), --results decides. When results are not allowed, the script does not read
    the result files and logs only pai.results=withheld and the result URIs.
  - The runs come from the status records of catalog/status/ in the data lake (--lake-bucket).
  - Each run is logged once (a run with the same stage, run ID and pai.started is skipped). A withheld run gets only its
    results added when results are allowed. A deleted run is never logged again. pai.results=logged is set last, so
    after a stop the next track log tries again.
  - Roles that run third-party code write run.json and alpagym.log: a record that does not
    match the folder where it was read is not logged. Names use only the characters that MLflow accepts, and numbers
    must be finite. Logs are read as a stream and never written to disk.
  - Output: one line per run (new / results / skip / refused with the reason / failed). No values or environment
    variables are printed.
Exit codes: 0 = done / 1 = a run was refused or failed / 2 = usage or URI error

Standard library only (only log imports mlflow; tests/test_run_manifest.py calls build_record and others directly).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "lineage"))
import alpasim_batch as AB  # noqa: E402  (scripts/; parse_summary)
import alpasim_library as L  # noqa: E402  (scripts/; read_json_s3)
import run_manifest as RM  # noqa: E402  (scripts/lineage/; validate)

CONTRACT_SH = Path(__file__).resolve().parent.parent / "bin" / "lib" / "contract.sh"
# Result files relative to run_uri, read only when results are allowed. alpamayo2edge: the Alpamayo 2 Edge bench
# (docs/design/alpamayo2-edge.md D12)
STAGES = {
    "alpasim": ("aggregate/results-summary.json",),
    "alpagym": ("alpagym.log",),
    "alpamayo2edge": ("result.json",),
}
EXPERIMENT_PREFIX = "pai-auto/"
# A run fact, logged even when results are not allowed; no stage metric can use this name
DURATION = "duration_s"
# The run identity, which create_run sets (log_batch sets the other tags)
IDENTITY_TAGS = ("pai.run_id", "pai.stage", "pai.run_uri", "pai.started")
MAX_VALUE = 6000  # characters per value (pinned mlflow-skinny); longer values end in …
BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
# The names that MLflow accepts
NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/ -]{0,249}")
APP_ARN_RE = re.compile(r"arn:aws[a-z-]*:sagemaker:([a-z0-9-]+):\d{12}:mlflow-app/[A-Za-z0-9-]+")
# A self-hosted server is 127.0.0.1 only, on that host or through an SSM port forward (docs/deploy-and-run.md)
LOOPBACK_RE = re.compile(r"https?://127\.0\.0\.1:\d{1,5}(/\S*)?")
# A Cosmos-RL console line (AlpaGym's logger: [console]): Step: <n>/<N>, Reward Mean: <x>, ..., Iteration time: <t>s.
STEP_RE = re.compile(r"\bStep: (\d{1,18})/\d+, (.*)$")
FIELD_RE = re.compile(r"([A-Za-z][A-Za-z0-9 ]{0,63}): (\S+?)s?\.?")


# --- Decisions (standard library only; the tests call them directly) -------------------------------------------
def check_tracking_uri(uri: str) -> str | None:
    """The region for an App ARN, None for a self-hosted server on 127.0.0.1. Anything else raises ValueError
    (nothing goes to an outside host)."""
    if m := APP_ARN_RE.fullmatch(uri):
        return m.group(1)
    if LOOPBACK_RE.fullmatch(uri):
        return None
    raise ValueError(
        "--tracking-uri: expected the MLflow App ARN (arn:aws:sagemaker:<region>:<account>:mlflow-app/<id>) "
        "or http(s)://127.0.0.1:<port> (a self-hosted server on this host or through an SSM port forward)"
    )


def results_allowed(uri: str, flag: bool, read_switch) -> bool:
    """Can results be logged? For the App: the owner's contract tracking/results (only if read_switch(<region>) is
    "true"; off if missing or unreadable), and --results is refused. For a self-hosted server: --results."""
    region = check_tracking_uri(uri)
    if region is None:
        return flag
    if flag:
        raise ValueError(
            "--results: for the MLflow App the owner decides with [tools.tracking] results in pai.toml "
            "(tracking/results)"
        )
    return read_switch(region) == "true"


def check_record(doc, bucket: str, stage: str, run_id: str, prefix: str | None = None) -> str | None:
    """The reason not to log (None if the record can be logged). A runtime role writes run.json, so only a record
    that matches its own prefix passes. prefix: the run folder where run.json was read (default: its folder in
    the layout)."""
    if not isinstance(doc, dict) or RM.validate(doc):
        return "not a valid run manifest"
    if not RUN_ID_RE.fullmatch(run_id):
        return "unsafe run ID"
    prefix = prefix or L.layout.run_prefix(stage, run_id, "artifacts")
    if doc.get("stage") != stage or doc.get("run_id") != run_id or doc.get("run_uri") != f"s3://{bucket}/{prefix}":
        return "names another run (stage, run_id or run_uri differ from its prefix)"
    if _ms(doc.get("started")) is None:
        return "no start time"
    return None


def identity(run: dict) -> tuple[str, str, str]:
    """The identity of an MLflow run: (stage, run ID, start time). It does not name the folder; the start time
    keeps apart two runs of one run ID."""
    return run["stage"], run["run_id"], run["started"]


def action(existing: dict | None, allowed: bool) -> str:
    """new = log the facts (no run yet, or a run that stopped before set_terminated) / results = only the results for
    a withheld run / skip. existing = {"results": <pai.results>, "deleted": bool, "finished": bool} or None. A
    deleted run is never logged again."""
    if existing is None:
        return "new"
    if existing.get("deleted"):
        return "skip"
    if not existing.get("finished"):
        return "new"
    return "results" if allowed and existing.get("results") == "withheld" else "skip"


def wanted_files(stage: str, allowed: bool) -> tuple[str, ...]:
    """The result files to read (nothing when results are not allowed)."""
    return STAGES[stage] if allowed else ()


def alpagym_metrics(lines) -> list[tuple[str, float, int]]:
    """Step: lines of alpagym.log -> (key, value, step). key is lower case with _ for spaces (Reward Mean ->
    reward_mean). Only finite numbers; for the same (key, step), the last value. It reads a line iterator, so the
    whole log is never in memory."""
    out: dict[tuple[str, int], float] = {}
    for line in lines:
        m = STEP_RE.search(line.rstrip("\r\n"))
        if not m:
            continue
        for part in m.group(2).split(", "):
            f = FIELD_RE.fullmatch(part.strip())
            if not f:
                continue
            try:
                v = float(f.group(2))
            except ValueError:
                continue
            if math.isfinite(v):
                out[(f.group(1).strip().lower().replace(" ", "_"), int(m.group(1)))] = v
    return [(k, v, step) for (k, step), v in out.items()]


def bench_metrics(doc) -> list[tuple[str, float, int]]:
    """The metrics of the Alpamayo 2 Edge bench's result.json: its means (min_ade_m_mean, min_fde_m_mean) and, when
    AlpaJudge scored, the judge block's means and counts as judge_<rb|rf>_<mean|best_mean|scored> (best_mean: the
    best candidate's, the metric contract's rule) and judge_nominal_skipped. Only finite numbers. The score contract of
    each checkpoint is the run.json params judge_rb_contract and judge_rf_contract, which go in with the facts."""
    doc = doc if isinstance(doc, dict) else {}
    out = [(k, doc.get(k)) for k in ("min_ade_m_mean", "min_fde_m_mean")]  # no result.json: a bench that stopped early
    judge = doc.get("judge") if isinstance(doc.get("judge"), dict) else {}
    if judge.get("status") in ("scored", "partial"):
        for kind in ("rb", "rf"):
            block = judge.get(kind) if isinstance(judge.get(kind), dict) else {}
            out += [(f"judge_{kind}_{k}", block.get(k)) for k in ("mean", "best_mean", "scored")]
        out.append(("judge_nominal_skipped", judge.get("nominal_skipped")))
    return [(k, float(v), 0) for k, v in out if _finite(v) is not None]


def build_record(run: dict, files: dict, allowed: bool) -> dict:
    """A run.json that passed check_record -> what goes to MLflow. files = the result files that were read (only
    those of wanted_files)."""
    stage, rid, uri = run["stage"], run["run_id"], run["run_uri"]
    compute = run["compute"] if isinstance(run.get("compute"), dict) else {}
    code = run["code"] if isinstance(run.get("code"), dict) else {}
    tags = {
        "pai.run_id": rid,
        "pai.stage": stage,
        "pai.run_uri": uri,
        "pai.manifest_uri": uri + "run.json",
        "pai.started": run["started"],
        "pai.status": run.get("status"),
        "pai.exit_code": run.get("exit_code"),
        "pai.git_sha": code.get("git_sha"),
        "pai.git_dirty": code.get("git_dirty"),
        **{f"pai.{k}": compute.get(k) for k in ("instance_type", "market", "region", "batch_job_id")},
        "pai.attribution": run.get("attribution"),
        "pai.results": "logged" if allowed else "withheld",
        **{f"pai.result.{f}": uri + f for f in STAGES[stage]},
    }
    # Lineage: the values of one name join with commas. Outputs are prefixes only (run.json keeps the files).
    joined: dict[str, list[str]] = {}

    def add(prefix: str, name, value) -> None:
        if isinstance(name, str) and name and value not in (None, ""):
            joined.setdefault(prefix + name, []).append(str(value))

    for p in _dicts(run.get("parents")):
        add("pai.parent.", p.get("stage"), p.get("run_id"))
    for e in _dicts(run.get("inputs")):
        pin = e.get("version_id") or e.get("revision") or e.get("etag")
        add("pai.input.", e.get("name"), f"{e['uri']}@{pin}" if pin else e["uri"])
    for e in _dicts(run.get("outputs")):
        # Runner code writes run.json, so an output counts only in the run's own folder (as lineage's own_output)
        if e.get("name") != "run_prefix" and str(e["uri"]).endswith("/") and str(e["uri"]).startswith(uri):
            add("pai.output.", e.get("name"), e["uri"])
    for c in _dicts(code.get("components")):
        add("pai.code.", c.get("name"), c.get("git_sha"))
    for mo in _dicts(run.get("models")):
        add("pai.model.", mo.get("name"), mo.get("revision"))
    tags.update({k: ",".join(v) for k, v in joined.items()})
    params = run["params"] if isinstance(run.get("params"), dict) else {}

    metrics = [(DURATION, d, 0)] if (d := _finite(run.get("duration_s"))) is not None else []
    if allowed and stage == "alpasim":
        means, _rows = AB.parse_summary(files.get(STAGES["alpasim"][0]))
        metrics += [(k, float(v), 0) for k, v in (means or {}).items() if k != DURATION]
    elif allowed and stage == "alpagym":
        metrics += [m for m in alpagym_metrics(files.get(STAGES["alpagym"][0]) or ()) if m[0] != DURATION]
    elif allowed and stage == "alpamayo2edge":
        metrics += bench_metrics(files.get(STAGES["alpamayo2edge"][0]))

    names = [*tags, *params, *(m[0] for m in metrics)]
    return {
        "experiment": EXPERIMENT_PREFIX + stage,
        "run_name": rid,
        "start_ms": _ms(run["started"]),
        "end_ms": _ms(run.get("finished")),
        "status": "FINISHED" if run.get("status") == "SUCCEEDED" else "FAILED",
        "tags": {k: _value(v) for k, v in tags.items() if ok_name(k) and _value(v) is not None},
        "params": {k: _value(v) for k, v in params.items() if ok_name(k) and _value(v) is not None},
        "metrics": [m for m in metrics if ok_name(m[0])],
        "dropped": sum(not ok_name(n) for n in names),  # printed as a count only
    }


def ok_name(name) -> bool:
    """Does MLflow accept the name? (MLflow also refuses a name that normalisation changes, such as // or a trailing
    /.)"""
    return isinstance(name, str) and bool(NAME_RE.fullmatch(name)) and posixpath.normpath(name) == name


def _dicts(v) -> list[dict]:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _finite(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _value(v) -> str | None:
    if v is None:
        return None
    s = ("true" if v else "false") if isinstance(v, bool) else str(v)
    return s if len(s) <= MAX_VALUE else s[: MAX_VALUE - 1] + "…"


def _ms(ts) -> int | None:
    """A run.json time (%Y-%m-%dT%H:%M:%SZ) -> epoch milliseconds."""
    try:
        return int(dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    except (TypeError, ValueError):
        return None


# --- AWS and MLflow (the operator's credentials) ------------------------------------------------------------
def contract_switch(region: str) -> str | None:
    """The SSM contract tracking/results in the App's region (None = off if missing or unreadable)."""
    try:
        r = subprocess.run(
            ["bash", str(CONTRACT_SH), "get", "tracking", "results"],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "PAI_REGION": region},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode:
        print(f"note: /pai-auto/tracking/results not readable in {region}: results stay off", file=sys.stderr)
        return None
    return r.stdout.strip()


def status_runs(lake: str, stage: str, region: str | None, want_region: str | None = None) -> list[str] | None:
    """The run ID of each status record of the stage in catalog/status/ of the data lake. The key sets the run ID. A record of another Region than want_region is left out: its
    run folder is in another bucket. None if the listing fails."""
    try:
        out = subprocess.run(
            [
                "aws",
                "s3api",
                "list-objects-v2",
                "--bucket",
                lake,
                "--prefix",
                f"catalog/status/stage={stage}/",
                "--query",
                "Contents[].Key",
                "--output",
                "json",
                *(["--region", region] if region else []),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        ).stdout
        keys = json.loads(out) if out.strip() else []
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    runs = []
    for key in keys or []:
        got = L.layout.parse_key("datalake", key) if isinstance(key, str) else None
        if not got or got["template"] != "status" or got["stage"] != stage:
            continue
        rec = L.read_json_s3(f"s3://{lake}/{key}", region)
        rec = rec if isinstance(rec, dict) else {}
        if want_region and rec.get("region") not in (None, want_region):
            continue
        runs.append(got["run_id"])
    return runs


def s3_lines(uri: str, region: str | None):
    """aws s3 cp <uri> - line by line (in memory only, never to a file). No lines if it cannot be read."""
    with subprocess.Popen(
        ["aws", "s3", "cp", uri, "-", *(["--region", region] if region else [])],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    ) as p:
        yield from p.stdout


def fetch(uri: str, region: str | None):
    return L.read_json_s3(uri, region) if uri.endswith(".json") else s3_lines(uri, region)


def _err(e: Exception) -> str:
    """Only the kind of failure (an exception text can contain values)."""
    return getattr(e, "error_code", None) or type(e).__name__


def _experiment(client, stage: str, view_all) -> tuple[str | None, dict]:
    """The experiment ID (made if missing; None for a deleted experiment) and {identity: existing} of its runs (read
    once)."""
    name = EXPERIMENT_PREFIX + stage
    exp = client.get_experiment_by_name(name)
    if exp is not None and exp.lifecycle_stage != "active":
        return None, {}
    exp_id = exp.experiment_id if exp is not None else client.create_experiment(name)
    existing: dict = {}
    token = None
    while True:
        page = client.search_runs([exp_id], run_view_type=view_all, max_results=1000, page_token=token)
        for r in page:
            key = tuple(r.data.tags.get(t) for t in ("pai.stage", "pai.run_id", "pai.started"))
            deleted = r.info.lifecycle_stage == "deleted"
            if key not in existing or deleted:  # of several MLflow runs per run, a deleted one wins
                existing[key] = {
                    "id": r.info.run_id,
                    "results": r.data.tags.get("pai.results"),
                    "deleted": deleted,
                    "finished": r.info.status != "RUNNING",
                }
        token = page.token
        if not token:
            return exp_id, existing


def run_list(a, stage: str) -> list[str] | None:
    """The run ID of each run of the stage, from the status records of the data lake (None if the listing fails)."""
    return status_runs(a.lake_bucket, stage, a.lake_region, a.region)


def log(a) -> int:
    try:
        allowed = results_allowed(a.tracking_uri, a.results, contract_switch)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not BUCKET_RE.fullmatch(a.bucket):
        print("error: --bucket: not an S3 bucket name", file=sys.stderr)
        return 2
    if not a.run and not a.lake_bucket:
        print(
            "error: --lake-bucket: the status records of its catalog/status/ name the runs (or give --run)",
            file=sys.stderr,
        )
        return 2
    stage_arg, _, rid_arg = (a.run or "").partition("/")
    if a.run and (stage_arg not in STAGES or not RUN_ID_RE.fullmatch(rid_arg)):
        print(f"error: --run: expected <stage>/<run-id>, stage one of {', '.join(STAGES)}", file=sys.stderr)
        return 2
    import mlflow
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param, RunTag, ViewType

    # sagemaker-mlflow signs each request for the global tracking URI, not for the URI of the client
    mlflow.set_tracking_uri(a.tracking_uri)

    # Not the fluent API: it adds tags from the local environment (user name, source path)
    client = MlflowClient(tracking_uri=a.tracking_uri)
    print(f"results: {'logged' if allowed else 'withheld'}")
    bad = False
    for stage in [stage_arg] if a.run else list(STAGES):
        try:
            exp_id, existing = _experiment(client, stage, ViewType.ALL)
        except Exception as e:
            print(f"{stage}: failed ({_err(e)})")
            bad = True
            continue
        if exp_id is None:
            print(
                f"{stage}: refused: the experiment {EXPERIMENT_PREFIX}{stage} is deleted (restore it in the MLflow UI)"
            )
            bad = True
            continue
        found = [rid_arg] if a.run else run_list(a, stage)
        if found is None:
            print(f"{stage}: failed (cannot list the {stage} runs: catalog/status/ of the data lake)")
            bad = True
            continue
        for rid in found:
            if not RUN_ID_RE.fullmatch(rid):
                print(f"{stage}/<unsafe>: refused: unsafe run ID")
                bad = True
                continue
            label = f"{stage}/{rid}"
            try:
                folder = L.layout.run_prefix(stage, rid, "artifacts")
            except ValueError:
                print(f"{label}: refused: not a run ID of the layout")
                bad = True
                continue
            doc = L.read_json_s3(f"s3://{a.bucket}/{folder}run.json", a.region)
            if doc is None:  # a run that still runs, or one whose EXIT trap did not run
                print(f"{label}: skip (no readable run.json)")
                bad = bad or bool(a.run)
                continue
            run_uri = f"s3://{a.bucket}/{folder}"
            reason = check_record(doc, a.bucket, stage, rid, folder)
            if reason:
                print(f"{label}: refused: {reason}")
                bad = True
                continue
            old = existing.get(identity(doc))
            act = action(old, allowed)
            if act == "skip":
                print(f"{label}: skip")
                continue
            rec = build_record(doc, {f: fetch(run_uri + f, a.region) for f in wanted_files(stage, allowed)}, allowed)
            when = rec["end_ms"] or rec["start_ms"] or 0
            try:
                mid = old["id"] if old else None
                if act == "new":
                    if mid is None:
                        mid = client.create_run(
                            exp_id,
                            start_time=rec["start_ms"],
                            run_name=rec["run_name"],
                            tags={**{k: rec["tags"][k] for k in IDENTITY_TAGS}, "pai.results": "withheld"},
                        ).info.run_id
                    client.log_batch(
                        mid,
                        params=[Param(k, v) for k, v in rec["params"].items()],
                        tags=[RunTag(k, v) for k, v in rec["tags"].items() if k != "pai.results"],
                        metrics=[Metric(k, v, when, s) for k, v, s in rec["metrics"] if k == DURATION],
                    )
                    client.set_terminated(mid, rec["status"], end_time=rec["end_ms"])
                if allowed:
                    client.log_batch(
                        mid, metrics=[Metric(k, v, when, s) for k, v, s in rec["metrics"] if k != DURATION]
                    )
                    client.set_tag(mid, "pai.results", "logged")  # last: else the next track log tries again
            except Exception as e:
                print(f"{label}: failed ({_err(e)})")
                bad = True
                continue
            print(f"{label}: {act}" + (f" ({rec['dropped']} names MLflow refuses dropped)" if rec["dropped"] else ""))
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("log", help="index the run.json records of the artifacts bucket in MLflow")
    lg.add_argument("--bucket", required=True, help="Artifacts bucket (artifacts/bucket)")
    lg.add_argument("--tracking-uri", required=True, help="MLflow App ARN or http(s)://127.0.0.1:<port>")
    lg.add_argument("--run", help="<stage>/<run-id> (default: every run of the tracked stages)")
    lg.add_argument("--region", help="region of the artifacts bucket")
    lg.add_argument("--lake-bucket", help="Data lake bucket (datalake/bucket): its catalog/status/ names the runs")
    lg.add_argument("--lake-region", help="region of the data lake bucket [default: the AWS CLI's]")
    lg.add_argument("--results", action="store_true", help="self-hosted server only: also log the results")
    return log(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
