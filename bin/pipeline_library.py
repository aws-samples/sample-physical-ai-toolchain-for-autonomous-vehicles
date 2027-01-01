#!/usr/bin/env python3
"""pipeline_library.py — the CLI's `pipeline library`: a scenario library's batch on the state machine
pai-auto-alpasim-library of PhysicalAiAutoOrchestration (docs/orchestration.md).

  LIBRARY=<library.yaml> [BASELINE=<batch run ID>] [REUSE=<batch run ID> [INCLUDE_DETERMINISTIC=1]] [MAX_PARALLEL=N] \
      [NO_CANARY=1] [CPU_DECODE=1] [RUN_TAG=<label>] [REGION=<gpu region>] [SRC_REGION=<data lake region>] [DRY_RUN=1] \
      python3 -I bin/pipeline_library.py

The launches run the deployed scripts and the Report job expands the library again after them, so the deployed
pins.env of PhysicalAiAutoBase and the Report job's code digest must be the checkout's. The first launch runs alone
(the canary) unless NO_CANARY=1. REUSE keeps the launches of that earlier batch that ended OK and runs the others,
except one that failed on the scene's data, unless INCLUDE_DETERMINISTIC=1. A start that fails after the records
closes them as cancelled. A library of set train gets no gates and no verdict. It runs with the operator's
credentials. Exit codes: 0 started (or the plan passed), 1 an AWS call failed, 2 refused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LM = _load("pai_lake_machine", "bin/lake_machine.py")
B = _load("pai_alpasim_batch", "scripts/alpasim_batch.py")
RC, CLI = LM.RC, LM.CLI
L, ST = RC.L, RC.stages()
KIND = ST.LIBRARY_KIND
LAUNCHER, COMMAND = "bin/pipeline_library.py", "pipeline library"
DEFAULT_PARALLEL = 2
PINS_KEY = "code/scripts/pins.env"  # PhysicalAiAutoBase's: what the launches read
REPORT_KEY = f"{KIND}-report-sha256"  # orchestration/<key>: the digest of the Report job's code
SLOTS = "orchestrationMaxRunning"  # the runner Lambda's slots: each launch of the Map takes one


class Refused(Exception):
    """A start that this launcher refuses before any write."""


def library_plan(env, bucket: str, region: str) -> tuple[Path, dict, dict]:
    """(library file, library, execution input without run IDs), after the plan and its checks."""
    path = Path(env.get("LIBRARY", ""))
    if not path.is_file() or path.suffix.lower() not in B.BATCH_SUFFIXES:
        raise Refused(f"LIBRARY={str(path)[:200]!r}: a scenario library file (.yaml, .yml, .csv or .json)")
    try:
        items = B.load_batch(path)
        runs = B.expand(items)
        library = B.load_library(path, items, runs)
        B.resolve_candidates(runs, bucket, region)
    except (OSError, ValueError) as e:
        raise Refused(f"{path.name}: {e}") from None
    if library is None:
        raise Refused(f"{path.name} has no library: block: an ordinary batch runs with `{CLI} launch alpasim-batch`")
    B.print_plan(runs, library, path, B.scene_tracks(library, bucket, region))
    base = env.get("BASELINE", "")
    if base and not library.get("policy"):
        raise Refused("BASELINE needs a library with a gate_policy: block (docs/nurec-alpasim-extras.md §4)")
    if base and not L.RUN_ID_RE.fullmatch(base):
        raise Refused(
            f"BASELINE={base[:80]!r}: the run ID of a batch (the Report job reads its folder); a local folder "
            f"is for `{CLI} launch alpasim-batch --report`"
        )
    based = None
    try:
        B.check_scenes(library, bucket, region)
        if base:
            with tempfile.TemporaryDirectory(prefix="pai-library-baseline-") as d:
                based = B.load_baseline(B.fetch_baseline(base, bucket, region, Path(d)))
                B.check_baseline(based, library, library["sha256"], base)
            print(f"baseline {base}: the same library file, split seal and metric contract")
    except (OSError, ValueError) as e:
        raise Refused(f"{path.name}: {e}") from None
    B.resolve_repackaged(runs, bucket)
    reuse, todo = None, runs
    if env.get("REUSE"):
        if not L.RUN_ID_RE.fullmatch(env["REUSE"]):
            raise Refused(f"REUSE={env['REUSE'][:80]!r}: the run ID of a batch of this library")
        try:
            got = B.plan_reuse(
                env["REUSE"],
                runs,
                library,
                B._sha256(path),
                bucket=bucket,
                region=region,
                harness=None,
                include_deterministic=env.get("INCLUDE_DETERMINISTIC") == "1",
            )
            if based is not None:  # a baseline that ran a reused launch would pair it with itself
                B.check_independent(based, [x["run_id"] for x in got["reused"]], base)
        except (OSError, ValueError) as e:
            raise Refused(f"{path.name}: REUSE: {e}") from None
        print("\n".join(B.reuse_lines(got, runs)))
        reuse = {"batch": got["batch"], "reused": got["reused"], "skipped": got["skipped"]}
        todo = [r for r in runs if r["n"] in got["run"]]
    elif env.get("INCLUDE_DETERMINISTIC") == "1":
        raise Refused("INCLUDE_DETERMINISTIC goes with REUSE")
    par = env.get("MAX_PARALLEL") or str(DEFAULT_PARALLEL)
    if not par.isdigit() or int(par) < 1:
        raise Refused(f"MAX_PARALLEL={par[:20]!r}: a whole number of 1 or more")
    decode = {"CPU_DECODE": "1"} if env.get("CPU_DECODE") == "1" else {}  # every launch, as in alpasim_batch.py
    inp = {
        "batch_file": "batch" + path.suffix.lower(),
        "baseline": base,
        "canary": env.get("NO_CANARY") != "1",
        "max_parallel": int(par),
        "launches": [{"params": {**B.launch_env(r), **decode}, "types": r["types"].split()} for r in todo],
        **({"reuse": reuse} if reuse else {}),
    }
    try:
        checked = ST.validate_pipeline(KIND, inp)
    except ST.InvalidInput as e:
        raise Refused(str(e)) from None
    n, par = len(todo), checked["max_parallel"]
    slots = runner_slots(env)
    if par > slots:
        raise Refused(
            f"MAX_PARALLEL={par}: more than the {slots} runner slots ([stages.orchestration] max_running): "
            "a launch that waits for a slot past the TooManyRunners retries fails without a start"
        )
    first = (
        f"; the canary: launch {todo[0]['n']} alone, the other {n - 1} after it SUCCEEDED with metrics"
        if inp["canary"] and n > 1
        else ""
    )
    each = ST.max_wait_min("alpasim", world_model=False)  # as _validate_library: a scenario renders with nurec
    print(
        f"{n} launch(es) of pai-auto-stage-alpasim on ec2, {par} at a time{first}: {checked['rounds']} round(s) of "
        f"up to {each} min (the execution's limit: {ST.LIBRARY_EXECUTION_HOURS} h)"
    )
    return path, library, inp


def runner_slots(env) -> int:
    """The runner Lambda's slots of the effective settings, read as bin/data_upload.py does."""
    cfg = runpy.run_path(str(ROOT / "stacks/config.py"))
    s = cfg["BY_CTX"][SLOTS]
    try:
        v = cfg["effective"](ROOT, env).get(SLOTS)
        return cfg["default"](s) if v in (None, "") else cfg["coerce"](s, v)
    except ValueError as e:  # ConfigError too
        raise Refused(f"the settings: {e}") from None


def require_report_code(region: str) -> None:
    """Refused when the deployed Report job's code digest is not the checkout's: that job would refuse to gate."""
    got = LM.find("orchestration", REPORT_KEY, region)
    if got != ST.library_report_sha256(ROOT):
        raise Refused(
            f"the Report job's code (scripts/alpasim_batch.py and the files it loads) changed since "
            f"PhysicalAiAutoOrchestration was deployed: run `{CLI} infra deploy PhysicalAiAutoOrchestration` "
            f"(orchestration/{REPORT_KEY} {'holds another digest' if got else 'is missing'})"
        )


def require_pins(s3, bucket: str) -> None:
    """The launches run the deployed code/scripts/ of PhysicalAiAutoBase: the pins rule of a direct launch."""
    LM.require_pins_at(s3, bucket, PINS_KEY, "PhysicalAiAutoBase", "a launch of the batch")


def require_licences(env, region: str, launches: list[dict]) -> None:
    """pai_launch_check before billing, once for each input that decides which licences a launch reads
    (stages.HF_REPOS_SOME_INPUTS)."""
    regions = dict.fromkeys(("PAI_REGION", "AWS_REGION", "AWS_DEFAULT_REGION"), region)
    seen = set()
    for x in launches:
        given = {k: x["params"].get(k, "") for k in ("RENDERER", "DRIVER", "SCENE_IDS")}
        key = (given["RENDERER"], given["DRIVER"], bool(given["SCENE_IDS"]))
        if key in seen:
            continue
        seen.add(key)
        # the arguments go as "$@", never as shell text
        # nosemgrep: dangerous-subprocess-use-audit - a fixed script, only the environment differs
        got = subprocess.run(
            ["bash", "-c", '. bin/lib/contract.sh && . bin/lib/secrets.sh && pai_launch_check "$@"', "library"]
            + [f"{CLI} {COMMAND}", "alpasim"],
            cwd=ROOT,
            env={**env, **regions, **given},
        )
        if got.returncode:
            raise Refused(f"the check before billing stopped the batch (above): driver {given['DRIVER']}")


def allocate(inp: dict, lake: str, lake_region: str, region: str, label: str | None) -> tuple[str, dict]:
    """(pipeline ID, the input with its run IDs) from scripts/run_catalog.py pipeline."""
    args = [
        "pipeline",
        "--kind",
        KIND,
        "--bucket",
        lake,
        "--lake-region",
        lake_region,
        "--region",
        region,
        "--launcher",
        LAUNCHER,
        "--command",
        COMMAND,
        "--require-register",
        *(["--label", label] if label else []),
    ]
    # nosemgrep: dangerous-subprocess-use-audit - sys.executable with this checkout's run_catalog.py, no shell
    got = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts/run_catalog.py"), *args],
        input=json.dumps(inp),
        capture_output=True,
        text=True,
    )
    sys.stderr.write(got.stderr)
    lines = got.stdout.strip().splitlines()
    if got.returncode or len(lines) != 2 or not L.RUN_ID_RE.fullmatch(lines[0]):
        raise RuntimeError("scripts/run_catalog.py gave no pipeline ID (above): nothing started")
    return lines[0], json.loads(lines[1])


def put_once(s3, bucket: str, key: str, body: bytes) -> None:
    """One file of the batch's folder, If-None-Match: a run folder is written once."""
    RC.Boto3Store(bucket, "", client=s3).put(key, body, if_none_match=True)


def run(env, clients) -> int:
    region = env.get("REGION", "")
    bucket = LM.find("artifacts", "bucket", region)
    if not bucket:
        raise Refused(f"no PhysicalAiAutoArtifacts in {region or 'this region'}")
    path, library, inp = library_plan(env, bucket, region)
    arn = LM.find("orchestration", f"{KIND}-state-machine-arn", region)
    if not arn:
        raise Refused(
            f"no pai-auto-alpasim-library state machine in {region or 'this region'}: set [stages."
            f"orchestration] enabled = true in pai.toml, then `{CLI} infra deploy PhysicalAiAutoOrchestration`"
        )
    require_report_code(region)
    s3 = clients("s3", region)
    require_pins(s3, bucket)
    lake_region = env.get("SRC_REGION") or region
    lake = LM.find("datalake", "bucket", lake_region)
    if not lake:
        raise Refused(
            f"no PhysicalAiAutoDataLake in {lake_region or 'this region'} (SRC_REGION): a start needs its records"
        )
    label = env.get("RUN_TAG") or None
    split = library["split"]
    files = [inp["batch_file"], *(["split.csv"] if split else []), B.LIBRARY_PLAN]
    report = (
        f"gates.json and run.json, no verdict: set {split['set']}, mine it"
        if B.L.is_train(library)
        else "gates.json, the relative gate, run.json"
    )
    print(
        f"state machine: {arn.rsplit(':', 1)[-1]}: Expand, the canary, the Map of the launches, then the Report job "
        f"on Batch ({report}; its log prints no value: states and counts)"
    )
    if env.get("DRY_RUN") == "1":
        print(
            f"dry run: would allocate the pipeline, the batch's run ID and {len(inp['launches'])} launch run IDs "
            f"(scripts/run_catalog.py pipeline: records in s3://{lake}/catalog/), write {', '.join(files)} into the "
            f"batch's folder s3://{bucket}/runs/stage=alpasim-batch/…/, then start the execution "
            f"{KIND}-<pipeline ID>; nothing written"
        )
        return 0
    require_licences(env, region, inp["launches"])
    pid, sfn_inp = allocate(inp, lake, lake_region, region, label)
    rid = sfn_inp["run_ids"]["batch"]
    folder = L.run_prefix("alpasim-batch", rid, "artifacts")
    plan = {
        "batch_file": sfn_inp["batch_file"],
        "baseline": sfn_inp["baseline"],
        "launches": sfn_inp["launches"],
        **({"reuse": sfn_inp["reuse"]} if "reuse" in sfn_inp else {}),
    }
    try:
        put_once(s3, bucket, folder + inp["batch_file"], path.read_bytes())
        if split:
            put_once(s3, bucket, folder + "split.csv", Path(split["path"]).read_bytes())
        put_once(s3, bucket, folder + B.LIBRARY_PLAN, json.dumps(plan, separators=(",", ":")).encode())
        x = clients("stepfunctions", region).start_execution(
            stateMachineArn=arn, name=RC.execution_name(KIND, pid), input=json.dumps(sfn_inp, separators=(",", ":"))
        )
    except Exception:
        store = RC.Boto3Store(lake, lake_region)
        rec, _ = RC.read_pipeline(store, pid)
        RC.cancel_unstarted(store, RC.pipeline_runs(pid, rec["steps"]), reason="never started: the start failed")
        raise
    print(f"batch run alpasim-batch/{rid}: s3://{bucket}/{folder}")
    print(f"started: {x['executionArn']}")
    return 0


def main(argv=None, environ=None, clients=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    if argv:
        print("usage: pipeline_library.py (the env of the module doc)", file=sys.stderr)
        return 2
    try:
        return run(environ, clients or LM._boto3_clients())
    except (Refused, RC.Refused, LM.Refused) as e:
        print(f"ERROR: {e} (nothing was started)", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        print(
            f"ERROR: {LM._code(e) or type(e).__name__}: {str(e)[:300]} (nothing was started, or see above)",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
