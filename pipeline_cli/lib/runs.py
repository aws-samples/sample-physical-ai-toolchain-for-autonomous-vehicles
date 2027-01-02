"""The runs of the artifacts bucket and the data lake: status merged from run.json and the execution, instance or
Batch job, and lineage. Read-only. The Results readers stay in pipeline_cli/ui."""

from __future__ import annotations

import collections
import datetime as dt
import functools
import json
import re
import sys
import threading
import time

from pipeline_cli.core import aws as core_aws, hints, mask, prefixes, repo
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib import ingest, launch
from pipeline_cli.lib.sfn import DIR_MACHINES, MACHINE_STAGE, PREFIX_MACHINES
from pipeline_cli.lib.store import DISK_BUCKETS, DISK_RECHECK_S, KEEP, CtxPool, fresh as fresh_reads_on, iso

stages = repo.stages()
layout = repo.layout()
# bucket alias → its stacks/layout.py name
LAYOUT_BUCKET = {"gpu": "artifacts", "lake": "datalake", "restricted": "restricted"}
RC = repo.run_catalog()
# `pipeline run --search-run`'s check of a search hit
SG = repo.load("bin/lib/search_generate.py")
# progress.json of a search embed (the job replaces it after each group of clips)
EMBED_PROGRESS = repo.load("containers/search/embed_progress.py")
EMBED_PROGRESS_RUNS = {("lake", "search")}
# The lineage graph's rule of a run's own writes
LIN = repo.load("containers/lineage/build_lineage.py")
# The restricted-bucket tier where a stage writes outside its run folder, under run_id=<run>/
DRIVE_RUN_TIER = {"extract": "extracted", "ncore": "ncore"}

# Runners that write no run.json: the result file is the record and means success. Without it, a log older than the
# billing guard means NO_RESULT. Value: (result, log, guard minutes: shutdown -h +N, embed_timeout_hours or the eval's
# deadline; tests compare them). A longer embed uploads its log each minute, so its log never gets that old.
RECORDLESS = {
    ("lake", "search-query"): ("result.json", "query.log", 90),
    ("lake", "search"): ("search_result.json", "embed.log", 1440),
    ("lake", "search-eval"): ("result.json", "search-eval.log", 25),
}


def deployment_guards() -> dict[str, int]:
    """Each stage's billing guard in minutes (pai.toml guard_min), or the defaults when pai.toml is wrong."""
    cfg = repo.config()
    try:
        return stages.guards(cfg.effective())
    except (cfg.ConfigError, stages.InvalidInput):
        return stages.guards({})


def stage_limits(guards: dict[str, int] | None = None) -> dict[str, int]:
    """Each stage's time limit in minutes, with the HyperPod queue wait (as orchestration_stack stage_timeout)."""
    guards = deployment_guards() if guards is None else guards
    return {
        s: stages.max_wait_min(s, guards) + (stages.HYPERPOD_QUEUE_MIN if "hyperpod" in v["backends"] else 0)
        for s, v in stages.STAGES.items()
    }


def batch_limits(guards: dict[str, int] | None = None) -> dict[str, int]:
    """The time limit of one AWS Batch attempt in minutes, for each stage with that backend (as orchestration_stack
    stage_timeout): its job timeout. A Transfer job gets its own, so its longest wait."""
    guards = deployment_guards() if guards is None else guards
    return {
        s: stages.max_wait_min(s, guards) if s == "transfer" else stages.batch_timeout_min(s, guards)
        for s, v in stages.STAGES.items()
        if "batch" in v["backends"]
    }


def folder_limits(limits: dict[str, int]) -> dict[str, int]:
    """The time limit of a folder that several stages write: the largest of them."""
    return {
        d: max(m for s, m in limits.items() if stages.runs_dir(s) == d)
        for d in {stages.runs_dir(s) for s in stages.STAGES}
    }


MAX_RUNS = 1000  # run folders read per directory (list_notes says when there are more)
# A final record without a tag pass settles this long after its write
SETTLE_S = RC.TAG_SECONDS + 300
# Artifacts stages whose end runs no tag pass (only a runner's `run_catalog.py finish` does)
NO_TAG_PASS = frozenset(layout.OTHER_ARTIFACTS_STAGES) - set(launch.ALPAMAYO_STAGES.values())
# A run folder settles this long after its end: the EXIT trap uploads the log after the final status, then tags
RUN_SETTLE_S = 900
# A catalog/status/ partition gets records until this long after its day: run IDs are back-dated (a pipeline start,
# an event job's queue, clock skew). Then a partition of settled records closes. A job that queued longer shows only
# at the DISK_RECHECK_S recheck.
BACKDATE_S = 6 * 3600


def _submit_dated() -> frozenset[str]:
    """The stages whose SLURM job allocates its run ID at start, dated by its submit time (`derive --time`)."""
    out = set()
    for f in sorted((repo.ROOT / "scripts" / "hyperpod").glob("sbatch_*.sh")):
        text = f.read_text()
        if 'derive --time "$SUBMIT"' in text:
            out.update(stages.runs_dir(j) if j in stages.STAGES else j for j in re.findall(r"--job (\S+)", text))
    return frozenset(out)


# A SLURM job can queue without limit and writes into its submit day's partition, so these stay open SUBMIT_WAIT_S
SUBMIT_DATED = _submit_dated()
SUBMIT_WAIT_S = 7 * 86400
# Change detection: an allocation writes its register record before its status record, so one register listing shows
# every stage's new IDs. A stage's status listings are read again at once for a new ID, after OPEN_TTL while a run
# moves, else after NET_S (the safety net for an erasure or a back-dated ID).
OPEN_TTL = 15
NET_S = 600
REGISTER_MAX = 10_000  # register keys listed per day (more: every stage is listed after OPEN_TTL)
# runs/ listings add only folders without a status record, and every start writes its records first
FOLDERS_TTL = NET_S
# A runs/ partition closes with its day's status partition, else this long after its day
FOLDERS_CLOSE_S = 7 * 86400
_CLIP_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")  # a PhysicalAI-AV clip ID
# `runs cancel` and `runs repair` with the operator's credentials (the CLI and the run page's Cancel)
STOP_LAUNCHER = [sys.executable, "-I", "bin/runs_stop.py"]
# The longest time from an allocation to its execution or instance: pipeline-run.sh allocates child IDs before
# StartExecution, and a direct EC2 launch waits for capacity. An older allocated run with neither did not start.
PIPELINE_START_S = 1800 + sum(stages.CAPACITY_BACKOFF_S)
# GPU run folders that no stages.py stage writes (a scenario preview can read a NuRec run)
OTHER_GPU_DIRS = (
    "alpamayo1",
    "alpamayo15",
    "alpamayo2super",
    "alpamayo2edge",
    "alpamayo2edgesft",
    "alpasim-batch",
    "scenario",
)
GPU_DIRS = tuple(sorted({stages.runs_dir(s) for s in stages.STAGES} | set(OTHER_GPU_DIRS)))
# The copy steps and the PhysicalAI-AV rule (R-CONF), shared with the UI and the launchers
SRC = repo.load("scripts/lineage/sources.py")
# Copy steps: an operator's copy out of runs/, which run.json's parents miss. Only a source with a run.json becomes a
# parent.
_COPY_VIA = {
    "ncore-export": hints.cmd("data ncore-export"),
    "sync-ncore": hints.cmd("data sync-ncore"),
    "export": "copied to models/alpasim/",
}
COPY_STEPS = tuple(
    (pattern, tuple(({v: k for k, v in LAYOUT_BUCKET.items()}[bucket], folder, _COPY_VIA[name]) for folder in folders))
    for name, pattern, bucket, folders, _data in SRC.COPY_STEPS
)
# Lake and restricted runs that a GPU run can read (a copy step or a search summary)
LAKE_CHILD_DIRS = ("ncore", "search-query")
# GPU stages that read a copy step's output (_status_info adds their copy-source parents)
COPY_READERS = ("transfer", "cosmos3", "nurec", "autolabel", "alpasim")
LINEAGE_HOPS = 3  # stages followed up and down from a run
LINEAGE_PER_LEVEL = 12  # runs shown per stage
LINEAGE_IO_MAX = 40  # inputs, outputs, models and images, each
_DRIVE_IN = re.compile(r"/(?:drive_id=|raw/)([A-Za-z0-9._-]{1,128})/")  # the drive of an input's location
_CLIP_IN = re.compile(r"/clip=([0-9]{6})/")  # the clip of a clips/ key
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,119}")  # a driver or model name of run.json
_TRANSITION_TIME = re.compile(r"\((\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) GMT\)")  # "Service initiated (… GMT)"
# Instance states that run or bill. The SfnExecution tag: the runner Lambda launched it.
_LIVE = ("pending", "running", "stopping", "shutting-down")
_INSTANCE_TAGS = ("RunId", "Component", "SfnExecution")


def state(status: str | None) -> str:
    """A status's state. waiting: a launch reserved the run ID and no compute has it yet. caution: a QC quarantine or
    an end without its record."""
    s = (status or "").upper()
    if s in ("SUCCEEDED", "PASS"):
        return "ok"
    if s == "ALLOCATED":
        return "waiting"
    if s in ("RUNNING", "SUBMITTED", "PENDING", "RUNNABLE", "STARTING", "PENDING_REDRIVE", "INTERRUPTED"):
        return "running"
    if s in ("FAILED", "TIMED_OUT", "ABORTED", "CANCELLED"):
        return "failed"
    if s in ("FAIL", "NO_RUN_JSON", "NO_RESULT", "LOST"):
        return "caution"
    return "idle" if not s else "unknown"


def failure_text(phase: str) -> str:
    """run_manifest.py's failure.phase as a reason to show (the lamp already says FAIL)."""
    p = re.sub(r"\brc=(\d+)\b", r"exit code \1", phase.strip())
    if p[:5].upper() == "FAIL:":
        return p[5:].strip() or p
    if p[:11].upper() == "INCOMPLETE:":
        return f"Incomplete: {p[11:].strip()}"
    return p


def failure_phase_of(doc) -> str | None:
    """Why a run.json's run failed: its failure.phase, else a dataset import's first reason or failed scene
    (containers/dataset_import/dataset_import.py: params.reasons and params.failed, no failure)."""
    if not isinstance(doc, dict):
        return None
    fail = doc.get("failure")
    phase = fail.get("phase") if isinstance(fail, dict) else None
    if phase and str(phase).strip():
        return str(phase)
    params = doc.get("params")
    if doc.get("stage") != "dataset-import" or not isinstance(params, dict):
        return None
    why, scenes = params.get("reasons"), params.get("failed")
    if isinstance(why, list) and why:
        return str(why[0]).strip() or None
    if isinstance(scenes, dict) and scenes:
        scene, first = next(iter(scenes.items()))
        more = f" (and {len(scenes) - 1} more)" if len(scenes) > 1 else ""
        return f"scene {scene}: {first}{more}"
    return None


# --- what no longer changes: kept for good, also on pai ui's disk -------------------------------------------------
def settled(rec, now: float | None = None) -> bool:
    """Whether a status record no longer changes: final and tagged. An artifacts runner's end settles only when tagged
    is True (`runs repair` sets it). Without a tag pass: SETTLE_S after the write."""
    if not isinstance(rec, dict) or rec.get("_unreadable") or rec.get("status") not in layout.FINAL_STATUSES:
        return False
    if rec.get("tagged") is True:
        return True
    stage = rec.get("stage")
    if layout.stage_bucket(stage) == "artifacts" and rec.get("started_at") is not None and stage not in NO_TAG_PASS:
        return False
    t = RC.parse_time(rec.get("updated_at"))
    return t is not None and (time.time() if now is None else now) - t > SETTLE_S + stages.CLOCK_SKEW_S


def run_done(doc, now: float | None = None) -> bool:
    """Whether a run folder no longer changes: SUCCEEDED over RUN_SETTLE_S ago (a relaunch replaces only a failed
    run.json)."""
    if not isinstance(doc, dict) or doc.get("status") != "SUCCEEDED" or not isinstance(doc.get("finished"), str):
        return False
    t = RC.parse_time(doc["finished"])
    return t is not None and (time.time() if now is None else now) - t > RUN_SETTLE_S + stages.CLOCK_SKEW_S


def moves(rec, now: float | None = None) -> bool:
    """Whether a status record can move soon: not final and before its deadline. Past it, only a cancel or a repair
    moves it."""
    if not isinstance(rec, dict) or rec.get("status") not in layout.STATUSES or rec["status"] in layout.FINAL_STATUSES:
        return False
    t = RC.parse_time(rec.get("deadline_at"))
    return t is None or (time.time() if now is None else now) <= t + stages.CLOCK_SKEW_S


def _recheck(changed: bool) -> float | None:
    """The max age of a kept listing: OPEN_TTL when its stage changed or reads must be fresh, else None (its TTL)."""
    return OPEN_TTL if changed or fresh_reads_on() else None


def day_closed(day: str, now: float | None = None, after: float = BACKDATE_S) -> bool:
    """Whether a dt= day (YYYY-MM-DD) ended over `after` seconds ago, so no new run ID falls in it."""
    try:
        end = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() + 86400
    except ValueError:
        return False
    return (time.time() if now is None else now) > end + after


def part_closed(part: str, now: float | None = None) -> bool:
    """day_closed of a …/stage=<stage>/dt=<day>/ prefix, with SUBMIT_WAIT_S for a SUBMIT_DATED stage."""
    m = re.search(r"stage=([^/]+)/", part)
    return day_closed(_day_of(part), now, SUBMIT_WAIT_S if m and m.group(1) in SUBMIT_DATED else BACKDATE_S)


def register_days(now: float | None = None) -> list[str]:
    """The register days that can still get a new run ID: today, and yesterday until it closes."""
    t = time.time() if now is None else now
    days = [dt.datetime.fromtimestamp(t - n * 86400, dt.timezone.utc).strftime("%Y-%m-%d") for n in (0, 1)]
    return days if not day_closed(days[1], t) else days[:1]


# Every stage's listing thread reads and writes the change detection's state
_NEWS_LOCK = threading.Lock()


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield str(k)
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)


def local_ok(doc) -> bool:
    """Whether a final run.json may go on pai ui's disk: it names no PhysicalAI-AV data, parent, copied input or
    data_licence note. Each may make it PhysicalAI-AV-derived, which stays in the artifacts bucket and on the desktop,
    so it stays in memory only. Fail closed (AGENTS.md)."""
    if not isinstance(doc, dict) or doc.get("_unreadable") or doc.get("parents"):
        return False
    return not any(
        s == "data_licence" or SRC.confidential_source(s) or SRC.copy_source(s) is not None for s in _strings(doc)
    )


def _day_of(part: str) -> str:
    """The day of a dt= partition's prefix (…/dt=YYYY-MM-DD/)."""
    return part.rstrip("/").rsplit("dt=", 1)[-1]


def _listed(ls) -> list[str]:
    return [o["key"] for o in ls.get("objects") or []] + list(ls.get("prefixes") or [])


def _succeeded_run_json(doc) -> bool:
    """The disk rule of a run.json without a status record: succeeded and local_ok."""
    return doc.get("status") == "SUCCEEDED" and local_ok(doc)


# --- runs diff ----------------------------------------------------------------------------------------------------
# Shared with the benchmarks and the harness gate (scripts/lineage/run_diff.py)
RM = repo.load("scripts/lineage/run_manifest.py")
RD = repo.load("scripts/lineage/run_diff.py")
EVAL_SET, HARNESS = RD.EVAL_SET, RD.HARNESS
identity_of, identity_line, diff_records = RD.identity_of, RD.identity_line, RD.diff_records


# --- a search embed's progress.json (containers/search/embed_progress.py) -----------------------------------------
def progress_say(p: dict, run_state: str) -> str:
    """The words of an embed's progress: while it runs its rate and estimated end, after it what is left."""
    words = f"{p['done']:,} of {p['total']:,} new clips"
    if run_state == "running":
        if p["clips_per_min"]:
            words += f", {p['clips_per_min']:g} clips/min"
        if p["eta"]:
            words += f", ends about {p['eta'][:16].replace('T', ' ')} UTC"
    elif p["left"]:
        words += f"; {p['left']:,} left: the next {hints.cmd('search embed')} continues with them"
    else:
        words += " done"
    counts = [f"{p[k]:,} {k}" for k in ("skipped", "refused") if p[k]]
    if counts:
        words += f" ({', '.join(counts)}: the next embed tries them again)"
    return words


def progress_line(doc) -> str | None:
    """`embed: …` of a `runs show` document that has an embed's progress."""
    p = doc.get("progress") if isinstance(doc, dict) else None
    return f"embed: {p['say']}" if isinstance(p, dict) and p.get("say") else None


# --- why an alpasim-batch run's launches failed (scripts/alpasim_batch.py launch_cause) ----------------------------
def launch_causes_line(doc) -> str | None:
    """`launch causes: <cause> <n>, …` of an alpasim-batch run.json, None when all launches ended OK."""
    causes = doc.get("launch_causes") if isinstance(doc, dict) and doc.get("stage") == "alpasim-batch" else None
    names = repo.load("scripts/alpasim_library.py").LAUNCH_CAUSES
    got = (
        [(c, causes[c]) for c in names if type(causes.get(c)) is int and causes[c] > 0]
        if isinstance(causes, dict)
        else []
    )
    return "launch causes: " + ", ".join(f"{c} {n}" for c, n in got) if got else None


def batch_reuse(doc) -> dict | None:
    """The launches that an alpasim-batch run reused (--reuse), or None. run.json is the batch's claim: only ULID run
    IDs pass, and any status but OK is FAIL."""
    if not (isinstance(doc, dict) and doc.get("stage") == "alpasim-batch"):
        return None
    src = (doc.get("params") or {}).get("reused_from") if isinstance(doc.get("params"), dict) else None
    reused = doc.get("reused") if isinstance(doc.get("reused"), list) else []
    rows = [
        {
            "n": x.get("n") if type(x.get("n")) is int else None,
            "run_id": x["run_id"],
            "status": "OK" if x.get("status") == "OK" else "FAIL",
        }
        for x in reused
        if isinstance(x, dict) and isinstance(x.get("run_id"), str) and layout.RUN_ID_RE.fullmatch(x["run_id"])
    ]
    ok = isinstance(src, str) and layout.RUN_ID_RE.fullmatch(src)
    return {"from": f"alpasim-batch/{src}", "reused": rows} if ok and rows else None


def reuse_line(doc) -> str | None:
    """`reuses <k> launches of alpasim-batch/<run-id>` and the refused count, or None."""
    got = batch_reuse(doc)
    if not got:
        return None
    bad = sum(1 for x in got["reused"] if x["status"] != "OK")
    return f"reuses {len(got['reused'])} launches of {got['from']}" + (
        f" ({bad} refused after the launches)" if bad else ""
    )


RUNS_JSON_MAX = 8 * prefixes.TEXT_MAX  # bytes of a batch's runs.json: every launch's per-rollout metrics


def batch_runs(reader, run_id: str) -> list:
    """An alpasim-batch run's runs.json. NotFound without it, BadKey when not a list or over RUNS_JSON_MAX."""
    key = folder_of("gpu", "alpasim-batch", run_id) + "runs.json"
    reader.check_key("gpu", key)
    doc = reader.read_json("gpu", key, RUNS_JSON_MAX)
    if doc is None:
        raise NotFound(f"no s3://{reader.bucket_or_404('gpu')}/{key} (a batch with --no-upload, or before its end)")
    if not isinstance(doc, list):
        raise BadKey(f"{key}: not a list of launches, or larger than {RUNS_JSON_MAX} bytes")
    return doc


def batch_launch_causes(reader, run_id: str) -> dict:
    """`runs show alpasim-batch/<run-id> --causes`: launch_causes() with the batch's ref."""
    return {"run": f"alpasim-batch/{run_id}", **launch_causes(batch_runs(reader, run_id))}


def launch_causes(runs_doc) -> dict:
    """The "Why launches failed" view of a batch's runs.json: counts by cause and each launch that did not end OK. No
    metric value. scene_data: a rerun fails again. line is untrusted log text: escape it."""
    AL = repo.load("scripts/alpasim_library.py")
    rows = []
    for r in runs_doc if isinstance(runs_doc, list) else []:
        if not isinstance(r, dict) or r.get("status") not in ("FAIL", "NO_METRICS", "DROPPED"):
            continue
        cause = r.get("cause") if r.get("cause") in AL.LAUNCH_CAUSES else "unknown"
        line = r.get("cause_line")
        rows.append(
            {
                **{k: r.get(k) for k in ("n", "label", "scene", "driver", "repeat", "run_id", "status")},
                "cause": cause,
                "line": line[:200] if isinstance(line, str) else "",
                "scene_data": cause in AL.SCENE_DATA_CAUSES,
            }
        )
    got = [x["cause"] for x in rows]
    return {"counts": {c: got.count(c) for c in AL.LAUNCH_CAUSES if c in got}, "launches": rows}


# --- the time and instance-hours of runs (no price) --------------------------------------------------------------
TIME_RUNS_MAX = 2000  # runs that one `runs lineage --time` reads
TIME_DEPTH = SRC.MAX_DEPTH  # levels of input runs


def time_total(blocks) -> dict:
    """The total of runs' time blocks (RM.time_block). An earlier attempt's time is in no record. No price."""
    ts = [RM.time_block(b) for b in blocks]
    have = [t for t in ts if t["duration_s"] is not None]
    by: dict[tuple, dict] = {}
    for t in have:
        if t["instance_type"]:
            e = by.setdefault(
                (t["instance_type"], t["market"]),
                {"type": t["instance_type"], "market": t["market"], "hours": 0.0, "runs": 0},
            )
            e["hours"] += t["duration_s"] / 3600
            e["runs"] += 1
    ends = [
        (a, b) for t in have if (a := epoch_s(t["started"])) is not None and (b := epoch_s(t["finished"])) is not None
    ]
    return {
        "runs": len(have),
        "unknown": len(ts) - len(have),
        "run_s": sum(t["duration_s"] for t in have),
        "span_s": int(max(b for _, b in ends) - min(a for a, _ in ends)) if ends else None,
        "instance_h": sorted(
            ({**e, "hours": round(e["hours"], 3)} for e in by.values()),
            key=lambda e: (-e["hours"], e["type"], e["market"] or ""),
        ),
        "gpu_h": round(sum(t["duration_s"] * t["gpus"] for t in have if t["gpus"]) / 3600, 3),
        "later_attempts": sum(1 for t in have if (t["attempt"] or 0) > 1),
    }


def duration_text(s: int | None) -> str:
    """Seconds as minutes or hours and minutes (25 min, 3 h 40 min); - for None."""
    if s is None:
        return "-"
    m = round(s / 60)
    if m < 60:
        return f"{max(m, 1) if s else 0} min"
    return f"{m // 60} h" + (f" {m % 60} min" if m % 60 else "")


def time_line(t: dict | None, noun: str = "run") -> str:
    """A time_total as one line, with a board row's wall_s and reused."""
    if not t or not (t["runs"] or t["unknown"] or t.get("reused")):
        return "no time recorded"
    inst = sum(e["hours"] for e in t["instance_h"])
    plural = "" if t["runs"] == 1 else "es" if noun.endswith("ch") else "s"
    parts = [
        *([f"wall {duration_text(t['wall_s'])}"] if t.get("wall_s") is not None else []),
        f"{inst:.2f} instance-h"
        + (
            " ("
            + ", ".join(f"{e['type']} {e['market'] or 'market unknown'} {e['hours']:.2f}" for e in t["instance_h"])
            + ")"
            if t["instance_h"]
            else ""
        ),
        f"{t['gpu_h']:.2f} GPU-h",
        f"{t['runs']} {noun}{plural}",
        *([f"{t['unknown']} without a recorded time"] if t["unknown"] else []),
        *([f"{t['later_attempts']} on a later attempt (earlier attempts not counted)"] if t["later_attempts"] else []),
        *([f"{t['reused']} reused (counted in their own batch)"] if t.get("reused") else []),
    ]
    return ", ".join(parts)


def diff(reader, a: str, b: str, lake: bool = False) -> dict:
    """`runs diff` of two runs' run.json. NotFound for a run without one (a search)."""
    docs, refs = [], []
    for ref in (a, b):
        d, run_id = prefixes.parse_ref(ref)
        doc = reader.run_json(run_where(d, lake), d, run_id)
        if not (isinstance(doc, dict) and doc.get("schema") == RM.SCHEMA):
            raise NotFound(f"{d}/{run_id} has no run.json to compare (a search writes none)")
        docs.append(doc)
        refs.append(f"{d}/{run_id}")
    out = diff_records(*docs)
    out["a"]["ref"], out["b"]["ref"] = refs
    return out


def run_where(d: str | None, lake: bool = False) -> str:
    """A stage's bucket alias for the read commands (--lake: restricted or lake)."""
    if layout.stage_bucket(d) == LAYOUT_BUCKET["lake"]:
        return "lake"
    if not lake:
        return "gpu"
    return "restricted" if d in layout.RUN_DIRS["restricted"] else "lake"


def folder_of(where: str, d: str, run_id: str) -> str:
    """A run's folder key (layout run_prefix). BadKey when the values name no run folder."""
    try:
        return layout.run_folders(d, run_id, LAYOUT_BUCKET.get(where))[0]
    except ValueError:
        # extract, anonymise, ncore and ncore-export have run folders only in the restricted bucket
        lake = (
            " (a run of the restricted bucket: add --lake)"
            if where == "gpu" and d in layout.RUN_DIRS["restricted"]
            else ""
        )
        raise BadKey(f"{str(d)[:41]}/{str(run_id)[:128]} is not STAGE/RUN_ID{lake}") from None


# These Alpamayo bench and SFT scripts upload "$S3/bench.log", not <folder>.log
BENCH_LOGS = {("gpu", d): "bench.log" for d in ("alpamayo1", "alpamayo15", "alpamayo2super")}


def log_name(where: str, d: str) -> str:
    """The file name of a run's runner log in its folder."""
    if (where, d) in RECORDLESS:
        return RECORDLESS[(where, d)][1]
    return BENCH_LOGS.get((where, d), f"{d}.log")


def log_key_of(where: str, d: str, run_id: str, base: str | None = None) -> str:
    """The runner log's key, in base (the run's folder) or folder_of()."""
    return (base or folder_of(where, d, run_id)) + log_name(where, d)


def age_s(when, now: dt.datetime) -> float | None:
    """Seconds from an ISO time to now, None when it does not parse (run.json may be malformed)."""
    try:
        t = dt.datetime.fromisoformat(str(when).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (now - (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc))).total_seconds()


def epoch_s(when) -> float | None:
    """An ISO time in epoch seconds, None when it does not parse."""
    try:
        t = dt.datetime.fromisoformat(str(when).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).timestamp()


def utc_text(when) -> str | None:
    """An ISO time (naive: UTC) as YYYY-MM-DDTHH:MM:SSZ, or None. Date.parse reads a time without an offset as local,
    and a fixed form sorts as text."""
    try:
        return iso(dt.datetime.fromisoformat(str(when).replace("Z", "+00:00")))
    except (ValueError, OverflowError):  # OverflowError: an offset that moves year 1 or 9999 out of range
        return None


def name_time(name: str) -> str | None:
    """The UTC time of a ULID run ID or of a <pipeline>-<ULID> execution name, else None."""
    tail = (name or "").rsplit("-", 1)[-1]
    if layout.RUN_ID_RE.fullmatch(tail):
        try:
            return iso(layout.run_id_ms(tail))
        except (ValueError, OverflowError, OSError):  # after the year 9999, or past what this platform's time takes
            return None
    return None


def _transition_time(reason) -> str | None:
    m = _TRANSITION_TIME.search(reason or "") if isinstance(reason, str) else None
    return f"{m.group(1)}T{m.group(2)}Z" if m else None


def _instance(x: dict) -> dict:
    return {
        "id": x["InstanceId"],
        "state": x["State"]["Name"],
        "launched": iso(x.get("LaunchTime")),
        "reason": (x.get("StateReason") or {}).get("Code") or "",
        "ended": _transition_time(x.get("StateTransitionReason")),
        # InstanceLifecycle is spot, or absent for On-Demand
        "type": x.get("InstanceType") or "",
        "market": x.get("InstanceLifecycle") or "on-demand",
        "zone": (x.get("Placement") or {}).get("AvailabilityZone") or "",
        "tags": {t["Key"]: t["Value"] for t in x.get("Tags") or [] if t.get("Key") in _INSTANCE_TAGS},
    }


def run_stage(d: str, params: dict) -> str | None:
    """The stage that wrote a run of runs/<d>/, from the folder or run.json's params. None rather than a wrong stage."""
    cands = [s for s in stages.STAGES if stages.runs_dir(s) == d]
    if len(cands) < 2:
        return cands[0] if cands else None
    if d == "transfer":  # run_transfer.sh records multiview_checkpoint
        return "transfer-mv" if params.get("multiview_checkpoint") else "transfer"
    by_mode = {stages.STAGES[s].get("fixed_env", {}).get("MODE"): s for s in cands}
    return by_mode.get(str(params.get("mode"))) if None not in by_mode else None


def run_step(d: str, i: dict) -> str | None:
    """A listed run's stage, from its execution, run.json, its record's job or its folder, else None."""
    stage = None if i.get("execution_parent") else MACHINE_STAGE.get(i.get("execution_machine") or "")
    if not stage and i.get("has_run_json"):
        stage = run_stage(d, i.get("params") or {})
    cands = [s for s in stages.STAGES if stages.runs_dir(s) == d]
    if not stage and i.get("job") in cands:
        stage = i["job"]
    return stage or (cands[0] if len(cands) == 1 else None)


# Bench and SFT scripts set their own billing guard: a run's limit is the largest
BENCH_SCRIPTS = {
    "alpamayo1": ("alpamayo1_bench.sh",),
    "alpamayo15": ("alpamayo15_bench.sh",),
    "alpamayo2super": ("alpamayo2super_bench.sh", "alpamayo2super_sft.sh"),
    "alpamayo2edge": ("alpamayo2edge_bench.sh",),
    "alpamayo2edgesft": ("alpamayo2edge_sft.sh",),
}


@functools.cache
def bench_limits() -> dict[str, int]:
    """Each bench folder's billing guard in minutes, from its scripts."""
    out = {}
    for d, names in BENCH_SCRIPTS.items():
        mins = [
            int(m)
            for n in names
            if (p := repo.ROOT / "scripts" / n).is_file()
            for m in re.findall(r"(?:shutdown -h|guard_shutdown) \+(\d+)", p.read_text())
        ]
        if mins:
            out[d] = max(mins)
    return out


def limit_min(d: str, i: dict, limits: dict[str, int] | None = None) -> int | None:
    """A run's time limit in minutes: its stage's, else its folder's largest, else a bench folder's billing guard."""
    limits = stage_limits() if limits is None else limits
    stage = run_step(d, i)
    return limits[stage] if stage else folder_limits(limits).get(d) or bench_limits().get(d)


def stage_model(doc) -> dict | None:
    """The stage's own model in run.json: the first valid name not from hf-main-…, else the first. An hf-main- model is
    an upstream helper that the runner records first (scripts/hf_token.sh)."""
    models = doc.get("models") if isinstance(doc, dict) else None
    named = [m for m in _objs(models) if isinstance(m.get("name"), str) and _NAME.fullmatch(m["name"])]
    return next((m for m in named if not str(m.get("source") or "").startswith("hf-main-")), None) or next(
        iter(named), None
    )


def run_brief(doc: dict) -> dict:
    """What a run worked on, for its lineage node: drive, clip or seconds, model and revision, driver. {} if none."""
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    uris = [e["uri"] for e in _objs(doc.get("inputs")) if isinstance(e.get("uri"), str)]
    drive = p.get("drive") if isinstance(p.get("drive"), str) and prefixes.DRIVE.fullmatch(p["drive"]) else None
    drive = drive or next((m[1] for u in uris if (m := _DRIVE_IN.search(u))), None)
    # the clip of an input on that drive: never one drive with another drive's clip
    on_drive = lambda u: not drive or ((dm := _DRIVE_IN.search(u)) is not None and dm[1] == drive)  # noqa: E731
    clip = next((int(m[1]) for u in uris if (m := _CLIP_IN.search(u)) and on_drive(u)), None)

    def secs(k):
        try:
            v = float(p.get(k))
        except (TypeError, ValueError):
            return None
        return v if 0 <= v < 1e7 else None

    start = secs("start_s") if secs("start_s") is not None else secs("ncore_start_s")
    dur = secs("duration_s") if secs("duration_s") is not None else secs("ncore_seconds")
    model = stage_model(doc)
    rev = model.get("revision") if model and isinstance(model.get("revision"), str) else None
    driver = p.get("driver") if isinstance(p.get("driver"), str) and _NAME.fullmatch(p["driver"]) else None
    return {
        **({"drive": drive} if drive else {}),
        **({"clip": clip} if clip is not None else {}),
        **({"start_s": start, "end_s": start + dur} if start is not None and dur is not None else {}),
        **({"model": model["name"], **({"revision": rev.split(":")[-1][:12]} if rev else {})} if model else {}),
        **({"driver": driver} if driver else {}),
    }


def uri_ref(uri: str, names: dict[str, str]) -> dict:
    """s3://<bucket>/<key> → its alias and key when the bucket is ours (a link), else the uri."""
    m = re.fullmatch(r"s3://([a-z0-9.-]{3,63})/(.*)", uri)
    if m and m.group(1) in names and ".." not in m.group(2):
        return {"uri": uri, "b": names[m.group(1)], "key": m.group(2)}
    return {"uri": uri}


def own_write(
    where: str, d: str, run_id: str, prefix: str, names: dict[str, str], parents: set, uri: str, staged=None
) -> bool:
    """Whether an outputs[] URI of run.json is the run's own write. Runner code writes run.json, so only the places
    that its stage writes count."""
    m = re.fullmatch(r"s3://([a-z0-9.-]{3,63})/(.*)", uri)
    w = names.get(m.group(1)) if m else None
    if not w:
        return False
    key = m.group(2)
    lake = next((n for n, x in names.items() if x == "lake"), None)
    if w == where and LIN.own_output({"stage": d}, m.group(1), lake, uri, prefix):
        return True
    if w == "lake":
        rx = LIN.LAKE_OUTPUTS.get(d)
        return bool(rx and rx.fullmatch(key))
    p = layout.parse_key(LAYOUT_BUCKET[w], key) or {}
    tier = DRIVE_RUN_TIER.get(d)
    if tier and w == where and p.get("tier") == tier:
        return p.get("run_id") == run_id
    if d == "ncore-export" and w == "gpu" and staged is not None and key == staged:
        return True
    return d == "ncore-export" and w == "gpu" and p.get("tier") == "ncore" and p.get("run_id") in parents


def sequence_staged(d: str, params) -> str | None:
    """The set that a `data samples --sequence-s3` run staged, else None. It has no NCore parent for own_write."""
    if d != "ncore-export" or not isinstance(params, dict) or params.get("mode") != "samples":
        return None
    try:
        return layout.sequence_samples_prefix(params.get("sequence"), params.get("name"))
    except ValueError:
        return None


def search_hit(h, lake: str | None) -> tuple[str, str] | None:
    """A search hit → (its clips/ key, its drive) when it passes `pipeline run --search-run`'s check. A search-embed
    hit (a clip URI, no id) is checked in the same shape."""
    if not lake or not isinstance(h, dict):
        return None
    if "id" not in h and isinstance(h.get("clip"), str) and h["clip"].startswith(f"s3://{lake}/"):
        h = {"id": h["clip"][len(f"s3://{lake}/") :], "clip_s3": h["clip"]}
    try:
        return h["id"], SG.hit_drive(h, lake)
    except (SG.PlanError, KeyError):
        return None


# The words of `runs list --status`: a record's statuses, plus lost and unknown
LIST_STATUSES = tuple(RC.VIEW_STATUSES)


def where_of(d: str) -> str:
    """The bucket alias of stage d's run folders (gpu, lake or restricted)."""
    return {"artifacts": "gpu", "datalake": "lake", "restricted": "restricted"}.get(layout.stage_bucket(d), "lake")


def _before(run_id: str, since: str) -> bool:
    """Whether a ULID run ID is from a day before since."""
    try:
        return layout.run_dt(run_id) < since
    except ValueError:
        return False


def status_matches(shown: str | None, want: str) -> bool:
    """Whether a listed status matches `runs list --status`: its word in lower case, or failed for any failed state."""
    return (shown or "").lower() == want or (want == "failed" and state(shown) == "failed")


def param_pair(text: str) -> tuple[str, str]:
    """(KEY, VALUE) of `runs list --param KEY=VALUE`; BadKey without a KEY or an =."""
    key, eq, value = text.partition("=")
    if not eq or not key.strip():
        raise BadKey(f"--param {text[:80]!r}: KEY=VALUE, a key of run.json params")
    return key.strip(), value


def param_text(v) -> str:
    """A run.json param as `runs list --param` compares it: a string as it is, any other value as JSON (true, 3)."""
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True)


def _objs(v) -> list[dict]:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


class Runs:
    """The run reads of the Reader (self.pool: the thread pool of its S3 reads)."""

    def run_base(self, where: str, d: str, run_id: str) -> str:
        """A run's folder (folder_of), with no probe. BadKey for a bad value."""
        return folder_of(where, d, run_id)

    def run_final(self, where: str, key: str) -> bool:
        """Whether key is in a settled run folder (run_done), by the kept run.json (no read). False before that read."""
        run = layout.parse_run_folder(LAYOUT_BUCKET[where], key)
        if not run:
            return False
        found, doc = self.cache.peek(("json", where, run["prefix"] + "run.json"))
        return found and run_done(doc)

    def log_key(self, where: str, d: str, run_id: str) -> str:
        return log_key_of(where, d, run_id)

    def run_json(self, where: str, d: str, run_id: str) -> dict:
        """The run's run.json (`runs show`), or a RECORDLESS search's merged status, record key and result. NotFound
        without one."""
        if not prefixes.DIR.fullmatch(d or "") or not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey(f"{d}/{run_id} is not STAGE/RUN_ID")
        base = self.run_base(where, d, run_id)
        try:
            return self.json_object(where, base + "run.json")
        except NotFound:
            if (where, d) not in RECORDLESS:
                raise
        name, uri = RECORDLESS[(where, d)][0], f"s3://{self.bucket_or_404(where)}/{base}"
        i = self.run_status(where, d, run_id)
        if not (i.get("record_written") or i.get("modified") or i.get("instance_state")):
            rec = None
            if layout.status_stage_ok(d) and layout.RUN_ID_RE.fullmatch(run_id):
                key = layout.status_key(d, run_id)
                self.check_key("lake", key)
                rec = self._status_info(where, d, key)
            if not rec:
                raise NotFound(f"no {uri}{name} (a search writes no run.json)")
            i = rec
        out = {
            "stage": d,
            "run_id": run_id,
            "status": i["status"],
            "finished": i.get("finished"),
            "record": uri + name,
            "note": f"a search writes no run.json: {name} is its record",
            **{k: i[k] for k in ("instance_id", "instance_state") if k in i},
            **({"reason": i["failure_phase"]} if i.get("failure_phase") else {}),
        }
        if i.get("record_written"):
            out["result"] = self.json_object(where, base + name)
        progress = self.embed_progress(where, d, run_id, i["status"])
        if progress:
            out["progress"] = progress
        return out

    def embed_progress(self, where: str, d: str, run_id: str, status: str | None) -> dict | None:
        """A search embed's progress.json as embed_progress.summary gives it, with its words (say). None for another
        run, without the file or when it is not one."""
        if (where, d) not in EMBED_PROGRESS_RUNS:
            return None
        key = self.run_base(where, d, run_id) + EMBED_PROGRESS.NAME
        self.check_key(where, key)
        run_state = state(status)
        p = EMBED_PROGRESS.summary(self.read_json(where, key, max_bytes=4096), run_state)
        return {**p, "say": progress_say(p, run_state)} if p else None

    def run_register(self, d: str, run_id: str) -> dict | None:
        """A ULID run's register record, or an error when it breaks run_catalog.py's rules or names another run or
        stage (readers trust keys, not records)."""
        if not layout.RUN_ID_RE.fullmatch(run_id or "") or not prefixes.DIR.fullmatch(d or ""):
            return None
        key = layout.key_for("register", run_id=run_id)
        self.check_key("lake", key)
        try:
            uri = f"s3://{self.bucket_or_404('lake')}/{key}"
            doc = self.get_json("lake", key, ttl=KEEP, disk=lambda v: True)  # write-once (If-None-Match)
        except NotFound:
            return None
        except Exception as e:  # noqa: BLE001  unreadable: the page says so and shows the rest
            return {"key": key, "uri": None, "error": f"could not be read ({core_aws.code(e) or type(e).__name__})"}
        if doc is None:
            return None
        errs = (
            ["not a JSON object of at most 1 MiB"]
            if not isinstance(doc, dict) or doc.get("_unreadable")
            else RC.register_errors(doc, key)
        )
        if not errs and doc["stage"] != d:
            errs = [f"the record names the stage {doc['stage']}, not runs/{d}/"]
        if errs:
            return {"key": key, "uri": uri, "error": mask.one_line(errs[0])}
        return {"key": key, "uri": uri, "record": doc}

    def status_record(self, key: str, ttl: float = 600):
        """A status record, kept for good (and on disk) once settled, OPEN_TTL while it moves."""

        def keep(v) -> float:
            if settled(v):
                return KEEP
            if moves(v):
                return OPEN_TTL
            final = isinstance(v, dict) and v.get("status") in layout.FINAL_STATUSES
            return ttl if final or not isinstance(v, dict) or v.get("status") not in layout.STATUSES else NET_S

        return self.get_json("lake", key, ttl=keep, disk=settled)

    def run_tagged(self, d: str, run_id: str):
        """Whether a ULID run's end tagged its objects pai-pii (status.tagged): True, False, or "n/a" when unknown. None
        where no tag is expected."""
        if not layout.RUN_ID_RE.fullmatch(run_id or "") or layout.stage_bucket(d) != "artifacts":
            return None
        key = layout.status_key(d, run_id)
        self.check_key("lake", key)
        kept = self.cache.last(("json", "lake", key))
        if isinstance(kept, dict) and kept.get("tagged") is False:  # also settled (no tag pass): a repair sets it
            self.cache.expire(("json", "lake", key), 60)
        try:
            doc = self.status_record(key, ttl=60)
        except NotFound:
            return None
        except Exception:  # noqa: BLE001  unreadable: the page shows the rest
            return "n/a"
        if doc is None:
            return None
        tagged = doc.get("tagged") if isinstance(doc, dict) else None
        return tagged if isinstance(tagged, bool) else "n/a"

    def pipeline_record(self, pipeline_id: str) -> dict | None:
        """A pipeline's record (its plan and summary). None without one, or when it breaks run_catalog.py's rules."""
        if not layout.RUN_ID_RE.fullmatch(pipeline_id or ""):
            return None
        key = layout.pipeline_key(pipeline_id)
        self.check_key("lake", key)
        # A pipeline is summarised once: a record with its summary no longer changes
        done = lambda v: isinstance(v, dict) and v.get("summary") is not None  # noqa: E731
        try:
            doc = self.get_json("lake", key, ttl=lambda v: KEEP if done(v) else 60, disk=done)
        except NotFound:
            return None
        return (
            doc if isinstance(doc, dict) and not doc.get("_unreadable") and not RC.pipeline_errors(doc, key) else None
        )

    def _run_info(
        self, where: str, d: str, run_id: str, *, base: str | None = None, log_time: bool = True, version=None
    ) -> dict:
        """One run from its folder. version: an open record's (status, attempt, updated_at), whose change drops the kept
        heads. A missing run.json is read again after 20 s: the EXIT trap writes it just before the final status."""
        base = base or self.run_base(where, d, run_id)
        slow = {}
        if version is not None:
            self._moved(where, d, run_id, base, version)
            slow = {"ttl": NET_S}
        doc = self.get_json(where, base + "run.json", disk=_succeeded_run_json)
        info = {
            "dir": d,
            "run_id": run_id,
            "bucket": where,
            "prefix": base,
            "has_run_json": doc is not None,
            "status": None,
            "started": None,
            "finished": None,
            "duration_s": None,
            "modified": None,
            "params": {},
            "parents": [],
        }
        if isinstance(doc, dict) and not doc.get("_unreadable"):
            # Runner code writes run.json: drop a wrong-typed value, so one bad record cannot break the listing
            text = lambda k: doc[k] if isinstance(doc.get(k), str) else None  # noqa: E731
            dur = doc.get("duration_s")
            info.update(
                status=text("status"),
                started=text("started"),
                finished=text("finished"),
                duration_s=dur if isinstance(dur, int) and not isinstance(dur, bool) and dur >= 0 else None,
                params=doc["params"] if isinstance(doc.get("params"), dict) else {},
                parents=[
                    {"stage": p.get("stage"), "run_id": p.get("run_id")}
                    for p in (doc["parents"] if isinstance(doc.get("parents"), list) else [])
                    if isinstance(p, dict)
                ],
            )
            # A copy step's source run is a parent too (children() reads it)
            datasets = []
            for e in doc["inputs"] if isinstance(doc.get("inputs"), list) else []:
                src = self.copy_source(e.get("uri")) if isinstance(e, dict) else None
                if src and not any(p["stage"] == src["dir"] and p["run_id"] == src["run_id"] for p in info["parents"]):
                    info["parents"].append(
                        {"stage": src["dir"], "run_id": src["run_id"], "b": src["b"], "via": src["via"]}
                    )
                # A dataset read straight (the page's Input): a PhysicalAI-AV clip, or a folder that no copy run wrote
                name = e.get("name") if isinstance(e, dict) else None
                if isinstance(name, str) and name.startswith("clip:") and _CLIP_UUID.fullmatch(name[len("clip:") :]):
                    datasets.append({"source": "physicalai-av", "clip": name[len("clip:") :]})
                elif name == "dataset" and not src and isinstance(e.get("uri"), str):
                    datasets.append({"uri": mask.one_line(e["uri"], 200)})
            if datasets:
                info["datasets"] = datasets[:3]
            # A running run.json's newest timing mark is its last update. An ended one can be an earlier attempt's or a
            # loop child's
            marks = doc.get("timings")
            if state(text("status")) == "running" and isinstance(marks, list):
                ats = [u for m in marks if isinstance(m, dict) and (u := utc_text(m.get("at")))]
                if ats:
                    info["updated"] = max(ats)
            phase, compute = failure_phase_of(doc), doc.get("compute")
            if phase and doc.get("status") != "SUCCEEDED":
                info["failure_phase"] = failure_text(mask.for_terminal(phase)[:300])
                # FAIL: and INCOMPLETE: lines and an import's reasons are a reason, not a phase name
                if phase.strip().upper().startswith(("FAIL:", "INCOMPLETE:")) or not doc.get("failure"):
                    info["failure_reason"] = True
            if (
                isinstance(compute, dict)
                and isinstance(compute.get("attempt"), int)
                and not isinstance(compute["attempt"], bool)
            ):
                info["attempt"] = compute["attempt"]
            ident = identity_of(doc)  # the run's identity (D5)
            if ident:
                info["identity"] = ident
        elif (where, d) in RECORDLESS:
            # The result file is written once, at the end: a found one is kept until the status record moves
            name, log_name, _ = RECORDLESS[(where, d)]
            missing = slow.get("ttl", 20)
            res = self.head(where, base + name, ttl=lambda v, t=missing: KEEP if v else t)
            log = self.head(where, base + log_name, **slow)
            info.update(record=name, modified=(log or res or {}).get("modified"))
            if res:
                info.update(status="SUCCEEDED", finished=res["modified"], record_written=True)
        elif log_time:
            log = self.head(where, log_key_of(where, d, run_id, base), **slow)
            info["modified"] = log["modified"] if log else None
        return info

    def _moved(self, where: str, d: str, run_id: str, base: str, version) -> None:
        """When a run's status record moved (version None: it turned final), drop its kept run.json and heads. A run
        first seen final drops nothing."""
        key = ("record-version", where, base)
        if self.cache.peek(key)[1] == version:
            return
        self.cache.drop(("json", where, base + "run.json"))
        for k in (log_key_of(where, d, run_id, base), *(base + n for n in RECORDLESS.get((where, d), ())[:2])):
            self.cache.drop(("head", where, k))
        if version is None:
            self.cache.drop(key)
        else:
            self.cache.put(key, KEEP, version)

    def run_folders_listed(self, where: str, d: str, since: str | None = None) -> dict:
        """Stage d's run folders by dt= partition, newest first, up to MAX_RUNS: {folders: [(run_id, prefix)], cut}. A
        folder whose dt is not its ID's date is left out."""
        bucket = LAYOUT_BUCKET[where]
        found, cut = [], []
        if layout.run_dir_ok(bucket, d) and self._has_stage(where, "runs/", d):
            parts = self.list_prefix(
                where, f"runs/stage={d}/", limit=MAX_RUNS, ttl=FOLDERS_TTL, recheck=_recheck(False)
            )
            more = parts["truncated"]
            for part in sorted(parts["prefixes"], reverse=True):
                if len(found) >= MAX_RUNS:
                    more = True
                    break
                if since and "/dt=" in part and _day_of(part) < since:
                    break  # newest first: every partition after this one is older too
                ls, closed = self._partition(where, part, _recheck(False))
                got = [layout.parse_run_folder(bucket, p) for p in ls["prefixes"]]
                found += [(g["run_id"], g["prefix"]) for g in got if g and g["stage"] == d and not g["path"]]
                more = more or ls["truncated"]
                day = _day_of(part)
                if not closed and part_closed(part) and not ls["truncated"]:
                    status = self.cache.recall(("closed", "lake", f"catalog/status/stage={d}/dt={day}/"))[0]
                    if status or day_closed(day, time.time() - FOLDERS_CLOSE_S):
                        listed = set(_listed(ls))  # a folder that this listing did not show keeps it open
                        self._close(where, part, listed.__contains__)
            if more or len(found) > MAX_RUNS:
                cut.append(f"runs/stage={d}/")
            found = found[:MAX_RUNS]
        return {"folders": found, "cut": cut}

    def _top(self, where: str, top: str, *, wait: bool = False) -> dict:
        """The kept listing of top's stage folders, read again after NET_S, or now with wait."""
        return self.list_prefix(where, top, ttl=NET_S, recheck=0 if wait else _recheck(False), wait=wait)

    def _has_stage(self, where: str, top: str, d: str, *, news: bool = False) -> bool:
        """Whether top holds stage d's folder, from one listing for every stage. news: d has a new run ID, so a listing
        without it is read again now."""
        ls = self._top(where, top)
        if news and not ls["truncated"] and f"{top}stage={d}/" not in ls["prefixes"]:
            ls = self._top(where, top, wait=True)
        return ls["truncated"] or f"{top}stage={d}/" in ls["prefixes"]

    def _partition(self, where: str, part: str, recheck: float | None = None, wait: bool = False) -> tuple[dict, bool]:
        """(listing, closed) of one dt= partition. A key that left the listing (an erasure) drops from the cache."""
        old = part_closed(part)
        closed_key = ("closed", where, part)
        found, ls = self.cache.recall(closed_key) if old else (False, None)
        if not found:
            ls = self.list_prefix(where, part, limit=MAX_RUNS, ttl=NET_S, recheck=0 if wait else recheck, wait=wait)
        seen_key = ("partition-seen", where, part)
        _, seen = self.cache.peek(seen_key)
        if seen is None and old:
            seen = self.cache.last(closed_key)
        if seen is not None and seen is not ls:
            for key in set(_listed(seen)) - set(_listed(ls)):
                self._forget_run(where, key)
        self.cache.put(seen_key, KEEP, ls)
        return ls, found

    def _close(self, where: str, part: str, done) -> None:
        """Close a dt= partition when done(key) holds for each key of a fresh listing (a kept one can miss the last
        NET_S). It stays open while AWS throttles or the read fails."""
        if self.cache.backoff():
            return
        try:
            ls, _ = self._partition(where, part, wait=True)
        except Exception:  # noqa: BLE001  open until a later listing
            return
        if ls["truncated"] or not all(done(k) for k in _listed(ls)):
            return
        keep = self.cache.remember if where in DISK_BUCKETS else self.cache.put  # never restricted
        keep(("closed", where, part), DISK_RECHECK_S, ls)

    def _forget_run(self, where: str, key: str) -> None:
        """Forget the kept records of a key that left its partition's listing."""
        if key.startswith("catalog/status/"):
            self.cache.forget(("json", "lake", key))
            rid = key.rsplit("/", 1)[-1].removesuffix(".json")
            if layout.RUN_ID_RE.fullmatch(rid):
                self.cache.forget(("json", "lake", layout.key_for("register", run_id=rid)))
        else:
            self.cache.forget(("json", where, key + "run.json"))

    def catalogue_runs(self, d: str, since: str | None = None) -> list[dict]:
        """Stage d's valid status records as run infos, newest first. A final record is the whole answer (no backend
        call). Another record's run gets its run.json, so RC.view tells a lost run from one that died before its
        status."""
        news, unknown = self._register_news(d)
        recheck = _recheck(unknown or self.cache.last(("stage-moves", d)) is True)
        days = {layout.run_dt(r) for r in news}
        top = f"catalog/status/stage={d}/"
        try:
            if not self._has_stage("lake", "catalog/status/", d, news=bool(news)):
                return []
            ls = self.list_prefix("lake", top, limit=MAX_RUNS, ttl=NET_S, recheck=recheck)
            if days - {_day_of(p) for p in ls["prefixes"]} and not ls["truncated"]:  # a new day: read it again now
                ls = self.list_prefix("lake", top, limit=MAX_RUNS, ttl=NET_S, recheck=0, wait=True)
            keys: list[str] = []
            open_parts: list[tuple[str, list[str]]] = []
            for part in sorted(ls["prefixes"], reverse=True):
                if len(keys) >= MAX_RUNS:
                    break
                if since and _day_of(part) < since:
                    continue
                pls, closed = self._partition("lake", part, recheck, wait=_day_of(part) in days)
                got = sorted(o["key"] for o in pls["objects"] if o["key"].endswith(".json"))
                keys += got
                if not closed and part_closed(part) and not pls["truncated"]:
                    open_parts.append((part, got))
        except NotFound:
            return []
        where = where_of(d)
        keys = keys[:MAX_RUNS]
        infos = [i for i in self.pool.map(lambda k: self._status_info(where, d, k), keys) if i]
        if news:
            self._news_listed(d, news, {k.rsplit("/", 1)[-1].removesuffix(".json") for k in keys})
        if not since:
            self.cache.put(("stage-moves", d), KEEP, any(moves(self.cache.last(("json", "lake", k))) for k in keys))
        done = lambda k: not k.endswith(".json") or settled(self.cache.peek(("json", "lake", k))[1])  # noqa: E731
        for part, got in open_parts:
            if all(done(k) for k in got):
                self._close("lake", part, done)
        return infos

    def _register_news(self, d: str) -> tuple[dict[str, int], bool]:
        """Stage d's new run IDs ({run_id: misses}, unknown), from one shared register listing. The first look is the
        baseline. unknown: every stage is read again after OPEN_TTL."""
        try:
            lss = [
                self.list_prefix("lake", f"catalog/runs/dt={day}/", limit=REGISTER_MAX, ttl=OPEN_TTL)
                for day in register_days()
            ]
        except Exception:  # noqa: BLE001  no data lake (catalogue_runs says so), or not readable now
            return {}, True
        ids = {
            rid
            for ls in lss
            for o in ls["objects"]
            if layout.RUN_ID_RE.fullmatch(rid := o["key"].rsplit("/", 1)[-1].removesuffix(".json"))
        }
        with _NEWS_LOCK:
            seen, news = self.cache.last(("register-seen",)), self.cache.last(("register-news",)) or {}
            new = sorted(ids - seen) if seen is not None else []
            for rid, stage in zip(new, self.pool.map(self._register_stage, new)):
                if stage:
                    news.setdefault(stage, {})[rid] = 0
            news = {s: {r: n for r, n in v.items() if r in ids} for s, v in news.items()}  # past register_days: gone
            self.cache.put(("register-seen",), KEEP, frozenset(ids))
            self.cache.put(("register-news",), KEEP, news)
            return dict(news.get(d) or {}), any(ls["truncated"] for ls in lss)

    def _register_stage(self, run_id: str) -> str | None:
        """The stage that a run's register record names, None when it does not read (the safety net lists it)."""
        key = layout.key_for("register", run_id=run_id)
        try:
            self.check_key("lake", key)
            doc = self.get_json("lake", key, ttl=KEEP, disk=lambda v: True)  # write-once (If-None-Match)
        except Exception:  # noqa: BLE001
            return None
        stage = doc.get("stage") if isinstance(doc, dict) and not doc.get("_unreadable") else None
        return stage if isinstance(stage, str) and prefixes.DIR.fullmatch(stage) else None

    def _news_listed(self, d: str, news: dict[str, int], listed: set[str]) -> None:
        """After a listing of stage d, drop the new IDs it shows. A missing one is looked for once more, then left to
        the safety net."""
        with _NEWS_LOCK:
            mine = (self.cache.last(("register-news",)) or {}).get(d) or {}
            for rid in news:
                if rid in mine:
                    if rid in listed or mine[rid] >= 1:
                        del mine[rid]
                    else:
                        mine[rid] += 1

    def _status_info(self, where: str, d: str, key: str) -> dict | None:
        """One run info of a status record, or None for a record that is unreadable or breaks the rules."""
        try:
            rec = self.status_record(key)
        except Exception:  # noqa: BLE001  left out, as a broken record is
            return None
        if not isinstance(rec, dict) or rec.get("_unreadable") or RC.status_errors(rec, key):
            return None
        rid, st, backend = rec["run_id"], rec["status"], str(rec.get("backend"))
        started, ended = rec.get("started_at"), rec.get("ended_at")
        if st in layout.FINAL_STATUSES:
            t0, t1 = RC.parse_time(started), RC.parse_time(ended)
            # A run cancelled before its start keeps its allocation's time, not its cancel's
            info = {
                "dir": d,
                "run_id": rid,
                "bucket": where,
                "prefix": folder_of(where, d, rid),
                "has_run_json": False,
                "status": st.upper(),
                "started": started,
                "finished": ended,
                "duration_s": int(t1 - t0) if t0 and t1 and t1 >= t0 else None,
                "modified": rec["updated_at"] if started else None,
                "params": {},
                "parents": [],
                "catalogue_final": True,
            }
            # Drop what the folder answered while the run ran, so its end shows
            self._moved(where, d, rid, info["prefix"], None)
            if st in ("failed", "cancelled") and rec.get("reason"):
                info["failure_phase"] = failure_text(mask.for_terminal(str(rec["reason"]))[:300])
            elif st == "failed":
                # No reason in the record: run.json gives it (an ended run.json does not change)
                try:
                    doc = self.get_json(where, info["prefix"] + "run.json", ttl=KEEP, missing_ttl=3600, disk=local_ok)
                except Exception:  # noqa: BLE001  not readable: no reason (the listing does not fail)
                    doc = None
                if phase := failure_phase_of(doc):
                    info["failure_phase"] = failure_text(mask.for_terminal(phase)[:300])
            if st == "succeeded" and where == "gpu" and d in COPY_READERS:
                # Copy-source parents, as in _run_info, so the source's Lineage finds this reader
                try:
                    doc = self.get_json(where, info["prefix"] + "run.json", ttl=KEEP, missing_ttl=3600, disk=local_ok)
                except Exception:  # noqa: BLE001  not readable: no copy parent (the listing does not fail)
                    doc = None
                for e in doc.get("inputs") if isinstance(doc, dict) and isinstance(doc.get("inputs"), list) else []:
                    src = self.copy_source(e.get("uri")) if isinstance(e, dict) else None
                    if src and not any(p["run_id"] == src["run_id"] for p in info["parents"]):
                        info["parents"].append(
                            {"stage": src["dir"], "run_id": src["run_id"], "b": src["b"], "via": src["via"]}
                        )
            # The page's Via, apart from the live execution_arn and instance_id that decide a running status
            compute = {
                k: rec[k] for k in ("sfn_execution", "batch_job_id", "instance_id") if isinstance(rec.get(k), str)
            }
            if compute:
                info["compute"] = compute
            if (where, d) in RECORDLESS:
                # The end writes the result file before the final status: a settled record without it never gets it
                name = RECORDLESS[(where, d)][0]
                rkey = info["prefix"] + name
                try:
                    res = self.cache.get(
                        ("final-head", where, rkey),
                        lambda v: KEEP if v or settled(rec) else 300,
                        lambda: self.head_now(where, rkey),
                        disk=bool if where in DISK_BUCKETS else None,
                    )
                except Exception:  # noqa: BLE001  not readable: not written (the listing does not fail)
                    res = None
                info.update(record=name, **({"record_written": True} if res else {}))
        else:
            version = (st, rec.get("attempt"), rec.get("updated_at"))
            info = self._run_info(where, d, rid, base=self.run_base(where, d, rid), version=version)
            doc = self.get_json(where, info["prefix"] + "run.json") if info["has_run_json"] else None
            doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else None
            info["status"] = info["status"] or RC.view(status=rec, run_json=doc)["status"].upper()
            if info["status"] == "LOST":  # the page's why
                info.update(record_was=st, deadline=rec.get("deadline_at"))
            if st == "allocated":  # no attempt claimed it (_merged says what it waits for)
                info.update(unclaimed=True, pipeline=rec.get("pipeline"))
        # job: the launch's stage (run_step tells one folder's stages apart by it)
        info.update(
            backend="sfn" if backend.startswith("sfn") else backend,
            verdict=rec.get("verdict"),
            label=rec.get("label"),
            catalogue=True,
            job=rec.get("job"),
        )
        reg = [dict(zip(("stage", "run_id"), p.split("/", 1))) for p in rec.get("parents") or []]
        if not info["parents"] or info.get("catalogue_final"):
            info["parents"] += [p for p in reg if not any(q.get("run_id") == p.get("run_id") for q in info["parents"])]
        return info

    def runs(self, d: str, where: str = "gpu", since: str | None = None, status: str | None = None) -> list[dict]:
        """Every run of stage d, newest first: status records and folders without one, merged with their compute."""
        if not prefixes.DIR.fullmatch(d or ""):
            raise BadKey("bad run directory")
        self.check_key(where, f"runs/stage={d}/")
        cat = self.catalogue_runs(d, since) if layout.status_stage_ok(d) else []
        known = {i["run_id"] for i in cat}
        folders = [
            f
            for f in self.run_folders_listed(where, d, since)["folders"]
            if f[0] not in known and not (since and _before(f[0], since))
        ]
        rows = self._merged(
            where, d, cat + list(self.pool.map(lambda f: self._run_info(where, d, f[0], base=f[1]), folders))
        )
        if since:
            rows = [r for r in rows if not r["time"] or r["time"][:10] >= since]
        return [r for r in rows if status_matches(r["status"], status)] if status else rows

    def with_params(self, rows: list[dict], where: str, want) -> list[dict]:
        """The rows whose run.json params match every (KEY, VALUE) of want (param_text), with their params. A KEY given
        twice must match both. A final record's row reads its run.json once."""

        def params(r: dict) -> dict:
            if not r.get("catalogue_final"):
                return r.get("params") or {}
            try:
                doc = self.get_json(where, r["prefix"] + "run.json", ttl=KEEP, missing_ttl=3600, disk=local_ok)
            except Exception:  # noqa: BLE001  not readable: no params (the listing does not fail)
                doc = None
            p = doc.get("params") if isinstance(doc, dict) and not doc.get("_unreadable") else None
            return p if isinstance(p, dict) else {}

        pairs = list(want.items() if isinstance(want, dict) else want)
        got = list(self.pool.map(params, rows))
        return [
            {**r, "params": p} for r, p in zip(rows, got) if all(k in p and param_text(p[k]) == v for k, v in pairs)
        ]

    def run_status(self, where: str, d: str, run_id: str, *, poll: bool = False) -> dict:
        """One run as runs() lists it, without a listing. record_status: run.json's own status (a loop child shows its
        parent's execution). poll: lib.follow's poll (run.json and the instance or job only)."""
        if not prefixes.DIR.fullmatch(d or "") or not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey(f"{d}/{run_id} is not STAGE/RUN_ID")
        self.check_key(where, f"runs/stage={d}/")
        info = self._run_info(where, d, run_id, log_time=not poll)
        own = info["status"] if info["has_run_json"] else None
        return {**self._merged(where, d, [info], executions=not poll)[0], "record_status": own}

    def run_row(self, where: str, d: str, run_id: str) -> dict:
        """One run as runs() lists it, from its status record, else its folder. A run that runs() does not list is its
        folder's info, not merged."""
        info = None
        if layout.status_stage_ok(d) and layout.RUN_ID_RE.fullmatch(run_id or ""):
            key = layout.status_key(d, run_id)
            self.check_key("lake", key)
            try:
                info = self._status_info(where_of(d), d, key)
            except NotFound:  # no data lake: the folder answers
                info = None
        if info is None:
            info = self._run_info(where, d, run_id)
            # Nothing read in the folder: one listing tells
            if not (info["has_run_json"] or info.get("record_written") or info.get("modified")) and not self.has_folder(
                where, info["prefix"]
            ):
                return info
        return self._merged(where, d, [info])[0]

    def _merged(self, where: str, d: str, infos: list[dict], *, executions: bool = True) -> list[dict]:
        now = dt.datetime.now(dt.timezone.utc)
        rec = RECORDLESS.get((where, d))
        # A record-less run whose log is older than the billing guard has ended (EC2 is not asked)
        past = {
            i["run_id"]
            for i in infos
            if rec and not i.get("status") and (age_s(i.get("modified"), now) or 0) > rec[2] * 60 + stages.CLOCK_SKEW_S
        }
        open_ = [i for i in infos if not i.get("catalogue_final")]
        limits = stage_limits() if where == "gpu" else {}  # read once per list
        if where == "gpu":
            if executions:
                self._merge_executions(d, open_)
            # A failed run.json past every attempt's limit and capacity wait cannot relaunch: ask EC2 every NET_S. A run
            # without run.json is asked every 20 s (a later pipeline step has its ID from the pipeline's start).
            wait_s = sum(stages.CAPACITY_BACKOFF_S)
            gone = {
                i["run_id"]
                for i in open_
                if i["has_run_json"]
                and (lim := limit_min(d, i, limits))
                and (age_s(name_time(i["run_id"]), now) or 0)
                > (stages.SPOT_RELAUNCHES + 1) * (lim * 60 + wait_s) + stages.CLOCK_SKEW_S
            }
            self._merge_instances(open_, slow=gone)
        elif rec:
            self._merge_instances(open_, where, skip=past)
        for i in infos:
            # The page's Via. A direct EC2 run has no execution to miss past the newest page
            if i.get("execution_arn"):
                i["backend"] = "sfn"
            if i.get("backend") == "ec2":
                i.pop("executions_checked", None)
            i["time"] = i.get("started") or i.get("execution_started") or i.get("modified") or name_time(i["run_id"])
            # An end without run.json or result file
            ended = i.get("instance_state") == "terminated" or i["run_id"] in past
            # An unclaimed allocated run is never lost: running while its instance boots (it bills), else ALLOCATED.
            # Only its own execution decides, not a loop's
            unclaimed = (
                i.get("unclaimed")
                and not i.get("has_run_json")
                and not (i.get("execution_arn") and not i.get("execution_parent"))
            )
            if unclaimed:
                i["status"] = ("RUNNING" if i.get("relaunched_as") else i.get("instance_status")) or (
                    "NO_RUN_JSON" if i.get("instance_state") else "ALLOCATED"
                )
            else:
                # A running relaunch beats the first attempt's run.json. A live instance beats LOST: a launch that
                # waited for capacity can pass the deadline while it bills
                lost = i.get("status") == "LOST"
                i["status"] = (
                    i.get("execution_status")
                    or ("RUNNING" if i.get("relaunched_as") else None)
                    or (i.get("instance_status") if lost else None)
                    or i.get("status")
                    or i.get("instance_status")
                    or (("NO_RESULT" if rec else "NO_RUN_JSON") if ended else "UNKNOWN")
                )
                if lost and state(i["status"]) == "running":
                    i["past_deadline"] = True  # its execution or instance runs: the page says so, never "gone"
            # Running time counts from the run's own start. A loop child does not use its parent's times (NuRec's hours
            # do not count against AlpaSim's limit). A relaunch's run.json is the earlier attempt's
            own = not i.get("execution_parent")
            since = (
                i.get("relaunch_launched")
                or i.get("started")
                or (own and i.get("execution_started"))
                or i.get("instance_launched")
                or (own and name_time(i["run_id"]))
            )
            done = not i.get("relaunched_as") and (i.get("finished") or i.get("duration_s") is not None)
            limit = limit_min(d, i, limits) if where == "gpu" else None
            elapsed = age_s(since, now) if limit and since and not done and state(i["status"]) == "running" else None
            if elapsed is not None:
                # Past its record's deadline is overdue too, also after a late start
                overdue = elapsed > limit * 60 or bool(i.get("past_deadline"))
                i.update(limit_min=limit, running_s=int(elapsed), overdue=overdue)
        if where == "gpu" and executions:
            self._allocated_notes(infos, now)
        infos.sort(key=lambda i: i["time"] or "", reverse=True)
        return infos

    def _allocated_notes(self, infos: list[dict], now: dt.datetime) -> None:
        """What an allocated GPU run waits for, and whether it never starts (unstarted: `runs cancel` it). Nothing is
        certain when the executions are cut or a backend queues the run."""
        for i in infos:
            if i["status"] != "ALLOCATED":
                continue
            pid = (i.get("pipeline") or {}).get("pipeline_id")
            young = (age_s(name_time(pid or i["run_id"]), now) or 0) < PIPELINE_START_S
            if i.get("execution_parent"):
                x, cut = {"name": i["execution_arn"].rsplit(":", 1)[-1], "status": i["execution_status"]}, False
            elif pid:
                got = self.pipeline_execution(pid)
                x, cut = got["execution"], got["more"]
            else:
                x, cut = None, bool(i.get("executions_checked"))
            if x and state(x["status"]) == "running":
                i["waiting"] = f"Waiting to start (the earlier steps of {x['name']} run)"
            elif x:
                i.update(waiting=f"Will not start: {x['name']} ended {x['status']}", unstarted=True)
            elif cut or young or i.get("backend") not in ("ec2", "sfn"):
                i["waiting"] = "Waiting to start" + (f" (pipeline {pid})" if pid else "")
            else:
                i.update(waiting="Not started: its launch did not start it", unstarted=True)

    def pipeline_parents(self, infos: list[dict], exes: list[dict]) -> dict[str, dict]:
        """{run ID: the loop or Map execution that started it}, from each execution's input. Only executions up to
        PIPELINE_START_S after a run's time are read: a pipeline allocates child IDs just before its start."""
        times = sorted(layout.run_id_ms(i["run_id"]) / 1000 for i in infos if layout.RUN_ID_RE.fullmatch(i["run_id"]))
        if not times:
            return {}

        def near(x) -> bool:
            s = epoch_s(x.get("started"))
            return s is not None and any(t - 1 <= s <= t + PIPELINE_START_S for t in times)

        cands = [x for x in exes if x["machine"] in PREFIX_MACHINES and near(x)]
        out: dict[str, dict] = {}

        def children(x):
            try:
                return self.pipeline_children(x["machine"], x["arn"])
            except Exception:  # noqa: BLE001  unreadable: its runs show without their parent
                return None

        for x, got in zip(cands, self.pool.map(children, cands)):
            for r in (got or {}).get("runs", []):
                out.setdefault(r["run_id"], x)
        return out

    def _merge_executions(self, d: str, infos: list[dict]) -> None:
        keys = DIR_MACHINES.get(d, ())
        exes = [x for key in keys for x in self.executions(key)]
        by_name = {x["name"]: x for x in exes}
        parents = self.pipeline_parents([i for i in infos if i["run_id"] not in by_name], exes)
        # Past EXEC_PAGE, a run without its execution may belong to an older one
        cut = [k for k in keys if self.execution_page(k)["more"]]
        for i in infos:
            x = by_name.get(i["run_id"])
            parent = None if x else parents.get(i["run_id"])
            if x or parent:
                x = x or parent
                i.update(
                    execution_arn=x["arn"],
                    execution_status=x["status"],
                    execution_started=x["started"],
                    execution_machine=x["machine"],
                )
                if parent:
                    i["execution_parent"] = True  # a loop's or Map's execution (not this run's alone)
            elif cut:
                i["executions_checked"] = {"newest": prefixes.EXEC_PAGE, "machines": cut}

    def _merge_instances(
        self, infos: list[dict], where: str = "gpu", skip: set[str] = frozenset(), slow: set[str] = frozenset()
    ) -> None:
        """The EC2 instance of runs without a succeeded run.json. The RunId tag finds every attempt (run-gpu.sh
        relaunches under the same ID): the first is the run's instance, a later live one its relaunch. skip: past the
        billing guard. slow: read every NET_S."""

        def candidate(i: dict) -> bool:
            if not layout.RUN_ID_RE.fullmatch(i["run_id"]):
                return False
            if where != "gpu":
                return not i["has_run_json"] and not i.get("status") and i["run_id"] not in skip
            return not i["has_run_json"] or (
                i.get("status") != "SUCCEEDED" and (i.get("attempt") or 1) <= stages.SPOT_RELAUNCHES
            )

        ids = [i["run_id"] for i in infos if candidate(i)]
        if not ids:
            return
        tagged: dict[str, list[dict]] = collections.defaultdict(list)
        ec2 = self.aws.client("ec2", where)
        for part, ttl in (([x for x in ids if x not in slow], 20), ([x for x in ids if x in slow], NET_S)):
            for n in range(0, len(part), 200):
                chunk = part[n : n + 200]

                def fetch(chunk=chunk):
                    r = ec2.describe_instances(Filters=[{"Name": "tag:RunId", "Values": chunk}])
                    return [_instance(x) for res in r.get("Reservations", []) for x in res.get("Instances", [])]

                for x in self.cache.get(("ec2", where, "tag:RunId", tuple(chunk)), ttl, fetch):
                    if x["tags"].get("RunId") in chunk:
                        tagged[x["tags"]["RunId"]].append(x)
        for i in infos:
            group = sorted(tagged.get(i["run_id"], ()), key=lambda y: y["launched"] or "")
            if not group:
                continue
            x = group[0]
            i.update(instance_id=x["id"], backend="sfn" if any(y["tags"].get("SfnExecution") for y in group) else "ec2")
            i["instance_state"] = x["state"]
            # the newest launch is the current attempt (a relaunch after a Spot reclaim)
            cur = group[-1]
            i.update(
                instance_type=cur.get("type") or "",
                instance_market=cur.get("market") or "",
                instance_zone=cur.get("zone") or "",
            )
            if x["launched"]:
                i["instance_launched"] = x["launched"]
            if x["state"] in _LIVE:
                i["instance_status"] = "RUNNING"
            elif where == "gpu":
                # The newest launch is a relaunch while it runs, unless run.json is already its own
                cur = group[-1]
                if cur["state"] in _LIVE and len(group) > (i.get("attempt") or 1):
                    i.update(
                        relaunched_as=cur["id"], relaunch_launched=cur["launched"], relaunch_reason=group[-2]["reason"]
                    )

    def run_dirs(self, where: str) -> dict[str, str]:
        """The bucket's stages, each with its runs/stage=<dir>/ folder (one kept listing)."""
        bucket = LAYOUT_BUCKET[where]
        out: dict[str, str] = {}
        for p in self._top(where, "runs/")["prefixes"]:
            d = p[len("runs/stage=") : -1] if p.startswith("runs/stage=") else ""
            if layout.run_dir_ok(bucket, d):
                out[d] = p
        # A stage with status records but no folder yet (all its runs allocated) counts too
        try:
            for p in self._top("lake", "catalog/status/")["prefixes"]:
                d = p[len("catalog/status/stage=") : -1]
                if layout.run_dir_ok(bucket, d) and d not in out:
                    out[d] = f"runs/stage={d}/"
        except NotFound:
            pass
        return out

    def overview(self, where: str = "gpu") -> list[dict]:
        """`runs list` without DIR: per stage, the runs by state, the newest and the cut. The stages use a pool of their
        own: a task must never wait on the pool it runs in."""
        ds = list(self.run_dirs(where))

        def row(d: str) -> dict:
            rs = self.runs(d, where)
            return {
                "dir": d,
                "runs": len(rs),
                "states": dict(collections.Counter(state(r["status"]) for r in rs)),
                "newest": {k: rs[0][k] for k in ("run_id", "status", "time")} if rs else None,
                "truncated": self.runs_truncated(d, where),
            }

        with CtxPool(max_workers=4) as dirs:
            return list(dirs.map(row, ds))

    def run_files(
        self, where: str, d: str, run_id: str, keep: tuple | None = None, *, settled_run: bool = False
    ) -> dict:
        """Every object in the run's folder, up to MAX_LIST plus _past_cut. settled_run: on disk too, read again after
        DISK_RECHECK_S (a lifecycle rule or an erasure can delete files)."""
        if not prefixes.DIR.fullmatch(d or "") or not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey("bad run")
        prefix = self.run_base(where, d, run_id)
        self.check_key(where, prefix)
        disk = DISK_RECHECK_S if keep and settled_run else None
        ls = self.list_prefix(where, prefix, delimiter=False, ttl=10, keep=keep, disk=disk)
        if ls["truncated"]:
            ls = self._past_cut(where, prefix, ls, keep, disk)
        return {**ls, "prefix": prefix}

    def _past_cut(self, where: str, prefix: str, ls: dict, keep: tuple | None, disk: float | None = None) -> dict:
        """A cut listing plus the top-level files and the first objects of later folders, so a render's video/ and
        run.json show after its raw frames. It stays truncated."""
        last = max((o["key"] for o in ls["objects"]), default=prefix)
        top = self.list_prefix(where, prefix, ttl=10, keep=keep, disk=disk)
        # S3 lists in key order: only folders after the last listed key were not reached
        later = [p for p in top["prefixes"] if p > last][: prefixes.SUB_FOLDERS]

        def sub(p: str) -> list[dict]:
            ls = self.list_prefix(where, p, delimiter=False, limit=prefixes.SUB_LIST, ttl=10, keep=keep, disk=disk)
            return ls["objects"][: prefixes.SUB_LIST]

        with CtxPool(max_workers=4) as pool:
            subs = list(pool.map(sub, later))
        seen = {o["key"] for o in ls["objects"]}
        more = [o for o in [*top["objects"], *(o for s in subs for o in s)] if o["key"] not in seen]
        return {**ls, "objects": sorted([*ls["objects"], *more], key=lambda o: o["key"]), "truncated": True}

    def runs_truncated(self, d: str, where: str = "gpu") -> bool:
        """Whether a listing of stage d stopped at MAX_RUNS folders (the same kept listings as runs())."""
        return bool(self.run_folders_listed(where, d)["cut"])

    def list_notes(self, d: str, where: str, since: str | None = None) -> list[str]:
        """The notes of listings cut at MAX_RUNS folders."""
        return [
            f"More than {MAX_RUNS:,} run folders in {top}: this list holds {MAX_RUNS:,}, from the newest day back, so "
            "older runs may be missing"
            for top in self.run_folders_listed(where, d, since)["cut"]
        ]

    @staticmethod
    def executions_more(infos: list[dict]) -> list[str]:
        """The machines past EXEC_PAGE with a run whose execution was not found (keys: the page writes the sentence)."""
        return sorted({k for i in infos for k in (i.get("executions_checked") or {}).get("machines", ())})

    def folderless(self, d: str, infos: list[dict]) -> list[dict]:
        """This directory's failed and starting executions without a run row (newest EXEC_PAGE). A loop or Map
        execution counts in its first directory only."""
        # A list cut at MAX_RUNS cannot tell a missing folder from an unlisted one: none are shown
        if self.runs_truncated(d):
            return []
        # A stage machine names its execution by the run ID: a record-only row (no execution_arn) still matches
        matched = {i.get("execution_arn") for i in infos}
        ids = {i.get("run_id") for i in infos}
        home = lambda key: next(dd for dd, ks in DIR_MACHINES.items() if key in ks)  # noqa: E731
        return [
            {**x, "dir": d, **({"starting": True} if state(x["status"]) == "running" else {})}
            for key in DIR_MACHINES.get(d, ())
            if home(key) == d
            for x in self.executions(key)
            if x["arn"] not in matched and x["name"] not in ids and state(x["status"]) in ("failed", "running")
        ]

    def copy_source(self, uri) -> dict | None:
        """A copy step's destination URI (COPY_STEPS) → its source run {b, dir, run_id, via} when the source's run.json
        exists, else None."""
        m = re.fullmatch(r"s3://([a-z0-9.-]{3,63})/(.+)", uri) if isinstance(uri, str) else None
        if not m or ".." in m.group(2):
            return None
        try:  # an unreadable source adds no parent (the list does not fail)
            if m.group(1) != self.bucket("gpu"):
                return None
            for pat, cands in COPY_STEPS:
                mm = pat.fullmatch(m.group(2))
                if not mm:
                    continue
                rid = mm.group(1)

                def fetch(rid=rid, cands=cands):
                    for w, d, via in cands:
                        if self.bucket(w) and self.head(w, self.run_base(w, d, rid) + "run.json"):
                            return {"b": w, "dir": d, "run_id": rid, "via": via}
                    return None

                # A found source's run.json stays: kept for good, on disk too
                return self.cache.get(("copy-source", pat.pattern, rid), lambda v: KEEP if v else 300, fetch, disk=bool)
        except Exception:  # noqa: BLE001
            return None
        return None

    def child_dirs(self) -> tuple[str, ...]:
        """The GPU folders whose runs can read another run: GPU_DIRS and the external stages of runs/."""
        try:
            ext = sorted(d for d in self.run_dirs("gpu") if layout.ext_stage(d))
        except Exception:  # noqa: BLE001  the built-in folders are still read
            ext = []
        return (*GPU_DIRS, *ext)

    def child_index(self) -> dict[tuple, list[dict]]:
        """(stage, run_id, bucket) of a parent → the GPU runs that read it, from one pass over child_dirs()."""

        def listed(cd: str) -> list[dict]:
            try:
                return self.runs(cd)
            except Exception:  # noqa: BLE001
                return []

        # A pool of their own, as overview()
        ds = self.child_dirs()
        with CtxPool(max_workers=8) as dirs:
            got = list(zip(ds, dirs.map(listed, ds)))
        out: dict[tuple, list[dict]] = {}
        for cd, rs in got:
            for i in rs:
                named = set()
                for p in i["parents"]:
                    # A register record's parent is in its stage's bucket. A parent's first entry gives its via
                    k = (p.get("stage"), p.get("run_id"), p.get("b") or where_of(str(p.get("stage"))))
                    if not all(isinstance(x, str) for x in k) or k in named:  # not text: it names no run
                        continue
                    named.add(k)
                    via = p.get("via")
                    out.setdefault(k, []).append(
                        {
                            "dir": cd,
                            "run_id": i["run_id"],
                            "status": i["status"],
                            "time": i.get("time"),
                            **({"result": i["result"]} if i.get("result") else {}),
                            **({"via": via} if via else {}),
                        }
                    )
        return out

    def children(self, d: str, run_id: str, where: str = "gpu", index=None) -> list[dict]:
        """The GPU runs that read this run, through run.json's parents or a copy step. Outside the artifacts bucket only
        LAKE_CHILD_DIRS have readers. index: a cached child_index."""
        if where != "gpu" and d not in LAKE_CHILD_DIRS:
            return []
        return [dict(c) for c in (index or self.child_index)().get((d, run_id, where), [])]

    def parents_of(self, x: dict, names: dict[str, str]) -> list[dict]:
        """The parent runs of run.json x and the source run of each copied input. A run under a hidden prefix is left
        out."""
        out = []
        for p in _objs(x.get("parents")):
            st, rid, uri = p.get("stage"), p.get("run_id"), p.get("run_uri")
            if not (isinstance(st, str) and isinstance(rid, str) and prefixes.RUN_ID.fullmatch(rid)):
                continue
            dd = stages.runs_dir(st) if st in stages.STAGES else st
            at = uri_ref(uri, names) if isinstance(uri, str) else {}
            w = at.get("b") or "gpu"
            if not prefixes.DIR.fullmatch(dd):
                continue
            got = layout.parse_run_folder(LAYOUT_BUCKET[w], at["key"]) if at.get("key") else None
            base = got["prefix"] if got and not got["path"] and (got["stage"], got["run_id"]) == (dd, rid) else None
            try:  # a runtime role writes run.json: a run under a hidden prefix is neither read nor shown
                self.check_key(w, (base or folder_of(w, dd, rid)) + "run.json")
            except ValueError:
                continue
            out.append({"b": w, "dir": dd, "run_id": rid, **({"prefix": base} if base else {})})
        out += [{**src, "status": None} for e in _objs(x.get("inputs")) if (src := self.copy_source(e.get("uri")))]
        return out

    def lineage_time(self, where: str, d: str, run_id: str) -> dict:
        """`runs lineage REF --time`: the time of a run, its input runs and its readers one stage down (so a scene's
        cost is its total and its readers'). No price and no result value."""
        if not prefixes.DIR.fullmatch(d or "") or not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey("bad run")
        prefix = self.run_base(where, d, run_id)
        self.check_key(where, prefix)
        names = self.bucket_names()

        def record(x: dict) -> dict:
            try:  # a run.json that does not read is a run without a recorded time, not the end of the walk
                doc = self.get_json(
                    x["b"], (x.get("prefix") or self.run_base(x["b"], x["dir"], x["run_id"])) + "run.json"
                )
            except Exception:  # noqa: BLE001
                return {}
            return doc if isinstance(doc, dict) and not doc.get("_unreadable") else {}

        def row(x: dict, doc: dict, depth: int | None = None) -> dict:
            st = doc.get("status")
            return {
                "run": f"{x['dir']}/{x['run_id']}",
                "b": x["b"],
                **({} if depth is None else {"depth": depth}),
                "status": st if isinstance(st, str) else x.get("status"),
                **({"via": x["via"]} if x.get("via") else {}),
                **RM.run_time(doc),
            }

        level, seen = [{"b": where, "dir": d, "run_id": run_id, "prefix": prefix}], {(where, d, run_id)}
        rows, cut = [], False
        for depth in range(TIME_DEPTH + 1):
            nxt = []
            for x, doc in zip(level, list(self.pool.map(record, level))):
                rows.append(row(x, doc, depth))
                for p in self.parents_of(doc, names):
                    k = (p["b"], p["dir"], p["run_id"])
                    if k in seen:
                        continue
                    if len(seen) >= TIME_RUNS_MAX:
                        cut = True
                        continue
                    seen.add(k)
                    nxt.append(p)
            level = nxt
            if not level:
                break
        cut = cut or bool(level)  # parents past TIME_DEPTH levels were not read
        kids = [{"b": "gpu", **c} for c in self.children(d, run_id, where)]

        def listing_cut(cd: str) -> bool:
            try:
                return self.runs_truncated(cd)
            except Exception:  # noqa: BLE001  a list that does not read may hide readers too
                return True

        # runs() keeps the newest MAX_RUNS: a cut list may hide older readers
        kids_cut = len(kids) > TIME_RUNS_MAX or (
            (where == "gpu" or d in LAKE_CHILD_DIRS) and any(listing_cut(cd) for cd in self.child_dirs())
        )
        kids = kids[:TIME_RUNS_MAX]
        readers = [row(x, doc) for x, doc in zip(kids, list(self.pool.map(record, kids)))]
        by = {}
        for r in rows:
            by.setdefault(r["run"].split("/", 1)[0], []).append(r)
        return {
            "run": f"{d}/{run_id}",
            "runs": rows,
            "total": time_total(rows),
            "by_stage": [{"stage": s, **time_total(rs)} for s, rs in by.items()],
            "readers": readers,
            "readers_total": time_total(readers),
            "truncated": cut,
            "readers_truncated": kids_cut,
        }

    def lineage(self, where: str, d: str, run_id: str) -> dict:
        """What a run read → the run → what it wrote, with parents and children followed LINEAGE_HOPS stages."""
        if not prefixes.DIR.fullmatch(d or "") or not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey("bad run")
        prefix = self.run_base(where, d, run_id)
        self.check_key(where, prefix)
        names = self.bucket_names()
        read = lambda w, k: (lambda x: x if isinstance(x, dict) and not x.get("_unreadable") else {})(  # noqa: E731
            self.get_json(w, k)
        )
        doc = read(where, prefix + "run.json")
        parents_of = lambda x: self.parents_of(x, names)  # noqa: E731
        seen = {(where, d, run_id)}
        node = lambda x: f"{x['b']}/{x['dir']}/{x['run_id']}"  # noqa: E731
        ref = lambda x: (
            {
                k: x[k]
                for k in ("b", "dir", "run_id", "status", "time", "result", "via", "to", "brief")  # noqa: E731
                if x.get(k) is not None or k == "status"
            }
            | {"id": node(x)}
        )

        def role(dx: dict, y: dict) -> str | None:
            """The input of run.json dx that run y wrote: a key in y's folder or a copy step's output of y."""
            for e in _objs(dx.get("inputs")):
                u = e.get("uri")
                at = uri_ref(u, names) if isinstance(u, str) else {}
                got = (
                    layout.parse_run_folder(LAYOUT_BUCKET[at["b"]], at["key"])
                    if at.get("key") and at.get("b") in LAYOUT_BUCKET
                    else None
                )
                src = (got["stage"], got["run_id"]) if got else None
                if src is None and (c := self.copy_source(u)):
                    src = (c["dir"], c["run_id"])
                if src == (y["dir"], y["run_id"]):
                    return e["name"] if isinstance(e.get("name"), str) and _NAME.fullmatch(e["name"]) else None
            return None

        def walk(level: list[dict], fill, more, late) -> list[dict]:
            """Place up to LINEAGE_HOPS stages from level. A run already placed adds each later _to, so a run that
            leads to two runs keeps both lines."""
            levels, placed = [], {}
            for _ in range(LINEAGE_HOPS):
                uniq: dict[tuple, dict] = {}
                for x in level:
                    k = (x["b"], x["dir"], x["run_id"])
                    if k in placed and x.get("_to") and x["_to"]["id"] not in {t["id"] for t in placed[k]["to"]}:
                        placed[k]["to"].append(late(placed[k], x["_to"]))
                    if k not in seen:
                        y = uniq.setdefault(k, {**x, "to": []})
                        y["via"] = y.get("via") or x.get("via")  # a parent both ways: the copy step is named
                    if k in uniq and x.get("_to") and x["_to"] not in uniq[k]["to"]:
                        uniq[k]["to"].append(x["_to"])
                if not uniq:
                    break
                seen.update(uniq)
                # Read at most four times the cut. The total counts all
                xs = sorted(
                    (fill(x) for x in list(uniq.values())[: LINEAGE_PER_LEVEL * 4]),
                    key=lambda x: x.get("time") or "",
                    reverse=True,
                )[:LINEAGE_PER_LEVEL]
                # Runs that lead on come first: the page shows a stage's first three, so a joining run is not hidden in
                # +N more
                nexts = [more(x) for x in xs]
                linked = [any((y["b"], y["dir"], y["run_id"]) not in seen for y in ys) for ys in nexts]
                order = sorted(range(len(xs)), key=lambda i: not linked[i])
                runs = [ref(xs[i]) for i in order]
                placed.update(((x["b"], x["dir"], x["run_id"]), x) for x in runs)
                levels.append({"runs": runs, "total": len(uniq)})
                level = [y for i in order for y in nexts[i]]
            for x in level if levels else ():
                k = (x["b"], x["dir"], x["run_id"])
                if k in placed and x.get("_to") and x["_to"]["id"] not in {t["id"] for t in placed[k]["to"]}:
                    placed[k]["to"].append(late(placed[k], x["_to"]))
            return relayer(levels)

        def relayer(levels: list[dict]) -> list[dict]:
            """Place each run one stage beyond the farthest run it leads to. A stage's cut runs count in its first run's
            stage, whose runs come first: the page links a cut to its first run's step."""
            col = {r["id"]: i for i, lv in enumerate(levels) for r in lv["runs"]}
            for _ in range(len(col)):
                moved = False
                for r in (r for lv in levels for r in lv["runs"]):
                    c = max((col[t["id"]] + 1 for t in r["to"] if t["id"] in col), default=0)
                    if c > col[r["id"]]:
                        col[r["id"]], moved = c, True
                if not moved:
                    break
            out = [{"runs": [], "total": 0} for _ in range(max(col.values(), default=-1) + 1)]
            for r in (r for lv in levels for r in lv["runs"]):
                out[col[r["id"]]]["runs"].append(r)
            for lv in out:
                lv["total"] = len(lv["runs"])
            for lv in levels:
                if lv["total"] > len(lv["runs"]) and lv["runs"]:
                    at, ids = out[col[lv["runs"][0]["id"]]], {r["id"] for r in lv["runs"]}
                    at["total"] += lv["total"] - len(lv["runs"])
                    at["runs"].sort(key=lambda r: r["id"] not in ids)
            return out

        # A parent's status comes from its run.json, not from runs() (slow while cold)
        def up_fill(x: dict) -> dict:
            i = self._run_info(x["b"], x["dir"], x["run_id"], base=x.get("prefix"))
            return {
                **x,
                "prefix": i["prefix"],
                "status": i.get("status"),
                "time": i.get("started") or i.get("modified") or name_time(x["run_id"]),
                "result": i.get("result"),
                "brief": run_brief(read(x["b"], i["prefix"] + "run.json")),
            }

        def up_more(x: dict, dx: dict | None = None) -> list[dict]:
            dx = read(x["b"], x["prefix"] + "run.json") if dx is None else dx
            return [{**y, "_to": {"id": node(x), "role": role(dx, y)}} for y in parents_of(dx)]

        index = functools.cache(self.child_index)
        kids_of = lambda x: [  # noqa: E731
            {"b": "gpu", **c, "_to": {"id": node(x)}} for c in self.children(x["dir"], x["run_id"], x["b"], index)
        ]
        run_of = lambda i: dict(zip(("b", "dir", "run_id"), i.split("/")))  # noqa: E731
        child_doc = lambda x: read(x["b"], self.run_base(x["b"], x["dir"], x["run_id"]) + "run.json")  # noqa: E731

        # Read in the fill, so a stage reads only the runs that it keeps
        def down_fill(x: dict) -> dict:
            dx = child_doc(x)
            return {**x, "brief": run_brief(dx), "to": [{**t, "role": role(dx, run_of(t["id"]))} for t in x["to"]]}

        me = {"b": where, "dir": d, "run_id": run_id}
        up = walk(up_more(me, doc), up_fill, up_more, lambda x, t: t)
        down = walk(kids_of(me), down_fill, kids_of, lambda x, t: {**t, "role": role(child_doc(x), run_of(t["id"]))})
        status = doc.get("status") if isinstance(doc.get("status"), str) else None
        io = self.lineage_io(where, d, run_id, prefix, doc, names)
        # Inputs that no run wrote, by location, not name: a parent's input is never a source
        in_run = lambda e: (  # noqa: E731
            e.get("b") in LAYOUT_BUCKET
            and layout.parse_run_folder(LAYOUT_BUCKET[e["b"]], e.get("key") or "") is not None
        )
        sources = [
            {**e, "brief": run_brief({"inputs": [e]})}
            for e in io["inputs"]
            if e.get("name") != "run_prefix" and not e.get("run") and not in_run(e) and not self.copy_source(e["uri"])
        ][:LINEAGE_PER_LEVEL]
        return {
            "self": {**me, "id": node(me), "status": status, "brief": run_brief(doc)},
            **io,
            "sources": sources,
            "up": up,
            "down": down,
        }

    def lineage_io(self, where: str, d: str, run_id: str, prefix: str, doc: dict, names: dict[str, str]) -> dict:
        """A run's inputs, own outputs (own_write), models and images from run.json, as the page opens them. It reads no
        other run."""
        read = lambda w, k: (lambda x: x if isinstance(x, dict) and not x.get("_unreadable") else {})(  # noqa: E731
            self.get_json(w, k)
        )

        def entry(e: dict) -> dict:
            x = {"name": e.get("name") if isinstance(e.get("name"), str) else None, **uri_ref(e["uri"], names)}
            try:  # a prefix the UI cannot open is its location only (no dead link)
                if x.get("key"):
                    self.check_key(x["b"], x["key"])
            except ValueError:
                x = {"name": x["name"], "uri": x["uri"]}
            if x.get("key") and not x["key"].endswith("/"):
                x["kind"] = prefixes.kind_of(x["key"])  # whether the page can Play or Read it
            # A run folder (with or without its last "/") opens its run page
            got = layout.parse_run_folder(LAYOUT_BUCKET[x["b"]], x["key"].rstrip("/") + "/") if x.get("key") else None
            if got and not got["path"]:
                x["run"] = {"dir": got["stage"], "id": got["run_id"]}
            return x

        io = lambda k: [entry(e) for e in _objs(doc.get(k)) if isinstance(e.get("uri"), str)]  # noqa: E731
        lake = next((n for n, w in names.items() if w == "lake"), None)
        # Runner code writes run.json: own_write decides
        nc = {
            p["run_id"]
            for p in _objs(doc.get("parents"))
            if p.get("stage") == "ncore" and isinstance(p.get("run_id"), str)
        }
        inputs = io("inputs")
        staged = sequence_staged(d, doc.get("params"))
        outputs = [x for x in io("outputs") if own_write(where, d, run_id, prefix, names, nc, x["uri"], staged)]
        if where == "lake" and lake and not inputs:
            # No inputs in run.json: an NCore conversion read raw/<drive>/, a search its example and its hits (checked)
            params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
            drive = params.get("drive")
            if d == "ncore" and isinstance(drive, str) and len(drive) <= 128 and ingest.rig().DRIVE_ID.fullmatch(drive):
                inputs = [{"name": "drive", "uri": f"s3://{lake}/raw/{drive}/", "b": "lake", "key": f"raw/{drive}/"}]
            elif d == "search-query":
                res = read("lake", prefix + "result.json")
                ex = res.get("example")
                if isinstance(ex, str) and SG.HIT_KEY.fullmatch(ex) and ".." not in ex:
                    inputs = [
                        {
                            "name": "example",
                            "uri": f"s3://{lake}/{ex}",
                            "b": "lake",
                            "key": ex,
                            "kind": prefixes.kind_of(ex),
                        }
                    ]
                hits = [search_hit(x, lake) for x in (res["hits"] if isinstance(res.get("hits"), list) else [])]
                outputs = outputs or [
                    {
                        "name": f"hit:{n}",
                        "uri": f"s3://{lake}/{x[0]}",
                        "b": "lake",
                        "key": x[0],
                        "kind": prefixes.kind_of(x[0]),
                    }
                    for n, x in enumerate(hits, 1)
                    if x
                ]
        models = [
            {"name": m["name"], "revision": m.get("revision") if isinstance(m.get("revision"), str) else None}
            for m in _objs(doc.get("models"))
            if isinstance(m.get("name"), str)
        ]
        images = [{"ref": c["ref"]} for c in _objs(doc.get("containers")) if isinstance(c.get("ref"), str)]
        return {
            "inputs": inputs[:LINEAGE_IO_MAX],
            "outputs": outputs[:LINEAGE_IO_MAX],
            "models": models[:LINEAGE_IO_MAX],
            "images": images[:LINEAGE_IO_MAX],
        }
