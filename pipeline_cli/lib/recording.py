"""The operator's recordings: the drives, the recording verdict and the NCore checks, each with the next command.
Reads only. Every text from S3 comes back masked."""

from __future__ import annotations

import datetime as dt
import re

from pipeline_cli.core import aws as core_aws, hints, mask, prefixes, repo
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib import ingest
from pipeline_cli.lib.jobs import DRIVE_RECORDS, JOB_SETTLED_S, QUEUE_GATES, QUEUES
from pipeline_cli.lib.reader import Reader
from pipeline_cli.lib.runs import name_time
from pipeline_cli.lib.store import KEEP, count_stale

stages = repo.stages()
LISTS = ("reasons", "warnings", "ncore_blockers")
NOT_YET = {
    "recording": "no verdict yet (the job starts when the upload has put rig.yaml, and writes its verdict at "
    "the end of the extraction)",
    "ncore": "not finished (no checks/checks.json yet; a 20 s window takes minutes)",
}
DRIVES_MAX = 50  # drives summarised (a few reads each); the others by name only
# The warnings of the NCore job's pose check (recording_checks.pose_quality)
POSE_JITTER = re.compile(r"poses:jitter:p95=([0-9.]{1,8})deg,max=([0-9.]{1,8})deg")
POSE_JITTER_WORD = "the camera poses jump between frames; check the odometry"
# recording_checks.pose_path: times in s from the first pose
_SPAN = r"[0-9.]{1,8}-[0-9.]{1,8}s"
POSE_JUMP = re.compile(rf"poses:jump:({_SPAN}(?:,{_SPAN}){{0,4}})")
POSE_JUMP_WORD = "the odometry jumps (a speed change no vehicle makes): renders there blur, and the route breaks"
POSE_FOLDBACK = re.compile(r"poses:foldback:([0-9.]{1,8}s(?:,[0-9.]{1,8}s){0,4})")
POSE_FOLDBACK_WORD = "the path turns back on itself: AlpaSim refuses a recorded route through it"


def pose_path_meaning(w: str) -> str | None:
    """The meaning of a path warning of checks.json, or None for another warning."""
    if POSE_JUMP.fullmatch(w):
        return POSE_JUMP_WORD
    if POSE_FOLDBACK.fullmatch(w):
        return POSE_FOLDBACK_WORD
    return None


def clean_start(checks) -> dict | None:
    """checks.json's pose_path clean span and start_offset_us, when they read."""
    p = checks.get("pose_path") if isinstance(checks, dict) else None
    c = p.get("clean") if isinstance(p, dict) else None
    if not isinstance(c, dict):
        return None
    a, b, off = c.get("start_s"), c.get("end_s"), p.get("start_offset_us")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b, off)):
        return None
    return {"start_s": float(a), "end_s": float(b), "start_offset_us": int(off)}


def path_warnings(checks, start_offset_us: int | None = None) -> list[str]:
    """The plan's WARNING lines of the path warnings, with the clean span. With start_offset_us, only when that start
    lies outside the clean span."""
    ws = checks.get("warnings") if isinstance(checks, dict) and isinstance(checks.get("warnings"), list) else []
    found = [w for w in ws if isinstance(w, str) and pose_path_meaning(w)]
    if not found:
        return []
    c = clean_start(checks)
    span = (
        f"; the longest clean span is {c['start_s']:g}-{c['end_s']:g} s: --start-offset-us {c['start_offset_us']}"
        if c
        else ""
    )
    if start_offset_us is not None and c and c["start_offset_us"] <= start_offset_us < c["end_s"] * 1e6:
        return []
    return [f"WARNING: {mask.for_terminal(w)}: {pose_path_meaning(w)}{span}" for w in found]


def check_run(run: str) -> str:
    if not ingest.rig().RUN_ID.fullmatch(run or ""):
        raise ingest.Refused(f"run: the RUN_ID data ncore printed (got {run!r})")
    return run


def _next(kind: str, name: str, verdict: str, ready: bool | None, drive: str = "DRIVE") -> str | None:
    if verdict == "RUNNING":
        return "wait, then run this again"
    if verdict != "PASS":
        return None
    if kind == "ncore":
        return hints.cmd("data ncore-export", drive=drive, run=name, allow_unredacted=True)
    if ready:
        return hints.cmd("data ncore", drive=name) + " [--start-s S] [--duration-s S]"
    return "fix the ncore_blockers above, then upload again"


# --- The NuRec scene around a clip of the data lake ---------------------------------------------------------------
# containers/recording/ncore_convert.py WINDOW_S: tests/test_clip_window.py compares them. AlpaSim's driver drives
# only after its warm-up, so a scene of one 4 s clip leaves it a second or two
SCENE_S = 20


def scene_window(key: str, clips, seconds: int = SCENE_S) -> dict | None:
    """The NCore window of SECONDS around the data-lake clip KEY, on the drive's time base (scripts/clip_window.py).
    data ncore takes whole seconds, so the start is rounded down. None for another key or a clip that clips lacks."""
    cw = repo.load("scripts/clip_window.py")
    uri = key if isinstance(key, str) and key.startswith("s3://") else f"s3://bucket/{key}"
    p = cw.parse(uri) if isinstance(key, str) else None
    if p is None:
        return None
    ns, w = 1_000_000_000, p["window"]
    sides = {
        k: {"t_start_ns": k * w * ns, "t_end_ns": (k + 1) * w * ns} for k in clips or () if type(k) is int and k >= 0
    }
    if p["clip"] not in sides:
        return None
    pl = cw.plan(uri, seconds, sides)
    start = int(pl["start_s"])
    end = start + min(seconds, int(pl["end_s"] - start))
    return {"start_s": start, "duration_s": end - start, "end_s": end, "first": start // w, "last": -(-end // w) - 1}


def ncore_convertible(reader: Reader, drive: str, rec: dict | None = None) -> bool:
    """Whether data ncore converts a window of DRIVE: its recording verdict passed with ncore_ready (the job checks
    again)."""
    rec = reader.drive_record(drive) if rec is None else rec
    if not isinstance(rec, dict):
        return False
    doc = reader.recording_verdict(drive, rec)
    return isinstance(doc, dict) and doc.get("verdict") == "PASS" and doc.get("ncore_ready") is True


def summary(kind: str, name: str, doc: dict | None) -> dict:
    """One row: the verdict, its reasons, warnings and blockers, and the next command. doc None: nothing written yet."""
    if doc is None:
        return {"kind": kind, "name": name, "verdict": None, "note": NOT_YET[kind], "next": None}
    verdict = mask.for_terminal(str(doc.get("verdict") or "?"))
    row = {
        "kind": kind,
        "name": name,
        "verdict": verdict,
        "started": mask.for_terminal(str(doc["started"])) if verdict == "RUNNING" and doc.get("started") else None,
    }
    for k in LISTS:
        values = doc.get(k)
        row[k] = [mask.for_terminal(str(v)) for v in values] if isinstance(values, list) else []
    row["meaning"] = (
        [
            f"{w}: {POSE_JITTER_WORD if POSE_JITTER.fullmatch(w) else pose_path_meaning(w)}"
            for w in row["warnings"]
            if POSE_JITTER.fullmatch(w) or pose_path_meaning(w)
        ]
        if kind == "ncore"
        else []
    )
    if kind == "ncore" and (c := clean_start(doc)) and any(pose_path_meaning(w) for w in row["warnings"]):
        row["meaning"].append(
            f"clean span {c['start_s']:g}-{c['end_s']:g} s: start a closed-loop rollout with "
            f"--start-offset-us {c['start_offset_us']}"
        )
    row["ncore_ready"] = bool(doc.get("ncore_ready")) if kind == "recording" and verdict == "PASS" else None
    if kind == "recording":
        row.update(
            run=mask.one_line(doc["run"], 80) if doc.get("run") else None,
            current=mask.one_line(doc["current"], 80) if doc.get("current") else None,
        )
    drive = (
        doc.get("drive")
        if isinstance(doc.get("drive"), str) and repo.layout().DRIVE_ID_RE.fullmatch(doc["drive"])
        else "DRIVE"
    )
    row["next"] = _next(kind, name, verdict, row["ncore_ready"], drive)
    return row


def anonymise_waiting(reader: Reader, drive: str, doc: dict) -> list[str]:
    """With -c anonymise=true: the passed cameras whose blurred video the NCore job would still refuse, by the job's
    own rule (ncore_convert.anonymised_waiting)."""
    rec, run, L = reader.drive_record(drive), str(doc.get("run") or ""), repo.layout()
    if (
        rec is None
        or not L.RUN_ID_RE.fullmatch(run)
        or not reader.contract("ingest", "anonymise-job-queue", where="lake")
    ):
        return []
    nc, src = repo.load("containers/recording/ncore_convert.py"), rec["source"]
    rig_doc = reader.read_json("restricted", L.extracted_record_key(src, drive, run, "rig.json"))
    anonymised = L.drive_prefix("anonymised", src, drive)
    extracted = f"s3://{reader.bucket('restricted')}/{L.drive_prefix('extracted', src, drive, run)}"
    return nc.anonymised_waiting(
        rig_doc if isinstance(rig_doc, dict) else {},
        lambda cid: reader.read_json("lake", f"{anonymised}{cid}.mp4.anon.json"),
        extracted,
        nc.passed_cameras(doc),
    )


def drive_row(reader: Reader, drive: str, rec: dict | None = None) -> dict:
    """The drive's files stage by stage, as the UI's drive page reads them. rec: an import's record (its scene)."""
    d = reader.drive(drive)
    raw = d["places"]["raw"][1]
    text = lambda v: mask.one_line(v, 1024) if v is not None else None  # noqa: E731
    clips = d["places"]["clips"]
    imported = (
        {"scene": text(rec.get("scene")), "clips": f"s3://{reader.bucket(clips[0])}/{clips[1]}"}
        if isinstance(rec, dict) and rec.get("kind") == "import"
        else None
    )
    return {
        "kind": "drive",
        "name": drive,
        "uri": d["uri"],
        **({"imported": imported} if imported else {}),
        "truncated": d["truncated"],
        "files": [
            {
                "name": text(f["name"]),
                "qc": f["qc"],
                "anonymised": bool(f["anonymised_key"]),
                "clips": bool(f["clips_prefix"]),
                "camera": bool(f.get("camera")),
            }
            for f in d["files"]
        ],
        "clips_index": bool(d.get("clips_index")),
        "split_incomplete": [text(c) for c in d.get("split_incomplete") or ()],
        "recordings": [
            {"name": text(r["key"][len(raw) :]), "manifest": bool(r["manifest_key"])} for r in d["recordings"]
        ],
        "ncore": [
            {
                "run": text(c.get("run_id") or c.get("job_id")),
                "job": "job_id" in c,
                "status": text(c["status"]),
                "time": text(c["time"]),
            }
            for c in d["ncore_runs"]
        ],
        **({"ncore_error": text(d["ncore_error"])} if d.get("ncore_error") else {}),
    }


FILTER_MAX = 500  # drive records read to match a filter, one GetObject each
_FILTER_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_MONTH_RE = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")


def _when(rec: dict) -> str | None:
    """The drive's date, or its month (a source with metadata_policy month-only shares no date)."""
    return rec.get("date") or rec.get("month") or None


def check_filters(vehicle: str | None, month: str | None, campaign: str | None) -> None:
    for name, v in (("vehicle", vehicle), ("campaign", campaign)):
        if v is not None and not _FILTER_RE.fullmatch(v):
            raise ingest.Refused(f"{name}: letters, digits, . _ and -, up to 64 (got {v!r})")
    if month is not None and not _MONTH_RE.fullmatch(month):
        raise ingest.Refused(f"month: YYYY-MM (got {month!r})")


def drive_names(
    reader: Reader, vehicle: str | None = None, month: str | None = None, campaign: str | None = None
) -> list[str]:
    """The drive IDs, filtered by their catalogue records (of the first FILTER_MAX). A raw/ drive has no record and
    never matches."""
    check_filters(vehicle, month, campaign)
    names = reader.drives()
    if not (vehicle or month or campaign):
        return names

    def match(name: str) -> bool:
        rec = reader.drive_record(name)
        return (
            rec is not None
            and (vehicle is None or rec.get("vehicle_id") == vehicle)
            and (campaign is None or rec.get("campaign") == campaign)
            and (month is None or str(_when(rec) or "").startswith(month))
        )

    names = names[:FILTER_MAX]
    return [n for n, ok in zip(names, reader.pool.map(match, names)) if ok]


def drives(
    reader: Reader, vehicle: str | None = None, month: str | None = None, campaign: str | None = None
) -> list[dict]:
    """The drives of drive_names, the first DRIVES_MAX with cheap counts. Anything that can write raw/ names a drive,
    so names come back masked."""

    def row(name: str) -> dict:
        rec = reader.drive_record(name)
        where, prefix = (
            ("lake", f"raw/{name}/")
            if rec is None
            else ("restricted", repo.layout().drive_prefix("raw", rec["source"], name))
        )
        ls = reader.list_prefix(where, prefix, delimiter=False)
        doc = reader.recording_verdict(name, rec)
        verdict = None if doc is None else mask.one_line(doc.get("verdict") or "?", 40)
        keys = [o["key"] for o in ls["objects"]]
        meta = {
            k: mask.one_line(v, 64)
            for k, v in (
                ("vehicle", (rec or {}).get("vehicle_id")),
                ("when", _when(rec or {})),
                ("campaign", (rec or {}).get("campaign")),
            )
            if isinstance(v, str) and v
        }
        return {
            "name": mask.one_line(name, 80),
            "videos": sum(k.endswith(".mp4") for k in keys),
            "recordings": sum(k.endswith(ingest.RECORDING_EXTS) for k in keys),
            "truncated": ls["truncated"],
            "verdict": verdict,
            "ncore_ready": doc.get("ncore_ready") is True if verdict == "PASS" else None,
            **meta,
        }

    names = drive_names(reader, vehicle, month, campaign)
    return [*reader.pool.map(row, names[:DRIVES_MAX]), *({"name": mask.one_line(n, 80)} for n in names[DRIVES_MAX:])]


# --- The Ingest page's drive table and the Overview's drive board -------------------------------------------------
# s between two ingest steps with no job on its way before a row says it stopped: dataset-import's 6 h Batch timeout
# (its job is in no queue that this reads), with room for the queue
INGEST_WAIT_S = 8 * 3600
# s a failed or stopped row is kept while its jobs stay the same, then read again: the dataset-import job is in no
# queue
ROW_KEEP_S = 600
LANES_MAX = 12  # camera lanes on the board; the others are counted
# A drive's steps, in order: upload or import, the recording job, then one lane per camera; the lanes join in the
# clip index. NCore is a branch beside the lanes, not part of the drive's state
STEP_WORDS = {
    "raw": "Uploaded",
    "imported": "Imported",
    "extracted": "Recording check",
    "qc": "QC",
    "blurred": "Blurred",
    "clips": "Clips",
    "index": "Clip index",
    "ncore": "NCore",
}
# The state word of a drive on its way ("Ingesting: blurring")
STEP_DOING = {
    "raw": "upload",
    "imported": "import",
    "extracted": "recording check",
    "qc": "QC",
    "blurred": "blurring",
    "clips": "cutting clips",
    "index": "clip index",
    "ncore": "NCore conversion",
}
STEP_FAILED = {
    "extracted": "Recording check failed",
    "qc": "QC failed",
    "blurred": "Blurring failed",
    "clips": "Clip cut failed",
}
# A check that ran and said no (a FAIL verdict, a QC quarantine) is not a failure
STEP_NOT_PASSED = {
    "extracted": "Recording check did not pass",
    "qc": "Did not pass QC",
}
# Jobs.job_kind → step
JOB_STEP = {
    "probe": "extracted",
    "recording": "extracted",
    "qc": "qc",
    "anonymise": "blurred",
    "split": "clips",
    "ncore": "ncore",
}
JOB_QUEUES = ("ingest", "recording", "anonymise")
# A drive stopped before a step whose queue is off waits for nothing
STEP_QUEUE = {"extracted": "recording", "qc": "ingest", "blurred": "anonymise", "clips": "ingest", "ncore": "recording"}
JOB_WAITING = {"SUBMITTED", "PENDING", "RUNNABLE"}
JOB_RUNNING = {"STARTING", "RUNNING"}
LANE_STEPS = ("qc", "blurred", "clips")
_CAMERA_FILE = re.compile(r"(.+?)\.mp4(?:\.qc\.json|\.anon\.json)?")


def _iso(v) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def _recorded(rec: dict) -> str | None:
    """When the drive was recorded: its precise start, else its date or month."""
    ns = rec.get("time_base_ns")
    if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0:
        return dt.datetime.fromtimestamp(ns / 1e9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return _when(rec)


RIG_TYPES = ("camera", "lidar", "radar", "imu", "gnss", "odometry")  # in this order


def _rig(reader: Reader, name: str, rec: dict) -> str | None:
    """The drive's rig: a catalogue rig by ID and revision, or the operator's rig file by its frame and sensors."""
    m = (rec.get("mounts") or [None])[0]
    if isinstance(m, dict) and isinstance(m.get("rig_id"), str):
        return f"{m['rig_id']} rev {m['rig_rev']}" if m.get("rig_rev") is not None else m["rig_id"]
    if not rec.get("rig_sha256"):
        return None
    v = reader.recording_verdict(name, rec) or {}
    run = v.get("current") or v.get("run")  # a FAIL also writes rig.json
    try:
        key = repo.layout().drive_prefix("extracted", rec["source"], name, run) + "rig.json" if run else None
        doc = reader.get_json("restricted", key, ttl=KEEP) if key else None
    except (NotFound, BadKey, ValueError):
        doc = None
    sensors = doc.get("sensors") if isinstance(doc, dict) else None
    if not isinstance(sensors, dict) or not sensors:
        return "your rig file"
    kinds = [s.get("type") for s in sensors.values() if isinstance(s, dict)]

    def word(t: str, c: int) -> str:  # 2 cameras, IMU
        if t in ("camera", "lidar", "radar"):
            return f"{c} {t}{'s' if c > 1 else ''}"
        w = t.upper() if t in ("imu", "gnss") else t
        return f"{c} {w}" if c > 1 else w

    words = [word(t, kinds.count(t)) for t in RIG_TYPES if t in kinds]
    frame = doc.get("rig_frame")
    head = f"your rig {mask.one_line(frame, 40)}" if isinstance(frame, str) and frame else "your rig"
    return f"{head}: {', '.join(words)}" if words else head


def _job_target(x: str) -> tuple[str, str | None] | None:
    """The drive and camera (None: a rig.yaml or mcap) that a job's input key names, or a drive name (NCORE_DRIVE)."""
    m = re.search(r"drive_id=([^/]+)/(.*)$", x)
    if not m:
        return (x, None) if prefixes.DRIVE.fullmatch(x) else None
    cam = _CAMERA_FILE.fullmatch(m[2].rsplit("/", 1)[-1])
    return m[1], cam[1] if cam else None


def _queues_off(reader: Reader) -> dict:
    """The ingest queues that are off → what turns each on."""
    out = {}
    for queue in sorted(set(STEP_QUEUE.values())):
        try:
            off = not reader.queue_on(queue)  # the contract only, no job listing
        except NotFound:
            off = True
        except BadKey:
            off = False
        if off and queue in QUEUE_GATES:
            out[queue] = QUEUE_GATES[queue]
    return out


def job_index(reader: Reader) -> dict:
    """(drive, step, camera or None) → the newest ingest job that works on it."""
    out: dict = {}
    for queue in JOB_QUEUES:
        try:
            js = reader.jobs(queue) or []
        except (NotFound, BadKey):
            continue
        for j in js:  # newest first
            step = JOB_STEP.get(reader.job_kind(queue, j))
            t = _job_target(j.get("input") or "") if step else None
            if t:
                out.setdefault((t[0], step, t[1]), j)
    return out


def _utc(v) -> str | None:
    """A recorded time as YYYY-MM-DDTHH:MM:SSZ (naive is UTC), else None."""
    t = _iso(v) if isinstance(v, str) else None
    if t is None:
        return None
    t = t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _box(
    step: str,
    have: bool,
    failed: bool,
    job: dict | None,
    job_first: bool = False,
    why: list | None = None,
    at: str | None = None,
    run: str | None = None,
) -> dict:
    """One step of the board. A FAIL whose reasons are only error:<type> is failed, not negative: the recording job
    writes those on its error path. job_first: a job on its way comes before an older output (NCore converts other
    windows of a converted drive)."""
    st = (job or {}).get("status")
    on_way = "running" if st in JOB_RUNNING else "waiting" if st in JOB_WAITING else None
    broke = failed and bool(why) and all(str(x).startswith("error:") for x in why)
    if job_first and on_way:
        state = on_way
    elif have:
        state = "done"
    elif failed and not broke:
        state = "negative"
    elif broke or st == "FAILED":
        state = "failed"
    else:
        state = on_way or "open"
    out = {"id": step, "word": STEP_WORDS[step], "state": state}
    if job:
        out["job"] = {"id": job["id"], "status": st}
    if state in ("failed", "negative"):
        said = "; ".join(str(x) for x in (why or [])[:2]) or (job or {}).get("reason")
        if said:
            out["reason"] = mask.one_line(str(said), 160)
        at = at or (job or {}).get("stopped")
    if state in ("done", "failed", "negative") and (when := _utc(at)):
        out["at"] = when
    if run:
        out["run"] = run
    return out


def _merge(step: str, boxes: list[dict]) -> dict:
    """One step over the lanes: the most urgent state of a lane, done only when every lane is done."""
    states = [b["state"] for b in boxes]
    state = next((x for x in ("failed", "negative", "running", "waiting") if x in states), None)
    state = state or ("done" if states and all(x == "done" for x in states) else "open")
    out = {"id": step, "word": STEP_WORDS[step], "state": state}
    bad = [b for b in boxes if b["state"] == state and state in ("failed", "negative")]
    if src := next((b for b in bad if b.get("reason")), None) or next(iter(bad), None):
        out.update({k: src[k] for k in ("reason", "at") if src.get(k)})
    if len(boxes) > 1:
        out.update(done=states.count("done"), of=len(boxes))
    return out


def _flow(reader: Reader, name: str, rec: dict, jobs: dict) -> dict:
    """The drive's board: head steps, one lane per camera, the join and the NCore branch. Cheap reads only."""
    L = repo.layout()
    src, kind = rec["source"], rec.get("kind")
    imported = "scene" in rec
    job = lambda step, cam=None: jobs.get((name, step, cam))  # noqa: E731

    def listed(where: str, prefix: str) -> list[dict]:
        try:
            return reader.list_prefix(where, prefix, delimiter=False)["objects"]
        except (NotFound, BadKey, ValueError):
            return []

    try:
        index = bool(reader.head("lake", L.clips_index_key(src, name)))
    except (NotFound, BadKey, ValueError):
        index = False
    if kind == "import":  # a blurred source: clips straight from the import job
        imp = _box("imported", True, False, None)
        join = _box("index", index, False, None)
        nc = _import_ncore(reader, src, name, rec)
        return {"head": [imp], "lanes": [], "more": 0, "join": join, "branch": [nc] if nc else [], "rig_file": None}
    tiers = {
        "raw": ("restricted", L.drive_prefix("raw", src, name)),
        "validated": ("restricted", L.drive_prefix("validated", src, name)),
        "quarantine": ("restricted", L.drive_prefix("quarantine", src, name)),
        "anonymised": ("lake", L.drive_prefix("anonymised", src, name)),
        "done": ("lake", L.clip_done_key(src, name, "x")[: -len("x.json")]),
    }
    if kind == "recording":
        tiers["ncore"] = ("restricted", L.drive_prefix("ncore", src, name))
    # on reader.pool: ingest_rows runs this row on reader.row_pool (see Reader)
    objs = dict(zip(tiers, reader.pool.map(lambda wp: listed(*wp), tiers.values())))
    got = {t: [o["key"] for o in xs] for t, xs in objs.items()}

    def names(tier: str, suffix: str) -> dict[str, str | None]:  # the files right under the tier's folder
        top = len(tiers[tier][1])
        return {
            r[: -len(suffix)]: o.get("modified")
            for o in objs[tier]
            if "/" not in (r := o["key"][top:]) and r.endswith(suffix) and r != suffix
        }

    passed, failed = names("validated", ".mp4.qc.json"), names("quarantine", ".mp4.qc.json")
    blurred, cut = names("anonymised", ".mp4.anon.json"), names("done", ".json")
    files = set(names("raw", ".mp4")) if kind != "recording" else set()
    on_jobs = {c for (d, st, c) in jobs if d == name and c and st in LANE_STEPS}
    cameras = sorted(files.union(passed, failed, blurred, cut, on_jobs))
    # A deployment without -c anonymise=true cuts clips from validated video
    blur = bool(blurred) or any(d == name and st == "blurred" for (d, st, _) in jobs)
    blur = blur or (rec.get("pii") == "unredacted" and not cut)
    lanes = []
    for c in cameras[:LANES_MAX] or [None]:
        steps = [_box("qc", c in passed, c in failed, job("qc", c), at=failed.get(c))]
        if blur:
            steps.append(_box("blurred", c in blurred, False, job("blurred", c)))
        steps.append(_box("clips", c in cut, False, job("clips", c)))
        lanes.append({"camera": mask.one_line(c, 48) if c else None, "steps": steps})
    head = [_box("imported" if imported else "raw", bool(got["raw"]) or imported, False, None)]
    if kind == "recording":
        doc = reader.recording_verdict(name, rec) or {}
        v, why, run = doc.get("verdict"), doc.get("reasons"), doc.get("run")
        run = run if isinstance(run, str) and L.RUN_ID_RE.fullmatch(run) else None
        # finished is written on the error path too
        at = _utc(doc.get("finished")) or (name_time(run) if run else None)
        why = why if isinstance(why, list) else None
        head.append(_box("extracted", v == "PASS", v == "FAIL", job("extracted"), why=why, at=at, run=run))
    # NCore reads the blurred video when the deployment blurs (run_ncore.sh --camera-source anonymised), so it comes
    # after the lanes; else beside them
    branch = []
    if kind == "recording" and (got["ncore"] or job("ncore")):
        box = _box("ncore", bool(got["ncore"]), False, job("ncore"), job_first=True)
        branch.append({**box, "after": "lanes" if blur else "head"})
    elif imported and (nc := _import_ncore(reader, src, name, rec)):
        branch.append({**nc, "after": "lanes" if blur else "head"})
    return {
        "head": head,
        "lanes": lanes,
        "more": max(0, len(cameras) - LANES_MAX),
        "join": _box("index", index, False, None),
        "branch": branch,
        # the operator's rig.yaml or the catalogue's, for the UI's viewer
        "rig_file": key if (key := L.rig_yaml_key(src, name)) in got["raw"] else None,
    }


def _import_ncore(reader: Reader, src: str, name: str, rec: dict) -> dict | None:
    """The NCore step of a scene imported with --ncore, from the drive record, else the import's checks.json. None:
    the board has no NCore step."""
    measured = rec.get("measured") if isinstance(rec.get("measured"), dict) else {}
    checks = measured.get("checks") if isinstance(measured.get("checks"), dict) else {}
    c = checks.get("ncore") if isinstance(checks.get("ncore"), dict) else {}
    verdict = c.get("verdict")
    if verdict not in ("PASS", "FAIL"):
        L = repo.layout()
        try:
            runs = sorted(reader.list_prefix("gpu", L.drive_prefix("ncore", src, name))["prefixes"])
            key = f"{runs[-1]}checks/checks.json" if runs else None
            if key:
                reader.check_key("gpu", key)
            # written once, last: kept once it is there
            doc = reader.get_json("gpu", key, ttl=KEEP) if key else None
        except (NotFound, BadKey, ValueError):
            return None
        except Exception as e:  # noqa: BLE001  an AWS error (AccessDenied, another Region's bucket): no NCore step
            if core_aws.code(e) is None:
                raise
            return None
        verdict = doc.get("verdict") if isinstance(doc, dict) else None
    if verdict not in ("PASS", "FAIL"):
        return None
    return {**_box("ncore", verdict == "PASS", verdict == "FAIL", None), "after": "head"}


def _ncore_now(row: dict, job: dict | None) -> dict:
    """A kept ready row with its NCore branch from the newest NCore job, no S3 read."""
    if not job or row.get("kind") != "recording":
        return row
    old = (row["flow"]["branch"] or [None])[0]
    had = bool(old and old["state"] == "done")
    box = _box("ncore", had or job.get("status") == "SUCCEEDED", False, job, job_first=True)
    after = old["after"] if old else ("lanes" if any(b["id"] == "blurred" for b in row["steps"]) else "head")
    return {**row, "flow": {**row["flow"], "branch": [{**box, "after": after}]}}


def _drive_state(steps: list[dict], age: float | None, off: dict | None = None) -> dict:
    """The drive's state from its first failed, negative or not-done step. An open step counts as stopped after
    INGEST_WAIT_S. off: queue → gate, for the reason of a drive stopped before an off queue's step."""
    bad = next((x for x in steps if x["state"] == "failed"), None) or next(
        (x for x in steps if x["state"] == "negative"), None
    )
    if bad:
        if bad["state"] == "failed":
            out = {"kind": "failed", "word": STEP_FAILED.get(bad["id"], f"{bad['word']} failed")}
        else:
            out = {"kind": "negative", "word": STEP_NOT_PASSED.get(bad["id"], f"{bad['word']} did not pass")}
        return {**out, **{k: bad[k] for k in ("reason", "at", "run") if bad.get(k)}}
    todo = next((x for x in steps if x["state"] != "done"), None)
    if todo is None:
        return {"kind": "ok", "word": "Ready"}
    doing = STEP_DOING[todo["id"]]
    if todo["state"] == "waiting":
        return {"kind": "running", "word": f"Waiting for capacity: {doing}"}
    if todo["state"] == "open" and age is not None and age > INGEST_WAIT_S:
        out = {"kind": "caution", "word": f"Stopped before {doing}"}
        gate = (off or {}).get(STEP_QUEUE.get(todo["id"], ""))
        if gate:
            out["reason"] = (
                f"Its {doing} jobs are off: set {gate} in pai.toml, then deploy"
                if gate.startswith("[")
                else f"Its {doing} jobs are not deployed: deploy {gate}"
            )
        return out
    return {"kind": "running", "word": f"Ingesting: {doing}"}


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _replaced(rows: list[dict]) -> list[dict]:
    """The rows without files_sha256. A failed or not-passed drive whose files a newer Ready drive of the same source
    and kind holds becomes idle Replaced: its failure is history, not work. The drive ID is not compared: an operator
    sets it."""
    key = lambda x: (x.get("source"), x.get("kind"), x.get("files_sha256"))  # noqa: E731
    ready: dict = {}
    for x in rows:
        if x["state"]["kind"] == "ok" and x.get("files_sha256"):
            ready.setdefault(key(x), []).append(x)

    def one(x: dict) -> dict:
        out = {k: v for k, v in x.items() if k != "files_sha256"}
        if x["state"]["kind"] not in ("failed", "negative") or not x.get("files_sha256"):
            return out
        by = next((y for y in ready.get(key(x), []) if (y.get("ingested") or "") > (x.get("ingested") or "")), None)
        if by is None:
            return out
        check = next((b for b in by["flow"]["head"] if b["id"] == "extracted"), None)
        when = (check or {}).get("at") or by.get("ingested")
        return {
            **out,
            "state": {
                "kind": "idle",
                "word": "Replaced",
                "by": {"name": by["name"], "at": when, "check": check is not None},
                "was": x["state"],
            },
        }

    return [one(x) for x in rows]


def ingest_rows(reader: Reader, now: dt.datetime | None = None, limit: int = DRIVES_MAX) -> dict:
    """The Ingest page's drives and the Overview's board, newest ingest first. The rows run on reader.row_pool, so
    never call this from a task of reader.pool. Names and values come back masked."""
    now = now or dt.datetime.now(dt.timezone.utc)
    top = len(DRIVE_RECORDS)
    try:
        objs = reader.list_prefix("lake", DRIVE_RECORDS, delimiter=False)["objects"]
    except (NotFound, BadKey):
        objs = []
    L = repo.layout()
    records = sorted(
        ((o["key"][top : -len(".json")], o.get("modified")) for o in objs if o["key"].endswith(".json")),
        key=lambda x: x[1] or "",
        reverse=True,
    )
    records = [(n, t) for n, t in records if L.DRIVE_ID_RE.fullmatch(n)]
    jobs = job_index(reader) if records else {}
    off = _queues_off(reader) if records else {}
    gates = tuple(sorted(off.items()))
    mine: dict = {}  # drive -> its jobs
    for (d, st, cam), j in jobs.items():
        mine.setdefault(d, []).append((st, cam or "", j.get("id"), j.get("status"), j.get("stopped")))

    # Every job ended JOB_SETTLED_S before the oldest read behind the row, by Batch's clock (CLOCK_SKEW_S). A read can
    # be up to age s old (shared_reads, count_stale), so the wait adds age: a kept row's listings are newer than each
    # job's end
    def settled(js: tuple, age: float) -> bool:
        wait = JOB_SETTLED_S + stages.CLOCK_SKEW_S + age
        return all(
            status in ("SUCCEEDED", "FAILED") and (t := _iso(stopped)) and (now - t).total_seconds() > wait
            for *_, status, stopped in js
        )

    def row(item: tuple) -> dict:
        name, ingested = item
        # A ready drive changes only with its record (an erase rewrites it): keep its row, read its NCore job again
        hit, kept = reader.cache.peek(("ingest-row", name, ingested))
        if hit:
            return _ncore_now(kept, jobs.get((name, "ncore", None)))
        # A failed or stopped drive changes with its jobs and the off queues: keyed by them, a change reads it again
        js = tuple(sorted(mine.get(name, ())))
        held = ("ingest-row", name, ingested, js, gates)
        hit, kept = reader.cache.peek(held)
        if hit:
            return kept
        with count_stale() as served:
            out = _row(item)
        kind = out["state"]["kind"]
        if kind == "ok":
            reader.cache.put(("ingest-row", name, ingested), KEEP, out)
        # Only a row of reads newer than its jobs: an older listing (or one in the back-off) can lack a job's output
        elif kind in ("failed", "negative", "caution") and not reader.cache.backoff() and settled(js, served.age()):
            reader.cache.put(held, ROW_KEEP_S, out)
        return out

    def _row(item: tuple) -> dict:
        name, ingested = item
        rec = reader.drive_record(name)
        out = {"name": mask.one_line(name, 80), "ingested": ingested}
        if rec is None:
            return {**out, "state": {"kind": "unknown", "word": "No readable record"}}
        if rec.get("status") in ("erasing", "erased"):
            return {**out, "source": rec["source"], "state": {"kind": "idle", "word": str(rec["status"]).capitalize()}}
        flow = _flow(reader, name, rec, jobs)
        bare = lambda b: {k: v for k, v in b.items() if k != "job"}  # noqa: E731
        lane_ids = [b["id"] for b in flow["lanes"][0]["steps"]] if flow["lanes"] else []
        steps = [
            *map(bare, flow["head"]),
            *(_merge(sid, [ln["steps"][i] for ln in flow["lanes"]]) for i, sid in enumerate(lane_ids)),
            bare(flow["join"]),
        ]
        t = _iso(ingested)
        one = lambda k, n=64: mask.one_line(rec[k], n) if isinstance(rec.get(k), str) and rec[k] else None  # noqa: E731
        return {
            **out,
            "source": rec["source"],
            "origin": "import" if "scene" in rec else "upload",
            "kind": rec.get("kind"),
            "recorded": _recorded(rec),
            "duration_s": rec.get("duration_s") if isinstance(rec.get("duration_s"), (int, float)) else None,
            "bytes": rec.get("bytes") if isinstance(rec.get("bytes"), int) else None,
            "cameras": [mask.one_line(c, 32) for c in (rec.get("cameras") or [])[:8] if isinstance(c, str)],
            "vehicle": one("vehicle_id"),
            "platform": one("platform"),
            "campaign": one("campaign"),
            "rig": _rig(reader, name, rec),
            "scene": one("scene", 80),
            "flow": flow,
            "steps": steps,
            "state": _drive_state(steps, (now - t).total_seconds() if t else None, off),
            # for _replaced only
            "files_sha256": sha if isinstance(sha := rec.get("files_sha256"), str) and _SHA256.fullmatch(sha) else None,
        }

    rows = _replaced(list(reader.row_pool.map(row, records[:limit])))
    have = {n for n, _ in records}
    try:
        older = [p[len("raw/") : -1] for p in reader.list_prefix("lake", "raw/")["prefixes"]]
    except (NotFound, BadKey):
        older = []
    older = [mask.one_line(n, 80) for n in older if n not in have and not n.startswith("source=")]
    return {"drives": rows, "total": len(records), "older": older}


def queue_counts(reader: Reader) -> list[dict]:
    """The Overview's ingest queues: each queue's jobs by state, and its job kinds."""
    out = []
    for queue in QUEUES:
        try:
            js = reader.jobs(queue)
        except (NotFound, BadKey):
            js = None
        if js is None:
            out.append({"queue": queue, "off": QUEUE_GATES[queue]})
            continue
        st = [j.get("status") for j in js]
        out.append(
            {
                "queue": queue,
                "kinds": sorted({reader.job_kind(queue, j) for j in js}),
                "waiting": sum(x in JOB_WAITING for x in st),
                "running": sum(x in JOB_RUNNING for x in st),
                "succeeded": st.count("SUCCEEDED"),
                "failed": st.count("FAILED"),
                "listed": len(js),
            }
        )
    return out


def status(reader: Reader, drive: str | None, run: str | None) -> list[dict]:
    """The drive's verdict and files and/or the run's NCore checks. Both IDs are checked before any call."""
    if drive:
        ingest.check_drive(drive)
    if run:
        check_run(run)
    rows = []
    rec = reader.drive_record(drive) if drive else None
    if drive and isinstance(rec, dict) and rec.get("kind") == "import":
        # no upload, QC or recording job: the import job writes its clips
        rows.append(drive_row(reader, drive, rec))
    elif drive:
        doc = reader.recording_verdict(drive)
        row = summary("recording", drive, doc)
        if row.get("ncore_ready") and (waiting := anonymise_waiting(reader, drive, doc)):
            row["next"] = (
                f"wait: the anonymise job has not written the blurred video of "
                f"{mask.for_terminal(', '.join(waiting))} yet (still running, or it did not start: "
                f"{hints.cmd('runs jobs', queue='anonymise')}); then {hints.cmd('data ncore', drive=drive)}"
            )
        rows += [row, drive_row(reader, drive)]
    if run:
        rows.append(summary("ncore", run, ncore_checks(reader, run)))
    return rows


def ncore_checks(reader: Reader, run: str) -> dict | None:
    """An NCore run's checks.json, found by its register record. None before the job wrote it or without that record."""
    rec = (reader.run_register("ncore", run) or {}).get("record") or {}
    L = repo.layout()
    try:
        if not (rec.get("drive_ids") and rec.get("sources")):
            return None
        return reader.json_object("restricted", L.ncore_checks_key(rec["sources"][0], rec["drive_ids"][0], run))
    except (NotFound, ValueError):
        return None


def copy_checks_key(dataset_s3: str | None) -> tuple[str, str] | None:
    """DATASET_S3 of an NCore run's copy -> (bucket, key of the copy's checks.json); None for any other folder."""
    m = re.fullmatch(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(ncore/.{1,512})", dataset_s3 or "")
    L = repo.layout()
    v = L.parse_key("artifacts", m[2]) if m else None
    if not v or v["template"] != "ncore" or v["path"].rstrip("/") != "sequence":
        return None
    return m[1], L.ncore_checks_key(v["source"], v["drive_id"], v["run_id"])


def scene_warnings(reader: Reader, dataset_s3: str | None) -> list[str]:
    """The WARNING lines of a NuRec plan on DATASET_S3, from the copy's checks.json in this region."""
    found = copy_checks_key(dataset_s3)
    if found is None or found[0] != reader.bucket("gpu"):
        return []
    reader.check_key("gpu", found[1])
    doc = reader.read_json("gpu", found[1])
    warnings = doc.get("warnings") if isinstance(doc, dict) and isinstance(doc.get("warnings"), list) else []
    return [
        f"WARNING: poses jitter (p95 {m[1]}°, max {m[2]}°): check the odometry of this drive"
        for w in warnings
        if isinstance(w, str) and (m := POSE_JITTER.fullmatch(w))
    ] + path_warnings(doc)


# The driver drives after its warm-up on the recorded path (force_gt_duration_us). Copies of the warm-up of
# scripts/alpasim_a2e_driver/plugin/pai_alpamayo2_edge/configs/driver/*_configs.yaml,
# scripts/alpasim_a2er_driver/plugin/pai_a2e_robotics/configs/driver/ and, for alpamayo2_edge_1cam, of
# RENDERER_A2E_FORCE_GT_US in scripts/alpasim_renderer.sh and scripts/sim_auto_renderer/sim_auto.sh:
# tests/test_recording.py compares them. Any other driver takes at least scripts/map_check.py FORCE_GT_DURATION_US.
WARMUP_US = {"alpamayo2_edge_1cam": 2_400_000, "pai_alpamayo2_edge": 2_400_000, "a2e_robotics_1cam": 4_000_000}
RENDERER_WARMUP_US = {"omnidreams": 2_566_641, "sim-auto": 2_433_309}
DRIVE_MIN_S = 5  # s: under this a rollout tells little, so the plan warns


def driving_lines(
    checks, start_offset_us: int | None, driver: str | None, renderer: str | None, drive: str = "DRIVE"
) -> list[str]:
    """The AlpaSim plan's line of the time that the driver drives on a NuRec scene of your own: the NCore window less
    the rollout start and the warm-up. A recording's scene keeps the drive's times, so the start is 0 by default."""
    w = checks.get("window") if isinstance(checks, dict) and isinstance(checks.get("window"), dict) else {}
    length = next((float(v) for k in ("poses_s", "duration_s") if type(v := w.get(k)) in (int, float) and v > 0), None)
    if length is None:
        return []
    known = RENDERER_WARMUP_US.get(renderer) if driver == "alpamayo2_edge_1cam" else None
    known = known or WARMUP_US.get(driver or "")
    warm = known or repo.load("scripts/map_check.py").FORCE_GT_DURATION_US
    start = start_offset_us or 0
    left = length - (start + warm) / 1e6
    line = (
        f"driving    {'' if known else 'at most '}{max(left, 0):.1f} s of the scene's {length:g} s: after the start "
        f"({start / 1e6:g} s, --start-offset-us) and the driver's warm-up on the recorded path ({round(warm / 1e6, 2):g} s"
        f"{'' if known else ' or more'}, force_gt_duration_us)"
    )
    if left >= DRIVE_MIN_S:
        return [line]
    cmd = hints.cmd("data ncore", drive=drive, duration_s="20")
    return [
        line,
        f"WARNING: the driver drives less than {DRIVE_MIN_S} s on this scene: convert a longer window of the drive "
        f"({cmd} [--start-s S]), copy it and train NuRec on it",
    ]


def nurec_path_warnings(
    reader: Reader, nurec_run: str, start_offset_us: int | None, driver: str | None = None, renderer: str | None = None
) -> list[str]:
    """The lines of an AlpaSim plan on --nurec-run from the checks.json of the NCore copy that it trained on: path
    warnings and the driving time."""
    prefix = reader.run_base("gpu", "nurec", nurec_run)
    reader.check_key("gpu", prefix + "run.json")
    doc = reader.read_json("gpu", prefix + "run.json")
    inputs = doc.get("inputs") if isinstance(doc, dict) and isinstance(doc.get("inputs"), list) else []
    for e in inputs:
        uri = e.get("uri") if isinstance(e, dict) else None
        found = copy_checks_key(uri) if isinstance(uri, str) else None
        if found and found[0] == reader.bucket("gpu"):
            reader.check_key("gpu", found[1])
            checks = reader.read_json("gpu", found[1])
            drive = repo.layout().parse_key("artifacts", found[1])
            return path_warnings(checks, start_offset_us or 0) + driving_lines(
                checks, start_offset_us, driver, renderer, (drive or {}).get("drive_id") or "DRIVE"
            )
    return []


TRACKS_MAX = 8 << 20  # bytes of tracks.json that a plan reads


def autolabel_tracks(reader: Reader, run_id: str, dataset_s3: str | None) -> str:
    """The tracks line of a NuRec plan with --autolabel-run, counts only (scripts/nurec_tracks.py). BadKey when that
    run did not succeed or read another NCore sequence than DATASET_S3."""
    nt = repo.load("scripts/nurec_tracks.py")
    doc = reader.run_json("gpu", "autolabel", run_id)
    if why := nt.same_sequence(doc, dataset_s3 or ""):
        raise BadKey(f"--autolabel-run autolabel/{run_id}: {mask.for_terminal(why)}")
    key = reader.run_base("gpu", "autolabel", run_id) + "tracks.json"
    reader.check_key("gpu", key)
    try:
        tracks, n = nt.track_rows(reader.read_json("gpu", key, max_bytes=TRACKS_MAX))
    except ValueError:
        return f"autolabel/{run_id}: tracks.json not read (the runner counts the tracks)"
    return mask.for_terminal(nt.plan_text(run_id, nt.counts(tracks, n, nt.load_classes())))
