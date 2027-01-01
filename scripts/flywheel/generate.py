#!/usr/bin/env python3
"""generate.py: the Transfer jobs of a reviewed failure set, one per event window of each kept scene. Standard library
only, loaded by path, on Python 3.10 and newer.

R-CONF: lines() prints scene IDs, sources, class words, counts and each job's window, which is the Transfer job's input
and not a metric value. generate.json keeps the event times in the artifacts bucket.
"""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FW = _load("_pai_fw_registry_generate", HERE / "registry.py")
TS = _load("_pai_fw_transfer_spec_generate", HERE.parent / "transfer_spec.py")
SRC = _load("_pai_fw_sources_generate", HERE.parent / "lineage" / "sources.py")  # R-CONF: the one rule
L = FW.LAYOUT

GENERATE_V = 1
STAGE = "flywheel-generate"
SECONDS = 10  # run_transfer.sh's default NCORE_SECONDS
MAX_SECONDS = 20  # the longest Transfer window (run_transfer.sh, stages.py)
CLIP_S = 20  # a PhysicalAI-AV NCore clip; NCORE_START_S 0-19 for CLIP_ID
MAX_START_S = 99999  # NCORE_START_S of an NCORE_S3 of operator data
MAX_JOBS = 16  # each job bills a GPU
CAMERA = "camera_front_wide_120fov"  # run_transfer.sh's default NCORE_CAMERA
PHYSICALAI_AV = "physicalai-av"
_UUID = re.compile("[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
CLIPGT = re.compile("clipgt-(" + _UUID.pattern + ")")  # an NVIDIA scene of a clip uuid
_CAMERA = re.compile(r"[a-z][a-z0-9_]{1,63}")  # NCORE_CAMERA of stages.py
_S3 = re.compile(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/((?:datasets|ncore)/[A-Za-z0-9._=/-]{1,900})")
# tag_has_vulnerable_road_users is not here: it names no one class
TAG_BOOLEANS = {"tag_has_pedestrians": "pedestrian", "tag_has_cyclists": "cyclist"}
# NuRec class names (scripts/nurec_classes.json) -> the KEEP_CLASSES word. Other classes give no word.
TRACK_WORDS = {
    "automobile": "car",
    "Car": "car",
    "vehicle": "car",
    "heavy_truck": "truck",
    "Semi-truck": "truck",
    "bus": "bus",
    "Bus": "bus",
    "trolley_bus": "bus",
    "motorcycle": "motorcycle",
    "Motorcycle": "motorcycle",
    "motorcycle_with_rider": "motorcycle",
    "cyclist": "cyclist",
    "CYCLIST": "cyclist",
    "bicycle": "cyclist",
    "Bicycle": "cyclist",
    "bicycle_with_rider": "cyclist",
    "cycle": "cyclist",
    "pedestrian": "pedestrian",
    "Pedestrian": "pedestrian",
    "person": "pedestrian",
    "person_group": "pedestrian",
    "animal": "animal",
}
TAGS, TRACKS = "tags of the window", "the scene's tracks"


class Refused(ValueError):
    """A refused request or record. The text is one line."""


# --- the request ---------------------------------------------------------------------------------------------------
def presets(text) -> list:
    """PRESET 'a, b,a' -> ['a', 'b']: each a preset file of scripts/transfer_presets/."""
    try:
        out = TS.normalize_presets(text if isinstance(text, str) else "")
    except TS.PresetError as e:
        raise Refused(f"--preset: {e}") from None
    for p in out:
        if not (HERE.parent / "transfer_presets" / f"{p}.json").is_file():
            raise Refused(f"--preset: no scripts/transfer_presets/{p}.json (launch presets transfer lists them)")
    return out


def seconds(text) -> int:
    """NCORE_SECONDS: whole seconds 1 to MAX_SECONDS, SECONDS when empty."""
    if text in (None, ""):
        return SECONDS
    if not (isinstance(text, str) and re.fullmatch(r"[1-9][0-9]?", text) and int(text) <= MAX_SECONDS):
        raise Refused(f"--seconds {str(text)[:8]!r}: whole seconds 1 to {MAX_SECONDS}")
    return int(text)


# --- the source and the window of a failure --------------------------------------------------------------------------
def scene_source(key: str, nurec: dict | None) -> tuple:
    """(source, camera or None, None) of a kept scene's NCore input, or (None, None, why)."""
    m = CLIPGT.fullmatch(key)
    if m:
        return {"clip_id": m.group(1)}, None, None
    if not key.startswith("nurec:"):
        return None, None, "no NCore source (a scene file: reconstruct its NCore sequence and keep its nurec:<run-id>)"
    rid = key.removeprefix("nurec:")
    if not (isinstance(nurec, dict) and nurec.get("stage") == "nurec" and nurec.get("run_id") == rid):
        return None, None, f"no run.json of nurec/{rid}"
    params = nurec.get("params") if isinstance(nurec.get("params"), dict) else {}
    cams = [c for c in re.split(r"[\s,]+", str(params.get("cameras") or "")) if _CAMERA.fullmatch(c)]
    camera = None if not cams or CAMERA in cams else cams[0]
    for e in nurec.get("inputs") or []:
        name, uri = (e.get("name"), e.get("uri")) if isinstance(e, dict) else (None, None)
        if name == "dataset" and isinstance(uri, str) and _S3.fullmatch(uri.rstrip("/") + "/") and ".." not in uri:
            return {"ncore_s3": uri.rstrip("/") + "/"}, camera, None
        m = re.fullmatch(f"clip:({_UUID.pattern})", str(name or ""))
        if m:
            return {"clip_id": m.group(1)}, camera, None
    return None, None, f"no NCore source: nurec/{rid} records no dataset or clip:<uuid> input"


def ncore_copy(source: dict) -> tuple | None:
    """(bucket, source, drive ID, run ID) of an NCORE_S3 that is an NCore run's sequence/ copy, else None."""
    m = _S3.fullmatch(source.get("ncore_s3") or "")
    p = L.parse_key("artifacts", m.group(2)) if m else None
    if not p or p["template"] != "ncore" or p["path"].rstrip("/") != "sequence":
        return None
    return m.group(1), p["source"], p["drive_id"], p["run_id"]


def copy_window(checks) -> tuple:
    """(start on the drive's time base, length or None) in seconds of an NCore copy's checks.json window. A
    PhysicalAI-AV clip has no window: it starts at 0."""
    w = checks.get("window") if isinstance(checks, dict) and isinstance(checks.get("window"), dict) else {}
    start = w.get("start_s") if _number(w.get("start_s")) else 0
    span = next((w[k] for k in ("poses_s", "duration_s") if _number(w.get(k)) and w[k] > 0), None)
    return float(start), (float(span) if span is not None else None)


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def event_s(failure, start_offset_us) -> float | None:
    """The second of a failure's first event in its scene's source: the start offset plus video_s, else at_s (earlier
    by the warm-up). None without a time."""
    f = failure if isinstance(failure, dict) else {}
    t = next((f[k] for k in ("video_s", "at_s") if _number(f.get(k))), None)
    if t is None:
        return None
    off = (
        start_offset_us
        if isinstance(start_offset_us, int) and not isinstance(start_offset_us, bool) and start_offset_us >= 0
        else 0
    )
    return round(off / 1e6 + t, 3)


def reviewed(failures: list, key: str, labels: dict) -> list:
    """The failures of a kept scene as its review labels them. A label's video_s replaces the failure's own, so a
    progress rule's failure gets a window. A rollout labelled pass is no failure."""
    out = []
    for f in failures:
        if not isinstance(f, dict):
            continue
        lab = labels.get((key, f.get("launch"), f.get("rollout")))
        if lab and lab["outcome"] == "pass":
            continue
        out.append({**f, "video_s": lab["video_s"], "labelled": True} if lab and lab["video_s"] is not None else f)
    return out


def untimed(failures: list) -> str:
    """Why no failure of a kept scene has an event time: no rollout facts, or facts without an event. Counts only."""
    fs = [f for f in failures if isinstance(f, dict)]
    read = sum(f.get("facts") is True for f in fs)
    parts = []
    if read < len(fs):
        # mining again bills no GPU, so it comes before a new batch
        parts.append(
            f"{len(fs) - read} without rollout facts (its mine run read none: mine the batch again; if its launch "
            "wrote no rollout-facts.json, mine a batch of the deployed runner)"
        )
    if read:
        parts.append(
            f"{read} whose rollout facts hold no event (a progress or path rule, such as fell_behind, has no event "
            "time)"
        )
    return "no failure with an event time: " + "; ".join(parts)


def window(event: float, secs: int, span: float | None, clip: bool) -> tuple:
    """(NCORE_START_S, NCORE_SECONDS) of a window with the event in its middle, inside the source. The NCore window
    counts from the first camera frame, so the time is approximate to about a second."""
    span = CLIP_S if clip else span
    if span is not None:
        secs = max(1, min(secs, int(span)))
    start = max(0, int(math.floor(event - secs / 2)))
    if span is not None:
        start = min(start, max(0, int(span) - secs))
    return min(start, CLIP_S - 1 if clip else MAX_START_S), secs


def joins(event: float, start: int, secs: int) -> bool:
    """Whether the event is in the middle half of the window, so that near events make one GPU job."""
    return start + secs / 4 <= event <= start + secs - secs / 4


def clip_numbers(offset_s: float, start: int, secs: int) -> list:
    """The drive's clip numbers (clip k is [k*W, (k+1)*W), W = WINDOW_SECONDS) that the window covers."""
    a, w = offset_s + start, L.WINDOW_SECONDS
    return list(range(int(a // w), int(math.ceil((a + secs) / w))))


def tag_classes(tags) -> list:
    """The class words of a clip's tags.json entry."""
    t = tags if isinstance(tags, dict) else {}
    got = t.get("tag_critical_objects")
    words = [w for w in (got if isinstance(got, list) else []) if w in TS.KEEP_CLASS_WORDS]
    words += [w for k, w in TAG_BOOLEANS.items() if t.get(k) is True]
    return list(dict.fromkeys(words))


def track_classes(by_class) -> list:
    """The class words of a NuRec run's scene_tracks_by_class ("<class>:<count>,…"), most tracks first."""
    counts: dict = {}
    for part in str(by_class or "").split(","):
        name, _, n = part.partition(":")
        w = TRACK_WORDS.get(name.strip())
        if w and n.strip().isdigit():
            counts[w] = counts.get(w, 0) + int(n)
    return [w for w, _ in sorted(counts.items(), key=lambda x: (-x[1], TS.KEEP_CLASS_WORDS.index(x[0])))]


def keep(words: list) -> list:
    """KEEP_CLASSES: the first MAX_KEEP_CLASSES words, each once (docs/design/video-quality-gate.md D14)."""
    return list(dict.fromkeys(words))[: TS.MAX_KEEP_CLASSES]


def job_env(job: dict, names: list) -> dict:
    """The launch variables of one job. stages.py checks them again."""
    src = job["source"]
    env = {
        "INPUT": "ncore",
        **({"NCORE_S3": src["ncore_s3"]} if "ncore_s3" in src else {"CLIP_ID": src["clip_id"]}),
        "NCORE_START_S": str(job["start_s"]),
        "NCORE_SECONDS": str(job["seconds"]),
        "PRESET": ",".join(names),
    }
    if job.get("camera"):
        env["NCORE_CAMERA"] = job["camera"]
    if job["keep_classes"]:
        env["KEEP_CLASSES"] = ",".join(job["keep_classes"])
    # Operator data only (fail closed): PhysicalAI-AV outputs stay in runs/, as run_transfer.sh and stages.py require
    if "ncore_s3" in src and job.get("confidential") is False:
        env["NCORE_OUT"] = "1"  # the variant as an NCore sequence
    return env


# --- the record ----------------------------------------------------------------------------------------------------
def check(doc) -> dict:
    """A generate.json as flywheel generate wrote it, else Refused."""
    jobs = doc.get("jobs") if isinstance(doc, dict) and doc.get("v") == GENERATE_V else None
    ok = (
        isinstance(jobs, list)
        and len(jobs) <= MAX_JOBS
        and isinstance(doc.get("refused"), list)
        and all(
            isinstance(j, dict)
            and isinstance(j.get("scene"), str)
            and isinstance(j.get("source"), dict)
            and isinstance(j.get("failures"), list)
            and isinstance(j.get("keep_classes"), list)
            and (j.get("run") is None or isinstance(j["run"], str))
            for j in jobs
        )
    )
    if not ok:
        raise Refused("not a generate.json of flywheel generate (v1)")
    return doc


def runs(doc) -> list:
    """The Transfer runs that a generate.json started, as transfer/<run-id>."""
    out = []
    for j in doc.get("jobs") if isinstance(doc, dict) and isinstance(doc.get("jobs"), list) else []:
        try:
            stage, rid = L.parse_run_ref(j.get("run") if isinstance(j, dict) else None, "transfer")
        except (TypeError, ValueError):
            continue
        if stage == "transfer":
            out.append(f"transfer/{rid}")
    return list(dict.fromkeys(out))


def _where(job: dict) -> str:
    src = job["source"]
    return f"ncore {src['ncore_s3']}" if "ncore_s3" in src else f"clip {src['clip_id']}"


def lines(doc: dict) -> list:
    """The jobs as text. R-CONF: never an event time or a metric value."""
    jobs = doc["jobs"]
    out = [
        f"generate from {doc['review_run']} (the kept scenes of {doc['mine_run']}): {len(jobs)} Transfer job(s), "
        f"{len(jobs) * len(doc['presets'])} sample(s), preset {','.join(doc['presets'])}, up to {doc['seconds']} s "
        "each"
    ]
    for j in jobs:
        when = f"start {j['start_s']} s, {j['seconds']} s"
        classes = (
            f"keep {','.join(j['keep_classes'])} ({j['classes_from']})"
            if j["keep_classes"]
            else "keep - (no class read: the kept-object check does not run)"
        )
        lab = sum(x.get("labelled") is True for x in j["failures"])
        fails = f"{len(j['failures'])} failure(s)" + (f" ({lab} at the review's event time)" if lab else "")
        out.append(f"  job {j['n']}  {j['scene']}  {_where(j)}  {when}  {fails}  {classes}")
        if j["time_base"] == "assumed":
            out.append(
                f"    the window assumes that {j['scene']} is the NCore clip {j['source'].get('clip_id')} on "
                "the same clock (docs/design/safety-evidence.md, Limits); check it in the run's inputs/"
            )
    out += [f"  left out {x['scene']}: {x['why']}" for x in doc["refused"]]
    return out
