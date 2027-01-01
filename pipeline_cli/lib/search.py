"""Stage 4 search: the text check before bin/search.sh query (its dry run checks the rest), and a saved result as
bin/search.sh show prints it. R-CONF: a PhysicalAI-AV hit prints its rank, scores and clip key only: its caption and
tags are dataset-derived.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping

from pipeline_cli.core import hints, repo
from pipeline_cli.core.errors import BadKey
from pipeline_cli.lib import recording
from pipeline_cli.lib.reader import Reader

layout = repo.layout()
SRC = repo.load("scripts/lineage/sources.py")  # the one rule of what PhysicalAI-AV data is
# A query must not forge the RUN_ID= line that callers parse from the output
_BREAKS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
TAGS = ("tag_weather", "tag_time_of_day", "tag_road_type", "tag_ego_maneuver")
CAPTION_MAX = 240
# The fields of a PhysicalAI-AV hit that the CLI prints: no caption, no tag
CONFIDENTIAL_KEPT = ("id", "clip_s3", "camera", "source", "score", "vector_score", "keyword_score")
# The Search form's labels (clip_index.py SETUP_FIELDS)
SETUP_LABELS = {
    "camera": "Camera",
    "camera_set": "Window cameras",
    "source": "Source",
    "vehicle": "Vehicle",
    "rig": "Rig",
}


def check_request(fields: Mapping[str, str | None]) -> None:
    """BadKey when a text field holds a control character or a line break."""
    for name, value in fields.items():
        if value and _BREAKS.search(value):
            raise BadKey(f"{name}: text without control characters or line breaks")


@functools.cache
def clip_index():
    """containers/search/clip_index.py: the index's setup fields and filter."""
    return repo.load("containers/search/clip_index.py", ("containers/search", "containers/search_tags"))


def with_cameras(flt: str | None, cameras) -> str:
    """FILTER plus the `search query --camera` condition. BadKey for a value that is not one camera name: a , | or =
    would add filter parts."""
    cams = list(cameras or ())
    for c in cams:
        if not isinstance(c, str) or not clip_index().CAMERA_RE.fullmatch(c):
            raise BadKey(f"--camera: {str(c)[:70]!r} is not a camera name (lower-case letters, digits, _ and -)")
    return ",".join(p for p in (flt or "", "camera=" + "|".join(cams) if cams else "") if p)


def parse_filter(flt: str, schema: dict | None = None):
    """FILTER -> the index's S3 Vectors filter, or None. schema: by default the deployed one, with its tag extension."""
    if schema is None:
        ts = repo.tag_schema()
        try:
            ext = ts.configured(repo.config().effective(), str(repo.ROOT))
        except ValueError as e:
            raise BadKey(f"the tag extension is not read: {e}") from None
        schema = ts.load(extension=ext or {})
    if not isinstance(flt, str):
        raise BadKey("filter must be a string")
    try:
        return clip_index().parse_filter(schema, flt)
    except ValueError as e:
        raise BadKey(str(e)) from None


def setup_fields() -> list[dict]:
    """The Search form's setup fields, in order. A rig ID matches any of its revisions, <rig_id>-r<NN> only that one.
    camera_set parts AND (a window with all these cameras)."""
    ci = clip_index()
    patterns = {
        "camera": ci.CAMERA_RE,
        "camera_set": ci.CAMERA_RE,
        "source": ci.SOURCE_RE,
        "vehicle": ci.VEHICLE_RE,
        "rig": ci.RIG_FILTER_RE,
    }
    return [
        {
            "field": f,
            "label": SETUP_LABELS[f],
            "kind": "multi" if f == "camera_set" else "enum",
            "values": list(ci.NCORE_CAMERAS) if f in ("camera", "camera_set") else [],
            "pattern": patterns[f].pattern,
            "group": "setup",
        }
        for f in ci.SETUP_FIELDS
    ]


# The forms that bin/search_save.py takes (tests/test_search_save.py keeps them equal)
SET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
SET_SOURCE = re.compile(r"([0-7][0-9a-hjkmnp-tv-z]{25}):([1-9][0-9]{0,3}(?:,[1-9][0-9]{0,3})*)")
SET_SOURCES = 20


def set_request(name, sources) -> dict[str, str]:
    """NAME and FROM of bin/search_save.py. BadKey for another form, a repeated search or too many."""
    if not isinstance(name, str) or not SET_NAME.fullmatch(name):
        raise BadKey("the set's name: letters, digits and . _ - (a letter or digit first), at most 80 characters")
    srcs = list(sources or [])
    if not srcs or len(srcs) > SET_SOURCES or not all(isinstance(s, str) and SET_SOURCE.fullmatch(s) for s in srcs):
        raise BadKey(
            f"--from: 1 to {SET_SOURCES} of <search run ID>:<rank>[,<rank>…] (a lower-case ULID, ranks from 1)"
        )
    if len({s.split(":", 1)[0] for s in srcs}) != len(srcs):
        raise BadKey("--from: name each search once, with all its ranks after one colon")
    return {"NAME": name, "FROM": " ".join(srcs)}


# The forms that bin/search_eval.py takes (tests/test_search_eval.py keeps them equal)
EVAL_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
# <name>, <name>@v<NNN> or retrieval-eval/<name>@v<NNN>#sha256:<hex64> (dataset_version.py ref_re)
EVAL_REF = re.compile(r"(?:retrieval-eval/)?([a-z0-9][a-z0-9_.-]{0,63})(?:@v([0-9]{3})(?:#sha256:([0-9a-f]{64}))?)?")
EVAL_SOURCES = 50


def eval_set_request(name, relevant, not_relevant) -> dict[str, str]:
    """NAME, RELEVANT and NOT_RELEVANT of bin/search_eval.py set. BadKey for a bad form or no relevant source."""
    if not isinstance(name, str) or not EVAL_NAME.fullmatch(name):
        raise BadKey("the eval set's name: lower-case letters, digits and . _ - (a letter or digit first), at most 64")
    out = {"NAME": name}
    for flag, env, srcs in (("--relevant", "RELEVANT", relevant), ("--not-relevant", "NOT_RELEVANT", not_relevant)):
        srcs = list(srcs or [])
        if len(srcs) > EVAL_SOURCES or not all(isinstance(s, str) and SET_SOURCE.fullmatch(s) for s in srcs):
            raise BadKey(
                f"{flag}: at most {EVAL_SOURCES} of <search run ID>:<rank>[,<rank>…] (a lower-case ULID, ranks from 1)"
            )
        if len({s.split(":", 1)[0] for s in srcs}) != len(srcs):
            raise BadKey(f"{flag}: name each search once, with all its ranks after one colon")
        out[env] = " ".join(srcs)
    if not out["RELEVANT"]:
        raise BadKey("--relevant: at least one search and the ranks of its relevant hits")
    return out


def eval_request(eval_set, options: Mapping[str, str]) -> dict[str, str]:
    """EVAL_SET and the options of bin/search_eval.py run (the launcher checks --index and --k)."""
    if not isinstance(eval_set, str) or not EVAL_REF.fullmatch(eval_set):
        raise BadKey(
            f"{str(eval_set)[:80]!r}: an eval set <name>, <name>@v<NNN> or the DATASET_REF= line of search "
            "eval-set (retrieval-eval/<name>@v<NNN>#sha256:<hex64>)"
        )
    return {"EVAL_SET": eval_set, **options}


def read_result(reader: Reader, run_id: str) -> dict:
    """A search's result.json, read in the data-lake region (R15). An upper-case ULID reads the lower-case ID."""
    run_id = layout.run_id_of(run_id)
    if not layout.RUN_ID_RE.fullmatch(run_id):
        raise BadKey(f"{run_id[:80]!r} is not a search's RUN_ID (a ULID)")
    return reader.json_object("lake", reader.run_base("lake", "search-query", run_id) + "result.json")


def _score(value, fmt: str) -> str:
    return "-" if value is None else format(value, fmt)


def confidential(hit) -> bool:
    """Whether a hit is a PhysicalAI-AV clip, by its clip_s3 or id (R-CONF)."""
    return isinstance(hit, dict) and any(SRC.confidential_source(hit.get(f)) for f in ("clip_s3", "id"))


def _confidential_note() -> str:
    return f"caption and tags: confidential (PhysicalAI-AV): {hints.cmd('ui')} shows them"


def redact(r: dict) -> dict:
    """`search show --json`: each PhysicalAI-AV hit cut to CONFIDENTIAL_KEPT, with a redacted note (R-CONF)."""
    hits = r.get("hits") if isinstance(r, dict) else None
    if not isinstance(hits, list) or not any(confidential(h) for h in hits):
        return r
    kept = [
        {**{f: h[f] for f in CONFIDENTIAL_KEPT if f in h}, "confidential": True} if confidential(h) else h for h in hits
    ]
    return {**r, "hits": kept, "redacted": _confidential_note()}


def format_result(r: dict, scenes: Mapping[int, str] | None = None) -> list[str]:
    """The lines of a result. A PhysicalAI-AV hit shows its score and clip only. TypeError, KeyError or ValueError
    for a bad shape."""
    scenes = scenes or {}
    if r.get("query"):
        what = f"query: {r['query']!r}"
    elif r.get("mode") == "filter":
        what = "the filter alone (no ranking)"
    else:
        what = f"example: {r.get('example')}  excluded drive: {r.get('excluded_drive') or '- (same drive)'}"
    lines = [f"{what}  mode={r.get('mode')}  k={r.get('k')}  filter={r.get('filter') or '-'}  ({r.get('elapsed_s')}s)"]
    if r.get("sync"):
        lines.append(f"index sync: {json.dumps(r['sync'])}")
    hits = r.get("hits") or []
    if "matched" in r:  # mode filter
        lines.append(f"{len(hits)} of {r['matched']} matching clip(s), in clip key order")
    if not hits:
        lines.append("no hits")
    for i, h in enumerate(hits, 1):
        v, k = h.get("vector_score"), h.get("keyword_score")
        extra = "" if v is None and k is None else f"  (vector={_score(v, '.3f')} keyword={_score(k, '.2f')})"
        lines += ["", f"{i:2d}. score={_score(h.get('score'), '.4f')}{extra}", f"    {h.get('clip_s3')}"]
        if confidential(h):
            lines.append(f"    {_confidential_note()}")
            continue
        tags = [h.get(t) for t in TAGS]
        if any(tags):
            flags = [n for n in ("pedestrians", "cyclists") if h.get(f"tag_has_{n}")]
            objs = h.get("tag_critical_objects") or []
            lines.append(
                f"    tags: {' / '.join(t or '?' for t in tags)}"
                + (f"  +{','.join(flags)}" if flags else "")
                + (f"  objects={','.join(objs)}" if objs else "")
            )
        if setup := setup_line(h):
            lines.append(f"    {setup}")
        cap = (h.get("caption") or h.get("tag_description_one_line") or "").replace("\n", " ")
        if cap:
            lines.append(f"    {cap[:CAPTION_MAX]}{'…' if len(cap) > CAPTION_MAX else ''}")
        if i in scenes:
            lines.append(f"    {scenes[i]}")
    return lines


# Drives per `search show` scene lookup (each reads a drive record, its verdict and clips.json)
SCENE_DRIVES = 10


def hit_scenes(reader: Reader, r: dict) -> dict[int, str]:
    """{hit number: its nurec line}: the data ncore plan around a hit on a convertible drive of your recording. A
    PhysicalAI-AV hit gets none. Plan lines only: data ncore checks the drive again."""
    hits = r.get("hits") if isinstance(r, dict) and isinstance(r.get("hits"), list) else []
    try:
        lake, region = reader.bucket("lake"), reader.aws.region_of("lake")
    except Exception:  # noqa: BLE001  (no data lake to read: no lines)
        return {}
    drives: dict[tuple[str, str, int], list[tuple[int, str]]] = {}
    for i, h in enumerate(hits, 1):
        key = h.get("id") if isinstance(h, dict) else None
        p = layout.parse_key("datalake", key) if isinstance(key, str) and len(key) <= 1024 else None
        if not (lake and p and p["template"] == "clip") or confidential(h) or h.get("clip_s3") != f"s3://{lake}/{key}":
            continue
        drives.setdefault((p["source"], p["drive_id"], int(p["window"][:-1])), []).append((i, key))
    out = {}
    for (src, drive, window), keys in list(drives.items())[:SCENE_DRIVES]:
        try:
            rec = reader.drive_record(drive)
            if not (rec and rec.get("source") == src and recording.ncore_convertible(reader, drive, rec)):
                continue
            index = layout.clips_index_key(src, drive, window)
            reader.check_key("lake", index)
            idx = reader.get_json("lake", index)
        except Exception:  # noqa: BLE001  (a plan line only)
            continue
        listed = idx.get("clips") if isinstance(idx, dict) and isinstance(idx.get("clips"), list) else []
        clips = [c.get("clip") for c in listed if isinstance(c, dict)]
        for i, key in keys:
            if win := recording.scene_window(key, clips):
                cmd = hints.cmd(
                    "data ncore", drive=drive, start_s=win["start_s"], duration_s=win["duration_s"], src_region=region
                )
                out[i] = f"nurec: {cmd}  ({win['duration_s']} s around the hit, {win['start_s']}-{win['end_s']} s)"
    return out


def setup_line(h: dict) -> str:
    """A hit's setup line as bin/search.sh show prints it, "" for a vector without setup fields."""
    cams = h.get("camera_set") if isinstance(h.get("camera_set"), list) else []
    parts = [f"cameras={','.join(str(c) for c in cams)}"] if cams else []
    parts += [f"{f}={h[f]}" for f in ("vehicle", "rig") if isinstance(h.get(f), str) and h[f]]
    return "setup: " + "  ".join(parts) if parts else ""
