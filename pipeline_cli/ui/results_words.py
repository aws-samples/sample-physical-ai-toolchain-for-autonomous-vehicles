"""What the Results readers of every stage share: the limits of a result, the words of search hits, and the helpers
that clean, count and format values."""

from __future__ import annotations

import math
import re
import unicodedata

from pipeline_cli.core import mask, prefixes
from pipeline_cli.lib.runs import where_of
from pipeline_cli.ui.common import (
    _ANSI,
    _CTRL,
    repo,
    run_folder_of,
)

# `launch alpasim-batch`'s metric names, state words and note texts (docs/pipeline-ui.md)
AL = repo.load("scripts/alpasim_library.py")
AB = repo.load("scripts/alpasim_batch.py")


def _run_id(ctx: dict) -> str:
    """The run ID of the folder whose results are read, else ""."""
    return (run_folder_of(ctx.get("prefix")) or {}).get("run_id", "")


# --- Results ---------------------------------------------------------------------------------------------------------
# A reader returns status {kind, word}, facts, columns (the first is the name column), items, notes and next. line is
# the listing's one-line Result, from the first file only. Reads stop at prefixes.TEXT_MAX. finish_results masks values
# and drops control characters, and file names are checked against the listing and prefix. Results stay only in the
# memory Ttl, never on disk. failed: a job that did not complete. negative: a completed NO-GO. info: waits for you,
# nothing broke
RESULT_KINDS = ("ok", "caution", "failed", "negative", "running", "idle", "unknown", "info")
# The kinds that a run page's head names and a station counts as found
FOUND_KINDS = ("failed", "negative", "caution")
RESULT_MAX = {
    "facts": 30,
    "items": 200,
    "notes": 10,
    "about": 6,
    "lead": 4,
    "columns": 10,
    "next": 8,
    # a scenario library has up to 8 blocks and its provenance last
    "blocks": 10,
    "figures": 4,
    # videos that play in step (an NCore run's camera and lidar)
    "videos": 4,
    "warnings": 20,
    "commands": 4,
}
ITEM_FIGURES = 3  # images in a row (Cosmos 3 WSM check images: first, middle, last frame)
SCENE_CLIPS = 8  # clips of a Transfer scene beside its output (CLIPS_SECONDS 20 of 4 s clips: 6)
HIT_TAGS = 6  # tag chips on a hit's card; the card links the rest (+N tags) to the clip page
HIT_RELATIONS = 4  # the tag schema's max of each relation
CUE_MAX_S = 3600.0  # tag_schema.TIME_MAX_S
# The scene first, then the schema's group order, the x_ fields last
HIT_FIRST = (
    "tag_road_type",
    "tag_junction",
    "tag_weather",
    "tag_time_of_day",
    "tag_lighting",
    "tag_road_surface",
    "tag_road_users",
)
# Where the value alone does not say what it is
CHIP_SAY = {
    "tag_traffic_density": {
        "empty": "no traffic",
        "light": "light traffic",
        "moderate": "moderate traffic",
        "heavy": "heavy traffic",
    },
    "tag_lane_count": {"one": "1 lane", "two": "2 lanes", "three_plus": "3+ lanes"},
    "tag_traffic_light_state": {
        "red": "red light",
        "amber": "amber light",
        "green": "green light",
        "flashing": "flashing light",
        "off": "light off",
    },
    "tag_lighting": {"artificial": "artificial light"},
    "tag_road_edge": {"none_visible": "no road edge"},
}
# Beside night (tag_time_of_day), the lighting says only whether the road is lit
NIGHT_SAY = {"night_lit": "lit road", "night_unlit": "unlit road"}
# A number's chip: its short name and the top of its range (complexity 6/10)
CHIP_NAME = {"tag_scene_complexity": "complexity"}
# The schema's words that plain words would spell wrong
TAG_WORD_SAY = {
    "vru_in_ego_path": "VRU in ego path",
    "t_junction": "T-junction",
    "u_turn": "U-turn",
    "three_plus": "three or more",
    "gravel_or_unpaved": "gravel or unpaved",
}
# The clip page's tag groups (tag_schema.groups_of) and fields. Another field reads as its name
TAG_GROUP_SAY = {
    "scenery": "Scenery",
    "environment": "Environment",
    "road_users": "Road users",
    "ego": "Ego",
    "interactions": "Interactions",
    "edge_case": "Edge case",
    "events": "Events",
    "summary": "Summary",
    "extension": "Extension",
    "other": "Other",
}
TAG_FIELD_SAY = {
    "tag_road_type": "Road type",
    "tag_lane_count": "Lanes",
    "tag_special_structure": "Structures",
    "tag_temporary_structure": "Temporary",
    "tag_road_surface": "Surface",
    "tag_traffic_light_state": "Traffic light",
    "tag_visibility_limiter": "Visibility",
    "tag_traffic_density": "Traffic density",
    "tag_road_users": "Users",
    "tag_has_pedestrians": "Pedestrians",
    "tag_has_cyclists": "Cyclists",
    "tag_has_vulnerable_road_users": "Vulnerable users",
    "tag_ego_maneuver": "Manoeuvre (v1)",
    "tag_ego_lateral": "Lateral",
    "tag_ego_longitudinal": "Longitudinal",
    "tag_edge_case_kind": "Kind",
    "tag_edge_case_reason": "Reason",
    "tag_risk_indicators": "Risk",
    "tag_scene_complexity": "Complexity",
    "tag_description_one_line": "In one line",
}
# The clip page puts them on its Not stated line
TAG_UNSTATED = ("unknown", "none")
# No chip: the caption, the index's own keys, free text, and the fields on the card's own lines
HIT_SKIP = {
    "tag_description_one_line",
    "tag_model",
    "tag_schema_version",
    "tag_timeline",
    "tag_edge_case",
    "tag_edge_case_kind",
    "tag_edge_case_reason",
    "tag_interactions",
    "tag_events",
}
# An enum word of the schema (tag_schema.VALUE_RE), so an extension's x_ text field is no chip
_HIT_WORD = re.compile(r"[a-z][a-z0-9_]{0,39}")
COMMAND_MAX = 1000  # one line to copy: a `launch alpasim` DRIVER_* line holds 3 S3 URIs
_IOU = re.compile(r"^(0(\.\d{1,3})?|1(\.0{1,3})?)$")
# Must say what parts.js nvidiaModel says (nvidia/Cosmos-Reason1-7B: Cosmos Reason (Reason1-7B))
_NVIDIA_ID = re.compile(r"(?:nvidia/)?([\w.-]{1,96})", re.I | re.A)
_NVIDIA_MODEL = (
    (re.compile(r"Alpamayo-R1(?:-\d+B)?", re.I), lambda m: "Alpamayo (1)"),
    (  # nvidia/Alpamayo-1.5-10B, nvidia/Alpamayo2-Edge, nvidia/Alpamayo2-Edge-Robotics, nvidia/Alpamayo2-Super
        re.compile(r"Alpamayo-?(\d+(?:\.\d+)?)(?:-(Edge|Super)(?:-(Robotics))?)?(?:-\d+B)?", re.I),
        lambda m: f"Alpamayo ({m[1]}{''.join(f' {w.title()}' for w in (m[2], m[3]) if w)})",
    ),
    (
        re.compile(r"Cosmos-(Transfer|Predict)(\d+(?:\.\d+)?)(?:-\d+B)?", re.I),
        lambda m: f"Cosmos ({m[1].title()} {m[2]})",
    ),
    (re.compile(r"Cosmos3-Nano(?:-([\w-]+))?", re.I), lambda m: f"Cosmos 3 (Nano{f' {m[1]}' if m[1] else ''})"),
    (re.compile(r"Cosmos-Reason(\d+)(-\d+B)?", re.I), lambda m: f"Cosmos Reason (Reason{m[1]}{m[2] or ''})"),
    (re.compile(r"Cosmos-Embed(\d+)(?:-[\w-]+)?", re.I), lambda m: f"Cosmos Embed (Embed{m[1]})"),
)


def nvidia_model(model_id) -> str | None:
    """NVIDIA's name of a model ID with its version and variant, else None."""
    m = _NVIDIA_ID.fullmatch(model_id) if isinstance(model_id, str) else None
    for rule, say in _NVIDIA_MODEL if m else ():
        if hit := rule.fullmatch(m[1]):
            return say(hit)
    return None


def _hidden(c: str) -> bool:
    """A control or format character (bidi, zero-width): it can make the shown text differ from the text itself."""
    return unicodedata.category(c) in ("Cc", "Cf")


def _clean(v, n: int = 300) -> str:
    s = _CTRL.sub("", _ANSI.sub("", str(v)).replace("\n", " ").replace("\t", " "))
    if not s.isascii():
        s = "".join(c for c in s if not _hidden(c))
    return mask.redact(s)[:n]


# The page masks it in a shown negative prompt. The run uses the text as it is
_RUDE = re.compile(r"\b(crappy)\b", re.I)


def polite(s):
    """A negative prompt with each word of _RUDE masked; None stays None."""
    return _RUDE.sub(lambda m: m[1][0] + "*" * (len(m[1]) - 2) + m[1][-1], s) if isinstance(s, str) else s


def _unreadable_note(name: str) -> str:
    return f"{name} is not JSON or is larger than {prefixes.TEXT_MAX >> 20} MiB: Read it in Files"


def _ap(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 else None


def _count(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _gain(b: float | None, f: float | None, short: bool = False) -> dict:
    """short: one word. No improvement is a negative result (⊘), not a failure: the training ended"""
    if b is None or f is None:
        return {"kind": "unknown", "word": "No mAP"}
    if f > b:
        return {"kind": "ok", "word": "Improved"}
    lower = "Lower" if short else "Lower than baseline"
    return {"kind": "negative", "word": lower} if f < b else {"kind": "idle", "word": "Unchanged"}


def _map_rows(m: dict) -> list[tuple[str, float | None, float | None]]:
    """metrics.json (scripts/autolabel/run_eval.py) per IoU: (threshold, mAP before, mAP after)."""

    def per_iou(side):
        v = m.get(side)
        v = v.get("per_iou") if isinstance(v, dict) else None
        return v if isinstance(v, dict) else {}

    base, tuned = per_iou("baseline"), per_iou("finetuned")
    m_ap = lambda d, t: _ap(d[t].get("mAP")) if isinstance(d.get(t), dict) else None  # noqa: E731
    ious = sorted({t for t in (*base, *tuned) if isinstance(t, str) and _IOU.match(t)}, key=float)
    return [(t, m_ap(base, t), m_ap(tuned, t)) for t in ious]


def _headline(rows):
    return next((r for r in rows if r[0] == "0.5"), rows[0] if rows else None)


def _lower_at(rows) -> list[str]:
    return [t for t, b, f in rows if _gain(b, f)["kind"] == "negative"]


def _ands(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


VIDEO_LIST = 12  # rollout videos in Results, the rest in Files
_VIDEO = re.compile(r"(nurec/)?videos/([A-Za-z0-9@=._-]+(?:/[A-Za-z0-9@=._-]+)*\.mp4)")  # run_alpasim.sh upload_videos


def _finite(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _g4(v) -> str:
    return "" if v is None else f"{v:.4g}"


def _short(v, n: int = 12) -> str | None:
    s = str(v) if isinstance(v, str) and v else None
    return None if s is None else s if len(s) <= n + 2 else f"{s[:n]}…"


def _secs(v) -> str:
    n = int(v) if str(v or "").isdigit() else None
    if n is None:
        return ""
    return f"{n} s" if n < 120 else f"{n // 60} min" + (f" {n % 60} s" if n % 60 else "")


def fmt_s(v: float | None) -> str | None:
    """95 s, 12 min 5 s, 2 h 3 min."""
    if v is None:
        return None
    s = int(round(v))
    h, m = divmod(s // 60, 60)
    return f"{h} h {m} min" if h else f"{m} min {s % 60} s" if m else f"{s} s"


def lamp_of(v, table: dict, missing: tuple[str, str] | None) -> dict | str:
    """Word → lamp and word. missing=None gives an empty cell. An unknown word gets a ? lamp, never a pass."""
    if v is None or v == "":
        return {"kind": missing[0], "word": missing[1]} if missing else ""
    if isinstance(v, str) and v in table:
        return {"kind": table[v][0], "word": table[v][1]}
    return {"kind": "unknown", "word": _clean(v, 40) or "?"}


def _ok_doc(d) -> bool:
    return isinstance(d, dict) and not d.get("_unreadable")


_BUCKET_NAME = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")


def _n(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _words(v) -> str:
    return str(v).replace("_", " ")


_SENSOR_ID = re.compile(r"(camera|lidar|radar)_[a-z0-9]+(?:_[a-z0-9]+)*")
_FOV = re.compile(r"_\d+fov$")


def sensor_word(c, ids=()) -> str:
    """A sensor ID in words, as cams.js camName says it (camera_front_wide_120fov: Front wide). The whole ID when two
    sensors of ids would read the same. Callers keep the ID in the word's title."""
    s = str(c or "")
    if not _SENSOR_ID.fullmatch(s):
        return s
    short = _FOV.sub("", s)
    same = sum(1 for x in dict.fromkeys(map(str, ids)) if _FOV.sub("", x) == short) > 1
    w = (s if same else short).removeprefix("camera_").replace("_", " ")
    return w[:1].upper() + w[1:]


def odd_say(t) -> str:
    """A mining ODD tag (key=value) in the tag schema's words: Time of day: night."""
    k, eq, v = str(t).partition("=")
    if not eq:
        return _words(t)
    return f"{TAG_FIELD_SAY.get(f'tag_{k}') or _words(k).capitalize()}: {_tag_word(v)}"


def _tag_word(v) -> str:
    return TAG_WORD_SAY.get(v) or _words(v)


_HEX = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _hex(v) -> str | None:
    return v if isinstance(v, str) and _HEX.fullmatch(v) else None


def _fw_link(ref) -> dict | None:
    """A run link of <stage>/<run-id> in the bucket of its run folders, else None."""
    stage, _, rid = ref.partition("/") if isinstance(ref, str) else ("", "", "")
    return _link_of({"b": where_of(stage), "dir": stage, "run_id": rid})


def _fw_dict(d: dict, k: str) -> dict:
    return d.get(k) if isinstance(d.get(k), dict) else {}


def _fw_list(d: dict, k: str) -> list:
    return [x for x in d.get(k) or [] if isinstance(x, dict)] if isinstance(d.get(k), list) else []


EXPORT_PAGE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}@v[0-9]{3}")  # #/flywheel/export/<name>@v<NNN>
_SHA_HEX = re.compile(r"[0-9a-f]{64}")


def _plural(n: int, word: str) -> str:
    """3 boxes, 1 class, 2 tracks."""
    return f"{n} {word}" if n == 1 else f"{n} {word}{'es' if word.endswith(('s', 'x')) else 's'}"


def _link_of(v) -> dict | None:
    """A checked link to a run {b, dir, run_id}, a drive page {drive} or a policy export's page {export}, else
    None."""
    if isinstance(v, dict) and set(v) == {"drive"}:
        return {"drive": v["drive"]} if isinstance(v["drive"], str) and prefixes.DRIVE.fullmatch(v["drive"]) else None
    if isinstance(v, dict) and set(v) == {"export"}:
        return {"export": v["export"]} if isinstance(v["export"], str) and EXPORT_PAGE.fullmatch(v["export"]) else None
    if (
        not isinstance(v, dict)
        or v.get("b") not in prefixes.BUCKETS
        or not isinstance(v.get("dir"), str)
        or not isinstance(v.get("run_id"), str)
        or not prefixes.DIR.fullmatch(v["dir"])
        or not prefixes.RUN_ID.fullmatch(v["run_id"])
    ):
        return None
    return {"b": v["b"], "dir": v["dir"], "run_id": v["run_id"]}
