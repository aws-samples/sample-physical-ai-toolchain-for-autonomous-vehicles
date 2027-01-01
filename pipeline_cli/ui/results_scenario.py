"""A scenario preview run (runs/stage=scenario/) in the page's form: its verdict, its compiled scenario and what each
part of the spec does. (docs/scenario-builder.md)"""

from __future__ import annotations

from pipeline_cli.core import hints
from pipeline_cli.lib import scenario as lib_scenario
from pipeline_cli.ui.common import layout
from pipeline_cli.ui.results_words import _clean, _count, _finite, _run_id

# The preview job writes these files, `pai scenario show` checks them
VERDICT, RECORD, SPEC, MEDIA = lib_scenario.VERDICT, lib_scenario.RECORD, lib_scenario.SPEC, lib_scenario.MEDIA
SPEC_MAX = 64 << 10  # characters of scenario.yaml shown (a spec is up to 256 KiB: Files has the rest)
# Missed is the verdict of a preview that ran (⊘), not a failure. outcome() sets the run's own lamp
LABELS = {
    "met": ("ok", "Met"),
    "close_call": ("caution", "Close call"),
    "collision": ("caution", "Collision"),
    "missed": ("negative", "Missed"),
}
# Page words for spec.py EXPECT_KINDS and ROUTES. Other values show as they are
KINDS = {"cut_in": "Cut-in", "lead_brake": "Lead brakes", "stopped_ahead": "Stopped ahead", "none": "None"}
ROUTES = {"preview": "Preview only", "a": "A: own scene, AlpaSim", "b": "B: own road, Cosmos"}
# The spec's parts in order (effects: spec.py FIELDS). SAY: page words where an effect's words leave a question open
PARTS = (
    ("scenario.description", "Description"),
    ("ego", "Ego"),
    ("actors", "Actors"),
    ("events", "Events"),
    ("expect", "Expect"),
    ("look", "Look"),
    ("tags", "Tags"),
    ("bind", "Bind"),
)
EFFECT_WORDS = {
    "esmini": "esmini",
    "preview": "Preview only",
    "prompt": "Cosmos prompt",
    "measured": "Measured",
    "route_b_only": "Route b only",
    "record": "Record only",
}
SAY = {
    "look": "Requested for the Cosmos prompt. The preview does not show it.",
    "scenario.description": "Goes into the Cosmos prompt. The preview does not show it.",
    "ego": "Only the preview drives the Ego like this. In AlpaSim the driver under test drives the Ego.",
    "expect": "What the verdict measures. Never assumed.",
}


def _text(v, n: int = 120) -> str:
    return _clean(v, n) if isinstance(v, str) else ""


def _strings(v, n: int = 16, size: int = 64) -> list[str]:
    return [_clean(x, size) for x in (v if isinstance(v, list) else [])[:n] if isinstance(x, str) and x]


def _one_of(v, values) -> str | None:
    """v when it is a text in values, else None."""
    return v if isinstance(v, str) and v in values else None


def expect_kind(v) -> str | None:
    return _one_of(v, lib_scenario.spec().EXPECT_KINDS)


def kind_word(v) -> str | None:
    """None for a kind that the spec does not take."""
    k = expect_kind(v)
    return KINDS.get(k, k) if k else None


def verdict_out(v) -> dict | None:
    """preview/verdict.json in the page's form. None unless schema 1: the page then shows no verdict, never a guess."""
    if not isinstance(v, dict) or v.get("schema") != 1 or not _one_of(v.get("label"), LABELS):
        return None
    kind, word = LABELS[v["label"]]
    starts = v.get("event_starts") if isinstance(v.get("event_starts"), dict) else {}
    win = v.get("window_s") if isinstance(v.get("window_s"), list) else []
    win = [x for x in map(_finite, win[:2]) if x is not None]
    return {
        "label": v["label"],
        "status": {"kind": kind, "word": word},
        "keep": v.get("keep") is True,
        "reason": _text(v.get("reason"), 300),
        "kind": expect_kind(v.get("kind")),
        "kind_word": kind_word(v.get("kind")),
        "min_gap_m": _finite(v.get("min_gap_m")),
        "min_ttc_s": _finite(v.get("min_ttc_s")),
        "t_min_ttc_s": _finite(v.get("t_min_ttc_s")),
        "event_starts": [
            [_clean(k, 64), t]
            for k, x in list(starts.items())[:16]
            if isinstance(k, str) and (t := _finite(x)) is not None
        ],
        "missed_events": _strings(v.get("missed_events")),
        "window_s": win if len(win) == 2 else None,
        "fps": _count(v.get("fps")),
    }


def videos_out(v, secret: bool) -> dict | None:
    """What the preview's videos show (verdict.json shown): an Ego that brakes, while the verdict measures one that
    keeps its path and speed. clean is the flag that the next steps take. secret (PhysicalAI-AV) gets the flags only."""
    if not isinstance(v, dict):
        return None
    s = v.get("shown")
    out = {"shown": isinstance(s, dict), "clean": lib_scenario.videos_clean(v)}
    if not out["shown"] or secret:
        return out
    hit = s.get("collision")
    return {
        **out,
        "t_brake_s": _finite(s.get("t_brake_s")),
        "collision": _clean(hit, 64) if isinstance(hit, str) else None,
        "t_collision_s": _finite(s.get("t_collision_s")),
        "min_gap_m": _finite(s.get("min_gap_m")),
    }


# The run page's Videos fact. Flags only: Results do not know if the run is of PhysicalAI-AV data
REFUSED = "Transfer and route b refuse this preview"


def videos_word(x: dict | None) -> str | None:
    if not x:
        return None
    if not x["shown"]:
        return f"Made before the videos' Ego brakes: {REFUSED}"
    return "No crash" if x["clean"] else f"A crash: {REFUSED}"


def _num(v) -> str:
    x = _finite(v)
    return "" if x is None else f"{x:g}"


def _map_out(m) -> dict | None:
    if not isinstance(m, dict) or not _one_of(m.get("kind"), lib_scenario.spec().MAP_KINDS):
        return None
    ref = m.get("ref")
    if m["kind"] == "road" and isinstance(ref, dict):
        lanes, length = _num(ref.get("lanes")), _num(ref.get("length_m"))
        curve = _finite(ref.get("curve_radius_m"))
        say = f"{lanes} lanes, {length} m" + (f", a left curve of {curve:g} m radius" if curve else ", straight")
        return {"kind": "road", "say": say}
    if not isinstance(ref, str) or not ref:
        return None
    # a scene is a NuRec run: the page links to it
    if m["kind"] == "scene":
        return {"kind": "scene", "run_id": ref} if layout.RUN_ID_RE.fullmatch(ref) else None
    return {"kind": m["kind"], "say": _clean(ref, 300)}


def record_out(doc) -> dict | None:
    """input/scenario.json (the compile's summary) in the page's form. None unless schema 1."""
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("name"), str):
        return None
    ego = doc.get("ego") if isinstance(doc.get("ego"), dict) else {}
    expect = doc.get("expect") if isinstance(doc.get("expect"), dict) else {}
    look = doc.get("look") if isinstance(doc.get("look"), dict) else {}
    tags = doc.get("tags") if isinstance(doc.get("tags"), dict) else {}
    bind = doc.get("bind") if isinstance(doc.get("bind"), dict) else {}
    src = doc.get("source") if isinstance(doc.get("source"), dict) else {}
    route = _one_of(doc.get("route"), lib_scenario.spec().ROUTES)
    return {
        "name": _clean(doc["name"], 64),
        "description": _text(doc.get("description"), 300),
        "route": route,
        "route_word": ROUTES.get(route, route) if route else None,
        "map": _map_out(doc.get("map")),
        "ego": {k: _finite(ego.get(k)) for k in ("lane", "start_m", "speed_mps")},
        "actors": [
            {"name": _text(a.get("name"), 64), "type": _text(a.get("type"), 16)}
            for a in (doc.get("actors") if isinstance(doc.get("actors"), list) else [])[:8]
            if isinstance(a, dict)
        ],
        "events": _strings(doc.get("events")),
        "expect": {
            "kind": expect_kind(expect.get("kind")),
            **{k: _finite(expect.get(k)) for k in ("close_ttc_s", "close_gap_m")},
        },
        "look": {_clean(k, 32): _clean(v, 32) for k, v in list(look.items())[:4] if isinstance(v, str) and v},
        "tags": {
            _clean(k, 40): ", ".join(_strings(v, 8, 40)) if isinstance(v, list) else _text(v, 40)
            for k, v in list(tags.items())[:12]
        },
        "bind": {_clean(k, 64): _clean(v, 64) for k, v in list(bind.items())[:8] if isinstance(v, (str, int))},
        "source": {k: _text(src.get(k), 128) for k in ("author", "model") if _text(src.get(k))},
    }


def _part_value(path: str, r: dict) -> str:
    """A spec part's value in a few words, "" for none."""
    if path == "scenario.description":
        return r["description"]
    if path == "ego":
        e = r["ego"]
        if e["speed_mps"] is None:
            return ""
        lane = f"lane {e['lane']:g}, " if e["lane"] is not None else ""
        start = f"from {e['start_m']:g} m, " if e["start_m"] is not None else ""
        return f"{lane}{start}{e['speed_mps']:g} m/s"
    if path == "actors":
        return ", ".join(f"{a['name']} ({a['type']})" if a["type"] else a["name"] for a in r["actors"])
    if path == "events":
        return ", ".join(r["events"])
    if path == "expect":
        x = r["expect"]
        if not x["kind"]:
            return ""
        close = [f"TTC below {x['close_ttc_s']:g} s" if x["close_ttc_s"] is not None else ""]
        close += [f"gap below {x['close_gap_m']:g} m" if x["close_gap_m"] is not None else ""]
        close = [c for c in close if c]
        return kind_word(x["kind"]) + (f"; a close call at {' or '.join(close)}" if close else "")
    if path == "look":
        return ", ".join(r["look"].values())
    if path == "tags":
        return "; ".join(f"{k}: {v}" for k, v in r["tags"].items() if v)
    if path == "bind":
        return ", ".join(f"{k}:{v}" for k, v in r["bind"].items())
    return ""


def effects(r: dict | None) -> list[dict]:
    """What each non-empty part of a compiled scenario does, by its row in spec.py FIELDS."""
    if not r:
        return []
    S = lib_scenario.spec()
    rows = {row["path"]: row for row in S.FIELDS}
    out = []
    for path, part in PARTS:
        value = _part_value(path, r)
        effect = rows[path]["effect"] if path in rows else None
        if not value or effect not in EFFECT_WORDS:
            continue
        text = S.EFFECTS[effect]
        # esmini's name stays in lower case
        words = SAY.get(path) or (text if text.startswith("esmini") else text[:1].upper() + text[1:])
        out.append({"part": part, "value": value, "effect": EFFECT_WORDS[effect], "words": words, "key": path})
    return out


def _fact(label: str, v, unit: str):
    return [label, f"{v:.2f} {unit}"] if v is not None else None


def read_scenario(docs: dict, ctx: dict) -> dict:
    """RESULTS["scenario"]: a preview's Results on the run page. The Scenarios page shows the rest."""
    v = verdict_out(docs.get(VERDICT))
    shown = videos_out(docs.get(VERDICT), secret=True)
    r = record_out(docs.get(RECORD))
    names = ctx["names"]
    if not v:
        said = [["Scenario", r["name"]]] if r else []
        if VERDICT in names or ctx.get("live"):
            return {
                "status": {"kind": "unknown", "word": "No verdict"},
                "facts": said,
                "notes": [f"{VERDICT} does not read."],
            }
        # An ended preview with no verdict made nothing to keep: a caution, never a ✓
        return {
            "status": {"kind": "caution", "word": "No verdict"},
            "facts": said,
            "blocks": [
                {
                    "title": "Check it",
                    "place": "next",
                    "notes": ["The preview wrote no verdict and no video: the check prints which files are missing"],
                    "commands": [hints.cmd(["scenario", "show", _run_id(ctx)])],
                }
            ],
        }
    facts = [
        ["Verdict", v["status"]["word"]],
        ["Kept", "Yes" if v["keep"] else "No: the expected situation did not happen"],
        ["Reason", v["reason"]],
        ["Expect", v["kind_word"] or ""],
        _fact("Min gap", v["min_gap_m"], "m"),
        _fact("Min TTC", v["min_ttc_s"], "s"),
        ["Missed events", ", ".join(v["missed_events"])] if v["missed_events"] else None,
        ["Videos", videos_word(shown)],
        ["Scenario", r["name"]] if r else None,
    ]
    files = [
        {"name": MEDIA[k], "button": b}
        for k, b in (("front", "Play front"), ("bev", "Play bird's-eye"))
        if MEDIA[k] in names
    ]
    return {
        "status": outcome(v, shown),
        "verdict": True,
        "facts": [f for f in facts if f and f[1]],
        "files": files,
        "figures": [MEDIA["poster"]] if MEDIA["poster"] in names else [],
    }


def outcome(v: dict, videos: dict | None) -> dict:
    """A preview run's lamp. Kept is ok (a collision is the point of a cut-in spec), not kept is negative (⊘), kept
    with videos that Transfer and route b refuse is a caution."""
    word = f"{v['status']['word']}, {'' if v['keep'] else 'not '}kept"
    if v["keep"] and not (videos and videos["clean"]):
        why = "a crash in its videos" if videos and videos["shown"] else "videos made before braking"
        return {"kind": "caution", "word": f"{word}: {why}"}
    return {"kind": "ok" if v["keep"] else "negative", "word": word}


def line_scenario(doc, record=None) -> dict | None:
    """A preview's run-list line. model is the model that wrote the spec."""
    v = verdict_out(doc)
    if not v:
        return None
    r = record_out(record)
    return {
        **outcome(v, videos_out(doc, secret=True)),
        "text": v["reason"],
        **({"subject": r["name"]} if r else {}),
        **({"model": r["source"]["model"]} if r and r["source"].get("model") else {}),
    }


def line_scenario_missing(record=None) -> dict:
    """The line of an ended preview with no verdict. Its subject lets a newer preview of the scenario clear it."""
    r = record_out(record)
    return {"kind": "caution", "word": "No verdict", **({"subject": r["name"]} if r else {})}
