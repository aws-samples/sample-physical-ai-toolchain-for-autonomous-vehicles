"""The Results of AlpaSim runs: one run, the environment API and a batch on a scenario library."""

from __future__ import annotations

import hashlib
import json
import math
import re

from pipeline_cli.core import hints, prefixes, repo
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.ui.events import (
    AFTER_TILES,
    EVENTS_ABOUT,
    FAIL_WORDS,
    NO_MAP,
    NO_ROAD_USERS,
    _rollouts_status,
    after_of,
    after_word,
    cut_word,
    facts_of,
    rollout_cues,
    without_evidence,
)
from pipeline_cli.ui.common import (
    _REGION_PAT,
    as_profile,
    aws_profile,
    layout,
    run_of_uri,
    stages,
)
from pipeline_cli.ui.results_nurec import (
    EGO_WORDS,
    GUARDRAIL_WORDS,
    IMDS_OPEN,
    IMDS_WORDS,
    RENDERER_WORDS,
    TRAFFIC_WORDS,
    WORLD_MODEL_RUN_NOTE,
    _SCENE_ID,
    _driver_facts,
    driver_cell,
    driver_fact,
    _forward_cmd,
    _renderer_block,
    asset_swap,
    evidence_words,
    guard_stopped,
    world_model,
)
from pipeline_cli.ui.results_words import (
    AB,
    AL,
    RESULT_MAX,
    TAG_FIELD_SAY,
    VIDEO_LIST,
    _SHA_HEX,
    _VIDEO,
    _clean,
    _count,
    _finite,
    _fw_dict,
    _fw_link,
    _g4,
    _n,
    _run_id,
    _secs,
    _short,
    _tag_word,
    _unreadable_note,
    _words,
    fmt_s,
    odd_say,
)


# A world-model run on a scene from your drives: the runner records params renderer_scene_* (its own choices, never
# a launch key) and uploads this record
SCENE_RECORD = "renderer-scene.json"
# The world-model renderers' prompt files (D48). The deployed copy is the checkout's at its deploy
PROMPT_FILES = repo.ROOT / "scripts" / stages.WORLD_MODEL_PROMPT_DIR
SCENE_SOURCES = {"ncore": "the NCore sequence of the scene's NuRec run", "usdz": "the scene's own frames"}
SCENE_FIT_DOMAINS = {"image": "the scene camera's image", "frame": "the model's whole frame"}


def _wh(c) -> str | None:
    """'<w>x<h>' of a record's camera or of a [w, h] list."""
    wh = [c.get("resolution_w"), c.get("resolution_h")] if isinstance(c, dict) else c
    return f"{wh[0]}x{wh[1]}" if isinstance(wh, list) and len(wh) == 2 and all(map(_count, wh)) else None


def _cam_words(c) -> str | None:
    """A camera of the record as '<model> <w>x<h>'."""
    words = [_clean(c.get("model") or "", 40), _wh(c) or ""] if isinstance(c, dict) else []
    return " ".join(w for w in words if w) or None


def _own_scene_block(params: dict, rec, names: set) -> dict | None:
    """How the converter took a scene from your drives for the world model. None without renderer_scene_converter."""
    if not params.get("renderer_scene_converter"):
        return None
    read = isinstance(rec, dict) and not rec.get("_unreadable")
    sub = lambda x, k: x[k] if isinstance(x, dict) and isinstance(x.get(k), dict) else {}  # noqa: E731
    p = lambda k: _clean(params[k], 120) if params.get(k) not in (None, "") else None  # noqa: E731
    cam, ff, mp, proxy = (sub(rec if read else {}, k) for k in ("camera", "first_frame", "map", "proxy"))
    fit, model, scene, runtime = (sub(cam, k) for k in ("fit", "model", "scene_model", "runtime"))
    top = _float(params.get("renderer_scene_camera_fit_max_px"))
    limit = _float(params.get("renderer_scene_camera_fit_limit_px"))
    inv, scale = _finite(fit.get("inverse_max_model_px")), _finite(sub(cam, "letterbox").get("scale"))
    black, src = _count(cam.get("unmapped_px")), p("renderer_scene_map")
    lines = [_count(mp.get(k)) for k in ("road_boundaries", "lane_lines")]
    warnings = []
    if top is not None and limit is not None and top > limit:
        warnings.append(
            f"The FTheta camera that AlpaSim gives the driver differs from its frames by up to {top:.2f} px of the "
            f"scene camera, above {limit:g} px: a driver that rectifies with it (VaVAM) is off by that much"
        )
    if inv is not None and limit is not None and scale and inv > limit * scale:
        warnings.append(
            f"Our check of the backward polynomial that the server derives from the model's camera: off by up to "
            f"{inv:.2f} px of the model's frame, above {limit:g} px of the camera"
        )
    if black:
        warnings.append(f"{black} scene pixels have no model pixel: they are black in the driver's frames")
    if src == "none" or (src == "map.xodr" and lines == [0, 0]):
        warnings.append("No map lines: the model gets no road or lane conditioning (SCENE_MAP gives it a map)")
    fitted = {"1": True, "0": False}.get(str(params.get("renderer_scene_camera_fitted")))
    if fitted:
        bound = top is not None and limit is not None
        how = "Fitted" + (f": up to {top:.2f} px of the scene camera (limit {limit:g} px)" if bound else "")
    else:
        how = None if fitted is None else "Scaled: the scene camera is FTheta"
    # a degree below the most that the model's camera holds is a fallback
    deg, most = _count(fit.get("degree")), len(sub(model, "params").get("angle_to_pixeldist_poly") or []) - 1
    mean, rays, rise = _finite(fit.get("mean_px")), _count(fit.get("rays")), _finite(fit.get("rises_to_deg"))
    domain = SCENE_FIT_DOMAINS.get(fit.get("domain"))
    fit_words = [
        f"mean {mean:.2f} px" if mean is not None else "",
        (f"degree {deg}" + (f" (up to {most})" if most > 0 else "")) if deg is not None else "",
        f"on {rays} rays of {domain}" if rays and domain else "",
        f"rises to {rise:.1f}°" if rise is not None else "",
    ]
    if src == "none":
        mapped = "None: the model gets no road or lane conditioning"
    elif src and None not in lines:
        junctions, z = _count(mp.get("junction_roads")), _finite(mp.get("z_offset_m"))
        mapped = (
            f"{src}: {lines[0]} road boundaries, {lines[1]} lane lines"
            + (f", {junctions} junction roads left out" if junctions else "")
            + (f", lines moved {z:+.2f} m to the road" if z else "")
        )
    else:
        mapped = src
    size, got, first = _wh(scene), _wh(ff.get("source_size")), p("renderer_scene_first_frame_us")
    if first:
        first = (
            f"{first} µs (its exposure end)"
            + (f", from {SCENE_SOURCES[ff['source']]}" if ff.get("source") in SCENE_SOURCES else "")
            + (f"; recorded at {got}, resized to {size}" if got and size and got != size else "")
        )
    sha = str(params.get("renderer_scene_record") or "").removeprefix("sha256:")
    facts = [
        ["Converter", f"scripts/omnidreams_renderer/scene.py, version {p('renderer_scene_converter')}"],
        [
            "Scene camera",
            f"{p('renderer_scene_camera')} ({_cam_words(scene) or p('renderer_scene_camera_model')})"
            if p("renderer_scene_camera")
            else None,
        ],
        [
            "Driver's frames",
            "In the scene camera's own model and size: the guardrail proxy puts each frame of the model, after the "
            "face blur, back into that camera"
            if cam.get("frames") == "scene_model"
            else None,
        ],
        [
            "Camera of AlpaSim",
            f"{_cam_words(runtime)}: the FTheta camera that AlpaSim registers and announces to the driver"
            if _cam_words(runtime)
            else None,
        ],
        ["Camera of the model", f"{_cam_words(model)}: only the world model sees it" if _cam_words(model) else None],
        ["FTheta camera", how],
        ["Fit", ", ".join(x for x in fit_words if x) or None],
        [
            "Inverse check",
            f"{inv:.2f} px of the model's frame: our check of the server's backward polynomial"
            if inv is not None
            else None,
        ],
        ["Letterbox", p("renderer_scene_letterbox")],
        [
            "Black pixels",
            f"{black} scene pixels with no model pixel (black in the driver's frames)" if black is not None else None,
        ],
        ["First frame", first],
        ["Map", mapped],
        ["Scene scale", p("renderer_scene_scale")],
        ["Record", f"{SCENE_RECORD}, sha256 {_short(sha)}" if _SHA_HEX.fullmatch(sha) else None, {"copy": sha}],
        *(
            [f"Proxy {_clean(n, 40)}", f"sha256 {_short(v)}", {"copy": v}]
            for n, v in list(proxy.items())[:4]
            if isinstance(v, str) and _SHA_HEX.fullmatch(v)
        ),
    ]
    return {
        "title": "Scene from your drives",
        "status": {"kind": "caution", "word": "Warning"} if warnings else {"kind": "ok", "word": "Converted"},
        "facts": facts,
        "warnings": warnings,
        "notes": [_unreadable_note(SCENE_RECORD)] if rec is not None and not read else [],
        "files": [SCENE_RECORD] if SCENE_RECORD in names else [],
    }


# post_eval hooks only warn, so a failure is △ too
POST_EVAL_LAMP = {
    "scored": ("ok", "Scored"),
    "nothing_to_score": ("idle", "Nothing to score"),
    "skipped": ("idle", "Skipped"),
    "usage": ("caution", "Usage error"),
    "timeout": ("caution", "Timed out"),
    "failed": ("caution", "Failed"),
}
_HOOK = r"[a-z][a-z0-9_]{0,63}"  # names that driver_plugin.py checked


def metric_numbers(d) -> dict[str, float]:
    """Metric name → finite number. The driver container can write results-summary.json, so only names that match
    AL.METRIC_RE, without bools (the alpasim_batch._numbers rule)."""
    if not isinstance(d, dict):
        return {}
    return {
        k: float(v) for k, v in d.items() if isinstance(k, str) and AL.METRIC_RE.fullmatch(k) and _finite(v) is not None
    }


def alpasim_summary(doc, facts_doc=None) -> dict | None:
    """AlpaSim's results-summary.json → the run's means, counts and scene scores; errors as
    alpasim_batch.parse_summary counts them. None when unreadable."""
    if not isinstance(doc, dict) or doc.get("_unreadable"):
        return None
    mr, ro = doc.get("metrics_results"), doc.get("rollouts")
    first = metric_numbers(mr[0] if isinstance(mr, list) and mr else None)
    rows = ro if isinstance(ro, list) else []
    errors = sum(
        1
        for x in rows
        if not isinstance(x, dict) or not isinstance(x.get("metrics"), dict) or bool(x["metrics"].get("error"))
    )
    # a rollout without an error can still have failed the scene
    st = [x.get("status") for x in rows if isinstance(x, dict) and isinstance(x.get("status"), str)]
    reasons = [
        str(x["failure_reason"])
        for x in rows
        if isinstance(x, dict) and x.get("status") == "fail" and isinstance(x.get("failure_reason"), str)
    ]
    # Facts also without the scene score, so that a collision never reads as a run without events
    ok_rows = [x["metrics"] for x in rows if isinstance(x, dict) and isinstance(x.get("metrics"), dict)]
    events = {
        k: sum(1 for m in ok_rows if isinstance(m.get(k), (int, float)) and m[k] > 0)
        for k in ("collision_at_fault", "offroad")
        if any(isinstance(m.get(k), (int, float)) for m in ok_rows)
    }
    prog = [
        v
        for m in ok_rows
        if (
            v := _finite(
                m.get("progress_clipped_rel") if m.get("progress_clipped_rel") is not None else m.get("progress")
            )
        )
        is not None
    ]
    # Passed, but left the logged path: the miner counts them as failures (4 m off the path)
    cut = [
        AL.MC.scored_s(x["metrics"])
        for x in rows
        if isinstance(x, dict)
        and x.get("status") == "pass"
        and isinstance(x.get("metrics"), dict)
        and AL.MC.scoring_cut(x["metrics"])
    ]
    facts = facts_of(facts_doc)
    after = [
        {"events": a, "scored_s": AL.MC.scored_s(x["metrics"])}
        for x in rows
        if isinstance(x, dict) and isinstance(x.get("metrics"), dict) and not x["metrics"].get("error")
        if (a := after_of(x, facts))
    ]
    # The library gates' NO_ACTORS: every rollout without an error had no other road user in its scored window. A scene
    # can have tracks outside that window, so scene_tracks does not say it. A recorded collision wins
    seen = [AL.MC.actors_seen(m) for m in ok_rows if not m.get("error")]
    no_users = bool(seen) and all(a is False for a in seen) and not events.get("collision_at_fault")
    return {
        "gaps": [NO_ROAD_USERS] if no_users else [],  # the checks without evidence (events.without_evidence)
        "means": {k: (v, first.get(k + "_std")) for k, v in first.items() if not k.endswith("_std")},
        "rollouts": len(rows),
        "errors": errors,
        "scored": bool(st),
        "fails": st.count("fail"),
        "unscored": st.count("unscored"),
        "reasons": reasons,
        "events": events,
        "lowest_progress": min(prog) if prog else None,
        "cut": cut,
        "after": after,
    }


def prompt_files_sig() -> tuple:
    """The size and time of the prompt files, for the cache key of a world-model run's Results: an edit is compared
    again."""
    out = []
    for r in stages.WORLD_MODEL_RENDERERS:
        try:
            s = (PROMPT_FILES / f"{r}.txt").stat()
            out.append((r, s.st_size, s.st_mtime_ns))
        except OSError:
            out.append((r, None, None))
    return tuple(out)


def _prompt_fact(params: dict) -> list:
    """Where a world-model run's session prompt came from, and whether its file is this checkout's. renderer_prompt
    holds the source, not the text."""
    src, sha = params.get("renderer_prompt"), str(params.get("renderer_prompt_sha256") or "")
    src = src if isinstance(src, str) else ""
    files = {f"{stages.WORLD_MODEL_PROMPT_DIR}/{r}.txt": r for r in stages.WORLD_MODEL_RENDERERS}
    if src == "wiz_extra":
        return ["Renderer prompt", f"WIZ_EXTRA's {stages.WORLD_MODEL_PROMPT_KEY}, in place of the prompt file"]
    if src not in files or not _SHA_HEX.fullmatch(sha):
        return ["Renderer prompt", _clean(src, 120) or None]
    try:
        same = hashlib.sha256((PROMPT_FILES / f"{files[src]}.txt").read_bytes()).hexdigest() == sha
    except OSError:
        same = False
    where = "as in this checkout" if same else "not as in this checkout"
    return ["Renderer prompt", f"scripts/{src}, sha256 {_short(sha)}, {where}", {"copy": sha}]


def _rollouts_fact(s: dict | None) -> str | None:
    if s is None:
        return None
    return f"{s['rollouts']}, {s['errors']} with errors" if s["errors"] else str(s["rollouts"])


def _post_eval(params: dict, names: set[str]) -> dict | None:
    """The driver plugin's post_eval hooks (warn-only). Output only from listed aggregate/<name>.json."""
    hooks = [x for x in str(params.get("driver_plugin_post_eval") or "").split(",") if re.fullmatch(_HOOK, x)]
    hooks += sorted(
        {m.group(1) for k in params if (m := re.fullmatch(rf"post_eval\.({_HOOK})\.status", str(k)))} - set(hooks)
    )
    if not hooks:
        return None
    items = []
    for n in hooks[: RESULT_MAX["items"]]:
        st = str(params.get(f"post_eval.{n}.status") or "")
        kind, word = POST_EVAL_LAMP.get(st, ("idle", "Not run") if not st else ("unknown", st))
        items.append(
            {
                "name": n,
                "status": {"kind": kind, "word": word},
                "cells": [
                    str(params.get(f"post_eval.{n}.exit_code") or ""),
                    _secs(params.get(f"post_eval.{n}.duration_s")),
                ],
                "files": [f"aggregate/{n}.json"] if f"aggregate/{n}.json" in names else [],
            }
        )
    warnings = []
    if str(params.get("driver_plugin_post_eval_ready")) == "false":
        warnings.append("The post_eval sandbox check failed after the plugin image build: the hooks were skipped")
    return {
        "title": "Driver plugin hooks (post_eval)",
        "columns": ["Hook", "Exit code", "Duration"],
        "items": items,
        "warnings": warnings,
        "about": [
            "Hooks run after AlpaSim's eval and only warn: they never change the run's result. Their output "
            "(aggregate/<hook>.json) is written by the plugin's code"
        ],
    }


def _openscenario(rep, doc: dict, names: set[str], map_shown: bool = False) -> dict | None:
    """openscenario/report.json. map_shown: the map check's warnings show in prepare.json's section, not here."""
    if rep is None:
        return None
    files = [
        f for f in ("openscenario/input.xosc", "openscenario/resolved.xosc", "openscenario/esmini.log") if f in names
    ]
    if not isinstance(rep, dict) or rep.get("_unreadable"):
        return {
            "title": "OpenSCENARIO",
            "status": {"kind": "unknown", "word": "Not readable"},
            "files": files,
            "notes": [_unreadable_note("openscenario/report.json")],
        }
    lst = lambda d, k: d.get(k) if isinstance(d.get(k), list) else []  # noqa: E731
    inp = next((e for e in lst(doc, "inputs") if isinstance(e, dict) and e.get("name") == "openscenario"), {})
    uri, sha = inp.get("uri"), inp.get("sha256")
    num = lambda k: _finite(rep.get(k))  # noqa: E731
    facts = [
        [
            "Scenario file",
            (str(uri).rsplit("/", 1)[-1] + (f", sha256 {_short(sha)}" if _short(sha) else ""))
            if isinstance(uri, str)
            else None,
            {"copy": sha},
        ],
        [
            "Rollout start (t0)",
            f"{num('start_us') / 1e6:g} s after the first rig pose" if num("start_us") is not None else None,
        ],
        ["Length (T)", f"{num('T_s'):g} s" if num("T_s") is not None else None],
        ["Control steps", str(int(num("n_sim_steps"))) if num("n_sim_steps") is not None else None],
        [
            "esmini",
            f"commit {_short(rep.get('esmini_ref'))}" if _short(rep.get("esmini_ref")) else None,
            {"copy": rep.get("esmini_ref")},
        ],
    ]
    events = rep.get("events") if isinstance(rep.get("events"), dict) else {}
    facts += [
        [f"Event {k}", f"starts at {_finite(t):.2f} s"] for k, t in list(events.items())[:20] if _finite(t) is not None
    ]
    items = []
    for t in lst(rep, "tracks"):
        if not isinstance(t, dict):
            continue
        dims = [_finite(x) for x in t.get("dims")] if isinstance(t.get("dims"), list) else []
        span = [_finite(x) for x in t.get("recorded_span_us")] if isinstance(t.get("recorded_span_us"), list) else []
        far = _finite(t.get("max_distance_from_recorded_path_m"))
        items.append(
            {
                "name": str(t.get("entity") or ""),
                "cells": [
                    str(t.get("track") if t.get("track") is not None else ""),
                    str(t.get("label") or ""),
                    " × ".join(f"{d:.1f}" for d in dims) if len(dims) == 3 and None not in dims else "",
                    f"{(span[1] - span[0]) / 1e6:.1f} s" if len(span) == 2 and None not in span else "",
                    f"{far:.2f} m" if far is not None else "",
                ],
            }
        )
    mc = rep.get("map_check") if isinstance(rep.get("map_check"), dict) else {}
    warnings = [w for w in lst(rep, "warnings") if isinstance(w, str)]
    # the same as prepare.json's
    warnings += (
        []
        if map_shown
        else [f"Map check {w[0]}: {w[1]}" for w in lst(mc, "warnings") if isinstance(w, list) and len(w) == 2]
    )
    dry = rep.get("dry_run") is True
    status = (
        {"kind": "unknown", "word": "No tracks"}
        if not items
        else {"kind": "caution", "word": "Dry run"}
        if dry
        else {"kind": "caution", "word": f"{len(warnings)} warning{'s' if len(warnings) != 1 else ''}"}
        if warnings
        else {"kind": "ok", "word": "Applied"}
    )
    notes = (
        [
            "A dry run: esmini's output passed its checks, but the scene's tracks were not rewritten (the run stopped "
            "before the rewrite)"
        ]
        if dry
        else []
    )
    return {
        "title": "OpenSCENARIO",
        "status": status,
        "facts": facts,
        "files": files,
        "columns": ["Entity", "Track", "Label", "Size (m)", "Recorded span", "Furthest from its recorded path"],
        "items": items,
        "warnings": warnings,
        "notes": notes,
    }


# The map check in openscenario/prepare.json. Tests compare these patterns with map_check.py's summary lines
MAP_CHECKS = (("ROUTE_SNAP", "The route at every step"), ("LANE_UNION", "The ego box against the lanes"))
_ROUTE_SNAP_LINE = re.compile(r"route snap: none over (\d+) pose\(s\)")
_LANE_UNION_LINE = re.compile(
    r"ego box inside the lanes within OFFROAD_LANE_RADIUS_M [0-9.]+ m: (?:(\d+) of (\d+) scored "
    r"pose\(s\)|not checked \(([^)]{1,200})|(no pose))"
)
_LANE_UNION_AT = re.compile(r"at (\d+) of (\d+) scored pose\(s\)")
_ROUTE_SNAP_AT = re.compile(r"at pose (\d+) \(t=(\d+) us\b.*\((\d+) pose\(s\) in all\)$")
# Summary lines that become facts: heading → name on the page
MAP_LINE_FACTS = {
    "map": "Map",
    "poses": "Poses",
    "lanes along the route": "Lanes along the route",
    "route past the last pose": "Route past the last pose",
}


def _split(text: str, n: int, seps: tuple[str, ...]) -> list[str]:
    if len(text) <= n or not seps:
        return [text]
    parts = text.split(seps[0])
    parts = [x + seps[0].rstrip() for x in parts[:-1]] + parts[-1:]
    out: list[str] = []
    for part in parts:
        if out and len(out[-1]) + 1 + len(part) <= n:
            out[-1] += " " + part
        else:
            out.append(part)
    return [q for piece in out for q in _split(piece, n, seps[1:])]


def _pieces(text: str, n: int = 400) -> list[str]:
    """A long text as lines of up to n characters, because the page cuts a note there. Continued lines join with "…":
    the page starts a note with a capital and ends it with a period."""
    out = _split(text, n - 4, ("; ", ": ", ", "))
    return [("… " if i else "") + x + (" …" if i < len(out) - 1 else "") for i, x in enumerate(out)]


_SCENE_USDZ = re.compile(r"s3://([^/]+)/runs/([A-Za-z0-9._/-]{1,900}\.usdz)")


def _map_check_cmd(doc: dict, ctx: dict) -> str | None:
    """After a failed map check: `map check` of the edited map on the desktop, offline and not billed. Built only
    from run.json's scene_usdz and an integer start_offset_us."""
    gpu = next((b for b, w in (ctx.get("buckets") or {}).items() if w == "gpu"), None)
    ins = doc.get("inputs") if isinstance(doc.get("inputs"), list) else []
    uri = next((e.get("uri") for e in ins if isinstance(e, dict) and e.get("name") == "scene_usdz"), None)
    m = _SCENE_USDZ.fullmatch(uri) if isinstance(uri, str) else None
    if not (gpu and m and m.group(1) == gpu and ".." not in m.group(2)):
        return None
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    off = str(params.get("start_offset_us") or "")
    return hints.cmd(
        "map check",
        scene_usdz=f"/mnt/runs/{m.group(2)}",
        scene_map="<edited-map.xodr>",
        start_offset_us=off if re.fullmatch(r"[0-9]{1,12}", off) else None,
    )


def _map_check_block(prep, doc: dict | None = None, ctx: dict | None = None) -> dict | None:
    """openscenario/prepare.json map_check: a row per rule, ROUTE_SNAP and LANE_UNION always, the rest when failed or
    warned. A failed rule adds the map check to run on the fixed map."""
    if prep is None:
        return None
    if not isinstance(prep, dict) or prep.get("_unreadable"):
        return {
            "title": "Map check",
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [_unreadable_note("openscenario/prepare.json")],
        }
    mc = prep.get("map_check")
    if not isinstance(mc, dict):
        return None
    pairs = lambda k: [
        (r, t)
        for r, t in (
            x
            for x in (mc.get(k) if isinstance(mc.get(k), list) else [])  # noqa: E731
            if isinstance(x, list) and len(x) == 2
        )
        if isinstance(r, str) and isinstance(t, str)
    ]
    fails, warns = pairs("fails"), pairs("warnings")
    lines = [x for x in mc.get("lines") or [] if isinstance(x, str)] if isinstance(mc.get("lines"), list) else []
    failed, warned = {r for r, _ in fails}, {r for r, _ in warns}
    snap = next((m for x in lines if (m := _ROUTE_SNAP_LINE.match(x))), None)
    union = next((m for x in lines if (m := _LANE_UNION_LINE.match(x))), None)
    at = next((m for r, t in warns if r == "LANE_UNION" and (m := _LANE_UNION_AT.search(t))), None)
    jump = next((m for r, t in fails if r == "ROUTE_SNAP" and (m := _ROUTE_SNAP_AT.match(t))), None)
    rows = {
        "ROUTE_SNAP": (
            {"kind": "negative", "word": "Does not pass"},
            f"From pose {jump.group(1)} (t={int(jump.group(2)) / 1e6:g} s), {_n(int(jump.group(3)), 'pose')} in all"
            if jump
            else "",
        )
        if "ROUTE_SNAP" in failed
        else ({"kind": "ok", "word": "Passed"}, f"No jump ahead over {_n(int(snap.group(1)), 'pose')}")
        if snap
        else ({"kind": "idle", "word": "Not run"}, "The replay stopped at an earlier rule"),
        "LANE_UNION": (
            {"kind": "caution", "word": "Leaves the lanes"},
            f"Outside at {at.group(1)} of {at.group(2)} scored poses" if at else "",
        )
        if "LANE_UNION" in warned
        else ({"kind": "ok", "word": "Passed"}, f"Inside at all {_n(int(union.group(2)), 'scored pose')}")
        if union and union.group(1)
        else ({"kind": "idle", "word": "Not checked"}, union.group(3) or "No pose after the force-GT window")
        if union
        else ({"kind": "idle", "word": "Not run"}, "It runs after the route passed"),
    }
    items = [
        {"name": f"{what} ({rule})", "status": rows[rule][0], "cells": [rows[rule][1]]} for rule, what in MAP_CHECKS
    ]
    items += [
        {
            "name": r,
            "status": {"kind": "negative", "word": "Does not pass"}
            if r in failed
            else {"kind": "caution", "word": "Warning"},
            "cells": [""],
        }
        for r in dict.fromkeys([*(r for r, _ in fails), *(r for r, _ in warns)])
        if r not in dict(MAP_CHECKS)
    ]
    facts = []
    for x in lines:
        head, _, rest = x.partition(": ")
        if head in MAP_LINE_FACTS and rest:
            facts.append([MAP_LINE_FACTS[head], rest])
    status = (
        {"kind": "negative", "word": "Does not pass " + ", ".join(dict.fromkeys(r for r, _ in fails))}
        if fails
        else {"kind": "caution", "word": _n(len(warns), "warning")}
        if warns
        else {"kind": "ok", "word": "Passed"}
    )
    refused = (
        [r for r in (x[0] for x in prep.get("fails") or [] if isinstance(x, list) and x) if isinstance(r, str)]
        if prep.get("status") == "refused" and isinstance(prep.get("fails"), list)
        else []
    )
    notes = [p for r, t in fails for p in _pieces(f"{r}: {t}")]
    if refused:
        notes.append(
            f"OpenSCENARIO's prepare refused the scene ({', '.join(dict.fromkeys(refused))}): the run stopped "
            "before esmini; openscenario/prepare.json has each reason"
        )
    cmd = _map_check_cmd(doc or {}, ctx or {}) if fails else None
    if cmd:
        notes.append("Check an edited map on the workbench before the next run: offline, not billed")
    return {
        "title": "Map check",
        "status": status,
        "facts": facts,
        "columns": ["Check", "Result"],
        "items": items,
        "notes": notes,
        "warnings": [p for r, t in warns for p in _pieces(f"{r}: {t}")],
        **({"commands": [cmd]} if cmd else {}),
        "about": [
            "scripts/map_check.py on the scene's map.xodr, as AlpaSim reads it at the pin: the route at every "
            "step (ROUTE_SNAP fails where the route comes back near the ego, so AlpaSim's projection could "
            "jump ahead) and the recorded ego box against the lanes within 6 m (LANE_UNION warns where "
            f"AlpaSim's off-road scorer would see it leave them). {hints.cmd('map check')} on the workbench runs "
            "the same check (docs/nurec-alpasim-extras.md §8)"
        ],
    }


# The scores that answer "did it drive well", first in the metrics table and the run list's line
ALPASIM_KEY = ("collision_at_fault", "offroad", "wrong_lane", "progress", "min_distance_to_obstacle_m")
ALPASIM_FIGURES = ("metrics_plot.png", "aggregate/metrics_results.png")


def _drive_stats(doc: dict, s: dict, status: dict, params: dict) -> dict:
    """The Driving result's tiles. Only at-fault collisions, off-road and corridor exits have a rule (0 allowed).
    Without a map, off-road and wrong lane are not scored; without another road user, collisions are not. Without the
    scene score: no pass or fail."""
    rows = [x for x in (doc.get("rollouts") or []) if isinstance(x, dict) and isinstance(x.get("metrics"), dict)]
    n = s["rollouts"]
    no_map, no_users = str(params.get("scene_has_map")) == "0", NO_ROAD_USERS in s["gaps"]
    # the verdict already says Not scored for such a run
    scored = bool(s.get("scored")) and (s.get("unscored") or 0) < n
    # no tile invents a limit that the scene score does not have
    no_limit = None if n <= 1 else f"Mean of {n}"
    ungated = "No limit: AlpaSim's scene score sets none for this number"

    def events(k: str) -> int | None:
        vals = [x["metrics"].get(k) for x in rows if isinstance(x["metrics"].get(k), (int, float))]
        return sum(1 for v in vals if v > 0) if vals else None

    def mean(k: str) -> float | None:
        v = (s["means"].get(k) or (None,))[0]
        return v if isinstance(v, (int, float)) and math.isfinite(v) else None

    # the video shows the event only after AlpaSim stopped scoring
    late = {k: sum(1 for a in s.get("after") or [] if k in a["events"]) for k in AFTER_TILES}
    after = lambda k: f"{late[k]} of {n} after scoring stopped · not counted"  # noqa: E731
    # when the head says No scene score, no tile says it again
    head_says = "no scene score" in str((status or {}).get("word") or "").lower()
    tiles = []
    fails = (
        ("collision_at_fault", "At-fault collisions"),
        ("offroad", "Off-road"),
        ("left_corridor_laterally", "Left the corridor"),
    )
    for k, label in fails:
        e = events(k)
        if k == "left_corridor_laterally" and e is None:
            continue  # no rollout records it: no tile
        if k == "offroad" and no_map:
            tiles.append(
                {"key": k, "label": label, "value": "–", "unit": "", "mark": "idle", "rule": "Not scored: no map"}
            )
        elif k == "collision_at_fault" and no_users and not e:
            # nobody was there to hit: 0 is no evidence, as in the library gates (NO_ACTORS)
            tiles.append(
                {
                    "key": k,
                    "label": label,
                    "value": "–",
                    "unit": "",
                    "mark": "caution" if late.get(k) else "idle",
                    "rule": after(k) if late.get(k) else "Not scored: no road users",
                }
            )
        elif e is None:
            tiles.append(
                {"key": k, "label": label, "value": "–", "unit": "", "mark": "unknown", "rule": "Not recorded"}
            )
        elif not scored:
            # Not scored, but an event still takes the caution mark: the mark is the event's
            tiles.append(
                {
                    "key": k,
                    "label": label,
                    "value": str(e),
                    "unit": f"of {n}",
                    "mark": "caution" if e or late.get(k) else None,
                    # The scene is not scored, not this metric. An event after scoring stopped keeps its words: a
                    # head that leads with a counted event does not name it
                    "rule": after(k) if not e and late.get(k) else None if head_says else "No scene score",
                }
            )
        else:
            ok = e == 0
            # Events after a cut off the logged path are not counted, so a pass takes the caution mark
            part = len(s.get("cut") or []) if ok else 0
            tiles.append(
                {
                    "key": k,
                    "label": label,
                    "value": str(e),
                    "unit": f"of {n}",
                    "mark": "caution" if part or (ok and late.get(k)) else "ok" if ok else "negative",
                    # an event after the cut does not hide the part-scored rollouts
                    "rule": after(k)
                    if ok and late.get(k)
                    else f"0 allowed · {part} of {n} rollouts scored only in part"
                    if part
                    else "0 allowed"
                    if ok
                    else "Over the limit: 0 allowed",
                }
            )
    e = events("wrong_lane")
    tiles.append(
        {
            "key": "wrong_lane",
            "label": "Wrong lane",
            "value": "–" if no_map or e is None else str(e),
            "unit": "" if no_map or e is None else f"of {n}",
            "mark": "caution" if late["wrong_lane"] and not no_map and e is not None else None,
            "rule": "Not scored: no map"
            if no_map
            else after("wrong_lane")
            if late["wrong_lane"] and e is not None
            else None,
        }
    )
    p = mean("progress_clipped_rel")
    p = mean("progress") if p is None else p
    pc = lambda v: None if v is None else max(0.0, min(1.0, v)) * 100  # noqa: E731
    # The worst rollout first: a stalled rollout does not hide behind a good mean
    lo, pct = pc(s.get("lowest_progress")), pc(p)
    head = lo if lo is not None and n > 1 else pct
    tiles.append(
        {
            "key": "progress",
            "label": "Route progress",
            "title": ungated,
            "value": "–" if head is None else f"{head:.0f}",
            "unit": "" if head is None else "%",
            "mark": None,
            "rule": "Not recorded"
            if head is None
            else (
                f"Lowest of {n} rollouts" + (f" · mean {pct:.0f} %" if pct is not None else "")
                if lo is not None and n > 1
                else no_limit
            ),
        }
    )
    # A safety minimum: the closest of all rollouts, else the mean
    worst = [v for x in rows if _finite(v := x["metrics"].get("min_distance_to_obstacle_m")) is not None]
    d = min(worst) if worst else mean("min_distance_to_obstacle_m")
    m = mean("min_distance_to_obstacle_m")
    say = (
        f"Closest of {len(worst)} rollout{'s' if len(worst) != 1 else ''}"
        + (f" · mean {m:.1f} m" if m is not None else "")
        if worst and n > 1
        else no_limit
    )
    tiles.append(
        {
            "key": "min_distance_to_obstacle_m",
            "label": "Closest road user",
            "title": ungated,
            "value": "–" if d is None else f"{d:.1f}",
            "unit": "" if d is None else "m",
            "mark": None,
            "rule": say
            if d is not None
            else "No road users"
            if no_users
            else "None in range"
            if any("min_distance_to_obstacle_m" in x["metrics"] for x in rows)
            else "Not recorded",
        }
    )
    # the head counts the part-scored rollouts, so its clean counts never read as a full pass
    part = len(s.get("cut") or []) if scored else 0
    return {"n": n, "scored": scored, "verdict": status, "tiles": tiles, **({"part": part} if part else {})}


def line_alpasim(doc, facts_doc=None) -> dict | None:
    """The run list's Result of an AlpaSim run: its rollout state, at-fault collisions and route progress."""
    s = alpasim_summary(doc, facts_doc)
    if s is None:
        return None
    # In the run page's words, not the raw means
    st, n, ev = _rollouts_status(s), s["rollouts"], s.get("events") or {}
    said = []
    if NO_ROAD_USERS in s["gaps"]:
        if NO_ROAD_USERS not in st["word"]:
            said.append(NO_ROAD_USERS)
    elif "collision_at_fault" in ev and "collided" not in st["word"].lower():
        said.append(f"{ev['collision_at_fault']} of {n} collided at fault")
    lo = s.get("lowest_progress")
    if lo is None and (v := (s["means"].get("progress") or (None,))[0]) is not None:
        lo = v
    if lo is not None:
        pct = max(0.0, min(1.0, lo)) * 100
        said.append(f"{'lowest ' if n > 1 else ''}route progress {pct:.0f} %")
    return {**st, "text": " · ".join(said)}


def line_alpasim_params(line: dict, params: dict) -> dict:
    """line_alpasim with what only run.json says: a scene without a map, as on the run page."""
    return without_evidence(line, NO_MAP) if str(params.get("scene_has_map")) == "0" else line


def line_alpasim_world(doc, facts_doc=None) -> dict | None:
    """line_alpasim of a world-model run, labelled: its scores are not NuRec's."""
    line = line_alpasim(doc, facts_doc)
    return {**line, "text": " · ".join(x for x in ("world model", line["text"]) if x)} if line else None


def _metric_hint(name: str) -> str | None:
    """What an AlpaSim metric means and which way is better, None when the direction is not known."""
    hint = lib_bench.metric_words("library", name)["hint"]
    return None if hint.endswith("the direction is not known.") else _clean(hint, 300)


# AL.EVENT_NOTE in the words of the check table's columns
EVENT_SAY = (
    "Event metrics cover each rollout only up to its first off-road or collision and up to "
    f"{AL.MAX_DIST_TO_GT_M:g} m off the logged path: Evaluated says how much of 20 s a check covers and how many "
    "rollouts were cut. A missing metric is never a pass."
)


# A library check's statistic in its Limit column
CHECK_STATS = {"upper95": "upper 95 %"}
# A harness gate's paired statistics (scripts/flywheel/pairs.py) in words
GATE_STATS = {
    "mean_delta": (
        "Mean change",
        "The mean of the paired changes, signed so that more is better for the candidate, with its 95 % interval: it "
        "passes when the lower bound is minus max_drop or more.",
    ),
    "new_events": (
        "New events",
        "The scenario and driver groups with no event in the baseline and an event in the candidate: it passes at "
        "max_drop or fewer (0 by default: no new event).",
    ),
    "rate_delta": (
        "Rate change",
        "The candidate's event rate minus the baseline's over the pairs, with its one-sided 95 % upper bound: it "
        "passes when the bound is max_drop or less.",
    ),
}


def _stat_term(key):
    """A gate's statistic as a term cell, else its key."""
    k = key if isinstance(key, str) else ""
    return {"text": GATE_STATS[k][0], "title": f"{k}: {GATE_STATS[k][1]}"} if k in GATE_STATS else _clean(k, 40)


# The triggers that mining adds to the AlpaSim metrics, in words
MINE_WORDS = {
    lib_flywheel.MINING.FAILED: "Failed rollout",
    lib_flywheel.MINING.FELL_BEHIND: "Fell behind the logged drive",
    lib_flywheel.MINING.REAR_ONLY: "Rear contact only",
    lib_flywheel.MINING.NO_MOTION: "Did not move",
    lib_flywheel.MINING.LEFT_PATH: "Left the logged path",
}


def _metric_label(key) -> str:
    """An AlpaSim metric or a mining trigger in words, else its key."""
    k = _clean(key or "", 80) if isinstance(key, str) else ""
    if k in MINE_WORDS:
        return MINE_WORDS[k]
    return _clean(lib_bench.metric_words("library", k)["label"], 60) if k else ""


def _metric_term(key) -> dict | str:
    """A table cell of an AlpaSim metric: its words, with its key and meaning as the hover text, else its key."""
    k = _clean(key or "", 80) if isinstance(key, str) else ""
    if not k or _metric_label(k) == k:
        return k
    hint = _metric_hint(k)
    return {"text": _metric_label(k), "title": f"{k}: {hint}" if hint and not hint.startswith(f"{k}:") else hint or k}


# A plugin run ran plugin code next to its metrics
RUN_GRADED_NOTE = "Graded by plugin: the plugin's code ran next to this run's metrics and could change them"


def _measures(params: dict, facts_doc, ended: bool) -> dict:
    """{facts, warnings, notes} of what a library batch reads from an AlpaSim launch. A time_aggregation that does not
    read or match the metric contract makes its checks ERROR. ended: the run has its summary and is not running."""
    plugin = params.get("graded_by") == AL.PLUGIN_GRADED
    facts, warnings = [], []
    agg, errs = params.get("time_aggregation"), AL.contract_errors(params)
    v = AL.CONTRACT["version"]
    if errs is not None:  # time_aggregation is a string
        bad = agg.strip() == AL.MC.UNREADABLE
        state = "unreadable" if bad else f"{len(errs)} mismatch{'' if len(errs) == 1 else 'es'}" if errs else "matches"
        facts += [["Metric contract", f"v{v}: {state}"], ["Time aggregation", None if bad else agg]]
        if bad:
            who, why = (
                ("the measure sandbox", "WARNING: plugin measures: lines say")
                if plugin
                else ("the runner", "WARNING says")
            )
            warnings.append(
                f"time_aggregation is unreadable: {who} could not read the time aggregations of AlpaSim's metrics, so "
                f"a library batch's checks of this launch are ERROR (the log's {why} why)"
            )
        else:
            warnings += [f"{m}: a library batch's checks of this launch are ERROR" for m in errs[:3]]
    elif plugin and ended:
        facts.append(
            [
                "Metric contract",
                "Not checked: no time_aggregation in run.json (the measures had no time before the billing guard)",
            ]
        )
    if isinstance(facts_doc, dict) and not facts_doc.get("_unreadable"):
        rows = AL.RF.check(facts_doc)
        timed, kin = sum(1 for e in rows.values() if e.get("events")), len(AL.RF.own_measures(facts_doc))
        facts.append(["Rollout facts", f"{_n(len(rows), 'rollout')}: {timed} with event times, {kin} with kinematics"])
    elif facts_doc is not None:
        facts.append(["Rollout facts", "rollout-facts.json does not read (not JSON, or larger than the read limit)"])
    elif plugin and ended:
        facts.append(
            ["Rollout facts", "None: the measure sandbox wrote none (the log's WARNING: plugin measures: lines)"]
        )
    return {"facts": facts, "warnings": warnings, "notes": [RUN_GRADED_NOTE] if plugin else []}


def _rollout_cues(facts_doc, names) -> dict:
    """The Events under each rollout video. The NuRec pass's videos have none: the facts are the main pass's."""
    if not isinstance(facts_doc, dict) or facts_doc.get("_unreadable"):
        return {}
    return rollout_cues(
        facts_doc, sorted(n for n in names if (m := _VIDEO.fullmatch(n)) and not m.group(1)), _metric_label
    )


def _rollouts_block(doc, params: dict | None = None, names=(), facts_doc=None) -> dict | None:
    """The rollout review: a row per rollout, the worst first, with the tiles' columns. None for one rollout: its
    tiles say it."""
    rows = [x for x in (doc or {}).get("rollouts") or [] if isinstance(x, dict)] if isinstance(doc, dict) else []
    keys = (
        "collision_at_fault",
        "offroad",
        "left_corridor_laterally",
        "wrong_lane",
        "progress",
        "progress_clipped_rel",
        "min_distance_to_obstacle_m",
    )
    said = any(
        isinstance(x.get("status"), str)
        or (isinstance(x.get("metrics"), dict) and any(k in x["metrics"] for k in keys))
        for x in rows
    )
    no_map = str((params or {}).get("scene_has_map")) == "0"
    if len(rows) < 2 or not said:  # nothing to review but dashes
        return None
    facts = facts_of(facts_doc)

    def num(x, k):
        m = x.get("metrics") if isinstance(x.get("metrics"), dict) else {}
        return _finite(m.get(k))

    def lamp(x) -> dict:
        m = x.get("metrics") if isinstance(x.get("metrics"), dict) else {}
        if not isinstance(x.get("metrics"), dict) or m.get("error"):
            return {"kind": "failed", "word": "Error"}
        # it ran to its end and broke a scene-score rule: a negative verdict, not a failure
        if x.get("status") == "fail":
            why = x.get("failure_reason")
            return {
                "kind": "negative",
                "word": f"Did not pass: {FAIL_WORDS.get(why, str(why).replace('_', ' '))}" if why else "Did not pass",
            }
        if x.get("status") == "pass" and (
            late := after_word([{"events": after_of(x, facts), "scored_s": AL.MC.scored_s(m)}], 1)
        ):
            return {"kind": "caution", "word": late}
        if x.get("status") == "pass" and AL.MC.scoring_cut(m):
            return {"kind": "caution", "word": cut_word([AL.MC.scored_s(m)])}
        if x.get("status") == "pass":
            # AlpaSim's word, without the green mark when a rule had no evidence
            return {"kind": "idle" if no_map or AL.MC.actors_seen(m) is False else "ok", "word": "Passed"}
        return {"kind": "idle", "word": "Not scored"}

    def bad(x) -> tuple:
        k = lamp(x)["kind"]
        p = num(x, "progress_clipped_rel")
        p = num(x, "progress") if p is None else p
        return (
            k not in ("failed", "negative"),
            -(num(x, "collision_at_fault") or 0),
            -(num(x, "offroad") or 0),
            k != "caution",
            p if p is not None else 2,
        )

    # An event is the rollout's result: negative. One after scoring stopped is Not counted
    late_cell = {"kind": "caution", "word": "Not counted"}

    def event(v, said: str, late=False):
        if v is None:
            return "–"
        return {"kind": "negative", "word": said} if v > 0 else late_cell if late else "No"

    vids = sorted(n for n in names if (m := _VIDEO.fullmatch(n)) and not m.group(1))
    # no rollout records a corridor exit: no column, as no tile
    corridor = any(num(x, "left_corridor_laterally") is not None for x in rows)

    def video(rid: str) -> list[dict]:
        # named as what it is, not by its file name
        return (
            [{"name": next(n for n in vids if f"/{rid}/" in f"/{n}"), "label": "the video"}]
            if rid and any(f"/{rid}/" in f"/{n}" for n in vids)
            else []
        )

    def item(x) -> dict:
        p = num(x, "progress_clipped_rel")
        p = num(x, "progress") if p is None else p
        d = num(x, "min_distance_to_obstacle_m")
        lane = num(x, "wrong_lane")
        rid, scene = _clean(x.get("rollout_id") or "", 40), _clean(x.get("scene_key") or "", 80)
        a = after_of(x, facts)
        return {
            "name": rid or "rollout",
            "note": scene or None,
            "status": lamp(x),
            "cells": [
                "Not scored"
                if AL.MC.actors_seen(x.get("metrics")) is False
                and not num(x, "collision_at_fault")
                and "collision_at_fault" not in a
                else event(num(x, "collision_at_fault"), "Collided", "collision_at_fault" in a),
                "Not scored" if no_map else event(num(x, "offroad"), "Left the road", "offroad" in a),
                *([event(num(x, "left_corridor_laterally"), "Off the logged path")] if corridor else []),
                "Not scored"
                if no_map
                else "–"
                if lane is None
                else "Yes"
                if lane > 0
                else late_cell
                if "wrong_lane" in a
                else "No",
                "–" if p is None else f"{max(0.0, min(1.0, p)) * 100:.0f} %",
                "–" if d is None else f"{d:.1f} m",
            ],
            "files": video(rid),
        }

    items = [item(x) for x in sorted(rows, key=bad)]
    # a row without a video beside rows with one says why in About
    gone = any(it["files"] for it in items) and not all(it["files"] for it in items)
    # the run's Outcome already says Not scored
    unscored = all(it["status"] == {"kind": "idle", "word": "Not scored"} for it in items)
    for it in items:
        if gone and not it["files"]:
            it["no_files"] = "No video"
        if unscored:
            del it["status"]
    return {
        "title": "Rollouts",
        **({} if unscored else {"status_title": "Scene score"}),
        "columns": [
            "Rollout",
            "At-fault collision",
            "Off-road",
            *(["Left the corridor"] if corridor else []),
            "Wrong lane",
            "Route progress",
            "Closest road user",
        ],
        "items": items,
        "about": [
            "Each rollout, the worst first: an error or a scene score that did not pass, then at-fault collisions, off-road, "
            "a rollout scored only up to the cut off the logged path, and the least route progress",
            *(["No Scene score column: AlpaSim scored no rollout of this run"] if unscored else []),
            *(
                ["Not counted: the video shows the event after AlpaSim stopped scoring the rollout"]
                if any(c == late_cell for it in items for c in it["cells"])
                else []
            ),
            *(
                [
                    "No video: AlpaSim rendered none for the rollout, or a WARNING line of the run's log says why it "
                    "was not uploaded"
                ]
                if gone
                else []
            ),
        ],
        "open": True,
    }


def read_alpasim(docs: dict, ctx: dict) -> dict:
    """`launch alpasim`: counts, means (RENDERER=recorded beside the NuRec pass), videos, the setup, OpenSCENARIO,
    post_eval hooks and the measures that a library batch reads."""
    doc = ctx.get("doc") or {}
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    names = ctx.get("names") or set()
    main_doc, nurec_doc = docs.get("aggregate/results-summary.json"), docs.get("nurec/aggregate/results-summary.json")
    # rollout-facts.json is the main pass's
    main = alpasim_summary(main_doc, docs.get("rollout-facts.json"))
    if main and str(params.get("scene_has_map")) == "0":
        main["gaps"].append(NO_MAP)
    recorded = params.get("renderer") == "recorded" or nurec_doc is not None
    nurec = alpasim_summary(nurec_doc) if recorded else None
    notes, warnings = [], []
    if main_doc is None:  # Files lists what the folder holds
        status = {"kind": "unknown", "word": "No scores recorded"}
    else:
        status = _rollouts_status(main)
        if main is None:
            notes.append(_unreadable_note("aggregate/results-summary.json"))
        if recorded and status["kind"] in ("ok", "idle"):
            # without a NuRec pass to compare, only one side of the numbers is there
            if nurec_doc is None or nurec is None:
                status = {"kind": "caution", "word": "No readable NuRec pass"}
            elif [_rollouts_status({**s, "gaps": []})["kind"] for s in (main, nurec)] == ["ok", "idle"]:
                # one side has no verdict (a pass with a check without evidence has one)
                status = {"kind": "caution", "word": "The NuRec pass is not scored"}
            elif _rollouts_status(nurec)["kind"] not in ("ok", "idle"):
                # an error did not complete; a broken scene-score rule did not pass
                status = {
                    "kind": "caution",
                    "word": "The NuRec pass has failed rollouts"
                    if nurec.get("errors")
                    else "The NuRec pass has rollouts that did not pass"
                    if nurec.get("fails")
                    else "The NuRec pass needs a look",
                }
        if recorded and nurec_doc is not None and nurec is None:
            notes.append(_unreadable_note("nurec/aggregate/results-summary.json"))
    word = lambda table, k: table.get(str(params.get(k)), params.get(k)) if params.get(k) else None  # noqa: E731
    swapped, unswapped = asset_swap(params, doc)
    if unswapped:
        notes.append(unswapped)
    facts = [
        ["Rollouts, recorded pass" if recorded else "Rollouts", _rollouts_fact(main)],
        ["Rollouts, NuRec pass", _rollouts_fact(nurec) if recorded else None],
        *_driver_facts(params, doc),
        ["Requirement", params.get("requirement")],
        ["Traffic", word(TRAFFIC_WORDS, "traffic")],
        ["Renderer", word(RENDERER_WORDS, "renderer")],
        *swapped,
        ["Ego", word(EGO_WORDS, "ego")],
        ["Container IMDS", word(IMDS_WORDS, "container_imds")],
        ["Renderer pipeline", params.get("renderer_pipeline_config")],
        ["Renderer seed", params.get("renderer_seed")],
        _prompt_fact(params),
        ["Guardrail", word(GUARDRAIL_WORDS, "guardrail")],
        ["Driver preset", params.get("driver_preset")],
        ["NVIDIA GPU driver", params.get("nvidia_driver")],
        ["Attribution", doc.get("attribution") if isinstance(doc.get("attribution"), str) else None],
    ]
    if params.get("container_imds") == "open-on-batch":
        warnings.append(IMDS_OPEN)
    if world_model(params):
        notes.append(WORLD_MODEL_RUN_NOTE)
    if str(params.get("scene_has_map")) == "0":
        facts.append(["Map", f"None in the scene: {', '.join(AL.MAP_METRICS)} are not scored"])
    if NO_ROAD_USERS in (main or {}).get("gaps", []):
        facts.append(["Road users", "None in the scored window of any rollout: collisions have no evidence"])
    if str(params.get("start_offset_us") or "").isdigit():
        facts.append(["Start offset", f"{int(params['start_offset_us']) / 1e6:g} s after the first rig pose"])
    if recorded and params.get("recorded_frames") is not None:
        facts.append(
            [
                "Recorded pass frames",
                f"{params.get('recorded_frames')} logged, {params.get('nre_frames')} drawn by NuRec",
            ]
        )
        if str(params.get("nre_frames")) != "0":
            warnings.append(
                f"The recorded pass shows frames NuRec drew (nre_frames={params.get('nre_frames')}): its "
                "metrics are not on logged frames only"
            )
    if params.get("traffic") == "catk":
        warnings.append(AL.CATK_WARNING)
    more = _measures(params, docs.get("rollout-facts.json"), ended=main_doc is not None and not ctx.get("live"))
    facts += more["facts"]
    warnings += more["warnings"]
    notes += more["notes"]
    means = (main or {}).get("means") or {}
    # ALPASIM_KEY first, the other metrics by name
    order = lambda ks: sorted(ks, key=lambda k: (ALPASIM_KEY.index(k) if k in ALPASIM_KEY else len(ALPASIM_KEY), k))  # noqa: E731
    if recorded:
        other = (nurec or {}).get("means") or {}
        columns = ["Metric", "NuRec pass", "Recorded pass"]
        items = [
            {"name": k, "cells": [_g4((other.get(k) or (None,))[0]), _g4((means.get(k) or (None,))[0])]}
            for k in order(set(means) | set(other))
        ]
    elif any(sd for _, sd in means.values()):
        columns = ["Metric", "Mean", "Std"]
        items = [{"name": k, "cells": [_g4(means[k][0]), _g4(means[k][1])]} for k in order(means)]
    else:
        # no spread: no empty Std column
        columns = ["Metric", "Mean"]
        items = [{"name": k, "cells": [_g4(means[k][0])]} for k in order(means)]
    # as on a library's and a gate's pages
    for it in items:
        term = _metric_term(it["name"])
        if isinstance(term, dict):
            it["name"], it["hint"] = term["text"], term["title"]
        elif hint := _metric_hint(it["name"]):
            it["hint"] = hint
    # the NuRec pass runs first, so it comes first
    vids = sorted(
        ((m.group(1) or "", m.group(2), n) for n in names if (m := _VIDEO.fullmatch(n))), key=lambda v: (v[1], not v[0])
    )
    blocks = []
    # the review first: the worst rollout is what the reader came for
    review = _rollouts_block(main_doc, params, names, docs.get("rollout-facts.json"))
    played = {f["name"] for it in (review or {}).get("items") or [] for f in it.get("files") or []}
    # only when the review's rows do not play every video, else it says the same
    if vids and not (review and all(n in played for _, _, n in vids)):
        blocks.append(
            {
                "title": "Rollout videos",
                "columns": ["Video", "Pass"] if recorded else ["Video"],
                # by scene and rollout, as the review names it, not by its file's path
                "items": [
                    {
                        "name": " · ".join(rel.split("/")[:2]) if rel.count("/") >= 2 else rel,
                        "cells": ["NuRec" if p else "Recorded"] if recorded else [],
                        "files": [{"name": n, "label": "the video"}],
                    }
                    for p, rel, n in vids[:VIDEO_LIST]
                ],
                "notes": [f"{len(vids) - VIDEO_LIST} more under videos/ in Files"] if len(vids) > VIDEO_LIST else [],
            }
        )
    mc = _map_check_block(docs.get("openscenario/prepare.json"), doc, ctx)
    rb = _renderer_block(doc, params, names)
    blocks = ([review] if review else []) + blocks
    blocks += [
        b
        for b in (
            rb,
            _own_scene_block(params, docs.get(SCENE_RECORD), names),
            _openscenario(docs.get("openscenario/report.json"), doc, names, map_shown=mc is not None),
            mc,
            _post_eval(params, names),
        )
        if b
    ]
    if main_doc is None:
        # Say where the run stopped, or that a live run has not written one. No ? lamp: a ? reads as "unreadable"
        stop = next(
            (
                b
                for t in ("Map check", "OpenSCENARIO", rb and rb["title"])
                for b in blocks
                if b.get("title") == t and (b.get("status") or {}).get("kind") in ("failed", "negative")
            ),
            None,
        )
        if stop is not None and stop is rb:
            word = (
                "Stopped by the Cosmos guardrails" if guard_stopped(doc) else "Stopped at a renderer or container check"
            )
            status = {"kind": "failed", "word": word}
        elif stop:
            status = {
                "kind": "failed",
                "word": "Stopped at " + ("the map check" if stop["title"] == "Map check" else stop["title"]),
            }
        elif ctx.get("live"):
            status = {"kind": "idle", "word": "Not written yet"}
    return {
        "status": status,
        # a fact keeps its link or copy
        "facts": [f for f in facts if f[1] is not None],
        "columns": columns,
        "items": items,
        # the runner's copy of AlpaSim's plot, else AlpaSim's own figure
        "figures": [f for f in ALPASIM_FIGURES if f in names][:1],
        "stats": {
            **_drive_stats(main_doc, main, status, params),
            "cues": _rollout_cues(docs.get("rollout-facts.json"), names),
            "cues_about": EVENTS_ABOUT,
            # the worst rollout's video first
            "first": next(
                (
                    f["name"]
                    for it in (review or {}).get("items") or []
                    for f in it.get("files") or []
                    if isinstance(f, dict)
                ),
                None,
            ),
        }
        if main
        else None,
        "blocks": blocks,
        "warnings": warnings,
        "notes": notes,
    }


# --- Scenario library gates (runs/alpasim-batch/<UTC>/gates.json, scripts/alpasim_library.evaluate)
# run.json is SUCCEEDED even when a gate FAILs, so the verdict comes from gates.json. A word not in AL.STATUS_WORDS
# gets a ? lamp. A FAIL is a check of launches that ran: a negative verdict (⊘), not a failure (×)
GATE_LAMP = {
    "PASS": ("ok", "Pass"),
    "FAIL": ("negative", "Did not pass"),
    "ERROR": ("caution", "Error"),
    "MISSING": ("caution", "Missing"),
    "NO_MAP": ("caution", "No map"),
    "NO_ACTORS": ("caution", "No road users"),
    "NO_EVIDENCE": ("caution", "No evidence"),
    "NOT_EVALUATED": ("idle", "Not evaluated"),
    "OK": ("ok", "OK"),
    "NO_METRICS": ("caution", "No metrics"),
    "DRY_RUN": ("idle", "Dry run"),
    "DROPPED": ("caution", "Dropped"),
}
GATE_VERDICT = {
    "PASS": ("ok", "Gates passed"),
    "FAIL": ("negative", "Gates did not pass"),
    "NO_EVIDENCE": ("caution", "No gate evidence"),
}


# The relative verdict against a baseline batch (docs/design/safety-evidence.md D7)
REL_VERDICT = {
    "GO": ("ok", "Gates passed"),
    "NO-GO": ("negative", "No-go against baseline"),
    "INCONCLUSIVE": ("caution", "Inconclusive against baseline"),
}


def gate_lamp(v, table: dict = GATE_LAMP) -> dict:
    w = v if isinstance(v, str) else ""
    if w in table and w in AL.STATUS_WORDS:
        return {"kind": table[w][0], "word": table[w][1]}
    return {"kind": "unknown", "word": _clean(w, 40) or "?"}


def _rel_decides(g: dict) -> bool:
    """Whether a relative verdict decides the batch: the library's checks pass, or it has none."""
    rel = g.get("baseline") if isinstance(g.get("baseline"), dict) else {}
    checks = g.get("checks") if isinstance(g.get("checks"), list) else []
    return rel.get("verdict") in REL_VERDICT and (g.get("status") == "PASS" or not checks)


def train_batch(g: dict) -> bool:
    """Whether gates.json is a training batch's: no gates and no verdict, by design. Its failures go to mining."""
    sp = g.get("split")
    return isinstance(sp, dict) and sp.get("set") == "train"


def rollouts_said(g: dict, unit: str = "") -> str | None:
    """gates.json rollouts in words: '38 of 40 rollouts, 2 dropped'."""
    ro = g.get("rollouts") if isinstance(g.get("rollouts"), dict) else {}
    seen, expected, dropped = (_count(ro.get(k)) for k in ("seen", "expected", "dropped"))
    if seen is None or expected is None:
        return None
    return f"{seen} of {expected}{unit}" + (f", {dropped} dropped" if dropped else "")


def batch_lamp(g: dict) -> dict:
    """The batch's gate verdict by the rule of its exit code (alpasim_batch.py finish). A FAIL with no failed required
    check is no regression of the driver: not decided, a caution."""
    if train_batch(g):
        return {"kind": "idle", "word": "Training batch"}
    if _rel_decides(g):
        kind, word = REL_VERDICT[g["baseline"]["verdict"]]
        return {"kind": kind, "word": word}
    checks = g.get("checks") if isinstance(g.get("checks"), list) else []
    req = [c for c in checks if isinstance(c, dict) and c.get("mark") == "required"]
    if g.get("status") == "FAIL" and req and not any(c.get("status") == "FAIL" for c in req):
        n = sum(1 for c in req if c.get("status") != "PASS")
        if n:
            return {"kind": "caution", "word": f"Not decided: {n} of {len(req)} required checks not checked"}
        # the FAIL is a requirement that no required check covers
        reqs = g.get("requirements") if isinstance(g.get("requirements"), list) else []
        bare = [
            q["id"]
            for q in reqs
            if isinstance(q, dict) and q.get("status") == "NO_EVIDENCE" and isinstance(q.get("id"), str)
        ]
        if bare:
            said = f"requirement {bare[0]} has" if len(bare) == 1 else f"{len(bare)} requirements have"
            return {"kind": "caution", "word": f"Not decided: {said} no required check"}
    return gate_lamp(g.get("status"), GATE_VERDICT)


def required_said(g: dict) -> str | None:
    """The library's required checks in counts: '2 of 4 required checks did not pass, 1 not checked'. None when all
    pass, and for PASS or NO_EVIDENCE without a row."""
    checks = [c for c in g.get("checks") or [] if isinstance(c, dict)] if isinstance(g.get("checks"), list) else []
    required = [c for c in checks if c.get("mark") == "required"]
    st = g.get("status")
    if not required:
        ok = st in ("PASS", "NO_EVIDENCE") or not isinstance(st, str)
        return None if ok else f"The library's gates record {_clean(st, 40)} with no gate rows"
    fails = sum(1 for c in required if c.get("status") == "FAIL")
    unchecked = len(required) - fails - sum(1 for c in required if c.get("status") == "PASS")

    # names, never a value
    def names(xs: list) -> list[str]:
        ms = (c["metric"] for c in xs if isinstance(c.get("metric"), str) and c["metric"])
        return list(dict.fromkeys(_metric_label(m) for m in ms))

    def which(ns: list[str]) -> str:
        return f" ({', '.join(ns[:3])}{', …' if len(ns) > 3 else ''})" if ns else ""

    fail_ns = names([c for c in required if c.get("status") == "FAIL"])
    failed_ = which(fail_ns)
    # A metric that failed on one scenario and is not checked on another is named once: under both it reads as a
    # contradiction
    open_ = which(
        [n for n in names([c for c in required if c.get("status") not in ("FAIL", "PASS")]) if n not in fail_ns]
    )
    left = f", {unchecked} not checked{open_}" if unchecked else ""
    if fails:
        return f"{fails} of {len(required)} required checks did not pass{failed_}{left}"
    return f"{unchecked} of {len(required)} required checks not checked{open_}" if unchecked else None


def advisory_said(g: dict) -> str | None:
    """The advisory checks that did not pass, with their metrics and scenarios. They do not change the verdict, but a
    failing at-fault collision must not sit only in the Advisory table, far below the verdict."""
    checks = [c for c in g.get("checks") or [] if isinstance(c, dict)] if isinstance(g.get("checks"), list) else []
    bad = [c for c in checks if c.get("mark") != "required" and c.get("status") == "FAIL"]
    if not bad:
        return None
    where: dict[str, list[str]] = {}
    for c in bad:
        if isinstance(c.get("metric"), str) and c["metric"]:
            s = where.setdefault(_metric_label(c["metric"]), [])
            if isinstance(c.get("scenario"), str) and c["scenario"] and _clean(c["scenario"], 60) not in s:
                s.append(_clean(c["scenario"], 60))

    def on(m: str, ss: list[str]) -> str:
        more = f" +{len(ss) - 2} more" if len(ss) > 2 else ""
        return f"{m} on {', '.join(ss[:2])}{more}" if ss else m

    words = f"{len(bad)} advisory check{'s' if len(bad) != 1 else ''} did not pass"
    said = [on(m, ss) for m, ss in list(where.items())[:3]]
    return f"{words}: {'; '.join(said)}" if said else words


def _limit(v) -> str:
    if not isinstance(v, dict):
        return ""
    return " ".join(f"{k} {_g4(_finite(x))}" for k, x in v.items() if k in ("max", "min") and _finite(x) is not None)


def _event_count(c: dict) -> str | None:
    """An event metric's mean as a count of rollouts when it gives a whole count, else None."""
    n, v = _count(c.get("n")), _finite(c.get("value"))
    event = (AL.MC.entry(AL.CONTRACT, str(c.get("metric") or "")) or {}).get("kind") == "event"
    if event and c.get("stat") != "upper95" and v is not None and n and abs(v * n - round(v * n)) < 1e-6:
        return f"{round(v * n)} of {n} rollouts ({v * 100:.0f} %)"
    return None


def _check_reason(c: dict) -> str:
    """The reason of a check that is not PASS or FAIL, else its note."""
    return next((c[k] for k in ("reason", "note") if isinstance(c.get(k), str) and c[k]), "")


def _check_item(c: dict, drivers: bool, again: bool = False) -> dict:
    """One gates.json check as an item. again: Next has the plan that runs the missing and failed launches again, so
    a note that names such a launch says so."""
    # upper95 lists the scenarios per driver × traffic × renderer
    many = c.get("scenarios") if isinstance(c.get("scenarios"), list) else []
    name = c["scenario"] if isinstance(c.get("scenario"), str) else ", ".join(x for x in many if isinstance(x, str))
    n, k, req = _count(c.get("n")), _count(c.get("k")), _count(c.get("requested"))
    if c.get("stat") == "upper95":
        seen = (
            (f"{n} scenario{'s' if n != 1 else ''}" + (f", {k} with an event" if k is not None else ""))
            if n is not None
            else ""
        )
    else:
        seen = (
            f"{n} of {req} rollouts" if n is not None and req is not None else f"{n} rollouts" if n is not None else ""
        )
        # said only when they matter
        cut, frac = _count(c.get("truncated")), _finite(c.get("duration_frac_20s"))
        seen += f", {cut} cut at {AL.MAX_DIST_TO_GT_M:g} m" if seen and cut else ""
        seen += f", {frac * 100:.0f} % of 20 s" if seen and frac is not None and frac < 0.995 else ""
    review = (
        sorted(
            {
                g["run_id"]
                for u in c.get("review") or []
                if (g := run_of_uri(u, "alpasim")) and g["path"].startswith("videos/")
            }
        )
        if isinstance(c.get("review"), list)
        else []
    )
    reason = _check_reason(c)
    stat = str(c.get("stat") or "")
    limit = ", ".join(x for x in (CHECK_STATS.get(stat, stat), _limit(c.get("limit"))) if x)
    v = _finite(c.get("value"))
    value = _event_count(c) or _g4(v)
    # An upper 95 % fail with no event: too few scenarios to bound the rate
    top = _finite((c.get("limit") or {}).get("max")) if isinstance(c.get("limit"), dict) else None
    too_few = c.get("stat") == "upper95" and c.get("status") == "FAIL" and k == 0 and bool(n) and not reason
    if too_few:
        # the value is the bound, not a rate seen
        value = f"0 of {n} with an event (upper 95 % {_g4(v)})" if v is not None else f"0 of {n} with an event"
        reason = "Needs more scenarios to bound the rate" + (f" under {_g4(top)}" if top is not None else "")
    item = {
        "name": name,
        # still a gate that did not pass, in words that say why
        "status": {"kind": "negative", "word": "Too few scenarios"} if too_few else gate_lamp(c.get("status")),
        "cells": [
            *([driver_cell(c.get("driver"))] if drivers else []),
            _metric_term(c.get("metric")),
            limit,
            value,
            seen,
        ],
        **(
            {
                "runs": [
                    {
                        "b": "gpu",
                        "dir": "alpasim",
                        "run_id": r,
                        # n counts all launches of the check
                        "label": f"Videos of {r}"
                        if not name
                        else f"Videos of {name}: {r}"
                        if len(review) > 1
                        else f"Videos of {name}" + (f" ({n} rollouts)" if n and c.get("stat") != "upper95" else ""),
                    }
                    for r in review
                ]
            }
            if review
            else {}
        ),
    }
    return {**item, "note": _launch_words(reason, again)} if reason else item


# The library's reason for missing launches
LAUNCHES_MISSING = re.compile(r"\b(\d+) of (\d+) launch\(es\) missing\b")
# A launch's run state in the library's reason, written in lower case as the page writes states
LAUNCH_STATE = re.compile(r"\b(launch \d+:?) ([A-Z][A-Z_]+)\b")
# The name of the library file that the operator gave
LIBRARY_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.ya?ml")
# A Step Functions batch records the copy in its folder, not the operator's file, so the plan writes the placeholder
LIBRARY_COPY = re.compile(r"batch\.ya?ml")


def _launch_count(reason: str) -> int:
    """The launches that a check's reason names as missing or not ended OK, which --reuse runs again."""
    return sum(int(m[1]) for m in LAUNCHES_MISSING.finditer(reason)) + len(LAUNCH_STATE.findall(reason))


def _launch_words(reason: str, again: bool = False) -> str:
    def say(m: re.Match) -> str:
        k, n = int(m[1]), int(m[2])
        return "Its launch is missing" if k == n == 1 else f"{k} of {n} launch{'' if n == 1 else 'es'} missing"

    said = LAUNCH_STATE.sub(lambda m: f"{m[1]} {m[2].replace('_', ' ').lower()}", LAUNCHES_MISSING.sub(say, reason))
    n = _launch_count(reason) if again else 0
    if not n:
        return said
    # a reason with its own colon gets a sentence of its own
    return f"{said}{'. ' if ':' in said else ': '}Next has the command to run {'it' if n == 1 else 'them'} again"


def _rerun_block(checks: list[dict], ctx: dict) -> dict | None:
    """The plan that runs an ended batch's missing and failed launches again, when a check's reason names one. It
    names the library file that the batch recorded, else a placeholder."""
    rid, reasons = _run_id(ctx), [_check_reason(c) for c in checks]
    missing = any(LAUNCHES_MISSING.search(r) for r in reasons)
    failed = any(LAUNCH_STATE.search(r) for r in reasons)
    if not rid or ctx.get("live") or not (missing or failed):
        return None
    params = (ctx.get("doc") or {}).get("params")
    bf = params.get("batch_file") if isinstance(params, dict) else None
    own = isinstance(bf, str) and LIBRARY_FILE.fullmatch(bf) and not LIBRARY_COPY.fullmatch(bf)
    bf = bf if own else None
    region = str(ctx.get("region") or "")
    cmd = hints.cmd(
        ["launch", "alpasim-batch", bf or "<library>.yaml"],
        reuse=f"alpasim-batch/{rid}",
        region=region if re.fullmatch(_REGION_PAT, region) else None,
    )
    return {
        "title": "Run the launches that did not end OK again" if failed else "Run the missing launches again",
        "place": "next",
        "notes": [
            "The new batch keeps the launches that ended OK. Its plan names each launch that runs again, and skips "
            "one that failed on its scene's data. The command runs in your terminal: it prints the plan and starts "
            "nothing",
            # the batch records the file's name only: the command needs its path from where it runs
            f"{bf} is the name of the library file that the batch ran: run the command in its folder, or give its path"
            if bf
            else "Put the path of the library file that the batch ran in place of <library>.yaml",
        ],
        "commands": [as_profile(cmd, aws_profile())],
    }


def _check_columns(drivers: bool) -> list[str]:
    return ["Scenario", *(["Driver"] if drivers else []), "Metric", "Limit", "Value", "Evaluated"]


def _consistency(rows) -> dict | None:
    """consistency.csv: the difference from real footage, reported only, not a gate."""
    if rows is None:
        return None
    if not isinstance(rows, dict) or rows.get("_unreadable"):
        return {
            "title": "Log-to-sim consistency",
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [f"consistency.csv is not CSV or is larger than {prefixes.TEXT_MAX >> 20} MiB: Read it in Files"],
        }
    num = lambda r, k: _g4(_finite(_float(r.get(k))))  # noqa: E731
    items = []
    for r in rows.get("rows") or []:
        h = _finite(_float(r.get("horizon_s")))
        items.append(
            {
                "name": str(r.get("scenario") or ""),
                "status": gate_lamp(r.get("status")),
                "cells": [
                    driver_cell(r.get("driver")),
                    f"{h:g} s" if h is not None else "",
                    num(r, "ade_nurec"),
                    num(r, "ade_real"),
                    num(r, "gap"),
                    num(r, "noise"),
                    {"True": "Yes", "False": "No"}.get(str(r.get("resolved")), ""),
                ],
                **({"note": str(r["reason"])} if r.get("reason") else {}),
            }
        )
    # ADE = min_ade (m). 2 se = noise
    return {
        "title": "Log-to-sim consistency (reported, never gated)",
        "columns": ["Scenario", "Driver", "Horizon", "ADE NuRec", "ADE logged", "Gap", "2 se", "Resolved"],
        "items": items,
        "about": [AL.CONSISTENCY_NOTE],
    }


# The world-model block's metric columns beside the group and runs_ok. world_model.csv in Files holds them all
WORLD_MODEL_METRICS = RESULT_MAX["columns"] - 2


def _world_model(rows) -> dict | None:
    """world_model.csv: a world-model renderer's launches, a row per group, in a block of its own. Never in the
    summary, statistics or deltas: NuRec stays the renderer of validation scores. The group's values go in the row's
    note: the block has too few columns."""
    if rows is None:
        return None
    if not isinstance(rows, dict) or rows.get("_unreadable"):
        return {
            "title": AB.WORLD_MODEL_TITLE,
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [
                f"{AB.WORLD_MODEL_FILE} is not CSV or is larger than {prefixes.TEXT_MAX >> 20} MiB: Read it in Files"
            ],
        }
    head = [h for h in rows.get("header") or [] if isinstance(h, str)]
    group = [k for k in AB.SUMMARY_GROUP if k != "label"]
    metrics = sorted(
        (h for h in head if h not in AB.SUMMARY_GROUP and h != "runs_ok" and AL.METRIC_RE.fullmatch(h)),
        key=lambda k: (ALPASIM_KEY.index(k) if k in ALPASIM_KEY else len(ALPASIM_KEY), k),
    )[:WORLD_MODEL_METRICS]
    items = [
        {
            "name": str(r.get("label") or ""),
            "note": " · ".join(f"{k} {r[k]}" for k in group if r.get(k) not in (None, "")),
            "cells": [str(r.get("runs_ok") or ""), *(_g4(_finite(_float(r.get(m)))) for m in metrics)],
        }
        for r in rows.get("rows") or []
        if isinstance(r, dict)
    ]
    return {
        "title": AB.WORLD_MODEL_TITLE,
        "columns": ["Group", "Runs OK", *metrics],
        "items": items,
        "about": [AB.WORLD_MODEL_NOTE],
        "files": [AB.WORLD_MODEL_FILE],
    }


def _float(v) -> float | None:
    try:
        return float(v) if isinstance(v, str) and v.strip() else None
    except ValueError:
        return None


def _scene_set_facts(ss) -> list[list]:
    """gates.json scene_set: the sha256 of the batch's scenes' bytes, and the scenarios that pin no sha256."""
    if not isinstance(ss, dict):
        return []
    sha = (
        ss.get("sha256") if isinstance(ss.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", ss["sha256"]) else None
    )
    loose = (
        [s for s in ss.get("unpinned") or [] if isinstance(s, str) and AL.NAME_RE.fullmatch(s)]
        if isinstance(ss.get("unpinned"), list)
        else []
    )
    return [
        [
            "Scene set sha256",
            _short(sha) if sha else "Not known: the bytes of a scenario are not recorded",
            {"copy": sha},
        ],
        [
            "Scenarios without a sha256",
            ", ".join(loose[:20]) + (f" and {len(loose) - 20} more" if len(loose) > 20 else "") if loose else None,
        ],
    ]


# `launch alpasim-env`'s env.json (every value a string) and episodes.jsonl. idle, episodes and guard (20 minutes
# before the stage's guard) are planned stops. none: the server ended without one, and the run fails
ENV_PORT = 8765  # core.py PORT: the API on the instance's loopback
# Not ENV_PORT, which is also pai ui's default port, so the copied line works where the page is open
ENV_LOCAL_PORT = 18765
ENV_ENDS = {
    "idle": ("ok", "Stopped: idle"),
    "episodes": ("ok", "Stopped: episode limit"),
    "guard": ("ok", "Stopped before the billing guard"),
    "none": ("failed", "Ended without its stop"),
}
# core.py END_REASONS
ENV_EPISODE_ENDS = {
    "done": "done",
    "steps": "all steps",
    "reset": "reset",
    "idle": "idle",
    "timeout": "timeout",
    "error": "error",
    "stop": "stopped",
}
_ENV_REGION = re.compile(_REGION_PAT)
_ENV_CAMERAS = re.compile(r"[a-z0-9][a-z0-9_]{0,63}(,[a-z0-9][a-z0-9_]{0,63}){0,7}")  # the runner's CAMERAS rule
_ENV_NUM = re.compile(r"[0-9]{1,6}")  # IDLE_MINUTES, MAX_EPISODES, the port and the episodes of run.json
_ENV_METRIC = re.compile(r"[A-Za-z0-9_.:-]{1,80}")


def _env_num(v) -> int | None:
    return int(v) if isinstance(v, str) and _ENV_NUM.fullmatch(v) else None


def _env_episode(r: dict) -> dict:
    """One row of episodes.jsonl, operator data only: the runner refuses a scene of PhysicalAI-AV data."""
    num = lambda v: v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None  # noqa: E731
    ep, start, seed, steps = (num(r.get(k)) for k in ("episode", "start_us", "seed", "steps"))
    reward, secs = _finite(r.get("reward")), _finite(r.get("seconds"))
    scene, ok = r.get("scene"), r.get("success")
    terms = r.get("reward_terms") if isinstance(r.get("reward_terms"), dict) else {}
    terms_text = ", ".join(
        f"{k} {_finite(v):.4g}"
        for k, v in list(terms.items())[:6]
        if _ENV_METRIC.fullmatch(str(k)) and _finite(v) is not None
    )
    note = [
        *([f"error: {r['error']}"] if isinstance(r.get("error"), str) and r["error"] else []),
        *([r["reward_note"]] if isinstance(r.get("reward_note"), str) and r["reward_note"] else []),
        *([f"reward terms: {terms_text}"] if terms_text else []),
    ]
    return {
        "name": str(ep) if ep is not None else "?",
        "cells": [
            scene if isinstance(scene, str) and _SCENE_ID.fullmatch(scene) else "",
            "" if start is None else str(start),
            "" if seed is None else str(seed),
            "" if steps is None else str(steps),
            ENV_EPISODE_ENDS.get(r.get("end"), ""),
            {"kind": "ok", "word": "Yes"} if ok is True else {"kind": "negative", "word": "No"} if ok is False else "",
            "" if reward is None else f"{reward:.4g}",
            fmt_s(secs) if secs is not None and secs >= 0 else "",
        ],
        **({"note": "; ".join(note)} if note else {}),
    }


def _env_reward(p: dict) -> str:
    """The launch's reward from run.json params: each metric with its scale."""
    try:
        terms = json.loads(p["reward_terms"]) if isinstance(p.get("reward_terms"), str) else None
    except ValueError:
        terms = None
    words = [
        f"{t['metric_name']} × {_finite(t.get('scale')):g}"
        for t in (terms if isinstance(terms, list) else [])[:8]
        if isinstance(t, dict)
        and isinstance(t.get("metric_name"), str)
        and _ENV_METRIC.fullmatch(t["metric_name"])
        and _finite(t.get("scale")) is not None
    ]
    if not words:
        return "None: the trainer computes its own from each episode's metrics"
    sha = p.get("reward_sha256")
    return ", ".join(words) + (f" (sha256 {sha[:12]})" if isinstance(sha, str) and _SHA_HEX.fullmatch(sha) else "")


def read_alpasim_env(docs: dict, ctx: dict) -> dict:
    """`launch alpasim-env`: the environment API. While ready: the port forward to copy (the page starts nothing).
    Once ended: why it stopped. Then the episodes, newest first, and the scenes. Neither file holds a frame."""
    e, log = docs.get("env.json"), docs.get("episodes.jsonl")
    live = bool(ctx.get("live"))
    if isinstance(e, dict) and e.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("env.json")]}
    e = e if isinstance(e, dict) else {}
    p = (ctx.get("doc") or {}).get("params")
    p = p if isinstance(p, dict) else {}
    state, stop = e.get("state"), e.get("stop")
    ready, ended = state == "ready" and live, state == "ended"
    end = ENV_ENDS.get(stop) if ended else None
    idle, mx, port = (_env_num(e.get(k)) for k in ("idle_minutes", "max_episodes", "port"))
    rows = [r for r in ((log.get("rows") if isinstance(log, dict) else None) or []) if isinstance(r, dict)]
    # run.json's count at the end, else the newest episode's number: one episode runs at a time
    numbers = [n for r in rows if isinstance(n := r.get("episode"), int) and not isinstance(n, bool) and n > 0]
    count = _env_num(p.get("episodes")) if ended else None
    count = max(numbers, default=len(rows)) if count is None else count
    status = (
        {"kind": "running", "word": "Ready"}
        if ready
        else {"kind": end[0], "word": end[1]}
        if end
        else {"kind": "caution", "word": "End not recorded"}
        if state == "ready"
        else {"kind": "running", "word": "Starting"}
        if not state and live
        else {"kind": "unknown", "word": "Ended" if ended else "Not ready"}
    )
    line = _forward_cmd("alpasim-env", ctx, ENV_LOCAL_PORT) if ready else None
    cams, region = e.get("cameras"), e.get("region")
    stopped = {
        "idle": f"no request for {idle} min" if idle else "no request for its idle minutes",
        "episodes": f"{mx} episodes ended" if mx else "the episode limit",
        "guard": "20 minutes before the stage's billing guard",
        "none": "the server ended without its stop (server.log)",
    }.get(stop)
    facts = [
        ["Port forward", line, *([{"copy": line, "mono": True}] if line else [])],
        ["Idle stop", f"ends after {idle} min without a request" if idle else None],
        ["Episodes", f"{count} of {mx} (the episode limit)" if mx else str(count)],
        ["Stopped", stopped if end else None],
        ["Reward", _env_reward(p)],
        ["Cameras", cams.replace(",", ", ") if isinstance(cams, str) and _ENV_CAMERAS.fullmatch(cams) else None],
        ["Region", region if isinstance(region, str) and _ENV_REGION.fullmatch(region) else None],
        ["Port", f"{port} on the instance's loopback" if port else None],
    ]
    items = [_env_episode(r) for r in reversed(rows)][: RESULT_MAX["items"]]
    runs = [r for r in (e["nurec_runs"].split(",") if isinstance(e.get("nurec_runs"), str) else []) if r][:16]
    sids = p["scene_ids"].split(",") if isinstance(p.get("scene_ids"), str) else []
    scenes = [
        {
            "name": r if (ok := bool(layout.RUN_ID_RE.fullmatch(r))) else "?",
            "cells": [sids[i] if len(sids) == len(runs) and _SCENE_ID.fullmatch(sids[i]) else ""],
            **({"link": {"b": "gpu", "dir": stages.runs_dir("nurec"), "run_id": r}} if ok else {}),
        }
        for i, r in enumerate(runs)
    ]
    cut = isinstance(log, dict) and log.get("cut") is True
    notes = [
        *(
            [
                "Run the port forward in a terminal of the computer where your trainer runs, with your IAM credentials "
                f"(the Session Manager plugin of the AWS CLI): it puts the API on 127.0.0.1:{ENV_LOCAL_PORT} there, "
                f"for Env({ENV_LOCAL_PORT}) of scripts/alpasim_env/client.py. This page starts nothing",
                f"The line uses local port {ENV_LOCAL_PORT}, not the instance's {ENV_PORT}, because {hints.cmd('ui')} "
                f"listens on 127.0.0.1:{ENV_PORT} by default",
            ]
            if ready
            else []
        ),
        *(
            [f"episodes.jsonl is larger than {prefixes.TEXT_MAX >> 20} MiB: the table holds the episodes of its end"]
            if cut
            else []
        ),
        *([f"The newest {len(items)} of {count} episodes"] if items and count > len(items) else []),
        *(["No episode ended"] if ended and not rows else []),
        *(
            ["A request after the stop gets no answer: a new environment is a new launch, with a new instance"]
            if ended
            else []
        ),
    ]
    return {
        "status": status,
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Episode", "Scene", "start_us", "Seed", "Steps", "End", "Success", "Reward", "Time"]
        if items
        else [],
        "items": items,
        "notes": notes,
        "warnings": [
            *(
                [
                    "env.json still says ready, but the run does not run: the runner wrote no end of the environment "
                    "(alpasim-env.log)"
                ]
                if state == "ready" and not live
                else []
            ),
            *(
                ["The environment server ended without its stop: server.log and txt-logs/ say why"]
                if ended and stop == "none"
                else []
            ),
        ],
        "blocks": [{"title": "Scenes", "columns": ["NuRec run", "Scene"], "items": scenes}] if scenes else [],
        "files": [{"name": "server.log", "button": "Server log"}] if "server.log" in ctx.get("names", ()) else [],
    }


def line_alpasim_env(params) -> dict | None:
    """`launch alpasim-env`'s listing Result from run.json params: why it stopped and how many episodes ended."""
    p = params if isinstance(params, dict) else {}
    end = ENV_ENDS.get(p.get("stop"))
    if not end:
        return None
    n = _env_num(p.get("episodes"))
    return {"kind": end[0], "word": end[1], "text": "" if n is None else f"{n} episodes"}


CANDIDATE_FACTS = 4  # Policy candidates that a batch's Results name


def read_alpasim_batch(docs: dict, ctx: dict) -> dict:
    """`launch alpasim-batch`'s scenario library: the gate verdict, the library, the checks (non-PASS first), ODD
    gaps, consistency and the world-model launches."""
    g = docs.get("gates.json")
    blocks = [
        b
        for b in (
            _failed_launches(docs.get("runs.json")),
            _consistency(docs.get("consistency.csv")),
            _world_model(docs.get(AB.WORLD_MODEL_FILE)),
        )
        if b
    ]
    if g is None:
        # An ordinary batch writes no gates.json: no ? lamp for a file that it never has
        if docs.get(AB.WORLD_MODEL_FILE) is not None:
            return {"status": {"kind": "idle", "word": "No scenario library: no gates"}, "blocks": blocks}
        return {"status": {"kind": "unknown", "word": "No gates.json"}, "blocks": blocks}
    if not isinstance(g, dict) or g.get("_unreadable"):
        return {
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [_unreadable_note("gates.json")],
            "blocks": blocks,
        }
    lib = g.get("library") if isinstance(g.get("library"), dict) else {}
    split = g.get("split") if isinstance(g.get("split"), dict) else {}
    train = train_batch(g)
    checks = [c for c in g.get("checks") or [] if isinstance(c, dict)] if isinstance(g.get("checks"), list) else []
    reqs = (
        [q for q in g.get("requirements") or [] if isinstance(q, dict)]
        if isinstance(g.get("requirements"), list)
        else []
    )
    required = [c for c in checks if c.get("mark") == "required"]
    others = [c for c in checks if c.get("mark") != "required"]
    passed = lambda xs: sum(1 for x in xs if x.get("status") == "PASS")  # noqa: E731
    # Another verdict without rows says what the file records, so that the head's Gates did not pass has a reason
    st = g.get("status")
    bare = (
        "None"
        if st in ("PASS", "NO_EVIDENCE") or not isinstance(st, str)
        else f"The library's gates record {_clean(st, 40)} with no gate rows"
    )
    sha, ran = _short(lib.get("sha256")), _short(lib.get("ran_sha256"))
    facts = [
        ["Library", f"{lib.get('name')}@{lib.get('version')}" if lib.get("name") else None],
        ["Library sha256", sha, {"copy": lib.get("sha256")}],
        ["Ran as sha256", ran if ran and ran != sha else None, {"copy": lib.get("ran_sha256")}],
        [
            "Split",
            f"{split.get('file')}, {split.get('set')} set"
            if split.get("sha256")
            else "None: leakage between training and evaluation scenes was not checked",
        ],
        ["Split seal", _short(split.get("seal")) if split.get("sha256") else None, {"copy": split.get("seal")}],
        *_scene_set_facts(g.get("scene_set")),
        # with rows, the block's head says the count
        ["Required checks", None if required else TRAIN_SAY if train else bare],
        ["Requirements", f"{passed(reqs)} of {len(reqs)} pass" if reqs else None],
        ["Rollouts", rollouts_said(g) if train else None],
    ]
    # every group of the scenario had no other road user in any scored window, so its checks are NO_ACTORS
    groups = (
        [x for x in g.get("groups") or [] if isinstance(x, dict) and isinstance(x.get("scenario"), str)]
        if isinstance(g.get("groups"), list)
        else []
    )
    if any("no_actors" in x for x in groups):
        by: dict[str, list[bool]] = {}
        for x in groups:
            by.setdefault(x["scenario"], []).append(x.get("no_actors") is True)
        facts.append(["Scenarios without other road users", f"{sum(all(v) for v in by.values())} of {len(by)}"])
    # The warm-up sets the first scored step, and an AlpaSim upgrade can change its default
    warm = sorted({w for x in groups if (w := _finite(x.get("warm_up_s"))) is not None and w >= 0})
    if warm:
        facts.append(["Warm-up on the logged path", AL.seconds_text(warm[:4])])
    rel = g.get("baseline") if isinstance(g.get("baseline"), dict) else {}
    if rel.get("verdict") in AL.P.VERDICTS:
        bid = rel.get("run_id") if isinstance(rel.get("run_id"), str) else ""
        facts.append(
            [
                "Against baseline",
                f"{rel['verdict']} against alpasim-batch/{bid}",
                {"b": "gpu", "dir": "alpasim-batch", "run_id": bid},
            ]
            if prefixes.RUN_ID.fullmatch(bid)
            # an ID that is not a run ID would link nowhere
            else ["Against baseline", f"{rel['verdict']} against a batch whose ID does not read"]
            if bid
            else ["Against baseline", f"{rel['verdict']} against a batch that is not recorded"]
        )
    # A mismatch makes the checks of its launch ERROR, with the reason in their rows
    mc = g.get("contract") if isinstance(g.get("contract"), dict) else {}
    ok, left = _count(mc.get("checked")), _count(mc.get("unchecked"))
    if isinstance(mc.get("version"), int) and ok is not None and left is not None:
        miss = len(mc["mismatches"]) if isinstance(mc.get("mismatches"), list) else 0
        facts.append(
            [
                "Metric contract",
                f"v{mc['version']}: {ok} launch{'' if ok == 1 else 'es'} checked, {left} not checked"
                + (f", {miss} mismatch{'' if miss == 1 else 'es'}" if miss else ""),
            ]
        )
    # the drivers whose launches ran plugin code next to their metrics. gate.json names both sides
    graded = AL.graded_text(g.get("graded_by"))
    gate = docs.get("gate.json") if isinstance(docs.get("gate.json"), dict) else {}
    both = "" if gate.get("_unreadable") else AL.graded_line(gate)
    base_graded = AL.graded_text(_fw_dict(gate, "graded_by").get("baseline")) if both else "none"
    facts += [
        ["Graded by plugin", graded if graded != "none" else None],
        ["Baseline graded by plugin", base_graded if base_graded != "none" else None],
    ]
    graded_notes = [both] if both else [f"Graded by plugin: {graded}: {AL.GRADED_NOTE}."] if graded != "none" else []
    items = [
        {
            "name": str(q.get("id") or ""),
            "status": gate_lamp(q.get("status")),
            "cells": [
                str(_count(q.get("checks")) if _count(q.get("checks")) is not None else ""),
                ", ".join(str(s) for s in q.get("scenarios") or [] if isinstance(s, str))
                if isinstance(q.get("scenarios"), list)
                else "",
            ],
        }
        for q in reqs
    ]
    drivers = sorted({str(c.get("driver")) for c in checks if c.get("driver")})
    several = len(drivers) > 1
    if len(drivers) == 1:
        facts.insert(1, driver_fact(drivers[0]))
    # a Policy candidate (<driver>@candidate:<run-id>) links to its flywheel-candidate run
    facts += [
        ["Policy candidate", d, _fw_link(f"flywheel-candidate/{AL.candidate_of(d)}")]
        for d in drivers
        if AL.DRIVER_RE.fullmatch(d) and AL.candidate_of(d)
    ][:CANDIDATE_FACTS]
    # With both, the lamp gives both counts: ERROR and MISSING checks never hide behind the FAIL count
    fails = sum(1 for c in required if c.get("status") == "FAIL")
    unchecked = len(required) - passed(required) - fails
    lamp = (
        {
            "kind": "negative",
            "word": f"{fails} of {len(required)} did not pass" + (f", {unchecked} not checked" if unchecked else ""),
        }
        if fails
        else {"kind": "caution", "word": f"{unchecked} of {len(required)} not checked"}
        if unchecked
        else None
    )
    rerun = _rerun_block(checks, ctx)
    # No block without a row or a note: the fact says it
    first = 0
    if required or isinstance(g.get("note"), str):
        blocks.insert(
            0,
            {
                "title": "Required checks",
                "columns": _check_columns(several),
                "items": [
                    _check_item(c, several, bool(rerun))
                    for c in sorted(required, key=lambda c: (c.get("status") != "FAIL") + (c.get("status") == "PASS"))
                ],
                # the library's event note names its keys: the ⓘ says it in the columns' words
                **(
                    {"about": [EVENT_SAY]}
                    if g.get("note") == AL.EVENT_NOTE
                    else {"notes": [g["note"]]}
                    if isinstance(g.get("note"), str)
                    else {}
                ),
                **({"status": lamp} if lamp else {}),
            },
        )
        first = 1
    if others:
        blocks.insert(
            first,
            {
                "title": "Advisory and not-evaluated checks",
                "columns": _check_columns(several),
                "items": [
                    _check_item(c, several, bool(rerun))
                    for c in sorted(others, key=lambda c: (c.get("status") != "FAIL") + (c.get("status") == "PASS"))
                ],
                "about": [
                    "Advisory checks are evaluated and shown; not-evaluated checks are declared only. "
                    "Neither counts towards the gates or a requirement"
                ],
            },
        )
    # ODD coverage gaps: per key, the values with no scenario
    cov = [c for c in g.get("coverage") or [] if isinstance(c, dict)] if isinstance(g.get("coverage"), list) else []
    gaps: dict[str, list[str]] = {}
    for c in cov:
        if c.get("scenarios") == 0:
            gaps.setdefault(str(c.get("key")), []).append(str(c.get("value")))
    if gaps:
        # in words, as the scenario cards name them; the field's key is the title
        blocks.append(
            {
                "title": "ODD values without a scenario",
                "columns": ["ODD field", "Values"],
                "items": [
                    {
                        "name": TAG_FIELD_SAY.get(f"tag_{k}") or _words(k).capitalize(),
                        "name_title": k,
                        "cells": [", ".join(_tag_word(x) for x in v)],
                    }
                    for k, v in gaps.items()
                ],
            }
        )
    ev = g.get("evidence") if isinstance(g.get("evidence"), dict) else {}
    rows = [(k, v) for k, v in ev.items() if isinstance(k, str) and isinstance(v, dict)]
    if rows:
        blocks.append(
            {
                "title": "Evidence per scenario",
                "columns": ["Scenario", "Evidence"],
                "items": [{"name": k, "cells": [evidence_words(v)]} for k, v in rows],
                "about": [
                    "What each scene gave the metrics. Without a map, the map checks are No map; without "
                    "another road user, the collision and obstacle checks are No road users. One library "
                    "per evidence profile keeps them from blocking a relative gate"
                ],
            }
        )
    warnings = [AL.CATK_WARNING] if any(c.get("traffic") == "catk" for c in checks) else []
    adv = advisory_said(g)
    # Gates passed with failing advisory checks: the head says both. An at-fault collision leads: it is the worst case,
    # and "advisory checks" alone does not say which metric failed
    lamp = batch_lamp(g)
    hit = {
        c["scenario"]
        for c in others
        if c.get("status") == "FAIL" and c.get("metric") == "collision_at_fault" and isinstance(c.get("scenario"), str)
    }
    # one group per scenario and driver
    groups = g.get("groups") if isinstance(g.get("groups"), list) else []
    n_sc = len({x.get("scenario") for x in groups if isinstance(x, dict) and isinstance(x.get("scenario"), str)})
    lead = f"{len(hit)} of {n_sc} scenarios collided at fault (advisory) · " if hit and n_sc >= len(hit) else ""
    head = {"headline": f"{lead}{lamp['word']} · {adv.split(':')[0]}"} if adv and lamp["kind"] == "ok" else {}
    # Failing advisory checks first among the warnings: only their names when the head says the count
    names = adv.partition(": ")[2] if adv else ""
    said = (f"Advisory checks that did not pass: {names}" if names else None) if head else adv
    if said:
        warnings.insert(0, said)
    return {
        "status": lamp,
        **head,
        **(
            {
                "about": [
                    "Advisory checks do not count towards the gates: their rows are in Advisory and not-evaluated checks"
                ]
            }
            if adv
            else {}
        ),
        # a training batch's lamp is no verdict
        "verdict": not train,
        "scenarios": _batch_scenarios(ctx.get("doc") or {}, checks, reqs, ev, _failed_run_ids(docs.get("runs.json"))),
        "scenarios_n": _batch_scenario_count(ctx.get("doc") or {}),
        "facts": [f for f in facts if f[1] is not None and f[0] in BATCH_HEAD_FACTS],
        # the plans go last: Next shows them
        "blocks": _triage_order(blocks, items, [f for f in facts if f[1] is not None and f[0] not in BATCH_HEAD_FACTS])
        + [x for x in (rerun, _mine_block(ctx) if train else None) if x],
        "warnings": warnings,
        "notes": graded_notes,
    }


TRAIN_SAY = "None: a training batch has no gates and no verdict"
# App.train_batch_mined puts the failure sets under this title
MINE_TITLE = "Mine its failures"


def _mine_block(ctx: dict) -> dict | None:
    """A training batch's next step: the plan of flywheel mine on it. None for a live run or one without its ID."""
    rid = _run_id(ctx)
    if not rid or ctx.get("live"):
        return None
    return {
        "title": MINE_TITLE,
        "place": "next",
        "notes": [
            "A training batch's rollouts that did not pass go to failure mining, then to the review: it is never the evidence "
            "of an approval. The command runs in your terminal: it prints the plan and starts nothing"
        ],
        "commands": [as_profile(hints.cmd(["flywheel", "mine", f"alpasim-batch/{rid}"]), aws_profile())],
    }


# A library's facts that go with its verdict. The others are its provenance, in a closed block after the checks
BATCH_HEAD_FACTS = (
    "Library",
    "Driver",
    "Required checks",
    "Requirements",
    "Rollouts",
    "Against baseline",
    "Graded by plugin",
    "Baseline graded by plugin",
    "Policy candidate",
)


def _failed_run_ids(runs) -> frozenset:
    """The AlpaSim runs of runs.json's launches that did not end OK."""
    rows = [r for r in runs if isinstance(r, dict)] if isinstance(runs, list) else []
    return frozenset(
        r["run_id"]
        for r in rows
        if r.get("status") != "OK" and isinstance(r.get("run_id"), str) and layout.RUN_ID_RE.fullmatch(r["run_id"])
    )


def _failed_launches(runs) -> dict | None:
    """runs.json's launches that did not end OK, with their cause and run. None when all ended OK."""
    rows = [r for r in runs if isinstance(r, dict)] if isinstance(runs, list) else []
    bad = [r for r in rows if r.get("status") != "OK"]
    if not bad:
        return None
    text = lambda v: _clean(v, 120) if isinstance(v, str) and v else "—"  # noqa: E731
    items = []
    for r in bad:
        n, rid = r.get("n"), r.get("run_id") if isinstance(r.get("run_id"), str) else ""
        scen = r.get("scenario") or r.get("label")
        items.append(
            {
                "name": f"Launch {n}" if isinstance(n, int) else "A launch",
                # no status column: the title says it for every row
                "cells": [
                    text(scen),
                    text(driver_cell(r["driver"]) if isinstance(r.get("driver"), str) else None),
                    text(r.get("cause_line") or r.get("cause")),
                ],
                **(
                    {"runs": [{"b": "gpu", "dir": "alpasim", "run_id": rid, "label": f"Open the run of {text(scen)}"}]}
                    if rid and layout.RUN_ID_RE.fullmatch(rid)
                    else {}
                ),
            }
        )
    return {
        "title": "Launches that failed",
        "columns": ["Launch", "Scenario", "Driver", "Cause"],
        "status": {"kind": "failed", "word": f"{len(bad)} of {len(rows)} failed"},
        "items": items,
    }


def _triage_order(blocks: list, reqs: list, prov: list) -> list:
    """A failed library is read for its cause: failed launches and required checks first, its provenance last."""
    first = ("Launches that failed", "Required checks")
    head = sorted((b for b in blocks if b.get("title") in first), key=lambda b: first.index(b["title"]))
    rest = [b for b in blocks if b.get("title") not in first]
    req = [{"title": "Requirements", "columns": ["Requirement", "Checks", "Scenarios"], "items": reqs}] if reqs else []
    tail = [{"title": f"Library and provenance ({len(prov)})", "facts": prov, "open": False}] if prov else []
    return [*head, *req, *rest, *tail]


SCENARIO_CARDS = 60  # Scenarios says "60 of 75" past it
SCENARIO_LAUNCHES = 8  # the launches that one scenario's card links


def _batch_scenario_count(doc: dict) -> int:
    """The scenarios of a library batch's run.json, also those past SCENARIO_CARDS."""
    scs = doc.get("scenarios") if isinstance(doc.get("scenarios"), list) else []
    return sum(1 for s in scs if isinstance(s, dict) and isinstance(s.get("key"), str) and s["key"])


def _batch_scenarios(
    doc: dict, checks: list, reqs: list, evidence: dict, failed: frozenset = frozenset()
) -> list[dict]:
    """Each scenario of a library batch for its card, in the library's order. A launch that did not end OK wrote no
    video. A check of several scenarios (upper95) is on no card."""
    scs = doc.get("scenarios") if isinstance(doc.get("scenarios"), list) else []
    res = [r for r in doc.get("results") or [] if isinstance(r, dict)] if isinstance(doc.get("results"), list) else []
    out = []
    for s in scs[:SCENARIO_CARDS]:
        key = s.get("key") if isinstance(s, dict) else None
        if not isinstance(key, str) or not key:
            continue
        sid = key.rsplit("/", 1)[-1]
        scene = s.get("scene") if isinstance(s.get("scene"), str) else ""
        # a NuRec scene of this pipeline (nurec:<run-id>)
        nr = scene.removeprefix("nurec:") if scene.startswith("nurec:") else ""
        mine = [c for c in checks if c.get("scenario") == sid]
        req = [c for c in mine if c.get("mark") == "required"]
        fails = sum(1 for c in req if c.get("status") == "FAIL")
        left = len(req) - fails - sum(1 for c in req if c.get("status") == "PASS")
        verdict = (
            {"kind": "negative", "word": f"{fails} of {len(req)} required checks did not pass"}
            if fails
            else {"kind": "caution", "word": f"{left} of {len(req)} required checks not checked"}
            if left
            else {"kind": "ok", "word": "Required checks pass" if len(req) > 1 else "Required check passes"}
            if req
            else None
        )
        runs = [
            (rid, r.get("driver"))
            for r in res
            if r.get("scenario") in (key, sid)
            for rid in (r.get("runs") if isinstance(r.get("runs"), list) else [r.get("run_id")])
            if isinstance(rid, str) and layout.RUN_ID_RE.fullmatch(rid)
        ]
        odd = [t for t in s.get("odd") or [] if isinstance(t, str)] if isinstance(s.get("odd"), list) else []
        start = s.get("start_us")
        # run.json writes it as a string of digits, as the library holds it
        start = int(start) if isinstance(start, str) and re.fullmatch(r"[0-9]{1,10}", start) else start
        ev = evidence.get(sid) if isinstance(evidence, dict) else None
        out.append(
            {
                "id": sid,
                "key": key,
                "scene": {"run": nr} if prefixes.RUN_ID.fullmatch(nr) else {"key": scene},
                "odd": odd,
                "odd_say": [odd_say(t) for t in odd],
                # run.json's, and those whose gates.json row names it
                "requirements": list(
                    dict.fromkeys(
                        [q for q in s.get("requirements") or [] if isinstance(q, str)]
                        if isinstance(s.get("requirements"), list)
                        else []
                    )
                    | dict.fromkeys(
                        str(q["id"])
                        for q in reqs
                        if q.get("id") and isinstance(q.get("scenarios"), list) and sid in q["scenarios"]
                    )
                ),
                **({"start_s": start / 1e6} if type(start) is int and start > 0 else {}),
                **({"verdict": verdict} if verdict else {}),
                "checks": [
                    {
                        "metric": _metric_label(c.get("metric")),
                        "key": str(c.get("metric") or ""),
                        "status": gate_lamp(c.get("status")),
                        "advisory": c.get("mark") != "required",
                        "driver": str(c.get("driver") or ""),
                        **({"count": n} if (n := _event_count(c)) else {}),
                    }
                    for c in mine
                    if c.get("status") != "PASS"
                ],
                "passed": sum(1 for c in mine if c.get("status") == "PASS"),
                "total": len(mine),
                **({"evidence": evidence_words(ev)} if isinstance(ev, dict) else {}),
                "launches": [
                    {
                        "run_id": rid,
                        "driver": d if isinstance(d, str) else "",
                        **({"failed": True} if rid in failed else {}),
                    }
                    for rid, d in runs
                ][:SCENARIO_LAUNCHES],
            }
        )
    return out


def line_alpasim_batch(g) -> dict | None:
    """The run list's Result: the gate verdict and the library, and the required checks' counts when its gates fail
    or need a look."""
    if not isinstance(g, dict) or g.get("_unreadable") or not isinstance(g.get("status"), str):
        return None
    lib = g.get("library") if isinstance(g.get("library"), dict) else {}
    lamp = batch_lamp(g)
    said = required_said(g) if lamp["kind"] in ("failed", "negative", "caution") and not _rel_decides(g) else None
    # a training batch has no checks: its rollouts
    said = (rollouts_said(g, " rollouts") if train_batch(g) else None) or said
    name = f"{lib.get('name')}@{lib.get('version')}" if lib.get("name") else ""
    # A passing verdict with a failed advisory check is a caution, as on the run page: one run, one mark
    adv = advisory_said(g)
    if adv and lamp["kind"] == "ok":
        # the word carries the caution too, so that the mark and the word do not disagree
        lamp = {**lamp, "kind": "caution", "word": f"{lamp['word']}, advisory did not pass"}
        adv = adv.partition(": ")[2] or None
    text = " · ".join(x for x in (": ".join(x for x in (name, said) if x), adv) if x)
    # driver: the one driver that the batch ran, also one that no gate covers
    checks = [c for c in g["checks"] if isinstance(c, dict)] if isinstance(g.get("checks"), list) else []
    groups = [x for x in g["groups"] if isinstance(x, dict)] if isinstance(g.get("groups"), list) else []
    drivers = {c["driver"] for c in (*checks, *groups) if isinstance(c.get("driver"), str) and c["driver"]}
    return {
        **lamp,
        "text": text,
        **({"subject": name} if name else {}),
        **({"driver": next(iter(drivers))} if len(drivers) == 1 else {}),
    }
