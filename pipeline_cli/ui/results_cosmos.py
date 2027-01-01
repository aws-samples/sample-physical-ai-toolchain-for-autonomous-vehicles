"""The Results of Cosmos runs: Transfer 2.5 (one run or a batch), the pipeline summary and the Cosmos 3 modes."""

from __future__ import annotations

import json
import math
import re

from pipeline_cli.core import hints, mask, prefixes
from pipeline_cli.lib import launch as lib_launch
from pipeline_cli.lib.runs import failure_text, stage_model
from pipeline_cli.ui.common import (
    _CTRL,
    _REGION_PAT,
    _VALUE_CTRL,
    _inputs,
    as_profile,
    aws_profile,
    layout,
    repo,
    run_folder_of,
    stages,
)
from pipeline_cli.ui.results_words import (
    RESULT_MAX,
    _clean,
    _count,
    _finite,
    _g4,
    _hex,
    _n,
    _ok_doc,
    _run_id,
    _secs,
    _short,
    _unreadable_note,
    lamp_of,
    polite,
    sensor_word,
)


# --- Transfer (runs/transfer/<id>/summary.json, scripts/transfer_spec.py summary)
# The verdict is quality_gate.py decide's, never guessed from ok: a sample without one did not pass the gate. An older
# Map summary (`pipeline summary` aggregate) has the same file name, told apart by its form.
# A reject is a verdict of a gate that ran (⊘), not a failure (×): a gate that could not score is "failed"
VERDICT_LAMP = {"accept": ("ok", "Accept"), "reject": ("negative", "Reject"), "degraded": ("caution", "Degraded")}
GUARDRAIL_LAMP = {
    "passed": ("ok", "Passed"),
    "blocked": ("caution", "Blocked"),
    "not_verified": ("caution", "Not verified"),
}
GATE_STATES = {
    "ok": "Ok: every gated video was scored by every check",
    "degraded": "Degraded",
    "off": "Off",
    "failed": "Failed: an enforced check has no result for some video, so the run fails",
}
# The jobs table's gate state (quality_gate.py decide status)
QG_STATUS_LAMP = {
    "ok": ("ok", "Ok"),
    "degraded": ("caution", "Degraded"),
    "off": ("idle", "Off"),
    "failed": ("failed", "Failed"),
}
# Direction of the quality_gate.py thresholds (SCORE_KEY, passes)
THRESHOLD_TEXT = {
    "hallucination": "hallucination score ≥ {}",
    "physical_plausibility": "physical plausibility: implausibility score ≤ {}",
    "view_integrity": "view integrity structure ≥ {}",
}
# The broken class of view_integrity (quality_gate.py VI_*): always enforced, before any threshold
BROKEN_RULE = "a broken view (noise, black or frozen) rejects its sample"
SCORES_READ = 50  # scores files read per run
PRESET_TABLES = 6  # most per-preset tables (result subheadings up to RESULT_MAX's 8)
# A pai-auto-transfer execution name: transfer-<pipeline ID>, or a name given in the console
# (bin/pipeline-run.sh summary takes it)
_TRANSFER_EXECUTION = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def gate_enforced(qg) -> bool:
    """Whether the gate can fail a run: the same rule as transfer_spec.py aggregate."""
    if not isinstance(qg, dict):
        return False
    th = qg.get("thresholds") if isinstance(qg.get("thresholds"), dict) else {}
    checks = qg.get("checks") if isinstance(qg.get("checks"), dict) else {}
    return any(v is not None for v in th.values()) or (
        qg.get("enforce_attribute") is True and checks.get("attribute") == "on"
    )


def _gate_failed(qg: dict) -> str:
    return (
        f"The quality gate failed ({_clean(qg.get('reason') or 'no reason given', 200)}): an enforced check has no "
        "result for some video, so the run fails and those videos are rejected"
    )


def _verdict_counts(a: int, r: int, d: int) -> str:
    return ", ".join([f"{a} accepted", *([f"{r} rejected"] if r else []), *([f"{d} degraded"] if d else [])])


def _gate_outcome(a: int, r: int, d: int) -> tuple[str, str]:
    if not a and r:
        return ("negative", "All rejected" if not d else "None accepted")
    if r:
        return ("caution", "Some rejected")
    if d:
        return ("caution", "All degraded" if not a else "Some degraded")
    return ("ok", "Accepted")


def line_transfer(params) -> dict | None:
    """The list Result from the run.json params that quality_gate.py records: no file read."""
    params = params if isinstance(params, dict) else {}
    st = params.get("quality_gate_status")
    if not isinstance(st, str) or not st:
        return None
    if st == "off":
        return {"kind": "idle", "word": "Gate off", "text": ""}
    try:
        counts, th = (
            json.loads(params.get("quality_counts") or ""),
            json.loads(params.get("quality_thresholds") or "{}"),
        )
    except (TypeError, ValueError):
        counts, th = None, {}
    if not isinstance(counts, dict):
        return {"kind": "caution", "word": "Gate degraded", "text": ""} if st == "degraded" else None
    a, r, d = (_count(counts.get(k)) or 0 for k in ("accept", "reject", "degraded"))
    if not a + r + d:
        return {"kind": "idle", "word": "Nothing gated", "text": ""}
    kind, word = _gate_outcome(a, r, d)
    if st == "failed":
        kind, word = "failed", "Gate failed"
    elif st != "ok" and kind == "ok":
        kind, word = "caution", "Gate degraded"
    th = th if isinstance(th, dict) else {}
    # a reject without a threshold is a broken view (view_integrity, always enforced): not warn-only
    enforced = (
        any(v is not None for k, v in th.items() if k != "enforce_attribute") or th.get("enforce_attribute") is True
    )
    return {"kind": kind, "word": word, "text": _verdict_counts(a, r, d) + ("" if enforced or r else ", warn-only")}


def _gate_mode(qg: dict) -> str:
    checks = qg.get("checks") if isinstance(qg.get("checks"), dict) else {}
    vi = checks.get("view_integrity") == "on"
    if not gate_enforced(qg):
        if vi:
            return (
                "Warn-only: no threshold is set and the attribute check is not enforced, so a failing check is "
                f"only a warning; only {BROKEN_RULE}"
            )
        return (
            "Warn-only: no threshold is set and the attribute check is not enforced, so nothing is rejected and a "
            "failing check is only a warning"
        )
    th = qg.get("thresholds") if isinstance(qg.get("thresholds"), dict) else {}
    rules = [THRESHOLD_TEXT.get(k, k + " {}").format(_g4(_finite(v))) for k, v in th.items() if _finite(v) is not None]
    if qg.get("enforce_attribute") is True and checks.get("attribute") == "on":
        rules.append("the preset's attribute")
    return f"Enforced: {', '.join(rules)}; a video that fails an enforced check is rejected (moved to rejected/)" + (
        f", and {BROKEN_RULE}" if vi else ""
    )


def _attribute_cell(r, enforced: bool) -> dict | str:
    """scores checks.attribute as a cell. Warn-only: a caution. Enforced: a wrong answer is negative, no answer is
    failed (the check did not complete)."""
    if not isinstance(r, dict):
        return ""
    exp = _clean(r.get("expected") or "", 30)
    if r.get("status") == "ok" and isinstance(r.get("passed"), bool):
        ans = _clean(r.get("answer") or "", 30)
        return (
            {"kind": "ok", "word": ans}
            if r["passed"]
            else {"kind": "negative" if enforced else "caution", "word": f"{ans}, not {exp}" if exp else ans}
        )
    why = _clean(r.get("error") or r.get("status") or "missing", 30)
    return {"kind": "failed" if enforced else "caution", "word": f"No answer ({why})"}


def _checks_cell(sc) -> str:
    """The checks that failed the verdict, then the warn-only ones."""
    if not isinstance(sc, dict):
        return ""
    strs = lambda k: [str(x) for x in sc.get(k) or [] if isinstance(x, str)] if isinstance(sc.get(k), list) else []  # noqa: E731
    return "; ".join([*strs("failed"), *(f"{w} (warning)" for w in strs("warnings"))])


def _rel_in_run(uri, prefix: str, names: set[str]) -> str | None:
    """s3://<bucket>/<prefix><rel> → rel (listed ones only)."""
    key = uri.split("/", 3)[3] if isinstance(uri, str) and uri.startswith("s3://") and uri.count("/") >= 3 else ""
    rel = key[len(prefix) :] if prefix and key.startswith(prefix) else ""
    return rel if rel in names else None


def _clip_file(uri, buckets: dict) -> dict | None:
    """The input clip's file by bucket alias, only for a video under its bucket's prefixes.INPUT_VIDEO_PREFIXES."""
    if not isinstance(uri, str) or not uri.startswith("s3://") or uri.count("/") < 3:
        return None
    bucket, key = uri[5:].split("/", 1)
    where = buckets.get(bucket)
    if not (key.startswith(prefixes.INPUT_VIDEO_PREFIXES.get(where, ())) and prefixes.kind_of(key) == "video"):
        return None
    label = "input clip" if key.startswith("clips/") else "scenario preview"
    return {"b": where, "key": key, "button": "Play input", "label": label}


# run.json clips_window: "<clip_id>: <what>" per clip, joined by "; ". <what> is clip_window.py describe or as_is
_CW = repo.load("scripts/clip_window.py")
_SCENE_ENTRY = re.compile(r"([A-Za-z0-9_.-]{1,200}): (.{1,300})")
_SECONDS = r"(\d{1,6}(?:\.\d{1,3})?)"
_SCENE = re.compile(rf"{_SECONDS} s, {_SECONDS}-{_SECONDS} s of the drive, clips? (\d{{6}})(?:-(\d{{6}}))?")
_AS_IT_IS = ("the clip as it is", "as it is (not a clip of the data lake)")


def _scene_said(doc, cid: str) -> str | None:
    """clips_window's words for clip cid. None for the clip as it is or no scene."""
    params = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
    raw = params.get("clips_window")
    if not isinstance(raw, str) or not cid:
        return None
    said = next((m[2] for part in raw.split("; ") if (m := _SCENE_ENTRY.fullmatch(part)) and m[1] == cid), None)
    return None if said is None or said.startswith(_AS_IT_IS[0]) or said == _AS_IT_IS[1] else said


def clip_in_scene(doc, cid: str, uri) -> dict | None:
    """Where a Transfer sample's clip sits in the scene that the run used, in seconds. Clip k of window L is
    [k·L, (k+1)·L) of the drive. {}: the scene does not read or hold the clip, so the output is not that clip. None:
    the input is the clip itself, or no scene is recorded."""
    said = _scene_said(doc, cid)
    if said is None:
        return None
    m, p = _SCENE.fullmatch(said), _CW.parse(uri) if isinstance(uri, str) else None
    if not m or not p:
        return {}
    length, a, first, last = float(m[1]), float(m[2]), int(m[4]), int(m[5] or m[4])
    start, end = p["clip"] * p["window"] - a, (p["clip"] + 1) * p["window"] - a
    if not (length > 0 and first <= p["clip"] <= last and end > 0 and start < length):
        return {}
    return {"scene_s": length, "start_s": max(0.0, start), "end_s": min(length, end)}


def scene_clips(doc, cid: str, uri, buckets: dict) -> list[dict] | None:
    """The data-lake clips that a Transfer sample's scene joined, [{b, key, from, at, to}] in s, which the run page
    plays beside the output. Only clips that run.json inputs names as read. None when one does not play here, or no
    scene is recorded."""
    said = _scene_said(doc, cid)
    m = _SCENE.fullmatch(said) if said else None
    p = _CW.parse(uri) if isinstance(uri, str) else None
    if not m or not p:
        return None
    length, a, first, last = float(m[1]), float(m[2]), int(m[4]), int(m[5] or m[4])
    inputs = doc.get("inputs") if isinstance(doc, dict) and isinstance(doc.get("inputs"), list) else []
    read = {
        e.get("uri") for e in inputs if isinstance(e, dict) and e.get("name") in (f"clip:{cid}", f"scene-clip:{cid}")
    }
    w, out = p["window"], []
    for k in range(first, last + 1):
        at, to = max(0.0, k * w - a), min(length, (k + 1) * w - a)
        f = _clip_file(_CW.clip_uri(p, k), buckets) if _CW.clip_uri(p, k) in read else None
        if not f or to <= at:
            return None
        out.append(
            {
                "b": f["b"],
                "key": f["key"],
                "from": round(max(0.0, a - k * w), 3),
                "at": round(at, 3),
                "to": round(to, 3),
            }
        )
    return out or None


def scene_span(sc: dict) -> str:
    if not sc:
        return "a part of the scene that the output shows"
    g = lambda v: f"{round(v, 1):g}"  # noqa: E731
    return f"{g(sc['start_s'])}–{g(sc['end_s'])} s of the {g(sc['scene_s'])} s scene that the output shows"


# The input videos that Output can play (finish_results' rule), and why none plays
INPUT_VIDEOS_MAX = 6
INPUT_SAY = {
    "restricted": "Its input video is an original in the restricted bucket, and an original never plays here",
    "hf": "Its input clip is on Hugging Face, not in your buckets, so it does not play here",
    "outside": "Its input video is not under clips/ or a scenario preview, and only those input videos play here",
    "bucket": "Its input video is in a bucket that this page does not read",
    "other": "Its input is not a video (a scene, an NCore sequence or another file): Lineage lists it",
    "none": "The run records no input",
    "no_record": "Without run.json, the input of the run cannot be traced",
}


def input_videos(doc, where: str, prefix: str, names: set[str], buckets: dict) -> dict:
    """The input videos that a run's Output can play: its own inputs/, then run.json's under
    prefixes.INPUT_VIDEO_PREFIXES. Each key passes check_key, and /api/object checks it again."""
    found: list[dict] = []
    why: set[str] = set()

    def add(b: str, key: str) -> None:
        try:
            prefixes.check_key(b, key)
        except Exception:  # noqa: BLE001  a key that the reads refuse does not play
            why.add("outside")
            return
        if {"b": b, "key": key} not in found:
            found.append({"b": b, "key": key})

    for rel in sorted(names):
        if rel.startswith("inputs/") and rel.count("/") == 1 and prefixes.kind_of(rel) == "video":
            add(where, prefix + rel)
    doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else None
    for e in (x for x in _inputs(doc) if isinstance(x, dict)):
        uri, name = str(e.get("uri") or ""), str(e.get("name") or "").split(":", 1)[0]
        if name == "scene-clip":
            continue  # another clip of a Transfer clip's scene: that clip plays once
        m = re.fullmatch(r"s3://([^/]+)/(.+)", uri)
        alias, key = (buckets.get(m.group(1)), m.group(2)) if m else (None, "")
        video = prefixes.kind_of(key) == "video" if m else False
        if alias == where and key.startswith(prefix):
            continue  # the run's own folder: its listing above
        if not (video or name in ("clip", "video", "original")):
            why.add("other")  # a scene, an NCore sequence, a model, a folder of clips
        elif uri.startswith("hf://"):
            why.add("hf")
        elif not alias:
            why.add("bucket")
        elif alias == "restricted":
            why.add("restricted")
        elif (
            video
            and key.startswith(prefixes.INPUT_VIDEO_PREFIXES.get(alias, ()))
            and ".." not in key
            and not _VALUE_CTRL.search(key)
        ):
            add(alias, key)
        else:
            why.add("outside" if video else "other")
    shown = found[:INPUT_VIDEOS_MAX]
    say = next((k for k in ("restricted", "hf", "outside", "bucket", "other") if k in why), "none")
    note = None if found else INPUT_SAY["no_record" if doc is None else say]
    return {"videos": shown, "more": len(found) - len(shown), "note": note}


# NCORE_OUT=1: ncore/<preset>/<stem>/checks.json (ncore_from_mp4.py). `data sync-ncore` copies a PASS in the
# operator's terminal: this page does not copy
NCORE_OUT_READ = 16
_NCORE_OUT_CHECKS = re.compile(r"ncore/([^/]+)/([^/]+)/checks\.json")


def more_ncore_out(names: set[str]) -> list[str]:
    return sorted(n for n in names if _NCORE_OUT_CHECKS.fullmatch(n))[:NCORE_OUT_READ]


def _ncore_out_block(docs: dict, ctx: dict) -> dict | None:
    names = ctx.get("names") or set()
    keys = more_ncore_out(names)
    if not keys:
        return None
    items = []
    # NCORE_OUT=1 is one sequence: a row per preset. The name adds <stem> when a preset comes twice
    presets = [_NCORE_OUT_CHECKS.fullmatch(k).group(1) for k in keys]
    for k in keys:
        preset, stem = _NCORE_OUT_CHECKS.fullmatch(k).groups()
        c, log = docs.get(k), f"ncore/{preset}/{stem}.log"
        name = preset if presets.count(preset) == 1 else f"{preset}/{stem}"
        files = [{"name": k, "button": "Checks", "label": "checks.json"}] + (
            [{"name": log, "button": "Log", "label": "conversion log"}] if log in names else []
        )
        if not _ok_doc(c):
            items.append(
                {"name": name, "status": {"kind": "unknown", "word": "Not readable"}, "cells": [""], "files": files}
            )
            continue
        reasons = (
            [str(r) for r in c.get("reasons") or [] if isinstance(r, str)] if isinstance(c.get("reasons"), list) else []
        )
        verdict = c.get("verdict")
        # FAIL is a negative verdict (⊘), not a failure (×)
        st = {"PASS": {"kind": "ok", "word": "Passed"}, "FAIL": {"kind": "negative", "word": "Did not pass"}}.get(
            verdict, {"kind": "unknown", "word": "No verdict"}
        )
        # table text is cut at 120 characters: the first reason and a count
        note = (
            reasons[0] + (f" (+{len(reasons) - 1} more in checks.json)" if len(reasons) > 1 else "") if reasons else ""
        )
        items.append(
            {
                "name": name,
                "status": st,
                "cells": [_clean(c.get("sequence_id") or "", 120)],
                "files": files,
                **({"note": note} if note else {}),
            }
        )
    kinds = {i["status"]["kind"] for i in items}
    passed = sum(1 for i in items if i["status"]["kind"] == "ok")
    status = (
        {"kind": "negative", "word": f"{len(items) - passed} of {len(items)} did not pass"}
        if "negative" in kinds
        else {"kind": "unknown", "word": "Not all read"}
        if "unknown" in kinds
        else {"kind": "ok", "word": f"{passed} passed"}
    )
    rid = _run_id(ctx)
    region = ctx.get("region") or ""
    block = {
        "title": "NCore sequences (NCORE_OUT=1)",
        "status": status,
        "columns": ["Preset", "Sequence ID"],
        "items": items,
        "about": [f"Checks read for the first {NCORE_OUT_READ} sequences: Files lists the rest"]
        if len([n for n in names if _NCORE_OUT_CHECKS.fullmatch(n)]) > NCORE_OUT_READ
        else [],
    }
    if passed and re.fullmatch(r"[A-Za-z0-9._-]+", rid) and re.fullmatch(_REGION_PAT, region):
        block["notes"] = [
            "To use a PASS sequence in NuRec, copy it to datasets/ncore/ in a terminal (add --preset "
            "<preset> for one preset); this page does not copy it"
        ]
        # a Cosmos 3 transfer-mode run is cosmos3/<run-id>, not transfer/<run-id>
        stage = (run_folder_of(ctx.get("prefix")) or {}).get("stage") or "transfer"
        block["commands"] = [
            as_profile(hints.cmd(["data", "sync-ncore", f"{stage}/{rid}"], region=region), aws_profile())
        ]
    return block


def _ncore_out_status(status: dict, block: dict | None) -> dict:
    """A sequence that did not pass fails the run (the runner stops on FAIL), also when the video lamp is ok: ⊘."""
    if block and block["status"]["kind"] == "negative" and status.get("kind") in ("ok", "idle"):
        return {"kind": "negative", "word": block["status"]["word"].replace("did not pass", "sequences did not pass")}
    return status


def more_transfer(docs: dict, names: set[str]) -> list[str]:
    """The listed files to read: scores (up to SCORES_READ), specs and NCore checks."""
    s = docs.get("summary.json")
    samples = s.get("samples") if isinstance(s, dict) and isinstance(s.get("samples"), list) else []
    out: list[str] = []
    for x in samples:
        n = f"scores/{x.get('preset')}/{x.get('clip_id')}_{x.get('preset')}.json" if isinstance(x, dict) else ""
        if n in names and n not in out:
            out.append(n)
    # The spec that ran, for a preset whose samples record no conditions: its first sample's
    specs: list[str] = []
    for x in samples:
        if not isinstance(x, dict) or isinstance(x.get("conditions"), dict):
            continue
        p = x.get("preset")
        n = f"outputs/{p}/{x.get('clip_id')}_{p}.json"
        if n in names and not any(k.startswith(f"outputs/{p}/") for k in specs):
            specs.append(n)
    return out[:SCORES_READ] + specs[:8] + more_ncore_out(names)


def read_transfer(docs: dict, ctx: dict) -> dict:
    """`launch transfer`'s summary.json (one run) or `pipeline summary`'s summary (a Map execution)."""
    s = docs.get("summary.json")
    if not isinstance(s, dict) or s.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("summary.json")]}
    if "samples_total" in s or isinstance(s.get("jobs"), list):
        return _transfer_batch(s, ctx)
    return _transfer_run(s, docs, ctx)


_SEE_LOG = re.compile(r"\(see ([^()\s]+\.log)\)")
# A file name in a check's reason ("(THIRD_PARTY_LICENSES.md)"): the page names no repository file
_FILE_REF = re.compile(r"\s*\([^()]*\.md\)")


def _checks_on_off(checks) -> tuple[str | None, str | None]:
    """quality_gate.py's checks as two facts: those that ran, and those that did not with their reasons."""
    on, off = [], []
    for k, v in checks.items() if isinstance(checks, dict) else ():
        if not isinstance(v, str):
            continue
        name, (state, _, why) = str(k).replace("_", " "), v.partition(":")
        why = _FILE_REF.sub("", why).strip()
        if state.strip() == "off":
            off.append(f"{name} ({why})" if why else name)
        else:
            on.append(name if state.strip() == "on" and not why else f"{name} {v}")
    return (", ".join(on) or None), ("; ".join(off) or None)


def _sample_words(total: int, ok: int, a: int, r: int, d: int, blocked: int, gated: bool) -> str:
    """Transfer samples by outcome, in the run head's words. A blocked sample is no failure of its own"""
    failed = total - ok
    return ", ".join(
        [
            *([_verdict_counts(a, r, d)] if gated else [f"{ok} succeeded"] if failed else []),
            *([f"{blocked} blocked by the guardrail"] if blocked else []),
            *([f"{failed - blocked} failed"] if failed - blocked else []),
        ]
    )


def _transfer_run(s: dict, docs: dict, ctx: dict) -> dict:
    names, prefix, buckets = ctx.get("names") or set(), ctx.get("prefix") or "", ctx.get("buckets") or {}
    samples = [x for x in s.get("samples") or [] if isinstance(x, dict)] if isinstance(s.get("samples"), list) else []
    qg = s.get("quality_gate") if isinstance(s.get("quality_gate"), dict) else None
    gr = s.get("guardrails") if isinstance(s.get("guardrails"), dict) else {}
    qst = qg.get("status") if qg is not None and isinstance(qg.get("status"), str) else None
    ran = qst in ("ok", "degraded", "failed")
    verdicts = [x.get("verdict") for x in samples]
    a, r, d = verdicts.count("accept"), verdicts.count("reject"), verdicts.count("degraded")
    total, failed = len(samples), sum(1 for x in samples if x.get("ok") is not True)
    gated = any(isinstance(v, str) and v for v in verdicts)
    n_blocked = sum(1 for x in samples if x.get("ok") is not True and x.get("guardrail") == "blocked")
    # All samples or the gate failed: ×. The gate accepted nothing: ⊘, its samples ran and the gate said no
    if not total:
        status = {"kind": "caution", "word": "No samples"}
    else:
        kind = (
            "failed"
            if failed == total or qst == "failed"
            else "negative"
            if not a and r
            else "caution"
            if failed or r or d or gr.get("effective") != "on" or qst == "degraded"
            else "ok"
        )
        # With failed samples, what a consumer can use first, then each reason apart: a guardrail block is no reject
        blocked = sum(1 for x in samples if x.get("ok") is not True and x.get("guardrail") == "blocked")
        usable = sum(1 for x in samples if x.get("ok") is True and (not gated or x.get("verdict") == "accept"))
        word = (
            " · ".join(
                [
                    f"{usable} of {total} usable",
                    *([f"{r} rejected"] if gated and r else []),
                    *([f"{d} degraded"] if gated and d else []),
                    *([f"{blocked} blocked by the guardrail"] if blocked else []),
                    *([f"{failed - blocked} failed"] if failed - blocked else []),
                ]
            )
            if failed
            else _verdict_counts(a, r, d)
            if gated
            else f"{total} sample{'s' if total != 1 else ''}"
        )
        status = {"kind": kind, "word": word}
    presets = (
        [str(p) for p in s.get("presets") or [] if isinstance(p, str)] if isinstance(s.get("presets"), list) else []
    )
    mv = s.get("multiview") if isinstance(s.get("multiview"), dict) else None
    views = (
        [str(v) for v in mv.get("views") or [] if isinstance(v, str)]
        if mv and isinstance(mv.get("views"), list)
        else []
    )
    eff = gr.get("effective")
    facts = [
        [
            "Samples",
            # the head says the verdict counts when none failed
            f"{total}: {_sample_words(total, total - failed, a, r, d, n_blocked, gated)}" if failed else str(total),
        ],
        ["Model", "Cosmos (Transfer 2.5)"],
        ["Presets", ", ".join(presets) or None],
        # the warning gives the degraded reason
        [
            "Quality gate",
            None
            if qg is None
            else GATE_STATES["ok"]
            if qst == "ok"
            else GATE_STATES.get(qst or "", _clean(qst or "?", 40))
            + (
                f": {qg['reason']}"
                if isinstance(qg.get("reason"), str) and qg["reason"] and qst not in ("degraded", "failed")
                else ""
            ),
        ],
        ["Gate mode", _gate_mode(qg) if ran else None],
        ["Checks on", _checks_on_off(qg.get("checks"))[0] if ran else None],
        ["Checks off", _checks_on_off(qg.get("checks"))[1] if ran else None],
        [
            "Guardrails",
            "On: every sample's evidence shows the Cosmos guardrail ran"
            if eff == "on"
            else "Not verified: some sample has no evidence that the Cosmos guardrail ran"
            if eff == "not_verified"
            else _clean(eff, 40)
            if eff
            else None,
        ],
        [
            "Resumed",
            f"{_count(s.get('resumed'))} sample(s) restored from an earlier attempt"
            if _count(s.get("resumed"))
            else None,
        ],
        ["Multiview", f"{len(views)} views: {', '.join(views)}" if views else None],
    ]
    warnings, notes = [], []
    if eff and eff != "on":
        warnings.append(
            "The Cosmos guardrail is not verified on every sample, so the run fails: see each sample's error "
            "and the evidence logs"
        )
    if qst == "degraded":
        warnings.append(
            f"The quality gate is degraded ({_clean(qg.get('reason') or 'no reason given', 200)}): a "
            "degraded video was not scored by every check and is never accepted"
        )
    elif qst == "failed":
        warnings.append(_gate_failed(qg))
    rows, scored, any_checks = [], 0, False
    # quality_gate.py ENFORCE_ATTRIBUTE: a different answer is a reject
    attr_enforced = (
        ran
        and qg.get("enforce_attribute") is True
        and isinstance(qg.get("checks"), dict)
        and qg["checks"].get("attribute") == "on"
    )
    # the gate's limit in the heading (higher passes)
    th = (
        _finite((qg.get("thresholds") or {}).get("hallucination"))
        if ran and isinstance(qg.get("thresholds"), dict)
        else None
    )
    # a no-break space: a stacked label never wraps inside the limit
    hall = f"Hallucination (≥\N{NO-BREAK SPACE}{th:g})" if th is not None else "Hallucination"
    for x in samples:
        cid, preset = str(x.get("clip_id") or ""), str(x.get("preset") or "")
        sname = f"scores/{preset}/{cid}_{preset}.json"
        sc = docs.get(sname)
        sc = sc if isinstance(sc, dict) and not sc.get("_unreadable") else None
        scored += sc is not None
        checks = sc.get("checks") if sc and isinstance(sc.get("checks"), dict) else {}
        files = []
        out = _rel_in_run(x.get("output"), prefix, names)
        if out:
            files.append(
                {
                    "name": out,
                    "button": "Play output",
                    "label": "rejected output" if out.startswith("rejected/") else "output",
                }
            )
        inp = f"inputs/{cid}.mp4"
        clip = (
            {"name": inp, "button": "Play input", "label": "input"}
            if inp in names
            else _clip_file(x.get("clip"), buckets)
        )
        # The output is the scene (CLIPS_SECONDS), not the clip: the clip plays on its own, never beside the output, and
        # the row says which part of the scene it is. The scene's clips play beside the output
        scene = clip_in_scene(ctx.get("doc"), cid, x.get("clip")) if clip and inp not in names else None
        if clip and scene is not None:
            clip["button"] = "Play clip"
            joined = scene_clips(ctx.get("doc"), cid, x.get("clip"), buckets) if out else None
            if joined:
                files[0]["scene"] = joined
        if clip:
            files.append(clip)
        if sname in names and sc is None:  # beyond SCORES_READ or unreadable: the operator opens it
            files.append({"name": sname, "button": "Scores", "label": "scores"})
        # The log that an error names becomes Read log when listed
        seen_log = _SEE_LOG.search(x["error"]) if isinstance(x.get("error"), str) else None
        if seen_log and seen_log.group(1) in names:
            files.append({"name": seen_log.group(1), "button": "Read log", "label": "log"})
        # the error without the log's path when Read log opens it
        err = x.get("error") if isinstance(x.get("error"), str) else ""
        if seen_log and seen_log.group(1) in names:
            err = _SEE_LOG.sub("", err).strip()
        hs = checks.get("hallucination") if isinstance(checks.get("hallucination"), dict) else {}
        hv = _finite(hs.get("score"))
        why = _checks_cell(sc)
        any_checks = any_checks or bool(why)
        note = "; ".join(
            n
            for n in (
                err,
                why,
                f"the clip is {scene_span(scene)}" if scene is not None else "",
                "restored from an earlier attempt" if x.get("resumed") is True else "",
            )
            if n
        )
        rows.append(
            {
                "name": cid,
                "files": files,
                **({"note": note} if note else {}),
                "verdict": x.get("verdict"),
                "ok": x.get("ok") is True,
                "blocked": x.get("ok") is not True and x.get("guardrail") == "blocked",
                "cols": {
                    "Preset": preset,
                    "Verdict": lamp_of(x.get("verdict"), VERDICT_LAMP, ("idle", "Not gated")),
                    hall: f"{hv:.2f}" if hv is not None else "",
                    "Guardrail": lamp_of(x.get("guardrail"), GUARDRAIL_LAMP, ("unknown", "?")),
                    "Attribute": _attribute_cell(checks.get("attribute"), attr_enforced),
                },
            }
        )
    # 2 to PRESET_TABLES presets: one table each, without a Preset column, so it fits the panel width
    own = list(dict.fromkeys(rw["cols"]["Preset"] for rw in rows))
    split = 1 < len(own) <= PRESET_TABLES

    # The same columns in every preset table, so that stacked tables line up
    def table_of(rs: list[dict]) -> dict:
        cols = [
            "Clip",
            *(["Preset"] if len(own) > 1 and not split else []),
            *(["Verdict"] if ran or gated else []),
            *([hall] if any(rw["cols"][hall] for rw in rows) else []),
            "Guardrail",
            *(["Attribute"] if any(rw["cols"]["Attribute"] for rw in rows) else []),
        ]
        return {
            "columns": cols,
            "items": [
                {k: v for k, v in rw.items() if k not in ("cols", "verdict", "ok", "blocked")}
                | {"cells": [rw["cols"][c] for c in cols[1:]]}
                for rw in rs
            ],
        }

    def preset_status(rs: list[dict]) -> dict:
        vs = [rw["verdict"] for rw in rs]
        a_, r_, d_ = vs.count("accept"), vs.count("reject"), vs.count("degraded")
        bad = sum(1 for rw in rs if not rw["ok"])
        blk = sum(1 for rw in rs if rw["blocked"])
        words = _sample_words(len(rs), len(rs) - bad, a_, r_, d_, blk, bool(a_ + r_ + d_))
        if not a_ + r_ + d_:
            return {
                "kind": "failed" if bad == len(rs) else "caution" if bad else "ok",
                "word": words if bad else f"{len(rs)} sample{'s' if len(rs) != 1 else ''}",
            }
        kind, _w = _gate_outcome(a_, r_, d_)
        return {"kind": "caution" if bad and kind == "ok" else kind, "word": words}

    tables = (
        [
            {"title": p, "status": preset_status(rs), **table_of(rs)}
            for p in own
            if (rs := [rw for rw in rows if rw["cols"]["Preset"] == p])
        ]
        if split
        else []
    )
    top = {"columns": [], "items": []} if split else table_of(rows)
    listed = sum(1 for x in samples if f"scores/{x.get('preset')}/{x.get('clip_id')}_{x.get('preset')}.json" in names)
    about = []
    if ran or gated:
        about.append(
            "The verdict is the quality gate's, from each sample's scores file: a sample without one was not gated "
            "(no output, or the gate did not run). A consumer takes the samples whose verdict is accept; rejected "
            "outputs are in rejected/"
        )
    if any_checks:
        about.append(
            "Under a clip: the checks that failed its verdict, and those that only warned (a check without a "
            "threshold, or the attribute check while it is not enforced)"
        )
    if listed > scored:
        notes.append(
            f"Checks and attribute answers are read for the first {SCORES_READ} samples: Scores opens the rest"
        )
    if views:
        about.append(
            "Play output shows the grid of the views; each view's video is next to it in Files (outputs/<preset>/)"
        )
    logs = (
        [rel for u in gr.get("evidence") or [] if (rel := _rel_in_run(u, prefix, names))]
        if isinstance(gr.get("evidence"), list)
        else []
    )
    blocks = []
    if logs or "quality-gate.log" in names:
        # Open when a sample warned or failed: the head's reason points at "the evidence logs"
        blocks.append(
            {
                "title": "Evidence and logs",
                "columns": ["Log", "Shows"],
                **({"open": True} if warnings or failed else {}),
                "items": [
                    # from its preset on: a cut on a phone keeps the part that tells the logs apart
                    {
                        "name": rel,
                        "short": rel.removeprefix("outputs/"),
                        "cells": ["The Cosmos guardrail's lines for each sample"],
                        "files": [rel],
                    }
                    for rel in logs
                ]
                + (
                    [
                        {
                            "name": "quality-gate.log",
                            "cells": ["The quality gate's setup, scoring and decisions"],
                            "files": ["quality-gate.log"],
                        }
                    ]
                    if "quality-gate.log" in names
                    else []
                ),
            }
        )
    # A warn-only gate's accept means "no enforced check failed": it does not change the result
    nco = _ncore_out_block(docs, ctx)
    return {
        "status": _ncore_out_status(status, nco),
        "verdict": ran and gate_enforced(qg) and gated,
        "facts": [[k, v] for k, v in facts if v is not None],
        **top,
        "blocks": tables + [b for b in (nco,) if b] + blocks,
        "warnings": warnings,
        "notes": notes,
        "about": about,
        "variant": _variant(samples, ctx.get("doc") or {}, presets, docs),
    }


def _spec_conditions(spec) -> dict:
    """The spec file that ran, in the form of a sample's conditions."""
    if not isinstance(spec, dict) or spec.get("_unreadable"):
        return {}
    return {
        "prompt": spec.get("prompt"),
        "negative_prompt": spec.get("negative_prompt"),
        "controls": {k: spec[k] for k in ("edge", "depth", "vis", "seg") if isinstance(spec.get(k), dict)},
        "guidance": spec.get("guidance"),
        "seed": spec.get("seed"),
        "num_steps": spec.get("num_steps", spec.get("steps")),
    }


def _variant(samples: list[dict], doc: dict, presets: list[str], docs: dict | None = None) -> dict:
    """What made the variant, from the run's own records only: the checkout's preset files can differ from what ran.
    Each preset takes its first sample's conditions, and what they leave empty from the spec file that ran."""
    params = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
    model = run_model(doc)
    out = []
    for name in presets[:8]:
        c = next(
            (x["conditions"] for x in samples if x.get("preset") == name and isinstance(x.get("conditions"), dict)),
            None,
        )
        spec = _spec_conditions(
            next((v for k, v in (docs or {}).items() if k.startswith(f"outputs/{name}/") and k.endswith(".json")), None)
        )
        # the spec file records a seed or steps that the framework chose
        c = {**spec, **{k: v for k, v in c.items() if v is not None}} if c is not None else spec
        ctl = c.get("controls") if isinstance(c.get("controls"), dict) else {}
        weights = [
            f"{k} {v['control_weight']:g}{_control_from(k, v, params)}"
            for k, v in ctl.items()
            if isinstance(v, dict) and isinstance(v.get("control_weight"), (int, float))
        ]
        num = lambda k: c[k] if isinstance(c.get(k), (int, float)) and not isinstance(c.get(k), bool) else None  # noqa: E731
        out.append(
            {
                "name": name,
                "prompt": c.get("prompt") if isinstance(c.get("prompt"), str) else None,
                "negative": c.get("negative_prompt") if isinstance(c.get("negative_prompt"), str) else None,
                "controls": ", ".join(weights) or None,
                "guidance": num("guidance"),
                "seed": num("seed"),
                "steps": num("num_steps"),
            }
        )
    return {"model": model, "presets": out}


def _control_from(kind: str, ctl: dict, params: dict) -> str:
    """Where a control video came from, as run_transfer.sh records it. Without a control_path: the input video."""
    path = ctl.get("control_path") if isinstance(ctl.get("control_path"), str) else ""
    if kind == "multiview":
        src = {"lidar": "LiDAR", "s3": "control videos"}.get(params.get("mv_control"))
    elif kind == "depth" and (params.get("ncore_control") in ("lidar", "both") or path.endswith(".lidar.mp4")):
        src = "LiDAR"
    else:
        src = "input video"
    return f" ({src})" if src else ""


def _transfer_batch(s: dict, ctx: dict) -> dict:
    """`pipeline summary` (transfer_spec.py aggregate): counts, the gate, the search, jobs and ranked samples."""
    lst = lambda k: [x for x in s.get(k) or [] if isinstance(x, dict)] if isinstance(s.get(k), list) else []  # noqa: E731
    jobs, samples = lst("jobs"), lst("samples")
    ex = s.get("execution") if isinstance(s.get("execution"), dict) else {}
    name = ex.get("name") if isinstance(ex.get("name"), str) and _TRANSFER_EXECUTION.match(ex["name"]) else None
    total, ok = _count(s.get("samples_total")), _count(s.get("samples_ok"))
    a, r, d, blocked = (
        _count(s.get(k)) or 0 for k in ("samples_accepted", "samples_rejected", "samples_degraded", "samples_blocked")
    )
    enforced = s.get("quality_gate_enforced") is True
    gated = a + r + d
    if not total:
        status = {"kind": "caution", "word": "No samples"}
    else:
        bad = total - (ok or 0)
        parts = [f"{bad} of {total} failed"] if bad else []
        parts += [_verdict_counts(a, r, d)] if gated else [] if bad else [f"{total} samples"]
        # ⊘ when the gate accepted none of the samples that ran
        kind = "failed" if bad == total else "negative" if not a and r else "caution" if bad or r or d else "ok"
        status = {"kind": kind, "word": ", ".join(parts)}

    def child(j) -> dict | None:
        # <execution name>-<i>, only for a job that left run.json or summary.json: one with neither mostly has no folder
        rid = (
            j.get("run_id")
            if isinstance(j.get("run_id"), str) and prefixes.RUN_ID.fullmatch(j["run_id"])
            else f"{name}-{j['job']}"
            if name and _count(j.get("job")) is not None and isinstance(j.get("summary"), dict)
            else None
        )
        return {"b": "gpu", "dir": "transfer", "run_id": rid} if rid else None

    by_job = {_count(j.get("job")): child(j) for j in jobs}
    search = s.get("search") if isinstance(s.get("search"), dict) else {}
    srun = (
        search.get("run") if isinstance(search.get("run"), str) and prefixes.RUN_ID.fullmatch(search["run"]) else None
    )
    what = (
        f"“{search['query']}”"
        if isinstance(search.get("query"), str) and search["query"]
        else f"clips like {search['example']}"
        if isinstance(search.get("example"), str) and search["example"]
        else None
    )
    how = ", ".join(
        x
        for x in (
            f"mode {search['mode']}" if search.get("mode") else "",
            f"top {search['k']}" if search.get("k") else "",
        )
        if x
    )
    facts = [
        ["Execution", f"{name}, {str(ex.get('status') or '?').replace('_', ' ').capitalize()}" if name else None],
        ["Samples", f"{ok} of {total} succeeded" if total else None],
        [
            "Verdicts",
            (_verdict_counts(a, r, d) + (f", {total - gated} not gated" if total and total > gated else ""))
            if gated
            else "None: no job's quality gate ran"
            if total
            else None,
        ],
        ["Blocked by the guardrail", str(blocked) if blocked else None],
        [
            "Gate mode",
            "Enforced in every job"
            if enforced
            else "Not enforced in every job: a job without a threshold, or without summary.json, rejects nothing, so its "
            "accept means no enforced check failed"
            if gated
            else None,
        ],
        ["Search", (what or "") + (f" ({how})" if how else "") if what or how else None],
    ]
    if srun:
        # linked only when in the UI's data-lake region
        here = search.get("region") == ctx.get("lake_region")
        facts.append(
            ["Search run", srun, {"b": "lake", "dir": "search-query", "run_id": srun}]
            if here
            else ["Search run", f"{srun} in {_clean(search.get('region') or '?', 30)}"]
        )
    if isinstance(s.get("attribution"), str):
        facts.append(["Attribution", s["attribution"]])
    ranked = any(_count(x.get("rank")) for x in samples)
    columns = ["Clip", *(["Rank", "Score"] if ranked else []), "Preset", *(["Verdict"] if gated else []), "Guardrail"]
    order = sorted(
        samples, key=lambda x: (_count(x.get("rank")) is None, _count(x.get("rank")) or 0, _count(x.get("job")) or 0)
    )
    items = []
    for x in order:
        cells = [
            *([str(_count(x.get("rank")) or ""), _g4(_finite(x.get("score")))] if ranked else []),
            str(x.get("preset") or ""),
            *([lamp_of(x.get("verdict"), VERDICT_LAMP, ("idle", "Not gated"))] if gated else []),
            lamp_of(x.get("guardrail"), GUARDRAIL_LAMP, None),
        ]
        link = by_job.get(_count(x.get("job")))
        items.append(
            {
                "name": str(x.get("clip_id") or x.get("clip") or ""),
                "cells": cells,
                **({"link": link} if link else {}),
                **({"note": x["error"]} if isinstance(x.get("error"), str) and x["error"] else {}),
            }
        )
    job_items = []
    for j in jobs:
        sm = j.get("summary") if isinstance(j.get("summary"), dict) else None
        rc = j.get("rc") if isinstance(j.get("rc"), int) and not isinstance(j.get("rc"), bool) else None
        lamp = (
            {"kind": "caution", "word": "No summary.json"}
            if sm is None
            else {"kind": "ok", "word": "Succeeded"}
            if rc == 0
            else {"kind": "unknown", "word": "No exit code"}
            if rc is None
            else {"kind": "failed", "word": f"Exit {rc}"}
        )
        kind = str(j.get("instance_type") or "") + (" (Spot)" if j.get("market") == "spot" else "")
        dur = j.get("duration_s")
        clips = j.get("clips") if isinstance(j.get("clips"), list) else []
        job_items.append(
            {
                "name": f"Job {j.get('job')}",
                "status": lamp,
                "cells": [
                    kind,
                    str(len(clips)) if clips else "",
                    f"{_count(sm.get('succeeded'))} of {_count(sm.get('total'))}" if sm else "",
                    lamp_of(sm.get("quality_gate"), QG_STATUS_LAMP, None) if sm else "",
                    _secs(str(dur)) if isinstance(dur, int) and not isinstance(dur, bool) else "",
                ],
                **({"link": by_job[_count(j.get("job"))]} if by_job.get(_count(j.get("job"))) else {}),
            }
        )
    about = [
        "A consumer takes the samples whose verdict is accept (summary.json, the file the fan-out and the search "
        "chain read). Each clip's run holds its videos and scores"
    ]
    return {
        "status": status,
        "verdict": enforced and bool(gated),
        "facts": [f for f in facts if f[1] is not None],
        "columns": columns,
        "items": items,
        "about": about,
        "blocks": [
            {
                "title": "Jobs",
                "columns": ["Job", "Instance type", "Clips", "Samples ok", "Quality gate", "Duration"],
                "items": job_items,
            }
        ]
        if job_items
        else [],
    }


def line_transfer_batch(s) -> dict | None:
    """The step page's Transfer batches Result, from the summary.json counts."""
    if not isinstance(s, dict) or s.get("_unreadable") or "samples_total" not in s:
        return None
    total, ok = _count(s.get("samples_total")) or 0, _count(s.get("samples_ok")) or 0
    a, r, d = (_count(s.get(k)) or 0 for k in ("samples_accepted", "samples_rejected", "samples_degraded"))
    if not total:
        return {"kind": "caution", "word": "No samples", "text": ""}
    if not ok:
        return {"kind": "failed", "word": "None succeeded", "text": f"0 of {total}"}
    if not a + r + d:
        return (
            {"kind": "ok", "word": "Succeeded", "text": f"{total} samples"}
            if ok == total
            else {"kind": "caution", "word": "Some failed", "text": f"{ok} of {total} ok"}
        )
    kind, word = _gate_outcome(a, r, d)
    if ok < total and kind == "ok":
        kind, word = "caution", "Some failed"
    return {
        "kind": kind,
        "word": word,
        "text": _verdict_counts(a, r, d)
        + (f", {total - ok} failed" if ok < total else "")
        + ("" if s.get("quality_gate_enforced") is True else ", not all enforced"),
    }


def line_pipeline_summary(summary) -> dict | None:
    """The step page's Transfer batches Result from the pipeline record's summary: each run's status."""
    runs = summary.get("runs") if isinstance(summary, dict) else None
    if not isinstance(runs, dict) or not runs:
        return None
    ok = sum(1 for v in runs.values() if v == "succeeded")
    if ok == len(runs):
        return {"kind": "ok", "word": "Succeeded", "text": f"{ok} run{'s' if ok > 1 else ''}"}
    return {
        "kind": "failed" if not ok else "caution",
        "word": "None succeeded" if not ok else "Some failed",
        "text": f"{ok} of {len(runs)} runs succeeded",
    }


# --- Cosmos 3 (runs/cosmos3/<id>/, scripts/run_cosmos3.sh): a reader for each run.json mode
# What is made from PhysicalAI-AV and NuRec maps is confidential: no-store path, in memory only. The map alignment
# matrix and time ranges are not shown
C3 = repo.load("scripts/cosmos3/plan.py")
# guardrail_pass.py's --texts and --videos verdicts. An unknown word gets a ? lamp and its text
TEXT_PASS_LAMP = {
    "pass": ("ok", "Passed"),
    "blocked": ("caution", "Blocked"),
    "error": ("caution", "Error"),
    "not checked": ("caution", "Not checked"),
}
BLUR_LAMP = {
    "pass": ("ok", "Blurred"),
    "blocked": ("caution", "Blocked"),
    "error": ("caution", "Error"),
    "not run": ("caution", "Not run"),
}
# Guardrail coverage, and who applied the video guardrail: with joint LiDAR generation, the runner
# (docs/design/cosmos3.md D2)
COVERAGE_WORDS = {
    C3.COVERAGE_AT_PIN: "Text checks and face blur, as NVIDIA provides them, and the runner's own checks",
    C3.COVERAGE_UNKNOWN: "Not verified: the run used another framework commit, or its log does not have the pinned "
    "framework's guardrail line (docs/design/cosmos3.md D2)",
    C3.COVERAGE_TEXT: "Text checks of the prompt and of each caption; the reasoner writes text only, so no video "
    "guardrail runs",
    "none": "None: no preset passed the text pre-check, so nothing was generated",
}
GUARD_BY_WORDS = {
    "framework": "The framework, on each video it saves",
    "runner": "The runner: with LiDAR it blurs faces in every view and uploads only the blurred views",
}
QG_REASON_WORDS = {"multiview": "no quality gate ran on these multiview videos (docs/design/video-quality-gate.md)"}
# Read only for listed ones
COSMOS3_LOGS = (
    ("text-pass.json", "The text pre-check's verdict per preset (the prompt or caption itself is not kept)"),
    ("meta/setup_args-generate.json", "The framework's own record that its guardrails were on"),
    ("meta/setup_args-caption.json", "The framework's own record that its guardrails were on (captions)"),
    ("infer.log", "The generation's log; the guardrail evidence check reads it"),
    ("meta/blur-pass.json", "The runner's face blur verdict per preset"),
    ("meta/blur-pass.log", "The runner's face blur log"),
    ("meta/points.json", "The LiDAR sweeps turned into points, per preset"),
    ("meta/requests.jsonl", "The generation requests, one per preset"),
)
_CAMERA = re.compile(r"camera_[a-z0-9_]{1,60}")  # a camera of the WSM and Transfer-Auto rig (ncore_plan.VIEWS)
_REVIEW = (
    ("first", "first frame"),
    ("mid", "middle frame"),
    ("last", "last frame"),
)  # ncore_to_rds_hq.py REVIEW_FRAMES


def _shape_text(s) -> str | None:
    """ffprobe form → '189 frames, 1280 × 720 at 24 fps'"""
    if not isinstance(s, dict):
        return None
    f, w, hh, fps = _count(s.get("frames")), _count(s.get("width")), _count(s.get("height")), _finite(s.get("fps"))
    return None if None in (f, w, hh, fps) else f"{f} frames, {w} × {hh} at {fps:g} fps"


def _cosmos3_facts(s: dict, params: dict) -> tuple[list, list]:
    """Guardrail and quality-gate facts and warnings, from summary.json, else run.json params."""
    gr = s.get("guardrails") if isinstance(s.get("guardrails"), dict) else {}
    cov = gr.get("coverage") if isinstance(gr.get("coverage"), str) else params.get("guardrail_coverage")
    by = (
        gr.get("video_guardrail_by")
        if isinstance(gr.get("video_guardrail_by"), str)
        else params.get("video_guardrail_by")
    )
    qg = s.get("quality_gate") if isinstance(s.get("quality_gate"), dict) else None
    qst = qg.get("status") if qg and isinstance(qg.get("status"), str) else None
    reason = qg.get("reason") if qg and isinstance(qg.get("reason"), str) else ""
    facts = [
        ["Guardrails", COVERAGE_WORDS.get(cov, _clean(cov, 60)) if isinstance(cov, str) and cov else None],
        ["Video guardrail by", GUARD_BY_WORDS.get(by, _clean(by, 40)) if isinstance(by, str) and by else None],
        [
            "Quality gate",
            None
            if qst is None
            else GATE_STATES.get(qst, _clean(qst, 40))
            + (f": {QG_REASON_WORDS.get(reason, reason)}" if reason and qst not in ("degraded", "failed") else ""),
        ],
    ]
    if qst in ("ok", "degraded", "failed"):
        facts.append(["Gate mode", _gate_mode(qg)])
    warnings = []
    if cov == C3.COVERAGE_UNKNOWN:
        warnings.append("The guardrail coverage is not verified: check infer.log before you use the videos")
    if qst == "degraded":
        warnings.append(
            f"The quality gate is degraded ({_clean(reason or 'no reason given', 200)}): a degraded video is "
            "never accepted"
        )
    elif qst == "failed":
        warnings.append(_gate_failed(qg))
    return facts, warnings


def _cosmos3_logs(names: set[str]) -> list[dict]:
    items = [{"name": n, "cells": [what], "files": [n]} for n, what in COSMOS3_LOGS if n in names]
    return [{"title": "Evidence and logs", "columns": ["File", "Shows"], "items": items}] if items else []


# Negative prompts. NVIDIA's text is not in the repository: shown only from the run's meta/requests.jsonl
NEGATIVE_WORDS = {
    ("nvidia", "predict"): "NVIDIA's default: the requests carry none, so the framework applies its own",
    ("nvidia", "auto"): (
        "NVIDIA's Cosmos 3 (Nano Transfer-Auto) text from the framework checkout, less each preset's dropped sentences"
    ),
    ("override", "predict"): "NEGATIVE_PROMPT_S3 for every preset, in place of NVIDIA's",
    ("override", "auto"): "NEGATIVE_PROMPT_S3 for every preset, in place of NVIDIA's (nothing dropped)",
}
NEGATIVE_KEY = {"predict": C3.PREDICT_NEGATIVE_KEY, "auto": C3.AUTO_NEGATIVE_KEY}


def more_cosmos3(docs: dict, names: set[str]) -> list[str]:
    """meta/requests.jsonl, when listed: the negative prompts and what made each variant."""
    return ["meta/requests.jsonl"] if "meta/requests.jsonl" in names else []


def _preset_of(name, presets: list[str]) -> str | None:
    """The longest preset that ends a request's name, so that rain does not take night_rain's requests."""
    if not isinstance(name, str):
        return None
    return next((p for p in sorted(presets, key=len, reverse=True) if name.endswith("_" + p)), None)


def run_model(doc) -> str | None:
    """The stage's model name (stage_model, not the SigLIP helper), else the first name, or None. A fine-tuned
    checkpoint's s3:// location can be longer than stage_model takes."""
    if m := stage_model(doc):
        return m["name"]
    models = doc.get("models") if isinstance(doc, dict) and isinstance(doc.get("models"), list) else []
    return next(
        (x["name"] for x in models if isinstance(x, dict) and isinstance(x.get("name"), str) and x["name"]), None
    )


# transfer_map.py HINTS. The framework makes edge and blur from the input video; depth is the LiDAR video
VARIANT_NEGATIVE_KEY = {"transfer": "negative_prompt", "predict": C3.PREDICT_NEGATIVE_KEY}
C3_HINTS = ("edge", "blur", "depth", "seg")


def _cosmos3_variant(docs: dict, doc: dict, presets: list[str], mode: str) -> dict:
    """What made each Cosmos 3 variant: each preset's first request in meta/requests.jsonl. None where NVIDIA's
    default applies or nothing is recorded. A prediction continues the clip: it has no control."""
    reqs = docs.get("meta/requests.jsonl")
    rows = reqs.get("rows") if isinstance(reqs, dict) and isinstance(reqs.get("rows"), list) else []
    first: dict[str, dict] = {}
    for r in rows:
        p = _preset_of(r.get("name"), presets) if isinstance(r, dict) else None
        if p:
            first.setdefault(p, r)
    num = lambda d, k: (  # noqa: E731
        d[k] if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool) and math.isfinite(d[k]) else None
    )
    text = lambda d, k: d[k] if isinstance(d.get(k), str) and d[k] else None  # noqa: E731
    out = []
    for name in presets[:8]:
        r = first.get(name, {})
        controls = "None: it continues the clip" if mode == "predict" else None
        hints = []
        for k in C3_HINTS if mode == "transfer" else ():
            c = r.get(k) if isinstance(r.get(k), dict) else {}
            w = num(c, "weight")
            if w is None:
                continue
            path = c.get("control_path") if isinstance(c.get("control_path"), str) else ""
            src = "LiDAR" if path.endswith(".lidar.mp4") else "input video" if k in ("edge", "blur") else None
            hints.append(f"{k} {w:g}" + (f" ({src})" if src else ""))
        if hints:
            cg = num(r, "control_guidance")
            controls = ", ".join(hints) + (f"; control guidance {cg:g}" if cg is not None else "")
        out.append(
            {
                "name": name,
                "prompt": text(r, "prompt"),
                "negative": text(r, VARIANT_NEGATIVE_KEY[mode]),
                "controls": controls,
                "guidance": num(r, "guidance"),
                "seed": num(r, "seed"),
                "steps": num(r, "num_steps"),
            }
        )
    return {"model": run_model(doc), "presets": out}


# lidar.safetensors (lidar_points.py RANGE and INTENSITY): a range map per sweep, 128 beams by columns
_TENSOR_WORDS = {"intensity": "intensity", "range_m": "range (m)"}
_DTYPE_WORDS = {"F64": "float64", "F32": "float32", "F16": "float16"}


def _lidar_control(tensors) -> list:
    """The LiDAR control fact in words, one form for tensors of the same shape and type; the file's names in the
    title."""
    ts = [(str(k), t) for k, t in list(tensors.items())[:4] if isinstance(t, dict)] if isinstance(tensors, dict) else []
    if not ts:
        return ["LiDAR control", None]

    def form(t: dict) -> str:
        shape = [str(x) for x in t.get("shape") or []]
        dims = zip(shape, ("sweeps", "beams", "columns")) if len(shape) == 3 else ((n, "") for n in shape)
        return f"{' × '.join(f'{n} {w}'.strip() for n, w in dims)}, {_DTYPE_WORDS.get(str(t.get('dtype')), t.get('dtype'))}"

    raw = "; ".join(f"{k} {t.get('dtype')} [{', '.join(str(x) for x in t.get('shape') or [])}]" for k, t in ts)
    forms = {form(t) for _, t in ts}
    if len(forms) == 1:
        names = [_TENSOR_WORDS.get(k, k) for k, _ in ts]
        said = f"{', '.join(names[:-1])} and {names[-1]}" if len(names) > 1 else names[0]
        said = f"{said}: {forms.pop()}"
    else:
        said = "; ".join(f"{_TENSOR_WORDS.get(k, k)}: {form(t)}" for k, t in ts)
    return ["LiDAR control", said[:1].upper() + said[1:], {"title": raw}]


def _camera_fact(params: dict) -> list:
    """The Camera fact (params ncore_camera) in words, its ID in the title."""
    c = params.get("ncore_camera")
    return ["Camera", sensor_word(c), {"title": c}] if isinstance(c, str) and c else ["Camera", None]


def _negative_prompt(docs: dict, params: dict, doc: dict, presets: list[str], mode: str) -> tuple[list, dict | None]:
    """The negative prompt's fact and section, each text once with its presets. Nothing without
    negative_prompt_source."""
    src = params.get("negative_prompt_source")
    if src not in C3.NEGATIVE_SOURCES:
        return [], None
    dropped = {}
    if isinstance(params.get("negative_prompt_dropped"), str):
        try:
            v = json.loads(params["negative_prompt_dropped"])
        except ValueError:
            v = None
        dropped = (
            {k: [x for x in d if isinstance(x, str)] for k, d in v.items() if isinstance(d, list)}
            if isinstance(v, dict)
            else {}
        )
    inp = next((e for e in _inputs(doc) if isinstance(e, dict) and e.get("name") == "negative-prompt"), {})
    uri = inp.get("uri") if isinstance(inp.get("uri"), str) and inp["uri"].startswith("s3://") else None
    sha = _hex(params.get("negative_prompt_sha256"))
    vid = params.get("negative_prompt_version_id")
    vid = vid if isinstance(vid, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", vid) and vid != "None" else None
    fact = (
        NEGATIVE_WORDS[(src, mode)]
        + (f": {uri}" if src == "override" and uri else "")
        + (f", sha256 {_short(sha)}" if src == "override" and sha else "")
        + (f", version {vid}" if src == "override" and vid else "")
    )
    facts = [["Negative prompt", fact, {"copy": sha}] if sha and src == "override" else ["Negative prompt", fact]]
    reqs = docs.get("meta/requests.jsonl")
    rows = reqs.get("rows") if isinstance(reqs, dict) and isinstance(reqs.get("rows"), list) else []
    unreadable = isinstance(reqs, dict) and reqs.get("_unreadable")
    key = NEGATIVE_KEY[mode]
    texts: dict[str, str] = {}  # per-clip requests of a preset have the same text
    for r in rows:
        preset = _preset_of(r.get("name"), presets) if isinstance(r, dict) else None
        if preset and isinstance(r.get(key), str) and r[key]:
            texts.setdefault(preset, r[key])
    items = []
    for pr in dict.fromkeys([*presets, *dropped]):
        d = dropped.get(pr, [])
        text = texts.get(pr)
        cell = (
            f"{len(text):,} characters"
            if text
            else "The framework's default"
            if src == "nvidia" and mode == "predict"
            else "Not readable"
            if unreadable
            else "Not generated"
            if rows
            else "Not in the run folder"
        )
        items.append(
            {
                "name": pr,
                "cells": ["Not used" if src == "override" else _n(len(d), "sentence") if d else "None", cell],
                **({"note": polite(" ".join(d))} if d else {}),
            }
        )
    notes = [_unreadable_note("meta/requests.jsonl")] if unreadable else []
    by_text: dict[str, list[str]] = {}
    for pr, t in texts.items():
        by_text.setdefault(t, []).append(pr)
    notes += [f"Text for {', '.join(ps)}: {polite(t)}" for t, ps in by_text.items()]
    return facts, {
        "title": "Negative prompt",
        "status": {"kind": "idle", "word": "Override"} if src == "override" else {"kind": "ok", "word": "NVIDIA's"},
        "columns": ["Preset", "Dropped sentences", "Text"],
        "items": items,
        "notes": notes,
        "about": [
            "The negative prompt each request carried, from meta/requests.jsonl (the text NVIDIA's file "
            "holds at the pinned framework commit, or the NEGATIVE_PROMPT_S3 override after it passed "
            "the text pre-check). A dropped sentence is a whole sentence of NVIDIA's text that the "
            "preset's negative_prompt_drop removes (docs/design/cosmos3.md D7)"
        ],
    }


def _gate_ran(qg, samples: list[dict]) -> tuple[bool, tuple[int, int, int], bool]:
    """Whether the gate ran, the verdict counts and whether any sample has a verdict."""
    ran = isinstance(qg, dict) and qg.get("status") in ("ok", "degraded", "failed")
    verdicts = [x.get("verdict") for x in samples]
    counts = (verdicts.count("accept"), verdicts.count("reject"), verdicts.count("degraded"))
    return ran, counts, any(isinstance(v, str) and v for v in verdicts)


def _samples_status(
    total: int, failed: int, noun: str, gated: tuple[int, int, int] | None = None, caution=False, gate="enforced"
) -> dict:
    """The head lamp of a Cosmos 3 run. A clean result that no enforced gate checked is neutral: a ✓ reads as checked
    and usable."""
    if not total:
        return {"kind": "caution", "word": f"No {noun}s"}
    a, r, d = gated or (0, 0, 0)
    parts = [f"{failed} of {total} failed"] if failed else []
    parts += (
        [_verdict_counts(a, r, d)] if a + r + d else [] if failed else [f"{total} {noun}{'s' if total != 1 else ''}"]
    )
    kind = (
        "failed"
        if failed == total
        else "negative"
        if not a and r
        else "caution"
        if failed or r or d or caution
        else "ok"
    )
    if kind == "ok" and gate == "warn":
        return {"kind": "idle", "word": f"{a} of {total} kept, warn-only gate" if a else f"{parts[0]}, warn-only gate"}
    if kind == "ok" and gate == "off":
        return {"kind": "idle", "word": f"{parts[0]}, no quality gate"}
    return {"kind": kind, "word": ", ".join(parts)}


def _gate_kind(qg, ran: bool) -> str:
    """The gate argument of _samples_status: "enforced", "warn" (only a broken view rejects) or "off"."""
    return "enforced" if ran and gate_enforced(qg) else "warn" if ran else "off"


def read_cosmos3_predict(docs: dict, ctx: dict) -> dict:
    """`launch cosmos3` (mode predict): a row per sample. Play context plays the 1 s that the model saw."""
    s = docs.get("summary.json")
    if not _ok_doc(s):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("summary.json")]}
    doc = ctx.get("doc") or {}
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    names, prefix = ctx.get("names") or set(), ctx.get("prefix") or ""
    samples = [x for x in s.get("samples") or [] if isinstance(x, dict)] if isinstance(s.get("samples"), list) else []
    qg = s.get("quality_gate") if isinstance(s.get("quality_gate"), dict) else None
    ran, (a, r, d), gated = _gate_ran(qg, samples)
    total, failed = len(samples), sum(1 for x in samples if x.get("ok") is not True)
    facts, warnings = _cosmos3_facts(s, params)
    gr = s.get("guardrails") if isinstance(s.get("guardrails"), dict) else {}
    cov = gr.get("coverage") if isinstance(gr.get("coverage"), str) else params.get("guardrail_coverage")
    status = _samples_status(
        total, failed, "prediction", (a, r, d), caution=cov != C3.COVERAGE_AT_PIN, gate=_gate_kind(qg, ran)
    )
    clips = list(dict.fromkeys(str(x.get("clip_id") or "") for x in samples))
    presets = (
        [str(p) for p in s.get("presets") or [] if isinstance(p, str)] if isinstance(s.get("presets"), list) else []
    )
    end = str(params.get("context_end_s") or "")
    neg_facts, neg = _negative_prompt(docs, params, doc, presets, "predict")
    facts[:0] = [
        ["Predictions", f"{total}: {total - failed} succeeded, {failed} failed" if failed else str(total)],
        ["Presets", ", ".join(presets) or None],
        *neg_facts,
        ["Clip", clips[0] or None] if len(clips) == 1 else ["Clips", str(len(clips)) if clips else None],
        ["Context", f"the second before {end} s into the clip" if end.isdigit() else None],
        _camera_fact(params),
    ]
    many, several = len(clips) > 1, len(presets) > 1
    columns = [
        "Clip" if many else "Preset",
        *(["Preset"] if many and several else []),
        "Text check",
        *(["Verdict"] if ran or gated else []),
        "Prediction",
    ]
    items = []
    for x in samples:
        cid, preset = str(x.get("clip_id") or ""), str(x.get("preset") or "")
        files = (
            [{"name": f"inputs/{cid}.mp4", "button": "Play context", "label": "context"}]
            if f"inputs/{cid}.mp4" in names
            else []
        )
        out = _rel_in_run(x.get("output"), prefix, names)
        if out:
            files.append(
                {
                    "name": out,
                    "button": "Play prediction",
                    "label": "rejected prediction" if out.startswith("rejected/") else "prediction",
                }
            )
        cells = [
            *([preset] if many and several else []),
            lamp_of(x.get("text_pass"), TEXT_PASS_LAMP, ("unknown", "?")),
            *([lamp_of(x.get("verdict"), VERDICT_LAMP, ("idle", "Not gated"))] if ran or gated else []),
            _shape_text(x) or "",
        ]
        err = x.get("error") if isinstance(x.get("error"), str) else ""
        items.append(
            {"name": cid if many else preset, "cells": cells, "files": files, **({"note": err} if err else {})}
        )
    about = [
        "Play context plays the second of the clip the model saw; Play prediction plays the video it made from "
        "it for the preset's event. A preset the text pre-check did not pass is not generated"
    ]
    if ran or gated:
        about.append(
            "The verdict is the quality gate's, from each sample's scores file; rejected videos are in rejected/"
        )
    return {
        "status": status,
        "verdict": ran and gate_enforced(qg) and gated,
        "facts": [f for f in facts if f[1] is not None],
        "columns": columns,
        "items": items,
        "blocks": ([neg] if neg else []) + _cosmos3_logs(names),
        "variant": _cosmos3_variant(docs, doc, presets, "predict"),
        "warnings": warnings,
        "about": about,
    }


TRANSFER_COVERAGE_WORDS = (
    "A text check of every prompt before the run and a face blur of every video after it, both by the runner"
)
TRANSFER_GUARD_BY_WORDS = "The runner: it blurs faces in every video and uploads only the blurred videos"


def line_cosmos3_transfer(s) -> dict | None:
    """The run list's Result of a Cosmos 3 transfer: the verdict counts when the gate ran, else the videos written."""
    if not _ok_doc(s) or not isinstance(s.get("samples"), list):
        return None
    samples = [x for x in s["samples"] if isinstance(x, dict)]
    total, failed = len(samples), sum(1 for x in samples if x.get("ok") is not True)
    qg = s.get("quality_gate") if isinstance(s.get("quality_gate"), dict) else None
    ran, (a, r, d), _ = _gate_ran(qg, samples)
    if ran and a + r + d:
        kind, word = _gate_outcome(a, r, d)
        return {"kind": kind, "word": word, "text": f"{a} accepted, {r} rejected" + (f", {d} degraded" if d else "")}
    if not total:
        return {"kind": "caution", "word": "No videos", "text": ""}
    return {"kind": "ok" if not failed else "caution", "word": f"{total - failed} of {total} written", "text": ""}


def read_cosmos3_transfer(docs: dict, ctx: dict) -> dict:
    """`launch cosmos3-transfer` (mode transfer): a row per sample, with whether it lines up with the input window."""
    s = docs.get("summary.json")
    if not _ok_doc(s):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("summary.json")]}
    doc = ctx.get("doc") or {}
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    names, prefix = ctx.get("names") or set(), ctx.get("prefix") or ""
    samples = [x for x in s.get("samples") or [] if isinstance(x, dict)] if isinstance(s.get("samples"), list) else []
    total, failed = len(samples), sum(1 for x in samples if x.get("ok") is not True)
    qg = s.get("quality_gate") if isinstance(s.get("quality_gate"), dict) else None
    ran, (a, r, d), gated = _gate_ran(qg, samples)
    facts, warnings = _cosmos3_facts(s, params)
    gr = s.get("guardrails") if isinstance(s.get("guardrails"), dict) else {}
    cov = gr.get("coverage") if isinstance(gr.get("coverage"), str) else params.get("guardrail_coverage")
    by = (
        gr.get("video_guardrail_by")
        if isinstance(gr.get("video_guardrail_by"), str)
        else params.get("video_guardrail_by")
    )
    # The other modes' words do not fit: here the runner applies both
    words = {
        "Guardrails": TRANSFER_COVERAGE_WORDS if cov == C3.COVERAGE_AT_PIN else None,
        "Video guardrail by": TRANSFER_GUARD_BY_WORDS if by == "runner" else None,
    }
    facts = [[k, words.get(k) or v] for k, v in facts]
    presets = (
        [str(p) for p in s.get("presets") or [] if isinstance(p, str)] if isinstance(s.get("presets"), list) else []
    )
    facts[:0] = [
        ["Transfer videos", f"{total}: {total - failed} succeeded, {failed} failed" if failed else str(total)],
        ["Model", "Cosmos 3 (Nano) · launch cosmos3-transfer"],
        ["Presets", ", ".join(presets) or None],
        _camera_fact(params),
    ]
    items = []
    for x in samples:
        out = _rel_in_run(x.get("output"), prefix, names)
        files = (
            [
                {
                    "name": out,
                    "button": "Play",
                    "label": "rejected transfer video" if out.startswith("rejected/") else "transfer video",
                }
            ]
            if out
            else []
        )
        # the input beside it: inputs/<clip>.mp4, else the run's one input
        cid = str(x.get("clip_id") or "")
        ins = sorted(n for n in names if n.startswith("inputs/") and n.endswith(".mp4") and n.count("/") == 1)
        inp = f"inputs/{cid}.mp4" if f"inputs/{cid}.mp4" in names else ins[0] if len(ins) == 1 else None
        if inp and files:
            files.append({"name": inp, "button": "Play input", "label": "input"})
        aligned = {True: "aligned with the input", False: "not aligned with the input"}.get(x.get("aligned"), "")
        cells = [
            str(x.get("preset") or ""),
            lamp_of(x.get("text_pass"), TEXT_PASS_LAMP, ("unknown", "?")),
            lamp_of(x.get("face_blur"), BLUR_LAMP, ("unknown", "?")),
            *([lamp_of(x.get("verdict"), VERDICT_LAMP, ("idle", "Not gated"))] if ran or gated else []),
            ", ".join(t for t in (_shape_text(x) or "", aligned) if t),
        ]
        items.append({"name": str(x.get("clip_id") or ""), "cells": cells, "files": files})
    nco = _ncore_out_block(docs, ctx)
    status = _samples_status(
        total, failed, "transfer video", (a, r, d), caution=cov != C3.COVERAGE_AT_PIN, gate=_gate_kind(qg, ran)
    )
    columns = ["Clip", "Preset", "Text check", "Face blur", *(["Verdict"] if ran or gated else []), "Video"]
    about = ["Aligned with the input: the video has the input window's frame count and fps (what NCORE_OUT=1 needs)"]
    if ran or gated:
        about.append(
            "The verdict is the quality gate's, from each sample's scores file; rejected videos are in rejected/"
        )
    return {
        "status": _ncore_out_status(status, nco),
        "verdict": ran and gate_enforced(qg) and gated,
        "facts": [f for f in facts if f[1] is not None],
        "columns": columns,
        "items": items,
        "blocks": [b for b in (nco,) if b] + _cosmos3_logs(names),
        "variant": _cosmos3_variant(docs, doc, presets, "transfer"),
        "warnings": warnings,
        "about": about,
    }


def _anchor_item(name: str, d, limit: float | None) -> dict | None:
    """One map alignment (wsm_scene.anchor form): the offset of the two ego trajectories against MAP_ALIGN_MAX_M, and
    the offset of the two worlds as one (recorded only)."""
    if not isinstance(d, dict):
        return None
    res = lambda k: d.get(k) if isinstance(d.get(k), dict) else {}  # noqa: E731
    mx, mean, ident = (
        _finite(res("anchor_residual_m").get("max")),
        _finite(res("anchor_residual_m").get("mean")),
        _finite(res("identity_residual_m").get("max")),
    )
    m = lambda v: f"{v:.3f} m" if v is not None else ""  # noqa: E731
    # Over the limit: a check that ran and said no (⊘). Stopped: it did not complete (×)
    if d.get("ok") is False or isinstance(d.get("error"), str):
        over = mx is not None and limit and mx > limit
        st = {"kind": "negative", "word": f"Over {limit:g} m"} if over else {"kind": "failed", "word": "Stopped"}
    elif mx is None or limit is None:
        st = {"kind": "unknown", "word": "Not measured" if mx is None else "No limit"}
    else:
        st = (
            {"kind": "ok", "word": f"Within {limit:g} m"}
            if mx <= limit
            else {"kind": "negative", "word": f"Over {limit:g} m"}
        )
    return {"name": name, "status": st, "cells": [m(mx), m(mean), m(ident)]}


def _map_misfit(ma: dict) -> bool:
    """Whether map-alignment.json says that the map does not line up. A sequence that stopped before its map fit is
    not a misfit."""
    return ma.get("ok") is False and (ma.get("source") != "sequence" or isinstance(ma.get("map_fit"), dict))


def _fit_item(ma: dict) -> tuple[dict, list]:
    """A sequence's map fit (sequence_rds_hq.py map_fit): its row and facts. map-alignment.json holds the fit when it
    passes, and "ok": false with the reason when it stops the run before the render."""
    fit = ma.get("map_fit") if isinstance(ma.get("map_fit"), dict) else {}
    frames, off, gap = (
        _count(fit.get("frames")),
        _count(fit.get("off_lane_frames")),
        _finite(fit.get("max_height_gap_m")),
    )
    if ma.get("ok") is True:
        st = {"kind": "ok", "word": "Passed"}
    elif ma.get("ok") is not False:
        st = {"kind": "unknown", "word": "Not measured"}
    elif off and frames:
        st = {"kind": "negative", "word": f"Off the lanes in {off} of {frames} frames"}
    elif gap is not None:
        st = {"kind": "negative", "word": f"{abs(gap):g} m from the road"}
    else:
        st = {"kind": "failed", "word": "Stopped"}
    facts = [
        ["Map", "The sequence's own map (--scene-map), in its world frame"],
        ["Frames on the lanes", f"{frames - off} of {frames}" if frames is not None and off is not None else None],
        ["Height gap, max", f"{abs(gap):g} m" if gap is not None else None],
    ]
    return {"name": "Map fit (map-alignment.json)", "status": st, "cells": ["", "", ""]}, facts


def _map_block(ma, v: dict) -> dict | None:
    """Map alignment: ncore_to_rds_hq.py align and rds_hq_write.py's placement."""
    anchor = v.get("map_anchor") if isinstance(v.get("map_anchor"), dict) else None
    if not _ok_doc(ma) and anchor is None:
        return None
    ma = ma if _ok_doc(ma) else {}
    # A scenario's run and a sequence of your own drive have no USDZ
    scenario = ma.get("source") == "scenario"
    sequence = ma.get("source") == "sequence"
    fit, fit_facts = _fit_item(ma) if sequence else (None, [])
    limit = _finite(ma.get("max_m")) if ma else None
    limit = limit if limit is not None else _finite((anchor or {}).get("max_m"))
    tol = _finite(ma.get("time_tol_us")) if ma else None
    # the file stands for the round trip, also when the export stopped before validation
    trip = {"name": "Round trip (roundtrip.json)", "status": {"kind": "ok", "word": "Passed"}, "cells": ["", "", ""]}
    items = [
        x
        for x in (
            trip if scenario else fit,
            _anchor_item("USDZ rig trajectory (map-alignment.json)", ma, limit)
            if ma and not (scenario or sequence)
            else None,
            _anchor_item("Map egomotion (validation.json)", anchor, limit),
        )
        if x
    ]
    kinds = [x["status"]["kind"] for x in items]
    status = next(
        (
            {"kind": k, "word": {"negative": "Does not line up", "failed": "Stopped", "unknown": "Not measured"}[k]}
            for k in ("negative", "failed", "unknown")
            if k in kinds
        ),
        {"kind": "ok", "word": "Lines up"},
    )
    if sequence and ma.get("ok") is False and not _map_misfit(ma):  # stopped before its fit: the warning says why
        status = {"kind": "failed", "word": "Stopped"}
    # the runner's env keys as the launch flags that set them
    rows = lib_launch.stage_rows("cosmos3-wsm")
    errors = [lib_launch.flag_text(x["error"], rows) for x in (ma, anchor or {}) if isinstance(x.get("error"), str)]
    # A misfit fails again with the same values, so the warning says what to change
    if sequence and _map_misfit(ma):
        fit = ma["map_fit"]
        errors.append(
            "Change --scene-map (the drive's own map, in the sequence's world frame) or --ncore-start-s (a window "
            "where the map has lanes)"
            if _count(fit.get("off_lane_frames"))
            else "Change --scene-map: the drive's own map, with an elevation that follows the drive"
        )
    elif sequence and ma.get("ok") is False:
        errors.append(
            "Change what it names: --ncore-start-s (a window inside the sequence, with the ego's poses), --ncore-s3 "
            "or --scene-map"
        )
    return {
        "title": "Map alignment",
        "status": status,
        "facts": [
            f
            for f in (
                ["Map", "The scenario's own road (map.xodr), in the frame of its poses" if scenario else None],
                *fit_facts,
                # the height gap has a limit of its own
                ["Egomotion limit" if sequence else "Limit", f"{limit:g} m" if limit is not None else None],
                ["Time tolerance", f"{tol / 1000:g} ms outside the map's trajectory" if tol is not None else None],
            )
            if f[1] is not None
        ],
        "columns": ["Trajectory", "Anchor residual, max", "Anchor residual, mean", "Identity residual, max"],
        "items": items,
        "warnings": errors,
        "about": [
            "A scenario's poses and road share one frame, so its map is not anchored: map-alignment.json says source "
            "scenario, written only when the round trip (roundtrip.json) passes. The egomotion row checks the poses "
            "written with the map"
            if scenario
            else "A sequence's map is in its world frame, so it is used as it is, not anchored: the map fit checks that "
            "the rig is on a driving lane of the map, at the height of its road, in each frame of the window. "
            "map-alignment.json says source sequence and the fit; when the fit fails, the run stops before the render "
            "and the file says why. The egomotion row checks the poses written with the map"
            if sequence
            else "The map is placed, not fitted: through the map's own ego pose at the clip's first frame. The anchor "
            "residual compares the two ego paths, each from its own first frame; the identity residual takes the "
            "two worlds as one and is only recorded",
            'The limit is an estimate: check 8 of docs/design/cosmos3.md "Checks after deployment" measures it in '
            "your account",
        ],
    }


def _validation_block(v: dict) -> dict | None:
    """validation.json (NVIDIA's validate_clip): the verdict, issues and counts per map layer."""
    if not v:
        return None
    conv = v.get("conversion") if isinstance(v.get("conversion"), dict) else {}
    items = []
    for layer, c in list(conv.items())[: RESULT_MAX["items"]]:
        if not isinstance(c, dict):
            continue
        dflt = c.get("defaulted") if isinstance(c.get("defaulted"), dict) else {}
        absent = c.get("absent") is True
        items.append(
            {
                "name": str(layer),
                "cells": [
                    "" if absent else str(_count(c.get("labels")) or 0),
                    "" if absent else str(_count(c.get("omitted")) or 0),
                    ", ".join(f"{k} {_count(n)}" for k, n in dflt.items() if _count(n)) or ("" if absent else "0"),
                ],
                **({"note": "Not in the map"} if absent else {}),
            }
        )
    probs = [p for p in v.get("problems") or [] if isinstance(p, str)] if isinstance(v.get("problems"), list) else []
    ok = v.get("ok")
    return {
        "title": "RDS-HQ validation",
        "status": {"kind": "ok", "word": "Passed"}
        if ok is True
        else {"kind": "negative", "word": "Did not pass"}
        if ok is False
        else {"kind": "unknown", "word": "?"},
        "facts": [
            f
            for f in (["Tracks", str(_count(v.get("tracks"))) if _count(v.get("tracks")) is not None else None],)
            if f[1] is not None
        ],
        "columns": ["Map layer", "Labels", "Left out", "Defaulted"],
        "items": items,
        "warnings": probs,
        "about": [
            "Defaulted counts the attributes that the map does not give or gives outside the RDS-HQ vocabulary, each "
            "set to RDS-HQ's default (check 8 reads them on real data)",
            "A lane line's style is checked against its colour: a style outside that colour's pairs is defaulted. A "
            "defaulted colour is OTHER, whose only style is OTHER",
        ]
        if items
        else [],
    }


def _counts_text(d) -> str | None:
    if not isinstance(d, dict):
        return None
    xs = [f"{k} {_count(n)}" for k, n in d.items() if isinstance(k, str) and _count(n)]
    return ", ".join(xs) or None


# The control video form that shape_errors compares. Loaded with the standard library only
WCS = repo.load("scripts/cosmos3/wsm_controls.py")
WC_SHAPE = f"{WCS.FRAMES} frames, {WCS.WIDTH} × {WCS.HEIGHT} at {WCS.FPS} fps"


def read_cosmos3_wsm(docs: dict, ctx: dict) -> dict:
    """`launch cosmos3-wsm` (mode wsm): the controls, their checks and the check images per camera. Next:
    Transfer-Auto and, with controls/wsm3/, Transfer 2.5 multiview."""
    doc = ctx.get("doc") or {}
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    names = ctx.get("names") or set()
    raw = {n: docs.get(n) for n in ("summary.json", "map-alignment.json", "validation.json")}
    notes = [_unreadable_note(n) for n, x in raw.items() if x is not None and not _ok_doc(x)]
    s, ma, v = (x if _ok_doc(x) else {} for x in raw.values())
    controls = s.get("controls") if isinstance(s.get("controls"), dict) else {}
    wsm = {k: x for k, x in controls.items() if re.fullmatch(r"wsm\d", str(k)) and isinstance(x, dict)}
    cams = (
        [c for c in s.get("cameras") or [] if isinstance(c, str) and _CAMERA.fullmatch(c)]
        if isinstance(s.get("cameras"), list)
        else []
    )
    if not cams:  # stopped before summary.json: from the uploaded files' names
        cams = sorted(
            {
                m.group(1)
                for n in names
                if (
                    m := re.fullmatch(
                        r"(?:review|controls/wsm\d)/(camera_[a-z0-9_]{1,60})"
                        r"(?:_(?:first|mid|last)\.jpg|\.mp4)",
                        n,
                    )
                )
            }
        )
    if s:
        # This runner never uploads a summary.json whose ok is not true: only other tools that write the same form do
        status = (
            {"kind": "ok", "word": "Controls complete"}
            if s.get("ok") is True
            else {"kind": "negative", "word": "Controls incomplete"}
        )
    # a check of the controls that ran and said no (⊘)
    elif v.get("ok") is False:
        status = {"kind": "negative", "word": "RDS-HQ validation did not pass"}
    elif _map_misfit(ma):
        status = {"kind": "negative", "word": "The map does not line up"}
    elif ctx.get("live"):
        status = {"kind": "running", "word": "No summary.json yet"}
    else:
        # A finished run without summary.json stopped before the controls were complete
        failure = doc.get("failure") if isinstance(doc.get("failure"), dict) else {}
        phase = failure_text(mask.redact(_CTRL.sub("", str(failure["phase"])))[:300]) if failure.get("phase") else None
        status = {
            "kind": "failed" if doc.get("status") in ("FAILED", "TIMED_OUT", "ABORTED") else "unknown",
            "word": "Stopped before the controls",
        }
        notes.insert(
            0,
            f"The run stopped{f' at {phase}' if phase else ''} before its controls were complete, so it "
            "wrote no summary.json: its log says why",
        )
    cls = s.get("classes") if isinstance(s.get("classes"), dict) else {}
    start, frames, fps = _finite(s.get("start_s")), _count(s.get("frames")), _finite(s.get("fps"))
    versions = sorted(wsm, key=lambda k: -int(k[3:]))
    lidar = controls.get("lidar") if isinstance(controls.get("lidar"), dict) else {}
    tensors = lidar.get(C3.LIDAR_CONTROL.rsplit("/", 1)[-1]) if isinstance(lidar, dict) else None
    facts = [
        ["Clip", s.get("clip") if isinstance(s.get("clip"), str) else params.get("clip_id")],
        [
            "Window",
            f"{start:g} s into the clip, {frames} frames at {fps:g} fps" if None not in (start, frames, fps) else None,
        ],
        ["Cameras", str(len(cams)) if cams else None],
        ["Objects", f"{_count(s.get('objects'))} tracks" if _count(s.get("objects")) is not None else None],
        ["Classes", _counts_text(cls.get("counts"))],
        [
            "Left out",
            (_counts_text(cls.get("dropped")) or "") + ": static props RDS-HQ does not take"
            if _counts_text(cls.get("dropped"))
            else None,
        ],
        [
            "Without an RDS-HQ class",
            (_counts_text(cls.get("unmapped")) or "") + ": counted, not drawn"
            if _counts_text(cls.get("unmapped"))
            else None,
        ],
        [
            "Controls",
            ", ".join(
                {
                    "wsm4": "WSM 4 for Cosmos 3 (Nano Transfer-Auto)",
                    "wsm3": "WSM 3 for Cosmos (Transfer 2.5) multiview",
                }.get(k, k)
                for k in versions
            )
            or None,
        ],
        _lidar_control(tensors),
    ]
    # Only form mismatches and missing controls get a lamp: one fact line when all match
    items, off = [], False
    for c in cams:
        thumbs = [
            {"name": f"review/{c}_{k}.jpg", "label": what} for k, what in _REVIEW if f"review/{c}_{k}.jpg" in names
        ]
        files = [
            {"name": f"controls/{k}/{c}.mp4", "button": f"Play WSM {k[3:]}", "label": f"WSM {k[3:]} control"}
            for k in versions
            if f"controls/{k}/{c}.mp4" in names
        ]
        bad = [
            f"WSM {k[3:]}: "
            + (", ".join(WCS.shape_errors(sh)) if isinstance(sh := (wsm.get(k) or {}).get(c), dict) else "no control")
            for k in versions
            if not isinstance((wsm.get(k) or {}).get(c), dict) or WCS.shape_errors(wsm[k][c])
        ]
        off = off or bool(bad)
        items.append(
            {
                "name": sensor_word(c, cams),
                "name_title": c,
                "figures": thumbs,
                "files": files,
                **(
                    {"status": {"kind": "caution", "word": "Check the controls"}, "note": "; ".join(bad)} if bad else {}
                ),
            }
        )
    if versions and cams and not off:
        facts.insert(
            next(i for i, f in enumerate(facts) if f[0] == "Controls") + 1,
            ["Control shape", f"{WC_SHAPE}, every camera and version"],
        )
    warnings = []
    probs = (s.get("validation") or {}).get("problems") if isinstance(s.get("validation"), dict) else None
    if not v and isinstance(probs, list):
        warnings += [p for p in probs if isinstance(p, str)]
    if items and any(it["figures"] for it in items):
        notes.insert(
            0,
            "Look at the review frames before you use the controls: the RDS-HQ boxes sit on the recorded frame "
            "and, after the renderer step, the WSM frame beside it lines up with them (docs/design/"
            "cosmos3.md check 8). View opens a frame larger",
        )
    nxt = []
    # Look at the check images before handing on the controls
    check = (
        {"before": "Check the review frames first.", "see": "review frames"}
        if items and any(it["figures"] for it in items)
        else {}
    )
    if any(re.fullmatch(r"controls/wsm4/camera_[a-z0-9_]+\.mp4", n) for n in names):
        # The operator writes the captions: named, not filled. A scenario's run takes them from the scenario
        # (docs/scenario-builder.md)
        ask = {
            "CAPTIONS_S3": "a datasets/ folder you write with one <camera>.json caption per view ("
            + ", ".join(cams)
            + "), shaped as in docs/design/cosmos3.md D6"
        }
        nxt.append(
            {
                "label": "Cosmos 3 (Nano Transfer-Auto) with these controls",
                "stage": "cosmos3-auto",
                "keys": {"WSM_RUN": "run"},
                "needs": (r"controls/wsm4/camera_[a-z0-9_]+\.mp4",),
                **check,
                **({} if params.get("scenario_run") else {"ask": ask}),
            }
        )
    nxt.append(
        {
            "label": "Multiview Transfer with these controls",
            "stage": "transfer-mv",
            "keys": {
                "MV_CONTROL": "value:s3",
                "MV_CONTROL_S3": "dir:controls/wsm3/",
                "CLIP_ID": "param:clip_id",
                "NCORE_START_S": "param:ncore_start_s",
                "MV_VIEWS": "param:views",
            },
            "needs": (r"controls/wsm3/camera_[a-z0-9_]+\.mp4",),
            **check,
        }
    )
    return {
        "status": status,
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Camera"],
        "items": items,
        "thumbs": "Review frames (first, middle, last)",
        "blocks": [b for b in (_map_block(raw["map-alignment.json"], v), _validation_block(v)) if b],
        "warnings": warnings,
        "notes": notes,
        "next": nxt,
    }


# A WSM 4 control video in a Cosmos 3 WSM run's folder
_WSM4_CONTROL = re.compile(r"controls/wsm4/(camera_[a-z0-9_]{1,60})\.mp4")


def wsm_control(b, key) -> str | None:
    """The camera of a WSM 4 control video in a Cosmos 3 run that the reads may open, else None. finish_results plays
    only such a key beside a Transfer-Auto view, and /api/object checks it again."""
    if b != "gpu" or not isinstance(key, str) or ".." in key or _VALUE_CTRL.search(key):
        return None
    try:
        prefixes.check_key(b, key)
    except Exception:  # noqa: BLE001  a key that the reads refuse does not play
        return None
    run = layout.parse_run_folder("artifacts", key)
    m = _WSM4_CONTROL.fullmatch(run["path"]) if run and run["stage"] == "cosmos3" else None
    return m[1] if m else None


def wsm_controls(doc, wsm_run, buckets: dict) -> dict[str, str]:
    """{camera: key} of the WSM 4 controls that a Transfer-Auto run read, only from params.wsm_run's folder. No S3
    read."""
    folder = layout.run_prefix("cosmos3", wsm_run) if wsm_run else None
    out: dict[str, str] = {}
    for e in _inputs(doc):
        m = re.fullmatch(r"s3://([^/]+)/.+", str(e.get("uri") or "")) if isinstance(e, dict) else None
        if not folder or not m or e.get("name") != "wsm-controls" or buckets.get(m[1]) != "gpu":
            continue
        for o in e.get("objects") if isinstance(e.get("objects"), list) else []:
            key = o.get("key") if isinstance(o, dict) else None
            if isinstance(key, str) and key.startswith(folder) and (c := wsm_control("gpu", key)):
                out.setdefault(c, key)
    return out


def read_cosmos3_auto(docs: dict, ctx: dict) -> dict:
    """`launch cosmos3-auto` (mode auto): a row per preset, Play per view. Next: the points to `launch autolabel`."""
    s = docs.get("summary.json")
    if not _ok_doc(s):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("summary.json")]}
    doc = ctx.get("doc") or {}
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    names = ctx.get("names") or set()
    samples = [x for x in s.get("samples") or [] if isinstance(x, dict)] if isinstance(s.get("samples"), list) else []
    cams = (
        [c for c in s.get("cameras") or [] if isinstance(c, str) and _CAMERA.fullmatch(c)]
        if isinstance(s.get("cameras"), list)
        else []
    )
    short = {cam: view for view, cam in C3.VIEWS.items()}
    lidar = s.get("lidar_out") is True
    gr = s.get("guardrails") if isinstance(s.get("guardrails"), dict) else {}
    blur = gr.get("face_blur") if isinstance(gr.get("face_blur"), dict) else None
    # a PhysicalAI-AV clip's UUID, or a scenario's RDS-HQ clip name
    clip = s.get("clip_id") if isinstance(s.get("clip_id"), str) else None
    clip = clip if clip and (C3.UUID_RE.match(clip) or stages.SCENARIO_CLIP.fullmatch(clip)) else None
    total, failed = len(samples), sum(1 for x in samples if x.get("ok") is not True)
    facts, warnings = _cosmos3_facts(s, params)
    cov = gr.get("coverage") if isinstance(gr.get("coverage"), str) else params.get("guardrail_coverage")
    wsm = (
        params.get("wsm_run")
        if isinstance(params.get("wsm_run"), str) and prefixes.RUN_ID.fullmatch(params["wsm_run"])
        else None
    )
    # each view plays beside its camera's WSM 4 control
    controls = wsm_controls(doc, wsm, ctx.get("buckets") or {})
    presets = [str(x.get("preset")) for x in samples if isinstance(x.get("preset"), str)]
    neg_facts, neg = _negative_prompt(docs, params, doc, presets, "auto")
    facts[:0] = [
        ["Clip", clip],
        ["WSM controls", wsm, {"b": "gpu", "dir": "cosmos3", "run_id": wsm}] if wsm else ["WSM controls", None],
        [
            "Views",
            f"{len(cams)}: {', '.join(sensor_word(c, cams) for c in cams)}",
            {"title": ", ".join(short.get(c, c) for c in cams)},
        ]
        if cams
        else ["Views", None],
        ["Presets", ", ".join(str(x.get("preset")) for x in samples) or None],
        *neg_facts,
        [
            "LiDAR",
            "Generated with the cameras; each preset's sweeps are turned into points that "
            f"{hints.cmd('launch autolabel')} reads",
            {"title": "--lidar-out; the points go to --points-s3"},
        ]
        if lidar
        else ["LiDAR", "Off (not asked for)", {"title": "launched without --lidar-out"}],
    ]
    columns = [
        "Preset",
        "Text check",
        *(["Face blur"] if blur is not None else []),
        "Views",
        *(["LiDAR"] if lidar else []),
    ]
    items, nxt = [], []
    # Only a scenario preview's run with the front-wide view is a scene that AlpaSim builds itself
    # (stages.transfer_auto_run_errors)
    if prefixes.RUN_ID.fullmatch(str(params.get("scenario_run") or "")) and "front_wide" in str(
        params.get("views") or ""
    ).split(","):
        nxt.append(
            {
                "label": "Drive it in AlpaSim",
                "stage": "alpasim",
                "keys": {"TRANSFER_AUTO_RUN": "run", "DRIVER": "value:alpamayo2_edge_1cam"},
                "needs": (r"outputs/[^/]+/[^/]+_camera_front_wide_120fov\.mp4",),
            }
        )
    for x in samples:
        p = str(x.get("preset") or "")
        views = x.get("views") if isinstance(x.get("views"), dict) else {}
        # an unreadable video is error
        good = [
            c
            for c in cams
            if isinstance(views.get(c), dict) and "error" not in views[c] and not views[c].get("shape_errors")
        ]
        shapes = [
            f"{sensor_word(c, cams)}: " + "; ".join(str(e) for e in views[c]["shape_errors"])
            for c in cams
            if isinstance(views.get(c), dict)
            and isinstance(views[c].get("shape_errors"), list)
            and views[c]["shape_errors"]
        ]
        vcell = (
            (
                {"kind": "ok", "word": f"{len(cams)} views"}
                if len(good) == len(cams)
                else {"kind": "caution", "word": f"{len(good)} of {len(cams)} views"}
            )
            if cams
            else ""
        )
        pts = x.get("points") if isinstance(x.get("points"), dict) else {}
        sweeps = _count(pts.get("sweeps"))
        lcell = {"kind": "ok", "word": f"{sweeps} sweeps"} if sweeps else {"kind": "caution", "word": "No points"}
        perr = pts.get("error") if isinstance(pts.get("error"), str) and lidar else ""
        perr = perr if not perr or perr.startswith("points") else f"points: {perr}"
        files = []
        if clip and C3.NAME_RE.match(p):
            for c in cams:
                n = f"outputs/{p}/{clip}_{p}_{c}.mp4"
                if n in names:
                    ctl = {"input": {"b": "gpu", "key": controls[c], "label": "WSM control"}} if c in controls else {}
                    files.append(
                        {"name": n, "button": sensor_word(c, cams), "label": f"{sensor_word(c, cams)} view", **ctl}
                    )
            pdir = f"outputs/{p}/{clip}_{p}_points/"
            if lidar and sweeps and x.get("ok") is True:
                one = len(samples) == 1
                nxt.append(
                    {
                        "label": "Auto-label these points" if one else f"Auto-label the {p} points",
                        "stage": "autolabel",
                        "keys": {"POINTS_S3": f"dir:{pdir}"},
                        "needs": (re.escape(pdir) + r"\d{6}\.npy",),
                    }
                )
        err = x.get("error") if isinstance(x.get("error"), str) else ""
        note = "; ".join(dict.fromkeys(n for n in (err, perr if perr not in err else "", *shapes) if n))
        items.append(
            {
                "name": p,
                "cells": [
                    lamp_of(x.get("text_pass"), TEXT_PASS_LAMP, ("unknown", "?")),
                    *([lamp_of(blur.get(p), BLUR_LAMP, ("caution", "Not run"))] if blur is not None else []),
                    vcell,
                    *([lcell] if lidar else []),
                ],
                "files": files,
                **({"note": note} if note else {}),
            }
        )
    paired = any("input" in f for it in items for f in it["files"])
    about = [
        "Each view button plays that camera's generated video"
        + (", blurred by the runner" if lidar else "")
        + (", in Output beside its WSM control: the WSM 4 control video of the same camera" if paired else "")
        + ". A preset is generated only when every view's caption passed the text pre-check"
    ]
    notes = (
        [
            "This run's run.json records no control videos of its WSM run, so each view plays alone. The WSM run's "
            "page plays its controls"
        ]
        if wsm and not controls and any(it["files"] for it in items)
        else []
    )
    return {
        "status": _samples_status(total, failed, "preset", caution=cov != C3.COVERAGE_AT_PIN, gate="off"),
        "facts": [f for f in facts if f[1] is not None],
        "columns": columns,
        "items": items,
        "blocks": ([neg] if neg else []) + _cosmos3_logs(names),
        "warnings": warnings,
        "notes": notes,
        "about": about,
        "next": nxt,
    }


# The caption A/B's files. Read only for listed ones
CAPTION_FILES = (
    (
        "compare.md",
        "Each clip's caption of the caption job beside the one of Cosmos 3 Reasoner (Nano), to read and judge",
    ),
    (
        "compare.json",
        "The same side by side with each caption's length and time, and both models' load and total times",
    ),
    ("captions.json", "The captions of Cosmos 3 Reasoner (Nano) in the shape of the caption job's captions.json"),
)


def _caption_cell(c) -> str:
    """One model's cell in compare.json → '42 words, 3.1 s', 'Error', '—'"""
    if not isinstance(c, dict):
        return "—"
    if not isinstance(c.get("caption"), str):
        return "Error"
    s = _finite(c.get("caption_s"))
    return _n(_count(c.get("words")) or 0, "word") + (f", {s:g} s" if s is not None else "")


def read_cosmos3_caption(docs: dict, ctx: dict) -> dict:
    """`launch cosmos3-caption` (mode caption): per clip, the captions of Stage 3b and Cosmos 3 Reasoner (Nano). The
    texts are side by side in compare.md."""
    s = docs.get("summary.json")
    if not _ok_doc(s):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("summary.json")]}
    doc = ctx.get("doc") or {}
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    names = ctx.get("names") or set()
    cmp_ = docs.get("compare.json") if _ok_doc(docs.get("compare.json")) else {}
    clips = [c for c in cmp_.get("clips") or [] if isinstance(c, dict)] if isinstance(cmp_.get("clips"), list) else []
    total, ok = _count(s.get("total")) or 0, _count(s.get("succeeded")) or 0
    facts, warnings = _cosmos3_facts(s, params)
    gr = s.get("guardrails") if isinstance(s.get("guardrails"), dict) else {}
    cov = gr.get("coverage") if isinstance(gr.get("coverage"), str) else params.get("guardrail_coverage")
    b = (cmp_.get("models") or {}).get("stage3b") if isinstance(cmp_.get("models"), dict) else None
    src = b.get("source") if isinstance(b, dict) and isinstance(b.get("source"), str) else None
    camera = cmp_.get("camera") if isinstance(cmp_.get("camera"), str) else params.get("camera")
    facts[:0] = [
        ["Captions", f"{total}: {ok} written, {total - ok} failed" if total - ok else str(total)],
        ["Clips", _clean(s.get("clips_prefix"), 300) if isinstance(s.get("clips_prefix"), str) else None],
        ["Camera", _clean(camera, 64) if isinstance(camera, str) else None],
        ["Caption job's captions", src or "None found beside the clips: Cosmos 3 Reasoner (Nano) only"],
    ]
    if cmp_.get("prompt_matches_stage3b") is False:
        warnings.append(
            "The caption job's captions were written with another prompt: the two columns are not like for like"
        )
    items = []
    for c in clips:
        nano = c.get("nano") if isinstance(c.get("nano"), dict) else {}
        err = nano.get("caption_error") if isinstance(nano.get("caption_error"), str) else ""
        items.append(
            {
                "name": _clean(str(c.get("name") or ""), 128),
                "cells": [_caption_cell(c.get("stage3b")), _caption_cell(c.get("nano"))],
                **({"note": _clean(err, 300)} if err else {}),
            }
        )
    files = [{"name": n, "cells": [what], "files": [n]} for n, what in CAPTION_FILES if n in names]
    blocks = (
        [{"title": "Side by side", "columns": ["File", "Shows"], "items": files}] if files else []
    ) + _cosmos3_logs(names)
    about = [
        f"Both models captioned the same clips with the caption job's prompt, video at {C3.CAPTION_VIDEO_FPS} fps, at most "
        f"{C3.CAPTION_MAX_NEW_TOKENS} new tokens and greedy decoding. No score is computed: read compare.md and "
        "judge. A caption the text guardrail blocked is an error here and is not kept"
    ]
    return {
        "status": _samples_status(total, total - ok, "caption", caution=cov != C3.COVERAGE_TEXT),
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Clip", "Caption job", "Cosmos 3 Reasoner (Nano)"],
        "items": items,
        "blocks": blocks,
        "warnings": warnings,
        "about": about,
    }
