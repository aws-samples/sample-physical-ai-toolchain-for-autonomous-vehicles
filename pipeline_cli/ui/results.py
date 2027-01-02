"""The run page's Results section: a reader per run folder (RESULTS), a run's list line (finish_line) and
finish_results, which redacts the values and keeps only listed files under the run prefix."""

from __future__ import annotations

import re

from pipeline_cli.core import prefixes
from pipeline_cli.ui.common import (
    NC,
    QS,
    _VALUE_CTRL,
    layout,
)
from pipeline_cli.ui.results_alpasim import (
    SCENARIO_CARDS,
    SCENARIO_LAUNCHES,
    SCENE_RECORD,
    line_alpasim,
    line_alpasim_batch,
    line_alpasim_env,
    line_alpasim_params,
    line_alpasim_world,
    prompt_files_sig,
    read_alpasim,
    read_alpasim_batch,
    read_alpasim_env,
)
from pipeline_cli.ui.results_cosmos import (
    line_cosmos3_transfer,
    line_transfer,
    more_cosmos3,
    more_ncore_out,
    more_transfer,
    read_cosmos3_auto,
    read_cosmos3_caption,
    read_cosmos3_predict,
    read_cosmos3_transfer,
    read_cosmos3_wsm,
    read_transfer,
    wsm_control,
)
from pipeline_cli.ui.results_data import (
    CAPTION_MAX,
    COND_MAX,
    SEARCH_MATCH,
    _COND_FIELD,
    _COND_VALUE,
    _NCORE_DATASET,
    line_annotation,
    line_autolabel,
    line_caption,
    line_search_embed,
    line_search_query,
    read_annotation,
    read_autolabel,
    read_caption,
    read_ncore,
    read_search_embed,
    read_search_eval,
    read_search_query,
)
from pipeline_cli.ui.results_agreement import AGREEMENT_FILE, line_flywheel_agreement, read_flywheel_agreement
from pipeline_cli.ui.results_flywheel import (
    gate_values_key,
    line_flywheel_cycle,
    line_flywheel_gate,
    read_flywheel_candidate,
    read_flywheel_cycle,
    read_flywheel_gate,
    read_flywheel_generate,
    read_flywheel_mine,
    read_flywheel_review,
    read_improve,
)
from pipeline_cli.ui.results_nurec import (
    line_nurec,
    line_nurec_params,
    line_nurec_render,
    line_nurec_serve,
    read_nurec,
    read_nurec_render,
    read_nurec_serve,
    world_model,
)
from pipeline_cli.ui.results_scenario import RECORD as SC_RECORD
from pipeline_cli.ui.results_scenario import VERDICT as SC_VERDICT
from pipeline_cli.ui.results_scenario import line_scenario, line_scenario_missing, read_scenario
from pipeline_cli.ui.results_training import (
    BENCH_INFER_LOG,
    BENCH_LORA,
    SFT_TEXT,
    _chart_of,
    line_alpagym,
    line_alpamayo2edge,
    line_alpamayo_export,
    line_autolabel_train,
    line_bench,
    line_sft,
    line_sft_check,
    more_sft,
    read_alpagym,
    read_alpamayo2edge,
    read_alpamayo_export,
    read_autolabel_train,
    read_perf_bench,
    read_sft,
)
from pipeline_cli.ui.results_words import (
    AB,
    COMMAND_MAX,
    FOUND_KINDS,
    HIT_TAGS,
    ITEM_FIGURES,
    RESULT_KINDS,
    RESULT_MAX,
    SCENE_CLIPS,
    _VIDEO,
    _clean,
    _count,
    _finite,
    _hidden,
    _link_of,
    _unreadable_note,
    polite,
)


RESULTS = {
    "autolabel-train": {
        "files": ("metrics.json", "preparation_stats.json"),
        "read": read_autolabel_train,
        "line": line_autolabel_train,
    },
    # scores: read in parallel after summary.json (more)
    "transfer": {
        "files": ("summary.json",),
        "read": read_transfer,
        "more": more_transfer,
        "line_params": line_transfer,
    },
    # The list line's summary is kept, as an ended run's file does not change
    "alpasim": {
        "files": (
            "aggregate/results-summary.json",
            "nurec/aggregate/results-summary.json",
            "openscenario/report.json",
            "openscenario/prepare.json",
            "rollout-facts.json",
        ),
        "read": read_alpasim,
        "line": line_alpasim,
        # the events after scoring, so the line matches the run page
        "line_also": "rollout-facts.json",
        "line_with": line_alpasim_params,
    },
    # its reward from the log's step lines
    "alpagym": {"files": ("alpagym.log",), "text": ("alpagym.log",), "read": read_alpagym, "line": line_alpagym},
    # gate.json (with a baseline): only graded_by is read (its values stay in Files)
    "alpasim-batch": {
        "files": ("gates.json", "consistency.csv", "gate.json", AB.WORLD_MODEL_FILE, "runs.json"),
        "read": read_alpasim_batch,
        "line": line_alpasim_batch,
    },
    # The list line: a caution from run.json params first, as the run page's head marks it, else quality.json's PSNR,
    # in memory only (flywheel-ops D9)
    "nurec": {
        "files": ("run.json", "quality.json"),
        "read": read_nurec,
        "line_params": line_nurec_params,
        "line": line_nurec,
        "line_file": "quality.json",
    },
    # Outcome: the Harmonizer's state from run.json params
    "nurec-render": {
        "files": ("run.json", "harmonize.json"),
        "read": read_nurec_render,
        "line_params": line_nurec_render,
    },
    "nurec-serve": {"files": ("serve.json",), "read": read_nurec_serve, "line_params": line_nurec_serve},
    # tail: read from the end (App.read_tail), as the file grows by one line per episode
    "alpasim-env": {
        "files": ("env.json", "episodes.jsonl"),
        "read": read_alpasim_env,
        "tail": ("episodes.jsonl",),
        "line_params": line_alpasim_env,
    },
    # No list line: run.json's state is the verdict. raw: kept out of the heading (App.results)
    "ncore": {"files": ("checks/checks.json", "georeference.json"), "read": read_ncore, "raw": ("georeference.json",)},
    # RECORDLESS: the result file is the record
    "search-query": {"files": ("result.json",), "read": read_search_query, "line": line_search_query},
    "search": {"files": ("search_result.json",), "read": read_search_embed, "line": line_search_embed},
    "search-eval": {"files": ("result.json",), "read": read_search_eval},
    # The list line counts captions and withheld ones (run.json, read once)
    "caption": {"files": ("run.json",), "read": read_caption, "line": line_caption},
    # each list line reads one small file once
    "autolabel": {"files": ("manifest.json", "tracks.json"), "read": read_autolabel, "line": line_autolabel},
    "annotation": {"files": ("render.json",), "read": read_annotation, "line": line_annotation},
    # By run.json mode (as run_stage). No list line: run.json's state is SUCCEEDED only when all succeeded
    ("cosmos3", "predict"): {"files": ("summary.json",), "read": read_cosmos3_predict, "more": more_cosmos3},
    ("cosmos3", "wsm"): {
        "files": ("summary.json", "map-alignment.json", "validation.json"),
        "read": read_cosmos3_wsm,
        "raw": ("map-alignment.json",),
    },
    ("cosmos3", "auto"): {"files": ("summary.json",), "read": read_cosmos3_auto, "more": more_cosmos3},
    # SUCCEEDED once one caption is written (clips without one are summary.json failed)
    ("cosmos3", "caption"): {"files": ("summary.json", "compare.json"), "read": read_cosmos3_caption},
    # The list line reads a succeeded run's summary once, as Augmentation's Outcome
    ("cosmos3", "transfer"): {
        "files": ("summary.json",),
        "read": read_cosmos3_transfer,
        "more": lambda docs, names: more_ncore_out(names) + more_cosmos3(docs, names),
        "line": line_cosmos3_transfer,
    },
    # The list line is the export check's lamp, so a passed run never reads Not recorded
    "alpamayo-export": {
        "files": ("export.json", "accuracy/summary.json", "summary.json"),
        "read": read_alpamayo_export,
        "line": line_alpamayo_export,
    },
    # The list line is the lamp only (the numbers are confidential): a partly measured run exits 0, so its job status
    # would read Succeeded
    "alpamayo2edge": {
        "files": ("result.json", "samples.jsonl", "judge.jsonl"),
        "read": read_alpamayo2edge,
        "line": line_alpamayo2edge,
    },
    # line_failed: a bench's result file says why it failed, so a failed run with no recorded reason gets its line too
    # (App._failed_line)
    **{
        d: {"files": ("result.json",), "read": read_perf_bench, "line": line_bench, "line_failed": True}
        for d in ("alpamayo1", "alpamayo15")
    },
    # the recipe bench (result.json) or the cost bench (result2-lora.json)
    "alpamayo2super": {
        "files": ("result.json", BENCH_LORA, "timing.json"),
        "read": read_perf_bench,
        "more": lambda docs, names: [BENCH_INFER_LOG] if BENCH_LORA in docs or "timing.json" in docs else [],
        "text": (BENCH_INFER_LOG,),
        "line": line_bench,
        "line_file": BENCH_LORA,
        "line_also": "result.json",
        "line_missing": line_bench,
        "line_failed": True,
    },
    # a run without comparison.json (a PhysicalAI-AV check): result.json's step time and GPUs (line_missing)
    "alpamayo2edgesft": {
        "files": ("result.json",),
        "read": read_sft,
        "more": more_sft,
        "text": SFT_TEXT,
        "line": line_sft,
        "line_file": "outputs/comparison.json",
        "line_also": "result.json",
        "line_missing": line_sft_check,
        "line_failed": True,
    },
    # Flywheel Ops (bin/flywheel.py)
    "flywheel-gate": {
        "files": ("gate.json",),
        # the metrics' values beside their states
        "also": gate_values_key,
        "read": read_flywheel_gate,
        "line": line_flywheel_gate,
    },
    "flywheel-mine": {"files": ("failures.json",), "read": read_flywheel_mine},
    "flywheel-review": {"files": ("review.json",), "read": read_flywheel_review},
    "flywheel-generate": {"files": ("generate.json",), "read": read_flywheel_generate},
    "flywheel-cycle": {"files": ("cycle.json",), "read": read_flywheel_cycle, "line": line_flywheel_cycle},
    "flywheel-candidate": {"files": ("candidate.json",), "read": read_flywheel_candidate},
    # the list line is the verdict word only (no value: R-CONF)
    "flywheel-agreement": {
        "files": (AGREEMENT_FILE,),
        "read": read_flywheel_agreement,
        "line": line_flywheel_agreement,
    },
    "improve": {"files": ("verdict.json", "criteria.json", "heldout.json"), "read": read_improve},
    # the Scenarios page shows the rest of the preview
    "scenario": {
        "files": (SC_VERDICT, SC_RECORD),
        "read": read_scenario,
        "line": line_scenario,
        "line_also": SC_RECORD,
        # an ended preview with no verdict made nothing to keep (read_scenario's caution)
        "line_missing": line_scenario_missing,
    },
}


# An external stage's result file: only these keys pass, checked as a reader's. A block's commands and place do not
# pass: only this repository's readers build those from checked values (docs/design/external-stages.md D3)
EXT_RESULT_SCHEMA = "physical-ai/result"
EXT_RESULT_KEYS = ("status", "facts", "columns", "items", "notes", "blocks", "files", "figures", "warnings")
EXT_BLOCK_DROP = ("commands", "place")


def _ext_schema_ok(doc) -> bool:
    return isinstance(doc, dict) and doc.get("schema") == EXT_RESULT_SCHEMA and doc.get("version") == 1


def read_external(docs: dict, ctx: dict) -> dict:
    """An external stage's result.json; an unreadable or other file is a ? lamp with the reason."""
    doc = docs.get("result.json")
    if doc is None:
        return {"status": {"kind": "unknown", "word": "No result.json"}}
    if not isinstance(doc, dict) or doc.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("result.json")]}
    if not _ext_schema_ok(doc):
        return {
            "status": {"kind": "unknown", "word": "Other schema"},
            "notes": [f"result.json: expected schema {EXT_RESULT_SCHEMA} and version 1"],
        }
    out = {k: doc[k] for k in EXT_RESULT_KEYS if k in doc}
    if isinstance(out.get("blocks"), list):
        out["blocks"] = [
            {k: v for k, v in b.items() if k not in EXT_BLOCK_DROP} if isinstance(b, dict) else b for b in out["blocks"]
        ]
    return out


def line_external(doc) -> dict | None:
    """An external run's list line: result.json's line, else its status."""
    if not _ext_schema_ok(doc):
        return None
    v = doc.get("line") if isinstance(doc.get("line"), dict) else doc.get("status")
    return v if isinstance(v, dict) else None


EXTERNAL = {"files": ("result.json",), "read": read_external, "line": line_external}
# A world-model AlpaSim run also reads run.json, as a stop at its renderer or container checks writes no summary. Its
# list line says world model, as its scores are not NuRec's. local: the checkout's files that its Renderer prompt
# compares with, in its cache key
ALPASIM_WORLD = {
    **RESULTS["alpasim"],
    "files": (*RESULTS["alpasim"]["files"], "run.json", SCENE_RECORD),
    "line": line_alpasim_world,
    "local": prompt_files_sig,
}


def results_spec(d: str, params) -> dict | None:
    mode = str((params or {}).get("mode")) if isinstance(params, dict) else ""
    if d == "alpasim" and world_model(params):
        return ALPASIM_WORLD
    return RESULTS.get((d, mode)) or RESULTS.get(d) or (EXTERNAL if layout.ext_stage(d) else None)


def _status_of(v) -> dict | None:
    if not isinstance(v, dict) or v.get("kind") not in RESULT_KINDS:
        return None
    return {"kind": v["kind"], "word": _clean(v.get("word") or "", 60)}


def finish_line(v) -> dict | None:
    s = _status_of(v)
    if not s:
        return None
    # match: only one of the Search controls' words
    return {
        **s,
        "text": _clean(v.get("text") or "", 120),
        **({"match": v["match"]} if v.get("match") in SEARCH_MATCH.values() else {}),
        **({"example": v["example"]} if _search_example(v.get("example")) else {}),
        # _search_of checked the conditions; whole: they are the search's whole filter
        **(
            {"conditions": v["conditions"], "whole": v.get("whole") is True}
            if isinstance(v.get("conditions"), list)
            else {}
        ),
        **({"subject": _clean(v["subject"], 80)} if isinstance(v.get("subject"), str) and v["subject"] else {}),
        **({"driver": _clean(v["driver"], 80)} if isinstance(v.get("driver"), str) and v["driver"] else {}),
        **({"model": _clean(v["model"], 128)} if isinstance(v.get("model"), str) and v["model"] else {}),
        **({"said": _clean(v["said"], 160)} if isinstance(v.get("said"), str) and v["said"] else {}),
        # what a short word counts (a gate's caveats)
        **({"title": _clean(v["title"], 300)} if isinstance(v.get("title"), str) and v["title"] else {}),
    }


def _chunks(text: str, n: int = 400) -> list[str]:
    """A long note as chunks of up to n characters at sentence breaks, as each note is cut at n."""
    out: list[str] = []
    for part in re.split(r"(?<=[.)]) (?=[A-Z])", text):
        if out and len(out[-1]) + 1 + len(part) <= n:
            out[-1] += " " + part
        else:
            out.append(part)
    return out


_COPYABLE = re.compile(r"(sha256:)?[0-9a-f]{12,64}")
# The run page sections a fact can jump to (js/parts.js jumpTo)
FACT_JUMPS = ("run-output",)


def _fact_extra(v) -> dict | None:
    """A fact's third element: a run or drive link, a shortened value's full text {copy}, a command line {copy, mono},
    a section jump {jump}, or hover text {title}."""
    if isinstance(v, dict) and set(v) == {"jump"}:
        return {"jump": v["jump"]} if v["jump"] in FACT_JUMPS else None
    if isinstance(v, dict) and set(v) == {"title"}:
        return {"title": _clean(v["title"], 300)} if isinstance(v["title"], str) and v["title"] else None
    if isinstance(v, dict) and set(v) == {"copy"}:
        return {"copy": v["copy"]} if isinstance(v["copy"], str) and _COPYABLE.fullmatch(v["copy"]) else None
    if isinstance(v, dict) and set(v) == {"copy", "mono"}:
        # no Copy for a line with a control or format character: the shown text drops them, the clipboard would not
        return (
            {"copy": _clean(v["copy"], COMMAND_MAX), "mono": True}
            if v["mono"] is True and isinstance(v["copy"], str) and v["copy"] and not any(map(_hidden, v["copy"]))
            else None
        )
    return _link_of(v)


def _fact(f) -> list:
    """One fact as [name, shown text, extra]. A command line keeps its Copy only when it is the shown text, so that the
    clipboard never gets words the operator did not see."""
    shown = _clean(f[1], 300)
    lk = _fact_extra(f[2]) if len(f) == 3 else None
    if lk and lk.get("mono") and lk["copy"] != shown:
        lk = None
    return [_clean(f[0], 60), shown, *([lk] if lk else [])]


def _search_example(key) -> bool:
    """Whether key is an example clip that `search query --query-clip` takes (as query.check)."""
    try:
        return isinstance(key, str) and len(key) <= 1024 and bool(QS.clip_index.example_drive(key))
    except ValueError:
        return False


def _stats_out(v) -> dict | None:
    """A reader's driving result ({n, scored, verdict, tiles, cues}) in its checked form."""
    if not isinstance(v, dict) or not isinstance(v.get("tiles"), list) or not isinstance(v.get("n"), int):
        return None
    tiles = [
        {
            "key": _clean(t.get("key") or "", 40),
            "label": _clean(t.get("label") or "", 40),
            "value": _clean(t.get("value") or "–", 16),
            "unit": _clean(t.get("unit") or "", 16),
            "mark": t["mark"] if t.get("mark") in RESULT_KINDS else None,
            "rule": _clean(t.get("rule") or "", 60),
            # what the tile does not gate (No limit)
            **({"title": _clean(t["title"], 120)} if isinstance(t.get("title"), str) and t["title"] else {}),
        }
        for t in v["tiles"][:8]
        if isinstance(t, dict)
    ]

    # the Events under each rollout video, in seconds of the video
    def sec(x, lo=0.0, hi=3600.0):
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and lo <= x <= hi else None

    def cue(c) -> dict | None:
        start = sec(c.get("from")) if isinstance(c, dict) else None
        if start is None or not isinstance(c.get("events"), list):
            return None
        step = sec(c.get("step"), 0.001, 10.0)
        return {
            "from": start,
            "to": sec(c.get("to"), start),
            "step": step,
            "events": [
                {
                    "at": sec(x["at"]),
                    "say": _clean(x.get("say") or "", 60),
                    "fail": x.get("fail") is True,
                    **({"late": True} if x.get("late") is True else {}),
                }
                for x in c["events"][:20]
                if isinstance(x, dict) and sec(x.get("at")) is not None
            ],
        }

    cues = {
        n: c
        for n, raw in (v.get("cues") if isinstance(v.get("cues"), dict) else {}).items()
        if isinstance(n, str) and _VIDEO.fullmatch(n) and (c := cue(raw))
    }
    return {
        "n": v["n"],
        "scored": v.get("scored") is True,
        # rollouts scored only in part (left the logged path)
        **({"part": v["part"]} if isinstance(v.get("part"), int) and 0 < v["part"] <= v["n"] else {}),
        "verdict": _status_of(v.get("verdict")) or {"kind": "unknown", "word": "?"},
        "tiles": tiles,
        "cues": cues,
        "cues_about": _clean(v.get("cues_about") or "", 800) or None,
        "first": v["first"] if isinstance(v.get("first"), str) and _VIDEO.fullmatch(v["first"]) else None,
    }


def _variant_out(v) -> dict | None:
    """A reader's variant ({model, presets}) in its checked form, or None. A value the run did not record stays None:
    the page says so and never fills one."""
    if not isinstance(v, dict):
        return None
    ps = v.get("presets") if isinstance(v.get("presets"), list) else []
    txt = lambda p, k, n: _clean(p[k], n) if isinstance(p.get(k), str) and p[k] else None  # noqa: E731
    num = lambda p, k: p[k] if isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool) else None  # noqa: E731
    presets = [
        {
            "name": _clean(p["name"], 64),
            "prompt": txt(p, "prompt", 1200),
            "negative": polite(txt(p, "negative", 1200)),
            "controls": txt(p, "controls", 120),
            "guidance": num(p, "guidance"),
            "seed": num(p, "seed"),
            "steps": num(p, "steps"),
        }
        for p in ps[:8]
        if isinstance(p, dict) and isinstance(p.get("name"), str)
    ]
    model = _clean(v["model"], 80) if isinstance(v.get("model"), str) and v["model"] else None
    return {"model": model, "presets": presets} if presets else None


def finish_results(raw, where: str, prefix: str, names: set[str], sources: list[str]) -> dict:
    """Readers' results in one form: text masked, control characters dropped, lengths and counts cut, files only listed
    and under the run prefix. A key is added only when it has content."""
    raw = raw if isinstance(raw, dict) else {}

    def outside(b, key) -> bool:  # only input videos of a known bucket (/api/object checks again)
        return (
            b in prefixes.BUCKETS
            and isinstance(key, str)
            and key.startswith(prefixes.INPUT_VIDEO_PREFIXES.get(b, ()))
            and ".." not in key
            and len(key) <= 1024
            and not _VALUE_CTRL.search(key)
            and prefixes.kind_of(key) == "video"
            and not prefixes.hidden(b, key)
        )

    # A video's own input, played beside it: an input video outside the run, or the same camera's WSM 4 control beside a
    # Transfer-Auto view
    def paired(x) -> dict | None:
        b, key = (x.get("b"), x.get("key")) if isinstance(x, dict) else (None, None)
        if not (outside(b, key) or wsm_control(b, key)):
            return None
        return {"b": b, "key": key, "label": _clean(x.get("label") or "Input", 40)}

    def span(v) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1e5 else None

    # The clips that a Transfer output's scene joined: all or none
    def scene(segs) -> list[dict] | None:
        if not isinstance(segs, list) or not 0 < len(segs) <= SCENE_CLIPS:
            return None
        out = []
        for s in segs:
            t = [span(s.get(k)) for k in ("from", "at", "to")] if isinstance(s, dict) else [None]
            if not outside(s.get("b"), s.get("key")) or None in t or t[2] <= t[1]:
                return None
            out.append({"b": s["b"], "key": s["key"], "from": t[0], "at": t[1], "to": t[2]})
        return out

    def one(f, kinds):
        if isinstance(f, dict) and "b" in f:
            b, key = f.get("b"), f.get("key")
            if not outside(b, key) or (kinds is not None and "video" not in kinds):
                return None
            out = {"b": b, "key": key, "kind": "video", "label": _clean(f.get("label") or key.rsplit("/", 1)[-1], 80)}
        else:
            rel = f.get("name") if isinstance(f, dict) else f
            if not (
                isinstance(rel, str)
                and rel in names
                and ".." not in rel
                and not prefixes.hidden(where, prefix + rel)
                and (kinds is None or prefixes.kind_of(rel) in kinds)
            ):
                return None
            out = {
                "key": prefix + rel,
                "kind": prefixes.kind_of(rel),
                "label": _clean(f.get("label") or rel.rsplit("/", 1)[-1], 80)
                if isinstance(f, dict)
                else rel.rsplit("/", 1)[-1],
            }
        if isinstance(f, dict) and isinstance(f.get("button"), str) and f["button"]:
            out["button"] = _clean(f["button"], 24)
        if isinstance(f, dict) and out["kind"] == "video" and (joined := scene(f.get("scene"))):
            out["scene"] = joined
        if isinstance(f, dict) and out["kind"] == "video" and (inp := paired(f.get("input"))):
            out["input"] = inp
        return out

    def files(fs, kinds=None):
        return [x for f in (fs if isinstance(fs, list) else []) if (x := one(f, kinds))][:10]

    def cell(c):
        # a term with its hover text (_metric_term)
        if isinstance(c, dict) and isinstance(c.get("text"), str) and isinstance(c.get("title"), str):
            return {"text": _clean(c["text"], 120), "title": _clean(c["title"], 300)}
        return _status_of(c) or {"kind": "unknown", "word": "?"} if isinstance(c, dict) else _clean(c, 120)

    def part(src: dict, top: bool) -> dict:
        lst = lambda k: (src.get(k) if isinstance(src.get(k), list) else [])[: RESULT_MAX[k]]  # noqa: E731
        columns = [_clean(c, 60) for c in lst("columns")]
        items = []
        for it in lst("items"):
            if not isinstance(it, dict):
                continue
            cells = [cell(c) for c in (it.get("cells") if isinstance(it.get("cells"), list) else [])]
            # a run link only (the page builds a run's address)
            link = lk if (lk := _link_of(it.get("link"))) and "run_id" in lk else None
            # checked run links as the row's actions
            runs = [
                {**lk, **({"label": _clean(x["label"], 120)} if isinstance(x.get("label"), str) and x["label"] else {})}
                for x in (it.get("runs") if isinstance(it.get("runs"), list) else [])[:5]
                if (lk := _link_of(x)) and "run_id" in lk
            ]
            # small in-row images (Cosmos 3 WSM check images: three per camera)
            figs = files(it.get("figures"), {"image"})[:ITEM_FIGURES]
            items.append(
                {
                    "name": _clean(it.get("name") or "", 200),
                    "status": _status_of(it.get("status")),
                    "cells": (cells + [""] * len(columns))[: max(0, len(columns) - 1)],
                    "files": files(it.get("files")),
                    **({"note": _clean(it["note"], 300)} if isinstance(it.get("note"), str) and it["note"] else {}),
                    # the title and Copy keep the full name
                    **({"short": _clean(it["short"], 200)} if isinstance(it.get("short"), str) and it["short"] else {}),
                    # an ODD field's key (time_of_day): the name's title
                    **(
                        {"name_title": _clean(it["name_title"], 200)}
                        if isinstance(it.get("name_title"), str) and it["name_title"]
                        else {}
                    ),
                    # a metric's words and direction: the name's hover text
                    **({"hint": _clean(it["hint"], 300)} if isinstance(it.get("hint"), str) and it["hint"] else {}),
                    # in place of absent row actions (No video)
                    **(
                        {"no_files": _clean(it["no_files"], 80)}
                        if isinstance(it.get("no_files"), str) and it["no_files"] and not it.get("files")
                        else {}
                    ),
                    **({"link": link} if link else {}),
                    **({"figures": figs} if figs else {}),
                    **({"runs": runs} if runs else {}),
                    **({"example": it["example"]} if _search_example(it.get("example")) else {}),
                    **({"match": it["match"]} if it.get("match") in SEARCH_MATCH.values() else {}),
                    **({"raw": _clean(it["raw"], 80)} if isinstance(it.get("raw"), str) and it["raw"] else {}),
                    **(
                        {"camera": it["camera"]}
                        if isinstance(it.get("camera"), str) and QS.clip_index.CAMERA_RE.fullmatch(it["camera"])
                        else {}
                    ),
                    **(
                        {"rig": it["rig"]}
                        if isinstance(it.get("rig"), str) and QS.clip_index.RIG_RE.fullmatch(it["rig"])
                        else {}
                    ),
                    **(
                        {"caption": _clean(it["caption"], CAPTION_MAX)}
                        if isinstance(it.get("caption"), str) and it["caption"]
                        else {}
                    ),
                    **(
                        {"tags": tags}
                        if (
                            tags := [
                                _clean(t, 40)
                                for t in (it.get("tags") if isinstance(it.get("tags"), list) else [])[:HIT_TAGS]
                                if isinstance(t, str) and t
                            ]
                        )
                        else {}
                    ),
                    # the clip page's counts (+N tags, interactions, events)
                    **{
                        key: it[key]
                        for key in ("more", "interactions", "events")
                        if isinstance(it.get(key), int) and not isinstance(it[key], bool) and 0 < it[key] <= 999
                    },
                    **({"words": _clean(it["words"], 600)} if isinstance(it.get("words"), str) and it["words"] else {}),
                    **(
                        {"edge": _clean(it["edge"], 200), "problem": it.get("problem") is True}
                        if isinstance(it.get("edge"), str) and it["edge"]
                        else {}
                    ),
                    **({"v1": True} if it.get("v1") is True else {}),
                }
            )
        texts = lambda k: [_clean(x, 400) for n in lst(k) if isinstance(n, str) for x in _chunks(n)][: RESULT_MAX[k]]  # noqa: E731
        out = {
            "facts": [
                _fact(f) for f in lst("facts") if isinstance(f, (list, tuple)) and len(f) in (2, 3) and f[1] is not None
            ],
            "columns": columns,
            "items": items,
            "notes": texts("notes"),
        }
        for k, v in (
            # read first: under a block's title or at the top of Results
            ("lead", texts("lead")),
            ("warnings", texts("warnings")),
            ("about", texts("about")),
            ("files", files(src.get("files"))),
            ("thumbs", _clean(src.get("thumbs") or "Images", 40) if any("figures" in i for i in items) else ""),
            # short numbers and a step name column: no column takes the spare width
            ("tight", src.get("tight") is True),
            # line charts of its number columns, over this table's columns only (_chart_of)
            ("chart", _chart_of(src.get("chart"), columns)),
            # when the lamp is not the row's status (a rollout's Scene score)
            ("status_title", _clean(src["status_title"], 40) if isinstance(src.get("status_title"), str) else ""),
        ):
            if v:
                out[k] = v
        if not top:
            # commands only from values the reader checked
            figs = files(src.get("figures"), {"image"})[: RESULT_MAX["figures"]]
            # videos the page plays in step, each labelled by its camera ID
            vids = files(src.get("videos"), {"video"})[: RESULT_MAX["videos"]]
            cmds = [_clean(x, COMMAND_MAX) for x in lst("commands") if isinstance(x, str) and x]
            out = {
                "title": _clean(src.get("title") or "", 80),
                # the key that a title in words names (a camera ID): its hover text
                **(
                    {"title_key": _clean(src["title_key"], 120)}
                    if isinstance(src.get("title_key"), str) and src["title_key"]
                    else {}
                ),
                "status": _status_of(src.get("status")),
                **out,
                **({"figures": figs} if figs else {}),
                **({"videos": vids} if vids else {}),
                **({"commands": cmds} if cmds else {}),
                # next: under Next, not Results. commands: into the page's Commands group, each note as its words
                **({"place": src["place"]} if src.get("place") in ("next", "commands") else {}),
                # the evidence that the head's reason points at
                **({"open": True} if src.get("open") is True else {}),
            }
        return out

    out = {
        "status": _status_of(raw.get("status")) or {"kind": "unknown", "word": "No result"},
        **part(raw, True),
        "sources": [prefix + s for s in sources],
        "next": [
            n
            for n in (raw.get("next") if isinstance(raw.get("next"), list) else [])[: RESULT_MAX["next"]]
            if isinstance(n, dict)
        ],
    }
    blocks = [
        part(b, False)
        for b in (raw.get("blocks") if isinstance(raw.get("blocks"), list) else [])[: RESULT_MAX["blocks"]]
        if isinstance(b, dict)
    ]
    figures = files(raw.get("figures"), {"image"})[: RESULT_MAX["figures"]]
    # Failed, negative or caution blocks: the run page's head says so, also under a ○ heading lamp
    attention = [
        {"title": x["title"], **x["status"]} for x in blocks if x.get("status") and x["status"]["kind"] in FOUND_KINDS
    ]
    # Else, under a ×, ⊘ or △ heading: such table rows. The head names the row, and its column when the lamp is from
    # one, so it shows which check to look at
    if not attention and out["status"]["kind"] in FOUND_KINDS:
        bad = lambda s: isinstance(s, dict) and s.get("kind") in FOUND_KINDS  # noqa: E731
        for it in out["items"]:
            j = None if bad(it["status"]) else next((n for n, c in enumerate(it["cells"]) if bad(c)), None)
            lamp = it["status"] if j is None else it["cells"][j]
            if bad(lamp) and it["name"]:
                col = out["columns"][j + 1] if j is not None and j + 1 < len(out["columns"]) else ""
                word = f"{col} {lamp['word'][:1].lower()}{lamp['word'][1:]}" if col else lamp["word"]
                attention.append({"title": it["name"], "kind": lamp["kind"], "word": word})
        attention = attention[:5]
    for k, v in (
        ("blocks", blocks),
        ("figures", figures),
        # the status is the run's verdict, shown beside the run state too
        ("verdict", raw.get("verdict") is True),
        # a failure set with a trainable scene: the page offers its review (the lamp stays a neutral count)
        ("review", raw.get("review") is True),
        # the caution is the job at work, not a fault: the page gives no What went wrong
        ("no_fault", raw.get("no_fault") is True and out["status"]["kind"] == "caution"),
        ("attention", attention),
        ("sync", _sync_plan(raw.get("sync"))),
        ("rerun", _rerun(raw.get("rerun"))),
        # the reader's own short form (a gate's), else warn_head's
        (
            "headline",
            (_clean(raw["headline"], 120) if isinstance(raw.get("headline"), str) else None)
            or (warn_head(out["warnings"][0]) if out.get("warnings") else None),
        ),
        # the page draws search hits as clip cards (the table stays a toggle)
        ("grid", "hits" if raw.get("grid") == "hits" and out["items"] else None),
        ("variant", _variant_out(raw.get("variant"))),
        ("stats", _stats_out(raw.get("stats"))),
        # what the Search station takes again, and what widens it without hits
        ("search", _search_out(raw.get("search"))),
        ("nohits", _nohits_out(raw.get("nohits"))),
        ("confidential", raw.get("confidential") is True),
        # a gate's library, baseline and live version
        ("panel", _panel_out(raw.get("panel"))),
        # a card per scenario
        ("scenarios", _scenarios_out(raw.get("scenarios"))),
        ("scenarios_n", _count(raw.get("scenarios_n")) if raw.get("scenarios") else None),
    ):
        if v:
            out[k] = v
    return out


def _scenarios_out(v) -> list[dict]:
    """A library batch's scenario cards, checked again by form: text cut and masked, run IDs and drives of their forms,
    a source clip's video only under the data lake's clips/."""
    words = lambda xs, n, k: [_clean(x, n) for x in (xs if isinstance(xs, list) else [])[:k] if isinstance(x, str)]  # noqa: E731
    out = []
    for s in (v if isinstance(v, list) else [])[:SCENARIO_CARDS]:
        if not isinstance(s, dict) or not isinstance(s.get("id"), str) or not s["id"]:
            continue
        scene = s.get("scene") if isinstance(s.get("scene"), dict) else {}
        run = (
            scene.get("run") if isinstance(scene.get("run"), str) and prefixes.RUN_ID.fullmatch(scene["run"]) else None
        )
        checks = [
            {
                "metric": _clean(c.get("metric") or "", 60),
                "key": _clean(c.get("key") or "", 80),
                "status": _status_of(c.get("status")) or {"kind": "unknown", "word": "?"},
                "advisory": c.get("advisory") is True,
                "driver": _clean(c.get("driver") or "", 120),
                **({"count": _clean(c["count"], 40)} if isinstance(c.get("count"), str) and c["count"] else {}),
            }
            for c in (s.get("checks") if isinstance(s.get("checks"), list) else [])[:20]
            if isinstance(c, dict)
        ]
        # /api/flywheel/video lists each launch's videos/; a failed launch wrote none
        launches = [
            {
                "run_id": x["run_id"],
                "driver": _clean(x.get("driver") or "", 120),
                **(
                    {"failed": True}
                    if x.get("failed") is True
                    else {"videos": layout.run_prefix("alpasim", x["run_id"]) + "videos/"}
                ),
            }
            for x in (s.get("launches") if isinstance(s.get("launches"), list) else [])[:SCENARIO_LAUNCHES]
            if isinstance(x, dict) and isinstance(x.get("run_id"), str) and prefixes.RUN_ID.fullmatch(x["run_id"])
        ]
        out.append(
            {
                "id": _clean(s["id"], 80),
                "key": _clean(s.get("key") or s["id"], 200),
                "scene": {"run": run} if run else {"key": _clean(scene.get("key") or "", 120)},
                "odd": words(s.get("odd"), 80, 12),
                "odd_say": words(s.get("odd_say"), 80, 12),
                "requirements": words(s.get("requirements"), 60, 12),
                **({"start_s": _finite(s["start_s"])} if _finite(s.get("start_s")) is not None else {}),
                **({"verdict": _status_of(s["verdict"])} if _status_of(s.get("verdict")) else {}),
                "checks": checks,
                "passed": _count(s.get("passed")) or 0,
                "total": _count(s.get("total")) or 0,
                **(
                    {"evidence": _clean(s["evidence"], 300)}
                    if isinstance(s.get("evidence"), str) and s["evidence"]
                    else {}
                ),
                "launches": launches,
                **({"source": src} if (src := _source_out(s.get("source"))) else {}),
            }
        )
    return out


def _source_out(v) -> dict | None:
    """A scenario's source clip, checked by form: its drive, the scenario's start on it, the scene's window and the
    clip that holds the start, when there is one."""
    if not isinstance(v, dict) or not isinstance(v.get("drive"), str) or not prefixes.DRIVE.fullmatch(v["drive"]):
        return None
    at = _finite(v.get("at_s"))
    out = {"drive": v["drive"], **({"at_s": at} if at is not None and at >= 0 else {})}
    sc = v.get("scene") if isinstance(v.get("scene"), dict) else {}
    a, b, first, last = _finite(sc.get("start_s")), _finite(sc.get("end_s")), sc.get("first"), sc.get("last")
    if (
        a is not None
        and b is not None
        and 0 <= a < b
        and type(first) is int
        and type(last) is int
        and 0 <= first <= last
    ):
        out["scene"] = {"start_s": a, "end_s": b, "first": first, "last": last}
    key = v.get("key")
    if (
        isinstance(key, str)
        and key.startswith("clips/")
        and ".." not in key
        and len(key) <= 1024
        and not _VALUE_CTRL.search(key)
        and prefixes.kind_of(key) == "video"
        and not prefixes.hidden("lake", key)
        and type(v.get("clip")) is int
        and type(v.get("window")) is int
    ):
        out.update(
            key=key,
            clip=v["clip"],
            window=v["window"],
            **({"caption": _clean(v["caption"], 2000)} if isinstance(v.get("caption"), str) and v["caption"] else {}),
            tags=[
                _clean(t, 40)
                for t in (v.get("tags") if isinstance(v.get("tags"), list) else [])[:HIT_TAGS]
                if isinstance(t, str)
            ],
            **({"more": v["more"]} if type(v.get("more")) is int and 0 < v["more"] <= 999 else {}),
            **({"held": v["held"]} if v.get("held") in ("blocked", "error") else {}),
        )
    return out


def _panel_out(v) -> dict | None:
    """A reader's panel group (read_flywheel_gate's Gate facts): its title and its facts, checked as Results' facts."""
    if not isinstance(v, dict) or not isinstance(v.get("facts"), list):
        return None
    facts = [
        _fact(f)
        for f in v["facts"][: RESULT_MAX["facts"]]
        if isinstance(f, (list, tuple)) and len(f) in (2, 3) and f[1] is not None
    ]
    return {"title": _clean(v.get("title") or "Facts", 40), "facts": facts} if facts else None


def _search_out(v) -> dict | None:
    """read_search_query's search, checked again by form: text without control characters, an example clip that
    `search query --query-clip` takes, the match words and each condition."""
    if not isinstance(v, dict) or not isinstance(v.get("conditions"), list):
        return None
    q = v.get("query")
    conds = [
        {
            "field": c["field"],
            "values": list(c["values"]),
            **({"label": _clean(c["label"], 60)} if isinstance(c.get("label"), str) and c["label"] else {}),
            **({"name": _clean(c["name"], 60)} if isinstance(c.get("name"), str) and c["name"] else {}),
        }
        for c in v["conditions"][:COND_MAX]
        if isinstance(c, dict)
        and isinstance(c.get("field"), str)
        and _COND_FIELD.fullmatch(c["field"])
        and isinstance(c.get("values"), list)
        and c["values"]
        and all(isinstance(x, str) and _COND_VALUE.fullmatch(x) for x in c["values"][:20])
        and len(c["values"]) <= 20
    ]
    example = v.get("example") if _search_example(v.get("example")) else None
    return {
        # masked: a token in it never goes back into a search
        "query": _clean(q, QS.MAX_QUERY) if isinstance(q, str) and q and not _VALUE_CTRL.search(q) else None,
        "example": example,
        "mode": v.get("mode") if v.get("mode") in SEARCH_MATCH else None,
        "k": _count(v.get("k")),
        "same_drive": v.get("same_drive") is True,
        "conditions": conds,
        "whole": v.get("whole") is True and len(conds) == len(v["conditions"]),
    }


def _nohits_out(v) -> dict | None:
    """read_search_query's nohits: whether Meaning widens the search (after Words only)."""
    return {"meaning": v.get("meaning") is True} if isinstance(v, dict) else None


# Short forms of known long warnings for the run page head
_DEGRADED = re.compile(r"The quality gate is degraded \((.{1,200}?)\): ")


def warn_head(w: str) -> str | None:
    if w.startswith("Reactive traffic (traffic=catk):"):
        return "Reactive traffic (CATK) is for evaluation only"
    m = _DEGRADED.match(w)
    return f"Quality gate degraded: {m.group(1)}" if m else None


def _rerun(v) -> dict | None:
    """The plan to run a run again with the change its result names (a bench out of GPU memory: a larger GPU), for the
    run page's What went wrong step. A line with --yes is refused."""
    if not (isinstance(v, dict) and isinstance(v.get("say"), str) and isinstance(v.get("cmd"), str) and v["cmd"]):
        return None
    if "--yes" in v["cmd"].split():
        return None
    return {"say": _clean(v["say"], 200), "cmd": _clean(v["cmd"], COMMAND_MAX)}


def _sync_plan(v) -> dict | None:
    """Check read_ncore's copy plan again by form and name rules; App.run takes it out."""
    if not isinstance(v, dict):
        return None
    drive, files, dataset = v.get("drive"), v.get("files"), v.get("dataset")
    sensors = [x for k in ("cameras", "lidars") for x in (v.get(k) if isinstance(v.get(k), list) else [None])]
    if not (
        isinstance(drive, str)
        and NC.rig.DRIVE_ID.fullmatch(drive)
        and isinstance(files, list)
        and files
        and all(isinstance(f, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", f) for f in files)
        and all(isinstance(x, str) and NC.rig.SENSOR_ID.fullmatch(x) for x in sensors)
        and isinstance(dataset, str)
        and _NCORE_DATASET.fullmatch(dataset)
    ):
        return None
    return {
        "drive": drive,
        "files": list(files),
        "cameras": list(v["cameras"]),
        "lidars": list(v["lidars"]),
        "dataset": dataset,
    }
