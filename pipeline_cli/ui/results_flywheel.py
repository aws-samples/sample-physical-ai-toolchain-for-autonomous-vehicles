"""The Results of Flywheel runs and of the improve loop, and the views of an AlpaSim run's Steps and of a policy
version."""

from __future__ import annotations

import bisect
import json
import math
import re

from pipeline_cli.core import hints
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.ui.common import (
    layout,
    repo,
)
from pipeline_cli.ui.results_alpasim import _metric_label, _metric_term, _stat_term, _wh
from pipeline_cli.ui.results_words import (
    AL,
    _SHA_HEX,
    _clean,
    _count,
    _finite,
    _fw_dict,
    _fw_link,
    _fw_list,
    _g4,
    _plural,
    _run_id,
    _short,
    _unreadable_note,
    lamp_of,
    odd_say,
)


# --- Flywheel run folders (bin/flywheel.py) and the improve loop's verdict run (runs/stage=improve/, no run.json)
# cycle.json's gain and a verdict's measured means are values, shown here only (R-CONF: the CLI prints their states).
# The decisions are the Decision panel's (js/flywheel.js) and the mining review's.
# NO-GO: the candidate did not improve (⊘). FAILED: the run did not complete (×)
FW_VERDICT = {
    "GO": ("ok", "GO"),
    "NO-GO": ("negative", "NO-GO"),
    "INCONCLUSIVE": ("caution", "Inconclusive"),
    "FAILED": ("failed", "Failed"),
}
FW_METRIC = lib_flywheel.METRIC_LAMP  # as the waiting list's checks (METRIC_SAYS)
# registry.py STATES: only an approval is a ✓. Rejected or retired is a decision, not a fault
CANDIDATE_LAMP = {
    "approved": ("ok", "Approved"),
    "candidate": ("idle", "Candidate, not decided"),
    "confounded": ("caution", "Confounded"),
    "rejected": ("idle", "Rejected"),
    "retired": ("idle", "Retired"),
}


def _regkey(v) -> str | None:
    """A version's registry key, labelled: 12 bare characters read as a version number."""
    s = _short(v)
    return f"registry key {s}" if s else None


def _fw_file(docs: dict, name: str) -> tuple[dict | None, dict | None]:
    """(the JSON object, None), or (None, the result of a missing or unreadable file)."""
    d = docs.get(name)
    if d is None:
        return None, {"status": {"kind": "unknown", "word": f"No {name}"}}
    if not isinstance(d, dict) or d.get("_unreadable"):
        return None, {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note(name)]}
    return d, None


def _fw_words(v) -> str:
    return ", ".join(x for x in v if isinstance(x, str)) if isinstance(v, list) else ""


# The candidate batch's gate.json that a gate record names: the gate page shows its baseline and candidate values
_GATE_VALUES = re.compile(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(runs/stage=alpasim-batch/[\w=/.-]+/gate\.json)")


def gate_values_key(docs: dict) -> dict[str, tuple[str, str]]:
    """{name: (bucket, key)}: App.results reads it only when the bucket is the run's own"""
    g = docs.get("gate.json")
    m = _GATE_VALUES.fullmatch(str(g.get("values") or "")) if isinstance(g, dict) else None
    return {"values.json": (m.group(1), m.group(2))} if m and ".." not in m.group(2) else {}


def _gate_side_by_side(rel) -> dict[str, dict]:
    """Each metric of a relative gate.json as baseline → candidate in words. An event says its pair counts: a rounded
    rate hides a rare event"""
    out = {}
    for m in _fw_list(rel if isinstance(rel, dict) else {}, "metrics"):
        name, rate, delta = m.get("metric"), _fw_dict(m, "rate"), _fw_dict(m, "delta")
        k, n, d = _fw_dict(rate, "k"), _count(rate.get("n")), _finite(delta.get("mean"))
        kb, kc = _count(k.get("baseline")), _count(k.get("candidate"))
        if not isinstance(name, str):
            continue
        rule = {"stat": m.get("stat"), "max_drop": _finite(m.get("max_drop"))}
        if kb is not None and kc is not None and n:
            # an event is a failure: fewer pairs with it is better
            out[name] = {"say": f"{kb} → {kc} of {n} pairs", "n": n, "worse": kc > kb, "rise": kc - kb, **rule}
        elif d is not None:
            # pairs.py signs the change so that a positive mean is an improvement
            same = round(d, 4) == 0
            say = "No change" if same else f"{'Better' if d > 0 else 'Worse'} by {_g4(abs(d))}"
            out[name] = {"say": say, "n": _count(m.get("pairs")), "worse": not same and d < 0, "rise": None, **rule}
    return out


def _gate_rule(m: dict) -> str:
    st = _stat_term(m.get("stat"))
    return " · ".join(x for x in (str(m.get("tier") or ""), st["text"] if isinstance(st, dict) else st) if x)


def _gate_limit(stat, max_drop) -> str | None:
    """What a metric's Pass allows (gate_policy max_drop, pairs.py evaluate)"""
    x = _finite(max_drop)
    if x is None or x < 0:
        return None
    if stat == "new_events":
        n = int(x)
        return "no new event allowed" if n == 0 else f"at most {n} new event{'' if n == 1 else 's'} allowed"
    if stat == "mean_delta":
        return "no drop allowed" if x == 0 else f"a drop of at most {_g4(x)} allowed"
    if stat == "rate_delta":
        return "no rise allowed" if x == 0 else f"a rise of at most {_g4(x * 100)} points allowed"
    return None


def _side_of(side: dict, m: dict) -> dict | None:
    """A metric's baseline → candidate, only when the values match the record: the same pairs, and for an event the
    count change that its flips give"""
    s = side.get(m.get("metric"))
    pairs = _count(m.get("pairs"))
    if not s or (s["n"] is not None and pairs is not None and s["n"] != pairs):
        return None
    flips = [_count(m.get(k)) for k in ("pass_to_fail", "fail_to_pass")]
    if s["rise"] is not None and None not in flips and s["rise"] != flips[0] - flips[1]:
        return None
    return s


# run_diff.py diff_records changes in words. Others keep their names. harness: the deploy (run_diff DEPLOYED)
_CHANGE_WORDS = {
    "harness": "the deployed scripts and pins",
    "harness candidate": "the harness candidate",
    # one run recorded no request (part request, no name)
    "request": "the recorded request",
    "compute.instance_type": "the instance type",
    "compute.gpus": "the GPUs",
}
_PART_WORDS = {
    "request": "the {} parameter",
    "params": "the runner's {} setting",
    "inputs": "the input {}",
    "models": "the {} model",
    "components": "the {} component",
    "images": "the {} image",
}


def _change_say(c) -> str:
    c = _clean(c, 80)
    part, dot, name = c.partition(".")
    return _CHANGE_WORDS.get(c) or (_PART_WORDS[part].format(name) if dot and part in _PART_WORDS else c)


def _diff_say(diff: dict) -> str | None:
    """A runs diff's verdict in words, with its changes when attributable or confounded. None without a line."""
    line = _clean(diff["line"], 200) if isinstance(diff.get("line"), str) and diff["line"] else None
    ch = [_change_say(c) for c in diff.get("changes") or [] if isinstance(c, str) and c]
    if diff.get("verdict") == "attributable" and len(ch) == 1:
        return f"Attributable: one change, {ch[0]}"
    if diff.get("verdict") == "confounded" and len(ch) > 1:
        return f"Confounded: {len(ch)} changes, {', '.join(ch)}"
    return line[:1].upper() + line[1:] if line else None


def read_flywheel_gate(docs: dict, ctx: dict) -> dict:
    """A harness gate. Under pairs.MIN_SCENARIOS scenarios (an event rate also under MIN_RATE_N pairs) a metric is
    indicative: one scene's rollouts are not independent. The values are in the candidate batch's gate.json."""
    g, bad = _fw_file(docs, "gate.json")
    if bad:
        return bad
    lib, base, diff = (_fw_dict(g, k) for k in ("library", "baseline", "diff"))
    key, live = g.get("version_key"), g.get("live_version_key")
    # The main column: what was compared. What it was compared against: the Gate facts panel
    facts = [
        ["Component", g.get("component")],
        ["Version", _regkey(key), {"copy": key}],
        ["Candidate", g.get("candidate"), _fw_link(g.get("candidate"))],
        # the batches are the run page's Input rows: no fact repeats them
        ["Runs diff", _diff_say(diff)],
    ]
    panel = [
        ["State at the gate", g.get("state")],
        ["Approved live version", _regkey(live), {"copy": live}],
        ["Library", f"{lib.get('name')}@{lib.get('version')}" if lib.get("name") else None],
        ["Library sha256", _short(lib.get("sha256")), {"copy": lib.get("sha256")}],
        [
            "Baseline",
            (
                "Reused: an approval of the live version names it"
                if base.get("reused")
                else "A new batch on the deployed version"
            )
            if base.get("run")
            else None,
        ],
        ["Metric contract", f"v{g['contract']}" if isinstance(g.get("contract"), int) else None],
    ]
    items = []
    least = _count(g.get("min_pairs")) or AL.P.MIN_PAIRS
    vals = docs.get("values.json")
    side = _gate_side_by_side(vals) if isinstance(vals, dict) and not vals.get("_unreadable") else {}
    for m in _fw_list(g, "metrics"):
        p2f, f2p = _count(m.get("pass_to_fail")) or 0, _count(m.get("fail_to_pass")) or 0
        lamp = lamp_of(m.get("state"), FW_METRIC, ("unknown", "?"))
        # too few pairs: how many of the least that a decision needs
        if m.get("state") == "INSUFFICIENT_EVIDENCE" and _count(m.get("pairs")) is not None:
            lamp = {**lamp, "word": f"{lamp['word']} · {_count(m.get('pairs'))} of {least}"}
        s = _side_of(side, m)
        # a worse Pass passed by its limit: the word says so, never a bare Pass beside a count that rose. Without
        # values, an event's flips say it
        worse = s["worse"] if s else m.get("stat") in ("new_events", "rate_delta") and p2f > f2p
        if worse and m.get("state") == "PASS":
            lamp = {**lamp, "word": f"{lamp['word']}, within its limit"}
        limit = _gate_limit(m.get("stat"), s["max_drop"]) if s and s["stat"] == m.get("stat") else None
        # the key and meaning go in the name's ⓘ
        term = _metric_term(m.get("metric"))
        items.append(
            {
                "name": term["text"] if isinstance(term, dict) else term,
                **({"hint": term["title"]} if isinstance(term, dict) else {}),
                **({"note": rule} if (rule := " · ".join(x for x in (_gate_rule(m), limit) if x)) else {}),
                "status": lamp,
                "cells": [
                    s["say"] if s else "",
                    f"{p2f} / {f2p}",
                    str(_count(m.get("pairs"))) if _count(m.get("pairs")) is not None else "",
                    AL.scenarios_text(
                        {
                            "scenarios": _count(m.get("scenarios")),
                            "pairs": _count(m.get("pairs")),
                            "indicative": m.get("indicative") is True,
                        }
                    ),
                ],
            }
        )
    # caveats are warnings, not refusals
    warnings = [full for _, full in lib_flywheel.gate_warnings(g)]
    # plugin drivers: the evidence is only as good as their code. A note, no state change
    graded = AL.graded_line({"graded_by": g.get("graded_by")})
    if graded:
        by = _fw_dict(g, "graded_by")
        facts.append(
            [
                "Graded by plugin",
                f"baseline {AL.graded_text(by.get('baseline'))}, candidate {AL.graded_text(by.get('candidate'))}",
            ]
        )
    # The head counts the caveats (flywheel.js gateWord), so no caveat hides behind a bare GO
    status = lamp_of(g.get("verdict"), FW_VERDICT, ("unknown", "No verdict"))
    headline = _gate_word(g, status["word"])
    heads = ["Baseline → candidate", "Pairs worse / better", "Pairs", "Scenarios"]
    keep = [
        n
        for n, head in enumerate(heads)
        if head not in ("Baseline → candidate", "Scenarios") or any(i["cells"][n] for i in items)
    ]
    return {
        "status": status,
        "verdict": True,
        "facts": [f for f in facts if f[1] is not None],
        "panel": {"title": "Gate facts", "facts": [f for f in panel if f[1] is not None]},
        "columns": ["Metric", *(heads[n] for n in keep)],
        "items": [{**i, "cells": [i["cells"][n] for n in keep]} for i in items],
        "warnings": warnings,
        **({"headline": headline} if headline else {}),
        "notes": [graded] if graded else [],
        "about": [
            "Baseline → candidate: the candidate batch's gate results, an event's pairs with it on each side or the "
            "paired mean change in the metric's good direction. The verdict comes from the pairs and the flips"
        ],
    }


def line_flywheel_gate(g) -> dict | None:
    """The run list's Result: the verdict, as on its run page. A GO with warnings takes the caution lamp."""
    if not isinstance(g, dict) or g.get("_unreadable") or g.get("verdict") not in FW_VERDICT:
        return None
    # 12 characters, no ellipsis, as the Flywheel pages show a key
    key = str(g.get("version_key") or "")[:12]
    lamp, text = lamp_of(g["verdict"], FW_VERDICT, None), f"{g.get('component')} {key}".strip()
    word = _gate_word(g, lamp["word"])
    if word and lib_flywheel.gate_warnings(g):
        lamp = {"kind": "caution" if lamp["kind"] == "ok" else lamp["kind"], "word": word}
    # the word counts the caveats (60 characters), the title names each
    named = [short for short, _ in lib_flywheel.gate_warnings(g)] + lib_flywheel.gate_checks(g)
    return {**lamp, "text": text, **({"title": "; ".join(named)} if named else {})}


def _gate_word(g: dict, verdict: str) -> str | None:
    """A gate's verdict with its caveats, one form for its head, Output and run page. None without a caveat."""
    warns, c = [short for short, _ in lib_flywheel.gate_warnings(g)], lib_flywheel.gate_checks_word(g)
    n = len(warns)
    if not (n or c):
        return None
    count = f"{n} warning{'' if n == 1 else 's'}" if n else None
    word = ", ".join(x for x in (verdict, f"{count} ({'; '.join(warns)})" if n else None, c or None) if x)
    # a list's word fits 60 characters (finish_line): a longer one keeps the counts only
    return word if len(word) <= 60 else ", ".join(x for x in (verdict, count, c or None) if x)


MINE_NOT_READ = (
    "Mining reads only the launches that ended OK and are evidence of the driver. The others are no failures: they "
    "never become training candidates or sources of Transfer variants"
)


def read_flywheel_mine(docs: dict, ctx: dict) -> dict:
    """A failure set (flywheel mine). The triggering values stay in failures.json (Files)."""
    d, bad = _fw_file(docs, "failures.json")
    if bad:
        return bad
    scenes, c, split = _fw_list(d, "scenes"), _fw_dict(d, "counts"), _fw_dict(d, "split")
    rules = _fw_dict(d, "rules")
    n = lambda k: _count(c.get(k))  # noqa: E731
    # what a rollout can trigger on alone (mining.triggers)
    M = lib_flywheel.MINING
    trig = [
        m
        for m in M.triggers(
            {**rules, "metrics": _fw_dict(rules, "metrics"), "failed_rollouts": rules.get("failed_rollouts")}
        )
        if isinstance(m, str) and (AL.METRIC_RE.fullmatch(m) or m in (M.FELL_BEHIND, M.LEFT_PATH, M.FAILED))
    ]
    # the source batch is an Input row
    facts = [
        ["Rules", rules.get("source")],
        ["Triggers", ", ".join(_metric_label(m) for m in trig) or None],
        [
            "All of",
            "; ".join(
                f"{g} ({' and '.join(_metric_label(x) for x in lim)}): {k} failure{'s' if k != 1 else ''}"
                for g, lim, k in lib_flywheel.MINING.group_counts(d)
            )
            or None,
        ],
        ["Split", split.get("file") if split.get("checked") else "None: the training scenes were not checked"],
        [
            "Failures",
            f"{n('failures')} of {n('rollouts')} rollouts in {n('read')} of {n('launches')} launches"
            if None not in (n("failures"), n("rollouts"), n("read"), n("launches"))
            else None,
        ],
        [
            "Context only",
            # with left_logged_path off, a rollout that AlpaSim stopped scoring off the logged path is context too
            f"{n('context_only')} rollouts: a contact that did not trigger, "
            + (
                "or a progress or obstacle rule after a rear contact"
                if rules.get("left_logged_path")
                else "a progress or obstacle rule after a rear contact, or a scoring cut off the logged path"
            )
            if n("context_only")
            else None,
        ],
        ["Not read", str(len(d["not_read"])) if isinstance(d.get("not_read"), list) and d["not_read"] else None],
    ]
    # scenes that cannot fire some rules (MINING.not_evaluable)
    ne = _fw_list(d, "not_evaluable")
    per = [
        f"{w} on {k} scene{'s' if k != 1 else ''}"
        for s, w in (("NO_MAP", "No map"), ("NO_ACTORS", "No road users"))
        if (k := sum(1 for x in ne if x.get(s)))
    ]
    if per:
        facts.append(["Not evaluable", "; ".join(per) + ": the rules that need it cannot fire there"])
    items = []
    for s in scenes:
        fails = (
            [f for f in s.get("failures") or [] if isinstance(f, dict)] if isinstance(s.get("failures"), list) else []
        )
        runs = list(
            dict.fromkeys(lk["run_id"] for f in fails if (lk := _fw_link(f.get("launch"))) and lk["dir"] == "alpasim")
        )
        held = [x for x in s.get("held_out") or [] if isinstance(x, str)] if isinstance(s.get("held_out"), list) else []
        train = {
            True: "A training candidate",
            False: f"Held out ({held[0]})" if held else "Held out",
            None: "Not checked",
        }.get(s.get("training"), "?")
        items.append(
            {
                "name": str(s.get("key") or s.get("scene") or ""),
                "cells": [
                    str(len(fails)),
                    # the keys stay in failures.json
                    ", ".join(_metric_label(m) for m in s.get("metrics") if isinstance(m, str))
                    if isinstance(s.get("metrics"), list)
                    else "",
                    train,
                    # as the review cards say them
                    ", ".join(odd_say(t) for t in s.get("odd") if isinstance(t, str))
                    if isinstance(s.get("odd"), list)
                    else "",
                ],
                # the run ID is in the link
                **(
                    {
                        "runs": [
                            {
                                "b": "gpu",
                                "dir": "alpasim",
                                "run_id": r,
                                "label": "Open launch" + (f" {i}" if len(runs) > 1 else ""),
                            }
                            for i, r in enumerate(runs, 1)
                        ]
                    }
                    if runs
                    else {}
                ),
            }
        )
    word = f"{len(scenes)} scene{'s' if len(scenes) != 1 else ''} with a failure" if scenes else "No failure"
    # A count of failures takes the neutral mark, never a ✓. review: a scene can train
    review = any(s.get("training") is not False for s in scenes)
    if scenes and not review:
        word += ", all held out"
    # Launches that mine left out are no failures of the driver: no training or review action
    skipped = [
        {
            "name": str(x.get("launch") or "a launch without a run ID"),
            "cells": [str(x.get("reason") or (f"ended {x['status']}" if x.get("status") else "no status"))],
            **({"runs": [{**lk, "label": "Open launch"}]} if (lk := _fw_link(x.get("launch"))) else {}),
        }
        for x in _fw_list(d, "not_read")
    ]
    blocks = (
        [{"title": "Launches not read", "columns": ["Launch", "Why"], "items": skipped, "about": [MINE_NOT_READ]}]
        if skipped
        else []
    )
    return {
        "status": {"kind": "idle", "word": word},
        "review": review,
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Scene", "Failures", "Metrics", "Training", "ODD tags"],
        "items": items,
        "blocks": blocks,
        "notes": ["The metric values that triggered each failure stay in failures.json (Read it in Files)"]
        + (
            ["Review: keep the scenes that go to training and drop the others, on the mining review page (Next)"]
            if review
            else []
        ),
    }


# mining.py REASONS in words, for the review run's page and the review page
REVIEW_REASON_WORDS = {
    "benign-trigger": "Benign trigger",
    "simulator-artefact": "Simulator artefact",
    "map-problem": "Map problem",
    "label-problem": "Label problem",
    "other": "Other (note)",
}


def read_flywheel_review(docs: dict, ctx: dict) -> dict:
    """A review of a failure set (flywheel review). Next: the optional steps in the order of the Flywheel's strip."""
    d, bad = _fw_file(docs, "review.json")
    if bad:
        return bad
    kept, dropped = _fw_list(d, "kept"), _fw_list(d, "dropped")
    undecided = (
        [x for x in d.get("undecided") or [] if isinstance(x, str)] if isinstance(d.get("undecided"), list) else []
    )
    held = d.get("held_out") if isinstance(d.get("held_out"), list) else []
    facts = [
        ["Mine run", d.get("mine_run"), _fw_link(d.get("mine_run"))],
        ["Kept", str(len(kept))],
        ["Dropped", str(len(dropped))],
        ["Undecided", str(len(undecided))],
        ["Held out", str(len(held))],
        ["Split", None if d.get("split_checked") else "None: the training scenes were not checked"],
        ["Note", d.get("note") if isinstance(d.get("note"), str) else None],
    ]
    items = [
        *({"name": str(x.get("key") or ""), "status": {"kind": "ok", "word": "Keep"}, "cells": [""]} for x in kept),
        *(
            {
                "name": str(x.get("key") or ""),
                "status": {"kind": "idle", "word": "Drop"},
                "cells": [REVIEW_REASON_WORDS.get(str(x.get("reason") or ""), str(x.get("reason") or ""))],
            }
            for x in dropped
        ),
        # (i): an undecided scene waits and nothing is broken
        *({"name": k, "status": {"kind": "info", "word": "Undecided"}, "cells": [""]} for k in undecided),
        # held out: in the validation or gold set, so it never trains
        *(
            {"name": k, "status": {"kind": "idle", "word": "Held out"}, "cells": ["In the validation or gold set"]}
            for k in held
            if isinstance(k, str) and k not in {str(x.get("key") or "") for x in dropped}
        ),
    ]
    status = (
        {"kind": "ok", "word": "Complete"}
        if d.get("complete") is True
        else {"kind": "caution", "word": f"{len(undecided)} undecided"}
    )
    # The policy-failures export: the role takes no --since
    rid = _run_id(ctx)
    # Variants first, as the strip's Next says
    variants = (
        {
            "title": "Variants of the kept failures (optional)",
            "place": "next",
            "commands": [hints.cmd(["flywheel", "generate"], review=f"flywheel-review/{rid}", preset="<presets>")],
            "notes": ["The plan of Transfer runs on the kept failures' scenes, one for each preset"],
        }
        if d.get("complete") is True and kept and rid
        else None
    )
    export = (
        {
            "title": "Export for a trainer of your own (optional)",
            "place": "next",
            "commands": [
                hints.cmd(
                    ["flywheel", "export", "policy"],
                    review=f"flywheel-review/{rid}",
                    criteria="<criteria.yaml>",
                    eval_library="<library.yaml>",
                )
            ],
            "notes": [
                "The plan of a policy-failures version: each kept failure of a scene from your drives whose launch "
                "kept its steps "
                "(--keep-steps), with the criteria and the held-out library sealed in it"
            ],
        }
        if d.get("complete") is True and kept and rid
        else None
    )
    return {
        "status": status,
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Scene", "Reason"],
        "items": items,
        "blocks": [b for b in (variants, export) if b],
        "notes": []
        if d.get("complete") is True
        else ["The undecided scenes block training: a later review of the same mine run names every decision again"],
    }


def _gain_words(v, points: bool = False) -> str:
    """A gain signed by the metric's direction (above 0 is better) in words. points: rates, in percentage points."""
    d = _finite(v)
    if d is None:
        return ""
    pts = abs(d) * 100
    # a gain under half a point keeps its digits (never "Better by 0 points")
    size = (
        (f"{pts:.0f} point{'' if round(pts) == 1 else 's'}" if pts >= 0.5 else f"{_g4(pts)} points")
        if points
        else _g4(abs(d))
    )
    return "No change" if d == 0 else f"{'Better' if d > 0 else 'Worse'} by {size}"


def _fw_num(v) -> str:
    """A signed change to 4 significant digits (+0.0833)."""
    x = _finite(v)
    return "" if x is None else f"{x:+.4g}"


def read_flywheel_cycle(docs: dict, ctx: dict) -> dict:
    """A cycle record (flywheel cycle close). The step navigator shows the steps that it ran, not a fact here."""
    d, bad = _fw_file(docs, "cycle.json")
    if bad:
        return bad
    try:
        lib_flywheel.CY.check_cycle(d)
        lib_flywheel.CY.stages(d)
    except (lib_flywheel.CY.Refused, AttributeError, TypeError):
        return {
            "status": {"kind": "unknown", "word": "Not a cycle record"},
            "notes": ["cycle.json is not one of flywheel cycle close (v1): Read it in Files"],
        }
    ev, sel = _fw_dict(d, "evaluation"), _fw_dict(d, "selection")
    fs, rv, tr = _fw_dict(sel, "failure_set"), _fw_dict(sel, "review"), _fw_dict(d, "training")
    base = _fw_dict(d, "baseline")
    att = d.get("attributable")
    facts = [
        ["Loop", d.get("loop")],
        ["Pipeline", d.get("pipeline") if isinstance(d.get("pipeline"), str) else None],
        [
            "Attributable",
            "Yes (one change)"
            if att is True
            else f"No: {d.get('diff')}"
            if att is False
            else "Not compared (no batch with a baseline)",
        ],
        ["Changed", _fw_words(d.get("changed")) or None],
        ["Baseline", base.get("run"), _fw_link(base.get("run"))],
        ["Failure set", fs.get("run"), _fw_link(fs.get("run"))],
        ["Review", rv.get("run"), _fw_link(rv.get("run"))],
        ["Training", tr.get("run"), _fw_link(tr.get("run"))],
    ]
    items = [
        {
            "name": str(r.get("run") or ""),
            "cells": [str(r.get("role") or "")],
            **({"link": lk} if (lk := _fw_link(r.get("run"))) else {}),
        }
        for r in _fw_list(d, "runs")
    ]
    # A run in the Runs table is no fact too: its role cell says it. cycle.json is a bucket file: a run field that is
    # not a string is no key of the set
    listed = {it["name"] for it in items}
    said = {f[1]: f[0].lower() for f in facts if len(f) == 3 and isinstance(f[1], str) and f[1] in listed}
    for it in items:
        what = said.get(it["name"])
        if what and what != it["cells"][0].lower():
            it["cells"] = [f"{it['cells'][0]} ({what})" if it["cells"][0] else what]
    facts = [f for f in facts if not (len(f) == 3 and isinstance(f[1], str) and f[1] in listed)]
    loop = _fw_dict(ev, "improve") if not ev.get("gates") else {}  # the improve loop's own verdict gave the gain
    # Without the improve loop the gain is of event metrics (rates in %, change in points). Its criteria are means
    pct = lambda v: "" if (x := _finite(v)) is None else f"{x * 100:.0f} %"  # noqa: E731
    gain = [
        {
            **(
                {"name": t["text"], "hint": t["title"]}
                if isinstance(t := _metric_term(str(m)), dict)
                else {"name": str(m)}
            ),
            "status": lamp_of(g.get("state"), FW_METRIC, ("unknown", "?")),
            "cells": [
                str(_count(g.get("n"))) if _count(g.get("n")) is not None else "",
                # a lower collision rate reads as better, never as +0.1 beside two rates that fell
                _gain_words(g.get("delta"), points=not loop),
                _g4(_finite(g.get("baseline"))) if loop else pct(g.get("baseline")),
                _g4(_finite(g.get("candidate"))) if loop else pct(g.get("candidate")),
            ],
        }
        for m, g in (d.get("gain") or {}).items()
        if isinstance(g, dict)
    ]
    if loop:
        facts.insert(1, ["Improve loop's verdict", loop.get("run"), _fw_link(loop.get("run"))])
    # The gain is the evidence for the verdict: its block is open
    blocks = (
        [
            {
                "title": "Against the declared criteria",
                "columns": ["Criterion", "Rollouts", "Change", "Baseline mean", "Trained mean"],
                "items": gain,
                "open": True,
                "about": [
                    "Change is the trained mean against the baseline's in the metric's direction: Better means the "
                    "trained weights are better, also for a metric where lower is better. A criterion with a fixed "
                    "target has no baseline"
                ],
            }
        ]
        if gain and loop
        else [
            {
                "title": "Gain against the baseline",
                "columns": ["Metric", "Pairs", "Change", "Baseline rate", "Candidate rate"],
                "items": gain,
                "open": True,
                "about": [
                    "Change is the mean paired delta in the metric's direction: Better means the candidate is better, "
                    "also for a metric where lower is better. The rates are of event metrics only"
                ],
            }
        ]
        if gain
        else []
    )
    return {
        "status": lamp_of(ev.get("verdict"), FW_VERDICT, ("idle", "No verdict")),
        "verdict": True,
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Run", "Role"],
        "items": items,
        "blocks": blocks,
    }


def line_flywheel_cycle(d) -> dict | None:
    if not isinstance(d, dict) or d.get("_unreadable") or not isinstance(d.get("evaluation"), dict):
        return None
    # Inner loop, not a bare word under the verdict
    loop = str(d.get("loop") or "")
    return {
        **lamp_of(d["evaluation"].get("verdict"), FW_VERDICT, ("idle", "No verdict")),
        "text": f"{loop.capitalize()} loop" if loop else "",
    }


# The DATASET_REF of a Policy candidate's export: it opens the export's page
POLICY_REF = re.compile(
    re.escape(layout.FLYWHEEL_EXPORTS["policy"]) + r"/([a-z0-9][a-z0-9_.-]{0,63})@(v[0-9]{3})#sha256:[0-9a-f]{64}"
)
# A driver plugin's version is graded by its own code (byo-models D9)
GRADED_PLUGIN = (
    "Graded by plugin: the plugin's own code ran in each launch of its evidence, so it can change the metrics of its "
    "own run. Each decision of its version records graded_by: plugin"
)


def _names(v) -> str | None:
    """A wheel's entry point names, from a list or a map."""
    got = sorted(str(x) for x in v if isinstance(x, str)) if isinstance(v, (list, dict)) else []
    return ", ".join(got) or None


def _plugin_candidate(d: dict, rid: str) -> dict:
    """A Policy candidate: a trained driver plugin. The wheel's facts come from its inspection: none of its code ran
    (byo-models D6)."""
    vals, plug, wheel, tr = (_fw_dict(d, k) for k in ("values", "plugin", "wheel", "trained_on"))
    comp, key = d.get("component"), d.get("version_key")
    ref = tr.get("ref") if isinstance(tr.get("ref"), str) else None
    m = POLICY_REF.fullmatch(ref or "")
    page = f"{m[1]}@{m[2]}" if m else None
    sha = lambda k: [_short(vals.get(k)), {"copy": vals.get(k)}]  # noqa: E731
    types = [t for t in d.get("types") or [] if isinstance(t, str)] if isinstance(d.get("types"), list) else []
    dist, ver = wheel.get("dist"), wheel.get("version")
    facts = [
        ["Component", comp],
        ["Version", _regkey(key), {"copy": key}],
        ["State", d.get("state")],
        ["Artefact", "A trained driver plugin (driver_plugin)"],
        ["Driver", vals.get("driver")],
        ["Wheel", f"{dist}=={ver}" if isinstance(dist, str) and isinstance(ver, str) else None],
        ["Licence", wheel.get("license")],
        ["Models", _names(wheel.get("models"))],
        ["post_eval hooks", _names(wheel.get("post_eval"))],
        ["Wheel sha256", *sha("driver_plugin")],
        ["Weights sha256", *sha("driver_weights")],
        ["Data sha256", *sha("driver_data")]
        if vals.get("driver_data")
        else ["Data", "None (the version names no data)"],
        ["Requirements sha256", *sha("requirements")] if vals.get("requirements") else ["Requirements", "None"],
        ["Wheel key", plug.get("DRIVER_PLUGIN")],
        ["Instance types", " ".join(types) or "The default of a plugin"],
        ["Trained on", page or ref, {"export": page} if page else None],
        ["Dataset reference", ref, {"copy": ref, "mono": True} if ref else None],
        ["Rows", str(tr["rows"]) if _count(tr.get("rows")) is not None else None],
        ["Criteria sha256", _short(tr.get("criteria_sha256")), {"copy": tr.get("criteria_sha256")}],
        ["Export complete at", tr.get("complete_at")],
    ]
    # the plans name only checked forms
    try:
        lib_flywheel.layout.registry_prefix(comp if isinstance(comp, str) else "")
        ok = bool(rid) and isinstance(vals.get("driver"), str) and bool(AL.DRIVER_RE.fullmatch(vals["driver"]))
    except (ValueError, TypeError):
        ok = False
    nxt = [
        {
            "title": "Run it in the Policy's library",
            "place": "next",
            "commands": [
                hints.cmd(["pipeline", "library"], "<library.yaml>"),
                hints.cmd(
                    ["flywheel", "registry", "approve"],
                    comp,
                    f"flywheel-candidate/{rid}",
                    evidence="alpasim-batch/<run-id>",
                ),
            ],
            "notes": [
                f"Add the driver entry {{driver: {vals.get('driver')}, policy_candidate: {rid}}} to the library's "
                "scenarios next to the baseline driver: the plan reads the candidate's values and labels its results "
                f"{vals.get('driver')}@candidate:{rid}. Then the owner decides on the batch: its run page has the "
                "Decision panel. Both are plans; the operator starts each",
            ],
        }
    ]
    return {
        "status": lamp_of(d.get("state"), CANDIDATE_LAMP, ("unknown", "Recorded")),
        "facts": [f for f in facts if f[1] is not None],
        "notes": [
            GRADED_PLUGIN,
            "An erase of a drive whose rows are in the export deletes that export, not this candidate: its run, its "
            "record and its objects under models/alpasim/ stay, and the erase plan names them as a manual step",
        ],
        "blocks": nxt if ok else [],
    }


def read_flywheel_candidate(docs: dict, ctx: dict) -> dict:
    """A harness candidate and its gate's plan. A Policy candidate is _plugin_candidate's."""
    d, bad = _fw_file(docs, "candidate.json")
    if bad:
        return bad
    if d.get("artefact") == "driver_plugin":
        return _plugin_candidate(d, _run_id(ctx))
    comp, key, rid = d.get("component"), d.get("version_key"), _run_id(ctx)
    over = d.get("overrides") if isinstance(d.get("overrides"), dict) else {}
    facts = [
        ["Component", comp],
        ["Version", _regkey(key), {"copy": key}],
        ["State", d.get("state")],
        ["Approved live version", _regkey(d.get("live_version_key")), {"copy": d.get("live_version_key")}],
        ["Pins", ", ".join(sorted(k for k in over if isinstance(k, str))) or None],
        ["Also changed", _fw_words(d.get("also_changed")) or None],
        ["Commit", _short(d.get("git_sha")), {"copy": d.get("git_sha")}],
    ]
    try:
        lib_flywheel.layout.registry_prefix(comp)
        ok = bool(rid)
    except (ValueError, TypeError):
        ok = False
    # The gate takes AlpaSim's pins only, the only pins that a run can override (bin/flywheel.py gate_library)
    table = repo.stages().HARNESS_PINS
    stages_of = sorted({table[p][0] for p in over if p in table})
    if not ok or stages_of != ["alpasim"]:
        gate = []
    else:
        gate = [
            {
                "title": "Gate it",
                "place": "next",
                "commands": [hints.cmd(["flywheel", "gate"], comp, candidate=f"flywheel-candidate/{rid}")],
                "notes": [
                    "The plan: the baseline, the candidate batch with --harness and the pairs per metric. Run it "
                    "from the deployed commit; the operator starts it"
                ],
            }
        ]
    return {
        "status": lamp_of(d.get("state"), CANDIDATE_LAMP, ("unknown", "Recorded")),
        "facts": [f for f in facts if f[1] is not None],
        "blocks": gate,
    }


# verdict.py SCOPES. heldout: a library of scenes that the loop did not train on
IMPROVE_SCOPE = {"train": "training", "heldout": "held-out"}


def _criterion_term(c: dict) -> str:
    """A criterion's metric inside a sentence: its first capital lowered, unless it starts an acronym."""
    w = _metric_label(c.get("metric")) or "?"
    return w if w[1:2].isupper() else w[:1].lower() + w[1:]


def _criterion_said(c: dict) -> str:
    """A criterion's value against the baseline's mean or its bound, in words (verdict.py)."""
    term, st = _criterion_term(c), c.get("status")
    if st == "MISSING":
        return f"{term} has no value: no rollout has it"
    if st == "NO_ACTORS":
        return f"{term} has no evidence: no other road user in the scored window"
    t = c.get("target") if isinstance(c.get("target"), dict) else {}
    m = _g4(_finite(c.get("measured"))) or "—"
    if "vs" in t:
        d = (lib_bench.measure("library", str(c.get("metric") or "")) or {}).get("direction")
        return f"{term} {m} against the baseline's {_g4(_finite(c.get('baseline'))) or '—'}" + (
            f" ({d} is better)" if d and st != "PASS" else ""
        )
    bound, word = ("min", "at least") if "min" in t else ("max", "at most")
    limit = _g4(_finite(t.get(bound)))
    if st == "PASS":
        return f"{term} {m} ({word} {limit})"
    return f"{term} {m}, {'below' if bound == 'min' else 'above'} the target of {word} {limit}"


def _improve_story(rows: list, overall: str, sc: dict | None, lost: set, crit, ctx: dict) -> dict:
    """An improve verdict's lead lines and the head's line of a FAIL. A FAIL that only a lost scene made (verdict.py
    LOST_REASON) is said once."""
    vd = lib_flywheel.VERDICT
    paired = (sc or {}).get("paired")
    on = f"the same {_plural(paired, 'scene')}" if _count(paired) else "the same scenes"
    answer = (
        "It passed"
        if overall == "PASS"
        else "It did not pass"
        if overall == "FAIL"
        else "It passed the criteria measured so far"
    )
    lead = [
        f"The improve loop's verdict: the trained driver against the baseline on {on} in AlpaSim, by the criteria "
        f"set before training. {answer}."
    ]
    by_lost = lambda c: isinstance(c.get("reason"), str) and c["reason"].startswith(vd.LOST_REASON)  # noqa: E731
    held = lambda c: " on held-out scenes" if c.get("scope") == "heldout" else ""  # noqa: E731
    short = [c for c in rows if c.get("status") in ("FAIL", "MISSING", "NO_ACTORS") and not by_lost(c)]
    fell = [_criterion_said(c) + held(c) for c in short]
    if lost:
        fell.append(f"the trained run did not end {_plural(len(lost), 'scene')} that the baseline ended")
    met = [_criterion_said(c) + held(c) for c in rows if c.get("status") == "PASS"]
    said = ([f"Fell short: {'; '.join(fell)}."] if fell else []) + ([f"Passed: {'; '.join(met)}."] if met else [])
    if said:
        lead.append(" ".join(said))
    lib = _fw_dict(crit, "eval_library")
    on_lib = f"library {lib['name']} v{lib['version']}" if lib.get("name") and lib.get("version") else "its library"
    pending = [c for c in rows if c.get("status") == "PENDING"]
    if pending:
        lead.append(
            f"Still to run: the held-out check on {on_lib}, scenes that the driver did not train on. "
            + (
                "It cannot change this verdict: a criterion did not pass already."
                if overall == "FAIL"
                else "Only it shows whether the driver drives better beyond its training scenes."
            )
        )
    elif not any(c.get("scope") == "heldout" for c in rows):
        lead.append(
            "It covers the scenes that the driver trained on: a held-out criterion with --eval-library checks scenes "
            "that it did not train on."
        )
    if overall == "FAIL":
        lead.append(
            "Next: open the trained run to see where its rollouts fell short. To train more, run the loop again with "
            "more steps (--steps) or more scenes."
        )
    elif pending:
        lib_file = lib.get("file") if isinstance(lib.get("file"), str) and lib["file"] else "<library.yaml>"
        plan = hints.cmd(["flywheel", "verdict", ctx.get("execution") or "<execution>"], eval_library=lib_file)
        lead.append(f"Next: plan the held-out check from your terminal: `{plan}`")
    # The head's line (run.js runContext): a count when the names are long
    terms = [_criterion_term(c) for c in short] + ([_plural(len(lost), "lost scene")] if lost else [])
    if not terms:
        return {"lead": lead}
    head = "Fell short on " + (f"{', '.join(terms[:-1])} and {terms[-1]}" if len(terms) > 1 else terms[0])
    return {
        "lead": lead,
        "headline": head if len(head) <= 100 or len(terms) == 1 else f"Fell short on {len(terms)} criteria",
    }


def read_improve(docs: dict, ctx: dict) -> dict:
    """An improve loop's verdict run. heldout.json's rows replace the pending held-out rows of verdict.json. ctx
    execution: the loop's execution name for the held-out plan."""
    v, bad = _fw_file(docs, "verdict.json")
    if bad:
        crit = docs.get("criteria.json")
        if docs.get("verdict.json") is None and isinstance(crit, dict) and not crit.get("_unreadable"):
            return {
                "status": {"kind": "idle", "word": "Not yet"},
                "facts": [["Criteria", str(len(_fw_list(crit, "criteria")))]],
                "notes": ["The loop writes verdict.json after the trained AlpaSim run"],
            }
        return bad
    # an unreadable heldout.json replaces no rows (as lib flywheel.verdict_summary)
    held = docs.get("heldout.json")
    held = held if isinstance(held, dict) and not held.get("_unreadable") else None
    rows = [
        *(c for c in _fw_list(v, "criteria") if not held or c.get("scope") != "heldout"),
        *(_fw_list(held, "criteria") if held else []),
    ]

    def target(t) -> str:
        if not isinstance(t, dict):
            return ""
        if "vs" in t:
            return "not worse than the baseline"
        return f"at least {_g4(_finite(t.get('min')))}" if "min" in t else f"at most {_g4(_finite(t.get('max')))}"

    items = [
        {
            "name": str(c.get("name") or ""),
            "status": lamp_of(c.get("status"), FW_METRIC, ("unknown", "?")),
            "cells": [
                _metric_term(c.get("metric")),
                IMPROVE_SCOPE.get(c.get("scope"), str(c.get("scope") or "")),
                target(c.get("target")),
                _g4(_finite(c.get("measured"))),
                _g4(_finite(c.get("baseline"))),
                str(_count(c.get("n"))) if _count(c.get("n")) is not None else "",
            ],
            # A pending row's reason is the lead's Still to run line
            **(
                {"note": c["reason"]}
                if isinstance(c.get("reason"), str) and c["reason"] and c.get("status") != "PENDING"
                else {}
            ),
        }
        for c in rows
    ]
    # Over both files' rows, as the CLI has it (verdict.overall)
    vd = lib_flywheel.VERDICT
    overall = vd.overall([c for c in rows if c.get("status") in vd.STATUSES], v.get("scenes"))
    # FAIL: no improvement on its criteria (⊘), not a failed run
    word = {"PASS": ("ok", "Pass"), "FAIL": ("negative", "Did not pass"), "PENDING": ("idle", "Pending")}
    # A scene that the trained run lost is a FAIL of the change under test, not a missing pair. lost reads the same
    # scenes as overall, so the lamp and its notes agree
    sc = (vd.states(v) or {}).get("scenes")
    lost = set(vd.lost(v.get("scenes")))
    side = {"ok": "ended", "failed": "only failed rollouts", "absent": "no rollout"}
    # verdict.json's own word only where it differs from the page's verdict
    facts = [
        ["verdict.json", str(v.get("overall") or "") if v.get("overall") != overall else None],
        [
            "heldout.json",
            str(held.get("overall")) if held else "Not readable" if docs.get("heldout.json") is not None else None,
        ],
        ["Baseline", _fw_dict(v, "baseline").get("run"), _fw_link(_fw_dict(v, "baseline").get("run"))],
        ["Trained", _fw_dict(v, "trained").get("run"), _fw_link(_fw_dict(v, "trained").get("run"))],
        ["Metric contract", f"v{v['contract']}" if isinstance(v.get("contract"), int) else None],
        [
            "Scenes",
            (vd.NO_SCENE_REASON if sc.get("no_scene_id") else f"{sc['paired']} paired, {len(sc['left_out'])} left out")
            if sc
            else None,
        ],
    ]
    notes = [
        f"Left out {x['scene']}: baseline {side[x['baseline']]}, trained {side[x['trained']]}"
        + ("; the trained run lost it, so the verdict does not pass" if x["scene"] in lost else " (in no measure)")
        for x in (sc or {}).get("left_out", [])
    ]
    # a lost scene whose ID or record may not print still says why the lamp fails
    unnamed = len(lost - {x["scene"] for x in (sc or {}).get("left_out", [])})
    if unnamed:
        notes.append(
            f"{unnamed} lost scene{'s' if unnamed > 1 else ''} with an ID that is not shown: the verdict does not pass"
        )
    crit = docs.get("criteria.json")
    story = _improve_story(rows, overall, sc, lost, crit if isinstance(crit, dict) else {}, ctx) if rows or lost else {}
    return {
        "status": lamp_of(overall if rows or lost else None, word, ("unknown", "No criteria")),
        "verdict": True,
        **story,
        "facts": [f for f in facts if f[1] is not None],
        # Trained and Baseline: each driver's mean on the criterion's scenes
        "columns": ["Criterion", "Metric", "Scenes", "Target", "Trained", "Baseline", "N"],
        "items": items,
        **({"notes": notes} if notes else {}),
    }


# --- Rollout steps (--keep-steps, rollout_steps.py) and the policy export (policy_failures.py)
# App checks the index against run.json and the scene's lineage first (R-CONF): a confidential scene gets counts only
STEPS_OUTPUT = "rollout_steps"  # run.json output with index.json's sha256 (run_alpasim.sh)
STEPS_ROLLOUTS = 500  # rollouts listed, and refused ones
STEPS_DRAWN = 1500  # first steps of one rollout that the page draws
PATH_POINTS = 1500  # points of the recorded path and of the ego path
PLAN_POINTS = 64  # points of one plan and of one route
STEP_FRAMES = 32  # frames of one step (one per camera: rollout_steps.py MAX_CAMERAS)
STEPS_COUNTS = ("steps", "frames", "frames_skipped", "frames_duplicate", "ego_poses", "logged_poses", "cameras")
STEP_ID = re.compile(r"[A-Za-z0-9@=._-]{1,160}")  # a clipgt_id or rollout_id (rollout_facts.py ID_RE)
STEP_FRAME = re.compile(r"frames/[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[0-9]{1,20}\.(?:jpg|png)")  # rollout_steps.py
CONF_STEPS = (
    "A scene from NVIDIA or PhysicalAI-AV, or a run whose data cannot be traced: its steps are confidential. The "
    "page shows the counts only, no frame and no step"
)


def step_ids_ok(clip, rid) -> bool:
    """A clipgt_id and a rollout_id that name a folder of steps/ (no . or ..)."""
    return all(isinstance(x, str) and STEP_ID.fullmatch(x) and x not in (".", "..") for x in (clip, rid))


def steps_output_sha(doc) -> str | None:
    """The sha256 of steps/index.json that run.json records, else None."""
    outs = doc.get("outputs") if isinstance(doc, dict) and isinstance(doc.get("outputs"), list) else []
    shas = {str(e.get("sha256") or "") for e in outs if isinstance(e, dict) and e.get("name") == STEPS_OUTPUT}
    sha = next(iter(shas)) if len(shas) == 1 else ""
    return sha if _SHA_HEX.fullmatch(sha) else None


def steps_asked(doc) -> bool:
    """KEEP_STEPS=1 in run.json request.params: the runner records no param."""
    req = doc.get("request") if isinstance(doc, dict) and isinstance(doc.get("request"), dict) else {}
    return isinstance(req.get("params"), dict) and req["params"].get("KEEP_STEPS") == "1"


def jsonl_rows(body: bytes | None, limit: int) -> tuple[list, bool]:
    """(JSON objects, cut) of a JSON-lines body read up to limit + 1 bytes. Past limit, the cut last line is dropped."""
    if not body:
        return [], False
    cut = len(body) > limit
    lines = body[:limit].decode("utf-8", "replace").splitlines()
    rows = []
    for line in lines[:-1] if cut else lines:
        try:
            v = json.loads(line)
        except ValueError:
            continue
        if isinstance(v, dict):
            rows.append(v)
    return rows, cut


def steps_index_view(index: dict) -> dict:
    """steps/index.json's counts, IDs and refusal reasons only, so also for a confidential scene."""
    ok = [
        r
        for r in index.get("rollouts") or []
        if isinstance(r, dict) and step_ids_ok(r.get("clipgt_id"), r.get("rollout_id"))
    ]
    bad = [r for r in index.get("refused") or [] if isinstance(r, dict)]
    rows = [
        {
            "clipgt_id": r["clipgt_id"],
            "rollout_id": r["rollout_id"],
            **{k: _count(r.get(k)) for k in STEPS_COUNTS},
            "egomotion_error_model": r["egomotion_error_model"]
            if isinstance(r.get("egomotion_error_model"), bool)
            else None,
        }
        for r in ok[:STEPS_ROLLOUTS]
    ]
    refused = [
        {
            "clipgt_id": _clean(r.get("clipgt_id") or "", 160),
            "rollout_id": _clean(r.get("rollout_id") or "", 160),
            "why": _clean(r.get("why") or "no reason given", 200),
        }
        for r in bad[:STEPS_ROLLOUTS]
    ]
    total = lambda k: sum(_count(r.get(k)) or 0 for r in ok)  # noqa: E731
    return {
        "rollouts": rows,
        "refused": refused,
        "totals": {"rollouts": len(ok), "steps": total("steps"), "frames": total("frames"), "refused": len(bad)},
        "more": max(0, len(ok) - STEPS_ROLLOUTS) + max(0, len(bad) - STEPS_ROLLOUTS),
    }


def _xy(p) -> list | None:
    """[x, y] of a position or pose, to the centimetre. None when not finite."""
    xy = [_finite(v) for v in p[:2]] if isinstance(p, list) and len(p) >= 2 else [None]
    return None if None in xy else [round(xy[0], 2), round(xy[1], 2)]


def _thin(pts: list, n: int) -> list:
    """At most about n of the points, evenly spread, and the last one."""
    if len(pts) <= n:
        return pts
    k = math.ceil(len(pts) / n)
    return pts[::k] + ([pts[-1]] if (len(pts) - 1) % k else [])


def _pose7(p) -> list | None:
    """A pose [x, y, z, qw, qx, qy, qz] of finite values with a rotation, else None."""
    v = [_finite(x) for x in p] if isinstance(p, list) and len(p) == 7 else [None]
    return v if None not in v and any(v[3:]) else None


def _to_local(pose: list, v) -> list | None:
    """[x, y] in the local frame of a rig-frame point v (a route waypoint), by the rig's pose (rollout_steps.py
    FRAMES)."""
    w = [_finite(x) for x in v[:3]] if isinstance(v, list) and len(v) >= 3 else [None]
    if None in w:
        return None
    x, y, _, qw, qx, qy, qz = pose
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    vx, vy, vz = w
    lx = (1 - 2 * (qy * qy + qz * qz)) * vx + 2 * (qx * qy - qw * qz) * vy + 2 * (qx * qz + qw * qy) * vz + x
    ly = 2 * (qx * qy + qw * qz) * vx + (1 - 2 * (qx * qx + qz * qz)) * vy + 2 * (qy * qz - qw * qx) * vz + y
    return [round(lx, 2), round(ly, 2)]


def rollout_view(prefix: str, steps: list, cut: bool, ego: list, logged: list, cal) -> dict:
    """One rollout of steps/ (prefix: its folder) for the page to draw, in the local frame. A step's frames are the
    driver's since the step before: only files of rollout_steps.py's form under prefix."""
    poses = sorted(
        (t, p)
        for r in ego
        if (t := _count(r.get("timestamp_us"))) is not None and (p := _pose7(r.get("pose"))) is not None
    )
    times = [t for t, _ in poses]

    def ego_at(t):
        """The ego pose nearest in time to t."""
        if t is None or not poses:
            return None
        i = bisect.bisect_left(times, t)
        return poses[min((j for j in (i - 1, i) if 0 <= j < len(poses)), key=lambda j: abs(times[j] - t))][1]

    out = []
    for s in steps[:STEPS_DRAWN]:
        route = s.get("route") if isinstance(s.get("route"), dict) else {}
        pose = ego_at(_count(route.get("timestamp_us")))
        pts = [_to_local(pose, w) for w in route.get("waypoints") or []] if pose else []
        plan = [_xy(p.get("pose")) for p in s.get("plan") or [] if isinstance(p, dict)]
        now = ego_at(_count(s.get("time_now_us")))
        frames = [
            f for f in s.get("frames") or [] if isinstance(f, dict) and STEP_FRAME.fullmatch(str(f.get("file") or ""))
        ]
        out.append(
            {
                "step": _count(s.get("step")),
                "time_now_us": _count(s.get("time_now_us")),
                "time_query_us": _count(s.get("time_query_us")),
                "warmup": s["warmup"] if isinstance(s.get("warmup"), bool) else None,
                "at": _xy(now) if now else None,
                "plan": _thin([p for p in plan if p], PLAN_POINTS),
                "route": _thin([p for p in pts if p], PLAN_POINTS),
                "frames": [
                    {
                        "camera": f["file"].split("/")[1],
                        "frame_start_us": _count(f.get("frame_start_us")),
                        "key": prefix + f["file"],
                    }
                    for f in frames[:STEP_FRAMES]
                ],
            }
        )
    cal = cal if isinstance(cal, dict) and not cal.get("_unreadable") else {}
    ses = cal.get("session") if isinstance(cal.get("session"), dict) else {}
    cams = cal.get("cameras") if isinstance(cal.get("cameras"), list) else []
    res = lambda c: (
        f"{c['resolution_w']}×{c['resolution_h']}"
        if _count(c.get("resolution_w")) and _count(c.get("resolution_h"))
        else None
    )  # noqa: E731
    return {
        "steps": out,
        "cut": cut or len(steps) > STEPS_DRAWN,
        "logged": _thin([p for r in logged if (p := _xy(r.get("pose")))], PATH_POINTS),
        "ego": _thin([_xy(p) for _, p in poses], PATH_POINTS),
        "warmup": sum(1 for s in out if s["warmup"]),
        "session": {
            "scene_id": _clean(ses.get("scene_id") or "", 160) or None,
            **{
                k: _count(ses.get(k))
                for k in ("n_sim_steps", "control_timestep_us", "render_start_timestamp_us", "force_gt_duration_us")
            },
            "egomotion_error_model": ses["egomotion_error_model"]
            if isinstance(ses.get("egomotion_error_model"), bool)
            else None,
        },
        "cameras": [
            {
                "camera": _clean(c.get("camera") or "", 64),
                "model": _clean(c.get("model") or "", 40) or None,
                "resolution": res(c),
                "shutter": _clean(c.get("shutter") or "", 40) or None,
                **({"scene": s} if (s := _steps_scene(c.get("scene"))) else {}),
            }
            for c in cams[:STEP_FRAMES]
            if isinstance(c, dict)
        ],
    }


def _steps_scene(s) -> dict | None:
    """A world-model run's scene camera (calibration.json scene): its own model and size, which the driver's frames are
    in. The camera above is AlpaSim's FTheta CameraSpec, scaled or fitted to it."""
    if not isinstance(s, dict):
        return None
    own = s["scene_model"] if isinstance(s.get("scene_model"), dict) else {}
    top = _finite((s["fit"] if isinstance(s.get("fit"), dict) else {}).get("max_px"))
    return {
        "camera": _clean(s.get("scene_camera") or "", 64) or None,
        "model": _clean(own.get("model") or "", 40) or None,
        "resolution": (_wh(own) or "").replace("x", "×") or None,
        "frames": s.get("frames") == "scene_model",
        "fitted": s["fitted"] if isinstance(s.get("fitted"), bool) else None,
        "fit_max_px": round(top, 2) if top is not None else None,
    }


def _target_text(t) -> str:
    """A criterion's target (verdict.py criteria) in words."""
    if not isinstance(t, dict):
        return ""
    if "vs" in t:
        return "not worse than the baseline"
    return f"at least {_g4(_finite(t.get('min')))}" if "min" in t else f"at most {_g4(_finite(t.get('max')))}"


def _criteria_view(criteria) -> dict | None:
    """criteria.json of a policy export in the page's form."""
    if not isinstance(criteria, dict):
        return None
    sha = lambda v: v if isinstance(v, str) and _SHA_HEX.fullmatch(v) else None  # noqa: E731
    lib = criteria.get("eval_library") if isinstance(criteria.get("eval_library"), dict) else None
    return {
        "file": _clean(criteria.get("file") or "", 80) or None,
        "sha256": sha(criteria.get("sha256")),
        "contract": _count(criteria.get("contract")),
        "criteria": [
            {
                "name": _clean(c.get("name") or "", 80),
                "metric": _clean(c.get("metric") or "", 80),
                "metric_say": _metric_term(c.get("metric")),
                "scope": _clean(c.get("scope") or "", 20),
                "target": _target_text(c.get("target")),
            }
            for c in criteria.get("criteria") or []
            if isinstance(c, dict)
        ][:100],
        "library": {
            "name": _clean(lib.get("name") or "", 80) or None,
            "version": _clean(lib.get("version"), 20) if lib.get("version") is not None else None,
            "set": _clean(lib.get("set") or "", 20) or None,
            "sha256": sha(lib.get("sha256")),
        }
        if lib
        else None,
    }


def _policy_row(r: dict) -> dict:
    """One manifest row of a policy export. Metrics are names only, never a value: the Flywheel views' rule."""
    st = r["steps"] if isinstance(r.get("steps"), dict) else {}
    p = layout.parse_key("artifacts", str(st.get("prefix") or "") + "SHA256SUMS")
    parts = (
        str(p.get("path") or "").split("/") if p and p.get("template") == "run" and p.get("stage") == "alpasim" else []
    )
    ok = len(parts) == 4 and parts[0] == "steps" and step_ids_ok(parts[1], parts[2])
    f = r["failure"] if isinstance(r.get("failure"), dict) else {}
    drv = r["driver"] if isinstance(r.get("driver"), dict) else {}
    plugin = drv.get("driver_plugin_sha256")
    return {
        "scene": _clean(r.get("scene") or "", 200),
        "nurec_run": _clean(r.get("nurec_run") or "", 80) or None,
        "launch": p["run_id"] if ok else None,
        "clipgt_id": parts[1] if ok else None,
        "rollout_id": parts[2] if ok else None,
        "start_us": _count(r.get("start_us")),
        "driver": _clean(drv.get("name") or "", 80) or None,
        "plugin": plugin[:12] if isinstance(plugin, str) and _SHA_HEX.fullmatch(plugin) else None,
        "metrics": (
            ms := sorted(_clean(m, 80) for m in (f.get("metrics") if isinstance(f.get("metrics"), dict) else {}))[:20]
        ),
        # the keys stay for the trainer's file
        "metric_say": [_metric_label(m) for m in ms],
        "at_s": _finite(f.get("at_s")),
        "steps": _count(st.get("steps")),
        "frames": _count(st.get("frames")),
        "split": _clean(r.get("split") or "", 20) or None,
        "pii": _clean(r.get("pii") or "", 20) or None,
    }


def policy_version_view(version: dict, criteria, rows: list) -> dict:
    """A policy-failures version for its page, rows by scene."""
    sha = lambda v: v if isinstance(v, str) and _SHA_HEX.fullmatch(v) else None  # noqa: E731
    facts = {
        **{
            k: _clean(version.get(k), 200) if isinstance(version.get(k), str) else None
            for k in ("kind", "schema", "role", "review_run", "mine_run", "created_at")
        },
        **{k: sha(version.get(k)) for k in ("review_sha256", "failures_sha256", "criteria_sha256", "manifest_sha256")},
        **{k: _count(version.get(k)) for k in ("rows", "refused")},
        "pii": [
            _clean(p, 40)
            for p in (version["pii"] if isinstance(version.get("pii"), list) else [])
            if isinstance(p, str)
        ][:8],
    }
    out = sorted(
        (_policy_row(r) for r in rows if isinstance(r, dict)),
        key=lambda x: (x["scene"], x["launch"] or "", x["clipgt_id"] or "", x["rollout_id"] or ""),
    )
    review = next((r["review"] for r in rows if isinstance(r, dict) and isinstance(r.get("review"), dict)), {})
    return {
        "facts": facts,
        "criteria": _criteria_view(criteria),
        "rows": out,
        "scenes": len({x["scene"] for x in out}),
        "note": _clean(review.get("note"), 300) if isinstance(review.get("note"), str) and review.get("note") else None,
    }


GEN = repo.load("scripts/flywheel/generate.py")


def read_flywheel_generate(docs: dict, ctx: dict) -> dict:
    """A generate run (flywheel generate). No event seconds: they are results of failures.json."""
    d, bad = _fw_file(docs, "generate.json")
    if bad:
        return bad
    try:
        GEN.check(d)
    except GEN.Refused as e:
        return {"status": {"kind": "unknown", "word": "Other form"}, "notes": [_clean(str(e), 300)]}
    jobs, refused = [j for j in d["jobs"] if isinstance(j, dict)], [x for x in d["refused"] if isinstance(x, dict)]
    started = [j for j in jobs if isinstance(j.get("run"), str) and j["run"]]
    presets = _fw_words(d.get("presets")) if isinstance(d.get("presets"), list) else d.get("presets")

    ok = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    secs = d.get("seconds")
    length = lambda j: j["seconds"] if ok(j.get("seconds")) else secs if ok(secs) else None  # noqa: E731

    # in the scene's time (0–10 s)
    def window(j: dict) -> str:
        a, n = j.get("start_s"), length(j)
        return f"{a:g}–{a + n:g} s" if ok(a) and ok(n) else f"{n:g} s long" if ok(n) else ""

    items = [
        {
            "name": str(j.get("scene") or ""),
            "status": {"kind": "ok", "word": "Started"} if j in started else {"kind": "failed", "word": "Not started"},
            "cells": [
                window(j),
                str(len(j["failures"])),
                ", ".join(x for x in j["keep_classes"] if isinstance(x, str)),
            ],
            **({"link": lk} if j in started and (lk := _fw_link(j["run"])) else {}),
        }
        for j in jobs
    ] + [
        {
            "name": str(x.get("scene") or ""),
            "status": {"kind": "idle", "word": "Left out"},
            "cells": ["", "", ""],
            **({"note": x["why"]} if isinstance(x.get("why"), str) and x["why"] else {}),
        }
        for x in refused
    ]
    status = (
        {"kind": "ok", "word": f"{_plural(len(started), 'Transfer job')} started"}
        if started
        else {"kind": "caution", "word": "No Transfer job started"}
    )
    # only when the job rows do not all say it
    same = bool(jobs) and all(length(j) == secs for j in jobs)
    return {
        "status": status,
        "facts": [
            f
            for f in (
                # the review and mine runs are Input rows
                ["Presets", presets if isinstance(presets, str) and presets else None],
                ["Window", f"{secs:g} s" if ok(secs) and not same else None],
                ["Jobs", str(len(jobs))],
                ["Left out", str(len(refused)) if refused else None],
            )
            if f[1] is not None
        ],
        "columns": ["Scene", "Window", "Failures", "Kept classes"],
        "items": items,
    }
