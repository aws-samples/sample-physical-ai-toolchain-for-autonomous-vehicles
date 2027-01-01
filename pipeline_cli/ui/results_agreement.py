"""The Results of a flywheel-agreement run: the rollout judge's agreement with the owner's labels on a holdout.

R-CONF keeps the rates out of the CLI; the run page shows them with its PhysicalAI-AV tag. The page decides nothing."""

from __future__ import annotations

from pipeline_cli.lib import rollout_judge as lib_rj
from pipeline_cli.ui.results_words import (
    _clean,
    _count,
    _finite,
    _fw_dict,
    _fw_link,
    _fw_list,
    _run_id,
    _short,
    _words,
    lamp_of,
)

AGREEMENT_FILE = lib_rj.JC.AGREEMENT_FILE
# A FAIL is a check that ran and said no (⊘), not a failure (×)
AGREE_VERDICT = {
    "PASS": ("ok", "Agrees with your labels"),
    "FAIL": ("negative", "Does not agree"),
    "INSUFFICIENT_EVIDENCE": ("caution", "Too few labels"),
}
CHECK_SAY = {
    "fail_recall": (
        "Catches your fails",
        "fail_recall: of the rollouts that you labelled fail, the share that the judge called fail. An inconclusive "
        "answer is a miss",
    ),
    "pass_recall": (
        "Clears your passes",
        "pass_recall: of the rollouts that you labelled pass, the share that the judge called pass. An inconclusive "
        "answer is a miss",
    ),
    "inconclusive": (
        "Inconclusive answers",
        "inconclusive: of the rollouts with a pass or fail label, the share that the judge gave no pass or fail",
    ),
    "flip_rate": (
        "Changed answers on a repeat",
        "flip_rate: of the rollouts that a second judge run of the same version judged again, the share with "
        "another answer",
    ),
}
# checks of the rate itself against the limit, not its Wilson lower bound (judge_check._check most)
AT_MOST = ("inconclusive", "flip_rate")
CHECK_ORDER = {k: n for n, k in enumerate(CHECK_SAY)}
# a stratum: the scorers' status of its rollouts (judge_check.STATUSES)
STRATUM_SAY = {
    s: f"Where the scorers {words}"
    for s, words in zip(lib_rj.JC.STATUSES, ("said fail", "said pass", "gave no score"), strict=True)
}
EARLIER_SHOWN = 5  # earlier agreement runs that Provenance links


def _pct(v) -> str:
    x = _finite(v)
    return "—" if x is None else f"{x * 100:.1f}".removesuffix(".0") + "%"


def _rate_say(r: dict) -> str:
    """A rate with its Wilson interval: 91.3% [84–95.8%]."""
    w = r.get("wilson") if isinstance(r.get("wilson"), list) and len(r["wilson"]) == 2 else None
    if _finite(r.get("rate")) is None:
        return ""
    if not w or _finite(w[0]) is None or _finite(w[1]) is None:
        return _pct(r["rate"])
    return f"{_pct(r['rate'])} [{_pct(w[0]).removesuffix('%')}–{_pct(w[1])}]"


def _k_of_n(r: dict) -> str:
    k, n = _count(r.get("k")), _count(r.get("n"))
    return f"{k} of {n}" if k is not None and n is not None else ""


def _check_lamp(x: dict) -> dict:
    st = x.get("state")
    if st == "PASS":
        return {"kind": "ok", "word": "Meets"}
    if st == "FAIL":
        return {"kind": "negative", "word": "Above limit" if x.get("check") in AT_MOST else "Below limit"}
    if st == "INSUFFICIENT_EVIDENCE":
        n, m = _count(x.get("n")), _count(x.get("minimum"))
        return {"kind": "caution", "word": f"Too few · {n} of {m}" if n is not None and m is not None else "Too few"}
    return lamp_of(st, {}, ("unknown", "?"))


def _needs(x: dict) -> str:
    m = _count(x.get("minimum"))
    rule = f"≤ {_pct(x.get('limit'))}" if x.get("check") in AT_MOST else f"Lower bound ≥ {_pct(x.get('limit'))}"
    return f"{rule}, n ≥ {m}" if m is not None else rule


def _check_name(x: dict) -> tuple[str, str]:
    name, hint = CHECK_SAY.get(str(x.get("check")), (_clean(_words(x.get("check") or "?"), 60), ""))
    return name, hint


def _check_row(x: dict) -> dict:
    name, hint = _check_name(x)
    stratum = x.get("stratum")
    return {
        "name": name,
        **({"hint": hint} if hint else {}),
        **({"note": STRATUM_SAY.get(stratum, f"Stratum {_clean(stratum, 40)}")} if isinstance(stratum, str) else {}),
        "status": _check_lamp(x),
        "cells": [_rate_say(x), _k_of_n(x), _needs(x)],
    }


def _missed(checks: list) -> str:
    """A family's checks that miss their limit, in words."""
    out = []
    for x in checks:
        if x.get("state") == "FAIL":
            name = _check_name(x)[0]
            s = STRATUM_SAY.get(x.get("stratum"))
            out.append(f"{name} ({s[:1].lower()}{s[1:]})" if s else name)
    return "; ".join(out)


def _families(doc: dict, crit: dict) -> dict | None:
    fams = _fw_dict(doc, "families")
    covered = {f for f in doc.get("covered_families") or [] if isinstance(f, str)}
    least = _count(crit.get("min_family"))
    items = []
    for f, v in sorted(fams.items()):
        if not isinstance(v, dict):
            continue
        n, checks = _count(v.get("n")), _fw_list(v, "checks")
        if v.get("checked") is not True:
            lamp = {"kind": "idle", "word": f"Advisory · {n} of {least}" if n is not None and least else "Advisory"}
        elif f in covered:
            lamp = {"kind": "ok", "word": "Covered"}
        else:
            lamp = lamp_of(
                v.get("verdict"),
                {
                    "PASS": ("ok", "Meets its checks"),
                    "FAIL": ("negative", "Below limit"),
                    "INSUFFICIENT_EVIDENCE": ("caution", "Too few labels"),
                },
                ("unknown", "?"),
            )
        meets = sum(x.get("state") == "PASS" for x in checks)
        missed = _missed(checks)
        items.append(
            {
                "name": _clean(f, 80),
                "status": lamp,
                **({"note": f"Misses: {missed}"} if missed else {}),
                "cells": ["" if n is None else str(n), f"{meets} of {len(checks)} checks meet" if checks else ""],
            }
        )
    if not items:
        return None
    return {
        "title": "Policy families",
        "open": True,
        "lead": ["A PASS covers the families that meet their own checks; any other family stays advisory"],
        "columns": ["Policy family", "Rollouts", "Checks"],
        "items": items,
    }


def _modes(ms: dict) -> dict | None:
    modes = _fw_dict(ms, "modes")
    items = []
    for mode, r in sorted(modes.items()):
        if not isinstance(r, dict):
            continue
        said = _fw_dict(r, "judge")
        items.append(
            {
                "name": _clean(_words(mode), 60).capitalize(),
                **(
                    {"note": f"Indicative: fewer than {lib_rj.JC.MIN_MODE_N} of your fails"}
                    if r.get("indicative") is True
                    else {}
                ),
                "cells": [
                    _k_of_n(r),
                    _rate_say(r),
                    ", ".join(f"{_clean(_words(w), 40)} {c}" for w, c in sorted(said.items()) if _count(c)),
                ],
            }
        )
    if not items:
        return None
    # the majority baseline is one guess for all fails: compare it over all modes, as a constant guess scores 100% on
    # its own mode and 0% on the others
    base = _fw_dict(ms, "mode_baseline")
    rs = [r for r in modes.values() if isinstance(r, dict) and _count(r.get("k")) is not None and _count(r.get("n"))]
    k, n = sum(r["k"] for r in rs), sum(r["n"] for r in rs)
    notes = (
        [
            f"Over all modes the judge names your mode for {k} of {n} fails ({_pct(k / n)}); always guessing "
            f"{_clean(_words(base['value']), 40)} would name it for {_pct(base.get('rate'))}"
        ]
        if n and isinstance(base.get("value"), str) and _finite(base.get("rate")) is not None
        else []
    )
    return {
        "title": "Failure modes",
        "lead": [
            "Of the rollouts that you labelled fail with a mode and that the judge answered: the share where the judge "
            "called fail with the same mode. Not in the verdict"
        ],
        "columns": ["Your mode", "Judge agrees", "Rate [95% interval]", "Judge said"],
        "items": items,
        "notes": notes,
    }


def _fault(ms: dict) -> dict | None:
    r = _fw_dict(ms, "fault")
    if not _count(r.get("n")):  # no collision that both called, with a fault label
        return None
    return {
        "title": "Fault in collisions",
        "lead": [
            "Collisions that you and the judge both called a collision, with your fault label: the share with the "
            "same fault (ego or unclear). Not in the verdict"
        ],
        "facts": [
            ["Same fault", _k_of_n(r)],
            ["Rate [95% interval]", _rate_say(r)],
            *([["Indicative", f"Fewer than {lib_rj.JC.MIN_MODE_N} collisions"]] if r.get("indicative") is True else []),
        ],
    }


def _scorers(ms: dict) -> dict | None:
    s = _fw_dict(ms, "scorers")
    rows = [
        ("Extra catches", "extra_catches", "you said fail, the scorers said pass and the judge said fail"),
        ("Scorer misses", "scorer_misses", "you said fail and the scorers said pass"),
        ("False alarms", "false_alarms", "you said pass and the judge said fail"),
    ]
    facts = [[name, f"{_count(s[k])}: {why}"] for name, k, why in rows if _count(s.get(k)) is not None]
    if not facts:
        return None
    return {
        "title": "Against the scorers",
        "lead": ["Counts of the held-out rollouts. Not in the verdict"],
        "facts": facts,
    }


def _weighted(doc: dict) -> dict | None:
    w = _fw_dict(doc, "weighted")
    if not w:
        return None
    k, k95, base = _finite(w.get("kappa")), w.get("kappa95"), _fw_dict(w, "baseline")
    kappa = None
    if k is not None:
        lo, hi = (_finite(x) for x in k95) if isinstance(k95, list) and len(k95) == 2 else (None, None)
        kappa = f"{k:.2f}" + (f" [{lo:.2f}–{hi:.2f}]" if lo is not None and hi is not None else "")
    facts = [
        ["Accuracy", _pct(w.get("accuracy")) if _finite(w.get("accuracy")) is not None else None],
        [
            "Coverage accuracy",
            _pct(w.get("coverage_accuracy")) if _finite(w.get("coverage_accuracy")) is not None else None,
        ],
        ["Precision on fails", _pct(w.get("precision")) if _finite(w.get("precision")) is not None else None],
        ["Kappa [95% interval]", kappa],
        [
            "Baseline",
            f"Always {_clean(base['value'], 20)}: {_pct(base.get('rate'))}"
            if isinstance(base.get("value"), str)
            else None,
        ],
    ]
    worse = w.get("no_better")
    return {
        "title": "Weighted to the batch",
        **(
            {"status": {"kind": "caution", "word": _clean(worse, 60).capitalize()}}
            if isinstance(worse, str) and worse
            else {}
        ),
        "lead": [
            "Each rollout weighted by its stratum's share of the batch: the sample holds more scorer fails than the "
            "batch, so the plain rates read too well. Not in the verdict"
        ],
        "facts": facts,
    }


def _review(doc: dict) -> dict | None:
    rv = _fw_dict(doc, "review")
    if not rv:
        return None
    c, ms = _fw_dict(rv, "counts"), _fw_dict(rv, "measures")
    bias = _clean(rv.get("bias") or "", 300)
    items = []
    for key, name in (("fail_recall", "Catches the review's fails"), ("pass_recall", "Clears the review's passes")):
        r = _fw_dict(ms, key)
        if r:
            items.append(
                {
                    "name": name,
                    **({"note": "Indicative: too few labels"} if r.get("indicative") is True else {}),
                    "cells": [_rate_say(r), _k_of_n(r)],
                }
            )
    run = rv.get("run") if isinstance(rv.get("run"), str) else None
    return {
        "title": "Review labels",
        "status": {"kind": "idle", "word": "Out of the verdict"},
        "lead": [bias[:1].upper() + bias[1:]] if bias else ["Not blind; out of the verdict"],
        "facts": [
            ["Review", run, _fw_link(run)] if run else ["Review", None],
            [
                "Answered",
                f"{_count(c.get('answered'))} rollouts with a review label that the judge judged"
                if _count(c.get("answered")) is not None
                else None,
            ],
            [
                "Left out",
                f"cannot tell {_count(c.get('cannot_tell')) or 0}, not judged {_count(c.get('not_judged')) or 0}",
            ],
            ["Inconclusive", str(_count(c.get("inconclusive"))) if _count(c.get("inconclusive")) is not None else None],
        ],
        "columns": ["Measure", "Rate [95% interval]", "Labels"],
        "items": items,
    }


def _criteria_say(c: dict) -> tuple[str | None, str | None]:
    """(the minimums, the limits) of the criteria in words."""
    mins = [
        (k, w)
        for k, w in (
            ("min_items", "rollouts"),
            ("min_fails", "fails"),
            ("min_passes", "passes"),
            ("min_scenes", "scenes"),
            ("min_stratum", "per stratum"),
            ("min_family", "per family"),
            ("min_repeat", "repeated"),
        )
        if _count(c.get(k)) is not None
    ]
    lim = [
        f"{w} {'≤' if k in AT_MOST else '≥'} {_pct(c[k])}"
        for k, w in (
            ("fail_recall", "fail recall"),
            ("pass_recall", "pass recall"),
            ("inconclusive", "inconclusive"),
            ("flip_rate", "flip rate"),
        )
        if _finite(c.get(k)) is not None
    ]
    return (", ".join(f"{c[k]} {w}" for k, w in mins) or None), ("; ".join(lim) or None)


def _provenance(doc: dict) -> dict:
    judge, repeat, sample = (_fw_dict(doc, k) for k in ("judge", "repeat", "sample"))
    labels, crit, hold = _fw_dict(doc, "labels"), _fw_dict(doc, "criteria"), _fw_dict(doc, "holdout")
    mins, lims = _criteria_say(_fw_dict(crit, "criteria"))
    ref = labels.get("ref") if isinstance(labels.get("ref"), str) else None
    jrun, rrun = judge.get("run"), repeat.get("run")
    srun, src = sample.get("run"), sample.get("source")
    earlier = [r for r in hold.get("runs") or [] if isinstance(r, str)]
    # with flip_rate in the criteria, a missing repeat run is why that check is short
    no_repeat = (
        "None: the flip rate has no repeated answers"
        if "flip_rate" in _fw_dict(crit, "criteria")
        else "None: no flip rate"
    )
    facts = [
        ["Judge run", jrun, _fw_link(jrun)] if isinstance(jrun, str) else ["Judge run", None],
        ["Judge revision", _short(judge.get("revision")), {"copy": judge.get("revision")}],
        ["Judge contract", _short(judge.get("contract")), {"copy": judge.get("contract")}],
        ["Repeat run", rrun, _fw_link(rrun)] if isinstance(rrun, str) else ["Repeat run", no_repeat],
        ["Sample", srun, _fw_link(srun)] if isinstance(srun, str) else ["Sample", None],
        ["Sample source", src, _fw_link(src)] if isinstance(src, str) else ["Sample source", None],
        # the reference without its hash (a 64-character line wraps badly)
        ["Labels", ref.partition("#")[0] if ref else None],
        ["Labels sha256", _short(labels.get("manifest_sha256")), {"copy": labels.get("manifest_sha256")}],
        ["Criteria sha256", _short(crit.get("sha256")), {"copy": crit.get("sha256")}],
        ["Minimums", mins],
        ["Limits", lims],
        ["Holdout sha256", _short(hold.get("sha256")), {"copy": hold.get("sha256")}],
        ["Earlier checks of this holdout", str(len(earlier)) if earlier else "None"],
    ]
    shown = earlier[-EARLIER_SHOWN:]
    items = [{"name": _clean(r, 80), **({"link": lk} if (lk := _fw_link(r)) else {})} for r in shown]
    return {
        "title": "Provenance",
        "facts": facts,
        **({"columns": ["Earlier agreement run"], "items": items} if items else {}),
        **(
            {"notes": [f"The {len(shown)} newest of {len(earlier)} earlier agreement runs"]}
            if len(earlier) > len(shown)
            else {}
        ),
    }


def _headline(doc: dict, checks: list) -> str | None:
    """The head's line on a FAIL or INSUFFICIENT_EVIDENCE; None on a PASS, where a headline is a caveat (run.js
    outcomeLamp)."""
    v = doc.get("verdict")
    if v == "FAIL":
        n = sum(x.get("state") == "FAIL" for x in checks)
        fams = sum(isinstance(f, dict) and f.get("verdict") == "FAIL" for f in _fw_dict(doc, "families").values())
        parts = [
            ("1 check misses its limit" if n == 1 else f"{n} checks miss their limit") if n else "",
            f"{fams} famil{'y' if fams == 1 else 'ies'} below limit" if fams else "",
        ]
        return ", ".join(p for p in parts if p) or None
    short = [s for s in doc.get("short") or [] if isinstance(s, str) and s]
    if short:
        return short[0][:1].upper() + short[0][1:]
    few = [x for x in checks if x.get("state") == "INSUFFICIENT_EVIDENCE"]
    if few and _flip_short(few) and len(few) == 1:
        # the line says what gives the repeated answers (_status)
        return "The flip rate needs a second judge run of the same version"
    return f"{len(few)} check{'' if len(few) == 1 else 's'} with too few labels" if few else None


def _flip_short(checks: list) -> bool:
    return any(x.get("check") == "flip_rate" and x.get("state") == "INSUFFICIENT_EVIDENCE" for x in checks)


def _status(doc: dict, missing: tuple[str, str] | None) -> dict | str:
    """The verdict lamp. When only the flip rate is short, more labels do not help: Too few repeated answers."""
    if (
        doc.get("verdict") == "INSUFFICIENT_EVIDENCE"
        and _flip_short(_fw_list(doc, "checks"))
        and not lib_rj.short_of_labels(doc)
    ):
        return {"kind": "caution", "word": "Too few repeated answers"}
    return lamp_of(doc.get("verdict"), AGREE_VERDICT, missing)


def read_flywheel_agreement(docs: dict, ctx: dict) -> dict:
    """An agreement check's Results. Next: the approval plan on a PASS, the labels plan on INSUFFICIENT_EVIDENCE."""
    doc = docs.get(AGREEMENT_FILE)
    if doc is None:
        return {"status": {"kind": "unknown", "word": f"No {AGREEMENT_FILE}"}}
    if not isinstance(doc, dict) or doc.get("_unreadable"):
        return {
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [f"{AGREEMENT_FILE} is not JSON or is too large: Read it in Files"],
        }
    rid = _run_id(ctx)
    checks = _fw_list(doc, "checks")
    judge, labels, c = _fw_dict(doc, "judge"), _fw_dict(doc, "labels"), _fw_dict(doc, "counts")
    crit, hold = _fw_dict(doc, "criteria"), _fw_dict(doc, "holdout")
    key = judge.get("version_key")
    n = {k: _count(c.get(k)) for k in ("answered", "scenes", "dev_left_out", "revised_left_out", "cannot_tell")}
    covered = [_clean(f, 80) for f in doc.get("covered_families") or [] if isinstance(f, str)]
    # what it was measured with goes to the panel
    facts = [
        ["Covers", ", ".join(covered) if covered else None],
        ["Judge version", _short(key), {"copy": key}],
        [
            "Holdout",
            f"{n['answered']} rollouts with a pass or fail label, {n['scenes']} scenes"
            if n["answered"] is not None and n["scenes"] is not None
            else None,
        ],
        [
            "Left out",
            f"dev {n['dev_left_out'] or 0}, revised {n['revised_left_out'] or 0}, cannot tell {n['cannot_tell'] or 0}",
        ],
    ]
    panel = [
        ["Judge model", _clean(judge["model"], 120) if isinstance(judge.get("model"), str) else None],
        [
            "Labels",
            f"{_clean(labels['dataset'], 64)}@{_clean(labels.get('version') or '', 8)}"
            if isinstance(labels.get("dataset"), str)
            else None,
        ],
        ["Criteria", _clean(crit["file"], 120) if isinstance(crit.get("file"), str) else None],
    ]
    warnings = [s[:1].upper() + s[1:] for s in doc.get("short") or [] if isinstance(s, str) and s]
    tries = _count(hold.get("contracts"))
    if tries and tries > 1:
        # bin/flywheel.py counts the judge contracts scored on this holdout
        warnings.append(
            f"{tries} judge contracts were scored on this holdout. Each try fits it a little, so a PASS after several "
            "tries is less sure: a new sample with another seed gives a fresh holdout"
        )
    blocks = [
        _families(doc, _fw_dict(crit, "criteria")),
        _modes(_fw_dict(doc, "measures")),
        _fault(_fw_dict(doc, "measures")),
        _scorers(_fw_dict(doc, "measures")),
        _weighted(doc),
        _review(doc),
        _provenance(doc),
    ]
    approve = lib_rj.agreement_approve(doc, rid) if rid else None
    more = lib_rj.agreement_labels_plan(doc)
    if approve:
        blocks.append(
            {
                "title": "Approve this judge version",
                "place": "next",
                "commands": [approve],
                "notes": [
                    "Your decision: the page approves nothing. In this sample the judge stays advisory; a gate on it "
                    "is an organisation step"
                ],
            }
        )
    elif more:
        blocks.append(
            {
                "title": "Label more of the sample",
                "place": "next",
                "commands": [more],
                "notes": [
                    "Then check the agreement again on the new labels version, with the same criteria: the holdout "
                    "keeps them"
                ],
            }
        )
    elif doc.get("verdict") == "INSUFFICIENT_EVIDENCE" and _flip_short(checks):
        # a second judge run, not labels: no command, as that run has its own plan
        blocks.append(
            {
                "title": "Judge the sample again",
                "place": "next",
                "notes": [
                    "The flip rate needs a second judge run of the same judge version on the sample, made with "
                    "--no-reuse. "
                    "Then check the agreement again with --repeat-run rollout-judge/<run-id>"
                ],
            }
        )
    headline = _headline(doc, checks)
    # the head's line says it once: not again as the first warning
    warnings = [w for w in warnings if w != headline]
    return {
        "status": _status(doc, ("unknown", "No verdict")),
        "verdict": True,
        "facts": [f for f in facts if f[1] is not None],
        "panel": {"title": "Agreement facts", "facts": [f for f in panel if f[1] is not None]},
        "warnings": warnings,
        "columns": ["Check", "Rate [95% interval]", "Labels", "Needs"],
        # each check's strata together, as written
        "items": [
            _check_row(x) for x in sorted(checks, key=lambda x: CHECK_ORDER.get(x.get("check"), len(CHECK_ORDER)))
        ],
        "blocks": [b for b in blocks if b],
        **({"headline": headline} if headline else {}),
        "about": [
            "Rate [95% interval]: the judge's rate on your held-out labels and its Wilson interval. A recall meets its "
            "limit when the interval's lower bound reaches it; inconclusive and changed answers meet theirs when the "
            "rate is at most the limit"
        ],
    }


def line_flywheel_agreement(doc) -> dict | None:
    """The run list's Result: the verdict lamp and the judge version, never a value (R-CONF)."""
    if not isinstance(doc, dict) or doc.get("_unreadable") or doc.get("verdict") not in AGREE_VERDICT:
        return None
    key = str(_fw_dict(doc, "judge").get("version_key") or "")[:12]
    return {**_status(doc, None), "text": f"rollout-judge {key}".strip()}
