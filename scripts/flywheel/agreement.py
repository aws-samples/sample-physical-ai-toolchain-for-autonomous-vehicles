#!/usr/bin/env python3
"""agreement.py: the agreement of machine labels with people's judged values, field by field (judge_check.py).
Standard library only, loaded by path with pairs.py, on Python 3.10 and newer. Results are per field, never one weighted
number: a judged set that oversamples rare values does not give the population's rate. Callers follow R-CONF.
"""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load("_pai_fw_pairs_agreement", HERE / "pairs.py")

KINDS = ("enum", "multi", "bool", "int")
STATES = ("value", "unsure", "skip")
VERDICTS = ("agreement", "disagreement", "inconclusive", "skip")


class _NoTags:
    def __repr__(self) -> str:
        return "NO_TAGS"


# A row without machine tags: inconclusive. None, a missing value of a tagged row, is a disagreement.
NO_TAGS = _NoTags()


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _person_value(value, kind: str):
    """The person's value, checked. The judged set's writer refuses bad values, so one here is a caller's error."""
    ok = {
        "enum": isinstance(value, str),
        "multi": isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value),
        "bool": isinstance(value, bool),
        "int": _is_int(value),
    }[kind]
    if not ok:
        raise ValueError(f"a {kind} value cannot be {value!r}")
    return value


def verdict(person, machine_value, kind: str, tolerance: int = 0) -> str:
    """ "agreement", "disagreement", "inconclusive" or "skip" for one field of one row. person is {state, value?}
    (None: not judged). Raises ValueError on a bad kind, state, tolerance or person's value."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)} (got {kind!r})")
    if not _is_int(tolerance) or tolerance < 0 or (tolerance and kind != "int"):
        raise ValueError(f"tolerance must be an integer of 0 or more, only on an int field (got {tolerance!r})")
    state = "skip" if person is None else person.get("state") if isinstance(person, dict) else None
    if state not in STATES:
        raise ValueError(f"a label state must be one of {', '.join(STATES)} (got {state!r})")
    if state == "skip":
        return "skip"
    if state == "unsure" or machine_value is NO_TAGS:
        return "inconclusive"
    if "value" not in person:
        raise ValueError("a label of state value needs its value")
    want, got = _person_value(person["value"], kind), machine_value
    if kind == "multi":
        same = isinstance(got, (list, tuple)) and set(got) == set(want)
    elif kind == "int":
        same = _is_int(got) and abs(got - want) <= tolerance
    elif kind == "bool":
        same = isinstance(got, bool) and got == want
    else:
        same = isinstance(got, str) and got == want
    return "agreement" if same else "disagreement"


def _baseline(values: list, kind: str, tolerance: int) -> dict:
    """{value, rate}: the value that agrees with most of the person's values, and its share."""
    if kind == "int" and tolerance and values:
        seen = set(values)
        best = min(
            range(min(values) - tolerance, max(values) + tolerance + 1),
            key=lambda c: (-sum(abs(v - c) <= tolerance for v in values), c not in seen, c),
        )
        return {"value": best, "rate": sum(abs(v - best) <= tolerance for v in values) / len(values)}
    value, rate = P.majority_baseline([sorted(set(v)) if kind == "multi" else v for v in values])
    return {"value": value, "rate": rate}


def score(rows, machine: dict, fields, kinds: dict, min_n: int, tolerances: dict | None = None) -> dict:
    """{fields, rows}: the agreement of each field over the judged rows. machine maps a row ID to its tags, or None
    without tags. n = agree + disagree; a multi field gives each value its {tp, fp, fn}."""
    tolerances = tolerances or {}
    if not _is_int(min_n) or min_n < 0:
        raise ValueError(f"min_n must be an integer of 0 or more (got {min_n!r})")
    missing = [f for f in fields if f not in kinds]
    if missing:
        raise ValueError(f"no kind for field(s) {', '.join(missing)}")
    words = {f: {w: 0 for w in VERDICTS} for f in fields}
    judged: dict[str, list] = {f: [] for f in fields}
    per_value: dict[str, dict] = {f: {} for f in fields if kinds[f] == "multi"}
    out_rows = []
    for r in rows:
        rid, labels = r.get("row"), r.get("labels") or {}
        tags = machine.get(rid)
        for f in fields:
            person = labels.get(f) or {"state": "skip"}
            got = tags.get(f) if isinstance(tags, dict) else NO_TAGS
            try:
                word = verdict(person, got, kinds[f], tolerances.get(f, 0))
            except ValueError as e:
                raise ValueError(f"row {rid} {f}: {e}") from None
            words[f][word] += 1
            if word in ("agreement", "disagreement"):
                judged[f].append(person["value"])
                if f in per_value:
                    want, have = set(person["value"]), set(got) if isinstance(got, (list, tuple)) else set()
                    for v in want | have:
                        c = per_value[f].setdefault(v, {"tp": 0, "fp": 0, "fn": 0})
                        c["tp" if v in want and v in have else "fn" if v in want else "fp"] += 1
            out_rows.append(
                {"row": rid, "field": f, "person": person, "machine": None if got is NO_TAGS else got, "verdict": word}
            )
    out = {}
    for f in fields:
        w = words[f]
        n = w["agreement"] + w["disagreement"]
        rate = P.rate_of(w["agreement"], n, min_n)
        out[f] = {
            "n": n,
            "agree": w["agreement"],
            "disagree": w["disagreement"],
            "inconclusive": w["inconclusive"],
            "skipped": w["skip"],
            "rate": rate["rate"],
            "wilson": rate["wilson"],
            "baseline": _baseline(judged[f], kinds[f], tolerances.get(f, 0)),
            "indicative": rate["indicative"],
        }
        if f in per_value:
            out[f]["values"] = dict(sorted(per_value[f].items()))
    return {"fields": out, "rows": out_rows}


def no_better(field: dict) -> str | None:
    """ "no better than always <value>" when the field's rate is not above its baseline, else None."""
    base = field.get("baseline") or {}
    if field.get("rate") is None or base.get("rate") is None or field["rate"] > base["rate"]:
        return None
    v = base["value"]
    if isinstance(v, (list, tuple)):
        v = "[" + ", ".join(v) + "]"
    return f"no better than always {str(v).lower() if isinstance(v, bool) else v}"


def kappa(tp: float, fn: float, fp: float, tn: float) -> float | None:
    """Cohen's kappa of a 2 x 2 table of counts or weights. None when empty or when both give one class only."""
    n = tp + fn + fp + tn
    if n <= 0:
        return None
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / (n * n)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def kappa_interval(pairs, seed, resamples: int = 2000, weights=None) -> list | None:
    """[lower, upper]: the seeded bootstrap 95 % interval of kappa over weighted (person, machine) boolean pairs.
    None when fewer than half of the resamples have a kappa."""
    pairs = list(pairs)
    w = list(weights) if weights is not None else [1.0] * len(pairs)
    if not pairs or len(w) != len(pairs):
        return None
    rng = random.Random(f"kappa:{seed}")
    got = []
    for _ in range(resamples):
        t = [0.0, 0.0, 0.0, 0.0]  # tp, fn, fp, tn
        for i in (rng.randrange(len(pairs)) for _ in pairs):
            person, machine = pairs[i]
            t[(0 if machine else 1) if person else (2 if machine else 3)] += w[i]
        k = kappa(*t)
        if k is not None:
            got.append(k)
    if len(got) < resamples / 2:
        return None
    got.sort()
    return [got[int(0.025 * (len(got) - 1))], got[int(0.975 * (len(got) - 1))]]
