#!/usr/bin/env python3
"""The rollout judge's agreement check with people (pai flywheel judge sample, labels, agreement), Python 3.10+. The
judge stays advisory: a PASS is evidence only (docs/organisation-rollout.md). An agent never writes a label. R-CONF:
lines() and the plans print states, minimums and row counts, never a rate, an interval, a k or a stratum's n.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AG = _load("_pai_fw_agreement_judge", HERE / "agreement.py")
P = AG.P
CY = _load("_pai_fw_cycle_judge", HERE / "cycle.py")
MY = _load("_pai_fw_mini_yaml_judge", HERE / "mini_yaml.py")
CORE = _load("_pai_rj_core_judge", HERE.parent / "rollout_judge" / "core.py")
L = CY.L

SAMPLE_V = LABELS_V = AGREEMENT_V = 1
SAMPLE, AGREEMENT = "flywheel-label-sample", "flywheel-agreement"  # run folders
SAMPLE_FILE, AGREEMENT_FILE = CORE.SAMPLE_FILE, "agreement.json"
KIND = L.FLYWHEEL_EXPORTS["verifier"]  # verifier-labels
ROW_KIND = "rollout-outcome"
SOURCES = ("alpasim-batch", "alpasim")  # rollouts like those that the judge will gate
STATUSES = ("fail", "pass", "unscored")  # results-summary status
PARTS = ("dev", "holdout")
DEV_SHARE = 0.2
N_MAX = CORE.MAX_ROLLOUTS  # an agreement reads one judge run, which judges at most that many
SEED_MAX = 2**31 - 1
LABELS_MAX = 2000  # rows of one labels version
LABEL_FILE_MAX = 1 << 20  # bytes
LABEL_FIELDS = {"item", "video", "outcome", "mode", "fault"}  # video: the template's, not read
TEMPLATE_FILE = "labels.template.jsonl"  # blind: item IDs and videos, no stratum
VERDICTS = ("PASS", "FAIL", "INSUFFICIENT_EVIDENCE")
MIN_MODE_N = 10  # a mode's recall over fewer human fails is indicative (the owner's value)
REVIEW_BIAS = (
    "not blind: the reviewer saw the mining result (a rule flagged each rollout as a failure), so a judge that agrees "
    "with the rules agrees more with these labels; out of the verdict"
)
RESAMPLES = 2000  # kappa's bootstrap
ID_RE = re.compile(r"[0-9a-f]{12}")
CRITERIA_MAX = 16 << 10
# judge-criteria.example.yaml. A limit is a Wilson lower bound (recalls) or a most rate (inconclusive, flip_rate).
COUNTS = ("min_items", "min_fails", "min_passes", "min_scenes", "min_stratum", "min_family")
LIMITS = ("fail_recall", "pass_recall", "inconclusive")
CRITERIA_FIELDS = {"version", *COUNTS, *LIMITS, "flip_rate", "min_repeat"}


class Refused(ValueError):
    """A refused sample, label, criteria file or check. The text is one line."""


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# --- sample ----------------------------------------------------------------------------------------------------------
def item_id(item: dict) -> str:
    return hashlib.sha256(f"{item['launch']}#{item['rollout']}#{item['video_sha256']}".encode()).hexdigest()[:12]


def status_of(entry: dict) -> str:
    s = (entry.get("scorers") or {}).get("status")
    return s if s in ("fail", "pass") else "unscored"


def _equal(n: int, sizes: dict) -> dict:
    """n in equal shares over the keys, none above its size (the rest to the others)."""
    out = {k: 0 for k in sizes}
    keys = sorted(k for k in sizes if sizes[k] > 0)
    while keys and sum(out.values()) < n:
        share, extra = divmod(n - sum(out.values()), len(keys))
        for i, k in enumerate(keys):
            out[k] += min(share + (i < extra), sizes[k] - out[k])
        keys = [k for k in keys if out[k] < sizes[k]]
    return out


def _shares(n: int, sizes: dict) -> dict:
    """n spread over the keys by their size (largest remainder), n at most the sum of the sizes."""
    total = sum(sizes.values())
    if not total:
        return {k: 0 for k in sizes}
    raw = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(r) for k, r in raw.items()}
    for k in sorted(sizes, key=lambda k: (-(raw[k] - out[k]), k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def check_n_seed(n, seed) -> None:
    if not (_int(n) and 1 <= n <= N_MAX):
        raise Refused(f"--n {n!r}: a whole number of 1 to {N_MAX}")
    if not (_int(seed) and 0 <= seed <= SEED_MAX):
        raise Refused(f"--seed {seed!r}: a whole number of 0 to {SEED_MAX}")


def sample(got: dict, n: int, seed: int, scene_of: dict, facts_of=None) -> dict:
    """The sample of n rollouts of got (core.items(…, cap=False)). scene_of maps a launch to its scene key.
    The items sort by ID, an order that says nothing of the stratum."""
    check_n_seed(n, seed)
    pop: dict = {}
    for e in got["items"]:
        pop.setdefault((status_of(e), e["policy_family"]), []).append(e)
    if not pop:
        raise Refused(f"{got['source']}: no rollout that the judge can see (every rollout is excluded)")
    # Equal shares per status draw the rare scorer fails above their share: the check needs human fails.
    want = _equal(n, {s: sum(len(v) for (st, _), v in pop.items() if st == s) for s in STATUSES})
    drawn, strata = [], []
    for s in STATUSES:
        fams = {f: len(v) for (st, f), v in pop.items() if st == s}
        per = _shares(want[s], fams)
        for f in sorted(fams):
            rows = sorted(pop[(s, f)], key=lambda e: (e["item"]["launch"], e["item"]["rollout"]))
            drawn += [(s, f, e) for e in random.Random(f"{seed}:{s}:{f}").sample(rows, per[f])]
            strata.append({"status": s, "family": f, "population": fams[f], "drawn": per[f]})
    scene = lambda e: scene_of.get(e["item"]["launch"]) or e["item"].get("clipgt_id") or "-"  # noqa: E731
    order = sorted({scene(e) for _, _, e in drawn})
    # A scene goes whole into dev (prompt work) or holdout (the check).
    random.Random(f"{seed}:split").shuffle(order)
    dev = set(order[: int(DEV_SHARE * len(order))])
    items = sorted(
        (
            {
                "id": item_id(e["item"]),
                "part": "dev" if scene(e) in dev else "holdout",
                "stratum": {"status": s, "family": f},
                "scene": scene(e),
                "item": e["item"],
                "facts": facts_of(scene(e)) if facts_of else CY._facts([], [], []),
            }
            for s, f, e in drawn
        ),
        key=lambda x: x["id"],
    )
    for st in strata:
        st["holdout"] = sum(
            x["part"] == "holdout" and x["stratum"] == {"status": st["status"], "family": st["family"]} for x in items
        )
    return {
        "population": {
            "rollouts": got["rollouts"],
            "eligible": len(got["items"]),
            "excluded": _counts(r["excluded"] for r in got["excluded"]),
            "not_read": _counts(x["reason"] for x in got["not_read"]),
        },
        "strata": strata,
        "scenes": {"dev": sorted(dev), "holdout": sorted(set(order) - dev)},
        "items": items,
    }


def _counts(words) -> dict:
    out: dict = {}
    for w in words:
        out[w] = out.get(w, 0) + 1
    return dict(sorted(out.items()))


def check_sample(doc) -> dict:
    """A sample.json of judge-sample: refused when it is not one."""
    if not (
        isinstance(doc, dict)
        and doc.get("v") == SAMPLE_V
        and isinstance(doc.get("items"), list)
        and isinstance(doc.get("strata"), list)
        and isinstance(doc.get("source"), dict)
    ):
        raise Refused(f"not a {SAMPLE_FILE} of {SAMPLE}")
    for x in doc["items"]:
        if not (
            isinstance(x, dict)
            and isinstance(x.get("id"), str)
            and ID_RE.fullmatch(x["id"])
            and x.get("part") in PARTS
            and isinstance(x.get("item"), dict)
            and x["id"] == item_id(x["item"])
        ):
            raise Refused(f"{SAMPLE_FILE}: an item that is not a sampled rollout")
    return doc


def holdout_key(doc: dict) -> str:
    """The sha256 of a sample's sorted holdout IDs: the key of its criteria and scored judge contracts.
    A sample drawn again under another name has the same key."""
    ids = sorted(x["id"] for x in doc["items"] if x["part"] == "holdout")
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def sample_lines(doc: dict) -> list:
    """The sample as text (R-CONF: never a stratum's count, which counts the scorers' fails)."""
    pop, items = doc["population"], doc["items"]
    part = {p: sum(x["part"] == p for x in items) for p in PARTS}
    ex = ", ".join(f"{k} {v}" for k, v in pop["excluded"].items())
    nr = ", ".join(f"{k} {v}" for k, v in pop["not_read"].items())
    fams = sorted({s["family"] for s in doc["strata"]})
    return [
        f"population {pop['eligible']} of {pop['rollouts']} rollouts the judge can see"
        + (f"; excluded {ex}" if ex else "")
        + (f"; launches not read: {nr}" if nr else ""),
        f"sample     {len(items)} rollouts in {len(doc['strata'])} strata (scorers' status x policy family: "
        f"{', '.join(fams)}), seed {doc['seed']}",
        f"parts      holdout {part['holdout']} ({len(doc['scenes']['holdout'])} scenes), dev {part['dev']} "
        f"({len(doc['scenes']['dev'])} scenes: prompt work only)",
    ]


# --- labels ----------------------------------------------------------------------------------------------------------
def contract() -> dict:
    return CORE.load_contract()


def check_label(item: str, outcome, mode=None, fault=None, c: dict | None = None) -> dict:
    """check_answer for an item ID of the sample."""
    if not (isinstance(item, str) and ID_RE.fullmatch(item)):
        raise Refused(f"{str(item)[:40]!r}: an item ID of the sample (12 hex)")
    return check_answer(item, outcome, mode, fault, c)


def check_answer(who: str, outcome, mode=None, fault=None, c: dict | None = None) -> dict:
    """{outcome, mode, fault} of a person's label, checked against the judge's lists (contract.json).
    who names the label in a refusal."""
    c = c or contract()
    if not isinstance(outcome, str) or outcome not in c["outcomes"]:
        raise Refused(f"{who}: the outcome is one of {', '.join(c['outcomes'])}")
    mode, fault = mode or None, fault or None
    if outcome != "fail" and (mode or fault):
        raise Refused(f"{who}: only a fail has a mode and a fault")
    if outcome == "fail" and (not isinstance(mode, str) or mode not in c["modes"]):
        raise Refused(f"{who}: a fail needs its mode, one of {', '.join(c['modes'])}")
    if fault is not None and fault not in ("ego", "unclear"):
        raise Refused(
            f"{who}: the fault of a fail is ego or unclear (a contact that another road user caused is a pass)"
        )
    return {"outcome": outcome, "mode": mode, "fault": fault}


def label_word(text: str, c: dict | None = None) -> tuple:
    """(item ID, label) of ITEM:OUTCOME[:MODE[:FAULT]]."""
    parts = str(text or "").split(":")
    if not 2 <= len(parts) <= 4:
        raise Refused(f"--label {str(text)[:60]!r}: ITEM:OUTCOME[:MODE[:FAULT]]")
    return parts[0], check_label(*parts, c=c)


def template(doc: dict) -> bytes:
    """The blind labels file of a sample for the owner: no stratum, scorer value or judge answer."""
    return "".join(
        json.dumps({"item": x["id"], "video": x["item"].get("video"), "outcome": None, "mode": None, "fault": None})
        + "\n"
        for x in doc["items"]
    ).encode("utf-8")


def label_file(body: bytes, c: dict | None = None) -> list:
    """[(item ID, label)] of a JSON-lines labels file. A line with no outcome is not labelled and is left out."""
    if len(body) > LABEL_FILE_MAX:
        raise Refused(f"the labels file is larger than {LABEL_FILE_MAX >> 10} KB")
    out = []
    for i, line in enumerate(body.decode("utf-8", "replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise Refused(f"the labels file, line {i}: not JSON") from None
        if not isinstance(row, dict) or set(row) - LABEL_FIELDS or "item" not in row:
            raise Refused(f"the labels file, line {i}: an object with {', '.join(sorted(LABEL_FIELDS))}")
        if row.get("outcome") in (None, ""):
            continue
        out.append((row["item"], check_label(row["item"], row.get("outcome"), row.get("mode"), row.get("fault"), c)))
    return out


def labels(doc: dict, sample_ref: dict, previous: list | None, new: list) -> tuple:
    """(rows, counts) of the next labels version: the previous rows (None for the first) with the new labels.
    A label that changes an earlier answer gets revised: true for good: after the save the person can see the judge."""
    by_id = {x["id"]: x for x in doc["items"]}
    if not new:
        raise Refused("no label: name each with --label ITEM:OUTCOME[:MODE[:FAULT]] or --labels FILE")
    seen = set()
    for item, _ in new:
        if item not in by_id:
            raise Refused(f"{item}: no rollout of the sample has this ID")
        if item in seen:
            raise Refused(f"{item}: labelled twice")
        seen.add(item)
    prev = {r["id"]: r for r in previous or [] if isinstance(r, dict) and r.get("kind") == ROW_KIND}
    counts = {"new": 0, "changed": 0, "unchanged": 0}
    got = dict(new)
    rows = []
    for x in doc["items"]:
        old, label = prev.get(x["id"]), got.get(x["id"])
        if label is None and old is None:
            continue
        revised = bool(old and old.get("revised"))
        if label is None:
            label = old["human"]
        elif old is None:
            counts["new"] += 1
        elif old.get("human") == label:
            counts["unchanged"] += 1
        else:
            counts["changed"] += 1
            revised = True
        rows.append(
            {
                "kind": ROW_KIND,
                "id": x["id"],
                "part": x["part"],
                "sample_run": sample_ref["run"],
                "item": x["item"],
                "human": label,
                "revised": revised,
                **x["facts"],
            }
        )
    if len(rows) > LABELS_MAX:
        raise Refused(f"more than {LABELS_MAX} labels in one version")
    counts.update(
        rows=len(rows), revised=sum(r["revised"] for r in rows), **{p: sum(r["part"] == p for r in rows) for p in PARTS}
    )
    return rows, counts


def labels_lines(counts: dict) -> list:
    """A labels version as text (R-CONF: no outcome)."""
    return [
        f"labels     {counts['rows']} rows (holdout {counts['holdout']}, dev {counts['dev']}): new {counts['new']}, "
        f"changed {counts['changed']}, unchanged {counts['unchanged']}; revised {counts['revised']} (left out of "
        "the holdout's measures)"
    ]


# --- the criteria ----------------------------------------------------------------------------------------------------
def _num(v, where: str, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        x = float(str(v)) if not isinstance(v, bool) else math.nan
    except ValueError:
        x = math.nan
    if not (math.isfinite(x) and lo <= x <= hi):
        raise Refused(f"{where}: a number of {lo:g} to {hi:g} (got {v!r})")
    return x


def criteria(text: str, name: str = "criteria") -> dict:
    """The checked judge_criteria of a YAML or JSON file, with its sha256. The values are the owner's."""
    if len(text.encode("utf-8")) > CRITERIA_MAX:
        raise Refused(f"{name}: larger than {CRITERIA_MAX >> 10} KB")
    try:
        raw = MY.load(text)
    except ValueError as e:
        raise Refused(f"{name}: {e}") from None
    c = raw.get("judge_criteria") if isinstance(raw, dict) else None
    if not isinstance(c, dict) or set(raw) != {"judge_criteria"} or set(c) - CRITERIA_FIELDS:
        raise Refused(f"{name}: one mapping judge_criteria: with {', '.join(sorted(CRITERIA_FIELDS))}")
    if c.get("version") != 1:
        raise Refused(f"{name}: version must be 1")
    out = {"version": 1}
    for k in COUNTS:
        v = c.get(k)
        if not (_int(v) and v >= 1):
            raise Refused(f"{name}: {k} must be a whole number of 1 or more")
        out[k] = v
    for k in LIMITS:
        out[k] = _num(c.get(k), f"{name}: {k}")
    if ("flip_rate" in c) != ("min_repeat" in c):
        raise Refused(f"{name}: flip_rate and min_repeat go together")
    if "flip_rate" in c:
        out["flip_rate"] = _num(c["flip_rate"], f"{name}: flip_rate")
        if not (_int(c["min_repeat"]) and c["min_repeat"] >= 1):
            raise Refused(f"{name}: min_repeat must be a whole number of 1 or more")
        out["min_repeat"] = c["min_repeat"]
    return {"file": name, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "criteria": out}


# --- agreement -------------------------------------------------------------------------------------------------------
def judge_rows(text: str) -> dict:
    """{(launch, rollout): row} of a judge run's outcomes.jsonl. Only a judged row is an answer."""
    out = {}
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        item = row.get("item") if isinstance(row, dict) else None
        if isinstance(item, dict) and row.get("status") in CORE.STATUSES:
            out[(item.get("launch"), item.get("rollout"))] = row
    return out


def answer(rows: dict, item: dict) -> dict:
    """The judge's answer on one rollout. outcome None: no row, an error row or another video."""
    r = rows.get((item["launch"], item["rollout"]))
    if not r or r["item"].get("video_sha256") != item["video_sha256"] or r.get("status") != "judged":
        return {"outcome": None, "mode": None, "fault": None, "key": None}
    return {"outcome": r.get("outcome"), "mode": r.get("mode"), "fault": r.get("fault"), "key": r.get("key")}


def _rate(k: int, n: int, min_n: int) -> dict:
    return P.rate_of(k, n, min_n)


def _check(name: str, rate: dict, limit: float, minimum: int, *, most: bool = False, **extra) -> dict:
    """A check of one rate: the Wilson lower bound at least limit, or (most) the rate at most limit."""
    if rate["n"] < minimum:
        state = "INSUFFICIENT_EVIDENCE"
    elif most:
        state = "PASS" if rate["rate"] <= limit else "FAIL"
    else:
        state = "PASS" if rate["wilson"][0] >= limit else "FAIL"
    return {
        "check": name,
        **extra,
        "state": state,
        "n": rate["n"],
        "limit": limit,
        "minimum": minimum,
        **{k: rate[k] for k in ("k", "rate", "wilson", "indicative")},
    }


def _recalls(rows: list, c: dict, statuses) -> tuple:
    """(measures, checks): fail and pass recall per scorer-status stratum. An inconclusive answer or none is a miss,
    because the pooled inconclusive check alone lets a judge abstain on the hard fails."""
    measures, checks = {"fail_recall": {}, "pass_recall": {}}, []
    for s in statuses:
        mine = [r for r in rows if r["status"] == s]
        for word, human in (("fail_recall", "fail"), ("pass_recall", "pass")):
            got = [r for r in mine if r["human"] == human]
            rate = _rate(sum(r["judge"] == human for r in got), len(got), c["min_stratum"])
            measures[word][s] = rate
            checks.append(_check(word, rate, c[word], c["min_stratum"], stratum=s))
    return measures, checks


def _statuses(doc: dict, family: str | None = None) -> list:
    """The scorer statuses of the sample's population. One with no holdout label gates too: the split never decides
    whether a stratum is checked."""
    return [
        s
        for s in STATUSES
        if any(
            isinstance(x, dict)
            and x.get("status") == s
            and _int(x.get("population"))
            and x["population"] > 0
            and family in (None, x.get("family"))
            for x in doc["strata"]
        )
    ]


def _verdict(checks: list, counts_ok: bool) -> str:
    if not counts_ok:
        return "INSUFFICIENT_EVIDENCE"
    states = {x["state"] for x in checks}
    return "FAIL" if "FAIL" in states else "INSUFFICIENT_EVIDENCE" if "INSUFFICIENT_EVIDENCE" in states else "PASS"


def _weighted(rows: list, shares: dict, seed) -> dict:
    """Weighted measures (information): an item weighs its stratum's population share over its holdout count,
    because the sample is enriched in fails."""
    held: dict = {}
    for r in rows:
        held[r["stratum"]] = held.get(r["stratum"], 0) + 1
    w = {s: shares.get(s, 0.0) / n for s, n in held.items()}
    pairs = [r for r in rows if r["judge"] in ("pass", "fail")]
    t = [0.0, 0.0, 0.0, 0.0]  # tp, fn, fp, tn (positive: fail)
    for r in pairs:
        t[(0 if r["judge"] == "fail" else 1) if r["human"] == "fail" else (2 if r["judge"] == "fail" else 3)] += w[
            r["stratum"]
        ]
    total, every = sum(t), sum(w[r["stratum"]] for r in rows)
    right = t[0] + t[3]
    fail_share = (t[0] + t[1]) / total if total else None
    base = (
        None
        if fail_share is None
        else ({"value": "fail", "rate": fail_share} if fail_share > 0.5 else {"value": "pass", "rate": 1 - fail_share})
    )
    r4 = lambda x: None if x is None else round(min(1.0, x), 4)  # noqa: E731  (sums of weights: no float noise)
    acc = r4(right / total) if total else None
    base = base and {**base, "rate": r4(base["rate"])}
    k95 = AG.kappa_interval(
        [(r["human"] == "fail", r["judge"] == "fail") for r in pairs], seed, RESAMPLES, [w[r["stratum"]] for r in pairs]
    )
    out = {
        "accuracy": acc,
        "coverage_accuracy": r4(right / every) if every else None,
        "precision": r4(t[0] / (t[0] + t[2])) if t[0] + t[2] else None,
        "kappa": r4(AG.kappa(*t)),
        "kappa95": [r4(x) for x in k95] if k95 else None,
        "baseline": base,
    }
    out["no_better"] = AG.no_better({"rate": acc, "baseline": base or {}})
    return out


def evaluate(doc: dict, rows: list, judged: dict, c: dict, *, repeat: dict | None = None, seed=0) -> dict:
    """A judge run's agreement (judge_rows) with the sample's labels rows, against c (criteria()["criteria"]).
    repeat: judge_rows of a second run of the same key, for the flip rate."""
    by_id = {x["id"]: x for x in doc["items"]}
    pop = sum(s["population"] for s in doc["strata"]) or 1
    shares = {(s["status"], s["family"]): s["population"] / pop for s in doc["strata"]}
    counts = {
        "labelled": 0,
        "dev_left_out": 0,
        "revised_left_out": 0,
        "cannot_tell": 0,
        "answered": 0,
        "pairs": 0,
        "inconclusive": 0,
        "no_answer": 0,
        "human_fail": 0,
        "human_pass": 0,
        "scenes": 0,
    }  # nosec B105  # counts, no secret
    items, unjudged = [], 0
    for r in rows:
        x = by_id.get(r.get("id")) if isinstance(r, dict) and r.get("kind") == ROW_KIND else None
        if x is None or r.get("item") != x["item"]:
            raise Refused(
                f"a label of {str(r.get('id') if isinstance(r, dict) else r)[:20]}: not a rollout of the sample"
            )
        counts["labelled"] += 1
        if x["part"] != "holdout":
            counts["dev_left_out"] += 1
            continue
        if r.get("revised"):
            counts["revised_left_out"] += 1
            continue
        human = (r.get("human") or {}).get("outcome")
        if human not in ("pass", "fail"):
            counts["cannot_tell"] += 1
            continue
        got = judged.get((x["item"]["launch"], x["item"]["rollout"])) or {}
        if got.get("status") == "excluded" and got.get("excluded") == "over-limit":
            unjudged += 1
            continue
        a = answer(judged, x["item"])
        items.append(
            {
                "id": x["id"],
                "scene": x["scene"],
                "status": x["stratum"]["status"],
                "family": x["stratum"]["family"],
                "stratum": (x["stratum"]["status"], x["stratum"]["family"]),
                "human": human,
                "human_mode": r["human"].get("mode"),
                "human_fault": r["human"].get("fault"),
                "judge": a["outcome"]
                if a["outcome"] in ("pass", "fail")
                else ("inconclusive" if a["outcome"] else None),
                "judge_mode": a["mode"],
                "judge_fault": a["fault"],
                "key": a["key"],
                "item": x["item"],
            }
        )
    if unjudged:
        raise Refused(
            f"the judge run did not judge {unjudged} holdout rollouts of the sample (excluded over-limit: "
            f"one run judges at most {CORE.MAX_ROLLOUTS}): judge the sample run itself (launch "
            "rollout-judge --source-run flywheel-label-sample/<run-id>)"
        )
    counts["answered"] = len(items)
    counts["pairs"] = sum(r["judge"] in ("pass", "fail") for r in items)
    counts["inconclusive"] = sum(r["judge"] == "inconclusive" for r in items)
    counts["no_answer"] = sum(r["judge"] is None for r in items)
    counts["human_fail"] = sum(r["human"] == "fail" for r in items)
    counts["human_pass"] = sum(r["human"] == "pass" for r in items)
    counts["scenes"] = len({r["scene"] for r in items})
    # words, no count by outcome (R-CONF: lines() prints them)
    floor = (
        ("min_items", "answered", "rollouts with a pass or fail label"),
        ("min_fails", "human_fail", "human fails"),
        ("min_passes", "human_pass", "human passes"),
        ("min_scenes", "scenes", "scenes"),
    )
    short = [f"too few {words} (min {c[m]})" for m, k, words in floor if counts[k] < c[m]]
    measures, checks = _recalls(items, c, _statuses(doc))
    inc = _rate(counts["inconclusive"] + counts["no_answer"], counts["answered"], c["min_items"])
    measures["inconclusive"] = inc
    checks.append(_check("inconclusive", inc, c["inconclusive"], c["min_items"], most=True))
    if "flip_rate" in c:  # same key judged again (REUSE=0): a different outcome is a flip
        flips = []
        for r in items:
            got = (repeat or {}).get((r["item"]["launch"], r["item"]["rollout"]))
            if (
                r["key"]
                and got
                and got.get("status") == "judged"
                and got.get("key") == r["key"]
                and not got.get("reused_from")
            ):
                flips.append(got.get("outcome") != r["judge"])
        rate = _rate(sum(flips), len(flips), c["min_repeat"])
        measures["flip_rate"] = rate
        checks.append(_check("flip_rate", rate, c["flip_rate"], c["min_repeat"], most=True))
    modes: dict = {}
    for r in items:
        if r["human"] == "fail" and r["judge"] in ("pass", "fail") and r["human_mode"]:
            m = modes.setdefault(r["human_mode"], {"n": 0, "k": 0, "judge": {}})
            m["n"] += 1
            m["k"] += r["judge"] == "fail" and r["judge_mode"] == r["human_mode"]
            word = r["judge_mode"] if r["judge"] == "fail" else "pass"
            m["judge"][word] = m["judge"].get(word, 0) + 1
    measures["modes"] = {
        k: {**_rate(v["k"], v["n"], MIN_MODE_N), "judge": dict(sorted(v["judge"].items()))}
        for k, v in sorted(modes.items())
    }
    base = P.majority_baseline([r["human_mode"] for r in items if r["human"] == "fail" and r["human_mode"]])
    measures["mode_baseline"] = {"value": base[0], "rate": base[1]}
    contact = [
        r
        for r in items
        if r["human"] == "fail"
        and r["judge"] == "fail"
        and r["human_mode"] == "collision"
        and r["judge_mode"] == "collision"
        and r["human_fault"]
    ]
    measures["fault"] = _rate(sum(r["judge_fault"] == r["human_fault"] for r in contact), len(contact), MIN_MODE_N)
    measures["scorers"] = {
        "extra_catches": sum(r["human"] == "fail" and r["status"] == "pass" and r["judge"] == "fail" for r in items),
        "scorer_misses": sum(r["human"] == "fail" and r["status"] == "pass" for r in items),
        "false_alarms": sum(r["human"] == "pass" and r["judge"] == "fail" for r in items),
    }
    families = {}
    for f in sorted({r["family"] for r in items}):
        mine = [r for r in items if r["family"] == f]
        fm, fc = _recalls(mine, c, _statuses(doc, f))
        checked = len(mine) >= c["min_family"]
        families[f] = {
            "n": len(mine),
            "checked": checked,
            "verdict": _verdict(fc, True) if checked else None,
            "measures": fm,
            "checks": fc,
        }
    every = [
        *checks,
        *(
            {"check": "family", "family": f, "state": v["verdict"], "n": v["n"]}
            for f, v in families.items()
            if v["verdict"] == "FAIL"
        ),
    ]
    verdict = _verdict(every, not short)
    covered = sorted(f for f, v in families.items() if v["verdict"] == "PASS")
    if verdict == "PASS" and not covered:  # a PASS covers only the families that passed their own checks
        verdict = "INSUFFICIENT_EVIDENCE"
        short.append(
            f"no policy family passed its own checks (min_family {c['min_family']} items, min_stratum per "
            "stratum): each stays advisory"
        )
    return {
        "verdict": verdict,
        "short": short,
        "counts": counts,
        "checks": checks,
        "measures": measures,
        "weighted": _weighted(items, shares, seed),
        "families": families,
        "covered_families": covered if verdict == "PASS" else [],
    }


def review_agreement(run: str, labels: dict, judged: dict, c: dict) -> dict:
    """A judge run's agreement with a review's labels (mining.py labels_of), never in the verdict (REVIEW_BIAS).
    An inconclusive answer is a miss."""
    counts = {"labelled": len(labels), "cannot_tell": 0, "not_judged": 0, "answered": 0, "inconclusive": 0}
    pairs = []
    for (_, launch, rollout), lab in labels.items():
        r = judged.get((launch, rollout))
        if lab["outcome"] == "cannot-tell":
            counts["cannot_tell"] += 1
        elif not r or r.get("status") != "judged":
            counts["not_judged"] += 1
        else:
            got = r.get("outcome") if r.get("outcome") in ("pass", "fail") else None
            counts["answered"] += 1
            counts["inconclusive"] += got is None
            pairs.append((lab["outcome"], got))
    measures = {
        f"{h}_recall": _rate(sum(x == y == h for x, y in pairs), sum(x == h for x, _ in pairs), c["min_stratum"])
        for h in ("fail", "pass")
    }
    return {
        "run": run,
        "labels": "review",
        "blind": False,
        "in_verdict": False,
        "bias": REVIEW_BIAS,
        "counts": counts,
        "measures": measures,
    }


def lines(doc: dict) -> list:
    """An agreement report as text (R-CONF: no weighted value and no n of a stratum's recall)."""
    c = doc["counts"]
    out = [
        f"holdout    {c['answered']} rollouts with a pass or fail label ({c['scenes']} scenes); left out: dev "
        f"{c['dev_left_out']}, revised {c['revised_left_out']}, cannot tell {c['cannot_tell']}"
    ]
    out += [f"short      {s}" for s in doc["short"]]
    for x in doc["checks"]:
        n = f" [{x['stratum']}]: {x['state']} (" if x.get("stratum") else f": {x['state']} (n {x['n']}, "
        out.append(f"check      {x['check']}{n}min {x['minimum']})")
    for f, v in doc["families"].items():
        out.append(f"family     {f}: n {v['n']}, " + (v["verdict"] if v["checked"] else "advisory (too few items)"))
    out.append(
        f"verdict    {doc['verdict']}"
        + (f" (covers {', '.join(doc['covered_families'])})" if doc["covered_families"] else "")
    )
    rv = doc.get("review")
    if rv:
        n = rv["counts"]
        out.append(
            f"review     {rv['run']}: {n['answered']} rollout(s) with a review label that the judge judged, out of the "
            f"verdict (not blind: the reviewer saw the mining result); left out: cannot tell {n['cannot_tell']}, not "
            f"judged {n['not_judged']}"
        )
    return out


def judge_version(spec_mod, judge: dict) -> str | None:
    """The spec.py version_key of the judge that a run ran (pin at the recorded revision, contract sha256).
    None without both."""
    rev, csha = judge.get("revision"), judge.get("contract")
    if not (isinstance(rev, str) and rev and isinstance(csha, str) and re.fullmatch(r"[0-9a-f]{64}", csha)):
        return None
    return spec_mod.version_key({"pins": {CORE.load_contract()["model_pin"]: rev}, "contract": csha})
