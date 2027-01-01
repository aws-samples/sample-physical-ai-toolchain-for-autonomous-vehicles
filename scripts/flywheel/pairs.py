#!/usr/bin/env python3
"""Paired statistics of two runs of one scenario library, and the relative gate of its gate_policy. Standard library,
loaded by path, Python 3.10+. A pair is one rollout of the same (scenario, driver, repeat, rollout) on both sides. The
scenarios are fixed: an interval is over this library's scenarios, not over a population of scenes.
"""

from __future__ import annotations

import math

MIN_PAIRS = 10
# A rate of fewer binary items is indicative: its interval is too wide to rank it
MIN_RATE_N = 30
# A board or gate over fewer scenarios is indicative: the rollouts of one scene are not independent
MIN_SCENARIOS = 10
POLICY_VERSIONS = (1,)
# required and supporting block (supporting is shown apart). advisory is shown only.
TIERS = ("required", "supporting", "advisory")
BLOCKING = ("required", "supporting")
# rollout judge metrics: advisory only in this sample
ROLLOUT_PREFIX = "rollout_"
STATS = ("mean_delta", "new_events", "rate_delta")
EVENT_STATS = ("new_events", "rate_delta")
VERDICTS = ("GO", "NO-GO", "INCONCLUSIVE")
# The batch's exit codes. 3 is also a library that is not PASS. 1 and 2 are the CLI's refusal and usage error.
EXIT = {"GO": 0, "NO-GO": 3, "INCONCLUSIVE": 6}
POLICY_FIELDS = {"version", "defaults", "metrics"}
DEFAULT_FIELDS = {"tier", "max_drop"}
RULE_FIELDS = {"tier", "max_drop", "stat"}
# equal for a paired comparison, in the order of the refusal message
IDENTITY = ("library name", "library version", "library sha256", "split", "metric contract")


def _number(v, where: str) -> float:
    try:
        x = float(v) if not isinstance(v, bool) else math.nan
    except (TypeError, ValueError):
        x = math.nan
    if not math.isfinite(x):
        raise ValueError(f"{where} must be a finite number (got {v!r})")
    return x


def parse_policy(raw, entry, rollout=None) -> dict:
    """The checked gate_policy block, else ValueError. entry(name): the contract's entry (a metric outside it has no
    direction). rollout(name): metric_contract.rollout_entry, for the rollout_* metrics."""
    where = "gate_policy"
    if not isinstance(raw, dict) or set(raw) - POLICY_FIELDS:
        raise ValueError(f"{where}: a mapping with {sorted(POLICY_FIELDS)}")
    version = raw.get("version")
    if isinstance(version, bool) or version not in POLICY_VERSIONS:
        raise ValueError(f"{where}: version must be {' or '.join(map(str, POLICY_VERSIONS))}")
    defaults = raw.get("defaults") or {}
    if not isinstance(defaults, dict) or set(defaults) - DEFAULT_FIELDS:
        raise ValueError(f"{where}: defaults takes {sorted(DEFAULT_FIELDS)}")
    metrics = raw.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError(f"{where}: metrics must map one or more metric names to their rules")
    out = {}
    for name, rule in metrics.items():
        at = f"{where}: metric {name!r}"
        rule = {} if rule in (None, "", []) else rule
        if not isinstance(rule, dict) or set(rule) - RULE_FIELDS:
            raise ValueError(f"{at}: a mapping with {sorted(RULE_FIELDS)}")
        judge = isinstance(name, str) and name.startswith(ROLLOUT_PREFIX)
        e = (rollout(name) if rollout else None) if judge else entry(name) if isinstance(name, str) else None
        if not e:
            raise ValueError(f"{at}: not a metric of scripts/flywheel/metric_contract.json (its direction is unknown)")
        r = {**defaults, **rule}
        tier = r.get("tier", "required")
        if judge and e.get("describes") == "judge":
            raise ValueError(f"{at}: measures the rollout judge, not a driver: no gate takes it")
        if judge and tier != "advisory":
            raise ValueError(
                f"{at}: a rollout judge metric's tier is at most advisory: the judge never changes a "
                "verdict in this sample; a gate on it is an organisation step (docs/organisation-rollout.md)"
            )
        stat = r.get("stat", "new_events" if e["kind"] == "event" else "mean_delta")
        if tier not in TIERS:
            raise ValueError(f"{at}: tier must be one of {', '.join(TIERS)}")
        if stat not in STATS:
            raise ValueError(f"{at}: stat must be one of {', '.join(STATS)}")
        if stat in EVENT_STATS and e["kind"] != "event":
            raise ValueError(f"{at}: {stat} counts events: {name} is not an event metric of the metric contract")
        drop = _number(r.get("max_drop", 0), f"{at}: max_drop")
        if drop < 0 or (stat == "rate_delta" and drop > 1):
            raise ValueError(
                f"{at}: max_drop must be 0 or more{' and at most 1 (a rate)' if stat == 'rate_delta' else ''}"
            )
        out[name] = {"tier": tier, "stat": stat, "max_drop": drop, "direction": e["direction"], "kind": e["kind"]}
    return {"version": version, "metrics": out}


def not_comparable(baseline: dict, candidate: dict) -> list[str]:
    """The IDENTITY parts that differ between two runs, as messages."""
    return [
        f"{k}: baseline {baseline.get(k)}, candidate {candidate.get(k)}"
        for k in IDENTITY
        if baseline.get(k) != candidate.get(k)
    ]


# --- Student t and exact binomial (no scipy on the operator machine) -----------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 301):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1 - front * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: int) -> float:
    tail = 0.5 * _betai(df / 2, 0.5, df / (df + t * t))
    return 1 - tail if t >= 0 else tail


def t_quantile(p: float, df: int) -> float:
    """The p quantile of Student's t (0.5 < p < 1), by bisection."""
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return hi


def mean_ci(xs: list[float], conf: float = 0.95) -> tuple[float | None, float | None, float | None]:
    """(mean, lower, upper) of the two-sided t interval. The bounds are None for fewer than 2 values."""
    if not xs:
        return None, None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None, None
    half = t_quantile((1 + conf) / 2, len(xs) - 1) * _se(xs, m)
    return m, m - half, m + half


def upper_bound(xs: list[float], conf: float = 0.95) -> float | None:
    """The one-sided t upper bound of the mean (None for fewer than 2 values)."""
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return m + t_quantile(conf, len(xs) - 1) * _se(xs, m)


def _se(xs: list[float], m: float) -> float:
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None, float | None]:
    """(rate, lower, upper) of k of n: the Wilson score interval (z 1.96: 95 %). Unlike a t interval on 0/1 values it
    has a width at k = 0 and k = n, so 5 of 5 (lower bound 0.566) ranks below 87 of 100 (0.790)."""
    if isinstance(k, bool) or isinstance(n, bool) or not 0 <= k <= n:
        raise ValueError(f"wilson needs 0 <= k <= n (k={k}, n={n})")
    if n == 0:
        return None, None, None
    p, z2 = k / n, z * z
    den = 1 + z2 / n
    mid = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return p, max(0.0, mid - half), min(1.0, mid + half)


def rate_of(k: int, n: int, min_n: int = MIN_RATE_N) -> dict:
    """One rate as every report shows it (indicative: fewer than min_n items)."""
    r, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": r, "wilson": [lo, hi], "indicative": n < min_n}


def majority_baseline(labels) -> tuple:
    """(value, rate) of the most common label: an agreement rate not above it is no better than always saying value.
    A tie takes the value that sorts first as text."""
    counts: dict = {}
    first: dict = {}
    for x in labels:
        key = tuple(x) if isinstance(x, list) else x
        counts[key] = counts.get(key, 0) + 1
        first.setdefault(key, x)
    if not counts:
        return None, None
    key = min(counts, key=lambda v: (-counts[v], str(v)))
    return first[key], counts[key] / sum(counts.values())


def mcnemar_p(b: int, c: int) -> float:
    """McNemar's exact two-sided p on b and c discordant pairs (binomial, p = 0.5); 1 without discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


# --- One metric of the policy, and the verdict -----------------------------------------------------------------
def _flip(p: dict, odd: dict) -> dict:
    return {k: p[k] for k in ("scenario", "driver", "repeat", "rollout")} | {"odd": list(odd.get(p["scenario"], []))}


def evaluate(name: str, rule: dict, pairs: list[dict], odd: dict) -> dict:
    """One metric of the policy on its pairs (b, c: baseline and candidate values). The caller gives ERROR, NO_MAP and
    MISSING for groups it cannot pair. indicative, the flips and McNemar's p never change the state."""
    sign = 1 if rule["direction"] == "higher" else -1  # a positive delta: the candidate is better
    m, lo, hi = mean_ci([sign * (p["c"] - p["b"]) for p in pairs])
    scenarios = len({p["scenario"] for p in pairs})
    out = {
        "metric": name,
        **rule,
        "pairs": len(pairs),
        "groups": len({(p["scenario"], p["driver"]) for p in pairs}),
        "scenarios": scenarios,
        "indicative": scenarios < MIN_SCENARIOS or (rule["kind"] == "event" and len(pairs) < MIN_RATE_N),
        "delta": {"mean": m, "lower95": lo, "upper95": hi},
    }
    if rule["kind"] == "event":
        worse = [p for p in pairs if p["b"] <= 0 < p["c"]]
        better = [p for p in pairs if p["c"] <= 0 < p["b"]]
        seen: dict[tuple, list[bool]] = {}
        for p in pairs:
            g = seen.setdefault((p["scenario"], p["driver"]), [False, False])
            g[0], g[1] = g[0] or p["b"] > 0, g[1] or p["c"] > 0
        new = sorted(k for k, (b, c) in seen.items() if c and not b)
        rd = [int(p["c"] > 0) - int(p["b"] > 0) for p in pairs]
        n = len(pairs) or 1
        kb, kc = sum(p["b"] > 0 for p in pairs), sum(p["c"] > 0 for p in pairs)
        by_odd: dict[str, dict[str, int]] = {}
        for word, flips in (("pass_to_fail", worse), ("fail_to_pass", better)):
            for p in flips:
                for tag in odd.get(p["scenario"], []):
                    by_odd.setdefault(tag, {"pass_to_fail": 0, "fail_to_pass": 0})[word] += 1  # nosec B105  # McNemar counts of a gate, no secret
        out.update(
            new_events=len(new),
            new_event_groups=[{"scenario": s, "driver": d, "odd": list(odd.get(s, []))} for s, d in new],
            rate={
                "baseline": kb / n,
                "candidate": kc / n,
                "delta": sum(rd) / n if pairs else None,
                "upper95": upper_bound(rd),
                "n": len(pairs),
                "k": {"baseline": kb, "candidate": kc},
                "wilson": {"baseline": list(wilson(kb, len(pairs))[1:]), "candidate": list(wilson(kc, len(pairs))[1:])},
            },
            flips={"pass_to_fail": [_flip(p, odd) for p in worse], "fail_to_pass": [_flip(p, odd) for p in better]},
            by_odd=dict(sorted(by_odd.items())),
            mcnemar_p=mcnemar_p(len(worse), len(better)),
        )
    if len(pairs) < MIN_PAIRS:
        return {
            **out,
            "state": "INSUFFICIENT_EVIDENCE",
            "value": None,
            "reason": f"{len(pairs)} pair(s), fewer than {MIN_PAIRS}: add repeats or rollouts",
        }
    value = {
        "mean_delta": lo,
        "new_events": out.get("new_events"),
        "rate_delta": (out.get("rate") or {}).get("upper95"),
    }[rule["stat"]]
    ok = value >= -rule["max_drop"] if rule["stat"] == "mean_delta" else value <= rule["max_drop"]
    return {**out, "state": "PASS" if ok else "FAIL", "value": value, "reason": ""}


def verdict(metrics: list[dict]) -> str:
    blocking = [m for m in metrics if m["tier"] in BLOCKING]
    if any(m["state"] == "FAIL" for m in blocking):
        return "NO-GO"
    if not blocking or any(m["state"] != "PASS" for m in blocking):
        return "INCONCLUSIVE"
    return "GO"
