#!/usr/bin/env python3
"""The metric contract of AlpaSim's closed-loop metrics (metric_contract.json) and the check of a launch against it.
Standard library, loaded by path, Python 3.10+. Results of two contract_versions are not compared. The values come
from AlpaSim's eval at ALPASIM_REF: the upgrade steps of docs/pinned-dependencies.md read them again.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
import sys
from pathlib import Path

PATH = Path(__file__).resolve().with_name("metric_contract.json")
DIRECTIONS = ("higher", "lower")
KINDS = ("event", "continuous")
# AlpaSim's AggregationType (src/eval/src/eval/data.py)
TIME_AGGREGATIONS = ("mean", "median", "max", "min", "last", "p90")
# A later AlpaSim can add a value: a gated metric with it is a mismatch
AGG_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
# bytes of a time_aggregation file (a contract of about 100 metrics is far below it)
LINE_MAX = 65536
# The runner records this when it cannot read the parquet. It is a mismatch, so the check fails closed.
UNREADABLE = "unreadable"
FIELDS = {"direction", "kind", "time_aggregation", "needs_map", "needs_actors"}
# AlpaSim: +inf at a step without an eligible actor (_NO_ELIGIBLE_ACTORS_SENTINEL), the MIN over the scored window,
# null in results-summary.json when not finite (aggregation/processing.py _json_safe)
OBSTACLE_METRIC = "min_distance_to_obstacle_m"
# AlpaSim stops scoring at the first step this far from the logged path (max_dist_to_gt_trajectory of base_config.yaml).
# That step stays, so the rollout's MAX of CUT_METRIC is at least the limit.
CUT_METRIC = "dist_to_gt_trajectory"
MAX_DIST_TO_GT_M = 4.0
# duration_frac_20s is the scored span over this many seconds (aggregation/processing.py AddCombinedEvent)
SPAN_S = 20.0
# scripts/alpasim_library.py METRIC_RE. A contract name may also hold * (a pattern).
METRIC_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.@()-]{0,95}")
NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.@()*-]{0,95}")
# checkpoint -> judge.jsonl key -> run.json param of its score contract (alpamayo2edge_bench.sh records it)
JUDGE_FIELDS = {"checkpoint", "field", "direction", "range"}
JUDGE_CHECKPOINTS = {"reference-based": "rb", "reference-free": "rf"}
JUDGE_PARAMS = {"rb": "judge_rb_contract", "rf": "judge_rf_contract"}
# A judge score blocks nothing before the judge passes an agreement check with human labels
JUDGE_TIERS = ("advisory",)
_FIELD_RE = re.compile(r"(rb|rf(\.[a-z][a-z0-9_]{0,63}){1,2})")
# an advisory Verifier: pairs.py refuses a higher tier
ROLLOUT_TIERS = ("advisory",)
ROLLOUT_FIELDS = {"kind", "direction", "when"}
ROLLOUT_PREFIX = "rollout_"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def load(path: Path = PATH) -> dict:
    """The checked contract. Raise ValueError when the file breaks a rule."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    version, metrics = doc.get("contract_version"), doc.get("metrics")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"{path}: contract_version must be an integer >= 1")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError(f"{path}: metrics must be a mapping of metric names")
    for name, e in metrics.items():
        where = f"{path}: metric {name!r}"
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"{where}: not a metric name")
        if not isinstance(e, dict) or set(e) != FIELDS:
            raise ValueError(f"{where}: needs exactly {sorted(FIELDS)}")
        if (
            e["direction"] not in DIRECTIONS
            or e["kind"] not in KINDS
            or e["time_aggregation"] not in TIME_AGGREGATIONS
            or not isinstance(e["needs_map"], bool)
            or not isinstance(e["needs_actors"], bool)
        ):
            raise ValueError(
                f"{where}: direction {'|'.join(DIRECTIONS)}, kind {'|'.join(KINDS)}, time_aggregation "
                f"{'|'.join(TIME_AGGREGATIONS)}, needs_map and needs_actors true|false"
            )
        if e["kind"] == "event" and (e["direction"], e["time_aggregation"]) != ("lower", "max"):
            raise ValueError(f"{where}: an event is the max over time of a flag, and lower is better")
    return {
        "version": version,
        "metrics": metrics,
        "judge": _judge(doc.get("judge"), path),
        "rollout_judge": _rollout_judge(doc.get("rollout_judge"), path),
    }


def _rollout_judge(block, path) -> dict:
    where = f"{path}: rollout_judge"
    if (
        not isinstance(block, dict)
        or block.get("tier") not in ROLLOUT_TIERS
        or not isinstance(block.get("metrics"), dict)
    ):
        raise ValueError(f"{where}: needs tier ({' or '.join(ROLLOUT_TIERS)}) and metrics")
    for name, e in block["metrics"].items():
        at = f"{where}: metric {name!r}"
        if not (isinstance(name, str) and name.startswith(ROLLOUT_PREFIX) and NAME_RE.fullmatch(name)):
            raise ValueError(f"{at}: a rollout judge metric's name starts with {ROLLOUT_PREFIX}")
        if (
            not isinstance(e, dict)
            or not ROLLOUT_FIELDS <= set(e) <= ROLLOUT_FIELDS | {"describes"}
            or (e["kind"], e["direction"]) != ("event", "lower")
            or e.get("describes", "judge") != "judge"
        ):
            raise ValueError(
                f"{at}: kind event, direction lower, a when rule (describes: judge for a measure of the judge)"
            )
    return {"tier": block["tier"], "metrics": block["metrics"]}


def rollout_entry(contract: dict, name: str) -> dict | None:
    """The rollout_judge entry of a rollout_* metric, or None."""
    block = contract.get("rollout_judge") or {}
    for pattern, e in (block.get("metrics") or {}).items():
        if fnmatch.fnmatchcase(name, pattern):
            return {
                "kind": e["kind"],
                "direction": e["direction"],
                "tier": block["tier"],
                "describes": e.get("describes"),
            }
    return None


def _judge(block, path) -> dict:
    where = f"{path}: judge"
    if (
        not isinstance(block, dict)
        or block.get("tier") not in JUDGE_TIERS
        or not isinstance(block.get("metrics"), dict)
    ):
        raise ValueError(f"{where}: needs tier ({' or '.join(JUDGE_TIERS)}) and metrics")
    for name, e in block["metrics"].items():
        at = f"{where}: metric {name!r}"
        if not (isinstance(name, str) and name.startswith("judge_") and METRIC_RE.fullmatch(name)):
            raise ValueError(f"{at}: a judge metric's name starts with judge_")
        if not isinstance(e, dict) or set(e) != JUDGE_FIELDS:
            raise ValueError(f"{at}: needs exactly {sorted(JUDGE_FIELDS)}")
        key = JUDGE_CHECKPOINTS.get(e["checkpoint"])
        if (
            key is None
            or not isinstance(e["field"], str)
            or not _FIELD_RE.fullmatch(e["field"])
            or e["field"].split(".")[0] != key
            or e["direction"] != "higher"
            or e["range"] != [0, 1]
        ):
            raise ValueError(
                f"{at}: checkpoint {'|'.join(JUDGE_CHECKPOINTS)}, a field of its own scores (rb, rf.<name>), "
                "direction higher and range [0, 1]"
            )
    return {"tier": block["tier"], "metrics": block["metrics"]}


def entry(contract: dict, name: str) -> dict | None:
    """The contract's entry of a metric (its own name first, then a pattern), or None."""
    m = contract["metrics"]
    if name in m:
        return m[name]
    return next((e for pat, e in m.items() if "*" in pat and fnmatch.fnmatchcase(name, pat)), None)


def actors_seen(metrics) -> bool | None:
    """Whether another road user was in one rollout's scored window, or None when OBSTACLE_METRIC is absent or not a
    number. A needs_actors metric has no evidence on a False rollout: nothing was there to hit."""
    if not isinstance(metrics, dict) or OBSTACLE_METRIC not in metrics:
        return None
    v = metrics[OBSTACLE_METRIC]
    if v is None or v == math.inf:
        return False
    return True if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _finite(metrics, name: str) -> float | None:
    v = metrics.get(name) if isinstance(metrics, dict) else None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def scoring_cut(metrics) -> bool | None:
    """Whether AlpaSim stopped scoring one rollout because the ego left the logged path: its score covers only the part
    before, and the default rules of mining.py count it as a failure. None without a finite CUT_METRIC."""
    v = _finite(metrics, CUT_METRIC)
    return None if v is None else v >= MAX_DIST_TO_GT_M


def scored_s(metrics) -> float | None:
    """The seconds of one rollout that AlpaSim scored, or None."""
    v = _finite(metrics, "duration_frac_20s")
    return None if v is None else round(v * SPAN_S, 3)


def judge_entry(contract: dict, name: str) -> dict | None:
    """The judge block's entry of a judge score, or None."""
    return contract["judge"]["metrics"].get(name)


def judge_value(entry: dict, line) -> float | None:
    """A judge.jsonl line's score of its best candidate (lowest minADE). None when there is no such number in the range
    (a NOMINAL text gives no score)."""
    if not isinstance(line, dict):
        return None
    head, *path = entry["field"].split(".")
    scores, best = line.get(head), line.get("best")
    if not isinstance(scores, list) or type(best) is not int or not 0 <= best < len(scores):
        return None
    v = scores[best]
    for k in path:
        v = v.get(k) if isinstance(v, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    lo, hi = entry["range"]
    return float(v) if lo <= v <= hi else None


def judge_contracts(params) -> dict:
    """The score contract sha256 of each AlpaJudge checkpoint in a bench's run.json params. Judge scores compare only
    under one contract. None when not recorded: its scores compare with nothing."""
    p = params if isinstance(params, dict) else {}
    return {k: p[n] if isinstance(p.get(n), str) and _SHA256.fullmatch(p[n]) else None for k, n in JUDGE_PARAMS.items()}


def pairs(text: str) -> dict:
    """'a=max b=last' -> {"a": "max", "b": "last"}. An unknown aggregation of the AGG_RE form is kept for mismatches().
    Raise ValueError on another form: run.json is the launch's claim."""
    out: dict = {}
    for tok in str(text).split():
        name, _, agg = tok.partition("=")
        if not METRIC_RE.fullmatch(name) or not AGG_RE.fullmatch(agg) or out.setdefault(name, agg) != agg:
            raise ValueError(f"unreadable time_aggregation entry {tok[:120]!r}")
    return out


def mismatches(contract: dict, recorded) -> list[str] | None:
    """The metrics whose recorded time aggregation is not the contract's, as messages. None when the launch recorded
    none: not checked."""
    if not isinstance(recorded, str) or not recorded.strip():
        return None
    if recorded.strip() == UNREADABLE:
        return [
            f"metric contract v{contract['version']}: the runner could not read the time aggregations of "
            "aggregate/metrics_unprocessed.parquet (the WARNING in the launch's log says why)"
        ]
    try:
        seen = pairs(recorded)
    except ValueError as e:
        return [f"metric contract v{contract['version']}: {e}"]
    out = []
    for name, agg in sorted(seen.items()):
        e = entry(contract, name)
        if e and e["time_aggregation"] != agg:
            out.append(
                f"metric contract v{contract['version']}: AlpaSim aggregates {name} over time with {agg}, "
                f"the contract says {e['time_aggregation']}"
            )
    return out


def aggregations(parquet: Path) -> dict:
    """{name: time_aggregation} of AlpaSim's long-form metrics, in the AlpaSim venv. Polars first: pyarrow cannot open
    its Int128 column (timestamps_us). The combined events and progress_clipped_rel are not in the parquet: only the
    upgrade steps check them."""
    try:
        import polars as pl
    except ImportError:
        import pyarrow.parquet as pq

        t = pq.read_table(str(parquet), columns=["name", "time_aggregation"])
        rows = zip(t.column("name").to_pylist(), t.column("time_aggregation").to_pylist())
    else:
        rows = pl.read_parquet(str(parquet), columns=["name", "time_aggregation"]).unique().iter_rows()
    out: dict = {}
    for name, agg in set(rows):
        if not all(isinstance(x, str) and r.fullmatch(x) for x, r in ((name, METRIC_RE), (agg, AGG_RE))):
            raise ValueError(f"{parquet}: unexpected row name={str(name)[:96]!r} time_aggregation={str(agg)[:16]!r}")
        if out.setdefault(name, agg) != agg:
            raise ValueError(f"{parquet}: {name} has two time aggregations ({out[name]}, {agg})")
    if not out:
        raise ValueError(f"{parquet}: no metric rows")
    return out


def line(path: Path) -> dict:
    """{name: time_aggregation} of the file of a plugin run's measure sandbox (driver_plugin.sh), read with the host's
    own python: plugin code can write the parquet, the AlpaSim venv and this file. Raise ValueError on another form."""
    with open(path, "rb") as f:
        data = f.read(LINE_MAX + 1)
    if len(data) > LINE_MAX:
        raise ValueError(f"more than {LINE_MAX} bytes")
    lines = data.decode("ascii").splitlines()
    got = pairs(lines[0]) if len(lines) == 1 else {}
    if not got:
        raise ValueError("not one line of name=time_aggregation entries")
    return got


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] not in ("aggregations", "line"):
        print(
            "usage: metric_contract.py aggregations <metrics_unprocessed.parquet> | line <time_aggregation file>",
            file=sys.stderr,
        )
        return 2
    try:
        got = (aggregations if args[0] == "aggregations" else line)(Path(args[1]))
    except Exception as e:  # also a reader's own error (a missing column): one line for the runner's log
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    # The runner (run_alpasim.sh) records this line as the run.json param time_aggregation.
    print(" ".join(f"{k}={v}" for k, v in sorted(got.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
