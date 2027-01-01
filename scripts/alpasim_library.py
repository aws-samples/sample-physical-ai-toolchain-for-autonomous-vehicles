#!/usr/bin/env python3
"""alpasim_library.py — Stage 8: the scenario library and regression gates of launch alpasim-batch, the relative gate
against a baseline batch (its pairs from scripts/flywheel/pairs.py), the statistics, the static HTML report, and the
scene split that seals each drive in one set (standard library only).

scripts/alpasim_batch.py and the local UI (pipeline_cli/ui) import it. The leakage check before training
also runs on its own: bin/pipeline-run.sh calls it with python3 -I when SCENE_SPLIT is set. It reads only the split
file and the run.json files of NuRec runs, of AlpaGym runs (alpagym:<run-id>: the scenes that its weights trained
on) and of the runs that the data of a NuRec scene of this pipeline came from (scripts/lineage/sources.py
ancestors: its catalogue drive):

  python3 -I scripts/alpasim_library.py training [--bucket <artifacts-bucket>] [--region <r>] <split.csv> <scene>…
    exit 0 = no scene is in validation or gold / 1 = leakage (or a NuRec or AlpaGym scene it cannot check) / 2 = bad
    split file

Design: docs/design/safety-evidence.md (D1, D2, D3, D7). Usage: docs/nurec-alpasim-extras.md §4.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import importlib.util
import itertools
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _load_layout():
    """stacks/layout.py, by path (the layout.py next to this file where a host has one): the two forms of a run
    folder. The UI loads this file by path, so no sys.path change."""
    here = Path(__file__).resolve().parent
    for p in (here / "layout.py", here.parent / "stacks" / "layout.py"):
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_pai_layout", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("stacks/layout.py not found next to scripts/")


layout = _load_layout()


def _load_flywheel(name: str):
    """scripts/flywheel/<name>.py, by path, as _load_layout: the metric contract of AlpaSim's metrics (metric_contract)
    and the paired statistics of the relative gate (pairs)."""
    path = Path(__file__).resolve().parent / "flywheel" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_pai_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MC = _load_flywheel("metric_contract")
P = _load_flywheel("pairs")
CONTRACT = MC.load()
# per-rollout host facts and the comfort measures of scripts/ego_motion.py
RF = _load_flywheel("rollout_facts")


def _load_sources():
    """scripts/lineage/sources.py, by path, as _load_layout: the ancestor walk that resolves a NuRec scene of
    this pipeline to the catalogue drives that its data came from (the split by catalogue drive)."""
    path = Path(__file__).resolve().parent / "lineage" / "sources.py"
    spec = importlib.util.spec_from_file_location("_pai_lineage_sources", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SRC = _load_sources()

# Metric names come from the driver container and go into the CSV headers and the HTML: only this form passes.
METRIC_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.@()-]{0,95}")
# A driver label: a config, <driver>@alpagym:<run-id> or <driver>@candidate:<run-id> (docs/design/byo-models.md D7).
# Results and gates group by it, so they name the weights that ran. Same form as DRIVER_RE of
# containers/lineage/build_lineage.py.
DRIVER_RE = re.compile(r"[a-z][a-z0-9_]{1,63}(?:@(?:alpagym|candidate):[0-7][0-9a-hjkmnp-tv-z]{25})?")
ALPAGYM_TAG = "@alpagym:"
CANDIDATE_TAG = "@candidate:"
# A candidate's plugin pins and the run.json params where the runner records each download's sha256
# (scripts/driver_plugin.sh)
CANDIDATE_PINS = (
    ("DRIVER_PLUGIN_SHA256", "driver_plugin_sha256"),
    ("DRIVER_WEIGHTS_SHA256", "driver_weights_sha256"),
    ("DRIVER_DATA_SHA256", "driver_data_sha256"),
    ("DRIVER_PLUGIN_REQUIREMENTS_SHA256", "driver_plugin_requirements_sha256"),
)


# Causes of a failed launch, in the rule order of launch_cause (scripts/alpasim_batch.py). Records hold only these
# names, never the untrusted log text. SCENE_DATA_CAUSES come from the scene's data: a rerun fails again.
LAUNCH_CAUSES = (
    "no_capacity",
    "interrupted",
    "setup",
    "time_limit",
    "scene_invalid",
    "map_or_route",
    "gpu_memory",
    "service_start",
    "rollout_error",
    "black_frames",
    "no_metrics",
    "unknown",
)
SCENE_DATA_CAUSES = ("scene_invalid", "map_or_route")


def driver_label(driver: str, alpagym_run: str = "") -> str:
    return f"{driver}{ALPAGYM_TAG}{alpagym_run}" if alpagym_run else driver


def driver_parts(label: str) -> tuple[str, str]:
    """(driver config, AlpaGym run ID or '') of a driver label; a Policy candidate's label gives its plugin's driver
    config and ''."""
    drv, _, run = label.partition(ALPAGYM_TAG)
    return drv.partition(CANDIDATE_TAG)[0], run


def candidate_of(label: str) -> str:
    """The flywheel-candidate run ID of a Policy candidate's driver label (<driver>@candidate:<run-id>), else ''."""
    return label.partition(CANDIDATE_TAG)[2]


STATS_COLUMNS = (
    "driver",
    "traffic",
    "renderer",
    "metric",
    "scenarios",
    "scenarios_with_value",
    "rollouts",
    "mean",
    "sd",
)
DELTA_COLUMNS = (
    "driver_a",
    "driver_b",
    "traffic",
    "renderer",
    "metric",
    "pairs",
    "only_a",
    "only_b",
    "mean_delta",
    "sd_delta",
    "length_a_s",
    "length_b_s",
    "comparable",
)


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _sd(xs: list[float]) -> float | None:
    """Sample standard deviation (None for fewer than 2 values)."""
    return statistics.stdev(xs) if len(xs) >= 2 else None


def scenario_values(results: list[dict]) -> dict[str, tuple[float, int]]:
    """Per metric of one group (case x driver): (mean of the rollout values, number of values).

    Only OK launches with no failed rollout row count. The rollouts of one scene are not independent, so the unit of
    the statistics is this mean (one value per case).
    """
    vals: dict[str, list[float]] = {}
    for r in results:
        rows = r.get("per_rollout") or []
        if r.get("status") != "OK" or any(x["error"] for x in rows):
            continue
        for x in rows:
            for k, v in x["metrics"].items():
                vals.setdefault(k, []).append(v)
    return {k: (sum(v) / len(v), len(v)) for k, v in vals.items()}


def stats(groups: list[tuple[dict, list[dict]]]) -> list[dict]:
    """Descriptive statistics per driver x traffic x renderer x metric.

    groups is a list of (summary column values, results of those launches) (alpasim_batch SUMMARY_GROUP).
    scenarios = the number of cases of the driver, with or without a value; scenarios_with_value = the cases with a
    value; rollouts = the number of values; mean / sd = the mean of the case means and its sample standard deviation.
    Cases with a different traffic or renderer are never mixed.
    """
    per: dict[tuple, list[dict]] = {}
    for cells, rs in groups:
        per.setdefault((cells["driver"], cells["traffic"], cells["renderer"]), []).append(scenario_values(rs))
    out = []
    for (drv, trf, ren), cases in sorted(per.items()):
        for m in sorted({k for c in cases for k in c}):
            xs = [c[m][0] for c in cases if m in c]
            out.append(
                {
                    "driver": drv,
                    "traffic": trf,
                    "renderer": ren,
                    "metric": m,
                    "scenarios": len(cases),
                    "scenarios_with_value": len(xs),
                    "rollouts": sum(c[m][1] for c in cases if m in c),
                    "mean": _mean(xs),
                    "sd": _sd(xs),
                }
            )
    return out


def deltas(groups: list[tuple[dict, list[dict]]]) -> list[dict]:
    """The difference b − a between two drivers on the same case (all summary columns except driver are equal).

    a < b in the order of the driver names. pairs = the cases with a value for both; only_a / only_b = the cases with
    a value for one only. The sign of the difference does not mean better or worse: that depends on the metric.
    """
    cases: dict[tuple, dict[str, dict]] = {}
    lengths: dict[tuple, dict[str, set]] = {}
    for cells, rs in groups:
        case = tuple(sorted((k, v) for k, v in cells.items() if k != "driver"))
        cases.setdefault(case, {})[cells["driver"]] = scenario_values(rs)
        lengths.setdefault(case, {})[cells["driver"]] = run_lengths(rs)
    drivers = sorted({d for by in cases.values() for d in by})
    out = []
    for a, b in itertools.combinations(drivers, 2):
        acc: dict[tuple, list] = {}
        for case, by in cases.items():
            cell = dict(case)
            va, vb = by.get(a, {}), by.get(b, {})
            la, lb = lengths[case].get(a, set()), lengths[case].get(b, set())
            for m in set(va) | set(vb):
                e = acc.setdefault((cell["traffic"], cell["renderer"], m), [[], 0, 0, set(), set(), set()])
                if m in va and m in vb:
                    e[0].append(vb[m][0] - va[m][0])
                    e[3] |= la
                    e[4] |= lb
                    # comparable only when both sides ran one known length, the same
                    e[5].add("yes" if len(la) == len(lb) == 1 and la == lb else "unknown" if not la or not lb else "no")
                elif m in va:
                    e[1] += 1
                else:
                    e[2] += 1
        for (trf, ren, m), (ds, only_a, only_b, la, lb, cmp) in sorted(acc.items()):
            out.append(
                {
                    "driver_a": a,
                    "driver_b": b,
                    "traffic": trf,
                    "renderer": ren,
                    "metric": m,
                    "pairs": len(ds),
                    "only_a": only_a,
                    "only_b": only_b,
                    "mean_delta": _mean(ds),
                    "sd_delta": _sd(ds),
                    "length_a_s": _lengths_text(la),
                    "length_b_s": _lengths_text(lb),
                    "comparable": "no" if "no" in cmp else "unknown" if "unknown" in cmp or not cmp else "yes",
                }
            )
    return out


# The batch's own comfort measures (OWN_NOTE): advisory, no gate reads them.
OWN_MEASURES = RF.EM.MEASURES
OWN_COLUMNS = (
    "driver",
    "traffic",
    "renderer",
    "measure",
    "scenarios",
    "rollouts",
    "driver_mean",
    "log_mean",
    "delta_mean",
    "delta_lower95",
    "delta_upper95",
    "controller_mean",
)
OWN_NOTE = (
    "The batch's own measures, not AlpaSim's: the comfort of the ego from its poses in each rollout's rollout.asl "
    "(scripts/ego_motion.py), the driver and the logged path over the same scored window with one estimator "
    "(unweighted RMS). delta = driver - log, the mean over the cases with its 95 % t interval (each case the "
    "mean of its rollouts); controller = the controller's own accelerations, a cross-check. Advisory: no gate "
    "reads them, and no absolute threshold applies."
)
# the launch fields that make its case
_OWN_CASE = (
    "scenario",
    "label",
    "scene",
    "start_us",
    "harmonizer",
    "scene_env",
    "scene_edit",
    "openscenario",
    "plugin",
)


def own_values(own) -> dict:
    """{measure: (driver, log, controller or None)} of a rollout's own measures (runs.json own: the checked
    kinematics block), the measures with a finite value on both sides."""

    def num(v):
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

    if not isinstance(own, dict):
        return {}
    side = {w: own.get(w) if isinstance(own.get(w), dict) else {} for w in ("driver", "log", "controller")}
    return {
        m: (num(side["driver"].get(m)), num(side["log"].get(m)), num(side["controller"].get(m)))
        for m in OWN_MEASURES
        if num(side["driver"].get(m)) is not None and num(side["log"].get(m)) is not None
    }


def own_stats(results: list[dict]) -> list[dict]:
    """A batch's own measures per driver x traffic x renderer x measure (OWN_COLUMNS) over its closed-loop OK launches
    (runs.json): per case the mean of its rollouts (the rollouts of one scene are not independent, as in
    stats), then the mean over the cases of the driver, of the log and of driver - log with its 95 % t interval, and
    of the controller's cross-check."""
    per: dict = {}
    for r in results:
        if not isinstance(r, dict) or r.get("status") != "OK" or r.get("consistency"):
            continue
        key = tuple(str(r.get(k)) for k in ("driver", "traffic", "renderer"))
        case = json.dumps([r.get(k) for k in _OWN_CASE], sort_keys=True, default=str)
        for x in r.get("per_rollout") if isinstance(r.get("per_rollout"), list) else []:
            if not isinstance(x, dict) or x.get("error"):
                continue
            for m, vs in own_values(x.get("own")).items():
                c = per.setdefault(key, {}).setdefault(case, {}).setdefault(m, ([], [], []))
                for i, v in enumerate(vs):
                    if v is not None:
                        c[i].append(v)
    out = []
    for (drv, trf, ren), cases in sorted(per.items()):
        for m in OWN_MEASURES:
            cs = [c[m] for c in cases.values() if m in c]
            if not cs:
                continue
            d, g = [_mean(c[0]) for c in cs], [_mean(c[1]) for c in cs]
            mean, lo, hi = P.mean_ci([a - b for a, b in zip(d, g)])
            out.append(
                {
                    "driver": drv,
                    "traffic": trf,
                    "renderer": ren,
                    "measure": m,
                    "scenarios": len(cs),
                    "rollouts": sum(len(c[0]) for c in cs),
                    "driver_mean": _mean(d),
                    "log_mean": _mean(g),
                    "delta_mean": mean,
                    "delta_lower95": lo,
                    "delta_upper95": hi,
                    "controller_mean": _mean([_mean(c[2]) for c in cs if c[2]]),
                }
            )
    return out


def own_markdown(rows: list[dict]) -> str:
    return (
        "\n## The batch's own measures (not AlpaSim's)\n\n"
        + OWN_NOTE
        + "\n\n"
        + md_table(list(OWN_COLUMNS), [[_fmt(r[c]) for c in OWN_COLUMNS] for r in rows])
    )


def run_lengths(results: list[dict]) -> set[float]:
    """The rollout lengths in seconds (n_sim_steps x control_timestep_us of wizard-config.yaml) of the OK launches."""
    out = set()
    for r in results:
        ex = r.get("executed")
        if (
            r.get("status") == "OK"
            and isinstance(ex, dict)
            and isinstance(ex.get("n_sim_steps"), int)
            and isinstance(ex.get("control_timestep_us"), int)
        ):
            out.add(ex["n_sim_steps"] * ex["control_timestep_us"] / 1e6)
    return out


def _lengths_text(xs: set[float]) -> str:
    return ";".join(f"{x:g}" for x in sorted(xs))


# THIRD_PARTY_LICENSES.md: results made from PhysicalAI-AV (metrics on NVIDIA scenes and on NuRec reconstructions of its clips)
# are NVIDIA Confidential Information.
CONFIDENTIAL = (
    "Confidential: metrics on PhysicalAI-AV scenes (NVIDIA scenes, NuRec reconstructions of its clips) are "
    "NVIDIA Confidential Information under the dataset agreement (THIRD_PARTY_LICENSES.md). Keep this report in the GPU "
    "bucket and with your authorised users; do not publish it."
)
CATK_WARNING = (
    "Reactive traffic (traffic=catk, the CATK weights): for evaluation only; use it beyond that only when your legal "
    "team confirms that the terms allow it (THIRD_PARTY_LICENSES.md)."
)
# Only these words get a CSS class: a value never goes into a class name.
STATUS_WORDS = (
    "PASS",
    "FAIL",
    "MISSING",
    "ERROR",
    "NO_MAP",
    "NO_ACTORS",
    "NO_EVIDENCE",
    "NOT_EVALUATED",
    "OK",
    "NO_METRICS",
    "DRY_RUN",
    "DROPPED",
)
_CSS = """body{font:14px/1.45 system-ui,sans-serif;margin:1.5em;color:#222}
h2{margin-top:1.6em}
table{border-collapse:collapse;display:block;overflow-x:auto;margin:.4em 0}
th,td{border:1px solid #ccc;padding:2px 6px;text-align:left;white-space:nowrap}
th{background:#eee}
dl{display:grid;grid-template-columns:max-content auto;gap:2px 1em}dt{font-weight:bold}dd{margin:0}
.note{border-left:4px solid #b60;padding-left:.6em}
.st-pass,.st-ok{color:#060}
.st-fail,.st-error,.st-missing,.st-no_map,.st-no_actors,.st-no_evidence,
.st-no_metrics,.st-dropped{color:#b00;font-weight:bold}
.st-not_evaluated,.st-dry_run{color:#666}"""


def _e(v) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def _td(v) -> str:
    word = str(v)
    return f'<td class="st-{word.lower()}">{_e(v)}</td>' if word in STATUS_WORDS else f"<td>{_e(v)}</td>"


def html_report(
    title: str, meta: list[tuple[str, str]], tables: list[tuple[str, list, list[list]]], notes: list[str] | None = None
) -> str:
    """A self-contained static HTML page: the CSS is inline, with no script and no external URL.

    The CSP meta tag also blocks any load. S3 URIs stay plain text. Every value goes through html.escape, because
    labels, scenes and metric names come from the user or the driver container. A status shows as a word.
    """
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body>",
        f"<h1>{_e(title)}</h1>",
        "<dl>" + "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in meta) + "</dl>",
    ]
    out += [f'<p class="note">{_e(n)}</p>' for n in notes or []]
    for heading, header, rows in tables:
        out.append(f"<h2>{_e(heading)}</h2>")
        if not rows:
            out.append("<p>none</p>")
            continue
        out.append("<table><thead><tr>" + "".join(f"<th>{_e(h)}</th>" for h in header) + "</tr></thead><tbody>")
        out += ["<tr>" + "".join(_td(v) for v in row) + "</tr>" for row in rows]
        out.append("</tbody></table>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


# --- Scenario library (D1) -----------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parent.parent
# The ODD vocabulary: the Stage 3b clip tags without tag_, shared with clip search. A misspelt tag stops the load.
TAG_SCHEMA = REPO / "containers" / "search_tags" / "tag_schema_v1.json"
NAME_RE = re.compile(r"[a-z][a-z0-9_-]{0,63}")  # library name, scenario ID
# requirement ID; its text stays in the requirements tool
REQ_RE = re.compile(r"[A-Za-z][A-Za-z0-9._:-]{0,63}")
LIBRARY_FIELDS = {"name", "version", "split", "set"}
GATE_FIELDS = {"metric", "max", "min", "stat", "mark", "driver", "requirement"}
# required counts for pass/fail and requirements; advisory is shown only; not_evaluated is not computed
MARKS = ("required", "advisory", "not_evaluated")
GATE_STATS = ("mean", "upper95")


def odd_vocabulary() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(single-valued key -> values, multi-valued key -> values)"""
    doc = json.loads(TAG_SCHEMA.read_text(encoding="utf-8"))
    return (
        {k.removeprefix("tag_"): v for k, v in doc["enums"].items()},
        {k.removeprefix("tag_"): v for k, v in doc["multi"].items()},
    )


def _odd(raw, where: str) -> list[str]:
    single, multi = odd_vocabulary()
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{where}: odd must be a list of key=value")
    out: list[str] = []
    for t in raw:
        k, _, v = t.partition("=") if isinstance(t, str) else ("", "", "")
        if v not in ({**single, **multi}.get(k) or ()):
            raise ValueError(
                f"{where}: odd {t!r} is not a key=value of containers/search_tags/tag_schema_v1.json "
                f"(keys without the tag_ prefix: {', '.join([*single, *multi])})"
            )
        if t in out or (k in single and any(x.startswith(k + "=") for x in out)):
            raise ValueError(f"{where}: odd {t!r} repeats {'the single-valued key ' + k if k in single else 'a tag'}")
        out.append(t)
    return out


def _requirements(raw, where: str) -> list[str]:
    reqs = [] if raw is None else raw
    if (
        not isinstance(reqs, list)
        or len(set(map(str, reqs))) != len(reqs)
        or not all(isinstance(q, str) and REQ_RE.fullmatch(q) for q in reqs)
    ):
        raise ValueError(
            f"{where}: requirements must be a list of unique ids [A-Za-z][A-Za-z0-9._:-]{{0,63}} as strings "
            f"(quote ids that YAML reads as numbers, such as 001 or 12:30; got {raw!r})"
        )
    return reqs


def _number(v, where: str) -> float:
    try:
        x = float(v) if not isinstance(v, bool) else math.nan
    except (TypeError, ValueError):
        x = math.nan
    if not math.isfinite(x):
        raise ValueError(f"{where} must be a finite number (got {v!r})")
    return x


def _gate(g, n: int, scenarios: list[dict]) -> dict:
    where = f"gate {n}"
    if not isinstance(g, dict):
        raise ValueError(f"{where}: expected a mapping")
    if set(g) - GATE_FIELDS:
        raise ValueError(f"{where}: unknown field(s) {sorted(set(g) - GATE_FIELDS)} (allowed: {sorted(GATE_FIELDS)})")
    metric = g.get("metric")
    if not isinstance(metric, str) or not METRIC_RE.fullmatch(metric):
        raise ValueError(f"{where}: metric must be a metric name of rollouts[].metrics (got {metric!r})")
    if metric.startswith("offroad_or_"):
        raise ValueError(
            f"{where}: {metric} is computed with offroad at 0 on scenes without a map: gate offroad and "
            "the collision metric separately"
        )
    bounds = [k for k in ("max", "min") if g.get(k) is not None]
    if len(bounds) != 1:
        raise ValueError(f"{where}: give exactly one of max, min")
    limit = {bounds[0]: _number(g[bounds[0]], f"{where}: {bounds[0]}")}
    stat, mark = g.get("stat", "mean"), g.get("mark", "required")
    if stat in P.STATS:
        raise ValueError(f"{where}: {stat} compares two batches: give it in gate_policy (with --baseline)")
    if stat not in GATE_STATS:
        raise ValueError(f"{where}: stat must be mean or upper95")
    if stat == "upper95" and not 0 <= limit.get("max", -1) <= 1:
        raise ValueError(f"{where}: upper95 bounds an event rate: give max from 0 to 1")
    if stat == "upper95" and (MC.entry(CONTRACT, metric) or {}).get("kind") != "event":
        raise ValueError(
            f"{where}: upper95 counts rollouts above 0 as events: {metric} is not an event metric of "
            "scripts/flywheel/metric_contract.json"
        )
    if mark not in MARKS:
        raise ValueError(f"{where}: mark must be one of {', '.join(MARKS)}")
    driver, req = g.get("driver"), g.get("requirement")
    if driver is not None and not any(driver in sc["drivers"] for sc in scenarios):
        raise ValueError(f"{where}: no scenario runs driver {driver!r}")
    if req is not None and not any(req in sc["requirements"] for sc in scenarios):
        raise ValueError(f"{where}: no scenario lists requirement {req!r}")
    # Gates cover closed-loop scenarios only: consistency results are reported, never gated (D2).
    covers = [
        (sc["id"], d)
        for sc in scenarios
        if not sc["consistency"] and (req is None or req in sc["requirements"])
        for d in sc["drivers"]
        if driver is None or d == driver
    ]
    if not covers:
        raise ValueError(f"{where}: covers no scenario x driver (driver {driver} on the scenarios that list {req})")
    return {
        "n": n,
        "metric": metric,
        "stat": stat,
        "limit": limit,
        "mark": mark,
        "driver": driver,
        "requirement": req,
        "covers": covers,
    }


def check_library(doc: dict, items: list[dict], runs: list[dict], path: Path, split_path: Path | None = None) -> dict:
    """Check a batch file with a library: block, that is, a scenario library.

    items = the items with the defaults added. runs = their expansion (alpasim_batch.expand); the scene, drivers,
    repeats, rollouts, traffic and start of each item come from it. split_path = the split file; by default the
    block's split:, relative to the library. REPORT= uses the copy from the run. Raise ValueError if the library is
    not valid (the batch exits 2).
    """
    block = doc.get("library")
    if not isinstance(block, dict) or set(block) - LIBRARY_FIELDS:
        raise ValueError(f"library: needs name and version (fields {sorted(LIBRARY_FIELDS)})")
    name, version = block.get("name"), block.get("version")
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError("library name must match [a-z][a-z0-9_-]{0,63}")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("library version must be an integer >= 1, raised on every change to a scenario or a gate")
    scenarios: list[dict] = []
    for i, it in enumerate(items, 1):
        sid = it.get("id")
        if not isinstance(sid, str) or not NAME_RE.fullmatch(sid):
            raise ValueError(
                f"item {i}: every library item is a scenario with an id [a-z][a-z0-9_-]{{0,63}}, as a "
                f"string (got {sid!r})"
            )
        if any(sc["id"] == sid for sc in scenarios):
            raise ValueError(f"item {i}: duplicate id {sid!r}")
        mine = [r for r in runs if r["scenario"] == sid]
        first = mine[0]
        scenarios.append(
            {
                "id": sid,
                "key": f"{name}@{version}/{sid}",
                "scene": first["scene"],
                "uuid": first["scene_env"].get("SCENE_UUID", ""),
                "map": first["scene_env"].get("SCENE_MAP", ""),
                "sha256": first["scene_env"].get("SCENE_SHA256", ""),
                "odd": _odd(it.get("odd"), f"item {i}"),
                "requirements": _requirements(it.get("requirements"), f"item {i}"),
                "drivers": list(dict.fromkeys(r["driver"] for r in mine)),
                "repeats": max(r["repeat"] for r in mine),
                "rollouts": first["requested_rollouts"],
                "traffic": first["traffic"],
                "renderer": first["renderer"],
                "start_us": first["start_us"],
                "own": first["scene"].startswith(("nurec:", "s3://")),
                "ego": first["ego"],
                "consistency": first["consistency"],
                "harmonizer": first["harmonizer"],
                "openscenario_tracks": first["openscenario"].get("OPENSCENARIO_TRACKS", ""),
                "length_s": first.get("length_s"),
            }
        )
    raw_gates = doc.get("gates") or []
    if not isinstance(raw_gates, list):
        raise ValueError("gates: must be a list of mappings")
    split = None
    if "split" in block or "set" in block:
        # A train library is a training batch (is_train): no gates, so no verdict on train scenes stands in for a
        # held-out one.
        sset = block.get("set")
        if not isinstance(block.get("split"), str) or sset not in SETS:
            raise ValueError("library split: <CSV, relative to the library> goes with set: train, validation or gold")
        if sset == "train" and (raw_gates or "gate_policy" in doc):
            raise ValueError(
                "a library of set train has no gates: and no gate_policy: (a batch on train scenes is never a "
                "verdict: gate on a validation or gold library, and mine the train batch)"
            )
        split = load_split(split_path or Path(path).parent / block["split"])
        for sc in scenarios:
            key = scene_key(sc["scene"])
            got = split["sets"].get(key)
            if got != sset:
                raise ValueError(
                    f"scenario {sc['id']}: {key} is "
                    f"{'not in the split' if got is None else 'in the ' + got + ' set'} "
                    f"(the library's set is {sset})"
                )
        split = {**split, "set": sset, "seal": split["seals"][sset]}
    # The relative gate: evaluated only with --baseline (D7)
    policy = (
        P.parse_policy(
            doc["gate_policy"],
            lambda m: MC.entry(CONTRACT, m) if METRIC_RE.fullmatch(m) else None,
            lambda m: MC.rollout_entry(CONTRACT, m) if METRIC_RE.fullmatch(m) else None,
        )
        if "gate_policy" in doc
        else None
    )
    return {
        "name": name,
        "version": version,
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "file": Path(path).name,
        "scenarios": scenarios,
        "split": split,
        "gates": [_gate(g, n, scenarios) for n, g in enumerate(raw_gates, 1)],
        "policy": policy,
    }


# --- Regression gates (D2) -----------------------------------------------------------------------------------
# A NuRec scene without a map (scene_has_map=0) has none of these: AlpaSim catches the scorer's exception.
MAP_METRICS = tuple(k for k, e in CONTRACT["metrics"].items() if e["needs_map"])
# Evidence only when another road user was in the scored window: with actors_seen False the collision flags are 0
# because nothing was there.
ACTOR_METRICS = tuple(k for k, e in CONTRACT["metrics"].items() if e["needs_actors"])
NO_ACTORS_REASON = "no other road user in the scored window of any rollout: this check has no evidence"
# The note of an ACTOR_METRICS check whose rollouts have actors_seen null (a plugin run, a scorer error): it keeps
# its state
ACTORS_UNKNOWN = "actor presence not recorded"
# AlpaSim's max_dist_to_gt_trajectory: it stops scoring a rollout this far from the logged path
MAX_DIST_TO_GT_M = MC.MAX_DIST_TO_GT_M
# AlpaSim's min_gt_distance_for_full_score_m (base_config.yaml at ALPASIM_REF): below it the scene score leaves out
# progress, as the logged ego barely moved. Mining's fell_behind uses the same guard.
MIN_GT_DISTANCE_M = 5.0
UPPER95_LABEL = (
    "upper 95 % bound of the event rate over this library's scenarios (scenario = trial; not exposure-weighted)"
)
LENGTH_NOTE = (
    "Each driver runs its own native rollout length unless the item sets length_s. A delta between drivers "
    "that ran different lengths compares different tests (deltas.csv comparable=no): a longer rollout has "
    "more time for an event."
)
EVENT_NOTE = (
    f"Event metrics cover each rollout only up to its first event (offroad_or_collision) and up to "
    f"{MAX_DIST_TO_GT_M:g} m off the logged path (dist_to_gt_trajectory): see duration_frac_20s and "
    "truncated per check. A missing metric is never a pass."
)
# A wiz_extra entry that sets the rollout length: wizard-config.yaml must then hold the requested value
LENGTH_OVERRIDE_RE = re.compile(r"\+{0,2}runtime\.simulation_config\.(n_sim_steps|control_timestep_us)=([0-9][0-9_]*)")


def _executed_errors(tag: str, sc: dict, r: dict, rec: dict) -> tuple[list[str], int | None]:
    """(errors, rollout length in us) of one launch: the effective AlpaSim config (r["executed"], read from the run's
    wizard-config.yaml) against what the batch asked for (design D2, reported equals executed).

    run.json says what the runner was asked to run. wizard-config.yaml is the config that AlpaSim resolved and ran, after
    every override (the batch's wiz_extra, the driver's own config, the runner's arguments). Like run.json it is a claim
    of the launch, so a mismatch or a missing value can only make the group unusable.
    """
    ex = r.get("executed")
    if not isinstance(ex, dict):
        return [f"{tag}: no readable wizard-config.yaml (the AlpaSim config that ran)"], None
    errors = []
    if ex.get("n_rollouts") != sc["rollouts"]:
        errors.append(
            f"{tag}: wizard-config.yaml n_rollouts={ex.get('n_rollouts')}, the scenario's is {sc['rollouts']}"
        )
    if ex.get("planner_delay_us") != 0:  # the batch drops PLANNER_DELAY_MS for a library
        errors.append(f"{tag}: wizard-config.yaml planner_delay_us={ex.get('planner_delay_us')}, a library runs 0")
    if ex.get("parse_unstructured_debug_info") is not False:  # LIBRARY_EVAL_OVERRIDE of alpasim_batch.py
        errors.append(
            f"{tag}: wizard-config.yaml parse_unstructured_debug_info="
            f"{ex.get('parse_unstructured_debug_info')}, a library launch sets false"
        )
    want = sc["start_us"] or (str(rec.get("start_offset_us") or "") if sc["own"] else "")
    got = ex.get("start_us")  # alpasim_batch.executed_start
    if (str(got) if got is not None else "") != want and not (not want and got == 0):
        errors.append(
            f"{tag}: the rollouts started at {got} us (scene_key t0 less force_gt_duration_us), the scenario's start is "
            f"{want or None}"
        )
    for key, value in (
        m.groups() for m in map(LENGTH_OVERRIDE_RE.fullmatch, (r.get("wiz_extra") or "").split(";")) if m
    ):
        if ex.get(key) != int(value.replace("_", "")):
            errors.append(f"{tag}: wizard-config.yaml {key}={ex.get(key)}, the launch's wiz_extra sets {value}")
    steps, step_us = ex.get("n_sim_steps"), ex.get("control_timestep_us")
    if not (isinstance(steps, int) and isinstance(step_us, int) and steps > 0 and step_us > 0):
        errors.append(
            f"{tag}: wizard-config.yaml has no rollout length (n_sim_steps={steps}, control_timestep_us={step_us})"
        )
        return errors, None
    return errors, steps * step_us


def upper95(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided 95 % Clopper–Pearson upper bound: the p where P(X <= k | n, p) = 1 − conf.

    The binomial terms are added in log space (math.lgamma) and the equation is solved by bisection, so a large n does
    not overflow. k = n gives 1.
    """
    if n < 1 or not 0 <= k <= n:
        raise ValueError(f"upper95 needs 0 <= k <= n and n >= 1 (k={k}, n={n})")
    if k == n:
        return 1.0
    target = math.log(1 - conf)
    lc = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(k + 1)]

    def log_cdf(p: float) -> float:
        terms = [c + i * math.log(p) + (n - i) * math.log1p(-p) for i, c in enumerate(lc)]
        top = max(terms)
        return top + math.log(sum(math.exp(t - top) for t in terms))

    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if log_cdf(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def alpasim_count(means) -> int | None:
    """AlpaSim's own count of the rollouts in its means: n_rollouts x n_clips of metrics_results[0] (n_clips is the
    mean clip count of the rollout groups, so the product is the number of trajectories). None without both."""
    m = means if isinstance(means, dict) else {}
    n, c = m.get("n_rollouts"), m.get("n_clips")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 for x in (n, c)):
        return None
    return round(n * c)


def contract_errors(record) -> list[str] | None:
    """The metric contract's mismatches of one launch (its run.json param time_aggregation; "unreadable" is one); None
    when the launch recorded none (a runner before the contract, a plugin run before the measure sandbox, or a plugin
    run whose measures had less than a minute before the billing guard). A plugin run records the time aggregations
    that it read in the sandbox (scripts/driver_plugin.sh driver_plugin_measure), so it is checked as any launch."""
    return MC.mismatches(CONTRACT, record.get("time_aggregation")) if isinstance(record, dict) else None


# run.json graded_by of a plugin run (scripts/run_alpasim.sh): the driver container mounts AlpaSim's src/ and the
# run's logs, so the plugin grades its own run.
PLUGIN_GRADED = "plugin"
GRADED_NOTE = "plugin code ran next to the metrics of these drivers' launches and could change them"
# BUILTIN_PLUGINS of scripts/driver_plugin.py (a test compares them)
PLUGIN_DRIVERS = ("alpamayo2_edge", "alpamayo2_edge_1cam", "a2e_robotics_1cam")


def _plugin_graded(rec) -> bool:
    """Whether a launch record ran a plugin: graded_by plugin, the sha256 of a plugin wheel (driver_plugin_sha256, which
    every plugin run records: scripts/driver_plugin.sh) or an Alpamayo 2 Edge driver. fetch_record gives graded_by None
    for a run.json without the param, so the param alone does not tell a run without a plugin from a runner before the
    param (an approved baseline that a gate reuses, a Base stack that is not redeployed)."""
    if not isinstance(rec, dict):
        return False
    sha = rec.get("driver_plugin_sha256")
    return (
        rec.get("graded_by") == PLUGIN_GRADED
        or (isinstance(sha, str) and sha != "")
        or rec.get("driver") in PLUGIN_DRIVERS
    )


def graded_by(results: list[dict]) -> dict:
    """{driver: "plugin"} of each driver with a launch whose record ran a plugin (_plugin_graded: graded_by plugin, the
    sha256 of a plugin wheel or an Alpamayo 2 Edge driver), sorted by driver. One such launch marks its driver; a
    driver without one is not listed."""
    got = {r["driver"] for r in results if isinstance(r.get("driver"), str) and _plugin_graded(r.get("record"))}
    return {d: PLUGIN_GRADED for d in sorted(got)}


def graded_text(graded) -> str:
    """The plugin-graded drivers of a graded_by mapping for people ('none' without one)."""
    g = graded if isinstance(graded, dict) else {}
    return ", ".join(d for d, by in sorted(g.items()) if by == PLUGIN_GRADED) or "none"


def driver_identities(library: dict, results: list[dict]) -> list[dict]:
    """gates.json drivers: each AlpaGym-trained driver of the library with the identity of its weights, the list:
    digest of its run's driver/ prefix that its OK launches recorded (the version of that input in the run identity,
    scripts/lineage/run_manifest.py). identity is null unless they all recorded one and the same digest; identities
    counts the different digests. The digest stands in until an AlpaGym hand-off carries an identity pin."""
    out = []
    for label in dict.fromkeys(d for sc in library["scenarios"] for d in sc["drivers"]):
        drv, gym = driver_parts(label)
        if not gym:
            continue
        got = [
            r["record"].get("alpagym_driver")
            for r in results
            if r.get("driver") == label and r.get("status") == "OK" and isinstance(r.get("record"), dict)
        ]
        ids = sorted(
            {g["identity"] for g in got if isinstance(g, dict) and g.get("run_id") == gym and g.get("identity")}
        )
        out.append(
            {
                "driver": label,
                "config": drv,
                "alpagym_run": gym,
                "launches": len(got),
                "identity": ids[0] if len(ids) == 1 else None,
                "identities": len(ids),
            }
        )
    return out


def _mixed(library: dict, results: list[dict]) -> set[str]:
    """The trained drivers whose launches recorded more than one driver/ listing: one label, other weights."""
    return {d["driver"] for d in driver_identities(library, results) if d["identities"] > 1}


# wizard-config.yaml values that all launches of a group must share. They come from the driver's config and AlpaSim's
# defaults, not the batch, so no request checks them.
SAME_IN_GROUP = ("force_gt_duration_us", "skip_driver_during_force_gt", "min_traffic_duration_us")


def warm_up_s(ex) -> float | None:
    """The warm-up on the logged path of one launch in seconds (force_gt_duration_us of its wizard-config.yaml), or
    None when the config holds none (alpasim_batch.wizard_values: None where the path is absent)."""
    v = ex.get("force_gt_duration_us") if isinstance(ex, dict) else None
    return v / 1e6 if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _group(sc: dict, drv: str, results: list[dict], mixed: set[str] = frozenset()) -> dict:
    """One scenario x driver group. It is usable (errors is empty) only if all planned launches and rollouts are present,
    run.json matches the item, the AlpaSim config that ran (wizard-config.yaml) matches what was asked, the launches
    share its SAME_IN_GROUP values (warm_up_s: their warm-up on the logged path) and the launches' time aggregations
    match the metric contract. mixed: the trained drivers whose launches recorded different weights (_mixed).

    run.json and wizard-config.yaml are claims of the launch, so a mismatch can only make the group unusable.
    no_actors: every rollout had no other road user in its scored window (actors_seen False), so the needs_actors
    checks have no evidence; actors_unknown: no rollout recorded it. mark: DROPPED when
    rollouts are absent from rollouts[] (a rollout that fails or is rejected is not listed; a launch with status
    DROPPED lost all of them), else ERROR when the group is unusable, else OK.
    """
    rs = [r for r in results if r.get("scenario") == sc["id"] and r["driver"] == drv]
    errors: list[str] = []
    gym = driver_parts(drv)[1]
    if drv in mixed:
        errors.append(f"the launches of {drv} recorded different driver/ listings of alpagym run {gym}")
    if len(rs) < sc["repeats"]:
        errors.append(f"{sc['repeats'] - len(rs)} of {sc['repeats']} launch(es) missing")
    rows, no_map, dropped, counted, lengths, native, actors, same = [], False, 0, [], set(), None, [], []
    for r in rs:
        tag = f"launch {r['n']}"
        if r.get("status") == "DROPPED":
            dropped += sc["rollouts"]
            errors.append(
                f"{tag}: DROPPED {sc['rollouts']} of {sc['rollouts']} rollouts: rollouts[] of "
                "results-summary.json is empty (AlpaSim lists no rollout)"
            )
            continue
        if r.get("status") != "OK":
            errors.append(f"{tag} {r.get('status')}")
            continue
        pr, rec = r.get("per_rollout") or [], r.get("record")
        if any(x["error"] for x in pr):
            errors.append(f"{tag}: a rollout failed (metrics.error)")
        if len(pr) < sc["rollouts"]:
            dropped += sc["rollouts"] - len(pr)
            errors.append(
                f"{tag}: DROPPED {sc['rollouts'] - len(pr)} of {sc['rollouts']} rollouts: absent from "
                "rollouts[] of results-summary.json (AlpaSim lists no such rollout)"
            )
        native = native or r.get("native_length_s")
        count, good = alpasim_count(r.get("metrics")), sum(1 for x in pr if not x["error"])
        counted.append(count)
        if count is not None and count != good:
            errors.append(
                f"{tag}: metrics_results[0] counts {count} rollout(s) (n_rollouts x n_clips), rollouts[] has {good}"
            )
        errors += [f"{tag}: {m}" for m in contract_errors(rec) or []]
        if not isinstance(rec, dict):
            errors.append(f"{tag}: no readable run.json")
        else:
            # no ego: a runner without EGO support (closed loop)
            for k, got in (
                ("traffic", rec.get("traffic")),
                ("renderer", rec.get("renderer")),
                ("ego", rec.get("ego") or "closed"),
            ):
                if got != sc[k]:
                    errors.append(f"{tag}: run.json {k}={got}, the scenario's is {sc[k]}")
            if sc["consistency"] and not (
                str(rec.get("nre_frames")) == "0"
                and str(rec.get("recorded_frames") or "").isdigit()
                and int(rec["recorded_frames"]) > 0
            ):
                errors.append(
                    f"{tag}: run.json recorded_frames={rec.get('recorded_frames')} "
                    f"nre_frames={rec.get('nre_frames')}: the recorded pass must show logged frames only"
                )
            # OPENSCENARIO: the launch moved the scenario's tracks (a runner without it records none)
            if (rec.get("openscenario_tracks") or "") != sc["openscenario_tracks"]:
                errors.append(
                    f"{tag}: run.json openscenario_tracks={rec.get('openscenario_tracks')}, the scenario's "
                    f"is {sc['openscenario_tracks'] or None}"
                )
            if sc["own"] and sc["start_us"] and str(rec.get("start_offset_us")) != sc["start_us"]:
                errors.append(
                    f"{tag}: run.json start_offset_us={rec.get('start_offset_us')}, start_us is {sc['start_us']}"
                )
            if not sc["own"] and sc["start_us"] and str(rec.get("scene_start_us")) != sc["start_us"]:
                errors.append(
                    f"{tag}: run.json scene_start_us={rec.get('scene_start_us')}, start_us is {sc['start_us']}"
                )
            # a trained driver needs a complete driver/ listing of its AlpaGym run, a built-in one none
            got = rec.get("alpagym_driver")
            if gym and not (isinstance(got, dict) and got.get("run_id") == gym and got.get("identity")):
                errors.append(f"{tag}: run.json records no complete driver/ listing of alpagym run {gym}")
            elif not gym and got:
                errors.append(f"{tag}: run.json records AlpaGym weights, but {drv} is a built-in driver")
            # a Policy candidate: the runner's sha256 of each file that its candidate.json pins
            cand = candidate_of(drv)
            for env, param in CANDIDATE_PINS if cand else ():
                want = (r.get("plugin") or {}).get(env) or None
                if (rec.get(param) or None) != want:
                    errors.append(f"{tag}: run.json {param}={rec.get(param) or None}, candidate {cand} pins {want}")
            # the batch's launch choices (AlpaGym weights run in their label's driver config)
            for k, got, want in (
                ("driver", rec.get("driver"), driver_parts(drv)[0]),
                ("harmonizer", str(rec.get("harmonizer")), "1" if sc["harmonizer"] else "0"),
                ("wiz_extra", rec.get("wiz_extra") or "", r.get("wiz_extra") or ""),
                ("planner_delay_ms", str(rec.get("planner_delay_ms")), "0"),
            ):
                if got != want:
                    errors.append(f"{tag}: run.json {k}={got or None}, the launch asked for {want or None}")
            no_map = no_map or str(rec.get("scene_has_map")) == "0"
            bad, length = _executed_errors(tag, sc, r, rec)
            errors += bad
            if length:
                lengths.add(length)
            if isinstance(r.get("executed"), dict):
                same.append(r["executed"])
        rows += [(r, x["metrics"]) for x in pr if not x["error"]]
        actors += [x.get("actors_seen") for x in pr if not x["error"]]
    if len(lengths) > 1:
        errors.append(
            f"launches ran rollouts of different lengths ({', '.join(f'{x / 1e6:g} s' for x in sorted(lengths))})"
        )
    for key in SAME_IN_GROUP:
        seen = sorted({repr(ex.get(key)) for ex in same})
        if len(seen) > 1:
            errors.append(f"launches ran different {key} in wizard-config.yaml ({', '.join(seen)})")
    warm = {warm_up_s(ex) for ex in same}
    want = sc.get("length_s")
    if want is not None and lengths and lengths != {round(want * 1e6)}:
        errors.append(f"launches ran {', '.join(f'{x / 1e6:g} s' for x in sorted(lengths))}, length_s is {want:g} s")
    dur = [m["duration_frac_20s"] for _, m in rows if "duration_frac_20s" in m]
    return {
        "scenario": sc["id"],
        "driver": drv,
        "traffic": sc["traffic"],
        "renderer": sc["renderer"],
        "n": len(rows),
        "requested": sc["repeats"] * sc["rollouts"],
        "dropped": dropped,
        "alpasim_count": sum(counted) if counted and None not in counted else None,
        "mark": "DROPPED" if dropped else "ERROR" if errors else "OK",
        "duration_frac_20s": _mean(dur),
        "truncated": sum(1 for _, m in rows if MC.scoring_cut(m)),
        "length_s": (next(iter(lengths)) / 1e6) if len(lengths) == 1 else None,
        "native_length_s": native,
        # None: no warm-up in wizard-config.yaml, or not one value
        "warm_up_s": next(iter(warm)) if len(warm) == 1 else None,
        "errors": errors,
        "no_map": no_map,
        "rows": rows,
        "no_actors": bool(actors) and all(a is False for a in actors),
        "actors_unknown": bool(actors) and all(a is None for a in actors),
    }


def _unusable(metric: str, g: dict) -> tuple[str, str] | None:
    """(status, reason). Partial evidence never passes. None for a usable group."""
    if g["errors"]:
        return "ERROR", "; ".join(g["errors"])
    if metric in MAP_METRICS and g["no_map"]:
        return "NO_MAP", "the scene has no map (run.json scene_has_map=0): add one with map:"
    if metric in ACTOR_METRICS and g["no_actors"]:
        return "NO_ACTORS", NO_ACTORS_REASON
    if not g["rows"] or any(metric not in m for _, m in g["rows"]):
        return "MISSING", f"{metric} is absent from {'some' if g['rows'] else 'all'} rollouts"
    return None


# The state of a check or relative-gate metric with an unusable group: the first of these that applies
UNUSABLE = ("ERROR", "NO_MAP", "NO_ACTORS", "MISSING")


def _beyond(v: float, limit: dict) -> bool:
    return v > limit["max"] if "max" in limit else v < limit["min"]


def _checks(gate: dict, groups: dict) -> list[dict]:
    metric, base = gate["metric"], {k: gate[k] for k in ("metric", "stat", "mark", "requirement", "limit")}
    if gate["stat"] == "mean":
        out = []
        for key in gate["covers"]:
            g = groups[key]
            c = {
                "scenario": g["scenario"],
                "driver": g["driver"],
                "traffic": g["traffic"],
                "renderer": g["renderer"],
                **base,
                "value": None,
                "n": g["n"],
                "requested": g["requested"],
                "duration_frac_20s": g["duration_frac_20s"],
                "truncated": g["truncated"],
                "length_s": g["length_s"],
                "native_length_s": g["native_length_s"],
                "review": [],
            }
            bad = None if gate["mark"] == "not_evaluated" else _unusable(metric, g)
            if gate["mark"] == "not_evaluated":
                c["status"] = "NOT_EVALUATED"
            elif bad:
                c["status"], c["reason"] = bad
            else:
                c["value"] = _mean([m[metric] for _, m in g["rows"]])
                c["status"] = "FAIL" if _beyond(c["value"], gate["limit"]) else "PASS"
                if metric in ACTOR_METRICS and g["actors_unknown"]:
                    c["note"] = ACTORS_UNKNOWN
                c["review"] = sorted(
                    {r["s3"] + "videos/" for r, m in g["rows"] if _beyond(m[metric], gate["limit"]) and r.get("s3")}
                )
            out.append(c)
        return out
    # upper95: each covered scenario is one trial, and any rollout above 0 is an event
    parts: dict[tuple, list[dict]] = {}
    for key in gate["covers"]:
        g = groups[key]
        parts.setdefault((g["driver"], g["traffic"], g["renderer"]), []).append(g)
    out = []
    for (drv, trf, ren), gs in sorted(parts.items()):
        c = {
            "scenarios": [g["scenario"] for g in gs],
            "driver": drv,
            "traffic": trf,
            "renderer": ren,
            **base,
            "label": UPPER95_LABEL,
            "value": None,
            "k": None,
            "n": len(gs),
            "length_s": sorted({g["length_s"] for g in gs if g["length_s"] is not None}),
        }
        bad = [b for b in (_unusable(metric, g) for g in gs) if b]
        if gate["mark"] == "not_evaluated":
            c["status"] = "NOT_EVALUATED"
        elif bad:
            c["status"] = next(s for s in UNUSABLE if any(b[0] == s for b in bad))
            c["reason"] = "; ".join(sorted({b[1] for b in bad}))
        else:
            c["k"] = sum(1 for g in gs if any(m[metric] > 0 for _, m in g["rows"]))
            c["value"] = upper95(c["k"], c["n"])
            c["status"] = "FAIL" if _beyond(c["value"], gate["limit"]) else "PASS"
            if metric in ACTOR_METRICS and all(g["actors_unknown"] for g in gs):
                c["note"] = ACTORS_UNKNOWN
        out.append(c)
    return out


def evaluate(library: dict, results: list[dict]) -> dict:
    """gates.json: the rollout count (expected = scenarios x drivers x repeats x rollouts, seen, dropped), the metric
    contract check, groups, checks, requirements, ODD coverage, the weights of each AlpaGym-trained driver
    (driver_identities), the plugin-graded drivers (graded_by) and the evidence profile of each scenario (evidence).

    Only checks with mark: required count for the requirements and for pass/fail. A metric contract mismatch makes
    the groups of that launch unusable, so their checks are ERROR. graded_by changes no state: it says whose code could
    change the metrics that a check reads.
    """
    scenarios = [sc for sc in library["scenarios"] if not sc["consistency"]]  # closed loop only (D2)
    mixed = _mixed(library, results)
    groups = {(sc["id"], d): _group(sc, d, results, mixed) for sc in scenarios for d in sc["drivers"]}
    checks = [c for gate in library["gates"] for c in _checks(gate, groups)]
    required = [c for c in checks if c["mark"] == "required"]
    lists = {sc["id"]: sc["requirements"] for sc in scenarios}
    reqs = []
    for q in sorted({q for sc in scenarios for q in sc["requirements"]}):
        mine = [
            c
            for c in required
            if (c["stat"] == "mean" and q in lists[c["scenario"]]) or (c["stat"] == "upper95" and c["requirement"] == q)
        ]
        status = "NO_EVIDENCE" if not mine else "PASS" if all(c["status"] == "PASS" for c in mine) else "FAIL"
        reqs.append(
            {
                "id": q,
                "status": status,
                "checks": len(mine),
                "scenarios": [sc["id"] for sc in scenarios if q in sc["requirements"]],
            }
        )
    if not required:
        status = "NO_EVIDENCE"
    elif all(c["status"] == "PASS" for c in required) and all(q["status"] == "PASS" for q in reqs):
        status = "PASS"
    else:
        status = "FAIL"
    split = library.get("split")
    # checked: the launch's run.json records its time aggregations
    found = [
        contract_errors(r.get("record"))
        for r in results
        if r.get("status") == "OK" and any(r.get("scenario") == sc["id"] for sc in scenarios)
    ]
    # each scenario's row drive (IDs only), which split_drives matched before the launches
    drives = {sc["id"]: [split["drives"][scene_key(sc["scene"])]] for sc in library["scenarios"]} if split else None
    return {
        "library": {"name": library["name"], "version": library["version"], "sha256": library["sha256"]},
        "status": status,
        "split": (
            {**{k: split[k] for k in ("file", "sha256", "set", "seal")}, "drives": drives}
            if split
            else {"checked": False}
        ),
        "note": EVENT_NOTE,
        "rollouts": {
            k: sum(g[f] for g in groups.values())
            for k, f in (("expected", "requested"), ("seen", "n"), ("dropped", "dropped"))
        },
        "contract": {
            "version": CONTRACT["version"],
            "checked": sum(f is not None for f in found),
            "unchecked": sum(f is None for f in found),
            "mismatches": sorted({m for f in found if f for m in f}),
        },
        "groups": [
            {k: v for k, v in g.items() if k not in ("rows", "no_map", "actors_unknown")} for g in groups.values()
        ],
        "checks": checks,
        "requirements": reqs,
        "coverage": coverage(scenarios, checks),
        "drivers": driver_identities(library, results),
        "graded_by": graded_by(results),
        "scene_set": scene_set(library, results),
        "evidence": evidence(library, results),
    }


# --- Evidence profile of a scenario: one library per profile keeps NO_ACTORS and NO_MAP from blocking a relative gate
def profile_key(scene: str) -> str:
    """scene_key, so that nurec:<id>, nurec:<id>:repackaged and a URI in that NuRec run's folder are one scene; the
    scene's own text when scene_key does not take it."""
    try:
        return scene_key(scene)
    except ValueError:
        return scene


def scene_source(scene: str) -> str:
    """nurec (a NuRec run of this pipeline, by nurec:<id> or by a URI in its run folder), usdz (another of the
    operator's USDZ files, by its URI) or nvidia (a scene ID of AlpaSim's catalogue)."""
    return "nurec" if profile_key(scene).startswith("nurec:") else "usdz" if scene.startswith("s3://") else "nvidia"


def _agreed(values) -> str | None:
    """The one text value that the launches recorded, else None (none, or two values)."""
    got = {v for v in values if isinstance(v, str) and v}
    return next(iter(got)) if len(got) == 1 else None


def evidence(library: dict, results: list[dict]) -> dict:
    """gates.json evidence: per closed-loop scenario ID, what its OK launches had (run.json is a claim of the launch:
    these are information, the gates decide).

    map: False when a launch recorded scene_has_map=0, True when one recorded 1 or the scene is an NVIDIA scene (it
    carries its map), else None; actors: True when a rollout had another road user in its scored window (actors_seen),
    False when none of its rollouts had one, else None (not recorded); ground and cameras: the params of the launches of
    a NuRec scene of this pipeline when they agree; recon_quality: the quality state of the reconstruction, None
    (the batch does not read the NuRec run's recon_quality, which its run.json records);
    replay_offroad: whether the logged ego leaves the road in a consistency scenario on the same scene by scene_key
    (its log_offroad above 0: the map or the reconstruction is wrong), None without one or without a map; source:
    scene_source."""
    replay = consistency(library, results) if any(sc["consistency"] for sc in library["scenarios"]) else []
    out = {}
    for sc in (s for s in library["scenarios"] if not s["consistency"]):
        rs = [r for r in results if r.get("scenario") == sc["id"] and r.get("status") == "OK"]
        recs = [r["record"] for r in rs if isinstance(r.get("record"), dict)]
        maps = {str(rec.get("scene_has_map")) for rec in recs}
        seen = [x.get("actors_seen") for r in rs for x in r.get("per_rollout") or [] if not x.get("error")]
        off = [
            row["log_offroad"]
            for row in replay
            if profile_key(row["scene"]) == profile_key(sc["scene"]) and row["log_offroad"] is not None
        ]
        out[sc["id"]] = {
            "map": False if "0" in maps else True if "1" in maps or not sc["own"] else None,
            "actors": True if True in seen else False if seen and all(a is False for a in seen) else None,
            "ground": _agreed(rec.get("ground") for rec in recs),
            "cameras": _agreed(rec.get("cameras") for rec in recs),
            "recon_quality": None,
            "replay_offroad": any(v > 0 for v in off) if off else None,
            "source": scene_source(sc["scene"]),
        }
    return out


# The plan's profile comes from the library file and the NuRec run.json (scene_tracks of run_nurec.sh); the rest
# shows at run time. An NVIDIA scene carries its map.
def plan_profile(sc: dict, tracks: dict | None = None) -> tuple[str, str]:
    """(map words, road-user words) of a scenario. tracks: NuRec run ID -> its scene_tracks (None: not recorded); None
    when the plan read no run.json."""
    if not sc["own"]:
        return "map", "actors at run time"
    key = profile_key(sc["scene"])  # a URI in a NuRec run's folder is that NuRec scene
    nurec = key.startswith("nurec:")
    where = "map" if sc.get("map") else "no map" if nurec else "map at run time"
    if not nurec:
        return where, "tracks at run time"
    if tracks is None:
        return where, "tracks not read"
    n = tracks.get(key.removeprefix("nurec:"))
    return where, "tracks not recorded" if n is None else "0 tracks" if n == 0 else "tracks"


def evidence_line(library: dict, tracks: dict | None = None) -> str | None:
    """The plan's line of the closed-loop scenarios' profiles (plan_profile), with the states that the scenarios
    without a map or tracks will give, and the advice to split a library that mixes them."""
    by: dict[tuple, int] = {}
    for sc in (s for s in library["scenarios"] if not s["consistency"]):
        p = plan_profile(sc, tracks)
        by[p] = by.get(p, 0) + 1
    if not by:
        return None
    parts = []
    for (where, actors), n in by.items():
        states = [
            w
            for w, bad in (
                ("map gates will be NO_MAP", where == "no map"),
                ("collision and obstacle gates will be NO_ACTORS", actors == "0 tracks"),
            )
            if bad
        ]
        note = (
            (" and ".join(states) + " there" + (": put them in a library of their own" if len(by) > 1 else ""))
            if states
            else ""
        )
        parts.append(f"{n} scenario(s): {where}, {actors}" + (f" ({note})" if note else ""))
    return "  evidence: " + "; ".join(parts)


def scene_set(library: dict, results: list[dict]) -> dict:
    """The content identity of a batch's scenes: per scenario its scene and the sha256 of the bytes that it ran. That is
    the pin of its sha256: (the runner stops on other bytes), else the one sha256 that all its launches recorded
    (run.json, alpasim_batch.fetch_record scene_sha256). sha256 = the sha256 of the sorted scenario<TAB>scene<TAB>sha256
    lines, None while the bytes of a scenario are not known (no launch record, launches on two files, or a record that
    differs from the pin). unpinned = the scenarios without sha256:. With no results, a library whose scenarios are all
    pinned has its scene set already."""
    rows = []
    for sc in library["scenarios"]:
        got = {
            r["record"].get("scene_sha256")
            for r in results
            if r.get("scenario") == sc["id"] and isinstance(r.get("record"), dict) and r["record"].get("scene_sha256")
        }
        pin = sc.get("sha256") or None
        sha = pin or (next(iter(got)) if len(got) == 1 else None)
        if got - {sha}:
            sha = None
        rows.append({"scenario": sc["id"], "scene": sc["scene"], "sha256": sha, "pinned": bool(pin)})
    lines = sorted(f"{r['scenario']}\t{r['scene']}\t{r['sha256']}" for r in rows)
    known = bool(rows) and all(r["sha256"] for r in rows)
    return {
        "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest() if known else None,
        "scenes": rows,
        "unpinned": [r["scenario"] for r in rows if not r["pinned"]],
    }


def expected_rollouts(library: dict) -> int:
    """scenarios x drivers x repeats x rollouts of the closed-loop scenarios: the rollouts that the gates expect."""
    return sum(
        len(sc["drivers"]) * sc["repeats"] * sc["rollouts"] for sc in library["scenarios"] if not sc["consistency"]
    )


def coverage(scenarios: list[dict], checks: list[dict]) -> list[dict]:
    """Per ODD key x value (except unknown): the number of scenarios, and k/n per driver.

    n = the scenarios with a required mean check; k = those of them with a check that is not PASS. A value with
    0 scenarios is a gap in the coverage.
    """
    single, multi = odd_vocabulary()
    drivers = list(dict.fromkeys(d for sc in scenarios for d in sc["drivers"]))
    by: dict[tuple, list[str]] = {}
    for c in checks:
        if c["mark"] == "required" and c["stat"] == "mean":
            by.setdefault((c["scenario"], c["driver"]), []).append(c["status"])
    out = []
    for key, values in [*single.items(), *multi.items()]:
        for v in values:
            if v == "unknown":
                continue
            tagged = [sc["id"] for sc in scenarios if f"{key}={v}" in sc["odd"]]
            per = {}
            for d in drivers:
                seen = [by[(s, d)] for s in tagged if (s, d) in by]
                per[d] = {"k": sum(1 for st in seen if any(x != "PASS" for x in st)), "n": len(seen)}
            out.append({"key": key, "value": v, "scenarios": len(tagged), "drivers": per})
    return out


# --- Relative gate against a baseline batch (D7) -------------------------------------------------------------
PAIR_NOTE = (
    "A pair is one rollout of the same scenario, driver, repeat and rollout index in both batches. The pinned "
    "AlpaSim draws each rollout's session seed at random, and the index is the rollout's place in "
    "results-summary.json: the two batches are independent draws, so a flip can be sampling noise, and "
    "new_events with max_drop 0 can fail for an unchanged driver when a scenario has events at all. "
    "mean_delta is signed by the metric's direction (positive = the candidate is better). The intervals are "
    "over this library's scenarios, not over a population of scenes, and they pool the rollouts: a metric "
    f"over fewer than {P.MIN_SCENARIOS} scenarios (an event rate also over fewer than {P.MIN_RATE_N} pairs) "
    "is indicative, because the rollouts of one scene are not independent (its state does not change). "
    "McNemar's p is supporting evidence only. "
    "Both sides should run on one instance type: AlpaSim's GPU-side image preprocessing can change "
    "trajectories across GPU types."
)


def _rollouts(results: list[dict], sid: str, drv: str) -> dict:
    """(repeat, rollout index) -> the per-rollout metrics of the OK launches of one scenario x driver. The index is the
    place in rollouts[] of results-summary.json (AlpaSim sorts it by a time-based rollout UUID), not a seed."""
    return {
        (r["repeat"], i): x["metrics"]
        for r in results
        if r.get("scenario") == sid and r.get("driver") == drv and r.get("status") == "OK"
        for i, x in enumerate(r.get("per_rollout") or [])
    }


def instance_types(results: list[dict]) -> list[str]:
    """The instance types that the OK launches recorded (run.json compute.instance_type), sorted."""
    return sorted(
        {
            str(r["record"]["instance_type"])
            for r in results
            if r.get("status") == "OK" and isinstance(r.get("record"), dict) and r["record"].get("instance_type")
        }
    )


def warm_ups(results: list[dict], scenarios: set[str]) -> list[float]:
    """The warm-ups on the logged path (seconds, warm_up_s) that the OK launches of these scenarios ran, sorted."""
    return sorted(
        {
            w
            for r in results
            if r.get("status") == "OK"
            and r.get("scenario") in scenarios
            and (w := warm_up_s(r.get("executed"))) is not None
        }
    )


def warm_up_missing(results: list[dict], scenarios: set[str]) -> bool:
    """Whether an OK launch of these scenarios read a wizard-config.yaml without a warm-up on the logged path: its
    executed values (alpasim_batch.EXECUTED_KEYS) have no force_gt_duration_us, for example because a newer AlpaSim
    moved or renamed it. A launch without a readable wizard-config.yaml (executed null) is not counted: its group is
    ERROR (_executed_errors)."""
    return any(
        r.get("status") == "OK"
        and r.get("scenario") in scenarios
        and isinstance(r.get("executed"), dict)
        and warm_up_s(r["executed"]) is None
        for r in results
    )


def relative(library: dict, baseline: list[dict], candidate: list[dict], ids: dict) -> dict:
    """gate.json: the library's gate_policy on the pairs of a baseline batch and this batch (design D7). baseline and
    candidate are the results of runs.json; ids names the two batches ({"baseline": {...}, "candidate": {...}}).

    The pairs come only from groups that are usable on both sides (the rules of the absolute gates: no launch or
    rollout missing or failed, run.json and the metric contract match, the scene has a map for a map metric, every
    rollout has the metric, and for a needs_actors metric not every rollout is without another road user). Otherwise
    the metric is ERROR, NO_MAP, NO_ACTORS or MISSING, and it blocks GO.

    instance_types and warm_up name what each side ran and flag a difference, without a change of the verdict: a
    simulator candidate can change the warm-up on purpose, so it is not part of pairs.IDENTITY. warm_up.missing names
    the sides with a launch whose wizard-config.yaml has no warm-up (warm_up_missing): the record cannot say what ran.
    graded_by names each side's plugin-graded drivers (graded_by()), also without a change of the verdict."""
    policy = library["policy"]
    scenarios = [sc for sc in library["scenarios"] if not sc["consistency"]]  # closed loop only (D2)
    odd = {sc["id"]: sc["odd"] for sc in scenarios}
    sides = {"baseline": baseline, "candidate": candidate}
    keys = [(sc["id"], d) for sc in scenarios for d in sc["drivers"]]
    # a trained driver pairs only when both batches' launches recorded the same weights
    mixed = _mixed(library, [*baseline, *candidate])
    groups = {
        s: {(sc["id"], d): _group(sc, d, rs, mixed) for sc in scenarios for d in sc["drivers"]}
        for s, rs in sides.items()
    }
    metrics = []
    for name, rule in policy["metrics"].items():
        bad = [
            (u[0], f"{s} {sid}/{drv}: {u[1]}")
            for sid, drv in keys
            for s in sides
            if (u := _unusable(name, groups[s][(sid, drv)]))
        ]
        if bad:
            state = next(w for w in UNUSABLE if any(b[0] == w for b in bad))
            metrics.append(
                {
                    "metric": name,
                    **rule,
                    "pairs": 0,
                    "state": state,
                    "value": None,
                    "reason": "; ".join(b[1] for b in bad),
                }
            )
            continue
        pairs = []
        for sid, drv in keys:
            b, c = (_rollouts(sides[s], sid, drv) for s in sides)
            pairs += [
                {"scenario": sid, "driver": drv, "repeat": k[0], "rollout": k[1], "b": b[k][name], "c": c[k][name]}
                for k in sorted(b.keys() & c.keys())
            ]
        metrics.append(P.evaluate(name, rule, pairs, odd))
    types = {s: instance_types(rs) for s, rs in sides.items()}
    warm = {s: warm_ups(rs, set(odd)) for s, rs in sides.items()}
    split = library.get("split")
    return {
        "policy": {"version": policy["version"]},
        "library": {k: library[k] for k in ("name", "version", "sha256")},
        "split": {k: split[k] for k in ("sha256", "set", "seal")} if split else {"checked": False},
        "contract": CONTRACT["version"],
        **ids,
        "min_pairs": P.MIN_PAIRS,
        "min_scenarios": P.MIN_SCENARIOS,
        "verdict": P.verdict(metrics),
        "instance_types": {
            **types,
            "same": (types["baseline"] == types["candidate"]) if types["baseline"] and types["candidate"] else None,
        },
        "warm_up": {
            **warm,
            "same": (warm["baseline"] == warm["candidate"]) if warm["baseline"] and warm["candidate"] else None,
            "missing": [s for s, rs in sides.items() if warm_up_missing(rs, set(odd))],
        },
        "graded_by": {s: graded_by(rs) for s, rs in sides.items()},
        "note": PAIR_NOTE,
        "metrics": metrics,
    }


def _flips(m: dict) -> tuple[int, int]:
    f = m.get("flips") or {}
    return len(f.get("pass_to_fail") or []), len(f.get("fail_to_pass") or [])


def scenarios_text(m: dict) -> str:
    """'6 scenarios, indicative' of a relative gate's metric (pairs.evaluate: its scenarios; indicative under
    MIN_SCENARIOS of them or, for an event rate, under MIN_RATE_N pairs); '' for a metric without pairs or a gate.json
    without scenarios."""
    n = m.get("scenarios")
    if not isinstance(n, int) or isinstance(n, bool) or not m.get("pairs"):
        return ""
    return f"{n} scenario{'' if n == 1 else 's'}" + (", indicative" if m.get("indicative") else "")


def _types_line(gate: dict) -> str:
    t = gate["instance_types"]
    return (
        f"Instance types: baseline {', '.join(t['baseline']) or 'not recorded'}, candidate "
        f"{', '.join(t['candidate']) or 'not recorded'}"
        + (
            ": they differ, so a delta can come from the GPU type (run both on one type)."
            if t["same"] is False
            else "."
        )
    )


def seconds_text(xs) -> str:
    """'1.7 s' or '1.7 s, 3 s' of warm-ups in seconds; 'not recorded' for none."""
    return ", ".join(f"{x:g} s" for x in xs) or "not recorded"


def graded_line(gate: dict) -> str:
    """The plugin-graded drivers of each side of a relative gate.json for people ('' when neither side has one, or a
    gate.json without graded_by)."""
    g = gate.get("graded_by") if isinstance(gate.get("graded_by"), dict) else {}
    sides = {s: graded_text(g.get(s)) for s in ("baseline", "candidate")}
    if set(sides.values()) == {"none"}:
        return ""
    return f"Graded by plugin: baseline {sides['baseline']}, candidate {sides['candidate']}: {GRADED_NOTE}."


def warm_up_warns(w: dict) -> bool:
    """Whether the warm_up of a relative gate.json is a WARNING: the sides ran different warm-ups, or a side has a
    launch whose wizard-config.yaml has none (missing). A side without an OK launch with a readable wizard-config.yaml
    has no warm-up (not recorded) and is not one: its groups are ERROR."""
    return w.get("same") is False or bool(w.get("missing"))


def warm_up_line(w: dict) -> str:
    """The warm_up of a relative gate.json for people (gate.md, the WARNING lines of the batch and of a harness gate)."""
    missing = [s for s in ("baseline", "candidate") if s in (w.get("missing") or ())]

    def side(s: str) -> str:
        if s not in missing:
            return seconds_text(w[s])
        return (seconds_text(w[s]) + " and " if w[s] else "") + "unknown"

    return f"Warm-up on the logged path: baseline {side('baseline')}, candidate {side('candidate')}" + (
        ": they differ, so a delta can come from the warm-up (it sets the first scored step)."
        if w["same"] is False
        else f": a wizard-config.yaml of the {' and the '.join(missing)} has no force_gt_duration_us, so the record "
        "does not say which warm-up ran (a delta can come from it)."
        if missing
        else "."
    )


def gate_markdown(gate: dict) -> str:
    """gate.md: gate.json for people (with values: it stays in the batch's folder and the local build/)."""
    lib, b, c = gate["library"], gate["baseline"], gate["candidate"]
    split = gate["split"]
    head = [
        f"# Relative gate: {lib['name']}@{lib['version']} {gate['verdict']}\n",
        f"gate_policy v{gate['policy']['version']}; baseline batch {b.get('run_id') or 'not recorded'} "
        f"({b.get('source')}), candidate batch {c.get('run_id') or 'not recorded'}; library sha256 {lib['sha256']}"
        + (
            f" (both batches ran sha256 {lib['ran_sha256']})"
            if lib.get("ran_sha256") not in (None, lib["sha256"])
            else ""
        )
        + f"; metric contract v{gate['contract']}; "
        + (f"split {split['sha256']}, set {split['set']}, seal {split['seal']}" if split.get("sha256") else "no split")
        + f". A metric needs {gate['min_pairs']} pairs or more; under "
        + f"{gate.get('min_scenarios', P.MIN_SCENARIOS)} scenarios (an event rate also under {P.MIN_RATE_N} pairs) "
        + "it is indicative.\n",
        _types_line(gate) + "\n",
        warm_up_line(gate["warm_up"]) + "\n",
        *([graded_line(gate) + "\n"] if graded_line(gate) else []),
        gate["note"] + "\n",
    ]
    rows = []
    for m in gate["metrics"]:
        d, pf_fp = m.get("delta") or {}, _flips(m) if "flips" in m else ("", "")
        rows.append(
            [
                m["metric"],
                m["tier"],
                m["stat"],
                _fmt(m["max_drop"]),
                str(m["pairs"]),
                scenarios_text(m),
                _fmt(m.get("value")),
                _fmt(d.get("mean")),
                f"{_fmt(d.get('lower95'))} .. {_fmt(d.get('upper95'))}" if d else "",
                _fmt(m.get("new_events")),
                _fmt(pf_fp[0]),
                _fmt(pf_fp[1]),
                _fmt(m.get("mcnemar_p")),
                m["state"],
                m.get("reason") or "",
            ]
        )
    out = head + [
        "## Metrics\n",
        md_table(
            [
                "metric",
                "tier",
                "stat",
                "max_drop",
                "pairs",
                "scenarios",
                "value",
                "mean delta",
                "95 % CI",
                "new events",
                "pass->fail",
                "fail->pass",
                "McNemar p",
                "state",
                "reason",
            ],
            rows,
        ),
    ]
    flips = [
        [
            m["metric"],
            word.replace("_to_", "->"),
            f["scenario"],
            f["driver"],
            str(f["repeat"]),
            str(f["rollout"]),
            ", ".join(f["odd"]),
        ]
        for m in gate["metrics"]
        for word in ("pass_to_fail", "fail_to_pass")
        for f in (m.get("flips") or {}).get(word) or []
    ]
    odd = [
        [m["metric"], tag, str(n["pass_to_fail"]), str(n["fail_to_pass"])]
        for m in gate["metrics"]
        for tag, n in (m.get("by_odd") or {}).items()
    ]
    out += [
        "## Flips of event metrics\n",
        md_table(["metric", "flip", "scenario", "driver", "repeat", "rollout", "odd"], flips) if flips else "none\n",
        "## Flips by ODD tag\n",
        md_table(["metric", "odd", "pass->fail", "fail->pass"], odd) if odd else "none\n",
    ]
    return "\n".join(out)


def gate_lines(gate: dict) -> list[str]:
    """What the batch prints of gate.json: states, pair and flip counts and IDs, no metric value (the values are in
    gate.json and gate.md, which stay in the batch's folder: results on PhysicalAI-AV scenes are confidential)."""
    b = gate["baseline"]
    out = [
        f"relative gate (gate_policy v{gate['policy']['version']}) against baseline batch "
        f"{b.get('run_id') or b.get('source')}: {gate['verdict']} (exit {P.EXIT[gate['verdict']]}; the values are "
        "in gate.json and gate.md)"
    ]
    for m in gate["metrics"]:
        counts = f"{m['pairs']} pairs"
        if "flips" in m:
            pf, fp = _flips(m)
            counts += f", {m['new_events']} new event group(s), flips {pf} pass->fail / {fp} fail->pass"
        if scenarios_text(m):
            counts += f"; {scenarios_text(m)}"
        reason = f": {m['reason']}" if m["state"] != "PASS" and m.get("reason") else ""
        out.append(f"  {m['metric']} {m['stat']} ({m['tier']}): {m['state']} ({counts}){reason}")
    if gate["instance_types"]["same"] is False:
        out.append("WARNING: " + _types_line(gate))
    if warm_up_warns(gate["warm_up"]):
        out.append("WARNING: " + warm_up_line(gate["warm_up"]))
    if graded_line(gate):
        out.append(graded_line(gate))
    return out


# --- Log-to-sim consistency (D3) -----------------------------------------------------------------------------
CONSISTENCY_COLUMNS = (
    "scenario",
    "scene",
    "driver",
    "start_us",
    "harmonizer",
    "horizon_s",
    "n_nurec",
    "n_real",
    "ade_nurec",
    "ade_real",
    "gap",
    "noise",
    "resolved",
    "open_loop_collision_nurec",
    "open_loop_collision_real",
    "plan_deviation_nurec",
    "plan_deviation_real",
    "log_collision_at_fault",
    "log_offroad",
    "status",
    "reason",
)
# AlpaSim's minADE scorer: min_ade@<a value of eval.scorers.min_ade.time_deltas>s(gt), as MinADEScorerTarget writes it
ADE_RE = re.compile(r"min_ade@(?P<h>[0-9]+(\.[0-9]+)?)s\(gt\)")
CONSISTENCY_NOTE = (
    "Log-to-sim consistency is reported, never gated: gap = mean min_ade on NuRec frames minus on the "
    "logged frames along the logged path (m; positive = worse on NuRec frames), over the per-rollout "
    "values of both passes; resolved when |gap| > 2 se (sample sd, both sides with two rollouts or "
    "more). NuRec was trained on these frames, so the gap is a lower bound for this scene, driver and "
    "renderer: re-measure after a change of reconstruction, renderer image or driver. log_* are the "
    "analyzers' flags on the human drive (log_offroad needs a map)."
)


def _consistency_errors(sc: dict, rs: list[dict]) -> list[str]:
    """Gaps in the NuRec pass (nurec/aggregate/ of the same launch): failed or missing rollouts."""
    errors = []
    for r in rs:
        pn = r.get("per_rollout_nurec") or []
        if any(x["error"] for x in pn):
            errors.append(f"launch {r['n']}: a NuRec-pass rollout failed (metrics.error)")
        if len(pn) < sc["rollouts"]:
            errors.append(
                f"launch {r['n']}: {len(pn)} of {sc['rollouts']} rollouts in nurec/aggregate/results-summary.json"
            )
    return errors


def consistency(library: dict, results: list[dict]) -> list[dict]:
    """consistency.csv: one row per consistency: true scenario x driver x horizon (min_ade@<h>s(gt)).

    Each row has the means on NuRec frames and on logged frames, their gap, the noise (2 se) and whether the gap is
    resolved. It also has the secondary metrics of both passes and the analyzers' flags on the logged drive (log_*).
    Partial evidence is ERROR: the same rules as gates, plus clear evidence of the NuRec pass and the recorded pass.
    """
    out = []
    for sc in (s for s in library["scenarios"] if s["consistency"]):
        for drv in sc["drivers"]:
            g = _group(sc, drv, results)
            rs = [
                r for r in results if r.get("scenario") == sc["id"] and r["driver"] == drv and r.get("status") == "OK"
            ]
            nurec = [x["metrics"] for r in rs for x in r.get("per_rollout_nurec") or [] if not x["error"]]
            real = [m for _, m in g["rows"]]
            row = {c: None for c in CONSISTENCY_COLUMNS}
            row.update(
                scenario=sc["id"],
                scene=sc["scene"],
                driver=drv,
                start_us=sc["start_us"],
                harmonizer=int(sc["harmonizer"]),
                reason="",
            )
            errors = g["errors"] + _consistency_errors(sc, rs)
            if errors:
                out.append({**row, "status": "ERROR", "reason": "; ".join(errors)})
                continue
            side = {
                f"{k}_{s}": _mean([m[k] for m in rows if k in m])
                for k in ("open_loop_collision", "plan_deviation")
                for s, rows in (("nurec", nurec), ("real", real))
            }
            side["log_collision_at_fault"] = _mean([m["collision_at_fault"] for m in real if "collision_at_fault" in m])
            side["log_offroad"] = None if g["no_map"] else _mean([m["offroad"] for m in real if "offroad" in m])
            names = sorted(
                {k for m in nurec + real for k in m if ADE_RE.fullmatch(k)},
                key=lambda k: float(ADE_RE.fullmatch(k)["h"]),
            )
            if not names:
                out.append({**row, **side, "status": "MISSING", "reason": "no min_ade@<h>s(gt) metric in either pass"})
                continue
            for name in names:
                a, b = [m[name] for m in nurec if name in m], [m[name] for m in real if name in m]
                gap = _mean(a) - _mean(b) if a and b else None
                noise = (
                    2 * math.sqrt(_sd(a) ** 2 / len(a) + _sd(b) ** 2 / len(b)) if len(a) >= 2 and len(b) >= 2 else None
                )
                out.append(
                    {
                        **row,
                        **side,
                        "horizon_s": float(ADE_RE.fullmatch(name)["h"]),
                        "n_nurec": len(a),
                        "n_real": len(b),
                        "ade_nurec": _mean(a),
                        "ade_real": _mean(b),
                        "gap": gap,
                        "noise": noise,
                        "resolved": gap is not None and noise is not None and abs(gap) > noise,
                        "status": "OK" if a and b else "MISSING",
                        "reason": "" if a and b else f"{name} absent from the {'NuRec' if not a else 'recorded'} pass",
                    }
                )
    return out


def consistency_markdown(rows: list[dict]) -> str:
    cols = [c for c in CONSISTENCY_COLUMNS if c not in ("scene", "harmonizer", "start_us")]
    return (
        "\n## Log-to-sim consistency (reported, never gated)\n\n"
        + CONSISTENCY_NOTE
        + "\n\n"
        + (md_table(cols, [[_fmt(r[c]) for c in cols] for r in rows]) if rows else "none\n")
    )


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return " ".join(f"{k} {_fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return " ".join(map(str, v))
    return str(v)


def _length_cell(c: dict) -> str:
    """The rollout length of a check: '20 s', '20 s (native 50 s)' when length_s changed it, '' when unknown."""
    got = c.get("length_s")
    if isinstance(got, list):  # upper95: the lengths of its pooled scenarios
        return ", ".join(f"{x:g} s" for x in got)
    if got is None:
        return ""
    native = c.get("native_length_s")
    return f"{got:g} s" + (f" (native {native:g} s)" if native is not None and native != got else "")


def gate_tables(gates: dict) -> list[tuple[str, list[str], list[list[str]]]]:
    """gates.json -> the tables (heading, columns, rows) of summary.md and report.html. Both show the same tables."""
    checks = [
        [
            _fmt(c.get("scenario") or c.get("scenarios")),
            c["driver"],
            c["traffic"],
            c["renderer"],
            c["metric"],
            c["stat"],
            c["mark"],
            _fmt(c["limit"]),
            _fmt(c["value"]),
            _fmt(c.get("k")),
            _fmt(c["n"]),
            _fmt(c.get("requested")),
            _fmt(c.get("duration_frac_20s")),
            _fmt(c.get("truncated")),
            _length_cell(c),
            c["status"],
            c.get("reason") or "; ".join(x for x in (c.get("note"), _fmt(c.get("review"))) if x),
        ]
        for c in gates["checks"]
    ]
    reqs = [[q["id"], q["status"], str(q["checks"]), _fmt(q["scenarios"])] for q in gates["requirements"]]
    drivers = list(next(iter(gates["coverage"]), {}).get("drivers", {}))
    cover = [
        [
            c["key"],
            c["value"],
            str(c["scenarios"]),
            *(f"{c['drivers'][d]['k']}/{c['drivers'][d]['n']}" for d in drivers),
        ]
        for c in gates["coverage"]
        if c["scenarios"]
    ]
    groups = [
        [
            g["scenario"],
            g["driver"],
            g["traffic"],
            g["renderer"],
            str(g["n"]),
            str(g["requested"]),
            str(g["dropped"]),
            _fmt(g["alpasim_count"]),
            g["mark"],
            "; ".join(g["errors"]),
        ]
        for g in gates.get("groups") or []
        if "mark" in g
    ]
    return [
        (
            "Groups (N: rollouts evaluated)",
            [
                "scenario",
                "driver",
                "traffic",
                "renderer",
                "N",
                "requested",
                "dropped",
                "AlpaSim count",
                "mark",
                "reason",
            ],
            groups,
        ),
        (
            "Checks",
            [
                "scenario(s)",
                "driver",
                "traffic",
                "renderer",
                "metric",
                "stat",
                "mark",
                "limit",
                "value",
                "k",
                "n",
                "requested",
                "duration_frac_20s",
                "truncated",
                "length",
                "status",
                "reason / review",
            ],
            checks,
        ),
        ("Requirements (required checks only)", ["requirement", "status", "checks", "scenarios"], reqs),
        (
            "ODD coverage (k/n: scenarios with a non-PASS required check)",
            ["key", "value", "scenarios", *drivers],
            cover,
        ),
    ]


def coverage_gaps(gates: dict) -> list[str]:
    return [f"{c['key']}={c['value']}" for c in gates["coverage"] if not c["scenarios"]]


def split_line(gates: dict) -> str:
    s = gates["split"]
    if not s.get("sha256"):
        return "Split: none, so leakage between training and evaluation scenes was not checked."
    return (
        f"Split: {s['file']} (sha256 {s['sha256']}), set {s['set']}, seal {s['seal']}: every scenario's scene is "
        "listed under that set, no NuRec source under another, and each catalogue drive that the data of a NuRec "
        "scene of your own came from is in one set."
    )


def count_lines(gates: dict) -> list[str]:
    """The rollout count, the metric contract check and the trained drivers' weights of gates.json, as summary.md and
    report.html print them."""
    ro, c = gates["rollouts"], gates["contract"]
    return [
        f"Rollouts: {ro['seen']} of {ro['expected']} evaluated (scenarios x drivers x repeats x rollouts); "
        f"{ro['dropped']} DROPPED (absent from rollouts[]).",
        f"Metric contract v{c['version']} (scripts/flywheel/metric_contract.json): {c['checked']} launch(es) "
        f"checked, {c['unchecked']} not checked (no run.json param time_aggregation: a runner before the contract, "
        f"a plugin run before the measure sandbox, or one whose measures had no time before the billing guard); "
        f"mismatches: "
        f"{'; '.join(c['mismatches']) or 'none'}.",
        *(
            f"Driver {d['driver']}: the weights of alpagym run {d['alpagym_run']} in {d['config']}, driver/ "
            f"{d['identity'] or 'not recorded the same by every launch'} ({d['launches']} launch(es))."
            for d in gates.get("drivers") or []
        ),
        *(
            [f"Graded by plugin: {graded_text(gates['graded_by'])}: {GRADED_NOTE}."]
            if graded_text(gates.get("graded_by")) != "none"
            else []
        ),
    ]


def gates_markdown(gates: dict) -> str:
    lib = gates["library"]
    ran = f", ran as sha256 {lib['ran_sha256']}" if lib.get("ran_sha256") else ""
    out = [
        f"\n## Gates: {lib['name']}@{lib['version']} {gates['status']}\n",
        f"Library sha256 {lib['sha256']}{ran}. {split_line(gates)}\n",
        gates["note"] + "\n",
        " ".join(count_lines(gates)) + "\n",
    ]
    for heading, header, rows in gate_tables(gates):
        out.append(f"### {heading}\n")
        out.append(md_table(header, rows) if rows else "none\n")
    gaps = coverage_gaps(gates)
    out.append(f"ODD values without a scenario: {', '.join(gaps) if gaps else 'none'}\n")
    return "\n".join(out)


def md_table(header: list[str], rows: list[list[str]]) -> str:
    def cell(v) -> str:
        return str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(map(cell, header)) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(cell, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def read_text_s3(uri: str, region: str | None) -> str | None:
    """The text of aws s3 cp <uri> - (read only). None if it cannot be read."""
    try:
        return subprocess.run(
            ["aws", "s3", "cp", uri, "-", *(["--region", region] if region else [])],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def read_tail_s3(uri: str, region: str | None, size: int) -> str | None:
    """The last size bytes of an object as text: one ranged read (aws s3api get-object --range, read only) of a log
    whose start does not matter. The first line of a cut read is dropped. None if it cannot be read."""
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "tail"
        try:
            subprocess.run(
                [
                    "aws",
                    "s3api",
                    "get-object",
                    "--bucket",
                    bucket,
                    "--key",
                    key,
                    "--range",
                    f"bytes=-{size}",
                    str(out),
                    *(["--region", region] if region else []),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            data = out.read_bytes()
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    text = data.decode("utf-8", errors="replace")
    return text.partition("\n")[2] if len(data) >= size else text


def read_json_s3(uri: str, region: str | None):
    """The JSON of aws s3 cp <uri> - (read only). None if it cannot be read or is not valid."""
    text = read_text_s3(uri, region)
    try:
        return None if text is None else json.loads(text)
    except ValueError:
        return None


_S3_MISSING = re.compile(r"An error occurred \((?:404|NoSuchKey|NotFound)\)")


def fetch_json_s3(uri: str, region: str | None):
    """The JSON of aws s3 cp <uri> - (read only) for the ancestor walk: None when there is no such key (404),
    {"_unreadable": True} when it is not JSON. Any other failure raises OSError, so the walk fails closed."""
    try:
        p = subprocess.run(
            ["aws", "s3", "cp", uri, "-", *(["--region", region] if region else [])],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise OSError(f"aws s3 cp {uri}: {e}") from None
    if p.returncode:
        if _S3_MISSING.search(p.stderr or ""):
            return None
        raise OSError(f"aws s3 cp {uri}: {(p.stderr or '').strip()[-300:] or f'exit {p.returncode}'}")
    try:
        return json.loads(p.stdout)
    except ValueError:
        return {"_unreadable": True}


def walk_read(bucket: str, region: str | None):
    """read(stage, run_id) of sources.ancestors over the artifacts bucket: (None, the run's run.json there). None for a
    run of the restricted bucket or the data lake, which this check does not read: the key that led to it names its
    drive (ncore/source=<s>/drive_id=<d>/…). The register is not read: its data lake can be in another Region, and
    the Outer loop's role may not list it. Each run.json is read once."""
    seen: dict = {}

    def read(stage: str, run_id: str):
        if layout.stage_bucket(stage) in ("restricted", "datalake"):
            return None
        if (stage, run_id) not in seen:
            key = layout.run_prefix(stage, run_id, "artifacts") + "run.json"  # ValueError: no run folder, fail closed
            seen[(stage, run_id)] = fetch_json_s3(f"s3://{bucket}/{key}", region)
        return None, seen[(stage, run_id)]

    return read


def run_json(bucket: str, stage: str, run_id: str, region: str | None) -> tuple[str | None, object]:
    """(folder, run.json) of a run of the artifacts bucket: layout.run_prefix() if its run.json reads.
    (None, None) when it does not read or run_id names no folder."""
    try:
        folder = layout.run_prefix(stage, run_id, "artifacts")
    except ValueError:
        return None, None
    doc = read_json_s3(f"s3://{bucket}/{folder}run.json", region)
    return (folder, doc) if doc is not None else (None, None)


# --- Scene split (train / validation / gold, each drive sealed in one set) ----------------------------------
SETS = ("train", "validation", "gold")
HELD_OUT = ("validation", "gold")
DRIVE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_SEG = r"[A-Za-z0-9_-][A-Za-z0-9._-]*"


def is_train(library: dict | None) -> bool:
    """Whether a library is a training batch: its split's set is train (check_library: no gates, no gate_policy). Its
    batch prints no value (states and counts only, flywheel-ops D9) and has no verdict."""
    return bool(library and (library.get("split") or {}).get("set") == "train")


def scene_key(scene: str) -> str:
    """Return one key for each way to write a scene, to compare the split, the library and the training scenes.

    clipgt-… (an NVIDIA scene ID), nurec:<id> (:last and :repackaged are the same drive), clip:<uuid> (a PhysicalAI-AV
    NCore clip), datasets/<path>, ncore/source=<s>/drive_id=<d>/run_id=<r>/… (the copy of data ncore-export, whose
    key names its catalogue drive), s3://<b>/<a nurec run folder>… -> nurec:<id>, any other s3://<b>/<key> -> <key>.
    """
    s = str(scene).strip()
    m = re.fullmatch(r"nurec:([A-Za-z0-9._-]+)(?::last|:repackaged)?", s)
    if m:
        return f"nurec:{m.group(1)}"
    if re.fullmatch(f"clip:{UUID}", s):
        return s
    m = re.fullmatch(r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/(.*)", s)
    s = m.group(1).rstrip("/") if m else s.rstrip("/") if "/" in s else s
    run = layout.parse_run_folder("artifacts", s + "/")
    if run and run["stage"] == "nurec":
        return f"nurec:{run['run_id']}"
    parts = s.split("/")
    # a copy step's key (COPY_STEPS): its source=, drive_id= and run_id= segments hold '=', which _SEG does not take
    copy = SRC.copy_source(s + "/") is not None and all(re.fullmatch(_SEG, p) for p in parts[4:])
    if (copy or re.fullmatch(rf"{_SEG}(/{_SEG})*", s)) and ".." not in parts:
        return s
    raise ValueError(
        f"bad scene {scene!r} (clipgt-…, nurec:<run-id>, clip:<uuid>, datasets/<path>, s3://<bucket>/<key>)"
    )


def load_split(path: Path, data: bytes | None = None) -> dict:
    """Read the split file (CSV: drive,set,scene; lines that start with '#' are skipped). data: its bytes, read
    elsewhere (a batch's split.csv in S3); path then only names it.

    A drive is in one set only, and a scene belongs to one drive only. The seal of a set is the sha256 of the sorted
    drive,scene rows of that set, so rows added to another set do not change it.
    """
    data = Path(path).read_bytes() if data is None else data
    lines = [x for x in data.decode("utf-8").splitlines() if x.strip() and not x.lstrip().startswith("#")]
    rows = list(csv.reader(lines))
    if not rows or [c.strip() for c in rows[0]] != ["drive", "set", "scene"]:
        raise ValueError(f"{path}: the first row must be drive,set,scene")
    sets: dict[str, str] = {}
    drives: dict[str, str] = {}
    drive_set: dict[str, str] = {}
    for row in rows[1:]:
        if len(row) != 3:
            raise ValueError(f"{path}: expected drive,set,scene, got {row}")
        drive, st, scene = (c.strip() for c in row)
        if not DRIVE_RE.fullmatch(drive) or st not in SETS:
            raise ValueError(f"{path}: {row}: drive [A-Za-z0-9][A-Za-z0-9._:-]{{0,127}}, set {' | '.join(SETS)}")
        key = scene_key(scene)
        if drive_set.setdefault(drive, st) != st:
            raise ValueError(
                f"{path}: drive {drive} is in two sets ({drive_set[drive]}, {st}): a drive is sealed in one"
            )
        if drives.setdefault(key, drive) != drive:
            raise ValueError(f"{path}: scene {key} is listed under two drives ({drives[key]}, {drive})")
        sets[key] = st
    seals = {
        s: hashlib.sha256(
            "".join(f"{drives[k]},{k}\n" for k in sorted(k for k in sets if sets[k] == s)).encode()
        ).hexdigest()
        for s in SETS
    }
    return {
        "file": Path(path).name,
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "sets": sets,
        "drives": drives,
        "seals": seals,
    }


def nurec_sources(record, run_id: str) -> set[str] | None:
    """The inputs of a NuRec run.json -> its source clips (clip:<uuid>) and datasets (datasets/<path>).

    run.json is a claim of the run. None if its stage or run_id does not match its place (the nurec run folder of
    run_id).
    """
    if not isinstance(record, dict) or record.get("stage") != "nurec" or record.get("run_id") != run_id:
        return None
    keys = set()
    for e in record.get("inputs") or []:
        name, uri = (e.get("name"), e.get("uri")) if isinstance(e, dict) else (None, None)
        if isinstance(name, str) and re.fullmatch(f"clip:{UUID}", name):
            keys.add(name)
        elif name == "dataset" and isinstance(uri, str):
            try:
                keys.add(scene_key(uri))
            except ValueError:
                continue
    return keys


SPLIT_WORKERS = 8  # parallel ancestor walks (each read is one aws s3 cp)


def scene_lineage(scene: str, read) -> dict | None:
    """The catalogue drives that the data of a NuRec scene of this pipeline came from, by the ancestor walk
    (sources.ancestors, read its read): from the NuRec run of nurec:<id>, or from the run that a data copy's key came
    from (datasets/ncore/<seq>/<run>/ of data sync-ncore, ncore/…/run_id=<run>/ of data ncore-export), plus the drive
    of a source=<s>/drive_id=<d> key. A Transfer variant thus has the drive of its source. None for a scene that names
    no run and no drive (clipgt-…, clip:<uuid>, another key). {drives, why: the first run of the walk that does not
    read (fail closed), or None; clip: whether the walk read a PhysicalAI-AV clip by its UUID (the split checks it by
    that clip)}."""
    key = scene_key(scene)
    own = SRC.source_drive(key)
    # scene_key drops the last '/', which a copy step's key pattern needs
    start = ("nurec", key.removeprefix("nurec:")) if key.startswith("nurec:") else SRC.copy_source(key + "/")
    if start is None:
        return {"drives": [own[1]], "why": None, "clip": False} if own else None
    nodes = SRC.ancestors(start[0], start[1], read)
    bad = next((n for n in nodes if not n["ok"]), None)
    drives = {d for n in nodes for d in n["drive_ids"]} | ({own[1]} if own else set())
    return {
        "drives": sorted(drives),
        "why": f"{bad['run']}: {bad['why']}" if bad else None,
        "clip": any(re.fullmatch(f"clip:{UUID}", x) for n in nodes for x in n["inputs"]),
    }


def split_drives(split: dict, read) -> tuple[dict, dict, list[str]]:
    """The split by catalogue drive: each scene of the split with a lineage (scene_lineage) has the drives that its
    data came from, any other scene the drive of its row. Returns ({drive: its set}, {scene key: its drives}, the
    warnings: a scene whose walk finds no catalogue drive, such as a NuRec run on an operator's copy under datasets/,
    keeps the check by its row's drive). ValueError for a walk that does not read, a drive with scenes in two sets
    (two windows of one drive, a variant under another drive) and a row whose scene came from another drive."""
    keys = sorted(split["sets"])
    with ThreadPoolExecutor(max_workers=SPLIT_WORKERS) as pool:
        lineage = dict(zip(keys, pool.map(lambda k: scene_lineage(k, read), keys)))
    resolved, warnings = {}, []
    for k in keys:
        got = lineage[k]
        if got is None:
            continue
        if got["why"]:
            raise ValueError(
                f"split {split['file']}: scene {k} ({split['sets'][k]} set): the runs that its data came "
                f"from do not read ({got['why']}), so its catalogue drive cannot be checked"
            )
        if got["drives"]:
            resolved[k] = got["drives"]
        elif not got["clip"]:
            warnings.append(
                f"split {split['file']}: scene {k} names no catalogue drive (an operator's copy?): it is "
                f"checked by its row's drive {split['drives'][k]} only"
            )
    where: dict[str, dict[str, str]] = {}
    for k in keys:
        for d in resolved.get(k) or [split["drives"][k]]:
            where.setdefault(d, {}).setdefault(split["sets"][k], k)
    for d, sets in sorted(where.items()):
        if len(sets) > 1:
            (s1, a), (s2, b) = [(s, sets[s]) for s in SETS if s in sets][:2]
            raise ValueError(
                f"split {split['file']}: drive {d}: scene {a} in {s1}, scene {b} in {s2} (a drive is in "
                "one set, and a variant goes in the set of its source drive)"
            )
    for k, drives in sorted(resolved.items()):
        if split["drives"][k] not in drives:
            raise ValueError(
                f"split {split['file']}: scene {k} is listed under drive {split['drives'][k]}, but its "
                f"data came from drive {', '.join(drives)}: list it under that catalogue drive"
            )
    return {d: next(iter(sets)) for d, sets in where.items()}, resolved, warnings


def check_sources(library: dict, read, walk=None) -> list[str]:
    """Make sure that no source of a NuRec scene of the library is in another set, and, with walk (the read of
    sources.ancestors, walk_read), that the split holds each catalogue drive in one set (split_drives). Returns the
    warnings of split_drives.

    The sources are the clips and datasets of its run.json. read(run_id) returns that run.json.
    """
    split = library["split"]
    for sc in library["scenarios"]:
        key = scene_key(sc["scene"])
        if not key.startswith("nurec:"):
            continue
        rid = key.removeprefix("nurec:")
        src = nurec_sources(read(rid), rid)
        if src is None:
            raise ValueError(
                f"scenario {sc['id']}: the run.json of nurec run {rid} is unreadable or names another "
                "run, so its source cannot be checked against the split"
            )
        for k in sorted(src):
            got = split["sets"].get(k)
            if got not in (None, split["set"]):
                raise ValueError(
                    f"scenario {sc['id']}: its NuRec source {k} is in the {got} set (drive {split['drives'][k]})"
                )
    return [] if walk is None else split_drives(split, walk)[2]


def alpagym_training(record, run_id: str) -> tuple[list[str], str | None] | None:
    """The scenes that an AlpaGym run trained on (its request's SCENE_IDS, NUREC_RUN, NUREC_RUNS and its scene_usdz
    inputs) and the alpagym run that its weights started from (INIT_ALPAGYM_RUN), from its run.json.

    run.json is a claim of the run. The request records a value above REQUEST_VALUE_MAX (stacks/sfn_runner/
    stages.py) as sha256:<hex>, so the runner's own params (scene_ids, nurec_runs) give it then. None if its stage or
    run_id does not match its place, or its scenes cannot be checked: an experiment's default scenes, LOCAL_USDZ_DIR.
    """
    if not isinstance(record, dict) or record.get("stage") != "alpagym" or record.get("run_id") != run_id:
        return None
    req = record.get("request").get("params") if isinstance(record.get("request"), dict) else None
    req = req if isinstance(req, dict) else {}
    params = record.get("params") if isinstance(record.get("params"), dict) else {}

    def words(key: str) -> list[str]:
        v = req.get(key)
        if not isinstance(v, str) or v.startswith("sha256:"):
            v = params.get(key.lower())
        return [w for w in re.split(r"[\s,]+", v) if w] if isinstance(v, str) else []

    if words("LOCAL_USDZ_DIR"):
        return None
    scenes = words("SCENE_IDS") + [f"nurec:{r}" for r in words("NUREC_RUN") + words("NUREC_RUNS")]
    scenes += [
        e["uri"]
        for e in record.get("inputs") or []
        if isinstance(e, dict) and e.get("name") == "scene_usdz" and isinstance(e.get("uri"), str)
    ]
    try:
        keys = list(dict.fromkeys(scene_key(x) for x in scenes))
    except ValueError:
        return None
    init = words("INIT_ALPAGYM_RUN")
    return (keys, init[0] if init else None) if keys else None


def weights_scenes(run_id: str, read) -> tuple[list[str], str | None]:
    """The scenes behind the weights of alpagym run run_id: its own and those of each run that its weights started
    from. read(run_id) returns an alpagym run.json (None: not read). (scenes, None), or (scenes so far, why) when a run
    of that chain cannot be checked."""
    out: list[str] = []
    seen: set[str] = set()
    rid: str | None = run_id
    while rid and rid not in seen:
        seen.add(rid)
        got = alpagym_training(read(rid) if read else None, rid)
        if got is None:
            return out, (
                f"the scenes of alpagym run {rid} cannot be checked (no readable run.json, an experiment's "
                "default scenes or LOCAL_USDZ_DIR)"
            )
        scenes, rid = got
        out += scenes
    return out, None


def training_problems(
    split: dict, scenes: list[str], read, read_gym=None, walk=None, warnings: list | None = None
) -> list[str]:
    """The training scenes (AlpaGym, improve loop) that are in validation or gold; for a NuRec scene, also its sources;
    for alpagym:<run-id> (the starting weights), the scenes that those weights trained on (read_gym(run_id) returns
    an alpagym run.json).

    If read is None, the NuRec run.json files are not read, so only the NuRec scenes listed in the split are checked.
    With walk (the read of sources.ancestors, walk_read) and no problem above: the split by catalogue drive
    (split_drives, its warnings into warnings; ValueError for a split that it refuses), and a training scene whose data
    came from a drive in validation or gold (a Transfer variant of a gold drive, another window of it).
    """
    out = []
    items = []
    for s in scenes:
        if str(s).startswith("alpagym:"):
            got, why = weights_scenes(s.removeprefix("alpagym:"), read_gym)
            if why:
                out.append(f"{s}: {why}")
            items += [(f"{s} (trained on {g})", g) for g in got]
        else:
            items.append((s, s))
    for s, scene in items:
        key = scene_key(scene)
        keys = {key}
        if key.startswith("nurec:"):
            rid = key.removeprefix("nurec:")
            src = nurec_sources(read(rid), rid) if read else None
            if src is None and key not in split["sets"]:
                out.append(f"{s}: not in the split, and no run.json of nurec run {rid} names its source")
            keys |= src or set()
        for k in sorted(keys):
            if split["sets"].get(k) in HELD_OUT:
                out.append(f"{s}: {k} is in the {split['sets'][k]} set (drive {split['drives'][k]})")
    if out or walk is None:
        return out
    where, resolved, warns = split_drives(split, walk)
    if warnings is not None:
        warnings += warns
    for s, scene in items:
        key = scene_key(scene)
        got = {"drives": resolved[key], "why": None} if key in resolved else scene_lineage(key, walk)
        if got is None:
            continue
        if got["why"]:
            out.append(
                f"{s}: the runs that its data came from do not read ({got['why']}), so its drive cannot be checked"
            )
        out += [
            f"{s}: its data came from drive {d}, which is in the {where[d]} set"
            for d in got["drives"]
            if where.get(d) in HELD_OUT
        ]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("training", help="exit 1 when a training scene is in the validation or gold set")
    t.add_argument(
        "--bucket",
        help="Artifacts bucket: read the run.json of nurec:<id> and alpagym:<id> scenes and of "
        "the runs that the data of a scene of your own came from (its catalogue drive)",
    )
    t.add_argument("--region")
    t.add_argument("split", type=Path)
    t.add_argument("scenes", nargs="+")
    a = ap.parse_args(argv)
    warnings: list[str] = []
    try:
        split = load_split(a.split)
        read = (lambda rid: run_json(a.bucket, "nurec", rid, a.region)[1]) if a.bucket else None
        read_gym = (lambda rid: run_json(a.bucket, "alpagym", rid, a.region)[1]) if a.bucket else None
        walk = walk_read(a.bucket, a.region) if a.bucket else None
        problems = training_problems(split, a.scenes, read, read_gym, walk, warnings)
    except (OSError, UnicodeDecodeError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    print(
        f"split {split['file']} sha256 {split['sha256']}; seals: validation {split['seals']['validation']}, "
        f"gold {split['seals']['gold']}"
    )
    for p in problems:
        print(f"ERROR: training on a held-out scene: {p}", file=sys.stderr)
    if not problems:
        print(f"split check: {len(a.scenes)} training scene(s), none in validation or gold")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
