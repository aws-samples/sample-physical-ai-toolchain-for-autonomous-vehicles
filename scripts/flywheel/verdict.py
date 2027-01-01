#!/usr/bin/env python3
"""The improve loop's verdict against criteria that the operator declares before training (criteria.example.yaml).
Standard library, loaded by path, Python 3.10+. MISSING and NO_ACTORS are never a pass. The execution succeeds on any
verdict: the verdict is evidence, not a run failure. lines() never prints a target or a measured value (R-CONF).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = 1
SCOPES = ("train", "heldout")
STATUSES = ("PASS", "FAIL", "MISSING", "NO_ACTORS", "PENDING")
OVERALL = ("PASS", "FAIL", "PENDING")
MAX_CRITERIA = 32
MAX_BYTES = 16 << 10  # of a criteria file and the checked document (it travels in the execution input)
NAME_RE = re.compile(r"[a-z][a-z0-9_-]{0,63}")
FILE_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
SHA256 = re.compile(r"[0-9a-f]{64}")
DOC_KEYS = {"v", "file", "sha256", "contract", "criteria", "eval_library"}
CRITERION_KEYS = {"name", "metric", "scope", "target"}
LIBRARY_KEYS = {"name", "version", "file", "sha256", "split_sha256", "set", "seal"}
HELD_OUT = ("validation", "gold")
NO_ACTORS_REASON = "no other road user in the scored window of any rollout: this criterion has no evidence"
NO_PAIRED_REASON = "no scene with a rollout that ended in both AlpaSim runs: this criterion has no evidence"
NO_SCENE_REASON = "a rollout row has no scene ID: no pairing"
LOST_REASON = "the trained run did not end a scene that the baseline ended: "  # + the scenes
SCENE_RE = re.compile(r"[A-Za-z0-9@=._-]{1,160}")  # a scene_key of AlpaSim (rollout_facts.ID_RE)
SCENE_STATES = ("ok", "failed", "absent")  # a side of a scene: a rollout that ended, only failed rollouts, no row


class Refused(ValueError):
    """Criteria, a library or a result that the verdict refuses. The text is one line."""


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MC = _load("_pai_verdict_metric_contract", HERE / "metric_contract.py")
CONTRACT = MC.load()


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _number(v, where: str) -> float:
    try:
        x = float(v) if not isinstance(v, bool) else math.nan
    except (TypeError, ValueError):
        x = math.nan
    if not math.isfinite(x):
        raise Refused(f"{where}: a finite number (got {str(v)[:40]!r})")
    return x


# --- the criteria ------------------------------------------------------------------------------------------------
def _target(t, where: str) -> dict:
    if not isinstance(t, dict) or len(t) != 1 or next(iter(t)) not in ("min", "max", "vs"):
        raise Refused(f"{where}: target is one of {{min: <n>}}, {{max: <n>}} or {{vs: baseline}}")
    ((k, v),) = t.items()
    if k == "vs":
        if v != "baseline":
            raise Refused(f"{where}: target vs is baseline (the loop's AlpaSim run of the baseline driver)")
        return {"vs": "baseline"}
    return {k: _number(v, f"{where}: target {k}")}


def _criterion(c, n: int, contract: dict) -> dict:
    where = f"criterion {n}"
    if not isinstance(c, dict) or set(c) != CRITERION_KEYS:
        raise Refused(f"{where}: needs exactly {sorted(CRITERION_KEYS)}")
    name, metric = c["name"], c["metric"]
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise Refused(f"{where}: name must match {NAME_RE.pattern}")
    where = f"criterion {name}"
    if not isinstance(metric, str) or not MC.METRIC_RE.fullmatch(metric) or MC.entry(contract, metric) is None:
        raise Refused(
            f"{where}: metric {str(metric)[:96]!r} is not in the metric contract v{contract['version']} "
            "(scripts/flywheel/metric_contract.json)"
        )
    if c["scope"] not in SCOPES:
        raise Refused(f"{where}: scope is {' or '.join(SCOPES)}")
    return {"name": name, "metric": metric, "scope": c["scope"], "target": _target(c["target"], where)}


def _library(lib) -> dict | None:
    if lib is None:
        return None
    if not isinstance(lib, dict) or set(lib) != LIBRARY_KEYS:
        raise Refused(f"eval_library: needs exactly {sorted(LIBRARY_KEYS)}")
    if not (
        isinstance(lib["name"], str)
        and NAME_RE.fullmatch(lib["name"])
        and type(lib["version"]) is int
        and lib["version"] >= 1
        and isinstance(lib["file"], str)
        and FILE_RE.fullmatch(lib["file"])
        and lib["set"] in HELD_OUT
        and all(isinstance(lib[k], str) and SHA256.fullmatch(lib[k]) for k in ("sha256", "split_sha256", "seal"))
    ):
        raise Refused(
            "eval_library: a library name and version, its file name, set validation or gold, and the "
            "sha256 of the file and the split and the set's seal"
        )
    return dict(lib)


def check(doc, contract: dict | None = None) -> dict:
    """The checked criteria document. The runner Lambda (ValidateImprove) checks it again before any child starts."""
    contract = CONTRACT if contract is None else contract
    if not isinstance(doc, dict) or set(doc) != DOC_KEYS or doc["v"] != V:
        raise Refused(f"criteria: expected the document of verdict.py criteria (v {V}, keys {sorted(DOC_KEYS)})")
    if len(json.dumps(doc)) > MAX_BYTES:
        raise Refused(f"criteria: more than {MAX_BYTES} bytes")
    if not (
        isinstance(doc["file"], str)
        and FILE_RE.fullmatch(doc["file"])
        and isinstance(doc["sha256"], str)
        and SHA256.fullmatch(doc["sha256"])
    ):
        raise Refused("criteria: the file's name and its sha256")
    if doc["contract"] != contract["version"]:
        raise Refused(
            f"criteria: checked with metric contract v{doc['contract']}, this code has "
            f"v{contract['version']}: plan the loop again"
        )
    items = doc["criteria"]
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_CRITERIA:
        raise Refused(f"criteria: 1 to {MAX_CRITERIA} criteria")
    out = [_criterion(c, n, contract) for n, c in enumerate(items, 1)]
    if len({c["name"] for c in out}) < len(out):
        raise Refused("criteria: two criteria have one name")
    lib = _library(doc["eval_library"])
    held = [c["name"] for c in out if c["scope"] == "heldout"]
    if held and lib is None:
        raise Refused(f"criteria {', '.join(held)}: scope heldout needs --eval-library (the held-out scenario library)")
    if lib is not None and not held:
        raise Refused("--eval-library: no criterion has scope heldout")
    return {**doc, "criteria": out, "eval_library": lib}


def canonical(doc: dict) -> str:
    """The one-line JSON of a checked document (the execution input's criteria, the body of criteria.json)."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def parse(text: str, where: str):
    if where.lower().endswith(".json"):
        try:
            return json.loads(text)
        except ValueError as e:
            raise Refused(f"{where}: not JSON ({e})") from None
    yaml = _load("_pai_verdict_mini_yaml", HERE / "mini_yaml.py")
    try:
        return yaml.load(text)
    except ValueError as e:
        raise Refused(f"{where}: {e}") from None


def eval_library(path) -> dict:
    """The declaration of a held-out scenario library, with its split's sha256, set and seal. A verdict is held out
    only on sealed scenes. `pai flywheel verdict` compares the file it runs with this."""
    path = Path(path)
    data = path.read_bytes()
    doc = parse(data.decode("utf-8"), path.name)
    block = doc.get("library") if isinstance(doc, dict) else None
    if not isinstance(block, dict) or not isinstance(block.get("split"), str) or block.get("set") not in HELD_OUT:
        raise Refused(
            f"{path.name}: a scenario library (library: {{name, version, split, set: validation|gold}}): a "
            "held-out verdict needs sealed scenes"
        )
    al = _load("_pai_verdict_alpasim_library", HERE.parent / "alpasim_library.py")
    try:
        split = al.load_split(path.parent / block["split"])
    except (OSError, ValueError) as e:
        raise Refused(f"{path.name}: split: {e}") from None
    return _library(
        {
            "name": block.get("name"),
            "version": block.get("version"),
            "file": path.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "split_sha256": split["sha256"],
            "set": block["set"],
            "seal": split["seals"][block["set"]],
        }
    )


def split_path(path) -> str:
    """The absolute path of a library's split CSV, or '' (bin/pipeline-run.sh: the default SCENE_SPLIT of an improve
    loop with --eval-library)."""
    path = Path(path)
    doc = parse(path.read_text(encoding="utf-8"), path.name)
    block = doc.get("library") if isinstance(doc, dict) else None
    s = block.get("split") if isinstance(block, dict) else None
    return str((path.parent / s).resolve()) if isinstance(s, str) and s else ""


def criteria(path, library=None) -> dict:
    """The checked document of a criteria file (and of the held-out library that it declares)."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) > MAX_BYTES:
        raise Refused(f"{path.name}: more than {MAX_BYTES} bytes")
    raw = parse(data.decode("utf-8"), path.name)
    if not isinstance(raw, dict) or set(raw) != {"criteria"} or not isinstance(raw["criteria"], list):
        raise Refused(f"{path.name}: one top-level list criteria: of {{name, metric, scope, target}}")
    return check(
        {
            "v": V,
            "file": path.name if FILE_RE.fullmatch(path.name) else "criteria.yaml",
            "sha256": hashlib.sha256(data).hexdigest(),
            "contract": CONTRACT["version"],
            "criteria": raw["criteria"],
            "eval_library": eval_library(library) if library else None,
        }
    )


# --- measures and the verdict --------------------------------------------------------------------------------------
def rows_of(summary) -> list | None:
    """The metrics of each rollout without an error, or None when the file is not readable."""
    if not isinstance(summary, dict) or not isinstance(summary.get("rollouts"), list):
        return None
    out = []
    for x in summary["rollouts"]:
        m = x.get("metrics") if isinstance(x, dict) else None
        if _ended(m):
            out.append(m)
    return out


def _ended(m) -> bool:
    """Metrics of a rollout that ended. AlpaSim's row of a failed rollout has metrics.error None when the runtime gave
    no error text (failed_rollout_summary_rows), so None is a failure too."""
    e = m.get("error", False) if isinstance(m, dict) else True
    return e is not None and not e


def _per_scene(summary) -> dict | None:
    """{scene key: (ended, failed)} of a readable results-summary.json. None when a rollout has no valid scene_key:
    no pairing."""
    out: dict = {}
    for x in summary["rollouts"]:
        sid = x.get("scene_key") if isinstance(x, dict) else None
        if not isinstance(sid, str) or not SCENE_RE.fullmatch(sid):
            return None
        m = x.get("metrics")
        ok, failed = out.setdefault(sid, ([], []))
        (ok if _ended(m) else failed).append(m)
    return out


def scenes(base_summary, trained_summary) -> tuple:
    """(baseline rows, trained rows, scenes) of the loop's two AlpaSim runs. The rows are of the scenes with a rollout
    that ended in both runs, so that a scene that one side failed never counts for a side alone. A row without a valid
    scene_key fails closed. scenes is None when a side is not readable."""
    summaries = (base_summary, trained_summary)
    if any(rows_of(x) is None for x in summaries):
        return rows_of(base_summary), rows_of(trained_summary), None
    failed = {n: len(x["rollouts"]) - len(rows_of(x)) for n, x in zip(("baseline", "trained"), summaries)}
    sides = [_per_scene(x) for x in summaries]
    if None in sides:
        return [], [], {"paired": 0, "left_out": [], "failed": failed, "no_scene_id": True}
    both = {k for k, (ok, _) in sides[0].items() if ok} & {k for k, (ok, _) in sides[1].items() if ok}

    def state(side: dict, sid: str) -> str:
        ok, failed = side.get(sid, ((), ()))
        return "ok" if ok else "failed" if failed else "absent"

    left = sorted((set(sides[0]) | set(sides[1])) - both)
    info = {
        "paired": len(both),
        "left_out": [{"scene": k, "baseline": state(sides[0], k), "trained": state(sides[1], k)} for k in left],
        "failed": failed,
    }
    base, trained = ([m for k, (ok, _) in side.items() if k in both for m in ok] for side in sides)
    return base, trained, info


def measure(rows, metric: str) -> tuple:
    """(mean, N) of a metric over the rollouts with a finite value. An event metric's mean is its rate."""
    xs = [float(m[metric]) for m in rows or [] if isinstance(m, dict) and _num(m.get(metric))]
    return (sum(xs) / len(xs) if xs else None), len(xs)


def _evidence(rows, metric: str, contract: dict):
    """The rollouts with evidence of a metric: for a needs_actors metric, only those with another road user (a 0 with
    nothing to hit is no pass). actors_seen None, not recorded, keeps the rollout."""
    if rows is None or not MC.entry(contract, metric)["needs_actors"]:
        return rows
    return [m for m in rows if MC.actors_seen(m) is not False]


def _judge(c: dict, trained, base, contract: dict) -> dict:
    tg = c["target"]
    tr, br = _evidence(trained, c["metric"], contract), _evidence(base, c["metric"], contract)
    t, n = measure(tr, c["metric"])
    row = {**c, "measured": t, "n": n, "baseline": None, "n_baseline": None, "status": "PASS", "reason": None}
    if "vs" in tg:
        b, nb = measure(br, c["metric"])
        row.update(baseline=b, n_baseline=nb)
    if trained is None or ("vs" in tg and base is None):
        return {**row, "status": "MISSING", "reason": "no readable results-summary.json"}
    if (trained and not tr) or ("vs" in tg and base and not br):  # every rollout of a side had nothing to hit
        return {**row, "status": "NO_ACTORS", "reason": NO_ACTORS_REASON}
    if t is None or ("vs" in tg and row["baseline"] is None):
        return {**row, "status": "MISSING", "reason": f"no rollout with {c['metric']}"}
    if "vs" in tg:
        higher = MC.entry(contract, c["metric"])["direction"] == "higher"
        ok = t >= row["baseline"] if higher else t <= row["baseline"]
    else:
        ok = t >= tg["min"] if "min" in tg else t <= tg["max"]
    return {**row, "status": "PASS" if ok else "FAIL"}


def lost(sc) -> list:
    """The scenes that the baseline ended and the trained run did not. The trained driver is the change under test, so
    its lost scenes are never left out in its favour."""
    left = sc.get("left_out") if isinstance(sc, dict) else None
    return [
        x["scene"]
        for x in (left if isinstance(left, list) else [])
        if isinstance(x, dict)
        and isinstance(x.get("scene"), str)
        and x.get("baseline") == "ok"
        and x.get("trained") in ("failed", "absent")
    ]


def overall(rows: list, scenes=None) -> str:
    """The overall verdict of criterion rows and, of an improve loop, its scenes: a lost scene fails it, whatever the
    scopes."""
    st = {r["status"] for r in rows}
    if lost(scenes) or st & {"FAIL", "MISSING", "NO_ACTORS"}:
        return "FAIL"
    return "PENDING" if "PENDING" in st else "PASS"


def _counts(rows: list) -> dict:
    return {s: sum(1 for r in rows if r["status"] == s) for s in STATUSES if any(r["status"] == s for r in rows)}


def evaluate(
    doc: dict, base_summary, trained_summary, *, ids: dict, criteria_sha256: str, contract: dict | None = None
) -> dict:
    """verdict.json, after AlpaSimTrained. A heldout criterion is PENDING until `pai flywheel verdict` measures it."""
    contract = CONTRACT if contract is None else contract
    base, trained, sc = scenes(base_summary, trained_summary)
    gone = lost(sc)
    rows = []
    for c in doc["criteria"]:
        if c["scope"] == "heldout":
            rows.append(
                {
                    **c,
                    "measured": None,
                    "n": None,
                    "baseline": None,
                    "n_baseline": None,
                    "status": "PENDING",
                    "reason": f"held out on library {doc['eval_library']['name']} "
                    f"v{doc['eval_library']['version']}: `flywheel verdict`",
                }
            )
        elif sc is not None and not sc["paired"]:
            why = NO_SCENE_REASON if sc.get("no_scene_id") else NO_PAIRED_REASON
            rows.append({**_judge(c, trained, base, contract), "status": "MISSING", "reason": why})
        else:
            r = _judge(c, trained, base, contract)
            rows.append(
                {**r, "status": "FAIL", "reason": LOST_REASON + ", ".join(gone)}
                if gone and r["status"] == "PASS"
                else r
            )
    return {
        "v": V,
        "kind": "verdict",
        **ids,
        "criteria_sha256": criteria_sha256,
        "contract": contract["version"],
        "overall": overall(rows, sc),
        "counts": _counts(rows),
        "criteria": rows,
        "scenes": sc,
    }


def heldout(
    doc: dict,
    base_rows: list | None,
    trained_rows: list | None,
    *,
    ids: dict,
    criteria_sha256: str,
    contract: dict | None = None,
) -> dict:
    """heldout.json of `pai flywheel verdict`: the heldout criteria over one batch of the library (rows in the form of
    results-summary.json). A reader that puts these rows in place passes verdict.json's scenes."""
    contract = CONTRACT if contract is None else contract
    rows = [_judge(c, trained_rows, base_rows, contract) for c in doc["criteria"] if c["scope"] == "heldout"]
    return {
        "v": V,
        "kind": "heldout",
        **ids,
        "criteria_sha256": criteria_sha256,
        "library": doc["eval_library"],
        "contract": contract["version"],
        "overall": overall(rows),
        "counts": _counts(rows),
        "criteria": rows,
    }


def _scene_states(sc) -> dict | None:
    """The scenes of a verdict.json in the form that a read may print, or None."""
    if not isinstance(sc, dict) or type(sc.get("paired")) is not int or not isinstance(sc.get("left_out"), list):
        return None
    failed = sc.get("failed") if isinstance(sc.get("failed"), dict) else {}
    return {
        "paired": sc["paired"],
        "left_out": [
            {k: x[k] for k in ("scene", "baseline", "trained")}
            for x in sc["left_out"]
            if isinstance(x, dict)
            and isinstance(x.get("scene"), str)
            and SCENE_RE.fullmatch(x["scene"])
            and x.get("baseline") in SCENE_STATES
            and x.get("trained") in SCENE_STATES
        ],
        "failed": {n: failed[n] if type(failed.get(n)) is int else None for n in ("baseline", "trained")},
        **({"no_scene_id": True} if sc.get("no_scene_id") is True else {}),
    }


def states(doc) -> dict | None:
    """What a read may print of a verdict.json or heldout.json (R-CONF): never a target or a measured value. None for
    another document."""
    if not isinstance(doc, dict) or doc.get("kind") not in ("verdict", "heldout") or doc.get("overall") not in OVERALL:
        return None
    rows = [
        {k: r.get(k) for k in ("name", "metric", "scope", "status", "n", "n_baseline")}
        for r in doc.get("criteria") or []
        if isinstance(r, dict) and r.get("status") in STATUSES
    ]
    sc = _scene_states(doc.get("scenes")) if doc["kind"] == "verdict" else None
    return {
        "kind": doc["kind"],
        "overall": doc["overall"],
        "counts": _counts(rows),
        "criteria": rows,
        **({"scenes": sc} if sc else {}),
    }


def lines(doc) -> list:
    """The R-CONF lines of a verdict.json or heldout.json (states())."""
    s = states(doc)
    if s is None:
        return []
    counts = ", ".join(f"{n} {k}" for k, n in s["counts"].items())
    out = [f"{'verdict' if s['kind'] == 'verdict' else 'held-out verdict'}: {s['overall']} ({counts})"]
    sc = s.get("scenes")
    if sc:
        f = sc["failed"]
        paired = (
            f"{NO_SCENE_REASON}, so no measure"
            if sc.get("no_scene_id")
            else f"{sc['paired']} paired, {len(sc['left_out'])} left out (in no measure)"
        )
        out.append(f"  scenes: {paired}; failed rollouts: baseline {f['baseline']}, trained {f['trained']}")
        out += [f"  left out {x['scene']}: baseline {x['baseline']}, trained {x['trained']}" for x in sc["left_out"]]
    for r in s["criteria"]:
        n = "-" if r["n"] is None else str(r["n"])
        nb = f" (baseline N {r['n_baseline']})" if r["n_baseline"] is not None else ""
        out.append(f"  {r['status']:<7} {r['name']}  {r['metric']}  {r['scope']}  N {n}{nb}")
    return out


def main(argv: list | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        if len(args) == 2 and args[0] == "split":
            print(split_path(args[1]))
            return 0
        if args[:1] == ["criteria"] and len(args) in (2, 4) and (len(args) == 2 or args[2] == "--eval-library"):
            doc = criteria(args[1], args[3] if len(args) == 4 else None)
            print(canonical(doc))
            held = sum(1 for c in doc["criteria"] if c["scope"] == "heldout")
            lib = doc["eval_library"]
            print(
                f"criteria {doc['file']} sha256 {doc['sha256'][:12]}: {len(doc['criteria'])} criteria ("
                f"{len(doc['criteria']) - held} train, {held} heldout), metric contract v{doc['contract']}"
                + (
                    f"; held-out library {lib['name']} v{lib['version']} ({lib['set']}, seal {lib['seal'][:12]})"
                    if lib
                    else ""
                ),
                file=sys.stderr,
            )
            return 0
    except (OSError, UnicodeDecodeError, Refused) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print("usage: verdict.py criteria <file> [--eval-library <lib>] | split <lib>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
