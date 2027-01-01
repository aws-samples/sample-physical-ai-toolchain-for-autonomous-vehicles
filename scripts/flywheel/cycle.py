#!/usr/bin/env python3
"""cycle.py: the cycle records of Flywheel Ops, their funnel and the per-role exports. Standard library only, loaded
by path, on Python 3.10 and newer.

R-CONF: cycle.json and the exports keep the gains in the artifacts bucket. The text output holds run IDs, states,
names and counts only.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FW = _load("_pai_fw_registry_cycle", HERE / "registry.py")
VERDICT = _load("_pai_fw_verdict_cycle", HERE / "verdict.py")
L = FW.LAYOUT

CYCLE_V = EXPORT_V = 1
LOOPS = ("inner", "outer", "meta")
# The role of each stage's run: its USED or PRODUCED edge in the lineage graph
ROLES = {
    "alpasim-batch": "evaluation",
    "alpasim": "evaluation",
    "alpagym": "training",
    "transfer": "generation",
    "flywheel-mine": "selection",
    "flywheel-review": "review",
    "flywheel-generate": "generation",
    "search-query": "search",
    "nurec": "reconstruction",
    "improve": "evaluation",
}
USED = ("baseline", "selection", "review", "search", "reconstruction")
PRODUCED = ("generation", "training", "evaluation")
GENERATE = "flywheel-generate"  # its generate.json names the Transfer runs that it started
# (name, required) per run folder. A search has only its result.json.
FILES = {
    "alpasim-batch": (("run.json", True), ("gates.json", False), ("gate.json", False)),
    "transfer": (("run.json", True), ("summary.json", True)),
    "flywheel-mine": (("run.json", True), ("failures.json", True)),
    "flywheel-review": (("run.json", True), ("review.json", True)),
    GENERATE: (("run.json", True), ("generate.json", True)),
    "search-query": (("result.json", True),),
    "improve": (("run.json", True), ("verdict.json", True), ("heldout.json", False)),
    **dict.fromkeys(("alpasim", "alpagym", "nurec"), (("run.json", True),)),
}
MAX_RUNS = 32  # so CYCLE_RUNS stays within the register's 2048 characters
PARAM_MAX = 2048  # run_catalog._PARAM_MAX: the register refuses a longer launch variable
FUNNEL = ("mined", "selected", "generated", "trained", "improved")
PHYSICALAI_AV = "physicalai-av"  # run_catalog.PHYSICALAI_AV
_UUID = re.compile("[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# cycle.json datasets: the dataset versions that the cycle read
_DATASET = {
    "kind": re.compile("[a-z][a-z0-9-]{0,31}"),
    "name": re.compile("[a-z0-9][a-z0-9_.-]{0,63}"),
    "version": re.compile("v[0-9]{3}"),
    "manifest_sha256": re.compile("[0-9a-f]{64}"),
}
DATASETS_MAX = 64
VARIANT_LINES = 5  # the non-variant samples that the plan names
_SAMPLE = re.compile(r"[A-Za-z0-9_.-]{1,200}")  # <clip_id>_<preset>: a plan line prints it
_CLIPGT = re.compile(r"clipgt-[A-Za-z0-9_.-]+")
_HELD = re.compile(r"is in the (validation|gold) set")
_CHANGE = re.compile(r"[A-Za-z0-9_.:/=@ -]{1,200}")  # a change of runs diff: <part>.<name>, or "harness"
DIFF_VERDICTS = ("attributable", "confounded", "no change", "not comparable")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
LOOP_VERDICT = {"PASS": "GO", "FAIL": "NO-GO"}  # nosec B105  # verdict words, no secret; an improve loop's overall verdict as a cycle's (PENDING: none yet)
_WORD = re.compile(r"[A-Za-z0-9_.-]{1,64}")  # a word that a plan line may print
# The fields of a rollout's review label (mining.py review_labels)
LABEL_KEYS = ("key", "launch", "rollout", "outcome", "mode", "fault", "video_s", "note", "trigger")


class Refused(ValueError):
    """Refused runs or records. The text is one line."""


# --- the runs of a cycle -------------------------------------------------------------------------------------------
def check_refs(words) -> list:
    """The runs as <stage>/<run-id>, in order and each once. Refuses other stages, none, or more than MAX_RUNS."""
    out = []
    for w in words:
        try:
            stage, rid = L.parse_run_ref(w)
        except ValueError as e:
            raise Refused(f"{str(w)[:80]!r}: {e}") from None
        if stage not in ROLES:
            raise Refused(f"{str(w)[:80]!r}: a run of {', '.join(ROLES)} as <stage>/<run-id>")
        out.append(f"{stage}/{rid}")
    out = list(dict.fromkeys(out))
    if not out:
        raise Refused("name the runs of the cycle (or its execution)")
    if len(out) > MAX_RUNS:
        raise Refused(f"{len(out)} runs: a cycle links at most {MAX_RUNS}")
    return out


def check_diff(text) -> dict | None:
    """DIFF of the CLI (`runs diff` of the evaluation batch) as {"changed", "verdict"}, or None."""
    if not text:
        return None
    try:
        d = json.loads(text)
    except ValueError:
        d = None
    ok = (
        isinstance(d, dict)
        and d.get("verdict") in DIFF_VERDICTS
        and isinstance(d.get("changed"), list)
        and all(isinstance(c, str) and _CHANGE.fullmatch(c) for c in d["changed"])
    )
    if not ok:
        raise Refused("DIFF: {changed: [...], verdict: attributable | confounded | no change | not comparable}")
    return {"changed": d["changed"], "verdict": d["verdict"]}


def _doc(run: dict, name: str) -> dict:
    d = run["files"].get(name)
    return d if isinstance(d, dict) else {}


def gate_of(run: dict) -> dict | None:
    """gate.json of a batch with a baseline (the relative gate), else None."""
    g = run["files"].get("gate.json") if run["stage"] == "alpasim-batch" else None
    return g if isinstance(g, dict) and isinstance(g.get("baseline"), dict) else None


def _ref(stage: str, value) -> str | None:
    try:
        s, rid = L.parse_run_ref(value, stage) if isinstance(value, str) else (None, None)
    except ValueError:
        return None
    return f"{s}/{rid}" if s == stage else None


def _base_of(run: dict) -> str | None:
    g = gate_of(run)
    return _ref("alpasim-batch", g["baseline"].get("run_id")) if g else None


def _mined(runs: list) -> set:
    """The batches that the failure sets of the runs were mined from."""
    return {
        _ref("alpasim-batch", (_doc(r, "failures.json").get("source") or {}).get("run"))
        for r in runs
        if r["stage"] == "flywheel-mine"
    }


def evaluations(runs: list, loop: str | None = None) -> list:
    """The named batches with a relative gate, but not the mined batch or a baseline: both can carry an older gate.
    In the Outer loop the mined batch is the evaluation."""
    mined = _mined(runs) if loop != "outer" else set()
    cands = [r for r in runs if gate_of(r) and not r.get("linked") and r["ref"] not in mined]
    bases = {_base_of(r) for r in cands}
    return [r for r in cands if r["ref"] not in bases]


def generated(run: dict) -> list:
    """The Transfer runs that a generate run started, as transfer/<run-id>."""
    jobs = _doc(run, "generate.json").get("jobs") if run["stage"] == GENERATE else None
    return [x for x in dict.fromkeys(_ref("transfer", j.get("run")) for j in _list(jobs) if isinstance(j, dict)) if x]


def links(runs: list, loop: str | None = None) -> list:
    """The runs that the read runs name and the cycle needs, read as "linked". A linked batch is never an evaluation,
    so the mined batch's gate is not followed, except in the Outer loop."""
    out = [_base_of(r) for r in evaluations(runs, loop)]
    for r in runs:
        if r["stage"] == "flywheel-review":
            out.append(_ref("flywheel-mine", _doc(r, "review.json").get("mine_run")))
        if r["stage"] == "flywheel-mine":
            out.append(_ref("alpasim-batch", (_doc(r, "failures.json").get("source") or {}).get("run")))
        out += generated(r)
    have = {r["ref"] for r in runs}
    return [x for x in dict.fromkeys(out) if x and x not in have]


def _one(runs: list, stage: str) -> dict | None:
    got = [r for r in runs if r["stage"] == stage]
    if len(got) > 1:
        raise Refused(f"{len(got)} {stage} runs ({', '.join(r['ref'] for r in got)}): a cycle has one")
    return got[0] if got else None


def _identity(rec: dict) -> str | None:
    i = rec.get("identity") if isinstance(rec.get("identity"), dict) else {}
    sha = i.get("sha256")
    return sha if isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha) else None


def _words(v) -> list:
    return [w for w in re.split(r"[\s,]+", v) if w] if isinstance(v, str) else []


def _full(rec: dict, req: dict, key: str) -> list:
    """The words of a request value. A value above REQUEST_VALUE_MAX is recorded as sha256:<hex>: then the runner's
    own param holds it."""
    v = req.get(key)
    if isinstance(v, str) and v.startswith("sha256:"):
        v = (rec.get("params") if isinstance(rec.get("params"), dict) else {}).get(key.lower())
    return _words(v)


def _list(v) -> list:
    return v if isinstance(v, list) else []


def _text(v) -> str | None:
    return v if isinstance(v, str) else None


def _word(v) -> str | None:
    """A value of a run-writable run.json that a plan line prints: one word, else None (no forged output line)."""
    return v if isinstance(v, str) and _WORD.fullmatch(v) else None


def _request(rec: dict) -> dict:
    """The launch variables of a run.json: its request's params, else the runner's own params (upper case)."""
    req = rec.get("request").get("params") if isinstance(rec.get("request"), dict) else None
    if isinstance(req, dict):
        return req
    params = rec.get("params") if isinstance(rec.get("params"), dict) else {}
    return {str(k).upper(): v for k, v in params.items()}


def _trained(run: dict) -> bool:
    """An AlpaSim run of the weights of an AlpaGym run (ALPAGYM_RUN, or its parent alpagym run)."""
    rec = _doc(run, "run.json")
    return bool(_request(rec).get("ALPAGYM_RUN")) or any(
        isinstance(p, dict) and p.get("stage") == "alpagym" for p in _list(rec.get("parents"))
    )


def _scene(s: dict) -> dict:
    return {
        "scene": s.get("scene"),
        "key": s.get("key"),
        "uuid": s.get("uuid"),
        "drives": _list(s.get("drives")),
        "sources": _list(s.get("sources")),
        "scenarios": _list(s.get("scenarios")),
        "training": s.get("training"),
        "held_out": _list(s.get("held_out"))[:1],
        "metrics": _list(s.get("metrics")),
        "failures": len(_list(s.get("failures"))),
    }


def _hits(result: dict) -> list:
    out = []
    for rank, h in enumerate(_list(result.get("hits")), 1):
        key = h.get("id") if isinstance(h, dict) else None
        p = L.parse_key("datalake", key) if isinstance(key, str) else None
        if not p or p["template"] != "clip":
            continue
        score = h.get("score")
        out.append(
            {
                "rank": rank,
                "key": key,
                "clip_id": p["clip_id"],
                "drive": p["drive_id"],
                "source": p["source"],
                "score": score if isinstance(score, (int, float)) and not isinstance(score, bool) else None,
            }
        )
    return out


def _gain(gate: dict | None) -> dict:
    """{metric: {baseline, candidate, delta, n, state}} of gate.json. delta is signed by the metric's direction
    (positive: the candidate is better)."""
    out = {}
    for m in _list((gate or {}).get("metrics")):
        if not (isinstance(m, dict) and isinstance(m.get("metric"), str)):
            continue
        rate = m.get("rate") if isinstance(m.get("rate"), dict) else {}
        delta = m.get("delta") if isinstance(m.get("delta"), dict) else {}
        out[m["metric"]] = {
            "baseline": rate.get("baseline"),
            "candidate": rate.get("candidate"),
            "delta": delta.get("mean"),
            "n": m.get("pairs"),
            "state": m.get("state"),
        }
    return out


def _finite(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def loop_verdict(run: dict) -> tuple:
    """(verdict word, gain, overall) of an improve loop's verdict run, with heldout.json's rows in place of the
    held-out ones, as pai ui reads them. delta is signed by the metric's direction. (None, {}, None) without one."""
    ver, held = _doc(run, "verdict.json"), _doc(run, "heldout.json")
    if ver.get("kind") != "verdict":
        return None, {}, None
    held = held if held.get("kind") == "heldout" else {}
    rows = [
        c
        for c in (
            *(c for c in _list(ver.get("criteria")) if not held or c.get("scope") != "heldout"),
            *_list(held.get("criteria")),
        )
        if isinstance(c, dict) and c.get("status") in VERDICT.STATUSES
    ]
    if not rows:
        return None, {}, None
    gain = {}
    for c in rows:
        if not isinstance(c.get("name"), str):
            continue
        m, b = _finite(c.get("measured")), _finite(c.get("baseline"))
        e = VERDICT.MC.entry(VERDICT.CONTRACT, c["metric"]) if isinstance(c.get("metric"), str) else None
        delta = None if m is None or b is None or not e else (m - b if e.get("direction") == "higher" else b - m)
        gain[c["name"]] = {
            "metric": c.get("metric"),
            "scope": c.get("scope"),
            "baseline": b,
            "candidate": m,
            "delta": delta,
            "n": c.get("n"),
            "state": c["status"],
        }
    overall = VERDICT.overall(rows, ver.get("scenes"))  # a scene that the trained run lost: NO-GO
    return LOOP_VERDICT.get(overall), gain, overall


def variant(sample: dict, keep: bool) -> tuple:
    """(counts, why not) of one Transfer sample as a variant toward a coverage target. Advisory: the verdict stays the
    gate's."""
    odd = sample.get("odd") if isinstance(sample.get("odd"), dict) else {}
    lost = sample.get("lost_object")
    why = (
        "not made"
        if sample.get("ok") is not True
        else "rejected by the quality gate"
        if sample.get("verdict") == "reject"
        else "no ODD check (a preset without odd, a free prompt, or no quality gate)"
        if not odd
        else "the observed ODD is not the intended one"
        if odd.get("match") is False
        else "the ODD was not observed"
        if odd.get("match") is not True
        else "lost a kept object"
        if lost is True
        else "the kept objects were not checked"
        if keep and lost is not False
        else None
    )
    return why is None, why


def keeps(rec: dict) -> bool:
    """True when the run asked for kept objects (KEEP_CLASSES)."""
    return bool(_request(rec if isinstance(rec, dict) else {}).get("KEEP_CLASSES"))


def build(runs: list, *, pipeline: str | None = None, diff: dict | None = None, loop: str | None = None) -> dict:
    """cycle.json (schema v1) from the runs, links() included. Refuses two gated batches (a cycle evaluates on one
    sealed set), a second run of a one-per-cycle stage, a review of another mine run, and nothing to record.
    With a training run, an AlpaSim run of untrained weights is a baseline. loop: "outer" for the scheduled Outer loop,
    else inner with a training run and meta without one."""
    if loop not in (None, "outer"):
        raise Refused(f"loop {str(loop)[:20]!r}: outer, or none (inner or meta from the runs)")
    by = {r["ref"]: r for r in runs}
    gated = evaluations(runs, loop)
    if len(gated) > 1:
        raise Refused(
            f"{len(gated)} batches with a baseline ({', '.join(r['ref'] for r in gated)}): a cycle is "
            "evaluated on one sealed set, so name one"
        )
    ev = gated[0] if gated else None
    gate = gate_of(ev) if ev else None
    if ev is None:
        diff = None
    mine, review_run, gym, imp = (_one(runs, s) for s in ("flywheel-mine", "flywheel-review", "alpagym", "improve"))
    failures = _doc(mine, "failures.json") if mine else None
    if failures is not None and not isinstance(failures.get("scenes"), list):
        raise Refused(f"{mine['ref']}: its failures.json is not one of flywheel mine")
    mined = _ref("alpasim-batch", ((failures or {}).get("source") or {}).get("run"))
    sim_bases = [r["ref"] for r in runs if gym and r["stage"] == "alpasim" and not _trained(r)]
    base = _base_of(ev) if ev else (sim_bases[0] if sim_bases else mined)
    role = {r["ref"]: ROLES[r["stage"]] for r in runs}
    role.update(dict.fromkeys(sim_bases, "baseline"))
    if mined in role and loop != "outer":  # the batch that the failures came from: the selection's source
        role[mined] = "selection"
    if base in role:
        role[base] = "baseline"

    baseline = None
    if base in by:
        rec = _doc(by[base], "run.json")
        p = rec.get("params") if isinstance(rec.get("params"), dict) else {}
        policy = {
            x["driver"] for x in _list(rec.get("results")) if isinstance(x, dict) and isinstance(x.get("driver"), str)
        }
        policy |= {p["driver"]} if isinstance(p.get("driver"), str) else set()  # one AlpaSim run's driver
        baseline = {
            "run": base,
            "harness_identity": _identity(rec),
            "policy": sorted(policy),
            "library": {
                "name": p.get("library"),
                "version": p.get("library_version"),
                "sha256": p.get("library_sha256"),
                "split_seal": p.get("split_seal"),
            }
            if p.get("library")
            else None,
        }

    failure_set = review = None
    if mine:
        failure_set = {
            "run": mine["ref"],
            "source": (failures.get("source") or {}).get("run"),
            "rules": (failures.get("rules") or {}).get("source"),
            "split": failures.get("split"),
            "scenes": [_scene(s) for s in failures["scenes"] if isinstance(s, dict)],
        }
    if review_run:
        rv = _doc(review_run, "review.json")
        if mine and rv.get("mine_run") != mine["ref"]:
            raise Refused(f"{review_run['ref']} reviews {str(rv.get('mine_run'))[:60]}, not {mine['ref']}")
        review = {
            "run": review_run["ref"],
            "mine_run": rv.get("mine_run"),
            "complete": rv.get("complete") is True,
            "kept": [x.get("key") for x in _list(rv.get("kept")) if isinstance(x, dict)],
            "dropped": [
                {"key": x.get("key"), "reason": x.get("reason")}
                for x in _list(rv.get("dropped"))
                if isinstance(x, dict)
            ],
            "undecided": _list(rv.get("undecided")),
            # as the review saved them (mining.py label_file)
            "labels": [{k: x.get(k) for k in LABEL_KEYS} for x in _list(rv.get("labels")) if isinstance(x, dict)],
        }
    searches = [
        {
            "run": r["ref"],
            **{k: _text(_doc(r, "result.json").get(k)) for k in ("query", "example")},
            "hits": _hits(_doc(r, "result.json")),
        }
        for r in runs
        if r["stage"] == "search-query"
    ]

    generation = []
    made_by = {t: r["ref"] for r in runs for t in generated(r)}  # a Transfer run -> the generate run that started it
    for r in runs:
        if r["stage"] != "transfer":
            continue
        keep = keeps(_doc(r, "run.json"))
        for s in _list(_doc(r, "summary.json").get("samples")):
            if isinstance(s, dict):
                counted, why = variant(s, keep)
                odd = s.get("odd") if isinstance(s.get("odd"), dict) else {}
                generation.append(
                    {
                        "run": r["ref"],
                        **({"generate": made_by[r["ref"]]} if r["ref"] in made_by else {}),
                        "sample": f"{s.get('clip_id')}_{s.get('preset')}",
                        "preset": s.get("preset"),
                        "clip": s.get("clip"),
                        "conditions": s.get("conditions"),
                        "verdict": s.get("verdict"),
                        "checks": {
                            "ok": s.get("ok"),
                            "guardrail": s.get("guardrail"),
                            "odd_match": odd.get("match"),
                            "lost_object": s.get("lost_object"),
                        },
                        "variant": {"counted": counted, "why": why},
                    }
                )

    training = None
    if gym:
        rec = _doc(gym, "run.json")
        req = _request(rec)
        training = {
            "run": gym["ref"],
            "status": _word(rec.get("status")),
            "identity": _identity(rec),
            "scenes": _full(rec, req, "SCENE_IDS")
            + [f"nurec:{x}" for x in _full(rec, req, "NUREC_RUN") + _full(rec, req, "NUREC_RUNS")],
            "reward": req.get("REWARD") or req.get("REWARD_FILE") or None,
            "overrides": req.get("ALPAGYM_OVERRIDES") or None,
        }

    batches = [r for r in runs if r["stage"] == "alpasim-batch" and role[r["ref"]] == "evaluation"]
    words = {
        r["ref"]: FW.evidence_verdict("alpasim-batch", r["files"].get("run.json"), r["files"].get("gates.json"))
        for r in batches
    }
    verdict = gate.get("verdict") if gate and gate.get("verdict") in FW.REL_VERDICTS else None
    # As alpasim_batch finish: FAILED leaves the evidence short, and absolute gates that are not PASS exit 3 whatever
    # the relative verdict
    if verdict and words.get(ev["ref"]) not in (None, *FW.REL_VERDICTS):
        verdict = "INCONCLUSIVE" if words[ev["ref"]] == "FAILED" else "NO-GO"
    gain, overall = _gain(gate), None
    if ev is None and imp:  # the improve loop's own verdict against the criteria declared before training
        verdict, gain, overall = loop_verdict(imp)
    evaluation = {
        "batches": [
            {"run": r["ref"], "baseline": base if r is ev else None, "verdict": words[r["ref"]]} for r in batches
        ],
        "runs": [r["ref"] for r in runs if r["stage"] == "alpasim" and role[r["ref"]] == "evaluation"],
        "gates": [ev["uri"] + "gate.json"] if ev else [],
        "verdict": verdict,
        "improve": {"run": imp["ref"], "overall": overall} if imp else None,
    }
    if not (failure_set or searches or generation or training or batches or evaluation["runs"] or imp):
        raise Refused("nothing to record: name the cycle's failure set, searches, generation, training or evaluation")
    dv = (diff or {}).get("verdict")
    return {
        "v": CYCLE_V,
        "cycle_id": None,
        "loop": loop or ("inner" if training else "meta"),
        "pipeline": pipeline or None,
        "runs": [{"run": r["ref"], "role": role[r["ref"]]} for r in runs],
        "changed": list((diff or {}).get("changed") or []),
        "attributable": None if dv is None else dv == "attributable",
        "diff": dv,
        "baseline": baseline,
        "selection": {"failure_set": failure_set, "review": review, "search_runs": searches, "pool_neighbours": []},
        "generation": generation,
        "training": training,
        "evaluation": evaluation,
        "gain": gain,
        "judgments": [review["run"]] if review else [],
    }


def edges(doc: dict) -> dict:
    """{"used": [refs], "produced": [refs]} of a cycle's runs, by role."""
    return {
        k: [r["run"] for r in doc["runs"] if r["role"] in roles]
        for k, roles in (("used", USED), ("produced", PRODUCED))
    }


def register_params(doc: dict) -> dict:
    """The register's launch variables. DRIVE names every drive of the cycle, so that pai data erase, find and
    erase-verify take the cycle with a drive. Refuses a value above PARAM_MAX characters."""
    fs = doc["selection"]["failure_set"]
    scenes = fs["scenes"] if fs else []
    nurec = sorted({s["key"].removeprefix("nurec:") for s in scenes if str(s.get("key")).startswith("nurec:")})
    drives = {d for s in scenes for d in s["drives"] if isinstance(d, str)}
    drives |= {h["drive"] for s in doc["selection"]["search_runs"] for h in s["hits"]}
    drives |= {d for g in doc["generation"] for d in clip_facts(g["clip"])["drive_ids"]}
    runs = [r["run"] for r in doc["runs"]]
    out = {k: " ".join(v) for k, v in (("CYCLE_RUNS", runs), ("NUREC_RUN", nurec), ("DRIVE", sorted(drives))) if v}
    for k, v in out.items():
        if len(v) > PARAM_MAX:
            raise Refused(
                f"{k}: {len(v.split())} values take {len(v)} characters, the register holds {PARAM_MAX}: "
                "split the cycle"
            )
    return out


def lines(doc: dict) -> list:
    """A cycle as text (R-CONF: run IDs, states, names and counts, no gain value)."""
    sel, ev, tr = doc["selection"], doc["evaluation"], doc["training"]
    b = doc["baseline"]
    out = [
        f"cycle ({doc['loop']} loop): {len(doc['runs'])} run(s)"
        + (f", pipeline {doc['pipeline']}" if doc["pipeline"] else "")
    ]
    if b:
        lib = b["library"]
        out.append(
            f"  baseline    {b['run']}"
            + (f" (library {_word(lib['name']) or '?'} v{_word(lib['version']) or '?'})" if lib else "")
        )
    fs, rv = sel["failure_set"], sel["review"]
    if fs:
        out.append(f"  selection   {fs['run']}: {len(fs['scenes'])} scene(s) with a failure")
    if rv:
        out.append(
            f"  review      {rv['run']}: kept {len(rv['kept'])}, dropped {len(rv['dropped'])}, undecided "
            f"{len(rv['undecided'])}"
            + (f", {len(rv['labels'])} rollout label(s)" if rv.get("labels") else "")
            + (", complete" if rv["complete"] else ", not complete")
        )
    out += [f"  search      {s['run']}: {len(s['hits'])} hit(s)" for s in sel["search_runs"]]
    out += [
        f"  generation  {r['run']}: {len({g['run'] for g in doc['generation'] if g.get('generate') == r['run']})} "
        "Transfer run(s) from the kept failures"
        for r in doc["runs"]
        if r["run"].startswith(GENERATE + "/")
    ]
    for run in dict.fromkeys(g["run"] for g in doc["generation"]):
        gs = [g for g in doc["generation"] if g["run"] == run]
        out.append(
            f"  generation  {run}: {len(gs)} sample(s), {sum(g['verdict'] == 'accept' for g in gs)} accepted, "
            f"{sum((g.get('variant') or {}).get('counted') is True for g in gs)} count as variants, "
            f"conditions recorded for {sum(g['conditions'] is not None for g in gs)}"
        )
        others = [g for g in gs if (g.get("variant") or {}).get("counted") is False]
        out += [
            f"    not a variant {g['sample'] if _SAMPLE.fullmatch(str(g['sample'])) else '?'}: {g['variant']['why']}"
            for g in others[:VARIANT_LINES]
        ]
        out += (
            [f"    … and {len(others) - VARIANT_LINES} more (cycle.json generation)"]
            if len(others) > VARIANT_LINES
            else []
        )
    if tr:
        out.append(f"  training    {tr['run']}: {tr['status'] or '-'}, {len(tr['scenes'])} scene(s)")
    out += [
        f"  evaluation  {x['run']}: {x['verdict'] or 'no verdict'}"
        + (f" (against {x['baseline']})" if x["baseline"] else "")
        for x in ev["batches"]
    ]
    out += [f"  evaluation  {r} (one AlpaSim run)" for r in ev["runs"]]
    imp = ev.get("improve") or {}
    if imp:
        out.append(
            f"  evaluation  {imp['run']}: the improve loop's verdict {_word(imp.get('overall')) or 'not read'}"
            + (
                " (its held-out criteria wait: flywheel verdict, then close again)"
                if imp.get("overall") == "PENDING"
                else ""
            )
        )
    what = "criterion" if imp and not ev["gates"] else "metric"
    out.append(
        f"  verdict     {ev['verdict'] or ('none yet' if imp else 'none (no batch with a baseline)')}; gain: "
        f"{len(doc['gain'])} {what}(s) (the values stay in cycle.json)"
    )
    if doc["diff"] is None:
        out.append("  changed     not compared (no batch with a baseline)")
    else:
        out.append(f"  changed     {len(doc['changed'])} ({', '.join(doc['changed']) or '-'}): {doc['diff']}")
    return out


# --- the records, the funnel ---------------------------------------------------------------------------------------
def check_cycle(doc) -> dict:
    """A cycle.json as close wrote it, with optional datasets, else Refused."""
    ok = (
        isinstance(doc, dict)
        and doc.get("v") == CYCLE_V
        and isinstance(doc.get("cycle_id"), str)
        and L.RUN_ID_RE.fullmatch(doc["cycle_id"])
        and doc.get("loop") in LOOPS
        and isinstance(doc.get("runs"), list)
        and isinstance(doc.get("selection"), dict)
        and isinstance(doc.get("generation"), list)
        and isinstance(doc.get("evaluation"), dict)
        and isinstance(doc.get("gain"), dict)
    )
    sel = doc.get("selection") if ok else None
    ok = ok and isinstance(sel.get("search_runs"), list) and all(isinstance(r, dict) for r in doc["runs"])
    ds = doc.get("datasets", []) if ok else None
    ok = (
        ok
        and isinstance(ds, list)
        and len(ds) <= DATASETS_MAX
        and all(
            isinstance(d, dict)
            and set(d) == set(_DATASET)
            and all(isinstance(d[k], str) and r.fullmatch(d[k]) for k, r in _DATASET.items())
            for d in ds
        )
    )
    if not ok:
        raise Refused("not a cycle.json of flywheel cycle close (v1)")
    return doc


def stages(doc: dict) -> dict:
    """{step: None (not run), True (passed) or False}. improved is None in the Outer loop: it has no change and no
    gain."""
    sel = doc["selection"]
    fs, rv, ss = sel.get("failure_set"), sel.get("review"), sel["search_runs"]
    hits = sum(len(_list(s.get("hits"))) for s in ss if isinstance(s, dict))
    gen, tr, verdict = doc["generation"], doc.get("training"), doc["evaluation"].get("verdict")
    return {
        "mined": None if not (fs or ss) else bool((fs and fs.get("scenes")) or hits),
        "selected": None if not (rv or ss) else bool((rv and rv.get("complete") and rv.get("kept")) or hits),
        "generated": None
        if not gen
        else any(
            isinstance(g, dict) and (g.get("checks") or {}).get("ok") and g.get("verdict") != "reject" for g in gen
        ),
        "trained": None if not tr else tr.get("status") == "SUCCEEDED",
        "improved": None if verdict is None or doc.get("loop") == "outer" else verdict == "GO",
    }


def funnel(docs: list) -> dict:
    """{step: {"ran": n, "passed": n}} over the cycles (stages())."""
    out = {s: {"ran": 0, "passed": 0} for s in FUNNEL}
    for d in docs:
        for s, v in stages(d).items():
            out[s]["ran"] += v is not None
            out[s]["passed"] += v is True
    return out


# --- the exports ---------------------------------------------------------------------------------------------------
def _facts(drives, clips, sources, split=None) -> dict:
    """The governance columns, so that a drive's erase and the split rules reach the row. Only PhysicalAI-AV data is
    redacted (NVIDIA states reasonable efforts to anonymize it). Any other row is unredacted (fail closed): a clip
    of the operator's drives can be unredacted without -c anonymise."""
    drives, clips, sources = sorted(set(drives)), sorted(set(clips)), sorted(set(sources))
    pii = "redacted" if sources == [PHYSICALAI_AV] and not drives else "unredacted"
    return {"drive_ids": drives, "clip_ids": clips, "sources": sources, "pii": pii, "split": split}


def clip_facts(uri) -> dict:
    """_facts of a sample's clip: a layout clip key in S3, or a PhysicalAI-AV clip on hf://."""
    if isinstance(uri, str) and uri.startswith("s3://"):
        key = uri[len("s3://") :].partition("/")[2]
        for bucket in ("datalake", "artifacts"):
            p = L.parse_key(bucket, key)
            if p and p.get("drive_id"):
                return _facts([p["drive_id"]], [p["clip_id"]] if p.get("clip_id") else [], [p["source"]])
    if isinstance(uri, str) and uri.startswith("hf://") and (m := _UUID.search(uri.lower())):
        return _facts([], [m.group(0)], [PHYSICALAI_AV])
    return _facts([], [], [])


def _scene_facts(s: dict) -> dict:
    held = next((m.group(1) for h in s.get("held_out") or [] if (m := _HELD.search(str(h)))), None)
    split = held or ("train" if s.get("training") is True else None)
    if _CLIPGT.fullmatch(str(s.get("key"))):  # an NVIDIA scene: PhysicalAI-AV, its artifact uuid
        return _facts([], [s["uuid"]] if s.get("uuid") else [], [PHYSICALAI_AV], split)
    return _facts(s.get("drives") or [], [], [], split)


def rows(kind: str, cycles: list) -> list:
    """The manifest rows of one export kind over the cycles."""
    if kind == L.FLYWHEEL_EXPORTS["policy"]:  # bin/flywheel.py export_policy (byo-models D3)
        raise Refused(f"{kind}: the kept failures of a review (export policy --review), not the cycle records")
    out = []
    for c in cycles:
        cid, verdict = c["cycle_id"], c["evaluation"].get("verdict")
        sign = {"GO": 1, "NO-GO": -1}.get(verdict, None if verdict is None else 0)
        if kind == "selector-pairs":
            for s in c["selection"]["search_runs"]:
                for h in _list(s.get("hits")):
                    out.append(
                        {
                            "cycle": cid,
                            "search_run": s.get("run"),
                            "query": s.get("query"),
                            "example": s.get("example"),
                            "clip_key": h.get("key"),
                            "rank": h.get("rank"),
                            "score": h.get("score"),
                            "verdict": verdict,
                            "gain_sign": sign,
                            **_facts([h.get("drive")], [h.get("clip_id")], [h.get("source")]),
                        }
                    )
        elif kind == "generator-prefs":
            for g in c["generation"]:
                out.append(
                    {
                        "cycle": cid,
                        "run": g.get("run"),
                        "sample": g.get("sample"),
                        "preset": g.get("preset"),
                        "clip": g.get("clip"),
                        "conditions": g.get("conditions"),
                        "sample_verdict": g.get("verdict"),
                        "checks": g.get("checks"),
                        "verdict": verdict,
                        "gain": c["gain"],
                        **clip_facts(g.get("clip")),
                    }
                )
        elif kind == "verifier-labels":
            fs, rv = c["selection"].get("failure_set"), c["selection"].get("review")
            if not (fs and rv):
                continue
            by = {s.get("key"): s for s in fs.get("scenes") or []}
            decided = [(k, "keep", None) for k in rv.get("kept") or []]
            decided += [(d.get("key"), "drop", d.get("reason")) for d in rv.get("dropped") or []]
            for key, human, reason in decided:
                s = by.get(key) or {"key": key}
                out.append(
                    {
                        "cycle": cid,
                        "review_run": rv.get("run"),
                        "mine_run": fs.get("run"),
                        "scene": s.get("scene"),
                        "key": key,
                        "intended": s.get("scenarios") or [],
                        "human": human,
                        "reason": reason,
                        "verifier": {"metrics": s.get("metrics") or [], "failures": s.get("failures")},
                        "labels": [x for x in _list(rv.get("labels")) if isinstance(x, dict) and x.get("key") == key],
                        **_scene_facts(s),
                    }
                )
        else:
            raise Refused(f"{kind!r}: one of {', '.join(L.FLYWHEEL_EXPORTS.values())}")
    return out


def check_since(text) -> str:
    if not (isinstance(text, str) and _DATE.fullmatch(text)):
        raise Refused(f"--since {str(text)[:20]!r}: a date YYYY-MM-DD")
    return text


def export_lines(kind: str, rows_: list, cycles: int, since: str) -> list:
    """An export as text (R-CONF: counts, PII classes and splits, no row value)."""
    pii = sorted({r["pii"] for r in rows_})
    splits: dict = {}
    for r in rows_:
        splits[r["split"] or "none"] = splits.get(r["split"] or "none", 0) + 1
    return [
        f"{kind}: {len(rows_)} row(s) from {cycles} cycle(s) since {since}; pii {', '.join(pii) or '-'}; split "
        + ", ".join(f"{k} {v}" for k, v in sorted(splits.items()))
    ]
