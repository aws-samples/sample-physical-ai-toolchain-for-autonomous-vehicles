#!/usr/bin/env python3
"""run_diff.py: what differs between two run.json records, and whether one change explains it. Standard library only,
Python 3.10 syntax, loaded by path (no sys.path change): `pai runs diff`, lib/bench.py and bin/flywheel.py gate share
it.
It uses the version rules of run_manifest.py identity, so that the diff and the hash agree on what a version is.
"""

from __future__ import annotations

import collections
import importlib.util
import re
from pathlib import Path


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RM = _load("_pai_run_diff_manifest", Path(__file__).resolve().parent / "run_manifest.py")
# As EXT_STAGE_RE of stacks/layout.py (not loaded here). Its models are its tool's output, not a choice of the run
_EXT_STAGE = re.compile(r"ext([1-8])-([a-z][a-z0-9-]{0,26})")
# An alpasim-batch's evaluation set (batch_record params). Batches on different sets are not comparable. A library
# batch without a scene set (its scene bytes are not all known) gives a note, not a refusal
EVAL_SET = (
    ("library", "name", "library"),
    ("library", "version", "library_version"),
    ("library", "sha256", "library_sha256"),
    ("scenes", "set_sha256", "scene_set_sha256"),
    ("split", "sha256", "split_sha256"),
    ("split", "set", "split_set"),
    ("split", "seal", "split_seal"),
)
EVAL_PARTS = ("library", "scenes", "split")
# A batch's launch results (results_summary:<run>), not a variable of the batch
RESULT_INPUTS = ("results_summary",)
# The operator's file or the Report job's copy: batch_sha256 holds its content
BATCH_NAME = "batch_file"
# One change, the deployed harness. code/scripts/ holds pins.env, so a pin change moves both digests. code is the git
# commit of a record without scripts_sha256, compared only when both know it (the Report job's code asset has no .git)
DEPLOYED = {("harness", "pins_sha256"), ("harness", "scripts_sha256"), ("code", "git_sha"), ("code", "git_dirty")}
# A harness candidate is a change apart from a deploy: the gate's pair must show them as two (HARNESS_PINS of
# stacks/sfn_runner/stages.py)
CANDIDATE = {("harness", "candidate"), ("request", "HARNESS")}
HARNESS = DEPLOYED | CANDIDATE  # a bench folds runs on another harness (lib/bench.py)


def identity_of(doc) -> dict | None:
    """The checked identity of a run.json ({"sha256", "complete", "unresolved"}), or None (docs/orchestration.md)."""
    i = doc.get("identity") if isinstance(doc, dict) else None
    if not (
        isinstance(i, dict)
        and isinstance(i.get("sha256"), str)
        and re.fullmatch(r"[0-9a-f]{64}", i["sha256"])
        and isinstance(i.get("complete"), bool)
    ):
        return None
    parts = i.get("unresolved") if isinstance(i.get("unresolved"), list) else []
    return {
        "sha256": i["sha256"],
        "complete": i["complete"],
        "unresolved": [p for p in parts if isinstance(p, str) and re.fullmatch(r"[a-z0-9_]{1,40}", p)],
    }


def identity_line(doc) -> str | None:
    """The identity in one line for a reader. None for a document that is not a run.json (a search's result)."""
    if not (isinstance(doc, dict) and doc.get("schema") == RM.SCHEMA):
        return None
    i = identity_of(doc)
    if i is None:
        return "identity: not recorded"
    state = "complete" if i["complete"] else f"incomplete (unresolved: {', '.join(i['unresolved']) or '?'})"
    return f"identity {i['sha256'][:12]}: {state}"


def _flat(v) -> str | None:
    return None if v is None else " ".join(map(str, v)) if isinstance(v, list) else str(v)


def _dict(m: dict, key: str) -> dict:
    return m[key] if isinstance(m.get(key), dict) else {}


def _inputs(m: dict) -> list[tuple[str, str, str]]:
    """(name, uri, version) of each input that is a variable of the run: not a file of its own folder or a result."""
    own, out = str(m.get("run_uri") or ""), []
    for e in RM._dicts(m.get("inputs")):
        name, uri = str(e.get("name") or ""), str(e.get("uri") or "")
        if not (own and uri.startswith(own)) and not name.startswith(RESULT_INPUTS):
            out.append((name, uri, RM._input_row(e)[0][1]))
    return out


def _facts(m: dict) -> dict:
    """The compared fields of one run.json, part -> {name: value}. request is None when the record has none."""
    req = m.get("request") if isinstance(m.get("request"), dict) else None
    harness, code, compute, params = (_dict(m, k) for k in ("harness", "code", "compute", "params"))
    batch = m.get("stage") == "alpasim-batch"
    gpus = collections.Counter(str(g.get("name") or "?") for g in RM._dicts(compute.get("gpus")))
    return {
        "request": None if req is None else dict(req.get("params") if isinstance(req.get("params"), dict) else {}),
        "harness": {
            k: harness.get(k)
            for k in ("pins_sha256", "scripts_sha256", "alpasim_patches", "metric_contract", "candidate")
        },
        "code": {k: code.get(k) for k in ("git_sha", "git_dirty")},
        "params": {
            k: v for k, v in params.items() if not (batch and (k == BATCH_NAME or k in {p for _, _, p in EVAL_SET}))
        },
        "models": dict(RM._model_row(x)[0] for x in RM._dicts(m.get("models"))),
        "components": {
            r[0]: f"{r[1]} {r[2]}".strip() for r, _ in map(RM._component_row, RM._dicts(code.get("components")))
        },
        "images": {r[0].split("@sha256:")[0]: r[1] for r, _ in map(RM._image_row, RM._dicts(m.get("containers")))},
        "instance_type": compute.get("instance_type"),
        "gpus": ", ".join(f"{n}x {g}" for g, n in sorted(gpus.items())) or None,
        **{part: {name: params.get(p) for q, name, p in EVAL_SET if q == part and batch} for part in EVAL_PARTS},
    }


def diff_records(a: dict, b: dict) -> dict:
    """What differs between two run.json records, and whether one change explains it.

    rows: {part, name, a, b, role}, one per changed field. role: change (a variable), follows (set by the request or the
    harness: a change when neither changed or a side has no request) or set (the evaluation set or the metric
    contract). verdict: not comparable (another stage or set), no change, attributable (1 change) or confounded. line
    says it for a reader. A deploy and a harness candidate are two changes."""
    fa, fb = _facts(a), _facts(b)
    rows: list[dict] = []

    def add(part: str, name: str, va, vb, role: str) -> None:
        rows.append({"part": part, "name": name, "a": _flat(va), "b": _flat(vb), "role": role})

    def each(part: str, da: dict, db: dict, role) -> None:
        for k in sorted(set(da) | set(db)):
            if da.get(k) != db.get(k):
                add(part, k, da.get(k), db.get(k), role(k) if callable(role) else role)

    both_req = fa["request"] is not None and fb["request"] is not None
    if both_req:
        each("request", fa["request"], fb["request"], "change")
    elif fa["request"] is not None or fb["request"] is not None:  # what one run was asked is not known
        add("request", "", *("recorded" if f["request"] is not None else None for f in (fa, fb)), "change")
    each(
        "harness",
        fa["harness"],
        fb["harness"],
        lambda k: "set" if k == "metric_contract" else "follows" if k == "alpasim_patches" else "change",
    )
    no_commit = []  # sides whose code is not known (no git commit)
    if not (fa["harness"]["scripts_sha256"] and fb["harness"]["scripts_sha256"]):
        no_commit = [s for s, f in (("a", fa), ("b", fb)) if not f["code"]["git_sha"]]
        if not no_commit:
            each("code", fa["code"], fb["code"], "change")
    each("params", fa["params"], fb["params"], "follows")
    ia, ib = _inputs(a), _inputs(b)
    count = collections.Counter(n for n, _, _ in ia) | collections.Counter(n for n, _, _ in ib)
    key = lambda n, u: n if n and count[n] == 1 else f"{n or '-'} {u}"  # a repeated name: alpasim_patch, one per patch
    ka, kb = ({key(n, u): (u, v) for n, u, v in xs} for xs in (ia, ib))
    for k in sorted(set(ka) | set(kb)):
        if ka.get(k) != kb.get(k):
            same_uri = k in ka and k in kb and ka[k][0] == kb[k][0]  # another version: the data changed in place
            add("inputs", k, ka.get(k) and list(ka[k]), kb.get(k) and list(kb[k]), "change" if same_uri else "follows")
    for part in ("models", "components", "images"):
        each(part, fa[part], fb[part], "follows")
    for name in ("instance_type", "gpus"):  # only when both runs know it (no IMDS, no nvidia-smi: unknown)
        if fa[name] and fb[name] and fa[name] != fb[name]:
            add("compute", name, fa[name], fb[name], "change" if name == "instance_type" else "follows")
    no_scenes = [
        s
        for s, f in (("a", fa), ("b", fb))  # only a library batch records a scene set
        if f["library"].get("name") and not f["scenes"].get("set_sha256")
    ]
    for part in EVAL_PARTS:
        if part == "scenes" and no_scenes:
            continue
        each(part, fa[part], fb[part], "set")

    seen = {(r["part"], r["name"]) for r in rows}
    # Without both requests (an alpasim-batch, an older run.json), a param or an input can be what the operator asked
    explained = both_req and (bool(seen & HARNESS) or any(p == "request" for p, _ in seen))
    gpus_follow = ("compute", "instance_type") in seen  # the GPUs come with the instance type
    stage = a.get("stage")
    trained = stage == b.get("stage") and isinstance(stage, str) and bool(_EXT_STAGE.fullmatch(stage))
    for r in rows:
        if r["role"] == "follows" and not explained and not (r["name"] == "gpus" and gpus_follow):
            if not (trained and r["part"] == "models"):  # an external tool's output, never the cause
                r["role"] = "change"

    # <x>_sha256 next to a changed <x> hashes the same choice: it follows. PRESET_FILES follows a changed PRESET when it
    # only adds or drops names. Another form (sha256:<hex> of a long value) hides the names: a change, unless the other
    # run has no files
    def files(f: dict) -> dict | None:
        v = (f["request"] or {}).get("PRESET_FILES")
        if v is None:
            return {}
        entries = [x.split("=", 1) for x in v.split(",")] if isinstance(v, str) else [[]]
        if not all(len(e) == 2 and re.fullmatch(r"[0-9a-f]{64}", e[1]) for e in entries):
            return None
        return dict(entries)

    fia, fib = files(fa), files(fb)
    same_bytes = {} in (fia, fib) or (
        fia is not None and fib is not None and all(fia[n] == fib[n] for n in set(fia) & set(fib))
    )
    for r in rows:
        if r["part"] != "request":
            continue
        if r["name"].endswith("_sha256") and ("request", r["name"][:-7]) in seen:
            r["role"] = "follows"
        elif r["name"] == "PRESET_FILES" and ("request", "PRESET") in seen and same_bytes:
            r["role"] = "follows"
    changes = list(
        dict.fromkeys(
            "harness candidate"
            if (r["part"], r["name"]) in CANDIDATE
            else "harness"
            if (r["part"], r["name"]) in DEPLOYED
            else ".".join(filter(None, (r["part"], r["name"])))
            for r in rows
            if r["role"] == "change"
        )
    )
    sets = [f"{r['part']}.{r['name']}" for r in rows if r["role"] == "set"]
    if a.get("stage") != b.get("stage"):
        verdict, line = "not comparable", f"not comparable: different stage ({a.get('stage')}, {b.get('stage')})"
    elif sets:
        what = (
            "metric contract"
            if sets == ["harness.metric_contract"]
            else "scene set"
            if sets == ["scenes.set_sha256"]
            else "evaluation set"
        )
        verdict, line = "not comparable", f"not comparable: different {what} ({', '.join(sets)})"
    elif not changes:
        verdict, line = "no change", "no change: the same request, harness, inputs, params and compute"
    elif len(changes) == 1:
        verdict, line = "attributable", f"attributable: yes (1 change: {changes[0]})"
    else:
        verdict, line = "confounded", f"confounded: {len(changes)} changes ({', '.join(changes)})"
    notes = [f"{side}: no git commit recorded: the code of the two runs is not compared" for side in no_commit]
    notes += [
        f"WARNING: {side}: no scene set recorded (a library batch whose scene bytes are not all known): "
        "the sha256 of the scenes of the two batches is not compared"
        for side in no_scenes
    ]
    for side, m in (("a", a), ("b", b)):
        i = identity_of(m)
        if i and not i["complete"]:
            notes.append(
                f"{side}: identity incomplete (unresolved: {', '.join(i['unresolved']) or '?'}): an equal "
                "value there can hide a change"
            )
        elif not i:
            notes.append(f"{side}: no identity in its run.json: only the recorded fields are compared")
    sides = {
        s: {
            "stage": m.get("stage"),
            "run_id": m.get("run_id"),
            "status": m.get("status"),
            "identity": identity_of(m),
            "identity_line": identity_line(m),
        }
        for s, m in (("a", a), ("b", b))
    }
    return {**sides, "rows": rows, "changes": changes, "verdict": verdict, "line": line, "notes": notes}
