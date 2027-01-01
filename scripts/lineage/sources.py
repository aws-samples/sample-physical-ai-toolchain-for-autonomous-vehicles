#!/usr/bin/env python3
"""sources.py: where a run's data came from, for R-CONF (no PhysicalAI-AV result value in a CLI read) and the split.
Standard library only, Python 3.9 syntax, loaded by path so that every reader uses one rule.

PhysicalAI-AV forms (each form that the runners and the dataset import write):
  - the word physicalai-av, with no letter or digit beside it: a source, a drive ID physicalai-av-<uuid>, the
    register's dataset physicalai-av@<rev>, the Transfer clip name clip:source_physicalai-av_drive_id_…, and every
    key, catalogue record, search hit or saved set that holds one;
  - NVIDIA's Hugging Face datasets hf://datasets/nvidia/PhysicalAI-… and their cache/hf/ folders;
  - a clip named by its UUID (clip:<uuid>) and an NVIDIA scene (clipgt-<uuid>).
An S3 URI is judged by its key: a bucket name is no source.

The walk follows data, not a parent that gives a model or only records (NOT_DATA). It fails closed: a failed read, a
bad record, a run with neither record, or more than MAX_DEPTH levels or MAX_RUNS runs make the walk confidential.
"""

from __future__ import annotations

import re

PHYSICALAI_AV = "physicalai-av"
MAX_DEPTH = 8  # levels of ancestors that the walk follows
MAX_RUNS = 128  # runs that one walk reads
# Parents that give a model or only records, not data
NOT_DATA = ("alpagym", "alpamayo-export", "autolabel-train", "flywheel-candidate")

_ULID = "[0-7][0-9a-hjkmnp-tv-z]{25}"
_UUID = "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_RUN_ID = re.compile(_ULID)
_STAGE = re.compile(r"[a-z0-9][a-z0-9-]{0,40}")
_UUID_RE = re.compile(_UUID)
# (name, key pattern with the source's run ID as group 1, source bucket, the run folders it copies from, copies data).
# lib/runs.py shows the steps in the lineage
SYNC_NCORE = ("transfer", "cosmos3")  # bin/recording.sh sync-ncore: launch transfer or launch cosmos3-transfer
COPY_STEPS = (
    # ncore-export: the NCore run of the operator's recording (the keys of the restricted bucket's ncore/)
    (
        "ncore-export",
        re.compile(r"ncore/source=[a-z0-9-]{1,32}/drive_id=[a-z0-9-]{1,63}/run_id=([0-9a-hjkmnp-tv-z]{26})/.*"),
        "restricted",
        ("ncore",),
        True,
    ),
    # sync-ncore: the NCore variant of a Transfer or Cosmos 3 run
    ("sync-ncore", re.compile(rf"datasets/ncore/[A-Za-z0-9._-]{{1,128}}/({_ULID})/.*"), "artifacts", SYNC_NCORE, True),
    # an Alpamayo export's driver, copied for AlpaSim: a model
    ("export", re.compile(rf"models/alpasim/alpamayo-edge/({_ULID})/.*"), "artifacts", ("alpamayo-export",), False),
)
# The register's dataset of a sync-ncore copy (_folder_dataset of run_catalog.py)
_DATASET_COPY = re.compile(rf"ncore/[A-Za-z0-9._-]{{1,128}}@({_ULID})")
_TOKEN = re.compile(r"(?<![a-z0-9])physicalai-av(?![a-z0-9])")
_HF = ("datasets/nvidia/physicalai-", "datasets--nvidia--physicalai-")
_NAMED_CLIP = re.compile(rf"(?<![a-z0-9])(?:clip:|clipgt-){_UUID}")
_SOURCE_KEY = re.compile(r"(?:^|/)source=([a-z0-9][a-z0-9-]{1,31})/drive_id=([a-z0-9][a-z0-9-]{2,62})(?:/|$)")
_RUN_FOLDER = re.compile(
    rf"(?:^|/)runs/stage=([a-z0-9][a-z0-9-]{{0,40}})/dt=[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}/"
    rf"run_id=({_ULID})/"
)
_NUREC_SCENE = re.compile(rf"nurec:({_ULID})(?::last|:repackaged)?")
# NVIDIA_SCENES stands for the scenes when run.json has none (the runner's copy of the scene list failed)
NVIDIA_SCENE_STAGES = ("alpasim", "alpagym")
NVIDIA_SCENES = "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
# A param that every run of those runners records (run_alpasim.sh driver, run_alpagym.sh experiment), and the params
# of an operator's own scene (run_alpagym.sh)
_RUNNER_PARAMS = ("driver", "experiment")
_OWN_SCENE_PARAMS = ("nurec_runs", "local_usdz_dir")
_LISTS = ("sources", "drive_ids", "clip_ids", "scene_ids", "parents")


def _key(value: str) -> str:
    """The key of an S3 URI (its bucket name is no source), else the value; lower case."""
    v = value.strip().lower()
    return v[5:].partition("/")[2] if v.startswith("s3://") else v


def confidential_source(value) -> bool:
    """Whether a value names PhysicalAI-AV data in a form of the module docstring. A value that is not text does not."""
    if not isinstance(value, str) or not value:
        return False
    v = _key(value)
    return bool(_TOKEN.search(v) or _NAMED_CLIP.search(v)) or any(h in v for h in _HF)


# A phase label can name the dataset and clip that it reads. The log keeps the names, run.json does not (label)
_HF_NAME = re.compile(
    r"datasets--nvidia--physicalai-[a-z0-9._-]*(?:/snapshots/[0-9a-f]{40})?"
    r"|(?:hf://)?(?:(?:https?://)?huggingface\.co/)?(?:datasets/)?nvidia/physicalai-[a-z0-9._-]*(?:@[0-9a-f]{7,40})?",
    re.IGNORECASE,
)
_ANY_UUID = re.compile(_UUID, re.IGNORECASE)


def label(text: str) -> str:
    """A phase label for run.json: a PhysicalAI HF dataset becomes <dataset>, a clip or scene UUID <id>."""
    return _ANY_UUID.sub("<id>", _HF_NAME.sub("<dataset>", text))


def copy_source(value) -> tuple[tuple, str] | None:
    """(run folders, run ID) of the source of a data copy step's key or of a register dataset ncore/<seq>@<run>."""
    if not isinstance(value, str):
        return None
    key = value[5:].partition("/")[2] if value.startswith("s3://") else value
    for _name, pattern, _bucket, folders, data in COPY_STEPS:
        m = pattern.fullmatch(key)
        if m and data:
            return folders, m.group(1)
    m = _DATASET_COPY.fullmatch(value)
    return (SYNC_NCORE, m.group(1)) if m else None


def source_drive(value) -> tuple[str, str] | None:
    """(source, catalogue drive ID) of a key or an S3 URI under source=<s>/drive_id=<d>/, else None."""
    m = _SOURCE_KEY.search(_key(value)) if isinstance(value, str) else None
    return (m.group(1), m.group(2)) if m else None


def _strs(v) -> list:
    return [x for x in v if isinstance(x, str)] if isinstance(v, list) else []


def _register_ok(reg, run_id: str) -> bool:
    return (
        isinstance(reg, dict)
        and not reg.get("_unreadable")
        and reg.get("run_id") == run_id
        and all(reg.get(k) is None or isinstance(reg.get(k), list) for k in _LISTS)
        and (reg.get("dataset") is None or isinstance(reg.get("dataset"), str))
    )


def _run_json_ok(doc, run_id: str, given: bool) -> bool:
    if not isinstance(doc, dict) or doc.get("_unreadable"):
        return False
    if not given and doc.get("run_id") not in (None, run_id):  # a run.json is the run's claim: it names its run
        return False
    return (
        all(doc.get(k) is None or isinstance(doc.get(k), list) for k in ("inputs", "parents", "scenarios"))
        and all(isinstance(e, dict) for k in ("inputs", "parents", "scenarios") for e in doc.get(k) or [])
        and (doc.get("params") is None or isinstance(doc.get("params"), dict))
    )


def _holds(got, stage: str) -> bool:
    """Whether a read found the run in this folder: its run.json, or a register record that names this stage."""
    reg, doc = got or (None, None)
    return doc is not None or (isinstance(reg, dict) and reg.get("stage") == stage)


def _foreign_scene(entry, run_id: str = "", doc=None) -> bool:
    """Whether a run.json input is a scene file (scene_usdz) that the walk cannot follow: it counts as NVIDIA data (as
    alpasim_batch._scene_withheld does for a batch). An NVIDIA scene copied under runs/ has an <artifact-uuid>.usdz name
    that confidential_source does not find."""
    if not isinstance(entry, dict) or entry.get("name") != "scene_usdz":
        return False
    key = _key(str(entry.get("uri") or ""))
    m = _RUN_FOLDER.match(key)  # at the key's root: not a runs/ folder copied deeper
    return not (m and (m.group(1) == "nurec" or _route_b_scene(key, m, run_id, doc)))


def _route_b_scene(key: str, m: re.Match, run_id: str, doc) -> bool:
    """Whether the scene file is this AlpaSim run's own route b scene (scripts/route_b_scene.py), with its
    transfer_auto_run among its cosmos3 parents, which the walk follows."""
    params = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
    auto = str(params.get("transfer_auto_run") or "")
    return bool(
        m.group(1) == "alpasim"
        and m.group(2) == run_id
        and key[m.end() :] == "scene/scene.usdz"
        and _RUN_ID.fullmatch(auto)
        and any(p.get("stage") == "cosmos3" and p.get("run_id") == auto for p in doc.get("parents") or [])
    )


def _nvidia_scenes(doc: dict, params: dict, reg) -> bool:
    """Whether an AlpaSim or AlpaGym run ran NVIDIA scenes: a suite, a clipgt- ID, or a run with no scene of its own
    (it runs the default scenes)."""
    raw = params.get("scene_ids")
    scene_ids = [s for s in (re.split(r"[,\s]+", raw) if isinstance(raw, str) else _strs(raw)) if s]
    if params.get("suite") or any(s.lower().startswith("clipgt-") for s in scene_ids):
        return True
    data_parents = [p for p in doc.get("parents") or [] if p.get("stage") not in NOT_DATA] + [
        p for p in _strs((reg or {}).get("parents")) if p.partition("/")[0] not in NOT_DATA
    ]
    own = (
        scene_ids
        or any(params.get(k) for k in _OWN_SCENE_PARAMS)
        or any(e.get("name") == "scene_usdz" for e in doc.get("inputs") or [])
        or isinstance(doc.get("scenarios"), list)
        or data_parents
        or _strs((reg or {}).get("sources"))
    )
    return not own and any(params.get(k) for k in _RUNNER_PARAMS)


def _node(stage, run_id: str, depth: int, read, given) -> tuple[dict, list]:
    """One run of the walk and its parents. stage: a run folder, or a tuple of a copy step's folders: the first that
    holds the run, else the first (no record: fail closed)."""
    folders = stage if isinstance(stage, tuple) else (stage,)
    node = {
        "run": f"{folders[0] if folders else stage}/{run_id}",
        "depth": depth,
        "read": True,
        "ok": True,
        "why": None,
        "sources": [],
        "drive_ids": [],
        "inputs": [],
        "licence": False,
    }
    if not (
        folders
        and all(isinstance(s, str) and _STAGE.fullmatch(s) for s in folders)
        and isinstance(run_id, str)
        and _RUN_ID.fullmatch(run_id)
    ):
        return {**node, "ok": False, "why": "not a run of the layout (stage and ULID run ID)"}, []
    try:
        stage, got = folders[0], read(folders[0], run_id)
        for s in folders[1:]:
            if _holds(got, stage):
                break
            other = read(s, run_id)
            if _holds(other, s):
                stage, got = s, other
    except Exception as e:  # noqa: BLE001  fail closed: a read that fails
        return {**node, "ok": False, "why": f"its records did not read ({type(e).__name__})"}, []
    node["run"] = f"{stage}/{run_id}"
    if got is None and given is None:  # this caller does not read that bucket: the key that led here names its source
        return {**node, "read": False}, []
    reg, doc = got or (None, None)
    if given is not None:
        doc = given
    if reg is not None and not _register_ok(reg, run_id):
        return {**node, "ok": False, "why": "its register record does not read"}, []
    if doc is not None and not _run_json_ok(doc, run_id, given is not None):
        return {**node, "ok": False, "why": "its run.json does not read"}, []
    if reg is None and doc is None:
        return {**node, "ok": False, "why": "it has no register record and no run.json"}, []
    sources, drives, inputs, parents = set(), set(), [], []
    if reg:
        sources.update(_strs(reg.get("sources")))
        drives.update(_strs(reg.get("drive_ids")))
        inputs += _strs(reg.get("clip_ids")) + _strs(reg.get("scene_ids")) + _strs([reg.get("dataset")])
        parents += [tuple(p.split("/", 1)) for p in _strs(reg.get("parents")) if "/" in p]
    batch = False
    if doc:
        for e in doc.get("inputs") or []:
            inputs += _strs([e.get("name"), e.get("uri")])
        params = doc.get("params") or {}
        if _UUID_RE.fullmatch(str(params.get("clip_id") or "")):
            inputs.append(f"clip:{params['clip_id']}")
        node["licence"] = bool(params.get("data_licence"))
        if stage in NVIDIA_SCENE_STAGES and _nvidia_scenes(doc, params, reg):
            inputs.append(NVIDIA_SCENES)  # fail closed: NVIDIA scenes, also without their inputs in run.json
        if stage in NVIDIA_SCENE_STAGES and any(_foreign_scene(e, run_id, doc) for e in doc.get("inputs") or []):
            inputs.append(NVIDIA_SCENES)  # fail closed: a scene file that no NuRec run of this pipeline made
        parents += [(p.get("stage"), p.get("run_id")) for p in doc.get("parents") or []]
        # A library batch: its scenes are its data (its launches ran the same scenes)
        batch = isinstance(doc.get("scenarios"), list)
        inputs += _strs([sc.get("scene") for sc in doc.get("scenarios") or []])
    for v in inputs:
        k = _key(v)
        got = source_drive(k)
        if got:
            sources.add(got[0])
            drives.add(got[1])
        m = _RUN_FOLDER.search(k)
        if m:
            parents.append((m.group(1), m.group(2)))
        m = _NUREC_SCENE.fullmatch(v.strip())
        if m:
            parents.append(("nurec", m.group(1)))
        src = copy_source(v)
        if src:
            parents.append(src)
    node.update(sources=sorted(sources), drive_ids=sorted(drives), inputs=inputs)
    follow = [
        (s, r)
        for s, r in parents
        if isinstance(s, (str, tuple)) and isinstance(r, str) and s not in NOT_DATA and not (batch and s == "alpasim")
    ]
    return node, list(dict.fromkeys(follow))


def ancestors(stage: str, run_id: str, read, *, doc=None) -> list:
    """The run, then the runs that its data came from, breadth first: one node dict per run (the keys of _cut).

    read(stage, run_id) -> (register record, run.json), each None when absent. read returns None when the caller does
    not read that stage's bucket, and raises when a read fails. doc: the run.json that the caller has read."""
    nodes, seen = [], {(stage, run_id)}
    level, depth = [(stage, run_id, doc)], 0
    while level:
        if depth > MAX_DEPTH:
            return nodes + [
                {**_cut(s, r, depth), "why": f"more than {MAX_DEPTH} levels of ancestors"} for s, r, _ in level
            ]
        nxt = []
        for s, r, given in level:
            if len(nodes) >= MAX_RUNS:
                return nodes + [{**_cut(s, r, depth), "why": f"more than {MAX_RUNS} runs to read"}]
            node, parents = _node(s, r, depth, read, given)
            nodes.append(node)
            for p in parents:
                if p not in seen:
                    seen.add(p)
                    nxt.append((p[0], p[1], None))
        level, depth = nxt, depth + 1
    return nodes


def _cut(stage, run_id: str, depth: int) -> dict:
    name = stage[0] if isinstance(stage, tuple) and stage else stage  # a copy step's source: its first folder
    return {
        "run": f"{name}/{run_id}",
        "depth": depth,
        "read": False,
        "ok": False,
        "why": None,
        "sources": [],
        "drive_ids": [],
        "inputs": [],
        "licence": False,
    }


def reason(nodes) -> str | None:
    """Why the runs of a walk are PhysicalAI-AV data (fail closed: a run that does not read counts), or None for
    operator data."""
    resolved, hint = False, None
    for n in nodes:
        if not n["ok"]:
            return f"{n['run']}: {n['why']}"
        hit = next((x for x in n["inputs"] + n["drive_ids"] if confidential_source(x)), None)
        if hit:
            return f"{n['run']} read {hit[:160]}"
        if PHYSICALAI_AV in n["sources"]:
            return f"{n['run']} read PhysicalAI-AV data (its register record)"
        resolved = resolved or bool(n["sources"])
        hint = hint or (n["run"] if n["licence"] else None)
    if hint and not resolved:
        return f"{hint} has a data_licence note, and no run that its data came from names a source"
    return None
