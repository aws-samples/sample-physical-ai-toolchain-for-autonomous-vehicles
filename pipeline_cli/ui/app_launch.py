"""The launches and checks: setup checks, the launch form, the Ingest upload, Search and saved searches, and Cancel."""

from __future__ import annotations

import functools
import json
import os
import re
import shlex
import sys
from typing import NamedTuple
from pipeline_cli.core import aws as core_aws, hints, prefixes
from pipeline_cli.core.env import Env
from pipeline_cli.core.errors import BadKey, Forbidden, NotDeployed, NotFound
from pipeline_cli.lib import cache, ingest, launch as lib_launch, search as lib_search
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import sources as lib_sources
from pipeline_cli.lib import readiness as lib_readiness
from pipeline_cli.lib.jobs import QUEUES
from pipeline_cli.lib.runs import (
    RECORDLESS,
    STOP_LAUNCHER,
    batch_limits,
    deployment_guards,
    name_time,
    run_step,
    stage_limits,
    where_of,
)
from pipeline_cli.ui.common import (
    QS,
    ROOT,
    _CTRL,
    _REGION_PAT,
    _inputs,
    as_profile,
    aws_profile,
    layout,
    pins,
    repo,
    stages,
    step_word,
)
from pipeline_cli.ui.checks import check_result
from pipeline_cli.ui.launches import CHECKS, CHECK_TIMEOUT_S
from pipeline_cli.ui.app_common import (
    ALPASIM_REPO,
    CURATOR_REPO,
    NUREC_REPOS,
    EXTRA_STEPS,
    FREE_FORM_COPY,
    IMPROVE_ENV,
    NAMED_REFUSED,
    PIN_WAITS,
    RELAUNCH_FREE_FORM,
    RELAUNCH_NAMED_INPUTS,
    STAGE_GATES,
    STATIC,
    STEPS,
    STEP_DIRS,
    _NUREC_SCENE,
    _launch_cmd,
    _placeholder,
    alpasim_cache_tags,
    throttle_text,
)
from pipeline_cli.ui.results_data import SEARCH_QUICK, tag_label
from pipeline_cli.ui.results_nurec import RUN_LINES
from pipeline_cli.ui.results_words import AB, _BUCKET_NAME, _clean


_TYPES = re.compile(r"^[a-z0-9-]+\.[a-z0-9-]+( [a-z0-9-]+\.[a-z0-9-]+){0,9}$")


# Keys whose stages.FORMATS form a stage narrows. NuRec trains on one lidar or none (stages.LIDAR_ONE): validate_params
# refuses the comma list that the format lets through
FORM_ONE = {("nurec", "LIDAR"): (r"[A-Za-z0-9_]+", "One lidar ID, or none: NuRec trains on one lidar, never a list")}
# Clip-list keys without a format: how to write them and the limit. stages.py _clip_list and each stage's checks decide
CLIP_LISTS = {
    # CLIPS locations as stages.check_locations
    ("transfer", "CLIPS"): "S3 URIs of videos in the artifacts bucket or the data lake's clips/, separated by spaces",
    ("cosmos3", "CLIPS"): "S3 URIs of videos under the artifacts bucket's "
    + " or ".join(stages.COSMOS3_CLIP_PREFIXES)
    + ", separated by spaces",
    ("cosmos3-transfer", "CLIPS"): "S3 URIs of videos under the artifacts bucket's "
    + " or ".join(stages.COSMOS3_CLIP_PREFIXES)
    + f", separated by spaces; clips x presets up to {stages.COSMOS3_XFER_MAX_SAMPLES}",
    ("alpamayo-export", "EVAL_CLIPS"): f"PhysicalAI-AV clip UUIDs separated by spaces, at most "
    f"{stages.ALPAMAYO_EXPORT_MAX_EVAL_CLIPS}",
    ("autolabel-train", "TRAIN_CLIPS"): f"PhysicalAI-AV clip UUIDs separated by spaces, at most "
    f"{stages.AUTOLABEL_MAX_TRAIN_CLIPS}, with EVAL_CLIPS",
    ("autolabel-train", "EVAL_CLIPS"): f"PhysicalAI-AV clip UUIDs separated by spaces, at most "
    f"{stages.AUTOLABEL_MAX_EVAL_CLIPS}, none of them in TRAIN_CLIPS",
}

# Browse (GET /api/lookup) reads only what the page already reads, and gives only values that the field takes
# (_LOOKUP_VALUE, no '..'). Works read-only too
LOOKUP_MAX = 50
# Search's setup inputs: kind -> (setup field, data lake prefix). Key names only
SETUP_LOOKUPS = {
    "search-source": ("source", "clips/"),
    "search-vehicle": ("vehicle", "catalog/vehicles/"),
    "search-rig": ("rig", "catalog/rig-revisions/"),
}
LOOKUP_KINDS = frozenset(
    {
        *(f"run:{s}" for s in stages.STAGES),
        "clip-id",
        "clip",
        "clips-prefix",
        "dataset:ncore",
        "scene",
        "labels",
        "search-clip",
        *SETUP_LOOKUPS,
    }
)
_LOOKUP_VALUE = re.compile(r"[A-Za-z0-9._/:@+=-]{1,1024}")
# Comma-separated run lists with Browse that stages.LOOKUP does not name: a pick appends one run ID
LOOKUP_COMMA = {"NUREC_RUNS": "run:nurec"}
# A runner's default PhysicalAI-AV clip when CLIP_ID is not set (run_nurec.sh, run_autolabel.sh)
_RUNNER_CLIP = re.compile(rf'^(?:CLIP_ID="\$\{{CLIP_ID:-|DEFAULT_CLIP=)({stages.FORMATS["CLIP_ID"]})\b', re.M)


def runner_clips() -> dict[str, str]:
    """Stage → its runner's default clip ID (only stages whose runner names one)."""
    out = {}
    for s, v in stages.STAGES.items():
        p = ROOT / "scripts" / v["runner"]
        m = _RUNNER_CLIP.search(p.read_text()) if "CLIP_ID" in v["env"] and p.is_file() else None
        if m:
            out[s] = m.group(1)
    return out


RUNNER_CLIPS = runner_clips()


# --- About this step (GET /api/explain) ------------------------------------------------------------------------------
# explain.json: STE text from the docs, with no versions, instance types or times. Keys: home, stage:<STEPS id>,
# run:<stage or run folder>, page:<page>. Tests check that the keys are complete
def _named(x):
    """explain.json's {cli} → the CLI's name (pyproject.toml's)."""
    if isinstance(x, str):
        return x.replace("{cli}", hints.prog())
    if isinstance(x, list):
        return [_named(y) for y in x]
    return {k: _named(v) for k, v in x.items()} if isinstance(x, dict) else x


EXPLAIN = _named(json.loads((STATIC / "explain.json").read_text()))
_EXPLAIN_KEY = re.compile(r"^(?:home|(?:stage|run|page):[a-z0-9][a-z0-9-]{0,40})$")


def explain_entry(key: str) -> dict:
    """An About entry with its kind's _shared: sections after its On this page, else after its first section."""
    e, shared = EXPLAIN[key], EXPLAIN.get(f"_shared:{key.partition(':')[0]}")
    if not shared or key.startswith("_"):
        return e
    secs = list(e.get("sections") or [])
    at = next((i + 1 for i, s in enumerate(secs) if s.get("title") == "On this page"), min(1, len(secs)))
    return {**e, "sections": [*secs[:at], *shared["sections"], *secs[at:]]}


# How it runs here: from code, not JSON (stages.py, pins.py, cache_manifest.json, runners)
BACKEND_NAMES = {"ec2": "EC2", "batch": "AWS Batch", "hyperpod": "SageMaker HyperPod"}
# cache_manifest.json used_by "run_x.sh KEY=VALUE …". Only stages taking the condition key (MODE: the stage's
# fixed_env)
_USED_BY = re.compile(r"\b(run_[a-z0-9_]+\.sh)((?: [A-Z][A-Z0-9_]*=[^\s,;()]+)*)")
# A repository has the same pinned revision in cache_manifest.json and pins.py
PINNED_REVS = {
    **{m["repo_id"]: m["revision"] for m in cache.manifest()["models"].values()},
    **{g["repo"]: g["revision"] for g in pins.HF_GATED},
    **pins.HF_MODELS,
    **pins.HF_DATASETS,
}
HF_DATASET_REPOS = set(pins.HF_DATASETS) | {g["repo"] for g in pins.HF_GATED if g["type"] == "dataset"}


def _pinned(name: str, rev: str | None) -> str:
    return f"`{name}` at `{rev[:19] if rev.startswith('sha256:') else rev[:12]}`" if rev else f"`{name}`"


def stage_repos(st: str) -> list[str]:
    """Hugging Face repositories a stage's runner reads: stages.HF_REPOS and those that cache_manifest.json used_by
    names."""
    spec = stages.STAGES[st]
    fixed = spec.get("fixed_env", {})
    env = set(spec["env"]) | set(fixed)
    out = list(stages.HF_REPOS.get(st, ()))
    for m in cache.manifest()["models"].values():
        for script, conds in _USED_BY.findall(m.get("used_by", "")):
            pairs = [c.split("=", 1) for c in conds.split()]
            if script == spec["runner"] and all(
                fixed.get("MODE") in v.split("|") if k == "MODE" else k in env for k, v in pairs
            ):
                out.append(m["repo_id"])
    return list(dict.fromkeys(out))


def _nurec_kinds(text: str) -> set[str]:
    """The NuRec images (run, tools) that a script pulls: scripts/nurec_images.sh nurec_images_pull|refs run [tools]"""
    return {
        k for m in re.findall(r"nurec_images_(?:refs|pull) ((?:run|tools)(?: (?:run|tools))?)", text) for k in m.split()
    }


@functools.cache  # the checkout's scripts: read once, not on each Cache page read
def nurec_image_users(kind: str) -> str:
    """Who pulls a NuRec image: the stage runners with their `pai launch` stages, then the desktop's tools. An operator
    who runs only AlpaSim needs the run image too."""
    runners: dict[str, list[str]] = {}
    for st, spec in stages.STAGES.items():
        p = ROOT / "scripts" / spec["runner"]
        if p.is_file() and kind in _nurec_kinds(p.read_text()):
            runners.setdefault(spec["runner"], []).append(st)
    desk = ROOT / "scripts" / "desktop" / "bin"
    tools = sorted(
        f.name
        for f in (desk.iterdir() if desk.is_dir() else [])
        if f.is_file() and kind in _nurec_kinds(f.read_text(errors="ignore"))
    )
    # the form of the cache manifest's used_by: run_x.sh (`launch x`)
    say = [f"{r} ({', '.join(f'`launch {s}`' for s in ss)})" for r, ss in runners.items()]
    return ", ".join(say + ([f"the desktop's {', '.join(tools)}"] if tools else []))


def stage_images(st: str) -> list[str]:
    """Pinned images a stage's runner uses: those in ECR (cache_manifest.json names them by runner) and those it pulls
    by digest."""
    stem = stages.STAGES[st]["runner"].removesuffix(".sh")
    out = []
    tags = alpasim_cache_tags()
    if stem in tags:
        out.append(f"`{ALPASIM_REPO}:{tags[stem]}`")
    cur = cache.manifest()["curator_images"].get(stem)
    if isinstance(cur, dict):
        out.append(f"`{CURATOR_REPO}` {cur['ref']} at `{cur['commit'][:12]}`")
    p = ROOT / "scripts" / stages.STAGES[st]["runner"]
    text = p.read_text() if p.is_file() else ""
    # `cache fill --fill nurec` builds them from NuRec's source into private ECR, tagged with the pinned commit
    nr = cache.manifest().get("nurec_images")
    kinds = _nurec_kinds(text)
    if isinstance(nr, dict) and isinstance(nr.get("commit"), str):
        # a stage with a RENDERER pulls them for a NuRec scene only (a world-model renderer,
        # stages.WORLD_MODEL_RENDERERS, pulls none)
        when = ", for a NuRec scene" if "RENDERER" in stages.STAGES[st].get("env", []) else ""
        out += [f"`{r}:{nr['commit'][:12]}` (built from NuRec's source{when})" for k, r in NUREC_REPOS if k in kinds]
    for img in (pins.HARMONIZER_IMAGE,):
        name, _, digest = img.partition("@")
        if digest in text:
            out.append(_pinned(name, digest))
    return out


def _stage_rows(st: str) -> list[list]:
    """How a stage starts, for How it runs here."""
    spec = stages.STAGES[st]
    # the pai.toml lines of the gates (STAGE_GATES keeps the form of bin/pipeline-run.sh)
    cfg = repo.config()
    gates = " and ".join(
        f"`{cfg.line(*g.removeprefix('-c ').split('=', 1))}`"
        for g in ("-c orchestration=true", STAGE_GATES.get(st))
        if g
    )
    types = spec["types"]
    if types is None:  # AlpaSim: the driver's instance types (stages.DRIVER_TYPES)
        types_text = [
            f"`{' '.join(lib_launch.words(lib_launch.stage_rows(st), {'DRIVER': d}))}`: "
            f"{', '.join(f'`{t}`' for t in ts)}"
            for d, ts in stages.DRIVER_TYPES.items()
        ]
    else:
        types_text = f"{', '.join(f'`{t}`' for t in types)}, tried in this order"
    untested = "These are the tested types. `--types` may name any other g or p GPU type: the plan warns that it is not tested."
    world = _world_model_rows(st)  # AlpaSim's world-model renderers: their types come before the note
    if isinstance(types_text, list):
        types_text = [*types_text, *(world["types"] if world else []), untested]
    else:
        types_text = f"{types_text}. {untested}"
    one = {"PRESET": "p", "CLIPS": "c"}  # Transfer's guard depends on the count: 1 clip × 1 preset
    # this deployment's guard ([stages.<stage>] guard_min)
    ud, wait = stages.guard_minutes(st, one if st in ("transfer", "transfer-mv") else {}, deployment_guards())
    grows = (
        " for one clip and one preset; it grows with each clip and preset" if st in ("transfer", "transfer-mv") else ""
    )
    if guard := lib_launch.guard_info(st):
        grows += (
            f" (the default; {guard['setting']} of pai.toml changes it)"
            if guard["source"] == "default"
            else f" (from {guard['source']} {guard['setting']}; the default is {guard['default']})"
        )
    repos = stage_repos(st)
    only = world["only"] if world else {}
    models = [_pinned(r, PINNED_REVS.get(r)) + only.get(r, "") for r in repos if r not in HF_DATASET_REPOS]
    data = [_pinned(r, PINNED_REVS.get(r)) + only.get(r, "") for r in repos if r in HF_DATASET_REPOS]
    rows = [
        ["Command", f"`{_launch_cmd(st, **{k: _placeholder(k) for k in spec['required']})}`"],
        ["Started by", f"Step Functions when PhysicalAiAutoOrchestration is deployed ({gates}), else EC2 directly"],
        ["Backends", ", ".join(BACKEND_NAMES.get(b, b) for b in spec["backends"])],
        ["Instance types", types_text],
        # Two close numbers (billing guard and wait limit) on one line: on separate lines they read as a mismatch
        [
            "Billing guard",
            f"The instance stops itself after {ud} min (`shutdown -h +{ud}`){grows}; past {wait} min "
            f"the EC2 backend terminates it{world['guard'] if world else ''}",
        ],
        ["Models", models],
        ["Datasets", data],
        ["Licences", world["licences"] if world else None],
        ["Images", stage_images(st)],
    ]
    return [r for r in rows if r[1]]


def _reads(cond: str, env: dict) -> bool:
    """Whether a launch's values hold the input of a stages.HF_REPOS_SOME_INPUTS repository: VAR (not empty),
    VAR=<value> (a trailing * matches a prefix) or VAR!=<value> (the rule of bin/lib/checklist.py _has_input)."""
    var, _, want = cond.partition("=")
    if var.endswith("!"):
        return env.get(var[:-1], "") != want
    v = env.get(var, "")
    return bool(v) if not want else v == want or (want.endswith("*") and v.startswith(want[:-1]))


def _world_model_rows(st: str) -> dict | None:
    """AlpaSim's world-model renderers in How it runs here, with the guard minutes that guard_minutes(st, {}) leaves
    out. None for another stage."""
    if st != "alpasim":
        return None
    rows, some = lib_launch.stage_rows(st), stages.HF_REPOS_SOME_INPUTS.get(st, {})
    out: dict = {"types": [], "guard": "", "only": {}, "licences": []}
    for r in stages.WORLD_MODEL_RENDERERS:
        flag = " ".join(lib_launch.words(rows, {"RENDERER": r}))
        bare = stages.validate_params(st, {"RENDERER": r})
        # OMNIDREAMS_OWN_GPU_DRIVER gets its own GPU. The GPU rule is the runner's renderer_gpu_check
        drivers = {d: f"`{' '.join(lib_launch.words(rows, {'DRIVER': d}))}`" for d in stages.OMNIDREAMS_DRIVERS}
        per = [
            f"{w}{' (the default)' if d == bare['DRIVER'] else ''} "
            + ", ".join(f"`{t}`" for t in stages.instance_types(st, {**bare, "DRIVER": d}))
            for d, w in drivers.items()
        ]
        shared = " and ".join(w for d, w in drivers.items() if d != stages.OMNIDREAMS_OWN_GPU_DRIVER)
        out["types"] += [
            f"`{flag}`, tried in this order: {' · '.join(per)}",
            f"`{flag}`, GPU rule: 2 GPUs of 80 GB or more; or, for {shared}, one GPU of 90 GB or more (the renderer "
            "and the driver share GPU 0). On a smaller GPU, or on one GPU with Alpamayo (1.5), the run stops after its "
            "start",
        ]
        # a driver with a set-up of its own before the wizard (Alpamayo 2 Edge) adds its minutes too
        g = deployment_guards()
        mins = {
            d: stages.guard_minutes(st, {**bare, "DRIVER": d}, g)[1] - stages.guard_minutes(st, {}, g)[1]
            for d in drivers
        }
        more = [f"With {w}, it adds {mins[d]} min" for d, w in drivers.items() if mins[d] != mins[bare["DRIVER"]]]
        out["guard"] += ". ".join(
            ["", f"`{flag}` adds {mins[bare['DRIVER']]} min for its image build and downloads", *more]
        )
        out["only"].update({x: f" (with `{flag}` only)" for x, c in some.items() if c == f"RENDERER={r}"})
        needs = [x for x in stages.HF_REPOS[st] if x not in some or _reads(some[x], bare)]
        warns = [
            f"`{x}` only with `{lib_launch.flag_text(some[x], rows)}`" for x in stages.HF_REPOS[st] if x not in needs
        ]
        given = " ".join(lib_launch.words(rows, {k: v for k, v in bare.items() if k != "RENDERER"}))
        out["licences"].append(
            f"A bare `{flag}` launch (its defaults `{given}`) reads {', '.join(f'`{x}`' for x in needs)}: the "
            "account of the Hugging Face token needs their licences accepted"
            + (f"; it reads {', '.join(warns)}" if warns else "")
        )
    return out


def renderer_form(st: str) -> dict:
    """The Launch form's world-model renderer rules: per RENDERER value, the keys it refuses (hide) and the hints of
    the keys it changes. The form fills no default: stages.validate_params does."""
    if st != "alpasim" or "omnidreams" not in stages.WORLD_MODEL_RENDERERS:
        return {}
    hide = {k for ks in stages.OMNIDREAMS_REFUSED_WHY.values() for k in ks} | set(stages.OMNIDREAMS_FIXED)
    cut = " or ".join(f"{k}=<n>" for k in stages.OMNIDREAMS_WIZ_EXTRA_TAKEN)
    suites = " or ".join(stages.OMNIDREAMS_SUITES)
    say = "With RENDERER=omnidreams:"
    own = f"{say} a scene from your drives: the runner converts it on the instance."
    # A scene from your drives follows the runner's values: check.py's control step, map_check.py's default start, and
    # lib.readiness's copy of own_scene_min_hw (Alpamayo (1) and (1.5) only)
    rc, (w, h) = repo.load("scripts/omnidreams_renderer/check.py"), lib_readiness.MIN_FRAME_WH
    alpamayo = " or ".join(d for d in stages.OMNIDREAMS_DRIVERS if d.startswith("alpamayo1"))
    return {
        "RENDERER=omnidreams": {
            "hide": sorted(hide),
            "hints": {
                "DRIVER": f"{say} {' or '.join(stages.OMNIDREAMS_DRIVERS)}, empty is {stages.OMNIDREAMS_DRIVER}; with "
                "DRIVER_PLUGIN, the name of its driver/<name>.yaml (no default).",
                "SCENE_IDS": f"{say} NVIDIA scenes of {suites}; empty (and no SUITE, NUREC_RUN or SCENE_USDZ) is "
                f"{stages.OMNIDREAMS_SCENE}. NUREC_RUN or SCENE_USDZ take a scene from your drives.",
                "SUITE": f"{say} {suites}. A whole suite does not fit one launch: WIZ_EXTRA {cut} runs its first n "
                "scenes.",
                "NUREC_RUN": own,
                "SCENE_USDZ": own,
                "FRONT_CAMERA": f"{say} the scene camera that fills the model's one view; empty is "
                f"{stages.OMNIDREAMS_CAMERA}. {alpamayo} needs a camera of at least {w}x{h}.",
                "START_OFFSET_US": f"{say} µs after the first rig pose: the converter cuts the scene there, and the "
                "model starts from the camera's first frame that opens at or after it (AlpaSim's own start rule). At "
                f"least one control step ({rc.CHUNKS['chunk_frames'] * rc.FRAME_US} µs) after time 0; empty is "
                f"{repo.load('scripts/map_check.py').OWN_SCENE_START_OFFSET_US} when the scene's time starts at 0. "
                "Refused for NVIDIA scenes.",
                "SCENE_MAP": f"{say} without a map (here or in the scene), a warning: the model gets no road or lane "
                "conditioning.",
                "DRIVER_PLUGIN": f"{say} the runner stops it before the renderer's downloads (its own config) and before "
                f"the wizard (the dry run) unless it asks for exactly {stages.OMNIDREAMS_CAMERA}.",
                "WIZ_EXTRA": f"{say} the runner sets the camera, the chunking, the scenes and the renderer with its "
                f"guardrail; {cut} cuts a SUITE; runtime.extra_cameras is refused on a scene from your drives. "
                + _prompt_hint("omnidreams", first=True),
            },
        },
        "RENDERER=sim-auto": {"hints": {"WIZ_EXTRA": f"With RENDERER=sim-auto: {_prompt_hint('sim-auto')}"}},
    }


def _prompt_hint(renderer: str, first: bool = False) -> str:
    """The WIZ_EXTRA hint of a world-model renderer's session prompt (stages.world_model_prompt_errors, D48). The
    wizard reads an unquoted ',' as a sweep, after the downloads and the image build. first: it starts a sentence."""
    return (
        f"{'T' if first else 't'}he session prompt is the line of "
        f"scripts/{stages.WORLD_MODEL_PROMPT_DIR}/{renderer}.txt; "
        f'{stages.WORLD_MODEL_PROMPT_KEY}="<text>" replaces it for this run, in double quotes (unquoted, Hydra reads a '
        "comma as a sweep, which the check refuses). The launch refuses text_prompt_negative."
    )


def explain_here(key: str, region: str, src_region: str) -> dict | None:
    """How it runs here, for stage: and run: keys. No AWS calls."""
    kind, _, name = key.partition(":")
    steps: list[dict] = []
    if kind == "stage":
        s = next((x for x in STEPS if x["id"] == name), None)
        if not s:
            return None
        dirs = [tuple(x) for x in s["dirs"]]
        lake = s["group"] == "lake" or s.get("kind") == "lineage"
        sides = [w for w in ("gpu", "lake") if any(ww == w for ww, _ in dirs) or (w == "lake") == lake]
        sides += ["restricted"] if any(ww == "restricted" for ww, _ in dirs) else []
        steps = [{"title": step_word(st), "rows": _stage_rows(st)} for st in s["stages"]]
        steps += [
            {"title": EXTRA_STEPS[x]["step"], "rows": [_cmd_row(EXTRA_STEPS[x]["cmd"]), *_extra_rows(x)]}
            for x in dirs
            if x in EXTRA_STEPS and EXTRA_STEPS[x]["cmd"]
        ]
    elif kind == "run":
        w = "gpu" if name in stages.STAGES else next((w for w, ds in STEP_DIRS.items() if name in ds), None)
        if not w:
            return None
        dirs, sides = [(w, stages.runs_dir(name) if name in stages.STAGES else name)], [w]
    else:
        return None
    # The restricted bucket is in the data lake's region
    lake_at = f"`{src_region}` (the data lake region)"
    place = {"gpu": f"`{region}` (the GPU region)", "lake": lake_at, "restricted": lake_at}
    where = {"gpu": "artifacts bucket", "lake": "data lake", "restricted": "restricted bucket"}
    folders = "; ".join(
        f"{', '.join(f'`runs/stage={d}/`' for ww, d in dirs if ww == w)} in the {where[w]}"
        for w in ("gpu", "lake", "restricted")
        if any(ww == w for ww, _ in dirs)
    )
    region_text = "; ".join(dict.fromkeys(place[w] for w in sides))
    rows = [["Region", region_text], ["Run folders" if len(dirs) > 1 else "Run folder", folders]]
    if kind == "run" and name in stages.STAGES:
        rows += _stage_rows(name)
    elif kind == "run" and (w, name) in EXTRA_STEPS and EXTRA_STEPS[(w, name)]["cmd"]:
        rows += [_cmd_row(EXTRA_STEPS[(w, name)]["cmd"]), *_extra_rows((w, name))]
    return {"title": "How it runs here", "rows": [r for r in rows if r[1]], "steps": steps}


def _cmd_row(cmd: str) -> list:
    """The Command row of an EXTRA_STEPS step: one code line per command."""
    lines = cmd.split("\n")
    return ["Command" if len(lines) == 1 else "Commands", ", ".join(f"`{x}`" for x in lines)]


def _extra_rows(x: tuple[str, str]) -> list[list]:
    """The Renderer row of a library batch (scripts/alpasim_batch.py expand() refuses what does not go with it)."""
    if x != ("gpu", lib_bench.KINDS["library"]["stage"]):
        return []
    world = " or ".join(f"`{r}`" for r in AB.WORLD_MODEL_RENDERERS)
    own = f"`{stages.OMNIDREAMS_OWN_GPU_DRIVER}`"
    two = " or ".join(f"`{t}`" for t in stages.OMNIDREAMS_ALPAMAYO_TYPES)
    return [
        [
            "Renderer",
            f"An item's `renderer:` is `{AB.RENDERER}` (the default) or {world}. A world-model item drives "
            f"{' or '.join(f'`{d}`' for d in stages.OMNIDREAMS_DRIVERS)} (`{stages.OMNIDREAMS_DRIVER}` by default; "
            f"{own} runs as a test with this renderer and needs a GPU of its own, {two}: the plan warns, and on a "
            "one-GPU type it stops after the start) or a `driver_plugin` of the renderer's one camera "
            f"(`{stages.OMNIDREAMS_CAMERA}`) on NVIDIA scenes (`clipgt-…` or "
            f"{' or '.join(f'`suite:{s}`' for s in stages.OMNIDREAMS_SUITES)}) or scenes from your drives (`nurec:…`, "
            "`s3://…usdz`: the runner converts them), with any `traffic:` and any AlpaSim `types:`. `start_us` only "
            "when every scene of the item is from your drives. A library scenario, a consistency item and `length_s` "
            f"refuse it. Its rows go to `{AB.WORLD_MODEL_FILE}` and a table of their own, never into the summary, the "
            "statistics or the deltas",
        ]
    ]


SEARCH_KEYS = {"query", "example", "k", "mode", "filter", "same_drive", "dry_run"}
# `search query --query-clip`: the page fills in the key (clip_index.EXAMPLE_KEY)
SEARCH_EXAMPLE = "clips/source=<source>/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4"


def search_tags() -> dict:
    """The Search controls' filters from the tag schema. parse_filter checks the same names and values at a search."""
    ts, schema = lib_sources._tag_schema([])
    allowed = list(ts.filterable(schema))
    fields, seen = [], set()
    for group, names in [*(schema.get("groups") or {}).items(), ("other", allowed)]:
        for k in names:
            got = lib_sources._values(ts, schema, k) if k in allowed and k not in seen else None
            if got is None:
                continue
            seen.add(k)
            name = k.removeprefix("tag_")
            fields.append(
                {
                    "field": name,
                    "label": tag_label(name),
                    "kind": got[0],
                    "values": [str(v) for v in got[1]],
                    "group": group,
                }
            )
    fields.sort(key=lambda f: f["field"].startswith("x_"))
    by = {f["field"]: f for f in fields}
    quick = [
        {"label": label, "field": f, "value": v}
        for label, f, v in SEARCH_QUICK
        if f in by and all(x in by[f]["values"] for x in v.split("|"))
    ]
    return {"tags": fields, "quick": quick, "setup": lib_search.setup_fields()}


def search_env(req: dict) -> dict[str, str]:
    """The Search input, checked as `search query` does before any AWS call, as bin/search.sh query's environment,
    never a command line. Refuses line breaks and control characters: a text never makes the output's RUN_ID= line."""
    for key in ("query", "example", "filter"):
        v = req.get(key)
        if isinstance(v, str) and (_CTRL.search(v) or "\n" in v):
            raise BadKey(f"{key}: text without control characters or line breaks")
    flt = req.get("filter") or ""
    text, ex = req.get("query") or "", req.get("example") or ""
    try:
        # parse_filter knows the settings' tag extension. query.check knows the base schema only
        if not isinstance(flt, str):
            raise ValueError("filter must be a string")
        conds = lib_search.parse_filter(flt) if flt else None
        if not (text or ex):
            # A filter alone: query.check's rules on the settings' schema. Never a listing of every clip
            if conds is None:
                raise ValueError("give a query, an example or a filter")
            if (req.get("mode") or None) not in (None, "filter"):
                raise ValueError("a filter alone searches with mode filter only")
            k = req.get("k", 10)
            if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= QS.MAX_K:
                raise ValueError(f"k must be 1-{QS.MAX_K}")
            if req.get("same_drive", False) is not False:
                raise ValueError("same_drive applies to an example only")
            return {"K": str(k), "MODE": "filter", "FILTER": flt}
        c = QS.check(
            query=text,
            example=ex,
            k=req.get("k", 10),
            mode=req.get("mode") or None,
            filter="",
            same_drive=req.get("same_drive", False),
        )
    except ValueError as e:
        raise BadKey(str(e)) from None
    env = {"K": str(c["k"]), "MODE": c["mode"]}
    env.update(
        {"QUERY_CLIP": c["example"], "SAME_DRIVE": "1" if c["same_drive"] else "0"}
        if c["example"]
        else {"QUERY": c["query"]}
    )
    if flt:
        env["FILTER"] = flt
    return env


def search_words(env: dict[str, str]) -> list[str]:
    """search query's words for search_env's environment, without the defaults. The text goes last, after `--`, so a
    text such as "--yes" is never an option."""
    ex = env.get("QUERY_CLIP")
    alone = env.get("MODE") == "filter"
    words = ["--query-clip", ex] if ex else []
    if env.get("K", "10") != "10":
        words += ["--k", env["K"]]
    if env.get("MODE") and env["MODE"] != ("vector" if ex else "filter" if alone else "hybrid"):
        words += ["--mode", env["MODE"]]
    parts = [p.strip().removeprefix("tag_") for p in (env.get("FILTER") or "").split(",") if p.strip()]
    # --camera adds camera=a|b to the filter (lib.search.with_cameras), and the parts AND in any order. parse_filter
    # checked that no camera starts with -
    cams = [p for p in parts if p.partition("=")[0].strip() == "camera"]
    cams = [c.strip() for c in cams[0].partition("=")[2].split("|") if c.strip()] if len(cams) == 1 else []
    if cams:
        parts = [p for p in parts if p.partition("=")[0].strip() != "camera"]
    if parts:
        words += ["--filter", ",".join(parts)]
    for c in cams:
        words += ["--camera", c]
    if env.get("SAME_DRIVE") == "1":
        words.append("--same-drive")
    return words if ex or alone else [*words, "--", env["QUERY"]]


# Both run bin/pipeline-run.sh stage <stage> with the values in its environment. sfn (Step Functions, when
# PhysicalAiAutoOrchestration is deployed) returns after the start (WAIT=0). ec2 (bin/run-gpu.sh with its billing
# guards) is followed to the end. bin/run-gpu.sh checks WIZ_EXTRA's start keys and the OpenSCENARIO file before any
# launch, in the dry run too
LAUNCH_PATHS = ("sfn", "ec2")


class LaunchPlan(NamedTuple):
    """One checked Launch form request. params: the values with the defaults that the checks fill in."""

    request: lib_launch.Request
    words: list[str]
    label: str
    stage: str | None
    params: dict[str, str]
    notes: tuple[str, ...] = ()
    types: tuple[str, ...] = ()
    reservation: str = ""  # the capacity reservation that the start takes (lib_launch.reservation_of), "" for none


class LaunchPages:
    """The launch and check methods of App."""

    def upload_info(self) -> dict | None:
        """The Ingest station's commands. An upload goes only through data upload, which writes the drive's records
        with it: so no aws s3 cp line."""
        lake, region, p = self.bucket("lake"), self.aws.src_region, aws_profile()
        if not (lake and _BUCKET_NAME.fullmatch(lake) and re.fullmatch(_REGION_PAT, region)):
            return None
        restricted = self.contract("datalake", "restricted-bucket", where="lake")
        return {
            "bucket": lake,
            "region": region,
            "restricted": restricted if restricted and _BUCKET_NAME.fullmatch(restricted) else None,
            "recordings": self.contract("ingest", QUEUES["recording"][0], where="lake") is not None,
            "video": [
                as_profile(hints.cmd(["data", "upload", "<video.mp4>"], camera="<camera>", src_region=region), p)
            ],
            "recording": [
                as_profile(hints.cmd(["data", "upload", "<dir>"], rig="<rig.yaml>", src_region=region), p),
                as_profile(hints.cmd(["data", "upload", "<dir>"], vehicle="<vehicle>", src_region=region), p),
            ],
            "catalog": [as_profile(hints.cmd(["data", "catalog", "import", "<records.yaml>"], src_region=region), p)],
            "find": [
                as_profile(hints.cmd(["data", "erase", "<drive>"], src_region=region), p),
                as_profile(hints.cmd(["data", "restore", "<drive>"], src_region=region), p),
            ],
            # the panel's Commands, not the main column (the rule of where a command goes)
            "reads": [
                [
                    "List the catalogue's records",
                    as_profile(hints.cmd(["data", "catalog", "list"], src_region=region), p),
                ],
                [
                    "Everything that came from one drive",
                    as_profile(hints.cmd(["data", "find", "<drive>"], src_region=region), p),
                ],
                [
                    "The objects with a wrong pai-pii tag",
                    as_profile(hints.cmd(["data", "pii-report"], src_region=region), p),
                ],
                [
                    "Check that an erase is complete",
                    as_profile(hints.cmd(["data", "erase-verify", "<drive>"], src_region=region), p),
                ],
            ],
        }

    def search_info(self) -> dict | None:
        """The Search station's command, rules and billing guard, and whether the search runtime is there (else search
        query falls back to a search instance)."""
        region, p = self.aws.src_region, aws_profile()
        if not re.fullmatch(_REGION_PAT, region):
            return None
        return {
            "region": region,
            "max_query": QS.MAX_QUERY,
            "max_k": QS.MAX_K,
            "modes": list(QS.MODES),
            "example_re": QS.clip_index.EXAMPLE_KEY.pattern,
            "example_placeholder": SEARCH_EXAMPLE,
            "guard_min": RECORDLESS[("lake", "search-query")][2],
            "text": as_profile(hints.cmd(["search", "query", "<text>"], src_region=region), p),
            "example": as_profile(hints.cmd("search query", query_clip=SEARCH_EXAMPLE, src_region=region), p),
            # the next steps without an index or a tagged clip
            "embed_cmd": as_profile(hints.cmd("search embed", src_region=region), p),
            "tags_cmd": as_profile(hints.cmd("search tags", src_region=region), p),
            # no AWS call
            **search_tags(),
            "runtime": self.contract("search-runtime", "runtime-arn", where="lake") is not None,
            # The model cache is in the GPU region, the search stacks in the data-lake region
            "runtime_steps": [
                as_profile(hints.cmd("cache fill", models="cosmos_embed1_448p", region=self.aws.region), p),
                as_profile(hints.cmd(["infra", "deploy", "PhysicalAiAutoSearchRuntime"], region=region), p),
            ],
        }

    def _guard(self, fn) -> dict:
        try:
            return fn()
        except NotFound as e:
            # A missing stack: its deploy plan comes before the stage's commands
            return {
                "state": "unavailable",
                "summary": str(e),
                **(
                    {"deploy": self.copy_cmd(["infra", "deploy", e.stack], region=e.region)}
                    if isinstance(e, NotDeployed)
                    else {}
                ),
            }
        except Exception as e:  # noqa: BLE001
            if core_aws.throttled(e):
                self.cache.note_throttle()  # also a read outside the Ttl
                return {"state": "error", "summary": throttle_text(e)}
            return {"state": "error", "summary": core_aws.code(e) or str(e)[:200]}

    # --- The checks (setup, preflight, status, smoke; read only) ---------------------------------------------------
    def checks_view(self) -> dict:
        """The last result of each check while this UI runs, the running one, and whether HF_TOKEN is set (never its
        value)."""
        out = {}
        for name in CHECKS:
            item = self.checks.get(name)
            out[name] = (
                None
                if item is None
                else check_result(item, self.aws.region, self.aws.src_region, aws_profile(), self.operate)
            )
        return {
            "checks": out,
            "running": self.checks.running(),
            "timeout_s": CHECK_TIMEOUT_S,
            "hf_token": bool(os.environ.get("HF_TOKEN")),
        }

    def check_run(self, req: dict) -> dict:
        """Start one of CHECKS: reads only, so no --operate. A name only: no arguments, environment or paths."""
        name = req.get("name") if isinstance(req, dict) else None
        if not isinstance(name, str) or name not in CHECKS or set(req) != {"name"}:
            raise BadKey(f'body must be {{"name": …}} with one of {sorted(CHECKS)}, and nothing else')
        extra = {k: os.environ[k] for k in CHECKS[name]["env"] if os.environ.get(k)}
        self.checks.start(name, extra, self.aws.env)
        return {
            "check": check_result(
                self.checks.get(name), self.aws.region, self.aws.src_region, aws_profile(), self.operate
            )
        }

    # --- Launches (--operate) ------------------------------------------------------------------------------------
    def launch_spec(self) -> dict:
        # The page shows each format under its field. The server's checks decide
        def formats(keys) -> dict[str, str]:
            return {k: stages.FORMATS[k] for k in keys if k in stages.FORMATS}

        # The page's rules (required, one_of, excludes, needs, why) only guide the form: the server's checks decide.
        # waits: the pin-step refusals of a Dry run. max_wait_min: the longest guard and wait over all parameters.
        # batch_wait_min: one attempt on Batch, which takes none of the options that extend a guard
        def lookups(keys, stage=None) -> dict[str, str]:
            return {
                **{
                    k: f"run:{stage}" if kind == "run" else kind
                    for k, kind in stages.LOOKUP.items()
                    if k in keys and (kind != "run" or stage)
                },
                **{k: kind for k, kind in LOOKUP_COMMA.items() if k in keys},
            }

        # Not the keys that only a launcher sets (lib_launch.LAUNCHER_KEYS): the CLI refuses them as a value too
        def form_keys(v) -> list[str]:
            return [k for k in v["env"] if k not in lib_launch.LAUNCHER_KEYS]

        limits, on_batch = stage_limits(), batch_limits()  # this deployment's guards
        return {
            "stages": {
                s: {
                    "env": form_keys(v),
                    "backends": v["backends"],
                    "runs_dir": stages.runs_dir(s),
                    "step": step_word(s),
                    "types": v["types"],
                    "formats": {**formats(form_keys(v)), **{k: f for (st, k), (f, _) in FORM_ONE.items() if st == s}},
                    "required": list(v["required"]),
                    **{k: v.get(k, d) for k, d in (("one_of", []), ("excludes", []), ("needs", {}), ("why", {}))},
                    "lookups": lookups(form_keys(v), s),
                    "max_wait_min": limits[s],
                    **({"batch_wait_min": on_batch[s]} if s in on_batch else {}),
                    "waits": PIN_WAITS.get(s, []),
                    "lists": {
                        **{k: t for (st, k), t in CLIP_LISTS.items() if st == s},
                        **{k: t for (st, k), (_, t) in FORM_ONE.items() if st == s},
                    },
                    "when": renderer_form(s),
                    # Keys whose unset default reads PhysicalAI-AV's NCore data: the field says so, and that the
                    # outputs are confidential
                    "pav_default": [k for r, k in stages.HF_REPOS_SOME_INPUTS.get(s, {}).items() if r == stages._NCORE],
                }
                for s, v in stages.STAGES.items()
            },
            # each key's CLI flag (launch Row.flag), beside the field's words
            "flags": {
                r.env: r.flag
                for s in stages.STAGES
                for r in lib_launch.stage_rows(s)
                if r.env in stages.STAGES[s]["env"]
            },
            # An empty Capacity reservation field's value: [global] gpu_reservation ("" for none), the launchers' EC2
            # default without instance types
            "reservation": lib_launch.reservation_of({}),
            "improve": list(IMPROVE_ENV),
            "improve_formats": formats(IMPROVE_ENV),
            "improve_lookups": lookups(IMPROVE_ENV),
            "lookup_lists": list(stages.LOOKUP_LISTS),
            "lookup_comma": list(LOOKUP_COMMA),
            # Any page can link to #/launch/…, so a link's line of these keys becomes a # line that the operator
            # uncomments on purpose
            "free_form": list(RELAUNCH_FREE_FORM),
            # Inputs that a relaunch names in a # line with their checked value: the field says the source run's value
            "named_inputs": list(RELAUNCH_NAMED_INPUTS),
            # Fixed words of a refused named location's reason: a link only switches them on, never its own text
            "named_refused": NAMED_REFUSED,
            # the runner's lines that the run page explains
            "log_marks": [{"re": p, "kind": kind, "say": say} for _, p, kind, say, _ in RUN_LINES],
        }

    def lookup(self, kind: str) -> dict:
        """Browse: a kind's values, newest first, with state, time and a source note."""
        if kind not in LOOKUP_KINDS:
            raise BadKey("unknown lookup kind")
        if kind.startswith("run:"):
            d, stage = stages.runs_dir(kind[4:]), kind[4:]
            rows = [
                {"value": i["run_id"], "status": i.get("status"), "time": i.get("time")}
                for i in self.runs(d)
                if run_step(d, i) == stage
            ]
        else:
            rows = {
                "clip-id": self._lookup_clip_ids,
                "clip": self._lookup_clips,
                "clips-prefix": self._lookup_clip_folders,
                "dataset:ncore": self._lookup_ncore,
                "scene": self._lookup_scenes,
                "labels": self._lookup_labels,
                "search-clip": self._lookup_search_clips,
                **{k: (lambda k=k: self._lookup_setup(k)) for k in SETUP_LOOKUPS},
            }[kind]()
        rows = [r for r in rows if _LOOKUP_VALUE.fullmatch(r["value"]) and ".." not in r["value"]]
        rows.sort(key=lambda r: r.get("time") or "", reverse=True)  # no time (defaults, folders): last, in order
        seen: set[str] = set()
        rows = [r for r in rows if not (r["value"] in seen or seen.add(r["value"]))]  # the newest of equal values only
        return {"kind": kind, "entries": rows[:LOOKUP_MAX], "more": len(rows) > LOOKUP_MAX}

    def explain(self, key: str) -> dict:
        """About this step: the explain.json entry, with How it runs here for stage and run keys."""
        if not _EXPLAIN_KEY.fullmatch(key or ""):
            raise BadKey("bad explanation key")
        if key not in EXPLAIN:
            raise NotFound(f"no explanation for {key}")
        here = explain_here(key, self.aws.region, self.aws.src_region)
        return {"key": key, **explain_entry(key), **({"here": here} if here else {})}

    def _lookup_clip_ids(self) -> list[dict]:
        """PhysicalAI-AV clip IDs of earlier runs (run.json clip_id and clip:, train:, eval: inputs) and the runners'
        default clips."""
        uuid = re.compile(stages.FORMATS["CLIP_ID"])
        dirs = dict.fromkeys(
            stages.runs_dir(s)
            for s, v in stages.STAGES.items()
            if {"CLIP_ID", "TRAIN_CLIPS", "EVAL_CLIPS"} & set(v["env"])
        )
        rows = []
        for d in dirs:
            for i in self.runs(d):
                doc = self.get_json("gpu", i["prefix"] + "run.json") if i.get("has_run_json") else None
                names = [str(e.get("name") or "") for e in _inputs(doc) if isinstance(e, dict)]
                ids = [str((i.get("params") or {}).get("clip_id") or "")] + [
                    n.split(":", 1)[1] for n in names if n.split(":", 1)[0] in ("clip", "train", "eval") and ":" in n
                ]
                rows += [
                    {"value": c, "status": i.get("status"), "time": i.get("time"), "note": f"{d} {i['run_id']}"}
                    for c in dict.fromkeys(ids)
                    if uuid.fullmatch(c)
                ]
        return rows + [
            {"value": c, "note": f"the default clip of {stages.STAGES[s]['runner']}"} for s, c in RUNNER_CLIPS.items()
        ]

    def _lookup_clips(self) -> list[dict]:
        """Videos under clips/ of the artifacts bucket and the data lake (s3:// URIs)."""
        rows = []
        for where, note in (("gpu", "artifacts bucket"), ("lake", "data lake")):
            b = self.bucket(where)
            if b:
                self.check_key(where, "clips/")
                rows += [
                    {"value": f"s3://{b}/{o['key']}", "time": o["modified"], "note": note}
                    for o in self.list_prefix(where, "clips/", delimiter=False)["objects"]
                    if o["key"].endswith(".mp4")
                ]
        return rows

    def _lookup_search_clips(self) -> list[dict]:
        """Search's Example clip: video keys under the data lake's clips/. bin/search.sh checks that it is indexed."""
        if not self.bucket("lake"):
            return []
        self.check_key("lake", "clips/")
        return [
            {"value": o["key"], "time": o["modified"], "note": f"drive {QS.clip_index.example_drive(o['key'])}"}
            for o in self.list_prefix("lake", "clips/", delimiter=False)["objects"]
            if QS.clip_index.EXAMPLE_KEY.fullmatch(o["key"])
        ]

    def _lookup_setup(self, kind: str) -> list[dict]:
        """Search's setup inputs from one listing. A rig is a revision (clip_index.RIG_RE), as every key of
        catalog/rig-revisions/ is one."""
        field, prefix = SETUP_LOOKUPS[kind]
        if not self.bucket("lake"):
            return []
        form = (
            QS.clip_index.RIG_RE
            if field == "rig"
            else re.compile(next(f["pattern"] for f in lib_search.setup_fields() if f["field"] == field))
        )
        self.check_key("lake", prefix)
        if field == "source":
            rows = [
                {"value": p[len("clips/source=") :].rstrip("/"), "note": "clips in the data lake"}
                for p in self.list_prefix("lake", prefix)["prefixes"]
                if p.startswith("clips/source=")
            ]
        else:
            rows = [
                {"value": o["key"][len(prefix) : -len(".json")], "time": o["modified"], "note": "catalogue record"}
                for o in self.list_prefix("lake", prefix, delimiter=False)["objects"]
                if o["key"].endswith(".json")
            ]
        return [r for r in rows if form.fullmatch(r["value"])]

    def _lookup_clip_folders(self) -> list[dict]:
        """`launch curate` CLIPS_PREFIX: the artifacts bucket's clips/<name>/ and the data lake's drives clips/<drive>/
        (with CLIPS_BUCKET)."""
        rows = [{"value": p, "note": "artifacts bucket"} for p in self.list_prefix("gpu", "clips/")["prefixes"]]
        lake = self.bucket("lake")
        if lake:
            rows += [
                {"value": p, "note": "data lake, with CLIPS_BUCKET", "also": {"CLIPS_BUCKET": lake}}
                for p in self.list_prefix("lake", "clips/")["prefixes"]
            ]
        return rows

    def _lookup_ncore(self) -> list[dict]:
        """NCore sequences in the artifacts bucket: `data ncore-export` copies and `data sync-ncore` folders.
        ncore/datasets/ holds sample sets, not copies: it is left out, so it uses up no listing."""
        b = self.bucket_or_404("gpu")
        ls = lambda p: self.list_prefix("gpu", p)["prefixes"]  # noqa: E731
        sources = [s for s in ls("ncore/") if s != "ncore/datasets/"][:LOOKUP_MAX]
        runs = [r for d in (p for s in sources for p in ls(s)) for r in ls(d)][:LOOKUP_MAX]

        def copied(r: str):
            """None without sequence/, else whether the copy's checks.json (written last) is there."""
            return bool(self.head("gpu", r + "checks/checks.json")) if r + "sequence/" in ls(r) else None

        out = [
            {
                "value": f"s3://{b}/{r}sequence/",
                "status": "SUCCEEDED" if c else "RUNNING",
                "time": name_time(r.rstrip("/").rsplit("run_id=", 1)[-1]),
                "note": "ncore-export",
            }
            for r, c in zip(runs, self.pool.map(copied, runs))
            if c is not None
        ]
        drives = self.list_prefix("gpu", "datasets/ncore/")["prefixes"][:LOOKUP_MAX]
        seqs = [p for ps in self.pool.map(lambda p: self.list_prefix("gpu", p)["prefixes"], drives) for p in ps]
        try:
            conv = {r["run_id"]: r for r in self.runs("ncore", "lake")} if self.bucket("lake") else {}
        except Exception:  # noqa: BLE001  without a readable conversion state, just no note
            conv = {}
        return out + [
            {
                "value": f"s3://{b}/{p}",
                "status": conv.get(p.rstrip("/").rsplit("/", 1)[-1], {}).get("status"),
                "time": conv.get(p.rstrip("/").rsplit("/", 1)[-1], {}).get("time"),
            }
            for p in seqs
        ]

    def _lookup_scenes(self) -> list[dict]:
        """Scenes of successful `launch nurec` runs (output/…/last.usdz, from the listing of the newest LOOKUP_MAX
        runs)."""
        b = self.bucket_or_404("gpu")
        done = [i for i in self.runs("nurec") if i.get("status") == "SUCCEEDED"][:LOOKUP_MAX]
        found = self.pool.map(lambda i: self.list_prefix("gpu", i["prefix"] + "output/", delimiter=False), done)
        return [
            {
                "value": f"s3://{b}/{o['key']}",
                "status": i["status"],
                "time": i.get("time"),
                "note": f"nurec {i['run_id']}",
            }
            for i, ls in zip(done, found)
            for o in ls["objects"]
            if re.fullmatch(re.escape(i["prefix"]) + _NUREC_SCENE, o["key"])
        ]

    def _lookup_labels(self) -> list[dict]:
        """Label sets training reads, datasets/labels/<set>/ (the operator copied them from runs/desktop/labels/)."""
        b = self.bucket_or_404("gpu")
        return [{"value": f"s3://{b}/{p}"} for p in self.list_prefix("gpu", "datasets/labels/")["prefixes"]]

    def _launch_plan(self, req: dict, *, preview: bool = False) -> LaunchPlan:
        """The Launch form's request checked into lib.launch's request. preview: read-only too. Its one AWS call is the
        kept bucket name read."""
        if not self.operate and not preview:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to launch runs")
        if not isinstance(req, dict):
            raise BadKey("body must be a JSON object")
        kind, path = req.get("kind"), req.get("path") or "sfn"
        params = req.get("params") or {}
        if not isinstance(params, dict):
            raise BadKey("params (object) is required")
        if path not in LAUNCH_PATHS or (path == "ec2" and kind != "stage"):
            raise BadKey("path: sfn (Step Functions), or ec2 (Direct EC2, a stage only)")
        # FREE_FORM_COPY stands for a value that a relaunch cannot show. A free-form key has no format: the checks
        # would pass it and the run would fail after its start. "<prefix>: KEY must …" puts the error under the field
        # (ops.js keyError)
        held = next((k for k, v in params.items() if v == FREE_FORM_COPY), None)
        if held:
            raise BadKey(f"launch: {held} must be the value in the source run's Parameters, not {FREE_FORM_COPY}")
        try:
            if kind == "stage":
                plan = self._stage_plan(req, path, params)
                self._check_locations(plan.stage, plan.params)
                return plan
            if kind == "improve":
                return self._improve_plan(params)
        except (stages.InvalidInput, lib_launch.Refused) as e:
            raise BadKey(str(e)) from None
        raise BadKey("kind must be stage or improve")

    def _check_locations(self, stage: str, values: dict) -> None:
        """A stage's S3 location keys must be under the artifacts bucket places that its roles read: a field error
        before the dry run (stages.check_locations). The data lake rules stay with the dry run."""
        try:
            bucket = self.bucket("gpu")
        except Exception:  # noqa: BLE001  an unreadable contract: the dry run decides
            bucket = None
        if not bucket:
            return
        try:
            stages.check_locations(stage, {k: v for k, v in values.items() if k in stages.S3_PREFIX}, bucket)
        except stages.InvalidInput as e:
            raise stages.InvalidInput(f"{stage}: {e}") from None

    @staticmethod
    def _stage_plan(req: dict, path: str, params: dict) -> LaunchPlan:
        stage = req.get("stage")
        if not isinstance(stage, str) or stage not in stages.STAGES:
            raise BadKey(f"unknown stage {stage!r}")
        backends = stages.STAGES[stage]["backends"]
        backend, types = req.get("backend") or "", req.get("types") or ""
        if backend and backend not in backends:
            raise BadKey(f"{stage}: backend one of {backends}")
        if types and not (isinstance(types, str) and _TYPES.fullmatch(types)):
            raise BadKey("types: instance types separated by spaces")
        # --reservation: a cr- ID or none, by a start's rules (stages.reservation_request: EC2 only, no --types). The
        # plan checks the reservation itself
        reservation = req.get("reservation") or ""
        try:
            stages.reservation_id(reservation)
        except stages.InvalidInput:
            raise BadKey(f"Capacity reservation must be a cr-… ID or {stages.RESERVATION_NONE}") from None
        try:
            stages.reservation_request(stage, backend or "ec2", reservation, types)
        except stages.InvalidInput:
            raise BadKey(
                f"Capacity reservation runs on EC2 only, not {backend}: choose EC2, or give none"
                if backend not in ("", "ec2")
                else "Capacity reservation sets the instance type (the reservation's): leave Instance types empty"
            ) from None
        if path == "ec2" and backend not in ("", "ec2"):
            raise BadKey(f"Direct EC2 runs on EC2 only: backend {backend} needs Step Functions")
        # A run reference (<stage>/<run-id>, a run folder or its URI) becomes its run ID
        values = stages.validate_params(stage, lib_launch.run_refs(params, lib_launch.run_ref_dirs(stage)))
        opts = {**({"ORCH": "ec2"} if path == "ec2" else {}), **values}
        if backend and path == "sfn" and len(backends) > 1:  # a stage with one backend has no --backend
            opts["BACKEND"] = backend
        if types:
            opts["TYPES"] = types
        if reservation:
            opts["RESERVATION"] = reservation
        # What the backend takes, before the dry run (the Lambda's Validate would refuse it after the start)
        why = lib_launch.backend_refusal(stage, opts.get("BACKEND", ""), values)
        if why:
            raise BadKey(why)
        words = ["launch", stage, *lib_launch.words(lib_launch.stage_rows(stage), opts)]
        request = lib_launch.stage_request(stage, opts if path == "ec2" else {**opts, "WAIT": "0"})
        label = hints.cmd(["launch", stage, *(["--orch", "ec2"] if path == "ec2" else [])])
        # A world-model renderer's plan lines, as `launch alpasim --renderer omnidreams` prints them
        given = {k: v for k, v in opts.items() if k not in values or params.get(k) not in (None, "")}
        notes = tuple(lib_launch.renderer_notes(stage, given))
        # A reservation gives the run its type, with no Spot: so no default types
        rid = lib_launch.reservation_of(opts, fanout=request.argv == ("bin/transfer-fanout.sh",))
        try:  # the default types (stages.instance_types)
            default = () if types or rid else tuple(stages.instance_types(stage, values))
        except (KeyError, stages.InvalidInput):
            default = ()
        return LaunchPlan(request, words, label, stage, values, notes, default, rid)

    @staticmethod
    def _improve_plan(params: dict) -> LaunchPlan:
        unknown = sorted(set(params) - set(IMPROVE_ENV))
        if unknown:
            raise BadKey(f"improve loop: unknown parameter(s) {unknown} (allowed: {list(IMPROVE_ENV)})")
        values = {}
        for k, v in lib_launch.run_refs(params, lib_launch.run_ref_dirs(None)).items():
            if v in (None, ""):
                continue
            if isinstance(v, bool) or not isinstance(v, (str, int)):
                raise BadKey(f"{k}: values are strings")
            v = str(v)
            if len(v) > stages.MAX_VALUE_LEN or _CTRL.search(v) or "\n" in v:
                raise BadKey(f"{k}: control characters or too long")
            fmt = stages.FORMATS.get(k)
            if fmt and not re.fullmatch(fmt, v):
                raise BadKey(f"{k}: does not match {fmt}")
            values[k] = v
        words = ["pipeline", "improve", *lib_launch.words(lib_launch.improve_rows(), values)]
        return LaunchPlan(
            lib_launch.improve_request({**values, "WAIT": "0"}), words, hints.cmd("pipeline improve"), None, values
        )

    def launch_preview(self, req: dict) -> dict:
        """GET /api/launch/command, read-only too: the command to copy and what the checks give. No start."""
        plan = self._launch_plan(req, preview=True)
        return {
            "command": self.copy_cmd(plan.words),
            "params": plan.params,
            "notes": list(plan.notes),
            "types": list(plan.types),
            "reservation": plan.reservation,
        }

    def search_preview(self, req: dict) -> dict:
        """GET /api/search/command, read-only too: search query's command to copy, after search_env's checks."""
        if not isinstance(req, dict) or not set(req) <= SEARCH_KEYS - {"dry_run"}:
            raise BadKey(f"req may hold only {', '.join(sorted(SEARCH_KEYS - {'dry_run'}))}")
        words = search_words(search_env(req))
        # The region and the profile go before the text's `--` (after it they would be the text)
        cut = words.index("--") if "--" in words else len(words)
        head = as_profile(hints.cmd(["search", "query", *words[:cut]], src_region=self.aws.src_region), aws_profile())
        return {"command": " ".join([head, *map(shlex.quote, words[cut:])])}

    def launch_stop(self, req: dict) -> dict:
        """Stop following one launch (Launches.stop: SIGINT to its group)."""
        if not self.operate:
            raise Forbidden("read-only")
        return {"stopped": self.launches.stop(int(req.get("id", 0)))}

    def launch(self, req: dict) -> dict:
        plan = self._launch_plan(req)
        dry_run = req.get("dry_run")
        if not isinstance(dry_run, bool):
            raise BadKey("dry_run (boolean) and params (object) are required")
        command = self.copy_cmd(plan.words)
        item = self.launches.start(
            list(plan.request.argv),
            plan.request.options,
            self.aws.env,
            label=plan.label,
            dry_run=dry_run,
            stage=plan.stage,
            meta={"command": command},
        )
        return {"launch": item, "env": plan.request.options, "command": command}

    def ingest(self, req: dict) -> dict:
        """A local video or recording into the restricted bucket as one drive, through data upload's launcher. It starts
        billed jobs: only after a passing dry run, one at a time. This page calls no AWS API."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to upload from this computer")
        if (
            not isinstance(req, dict)
            or not set(req) <= {"path", *ingest.UPLOAD_ARGS, "dry_run"}
            or not isinstance(req.get("dry_run"), bool)
        ):
            raise BadKey(
                'body must be {"path": …, "source", "rig", "drive", "vehicle", "mount", "calibration", '
                '"camera", "start": … (optional), "dry_run": true|false} and nothing else'
            )
        argv, env = ingest.upload_command(req.get("path", ""), **{k: req.get(k) or None for k in ingest.UPLOAD_ARGS})
        kind = "recording" if env["DIR"] else "video"
        # The launch's line names only the local path's last part. The rig check runs on the UI's Python: PATH's
        # python3 may lack rosbags or apsw
        name = os.path.basename(req["path"].rstrip("/")) + ("/" if os.path.isdir(req["path"]) else "")
        where = f"drive {env['DRIVE']}" if env["DRIVE"] else f"a drive of {env['SOURCE'] or 'your own'}"
        return self._start(
            argv,
            env,
            self.aws.env.lake(),
            hints.cmd("data upload"),
            req["dry_run"],
            {"ingest": kind, "drive": env["DRIVE"] or None, "what": _clean(f"{name} → {where}", 200)},
            "an upload",
        )

    def search(self, req: dict) -> dict:
        """search query (bin/search.sh) after a passing dry run. The script picks the search runtime (billed per
        session) or a search instance (until its billing guard). Searches run side by side: MAX_FOLLOWED caps them.
        This page calls no AWS API: the script does, with the operator's credentials."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to run a search")
        if not isinstance(req, dict) or not set(req) <= SEARCH_KEYS or not isinstance(req.get("dry_run"), bool):
            raise BadKey(f"body must have dry_run (true|false) and only {', '.join(sorted(SEARCH_KEYS - {'dry_run'}))}")
        env = search_env(req)
        # the launch's line: search query's words
        what = shlex.join(search_words(env))
        return self._start(
            ["bin/search.sh", "query"],
            env,
            self.aws.env.lake(),
            hints.cmd("search query"),
            req["dry_run"],
            {"search": True, "what": _clean(what, 200)},
            "a search",
            one=False,
        )

    def search_save(self, req: dict) -> dict:
        """search save (bin/search_save.py) after a passing dry run, one at a time."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to save a set, or copy its command")
        if (
            not isinstance(req, dict)
            or set(req) != {"name", "from", "dry_run"}
            or not isinstance(req["dry_run"], bool)
            or not isinstance(req["from"], list)
        ):
            raise BadKey(
                'body must be {"name": <set name>, "from": ["<search run ID>:<ranks>", …], "dry_run": true|false}'
            )
        env = lib_search.set_request(req["name"], req["from"])
        return self._start(
            [sys.executable, "-I", "bin/search_save.py"],
            env,
            self.aws.env.lake(),
            hints.cmd(["search", "save", env["NAME"]]),
            req["dry_run"],
            {"search_save": True, "what": _clean(f"{env['NAME']}: {env['FROM']}", 200)},
            "a save",
        )

    # --- Cancel an allocated run (the run page's Cancel, --operate) ------------------------------------------------
    def run_cancel(self, req: dict) -> dict:
        """runs cancel of an allocated run, by plan then cancel. Refused unless the listing says ALLOCATED: a running
        run's compute is cancelled from a terminal."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to cancel a run")
        if not isinstance(req, dict) or set(req) != {"dir", "id", "dry_run"} or not isinstance(req["dry_run"], bool):
            raise BadKey('body must be {"dir": <stage>, "id": <run ID>, "dry_run": true|false} and nothing else')
        d, rid = req["dir"], req["id"]
        if not (
            isinstance(d, str)
            and isinstance(rid, str)
            and prefixes.DIR.fullmatch(d)
            and layout.RUN_ID_RE.fullmatch(rid)
        ):
            raise BadKey("dir and id must be a stage and a lower-case ULID run ID")
        info = next((r for r in self.runs(d, where_of(d)) if r["run_id"] == rid), None)
        if not info or info["status"] != "ALLOCATED":
            raise Forbidden(
                f"{d}/{rid} is {info['status'] if info else 'not listed'}, not allocated: cancel it from a "
                f"terminal ({self.stop_cmd('cancel', d, rid)}; its plan says what it would stop)"
            )
        return self._start(
            [*STOP_LAUNCHER, "cancel"],
            {"STAGE": d, "RUN_ID": rid},
            self.aws.env.lake(),
            hints.cmd(["runs", "cancel", f"{d}/{rid}"]),
            req["dry_run"],
            {"cancel": f"{d}/{rid}"},
            "a cancel",
        )

    def _start(
        self,
        argv: list[str],
        options: dict[str, str],
        env: Env,
        label: str,
        dry_run: bool,
        meta: dict,
        what: str,
        one: bool = True,
        stdin: str | None = None,
    ) -> dict:
        """A station form's dry run, or its start after a passing dry run (Launches.start's gates). one: one of its kind
        (meta's first key) at a time."""
        return {
            "launch": self.launches.start(
                argv,
                options,
                env,
                label=label,
                dry_run=dry_run,
                one_of=next(iter(meta)) if one else None,
                what=what,
                meta=meta,
                stdin=stdin,
            )
        }
