#!/usr/bin/env python3
"""The plan, the checks and the start of `pai cache fill` on both sides of the shared cache, and their build state.

  [MODELS=default|all|<key>,<key>] [FILL=all|models|image|curator|nurec|scenario] [FORCE=1] [ALPASIM_DCGM_EXPORTER=1] \
    [DRY_RUN=1] \
    [REGION=<GPU region>] [SRC_REGION=<data-lake region>] bin/cache-fill.sh run
  [BUILD=<build-id>] [REGION=<GPU region>] [SRC_REGION=<data-lake region>] bin/cache-fill.sh status

The plan reads the checkout's lists (pins/cache.json): the build stops when the deployed copy differs. Every check
comes before the first start-build, which bills build time and writes to the cache, the data lake and ECR.
Exit codes: 0 planned, started or shown; 1 refused, not deployed, or an AWS call failed; 2 usage
(docs/design/cache-fill.md D8).
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The FILL values of scripts/cache_fill.sh
FILLS = ("all", "models", "image", "curator", "nurec", "scenario")
# A whole fill's separate builds, in start order: each gets the project's timeout and fails alone, so a long image
# build does not stop the models
OWN_BUILDS = {
    "nurec": "the NuRec images",
    "curator": "the Cosmos Curator image",
    "scenario": "the scenario preview image",
}
# The same names as stacks/base_stack.py CURATOR_IMAGE_REPO and NUREC_REPOS (no SSM key)
CURATOR_REPO = "pai-auto/cache/cosmos-curate"
NUREC_REPOS = ("pai-auto/cache/nurec-run", "pai-auto/cache/nurec-tools")
REPO_STACK = {"scenario": "PhysicalAiAutoScenario"}
# The NuRec Bazel build (two images of tens of GB) needs more memory and disk than the project's LARGE type. No GPU
NUREC_COMPUTE = "BUILD_GENERAL1_XLARGE"
# Only a fill of models reads Hugging Face. Every other build starts with an empty HF_TOKEN, so it resolves no secret
HF_FILLS = ("all", "models")
NO_TOKEN = dict.fromkeys(("HF_TOKEN",), "")
NO_HF_LINE = "  HF token: none (the request sets HF_TOKEN to an empty value)"
MODELS_RE = re.compile(r"[a-z0-9_,]+")
REGION_RE = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]")
BUILD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,149}:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# The only bin/lib helpers that Aws.bash runs
BASH_FUNCTIONS = ("pai_find", "pai_secret_state", "pai_launch_check")
# component: /pai-auto/<component>/project-name. hf: the contract key of the HF token secret of its build. The same
# components, stacks and settings as pipeline_cli/lib/cache.py SIDES (tests/test_cache_cli_sides.py).
SIDES = {
    "gpu": {
        "name": "GPU side",
        "component": "cache-fill",
        "stack": "PhysicalAiAutoCacheFill",
        "setting": "[tools.cache-fill] enabled = true in pai.toml",
        "hf": ("base", "hf-secret-arn"),
        "hf_name": "HfToken of PhysicalAiAutoBase",
    },
    "lake": {
        "name": "data-lake side",
        "component": "lake-cache-fill",
        "stack": "PhysicalAiAutoLakeCacheFill",
        "setting": "[stages.captions] enabled (the default) or the HyperPod captions ([stages.hyperpod] lake or "
        "lake_bucket), and [tools.lake-cache-fill] enabled = true (the default)",
        "hint": "a data lake in another region: --src-region / SRC_REGION",
        "hf": ("lake-cache-fill", "hf-secret-arn"),
        "hf_name": "LakeHfToken of PhysicalAiAutoLakeCacheFill",
    },
}


class Refused(Exception):
    """A reason not to go on (exit 1, nothing started)."""


class Stop(Exception):
    """A check that printed its own reason (exit 1, nothing started)."""


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def lists() -> dict:
    """The list of each side, rendered from the checkout's pins/."""
    try:
        pins = _load("pai_pins", "stacks/pins.py")
        return {"gpu": pins.cache_manifest(), "lake": pins.lake_manifest()}
    except Exception as e:  # noqa: BLE001  pins/ that do not load or render refuse
        raise Refused(f"cannot read the pins (stacks/pins.py, pins/): {str(e)[:300]}") from None


class Aws:
    """The aws CLI and the helpers of bin/lib, with the operator's credentials, in one region a call."""

    def __init__(self, env: dict):
        self.env = env

    def _env(self, region: str) -> dict:
        return {**self.env, "PAI_REGION": region, "AWS_REGION": region, "AWS_DEFAULT_REGION": region}

    def call(self, region: str, *args: str, out: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["aws", "--region", region, *args], env=self._env(region), capture_output=out, text=True)

    def bash(self, region: str, fn: str, *args: str, out: bool = True) -> subprocess.CompletedProcess:
        """The function fn of bin/lib/contract.sh or bin/lib/secrets.sh with args (words, no shell text)."""
        if fn not in BASH_FUNCTIONS:
            raise ValueError(f"not a helper of bin/lib: {fn}")
        return subprocess.run(
            ["bash", "-c", '. bin/lib/contract.sh && . bin/lib/secrets.sh && "$@"', "cache_fill", fn, *args],
            cwd=ROOT,
            env=self._env(region),
            capture_output=out,
            text=True,
        )

    def find(self, region: str, component: str, key: str) -> str | None:
        """An SSM contract value, None when it is not published. Any other error stops (fail closed)."""
        got = self.bash(region, "pai_find", component, key)
        if got.returncode == 1:
            return None
        if got.returncode != 0:
            raise Refused(f"cannot read /pai-auto/{component}/{key} in {region}: {got.stderr.strip()[:300]}")
        return got.stdout.strip() or None

    def secret_state(self, region: str, component: str, key: str) -> str:
        """set, placeholder or unknown, from the secret's version count (no value is read)."""
        try:
            arn = self.find(region, component, key) or ""
        except Refused:
            arn = ""
        return self.bash(region, "pai_secret_state", region, arn).stdout.strip() or "unknown"


def _code(stderr: str) -> str:
    m = re.search(r"\(([A-Za-z]+)\)", stderr or "")
    return m.group(1) if m else ""


def regions(env: dict) -> dict:
    """The region of each side: the GPU region, and SRC_REGION or else the GPU region."""
    got = subprocess.run(
        ["bash", "-c", ". bin/lib/region.sh && pai_region"], cwd=ROOT, env=env, capture_output=True, text=True
    )
    gpu = got.stdout.strip()
    if not gpu:
        raise Refused("set REGION")
    out = {"gpu": gpu, "lake": env.get("SRC_REGION") or gpu}
    for r in out.values():
        if not REGION_RE.fullmatch(r):
            raise Refused(f"{r[:40]!r} is not a region name")
    return out


def not_deployed(cli: str, side: str, region: str) -> str:
    spec = SIDES[side]
    hint = f"; {spec['hint']}" if spec.get("hint") else ""
    return (
        f"{spec['name']}: {spec['stack']} is not deployed in {region}. It needs {spec['setting']}; deploy it with "
        f"`{cli} infra deploy {spec['stack']} --region {region}`{hint}"
    )


def selection(lst: dict, models: str, fill: str) -> tuple[dict, dict]:
    """The MODELS value of each selected side, and the line of each side that is not. Refused for a key of no list."""
    if fill in OWN_BUILDS:  # GPU side only, and no model key
        return {"gpu": models}, {"lake": f"{SIDES['lake']['name']}: FILL={fill} is the GPU side only"}
    if models in ("default", "all"):
        return dict.fromkeys(SIDES, models), {}
    keys = models.split(",")
    of = {k: side for side in SIDES for k in lst[side]["models"]}
    bad = [k for k in keys if k not in of]
    if bad:
        raise Refused(f"unknown model key(s) {bad}; known: {', '.join(sorted(of))}")
    want = {side: ",".join(k for k in keys if of[k] == side) for side in SIDES}
    want = {side: v for side, v in want.items() if v}
    return want, {s: f"{SIDES[s]['name']}: MODELS names none of its keys" for s in SIDES if s not in want}


def _keys(m: dict, models: str) -> list[str]:
    return list(m["models"]) if models == "all" else m["default_models"] if models == "default" else models.split(",")


def _models(m: dict, keys: list[str], tar: bool) -> None:
    """The plan lines of the model keys."""
    gb = sum(m["models"][k].get("approx_gb", 0) for k in keys)
    for k in keys:
        e = m["models"][k]
        to = f" -> {e['key']}" if tar else ""
        print(f"  {k:18} {e['repo_id']}@{e['revision'][:12]}  (~{e.get('approx_gb', '?')} GB){to}")
    print(f"  total ~{gb} GB from Hugging Face")


def _request(project: str, env: dict, compute: str | None = None) -> str:
    if env["FILL"] not in HF_FILLS:
        env = {**env, **NO_TOKEN}
    # Sent as JSON: the CLI shorthand reads the comma in MODELS=a,b as a list separator
    return json.dumps(
        {
            "projectName": project,
            "environmentVariablesOverride": [{"name": k, "value": v, "type": "PLAINTEXT"} for k, v in env.items()],
            **({"computeTypeOverride": compute} if compute else {}),
        }
    )


def nurec_lines(m: dict) -> tuple[list[str], list[str]]:
    """The plan lines and images of FILL=nurec. Refuses an entry that is not pinned."""
    e = m.get("nurec_images") or {}
    commit, deps, digest = e.get("commit", ""), e.get("dev_deps", ""), e.get("dev_deps_digest", "")
    if not (re.fullmatch(r"[0-9a-f]{40}", commit) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) and deps):
        raise Refused("pins/cache.json: nurec_images needs a 40-hex commit and the dev-deps image by digest")
    images = [f"{repo}:{commit[:12]}" for repo in NUREC_REPOS]
    lines = [
        f"  NuRec {e.get('release', '?')} at {commit} ({m.get('nurec_repo')}), built from source: dev image on "
        f"{deps}@{digest[:19]}…, then bazelisk build //:run //apps:nurec_tools",
        *(f"  -> {i} (an image in ECR is skipped)" for i in images),
        f"  compute: {NUREC_COMPUTE} (no GPU: the build compiles the CUDA code for the architectures of NuRec's "
        ".bazelrc and runs nothing on a GPU)",
    ]
    return lines, images


def curator_lines(m: dict) -> tuple[list[str], list[str]]:
    """The plan lines and images of FILL=curator. Refuses what scripts/curator_dockerfile.py refuses."""
    cd = _load("pai_curator_dockerfile", "scripts/curator_dockerfile.py")
    try:
        entries = cd.entries(m)
    except cd.Refused as e:
        raise Refused(f"pins/cache.json: {e}") from None
    tags = {name: cd.cache_tag(e) for name, e in entries.items()}
    lines = [f"{name} {e['ref']} {e['commit']} {tags[name]}" for name, e in entries.items()]
    return lines, [f"{CURATOR_REPO}:{t}" for t in tags.values()]


def scenario_lines(m: dict) -> tuple[list[str], list[str]]:
    """The plan lines and image of FILL=scenario. Refuses a list without images.scenario."""
    e = (m.get("images") or {}).get("scenario") or {}
    repo, tag, args = e.get("repo", ""), e.get("tag", ""), e.get("args") or {}
    if not (repo and re.fullmatch(r"[0-9a-f]{12}", tag)):
        raise Refused("pins/cache.json: images.scenario renders no repository and tag (stacks/pins.py scenario_image)")
    lines = [
        f"  esmini {args.get('PIN_ESMINI_REF', '?')[:12]} built on {args.get('PIN_UBUNTU_2204', '?').split('@')[0]}, "
        f"run stage {e.get('base', '?').split('@')[0]} with scripts/scenario/requirements.txt",
        f"  -> {repo}:{tag} (an image in ECR is skipped)",
    ]
    return lines, [f"{repo}:{tag}"]


OWN_LINES = {"curator": curator_lines, "nurec": nurec_lines, "scenario": scenario_lines}


def ecr_state(aws: Aws, cli: str, region: str, image: str, stack: str = "PhysicalAiAutoBase") -> str:
    """Whether ECR has <repo>:<tag>, or unknown when the read fails."""
    repo, _, tag = image.rpartition(":")
    query = ("--query", "imageDetails[0].imageTags", "--output", "text")
    got = aws.call(
        region, "ecr", "describe-images", "--repository-name", repo, "--image-ids", f"imageTag={tag}", *query
    )
    code = _code(got.stderr)
    if got.returncode == 0:
        return "in ECR"
    if code == "ImageNotFoundException":
        return "not in ECR"
    if code == "RepositoryNotFoundException":
        return f"no repository (`{cli} infra deploy {stack} --region {region}` makes it)"
    return f"unknown ({code or 'describe-images failed'}; the build checks ECR itself)"


def _gpu_build(region: str, project: str, env: dict, dry: bool, check=None) -> dict:
    """Prints one GPU build's project line and returns the plan that cmd_run starts."""
    if env["FILL"] not in HF_FILLS:
        print(NO_HF_LINE)
    print(f"project: {project}  " + " ".join(f"{k}={v}" for k, v in env.items()))
    req = _request(project, env, NUREC_COMPUTE if env["FILL"] == "nurec" else None)
    if dry:
        print(f"[dry-run] aws codebuild start-build --cli-input-json '{req}'")
    return {"side": "gpu", "region": region, "req": req, "check": check or (lambda: None), "fill": env["FILL"]}


def plan_own(aws: Aws, cli: str, region: str, project: str, env: dict, dry: bool) -> dict | None:
    """A whole fill's separate build, or None when ECR has all its images or lacks a repository (no push).
    The tags are immutable, so FORCE=1 builds no image again. A read that fails plans the build."""
    fill = env["FILL"]
    lines, images = OWN_LINES[fill](lists()["gpu"])
    stack = REPO_STACK.get(fill, "PhysicalAiAutoBase")
    state = {i: ecr_state(aws, cli, region, i, stack) for i in images}
    if all(s == "in ECR" for s in state.values()):
        print(f"GPU side: ECR has {OWN_BUILDS[fill]} ({', '.join(images)}): no FILL={fill} build")
        return None
    if gone := next((s for s in state.values() if s.startswith("no repository")), None):
        print(f"GPU side: {OWN_BUILDS[fill]}: {gone}: no FILL={fill} build")
        return None
    print(f"GPU side, a build of its own: {OWN_BUILDS[fill]}")
    print("\n".join(lines))
    print("  ECR: " + "; ".join(f"{i} {s}" for i, s in state.items()))
    return _gpu_build(region, project, env, dry)


def plan_gpu(aws: Aws, cli: str, region: str, project: str, models: str, fill: str, force: str, dcgm: str, dry: bool):
    """The GPU side's plans in start order: OWN_BUILDS first, the build of FILL last."""
    m, gated, spec = lists()["gpu"], [], SIDES["gpu"]
    if fill in OWN_BUILDS:
        lines, images = OWN_LINES[fill](m)
        print("\n".join(lines))
        # The build pushes to these repositories: without one it would build for hours and then fail its push
        for i in images:
            if (s := ecr_state(aws, cli, region, i, REPO_STACK.get(fill, "PhysicalAiAutoBase"))).startswith("no repo"):
                raise Refused(f"{i}: {s}")
    elif fill == "image":
        print("  no models: FILL=image builds the AlpaSim image only (nothing from Hugging Face)")
    else:
        keys = _keys(m, models)
        _models(m, keys, tar=False)
        # Not "gated": false: the check before billing confirms that the token accepted their terms
        gated = list(dict.fromkeys(m["models"][k]["repo_id"] for k in keys if m["models"][k].get("gated") is not False))
        print(f"  HF token: {spec['hf_name']} in {region}: {aws.secret_state(region, *spec['hf'])}")

    def check():
        # CodeBuild runs outside the VPC, so the GPU subnets' network result does not stop it (nonet). Only a model
        # fill reads HF.
        if fill in ("all", "models"):
            need = "hf" + (f",{','.join(gated)}" if gated else "")
            if aws.bash(region, "pai_launch_check", f"{cli} cache fill", need, "nonet", out=False).returncode:
                raise Stop()

    rest = {"MODELS": models, "FORCE": force, "ALPASIM_DCGM_EXPORTER": dcgm}
    main = _gpu_build(region, project, {"FILL": fill, **rest}, dry, check)
    if fill != "all" or models not in ("default", "all"):
        return [main]  # model keys: a targeted fill of those models and the AlpaSim image
    own = [plan_own(aws, cli, region, project, {"FILL": f, **rest}, dry) for f in OWN_BUILDS]
    return [*(p for p in own if p), main]


def image_line(aws: Aws, cli: str, region: str, img: dict) -> str | None:
    """The caption image at the tag of the deployed caption job, and whether ECR has it; None without one."""
    tag = aws.find(region, "ingest", "caption-image-tag")
    if not tag:
        return None
    query = ("--query", "imageDetails[0].imageTags", "--output", "text")
    got = aws.call(
        region, "ecr", "describe-images", "--repository-name", img["repo"], "--image-ids", f"imageTag={tag}", *query
    )
    code = _code(got.stderr)
    if got.returncode == 0:
        state = "in ECR, the build skips it"
    elif code == "ImageNotFoundException":
        state = "not in ECR, the build makes it"
    elif code == "RepositoryNotFoundException":
        state = f"no repository: `{cli} infra deploy PhysicalAiAutoIngest --region {region}`"
    else:
        state = f"unknown ({code or 'describe-images failed'})"
    line = f"  caption image: {img['repo']}:{tag} (the tag of the deployed caption job): {state}"
    if tag != img["tag"]:
        line += (
            f"\n  note: the checkout renders {img['repo']}:{img['tag']}; `{cli} infra deploy PhysicalAiAutoIngest "
            f"--region {region}` moves the caption job and this fill to it"
        )
    return line


def plan_lake(aws: Aws, cli: str, region: str, project: str, models: str, fill: str, force: str, dry: bool):
    """The data-lake side's plan, or None when it has nothing to do (FILL=image without a caption image)."""
    m, spec, state, line = lists()["lake"], SIDES["lake"], None, None
    if fill in ("all", "image"):
        line = image_line(aws, cli, region, m["images"]["caption"])
        if line is None:
            # PhysicalAiAutoIngest publishes the tag with [stages.captions] enabled
            none = (
                f"no caption image in {region}: no /pai-auto/ingest/caption-image-tag (the captions run on HyperPod "
                f"only, or `{cli} infra deploy PhysicalAiAutoIngest --region {region}` publishes it)"
            )
            if fill == "image":
                print(f"{spec['name']}: {none}: nothing to build")
                return None
            line = f"  caption image: {none}"
    if fill == "image":
        print("  no models: FILL=image builds the caption image only (nothing from Hugging Face)")
        print(NO_HF_LINE)
    else:
        _models(m, _keys(m, models), tar=True)
    if line:
        print(line)
    if fill in ("all", "models"):
        state = aws.secret_state(region, *spec["hf"])
        fix = f" (run: {cli} secrets set hf --overwrite --src-region {region})" if state == "placeholder" else ""
        print(f"  HF token: {spec['hf_name']} in {region}: {state}{fix}")
    print(f"project: {project}  FILL={fill} MODELS={models} FORCE={force}")
    req = _request(project, {"FILL": fill, "MODELS": models, "FORCE": force})
    if dry:
        print(f"[dry-run] aws codebuild start-build --region {region} --cli-input-json '{req}'")

    def check():
        # The placeholder of LakeHfToken stops the start. An unreadable count only warns: the build checks the token
        # and the licence before its download
        if state == "placeholder":
            print(f"ERROR: {spec['hf_name']} in {region} still holds the generated placeholder", file=sys.stderr)
            print(f"run: {cli} secrets set hf --overwrite --src-region {region}", file=sys.stderr)
            print(f"ERROR: {cli} cache fill: nothing was launched", file=sys.stderr)
            raise Stop()
        if state == "unknown":
            print(
                f"WARNING: the version count of {spec['hf_name']} in {region} could not be read; the build "
                "checks the token before its download",
                file=sys.stderr,
            )

    return {"side": "lake", "region": region, "req": req, "check": check, "fill": fill}


def cmd_run(env: dict, cli: str) -> int:
    fill, models = env.get("FILL") or "all", env.get("MODELS") or "default"
    force, dcgm = env.get("FORCE") or "0", env.get("ALPASIM_DCGM_EXPORTER") or "0"
    # ALPASIM_DCGM_EXPORTER=1 builds alpasim-base as AlpaSim's Dockerfile has it, with NVIDIA DCGM and dcgm-exporter.
    # Use it only after your legal team confirms the DCGM terms (THIRD_PARTY_LICENSES.md). The default 0 removes them
    # (scripts/alpasim_dockerfile.py) and tags the image <commit>-nodcgm.
    if dcgm not in ("0", "1"):
        raise Refused("ALPASIM_DCGM_EXPORTER must be 0 or 1")
    if fill not in FILLS:
        raise Refused("FILL must be " + "|".join(FILLS))
    if force not in ("0", "1"):
        raise Refused("FORCE must be 0 or 1")
    if not MODELS_RE.fullmatch(models):
        raise Refused("MODELS must be default, all or model keys (pins/cache.json)")
    want, others = selection(lists(), models, fill)  # the keys are checked before any AWS call
    where, aws, dry = regions(env), Aws(env), env.get("DRY_RUN") == "1"
    plans = []
    for side in SIDES:
        if side not in want:
            print(others[side])
            continue
        region = where[side]
        project = aws.find(region, SIDES[side]["component"], "project-name")
        if not project:
            print(not_deployed(cli, side, region))
            continue
        print(f"{SIDES[side]['name']}: {SIDES[side]['stack']} in {region}")
        if side == "gpu":
            plans += plan_gpu(aws, cli, region, project, want[side], fill, force, dcgm, dry)
        else:
            plans += [p for p in [plan_lake(aws, cli, region, project, want[side], fill, force, dry)] if p]
    if not plans:
        raise Refused("no build to start on the selected sides (the lines above); nothing was started")
    if dry:
        return 0
    for plan in plans:  # every check before the first start
        plan["check"]()
    # The GPU FILL build starts last: the UI's Cache page follows the last started: line (pipeline_cli/ui/launches.py)
    started = []
    for plan in sorted(plans, key=lambda p: p["side"] == "gpu"):
        region, name = plan["region"], SIDES[plan["side"]]["name"]
        out = ("--query", "build.id", "--output", "text")
        got = aws.call(region, "codebuild", "start-build", "--cli-input-json", plan["req"], *out)
        bid = got.stdout.strip()
        if got.returncode or not bid or bid == "None":
            before = f" (started before it: {', '.join(started)})" if started else ""
            raise Refused(f"start-build failed on the {name} (FILL={plan['fill']}){before}: {got.stderr.strip()[:300]}")
        started.append(bid)
        print(f"started: {bid}")
        src = f" --src-region {region}" if plan["side"] == "lake" else ""
        print(f"follow:  {cli} cache status --build {bid}{src}")
    return 0


def cmd_status(env: dict, cli: str) -> int:
    build = env.get("BUILD", "")
    if build and not BUILD_ID.fullmatch(build):
        raise Refused(f"BUILD={build[:160]!r} is not a CodeBuild build ID (<project>:<uuid>)")
    where, aws = regions(env), Aws(env)
    projects = {side: aws.find(where[side], SIDES[side]["component"], "project-name") for side in SIDES}
    sides = list(SIDES)
    if build:
        sides = [s for s in SIDES if projects[s] and build.partition(":")[0] == projects[s]]
        if not sides:
            names = " or ".join(p for p in projects.values() if p) or "a cache fill project"
            raise Refused(f"BUILD={build}: the ID of a build of {names} (<project>:<uuid>)")
    query = "builds[0].{id:id,status:buildStatus,phase:currentPhase,start:startTime,end:endTime,logs:logs.deepLink}"
    rc = 0
    for side in sides:
        region, project = where[side], projects[side]
        if not project:
            print(not_deployed(cli, side, region))
            continue
        print(f"{SIDES[side]['name']} ({SIDES[side]['stack']}, {region}):")
        bid = build
        if not bid:
            latest = ("--project-name", project, "--max-items", "1", "--query", "ids[0]", "--output", "text")
            got = aws.call(region, "codebuild", "list-builds-for-project", *latest)
            if got.returncode:
                print(f"ERROR: list-builds-for-project failed: {got.stderr.strip()[:300]}", file=sys.stderr)
                rc = 1
                continue
            bid = got.stdout.strip()
        if not bid or bid == "None":
            print("  no builds yet")
            continue
        got = aws.call(
            region, "codebuild", "batch-get-builds", "--ids", bid, "--query", query, "--output", "table", out=False
        )
        rc = rc or got.returncode
    return 1 if not any(projects[s] for s in sides) else rc


def main(argv=None, environ=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    env = dict(os.environ if environ is None else environ)
    cmd = {"run": cmd_run, "status": cmd_status}.get(argv[0] if len(argv) == 1 else "")
    if cmd is None:
        print("usage: cache_fill.py run | status (the env of the module doc)", file=sys.stderr)
        return 2
    cli = env.get("PIPELINE_CLI") or runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
    try:
        return cmd(env, cli)
    except Refused as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except Stop:
        return 1


if __name__ == "__main__":
    sys.exit(main())
