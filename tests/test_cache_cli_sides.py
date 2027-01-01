"""`pai cache fill` and its status on both sides, in a copy of bin/ with a fake aws (docs/design/cache-fill.md D8)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from helpers import CLI, ROOT, SETTINGS_ENV, fake_aws_env, load_module, write_exe
from pipeline_cli.lib import cache as lib
from stacks import base_stack, pins

GPU, LAKE = "us-east-2", "us-east-1"
NO_TOKEN = dict.fromkeys(("HF_TOKEN",), "")  # what a build that fills no models gets
GPU_PROJECT, LAKE_PROJECT = "pai-auto-cache-fill", "pai-auto-lake-cache-fill"
GPU_M, LAKE_M = pins.cache_manifest(), pins.lake_manifest()
IMAGE = LAKE_M["images"]["caption"]
ARN = "arn:aws:secretsmanager:{}:123456789012:secret:{}-AbCdEf"
UUID = "-0000-4000-8000-000000000000"  # the rest of a build ID after its first 8 hex digits

# answers from FAKE_CFG, logs each call to FAKE_LOG as a JSON list of its words
_AWS = r"""import json, os, sys
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(a) + "\n")
cfg = json.load(open(os.environ["FAKE_CFG"]))
region = a[a.index("--region") + 1] if "--region" in a else os.environ.get("AWS_REGION", "")
def arg(name):
    return a[a.index(name) + 1] if name in a else ""
def fail(code):
    sys.stderr.write(f"An error occurred ({code}) when calling the operation: fake\n")
    sys.exit(254)
if "get-parameter" in a:
    if region in cfg.get("denied", []):
        fail("AccessDeniedException")
    v = cfg["params"].get(region, {}).get(arg("--name"))
    if v is None:
        fail("ParameterNotFound")
    print(v)
elif "list-secret-version-ids" in a:
    print(cfg["versions"].get(arg("--secret-id"), "None"))
elif "describe-images" in a:
    if arg("--repository-name") in cfg.get("ecr_denied", []):
        fail("AccessDeniedException")
    tag = arg("--image-ids").removeprefix("imageTag=")
    tags = cfg["ecr"].get(region, {}).get(arg("--repository-name"))
    if tags is None:
        fail("RepositoryNotFoundException")
    if tag not in tags:
        fail("ImageNotFoundException")
    print(tag)
elif "start-build" in a:
    n = sum(1 for line in open(os.environ["FAKE_LOG"]) if "start-build" in line)
    print(json.loads(arg("--cli-input-json"))["projectName"] + f":{n:08x}-0000-4000-8000-000000000000")
elif "list-builds-for-project" in a:
    print(cfg.get("latest", {}).get(arg("--project-name"), "None"))
elif "batch-get-builds" in a:
    print(f"| {arg('--ids')} | SUCCEEDED |")
else:
    print("None")
"""


_CD = load_module("curator_dockerfile", ROOT / "scripts/curator_dockerfile.py")
# the GPU side's own images (the scenario repository is PhysicalAiAutoScenario's)
CURATOR_TAGS = [_CD.cache_tag(e) for e in _CD.entries(GPU_M).values()]
NUREC_TAG = pins.value("NUREC_SRC_REF")[:12]
OWN_IMAGES = {
    "pai-auto/cache/cosmos-curate": CURATOR_TAGS,
    "pai-auto/cache/nurec-run": [NUREC_TAG],
    "pai-auto/cache/nurec-tools": [NUREC_TAG],
    pins.SCENARIO_IMAGE_REPO: [GPU_M["images"]["scenario"]["tag"]],
}


def _cfg(gpu=True, lake=True, image=True, in_ecr=False, lake_hf=2, own_in_ecr=False) -> dict:
    """FAKE_CFG of both sides deployed, with set HF secrets and no pinned image in ECR. Each flag changes one part."""
    gpu_arn, lake_arn = ARN.format(GPU, "HfToken"), ARN.format(LAKE, "LakeHfToken")
    gpu_params = {"/pai-auto/base/hf-secret-arn": gpu_arn}
    if gpu:
        gpu_params["/pai-auto/cache-fill/project-name"] = GPU_PROJECT
    lake_params = {"/pai-auto/ingest/caption-image-tag": IMAGE["tag"]} if image else {}
    if lake:
        lake_params["/pai-auto/lake-cache-fill/project-name"] = LAKE_PROJECT
        lake_params["/pai-auto/lake-cache-fill/hf-secret-arn"] = lake_arn
    return {
        "params": {GPU: gpu_params, LAKE: lake_params},
        "versions": {gpu_arn: "2", lake_arn: str(lake_hf)},
        "ecr": {
            LAKE: {IMAGE["repo"]: [IMAGE["tag"]] if in_ecr else []},
            GPU: {repo: tags if own_in_ecr else [] for repo, tags in OWN_IMAGES.items()},
        },
    }


@pytest.fixture
def fill(tmp_path):
    """run(cfg, cmd, **env) -> (rc, stdout, stderr, aws calls). Without net_check.sh the GPU check counts versions."""
    repo = tmp_path / "repo"
    shutil.copytree(
        ROOT / "bin", repo / "bin", ignore=shutil.ignore_patterns("__pycache__", "pipeline-ui", "net_check.sh")
    )
    for rel in ("scripts", "stacks", "pipeline_cli", "pyproject.toml"):
        (repo / rel).symlink_to(ROOT / rel)
    bindir, log, cfg_file = tmp_path / "fakebin", tmp_path / "aws.log", tmp_path / "cfg.json"
    bindir.mkdir()
    write_exe(bindir, "aws", _AWS, shebang=f"#!{sys.executable}\n")

    def run(cfg: dict, cmd: str = "run", **env):
        log.write_text("")
        cfg_file.write_text(json.dumps(cfg))
        environ = {
            "PATH": f"{bindir}:{os.path.dirname(sys.executable)}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "PYTHON": sys.executable,
            "REGION": GPU,
            "SRC_REGION": LAKE,
            "FAKE_LOG": str(log),
            "FAKE_CFG": str(cfg_file),
            **SETTINGS_ENV,
            **env,
        }
        r = subprocess.run(
            ["bash", str(repo / "bin/cache-fill.sh"), cmd], capture_output=True, text=True, timeout=120, env=environ
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        return r.returncode, r.stdout, r.stderr, calls

    return run


def _request(project: str, env: dict) -> str:
    """The start-build request of a side: JSON with the default separators."""
    return json.dumps(
        {
            "projectName": project,
            "environmentVariablesOverride": [{"name": k, "value": v, "type": "PLAINTEXT"} for k, v in env.items()],
        }
    )


def _starts(calls, compute: bool = False) -> list[tuple]:
    """(region, {PROJECT, overrides}) of each start-build, in order. With compute, also its computeTypeOverride."""
    out = []
    for c in calls:
        if "start-build" in c:
            req = json.loads(c[c.index("--cli-input-json") + 1])
            env = {v["name"]: v["value"] for v in req["environmentVariablesOverride"]}
            row = (c[c.index("--region") + 1], {"PROJECT": req["projectName"], **env})
            out.append((*row, req.get("computeTypeOverride")) if compute else row)
    return out


def _reads(calls, word: str) -> list[list[str]]:
    return [c for c in calls if any(word in w for w in c)]


def test_without_the_gpu_fill_the_plan_shows_the_data_lake_side_and_the_gpu_setting(fill):
    """[tools.cache-fill] enabled is off by default."""
    rc, out, err, calls = fill(_cfg(gpu=False), DRY_RUN="1")
    assert rc == 0, out + err
    assert (
        f"GPU side: PhysicalAiAutoCacheFill is not deployed in {GPU}. It needs [tools.cache-fill] enabled = true in "
        f"pai.toml; deploy it with `{CLI} infra deploy PhysicalAiAutoCacheFill --region {GPU}`"
    ) in out
    assert f"data-lake side: PhysicalAiAutoLakeCacheFill in {LAKE}" in out
    for key in LAKE_M["default_models"]:
        m = LAKE_M["models"][key]
        assert f"  {key:18} {m['repo_id']}@{m['revision'][:12]}  (~{m['approx_gb']} GB) -> {m['key']}" in out
    assert f"caption image: {IMAGE['repo']}:{IMAGE['tag']} (the tag of the deployed caption job): not in ECR" in out
    assert f"HF token: LakeHfToken of PhysicalAiAutoLakeCacheFill in {LAKE}: set" in out
    req = _request(LAKE_PROJECT, {"FILL": "all", "MODELS": "default", "FORCE": "0"})
    assert f"[dry-run] aws codebuild start-build --region {LAKE} --cli-input-json '{req}'" in out
    assert not _starts(calls)
    # a deployed caption tag that the checkout does not render
    cfg = _cfg(gpu=False)
    cfg["params"][LAKE]["/pai-auto/ingest/caption-image-tag"] = "0" * 12
    rc, out, err, _ = fill(cfg, DRY_RUN="1")
    assert rc == 0 and f"caption image: {IMAGE['repo']}:{'0' * 12} " in out, out + err
    assert f"note: the checkout renders {IMAGE['repo']}:{IMAGE['tag']}; `{CLI} infra deploy PhysicalAiAutoIngest" in out


def test_a_side_that_is_not_deployed_names_its_setting_and_the_src_region(fill):
    rc, out, err, calls = fill(_cfg(gpu=False, lake=False), DRY_RUN="1")
    assert rc == 1 and "nothing was started" in err, out + err
    assert (
        f"data-lake side: PhysicalAiAutoLakeCacheFill is not deployed in {LAKE}. It needs [stages.captions] enabled "
        "(the default) or the HyperPod captions ([stages.hyperpod] lake or lake_bucket), and [tools.lake-cache-fill] "
        f"enabled = true (the default); deploy it with `{CLI} infra deploy PhysicalAiAutoLakeCacheFill --region {LAKE}`"
        "; a data lake in another region: --src-region / SRC_REGION"
    ) in out
    assert not _starts(calls)


def test_a_key_selects_its_side_and_curator_is_the_gpu_side_only(fill):
    rc, out, err, calls = fill(_cfg(), MODELS="cosmos_guardrail1_lists")
    assert rc == 0, out + err
    assert _starts(calls) == [
        (LAKE, {"PROJECT": LAKE_PROJECT, "FILL": "all", "MODELS": "cosmos_guardrail1_lists", "FORCE": "0"})
    ]
    assert "GPU side: MODELS names none of its keys" in out
    assert not _reads(calls, "/pai-auto/cache-fill/project-name") and not _reads(calls, "/pai-auto/base/")
    assert out.count("started: ") == 1 and f"--src-region {LAKE}" in out

    rc, out, err, calls = fill(_cfg(), FILL="curator")
    assert rc == 0, out + err
    gpu = {"PROJECT": GPU_PROJECT, "FILL": "curator", "MODELS": "default", "FORCE": "0", "ALPASIM_DCGM_EXPORTER": "0"}
    assert _starts(calls) == [(GPU, {**gpu, **NO_TOKEN})]  # an empty token
    assert "data-lake side: FILL=curator is the GPU side only" in out
    assert not _reads(calls, "lake-cache-fill") and not _reads(calls, "list-secret-version-ids")


def test_a_nurec_fill_is_the_gpu_side_only_on_the_larger_compute_type(fill):
    """The larger compute type is for the Bazel build."""
    rc, out, err, calls = fill(_cfg(), FILL="nurec")
    assert rc == 0, out + err
    gpu = {"PROJECT": GPU_PROJECT, "FILL": "nurec", "MODELS": "default", "FORCE": "0", "ALPASIM_DCGM_EXPORTER": "0"}
    assert _starts(calls) == [(GPU, {**gpu, **dict.fromkeys(("HF_TOKEN",), "")})]  # an empty token
    (start,) = [c for c in calls if "start-build" in c]
    assert json.loads(start[start.index("--cli-input-json") + 1])["computeTypeOverride"] == "BUILD_GENERAL1_XLARGE"
    tag = pins.value("NUREC_SRC_REF")[:12]
    assert f"pai-auto/cache/nurec-run:{tag}" in out and f"pai-auto/cache/nurec-tools:{tag}" in out
    assert "no GPU" in out and "data-lake side: FILL=nurec is the GPU side only" in out
    assert not _reads(calls, "lake-cache-fill") and not _reads(calls, "list-secret-version-ids")


@pytest.mark.parametrize("what", ["all", "image"])
def test_an_image_build_gets_no_hf_token(fill, what):
    """An empty plaintext HF_TOKEN overrides the project's Secrets Manager variable: the build resolves no secret."""
    rc, out, err, calls = fill(_cfg(), FILL=what)
    assert rc == 0, out + err
    reqs = [json.loads(c[c.index("--cli-input-json") + 1]) for c in calls if "start-build" in c]
    token = {}
    for req in reqs:
        env = {v["name"]: v for v in req["environmentVariablesOverride"]}
        token[req["projectName"], env["FILL"]["value"]] = env.get("HF_TOKEN")
    empty = {"name": "HF_TOKEN", "value": "", "type": "PLAINTEXT"}
    whole = {(LAKE_PROJECT, "all"): None, (GPU_PROJECT, "all"): None}
    whole |= {(GPU_PROJECT, own): empty for own in ("nurec", "curator", "scenario")}
    images = {(LAKE_PROJECT, "image"): empty, (GPU_PROJECT, "image"): empty}
    assert token == (whole if what == "all" else images)
    assert out.count("HF token: none (the request sets HF_TOKEN to an empty value)") == (3 if what == "all" else 2)


def test_an_image_fill_builds_both_images_and_reads_no_token(fill):
    rc, out, err, calls = fill(_cfg(in_ecr=True), FILL="image")
    assert rc == 0, out + err
    # the GPU build's started: line comes last
    assert [(r, e["PROJECT"], e["FILL"]) for r, e in _starts(calls)] == [
        (LAKE, LAKE_PROJECT, "image"),
        (GPU, GPU_PROJECT, "image"),
    ]
    assert out.rstrip().splitlines()[-2].startswith(f"started: {GPU_PROJECT}:")
    assert "no models: FILL=image builds the AlpaSim image only" in out and "builds the caption image only" in out
    assert "(the tag of the deployed caption job): in ECR, the build skips it" in out
    assert not _reads(calls, "list-secret-version-ids") and not _reads(calls, "hf-secret-arn")
    # HyperPod captions only: no caption image to build
    rc, out, err, calls = fill(_cfg(image=False), FILL="image")
    assert rc == 0 and [e["PROJECT"] for _, e in _starts(calls)] == [GPU_PROJECT], out + err
    assert f"data-lake side: no caption image in {LAKE}" in out and "nothing to build" in out
    assert f"`{CLI} infra deploy PhysicalAiAutoIngest --region {LAKE}` publishes it" in out


def test_a_whole_fill_checks_every_build_first_and_starts_the_gpu_fill_last(fill):
    """The UI's Cache page follows the last started: line. Every check comes before the first start."""
    rc, out, err, calls = fill(_cfg())
    assert rc == 0, out + err
    starts = [n for n, c in enumerate(calls) if "start-build" in c]
    # a read of the GPU check, which the plan does not make
    checks = [n for n, c in enumerate(calls) if any("/pai-auto/base/ngc-secret-arn" in w for w in c)]
    assert len(starts) == 5 and checks and max(checks) < min(starts), calls
    gpu = {"PROJECT": GPU_PROJECT, "MODELS": "default", "FORCE": "0", "ALPASIM_DCGM_EXPORTER": "0"}
    assert _starts(calls, compute=True) == [
        (LAKE, {"PROJECT": LAKE_PROJECT, "FILL": "all", "MODELS": "default", "FORCE": "0"}, None),
        (GPU, {**gpu, "FILL": "nurec", **dict.fromkeys(("HF_TOKEN",), "")}, "BUILD_GENERAL1_XLARGE"),
        (GPU, {**gpu, "FILL": "curator", **NO_TOKEN}, None),
        (GPU, {**gpu, "FILL": "scenario", **NO_TOKEN}, None),
        (GPU, {**gpu, "FILL": "all"}, None),
    ]
    assert out.count("follow:  ") == 5
    assert out.rstrip().splitlines()[-2] == f"started: {GPU_PROJECT}:00000005{UUID}"


def test_a_whole_fill_starts_no_build_whose_images_are_all_in_ecr(fill):
    """The tags are immutable, so FORCE=1 changes nothing. A missing image, or a failed ECR read, starts that build."""
    rc, out, err, calls = fill(_cfg(own_in_ecr=True), FORCE="1")
    assert rc == 0, out + err
    assert [(r, e["FILL"]) for r, e in _starts(calls)] == [(LAKE, "all"), (GPU, "all")]
    assert all(out.count(f"no FILL={f} build") == 1 for f in ("nurec", "curator", "scenario"))
    cfg = _cfg(own_in_ecr=True)
    cfg["ecr"][GPU]["pai-auto/cache/nurec-tools"] = []
    cfg["ecr_denied"] = ["pai-auto/cache/cosmos-curate"]
    rc, out, err, calls = fill(cfg)
    assert rc == 0, out + err
    assert [e["FILL"] for _, e in _starts(calls)] == ["all", "nurec", "curator", "all"]
    assert "unknown (AccessDeniedException" in out


def test_a_fill_starts_no_image_build_without_its_ecr_repository(fill):
    """Without its ECR repository an image build would compile and then fail its push."""
    cfg = _cfg()
    del cfg["ecr"][GPU]["pai-auto/cache/nurec-tools"], cfg["ecr"][GPU][pins.SCENARIO_IMAGE_REPO]
    rc, out, err, calls = fill(cfg)
    assert rc == 0, out + err
    assert [e["FILL"] for _, e in _starts(calls)] == ["all", "curator", "all"]
    assert "no repository" in out and "no FILL=nurec build" in out and "no FILL=scenario build" in out
    for own, stack in (("nurec", "PhysicalAiAutoBase"), ("scenario", "PhysicalAiAutoScenario")):
        rc, out, err, calls = fill(cfg, FILL=own)
        assert rc == 1 and not _starts(calls), out + err
        assert f"infra deploy {stack} --region {GPU}" in out + err


def test_a_scenario_fill_is_the_gpu_side_only_and_reads_no_token(fill):
    rc, out, err, calls = fill(_cfg(), FILL="scenario")
    assert rc == 0, out + err
    gpu = {"PROJECT": GPU_PROJECT, "FILL": "scenario", "MODELS": "default", "FORCE": "0", "ALPASIM_DCGM_EXPORTER": "0"}
    assert _starts(calls) == [(GPU, {**gpu, **NO_TOKEN})]  # an empty token
    assert f"{pins.SCENARIO_IMAGE_REPO}:{GPU_M['images']['scenario']['tag']}" in out
    assert "data-lake side: FILL=scenario is the GPU side only" in out
    assert not _reads(calls, "lake-cache-fill") and not _reads(calls, "list-secret-version-ids")


def test_model_keys_fill_only_their_models_and_the_image_of_their_side(fill):
    """With keys, FILL=all starts no Curator, NuRec or scenario build."""
    gpu_key = GPU_M["default_models"][0]
    rc, out, err, calls = fill(_cfg(), MODELS=f"cosmos_guardrail1_lists,{gpu_key}", FORCE="1")
    assert rc == 0, out + err
    assert [(e["FILL"], e["MODELS"], e["FORCE"]) for _, e in _starts(calls)] == [
        ("all", "cosmos_guardrail1_lists", "1"),
        ("all", gpu_key, "1"),
    ]
    assert not _reads(calls, "cosmos-curate") and not _reads(calls, "nurec-") and not _reads(calls, "cache/scenario")


def test_a_check_or_a_contract_read_that_fails_starts_neither_build(fill):
    """Fail closed: a read error other than ParameterNotFound stops both sides."""
    cfg = _cfg()
    cfg["versions"][ARN.format(GPU, "HfToken")] = "1"
    rc, out, err, calls = fill(cfg)
    assert rc == 1 and not _starts(calls), out + err
    assert f"HF token: HfToken of PhysicalAiAutoBase in {GPU}: placeholder" in out
    assert f"ERROR: {CLI} cache fill: nothing was launched" in err
    for denied in (GPU, LAKE):
        rc, out, err, calls = fill({**_cfg(), "denied": [denied]})
        assert rc == 1 and not _starts(calls), out + err
        assert "AccessDeniedException" in err and "not deployed" not in out, out + err


@pytest.mark.parametrize(
    "env,says",
    [
        ({"MODELS": "nope"}, "unknown model key(s) ['nope']"),
        ({"MODELS": "default,cosmos_guardrail1_lists"}, "unknown model key(s) ['default']"),
        ({"MODELS": "cosmos_guardrail1_lists,nope"}, "unknown model key(s) ['nope']"),
        ({"MODELS": "alpamayo1;rm"}, "MODELS must be default, all or model keys"),
        ({"FILL": "everything"}, "FILL must be all|models|image|curator"),
        ({"FORCE": "2"}, "FORCE must be 0 or 1"),
        ({"ALPASIM_DCGM_EXPORTER": "yes"}, "ALPASIM_DCGM_EXPORTER must be 0 or 1"),
    ],
)
def test_a_value_that_a_build_refuses_stops_before_any_aws_call(fill, env, says):
    rc, out, err, calls = fill(_cfg(), **env)
    assert rc == 1 and f"ERROR: {says}" in err and calls == [], out + err


def test_a_dry_run_prints_both_start_build_requests_and_starts_nothing(fill):
    rc, out, err, calls = fill(_cfg(), DRY_RUN="1", FILL="models")
    assert rc == 0, out + err
    gpu = _request(GPU_PROJECT, {"FILL": "models", "MODELS": "default", "FORCE": "0", "ALPASIM_DCGM_EXPORTER": "0"})
    lake = _request(LAKE_PROJECT, {"FILL": "models", "MODELS": "default", "FORCE": "0"})
    assert [line for line in out.splitlines() if line.startswith("[dry-run]")] == [
        f"[dry-run] aws codebuild start-build --cli-input-json '{gpu}'",
        f"[dry-run] aws codebuild start-build --region {LAKE} --cli-input-json '{lake}'",
    ]
    assert not _starts(calls) and not _reads(calls, "ngc-secret-arn")  # no check either


def _in_order(lines: list[str], out: str) -> bool:
    got = iter(out.splitlines())
    return all(any(line == g for g in got) for line in lines)


@pytest.mark.parametrize(
    "env",
    [
        {"MODELS": "alpamayo1,cosmos_guardrail1"},
        {"MODELS": "all", "FORCE": "1"},
        {"FILL": "image", "ALPASIM_DCGM_EXPORTER": "1"},
        {"FILL": "curator"},
    ],
)
def test_the_gpu_side_prints_its_plan_lines_in_their_order(fill, env):
    rc, out, err, _ = fill(_cfg(), DRY_RUN="1", **env)
    assert rc == 0, out + err
    f, models = env.get("FILL", "all"), env.get("MODELS", "default")
    force, dcgm = env.get("FORCE", "0"), env.get("ALPASIM_DCGM_EXPORTER", "0")
    want = []
    if f == "curator":
        cd = load_module("curator_dockerfile", ROOT / "scripts/curator_dockerfile.py")
        want += [f"{n} {e['ref']} {e['commit']} {cd.cache_tag(e)}" for n, e in cd.entries(GPU_M).items()]
    elif f == "image":
        want.append("  no models: FILL=image builds the AlpaSim image only (nothing from Hugging Face)")
    else:
        keys = list(GPU_M["models"]) if models == "all" else models.split(",")
        for k in keys:
            e = GPU_M["models"][k]
            want.append(f"  {k:18} {e['repo_id']}@{e['revision'][:12]}  (~{e.get('approx_gb', '?')} GB)")
        want.append(f"  total ~{sum(GPU_M['models'][k].get('approx_gb', 0) for k in keys)} GB from Hugging Face")
    want.append(f"project: {GPU_PROJECT}  FILL={f} MODELS={models} FORCE={force} ALPASIM_DCGM_EXPORTER={dcgm}")
    token = NO_TOKEN if f in ("curator", "image") else {}  # an empty token: the build reads no Hugging Face
    env = {"FILL": f, "MODELS": models, "FORCE": force, "ALPASIM_DCGM_EXPORTER": dcgm, **token}
    req = _request(GPU_PROJECT, env)
    want.append(f"[dry-run] aws codebuild start-build --cli-input-json '{req}'")
    assert _in_order(want, out), (want, out)


def test_the_status_shows_each_side_and_takes_the_side_of_a_build_from_its_project(fill):
    gpu_id, lake_id = f"{GPU_PROJECT}:00000001{UUID}", f"{LAKE_PROJECT}:00000002{UUID}"
    rc, out, err, calls = fill({**_cfg(gpu=False), "latest": {LAKE_PROJECT: lake_id}}, "status")
    assert rc == 0, out + err
    assert f"GPU side: PhysicalAiAutoCacheFill is not deployed in {GPU}" in out
    assert f"data-lake side (PhysicalAiAutoLakeCacheFill, {LAKE}):" in out and f"| {lake_id} |" in out
    assert [c[1] for c in calls if "batch-get-builds" in c] == [LAKE]
    rc, out, err, calls = fill(_cfg(), "status", BUILD=gpu_id)
    assert rc == 0 and f"GPU side (PhysicalAiAutoCacheFill, {GPU}):" in out and "data-lake side" not in out, out + err
    assert [c[1] for c in calls if "batch-get-builds" in c] == [GPU]
    rc, out, err, _ = fill(_cfg(gpu=False, lake=False), "status")
    assert rc == 1 and "--src-region / SRC_REGION" in out, out + err
    for bad in (f"other-project:00000003{UUID}", "pai-auto-cache-fill:x; rm -rf /"):
        rc, out, err, calls = fill(_cfg(), "status", BUILD=bad)
        assert rc == 1 and "ERROR: BUILD=" in err and not [c for c in calls if "batch-get-builds" in c], err


def test_the_launcher_and_the_library_name_the_same_sides():
    launcher = load_module("pai_cache_fill", ROOT / "bin/cache_fill.py")
    keys = ("component", "stack", "setting", "hint")
    assert {s: [v.get(k) for k in keys] for s, v in launcher.SIDES.items()} == {
        s: [v.get(k) for k in keys] for s, v in lib.SIDES.items()
    }
    assert launcher.FILLS == lib.FILLS and launcher.BUILD_ID.pattern == lib.BUILD_ID.pattern
    # the repositories that decide whether a whole fill starts the image builds
    assert (launcher.CURATOR_REPO, launcher.NUREC_REPOS) == (base_stack.CURATOR_IMAGE_REPO, base_stack.NUREC_REPOS)
    assert set(OWN_IMAGES) == {launcher.CURATOR_REPO, *launcher.NUREC_REPOS, GPU_M["images"]["scenario"]["repo"]}


def test_pai_status_lists_the_running_builds_of_each_side_in_the_region_of_its_stack(tmp_path):
    """A running build bills, so it is a WARN. No project is read in a region without its stack."""
    env = fake_aws_env(
        tmp_path,
        f"""case "$*" in
      "sts get-caller-identity"*) echo arn:aws:sts::123456789012:assumed-role/Operator/me ;;
      *"list-stacks --region {GPU} "*) printf 'PhysicalAiAutoCacheFill\\tCREATE_COMPLETE\\n' ;;
      *"list-stacks --region {LAKE} "*) printf 'PhysicalAiAutoLakeCacheFill\\tCREATE_COMPLETE\\n' ;;
      *"list-builds-for-project --region {GPU} --project-name {GPU_PROJECT} "*) printf 'g:2\\tg:1\\n' ;;
      *"list-builds-for-project --region {LAKE} --project-name {LAKE_PROJECT} "*) printf 'l:2\\tl:1\\n' ;;
      *"batch-get-builds --region {GPU} --ids g:2 g:1 "*) printf 'None\\n' ;;
      *"batch-get-builds --region {LAKE} --ids l:2 l:1 "*) printf 'l:2\\tl:1\\n' ;;
      *) exit 254 ;;
    esac
    """,
    )
    r = subprocess.run(
        ["bash", "bin/status.sh"],
        cwd=ROOT,
        env={**env, "REGIONS": f"{GPU} {LAKE}"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert f"PASS  {GPU_PROJECT}: no running build" in r.stdout, r.stdout
    assert f"WARN  {LAKE_PROJECT}: build running: l:2 l:1 (CodeBuild bills until it ends)" in r.stdout, r.stdout
    assert "list-builds-for-project" not in r.stdout and "batch-get-builds" not in r.stdout, r.stdout
