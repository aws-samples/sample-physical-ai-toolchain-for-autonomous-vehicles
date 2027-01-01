"""The data-lake fill in `preflight`, `smoke` and `teardown`, against a fake aws: the data lake in us-west-2, the GPU
stacks in us-east-2 (docs/design/cache-fill.md D2, D12). `setup`: tests/test_setup.py."""

from __future__ import annotations

import re
import subprocess
import sys

import cfn
import pytest
from stacks import context, pins
from helpers import CLI, fake_aws_env, write_exe
from test_setup import CL, FILLED, IMAGE, KEYS, READ, REF, TARS, _run, _section

ROOT = cfn.REPO_ROOT
LAKE_SECTION = "Data-lake fill of the captions (us-west-2)"
FILL = f"{CLI} cache fill --models {','.join(KEYS)}"


# --- preflight ------------------------------------------------------------------------------------------------------
def test_preflight_reads_lake_hf_token_the_tar_and_the_image_tag_in_the_data_lake_region(tmp_path):
    """Reads only, in SRC_REGION."""
    r, calls = _run(tmp_path, "bin/preflight.sh", {}, **FILLED, FAKE_REPLICATION="")
    assert "PASS  LakeHfToken (the HF token of the data-lake fill) set after deploy (2 versions)" in _section(
        r.stdout, "Credentials stored in AWS (values are never read)"
    )
    assert _section(r.stdout, LAKE_SECTION) == [
        f"PASS  data-lake cache: the default models are filled (a marker and a tar each): {', '.join(KEYS)}",
        f"PASS  caption image: {REF} (the tag of the deployed caption job) is in ECR (us-west-2)",
        f"PASS  ECR replication (us-west-2): no rule of the registry copies {IMAGE['repo']}",
    ]
    calls = [c for c in calls if c != "--version"]  # the Tools section
    assert all(READ.match(c.split()[1]) or c.startswith("sts get-caller-identity") for c in calls), calls
    lake = [
        c
        for c in calls
        if c.split()[1] in ("head-object", "describe-job-definitions", "describe-images", "describe-registry")
        or "LakeHfToken" in c
    ]
    assert len(lake) == 5 + len(TARS) and all(" --region us-west-2 " in c for c in lake), lake


def test_preflight_and_setup_fail_a_region_without_the_gpu_types(tmp_path):
    """Before the first deploy, which would roll back there. The data lake is in us-west-2, the GPU stacks in us-east-2."""
    r, _ = _run(tmp_path, "bin/preflight.sh", {}, **FILLED, FAKE_REPLICATION="")
    assert _section(r.stdout, "GPU instance types") == [
        "PASS  us-east-2 us-west-2: every GPU instance type that the deploy needs is offered"
    ]
    for script in ("bin/preflight.sh", "bin/setup.sh"):
        r, _ = _run(tmp_path, script, {}, **FILLED, FAKE_REPLICATION="", FAKE_NOT_OFFERED="g6e.xlarge g6e.4xlarge")
        assert r.returncode == 4, r.stdout
        assert "FAIL  us-west-2 does not offer g6e.xlarge, which PhysicalAiAutoIngest needs" in r.stdout, r.stdout
        assert "FAIL  us-east-2 does not offer g6e.4xlarge, which PhysicalAiAutoGpuBatch needs" in r.stdout, r.stdout
        r, _ = _run(tmp_path, script, {}, **FILLED, FAKE_REPLICATION="", FAKE_NO_OFFERS="1")
        assert "WARN  could not read the instance types of each region" in r.stdout, r.stdout


def test_preflight_fails_a_placeholder_lake_hf_token_and_warns_while_the_fill_misses_a_part(tmp_path):
    env = {**FILLED, "FAKE_LAKE_HF": "1", "FAKE_TAR_KEYS": " ".join(f"{t}=0" for t in TARS), "FAKE_IMAGE": "missing"}
    r, _ = _run(tmp_path, "bin/preflight.sh", {}, **env, FAKE_REPLICATION="")
    assert r.returncode == 4
    secret = f"{CLI} secrets set hf --overwrite --region us-east-2 --src-region us-west-2"
    assert (
        f"FAIL  LakeHfToken (the HF token of the data-lake fill) still holds the generated placeholder — run: {secret}"
        in _section(r.stdout, "Credentials stored in AWS (values are never read)")
    )
    assert _section(r.stdout, LAKE_SECTION)[:4] == [
        f"WARN  data-lake cache: default models not filled yet (a marker and a tar each): {', '.join(KEYS)}",
        f"next: {FILL} --src-region us-west-2",
        f"WARN  caption image: {REF} (the tag of the deployed caption job) is not in ECR (us-west-2) yet",
        f"next: {FILL} --fill image --src-region us-west-2",
    ]


def test_preflight_names_a_data_lake_fill_that_is_not_deployed(tmp_path):
    stacks = [s for s, g in CL.STACK_GATES.items() if not g and s != CL.LAKE_STACK]
    env = {"SRC_REGION": "us-west-2", "FAKE_STATUS": "1", "FAKE_REPLICATION": ""}
    r, calls = _run(tmp_path, "bin/preflight.sh", {}, stacks=stacks, **env)
    assert (
        "SKIP  LakeHfToken: PhysicalAiAutoLakeCacheFill not deployed in us-west-2 (it is made while a caption path "
        "runs; a data lake in another region: --src-region / SRC_REGION)"
    ) in _section(r.stdout, "Credentials stored in AWS (values are never read)")
    assert _section(r.stdout, LAKE_SECTION)[:3] == [
        "WARN  PhysicalAiAutoLakeCacheFill (us-west-2): not deployed",
        f"next: {CLI} infra deploy PhysicalAiAutoLakeCacheFill --region us-west-2",
        "a data lake in another region: --src-region / SRC_REGION",
    ]
    assert not [c for c in calls if "LakeHfToken" in c]


@pytest.mark.parametrize(
    "rules,want",
    [
        ("us-east-1\tother-team/", "PASS  ECR replication (us-west-2): no rule of the registry copies {repo}"),
        ("us-east-1\tpai-auto", "WARN  ECR replication (us-west-2): a rule of the registry copies {repo} to us-east-1"),
        ("eu-west-1\t", "WARN  ECR replication (us-west-2): a rule of the registry copies {repo} to eu-west-1"),
        (
            "us-east-1\tother-team/\nus-east-2,eu-west-1\tother-team/,pai-auto/cache/",
            "WARN  ECR replication (us-west-2): a rule of the registry copies {repo} to eu-west-1, us-east-2",
        ),
        (None, "WARN  ECR replication (us-west-2): could not read the rules of the registry (ecr:DescribeRegistry)"),
    ],
    ids=["other filter", "prefix", "no filter", "two rules", "not read"],
)
def test_preflight_warns_on_a_replication_rule_that_copies_the_caption_image(tmp_path, rules, want):
    """The caption image stays in this account's private ECR of its region. A rule whose filter is a prefix of the
    repository, or that has no filter, is a warning."""
    env = {**FILLED, **({} if rules is None else {"FAKE_REPLICATION": rules})}
    r, calls = _run(tmp_path, "bin/preflight.sh", {}, **env)
    got = _section(r.stdout, LAKE_SECTION)[-1]
    assert got.startswith(want.format(repo=IMAGE["repo"])), got
    if want.startswith("WARN") and rules:
        assert got.endswith(
            f"the caption image stays in this account's private ECR of us-west-2 (THIRD_PARTY_LICENSES.md); give the "
            f"rule repository filters that leave {IMAGE['repo']} out"
        ), got
    (call,) = [c for c in calls if c.startswith("ecr describe-registry")]
    assert call.startswith("ecr describe-registry --region us-west-2 --output text --query ")


# --- smoke ----------------------------------------------------------------------------------------------------------
# FAKE_LAKE_STACK=0: the stack is not there. FAKE_PROJECTS: the project count
SMOKE_AWS = r"""
echo "$*" >> "$FAKE_LOG"
case "$*" in
  "sts get-caller-identity"*) echo "arn:aws:sts::123456789012:assumed-role/Operator/me" ;;
  "cloudformation describe-stacks --region us-west-2 --stack-name PhysicalAiAutoLakeCacheFill "*StackStatus*)
    [ "${FAKE_LAKE_STACK:-1}" = 1 ] && echo CREATE_COMPLETE && exit 0
    echo "An error occurred (ValidationError): Stack with id PhysicalAiAutoLakeCacheFill does not exist" >&2; exit 254 ;;
  "cloudformation describe-stacks"*StackStatus*)
    echo "An error occurred (ValidationError): Stack with id x does not exist" >&2; exit 254 ;;
  "codebuild batch-get-projects --region us-west-2 --names pai-auto-lake-cache-fill "*) echo "${FAKE_PROJECTS:-1}" ;;
  "ssm describe-parameters --region us-west-2 "*Values=/pai-auto/lake-cache-fill" "*)
    printf '/pai-auto/lake-cache-fill/project-name\t/pai-auto/lake-cache-fill/hf-secret-arn\n' ;;
  *"--stack-name PhysicalAiAutoIngest --query Stacks[0].Outputs[?OutputKey=='CaptionJobQueue']"*)
    [ -n "${FAKE_CAPTION_QUEUE:-}" ] || exit 254; echo "$FAKE_CAPTION_QUEUE" ;;
  "cloudformation get-template --region us-east-2 --stack-name PhysicalAiAutoHyperPod "*)
    [ -n "${FAKE_HP_TEMPLATE:-}" ] || exit 254; echo "$FAKE_HP_TEMPLATE" ;;
  *) exit 254 ;;
esac
"""
# PhysicalAiAutoHyperPod with the HyperPod captions
HP_CAPTIONS = '{"Resources": {"Policy": {"Properties": {"Statement": [{"Sid": "DataLakeCuratorWordLists"}]}}}}'


def _smoke(tmp_path, **env) -> tuple[subprocess.CompletedProcess, list[str]]:
    tmp_path.mkdir(exist_ok=True)
    log = tmp_path / "aws.log"
    e = {**fake_aws_env(tmp_path, SMOKE_AWS), "SRC_REGION": "us-west-2", "FAKE_LOG": str(log), **env}
    r = subprocess.run(["bash", "bin/smoke.sh"], cwd=ROOT, env=e, capture_output=True, text=True, timeout=120)
    return r, log.read_text().splitlines() if log.exists() else []


def test_smoke_checks_the_project_and_the_contract_of_the_data_lake_fill_in_its_region(tmp_path):
    title = "PhysicalAiAutoLakeCacheFill (us-west-2)"
    r, calls = _smoke(tmp_path)
    assert _section(r.stdout, title) == [
        "PASS  PhysicalAiAutoLakeCacheFill (us-west-2): CREATE_COMPLETE",
        "PASS  PhysicalAiAutoLakeCacheFill: project exists",
        "PASS  PhysicalAiAutoLakeCacheFill: SSM contract /pai-auto/lake-cache-fill/* (2 keys)",
    ]
    assert [c for c in calls if "lake-cache-fill" in c or "LakeCacheFill" in c] == [
        "cloudformation describe-stacks --region us-west-2 --stack-name PhysicalAiAutoLakeCacheFill --query "
        "Stacks[0].StackStatus --output text",
        "codebuild batch-get-projects --region us-west-2 --names pai-auto-lake-cache-fill --query length(projects) "
        "--output text",
        "ssm describe-parameters --region us-west-2 --parameter-filters Key=Path,Option=OneLevel,"
        "Values=/pai-auto/lake-cache-fill Key=Type,Values=String --query Parameters[].Name --output text",
    ]
    r, _ = _smoke(tmp_path / "x", FAKE_PROJECTS="0")
    assert r.returncode == 4 and "FAIL  PhysicalAiAutoLakeCacheFill: project missing" in _section(r.stdout, title)
    r, calls = _smoke(tmp_path / "y", FAKE_LAKE_STACK="0")
    assert _section(r.stdout, title) == ["SKIP  PhysicalAiAutoLakeCacheFill (us-west-2): not deployed"]
    assert not [c for c in calls if c.startswith("codebuild")]
    # HyperPod without the captions: still a SKIP
    r, _ = _smoke(tmp_path / "z", FAKE_LAKE_STACK="0", FAKE_HP_TEMPLATE='{"Resources": {}}')
    assert _section(r.stdout, title) == ["SKIP  PhysicalAiAutoLakeCacheFill (us-west-2): not deployed"]


@pytest.mark.parametrize(
    "env, path",
    [
        ({"FAKE_CAPTION_QUEUE": "pai-auto-caption"}, "the Batch caption job of PhysicalAiAutoIngest"),
        ({"FAKE_HP_TEMPLATE": HP_CAPTIONS}, "the HyperPod captions of PhysicalAiAutoHyperPod (us-east-2)"),
    ],
    ids=["batch", "hyperpod"],
)
def test_smoke_fails_a_missing_data_lake_fill_while_a_caption_path_is_deployed(tmp_path, env, path):
    """No caption job stores a caption without the word lists of the data-lake fill."""
    r, calls = _smoke(tmp_path, FAKE_LAKE_STACK="0", **env)
    assert r.returncode == 4, r.stdout
    assert _section(r.stdout, "PhysicalAiAutoLakeCacheFill (us-west-2)") == [
        f"FAIL  PhysicalAiAutoLakeCacheFill (us-west-2): not deployed while {path} is: no caption is stored without "
        f"its word lists ({CLI} infra deploy PhysicalAiAutoLakeCacheFill --region us-west-2)"
    ]
    assert not [c for c in calls if c.startswith("codebuild")]


# --- teardown -------------------------------------------------------------------------------------------------------
# each fill project has one build in progress
TEARDOWN_AWS = r"""
echo "$*" >> "$FAKE_LOG"
case "$1 $2" in
  "sts get-caller-identity") echo arn:aws:iam::123456789012:user/operator ;;
  "cloudformation list-stacks") printf '%s\t' $FAKE_STACKS; echo ;;
  "batch describe-job-queues") echo '{"jobQueues": []}' ;;
  "cloudformation get-template") echo '{}' ;;
  "codebuild list-builds-for-project") echo "$4:00000000-0000-0000-0000-000000000001" ;;
  "codebuild batch-get-builds") echo "$4" ;;
esac
"""


def _teardown(tmp_path, stacks: list[str]) -> tuple[list[str], list[str]]:
    log = tmp_path / "aws.log"
    env = {**fake_aws_env(tmp_path, TEARDOWN_AWS), "FAKE_STACKS": " ".join(stacks), "FAKE_LOG": str(log)}
    r = subprocess.run(["bash", "bin/teardown.sh"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines(), log.read_text().splitlines()


def test_teardown_stops_the_builds_and_destroys_the_data_lake_fill_before_ingest(tmp_path):
    """Its builds write to the data lake and the caption image's repository, so they stop first. Its destroy passes
    the gates that make app.py synthesize it whatever pai.toml says."""
    stacks = [CL.LAKE_STACK, "PhysicalAiAutoIngest", "PhysicalAiAutoDataLake", "PhysicalAiAutoCacheFill"]
    out, calls = _teardown(tmp_path, stacks)
    build = "pai-auto-lake-cache-fill:00000000-0000-0000-0000-000000000001"
    assert f"cache-fill builds: pai-auto-cache-fill:{build.split(':')[1]} {build}" in out
    stop = out.index(f"  [dry-run] aws codebuild stop-build --id {build} --query build.buildStatus --output text")
    destroys = [ln for ln in out if "[dry-run] npx cdk destroy " in ln]
    order = [ln.split("npx cdk destroy ", 1)[1].split()[0] for ln in destroys]
    assert stop < out.index(destroys[0])
    assert order.index(CL.LAKE_STACK) < order.index("PhysicalAiAutoIngest") < order.index("PhysicalAiAutoDataLake")
    for line in destroys:
        flags = dict(re.findall(r"-c (\w+)=(\S+)", line))
        assert flags["autoCaption"] == flags["lakeCacheFill"] == "true", line
        # the destroy's -c values turn a caption path and the fill on
        assert "autoCaption" in CL.caption_paths(flags) and CL.gate(flags, "lakeCacheFill") == "on"
    listed = "codebuild list-builds-for-project --project-name pai-auto-lake-cache-fill --query ids[:20] --output text"
    assert listed in calls


def test_teardown_without_the_data_lake_fill_adds_no_caption_path_and_keeps_the_fill_on(tmp_path):
    """-c hyperpod=true makes HyperPod lake captions a caption path, which the synth refuses with the fill off."""
    out, calls = _teardown(tmp_path, ["PhysicalAiAutoIngest", "PhysicalAiAutoDataLake"])
    destroys = [ln for ln in out if "[dry-run] npx cdk destroy " in ln]
    assert destroys and not [ln for ln in destroys if "autoCaption" in ln]
    toml = {"autoCaption": "false", "lakeCacheFill": "false", "hyperpodLake": "true"}
    with pytest.raises(ValueError, match="lakeCacheFill=false"):  # what the destroy would meet without it
        context.lake_fill(False, True, CL.gate(toml, "lakeCacheFill") == "on")
    for line in destroys:
        flags = {**toml, **dict(re.findall(r"-c (\w+)=(\S+)", line))}
        assert CL.caption_paths(flags) == ["hyperpod"] and CL.gate(flags, "lakeCacheFill") == "on", line
        assert context.lake_fill(False, True, CL.gate(flags, "lakeCacheFill") == "on"), line
    assert "cache-fill builds: none" in out and not [c for c in calls if c.startswith("codebuild")]


def test_a_data_lake_fill_that_is_still_there_keeps_ingest(tmp_path):
    """No reference joins the two stacks, but the fill's builds run Ingest's code and push to its repository."""
    log = tmp_path / "aws.log"
    still = (
        '  "cloudformation describe-stacks") [ "$4" = PhysicalAiAutoLakeCacheFill ] && echo CREATE_COMPLETE && exit 0\n'
        '    echo "Stack with id $4 does not exist" >&2; exit 254 ;;\n'
    )
    env = fake_aws_env(
        tmp_path, TEARDOWN_AWS.replace('  "cloudformation get-template")', still + '  "cloudformation get-template")')
    )
    cdk = pins.env()["PIN_CDK_CLI_VERSION"]
    write_exe(
        tmp_path / "bin",
        "npx",
        f'[ "$*" = "cdk --version" ] && echo "{cdk} (build 0)" && exit 0\necho "npx $*" >> "$FAKE_LOG"\n'
        f'case "$*" in "cdk destroy {CL.LAKE_STACK} "*) exit 1 ;; esac\n',
    )
    env = {
        **env,
        "FAKE_STACKS": f"{CL.LAKE_STACK} PhysicalAiAutoIngest",
        "FAKE_LOG": str(log),
        "PYTHON": sys.executable,
    }
    r = subprocess.run(
        ["bash", "bin/teardown.sh", "--execute", "--keep-data", "--yes"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 3, r.stdout + r.stderr
    assert (
        f"still present: {CL.LAKE_STACK} (the teardown destroys them before PhysicalAiAutoIngest); PhysicalAiAutoIngest "
        "is kept"
    ) in r.stderr, r.stderr
    destroys = [c.split()[3] for c in log.read_text().splitlines() if c.startswith("npx cdk destroy ")]
    assert destroys == [CL.LAKE_STACK], destroys
