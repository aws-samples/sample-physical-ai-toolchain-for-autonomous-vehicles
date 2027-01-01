"""bin/deploy.sh and its stack -> gate table (bin/lib/stacks.sh), against a fake aws and npx."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

import cfn
from helpers import (
    CLI,
    CLI_FILES,
    CONFIG_FILES,
    SETTINGS_ENV,
    fake_aws_env,
    feature_flags_cdk_json,
    write_exe,
    run_python,
)
from pipeline_cli import cli
from stacks import config, network, pins, storage

ROOT = cfn.REPO_ROOT


def _lib_run(*call: str) -> subprocess.CompletedProcess:
    """One function of bin/lib/stacks.sh: its name and arguments are argv words, never shell code."""
    return subprocess.run(
        ["bash", "-c", '. bin/lib/stacks.sh; "$@"', "_", *call], cwd=ROOT, capture_output=True, text=True
    )


def _lib(*call: str) -> list[str]:
    r = _lib_run(*call)
    r.check_returncode()
    return r.stdout.split()


def _lib_words(*names: str) -> list[str]:
    """The words of these list variables of bin/lib/stacks.sh."""
    return subprocess.run(
        ["bash", "-c", '. bin/lib/stacks.sh; for v in "$@"; do printf "%s\\n" ${!v}; done', "_", *names],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()


TABLE = dict(line.split(":", 1) for line in _lib_words("PAI_STACK_GATES"))
GATED = {s: g for s, g in TABLE.items() if g}
# a gate that needs another gate to synthesize (app.py stops otherwise, `infra deploy` adds both)
NEEDS = dict(line.split(":", 1) for line in _lib_words("PAI_GATE_NEEDS"))


def test_table_lists_every_stack_of_the_app():
    assert set(TABLE) == cfn.ALL_STACKS
    assert {s for s, g in TABLE.items() if not g} == cfn.DEFAULT_STACKS
    assert _lib("pai_gated_stacks") == list(GATED)
    assert set(NEEDS) | set(NEEDS.values()) <= set(GATED.values())
    # the set-up checks and the UI take a stack's region from this list: the names do not tell it
    assert set(_lib_words("PAI_DATA_LAKE_STACKS")) == cfn.LAKE_STACKS


@pytest.mark.parametrize("stack,gate", sorted(GATED.items()))
def test_each_gate_in_the_table_adds_exactly_its_stack(stack, gate):
    need = NEEDS.get(gate)
    asm = cfn.synth({gate: "true", **({need: "true"} if need else {})})
    needed = {s for s, g in GATED.items() if g == need}
    assert set(asm.templates) == cfn.DEFAULT_STACKS | {stack} | needed
    if need:
        with pytest.raises(RuntimeError, match=re.escape(f"needs {config.line(need, True)}")):
            cfn.synth({gate: "true"})


def test_stack_gate_lookup():
    assert _lib("pai_stack_gate", "PhysicalAiAutoSearch") == ["search"]
    assert _lib("pai_stack_gate", "PhysicalAiAutoCurate-us-west-2") == ["curate"]
    for stack, rc in (("PhysicalAiAutoBase", 0), ("PhysicalAiAutoFoo", 1)):  # no gate: no output
        r = _lib_run("pai_stack_gate", stack)
        assert (r.returncode, r.stdout.split()) == (rc, []), r.stderr


def test_standing_cost_stacks_are_gated_ones():
    # PhysicalAiAutoTracking: the MLflow App bills nothing per AWS, and stays here until a bill confirms it
    assert set(_lib_words("PAI_STANDING_COST_STACKS")) == {
        "PhysicalAiAutoLineage",
        "PhysicalAiAutoHyperPod",
        "PhysicalAiAutoTracking",
    }
    assert set(_lib_words("PAI_STANDING_COST_STACKS")) <= set(GATED)


def test_the_network_and_storage_tables_match_the_app():
    """deploy.sh refuses these keys as -c and checks the network mode against the stacks that publish the VPC."""
    assert _lib_words("PAI_NETWORK_KEYS") == list(network.KEYS)
    assert _lib_words("PAI_STORAGE_KEYS") == [k for pair in storage.BYO_KEYS.values() for k in pair]
    assert set(_lib_words("PAI_NETWORK_STACKS")) == cfn.NETWORK_STACKS
    attach = cfn.synth({**cfn.ALL_FLAGS, **cfn.ATTACH_CONTEXT})
    publishers = {
        s for s, _, r in attach.all_resources("AWS::SSM::Parameter") if r["Properties"]["Name"].endswith("/vpc-id")
    }
    assert {line.split(":")[0] for line in _lib_words("PAI_ATTACH_STACKS")} == publishers


def test_teardown_synthesizes_every_gated_stack(tmp_path):
    """cdk destroy sees only the stacks that the app synthesizes (searchRuntime only while its stack exists)."""
    aws = """case "$1 $2" in
  "sts get-caller-identity") echo arn:aws:iam::123456789012:user/operator ;;
  "cloudformation list-stacks") echo PhysicalAiAutoSearchRuntime ;;
  "batch describe-job-queues") echo '{"jobQueues": []}' ;;
  "cloudformation get-template") echo '{}' ;;
esac
"""
    r = subprocess.run(
        ["bash", "bin/teardown.sh"],
        cwd=ROOT,
        env=fake_aws_env(tmp_path, aws),
        capture_output=True,
        text=True,
        timeout=120,
    )
    destroy = next(ln for ln in r.stdout.splitlines() if "npx cdk destroy" in ln)
    assert set(GATED.values()) <= set(re.findall(r"-c (\w+)=true", destroy)), destroy


def test_teardown_deletes_every_namespace_of_the_lineage_table_bucket(tmp_path):
    """A table bucket that holds a namespace cannot be deleted. After a hand delete of the tables, a run finds none but
    still deletes the namespace."""
    tb = "arn:aws:s3tables:us-east-2:123456789012:bucket/lineage"
    aws = """case "$1 $2" in
  "sts get-caller-identity") echo 123456789012 ;;
  "cloudformation list-stacks") echo PhysicalAiAutoLineage ;;
  "cloudformation describe-stack-resources") echo TB ;;
  "s3tables list-namespaces") echo lineage ;;
  "batch describe-job-queues") echo '{"jobQueues": []}' ;;
  "cloudformation get-template") echo '{}' ;;
esac
""".replace("TB", tb)
    r = subprocess.run(
        ["bash", "bin/teardown.sh", "--keep-data"],
        cwd=ROOT,
        env=fake_aws_env(tmp_path, aws),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert f"[dry-run] aws s3tables delete-namespace --table-bucket-arn {tb} --namespace lineage" in r.stdout, (
        r.stdout + r.stderr
    )


# --- bin/deploy.sh against a fake aws / npx --------------------------------------------------------------------
# FAKE_<component>_<KEY>: the contract parameter <component>/<key>. FAKE_VPC_<stack>: the stack's VPC (default owned,
# "none": attached). FAKE_PARAMS: the names after /pai-auto/. FAKE_TABLES, FAKE_LIVE_METADATA=1: S3 Metadata tables, a
# live configuration. FAKE_PROBE=accepted|other: the probe's put is taken or gets an error other than AccessDenied.
# FAKE_MARKER=1: the model cache marker. FAKE_NOT_OFFERED: instance types that no region offers. FAKE_NO_OFFERS=1: the
# offers cannot be read.
_GUARD_AWS = """\
  *"s3api put-object"*) [ "${FAKE_PROBE:-}" = accepted ] && { echo '{"ETag": "x"}'; exit 0; }
    [ "${FAKE_PROBE:-}" = other ] && { echo "An error occurred (NoSuchBucket)" >&2; exit 254; }
    echo "An error occurred (AccessDenied) when calling the PutObject operation: explicit deny" >&2; exit 254 ;;
  *"sts get-caller-identity"*) echo 123456789012 ;;
  *"ec2 describe-instance-type-offerings"*) [ -n "${FAKE_NO_OFFERS:-}" ] && exit 254
    v="$*"; v="${v##*Values=}"; for t in $(echo "${v%% *}" | tr , " "); do
      case " ${FAKE_NOT_OFFERED:-} " in *" $t "*) ;; *) echo "$t" ;; esac; done ;;
  *"s3tables list-tables"*) [ -n "${FAKE_TABLES:-}" ] && { echo "$FAKE_TABLES"; exit 0; }
                            echo "An error occurred (NotFoundException)" >&2; exit 254 ;;
  *"s3api get-bucket-metadata-configuration"*) [ -n "${FAKE_LIVE_METADATA:-}" ] && exit 0; exit 254 ;;
  *"ssm describe-parameters"*) for n in ${FAKE_PARAMS:-}; do echo "/pai-auto/$n"; done ;;
  *"s3api head-object"*) [ -n "${FAKE_MARKER:-}" ] && exit 0; exit 254 ;;
  *"cloudformation describe-stacks"*"StackStatus"*) echo "${FAKE_STACK_STATUS:-CREATE_COMPLETE}" ;;
  *"cloudformation list-stack-resources"*)
    [ -n "${FAKE_NO_STACK:-}" ] && { echo "An error occurred (ValidationError): Stack with id x does not exist" >&2
                                     exit 254; }
    [ -n "${FAKE_RESOURCES+x}" ] && { printf '%b\n' "$FAKE_RESOURCES"; exit 0; }
    s=$(for a in "$@"; do [ "${p:-}" = --stack-name ] && echo "$a"; p="$a"; done)
    v=$(eval echo "\\${FAKE_VPC_$s:-vpc-0owned}")
    printf 'AWS::SSM::Parameter\tCREATE_COMPLETE\tp-1\n'
    [ "$v" = none ] || printf 'AWS::EC2::VPC\tCREATE_COMPLETE\t%s\n' "$v" ;;
  *"ssm get-parameter --name /pai-auto/"*)
    n=$(for a in "$@"; do [ "${p:-}" = --name ] && echo "${a#/pai-auto/}"; p="$a"; done)
    k="FAKE_${n%%/*}_$(echo "${n#*/}" | tr 'a-z-' 'A-Z_')"
    v=$(eval echo "\\${$k:-}"); [ -n "$v" ] && echo "$v" || { echo "An error occurred (ParameterNotFound)" >&2; exit 254; } ;;
"""
CDK_CLI = pins.env()["PIN_CDK_CLI_VERSION"]


def _run(tmp_path, *args, deployed=(), list_fails=False, npx_rc=0, repo=ROOT, **env):
    """bin/deploy.sh with `args`. aws list-stacks answers `deployed` (or fails).
    Returns (result, npx calls, aws calls)."""
    stubs, calls = tmp_path / "stubs", tmp_path / "calls"
    stubs.mkdir(exist_ok=True)
    calls.unlink(missing_ok=True)
    listing = "exit 255" if list_fails else f"printf '%s\\t' {' '.join(deployed) or "''"}; echo"
    write_exe(
        stubs,
        "aws",
        f'''\
        echo "aws $*" >> "{calls}"
        case "$*" in
          "cloudformation list-stacks"*) {listing} ;;
        {_GUARD_AWS}
          *) exit 99 ;;
        esac
        ''',
    )
    # npx may never install a package (npm_config_yes=false). FAKE_CDK_VERSION: a CDK CLI other than the pin
    write_exe(
        stubs,
        "npx",
        f'''\
        [ "${{npm_config_yes:-}}" = false ] || {{ echo "npx could install a package" >&2; exit 97; }}
        [ "$*" = "cdk --version" ] && {{ echo "${{FAKE_CDK_VERSION-{CDK_CLI} (build 0000000)}}"; exit 0; }}
        echo "npx $*" >> "{calls}"; exit {npx_rc}
        ''',
    )
    e = {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "PYTHON": sys.executable,
        "FAKE_datalake_BUCKET": "pai-lake",
        **env,
    }
    if repo == ROOT:  # the checkout's pai.toml and cdk.json may hold a deployment's gates
        e = {**SETTINGS_ENV, "PAI_CDK_JSON": feature_flags_cdk_json(tmp_path), **e}
    r = subprocess.run(["bash", "bin/deploy.sh", *args], cwd=repo, env=e, capture_output=True, text=True)
    lines = calls.read_text().splitlines() if calls.exists() else []
    return r, [x for x in lines if x.startswith("npx ")], [x for x in lines if x.startswith("aws ")]


@pytest.mark.parametrize("cmd", ["synth", "deploy"])
def test_cdk_runs_only_at_the_pinned_version(tmp_path, cmd):
    r, npx, aws = _run(tmp_path, cmd, "PhysicalAiAutoBase", FAKE_CDK_VERSION="2.1000.0")
    assert r.returncode == 1 and not npx and not aws, (r.stdout, r.stderr)
    assert f"not the pinned {CDK_CLI}" in r.stderr and "make bootstrap" in r.stderr


def test_teardown_execute_stops_before_any_change_without_the_pinned_cdk_cli(tmp_path):
    """The CDK CLI check comes before the first AWS call, so a teardown that cannot run cdk destroy terminates no
    instance and cancels no job first."""
    calls = tmp_path / "calls"
    write_exe(tmp_path, "aws", f'echo "aws $*" >> "{calls}"; exit 99\n')
    write_exe(tmp_path, "npx", f'echo "npx $*" >> "{calls}"; [ "$*" = "cdk --version" ] && echo "2.1000.0 (build 0)"\n')
    env = {
        **SETTINGS_ENV,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "PYTHON": sys.executable,
    }
    r = subprocess.run(
        ["bash", "bin/teardown.sh", "--execute", "--keep-data"], cwd=ROOT, capture_output=True, text=True, env=env
    )
    assert r.returncode == 1 and f"not the pinned {CDK_CLI}" in r.stderr, r.stderr
    assert calls.read_text().splitlines() == ["npx cdk --version"]


def test_teardown_confirms_its_region_on_the_command_line_without_a_terminal(tmp_path, monkeypatch):
    """No terminal: as in Claude Code's `!`. The plan's start line does not confirm the region, so the start asks for
    it. Another region stops the script before any AWS call."""
    log = tmp_path / "calls"
    aws = 'echo "aws $*" >> "$FAKE_LOG"\ncase "$1 $2" in\n  "batch describe-job-queues") echo \'{"jobQueues": []}\' ;;\nesac\n'
    env = {**fake_aws_env(tmp_path, aws), "FAKE_LOG": str(log), "PYTHON": sys.executable}
    write_exe(tmp_path / "bin", "npx", f'[ "$*" = "cdk --version" ] && echo "{CDK_CLI} (build 0)"\n')

    def execute(*args: str) -> subprocess.CompletedProcess:  # stdin is no terminal
        return subprocess.run(
            ["bash", "bin/teardown.sh", "--execute", "--keep-data", *args],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )

    r = execute()
    assert r.returncode == 1 and f"pass --confirm-region us-east-2 to {CLI} infra teardown" in r.stderr, r.stderr
    assert "--yes" not in r.stderr and "1. stop running work" not in r.stdout
    log.unlink()
    r = execute("--confirm-region", "us-west-2")
    assert r.returncode == 1 and "--confirm-region us-west-2 is not the region of this teardown (us-east-2)" in r.stderr
    assert not log.exists(), log.read_text()

    for k in ("PATH", "HOME", "FAKE_LOG"):
        monkeypatch.setenv(k, env[k])
    plan = CliRunner().invoke(cli.root, ["infra", "teardown", "--region", "us-east-2", "--keep-data"])
    assert plan.exit_code == 0, plan.output
    [start] = [ln.removeprefix("start it: ") for ln in plan.stderr.splitlines() if ln.startswith("start it: ")]
    assert start == f"{CLI} infra teardown --region us-east-2 --src-region us-east-2 --keep-data --yes"
    log.unlink()
    confirmed = [*start.removeprefix(f"{CLI} ").split(), "--confirm-region", "us-east-2"]
    started = CliRunner().invoke(cli.root, confirmed)
    assert started.exit_code == 0, started.output
    assert "aws ec2 describe-nat-gateways" in log.read_text()  # step 7: it ran past the confirmation


SENTENCE = (
    "I confirm that this deletes all the infrastructure and data of this sample in account 123456789012 and region "
    "us-east-2 on {day}"
)


@pytest.mark.parametrize(
    "flags, answer, goes_on",
    [
        (["--keep-data"], "us-east-2", True),
        (["--keep-data"], "yes", False),
        ([], SENTENCE, True),
        ([], SENTENCE.replace("us-east-2", "us-west-2"), False),
        ([], "us-east-2", False),
        ([], "", False),
        (["--confirm-region", "us-east-2"], SENTENCE, False),
        (["--yes"], SENTENCE, False),
    ],
)
def test_teardown_asks_for_a_confirmation_on_a_terminal(tmp_path, flags, answer, goes_on):
    """The region name with --keep-data. Without it, the sentence with the account, the region and the day, and no
    option takes its place."""
    log = tmp_path / "calls"
    aws = (
        'echo "aws $*" >> "$FAKE_LOG"\ncase "$1 $2" in\n  "batch describe-job-queues") echo \'{"jobQueues": []}\' ;;\n'
        '  "sts get-caller-identity") echo 123456789012 ;;\nesac\n'
    )
    env = {**fake_aws_env(tmp_path, aws), "FAKE_LOG": str(log), "PYTHON": sys.executable}
    write_exe(tmp_path / "bin", "npx", f'[ "$*" = "cdk --version" ] && echo "{CDK_CLI} (build 0)"\n')
    write_exe(tmp_path / "bin", "date", '[ "$*" = +%F ] && echo 2026-01-02 || echo 00:00:00Z\n')
    main, side = os.openpty()
    try:
        os.write(main, (answer.format(day="2026-01-02") + "\n").encode())
        r = subprocess.run(
            ["bash", "bin/teardown.sh", "--execute", *flags],
            cwd=ROOT,
            env=env,
            stdin=side,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        os.close(main)
        os.close(side)
    assert ("1. stop running work" in r.stdout) == goes_on, (r.stdout, r.stderr)
    assert goes_on or (r.returncode == 1 and "othing was changed" in r.stdout + r.stderr), (r.stdout, r.stderr)


def test_teardown_with_the_data_needs_a_terminal(tmp_path):
    env = {**SETTINGS_ENV, "PATH": os.environ["PATH"], "HOME": str(tmp_path), "REGION": "us-east-2"}
    r = subprocess.run(
        ["bash", "bin/teardown.sh", "--execute"],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1 and "start it in your own terminal" in r.stderr and not r.stdout, (r.stdout, r.stderr)
    # the plan refuses the option that its start refuses
    r = subprocess.run(
        ["bash", "bin/teardown.sh", "--confirm-region", "us-east-2"], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert r.returncode == 1 and "without --confirm-region" in r.stderr and not r.stdout, (r.stdout, r.stderr)


def test_a_deploy_stops_before_any_change_in_a_region_without_its_gpu_types(tmp_path):
    """AWS Batch refuses a type that the region does not offer, and the whole deploy would roll back."""
    no_g6 = {"FAKE_NOT_OFFERED": "g6.xlarge g6.2xlarge g6e.xlarge g6e.4xlarge g7e.2xlarge p5.4xlarge"}
    r, npx, _ = _run(tmp_path, "deploy", **no_g6)
    assert r.returncode == 1 and not npx, r.stdout
    assert "us-east-2 does not offer g6.2xlarge, g6e.xlarge, which PhysicalAiAutoIngest needs" in r.stderr, r.stderr
    assert "PhysicalAiAutoGpuBatch needs" in r.stderr and "nothing was deployed" in r.stderr
    # a stack without a GPU queue still deploys there, with no read of the offers
    r, npx, aws = _run(tmp_path, "deploy", "PhysicalAiAutoBase", **no_g6)
    assert r.returncode == 0 and npx and not [a for a in aws if "type-offerings" in a], r.stderr
    # captions off: Ingest needs no GPU type. One missing Transfer type: the setting that leaves it out
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoIngest", FLAGS="-c autoCaption=false", **no_g6)
    assert "does not offer" not in r.stderr, r.stderr
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoGpuBatch", FAKE_NOT_OFFERED="p5.4xlarge")
    assert not npx and 'Set batch_types = ["g7e.2xlarge"] under [stages.transfer]' in r.stderr, r.stderr
    # an unread list warns: the check must not block a role that cannot read it
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoGpuBatch", FAKE_NO_OFFERS="1")
    assert r.returncode == 0 and npx and "cannot read the instance types" in r.stderr, r.stderr


@pytest.mark.parametrize("stack", ["PhysicalAiAutoIngest", "PhysicalAiAutoSearch", "PhysicalAiAutoGpuBatch"])
def test_the_gpu_type_check_names_the_types_of_the_queues(stack):
    """The check reads the types from the settings, and the templates have the same ones."""
    asm = cfn.synth({"search": "true", "anonymise": "true"})
    r = run_python(
        "-I",
        "bin/lib/checklist.py",
        "gpu-types",
        "search=true",
        "anonymise=true",
        cwd=ROOT,
        env={**SETTINGS_ENV, "PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        check=True,
    )
    checked = {ln.split("\t")[0]: set(ln.split("\t")[2].split(",")) for ln in r.stdout.splitlines()}
    queues = {
        t
        for ce in asm.resources(stack, "AWS::Batch::ComputeEnvironment").values()
        for t in ce["Properties"]["ComputeResources"].get("InstanceTypes", [])
    }
    assert checked[stack] == queues - {"optimal"}  # CDK adds it, and each region has it


def test_deploy_without_stacks_is_cdk_deploy_all(tmp_path):
    r, npx, aws = _run(tmp_path, "deploy")
    assert r.returncode == 0, r.stderr
    assert npx == ["npx cdk deploy --all"]
    offers = [a for a in aws if a.startswith("aws ec2 describe-instance-type-offerings --region us-east-2 ")]
    assert len(offers) == 2, aws  # the GPU queues of PhysicalAiAutoIngest and PhysicalAiAutoGpuBatch
    aws = [a for a in aws if a not in offers]
    tables = (
        "aws s3tables list-tables --region us-east-2 --table-bucket-arn "
        "arn:aws:s3tables:us-east-2:123456789012:bucket/aws-s3 --namespace b_pai-auto-{}-123456789012-us-east-2-an "
        "--query tables[].name --output text"
    )
    assert aws[:5] == [
        "aws cloudformation list-stacks --region us-east-2 --query "
        "StackSummaries[?StackStatus!='DELETE_COMPLETE'].StackName --output text",
        "aws sts get-caller-identity --query Account --output text",
        *(tables.format(p) for p in ("artifacts", "datalake", "restricted")),
    ]
    # after the deploy, the write-once probe (below) and nothing else
    assert [
        " ".join(w for w in a.split() if w in ("ssm", "get-parameter", "s3api", "put-object")) for a in aws[5:]
    ] == ["ssm get-parameter", "s3api put-object"], aws


def test_the_deploy_probes_the_write_once_register_and_fails_on_an_accepted_overwrite(tmp_path):
    """A put without If-None-Match must be refused. A brought bucket without DenyRegisterOverwrite accepts it
    (docs/design/s3-layout.md)."""
    r, npx, aws = _run(tmp_path, "deploy", "PhysicalAiAutoDataLake")
    (put,) = [a for a in aws if "put-object" in a]
    assert r.returncode == 0 and "the run register is write-once" in r.stdout, r.stdout + r.stderr
    assert "--bucket pai-lake --key catalog/runs/_probe.json --body " in put and "if-none-match" not in put
    for probe, said in (
        ("accepted", "an unconditional overwrite of the run register was accepted"),
        ("other", "got no AccessDenied"),
    ):
        r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoDataLake", FAKE_PROBE=probe)
        assert r.returncode == 1 and npx and said in r.stderr, (probe, r.stderr)
    r, npx, aws = _run(tmp_path, "deploy", "PhysicalAiAutoDataLake", PLAN="1", FAKE_PROBE="accepted")
    assert (
        r.returncode == 0 and not npx and "the write-once probe" in r.stdout and "catalog/runs/_probe.json" in r.stdout
    )
    assert not [a for a in aws if "put-object" in a]
    r, npx, aws = _run(
        tmp_path, "deploy", "PhysicalAiAutoNuRec", deployed=["PhysicalAiAutoBase"], FAKE_PROBE="accepted"
    )
    assert r.returncode == 0 and not [a for a in aws if "put-object" in a] and "write-once" not in r.stdout


def test_deploy_refuses_leftover_s3_metadata_tables_of_a_storage_bucket(tmp_path):
    """A bucket of the same name gets no new S3 Metadata configuration while the old tables exist. A live
    configuration passes."""
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoDataLake", FAKE_TABLES="journal inventory", PLAN="1")
    assert r.returncode == 1 and not npx
    assert "pai-auto-datalake-123456789012-us-east-2-an (us-east-2) has leftover S3 Metadata tables" in r.stderr
    for env in ({"FAKE_LIVE_METADATA": "1"}, {"FLAGS": "-c s3Metadata=false"}):
        r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoDataLake", FAKE_TABLES="journal inventory", **env)
        assert r.returncode == 0 and npx, (env, r.stderr)
    r, npx, aws = _run(
        tmp_path, "deploy", "PhysicalAiAutoNuRec", FAKE_TABLES="journal", deployed=["PhysicalAiAutoBase"]
    )
    assert r.returncode == 0 and not [a for a in aws if "s3tables" in a], r.stderr


def test_a_named_gated_stack_gets_its_gate_and_only_itself(tmp_path):
    line = "npx cdk deploy PhysicalAiAutoCurate --exclusively -c curate=true"
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoCurate", deployed=["PhysicalAiAutoBase"], PLAN="1")
    assert r.returncode == 0 and not npx and f"+ {line}" in r.stdout, r.stderr
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoCurate", deployed=["PhysicalAiAutoBase"])
    assert r.returncode == 0 and npx == [line], r.stderr


def test_deps_also_updates_the_stacks_it_depends_on(tmp_path):
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoNuRec", DEPS="1")
    assert npx == ["npx cdk deploy PhysicalAiAutoNuRec"], r.stderr


def test_gates_of_deployed_stacks_are_kept(tmp_path):
    """Orchestration's ec2 stages come from the deployed flagged runners: their gates go into every deploy."""
    r, npx, _ = _run(
        tmp_path,
        "deploy",
        "PhysicalAiAutoOrchestration",
        deployed=["PhysicalAiAutoBase", "PhysicalAiAutoCurate", "PhysicalAiAutoSearch", "eksctl-x"],
    )
    assert r.returncode == 0, r.stderr
    assert npx == [
        "npx cdk deploy PhysicalAiAutoOrchestration --exclusively -c orchestration=true -c search=true -c curate=true"
    ]
    assert "gates of the deployed stacks: PhysicalAiAutoSearch PhysicalAiAutoCurate" in r.stdout


def _docker(tmp_path, platforms):
    """A fake docker whose builder lists `platforms`, then more lines: a check that stops reading at the first match
    fails under pipefail."""
    (tmp_path / "stubs").mkdir(exist_ok=True)
    write_exe(
        tmp_path / "stubs",
        "docker",
        f'echo "Platforms: {platforms}"\nsleep 0.2\nfor i in 1 2 3 4 5; do echo " label.$i: value"; done\n',
    )


def test_a_runtime_deploy_needs_arm64_docker_and_the_model_cache(tmp_path):
    """Without the arm64 builder or the cached Cosmos-Embed1, the runtime would roll back minutes after the deploy."""
    rev = pins.cache_manifest()["models"]["cosmos_embed1_448p"]["revision"]
    up = dict(deployed=["PhysicalAiAutoSearch", "PhysicalAiAutoBase"], FAKE_artifacts_BUCKET="gpu-bucket")
    _docker(tmp_path, "linux/amd64")
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoSearchRuntime", FAKE_MARKER="1", **up)
    assert r.returncode == 1 and not npx and "linux/arm64" in r.stderr, r.stderr
    _docker(tmp_path, "linux/amd64, linux/arm64")
    r, npx, aws = _run(tmp_path, "deploy", "PhysicalAiAutoSearchRuntime", **up)
    assert r.returncode == 1 and not npx and f"{CLI} cache fill --models cosmos_embed1_448p" in r.stderr, r.stderr
    assert [a for a in aws if "head-object" in a] == [
        f"aws s3api head-object --region us-east-2 --bucket gpu-bucket --key cache-fill/markers/cosmos_embed1_448p@{rev}"
    ]
    # the gate in FLAGS brings search (no standing cost: no CONFIRM=1). synth and diff build nothing
    r, npx, _ = _run(tmp_path, "deploy", FLAGS="-c searchRuntime=true", FAKE_MARKER="1", FAKE_artifacts_BUCKET="b")
    assert r.returncode == 0 and npx and "-c search=true" in npx[0] and "standing cost" not in r.stderr, r.stderr
    _docker(tmp_path, "linux/amd64")
    for cmd in ("synth", "diff"):
        r, npx, _ = _run(tmp_path, cmd, "PhysicalAiAutoSearchRuntime", deployed=["PhysicalAiAutoSearch"])
        assert r.returncode == 0 and "-c search=true -c searchRuntime=true" in r.stdout, (cmd, r.stderr)


def test_a_first_full_deploy_leaves_the_runtime_out_until_its_model_is_cached(tmp_path):
    """The cache fill needs the artifacts bucket and PhysicalAiAutoCacheFill of the first deploy."""
    cdk = json.loads(Path(feature_flags_cdk_json(tmp_path)).read_text())
    (tmp_path / "rt.json").write_text(json.dumps({**cdk, "context": {**cdk["context"], "searchRuntime": True}}))
    env = dict(PAI_CDK_JSON=str(tmp_path / "rt.json"), CONFIRM="1", FLAGS="-c ingestTriggers=false")
    then = (
        f"Then: {CLI} secrets set all --region us-east-2, {CLI} cache fill --models cosmos_embed1_448p --region "
        f"us-east-2, {CLI} infra deploy PhysicalAiAutoSearchRuntime --region us-east-2"
    )
    cdk_line = "npx cdk deploy --all -c search=true -c ingestTriggers=false -c searchRuntime=false"
    _docker(tmp_path, "linux/arm64")
    for plan in ("1", ""):
        r, npx, _ = _run(tmp_path, "deploy", PLAN=plan, **env)
        assert r.returncode == 0 and f"+ {cdk_line}" in r.stdout and npx == ([] if plan else [cdk_line]), r.stderr
        assert (
            "note: PhysicalAiAutoSearchRuntime waits for Cosmos Embed (Embed1) in the model cache: this deploy leaves "
            f"it out (-c searchRuntime=false). {then}"
        ) in r.stdout.splitlines()
    _docker(tmp_path, "linux/amd64")
    r, npx, _ = _run(tmp_path, "deploy", PLAN="1", **env)
    want = "waits for docker buildx with linux/arm64 and Cosmos Embed (Embed1)"
    assert r.returncode == 0 and want in r.stdout, r.stderr


def test_a_named_runtime_without_its_model_still_stops_in_the_plan_too(tmp_path):
    _docker(tmp_path, "linux/arm64")
    for plan in ("1", ""):
        r, npx, _ = _run(
            tmp_path, "deploy", "PhysicalAiAutoSearchRuntime", deployed=["PhysicalAiAutoSearch"], PLAN=plan
        )
        assert r.returncode == 1 and not npx and "+ npx" not in r.stdout, r.stderr
        assert (
            f"{CLI} cache fill --models cosmos_embed1_448p first (the runtime loads it at start). The order: {CLI} "
            "infra deploy --region us-east-2 (it leaves PhysicalAiAutoSearchRuntime out)"
        ) in r.stderr
        assert r.stderr.rstrip().endswith("— nothing was deployed")


@pytest.mark.parametrize(
    "deployed,extra",
    [
        # an older PhysicalAiAutoSearch, with no search/vector-index-arn or search/vector-key-arn
        (["PhysicalAiAutoSearch", "PhysicalAiAutoBase"], {}),
        # a fresh install: PhysicalAiAutoSearch has no standing cost, so no CONFIRM=1
        (["PhysicalAiAutoBase"], {}),
        (["PhysicalAiAutoBase"], {"DEPS": "1"}),
    ],
)
def test_the_runtime_brings_pipeline_search(tmp_path, deployed, extra):
    """The runtime reads PhysicalAiAutoSearch's contract at deploy, so an older PhysicalAiAutoSearch gains the keys
    first."""
    _docker(tmp_path, "linux/arm64")
    r, npx, _ = _run(
        tmp_path,
        "deploy",
        "PhysicalAiAutoSearchRuntime",
        deployed=deployed,
        FAKE_MARKER="1",
        FAKE_artifacts_BUCKET="gpu-bucket",
        **extra,
    )
    assert r.returncode == 0, r.stderr
    exclusively = "" if extra.get("DEPS") else " --exclusively"  # DEPS=1: also the stacks they depend on
    assert (
        npx
        == [
            f"npx cdk deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime{exclusively} -c search=true "
            "-c searchRuntime=true"
        ]
        and "PhysicalAiAutoSearch is named too" in r.stdout
    )


def test_flags_are_passed_on_and_decide_their_own_gates(tmp_path):
    r, npx, _ = _run(
        tmp_path,
        "deploy",
        deployed=["PhysicalAiAutoCurate"],
        FLAGS="-c dataLakeRead=true -c curate=false -c budget=100",
    )
    assert r.returncode == 0, r.stderr
    assert npx == ["npx cdk deploy --all -c dataLakeRead=true -c curate=false -c budget=100"]


def test_synth_and_diff_select_the_same_way(tmp_path):
    r, npx, _ = _run(tmp_path, "synth", "PhysicalAiAutoSearch")
    assert npx == ["npx cdk synth PhysicalAiAutoSearch --exclusively --quiet -c search=true"], r.stderr
    r, npx, _ = _run(tmp_path, "diff")
    assert npx == ["npx cdk diff"], r.stderr


def test_no_approval_deploys_every_stack_without_the_prompt_and_only_every_stack(tmp_path):
    """infra deploy --all (NO_APPROVAL=1): cdk's own option, never one that FLAGS can pass."""
    r, npx, _ = _run(tmp_path, "deploy", NO_APPROVAL="1")
    assert npx == ["npx cdk deploy --all --require-approval never"], r.stderr
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoBase", NO_APPROVAL="1")
    assert r.returncode == 1 and not npx and "name no STACK" in r.stderr


@pytest.mark.parametrize("flags", ["--force", "-c nokey", "-c a=b --require-approval never", "-c 1a=b", "-c a=b -c"])
def test_flags_take_only_context_pairs(tmp_path, flags):
    r, npx, _ = _run(tmp_path, "deploy", FLAGS=flags)
    assert r.returncode == 1 and not npx
    assert "FLAGS takes -c <key>=<value> pairs only" in r.stderr


@pytest.mark.parametrize("stack", ["--all", "PhysicalAiAutoFoo", "PhysicalAiAutoBase-us-west", "PhysicalAiAutoBase;ls"])
def test_unknown_stacks_are_refused(tmp_path, stack):
    r, npx, _ = _run(tmp_path, "deploy", stack)
    assert r.returncode == 1 and not npx, r.stdout


def test_a_gate_set_false_contradicts_a_named_stack(tmp_path):
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoSearch", FLAGS="-c search=false", CONFIRM="1")
    assert r.returncode == 1 and not npx
    assert "PhysicalAiAutoSearch needs [stages.search] enabled = true, but -c search=false was given" in r.stderr


@pytest.mark.parametrize("args,flags", [(("PhysicalAiAutoLineage",), ""), ((), "-c lineage=true")])
def test_a_new_standing_cost_stack_needs_confirm(tmp_path, args, flags):
    """The plan warns on stdout: the CLI reads the line."""
    stack = "PhysicalAiAutoLineage"
    r, npx, _ = _run(tmp_path, "deploy", *args, FLAGS=flags, PLAN="1")
    assert r.returncode == 0 and not npx and "+ npx cdk deploy" in r.stdout, r.stderr
    assert (
        f"WARNING: {stack} has a standing cost while it exists (docs/cost-model.md): its start needs "
        "--allow-standing-cost"
    ) in r.stdout.splitlines()
    r, npx, _ = _run(tmp_path, "deploy", *args, FLAGS=flags)
    assert r.returncode == 1 and not npx
    assert (
        f"{stack} has a standing cost" in r.stderr and "--allow-standing-cost" in r.stderr and "CONFIRM" not in r.stderr
    )
    r, npx, _ = _run(tmp_path, "deploy", *args, FLAGS=flags, CONFIRM="1")
    assert r.returncode == 0 and len(npx) == 1, r.stderr


def test_the_cli_start_line_of_a_plan_with_a_standing_cost_accepts_it(tmp_path, monkeypatch, no_aws):
    """The start line carries --allow-standing-cost once, also when the command line gives it."""
    from click.testing import CliRunner

    from pipeline_cli import cli

    toml = tmp_path / "pai.toml"
    toml.write_text("[stages.hyperpod]\nenabled = true\n\n[stages.lineage]\nenabled = true\n")
    _run(tmp_path, "deploy", PLAN="1")  # writes the fake aws and npx
    for k, v in {
        "PATH": f"{tmp_path / 'stubs'}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PAI_CONFIG": str(toml),
        "PAI_CDK_JSON": feature_flags_cdk_json(tmp_path),
        "FAKE_datalake_BUCKET": "pai-lake",
    }.items():
        monkeypatch.setenv(k, v)
    words = ["infra", "deploy", "--all", "--region", "us-east-2"]
    for given in ([], ["--allow-standing-cost"]):
        r = CliRunner().invoke(cli.root, [*words, *given])
        assert r.exit_code == 0, r.output
        warned = [x.split()[1] for x in r.stdout.splitlines() if x.endswith("its start needs --allow-standing-cost")]
        assert warned == ["PhysicalAiAutoLineage", "PhysicalAiAutoHyperPod"] and "+ npx cdk deploy --all" in r.stdout
        assert [x for x in r.stderr.splitlines() if "--yes" in x] == [
            f"start it: {CLI} infra deploy --region us-east-2 --src-region us-east-2 --all --allow-standing-cost --yes"
        ]


def test_the_outer_loop_gate_has_a_standing_cost_until_its_machine_is_deployed(tmp_path):
    """flywheelSchedule adds daily GPU runs (PAI_STANDING_COST_GATES). The machine's contract marker shows it is
    deployed."""
    args = ("deploy", "PhysicalAiAutoOrchestration")
    kw = {"FLAGS": "-c flywheelSchedule=true", "deployed": ["PhysicalAiAutoOrchestration"]}
    r, npx, _ = _run(tmp_path, *args, PLAN="1", **kw)
    assert (
        r.returncode == 0
        and not npx
        and (
            "WARNING: PhysicalAiAutoOrchestration with flywheelSchedule has a "
            "standing cost while it is on (docs/cost-model.md): its start needs "
            "--allow-standing-cost"
        )
        in r.stdout.splitlines()
    ), r.stdout + r.stderr
    r, npx, _ = _run(tmp_path, *args, **kw)
    assert r.returncode == 1 and not npx and "--allow-standing-cost" in r.stderr
    r, npx, _ = _run(tmp_path, *args, CONFIRM="1", **kw)
    assert r.returncode == 0 and len(npx) == 1, r.stderr
    marker = {
        "FAKE_orchestration_FLYWHEEL_OUTER_STATE_MACHINE_ARN": "arn:aws:states:us-east-2:0:stateMachine:x"  # pragma: allowlist secret  an environment variable name
    }
    r, npx, _ = _run(tmp_path, *args, **kw, **marker)
    assert r.returncode == 0 and len(npx) == 1, r.stderr
    # its notice reads ops/alerts-key-arn at deploy (PAI_GATE_STACK_NEEDS): an older PhysicalAiAutoOps is named first
    kw["deployed"] = ["PhysicalAiAutoOrchestration", "PhysicalAiAutoOps"]
    r, npx, _ = _run(tmp_path, *args, **kw, **marker)
    assert r.returncode == 0 and "PhysicalAiAutoOps is named too" in r.stdout, r.stdout + r.stderr
    assert [x.split(" --exclusively")[0] for x in npx] == [
        "npx cdk deploy PhysicalAiAutoOps PhysicalAiAutoOrchestration"
    ]
    r, npx, _ = _run(tmp_path, *args, **kw, **marker, FAKE_ops_ALERTS_KEY_ARN="arn:aws:kms:us-east-2:0:key/x")
    assert r.returncode == 0 and [x.split(" --exclusively")[0] for x in npx] == [
        "npx cdk deploy PhysicalAiAutoOrchestration"
    ], r.stdout + r.stderr


def test_a_deployed_standing_cost_stack_needs_no_confirm(tmp_path):
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoHyperPod", deployed=["PhysicalAiAutoHyperPod"])
    assert npx == ["npx cdk deploy PhysicalAiAutoHyperPod --exclusively -c hyperpod=true"], r.stderr
    for cmd in ("diff", "synth"):  # they change nothing
        r, npx, _ = _run(tmp_path, cmd, "PhysicalAiAutoHyperPod")
        assert r.returncode == 0 and len(npx) == 1, r.stderr


def test_second_region_stacks_need_gpu_regions(tmp_path):
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoCurate-us-west-2")
    assert r.returncode == 1 and not npx and '[global] gpu_regions = ["<primary>", "<second>"]' in r.stderr
    r, npx, aws = _run(tmp_path, "deploy", "PhysicalAiAutoCurate-us-west-2", FLAGS="-c gpuRegions=us-east-2,us-west-2")
    assert r.returncode == 0, r.stderr
    assert npx == [
        "npx cdk deploy PhysicalAiAutoCurate-us-west-2 --exclusively -c curate=true -c gpuRegions=us-east-2,us-west-2"
    ]
    assert [a.split()[4] for a in aws] == ["us-east-2", "us-west-2"]


def test_second_region_stacks_take_gpu_regions_from_pai_toml(tmp_path):
    """app.py reads [global] gpu_regions itself, so the cdk command gets no -c gpuRegions."""
    toml = tmp_path / "pai.toml"
    toml.write_text('[global]\ngpu_regions = ["us-east-2", "us-west-2"]\n')
    r, npx, aws = _run(tmp_path, "deploy", "PhysicalAiAutoCurate-us-west-2", PAI_CONFIG=str(toml))
    assert r.returncode == 0, r.stderr
    assert npx == ["npx cdk deploy PhysicalAiAutoCurate-us-west-2 --exclusively -c curate=true"]
    assert [a.split()[4] for a in aws] == ["us-east-2", "us-west-2"]
    toml.write_text('[global]\ngpu_regions = ["us-east-2"]\n')  # one GPU region: no stack of a second one
    r, npx, aws = _run(tmp_path, "deploy", "PhysicalAiAutoCurate-us-west-2", PAI_CONFIG=str(toml))
    assert r.returncode == 1 and not npx and not aws
    toml.write_text('[global]\ngpu_regions = ["us-east-2", "--profile"]\n')
    r, npx, aws = _run(tmp_path, "deploy", PAI_CONFIG=str(toml))
    assert r.returncode == 1 and not npx and not aws


def test_a_gpu_region_outside_region_has_a_suffixed_network_stack(tmp_path):
    """app.py names its network PhysicalAiAutoNetwork-<region> (net_for). Its other stacks have no suffix (gpu_side)."""
    toml = tmp_path / "pai.toml"
    toml.write_text('[global]\ngpu_regions = ["us-west-2"]\n')
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoNetwork-us-west-2", PAI_CONFIG=str(toml))
    assert r.returncode == 0 and npx == ["npx cdk deploy PhysicalAiAutoNetwork-us-west-2 --exclusively"], r.stderr
    for stack in ("PhysicalAiAutoCurate-us-west-2", "PhysicalAiAutoNetwork-us-east-2"):
        r, npx, aws = _run(tmp_path, "deploy", stack, PAI_CONFIG=str(toml))
        assert r.returncode == 1 and not npx and not aws, stack


def test_gpu_regions_must_be_region_names(tmp_path):
    r, npx, aws = _run(tmp_path, "deploy", FLAGS="-c gpuRegions=us-east-2,--profile")
    assert r.returncode == 1 and not npx and not aws


def test_unlisted_stacks_stop_a_deploy_but_not_a_diff(tmp_path):
    r, npx, _ = _run(tmp_path, "deploy", list_fails=True)
    assert r.returncode == 1 and not npx and "nothing was deployed" in r.stderr
    r, npx, _ = _run(tmp_path, "diff", list_fails=True)
    assert r.returncode == 0 and npx == ["npx cdk diff"] and "WARNING" in r.stderr


def test_a_failed_deploy_keeps_cdks_exit_code_and_hints_at_dependencies(tmp_path):
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoNuRec", npx_rc=3)
    assert r.returncode == 3 and len(npx) == 1
    assert "DEPS=1" in r.stderr


def test_usage_and_no_region(tmp_path):
    r, npx, _ = _run(tmp_path, "destroy")
    assert r.returncode == 1 and not npx
    r, npx, aws = _run(tmp_path, "deploy", REGION="")  # the fake aws has no profile region either
    assert r.returncode == 1 and not npx and "no region" in r.stderr
    assert aws == ["aws configure get region"]


# --- the network guard (docs/design/network-attach.md D11, D12) ------------------------------------------------
ATTACH = cfn.ATTACH_CONTEXT
SUBNET_LIST = ",".join(p.split(":")[0] for p in ATTACH["vpcPrivateSubnets"].split(","))


def _sandbox(tmp_path, context: dict) -> Path:
    """A copy of what bin/deploy.sh runs, with `context` as its cdk.json."""
    repo = tmp_path / "repo"
    for rel in (
        "bin/deploy.sh",
        "bin/lib/region.sh",
        "bin/lib/contract.sh",
        "bin/lib/stacks.sh",
        "bin/lib/checklist.py",
        "bin/lib/cdk.sh",
        "stacks/network.py",
        *CONFIG_FILES,
        "stacks/pins.py",
        "app.py",
        *CLI_FILES,
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text((ROOT / rel).read_text())
    shutil.copytree(ROOT / "pins", repo / "pins", dirs_exist_ok=True)  # stacks/pins.py reads the CDK CLI pin from them
    (repo / "cdk.json").write_text(json.dumps({"app": "python3 app.py", "context": context}))
    return repo


ATTACHED = {
    "FAKE_VPC_PhysicalAiAutoIngest": "none",
    "FAKE_VPC_PhysicalAiAutoBase": "none",
    "FAKE_ingest_VPC_ID": ATTACH["vpcId"],
    "FAKE_base_VPC_ID": ATTACH["vpcId"],
    "FAKE_ingest_PRIVATE_SUBNET_IDS": SUBNET_LIST,
    "FAKE_base_PRIVATE_SUBNET_IDS": SUBNET_LIST,
}
BOTH = ["PhysicalAiAutoIngest", "PhysicalAiAutoBase"]


@pytest.mark.parametrize("key,section", [("vpcId", "network"), ("dataLakeBucket", "storage")])
def test_flags_refuse_the_network_and_storage_keys(tmp_path, key, section):
    """Every key of PAI_NETWORK_KEYS and PAI_STORAGE_KEYS (test_the_network_and_storage_tables_match_the_app)."""
    r, npx, aws = _run(tmp_path, "deploy", FLAGS=f"-c {key}=x")
    assert r.returncode == 1 and not npx and not aws
    assert f"{key} goes in pai.toml [{section}], not -c" in r.stderr


def test_an_attached_deployment_with_the_same_network_deploys(tmp_path):
    repo = _sandbox(tmp_path, ATTACH)
    r, npx, aws = _run(tmp_path, "deploy", deployed=BOTH, repo=repo, **ATTACHED)
    assert r.returncode == 0 and npx == ["npx cdk deploy --all"], r.stderr
    reads = [a for a in aws if "list-stack-resources" in a]
    # one listing per stack, in its region (bin/lib/contract.sh pai_stack_resources)
    assert len(reads) == 2 and all(
        "--region us-east-2" in a and "StackResourceSummaries[].[ResourceType,ResourceStatus,PhysicalResourceId]" in a
        for a in reads
    )
    assert not [a for a in aws if "describe-stack-resources" in a]  # it returns only the first 100 resources
    assert any("/pai-auto/base/private-subnet-ids" in a for a in aws)


@pytest.mark.parametrize(
    "context,env,stacks,msg",
    [
        (ATTACH, {}, (), "PhysicalAiAutoIngest owns its VPC vpc-0owned, and pai.toml names vpcId="),
        ({}, ATTACHED, (), "is attached to vpc-0123456789abcdef0, but pai.toml has no vpcId"),
        ({**ATTACH, "vpcId": "vpc-0fedcba9876543210"}, ATTACHED, (), "moving to another VPC is a teardown"),
        (
            {**ATTACH, "vpcPrivateSubnets": ",".join(reversed(ATTACH["vpcPrivateSubnets"].split(",")))},
            ATTACHED,
            (),
            "with subnets appended",
        ),
        (
            {**ATTACH, "vpcPrivateSubnets": ATTACH["vpcPrivateSubnets"] + ",subnet-0123456789abcdef3:us-east-2d"},
            {**ATTACHED, "FAKE_ingest_PRIVATE_SUBNET_IDS": SUBNET_LIST},
            ("PhysicalAiAutoBase",),
            f"needs a full {CLI} infra deploy",
        ),
        (ATTACH, {**ATTACHED, "FAKE_base_VPC_ID": ""}, (), "base/vpc-id cannot be read"),
    ],
)
def test_the_guard_stops_a_deploy_that_changes_the_network_mode(tmp_path, context, env, stacks, msg):
    repo = _sandbox(tmp_path, context)
    r, npx, _ = _run(tmp_path, "deploy", *stacks, deployed=BOTH, repo=repo, **env)
    assert r.returncode == 1 and not npx, r.stderr
    assert msg in r.stderr and "nothing was deployed" in r.stderr, r.stderr
    r, npx, _ = _run(tmp_path, "diff", *stacks, deployed=BOTH, repo=repo, **env)  # a diff changes nothing: a warning
    assert r.returncode == 0 and len(npx) == 1 and "WARNING: " in r.stderr and msg in r.stderr, r.stderr


def test_the_guard_takes_the_mode_from_the_network_stack(tmp_path):
    """Created mode: PhysicalAiAutoNetwork owns the VPC and the other stacks import it through the contract."""
    deployed = ["PhysicalAiAutoNetwork", *BOTH]
    imported = {
        "FAKE_VPC_PhysicalAiAutoIngest": "none",
        "FAKE_VPC_PhysicalAiAutoBase": "none",
        "FAKE_ingest_VPC_ID": "vpc-0owned",
        "FAKE_base_VPC_ID": "vpc-0owned",
    }
    r, npx, _ = _run(tmp_path, "deploy", deployed=deployed, repo=_sandbox(tmp_path, {}), **imported)
    assert r.returncode == 0 and npx == ["npx cdk deploy --all"], r.stderr
    r, npx, _ = _run(tmp_path, "deploy", deployed=deployed, repo=_sandbox(tmp_path, ATTACH), **imported)
    assert r.returncode == 1 and not npx, r.stderr
    assert "PhysicalAiAutoNetwork owns its VPC vpc-0owned, and pai.toml names vpcId=" in r.stderr


def test_appending_a_subnet_takes_a_full_deploy(tmp_path):
    repo = _sandbox(
        tmp_path, {**ATTACH, "vpcPrivateSubnets": ATTACH["vpcPrivateSubnets"] + ",subnet-0123456789abcdef3:us-east-2d"}
    )
    r, npx, _ = _run(tmp_path, "deploy", deployed=BOTH, repo=repo, **ATTACHED)
    assert r.returncode == 0 and npx == ["npx cdk deploy --all"], r.stderr


def test_the_guard_ignores_stacks_deployed_only_in_another_region(tmp_path):
    """list-stacks also covers the GPU regions."""
    repo = _sandbox(tmp_path, ATTACH)
    r, npx, aws = _run(tmp_path, "deploy", deployed=BOTH, repo=repo, FAKE_NO_STACK="1")
    assert r.returncode == 0 and npx == ["npx cdk deploy --all"], r.stderr
    assert not [a for a in aws if "ssm get-parameter" in a and "/datalake/bucket" not in a]  # the probe's only


def test_a_malformed_network_in_cdk_json_stops_every_command(tmp_path):
    repo = _sandbox(tmp_path, {"vpcId": ATTACH["vpcId"]})
    for cmd in ("deploy", "synth"):
        r, npx, _ = _run(tmp_path, cmd, repo=repo)
        assert r.returncode == 1 and not npx and "[network] vpc_id needs [network] private_subnets" in r.stderr


# --- the gates from cdk.json (FLAGS > cdk.json > default) ---------------------------------------------------------
def test_a_change_gate_the_deployed_stack_has_must_be_in_cdk_json_or_flags(tmp_path):
    """A gate that changes an existing stack (bin/lib/checklist.py CHANGES) is not read from the deployed stacks. diff
    only warns."""
    up = dict(deployed=["PhysicalAiAutoIngest"], FAKE_PARAMS="datalake/bucket ingest/anonymise-job-queue")
    repo = _sandbox(tmp_path, {})
    r, npx, _ = _run(tmp_path, "deploy", repo=repo, **up)
    assert r.returncode == 1 and not npx, r.stderr
    assert (
        "PhysicalAiAutoIngest has the anonymisation queue ([stages.anonymise] enabled = true) and pai.toml does not "
        "set it: a deploy without it removes it. Set [stages.anonymise] enabled = true in pai.toml (or "
        "[stages.anonymise] enabled = false to remove it)"
    ) in r.stderr
    r, npx, _ = _run(tmp_path, "diff", repo=repo, **up)
    assert (
        r.returncode == 0
        and npx == ["npx cdk diff"]
        and "WARNING: PhysicalAiAutoIngest has the anonymisation" in r.stderr
    )
    r, npx, _ = _run(tmp_path, "deploy", repo=repo, FLAGS="-c anonymise=false", **up)
    assert r.returncode == 0 and npx == ["npx cdk deploy --all -c anonymise=false"], r.stderr
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoNuRec", repo=repo, **up)
    assert r.returncode == 0 and npx == ["npx cdk deploy PhysicalAiAutoNuRec --exclusively"], r.stderr
    r, npx, _ = _run(tmp_path, "deploy", repo=_sandbox(tmp_path, {"anonymise": True}), **up)
    assert r.returncode == 0 and npx == ["npx cdk deploy --all"], r.stderr  # cdk reads cdk.json itself
    # the dataset import queue, as the anonymisation queue
    imp = dict(deployed=["PhysicalAiAutoIngest"], FAKE_PARAMS="datalake/bucket ingest/dataset-import-job-queue")
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoIngest", repo=repo, **imp)
    assert (
        r.returncode == 1
        and not npx
        and (
            "PhysicalAiAutoIngest has the dataset import queue ([stages.dataset-import] enabled = true)"
            " and pai.toml does not set it"
        )
        in r.stderr
    ), r.stderr
    # PhysicalAiAutoDataLake alone without the gate would drop the recording roles from the restricted bucket's read
    # denies (stacks/storage.py READER_GATES)
    rec = dict(
        deployed=["PhysicalAiAutoDataLake", "PhysicalAiAutoIngest"],
        FAKE_PARAMS="datalake/bucket ingest/recording-job-queue",
    )
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoDataLake", repo=repo, **rec)
    assert (
        r.returncode == 1
        and not npx
        and "the recording queue ([stages.recordings] enabled = true) and pai.toml does not set it" in r.stderr
    ), r.stderr
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoDataLake", repo=_sandbox(tmp_path, {"recordings": True}), **rec)
    assert r.returncode == 0 and npx == ["npx cdk deploy PhysicalAiAutoDataLake --exclusively"], r.stderr
    # the caption job's tags: a deploy without captionTags would drop TAGS=1 and the tags write
    tags = dict(deployed=["PhysicalAiAutoIngest"], FAKE_PARAMS="datalake/bucket ingest/caption-tags")
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoIngest", repo=repo, **tags)
    assert (
        r.returncode == 1
        and not npx
        and (
            "PhysicalAiAutoIngest has the caption job's search tags ([stages.captions] tags = "
            "true) and pai.toml does not set it"
        )
        in r.stderr
    ), r.stderr
    assert "[stages.captions] tags = true" in r.stderr, r.stderr
    # autoCaption is on by default: a deploy without it keeps the caption queue
    cap = dict(deployed=["PhysicalAiAutoIngest"], FAKE_PARAMS="datalake/bucket ingest/caption-job-queue")
    r, npx, _ = _run(tmp_path, "deploy", repo=repo, **cap)
    assert r.returncode == 0 and npx == ["npx cdk deploy --all"], r.stderr
    # PhysicalAiAutoBase holds the dataLakeRead marker, but a deploy of any stack that reads the gate drops it there
    lake = dict(deployed=["PhysicalAiAutoBase", "PhysicalAiAutoDesktop"], FAKE_PARAMS="base/data-lake-clips-bucket")
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoDesktop", repo=repo, **lake)
    assert (
        r.returncode == 1
        and not npx
        and "PhysicalAiAutoDesktop has the data lake read ([storage] data_lake_read = true)" in r.stderr
    ), r.stderr


def test_the_secrets_key_readers_are_the_stacks_that_decrypt_with_it(full_asm):
    """A reader names SecretsKey as key/* of its region. A decrypt of another key names a key of its own stack
    (LakeSecretsKey), which switches with that stack's own deploy."""
    readers, own = set(), set()
    for stack, t in full_asm.templates.items():
        for _lid, _res, st in cfn.iter_policy_statements(t):
            if "kms:EncryptionContext:SecretARN" not in json.dumps(st.get("Condition")):
                continue
            keys = cfn.as_list(st["Resource"])
            if all(cfn.render(k).endswith(":key/*") for k in keys):
                readers.add(stack)
            else:
                assert all(t["Resources"][k["Fn::GetAtt"][0]]["Type"] == "AWS::KMS::Key" for k in keys), (stack, keys)
                own.add(stack)
    assert readers - {"PhysicalAiAutoBase"} == set(_lib_words("PAI_SECRETS_READERS"))
    assert own == {"PhysicalAiAutoLakeCacheFill"}


def test_a_secrets_key_switch_keeps_its_order(tmp_path):
    """On: the deployed readers go in the same run, as they get the key's grant at their own deploy. Off: no other
    stack's secret uses the key, so no order. diff only warns."""
    on = dict(deployed=["PhysicalAiAutoBase", "PhysicalAiAutoDesktop"])  # no base/secrets-key-arn: no key yet
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoBase", **on)
    assert (
        r.returncode == 1
        and not npx
        and "the roles of PhysicalAiAutoDesktop get the key's kms:Decrypt only at their own deploy" in r.stderr
        and "--all" in r.stderr
    ), r.stderr
    r, npx, _ = _run(tmp_path, "diff", "PhysicalAiAutoBase", **on)
    assert r.returncode == 0 and npx and "WARNING: this deploy of PhysicalAiAutoBase moves" in r.stderr, r.stderr
    for args, extra in (
        ((), {}),
        (("PhysicalAiAutoBase", "PhysicalAiAutoDesktop"), {}),
        (("PhysicalAiAutoBase",), {"FAKE_PARAMS": "base/secrets-key-arn"}),
    ):
        r, npx, _ = _run(tmp_path, "deploy", *args, **on, **extra)
        assert r.returncode == 0 and npx, (args, r.stderr)
    off = dict(
        deployed=["PhysicalAiAutoBase", "PhysicalAiAutoGpuBatch"],
        FLAGS="-c secretsKey=false",
        FAKE_PARAMS="base/secrets-key-arn",
        FAKE_base_SECRETS_KEY_ARN="key/fake-key-id",  # pragma: allowlist secret  a made-up KMS key ID
    )
    r, npx, _ = _run(tmp_path, "deploy", **off)
    assert r.returncode == 0 and npx == ["npx cdk deploy --all -c secretsKey=false"], r.stderr


def test_stack_gates_from_cdk_json_take_the_cost_guard_and_an_explicit_false_wins(tmp_path):
    r, npx, _ = _run(tmp_path, "deploy", repo=_sandbox(tmp_path, {"lineage": True}))
    assert r.returncode == 1 and not npx and "PhysicalAiAutoLineage has a standing cost" in r.stderr, r.stderr
    assert "--allow-standing-cost" in r.stderr
    r, npx, _ = _run(tmp_path, "deploy", repo=_sandbox(tmp_path, {"lineage": True}), CONFIRM="1")
    assert r.returncode == 0 and npx == ["npx cdk deploy --all"], r.stderr
    # a deployed gated stack keeps its gate and names it for cdk.json, unless cdk.json sets it false
    r, npx, _ = _run(tmp_path, "deploy", deployed=["PhysicalAiAutoCurate"], repo=_sandbox(tmp_path, {}))
    assert (
        npx == ["npx cdk deploy --all -c curate=true"] and "set [stages.curate] enabled = true in pai.toml" in r.stdout
    ), r.stderr
    r, npx, _ = _run(tmp_path, "deploy", deployed=["PhysicalAiAutoCurate"], repo=_sandbox(tmp_path, {"curate": False}))
    assert (
        npx == ["npx cdk deploy --all"]
        and "pai.toml sets [stages.curate] enabled = false and PhysicalAiAutoCurate is deployed" in r.stdout
    )
    r, npx, _ = _run(tmp_path, "deploy", "PhysicalAiAutoCurate", repo=_sandbox(tmp_path, {"curate": False}))
    assert (
        r.returncode == 1
        and not npx
        and "PhysicalAiAutoCurate needs [stages.curate] enabled = true, but pai.toml turns it off" in r.stderr
    )
