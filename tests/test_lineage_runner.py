"""bin/lineage.sh (`lineage build`): one runner from the launch template, a dry run, one runner at a time."""

from __future__ import annotations

import subprocess
from pathlib import Path

from helpers import write_exe

ROOT = Path(__file__).resolve().parent.parent

FAKE_AWS = r"""echo "aws $*" >> "$CALLS"
case "$*" in
  *"get-parameter --name /pai-auto/lineage/table-bucket-arn"*)
    [ "${FAKE_LINEAGE:-1}" = 1 ] && echo "arn:aws:s3tables:us-east-2:x:bucket/l" && exit 0
    echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *"get-parameter --name /pai-auto/datalake/bucket"*) echo lake-bucket ;;
  *"get-parameter --name /pai-auto/ingest/private-subnet-ids"*) echo "subnet-0aaa,subnet-0bbb" ;;
  *"get-parameter --name /pai-auto/ingest/vpc-id"*) echo vpc-0abc ;;
  *"get-parameter --name /pai-auto/base/"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *"ec2 describe-subnets"*) printf '%b' "${FAKE_SUBNETS-subnet-0aaa\tus-east-2a\nsubnet-0bbb\tus-east-2b\n}" ;;
  *"ec2 describe-launch-templates"*) echo lt-0abc ;;
  *"ec2 describe-instances"*) echo "${FAKE_BUSY:-}" ;;
  *"ec2 run-instances"*"--dry-run"*)
    echo "An error occurred (DryRunOperation) when calling the RunInstances operation: Request would have succeeded" >&2
    exit 254 ;;
  *"ec2 run-instances"*) echo i-0abc123 ;;
  *) exit 99 ;;
esac
"""
# The runner's cost tags; _run fixes RUN_TAG (bin/lib/cost-tags.sh)
TAGS = (
    "{Key=Project,Value=pai-auto},{Key=Application,Value=sample-physical-ai-autonomous-vehicle-toolchain},"
    "{Key=Environment,Value=default},{Key=CostCenter,Value=unassigned},{Key=Component,Value=lineage},"
    "{Key=Stage,Value=lineage},{Key=RunId,Value=lineage-t1}"
)
TAG_ARGS = f"--tag-specifications ResourceType=instance,Tags=[{TAGS}] ResourceType=volume,Tags=[{TAGS}]"


def _run(tmp_path, **env):
    write_exe(tmp_path, "aws", FAKE_AWS)
    calls = tmp_path / "calls"
    calls.unlink(missing_ok=True)
    e = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "SRC_REGION": "us-east-2",
        "CALLS": str(calls),
        "RUN_TAG": "lineage-t1",
        **env,
    }
    r = subprocess.run(["bash", "bin/lineage.sh"], cwd=ROOT, env=e, capture_output=True, text=True, timeout=60)
    return r, [c for c in calls.read_text().splitlines() if "run-instances" in c] if calls.exists() else []


def test_lineage_build_starts_one_runner_after_its_checks(tmp_path):
    r, runs = _run(tmp_path, DRY_RUN="1")
    assert r.returncode == 0 and "nothing was launched" in r.stdout, r.stderr
    assert runs == [
        "aws ec2 run-instances --launch-template LaunchTemplateId=lt-0abc,Version=$Latest --subnet-id subnet-0aaa "
        f"--count 1 {TAG_ARGS} --dry-run"
    ]
    assert "warning" not in r.stderr, r.stderr
    r, runs = _run(tmp_path)
    assert r.returncode == 0 and "started: i-0abc123" in r.stdout and "lineage/brief/runner.log" in r.stdout, r.stderr
    r, runs = _run(tmp_path, FAKE_BUSY="i-0def456")
    assert r.returncode == 1 and not runs and "still running (i-0def456): one at a time" in r.stderr
    r, runs = _run(tmp_path, FAKE_LINEAGE="0")
    assert r.returncode == 1 and not runs and "PhysicalAiAutoLineage not deployed" in r.stderr


def test_lineage_launches_only_into_a_contract_subnet_without_public_addresses(tmp_path):
    # The launch template sets no network interface, so the subnet's public IP settings apply.
    r, runs = _run(tmp_path, DRY_RUN="1", FAKE_SUBNETS="subnet-0bbb\\tus-east-2b\\n")  # subnet-0aaa maps public IPs
    assert r.returncode == 0 and runs == [
        "aws ec2 run-instances --launch-template LaunchTemplateId=lt-0abc,Version=$Latest "
        f"--subnet-id subnet-0bbb --count 1 {TAG_ARGS} --dry-run"
    ], r.stderr
    assert "subnet-0aaa (SSM contract private-subnet-ids) is not in vpc-0abc" in r.stderr
    r, runs = _run(tmp_path, FAKE_SUBNETS="")
    assert r.returncode == 1 and not runs and "no private subnet in vpc-0abc" in r.stderr
