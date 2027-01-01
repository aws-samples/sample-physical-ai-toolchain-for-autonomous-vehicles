"""The deployment's context reads: pai.toml lines, the ops dashboard URL, region lists. No Click and no printing
(docs/design/pai-cli.md D7)."""

from __future__ import annotations

import re
from urllib.parse import quote

from pipeline_cli.core import contract, repo
from pipeline_cli.core.aws import Aws
from pipeline_cli.core.env import REGION_RE
from pipeline_cli.core.errors import BadKey


def region_words(text: str) -> str:
    """`us-east-1,us-east-2` -> `us-east-1 us-east-2`, for bin/status.sh and bin/bootstrap-secrets.sh. As a Click
    option type, its ValueError is a usage error, so a word that is not a region never reaches a script."""
    words = [w for w in re.split(r"[,\s]+", text) if w]
    if not words or not all(REGION_RE.fullmatch(w) for w in words):
        raise ValueError(text)
    return " ".join(dict.fromkeys(words))


def network_context(aws: Aws, vpc_id: str, subnet_ids: list[str]) -> list[str]:
    """The pai.toml lines of attach mode for these subnets (stacks/network.py context_lines). BadKey for a bad ID or
    a subnet that context_lines refuses."""
    net = repo.network()
    if not net.VPC_ID_RE.fullmatch(vpc_id):
        raise BadKey(f"{vpc_id!r} is not a VPC ID (vpc- and 8 or 17 lowercase hex digits)")
    if bad := [s for s in subnet_ids if not net.SUBNET_ID_RE.fullmatch(s)]:
        raise BadKey(f"not a subnet ID: {', '.join(bad)}")
    ec2 = aws.client("ec2")
    subnets = ec2.describe_subnets(
        Filters=[{"Name": "vpc-id", "Values": [vpc_id]}, {"Name": "subnet-id", "Values": subnet_ids}]
    )["Subnets"]
    try:
        return net.context_lines(vpc_id, subnet_ids, {"Subnets": subnets}, aws.env.region)
    except ValueError as e:  # a subnet not in the VPC, a public one
        raise BadKey(str(e)) from None


# Each stack's context keys for the artifacts bucket of another region: switch (None: none), bucket, KMS key
_GPU_BUCKET_KEYS = {
    "PhysicalAiAutoDataLake": ("replicateClips", "replicaBucket", "replicaKeyArn"),
    "PhysicalAiAutoLineage": ("lineage", "runsBucket", "runsKeyArn"),
    "PhysicalAiAutoSearchRuntime": (None, "searchModelBucket", "searchModelKeyArn"),
}


def gpu_bucket_context(aws: Aws) -> dict[str, list[str]]:
    """The pai.toml lines that name the artifacts bucket and KMS key to the stacks of another region. They go in the
    git-ignored pai.toml, never into the tracked cdk.json."""
    bucket = contract.get(aws, "artifacts", "bucket")
    key = contract.get(aws, "artifacts", "key-arn")
    cfg = repo.config()
    out = {}
    for stack, (switch, bucket_ctx, key_ctx) in _GPU_BUCKET_KEYS.items():
        values = ([(switch, True)] if switch else []) + [(bucket_ctx, bucket), (key_ctx, key)]
        out[stack] = [f"[{cfg.BY_CTX[bucket_ctx].section}]"] + [
            f"{cfg.BY_CTX[ctx].key} = {cfg.toml_value(v)}" for ctx, v in values
        ]
    return out


def dashboard_url(aws: Aws) -> str:
    """The console URL of the PhysicalAiAutoOps CloudWatch dashboard."""
    name = contract.get(aws, "ops", "dashboard-name")
    region = aws.region_of("gpu")
    return (
        f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}"
        f"#dashboards/dashboard/{quote(name, safe='')}"
    )
