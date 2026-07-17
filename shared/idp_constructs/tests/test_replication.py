"""Unit tests for build_replication_config and NCore replication wiring."""
import importlib
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk import aws_s3 as s3, aws_iam as iam
from aws_cdk.assertions import Match, Template

from idp_constructs import build_replication_config

_NCORE_CDK = str(Path(__file__).resolve().parent.parent.parent.parent
                 / "modules" / "ncore" / "cdk")


def _helper_stack(n_dests: int = 1) -> tuple[cdk.Stack, iam.Role, object]:
    """Synth a minimal stack with build_replication_config."""
    app = cdk.App()
    stack = cdk.Stack(app, "TestRepl", env=cdk.Environment(
        account="123456789012", region="us-east-2"))
    bucket = s3.Bucket(stack, "Src", versioned=True)
    dests = [{"bucket_arn": f"arn:aws:s3:::dest-{i}", "ssm_path": f"/idp/test/dest-{i}"}
             for i in range(n_dests)]
    role, config = build_replication_config(stack, bucket, dests)
    bucket.node.default_child.replication_configuration = config
    return stack, role, config


def test_returns_role_and_config_with_n_rules():
    """build_replication_config returns N rules for N destinations."""
    stack, role, config = _helper_stack(n_dests=3)
    assert isinstance(role, iam.Role)
    template = Template.from_stack(stack)
    template.has_resource_properties("AWS::S3::Bucket", {
        "ReplicationConfiguration": {
            "Rules": Match.array_with([
                Match.object_like({"Id": "repl-0"}),
                Match.object_like({"Id": "repl-1"}),
                Match.object_like({"Id": "repl-2"}),
            ]),
        },
    })


def test_role_trust_policy():
    """Role has trust policy for s3.amazonaws.com."""
    stack, _, _ = _helper_stack()
    template = Template.from_stack(stack)
    template.has_resource_properties("AWS::IAM::Role", {
        "AssumeRolePolicyDocument": {
            "Statement": Match.array_with([
                Match.object_like({
                    "Principal": {"Service": "s3.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }),
            ]),
        },
    })


def test_role_has_source_and_dest_actions():
    """Role has read actions on source + write actions on destinations."""
    stack, _, _ = _helper_stack()
    template = Template.from_stack(stack)
    template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": {
            "Statement": Match.array_with([
                Match.object_like({
                    "Action": Match.array_with(["s3:GetReplicationConfiguration"]),
                }),
                Match.object_like({
                    "Action": Match.array_with(["s3:GetObjectVersionForReplication"]),
                }),
                Match.object_like({
                    "Action": Match.array_with(["s3:ReplicateObject"]),
                }),
            ]),
        },
    })


def test_ncore_stack_replication_with_context():
    """NCore stack with replication_destinations context has ReplicationConfiguration."""
    # Import NCore stack via importlib to avoid stacks namespace collision
    sys.path.insert(0, _NCORE_CDK)
    try:
        spec = importlib.util.spec_from_file_location(
            "ncore_pipeline_stack",
            str(Path(_NCORE_CDK) / "ncore_stacks" / "pipeline_stack.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        NcorePipelineStack = mod.NcorePipelineStack
    finally:
        sys.path.remove(_NCORE_CDK)

    app = cdk.App(context={
        "replication_destinations": ["/idp/fiftyone/input-bucket"],
    })
    stack = NcorePipelineStack(
        app, "TestNcoreRepl",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    template = Template.from_stack(stack)
    # Output bucket should have ReplicationConfiguration with 1 rule
    template.has_resource_properties("AWS::S3::Bucket", {
        "BucketName": "idp-ncore-output-123456789012-us-east-2",
        "ReplicationConfiguration": {
            "Rules": Match.array_with([
                Match.object_like({"Id": "repl-0", "Status": "Enabled"}),
            ]),
        },
    })
    # Replication role ARN published to SSM
    template.has_resource_properties("AWS::SSM::Parameter", {
        "Name": "/idp/ncore/replication-role-arn",
    })
