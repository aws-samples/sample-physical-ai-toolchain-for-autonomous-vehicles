"""Unit tests for DownloadStack."""
import json

from aws_cdk.assertions import Match, Template

from curate_stacks.download_stack import DownloadStack


def _make_template(app, env) -> Template:
    stack = DownloadStack(app, "TestDownload", env=env)
    return Template.from_stack(stack)


def test_ec2_instance_exists(app, env):
    """Download compute exists as an AutoScalingGroup (multi-AZ).

    The download instance was migrated from a single hard-pinned ec2.Instance
    to an AutoScalingGroup (desired=1) spanning all public subnets, so it is
    resilient to single-AZ capacity shortages. Assert the ASG + its backing
    launch template rather than a bare EC2::Instance.
    """
    template = _make_template(app, env)
    template.resource_count_is("AWS::AutoScaling::AutoScalingGroup", 1)
    template.has_resource("AWS::EC2::LaunchTemplate", {})


def test_iam_role_with_s3_write(app, env):
    """IAM role with S3 write permissions exists."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": {
            "Statement": Match.array_with([
                Match.object_like({
                    "Action": "s3:PutObject",
                    "Effect": "Allow",
                }),
            ]),
        },
    })


def test_hf_token_ssm_reference(app, env):
    """HF token SSM reference present in IAM policy."""
    template = _make_template(app, env)
    template_json = json.dumps(template.to_json())
    assert "idp/credentials/hf-token" in template_json, "Missing HF token SSM reference"


def test_tags_applied(app, env):
    """Tags.apply() called with module='curate'."""
    template = _make_template(app, env)
    template.has_resource("AWS::EC2::VPC", {
        "Properties": {"Tags": Match.array_with([
            {"Key": "idp:module", "Value": "curate"},
        ])},
    })
