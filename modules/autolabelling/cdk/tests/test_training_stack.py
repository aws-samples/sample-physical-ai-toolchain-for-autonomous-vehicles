"""Unit tests for AutolabellingTrainingStack."""
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Match, Template

# Ensure stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autolabelling_cdk.training_stack import AutolabellingTrainingStack


def _make_template(environment: str = "dev") -> Template:
    app = cdk.App(context={
        "gateway_ips": ["203.0.113.1/32"],
    })
    stack = AutolabellingTrainingStack(
        app,
        "TestTraining",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment=environment,
    )
    return Template.from_stack(stack)


def test_training_creates_asg():
    template = _make_template()
    template.has_resource_properties("AWS::AutoScaling::AutoScalingGroup", {
        "MinSize": "0",
        "MaxSize": "1",
    })


def test_training_creates_security_group():
    template = _make_template()
    template.has_resource_properties("AWS::EC2::SecurityGroup", {
        "GroupDescription": "Autolabelling training - SSH access only",
    })


def test_training_creates_launch_template():
    """Verify launch template has 500GB EBS gp3."""
    template = _make_template()
    template.has_resource_properties("AWS::EC2::LaunchTemplate", {
        "LaunchTemplateData": Match.object_like({
            "BlockDeviceMappings": Match.array_with([
                Match.object_like({
                    "Ebs": Match.object_like({
                        "VolumeSize": 500,
                        "VolumeType": "gp3",
                    }),
                }),
            ]),
        }),
    })


def test_training_creates_iam_role():
    template = _make_template()
    template.has_resource_properties("AWS::IAM::Role", {
        "ManagedPolicyArns": Match.array_with([
            Match.object_like({"Fn::Join": Match.any_value()}),
        ]),
    })


# ── Option C compliance tests ────────────────────────────────────────────────

def test_training_owns_no_buckets():
    """Training does not own any buckets (models-bucket is owned by serving stack)."""
    template = _make_template()
    template.resource_count_is("AWS::S3::Bucket", 0)


def test_training_publishes_no_ssm_params():
    """Training reads /idp/autolabelling/models-bucket from serving; publishes nothing."""
    template = _make_template()
    resources = template.find_resources("AWS::SSM::Parameter")
    assert len(resources) == 0, f"Expected 0 SSM params from training, got {len(resources)}"


def test_training_reads_models_bucket_ssm():
    """Training resolves /idp/autolabelling/models-bucket via SSM."""
    import json
    template = _make_template()
    rendered = json.dumps(template.to_json())
    assert "/idp/autolabelling/models-bucket" in rendered, \
        "Training must reference /idp/autolabelling/models-bucket SSM param"


def test_training_ncore_read_only():
    """§5.5 ownership fix: training must NOT have s3:PutObject on ncore's bucket."""
    template = _make_template()
    # The inline policy for ncore bucket should only have GetObject + ListBucket
    template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": Match.object_like({
            "Statement": Match.array_with([
                Match.object_like({
                    "Action": ["s3:GetObject", "s3:ListBucket"],
                }),
            ]),
        }),
    })


# ── Encryption / network guard assertions (spec task 19) ──────────────────────
# Offline synth-based CFN template assertions reusing _make_template().

def test_no_open_ingress_0_0_0_0():
    """No SecurityGroup ingress rule (inline or standalone) allows 0.0.0.0/0. R4.1."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    for logical_id, res in resources.items():
        if res.get("Type") == "AWS::EC2::SecurityGroup":
            for rule in res.get("Properties", {}).get("SecurityGroupIngress", []):
                assert rule.get("CidrIp") != "0.0.0.0/0", (
                    f"{logical_id} has an open 0.0.0.0/0 ingress rule: {rule}"
                )
        if res.get("Type") == "AWS::EC2::SecurityGroupIngress":
            cidr = res.get("Properties", {}).get("CidrIp")
            assert cidr != "0.0.0.0/0", (
                f"{logical_id} is an open 0.0.0.0/0 ingress resource"
            )


def test_no_literal_gateway_ip_in_template():
    """Synthesized template must not embed the old hardcoded gateway IP. R1.8."""
    import json
    # The maintainer's former hardcoded gateway IP must never reappear in synth
    # output. Sourced from the IDP_SCRUB_GATEWAY_IP env var so the real value is
    # not committed to this public repo; skipped when unset.
    import os as _os
    import pytest as _pytest
    forbidden_gateway_ip = _os.environ.get("IDP_SCRUB_GATEWAY_IP")
    if not forbidden_gateway_ip:
        _pytest.skip("set IDP_SCRUB_GATEWAY_IP to run the literal-IP guard")
    template = _make_template()
    template_json = json.dumps(template.to_json())
    assert forbidden_gateway_ip not in template_json, (
        "Synthesized template contains the forbidden literal gateway IP"
    )
