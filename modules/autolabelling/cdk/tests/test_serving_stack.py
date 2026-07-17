"""Unit tests for AutolabellingServingStack."""
import json
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Match, Template

# Ensure stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autolabelling_cdk.serving_stack import AutolabellingServingStack


def _make_template(environment: str = "dev", weights_present: bool = True) -> Template:
    app = cdk.App(context={
        "gateway_ips": ["203.0.113.1/32"],
    })
    stack = AutolabellingServingStack(
        app,
        "TestServing",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment=environment,
        weights_present=weights_present,
    )
    return Template.from_stack(stack)


def test_serving_creates_asg():
    template = _make_template()
    template.has_resource_properties("AWS::AutoScaling::AutoScalingGroup", {
        "MinSize": "0",
        "MaxSize": "1",
    })


def test_serving_creates_security_group():
    template = _make_template()
    template.has_resource_properties("AWS::EC2::SecurityGroup", {
        "GroupDescription": "Autolabelling serving - SSH + inference API",
    })


def test_serving_creates_launch_template():
    template = _make_template()
    template.has_resource_properties("AWS::EC2::LaunchTemplate", {
        "LaunchTemplateData": Match.object_like({
            "MetadataOptions": {"HttpTokens": "required"},
        }),
    })


def test_serving_creates_iam_role():
    template = _make_template()
    template.has_resource_properties("AWS::IAM::Role", {
        "ManagedPolicyArns": Match.array_with([
            Match.object_like({"Fn::Join": Match.any_value()}),
        ]),
    })


def test_serving_grants_ssm_put_parameter():
    """Verify IAM policy grants ssm:PutParameter for /idp/autolabelling/endpoint."""
    template = _make_template()
    template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": Match.object_like({
            "Statement": Match.array_with([
                Match.object_like({
                    "Action": Match.array_with(["ssm:PutParameter"]),
                }),
            ]),
        }),
    })


# ── Option C compliance tests ────────────────────────────────────────────────

def test_serving_owns_models_bucket():
    """Serving stack owns the models-bucket (CDK BucketDeployment seeds it)."""
    template = _make_template()
    template.resource_count_is("AWS::S3::Bucket", 1)


def test_serving_publishes_models_bucket_ssm():
    """Serving publishes /idp/autolabelling/models-bucket SSM param."""
    template = _make_template()
    template.resource_count_is("AWS::SSM::Parameter", 1)


def test_serving_reads_models_bucket_ssm():
    """Serving must do an SSM lookup for /idp/autolabelling/models-bucket."""
    template = _make_template()
    rendered = json.dumps(template.to_json())
    assert "/idp/autolabelling/models-bucket" in rendered, \
        "SSM resolve for /idp/autolabelling/models-bucket not found in template"


def test_serving_user_data_has_models_bucket_env_var():
    """User data must pass MODELS_BUCKET env var (not INPUT_BUCKET/OUTPUT_BUCKET)."""
    template = _make_template()
    launch_templates = template.find_resources("AWS::EC2::LaunchTemplate")
    assert len(launch_templates) > 0
    rendered = json.dumps(launch_templates)
    assert "MODELS_BUCKET" in rendered, "MODELS_BUCKET not found in launch template user data"
    assert "INPUT_BUCKET" not in rendered, "INPUT_BUCKET should not be in launch template user data"
    assert "OUTPUT_BUCKET" not in rendered, "OUTPUT_BUCKET should not be in launch template user data"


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


# ── Weights gate (MIT-0 release: checkpoint not distributed) ───────────────────

def test_gate_skips_gpu_server_when_weights_absent():
    """With no checkpoint present, the GPU inference server is not provisioned."""
    template = _make_template(weights_present=False)
    template.resource_count_is("AWS::AutoScaling::AutoScalingGroup", 0)
    template.resource_count_is("AWS::EC2::LaunchTemplate", 0)
    template.resource_count_is("AWS::EC2::SecurityGroup", 0)


def test_gate_keeps_models_bucket_and_ssm_when_weights_absent():
    """The models bucket + SSM publish survive so training can publish later."""
    template = _make_template(weights_present=False)
    template.resource_count_is("AWS::S3::Bucket", 1)
    rendered = json.dumps(template.to_json())
    assert "/idp/autolabelling/models-bucket" in rendered


def test_gate_emits_weights_missing_output():
    """A WeightsMissing output signals the gracefully-skipped state."""
    template = _make_template(weights_present=False)
    outputs = template.find_outputs("WeightsMissing")
    assert outputs, "expected a WeightsMissing CfnOutput when weights are absent"
