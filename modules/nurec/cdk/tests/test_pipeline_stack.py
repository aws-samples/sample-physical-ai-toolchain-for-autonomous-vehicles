"""Unit tests for NuRecPipelineStack."""
import json
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Match, Template

# Ensure stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nurec_stacks.pipeline_stack import NuRecPipelineStack


def _make_template(environment: str = "dev") -> Template:
    app = cdk.App()
    stack = NuRecPipelineStack(
        app,
        "TestNurec",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment=environment,
    )
    return Template.from_stack(stack)


def test_state_machine_present():
    template = _make_template()
    template.has_resource("AWS::StepFunctions::StateMachine", {
        "Properties": {
            "StateMachineName": "idp-nurec-pipeline",
        },
    })


def test_ecs_cluster_present():
    template = _make_template()
    template.has_resource("AWS::ECS::Cluster", {
        "Properties": {"ClusterName": "idp-nurec-cluster"},
    })


def test_task_def_uses_host_network():
    """At least one EC2 task definition with NetworkMode: host."""
    template = _make_template()
    template.has_resource("AWS::ECS::TaskDefinition", {
        "Properties": {"NetworkMode": "host"},
    })


def test_asg_scales_to_zero():
    template = _make_template()
    template.has_resource("AWS::AutoScaling::AutoScalingGroup", {
        "Properties": {"MinSize": "0"},
    })


def test_asg_max_capacity_20():
    template = _make_template()
    template.has_resource("AWS::AutoScaling::AutoScalingGroup", {
        "Properties": {"MaxSize": "20"},
    })


def test_tags_applied():
    """Resources carry idp:module=nurec tag."""
    template = _make_template()
    template.has_resource("AWS::ECS::Cluster", {
        "Properties": {"Tags": Match.array_with([
            {"Key": "idp:module", "Value": "nurec"},
        ])},
    })


def test_tags_stage_6b():
    """Stage tag is '6b' per spec §7.4."""
    template = _make_template()
    template.has_resource("AWS::ECS::Cluster", {
        "Properties": {"Tags": Match.array_with([
            {"Key": "idp:stage", "Value": "6b"},
        ])},
    })


def test_ssm_publishes_five_params():
    """Exactly 5 SSM parameters published under /idp/nurec/ (§5.5: input-bucket added)."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    ssm_params = [
        r for r in resources.values()
        if r["Type"] == "AWS::SSM::Parameter"
        and r.get("Properties", {}).get("Name", "").startswith("/idp/nurec/")
    ]
    assert len(ssm_params) == 5, f"Expected 5 /idp/nurec/* SSM params, got {len(ssm_params)}"


def test_ssm_publishes_correct_paths():
    """All 5 expected SSM paths are published (§5.5: input-bucket added)."""
    template = _make_template()
    for path in [
        "/idp/nurec/state-machine-arn",
        "/idp/nurec/input-bucket",
        "/idp/nurec/output-bucket",
        "/idp/nurec/ecr-repo-uri",
        "/idp/nurec/cluster-name",
    ]:
        template.has_resource_properties("AWS::SSM::Parameter", {
            "Name": path,
        })


def test_no_notification_topic_arn_published():
    """notification-topic-arn must NOT be published to SSM."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    for r in resources.values():
        if r["Type"] == "AWS::SSM::Parameter":
            name = r.get("Properties", {}).get("Name", "")
            assert "notification" not in name.lower(), (
                f"Found unexpected notification SSM param: {name}"
            )


def test_output_bucket_private():
    template = _make_template()
    template.has_resource("AWS::S3::Bucket", {
        "Properties": {
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            },
        },
    })


def test_two_s3_buckets():
    """§5.5: nurec owns both input-bucket and output-bucket."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    buckets = [r for r in resources.values() if r["Type"] == "AWS::S3::Bucket"]
    assert len(buckets) == 2, f"Expected 2 S3 buckets, got {len(buckets)}"


def test_input_bucket_env_var_on_task():
    """ECS container definitions include INPUT_BUCKET env var."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    task_defs = [
        r for r in resources.values()
        if r["Type"] == "AWS::ECS::TaskDefinition"
    ]
    found = False
    for td in task_defs:
        containers = td.get("Properties", {}).get("ContainerDefinitions", [])
        for c in containers:
            env = {e["Name"]: e["Value"] for e in c.get("Environment", [])}
            if "INPUT_BUCKET" in env:
                found = True
    assert found, "No ECS task definition has INPUT_BUCKET env var"


def test_imdsv2_enforced():
    """LaunchTemplate enforces IMDSv2 (HttpTokens: required)."""
    template = _make_template()
    template.has_resource("AWS::EC2::LaunchTemplate", {
        "Properties": {
            "LaunchTemplateData": Match.object_like({
                "MetadataOptions": Match.object_like({
                    "HttpTokens": "required",
                }),
            }),
        },
    })
def test_sfn_starts_with_process_clips():
    """SFN definition starts with ProcessClips (CopyStep was removed — staging now
    owned by FiftyOne's NuRecTrigger operator)."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    sfn_machines = [
        r for r in resources.values()
        if r["Type"] == "AWS::StepFunctions::StateMachine"
    ]
    assert len(sfn_machines) == 1
    defn_str = sfn_machines[0]["Properties"]["DefinitionString"]
    if isinstance(defn_str, dict) and "Fn::Join" in defn_str:
        parts = defn_str["Fn::Join"][1]
        full = "".join(p for p in parts if isinstance(p, str))
    else:
        full = defn_str
    assert '"StartAt":"ProcessClips"' in full, f"SFN should start with ProcessClips, got: {full[:200]}"


# ── Encryption / network guard assertions (spec task 19) ──────────────────────
# Offline synth-based CFN template assertions reusing _make_template().
# Cross-module hardening sweep: no open ingress, no leaked gateway IP literal.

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


def test_no_literal_gateway_ip_in_template():  # R1.8
    """Synthesized template must not embed the old hardcoded gateway IP."""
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
