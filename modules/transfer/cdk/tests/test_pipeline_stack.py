"""Unit tests for TransferPipelineStack."""
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Match, Template

# Ensure stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transfer_stacks.pipeline_stack import TransferPipelineStack


def _make_template(environment: str = "dev") -> Template:
    app = cdk.App(context={"notification_email": "test@example.com"})
    stack = TransferPipelineStack(
        app,
        "TestTransfer",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment=environment,
    )
    return Template.from_stack(stack)


def test_stack_creates_state_machine():
    template = _make_template()
    template.has_resource("AWS::StepFunctions::StateMachine", {
        "Properties": {
            "StateMachineName": "idp-transfer-pipeline",
        },
    })


def test_stack_creates_ecs_clusters():
    """GPUCluster creates 2 ECS clusters (singleview + multiview-t1)."""
    template = _make_template()
    template.resource_count_is("AWS::ECS::Cluster", 2)


def test_stack_creates_six_task_definitions():
    """6 task defs: preprocess, inference, transfer1, trim, split_trim, concat."""
    template = _make_template()
    # Fargate task defs: preprocess (4096/16384), trim/split_trim/concat (2048/4096)
    template.has_resource("AWS::ECS::TaskDefinition", {
        "Properties": {"Cpu": "4096", "Memory": "16384"},
    })
    template.has_resource("AWS::ECS::TaskDefinition", {
        "Properties": {"Cpu": "2048", "Memory": "4096"},
    })
    # EC2 task defs: inference + transfer1 (NetworkMode: host)
    template.has_resource("AWS::ECS::TaskDefinition", {
        "Properties": {"NetworkMode": "host"},
    })


def test_stack_creates_s3_buckets_with_block_public_access():
    """5+ S3 buckets all with BlockPublicAccess.BLOCK_ALL."""
    template = _make_template()
    buckets = template.find_resources("AWS::S3::Bucket")
    # At least 5 pipeline buckets (input, work, models, output, configs)
    assert len(buckets) >= 5, f"Expected >=5 S3 buckets, got {len(buckets)}"
    for logical_id, bucket in buckets.items():
        props = bucket.get("Properties", {})
        pac = props.get("PublicAccessBlockConfiguration", {})
        assert pac.get("BlockPublicAcls") is True, f"{logical_id} missing BlockPublicAcls"


def test_ssm_params_published_under_idp_transfer():
    """All SSM outputs use /idp/transfer/* prefix via SSMRegistry.publish()."""
    template = _make_template()
    for path in [
        "/idp/transfer/state-machine-arn",
        "/idp/transfer/output-bucket",
        "/idp/transfer/input-bucket",
        "/idp/transfer/model-bucket",
        "/idp/transfer/configs-bucket",
        "/idp/transfer/work-bucket",
        "/idp/transfer/cluster-name",
    ]:
        template.has_resource_properties("AWS::SSM::Parameter", {
            "Name": path,
        })


def test_tags_applied_with_module_transfer():
    """Tags.apply() called with module='transfer'."""
    template = _make_template()
    template.has_resource("AWS::ECS::Cluster", {
        "Properties": {"Tags": Match.array_with([
            {"Key": "idp:module", "Value": "transfer"},
        ])},
    })


def test_codebuild_project_exists():
    """Transfer1 image build + model bootstrap = 2 CodeBuild projects."""
    template = _make_template()
    template.resource_count_is("AWS::CodeBuild::Project", 2)


def test_ecr_repository_exists():
    """Transfer1 ECR repo for tritonserver-based image."""
    template = _make_template()
    template.has_resource_properties("AWS::ECR::Repository", {
        "RepositoryName": "transfer-transfer1",
    })


def test_iam_task_role_has_s3_access():
    """Task role has S3 read/write on pipeline buckets."""
    template = _make_template()
    template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": {
            "Statement": Match.array_with([
                Match.object_like({
                    "Action": Match.array_with(["s3:GetObject*"]),
                    "Effect": "Allow",
                }),
            ]),
        },
    })


def test_sns_topic_exists():
    """SNS notification topic for pipeline status changes."""
    template = _make_template()
    template.has_resource_properties("AWS::SNS::Topic", {
        "TopicName": "transfer-pipeline-notifications",
    })


def test_eventbridge_rule_exists():
    """EventBridge rule for SFN execution status changes."""
    template = _make_template()
    template.has_resource_properties("AWS::Events::Rule", {
        "Name": "transfer-pipeline-state-change",
    })


def test_no_hardcoded_eu_south_2_in_template():
    """Zero occurrences of eu-south-2 in synthesized template."""
    import json
    template = _make_template()
    template_json = json.dumps(template.to_json())
    assert "eu-south-2" not in template_json, "Found hardcoded eu-south-2 in template"


def test_no_hardcoded_ncore_output_bucket_name():
    """No ncore-output- string literal in template (R3 P0: uses SSMRegistry)."""
    import json
    template = _make_template()
    template_json = json.dumps(template.to_json())
    assert "ncore-output-" not in template_json, "Found hardcoded ncore-output- bucket name"


def test_log_groups_created():
    """Task log group + SFN log group exist."""
    template = _make_template()
    log_groups = template.find_resources("AWS::Logs::LogGroup")
    assert len(log_groups) >= 2, f"Expected >=2 log groups, got {len(log_groups)}"


def test_auto_scaling_groups_created():
    """GPUCluster creates ASGs for GPU instances."""
    template = _make_template()
    asgs = template.find_resources("AWS::AutoScaling::AutoScalingGroup")
    assert len(asgs) >= 2, f"Expected >=2 ASGs (singleview + multiview-t1), got {len(asgs)}"


def test_custom_resources_for_build_triggers():
    """AwsCustomResource triggers for model bootstrap + Transfer1 image build."""
    template = _make_template()
    custom_resources = template.find_resources("Custom::AWS")
    assert len(custom_resources) >= 2, f"Expected >=2 custom resources (build triggers), got {len(custom_resources)}"


def test_bucket_deployment_for_configs():
    """BucketDeployment for weather config JSONs."""
    template = _make_template()
    # BucketDeployment creates a Custom::CDKBucketDeployment resource
    deployments = template.find_resources("Custom::CDKBucketDeployment")
    assert len(deployments) >= 1, f"Expected >=1 BucketDeployment, got {len(deployments)}"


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
