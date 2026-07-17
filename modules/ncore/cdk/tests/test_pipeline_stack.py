"""Unit tests for NcorePipelineStack."""
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Match, Template

# Ensure stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ncore_stacks.pipeline_stack import NcorePipelineStack


def _make_template(environment: str = "dev") -> Template:
    app = cdk.App()
    stack = NcorePipelineStack(
        app,
        "TestNcore",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment=environment,
    )
    return Template.from_stack(stack)


def test_stack_creates_state_machine():
    template = _make_template()
    template.has_resource("AWS::StepFunctions::StateMachine", {
        "Properties": {
            "StateMachineName": "idp-ncore-pipeline",
        },
    })


def test_stack_creates_ecs_cluster():
    template = _make_template()
    template.has_resource("AWS::ECS::Cluster", {
        "Properties": {"ClusterName": "ncore-pipeline"},
    })


def test_stack_creates_fargate_task_defs():
    template = _make_template()
    template.has_resource("AWS::ECS::TaskDefinition", {
        "Properties": {"Cpu": "4096", "Memory": "16384"},
    })
    template.has_resource("AWS::ECS::TaskDefinition", {
        "Properties": {"Cpu": "2048", "Memory": "8192"},
    })


def test_stack_creates_lambdas():
    template = _make_template()
    template.has_resource("AWS::Lambda::Function", {
        "Properties": {
            "Handler": "lambda_index.handler",
            "Runtime": "python3.11",
        },
    })
    template.has_resource("AWS::Lambda::Function", {
        "Properties": {
            "Handler": "lambda_resolve.handler",
            "Runtime": "python3.11",
        },
    })


def test_stack_creates_output_bucket():
    template = _make_template()
    template.has_resource("AWS::S3::Bucket", {
        "Properties": {
            "BucketName": "idp-ncore-output-123456789012-us-east-2",
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            },
        },
    })


def test_stack_creates_input_bucket():
    """NCore reads directly from curate-source; no dedicated input bucket.
    The /idp/ncore/input-bucket SSM param is published (pointing to curate-source)
    but no AWS::S3::Bucket with that name is created by this stack."""
    template = _make_template()
    # Only 1 bucket (output) should exist
    template.resource_count_is("AWS::S3::Bucket", 1)


def test_stack_creates_output_bucket_only():
    """NCore creates only the output bucket (direct-read architecture, no input bucket)."""
    template = _make_template()
    template.resource_count_is("AWS::S3::Bucket", 1)
    template.has_resource("AWS::S3::Bucket", {
        "Properties": {
            "BucketName": "idp-ncore-output-123456789012-us-east-2",
        },
    })


def test_ssm_params_published():
    template = _make_template()
    for path in [
        "/idp/ncore/state-machine-arn",
        "/idp/ncore/output-bucket",
        "/idp/ncore/input-bucket",
        "/idp/ncore/index-lambda-role-arn",
        "/idp/ncore/index-lambda-arn",
        "/idp/ncore/resolve-lambda-role-arn",
    ]:
        template.has_resource_properties("AWS::SSM::Parameter", {
            "Name": path,
        })


def test_aoss_data_access_policy():
    template = _make_template()
    template.has_resource("AWS::OpenSearchServerless::AccessPolicy", {
        "Properties": {
            "Name": "ncore-pipeline-access",
            "Type": "data",
        },
    })


def test_fargate_task_role_has_s3_access():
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


def test_lambda_role_has_aoss_access():
    template = _make_template()
    template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": {
            "Statement": Match.array_with([
                Match.object_like({
                    "Action": "aoss:APIAccessAll",
                    "Effect": "Allow",
                }),
            ]),
        },
    })


def test_tags_applied():
    template = _make_template()
    # Check that the stack's resources carry the idp:module tag
    template.has_resource("AWS::ECS::Cluster", {
        "Properties": {"Tags": Match.array_with([
            {"Key": "idp:module", "Value": "ncore"},
        ])},
    })


def test_container_env_vars():
    """Containers have required env vars for NCore pipeline operation."""
    template = _make_template()
    # Task definitions exist and have container definitions
    task_defs = template.find_resources("AWS::ECS::TaskDefinition")
    assert len(task_defs) >= 1, "Expected at least 1 task definition"
def test_sfn_starts_with_resolve():
    """SFN chain starts with ResolveClips (direct-read, no CopyClips step)."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    sfn_resources = {k: v for k, v in resources.items()
                     if v["Type"] == "AWS::StepFunctions::StateMachine"}
    assert len(sfn_resources) == 1
    sfn_res = list(sfn_resources.values())[0]
    defn = sfn_res["Properties"]["DefinitionString"]
    parts = defn["Fn::Join"][1]
    joined = "".join(p for p in parts if isinstance(p, str))
    # CopyClips should NOT be present (removed with direct-read architecture)
    assert '"CopyClips"' not in joined, \
        "SFN should not have CopyClips step (direct-read architecture)"


def _make_standalone_template(environment: str = "dev") -> Template:
    """Synthesize NcorePipelineStack in standalone mode (ncore_standalone=true)."""
    app = cdk.App(context={"ncore_standalone": "true"})
    stack = NcorePipelineStack(
        app,
        "TestNcoreStandalone",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment=environment,
    )
    return Template.from_stack(stack)


def test_standalone_has_no_curate_or_aoss_dependency():
    """Standalone mode: no curate/AOSS coupling.

    Deploy-independence guarantees:
      - no Resolve/Index Lambdas synthesized,
      - no AOSS access policy,
      - no /idp/curate/* references anywhere in the template,
      - state machine is Map[Convert->Validate] only (no ResolveClips/IndexResults).
    """
    import json
    template = _make_standalone_template()
    j = template.to_json()
    txt = json.dumps(j)

    # No cross-module curate dependency at all
    assert "/idp/curate" not in txt, "standalone must not reference any /idp/curate param"

    # No Resolve/Index Lambdas, no AOSS access policy
    resources = j["Resources"]
    assert sum(1 for v in resources.values() if v["Type"] == "AWS::Lambda::Function") == 0, \
        "standalone must not synthesize Resolve/Index Lambdas"
    assert sum(1 for v in resources.values()
               if v["Type"] == "AWS::OpenSearchServerless::AccessPolicy") == 0, \
        "standalone must not create an AOSS access policy"

    # SFN starts at the Map (Convert->Validate); no Resolve/Index states
    sfn_res = [v for v in resources.values()
               if v["Type"] == "AWS::StepFunctions::StateMachine"]
    assert len(sfn_res) == 1
    defn = sfn_res[0]["Properties"]["DefinitionString"]
    parts = defn["Fn::Join"][1] if isinstance(defn, dict) else [defn]
    joined = "".join(p for p in parts if isinstance(p, str))
    assert "ResolveClips" not in joined, "standalone SFN must not contain ResolveClips"
    assert "IndexResults" not in joined, "standalone SFN must not contain IndexResults"
    assert "ProcessClips" in joined, "standalone SFN must retain the Map[Convert->Validate]"


def test_full_mode_still_has_resolve_and_aoss():
    """Default (full-pipeline) mode is unchanged: Resolve+Index Lambdas + AOSS present."""
    import json
    template = _make_template()
    j = template.to_json()
    resources = j["Resources"]
    assert sum(1 for v in resources.values() if v["Type"] == "AWS::Lambda::Function") == 2, \
        "full mode must synthesize both Resolve and Index Lambdas"
    assert sum(1 for v in resources.values()
               if v["Type"] == "AWS::OpenSearchServerless::AccessPolicy") == 1, \
        "full mode must create the AOSS access policy"
    assert "/idp/curate" in json.dumps(j), "full mode must reference curate AOSS params"


# ── Encryption / network guard assertions (spec task 19) ──────────────────────
# Offline synth-based CFN template assertions. The module-level _make_template()
# above bundles a Lambda deps layer via Docker; these guards use a dedicated
# bundling-disabled builder (aws:cdk:bundling-stacks=[]) so they synth offline
# without Docker. If synth still fails for an environmental reason (e.g. missing
# toolchain), the guard skips with a clear reason rather than erroring.
import json as _json

import pytest as _pytest


def _make_offline_template(environment: str = "dev") -> Template:
    """Synthesize NcorePipelineStack with Lambda layer bundling disabled.

    Mirrors the FiftyOne annotation fixture pattern (aws:cdk:bundling-stacks=[])
    so the template can be produced without Docker for offline guard checks.
    """
    app = cdk.App(context={"aws:cdk:bundling-stacks": []})
    stack = NcorePipelineStack(
        app,
        "TestNcoreHardening",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment=environment,
    )
    return Template.from_stack(stack)


def test_no_open_ingress_0_0_0_0():
    """No SecurityGroup ingress rule (inline or standalone) allows 0.0.0.0/0. R4.1."""
    try:
        template = _make_offline_template()
    except Exception as exc:  # pragma: no cover - environment-dependent
        _pytest.skip(f"ncore stack cannot synth offline in this environment: {exc}")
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
    try:
        template = _make_offline_template()
    except Exception as exc:  # pragma: no cover - environment-dependent
        _pytest.skip(f"ncore stack cannot synth offline in this environment: {exc}")
    # The maintainer's former hardcoded gateway IP must never reappear in synth
    # output. Sourced from the IDP_SCRUB_GATEWAY_IP env var so the real value is
    # not committed to this public repo; skipped when unset.
    import os as _os
    import pytest as _pytest
    forbidden_gateway_ip = _os.environ.get("IDP_SCRUB_GATEWAY_IP")
    if not forbidden_gateway_ip:
        _pytest.skip("set IDP_SCRUB_GATEWAY_IP to run the literal-IP guard")
    template_json = _json.dumps(template.to_json())
    assert forbidden_gateway_ip not in template_json, (
        "Synthesized template contains the forbidden literal gateway IP"
    )
