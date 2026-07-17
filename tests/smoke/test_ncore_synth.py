"""Smoke test — synthesise the NCore app and assert non-empty CloudFormation output."""
import sys
from pathlib import Path

# Add the module's cdk directory to sys.path so 'ncore_stacks' package is importable
_cdk_dir = str(Path(__file__).resolve().parent.parent.parent / "modules" / "ncore" / "cdk")
if _cdk_dir not in sys.path:
    sys.path.insert(0, _cdk_dir)

import aws_cdk as cdk
from aws_cdk.assertions import Template

from ncore_stacks.pipeline_stack import NcorePipelineStack


def test_ncore_synth_produces_template():
    app = cdk.App()
    stack = NcorePipelineStack(
        app,
        "SmokeNcore",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
        environment="dev",
    )
    assembly = app.synth()
    assert any(s.stack_name.startswith("SmokeNcore") for s in assembly.stacks), "expected at least one SmokeNcore stack"
    template = Template.from_stack(stack)

    # Template must be non-empty
    resources = template.to_json().get("Resources", {})
    assert len(resources) > 0, "Synthesised template has no resources"

    # Must contain the key resource types
    template.resource_count_is("AWS::StepFunctions::StateMachine", 1)
    template.resource_count_is("AWS::ECS::Cluster", 1)
