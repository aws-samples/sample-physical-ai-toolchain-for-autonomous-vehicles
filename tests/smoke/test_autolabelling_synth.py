"""Smoke test — synthesise the Autolabelling app and assert non-empty CloudFormation output."""
import sys
from pathlib import Path

# Add the module's cdk directory to sys.path so 'autolabelling_cdk' package is importable
_cdk_dir = str(Path(__file__).resolve().parent.parent.parent / "modules" / "autolabelling" / "cdk")
if _cdk_dir not in sys.path:
    sys.path.insert(0, _cdk_dir)

import aws_cdk as cdk
from aws_cdk.assertions import Template

from autolabelling_cdk.serving_stack import AutolabellingServingStack
from autolabelling_cdk.training_stack import AutolabellingTrainingStack


def test_autolabelling_synth_produces_templates():
    app = cdk.App(context={
        "validation_ami_ids": {"serving": "TODO-us-east-2-ami", "training": "TODO-us-east-2-ami"},
        "validation_key_pair": "TODO-us-east-2-keypair",
        "gateway_ips": ["203.0.113.1/32"],
    })
    env = cdk.Environment(account="123456789012", region="us-east-2")

    # weights_present=True exercises the full inference-server synthesis path.
    # (In the published repo no checkpoint ships, so the serving stack otherwise
    # gracefully skips the GPU instance — see test_serving_stack.py for the gate.)
    serving = AutolabellingServingStack(app, "SmokeServing", env=env, environment="dev", weights_present=True)
    training = AutolabellingTrainingStack(app, "SmokeTraining", env=env, environment="dev")

    assembly = app.synth()
    assert len(assembly.stacks) >= 2, "expected at least two stacks"

    # Serving template must be non-empty and contain key resources
    serving_tmpl = Template.from_stack(serving)
    serving_resources = serving_tmpl.to_json().get("Resources", {})
    assert len(serving_resources) > 0, "Serving template has no resources"
    serving_tmpl.resource_count_is("AWS::AutoScaling::AutoScalingGroup", 1)

    # Training template must be non-empty and contain key resources
    training_tmpl = Template.from_stack(training)
    training_resources = training_tmpl.to_json().get("Resources", {})
    assert len(training_resources) > 0, "Training template has no resources"
    training_tmpl.resource_count_is("AWS::AutoScaling::AutoScalingGroup", 1)
