"""Synth smoke test for AutolabellingDashboardStack (D6)."""
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Template

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autolabelling_cdk.dashboard_stack import AutolabellingDashboardStack


def test_autolabelling_dashboard_stack_synthesizes_one_dashboard() -> None:
    app = cdk.App()
    stack = AutolabellingDashboardStack(
        app, "TestAutolabellingDash",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    Template.from_stack(stack).resource_count_is("AWS::CloudWatch::Dashboard", 1)
