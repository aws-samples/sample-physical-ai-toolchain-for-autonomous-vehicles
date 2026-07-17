"""Synth smoke test for AlpasimDashboardStack (D6)."""
import aws_cdk as cdk
from aws_cdk.assertions import Template

from alpasim_stacks.dashboard_stack import AlpasimDashboardStack


def test_alpasim_dashboard_stack_synthesizes_one_dashboard() -> None:
    app = cdk.App()
    stack = AlpasimDashboardStack(
        app, "TestAlpasimDash",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    Template.from_stack(stack).resource_count_is("AWS::CloudWatch::Dashboard", 1)
