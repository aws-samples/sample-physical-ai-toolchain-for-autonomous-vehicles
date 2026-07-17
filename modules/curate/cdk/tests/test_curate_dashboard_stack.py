"""Synth smoke test for CurateDashboardStack (D6)."""
import aws_cdk as cdk
from aws_cdk.assertions import Template

from curate_stacks.dashboard_stack import CurateDashboardStack


def test_curate_dashboard_stack_synthesizes_one_dashboard(app, env) -> None:
    stack = CurateDashboardStack(app, "TestCurateDash", env=env)
    Template.from_stack(stack).resource_count_is("AWS::CloudWatch::Dashboard", 1)
