"""Synth smoke test for NcoreDashboardStack (D6)."""
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Template

# Ensure stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ncore_stacks.dashboard_stack import NcoreDashboardStack


def test_ncore_dashboard_stack_synthesizes_one_dashboard() -> None:
    app = cdk.App()
    stack = NcoreDashboardStack(
        app, "TestNcoreDash",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    Template.from_stack(stack).resource_count_is("AWS::CloudWatch::Dashboard", 1)
