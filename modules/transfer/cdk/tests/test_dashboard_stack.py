"""Synth smoke test for TransferDashboardStack (D6)."""
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Template

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transfer_stacks.dashboard_stack import TransferDashboardStack


def test_transfer_dashboard_stack_synthesizes_one_dashboard() -> None:
    app = cdk.App()
    stack = TransferDashboardStack(
        app, "TestTransferDash",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    Template.from_stack(stack).resource_count_is("AWS::CloudWatch::Dashboard", 1)
