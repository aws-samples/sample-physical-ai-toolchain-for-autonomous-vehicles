#!/usr/bin/env python3
"""Alpasim CDK app — single entrypoint for simulation stack.

Stacks:
  idp-alpasim           — GPU simulation: VPC, ASG, S3, IAM, SSM params
  idp-alpasim-dashboard — CloudWatch dashboard (D6)
"""
import os

import aws_cdk as cdk

from alpasim_stacks.simulation_stack import SimulationStack
from alpasim_stacks.dashboard_stack import AlpasimDashboardStack

app = cdk.App()
# Region + account: CDK context > env var (REQUIRED — no silent fallback to wrong region)
_region = app.node.try_get_context("region") or os.environ.get("CDK_DEFAULT_REGION")
_account = app.node.try_get_context("account") or os.environ.get("CDK_DEFAULT_ACCOUNT")
if not _region or not _account:
    raise SystemExit(
        "ERROR: region and account are required.\n"
        "  Pass via: cdk deploy --context region=us-east-2 --context account=<account>\n"
        "  Or set:   export CDK_DEFAULT_REGION=us-east-2 CDK_DEFAULT_ACCOUNT=<account>"
    )
env = cdk.Environment(account=_account, region=_region)

stack = SimulationStack(app, "idp-alpasim", env=env)
dashboard = AlpasimDashboardStack(app, "idp-alpasim-dashboard", env=env)
dashboard.add_dependency(stack)

app.synth()
