#!/usr/bin/env python3
"""NCore CDK app — pipeline stack only (Download/Convert stacks excluded per §6.4)."""
import os

import aws_cdk as cdk

from ncore_stacks.pipeline_stack import NcorePipelineStack
from ncore_stacks.dashboard_stack import NcoreDashboardStack

app = cdk.App()
env_name = app.node.try_get_context("environment") or "dev"
# Region: CDK context > env var (REQUIRED — no silent fallback to wrong region)
_region = app.node.try_get_context("region") or os.environ.get("CDK_DEFAULT_REGION")
_account = app.node.try_get_context("account") or os.environ.get("CDK_DEFAULT_ACCOUNT")
if not _region or not _account:
    raise SystemExit(
        "ERROR: region and account are required.\n"
        "  Pass via: cdk deploy --context region=us-east-2 --context account=123456789012\n"
        "  Or set:   export CDK_DEFAULT_REGION=us-east-2 CDK_DEFAULT_ACCOUNT=123456789012"
    )
env = cdk.Environment(account=_account, region=_region)

pipeline = NcorePipelineStack(app, "idp-ncore", env=env, environment=env_name)
dashboard = NcoreDashboardStack(app, "idp-ncore-dashboard", env=env, environment=env_name)
dashboard.add_dependency(pipeline)
app.synth()
