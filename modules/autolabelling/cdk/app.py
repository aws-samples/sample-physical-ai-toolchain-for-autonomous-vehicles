#!/usr/bin/env python3
"""Autolabelling CDK app — serving + training stacks."""
import os

import aws_cdk as cdk

from autolabelling_cdk.serving_stack import AutolabellingServingStack
from autolabelling_cdk.training_stack import AutolabellingTrainingStack
from autolabelling_cdk.dashboard_stack import AutolabellingDashboardStack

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

serving = AutolabellingServingStack(app, "idp-autolabelling-serving", env=env, environment=env_name)
training = AutolabellingTrainingStack(app, "idp-autolabelling-training", env=env, environment=env_name)
dashboard = AutolabellingDashboardStack(app, "idp-autolabelling-dashboard", env=env, environment=env_name)
# Serving owns the models bucket and publishes /idp/autolabelling/models-bucket.
# Training is optional and reads that SSM param to push checkpoints.
# Dashboard reads /idp/autolabelling/models-bucket published by serving.
training.add_dependency(serving)
dashboard.add_dependency(serving)
app.synth()
