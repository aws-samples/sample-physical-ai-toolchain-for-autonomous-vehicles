#!/usr/bin/env python3
"""Platform overview CDK app — single dashboard stack (D6).

Deploys the cross-module ``idp-overview`` CloudWatch dashboard. Owns no
module resources; resolves every reference via ``/idp/*`` SSM paths.
"""
import os

import aws_cdk as cdk

from idp_constructs import IdpPlatformDashboard


class PlatformDashboardStack(cdk.Stack):
    """CloudFormation stack hosting the cross-module platform overview."""

    def __init__(self, scope: cdk.App, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        IdpPlatformDashboard(self, "Overview")


app = cdk.App()
# Region: CDK context > env var > us-east-2 default
_region = app.node.try_get_context("region") or os.environ.get("CDK_DEFAULT_REGION") or "us-east-2"
_account = app.node.try_get_context("account") or os.environ.get("CDK_DEFAULT_ACCOUNT") or "123456789012"
env = cdk.Environment(account=_account, region=_region)

PlatformDashboardStack(app, "idp-overview-dashboard", env=env)
app.synth()
