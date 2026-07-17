#!/usr/bin/env python3
"""FiftyOne CDK app — single entrypoint for WorkstationStack + AnnotationStack."""
import os

import aws_cdk as cdk

from fiftyone_stacks.workstation_stack import WorkstationStack
from fiftyone_stacks.annotation_stack import AnnotationStack
from fiftyone_stacks.dashboard_stack import FiftyoneDashboardStack

app = cdk.App()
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

workstation = WorkstationStack(app, "idp-fiftyone", env=env)
annotation = AnnotationStack(app, "idp-fiftyone-annotation", env=env)
annotation.add_dependency(workstation)  # annotation reads /idp/fiftyone/output-bucket
dashboard = FiftyoneDashboardStack(app, "idp-fiftyone-dashboard", env=env)
# Dashboard reads SSM params published by workstation + annotation
dashboard.add_dependency(workstation)
dashboard.add_dependency(annotation)

app.synth()
