#!/usr/bin/env python3
"""Curate CDK app — single entrypoint for 6 stacks.

Stacks:
  idp-curate-aoss        — AOSS VECTORSEARCH collection, S3 buckets, SSM params
  idp-curate-image       — EC2 Image Builder for pre-baked curate AMI
  idp-curate-pipeline    — ASG (g6e.12xlarge, scale-to-zero) + Step Functions orchestration
  idp-curate-enrichment  — Tag extraction + source enrichment (SFN + Lambda)
  idp-curate-download    — EC2 data onboarding instance
  idp-curate-dashboard   — CloudWatch dashboard (D6)
"""
import os

import aws_cdk as cdk

from curate_stacks.aoss_stack import AossStack
from curate_stacks.image_stack import ImageStack
from curate_stacks.pipeline_stack import PipelineStack
from curate_stacks.enrichment_stack import EnrichmentStack
from curate_stacks.download_stack import DownloadStack
from curate_stacks.dashboard_stack import CurateDashboardStack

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
env_name = app.node.try_get_context("environment") or "dev"

aoss = AossStack(app, "idp-curate-aoss", env=env, environment=env_name)
image = ImageStack(app, "idp-curate-image", env=env, environment=env_name)
pipeline = PipelineStack(app, "idp-curate-pipeline", env=env, environment=env_name)
enrichment = EnrichmentStack(app, "idp-curate-enrichment", env=env, environment=env_name)
download = DownloadStack(app, "idp-curate-download", env=env, environment=env_name)
dashboard = CurateDashboardStack(app, "idp-curate-dashboard", env=env)

# Deploy order:
#   aoss -> enrichment -> pipeline (SSM token resolution)
#   pipeline -> image (image reads LT ID from SSM published by pipeline)
#   download -> aoss
#   dashboard -> enrichment
# Image Builder dist config references the pipeline's Launch Template,
# so image stack deploys after pipeline stack.
enrichment.add_dependency(aoss)
pipeline.add_dependency(enrichment)
image.add_dependency(pipeline)
download.add_dependency(aoss)
dashboard.add_dependency(enrichment)

app.synth()
