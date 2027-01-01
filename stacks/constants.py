"""Constants that the CDK code and the operator CLI (pipeline_cli/) share. Standard library only: the CLI does not
import aws_cdk."""

from __future__ import annotations

# The SSM contract namespace, apart from the parameters of other workloads in the same account
PREFIX = "/pai-auto"
# The stacks fill in CDK tokens, so the templates hold no account ID. In the account regional namespace (suffix
# -<account>-<region>-an) only this account can use the name, also after a teardown (docs/naming-conventions.md).
BUCKET_NAME = "pai-auto-{purpose}-{account}-{region}-an"
BUCKET_NAMESPACE = "account-regional"
# S3 does not offer the account regional namespace in these regions, so app.py stops there
BUCKET_NAMESPACE_UNSUPPORTED_REGIONS = ("me-south-1", "me-central-1")
# The S3 Tables bucket: table bucket names are already per account and region (no namespace property)
TABLE_BUCKET_NAME = "pai-auto-{purpose}-{account}-{region}"

# The Project tag: IAM conditions, the ops reports, the budget filter and bin/teardown.sh use it, so it must not
# change while a deployment exists. bin/lib/cost-tags.sh repeats the value.
PAI_PROJECT = "pai-auto"

APPLICATION = "sample-physical-ai-autonomous-vehicle-toolchain"
COST_TAG_KEYS = ("Project", "Application", "Environment", "CostCenter", "Component")
# The keys of resources made outside CloudFormation (bin/lib/cost-tags.sh)
COST_TAG_RUNTIME_KEYS = COST_TAG_KEYS + ("Stage", "RunId")

# The instance types of the GPU AWS Batch queues. Batch refuses a type that the region does not offer, so preflight,
# setup and the deploy compare them with the region's offers first (bin/lib/gpu_types.sh)
CAPTION_BATCH_TYPES = ("g6.2xlarge", "g6e.xlarge")
ANONYMISE_BATCH_TYPES = ("g6.xlarge", "g6.2xlarge")
EMBED_BATCH_TYPES = ("g6.2xlarge", "g5.2xlarge", "g6e.xlarge")
SCENE_BATCH_TYPES = ("g6e.4xlarge",)  # NuRec and AlpaSim
TRANSFER_BATCH_TYPES = ("g7e.2xlarge", "p5.4xlarge")  # [stages.transfer] batch_types replaces it

# gp3, above its defaults (3000 IOPS, 125 MiB/s) for the AlpaSim build, Docker layer extraction and the Isaac Sim
# shader cache
DESKTOP_ROOT_VOLUME_GB = 300
DESKTOP_ROOT_VOLUME_IOPS = 6000
DESKTOP_ROOT_VOLUME_THROUGHPUT = 400  # MiB/s
