"""The deployment settings: each setting's pai.toml key and CDK context key; cdk.json and -c win over pai.toml. The CLI
passes the settings to its scripts, so they parse no TOML. Stdlib and Python 3.8 syntax only: scripts load it by path
with any python3 (docs/adr/ADR-009-settings-in-pai-toml.md).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple, Optional

REPO = Path(__file__).resolve().parent.parent
CONFIG_ENV, CDK_JSON_ENV = "PAI_CONFIG", "PAI_CDK_JSON"  # the tests set both
CONTEXT_ENV, ERROR_ENV = "PAI_CONTEXT_JSON", "PAI_CONFIG_ERROR"  # what the CLI passes to its scripts
EXAMPLE = "pai.example.toml"
# cdk.json context keys that are CDK's own, besides the "@…" feature flags
CDK_KEYS = ("cli-telemetry",)
# Context keys that app.py reads and that are not settings
NOT_SETTINGS = {"anonymize": "the US spelling of anonymise: app.py stops the synth on it"}
# Settings that only the CLI and its scripts read (effective())
RUNTIME_ONLY = {
    "flywheelSpec": "the Flywheel Spec of pai flywheel (scripts/flywheel/registry.py spec_path)",
    "vewUrl": "the Virtual Engineering Workbench address of pai ui (pipeline_cli/ui/app.py vew_url)",
    "oddFile": "the target ODD of pai ui's ODD coverage (pipeline_cli/ui/app_data.py odd_setting)",
    "gpuReservation": "the capacity reservation of pai launch (bin/run-gpu.sh, bin/pipeline-run.sh: config.py value)",
}
TYPES = ("bool", "int", "float", "str", "list")


class ConfigError(ValueError):
    """pai.toml cannot be read, or breaks the schema. The text is one line."""


class Setting(NamedTuple):
    section: str  # the pai.toml table ("global", "stages.search" …)
    key: str
    ctx: Optional[str]  # the CDK context key; None: a runtime setting that no stack reads
    type: str  # one of TYPES; a list is of strings, joined with "," in the context
    default: object  # None: no value; `where` names the rule
    help: str  # what it deploys or changes: cost, standing cost, security
    example: object = None  # shown in the example when default is None
    where: str = ""  # where the default lives when it is not a value here
    note: str = ""  # the pai.example.toml line when help's first sentence is too long


# In the order of pai.example.toml
SECTIONS = {
    "global": "Global: every stack",
    "network": "Network: the VPC (docs/design/network-attach.md)",
    "storage": "Storage: the buckets (docs/design/s3-layout.md)",
    "storage.lifecycle": "Storage: the lifecycle of the buckets in days",
    "storage.replica": "Storage: clip replication to the artifacts bucket",
    "ops": "Ops: dashboard, alerts and budget (docs/cost-model.md)",
    "stages.ingest": "Stages 1-3a: Ingest on Fargate",
    "stages.recordings": "Your ROS bag and MCAP recordings (docs/design/multi-sensor-ingest.md)",
    "stages.dataset-import": "Datasets from public sources (docs/design/datasets.md)",
    "stages.anonymise": "Stage 2: anonymisation (docs/design/anonymisation.md)",
    "stages.captions": "Stage 3b: automatic captions",
    "stages.curate": "Stage 3: Cosmos Curator",
    "stages.autolabel": "Stage 3: lidar 3D cuboid auto-labels",
    "stages.annotation": "Stage 3: overlay videos of the auto-labels",
    "stages.autolabel-train": "Stage 3: auto-label training",
    "stages.search": "Stage 4: clip search (docs/search-tools.md)",
    "stages.search-runtime": "Stage 4: the search runtime (docs/search-tools.md)",
    "stages.transfer": "Stage 5: Cosmos (Transfer 2.5)",
    "stages.transfer-mv": "Stage 5: Cosmos (Transfer 2.5) multiview",
    "stages.cosmos3": "Stages 3 and 5: Cosmos 3 (docs/design/cosmos3.md)",
    "stages.cosmos3-wsm": "Stage 5: World Scenario Map controls",
    "stages.cosmos3-auto": "Stage 5: Cosmos 3 (Nano Transfer-Auto)",
    "stages.cosmos3-caption": "Stage 3: Cosmos 3 caption A/B",
    "stages.cosmos3-transfer": "Stage 5: Cosmos 3 transfer",
    "stages.nurec": "Stage 6: NuRec reconstruction",
    "stages.nurec-render": "Stage 6: NuRec render and Harmonizer",
    "stages.nurec-serve": "Stage 6: the NuRec render service (docs/nurec-alpasim-extras.md)",
    "stages.alpagym": "Stage 7: AlpaGym closed-loop RL",
    "stages.alpamayo-export": "Stage 7: Alpamayo (1) export (docs/design/alpamayo-export.md)",
    "stages.alpasim": "Stage 8: AlpaSim closed loop",
    "stages.alpasim-env": "Stage 8: the AlpaSim environment API (docs/nurec-alpasim-extras.md)",
    "stages.rollout-judge": "Stage 8: the rollout judge, an advisory Verifier (docs/flywheel-ops.md)",
    "stages.scenario": "The scenario preview: esmini on a written scenario (docs/scenario-builder.md)",
    "stages.orchestration": "Step Functions (docs/orchestration.md)",
    "stages.hyperpod": "SageMaker HyperPod for Stages 3 and 7",
    "stages.lineage": "The lineage graph",
    "tools.desktop": "GPU developer desktop (docs/desktop.md)",
    "tools.cache": "Shared model and package cache (S3 Files)",
    "tools.cache-fill": "Cache fill (pai cache fill)",
    "tools.lake-cache-fill": "Data-lake cache fill (pai cache fill)",
    "tools.tracking": "Experiment tracking (docs/optional-parts.md)",
    "tools.flywheel": "Flywheel Ops: the registry of components and the scheduled Outer loop (pai flywheel)",
    "ui": "The local UI (pai ui; docs/pipeline-ui.md)",
}

S = Setting
ARN = "<KMS key ARN>"
_TABLE = (
    S(
        "global",
        "log_retention_days",
        "logRetentionDays",
        "int",
        30,
        "Days that the app, job, Lambda, Step Functions and service logs keep their events (a value that CloudWatch Logs "
        "accepts; a shorter value deletes the older events).",
        note="Days that the app, job, Lambda and service logs keep their events (a CloudWatch Logs value).",
    ),
    S(
        "global",
        "audit_log_retention_days",
        "auditLogRetentionDays",
        "int",
        90,
        "Days that the security logs keep their events: the VPC flow logs.",
    ),
    S(
        "global",
        "environment",
        "environment",
        "str",
        "default",
        "The Environment cost-allocation tag of every resource (docs/cost-model.md).",
    ),
    S(
        "global",
        "cost_center",
        "costCenter",
        "str",
        "unassigned",
        "The CostCenter cost-allocation tag of every resource.",
    ),
    S(
        "global",
        "gpu_regions",
        "gpuRegions",
        "list",
        None,
        "The GPU regions of Stages 5-8 (1 or 2). The first is the primary (desktop, Ops, Step Functions, HyperPod); a "
        "second region adds its own Base, runners and Batch (docs/multi-region.md).",
        ["<region>"],
        "the CLI's region",
    ),
    S(
        "global",
        "gpu_reservation",
        "gpuReservation",
        "str",
        None,
        "The default --reservation (cr-…) of each pai launch on --backend ec2 without --types (another backend, "
        "--types and the Transfer fan-out print a NOTE and run without it): its type and AZ only, no Spot; "
        "--reservation none runs without it. No stack reads it (docs/components.md#capacity-and-regions).",
        "<cr-id>",
        "Spot, then On-Demand",
        note="The default --reservation (cr-…) of a pai launch on --backend ec2 without --types.",
    ),
    S(
        "global",
        "solution_adoption_metrics",
        "solutionAdoptionMetrics",
        "bool",
        True,
        "Add the sample's Solution Adoption ID and tags to each stack's description. false (or "
        "PAI_SOLUTION_ADOPTION_METRICS=false): no description (docs/solution-adoption-metrics.md).",
        note="Add the sample's Solution Adoption ID and tags to each stack's description.",
    ),
    S(
        "global",
        "nag",
        "nag",
        "bool",
        False,
        "Run the cdk-nag AwsSolutions checks in the synth (make nag sets it; needs cdk-nag of requirements-dev.txt).",
        note="Run the cdk-nag AwsSolutions checks in the synth (make nag sets it).",
    ),
    S(
        "global",
        "secrets_key",
        "secretsKey",
        "bool",
        True,
        "Security: the NGC key and HF token secrets use a customer-managed KMS key with rotation (SecretsKey of each "
        "PhysicalAiAutoBase, about $1 a month per GPU region); false: the AWS managed key aws/secretsmanager.",
        note="Security: the secrets use a customer-managed KMS key (about $1 a month per GPU region).",
    ),
    S(
        "network",
        "vpc_id",
        "vpcId",
        "str",
        None,
        "Attach the stacks to this existing VPC: no PhysicalAiAutoNetwork, no NAT gateway of the app. Set it only before "
        "the first deploy (pai infra network-context prints the values).",
        "<vpc-id>",
    ),
    S(
        "network",
        "private_subnets",
        "vpcPrivateSubnets",
        "list",
        None,
        "The private subnets of that VPC as <subnet-id>:<az>, one per AZ, 2 AZs or more. On a deployed stack set, only "
        "append.",
        ["<subnet-id>:<az>", "<subnet-id>:<az>"],
    ),
    S(
        "storage",
        "datalake_bucket",
        "dataLakeBucket",
        "str",
        None,
        "Bring the data lake bucket: PhysicalAiAutoDataLake makes no bucket and puts no policy on it (pai preflight checks "
        "it). Needs datalake_key_arn.",
        "<bucket>",
        note="Bring your own data lake bucket: PhysicalAiAutoDataLake makes none (needs datalake_key_arn).",
    ),
    S(
        "storage",
        "datalake_key_arn",
        "dataLakeKeyArn",
        "str",
        None,
        "The KMS key of that bucket (its region is the data lake region).",
        ARN,
    ),
    S(
        "storage",
        "restricted_bucket",
        "restrictedBucket",
        "str",
        None,
        "Bring the restricted bucket of the raw, extracted and NCore payloads (add the read denies that pai preflight "
        "names). Needs restricted_key_arn.",
        "<bucket>",
        note="Bring your own restricted bucket of the raw payloads (needs restricted_key_arn).",
    ),
    S("storage", "restricted_key_arn", "restrictedKeyArn", "str", None, "The KMS key of that bucket.", ARN),
    S(
        "storage",
        "artifacts_bucket",
        "artifactsBucket",
        "str",
        None,
        "Bring the artifacts bucket of the GPU region of its key: PhysicalAiAutoArtifacts makes none. Needs "
        "artifacts_key_arn.",
        "<bucket>",
    ),
    S("storage", "artifacts_key_arn", "artifactsKeyArn", "str", None, "The KMS key of that bucket.", ARN),
    S(
        "storage",
        "archive",
        "dataArchive",
        "bool",
        True,
        "Archive and Deep Archive tiers on the restricted payloads raw/, extracted/ and ncore/.",
    ),
    S(
        "storage",
        "metadata",
        "s3Metadata",
        "bool",
        True,
        "S3 Metadata journal and inventory tables on the data buckets (about $0.30 per million journal updates and a "
        "one-time backfill; docs/cost-model.md).",
        note="S3 Metadata journal and inventory tables on the data buckets (billed per update).",
    ),
    S(
        "storage",
        "data_lake_read",
        "dataLakeRead",
        "bool",
        False,
        "The GPU roles (EC2, Batch) and the desktop read clips/ of the data lake (same region, read-only), so --clips "
        "s3://<data lake>/clips/… works without data sync-clips. Not for cosmos3 and cosmos3-transfer: their role "
        "reads the artifacts bucket only (COSMOS3_CLIP_PREFIXES of stages.py).",
        note="The GPU roles (not Cosmos 3) and the desktop read clips/ of the data lake (same region, read-only).",
    ),
    S(
        "storage",
        "pii_strict_reads",
        "piiStrictReads",
        "bool",
        False,
        "Security: every compute read of the lake's clips needs the tag pai-pii=redacted or none, so an untagged or "
        "unredacted clip is refused.",
        note="Security: compute reads only the lake clips tagged pai-pii=redacted or none.",
    ),
    S(
        "storage",
        "raw_readers",
        "rawReaders",
        "list",
        None,
        "Security: IAM roles that can also read the restricted payloads (exceptions to its read denies). A deploy without "
        "them removes their access.",
        ["<role ARN>"],
    ),
    S(
        "storage",
        "catalog_start",
        "catalogStart",
        "str",
        "2025-01-01",
        "The first date (YYYY-MM-DD) of the Athena partitions of the catalogue (PhysicalAiAutoQuery); Athena returns no "
        "rows for an earlier date.",
        note="The first date (YYYY-MM-DD) of the Athena partitions of the catalogue.",
    ),
    S(
        "storage.replica",
        "enabled",
        "replicateClips",
        "bool",
        False,
        "S3 replication of the redacted clips of the listed sources from the data lake to the artifacts bucket (the "
        "automatic data sync-clips). Needs [stages.anonymise] enabled.",
        note="Replicate the redacted clips of the listed sources to the artifacts bucket (needs anonymise).",
    ),
    S(
        "storage.replica",
        "bucket",
        "replicaBucket",
        "str",
        None,
        "The artifacts bucket that receives them (pai infra gpu-bucket-context prints it).",
        "<artifacts bucket>",
    ),
    S("storage.replica", "key_arn", "replicaKeyArn", "str", None, "The KMS key of that bucket.", ARN),
    S(
        "storage.replica",
        "sources",
        "replicaSources",
        "list",
        None,
        "The sources whose redacted clips replicate (lowercase letters, digits and -).",
        ["<source>"],
    ),
    S(
        "ops",
        "enabled",
        "ops",
        "bool",
        True,
        "PhysicalAiAutoOps: the dashboard, the Batch failure alerts and the budget (almost no standing cost).",
    ),
    S(
        "ops",
        "collector",
        "opsCollector",
        "bool",
        True,
        "The Lambda that collects the running instances and Batch jobs for the dashboard.",
    ),
    S(
        "ops",
        "alert_email",
        "alertEmail",
        "str",
        None,
        "The SNS email subscription of the alerts (confirm the link in the email).",
        "<email>",
    ),
    S(
        "ops",
        "budget_usd",
        "budget",
        "float",
        None,
        "A monthly AWS Budgets budget in USD (per account: set it in one region only).",
        100.0,
    ),
    S(
        "ops",
        "budget_scope",
        "budgetScope",
        "str",
        "account",
        "account, or project: the budget counts only the resources with the Project tag (the tag must be active).",
        note="account, or project: the budget counts only the resources with the Project tag.",
    ),
    S(
        "ops",
        "cost_anomaly",
        "costAnomaly",
        "bool",
        True,
        "AWS Cost Anomaly Detection: a monitor of the account's AWS services (one per account; false if the account "
        "already has one).",
        note="AWS Cost Anomaly Detection of the AWS services (one per account; false if the account has one).",
    ),
    S(
        "ops",
        "anomaly_threshold_usd",
        "anomalyThreshold",
        "float",
        50.0,
        "The impact in USD that a cost anomaly needs for an alert.",
    ),
    S(
        "ops",
        "activate_cost_tags",
        "activateCostTags",
        "bool",
        False,
        "Activate the cost-allocation tags in Billing (per account; in an organization, the management account).",
        note="Activate the cost-allocation tags in Billing (per account).",
    ),
    S(
        "ops",
        "cost_tags_run",
        "costTagsRun",
        "str",
        None,
        "Change it and deploy again to activate a tag key that had not appeared yet ([A-Za-z0-9-], up to 32).",
        "<value>",
    ),
    S(
        "stages.ingest",
        "triggers",
        "ingestTriggers",
        "bool",
        True,
        "The S3 event rules of the data lake (Ingest, the search tags). false deploys them disabled, so copied data "
        "starts no job (a pause).",
        note="The S3 event rules of the data lake; false deploys them disabled, so copied data starts no job.",
    ),
    S(
        "stages.ingest",
        "max_vcpus",
        "qcMaxVcpus",
        "int",
        16,
        "The vCPUs of Fargate Spot that the quality check, split and probe jobs use at once (2-256; a job has 1 or 2), "
        "a cap on the billing rate. A changed value makes a new compute environment. A job that runs goes on in the "
        "old one; when it runs for more than about 25 minutes after the deploy, the old one can stay in the account "
        "(docs/limits.md).",
        note="The vCPUs that the quality check, split and probe jobs use at once (2-256; a job has 1 or 2).",
    ),
    S(
        "stages.ingest",
        "split_timeout_hours",
        "splitTimeoutHours",
        "int",
        4,
        "The time limit of one split job in hours (1-24), its billing guard. A split cuts one camera of a drive; its "
        "time grows with the length, the resolution and the frame rate of the video.",
        note="The time limit of one split job (one camera of a drive) in hours (1-24): its billing guard.",
    ),
    S(
        "stages.ingest",
        "disk_gib",
        "ingestDiskGib",
        "int",
        100,
        "The disk of one quality check or split job in GiB (21-200, the range of Fargate). A split keeps the camera's "
        "video and all its clips on it until the upload, so it needs about twice the size of the video.",
        note="The disk of one quality check or split job in GiB (21-200): about twice the size of a camera's video.",
    ),
    S(
        "stages.recordings",
        "enabled",
        "recordings",
        "bool",
        False,
        "A probe for each recording and a recording job for each raw/<drive>/rig.yaml on Fargate (billed per upload).",
        note="A probe and a recording job on Fargate for each ROS bag or MCAP upload (billed per upload).",
    ),
    S(
        "stages.recordings",
        "max_vcpus",
        "recordingsMaxVcpus",
        "int",
        16,
        "The vCPUs of Fargate that the recording, NCore and export jobs use at once (8-256; a recording job has 8), a "
        "cap on the billing rate. A changed value makes a new compute environment. A job that runs goes on in the old "
        "one; when it runs for more than about 25 minutes after the deploy, the old one can stay in the account "
        "(docs/limits.md).",
        note="The vCPUs that the recording (8 each), NCore and export jobs use at once (8-256).",
    ),
    S(
        "stages.dataset-import",
        "enabled",
        "datasetImport",
        "bool",
        False,
        "The import job of public datasets on Fargate: pai data import <source> writes a source's scenes as clips "
        "(billed per import).",
        note="The import job of public datasets on Fargate (pai data import; billed per import).",
    ),
    S(
        "stages.dataset-import",
        "max_vcpus",
        "datasetImportMaxVcpus",
        "int",
        16,
        "The vCPUs of Fargate that the import jobs use at once (4-256; a job has 4), a cap on the billing rate. A "
        "changed value makes a new compute environment. A job that runs goes on in the old one; when it runs for more "
        "than about 25 minutes after the deploy, the old one can stay in the account (docs/limits.md).",
        note="The vCPUs that the import jobs (4 each) use at once (4-256).",
    ),
    S(
        "stages.anonymise",
        "enabled",
        "anonymise",
        "bool",
        False,
        "Blur faces and licence plates (EgoBlur Gen2, a GPU Batch job per upload) between QC and split. Keep it set: a "
        "deploy without it sends the new uploads to clips/ unblurred.",
        note="Turn on before you upload drives that show people or plates; needs the EgoBlur models (pai setup).",
    ),
    S(
        "stages.anonymise",
        "face_sha256",
        "anonymiseFaceSha256",
        "str",
        None,
        "The sha256 of face.jit, only when Meta's download differs from the pin (pai data anonymise-stage tells).",
        "",
        "the pin in pins/pins.toml",
        note="The sha256 of face.jit, only when Meta's download differs from the pin.",
    ),
    S(
        "stages.anonymise",
        "lp_sha256",
        "anonymiseLpSha256",
        "str",
        None,
        "The sha256 of lp.jit, only when Meta's download differs from the pin.",
        "",
        "the pin in pins/pins.toml",
    ),
    S(
        "stages.captions",
        "enabled",
        "autoCaption",
        "bool",
        True,
        "A GPU Batch caption job for each new clip (the text that search uses; billed per upload). It stores a caption "
        "only after the text guardrail, so it needs [tools.lake-cache-fill] and pai cache fill; the secret of "
        "PhysicalAiAutoLakeCacheFill and the caption image in ECR bill each month.",
        note="A GPU Batch caption job for each new clip: the text that search uses (billed per upload).",
    ),
    S(
        "stages.captions",
        "tags",
        "captionTags",
        "bool",
        False,
        "The caption job also writes each clip's search tags with Cosmos Reason, from its caption (more GPU seconds per "
        "clip, no Bedrock call; docs/search-tools.md). The other writer of the tags files: not with [stages.search] "
        "tags.",
        note="The caption job also writes the search tags with Cosmos Reason (GPU seconds; not with "
        "[stages.search] tags).",
    ),
    S(
        "stages.captions",
        "timeout_hours",
        "captionTimeoutHours",
        "int",
        8,
        "The time limit of one caption job in hours (1-24), its billing guard: the Batch job timeout and the wait of "
        "the pai-auto-caption machine. The job stores its captions chunk by chunk, so a job that reaches the limit "
        "keeps what it stored, and pai launch caption --drive again continues (the plan estimates the hours).",
        note="The time limit of one caption job in hours (1-24): its billing guard.",
    ),
    S(
        "stages.captions",
        "windows",
        "captionWindows",
        "int",
        8,
        "The windows of each drive that a caption job captions, from its start (0-100000; 0: every window, so the GPU "
        "time of a job grows with the length of the drive). pai launch caption --max-clips N sets one run.",
        note="The windows of each drive that a caption job captions, from its start (0-100000; 0: every window).",
    ),
    S(
        "stages.curate",
        "enabled",
        "curate",
        "bool",
        False,
        "PhysicalAiAutoCurate: Cosmos Curator on one GPU instance (a launch template, no standing cost).",
    ),
    S(
        "stages.autolabel",
        "enabled",
        "autolabel",
        "bool",
        False,
        "PhysicalAiAutoAutolabel: CenterPoint V3 / OpenPCDet (a launch template; the weights are not bundled).",
        note="PhysicalAiAutoAutolabel: CenterPoint V3 / OpenPCDet lidar auto-labels (a launch template).",
    ),
    S(
        "stages.annotation",
        "enabled",
        "annotationRender",
        "bool",
        False,
        "PhysicalAiAutoAnnotation: the overlay videos of pai launch annotation (a launch template, no standing cost).",
        note="PhysicalAiAutoAnnotation: the overlay videos of pai launch annotation (a launch template).",
    ),
    S(
        "stages.autolabel-train",
        "enabled",
        "autolabelTrain",
        "bool",
        False,
        "PhysicalAiAutoAutolabelTrain: a CenterPoint V3 fine-tune from weights that you supply (a launch template).",
        note="PhysicalAiAutoAutolabelTrain: a CenterPoint V3 fine-tune from your weights (a launch template).",
    ),
    S(
        "stages.search",
        "enabled",
        "search",
        "bool",
        False,
        "PhysicalAiAutoSearch: Cosmos Embed and an Amazon S3 Vectors index (no standing cost: billed per GB, write "
        "and query, docs/cost-model.md).",
        note="PhysicalAiAutoSearch: Cosmos Embed and an S3 Vectors index (no standing cost).",
    ),
    S(
        "stages.search",
        "tags",
        "searchTags",
        "bool",
        False,
        "Bedrock tags for the indexed clips (billed per model call).",
    ),
    S(
        "stages.search",
        "tags_model",
        "searchTagsModel",
        "str",
        None,
        "The Bedrock inference profile ID of the tags.",
        "<inference profile ID>",
        "DEFAULT_TAG_MODEL in stacks/search_stack.py",
    ),
    S(
        "stages.search",
        "tags_extension",
        "searchTagsExtension",
        "str",
        None,
        "A YAML file, relative to the checkout, that adds tag values and x_ fields to the tag schema (additive only; "
        "a change re-tags each clip on its next tags call, billed per model call; docs/search-tools.md).",
        "<tags.extension.yaml>",
        note="A YAML file of added tag values and x_ fields (a change re-tags each clip on its next tags call).",
    ),
    S(
        "stages.search",
        "index_versions",
        "searchIndexVersions",
        "list",
        None,
        "Labelled index versions next to the live index of the pinned model, for pai search eval --index (each an "
        "S3 Vectors index of the same contract: billed per GB, write and query; pai search embed --index-version "
        "LABEL fills it).",
        ["<label>"],
        note="Labelled index versions next to the live index, for pai search eval --index (billed per GB and query).",
    ),
    S(
        "stages.search",
        "embed_timeout_hours",
        "searchEmbedTimeoutHours",
        "int",
        24,
        "The hard limit of one pai search embed job in hours (1-168), its billing guard: the Batch job timeout, which "
        "the timeout of the pai-auto-embed machine follows. One run goes on until each new clip is in the index. "
        "The job writes the index in groups, so a job that reaches the limit keeps what it wrote, and the next pai "
        "search embed embeds the rest.",
        note="The hard limit of one pai search embed job in hours (1-168): its billing guard.",
    ),
    S(
        "stages.search",
        "embed_stall_minutes",
        "searchEmbedStallMinutes",
        "int",
        60,
        "A pai search embed job stops itself, as failed, after this many minutes without progress (10-720, less than "
        "embed_timeout_hours): no clip, S3 call or index call ended. It keeps what it wrote.",
        note="An embed job stops itself after this many minutes without progress (10-720).",
    ),
    S(
        "stages.search-runtime",
        "enabled",
        "searchRuntime",
        "bool",
        False,
        "PhysicalAiAutoSearchRuntime: search answers in seconds (Bedrock AgentCore, billed per session second, no standing "
        "cost). Needs [stages.search] enabled and Cosmos Embed in the model cache.",
        note="Search answers in seconds (billed per session second); the deploy after pai cache fill adds it.",
    ),
    S(
        "stages.search-runtime",
        "subnet",
        "searchRuntimeSubnet",
        "int",
        0,
        "The index of the ingest private subnet of the runtime (pai preflight shows the AZs that it accepts).",
        note="The index of the ingest private subnet of the runtime (pai preflight shows the AZs).",
    ),
    S(
        "stages.search-runtime",
        "model_bucket",
        "searchModelBucket",
        "str",
        None,
        "Only when the primary GPU region is not the data lake region: the artifacts bucket of the model cache.",
        "<artifacts bucket>",
        note="The artifacts bucket of the model cache, only when the GPU region is not the data lake region.",
    ),
    S("stages.search-runtime", "model_key_arn", "searchModelKeyArn", "str", None, "The KMS key of that bucket.", ARN),
    S(
        "stages.transfer",
        "batch_types",
        "transferBatchTypes",
        "list",
        None,
        "The instance types of the Transfer Batch compute environment.",
        ["<instance type>"],
        "TRANSFER_BATCH_TYPES in stacks/constants.py",
    ),
    S(
        "stages.transfer-mv",
        "enabled",
        "transferMultiview",
        "bool",
        False,
        "PhysicalAiAutoTransferMultiview: 7 NCore cameras on one 8-GPU instance (a launch template, no standing cost).",
        note="PhysicalAiAutoTransferMultiview: 7 NCore cameras on one 8-GPU instance (a launch template).",
    ),
    S(
        "stages.cosmos3",
        "enabled",
        "cosmos3",
        "bool",
        False,
        "PhysicalAiAutoCosmos3: prediction, WSM control, captions and transfer (a launch template and its role).",
        note="PhysicalAiAutoCosmos3: prediction, WSM, captions and transfer (a launch template, no standing cost).",
    ),
    S(
        "stages.alpamayo-export",
        "enabled",
        "alpamayoExport",
        "bool",
        False,
        "PhysicalAiAutoAlpamayoExport: the ONNX of TensorRT Edge-LLM (a launch template and its role).",
        note="PhysicalAiAutoAlpamayoExport: the ONNX of TensorRT Edge-LLM (a launch template, no standing cost).",
    ),
    S(
        "stages.rollout-judge",
        "enabled",
        "rolloutJudge",
        "bool",
        False,
        "PhysicalAiAutoRolloutJudge: the rollout judge, an advisory Verifier (a launch template and its role).",
        note="PhysicalAiAutoRolloutJudge: the rollout judge on AlpaSim videos (a launch template, no standing cost).",
    ),
    S(
        "stages.scenario",
        "enabled",
        "scenario",
        "bool",
        False,
        "PhysicalAiAutoScenario: the scenario preview job on Fargate and its image repository (no standing cost but "
        "the ECR storage of its image).",
        note="PhysicalAiAutoScenario: esmini previews of written scenarios on Fargate (no standing cost but its "
        "ECR image).",
    ),
    S(
        "stages.orchestration",
        "enabled",
        "orchestration",
        "bool",
        False,
        "PhysicalAiAutoOrchestration: the Step Functions of every GPU stage and the pipelines (no standing cost).",
        note="PhysicalAiAutoOrchestration: Step Functions over the GPU stages and pipelines (no standing cost).",
    ),
    S(
        "stages.orchestration",
        "hyperpod",
        "orchestrationHyperPod",
        "bool",
        False,
        "The hyperpod backend of alpagym (needs [stages.hyperpod] enabled and a worker with RT cores).",
    ),
    S(
        "stages.orchestration",
        "max_running",
        "orchestrationMaxRunning",
        "int",
        4,
        "The most GPU instances that Step Functions runs at the same time (1-32).",
    ),
    S(
        "stages.hyperpod",
        "enabled",
        "hyperpod",
        "bool",
        False,
        "PhysicalAiAutoHyperPod: a SLURM cluster that starts at once (a large standing cost: destroy it after use).",
        note="PhysicalAiAutoHyperPod: a SLURM cluster (a large standing cost: destroy it after use).",
    ),
    S(
        "stages.hyperpod",
        "worker",
        "hyperpodWorker",
        "str",
        None,
        "The instance type of the workers.",
        "<ml instance type>",
        "ml.p4d.24xlarge (ml.g6e.12xlarge with orchestration hyperpod)",
    ),
    S(
        "stages.hyperpod",
        "lake",
        "hyperpodLake",
        "bool",
        False,
        "The cluster reads and writes the data lake through the same-region SSM contract (the Stage 3b captions).",
        note="The cluster reads and writes the data lake of its region (the Stage 3b captions).",
    ),
    S(
        "stages.hyperpod",
        "lake_bucket",
        "hyperpodLakeBucket",
        "str",
        None,
        "Or: the data lake bucket in another region.",
        "<data lake bucket>",
    ),
    S("stages.hyperpod", "lake_key_arn", "hyperpodLakeKeyArn", "str", None, "The KMS key of that bucket.", ARN),
    S(
        "stages.lineage",
        "enabled",
        "lineage",
        "bool",
        False,
        "PhysicalAiAutoLineage: the lineage graph (Neptune Serverless: a standing cost).",
        note="PhysicalAiAutoLineage (Neptune); standing cost: the deploy plan asks --allow-standing-cost.",
    ),
    S(
        "stages.lineage",
        "runs",
        "lineageRuns",
        "bool",
        False,
        "Also read runs/*/run.json of the artifacts bucket through the same-region SSM contract.",
        note="Also read the runs/*/run.json of the artifacts bucket in the same region, so the graph has the runs.",
    ),
    S(
        "stages.lineage",
        "runs_bucket",
        "runsBucket",
        "str",
        None,
        "Or: the artifacts bucket in another region.",
        "<artifacts bucket>",
    ),
    S("stages.lineage", "runs_key_arn", "runsKeyArn", "str", None, "The KMS key of that bucket.", ARN),
    S(
        "tools.desktop",
        "trigger",
        "desktopTrigger",
        "bool",
        False,
        "Security: the desktop can start pai launch transfer / nurec / alpasim / alpagym (RunInstances of these launch "
        "templates and types only).",
        note="Security: the desktop can start transfer, nurec, alpasim and alpagym runs.",
    ),
    S(
        "tools.desktop",
        "trigger_types",
        "desktopTriggerTypes",
        "list",
        None,
        "The instance types that the desktop can start.",
        ["<instance type>"],
        "TRIGGER_INSTANCE_TYPES in stacks/desktop_stack.py",
    ),
    S(
        "tools.desktop",
        "bedrock",
        "desktopBedrock",
        "bool",
        False,
        "Security: Claude Code on the desktop through Amazon Bedrock (InvokeModel on bedrock_models only). "
        "Needs bedrock_models.",
        note="Security: Claude Code on the desktop through Bedrock, on bedrock_models only.",
    ),
    S(
        "tools.desktop",
        "bedrock_models",
        "desktopBedrockModels",
        "list",
        None,
        "The ARNs of the foundation models and inference profiles that the desktop can invoke.",
        ["<model or inference profile ARN>"],
    ),
    S(
        "tools.desktop",
        "volume_init_rate",
        "desktopVolumeInitRate",
        "int",
        None,
        "The EBS volume initialization rate in MiB/s of a desktop made from an image (100-300; a faster first read, "
        "billed).",
        300,
        "the EBS default",
        note="The EBS volume initialization rate in MiB/s of a desktop made from an image (100-300, billed).",
    ),
    S(
        "tools.cache",
        "enabled",
        "s3files",
        "bool",
        True,
        "The S3 Files shared cache of the models and packages in PhysicalAiAutoBase.",
    ),
    S(
        "tools.cache",
        "read_only",
        "cacheReadOnly",
        "bool",
        False,
        "Security: the runtimes only read the cache, and PhysicalAiAutoCacheFill fills it.",
        note="Security: the runtimes only read the cache; PhysicalAiAutoCacheFill fills it.",
    ),
    S(
        "tools.cache",
        "skip_azs",
        "s3filesSkipAzs",
        "list",
        None,
        "The AZ names or AZ IDs of a GPU region where S3 Files makes no mount target.",
        ["<az name or ID>"],
        "S3FILES_UNSUPPORTED_AZ_IDS in app.py",
    ),
    S(
        "tools.cache-fill",
        "enabled",
        "cacheFill",
        "bool",
        False,
        "PhysicalAiAutoCacheFill: the GPU side of pai cache fill, a CodeBuild project in each GPU region for the model "
        "cache and the image caches (billed per build minute).",
        note="PhysicalAiAutoCacheFill: the GPU side of pai cache fill on CodeBuild (billed per build minute).",
    ),
    S(
        "tools.lake-cache-fill",
        "enabled",
        "lakeCacheFill",
        "bool",
        True,
        "PhysicalAiAutoLakeCacheFill, while a caption path runs: the data-lake side of pai cache fill, a CodeBuild "
        "project in the data lake region for the word lists of the captions' text guardrail and the caption image, "
        "with its own Hugging Face secret (billed per build minute; the secret, and its key with [global] "
        "secrets_key, bill each month). false: no stack; the synth refuses it while [stages.captions] enabled or the "
        "HyperPod captions are on.",
        note="PhysicalAiAutoLakeCacheFill: the data-lake side of pai cache fill for the captions (refused off while "
        "they run).",
    ),
    S(
        "tools.tracking",
        "enabled",
        "tracking",
        "bool",
        False,
        "PhysicalAiAutoTracking: the MLflow App of SageMaker AI (pai track log; deploy asks for --allow-standing-cost).",
        note="PhysicalAiAutoTracking: the MLflow App of SageMaker AI for pai track log (a standing cost).",
    ),
    S(
        "tools.tracking",
        "results",
        "trackingResults",
        "bool",
        False,
        "Also put the metrics in the App (results derived from PhysicalAI-AV are NVIDIA confidential).",
        note="Also put the metrics in the App (PhysicalAI-AV results are confidential).",
    ),
    S(
        "tools.flywheel",
        "spec",
        "flywheelSpec",
        "str",
        None,
        "The Flywheel Spec of pai flywheel registry: the components, their pins and libraries (relative to the "
        "checkout, or absolute, ~ expanded; the template is scripts/flywheel/flywheel.example.yaml). No stack reads "
        "it.",
        "<spec file>",
        note="The Flywheel Spec of pai flywheel registry (template: scripts/flywheel/flywheel.example.yaml).",
    ),
    S(
        "tools.flywheel",
        "schedule",
        "flywheelSchedule",
        "bool",
        False,
        "The scheduled Outer loop in PhysicalAiAutoOrchestration (needs [stages.orchestration] enabled): at each start of "
        "schedule_cron, the regression library of the approved Policy on GPU instances, then its failure mining and a "
        "cycle record. A standing cost while it is on: the deploy plan asks for --allow-standing-cost "
        "(docs/orchestration.md, docs/cost-model.md).",
        note="The scheduled Outer loop: the approved Policy's library on GPUs each day (a standing cost).",
    ),
    S(
        "tools.flywheel",
        "schedule_cron",
        "flywheelScheduleCron",
        "str",
        "cron(0 3 * * ? *)",
        "When the Outer loop starts: an EventBridge Scheduler cron() or rate() expression, in UTC.",
    ),
    S(
        "tools.flywheel",
        "schedule_max_launches",
        "flywheelScheduleMaxLaunches",
        "int",
        10,
        "The most AlpaSim launches of one Outer loop run (1-200): a larger library is refused before any GPU starts.",
    ),
    S(
        "ui",
        "vew_url",
        "vewUrl",
        "str",
        None,
        "The https:// address of the Virtual Engineering Workbench: the GPU workbench page of pai ui shows Open Virtual "
        "Engineering Workbench only when it is set. No stack reads it.",
        "https://<your-vew-address>/",
        note="The https:// address that Open Virtual Engineering Workbench of pai ui opens (unset: no button).",
    ),
    S(
        "ui",
        "odd_file",
        "oddFile",
        "str",
        None,
        "The target ODD that pai ui judges the coverage on (YAML, as pai data coverage --odd takes it): a path in the "
        "checkout or an absolute path under the home folder. The Overview names the requirements that the data is "
        "short of; ODD coverage starts with it. No stack reads it.",
        "docs/examples/odd-urban-day.yaml",
        note="The target ODD file of pai ui's ODD coverage and its Overview part (unset: the coverage alone).",
    ),
)
del S

# One setting per row of stacks/layout.py LIFECYCLE_DEFAULTS, which holds its default and range
LIFECYCLE = {
    "restrictedNoncurrentDays": "Days that the restricted bucket keeps a noncurrent version.",
    "rawRetentionDays": "Days until the restricted payloads and every copy tagged pai-pii=unredacted expire. The "
    "payloads are raw/, extracted/ and ncore/. No default: the owner and the legal team set it.",
    "datalakeNoncurrentDays": "Days that the data lake keeps a noncurrent version.",
    "artifactsNoncurrentDays": "Days that the artifacts bucket keeps a noncurrent version.",
    "artifactsClipsDays": "Days that the artifacts bucket keeps clips/.",
    "artifactsCacheNoncurrentDays": "Days that the artifacts bucket keeps a noncurrent version of cache/.",
    "artifactsCheckpointNoncurrentDays": "Days that the artifacts bucket keeps a noncurrent version of checkpoints/.",
    "abortMultipartDays": "Days before S3 stops an unfinished multipart upload.",
    "inventoryDays": "Days that the S3 inventory reports stay.",
    "accessLogDays": "Days that the server access logs stay.",
    "archiveAccessDays": "Days without access before a restricted payload goes to Archive Access.",
    "deepArchiveAccessDays": "Days without access before Deep Archive Access, more than archive_access_days.",
    "metadataJournalDays": "Days that the S3 Metadata journal tables keep a record.",
    "athenaResultsDays": "Days that the Athena query results stay.",
}


# One billing guard per GPU stage of stacks/sfn_runner/stages.py STAGES (default and range from there; ctx: guard_key)
GUARD_HELP = (
    "The billing guard of a {stage} instance in minutes{what} (shutdown -h +N; the runner's own is the same "
    "or a little shorter, the wait {margin} minutes longer). A longer guard is a higher cost bound on a stuck "
    "run. Step Functions and Batch take it at a deploy of PhysicalAiAutoOrchestration and "
    "PhysicalAiAutoGpuBatch."
)
GUARD_WHAT = {
    "transfer": " for one clip and one preset (each further sample, preset and option adds its minutes)",
    "transfer-mv": " for one preset and one chunk (each further one adds its minutes)",
}


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _load(name: str, rel: str):
    """A module of stacks/ by path (stdlib only), loaded once."""
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / rel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
    return mod


def _layout():
    """stacks/layout.py by path (the lifecycle defaults)."""
    return _load("_pai_config_layout", "layout.py")


def _stages():
    """stacks/sfn_runner/stages.py by path (the billing guards)."""
    return _load("_pai_config_stages", "sfn_runner/stages.py")


def _guard_settings() -> tuple:
    st = _stages()
    return tuple(
        Setting(
            f"stages.{s}",
            "guard_min",
            st.guard_key(s),
            "int",
            None,
            GUARD_HELP.format(stage=s, what=GUARD_WHAT.get(s, ""), margin=st.WAIT_MARGIN_MIN),
            where="guard",
            note=f"The billing guard of {s} instances{GUARD_WHAT.get(s, '').split(' (')[0]}.",
        )
        for s in st.STAGES
    )


# A stable sort: each section keeps the table's order
SETTINGS = tuple(
    sorted(
        _TABLE
        + tuple(
            Setting("storage.lifecycle", _snake(k), k, "int", None, h, where="layout") for k, h in LIFECYCLE.items()
        )
        + _guard_settings(),
        key=lambda s: list(SECTIONS).index(s.section),
    )
)
BY_CTX = {s.ctx: s for s in SETTINGS if s.ctx}
BY_KEY = {(s.section, s.key): s for s in SETTINGS}

# The settings that pai.example.toml sets, so a copy of it (or pai config init) enables these stages. None of them has a
# high standing cost, or needs Docker or a model file of the operator. The defaults stay off, so a synth without
# pai.toml does not change.
REFERENCE = {
    ("stages.recordings", "enabled"): True,
    ("stages.curate", "enabled"): True,
    ("stages.search", "enabled"): True,
    ("stages.cosmos3", "enabled"): True,
    ("stages.alpamayo-export", "enabled"): True,
    ("stages.scenario", "enabled"): True,
    ("stages.orchestration", "enabled"): True,
    ("tools.cache-fill", "enabled"): True,
}


def _stage(s: Setting) -> str:
    return s.section[len("stages.") :]


def default(s: Setting) -> object:
    """The value without the setting (None: no value)."""
    if s.where == "layout":
        return _layout().LIFECYCLE_DEFAULTS[s.ctx].default
    if s.where == "guard":
        return _stages().default_guard(_stage(s))
    return s.default


def example(s: Setting) -> object:
    """The example value of a setting without a default."""
    if s.example is not None:
        return s.example
    if s.where == "layout":
        return _layout().LIFECYCLE_DEFAULTS[s.ctx].high
    return {"list": [], "str": "", "bool": False, "int": 0, "float": 0.0}[s.type]


def bounds(s: Setting) -> Optional[tuple]:
    """(low, high) of the lifecycle days and the guards, else None."""
    if s.where == "layout":
        row = _layout().LIFECYCLE_DEFAULTS[s.ctx]
        return row.low, row.high
    if s.where == "guard":
        return _stages().guard_range(_stage(s))
    return None


def _range(s: Setting) -> str:
    b = bounds(s)
    return f" ({b[0]} to {b[1]}{' minutes' if s.where == 'guard' else ''})" if b else ""


def help_text(s: Setting) -> str:
    return s.help + _range(s)


def note(s: Setting) -> str:
    """The pai.example.toml line above a setting: its note or help's first sentence, with its range."""
    text = s.note or re.split(r"(?<=\.)\s", s.help, maxsplit=1)[0]
    return f"{text[:-1]}{_range(s)}." if _range(s) else text


# --- values -------------------------------------------------------------------------------------------------------
def toml_value(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    return json.dumps(str(v), ensure_ascii=False)  # a TOML basic string: the same escapes as JSON


def _expected(s: Setting) -> str:
    return {
        "bool": "true or false",
        "int": "a whole number",
        "float": "a number",
        "str": "a string",
        "list": "an array of strings",
    }[s.type]


def _typed(s: Setting, v: object) -> bool:
    """Is v a pai.toml value of the setting's type (a list setting also takes one string with commas)?"""
    if s.type == "bool":
        return isinstance(v, bool)
    if s.type == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if s.type == "float":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if s.type == "list":
        return isinstance(v, str) or (isinstance(v, list) and all(isinstance(x, str) for x in v))
    return isinstance(v, str)


def coerce(s: Setting, v: object) -> object:
    """A cdk.json or -c value as the setting's pai.toml value. ValueError if it is not one."""
    if s.type == "bool":
        if isinstance(v, bool):
            return v
        if isinstance(v, str) and v.lower() in ("true", "false"):
            return v.lower() == "true"
    elif s.type == "int":
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        if isinstance(v, str) and re.fullmatch(r"[0-9]+", v):
            return int(v)
    elif s.type == "float":
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                pass
    elif s.type == "list":
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            return list(v)
    elif isinstance(v, (str, int, float)) and not isinstance(v, bool):
        return str(v)
    raise ValueError(f"{v!r} is not {_expected(s)}")


def context_value(s: Setting, v: object) -> object:
    """A pai.toml value as the stacks read it: a list becomes one string with commas."""
    return ",".join(x.strip() for x in v if x.strip()) if isinstance(v, list) else v


def label(ctx: str) -> str:
    """[section] key of a context key (the context key itself if no setting has it)."""
    s = BY_CTX.get(ctx)
    return f"[{s.section}] {s.key}" if s else ctx


def line(ctx: str, value: object) -> str:
    """The pai.toml line of a context key and value: "[stages.curate] enabled = true"."""
    s = BY_CTX.get(ctx)
    if not s:
        return f"{ctx} = {toml_value(value)}"
    try:
        value = coerce(s, value)
    except ValueError:
        pass
    return f"[{s.section}] {s.key} = {toml_value(value)}"


# --- pai.toml -------------------------------------------------------------------------------------------------------
def config_path(root: Path | None = None, environ=None) -> Path:
    """PAI_CONFIG, else pai.toml at the repository root."""
    environ = os.environ if environ is None else environ
    return Path(environ[CONFIG_ENV]) if environ.get(CONFIG_ENV) else (root or REPO) / "pai.toml"


def cdk_json_path(root: Path | None = None, environ=None) -> Path:
    """PAI_CDK_JSON, else cdk.json at the repository root."""
    environ = os.environ if environ is None else environ
    return Path(environ[CDK_JSON_ENV]) if environ.get(CDK_JSON_ENV) else (root or REPO) / "cdk.json"


def read_toml(path: Path) -> dict:
    """The parsed file, {} if missing or empty. ConfigError if it is not TOML."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise ConfigError(f"{path.name}: cannot read it ({e.strerror or e})") from None
    return parse_toml(text, path.name)


def parse_toml(text: str, name: str = "pai.toml") -> dict:
    """The parsed text ({} if empty). ConfigError if it is not TOML or this Python has no tomllib."""
    if not text.strip():
        return {}
    try:
        import tomllib
    except ImportError:
        raise ConfigError(
            f"{name}: reading it needs Python 3.11 or newer (this is "
            f"{sys.version_info[0]}.{sys.version_info[1]}); run the command through pai, which passes "
            "the settings"
        ) from None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{name}: not TOML: {e}") from None


def check(doc: dict, name: str = "pai.toml") -> dict:
    """{(section, key): value} of a parsed pai.toml. ConfigError on the first unknown section, key or wrong type."""
    out: dict = {}

    def walk(table: dict, section: str) -> None:
        for key, v in table.items():
            sub = f"{section}.{key}" if section else key
            if isinstance(v, dict):
                if sub not in SECTIONS and not any(s.startswith(sub + ".") for s in SECTIONS):
                    raise ConfigError(f"{name}: [{sub}]: unknown section ({EXAMPLE} lists every section and setting)")
                walk(v, sub)
                continue
            s = BY_KEY.get((section, key))
            if s is None:
                where = f"[{section}] {key}" if section else key
                raise ConfigError(f"{name}: {where}: unknown setting ({EXAMPLE} lists every setting)")
            if not _typed(s, v):
                shown = toml_value(v) if isinstance(v, (str, bool, int, float)) else repr(v)
                raise ConfigError(f"{name}: [{section}] {key} = {shown}: expected {_expected(s)}")
            b = bounds(s) if s.where == "guard" else None  # the synth checks the lifecycle days
            if b and not b[0] <= v <= b[1]:
                raise ConfigError(f"{name}: [{section}] {key} = {v}: expected {b[0]} to {b[1]} minutes")
            out[(section, key)] = v

    walk(doc, "")
    return out


def to_context(values: dict) -> dict:
    """{(section, key): value} → {context key: value}, without empty values and runtime settings."""
    out = {}
    for sk, v in values.items():
        s = BY_KEY[sk]
        if s.ctx and v not in ("", []):
            out[s.ctx] = context_value(s, v)
    return out


def context_defaults(root: Path | None = None, environ=None) -> dict:
    """The context of pai.toml, for cdk.App(context=…). ConfigError when it is wrong."""
    path = config_path(root, environ)
    return to_context(check(read_toml(path), path.name))


def cdk_json_context(root: Path | None = None, environ=None) -> dict:
    """The context of cdk.json ({} if it cannot be read)."""
    try:
        doc = json.loads(cdk_json_path(root, environ).read_text())
    except (OSError, ValueError):
        return {}
    ctx = doc.get("context") if isinstance(doc, dict) else None
    return ctx if isinstance(ctx, dict) else {}


def deployment_keys(ctx: dict) -> dict:
    """The cdk.json context keys of the deployment, not of CDK."""
    return {k: v for k, v in ctx.items() if not k.startswith("@") and k not in CDK_KEYS}


def from_files(root: Path | None = None, environ=None) -> dict:
    """pai.toml < the context of cdk.json: what the synth sees without -c."""
    return {**context_defaults(root, environ), **cdk_json_context(root, environ)}


def effective(root: Path | None = None, environ=None) -> dict:
    """The effective settings as a context dict: PAI_CONTEXT_JSON from the CLI, else from_files(). ConfigError when
    pai.toml is wrong, also from PAI_CONFIG_ERROR."""
    environ = os.environ if environ is None else environ
    if environ.get(ERROR_ENV):
        raise ConfigError(environ[ERROR_ENV])
    if environ.get(CONTEXT_ENV):
        try:
            got = json.loads(environ[CONTEXT_ENV])
        except ValueError:
            raise ConfigError(f"{CONTEXT_ENV}: not JSON") from None
        if isinstance(got, dict):
            return got
        raise ConfigError(f"{CONTEXT_ENV}: not a JSON object")
    return from_files(root, environ)


def passed(root: Path | None = None, environ=None) -> dict:
    """The environment that the CLI gives each script: the settings, or the error line."""
    try:
        return {CONTEXT_ENV: json.dumps(from_files(root, environ), sort_keys=True)}
    except ConfigError as e:
        return {ERROR_ENV: str(e)}


# --- show and init --------------------------------------------------------------------------------------------------
def rows(root: Path | None = None, environ=None, given: dict | None = None) -> list[dict]:
    """Each setting with its effective value and where it comes from: default < pai.toml < cdk.json < -c."""
    path = config_path(root, environ)
    toml = to_context(check(read_toml(path), path.name))
    layers = (("pai.toml", toml), ("cdk.json", cdk_json_context(root, environ)), ("-c", dict(given or {})))
    out = []
    for s in SETTINGS:
        value, source = default(s), "default"
        for name, ctx in layers:
            if s.ctx in ctx:
                value, source = ctx[s.ctx], name
        if source != "default":
            try:
                value = coerce(s, value)
            except ValueError:
                pass  # shown as it is: the synth stops on it
        out.append(
            {
                "section": s.section,
                "key": s.key,
                "context": s.ctx,
                "type": s.type,
                "value": value,
                "source": source,
                "default": default(s),
                "where": "" if s.where in ("layout", "guard") else s.where,
                "help": help_text(s),
            }
        )
    return out


def render(values: dict | None = None) -> str:
    """pai.example.toml: each setting commented out with its default, but the ones in values. pai config init writes
    the same text as pai.toml."""
    values = values or {}
    out = [
        "## The settings of a deployment. Copy this file to pai.toml (git-ignored), or run `pai config init`.",
        '## To change a setting, remove its leading "# " and edit the value. "# enabled = false" becomes "enabled = true".',
        "## docs/pai-toml-settings-reference.md explains each setting. `pai config show` prints each value.",
    ]
    for section, title in SECTIONS.items():
        out += ["", f"### {title} ###", f"[{section}]"]
        for s in (s for s in SETTINGS if s.section == section):
            d = default(s)
            out.append(f"## {note(s)}")
            if (section, s.key) in values:
                out.append(f"{s.key} = {toml_value(values[(section, s.key)])}")
            elif d is not None:
                out.append(f"# {s.key} = {toml_value(d)}")
            else:
                why = f"default: {s.where}" if s.where and s.where not in ("layout", "guard") else "no default"
                out.append(f"# {s.key} = {toml_value(example(s))}  # {why}")
    return "\n".join(out) + "\n"


# The groups of docs/pai-toml-settings-reference.md: the first word of a section -> its heading
TYPE_WORDS = {"bool": "true or false", "int": "whole number", "float": "number", "str": "text", "list": "list of text"}
GROUPS = {
    "global": "Global",
    "network": "Network",
    "storage": "Storage",
    "ops": "Operations",
    "stages": "Stages",
    "tools": "Tools",
    "ui": "Local UI",
}
_INTRO = """# Settings reference (`pai.toml`)

> [!WARNING]
> This page is generated from the settings schema in [stacks/config.py](../stacks/config.py). Do not edit it: the next
> run overwrites your change. To change a text here, edit the schema and run `python3 stacks/config.py write`.

This page lists every setting of `pai.toml`, the file with the settings of your deployment.

## Change a setting

1. If you have no `pai.toml` yet, copy the example:

   ```bash
   cp pai.example.toml pai.toml
   ```

2. Open `pai.toml` and find the section, for example `[stages.search]`. Remove the leading `# ` of the setting and edit
   its value:

   ```toml
   [stages.search]
   enabled = true
   ```

3. Check the result. The command prints each value and where it comes from:

   ```bash
   pai config show
   ```

4. Deploy the stack that the setting changes ([deploy-and-run.md](deploy-and-run.md#3-deploy)).

## Parts that you turn on yourself

The example leaves these three parts off, because each has a prerequisite or a standing cost:

| Section | What you get | What it needs |
|---|---|---|
| `[stages.anonymise]` | Blurred faces and licence plates. **Turn it on before you upload drives that show people or licence plates.** | The [EgoBlur models](components.md#face-and-licence-plate-anonymisation) |
| `[stages.search-runtime]` | Search answers in seconds, not minutes | Docker on your computer |
| `[stages.lineage]` | A graph of which data went into which run. Also set `runs = true` | A [standing cost](cost-model.md#summary) |

## How to read the tables

- **Default** is the value without the setting. *Example* is the value in `pai.example.toml`, if it is another one.
- *None* means that the setting has no value until you set it.
- A setting that starts with **Security** changes who can read or do what.
- The tables use short names for NVIDIA Cosmos, NVIDIA NCore, NVIDIA Omniverse NuRec, NVIDIA Alpamayo, NVIDIA AlpaSim,
  NVIDIA AlpaGym, NVIDIA TensorRT Edge-LLM and the NVIDIA PhysicalAI-AV dataset.
"""


def _markdown(text: str) -> str:
    """A help text as the cell of a Markdown table: its docs pages as links; stacks, settings and options as code."""
    text = re.sub(r"([*<|])", r"\\\1", text)
    text = re.sub(r"\bdocs/((?:[\w-]+/)*)([\w-]+\.md)(#[\w-]+)?", r"[\2](\1\2\3)", text)
    text = re.sub(r"(?<![\w/\[])(README\.md)(#[\w-]+)?", r"[\1](../\1\2)", text)
    code = r"\[(?:global|network|storage|ops|stages|tools|ui)[\w.-]*\]|PhysicalAiAuto\w+|--[a-z][\w-]*|[a-z0-9]+(?:_[a-z0-9]+)+"
    # A link stays as it is: the first group matches it whole
    return re.sub(rf"(\[[^\]]+\]\([^)]+\))|(?<![\w./-])({code})(?![\w/])", lambda m: m[1] or f"`{m[2]}`", text)


def _default_cell(s: Setting) -> str:
    d = default(s)
    cell = "*None*" if d is None else f"`{toml_value(d)}`"
    if d is None and s.where and s.where not in ("layout", "guard"):
        cell = _markdown(s.where)
    on = REFERENCE.get((s.section, s.key))
    return cell if on is None or on == d else f"{cell}; *example* `{toml_value(on)}`"


def reference() -> str:
    """docs/pai-toml-settings-reference.md: every setting by section, then the billing guards in one table."""
    out, group = [_INTRO], ""
    for section, title in SECTIONS.items():
        found = [s for s in SETTINGS if s.section == section and s.where != "guard"]
        if not found:
            continue
        name = GROUPS[section.split(".")[0]]
        if name != group:
            out.append(f"## {name}\n")
            group = name
        out += [f"### `[{section}]`\n", f"{_markdown(title)}.\n", "| Setting | Type | Default | What it does |"]
        out.append("|---|---|---|---|")
        out += [f"| `{s.key}` | {TYPE_WORDS[s.type]} | {_default_cell(s)} | {_markdown(help_text(s))} |" for s in found]
        out.append("")
    out += [
        "## Billing guards of the GPU runs\n",
        "`guard_min` in the section of a stage is the time limit of one run in minutes: the instance stops itself when it",
        "is reached. A longer guard is a higher cost limit for a run that hangs. A direct EC2 run takes it at the next",
        "launch, Step Functions and AWS Batch at the next deploy ([limits.md](limits.md)).\n",
        "| Section | Default (minutes) | Range |",
        "|---|---|---|",
    ]
    for s in (s for s in SETTINGS if s.where == "guard"):
        low, high = bounds(s) or ("", "")
        out.append(f"| `[{s.section}]` | {default(s)} | {low} to {high} |")
    return "\n".join(out) + "\n"


def guard(stage: str, root: Path | None = None, environ=None) -> tuple:
    """(guard, completion wait, difference to the default) of a stage in minutes. ConfigError when pai.toml is wrong
    or a value is out of range."""
    st = _stages()
    try:
        g = st.guards(effective(root, environ))[stage]
    except st.InvalidInput as e:
        raise ConfigError(str(e)) from None
    return g, g + st.WAIT_MARGIN_MIN, g - st.default_guard(stage)


def main(argv: list) -> int:
    try:
        if argv == ["example"]:
            sys.stdout.write(render(REFERENCE))
            return 0
        if argv == ["reference"]:
            sys.stdout.write(reference())
            return 0
        if argv == ["write"]:  # both files; tests/test_config.py compares them
            (REPO / EXAMPLE).write_text(render(REFERENCE), encoding="utf-8")
            (REPO / "docs/pai-toml-settings-reference.md").write_text(reference(), encoding="utf-8")
            return 0
        if len(argv) == 3 and argv[0] == "line":
            print(line(argv[1], argv[2]))
            return 0
        if argv == ["context"]:
            print(json.dumps(effective(), indent=2, sort_keys=True))
            return 0
        if len(argv) == 2 and argv[0] == "value":  # a runtime setting for a launcher: its effective value or ""
            s = next((x for x in SETTINGS if x.ctx == argv[1]), None)
            if s is None or s.ctx not in RUNTIME_ONLY:
                print(f"{argv[1]}: not a runtime setting of stacks/config.py", file=sys.stderr)
                return 2
            v = effective().get(s.ctx, default(s))
            print("" if v is None else v)
            return 0
        if len(argv) == 2 and argv[0] == "guard":
            if argv[1] not in _stages().STAGES:
                print(f"{argv[1]}: not a GPU stage of stacks/sfn_runner/stages.py", file=sys.stderr)
                return 2
            print(*guard(argv[1]))
            return 0
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    print(
        "usage: config.py example | reference | write | line <context key> <value> | context | value <context key> | guard <stage>",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
