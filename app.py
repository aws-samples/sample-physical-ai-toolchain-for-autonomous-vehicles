#!/usr/bin/env python3
"""Physical AI Toolchain for Autonomous Vehicles on AWS: the CDK app of the 8 stages, each stack PhysicalAiAuto<Name>.

Do not change the stack names or the Project tags: the deployed stacks and the tag conditions in IAM match them
(docs/naming-conventions.md). Stacks find each other through the SSM contract, never an export. A stack with a large
standing cost needs its -c flag. The -c keys come from pai.toml, and stacks/config.py describes each. A -c on the
command line, or a key in cdk.json, wins over pai.toml (ADR-009).
"""

import os
import re
import sys

import aws_cdk as cdk

from stacks import config, context, cost_tags, layout, log_groups, network, pins, solution_adoption_metrics, storage
from stacks.alpamayo_stack import AlpamayoStack
from stacks.alpasim_stack import AlpaSimStack
from stacks.artifacts_stack import ArtifactsStack
from stacks.base_stack import BaseStack
from stacks.cost_tags import PROJECT_TAG
from stacks.datalake_stack import DataLakeStack
from stacks.desktop_stack import DIRECT_RUNNERS, DesktopStack, DesktopTrigger
from stacks.gpu_batch_stack import GpuBatchStack
from stacks.ingest_stack import IngestStack
from stacks.launch_template import launch_template_of
from stacks.network_stack import NetworkStack
from stacks.nurec_stack import NuRecStack
from stacks.query_stack import CATALOG_START, QueryStack
from stacks.sfn_runner import stages as gpu_stages
from stacks.transfer_stack import TransferStack

# pai.toml (or PAI_CONFIG) as context defaults. An unknown key or a wrong type stops the synth.
try:
    SETTINGS = config.context_defaults()
except config.ConfigError as e:
    sys.exit(str(e))
app = cdk.App(context=SETTINGS)

# Without an account and region, the VPC gets 2 AZs and the launchers can try only those for GPU capacity. With them,
# max_azs=6 applies.
ENV = cdk.Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
    region=os.environ.get("CDK_DEFAULT_REGION"),
)


# The rules of the -c values: stacks/context.py.
def ctx_bool(name: str, default: bool | None) -> bool | None:
    """A boolean -c, or default when it is missing or empty. Any other value stops the synth: a typo never gives the
    default."""
    return context.ctx_bool(app.node.try_get_context, name, default)


def flag(name: str) -> bool:
    """True if -c name=true turns on this off-by-default feature."""
    return ctx_bool(name, False)


def off(name: str) -> bool:
    """True if -c name=false turns off this on-by-default feature."""
    return not ctx_bool(name, True)


def ctx_list(name: str) -> list[str]:
    """-c name=a,b,c -> ["a", "b", "c"], without empty items."""
    return context.items(app.node.try_get_context(name))


# The retention of every log group (stacks/log_groups.py); auditLogRetentionDays is for the VPC flow logs. Keep the
# keys in pai.toml: a deploy without them sets the defaults again, and a shorter retention deletes older log events.
LOG_RETENTION_DAYS = {
    cls: context.ctx_log_days(app.node.try_get_context, key, default, log_groups.ALLOWED_RETENTION_DAYS)
    for cls, key, default in (
        ("default", "logRetentionDays", log_groups.DEFAULT_RETENTION_DAYS),
        ("security", "auditLogRetentionDays", log_groups.SECURITY_RETENTION_DAYS),
    )
}

# The billing guard of each GPU stage in minutes (defaults and ranges: stacks/sfn_runner/stages.py). The Orchestration
# and GpuBatch timeouts take it at a deploy, bin/run-gpu.sh at each launch. A longer guard raises the cost bound of a
# stuck run.
GUARDS = gpu_stages.guards(
    {gpu_stages.guard_key(s): app.node.try_get_context(gpu_stages.guard_key(s)) for s in gpu_stages.STAGES}
)


# ============================================================================
# The data lake region: Stages 1-4 and Layer A
# ============================================================================
def bucket_and_key(bucket_ctx: str, key_ctx: str, what: str) -> dict[str, str] | None:
    """A bucket in another region and its KMS key ARN (which gives the region), or None if both are missing.
    Put them in pai.toml, never in the tracked cdk.json: the key ARN holds the account ID."""
    got = storage.bucket_and_key(
        app.node.try_get_context(bucket_ctx), app.node.try_get_context(key_ctx), what, bucket_ctx, key_ctx
    )
    return {"bucket": got.bucket, "key_arn": got.key_arn, "region": got.region} if got else None


# The buckets that a deployment brings (stacks/storage.py BYO_KEYS), only in pai.toml [storage]: a deploy without them
# would make the bucket, so infra deploy stops them as -c. The app makes no resource or policy for such a bucket.
BYO = storage.byo(app.node.try_get_context)
if ENV.region and (_far := [w for w in ("datalake", "restricted") if w in BYO and BYO[w].region != ENV.region]):
    raise ValueError(
        f"{config.label(storage.BYO_KEYS[_far[0]][1])}: the key is in {BYO[_far[0]].region}, the data lake region is "
        f"{ENV.region}"
    )


# A contract flag and an explicit bucket are ambiguous: if the bucket won silently, the region check below would fail
# on the unused flag.
for _f, _b, _k in (
    ("lineageRuns", "runsBucket", "runsKeyArn"),
    ("hyperpodLake", "hyperpodLakeBucket", "hyperpodLakeKeyArn"),
):
    if flag(_f) and (app.node.try_get_context(_b) or app.node.try_get_context(_k)):
        raise ValueError(
            f"{config.line(_f, True)} (same-region SSM contract) and {config.label(_b)} / {config.label(_k)} "
            "(explicit bucket) are alternatives: set one, not both"
        )
CAPTION_TAGS = flag("captionTags")
if CAPTION_TAGS and flag("searchTags"):
    raise ValueError(
        "[stages.captions] tags = true (Cosmos Reason in the caption job) and "
        "[stages.search] tags = true (the Bedrock Lambda) both write <camera>.tags.json: "
        "turn one off"
    )
if CAPTION_TAGS and off("autoCaption"):
    raise ValueError("[stages.captions] tags = true needs the caption job: [stages.captions] enabled = true")
# A caption path (the Batch job or the HyperPod captions) stores text only after the guardrail, whose word lists the
# data-lake fill puts in this region. So the synth refuses lakeCacheFill=false while one is on
# (docs/design/cache-fill.md D2, D9).
AUTO_CAPTION = not off("autoCaption")
# The caption job's billing guard: the Batch job timeout, the machine's wait and the CEs' update timeout (at most 6 h)
CAPTION_TIMEOUT_HOURS = context.ctx_whole(app.node.try_get_context, "captionTimeoutHours", 1, 24, "hours")
# The split job's time limit, its billing guard
SPLIT_TIMEOUT_HOURS = context.ctx_whole(app.node.try_get_context, "splitTimeoutHours", 1, 24, "hours")
# The disk of one QC or split job in GiB, in the range of Fargate
INGEST_DISK_GIB = context.ctx_whole(app.node.try_get_context, "ingestDiskGib", 21, 200, "GiB")
# The vCPUs of each Fargate queue at once, a cap on the billing rate. A changed value makes a new compute environment
# (stacks/batch_compute.py).
INGEST_MAX_VCPUS = {
    "qc": context.ctx_whole(app.node.try_get_context, "qcMaxVcpus", 2, 256, "vCPUs"),
    "recordings": context.ctx_whole(app.node.try_get_context, "recordingsMaxVcpus", 8, 256, "vCPUs"),
    "datasetImport": context.ctx_whole(app.node.try_get_context, "datasetImportMaxVcpus", 4, 256, "vCPUs"),
}
CAPTION_WINDOWS = context.ctx_whole(app.node.try_get_context, "captionWindows", 0, 100000, "windows")
HYPERPOD_CAPTIONS = flag("hyperpod") and bool(
    flag("hyperpodLake") or bucket_and_key("hyperpodLakeBucket", "hyperpodLakeKeyArn", "PhysicalAiAutoHyperPod")
)
LAKE_FILL = context.lake_fill(AUTO_CAPTION, HYPERPOD_CAPTIONS, not off("lakeCacheFill"))


# Stages 1-3a: S3 -> EventBridge -> Fargate QC -> clip split. Standing cost: 1 NAT gateway (docs/cost-model.md).
replica = None
if flag("replicateClips"):
    replica = bucket_and_key("replicaBucket", "replicaKeyArn", "[storage.replica] enabled = true")
    if not replica:
        raise ValueError(
            "[storage.replica] enabled = true needs [storage.replica] bucket = <artifacts bucket> and "
            "key_arn = <its kms key arn> (`infra gpu-bucket-context --region <gpu region>` prints them)"
        )
    if not flag("anonymise"):
        raise ValueError(
            "[storage.replica] enabled = true needs [stages.anonymise] enabled = true: the rules copy only redacted "
            "clips, and without anonymisation every clip is unredacted"
        )
    replica["sources"] = ctx_list("replicaSources")
    if not replica["sources"] or [s for s in replica["sources"] if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", s)]:
        raise ValueError(
            '[storage.replica] enabled = true needs [storage.replica] sources = ["<source>", …] (the sources whose '
            "redacted clips replicate; lowercase letters, digits and -)"
        )


# Stage 2 anonymisation of faces and licence plates (docs/design/anonymisation.md). Off by default:
#   anonymise: a GPU Batch job (EgoBlur Gen2) between QC and split, which then reads only anonymised/. Keep the gate in
#   pai.toml: a deploy without it sends later uploads into clips/ unblurred, with no error.
#   rawReaders, more roles that read the restricted payloads: keep it in pai.toml, never in the tracked cdk.json. A
#   deploy without it removes their access.
#   rawRetentionDays has no default: the owner and the legal team set the period. The buckets are versioned, so S3
#   deletes the data only when the noncurrent rule ends (stacks/layout.py).
def sha256_ctx(name: str) -> str | None:
    """A model sha256 override, or None for the pin of stacks/pins.py (set it only when Meta's files differ)."""
    return context.sha256_override(app.node.try_get_context(name), name)


if app.node.try_get_context("anonymize") is not None:
    raise ValueError("-c anonymize: the gate is spelt anonymise ([stages.anonymise] enabled = true)")
anonymise = (
    {
        "face": sha256_ctx("anonymiseFaceSha256") or pins.ANON_MODEL_SHA256["face.jit"],
        "lp": sha256_ctx("anonymiseLpSha256") or pins.ANON_MODEL_SHA256["lp.jit"],
    }
    if flag("anonymise")
    else None
)
raw_readers = context.raw_readers(app.node.try_get_context("rawReaders"))

# Attach mode: vpcId and vpcPrivateSubnets only in pai.toml [network]. There is then no PhysicalAiAutoNetwork, and the
# network owner supplies the egress, the routes and DNS. Change the mode only before the first deploy, and add subnets
# only at the end of the list (docs/design/network-attach.md).
NETWORK = network.parse(
    app.node.try_get_context("vpcId"),
    app.node.try_get_context("vpcPrivateSubnets"),
    ENV.region,
)
NETWORKS: dict[str | None, NetworkStack] = {}  # region -> its PhysicalAiAutoNetwork (none in attach mode)

# 1 or 2 GPU regions; the first is the primary (the CLI's region by default). A second gets the stacks of gpu_side, with
# the same stack and SSM names. Add a region in the settings only: scripts make no infrastructure
# (docs/multi-region.md).
GPU_REGIONS = context.gpu_regions(app.node.try_get_context("gpuRegions"), ENV.region)
network.check_gpu_regions(NETWORK, GPU_REGIONS)
# The buckets use the account regional namespace (-an names): the synth stops in a region without it.
context.check_bucket_namespace((ENV.region, *GPU_REGIONS))
GPU_REGION_LIST = GPU_REGIONS if all(GPU_REGIONS) else None  # None = the CLI's region (not known at synth time)


def net_for(region: str | None) -> network.Attach | network.Shared:
    """The attached VPC, or the region's PhysicalAiAutoNetwork, made at first use with the same name in every region."""
    if NETWORK:
        return NETWORK
    if region not in NETWORKS:
        home = region == ENV.region
        NETWORKS[region] = NetworkStack(
            app,
            "PhysicalAiAutoNetwork" if home else f"PhysicalAiAutoNetwork-{region}",
            **({} if home else {"stack_name": "PhysicalAiAutoNetwork"}),
            env=ENV if home else cdk.Environment(account=ENV.account, region=region),
        )
    return NETWORKS[region].shared


DAYS = layout.lifecycle_days(app.node.try_get_context)
# A teardown with --keep-data keeps the data lake and the restricted bucket.
datalake = DataLakeStack(
    app,
    "PhysicalAiAutoDataLake",
    days=DAYS,
    anonymise=bool(anonymise),
    # The restricted bucket's read denies exempt only the ingest roles of these gates
    recordings=flag("recordings"),
    dataset_import=flag("datasetImport"),
    raw_readers=raw_readers,
    archive=not off("dataArchive"),
    metadata=not off("s3Metadata"),
    replica=replica,
    own=BYO.get("datalake"),
    own_restricted=BYO.get("restricted"),
    env=ENV,
)
LAKE = storage.Store("datalake", datalake)  # the other stacks import it through the SSM contract
storage_stacks: list[cdk.Stack] = [datalake]
# ingestTriggers=false (a pause) deploys the S3 event rules disabled: copied data starts no job.
TRIGGERS = not off("ingestTriggers")


def export_target(region: str | None, primary: bool) -> storage.ExportTarget:
    """The artifacts bucket of a GPU region for pai data ncore-export: the brought one, else PhysicalAiAutoArtifacts."""
    own = BYO.get("artifacts")
    if own and (own.region == region or (region is None and primary)):
        return storage.ExportTarget(own.region, own.bucket, own.key_arn)
    r = region or cdk.Aws.REGION
    return storage.ExportTarget(r, layout.bucket_name("artifacts", ENV.account or cdk.Aws.ACCOUNT_ID, r))


# The import job's HF token comes through the same-region SSM contract, so only when the primary GPU region is the
# data lake region. Otherwise `pai data import` refuses a Hub origin (docs/design/datasets.md D2).
HF_IMPORT = flag("datasetImport") and GPU_REGIONS[0] == ENV.region
# The same tag schema extension as the tags Lambda, the search runners and the search runtime
if CAPTION_TAGS:
    from stacks.search_stack import tag_extension

    CAPTION_TAG_EXTENSION = tag_extension(app.node.try_get_context("searchTagsExtension"))
else:
    CAPTION_TAG_EXTENSION = None
ingest = IngestStack(
    app,
    "PhysicalAiAutoIngest",
    lake=LAKE,
    auto_caption=AUTO_CAPTION,
    lake_fill=LAKE_FILL,
    anonymise=anonymise,
    recordings=flag("recordings"),
    dataset_import=flag("datasetImport"),
    hf_token=HF_IMPORT,
    secrets_key=not off("secretsKey"),
    network=net_for(ENV.region),
    triggers=TRIGGERS,
    export_targets=[export_target(r, i == 0) for i, r in enumerate(GPU_REGIONS)],
    caption_tags=CAPTION_TAG_EXTENSION,
    caption_timeout_hours=CAPTION_TIMEOUT_HOURS,
    split_timeout_hours=SPLIT_TIMEOUT_HOURS,
    disk_gib=INGEST_DISK_GIB,
    max_vcpus=INGEST_MAX_VCPUS,
    caption_windows=CAPTION_WINDOWS,
    env=ENV,
)
pipeline_stacks = [ingest]

# The data-lake side of pai cache fill, while a caption path runs. It reads PhysicalAiAutoIngest's pipeline/ingest/ at
# run time and, with the Batch captions, builds its caption image.
if LAKE_FILL:
    from stacks.lake_cache_fill_stack import LakeCacheFillStack

    lake_fill = LakeCacheFillStack(
        app, "PhysicalAiAutoLakeCacheFill", lake=LAKE, image=AUTO_CAPTION, secrets_key=not off("secretsKey"), env=ENV
    )
    lake_fill.add_dependency(datalake)  # reads /pai-auto/datalake/*
    pipeline_stacks.append(lake_fill)

# Glue and Athena over the catalogue: no gate, no standing cost. Athena returns no rows for a date before catalogStart.
_catalog_start = str(app.node.try_get_context("catalogStart") or CATALOG_START)
if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", _catalog_start):
    raise ValueError(f"[storage] catalog_start = {config.toml_value(_catalog_start)}: expected YYYY-MM-DD")
pipeline_stacks.append(QueryStack(app, "PhysicalAiAutoQuery", lake=LAKE, catalog_start=_catalog_start, env=ENV))

# Stage 4 search: Cosmos Embed1 and an S3 Vectors index, no standing cost. The embed job's billing guards: its Batch
# timeout and the minutes without progress after which it stops itself (ADR-010).
if flag("search"):
    from stacks.search_stack import SearchStack, tag_extension

    TAG_EXTENSION = tag_extension(app.node.try_get_context("searchTagsExtension"))
    EMBED_HOURS = context.ctx_whole(app.node.try_get_context, "searchEmbedTimeoutHours", 1, 168, "hours")
    EMBED_STALL_MIN = context.ctx_whole(app.node.try_get_context, "searchEmbedStallMinutes", 10, 720, "minutes")
    if EMBED_STALL_MIN >= EMBED_HOURS * 60:
        raise ValueError(
            f"[stages.search] embed_stall_minutes = {EMBED_STALL_MIN} must be less than embed_timeout_hours = "
            f"{EMBED_HOURS} ({EMBED_HOURS * 60} minutes)"
        )
    pipeline_stacks.append(
        SearchStack(
            app,
            "PhysicalAiAutoSearch",
            lake=LAKE,
            tag_enrichment=flag("searchTags"),
            tag_model=app.node.try_get_context("searchTagsModel") or None,
            network=net_for(ENV.region),
            triggers=TRIGGERS,
            index_versions=ctx_list("searchIndexVersions"),
            embed_timeout_hours=EMBED_HOURS,
            embed_stall_minutes=EMBED_STALL_MIN,
            tag_extension=TAG_EXTENSION,
            env=ENV,
        )
    )

# Layer A lineage: Neptune Serverless has a standing cost. The runner reads runs/*/run.json only with lineageRuns or
# runsBucket. It is off by default: else its deploy would make its dependency PhysicalAiAutoArtifacts in the data
# lake region.
lineage = None
if flag("lineage"):
    from stacks.lineage_stack import LineageStack

    lineage = LineageStack(
        app,
        "PhysicalAiAutoLineage",
        lake=LAKE,
        runs=bucket_and_key("runsBucket", "runsKeyArn", "PhysicalAiAutoLineage")
        or ("contract" if flag("lineageRuns") else None),
        network=net_for(ENV.region),
        env=ENV,
    )
    pipeline_stacks.append(lineage)


# ============================================================================
# The GPU region: the Stage 3 and 5-8 runners, Batch, HyperPod, Step Functions, the desktop, Ops and Tracking
# ============================================================================


def gpu_env(region: str | None) -> cdk.Environment:
    return ENV if region == ENV.region else cdk.Environment(account=ENV.account, region=region)


PRIMARY_ENV = gpu_env(GPU_REGIONS[0])

# AZ IDs where S3 Files makes no mount target (AZ names differ per account): use1-az3 fails with "Mount targets are not
# supported in the provided subnet's availability zone". If the ID lookup fails, give s3filesSkipAzs the AZ names.
S3FILES_UNSUPPORTED_AZ_IDS = {"us-east-1": ["use1-az3"]}


def _resolve_az_ids(region: str, ids: list[str]) -> list[str]:
    """AZ IDs -> the AZ names in this account (a read). Raises on failure."""
    import subprocess

    out = subprocess.run(
        [
            "aws",
            "ec2",
            "describe-availability-zones",
            "--region",
            region,
            "--zone-ids",
            *ids,
            "--query",
            "AvailabilityZones[].ZoneName",
            "--output",
            "text",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout
    return out.split()


def s3files_skip_azs(region: str | None) -> list[str]:
    override = app.node.try_get_context("s3filesSkipAzs")
    if override:
        # An entry of no GPU region stops the synth (stacks/context.py)
        names, ids = context.skip_az_entries(override, region, GPU_REGIONS)
        if ids:
            try:
                names += _resolve_az_ids(region, ids)
            except Exception as e:
                raise ValueError(
                    f"[tools.cache] skip_azs: cannot resolve the AZ IDs {', '.join(ids)} in {region} "
                    f"(aws ec2 describe-availability-zones failed: {e}). Pass the AZ names instead"
                ) from e
        return names
    ids = S3FILES_UNSUPPORTED_AZ_IDS.get(region or "", [])
    if not ids:
        return []
    try:
        return _resolve_az_ids(region, ids)
    except Exception:  # without the CLI or credentials, skip no AZ (the deploy shows the problem)
        return []


# dataLakeRead: the GPU roles and the desktop read the lake's clips/ through the same-region SSM contract.
DATA_LAKE_READ = flag("dataLakeRead")
# piiStrictReads: a compute read of the lake's clips needs pai-pii=redacted or none. Off by default, so a customer's own
# data reads out of the box (docs/organisation-rollout.md).
flag("piiStrictReads")  # a value other than true / false stops the synth here
# The shared cache is writable by default: the runtimes fill it. With cacheReadOnly only PhysicalAiAutoCacheFill fills
# it (docs/runbooks/cache-read-only-switch.md).
CACHE_WRITABLE = not ctx_bool("cacheReadOnly", False)
# The secrets' customer-managed key, or aws/secretsmanager. A switch re-encrypts the stored values and has a deploy
# order that bin/deploy.sh checks (docs/runbooks/kms-caches-and-secrets-key.md).
SECRETS_KEY = not off("secretsKey")

# These flags read the same-region SSM contract: the primary GPU region must be the data lake region.
if GPU_REGIONS[0] != ENV.region:
    for _f, _what, _instead in (
        (
            "dataLakeRead",
            "the GPU roles read the data lake through the same-region SSM contract",
            "[storage.replica] enabled = true / [stages.lineage] runs_bucket",
        ),
        (
            "lineageRuns",
            "PhysicalAiAutoLineage reads /pai-auto/artifacts/* in its own region",
            "[storage.replica] enabled = true / [stages.lineage] runs_bucket",
        ),
        (
            "hyperpodLake",
            "PhysicalAiAutoHyperPod reads /pai-auto/datalake/* in its own region",
            "[stages.hyperpod] lake_bucket and lake_key_arn",
        ),
    ):
        if flag(_f):
            raise ValueError(
                f"{config.line(_f, True)} needs the first [global] gpu_regions entry to be the data lake region "
                f"({ENV.region}): {_what}. Use {_instead} instead"
            )

# The catalogue, where the runners of every GPU region write run records. A second region cannot read this region's
# SSM contract, so each PhysicalAiAutoBase gets the bucket in code/scripts/catalog.env. A None key ARN: the roles use
# DataLakeKey by its alias (stacks/base_stack.py).
CATALOG = (
    (BYO["datalake"].bucket, BYO["datalake"].region, BYO["datalake"].key_arn)
    if "datalake" in BYO
    else (
        layout.bucket_name("datalake", ENV.account or cdk.Aws.ACCOUNT_ID, ENV.region or cdk.Aws.REGION),
        ENV.region or cdk.Aws.REGION,
        None,
    )
)


def gpu_side(region: str | None, primary: bool) -> dict:
    """The GPU stacks of one region. A second region adds -<region> to each stack ID and keeps the stack name."""
    env = gpu_env(region)

    def mk(cls, name: str, **kw):
        if primary:
            return cls(app, name, **kw)
        return cls(app, f"{name}-{region}", stack_name=name, **kw)

    lake_read = DATA_LAKE_READ and primary  # the data lake is in the primary region only
    # A teardown with --keep-data keeps the artifacts bucket.
    own = BYO.get("artifacts")
    art_stack = mk(
        ArtifactsStack,
        "PhysicalAiAutoArtifacts",
        days=DAYS,
        metadata=not off("s3Metadata"),
        lake=datalake if env.region == ENV.region else None,
        own=own if own and (own.region == env.region or (env.region is None and primary)) else None,
        env=env,
    )
    art = storage.Store("artifacts", art_stack)
    net = net_for(env.region)  # check_gpu_regions allows attach mode in one region only
    base = mk(
        BaseStack,
        "PhysicalAiAutoBase",
        enable_cache=not off("s3files"),
        cache_skip_azs=s3files_skip_azs(env.region),
        lake=LAKE if lake_read else None,
        cache_writable=CACHE_WRITABLE,
        gpu_regions=GPU_REGION_LIST,
        network=net,
        artifacts=art,
        catalog=CATALOG,
        secrets_key=SECRETS_KEY,
        env=env,
    )
    runner_kw = dict(instance_role=base.gpu_instance_role, instance_sg=base.gpu_sg, env=env)
    gpu_common = dict(artifacts=art, **runner_kw)
    side: dict = {"base": base, "artifacts": art_stack, "store": art}
    # Stage 6 NuRec
    side["nurec"] = mk(NuRecStack, "PhysicalAiAutoNuRec", network=net, **gpu_common)
    # Stage 8 AlpaSim, with its own role so that only AlpaSim can push to the alpasim-base image cache
    side["alpasim"] = mk(
        AlpaSimStack,
        "PhysicalAiAutoAlpaSim",
        ngc_secret=base.ngc_secret,
        **{**gpu_common, "instance_role": base.alpasim_instance_role},
    )
    # Stage 5 Cosmos Transfer 2.5
    side["transfer"] = mk(TransferStack, "PhysicalAiAutoTransfer", **gpu_common)
    # Stage 7 Alpamayo, with its own role (HF trust-remote-code; it writes only runs/alpamayo*/*)
    side["alpamayo"] = mk(
        AlpamayoStack,
        "PhysicalAiAutoAlpamayo",
        network=net,
        **{**gpu_common, "instance_role": base.alpamayo_instance_role},
    )
    # The Batch variants of Stages 5, 6 and 8 (Spot first, On-Demand fallback). No idle cost.
    side["gpu_batch"] = mk(
        GpuBatchStack,
        "PhysicalAiAutoGpuBatch",
        network=net,
        artifacts=art,
        ngc_secret=base.ngc_secret,
        hf_secret=base.hf_secret,
        instance_sg=base.gpu_sg,
        lake=LAKE if lake_read else None,
        cache_writable=CACHE_WRITABLE,
        catalog=CATALOG,
        guards=GUARDS,
        **({"transfer_types": tt} if (tt := ctx_list("transferBatchTypes")) else {}),
        env=env,
    )

    # The shared cache fill (CodeBuild, billed for build time only)
    extra = []
    if flag("cacheFill"):
        from stacks.cache_fill_stack import CacheFillStack

        cache_fill = mk(CacheFillStack, "PhysicalAiAutoCacheFill", artifacts=art, secrets_key=SECRETS_KEY, env=env)
        cache_fill.add_dependency(base)  # reads /pai-auto/base/*
        extra.append(cache_fill)

    # The launch template name ("lt" in stages.py) -> its stack, for the EC2 backend and the desktop's launches. Each
    # flagged runner has no idle cost.
    flagged: dict[str, cdk.Stack] = {}
    # Stage 3 Cosmos Curator: GpuInstanceRole, plus only the pull from the Curator image cache
    if flag("curate"):
        from stacks.curate_stack import CurateStack

        flagged["curate"] = mk(CurateStack, "PhysicalAiAutoCurate", ngc_secret=base.ngc_secret, **gpu_common)
    # Stage 3 lidar auto-labelling (CenterPoint V3 / OpenPCDet).
    # The weights are not bundled (a non-commercial licence from NuScenes), so the stack needs an explicit flag:
    #   cdk deploy PhysicalAiAutoAutolabel -c autolabel=true -> launch autolabel
    if flag("autolabel"):
        from stacks.autolabel_stack import AutolabelStack

        flagged["autolabel"] = mk(AutolabelStack, "PhysicalAiAutoAutolabel", network=net, **gpu_common)
    # Overlay videos of the auto-labels. Its own role writes only runs/stage=annotation/
    if flag("annotationRender"):
        from stacks.annotation_stack import AnnotationStack

        flagged["annotation"] = mk(
            AnnotationStack,
            "PhysicalAiAutoAnnotation",
            artifacts=art,
            hf_secret=base.hf_secret,
            instance_sg=base.gpu_sg,
            catalog=CATALOG,
            env=env,
        )
    # Stage 3 auto-label training, a CenterPoint V3 fine-tune. Its own role writes only runs/stage=autolabel-train/*.
    # The operator supplies the initial weights (not bundled).
    if flag("autolabelTrain"):
        from stacks.autolabel_train_stack import AutolabelTrainStack

        flagged["autolabel-train"] = mk(
            AutolabelTrainStack,
            "PhysicalAiAutoAutolabelTrain",
            network=net,
            artifacts=art,
            hf_secret=base.hf_secret,
            instance_sg=base.gpu_sg,
            cache_fs_id=base.cache_fs_id,
            cache_writable=CACHE_WRITABLE,
            catalog=CATALOG,
            env=env,
        )
    # Stage 5 multiview: one run uses an 8-GPU instance, so the stack needs its flag. GpuInstanceRole, no added rights
    if flag("transferMultiview"):
        from stacks.transfer_multiview_stack import TransferMultiviewStack

        flagged["transfer-mv"] = mk(TransferMultiviewStack, "PhysicalAiAutoTransferMultiview", **runner_kw)
    # Cosmos 3 prediction and WSM control. Its own role writes only runs/stage=cosmos3/* (docs/design/cosmos3.md)
    if flag("cosmos3"):
        from stacks.cosmos3_stack import Cosmos3Stack

        flagged["cosmos3"] = mk(
            Cosmos3Stack,
            "PhysicalAiAutoCosmos3",
            artifacts=art,
            hf_secret=base.hf_secret,
            instance_sg=base.gpu_sg,
            cache_fs_id=base.cache_fs_id,
            catalog=CATALOG,
            env=env,
        )
    # Alpamayo 1 export to TensorRT Edge-LLM ONNX. Its own role writes only runs/stage=alpamayo-export/*, and the cache
    # is read-only (docs/design/alpamayo-export.md)
    if flag("alpamayoExport"):
        from stacks.alpamayo_export_stack import AlpamayoExportStack

        flagged["alpamayo-export"] = mk(
            AlpamayoExportStack,
            "PhysicalAiAutoAlpamayoExport",
            artifacts=art,
            hf_secret=base.hf_secret,
            instance_sg=base.gpu_sg,
            cache_fs_id=base.cache_fs_id,
            catalog=CATALOG,
            env=env,
        )
    # The rollout judge, an advisory Verifier of AlpaSim rollouts. Its own role reads only its source runs, writes only
    # runs/stage=rollout-judge/*, reads the cache only and has no secret (docs/design/flywheel-ops.md D14)
    if flag("rolloutJudge"):
        from stacks.rollout_judge_stack import RolloutJudgeStack

        flagged["rollout-judge"] = mk(
            RolloutJudgeStack,
            "PhysicalAiAutoRolloutJudge",
            artifacts=art,
            instance_sg=base.gpu_sg,
            cache_fs_id=base.cache_fs_id,
            catalog=CATALOG,
            env=env,
        )
    side["flagged_runners"] = flagged
    side["stacks"] = [
        art_stack,
        base,
        side["nurec"],
        side["alpamayo"],
        side["alpasim"],
        side["transfer"],
        side["gpu_batch"],
        *extra,
        *flagged.values(),
    ]
    return side


primary = gpu_side(GPU_REGIONS[0], primary=True)
if HF_IMPORT:
    ingest.add_dependency(primary["base"])  # reads /pai-auto/base/hf-secret-arn
base, nurec, alpasim, transfer, gpu_batch = (primary[k] for k in ("base", "nurec", "alpasim", "transfer", "gpu_batch"))
ART = primary["store"]  # of the primary GPU region
if lineage and lineage.runs_from_contract:
    lineage.add_dependency(primary["artifacts"])  # reads /pai-auto/artifacts/*

# Stage 4 search runtime (Bedrock AgentCore Runtime), billed per second of a session. Run cache fill --models
# cosmos_embed1_448p before its deploy. Keep searchRuntimeSubnet in pai.toml: a deploy without it moves the runtime.
# With the primary GPU region apart from the data lake, searchModelBucket and searchModelKeyArn go in pai.toml too: once
# the runtime is deployed, infra deploy adds its gate, so every deploy, synth and diff needs them
# (docs/search-tools.md).
if flag("searchRuntime"):
    if not flag("search"):
        raise ValueError(
            "[stages.search-runtime] enabled = true needs [stages.search] enabled = true (PhysicalAiAutoSearch: the "
            "index it searches)"
        )
    _subnet = app.node.try_get_context("searchRuntimeSubnet")
    if _subnet in (None, ""):
        _subnet = 0
    if isinstance(_subnet, bool) or not (isinstance(_subnet, int) or (isinstance(_subnet, str) and _subnet.isdigit())):
        raise ValueError(
            f"[stages.search-runtime] subnet = {config.toml_value(_subnet)}: expected the index of an ingest private "
            "subnet (0, 1, …)"
        )
    _model = bucket_and_key("searchModelBucket", "searchModelKeyArn", "PhysicalAiAutoSearchRuntime")
    if _model is None and GPU_REGIONS[0] != ENV.region:
        raise ValueError(
            f"[stages.search-runtime] enabled = true: the artifacts bucket (model cache) is in {GPU_REGIONS[0]}, not "
            f"{ENV.region}: set [stages.search-runtime] model_bucket = <artifacts bucket> and model_key_arn = <its kms "
            f"key arn> in pai.toml (`infra gpu-bucket-context --region {GPU_REGIONS[0]}` prints them)"
        )
    from stacks.search_runtime_stack import SearchRuntimeStack

    search_runtime = SearchRuntimeStack(
        app,
        "PhysicalAiAutoSearchRuntime",
        subnet_index=int(_subnet),
        lake=LAKE,
        model=_model,
        artifacts=ART,
        network=net_for(ENV.region),
        tag_extension=TAG_EXTENSION,
        env=ENV,
    )
    # reads /pai-auto/search/*
    search_runtime.add_dependency(next(s for s in pipeline_stacks if s.stack_name == "PhysicalAiAutoSearch"))
    pipeline_stacks.append(search_runtime)

# The desktop's permission to start the runners (desktopTrigger). The flagged runners and Step Functions: below.
# RunInstances is allowed only for these 3 launch templates and the allowlist of instance types. PassRole is allowed
# only to pass a runner role to EC2.
# A deployed desktop stack that reads these as exports still imports them, so always export them, whatever the flags
# (export_value gives the same name as an automatic reference).
runners = {"nurec": nurec, "alpasim": alpasim, "transfer": transfer}
for s in runners.values():
    s.export_value(launch_template_of(s).launch_template_id)
for v in (base.gpu_instance_role.role_arn, base.alpasim_instance_role.role_arn):
    base.export_value(v)
desktop_trigger = None
if flag("desktopTrigger"):
    desktop_trigger = DesktopTrigger(
        runners=list(runners),
        **(
            {"instance_types": ctx_list("desktopTriggerTypes"), "types_overridden": True}
            if app.node.try_get_context("desktopTriggerTypes")
            else {}
        ),
    )

component_stacks = [
    *primary["stacks"],
    # The GPU desktop: no public IP (SSM port forwarding), primary GPU region only
    (
        desktop := DesktopStack(
            app,
            "PhysicalAiAutoDesktop",
            artifacts=ART,
            ngc_secret=base.ngc_secret,
            hf_secret=base.hf_secret,
            instance_sg=base.gpu_sg,
            cache_fs_id=base.cache_fs_id,
            runs_fs_id=base.runs_fs_id,
            cache_writable=CACHE_WRITABLE,
            trigger=desktop_trigger,
            catalog=CATALOG,
            volume_init_rate=(int(_vir) if (_vir := app.node.try_get_context("desktopVolumeInitRate")) else None),
            env=PRIMARY_ENV,
        )
    ),
]
for _region in GPU_REGIONS[1:]:
    component_stacks += gpu_side(_region, primary=False)["stacks"]

# Read-only desktop access to the lake's clips/ and, with search, to its results (the FiftyOne plugin).
if DATA_LAKE_READ:
    _lake = LAKE.ref(desktop)
    desktop.allow_lake_clips(_lake)
    if flag("search"):
        desktop.allow_search_results(_lake)

# Claude Code on the desktop uses Bedrock: InvokeModel only on the listed model and inference profile ARNs.
if flag("desktopBedrock"):
    desktop.allow_bedrock(ctx_list("desktopBedrockModels"))

# The desktop reads the SSM contract of the runners: without exports, CDK cannot infer the order.
if desktop_trigger:
    for s in runners.values():
        desktop.add_dependency(s)

flagged_runners: dict[str, cdk.Stack] = primary["flagged_runners"]


# HyperPod (SLURM) for the Stage 3b captions and alpagym. A cluster of the p4d / p5 class starts at once, so the stack
# needs its flag: always destroy it after use. AlpaGym's NuRec renderer needs RT cores and 2+ GPUs, and the default
# worker follows this (scripts/hyperpod/sbatch_alpagym.sh).
HYPERPOD_RT_WORKER = re.compile(r"ml\.(g5|g6|g6e|g7e)\.(12|24|48)xlarge")
if flag("orchestrationHyperPod"):
    _hp_worker = app.node.try_get_context("hyperpodWorker")
    if _hp_worker and not HYPERPOD_RT_WORKER.fullmatch(str(_hp_worker)):
        raise ValueError(
            f"[stages.hyperpod] worker = {config.toml_value(_hp_worker)} with [stages.orchestration] hyperpod = true: "
            "AlpaGym needs an RT-core worker with 2+ GPUs (e.g. ml.g6e.12xlarge); ml.p4d / ml.p5 cannot run the "
            "AlpaSim renderer"
        )
# The HyperPod captions read the data lake only with hyperpodLake or an explicit bucket, as lineageRuns.
if flag("hyperpod"):
    from stacks.hyperpod_stack import HyperPodStack

    hyperpod = HyperPodStack(
        app,
        "PhysicalAiAutoHyperPod",
        artifacts=ART,
        worker_instance_type=(
            app.node.try_get_context("hyperpodWorker")
            or ("ml.g6e.12xlarge" if flag("orchestrationHyperPod") else "ml.p4d.24xlarge")
        ),
        # alpagym pulls the NGC image of AlpaSim
        ngc_secret=base.ngc_secret if flag("orchestrationHyperPod") else None,
        hf_secret=base.hf_secret,
        data_lake=bucket_and_key("hyperpodLakeBucket", "hyperpodLakeKeyArn", "PhysicalAiAutoHyperPod")
        or (LAKE if flag("hyperpodLake") else None),  # reads /pai-auto/datalake/* and deploys after it
        catalog=CATALOG,  # the status records of its runs
        env=PRIMARY_ENV,
    )
    component_stacks.append(hyperpod)

# Ops: the dashboard, alerts, budget and cost anomaly detection. No references to other stacks, almost no standing cost.
if not off("ops"):
    import math

    from stacks.ops_stack import OpsStack

    def ctx_float(name: str, default: float | None) -> float | None:
        v = app.node.try_get_context(name)
        if v in (None, ""):
            return default
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{config.label(name)} = {config.toml_value(v)}: expected a number (USD)")
        if not math.isfinite(f) or f <= 0:
            raise ValueError(f"{config.label(name)} = {config.toml_value(v)}: must be > 0")
        return f

    cost_tags_run = app.node.try_get_context("costTagsRun")
    if cost_tags_run not in (None, "") and not re.fullmatch(r"[A-Za-z0-9-]{1,32}", str(cost_tags_run)):
        raise ValueError(f"[ops] cost_tags_run = {config.toml_value(cost_tags_run)}: expected [A-Za-z0-9-]{{1,32}}")
    cost_tags_run = str(cost_tags_run) if cost_tags_run not in (None, "") else None
    budget_scope = app.node.try_get_context("budgetScope") or "account"
    if budget_scope not in ("account", "project"):
        raise ValueError(f"[ops] budget_scope = {config.toml_value(budget_scope)}: expected account or project")
    common_ops = dict(
        project_tags=[PROJECT_TAG],
        alert_email=app.node.try_get_context("alertEmail") or None,
        collector=not off("opsCollector"),
    )
    component_stacks.append(
        ops := OpsStack(
            app,
            "PhysicalAiAutoOps",
            **common_ops,
            budget_usd=ctx_float("budget", None),
            budget_scope=budget_scope,
            anomaly=not off("costAnomaly"),
            anomaly_threshold_usd=ctx_float("anomalyThreshold", 50.0),
            activate_cost_tags=flag("activateCostTags"),
            cost_tags_run=cost_tags_run,
            env=PRIMARY_ENV,
        )
    )
    # EventBridge and the collector work per region. The budget, anomaly detection and cost tags are per account, so
    # they are in the primary region only.
    for _region in GPU_REGIONS[1:]:
        component_stacks.append(
            OpsStack(
                app, f"PhysicalAiAutoOps-{_region}", stack_name="PhysicalAiAutoOps", **common_ops, env=gpu_env(_region)
            )
        )

# Experiment tracking, the MLflow App of SageMaker AI. Until a bill confirms AWS's statement of no added charge, infra
# deploy asks for --allow-standing-cost. A deploy without trackingResults turns the metrics off again, and the results
# in the App stay (docs/deploy-and-run.md).
if flag("trackingResults") and not flag("tracking"):
    raise ValueError("[tools.tracking] results = true needs [tools.tracking] enabled = true (PhysicalAiAutoTracking)")
if flag("tracking"):
    from stacks.tracking_stack import TrackingStack

    tracking = TrackingStack(
        app, "PhysicalAiAutoTracking", results=flag("trackingResults"), artifacts=ART, env=PRIMARY_ENV
    )
    component_stacks.append(tracking)

# The scenario preview, one Fargate esmini job each. No standing cost but the ECR storage of its image
# (docs/scenario-builder.md).
if flag("scenario"):
    from stacks.scenario_stack import ScenarioStack

    component_stacks.append(
        ScenarioStack(
            app,
            "PhysicalAiAutoScenario",
            artifacts=ART,  # reads /pai-auto/artifacts/* and deploys after it
            catalog=CATALOG,  # the status records of its runs
            network=net_for(PRIMARY_ENV.region),
            env=PRIMARY_ENV,
        )
    )

# Step Functions, the run layer of every GPU stage. No standing cost. flywheelSchedule starts the Outer loop on a
# schedule: a standing cost while it is on, since each run bills its GPU launches, so infra deploy asks for
# --allow-standing-cost (docs/orchestration.md).
if flag("flywheelSchedule") and not flag("orchestration"):
    raise ValueError(
        "[tools.flywheel] schedule = true needs [stages.orchestration] enabled = true (PhysicalAiAutoOrchestration)"
    )
if flag("orchestration"):
    from stacks.orchestration_stack import (
        DEFAULT_EC2_STAGES,
        DEFAULT_MAX_RUNNING,
        DEFAULT_OUTER_CRON,
        DEFAULT_OUTER_MAX_LAUNCHES,
        OrchestrationStack,
    )

    mr = app.node.try_get_context("orchestrationMaxRunning")
    if mr not in (None, "") and not (str(mr).isdigit() and 1 <= int(mr) <= 32):
        raise ValueError(f"[stages.orchestration] max_running = {config.toml_value(mr)}: expected 1-32")
    outer = None
    if flag("flywheelSchedule"):
        cron = str(app.node.try_get_context("flywheelScheduleCron") or DEFAULT_OUTER_CRON)
        if not re.fullmatch(r"cron\([0-9A-Za-z*?/,#L -]{9,120}\)|rate\([1-9][0-9]{0,3} (minute|hour|day)s?\)", cron):
            raise ValueError(
                f"[tools.flywheel] schedule_cron = {config.toml_value(cron)}: expected an EventBridge Scheduler "
                "cron(...) or rate(...) expression"
            )
        most = app.node.try_get_context("flywheelScheduleMaxLaunches")
        most = DEFAULT_OUTER_MAX_LAUNCHES if most in (None, "") else most
        if not (str(most).isdigit() and 1 <= int(most) <= gpu_stages.LIBRARY_MAX_LAUNCHES):
            raise ValueError(
                f"[tools.flywheel] schedule_max_launches = {config.toml_value(most)}: expected "
                f"1-{gpu_stages.LIBRARY_MAX_LAUNCHES}"
            )
        outer = {"cron": cron, "max_launches": int(most)}
    # A flagged runner's LT exists only with its flag. One LT can serve several stages (cosmos3*).
    ec2_stages = DEFAULT_EC2_STAGES + [
        st
        for c in flagged_runners
        for st, spec in gpu_stages.STAGES.items()
        if spec["lt"] == c and "ec2" in spec["backends"] and st not in DEFAULT_EC2_STAGES
    ]
    orchestration = OrchestrationStack(
        app,
        "PhysicalAiAutoOrchestration",
        artifacts=ART,
        catalog=CATALOG,
        network=net_for(PRIMARY_ENV.region),
        ec2_stages=ec2_stages,
        hyperpod=flag("orchestrationHyperPod"),
        data_lake_read=DATA_LAKE_READ,
        alerts=not off("ops"),
        guards=GUARDS,
        max_running=int(mr) if mr not in (None, "") else DEFAULT_MAX_RUNNING,
        outer=outer,
        env=PRIMARY_ENV,
    )
    # reads their SSM contract keys
    for dep in [gpu_batch, base, *runners.values(), *flagged_runners.values()] + ([ops] if not off("ops") else []):
        orchestration.add_dependency(dep)
    component_stacks.append(orchestration)

# The desktop also starts the flagged runners of DIRECT_RUNNERS and the state machines (StartExecution and reads only).
# It builds the state machine ARNs from their names, so it needs no order with PhysicalAiAutoOrchestration.
if desktop_trigger:
    for component, stack in flagged_runners.items():
        # Any other runner (transfer-mv, cosmos3, alpamayo-export) starts only through its state machine, which limits
        # concurrent instances and cleans up
        if component not in DIRECT_RUNNERS:
            continue
        desktop.allow_trigger_runner(component)
        desktop.add_dependency(stack)
    if flag("orchestration"):
        from aws_cdk import aws_stepfunctions as sfn

        desktop.allow_state_machines(
            sorted(
                c.state_machine_name
                for c in orchestration.node.find_all()
                if isinstance(c, sfn.CfnStateMachine) and isinstance(c.state_machine_name, str)
            )
        )

# The launchers (bin/lib/cost-tags.sh) read the same tags from the SSM contract and add Stage and RunId.
cost_tags.apply(app)

# The Solution Adoption ID in each stack's description (README.md)
solution_adoption_metrics.apply(app, context.solution_adoption_metrics(app.node.try_get_context, os.environ))

log_groups.apply(app, LOG_RETENTION_DAYS)

# cdk-nag, a check that a deploy does not need. It needs cdk-nag from requirements-dev.txt (stacks/nag.py).
if flag("nag"):
    from stacks.nag import apply_nag

    apply_nag(app, [*NETWORKS.values(), *storage_stacks, *pipeline_stacks, *component_stacks])

app.synth()
