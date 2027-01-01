"""BaseStack: the GPU side (S3, KMS, the NGC and HF secrets, the IAM roles, the S3 Files cache, the preflight Lambda).
The VPC is PhysicalAiAutoNetwork's or an attached one, imported through the SSM contract (stacks/network.py)."""

import atexit
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from aws_cdk import (
    CfnOutput,
    CfnResource,
    Duration,
    Stack,
    RemovalPolicy,
    aws_ec2 as ec2,
    aws_s3 as s3,
    aws_s3_deployment as s3d,
    aws_iam as iam,
    aws_kms as kms,
    aws_secretsmanager as sm,
    aws_ecr as ecr,
    aws_lambda as _lambda,
    aws_logs as logs,
)
from constructs import Construct

from stacks import build_info, cost_tags, layout, pins, ssm_contract
from stacks.buckets import grant_list_versions, lake_clips_read
from stacks.datalake_stack import DATALAKE_KEY_ALIAS
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.storage import Store
from stacks.launch_template import instance_role
from stacks.log_groups import handler_log_group

# Only the CDK BucketDeployment writes code/: the GPU runtime runs third-party code, so it must not write the scripts
# that later instances run. No delete, so versioning keeps the earlier versions.
GPU_READ_PREFIXES = ["code/scripts/*", "code/config/*", "datasets/*", "clips/*", "runs/*", "ncore/*"]


def run_write_prefix(stage: str) -> str:
    """runs/stage=<stage>/*: the run folders of one stage (stacks/layout.py)."""
    return layout.TEMPLATES["run"].key.partition("dt=")[0].format(stage=stage) + "*"


# A runner writes only the run folders of its stage (with its logs): runs/* holds the outputs of the other stages.
# Each list holds the write targets of the runner's aws s3 cp and sync calls.
RUNS_WRITE_PREFIXES: dict[str, list[str]] = {
    "transfer": [run_write_prefix("transfer")],  # with the TransferStack boot logs
    "nurec": [run_write_prefix("nurec")],  # run_nurec.sh and nurec_novel_views.sh
    "nurec-render": [run_write_prefix("nurec-render")],
    # One folder family per bench (bin/launch-alpamayo.sh). The 2 Super cost bench and SFT share alpamayo2super.
    "alpamayo": [
        run_write_prefix(s) for s in ("alpamayo1", "alpamayo15", "alpamayo2super", "alpamayo2edge", "alpamayo2edgesft")
    ],
    "curate": [run_write_prefix("curate")],
    "autolabel": [run_write_prefix("autolabel")],
    "annotation": [run_write_prefix("annotation")],
    "autolabel-train": [run_write_prefix("autolabel-train")],
    "alpasim": [run_write_prefix("alpasim")],
    "alpagym": [run_write_prefix("alpagym")],
    "nurec-serve": [run_write_prefix("nurec-serve")],
    "alpasim-env": [run_write_prefix("alpasim-env")],
    "cosmos3": [run_write_prefix("cosmos3")],
    "alpamayo-export": [run_write_prefix("alpamayo-export")],
    "rollout-judge": [run_write_prefix("rollout-judge")],
}


def runs_write_prefixes(*stages: str) -> list[str]:
    return [p for s in stages for p in RUNS_WRITE_PREFIXES[s]]


def run_read_prefixes(*stages: str) -> list[str]:
    """The narrow runs/ read of a role: runs/stage=<stage>/* of these stages."""
    return [run_write_prefix(s) for s in stages]


def prefix_stage(prefix: str) -> str:
    """runs/stage=<stage>/* -> <stage>."""
    return prefix.split("/")[1].rpartition("=")[2]


def status_stages(*stages: str) -> list[str]:
    """The status-record stages of these RUNS_WRITE_PREFIXES keys."""
    return [prefix_stage(p) for p in runs_write_prefixes(*stages)]


# The reuse index (scripts/resume.py) is outside the run folders. A role gets only its own stage's part.
REUSE_STAGES = ("nurec",)


def reuse_prefix(stage: str) -> str:
    """state/reuse/stage=<stage>/*."""
    return layout.TEMPLATES["reuse"].key.partition("name=")[0].format(stage=stage) + "*"


def status_prefix(stage: str) -> str:
    """catalog/status/stage=<stage>/."""
    return layout.TEMPLATES["status"].key.partition("dt=")[0].format(stage=stage)


# A runner role reads and writes the status records of its own stages only, and never the register catalog/runs/
# (scripts/run_catalog.py). The proof that the previous attempt stopped needs a read with no resource-level scope.
STOPPED_PROOF = {"ec2": "ec2:DescribeInstances", "batch": "batch:DescribeJobs"}


def grant_status_records(
    stack: Stack, role: iam.IGrantable, stages: list[str], catalog: tuple, proof: str | None = None
) -> None:
    """Read and write the status records of these stages, with the catalogue's key through S3 of its Region only.
    catalog: (bucket, Region, key ARN or None). With None the grant names DataLakeKey by its alias: a GPU Region cannot
    read the SSM contract of the home Region. proof: a STOPPED_PROOF key."""
    bucket, region, key_arn = catalog
    p = role.grant_principal
    p.add_to_principal_policy(
        iam.PolicyStatement(
            sid="CatalogStatus",
            actions=["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"],
            resources=[f"arn:{stack.partition}:s3:::{bucket}/{status_prefix(s)}*" for s in stages],
        )
    )
    cond: dict = {"StringEquals": {"kms:ViaService": f"s3.{region}.amazonaws.com"}}
    if key_arn is None:
        cond["ForAnyValue:StringEquals"] = {"kms:ResourceAliases": DATALAKE_KEY_ALIAS}
    p.add_to_principal_policy(
        iam.PolicyStatement(
            sid="CatalogStatusKey",
            actions=["kms:Decrypt", "kms:GenerateDataKey"],
            conditions=cond,
            resources=[key_arn or stack.format_arn(service="kms", region=region, resource="key", resource_name="*")],
        )
    )
    if proof:
        p.add_to_principal_policy(
            iam.PolicyStatement(sid="StoppedProof", actions=[STOPPED_PROOF[proof]], resources=["*"])
        )


# The separation is per role, not per stage: runners that share a role can write each other's prefixes. A role per
# stage needs a change to the PassRole of the desktop and of Step Functions, which name GpuInstanceRole. Alpamayo (HF
# trust-remote-code) has its own role, as no launcher passes it with PassRole. Batch has one role per job definition.
GPU_INSTANCE_WRITE_STAGES = ("transfer", "nurec", "nurec-render", "curate", "autolabel")
ALPAMAYO_INSTANCE_WRITE_STAGES = ("alpamayo",)
# AlpaSimInstanceRole (the same LT): AlpaSim, AlpaGym, the NuRec render service and the environment API
ALPASIM_INSTANCE_WRITE_STAGES = ("alpasim", "alpagym", "nurec-serve", "alpasim-env")
TRANSFER_JOB_WRITE_STAGES = ("transfer",)
NUREC_JOB_WRITE_STAGES = ("nurec",)
ALPASIM_JOB_WRITE_STAGES = ("alpasim",)
# Only AutolabelTrainInstanceRole writes runs/stage=autolabel-train/, so run_autolabel.sh reads the checkpoints there
# like datasets/ (pinned sha256).
AUTOLABEL_TRAIN_WRITE_STAGES = ("autolabel-train",)
# Only Cosmos3InstanceRole writes runs/stage=cosmos3/, so pai launch transfer-mv reads the WSM control videos there like
# datasets/.
COSMOS3_WRITE_STAGES = ("cosmos3",)
# Only AlpamayoExportInstanceRole writes runs/stage=alpamayo-export/ (the exported ONNX).
ALPAMAYO_EXPORT_WRITE_STAGES = ("alpamayo-export",)
# Only RolloutJudgeInstanceRole writes runs/stage=rollout-judge/: a later judge run reuses its outcomes by key.
ROLLOUT_JUDGE_WRITE_STAGES = ("rollout-judge",)


# The ECR image caches use the AWS managed key aws/ecr: a customer key has a standing cost. ECR sets the encryption
# only when it makes a repository, so another encryption needs another name, and CloudFormation then deletes the old
# repository with its images.
# run_alpasim.sh pulls it, and pushes after a successful build.
ALPASIM_IMAGE_REPO = "pai-auto/cache/alpasim-base"
# A world-model renderer's run adds this patch after the patches that always apply (scripts/alpasim_patches.sh).
ALPASIM_WORLD_MODEL_PATCH = "alpasim-0fceec9e-video-model-cameras.patch"
# A HARMONIZER=1 run adds this patch the same way.
ALPASIM_HARMONIZER_PATCH = "alpasim-0fceec9e-harmonizer.patch"


def alpasim_patch_tag(commit: str, extra: tuple[str, ...] = ()) -> str:
    """ALPASIM_PATCH_TAG of scripts/alpasim_patches.sh: -patch-<12 hex of the sha256 of the patches that always apply,
    then extra> at pins.ALPASIM_PATCH_BASE, else empty."""
    if commit != pins.ALPASIM_PATCH_BASE:
        return ""
    patches = Path(__file__).resolve().parent.parent / "scripts/patches"
    data = b"".join((patches / name).read_bytes() for name in (*pins.ALPASIM_PATCHES, *extra))
    return "-patch-" + hashlib.sha256(data).hexdigest()[:12]


def alpasim_world_model_tag() -> str:
    """The alpasim-base tag of a world-model renderer's run. No cache fill builds it, so it is not in
    alpasim_pinned_tags: the first run pushes it, and with -c cacheReadOnly each run builds it."""
    commit = pins.cache_manifest()["alpasim_images"]["run_alpasim"]
    return commit[:12] + "-nodcgm" + alpasim_patch_tag(commit, (ALPASIM_WORLD_MODEL_PATCH,))


def alpasim_harmonizer_tag() -> str:
    """The alpasim-base tag of a HARMONIZER=1 run, built and pushed like alpasim_world_model_tag."""
    commit = pins.cache_manifest()["alpasim_images"]["run_alpasim"]
    return commit[:12] + "-nodcgm" + alpasim_patch_tag(commit, (ALPASIM_HARMONIZER_PATCH,))


def alpasim_pinned_tags() -> list[str]:
    """The alpasim-base tags that the runners pull by default (pins/cache.json).
    run_alpasim.sh, desktop_setup.sh and cache_fill.sh add -nodcgm to a build without DCGM. run_alpagym.sh does not:
    it stops on a commit with DCGM."""
    images = pins.cache_manifest()["alpasim_images"]
    return [
        images["run_alpasim"][:12] + "-nodcgm" + alpasim_patch_tag(images["run_alpasim"]),
        images["run_alpagym"][:12] + alpasim_patch_tag(images["run_alpagym"]),
    ]


# The BuildKit layer cache: a separate repository with mutable tags, as each build overwrites the cache tag.
ALPASIM_BUILDCACHE_REPO = "pai-auto/cache/alpasim-buildcache"


ECR_PULL_ACTIONS = [
    "ecr:DescribeRepositories",
    "ecr:DescribeImages",
    "ecr:BatchCheckLayerAvailability",
    "ecr:BatchGetImage",
    "ecr:GetDownloadUrlForLayer",
]
ECR_PUSH_ACTIONS = ["ecr:InitiateLayerUpload", "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage"]


def grant_alpasim_image_cache(stack: Stack, role: iam.IGrantable, push: bool = True, layer_cache: bool = True) -> None:
    """Pull and existence check on the alpasim-base cache. push=True adds the push to it and to the build cache.
    layer_cache=True adds a pull of the BuildKit layer cache, with no write-back."""
    repos = (ALPASIM_IMAGE_REPO, ALPASIM_BUILDCACHE_REPO) if push or layer_cache else (ALPASIM_IMAGE_REPO,)
    repo_arns = [stack.format_arn(service="ecr", resource="repository", resource_name=r) for r in repos]
    role.grant_principal.add_to_principal_policy(
        iam.PolicyStatement(actions=["ecr:GetAuthorizationToken"], resources=["*"])
    )  # no resource-level scope
    role.grant_principal.add_to_principal_policy(
        iam.PolicyStatement(actions=ECR_PULL_ACTIONS + (ECR_PUSH_ACTIONS if push else []), resources=repo_arns)
    )


# Only the CodeBuild of pai cache fill --fill curator pushes. run_curate.sh only pulls.
CURATOR_IMAGE_REPO = "pai-auto/cache/cosmos-curate"


def curator_pinned_tags() -> list[str]:
    """The tags that run_curate.sh pulls (pins/cache.json), by the rule of scripts/curator_dockerfile.py cache_tag."""
    images = pins.cache_manifest()["curator_images"]
    return [
        f"{e['ref']}-{e['commit'][:12]}-cuda-{e['base_digest'].split(':', 1)[1][:12]}"
        for k, e in images.items()
        if not k.startswith("_")
    ]


def curator_image_statements(stack: Stack, push: bool) -> list[iam.PolicyStatement]:
    """Pull of the Curator image cache, and push with push=True (the fill role only)."""
    return [
        iam.PolicyStatement(actions=["ecr:GetAuthorizationToken"], resources=["*"]),  # no resource-level scope
        iam.PolicyStatement(
            actions=ECR_PULL_ACTIONS + (ECR_PUSH_ACTIONS if push else []),
            resources=[stack.format_arn(service="ecr", resource="repository", resource_name=CURATOR_IMAGE_REPO)],
        ),
    ]


# The NuRec images, built from NuRec's source (Apache-2.0) at the pinned commit by the CodeBuild of `pai cache fill
# --fill nurec`, on NuRec's own run base (the NVIDIA Ubuntu base image, nvidia/base/ubuntu; THIRD_PARTY_LICENSES.md).
# Only the fill role pushes. No repository policy and no replication: the images stay in this Region's private ECR.
NUREC_RUN_REPO = "pai-auto/cache/nurec-run"
NUREC_TOOLS_REPO = "pai-auto/cache/nurec-tools"
NUREC_REPOS = (NUREC_RUN_REPO, NUREC_TOOLS_REPO)


def nurec_pinned_tag() -> str:
    """The tag of both NuRec images: 12 hex of the pinned NuRec commit (pins/cache.json, scripts/nurec_images.sh)."""
    return pins.cache_manifest()["nurec_images"]["commit"][:12]


def nurec_image_uri(stack: Stack, repo: str) -> str:
    """The NuRec image of this account and Region, at the pinned tag."""
    return f"{stack.account}.dkr.ecr.{stack.region}.{stack.url_suffix}/{repo}:{nurec_pinned_tag()}"


def nurec_image_statements(stack: Stack, push: bool = False, repos: tuple = NUREC_REPOS) -> list[iam.PolicyStatement]:
    """Pull of the NuRec images, and push with push=True (the fill role only)."""
    return [
        iam.PolicyStatement(actions=["ecr:GetAuthorizationToken"], resources=["*"]),  # no resource-level scope
        iam.PolicyStatement(
            actions=ECR_PULL_ACTIONS + (ECR_PUSH_ACTIONS if push else []),
            resources=[stack.format_arn(service="ecr", resource="repository", resource_name=r) for r in repos],
        ),
    ]


def grant_nurec_images_pull(stack: Stack, role: iam.IGrantable, repos: tuple = NUREC_REPOS) -> None:
    for st in nurec_image_statements(stack, repos=repos):
        role.grant_principal.add_to_principal_policy(st)


# The prefix of the S3 Files shared cache (scripts/cache.sh mounts it).
CACHE_PREFIX = "cache/"
# Fill markers (<key>@<rev>): only the CodeBuild of PhysicalAiAutoCacheFill writes them.
CACHE_FILL_MARKER_PREFIX = "cache-fill/markers/"


def s3files_arn(stack: Stack, fs_id: str) -> str:
    return stack.format_arn(service="s3files", resource="file-system", resource_name=fs_id)


# /pai-auto/base/cache-mode, which scripts/cache.sh reads. read-only (-c cacheReadOnly=true): only the CodeBuild of
# PhysicalAiAutoCacheFill writes cache/ and alpasim-base.
CACHE_MODE_READ_ONLY = "read-only"
CACHE_MODE_WRITABLE = "writable"  # the default: the runtimes fill the cache


def grant_cache_client(
    stack: Stack, bucket: s3.IBucket, role: iam.IGrantable, fs_id: str = "*", writable: bool = False
) -> None:
    """Mount the S3 Files cache (fs_id) and read cache/ directly.
    writable=False (-c cacheReadOnly) is ClientMount only, and lists the fill markers: cache.sh then reads only the
    models with one. writable=True adds write and root access, as the runners run as root."""
    actions = ["s3files:ClientMount"] + (["s3files:ClientWrite", "s3files:ClientRootAccess"] if writable else [])
    role.grant_principal.add_to_principal_policy(
        iam.PolicyStatement(
            sid="S3FilesCacheClient",  # one statement per file system, even with the runs/ ClientMount's action
            actions=actions,
            resources=[s3files_arn(stack, fs_id)],
        )
    )
    # The client reads 1 MiB or more directly from S3 (the bucket grant adds the KMS decrypt).
    bucket.grant_read(role, CACHE_PREFIX + "*")
    if not writable:
        # The names only: cache.sh does not read the markers' content.
        role.grant_principal.add_to_principal_policy(
            iam.PolicyStatement(
                sid="ListCacheFillMarkers",
                actions=["s3:ListBucket"],
                resources=[bucket.bucket_arn],
                conditions={"StringLike": {"s3:prefix": [CACHE_FILL_MARKER_PREFIX + "*"]}},
            )
        )


# The desktop browses runs/ through S3 Files, read only.
RUNS_PREFIX = "runs/"


def grant_runs_reader(stack: Stack, bucket: s3.IBucket, role: iam.IGrantable, fs_id: str) -> None:
    """Mount the runs/ file system read only (ClientMount only)."""
    role.grant_principal.add_to_principal_policy(
        iam.PolicyStatement(
            sid="S3FilesRunsReader", actions=["s3files:ClientMount"], resources=[s3files_arn(stack, fs_id)]
        )
    )
    bucket.grant_read(role, RUNS_PREFIX + "*")  # reads of 1 MiB or more go directly to S3


# The AlpaSim custom drivers (--driver-plugin). Only the operator puts them: no role has Put or Delete. Only the AlpaSim
# EC2 runtime, the desktop and the Step Functions Lambda read them (Batch rejects plugins), so they are not in
# GPU_READ_PREFIXES.
ALPASIM_MODELS_PREFIX = "models/alpasim/"


def grant_alpasim_models_read(bucket: s3.IBucket, role: iam.IGrantable) -> None:
    bucket.grant_read(role, ALPASIM_MODELS_PREFIX + "*")


# The imported map.xodr files only (SCENE_MAP), for the roles that run AlpaSim or AlpaGym. maps/ is not in
# GPU_READ_PREFIXES (docs/design/datasets.md D11).
SCENE_MAPS_READ = layout.TEMPLATES["map_xodr"].key.format(source="*", drive_id="*", run_id="*")


def grant_scene_maps_read(bucket: s3.IBucket, role: iam.IGrantable) -> None:
    bucket.grant_read(role, SCENE_MAPS_READ)


def grant_gpu_runtime_access(bucket: s3.IBucket, role: iam.IGrantable, write_stages: tuple[str, ...]) -> None:
    """GPU_READ_PREFIXES, put (no delete) on the run folders of write_stages, and read and put on their reuse index."""
    for p in GPU_READ_PREFIXES:
        bucket.grant_read(role, p)
    for p in runs_write_prefixes(*write_stages):
        bucket.grant_put(role, p)
    grant_list_versions(bucket, role, runs_write_prefixes(*write_stages))  # the end-of-run tags
    for s in (s for s in write_stages if s in REUSE_STAGES):
        bucket.grant_read(role, reuse_prefix(s))
        bucket.grant_put(role, reuse_prefix(s))


# -c dataLakeRead=true: the GPU runtime reads clips/ of the data lake in its own Region, with no pai data sync-clips.
# Read only, KMS decrypt only through S3.
DATA_LAKE_READ_PREFIX = "clips/"


def grant_data_lake_clips_read(stack: Stack, role: iam.IGrantable, lake: tuple[str, str]) -> None:
    bucket_name, key_arn = lake
    bucket_arn = f"arn:{stack.partition}:s3:::{bucket_name}"
    p = role.grant_principal
    p.add_to_principal_policy(lake_clips_read(stack, bucket_arn))  # tag-conditioned with -c anonymise / piiStrictReads
    p.add_to_principal_policy(
        iam.PolicyStatement(
            actions=["s3:ListBucket"],
            resources=[bucket_arn],
            conditions={"StringLike": {"s3:prefix": [f"{DATA_LAKE_READ_PREFIX}*"]}},
        )
    )
    p.add_to_principal_policy(
        iam.PolicyStatement(
            actions=["kms:Decrypt"],
            resources=[key_arn],
            conditions={"StringEquals": {"kms:ViaService": f"s3.{stack.region}.amazonaws.com"}},
        )
    )


# The preflight Lambda uses the runners' own subnets and GpuSg, not a copy, so it tests their network path. No standing
# cost, so no -c gate (docs/design/network-attach.md D9, P14).
REPO_ROOT = Path(__file__).resolve().parent.parent
# The ENI actions of a VPC Lambda (preflight_check scopes them)
PREFLIGHT_CHECK_ENI_WRITES = [
    "ec2:CreateNetworkInterface",
    "ec2:DeleteNetworkInterface",
    "ec2:AssignPrivateIpAddresses",
    "ec2:UnassignPrivateIpAddresses",
]
PREFLIGHT_CHECK_ENI_READS = ["ec2:DescribeNetworkInterfaces", "ec2:DescribeSubnets"]
PREFLIGHT_CHECK_ENI_ACTIONS = PREFLIGHT_CHECK_ENI_WRITES + PREFLIGHT_CHECK_ENI_READS


def grant_secrets_read(stack: Stack, role: iam.IGrantable, *arns: str, key: bool) -> None:
    """Read these secrets. key=True (SecretsKey) adds kms:Decrypt through Secrets Manager for them only.
    No key ARN, so a reader stack takes no export of the key and -c secretsKey=false changes no export. Do not use
    grant_read here: it names the key ARN."""
    p = role.grant_principal
    p.add_to_principal_policy(
        iam.PolicyStatement(
            actions=["secretsmanager:GetSecretValue", "secretsmanager:DescribeSecret"], resources=list(arns)
        )
    )
    if key:
        p.add_to_principal_policy(secrets_key_decrypt(stack, *arns))


def aws_managed_key(secret: sm.Secret) -> None:
    """-c secretsKey=false: name aws/secretsmanager, as dropping KmsKeyId need not move a secret off SecretsKey.
    The changed KmsKeyId re-encrypts the value before the deploy deletes SecretsKey."""
    secret.node.default_child.kms_key_id = "alias/aws/secretsmanager"


def secrets_key_decrypt(stack: Stack, *arns: str) -> iam.PolicyStatement:
    """kms:Decrypt of SecretsKey through Secrets Manager of this Region, for these secrets only."""
    return iam.PolicyStatement(
        actions=["kms:Decrypt"],
        resources=[stack.format_arn(service="kms", resource="key", resource_name="*")],
        conditions={
            "StringEquals": {
                "kms:ViaService": f"secretsmanager.{stack.region}.amazonaws.com",
                "kms:EncryptionContext:SecretARN": list(arns),
            }
        },
    )


def catalog_env(bucket: str, region: str) -> str:
    """code/scripts/catalog.env: where the runners of every GPU Region write their run records (the home Region's
    data lake)."""
    return (
        "# Generated file (stacks/base_stack.py). Do not edit it: a deploy overwrites it.\n"
        f"PAI_CATALOG_BUCKET='{bucket}'\nPAI_CATALOG_REGION='{region}'\n"
    )


def not_gated_repos() -> list[str]:
    """The model repos of pins/cache.json with "gated": false (no licence acceptance)."""
    models = pins.cache_manifest()["models"]
    return sorted(m["repo_id"] for k, m in models.items() if not k.startswith("_") and m.get("gated") is False)


# The files next to scripts/: pins.GENERATED (pins.HF_GATED first), layout.py and stages.py. stacks/pins.py uses()
# reads these two names in this file: keep them. build_info.py makes the files, as a stage start's plan compares the
# deployed digest without CDK.
generated_scripts = build_info.generated_scripts


def preflight_check_code() -> str:
    """The Lambda code folder, made at synth time: handler.py, the runners' own hf_access.py and hf_gated.json (one
    copy of the code), and not_gated.json. Deleted after the synth (CDK copies it to cdk.out)."""
    d = Path(tempfile.mkdtemp(prefix="pai-preflight-check-"))
    atexit.register(shutil.rmtree, d, True)
    shutil.copyfile(REPO_ROOT / "containers/preflight_check/handler.py", d / "handler.py")
    shutil.copyfile(REPO_ROOT / "scripts/hf_access.py", d / "hf_access.py")
    (d / "hf_gated.json").write_text(generated_scripts()["hf_gated.json"], encoding="utf-8")
    (d / "not_gated.json").write_text(json.dumps(not_gated_repos()) + "\n", encoding="utf-8")
    return str(d)


def _checkov_skip(construct, check_id: str, reason: str) -> None:
    """A Checkov skip with its reason in the resource's Metadata, for a check that fails by design (the snapshot hook
    and the ASH scan read it)."""
    res = construct if isinstance(construct, CfnResource) else construct.node.default_child
    skips = (res.get_metadata("checkov") or {}).get("skip", [])
    res.add_metadata("checkov", {"skip": [*skips, {"id": check_id, "comment": reason}]})


# Why CloudWatch Logs' own encryption at rest is enough for the log groups of the base stack (Checkov CKV_AWS_158)
_LOGS_KEY = "a customer key would add a key with a standing cost or widen SecretsKey, which protects only the secrets"
# Why a reserved concurrency is left out (Checkov CKV_AWS_115)
_NO_RESERVED = (
    "a reserved concurrency takes from the account's unreserved pool and can fail the deploy in an account "
    "with a low Lambda limit"
)


def preflight_check(
    stack: Stack, vpc: ec2.IVpc, sg: ec2.ISecurityGroup, hf_secret: sm.ISecret, ngc_secret: sm.ISecret
) -> _lambda.Function:
    """The role reads only HfToken and NgcApiKey (DescribeSecret's version count shows a CDK initial value). The
    function writes nothing: its result is its return value."""
    role = iam.Role(stack, "PreflightCheckRole", assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"))
    log_group = logs.LogGroup(stack, "PreflightCheckLogs")
    _checkov_skip(
        log_group,
        "CKV_AWS_158",
        f"CloudWatch Logs encrypts the group at rest; it holds one line per check and no secret value; {_LOGS_KEY}",
    )
    log_group.grant_write(role)
    # DeleteNetworkInterface stays on "*": on network-interface/* only, CreateFunction refuses the role. The function
    # code cannot call any of these: lambda:SourceFunctionArn is set only on its calls (the Deny below).
    interfaces = stack.format_arn(service="ec2", resource="network-interface", resource_name="*")
    role.add_to_policy(
        iam.PolicyStatement(
            sid="LambdaVpcCreateInterface",
            actions=PREFLIGHT_CHECK_ENI_WRITES[:1],
            resources=[
                interfaces,
                stack.format_arn(service="ec2", resource="security-group", resource_name=sg.security_group_id),
                *(
                    stack.format_arn(service="ec2", resource="subnet", resource_name=sn.subnet_id)
                    for sn in vpc.private_subnets
                ),
            ],
        )
    )
    delete = "ec2:DeleteNetworkInterface"
    role.add_to_policy(
        iam.PolicyStatement(
            sid="LambdaVpcInterfaces",
            actions=[a for a in PREFLIGHT_CHECK_ENI_WRITES[1:] if a != delete],
            resources=[interfaces],
        )
    )
    role.add_to_policy(iam.PolicyStatement(sid="LambdaVpcDeleteInterface", actions=[delete], resources=["*"]))
    _checkov_skip(
        role.node.find_child("DefaultPolicy"),
        "CKV_AWS_111",
        'ec2:DeleteNetworkInterface is on "*": Lambda creates a VPC function only with it there, and the function '
        "code is denied it (lambda:SourceFunctionArn)",
    )
    role.add_to_policy(
        iam.PolicyStatement(  # no resource-level permissions
            sid="LambdaVpcReads", actions=PREFLIGHT_CHECK_ENI_READS, resources=["*"]
        )
    )
    role.add_to_policy(
        iam.PolicyStatement(
            sid="DenyEc2FromFunctionCode",
            effect=iam.Effect.DENY,
            actions=PREFLIGHT_CHECK_ENI_ACTIONS + ["ec2:DetachNetworkInterface"],
            resources=["*"],
            conditions={"Null": {"lambda:SourceFunctionArn": "false"}},
        )
    )
    grant_secrets_read(
        stack, role, hf_secret.secret_arn, ngc_secret.secret_arn, key=hf_secret.encryption_key is not None
    )
    fn = _lambda.Function(
        stack,
        "PreflightCheck",
        description="Physical AI `preflight` check: network path and Hugging Face token from the GPU subnets",
        runtime=_lambda.Runtime.PYTHON_3_13,
        architecture=_lambda.Architecture.ARM_64,
        handler="handler.handler",
        code=_lambda.Code.from_asset(preflight_check_code(), exclude=["**/__pycache__", "*.pyc"]),
        role=role,
        log_group=log_group,
        vpc=vpc,
        vpc_subnets=ec2.SubnetSelection(subnets=vpc.private_subnets),
        security_groups=[sg],
        timeout=Duration.seconds(60),
        memory_size=256,
        # NGC_REPOSITORY: the pull that the NGC key check tries. Not a NuRec image: those are built from source.
        environment={
            "HF_SECRET_ARN": hf_secret.secret_arn,
            "NGC_SECRET_ARN": ngc_secret.secret_arn,
            "NGC_REPOSITORY": pins.HARMONIZER_IMAGE.split("/", 1)[1].split(":", 1)[0],
        },
    )
    _checkov_skip(fn, "CKV_AWS_115", f"Only the operator invokes it (pai preflight); {_NO_RESERVED}")
    _checkov_skip(
        fn,
        "CKV_AWS_116",
        "Invoked synchronously only (aws lambda invoke in bin/lib/net_check.sh; no event "
        "source, function URL or resource policy); a dead-letter queue applies to asynchronous invocations "
        "only",
    )
    _checkov_skip(
        fn,
        "CKV_AWS_173",
        "The environment holds the ARNs of the two secrets and an image repository name, "
        "no secret value; Lambda encrypts it at rest with an AWS managed key",
    )
    CfnOutput(stack, "PreflightCheckFunctionName", value=fn.function_name)
    return fn


class BaseStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        enable_cache: bool = True,
        cache_skip_azs: list[str] | None = None,
        lake: Store | None = None,
        cache_writable: bool = True,
        gpu_regions: list[str] | None = None,
        network: Attach | Shared,
        artifacts: Store,
        catalog: tuple,
        secrets_key: bool = True,
        **kw,
    ) -> None:
        """catalog: (bucket, Region, key ARN or None) of the home Region's data lake. lake: the data lake whose clips/
        the GPU roles read (-c dataLakeRead), or None. gpu_regions: None is this Region only. secrets_key: False uses
        aws/secretsmanager."""
        super().__init__(scope, cid, **kw)

        # No inbound: access through SSM only. In attach mode the network owner provides egress, the S3 route and DNS,
        # and preflight checks them.
        # @secure_recommendation: private subnets only, no public ingress
        self.vpc = network_vpc(self, network)

        # The scripts come from S3, as inline SSM commands have problems with quotes and drop long commands.
        self.bucket = artifacts.bucket(self)
        key = self.bucket.encryption_key

        # ------------------------------------------------------------------
        # Script upload. A deploy resets code/config/alpamayo_job.env to the default: to run another job, overwrite it.
        # ------------------------------------------------------------------
        # layout.py and stages.py go next to the scripts that load them by path. catalog.env is not in the digest.
        # The two BucketDeployments share one handler Lambda, so they share one log group.
        deploy_logs = handler_log_group(self)
        _checkov_skip(
            deploy_logs,
            "CKV_AWS_158",
            "CloudWatch Logs encrypts the group at rest; it holds the lines of "
            f"CDK's handler Lambdas (the object keys of the asset copy) and no secret value; {_LOGS_KEY}",
        )
        generated = generated_scripts()
        scripts = s3d.BucketDeployment(
            self,
            "Scripts",
            sources=[
                s3d.Source.asset("scripts", exclude=list(build_info.SCRIPTS_EXCLUDE)),
                build_info.source(
                    "lineage/_build.json",
                    scripts_sha256=build_info.scripts_sha256(REPO_ROOT / "scripts", generated),
                    pins_sha256=pins.source_sha256(),
                ),
                *(s3d.Source.data(key, text) for key, text in generated.items()),
                s3d.Source.data("catalog.env", catalog_env(*catalog[:2])),
            ],
            memory_limit=1024,  # the default 128 MiB makes the sync of many small KMS objects take minutes
            destination_bucket=self.bucket,
            destination_key_prefix="code/scripts/",
            log_group=deploy_logs,
        )
        # CDK's asset-copy handler, one for both BucketDeployments. Its ID holds a uuid, so find it through its role.
        copier = scripts.handler_role.node.scope
        _checkov_skip(
            copier, "CKV_AWS_115", f"CDK's asset-copy handler, which only CloudFormation invokes; {_NO_RESERVED}"
        )
        _checkov_skip(
            copier,
            "CKV_AWS_116",
            "CloudFormation invokes this custom resource handler asynchronously; a "
            "failure shows as the stack event (the handler's FAILED response or the custom resource timeout), "
            "so a dead-letter queue would only keep the event and its presigned response URL",
        )
        _checkov_skip(
            copier,
            "CKV_AWS_117",
            "It copies from the CDK assets bucket to the artifacts bucket through the S3 "
            "API and reaches nothing in the VPC; in a VPC it would need network interfaces and an S3 path",
        )
        _checkov_skip(
            copier,
            "CKV_AWS_173",
            "Its only environment variable is the path of the CA bundle "
            "(AWS_CA_BUNDLE), no secret value; Lambda encrypts it at rest with an AWS managed key",
        )
        s3d.BucketDeployment(
            self,
            "DefaultJobConfig",
            sources=[s3d.Source.data("alpamayo_job.env", 'SCRIPT=alpamayo15_bench.sh\nARGS="run01"\n')],
            memory_limit=1024,
            destination_bucket=self.bucket,
            destination_key_prefix="code/config/",
            log_group=deploy_logs,
        )

        # ------------------------------------------------------------------
        # SecretsKey. Its key policy is the CDK default: the account delegates to IAM. A destroy deletes it: a retained
        # key would bill and protect nothing. Its 30 days of pending deletion match the recovery window of the secrets.
        # To switch it on, the readers deploy with this stack: bin/deploy.sh checks the order
        # (docs/runbooks/kms-caches-and-secrets-key.md).
        # ------------------------------------------------------------------
        self.secrets_key = (
            kms.Key(
                self,
                "SecretsKey",
                enable_key_rotation=True,
                removal_policy=RemovalPolicy.DESTROY,
                pending_window=Duration.days(30),
                description="pai-auto secrets: NGC API key and HF token (PhysicalAiAutoBase SecretsKey)",
            )
            if secrets_key
            else None
        )

        # ------------------------------------------------------------------
        # NGC API key. The user data gives it to docker login --password-stdin, so it is not in a chat, a log or ps.
        # Set the value after the deploy (docs/deploy-and-run.md).
        # ------------------------------------------------------------------
        self.ngc_secret = sm.Secret(
            self,
            "NgcApiKey",
            description="NGC API key for nvcr.io (set the real value after deploy)",
            encryption_key=self.secrets_key,
        )
        # CDK makes the name and the initial value, so a deploy in the deletion grace period has no name clash. Only the
        # roles that get gated content can read it: the SSM reads of ReadOnlyAccess do not reach it.
        self.hf_secret = sm.Secret(
            self,
            "HfToken",
            description="Hugging Face token of the designated pipeline account (set with `secrets set hf`)",
            encryption_key=self.secrets_key,
        )
        if not secrets_key:
            for s in (self.ngc_secret, self.hf_secret):
                aws_managed_key(s)

        # ------------------------------------------------------------------
        # The GPU instance role
        # ------------------------------------------------------------------
        self.gpu_instance_role = instance_role(self, "GpuInstanceRole")
        grant_gpu_runtime_access(self.bucket, self.gpu_instance_role, GPU_INSTANCE_WRITE_STAGES)
        grant_status_records(self, self.gpu_instance_role, status_stages(*GPU_INSTANCE_WRITE_STAGES), catalog, "ec2")

        # The count rule must not delete the tags that the runners pull, else a deleted tag can be pushed again: a rule
        # of higher priority keeps each. A destroy deletes the cache with its content.
        kept = {tag: f"keep the pinned {tag}" for tag in alpasim_pinned_tags()}
        world_model = alpasim_world_model_tag()
        kept.setdefault(world_model, f"keep the world-model {world_model}")
        harmonizer = alpasim_harmonizer_tag()
        kept.setdefault(harmonizer, f"keep the harmonizer {harmonizer}")
        ecr.Repository(
            self,
            "AlpaSimImageCache",
            repository_name=ALPASIM_IMAGE_REPO,
            encryption=ecr.RepositoryEncryption.KMS,  # the AWS managed key aws/ecr
            image_tag_mutability=ecr.TagMutability.IMMUTABLE,
            image_scan_on_push=True,
            lifecycle_rules=[
                *(
                    ecr.LifecycleRule(
                        rule_priority=i + 1,
                        tag_status=ecr.TagStatus.TAGGED,
                        tag_pattern_list=[tag],
                        max_image_count=1,
                        description=description,
                    )
                    for i, (tag, description) in enumerate(kept.items())
                ),
                ecr.LifecycleRule(rule_priority=len(kept) + 1, max_image_count=5),
            ],
            removal_policy=RemovalPolicy.DESTROY,
            empty_on_delete=True,
        )
        grant_secrets_read(
            self, self.gpu_instance_role, self.ngc_secret.secret_arn, self.hf_secret.secret_arn, key=secrets_key
        )

        ssm_contract.grant_namespace_read(self, self.gpu_instance_role)

        # Alpamayo runs HF trust-remote-code, so its role cannot write the Transfer or NuRec outputs. No NGC, cache or
        # data lake.
        self.alpamayo_instance_role = instance_role(self, "AlpamayoInstanceRole")
        grant_gpu_runtime_access(self.bucket, self.alpamayo_instance_role, ALPAMAYO_INSTANCE_WRITE_STAGES)
        grant_status_records(
            self, self.alpamayo_instance_role, status_stages(*ALPAMAYO_INSTANCE_WRITE_STAGES), catalog, "ec2"
        )
        # the gated PhysicalAI-AV (bench training data)
        grant_secrets_read(self, self.alpamayo_instance_role, self.hf_secret.secret_arn, key=secrets_key)
        ssm_contract.grant_namespace_read(self, self.alpamayo_instance_role)
        # alpamayo_bench.sh selects the script from its instance's AlpamayoVersion tag. No resource-level scope.
        self.alpamayo_instance_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ec2:DescribeTags"],
                resources=["*"],
            )
        )

        # No other GPU role gets the alpasim-base cache.
        self.alpasim_instance_role = instance_role(self, "AlpaSimInstanceRole")
        grant_gpu_runtime_access(self.bucket, self.alpasim_instance_role, ALPASIM_INSTANCE_WRITE_STAGES)
        grant_status_records(
            self, self.alpasim_instance_role, status_stages(*ALPASIM_INSTANCE_WRITE_STAGES), catalog, "ec2"
        )
        grant_alpasim_models_read(self.bucket, self.alpasim_instance_role)
        grant_scene_maps_read(self.bucket, self.alpasim_instance_role)
        grant_secrets_read(
            self, self.alpasim_instance_role, self.ngc_secret.secret_arn, self.hf_secret.secret_arn, key=secrets_key
        )
        ssm_contract.grant_namespace_read(self, self.alpasim_instance_role)
        build_cache = ecr.Repository(
            self,
            "AlpaSimBuildCache",
            repository_name=ALPASIM_BUILDCACHE_REPO,
            encryption=ecr.RepositoryEncryption.KMS,
            image_tag_mutability=ecr.TagMutability.MUTABLE,
            image_scan_on_push=True,
            lifecycle_rules=[ecr.LifecycleRule(tag_status=ecr.TagStatus.UNTAGGED, max_image_age=Duration.days(7))],
            removal_policy=RemovalPolicy.DESTROY,
            empty_on_delete=True,
        )
        _checkov_skip(
            build_cache,
            "CKV_AWS_51",
            "BuildKit layer cache: every AlpaSim image build writes its cache tag again",
        )
        # With -c cacheReadOnly=true only the CodeBuild of PhysicalAiAutoCacheFill pushes.
        grant_alpasim_image_cache(self, self.alpasim_instance_role, push=cache_writable)

        # The Cosmos Curator image cache: an image built on nvidia/cuda (the NVIDIA Deep Learning Container License 1(c)
        # allows a private ECR). PhysicalAiAutoCurate grants the pull. The count rule keeps the pinned tags and 2 other
        # images at most, as each is tens of GB.
        curator_pinned = curator_pinned_tags()
        ecr.Repository(
            self,
            "CuratorImageCache",
            repository_name=CURATOR_IMAGE_REPO,
            encryption=ecr.RepositoryEncryption.KMS,
            image_tag_mutability=ecr.TagMutability.IMMUTABLE,
            image_scan_on_push=True,
            lifecycle_rules=[
                *(
                    ecr.LifecycleRule(
                        rule_priority=i + 1,
                        tag_status=ecr.TagStatus.TAGGED,
                        tag_pattern_list=[tag],
                        max_image_count=1,
                        description=f"keep the pinned {tag}",
                    )
                    for i, tag in enumerate(curator_pinned)
                ),
                ecr.LifecycleRule(rule_priority=len(curator_pinned) + 1, max_image_count=2),
            ],
            removal_policy=RemovalPolicy.DESTROY,
            empty_on_delete=True,
        )

        # The same count rule for the NuRec images.
        nurec_tag = nurec_pinned_tag()
        for cid, name in (("NuRecRunImageCache", NUREC_RUN_REPO), ("NuRecToolsImageCache", NUREC_TOOLS_REPO)):
            ecr.Repository(
                self,
                cid,
                repository_name=name,
                encryption=ecr.RepositoryEncryption.KMS,
                image_tag_mutability=ecr.TagMutability.IMMUTABLE,
                image_scan_on_push=True,
                lifecycle_rules=[
                    ecr.LifecycleRule(
                        rule_priority=1,
                        tag_status=ecr.TagStatus.TAGGED,
                        tag_pattern_list=[nurec_tag],
                        max_image_count=1,
                        description=f"keep the pinned {nurec_tag}",
                    ),
                    ecr.LifecycleRule(rule_priority=2, max_image_count=2),
                ],
                removal_policy=RemovalPolicy.DESTROY,
                empty_on_delete=True,
            )
        grant_nurec_images_pull(self, self.gpu_instance_role)
        grant_nurec_images_pull(self, self.alpasim_instance_role, repos=(NUREC_RUN_REPO,))  # AlpaSim's renderer

        # No ec2:TerminateInstances on the instance roles: the launch template's shutdown=terminate ends them.

        # ------------------------------------------------------------------
        # The GPU SG
        # @secure_recommendation: no inbound; egress restricted to HTTPS/HTTP
        # ------------------------------------------------------------------
        self.gpu_sg = ec2.SecurityGroup(
            self,
            "GpuSg",
            vpc=self.vpc,
            allow_all_outbound=False,
            description="GPU workers: no ingress, egress 443/80 only",
        )
        self.gpu_sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS (NGC/HF/S3/SSM)")
        self.gpu_sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(80), "HTTP (apt)")
        self.preflight_check = preflight_check(self, self.vpc, self.gpu_sg, self.hf_secret, self.ngc_secret)

        # ------------------------------------------------------------------
        # The S3 Files shared cache of the HF models and the pip cache (not uv's: its hard links fail on S3 Files). The
        # fast tier holds only small files and metadata (billed per use). -c s3files=false turns it off, and cache.sh
        # then runs without a cache.
        # ------------------------------------------------------------------
        if enable_cache:
            cache_mt_sg = ec2.SecurityGroup(
                self,
                "CacheMountTargetSg",
                vpc=self.vpc,
                allow_all_outbound=False,
                description="S3 Files cache mount targets: NFS 2049 from GPU workers only",
            )
            cache_mt_sg.add_ingress_rule(self.gpu_sg, ec2.Port.tcp(2049), "NFS from GPU workers")
            self.gpu_sg.add_egress_rule(cache_mt_sg, ec2.Port.tcp(2049), "NFS to S3 Files cache")

            # The role that S3 Files assumes to sync its prefix with the bucket
            def make_sync_role(cid: str, prefix: str) -> iam.Role:
                r = iam.Role(
                    self,
                    cid,
                    assumed_by=iam.PrincipalWithConditions(
                        iam.ServicePrincipal("elasticfilesystem.amazonaws.com"),
                        {
                            "StringEquals": {"aws:SourceAccount": self.account},
                            "ArnLike": {
                                "aws:SourceArn": self.format_arn(
                                    service="s3files", resource="file-system", resource_name="*"
                                )
                            },
                        },
                    ),
                )
                in_account = {"StringEquals": {"aws:ResourceAccount": self.account}}
                r.add_to_policy(
                    iam.PolicyStatement(
                        actions=["s3:ListBucket", "s3:ListBucketVersions"],
                        resources=[self.bucket.bucket_arn],
                        conditions=in_account,
                    )
                )
                r.add_to_policy(
                    iam.PolicyStatement(
                        actions=[
                            "s3:AbortMultipartUpload",
                            "s3:DeleteObject*",
                            "s3:GetObject*",
                            "s3:List*",
                            "s3:PutObject*",
                        ],
                        resources=[self.bucket.arn_for_objects(prefix + "*")],
                        conditions=in_account,
                    )
                )
                key.grant(
                    r, "kms:GenerateDataKey", "kms:Encrypt", "kms:Decrypt", "kms:ReEncryptFrom", "kms:ReEncryptTo"
                )
                r.add_to_policy(
                    iam.PolicyStatement(
                        actions=[
                            "events:DeleteRule",
                            "events:DisableRule",
                            "events:EnableRule",
                            "events:PutRule",
                            "events:PutTargets",
                            "events:RemoveTargets",
                        ],
                        resources=[f"arn:{self.partition}:events:*:*:rule/DO-NOT-DELETE-S3-Files*"],
                        conditions={"StringEquals": {"events:ManagedBy": "elasticfilesystem.amazonaws.com"}},
                    )
                )
                r.add_to_policy(
                    iam.PolicyStatement(
                        actions=[
                            "events:DescribeRule",
                            "events:ListRuleNamesByTarget",
                            "events:ListRules",
                            "events:ListTargetsByRule",
                        ],
                        resources=[f"arn:{self.partition}:events:*:*:rule/*"],
                    )
                )
                return r

            def s3files(cid: str, prefix: str) -> str:
                """An S3 Files file system of prefix, with a mount target in each private subnet. Returns its ID, which
                the runners read as base/cache-fs-id and base/runs-fs-id of the contract below."""
                sync_role = make_sync_role(f"{cid}SyncRole", prefix)
                # CDK has no L1 or L2 for S3 Files.
                fs = CfnResource(
                    self,
                    f"{cid}FileSystem",
                    type="AWS::S3Files::FileSystem",
                    properties={
                        "Bucket": self.bucket.bucket_arn,
                        "Prefix": prefix,
                        "RoleArn": sync_role.role_arn,
                        "KmsKeyId": key.key_arn,
                        # runs/: S3 Files refuses a bucket of about 12 million objects or more without it, and adding it
                        # later replaces the file system.
                        **({"AcceptBucketWarning": True} if prefix == RUNS_PREFIX else {}),
                    },
                )
                fs.node.add_dependency(sync_role)  # start the sync after the role policy exists
                fs_id = fs.get_att("FileSystemId").to_string()
                # Skip an AZ without S3 Files (runs there work without a cache). The logical ID keeps the position
                # among all subnets, so the mount targets in other AZs stay.
                for i, sn in enumerate(self.vpc.private_subnets):
                    if sn.availability_zone in (cache_skip_azs or []):
                        continue
                    CfnResource(
                        self,
                        f"{cid}MountTarget{i}",
                        type="AWS::S3Files::MountTarget",
                        properties={
                            "FileSystemId": fs_id,
                            "SubnetId": sn.subnet_id,
                            "SecurityGroups": [cache_mt_sg.security_group_id],
                        },
                    )
                CfnOutput(self, f"{cid}FileSystemId", value=fs_id)
                return fs_id

            self.cache_fs_id = s3files("Cache", CACHE_PREFIX)
            for r in (self.gpu_instance_role, self.alpasim_instance_role):
                grant_cache_client(self, self.bucket, r, self.cache_fs_id, writable=cache_writable)

            # The desktop mounts runs/ read only to browse results without a download. No client writes, so the sync
            # goes from S3 to the file system only.
            self.runs_fs_id = s3files("Runs", RUNS_PREFIX)
        else:
            self.cache_fs_id = self.runs_fs_id = None

        lake_values = {}
        if lake:
            ref = lake.ref(self)
            for r in (self.gpu_instance_role, self.alpasim_instance_role):
                grant_data_lake_clips_read(self, r, ref)
            # bin/run-gpu.sh and transfer-fanout.sh accept clips/ of the data lake as input only when this key exists
            lake_values["data-lake-clips-bucket"] = ref[0]
            CfnOutput(self, "DataLakeClipsBucket", value=ref[0])

        # bin/*.sh reads the SSM contract, not the stack resources.
        cost_settings = cost_tags.settings(self.node.root)
        ssm_contract.publish_all(
            self,
            "base",
            {
                **lake_values,
                "ngc-secret-arn": self.ngc_secret.secret_arn,
                "hf-secret-arn": self.hf_secret.secret_arn,
                **({"secrets-key-arn": self.secrets_key.key_arn} if self.secrets_key else {}),
                "vpc-id": self.vpc.vpc_id,
                "private-subnet-ids": ",".join(s.subnet_id for s in self.vpc.private_subnets),
                "gpu-sg-id": self.gpu_sg.security_group_id,
                "preflight-check-function": self.preflight_check.function_name,
                "gpu-instance-role-arn": self.gpu_instance_role.role_arn,
                "alpasim-instance-role-arn": self.alpasim_instance_role.role_arn,
                "cache-mode": CACHE_MODE_WRITABLE if cache_writable else CACHE_MODE_READ_ONLY,
                # The launchers' cost tags (bin/lib/cost-tags.sh): a launch template's own tags apply only at create
                # time, so the launchers read a later -c change here.
                "environment": cost_settings["Environment"],
                "cost-center": cost_settings["CostCenter"],
                # The first is the primary Region. bin/transfer-hunter.sh and run-gpu.sh read it.
                "gpu-regions": ",".join(gpu_regions) if gpu_regions else self.region,
                **({"cache-fs-id": self.cache_fs_id, "runs-fs-id": self.runs_fs_id} if enable_cache else {}),
            },
        )
