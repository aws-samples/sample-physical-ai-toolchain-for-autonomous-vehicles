"""SearchStack: Stage 4, search with Cosmos Embed as in the official blog, on an S3 Vectors index (-c search=true).

The blog keeps the embeddings in OpenSearch. This stack keeps the model, Cosmos-Embed1, with its own vector, BM25 and
hybrid search, because the Cosmos Dataset Search images need NVIDIA AI Enterprise access (ADR-010). No standing cost
but the index's KMS key. A pin upgrade gives a new live index name: the deploy makes it and deletes the old one.
"""

import atexit
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

from aws_cdk import (
    CfnResource,
    Duration,
    Fn,
    RemovalPolicy,
    Size,
    Stack,
    CfnOutput,
    aws_batch as batch,
    aws_ec2 as ec2,
    aws_ecs as ecs,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_lambda as lambda_,
    aws_lambda_destinations as lambda_dest,
    aws_kms as kms,
    aws_logs as logs,
    aws_s3 as s3,
    aws_s3_deployment as s3d,
    aws_sqs as sqs,
)
from constructs import Construct

from stacks import cost_tags, pins, solution_adoption_metrics, ssm_contract, stage_machine
from stacks.base_stack import STOPPED_PROOF, run_read_prefixes, run_write_prefix, status_prefix
from stacks.batch_compute import ONDEMAND_CAPACITY_WAIT, SPOT_CAPACITY_WAIT, capacity_queue, gpu_ce_pair
from stacks.buckets import lake_clips_read
from stacks.constants import EMBED_BATCH_TYPES
from stacks.cost_tags import PROJECT_TAG
from stacks.launch_template import ROOT_IOPS, ROOT_THROUGHPUT, gpu_launch_template, instance_role
from stacks.log_groups import handler_log_group, job_log_group
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.storage import Store

REPO = Path(__file__).resolve().parent.parent


def _index_version():
    """containers/search/index_version.py (the standard library only) by path: the index names and contract of the
    runners and the runtime."""
    spec = importlib.util.spec_from_file_location("pai_index_version", REPO / "containers/search/index_version.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


INDEX_VERSION = _index_version()


def _tag_schema():
    """containers/search_tags/tag_schema.py (the standard library only) by path: the schema of the Lambda, the runners
    and the runtime."""
    spec = importlib.util.spec_from_file_location("pai_tag_schema", REPO / "containers/search_tags/tag_schema.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TAG_SCHEMA = _tag_schema()


def tag_extension(value) -> str:
    """[stages.search] tags_extension as compact JSON, "{}" without one: every schema consumer gets it as
    tag_extension.json. The synth stops on a file that tag_schema.extend refuses."""
    try:
        ext = TAG_SCHEMA.configured({TAG_SCHEMA.SETTING: value}, str(REPO)) or {}
    except ValueError as e:
        raise ValueError(f"[stages.search] tags_extension: {e}") from None
    return json.dumps(ext, separators=(",", ":"))


# clips-cosmos-embed1-<first 12 hex of the contract digest>
LIVE_INDEX = INDEX_VERSION.index_name(pins.EMBED_MODEL_ID, pins.HF_MODELS[pins.EMBED_MODEL_ID])

# The search instance's reads. The drive records are pai-pii=none; the clips come from lake_clips_read, with the
# gates' tag condition.
DRIVE_RECORDS = "catalog/drives/*"
EMBED_READ_PREFIXES = ["pipeline/search/*", DRIVE_RECORDS, *run_read_prefixes("search-query")]
EMBED_JOB_READ_PREFIXES = ["pipeline/search/*", DRIVE_RECORDS, *run_read_prefixes("search")]
# Beside the clips ('*' matches '/')
CAPTIONS = "clips/*.captions.json"
TAGS = "clips/*.tags.json"
# The search instance writes only these, with no delete
EMBED_WRITE_PREFIXES = [run_write_prefix("search-query")]
EMBED_STATUS_STAGES = ("search-query",)
# The Component of EmbedRole's instances (bin/search.sh), for the self-terminate grant
SELF_TERMINATE_COMPONENTS = ("search",)
# -c searchTagsModel=<inference profile ID> changes it
DEFAULT_TAG_MODEL = "us.anthropic.claude-opus-5-5"
# Unique in the account and Region. Its encryption is fixed at create, and CloudFormation cannot replace a resource
# with a custom name, so the SSE-KMS bucket has its own name and logical ID.
VECTOR_BUCKET = "pai-auto-search-index"
# Cosmos-Embed1-448p; the embed job checks it against the model
VECTOR_DIM = 768
# vector_index.NON_FILTERABLE: fixed at create, so a change replaces the index
NON_FILTERABLE_KEYS = ["caption", "tag_description_one_line"]
# EmbedJobRole (vector_index.py)
VECTOR_WRITER_ACTIONS = [
    f"s3vectors:{a}"
    for a in (
        "GetIndex",
        "UpdateMetadataConfiguration",
        "PutVectors",
        "ListVectors",
        "DeleteVectors",
        "QueryVectors",
        "GetVectors",
    )
]
# EmbedRole: search, and the metadata sync (SYNC=1) that puts the stored vectors again. No delete, no index change.
VECTOR_QUERY_SYNC_ACTIONS = [
    f"s3vectors:{a}" for a in ("GetIndex", "QueryVectors", "GetVectors", "ListVectors", "PutVectors")
]

ENCRYPTION_CONTEXT_KEYS = ["aws:s3vectors:arn", "aws:s3vectors:resource-id"]


def index_key_statement(key_arn: str, region: str, write: bool) -> iam.PolicyStatement:
    """A role's grant on the index key, through S3 Vectors of this Region only. Every vector call needs Decrypt.
    PhysicalAiAutoSearchRuntime uses it too."""
    return iam.PolicyStatement(
        actions=["kms:Decrypt", *(["kms:GenerateDataKey"] if write else [])],
        resources=[key_arn],
        conditions={
            "StringEquals": {"kms:ViaService": f"s3vectors.{region}.amazonaws.com"},
            "ForAnyValue:StringEquals": {"kms:EncryptionContextKeys": ENCRYPTION_CONTEXT_KEYS},
        },
    )


def tags_code(extension: str = "{}") -> str:
    """The tags Lambda's folder, made at synth: containers/search_tags/, layout.py, s3_put.py and tag_extension.json.
    Deleted after the synth."""
    d = Path(tempfile.mkdtemp(prefix="pai-search-tags-"))
    atexit.register(shutil.rmtree, d, True)
    shutil.copytree(
        REPO / "containers/search_tags", d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    shutil.copyfile(REPO / "stacks/layout.py", d / "layout.py")
    shutil.copyfile(REPO / "scripts/s3_put.py", d / "s3_put.py")  # the tags file's write path
    (d / "tag_extension.json").write_text(extension, encoding="utf-8")
    return str(d)


class SearchStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        lake: Store,
        tag_enrichment: bool = False,
        tag_model: str | None = None,
        network: Attach | Shared,
        triggers: bool = True,
        index_versions=(),
        tag_extension: str = "{}",
        embed_timeout_hours: int,
        embed_stall_minutes: int,
        **kw,
    ) -> None:
        """index_versions: the [stages.search] labels (ValueError for a bad one). embed_timeout_hours bounds one run,
        which goes on until each new clip is in the index, so its default is long. run_embed.sh stops a run after
        embed_stall_minutes without progress."""
        super().__init__(scope, cid, **kw)
        self._embed_timeout = Duration.hours(embed_timeout_hours)  # billing guard
        self._embed_stall_s = embed_stall_minutes * 60
        self.index_names = INDEX_VERSION.names(LIVE_INDEX, INDEX_VERSION.labels(index_versions))
        vpc = network_vpc(self, network)
        bucket = lake.bucket(self)
        self._triggers = triggers  # -c ingestTriggers=false: OnCaptions deploys disabled
        self._tag_extension = tag_extension

        # ------------------------------------------------------------------
        # The search instance's role
        # ------------------------------------------------------------------
        embed_role = instance_role(self, "EmbedRole")
        for p in EMBED_READ_PREFIXES:
            bucket.grant_read(embed_role, p)
        embed_role.add_to_policy(lake_clips_read(self, bucket.bucket_arn))
        for p in EMBED_WRITE_PREFIXES:
            bucket.grant_put(embed_role, p)
        # Its status records (If-Match), and the claim's proof that an earlier instance stopped
        for stage in EMBED_STATUS_STAGES:
            bucket.grant_read(embed_role, status_prefix(stage) + "*")
            bucket.grant_put(embed_role, status_prefix(stage) + "*")
        embed_role.add_to_policy(iam.PolicyStatement(actions=[STOPPED_PROOF["ec2"]], resources=["*"]))
        ssm_contract.grant_namespace_read(self, embed_role)
        # Self-terminate: every stack has the same Project, so the Component keeps this runner off other instances
        embed_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ec2:TerminateInstances"],
                resources=["*"],
                conditions={
                    "StringEquals": {
                        "aws:ResourceTag/Project": PROJECT_TAG,
                        "aws:ResourceTag/Component": list(SELF_TERMINATE_COMPONENTS),
                    }
                },
            )
        )

        # ------------------------------------------------------------------
        # The S3 Vectors indexes
        # ------------------------------------------------------------------
        index_arns, key = self._add_indexes()
        self._grant_index(embed_role, VECTOR_QUERY_SYNC_ACTIONS, index_arns, key, write=True)

        # ------------------------------------------------------------------
        # The runner code and the search instance
        # ------------------------------------------------------------------
        # The runners source pins.env and fail without it. The scripts/ files are copied here, because EmbedRole does
        # not read scripts/.
        self.deploy_logs = handler_log_group(self)
        s3d.BucketDeployment(
            self,
            "SearchScripts",
            sources=[
                s3d.Source.asset("containers/search", exclude=["**/__pycache__", "*.pyc"]),
                s3d.Source.asset("containers/search_tags", exclude=["**/__pycache__", "*.pyc"]),
                s3d.Source.data("tag_extension.json", tag_extension),
                s3d.Source.data("pins.env", pins.env_file()),
                s3d.Source.data("fetch_verified.sh", (REPO / "scripts/fetch_verified.sh").read_text()),
                s3d.Source.data("run_catalog.py", (REPO / "scripts/run_catalog.py").read_text(encoding="utf-8")),
                s3d.Source.data("layout.py", (REPO / "stacks/layout.py").read_text(encoding="utf-8")),
                s3d.Source.data("run_paths.sh", (REPO / "scripts/run_paths.sh").read_text(encoding="utf-8")),
                # the write path of the embed job's progress.json (embed_progress.py): its PII tag
                s3d.Source.data("s3_put.py", (REPO / "scripts/s3_put.py").read_text(encoding="utf-8")),
            ],
            memory_limit=1024,  # the default 128 MiB makes the sync of many small KMS objects take minutes
            destination_bucket=bucket,
            destination_key_prefix="pipeline/search/",
            log_group=self.deploy_logs,
        )

        # The default stops at once: bin/search.sh gives the user data, and the embed job runs on GPU Batch
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "echo 'pai-auto-search-embed: bin/search.sh gives the user data; pai search embed runs on pai-auto-embed'",
            "shutdown -h now",
        )

        embed_sg = ec2.SecurityGroup(
            self, "EmbedSg", vpc=vpc, allow_all_outbound=False, description="Embed job: no ingress, egress 443/80 only"
        )
        embed_sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS (HF/S3/S3 Vectors/SSM)")
        embed_sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(80), "HTTP (apt)")
        job_role = self._embed_job(vpc, bucket, embed_sg)
        self._grant_index(job_role, VECTOR_WRITER_ACTIONS, index_arns, key, write=True)

        lt = gpu_launch_template(
            self,
            "EmbedLt",
            name="pai-auto-search-embed",
            role=embed_role,
            sg=embed_sg,
            user_data=user_data,
            instance_type="g6.2xlarge",
            hop_limit=1,
            ebs_gb=200,
        )  # bin/search.sh puts RUN_ID in the user data

        # ------------------------------------------------------------------
        # Captions -> structured tags (Bedrock), for hybrid search
        # ------------------------------------------------------------------
        if tag_enrichment:
            self._add_tag_enrichment(vpc, bucket, tag_model or DEFAULT_TAG_MODEL, network)

        CfnOutput(self, "EmbedLaunchTemplate", value=lt.launch_template_id or "")  # bin/search.sh
        CfnOutput(self, "VectorIndexArn", value=index_arns[0])
        ssm_contract.publish_all(
            self,
            "search",
            {
                "embed-launch-template-id": lt.launch_template_id or "",
                "vector-bucket-name": VECTOR_BUCKET,
                "vector-index-arn": index_arns[0],
                "vector-index-name": self.index_names[0],
                "vector-indexes": " ".join(self.index_names),
                "vector-index-arns": Fn.join(",", index_arns),
                "vector-key-arn": key.key_arn,
            },
        )

    def _embed_job(self, vpc: ec2.IVpc, bucket: s3.IBucket, sg: ec2.SecurityGroup) -> iam.Role:
        """The embed job on GPU Batch and pai-auto-embed, which pai search embed starts with the run ID that it
        allocated. Returns EmbedJobRole: the caller grants it the index (its only writer but the instance's sync)."""
        # Per prefix, no delete. No SSM: the job definition gives the vector bucket.
        role = iam.Role(self, "EmbedJobRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"))
        for p in EMBED_JOB_READ_PREFIXES:
            bucket.grant_read(role, p)
        role.add_to_policy(lake_clips_read(self, bucket.bucket_arn))
        bucket.grant_put(role, run_write_prefix("search"))
        bucket.grant_read(role, status_prefix("search") + "*")
        bucket.grant_put(role, status_prefix("search") + "*")
        role.add_to_policy(iam.PolicyStatement(actions=[STOPPED_PROOF["batch"]], resources=["*"]))

        # Hop limit 1: the container runs pip packages and the model's remote code, so it must not reach the host role.
        # 200 GB: torch, the model, the image and the clips of one group.
        lt = ec2.LaunchTemplate(
            self,
            "EmbedHostLt",
            require_imdsv2=True,
            http_put_response_hop_limit=1,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(
                        200,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        encrypted=True,
                        iops=ROOT_IOPS,
                        throughput=ROOT_THROUGHPUT,
                    ),
                )
            ],
        )
        host_role = iam.Role(
            self,
            "EmbedHostRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AmazonEC2ContainerServiceforEC2Role"),
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )
        # The managed policy allows ssm:GetParameter(s) on "*"; the hosts read none
        ssm_contract.deny_parameter_reads(host_role, host=True)
        # 24 GB of GPU memory or more and 32 GiB of RAM. maxv 8: one job at a time on g6.2xlarge or g5.2xlarge.
        ce_spot, ce_od = gpu_ce_pair(
            self,
            "EmbedCeSpot",
            "EmbedCeOnDemand",
            "4",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[sg],
            instance_types=[ec2.InstanceType(t) for t in EMBED_BATCH_TYPES],
            launch_template=lt,
            instance_role=host_role,
            maxv_cpus=8,
            minv_cpus=0,
        )
        spot_q = capacity_queue(self, "EmbedQueueSpot", ce_spot, SPOT_CAPACITY_WAIT)
        od_q = capacity_queue(self, "EmbedQueue", ce_od, ONDEMAND_CAPACITY_WAIT)

        # run_embed.sh comes from the code prefix, which only the BucketDeployment writes
        bootstrap = (
            pins.pip_install(pins.INGEST_CAPTION_PIP) + " && mkdir -p /home/ubuntu && "
            'aws s3 cp "s3://$BUCKET/pipeline/search/run_embed.sh" /opt/run_embed.sh --quiet && '
            "exec bash /opt/run_embed.sh"
        )
        container = batch.EcsEc2ContainerDefinition(
            self,
            "EmbedContainer",
            image=ecs.ContainerImage.from_registry(pins.PYTHON_312_SLIM),  # pinned by digest
            command=["bash", "-c", bootstrap],
            cpu=3,  # fits on g6e.xlarge (4 vCPUs) too
            memory=Size.gibibytes(24),  # leaves the ECS reserve of a 32 GiB instance
            gpu=1,
            job_role=role,
            logging=ecs.LogDriver.aws_logs(stream_prefix="embed", log_group=job_log_group(self, "search")),
            # The job reads no SSM. PIN_*: the same values as pipeline/search/pins.env.
            environment={
                "BUCKET": bucket.bucket_name,
                "AWS_DEFAULT_REGION": self.region,
                "VECTOR_BUCKET": VECTOR_BUCKET,
                "VECTOR_INDEX": self.index_names[0],
                "VECTOR_INDEXES": " ".join(self.index_names),
                "EMBED_STALL_S": str(self._embed_stall_s),
                **pins.runtime_env("search"),
            },
        )
        job_def = batch.EcsJobDefinition(
            self,
            "EmbedJobDef",
            propagate_tags=True,  # cost allocation
            container=container,
            timeout=self._embed_timeout,
            retry_attempts=2,
            retry_strategies=[
                batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.SPOT_INSTANCE_RECLAIMED),
                batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom(on_reason="*")),
            ],
        )
        machine = stage_machine.batch_job_machine(
            self,
            "Embed",
            "pai-auto-embed",
            job_def=self.format_arn(
                service="batch", resource="job-definition", resource_name=job_def.job_definition_name
            ),
            job_def_name=job_def.job_definition_name,
            queues=(spot_q.job_queue_arn, od_q.job_queue_arn),
            # the label of --index-version ("" = the live index)
            env={"RUN_ID": "$.args.run_id", "INDEX_VERSION": "$.args.index_version"},
            defaults={"index_version": ""},
            stage="4",
            job_tags={"Project": cost_tags.PROJECT_TAG, **cost_tags.settings(self.node.root)},
            job_timeout=self._embed_timeout,
        )
        ssm_contract.publish_all(
            self,
            "search",
            {
                "embed-job-queue": od_q.job_queue_name,
                "embed-spot-job-queue": spot_q.job_queue_name,
                "embed-job-definition": job_def.job_definition_name,
                "embed-state-machine-arn": machine.state_machine_arn,
            },
        )
        return role

    def _add_indexes(self) -> tuple[list, kms.Key]:
        """The vector bucket and indexes -> (the index ARNs in self.index_names order, the key). CfnResource: the
        pinned aws-cdk-lib has no aws_s3vectors, and a later L1 has no full-text property (the embed job adds them)."""
        # @secure_recommendation: a key of this stack, for a key policy and a CloudTrail record of each use. The S3
        # Vectors principal maintains the index with Decrypt only (S3 Vectors docs). No vector bucket policy: IAM alone
        # grants the roles.
        key = kms.Key(
            self,
            "VectorKey",
            enable_key_rotation=True,
            removal_policy=RemovalPolicy.DESTROY,
            pending_window=Duration.days(7),  # derived data: one search embed makes the index again
            description="pai-auto search index (PhysicalAiAutoSearch VectorKey)",
        )
        key.add_to_resource_policy(
            iam.PolicyStatement(
                sid="AllowS3VectorsServicePrincipal",
                principals=[iam.ServicePrincipal("indexing.s3vectors.amazonaws.com")],
                actions=["kms:Decrypt"],
                resources=["*"],
                conditions={
                    "ArnLike": {
                        "aws:SourceArn": f"arn:{self.partition}:s3vectors:{self.region}:{self.account}:bucket/*"
                    },
                    "StringEquals": {"aws:SourceAccount": self.account},
                    "ForAnyValue:StringEquals": {"kms:EncryptionContextKeys": ENCRYPTION_CONTEXT_KEYS},
                },
            )
        )
        vbucket = CfnResource(
            self,
            "VectorStore",
            type="AWS::S3Vectors::VectorBucket",
            properties={
                "VectorBucketName": VECTOR_BUCKET,
                "EncryptionConfiguration": {"SseType": "aws:kms", "KmsKeyArn": key.key_arn},
            },
        )
        vbucket.node.add_dependency(key)
        vbucket.apply_removal_policy(RemovalPolicy.DESTROY)  # derived data
        arns = []
        for name in self.index_names:
            # The live index keeps its logical ID, so a pin upgrade replaces it. A labelled index has its label in the
            # ID (upper case, - as x: two labels never share an ID)
            label = name[len(self.index_names[0]) + 1 :]
            tag = "".join("x" if c == "-" else c.upper() for c in label)
            cid = "VectorStoreIndex" + (f"Label{tag}" if label else "")
            index = CfnResource(
                self,
                cid,
                type="AWS::S3Vectors::Index",
                properties={
                    "VectorBucketName": VECTOR_BUCKET,
                    "IndexName": name,
                    "DataType": "float32",
                    "Dimension": VECTOR_DIM,
                    "DistanceMetric": "cosine",
                    "MetadataConfiguration": {"NonFilterableMetadataKeys": NON_FILTERABLE_KEYS},
                },
            )
            index.add_dependency(vbucket)
            index.apply_removal_policy(RemovalPolicy.DESTROY)  # derived data
            arns.append(index.get_att("IndexArn").to_string())
        return arns, key

    def _grant_index(self, role: iam.IRole, actions: list[str], index_arns: list, key: kms.IKey, write: bool) -> None:
        """actions on the declared indexes, and their key through S3 Vectors only."""
        role.add_to_principal_policy(iam.PolicyStatement(actions=actions, resources=list(index_arns)))
        role.add_to_principal_policy(index_key_statement(key.key_arn, self.region, write))

    def _add_tag_enrichment(self, vpc: ec2.IVpc, bucket: s3.IBucket, model_id: str, network: Attach | None) -> None:
        """<camera>.captions.json -> Lambda -> Bedrock -> <camera>.tags.json beside it, one call per file (no Map).
        The runners copy the tags into the index, so the Lambda needs no s3vectors:*."""
        solution_adoption_metrics.tag(self, "search-tags")
        fn_sg = ec2.SecurityGroup(
            self,
            "TagsFnSg",
            vpc=vpc,
            allow_all_outbound=False,
            description="Caption tag Lambda: no ingress, egress 443 only",
        )
        fn_sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS (S3/Bedrock)")

        fn_logs = logs.LogGroup(self, "TagsFnLogs")
        fn_role = iam.Role(
            self,
            "TagsFnRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                # the ENIs of a Lambda in a VPC
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaVPCAccessExecutionRole"),
            ],
        )
        fn_logs.grant_write(fn_role)
        # @secure_recommendation: prefix-scoped S3, no delete. Not bucket.grant_read: it adds s3:List* / GetBucket* on
        # the bucket without a condition.
        fn_role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject"], resources=[bucket.arn_for_objects(CAPTIONS), bucket.arn_for_objects(TAGS)]
            )
        )
        # The tags file gets the captions file's PII class (handler.py caption_class)
        fn_role.add_to_policy(
            iam.PolicyStatement(actions=["s3:GetObjectTagging"], resources=[bucket.arn_for_objects(CAPTIONS)])
        )
        fn_role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "s3:PutObject",
                    "s3:PutObjectTagging",
                ],
                resources=[bucket.arn_for_objects(TAGS)],
            )
        )
        # A missing tags file gives NoSuchKey, not AccessDenied, and --drive can list the captions files
        fn_role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:ListBucket"],
                resources=[bucket.bucket_arn],
                conditions={"StringLike": {"s3:prefix": ["clips/*"]}},
            )
        )
        if bucket.encryption_key is not None:
            fn_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["kms:Decrypt", "kms:GenerateDataKey"],
                    resources=[bucket.encryption_key.key_arn],
                    conditions={"StringEquals": {"kms:ViaService": f"s3.{self.region}.amazonaws.com"}},
                )
            )

        # @secure_recommendation: only the model in use and its inference profile
        prefix, _, rest = model_id.partition(".")
        if prefix in ("us", "eu", "apac", "jp", "au", "ca", "global") and rest:
            profile_arn = self.format_arn(service="bedrock", resource="inference-profile", resource_name=model_id)
            fn_role.add_to_policy(iam.PolicyStatement(actions=["bedrock:InvokeModel"], resources=[profile_arn]))
            # Cross-Region inference: the foundation model only through the profile
            fn_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["bedrock:InvokeModel"],
                    resources=[
                        f"arn:{self.partition}:bedrock:*::foundation-model/{rest}",
                        f"arn:{self.partition}:bedrock:::foundation-model/{rest}",
                    ],
                    conditions={"StringEquals": {"bedrock:InferenceProfileArn": profile_arn}},
                )
            )
        else:
            fn_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["bedrock:InvokeModel"],
                    resources=[f"arn:{self.partition}:bedrock:{self.region}::foundation-model/{model_id}"],
                )
            )

        # Failed calls and deliveries, kept: a message holds only the S3 key and the error (pai search tags --drive
        # runs them again)
        # @secure_recommendation: SSE + TLS enforced
        failed_q = sqs.Queue(
            self,
            "TagsFailed",
            encryption=sqs.QueueEncryption.SQS_MANAGED,
            enforce_ssl=True,
            retention_period=Duration.days(14),
        )

        fn = lambda_.Function(
            self,
            "TagsFn",
            description="Stage 4: <camera>.captions.json -> Bedrock structured tags -> <camera>.tags.json",
            runtime=lambda_.Runtime.PYTHON_3_13,
            architecture=lambda_.Architecture.ARM_64,
            handler="handler.handler",
            code=lambda_.Code.from_asset(tags_code(self._tag_extension), exclude=["**/__pycache__", "*.pyc"]),
            role=fn_role,
            log_group=fn_logs,
            vpc=vpc,
            # no new cross-stack export: with one, an Ingest deploy without -c searchTags fails on the export lock
            vpc_subnets=ec2.SubnetSelection(subnets=[vpc.private_subnets[0]]),
            security_groups=[fn_sg],
            timeout=Duration.minutes(15),
            memory_size=256,
            # a retry after a timeout skips the clips already done
            retry_attempts=2,
            max_event_age=Duration.hours(2),
            on_failure=lambda_dest.SqsDestination(failed_q),
            environment={"BUCKET": bucket.bucket_name, "MODEL_ID": model_id},
        )

        # Stage 3b -> tags. No '=' in the pattern: the event's key can be URL-encoded.
        events.Rule(
            self,
            "OnCaptions",
            enabled=self._triggers,
            event_pattern=events.EventPattern(
                source=["aws.s3"],
                detail_type=["Object Created"],
                detail={
                    "bucket": {"name": [bucket.bucket_name]},
                    "object": {"key": [{"wildcard": CAPTIONS}]},
                },
            ),
            targets=[
                targets.LambdaFunction(
                    fn, retry_attempts=2, max_event_age=Duration.hours(2), dead_letter_queue=failed_q
                )
            ],
        )

        CfnOutput(self, "TagsFunctionName", value=fn.function_name)
        CfnOutput(self, "TagsFailedQueueUrl", value=failed_q.queue_url)
        CfnOutput(self, "TagsModelId", value=model_id)
        ssm_contract.publish_all(
            self,
            "search",
            {
                "tags-function-name": fn.function_name,
                "tags-failed-queue-url": failed_q.queue_url,
                "tags-model-id": model_id,
            },
        )
