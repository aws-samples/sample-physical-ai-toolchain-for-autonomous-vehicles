"""HyperPodStack: a SLURM SageMaker HyperPod cluster for the Stage 3b captions and the hyperpod backend of AlpaGym.
ml.p4d / p5 capacity is scarce and bills by the hour, so app.py makes this stack only with -c hyperpod=true: a cdk
deploy by mistake cannot start a cluster. Destroy it after use (docs/teardown.md).
"""

from aws_cdk import (
    Fn,
    Stack,
    CfnOutput,
    aws_iam as iam,
    aws_sagemaker as sagemaker,
    aws_secretsmanager as secretsmanager,
)
from constructs import Construct

from stacks import ssm_contract
from stacks.buckets import LAKE_CLIPS, grant_list_versions, lake_clip_class_read, lake_clips_read
from stacks.base_stack import (
    GPU_READ_PREFIXES,
    grant_secrets_read,
    grant_status_records,
    prefix_stage,
    run_read_prefixes,
    run_write_prefix,
    runs_write_prefixes,
)
from stacks.ingest_stack import lake_models
from stacks.log_groups import ServiceLogGroup
from stacks.storage import Store

# The Step Functions inbox (scripts/hyperpod/sfn_inbox.sh): a request moves between the state folders with aws s3 mv,
# and a cancel/ entry is deleted.
HYPERPOD_QUEUE_READ = ["state/hyperpod/inbox/*", "state/hyperpod/cancel/*", "state/hyperpod/submitted/*"]
HYPERPOD_QUEUE_WRITE = [
    "state/hyperpod/inbox/*",
    "state/hyperpod/submitted/*",
    "state/hyperpod/cancelled/*",
    "state/hyperpod/rejected/*",
    "state/hyperpod/failed/*",
]
HYPERPOD_QUEUE_DELETE = ["state/hyperpod/inbox/*", "state/hyperpod/cancel/*", "state/hyperpod/submitted/*"]
# The SLURM job and its state per run (sfn_inbox.sh): a claim reads it as the proof that the earlier job stopped
# (scripts/run_catalog.py)
HYPERPOD_JOB_RECORDS = "state/hyperpod/jobs/*"
# sbatch_alpagym.sh's runs; Stage 3 writes to the data lake (LAKE_CURATOR_WRITE)
HYPERPOD_RUNS_WRITE = runs_write_prefixes("alpagym")

# Stage 3 (sbatch_curator.sh): the same scope as PhysicalAiAutoIngest's CaptionJobRole. No delete.
LAKE_CURATOR_READ = ["pipeline/ingest/*", LAKE_CLIPS, "catalog/drives/*", *run_read_prefixes("caption")]
LAKE_CURATOR_WRITE = ["clips/*.captions.json", run_write_prefix("caption")]
# sbatch_curator.sh registers the run ID that it derives from its SLURM job and reads an earlier try's record
# (write-once: DenyRegisterOverwrite).
LAKE_CURATOR_REGISTER = "catalog/runs/*"

CLUSTER_NAME = "pai-auto-hyperpod"


class HyperPodStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        worker_instance_type: str = "ml.p4d.24xlarge",
        hf_secret: secretsmanager.ISecret,
        worker_count: int = 1,
        ngc_secret: secretsmanager.ISecret | None = None,
        data_lake: dict[str, str] | Store | None = None,
        catalog: tuple,
        **kw,
    ) -> None:
        """data_lake: Stage 3's data lake: {"bucket", "key_arn", "region"} in any Region, a Store of the same Region
        (deploys after PhysicalAiAutoDataLake), or None (no Stage 3: the cluster serves alpagym only).
        catalog: (bucket, Region, key ARN or None) of the catalogue, for the status records of the cluster's runs."""
        super().__init__(scope, cid, **kw)
        bucket = artifacts.bucket(self)
        if isinstance(data_lake, Store):
            name, key_arn = data_lake.ref(self)
            data_lake = {"bucket": name, "key_arn": key_arn, "region": self.region}

        # ------------------------------------------------------------------
        # The role of the HyperPod nodes
        # ------------------------------------------------------------------
        exec_role = iam.Role(
            self,
            "ClusterExecRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerClusterInstanceRolePolicy"),
            ],
        )
        for p in GPU_READ_PREFIXES + HYPERPOD_QUEUE_READ:
            bucket.grant_read(exec_role, p)
        for p in HYPERPOD_RUNS_WRITE + HYPERPOD_QUEUE_WRITE:
            bucket.grant_put(exec_role, p)
        grant_list_versions(bucket, exec_role, HYPERPOD_RUNS_WRITE)  # the end-of-run tags
        bucket.grant_read(exec_role, HYPERPOD_JOB_RECORDS)
        bucket.grant_put(exec_role, HYPERPOD_JOB_RECORDS)
        grant_status_records(
            self,
            exec_role,
            [prefix_stage(p) for p in HYPERPOD_RUNS_WRITE] + (["caption"] if data_lake else []),
            catalog,
        )
        exec_role.add_to_policy(
            iam.PolicyStatement(
                sid="HyperPodQueueMove",  # no DeleteObjectVersion: that would make versioning useless
                actions=["s3:DeleteObject"],
                resources=[bucket.arn_for_objects(p) for p in HYPERPOD_QUEUE_DELETE],
            )
        )
        if data_lake:
            self._grant_data_lake(exec_role, data_lake)
        # HF: AlpaGym gets the gated PhysicalAI-AV and Cosmos-Reason2. NGC (-c orchestrationHyperPod=true): the
        # alpagym job's AlpaSim renderer (nvcr.io).
        grant_secrets_read(
            self,
            exec_role,
            hf_secret.secret_arn,
            *([ngc_secret.secret_arn] if ngc_secret is not None else []),
            key=hf_secret.encryption_key is not None,
        )
        ssm_contract.grant_namespace_read(self, exec_role)

        # ------------------------------------------------------------------
        # SLURM with a controller and a worker group. The lifecycle scripts follow awslabs/awsome-distributed-ai
        # (MIT-0); BaseStack copies on_create.sh.
        # ------------------------------------------------------------------
        lifecycle_s3 = f"s3://{bucket.bucket_name}/code/scripts/hyperpod/"

        cluster = sagemaker.CfnCluster(
            self,
            "Cluster",
            cluster_name=CLUSTER_NAME,
            instance_groups=[
                sagemaker.CfnCluster.ClusterInstanceGroupProperty(
                    instance_group_name="controller-machine",
                    instance_type="ml.m5.2xlarge",
                    instance_count=1,
                    execution_role=exec_role.role_arn,
                    life_cycle_config=sagemaker.CfnCluster.ClusterLifeCycleConfigProperty(
                        source_s3_uri=lifecycle_s3, on_create="on_create.sh"
                    ),
                ),
                # The work area is on the local NVMe (/opt/dlami/nvme), not on the root EBS volume.
                sagemaker.CfnCluster.ClusterInstanceGroupProperty(
                    instance_group_name="worker-group-1",
                    instance_type=worker_instance_type,
                    instance_count=worker_count,
                    execution_role=exec_role.role_arn,
                    life_cycle_config=sagemaker.CfnCluster.ClusterLifeCycleConfigProperty(
                        source_s3_uri=lifecycle_s3, on_create="on_create.sh"
                    ),
                    threads_per_core=1,
                ),
            ],
        )
        # SageMaker makes the lifecycle scripts' log group; ClusterLogs gives it the default retention and deletes it
        # with the stack. The cluster ID is the end of the cluster ARN.
        ServiceLogGroup(
            self,
            "ClusterLogs",
            log_group_name=f"/aws/sagemaker/Clusters/{CLUSTER_NAME}/"
            f"{Fn.select(1, Fn.split('/', cluster.attr_cluster_arn))}",
        )

        CfnOutput(self, "ClusterNameOut", value=CLUSTER_NAME)
        ssm_contract.publish(self, "hyperpod", "cluster-name", CLUSTER_NAME)
        CfnOutput(
            self,
            "Note",
            value=(
                "capacity is scarce for p4d/p5 — prefer Training Plans / "
                "capacity reservation. Destroy the stack after use."
            ),
        )

    def _grant_data_lake(self, role: iam.Role, lake: dict[str, str]) -> None:
        """Stage 3's data lake reads, writes and register record; the data lake key only through S3."""
        arn = f"arn:{self.partition}:s3:::{lake['bucket']}"
        role.add_to_policy(
            iam.PolicyStatement(
                sid="DataLakeCuratorRead",
                actions=["s3:GetObject"],
                resources=[f"{arn}/{p}" for p in LAKE_CURATOR_READ if p != LAKE_CLIPS],
            )
        )
        # The text guardrail's word lists: run_caption.sh checks every caption and tag with them. sbatch_curator.sh
        # heads the tar before a run.
        role.add_to_policy(
            iam.PolicyStatement(
                sid="DataLakeCuratorWordLists",
                actions=["s3:GetObject"],
                resources=[f"{arn}/{m['key']}" for m in lake_models().values()],
            )
        )
        # The tag condition of -c anonymise / -c piiStrictReads, as every lake clip read
        role.add_to_policy(lake_clips_read(self, arn, sid="DataLakeCuratorClips"))
        # A caption gets the class of its clip
        role.add_to_policy(lake_clip_class_read(arn, sid="DataLakeCuratorClipClass"))
        role.add_to_policy(
            iam.PolicyStatement(
                sid="DataLakeCuratorList",
                actions=["s3:ListBucket"],
                resources=[arn],
                conditions={"StringLike": {"s3:prefix": LAKE_CURATOR_READ}},
            )
        )
        # caption.py sends its class tag with each PUT, and S3 needs PutObjectTagging for it
        role.add_to_policy(
            iam.PolicyStatement(
                sid="DataLakeCuratorWrite",
                actions=["s3:PutObject", "s3:PutObjectTagging"],
                resources=[f"{arn}/{p}" for p in LAKE_CURATOR_WRITE],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                sid="DataLakeCuratorRegister",
                actions=["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"],
                resources=[f"{arn}/{LAKE_CURATOR_REGISTER}"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                sid="DataLakeCuratorKey",
                actions=["kms:Decrypt", "kms:GenerateDataKey"],
                resources=[lake["key_arn"]],
                conditions={"StringEquals": {"kms:ViaService": f"s3.{lake['region']}.amazonaws.com"}},
            )
        )
