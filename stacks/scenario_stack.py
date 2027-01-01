"""ScenarioStack: the scenario preview job on Fargate (-c scenario=true; docs/scenario-builder.md).

On-demand, because the job writes run.json once. Its timeout is a billing guard. The image holds no code of this
repository. The code asset's digest is in the contract, so the launcher refuses a checkout with other code. The role
has no delete and no tag pass (pipeline_cli/lib/runs.py NO_TAG_PASS).
"""

from __future__ import annotations

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Size,
    Stack,
    aws_batch as batch,
    aws_ec2 as ec2,
    aws_ecr as ecr,
    aws_ecs as ecs,
    aws_iam as iam,
    aws_logs as logs,
    aws_s3_assets as s3_assets,
)
from constructs import Construct

from stacks import pins, ssm_contract
from stacks.base_stack import grant_status_records
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.orchestration_stack import REPO, code_command, report_code
from stacks.sfn_runner import stages
from stacks.storage import Store

JOB_NAME = "pai-auto-scenario"
STAGE = "scenario"
# bin/scenario.py gives each preview its inputs with containerOverrides.
ENTRY = "scripts/scenario/job.py"


class ScenarioStack(Stack):
    def __init__(
        self, scope: Construct, cid: str, *, artifacts: Store, catalog: tuple, network: Attach | Shared, **kw
    ) -> None:
        """catalog: (bucket, Region, key ARN or None) of the home Region's data lake, for the status records."""
        super().__init__(scope, cid, **kw)
        bucket, key_arn = artifacts.ref(self)
        s3 = f"arn:{self.partition}:s3:::{bucket}"

        vpc = network_vpc(self, network)
        sg = ec2.SecurityGroup(
            self,
            "ScenarioSg",
            vpc=vpc,
            allow_all_outbound=False,
            description="Scenario preview job: no ingress, egress 443 only (and DNS in attach mode)",
        )
        sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS (S3, ECR, STS)")
        ce = batch.FargateComputeEnvironment(
            self,
            "ScenarioCe",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[sg],
            spot=False,
            maxv_cpus=8,  # 4 previews at a time; more wait in the queue
        )
        queue = batch.JobQueue(self, "ScenarioQueue", job_queue_name=JOB_NAME)
        queue.add_compute_environment(ce, 1)

        # No repository policy. A cache that the fill builds again, so a destroy deletes it with its images.
        self.image_tag = pins.scenario_image()["tag"]
        repo = ecr.Repository(
            self,
            "ScenarioImageCache",
            repository_name=pins.SCENARIO_IMAGE_REPO,
            encryption=ecr.RepositoryEncryption.KMS,
            image_tag_mutability=ecr.TagMutability.IMMUTABLE,
            image_scan_on_push=True,
            lifecycle_rules=[
                ecr.LifecycleRule(
                    rule_priority=1,
                    tag_status=ecr.TagStatus.TAGGED,
                    tag_pattern_list=[self.image_tag],
                    max_image_count=1,
                    description=f"keep the pinned {self.image_tag}",
                ),
                ecr.LifecycleRule(rule_priority=2, max_image_count=2),
            ],
            removal_policy=RemovalPolicy.DESTROY,
            empty_on_delete=True,
        )

        files = stages.scenario_job_files(REPO)
        code = s3_assets.Asset(
            self, "ScenarioCode", path=report_code(files, "pai-scenario-job-"), exclude=["**/__pycache__", "*.pyc"]
        )
        role = iam.Role(
            self,
            "ScenarioJobRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="Physical AI scenario preview job: reads the scenario and its maps, writes its run folder",
        )
        reads = ("datasets/scenarios/*", "runs/stage=nurec/*", f"runs/stage={STAGE}/*")
        for st in (
            # The scenario, its map (a datasets/ .xodr or a NuRec run's USDZ) and its own run.json
            iam.PolicyStatement(
                sid="ReadInputs",
                actions=["s3:GetObject"],
                resources=[f"{s3}/{p}" for p in (*reads, "datasets/*.xodr")],
            ),
            iam.PolicyStatement(
                sid="ListInputs",
                actions=["s3:ListBucket"],
                resources=[s3],
                conditions={"StringLike": {"s3:prefix": list(reads)}},
            ),
            # Each PUT sends a class tag, so S3 needs PutObjectTagging (s3_put.py)
            iam.PolicyStatement(
                sid="WriteRunFolders",
                actions=["s3:PutObject", "s3:PutObjectTagging"],
                resources=[f"{s3}/runs/stage={STAGE}/*"],
            ),
            iam.PolicyStatement(
                sid="ArtifactsKey", actions=["kms:Decrypt", "kms:GenerateDataKey"], resources=[key_arn]
            ),
            iam.PolicyStatement(
                sid="ReadJobCode",
                actions=["s3:GetObject"],
                resources=[f"arn:{self.partition}:s3:::{code.s3_bucket_name}/{code.s3_object_key}"],
            ),
        ):
            role.add_to_policy(st)
        # Its claim and its end (If-Match), in its stage's status records only
        grant_status_records(self, role, [STAGE], catalog)

        container = batch.EcsFargateContainerDefinition(
            self,
            "ScenarioContainer",
            # A tag, not a digest: the account builds the image, so the synth knows no digest
            image=ecs.ContainerImage.from_ecr_repository(repo, self.image_tag),
            cpu=2,
            memory=Size.mebibytes(8192),
            # Root in the task only, so that job.py can run esmini as uid 65534 with an empty environment: as the job's
            # uid, esmini could read the credentials URI in /proc or write the job's code
            user="0",
            job_role=role,
            logging=ecs.LogDriver.aws_logs(stream_prefix=STAGE, log_group=logs.LogGroup(self, "ScenarioLogs")),
            # The image has boto3: no install at job start
            command=code_command(ENTRY, install=False),
            environment={
                "BUCKET": bucket,
                "REGION": self.region,
                "CATALOG_BUCKET": catalog[0],
                "CATALOG_REGION": catalog[1],
                "CODE_BUCKET": code.s3_bucket_name,
                "CODE_KEY": code.s3_object_key,
                "ESMINI": "/usr/local/bin/esmini",
            },
        )
        job = batch.EcsJobDefinition(
            self,
            "ScenarioJobDef",
            job_definition_name=JOB_NAME,
            container=container,
            propagate_tags=True,
            timeout=Duration.minutes(stages.SCENARIO_PREVIEW_MIN),
            retry_attempts=1,
        )
        job.node.add_dependency(queue)

        ssm_contract.publish_all(
            self,
            "scenario",
            {
                "job-queue": JOB_NAME,
                "job-definition": JOB_NAME,
                "code-sha256": stages.files_sha256(REPO, files),
                "image-tag": self.image_tag,
            },
        )
        CfnOutput(self, "JobQueueName", value=JOB_NAME)
        CfnOutput(self, "JobDefinitionName", value=JOB_NAME)
        CfnOutput(self, "ImageRepository", value=repo.repository_name)
