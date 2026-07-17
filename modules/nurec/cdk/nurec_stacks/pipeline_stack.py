"""
NuRec Pipeline Stack — Step Functions + ECS EC2 GPU pipeline.

Converts NCore V4 clips into AlpaSim-ready USDZ + harvested 3D assets.

State machine flow:
  # CopyStep removed — data staging now handled by FiftyOne NuRecTrigger plugin
  #
    Map(clip_ids, max_concurrency=1) →
      [ Phase1a AuxData → Phase1b Train → Phase3 Harvest → Phase4 Repackage ]

Data staging (ncore-output → nurec-input) is handled by the FiftyOne NuRecTrigger
plugin before starting the SFN. This keeps NuRec self-contained — a standalone
customer just populates nurec-input directly.
Each phase runs as an ECS EC2 task on a g6e.4xlarge (1× L40S GPU).
NGC images pulled via ECS private registry auth (Secrets Manager).
Host volume /mnt/workspace persists data between sequential tasks.

Cross-stack contract (SSM params — migrated to /idp/ prefix per Phase 4):
  READ  /idp/credentials/ngc-api-key   → NGC API key (SecureString, pre-existing)
  READ  /idp/credentials/hf-token     → HuggingFace token (SecureString, pre-existing)
  WRITE /idp/nurec/state-machine-arn  → SFN ARN
  WRITE /idp/nurec/input-bucket       → input bucket (§5.5: module-owned)
  WRITE /idp/nurec/output-bucket      → output bucket
  WRITE /idp/nurec/ecr-repo-uri       → ECR repo for asset-harvester
  WRITE /idp/nurec/cluster-name       → ECS cluster name
"""
import json
import os

import aws_cdk as cdk
from aws_cdk import (
    Duration,
    aws_autoscaling as autoscaling,
    aws_ec2 as ec2,
    aws_ecr_assets as ecr_assets,
    aws_ecs as ecs,
    aws_events as events,
    aws_events_targets as events_targets,
    aws_iam as iam,
    aws_lambda as _lambda,
    aws_logs as logs,
    aws_s3 as s3,
    aws_secretsmanager as secretsmanager,
    aws_sns as sns,
    aws_stepfunctions as sfn,
    aws_stepfunctions_tasks as tasks,
)
from constructs import Construct
from idp_constructs import SSMRegistry, Tags

_USE_DEFAULT_RETRY = object()  # sentinel

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "scripts")
ASSET_HARVESTER_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "asset-harvester")
# NGC image URIs (pinned tags — never use :latest for NGC)
NGC_NRE_TOOLS = "nvcr.io/nvidia/nre/nre-tools-ga:26.02.00"
NGC_NRE_GA = "nvcr.io/nvidia/nre/nre-ga:26.02.00"


class NuRecPipelineStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ── Tags (Phase 4: stage="6b" per spec §7.4) ────────────────────
        Tags.apply(self, module="nurec", stage="6b", environment=environment)

        # ── NGC pull credentials (auto-seeded from SSM) ─────────────────
        # CDK creates the secret AND auto-seeds it from the NGC API key in SSM.
        # This avoids manual seeding after every destroy/redeploy.
        # Uses a Custom Resource Lambda that reads from SSM SecureString
        # and writes the ECS-format JSON to Secrets Manager.
        ngc_pull_secret = secretsmanager.Secret(  # nosec B106  # Secrets Manager secret *name*; value auto-seeded from SSM
            self, "NgcRegistrySecret",
            secret_name="/idp/nurec/ngc-registry-auth",
            description="NGC Docker registry auth for NuRec ECS tasks (auto-seeded from SSM)",
        )

        # Auto-seed the secret from SSM on every deploy
        seed_fn = _lambda.Function(
            self, "SeedNgcSecretFn",
            runtime=_lambda.Runtime.PYTHON_3_12,
            handler="index.handler",
            timeout=Duration.seconds(30),
            code=_lambda.Code.from_inline(
                'import boto3, json, urllib.request\n'
                'def send_cfn(event, context, status, data=None):\n'
                '    body = json.dumps({\n'
                '        "Status": status,\n'
                '        "Reason": str(data),\n'
                '        "PhysicalResourceId": context.log_stream_name,\n'
                '        "StackId": event["StackId"],\n'
                '        "RequestId": event["RequestId"],\n'
                '        "LogicalResourceId": event["LogicalResourceId"],\n'
                '        "Data": data or {},\n'
                '    }).encode()\n'
                '    req = urllib.request.Request(event["ResponseURL"], data=body,\n'
                '        headers={"Content-Type": ""}, method="PUT")\n'
                '    urllib.request.urlopen(req)\n'
                'def handler(event, context):\n'
                '    if event["RequestType"] == "Delete":\n'
                '        send_cfn(event, context, "SUCCESS")\n'
                '        return\n'
                '    try:\n'
                '        ssm = boto3.client("ssm")\n'
                '        sm = boto3.client("secretsmanager")\n'
                '        ngc_key = ssm.get_parameter(\n'
                '            Name=event["ResourceProperties"]["SsmParamName"],\n'
                '            WithDecryption=True\n'
                '        )["Parameter"]["Value"]\n'
                '        secret_value = json.dumps({"username": "$oauthtoken", "password": ngc_key})\n'
                '        sm.put_secret_value(\n'
                '            SecretId=event["ResourceProperties"]["SecretId"],\n'
                '            SecretString=secret_value\n'
                '        )\n'
                '        send_cfn(event, context, "SUCCESS", {"Status": "Seeded"})\n'
                '    except Exception as e:\n'
                '        send_cfn(event, context, "FAILED", {"Error": str(e)})\n'
            ),
        )
        ngc_pull_secret.grant_write(seed_fn)
        seed_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/credentials/ngc-api-key"],
        ))

        cdk.CustomResource(
            self, "SeedNgcSecret",
            service_token=seed_fn.function_arn,
            properties={
                "SsmParamName": "/idp/credentials/ngc-api-key",
                "SecretId": ngc_pull_secret.secret_name,
                # Force re-seed on every deploy by using a changing property
                "DeployTimestamp": cdk.Fn.ref("AWS::StackId"),
            },
        )

        # ── VPC ──────────────────────────────────────────────────────────
        vpc = ec2.Vpc.from_lookup(self, "DefaultVpc", is_default=True)

        # ── S3 Buckets ───────────────────────────────────────────────────
        _remove = self.node.try_get_context("remove_outputs_bucket") in ("true", "1", True)

        # §5.5: module-owned input bucket — populated by the FiftyOne NuRecTrigger
        # plugin (or, for standalone use, directly by the operator). See README
        # "Standalone Deployment". NuRec reads only from this bucket, never from ncore.
        input_bucket = s3.Bucket(
            self,
            "InputBucket",
            bucket_name=f"idp-nurec-input-{self.account}-{self.region}",
            versioned=True,
            removal_policy=cdk.RemovalPolicy.DESTROY if _remove else cdk.RemovalPolicy.RETAIN,
            auto_delete_objects=_remove,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,  # explicit SSE-S3 (was implicit default)
        )

        output_bucket = s3.Bucket(
            self,
            "OutputBucket",
            bucket_name=f"idp-nurec-output-{self.account}-{self.region}",
            versioned=True,
            removal_policy=cdk.RemovalPolicy.DESTROY if _remove else cdk.RemovalPolicy.RETAIN,
            auto_delete_objects=_remove,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,  # explicit SSE-S3 (was implicit default)
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="expire-staging-artifacts",
                    prefix="staging/",
                    expiration=Duration.days(7),
                ),
            ],
        )

        # ── ECS Cluster (idp- prefix convention) ─────────────────────────
        cluster = ecs.Cluster(
            self, "PipelineCluster", vpc=vpc, cluster_name="idp-nurec-cluster"
        )

        # ── ASG + Capacity Provider: g6e GPU fleet ──────────────────────
        # Package scripts as S3 asset for UserData download
        scripts_asset = cdk.aws_s3_assets.Asset(
            self, "ScriptsAsset", path=SCRIPTS_DIR
        )

        # IAM role for instances
        instance_role = iam.Role(
            self,
            "GpuInstanceRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AmazonEC2ContainerServiceforEC2Role"
                ),
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSSMManagedInstanceCore"
                ),
            ],
        )
        scripts_asset.grant_read(instance_role)

        # Security group
        instance_sg = ec2.SecurityGroup(
            self,
            "GpuInstanceSG",
            vpc=vpc,
            description="NuRec pipeline GPU instances",
            allow_all_outbound=True,
        )

        # UserData
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            # Configure nvidia-container-runtime BEFORE starting ECS agent
            'cat > /etc/docker/daemon.json <<EOF',
            '{',
            '  "default-runtime": "nvidia",',
            '  "runtimes": {',
            '    "nvidia": {',
            '      "path": "nvidia-container-runtime",',
            '      "runtimeArgs": []',
            '    }',
            '  }',
            '}',
            'EOF',
            "systemctl restart docker",
            # Cluster name updated to idp-nurec-cluster (idp- prefix convention)
            "echo ECS_CLUSTER=idp-nurec-cluster >> /etc/ecs/ecs.config",
            "echo ECS_ENABLE_GPU_SUPPORT=true >> /etc/ecs/ecs.config",
            "mkdir -p /mnt/workspace /mnt/scripts",
            "chmod 777 /mnt/workspace /mnt/scripts",
            f"aws s3 cp s3://{scripts_asset.s3_bucket_name}/{scripts_asset.s3_object_key} /tmp/scripts.zip",
            "cd /mnt/scripts && unzip -o /tmp/scripts.zip",
            "chmod +x /mnt/scripts/*.sh",
        )

        # Launch Template — IMDSv2 enforced, AL2023 GPU AMI
        launch_template = ec2.LaunchTemplate(
            self,
            "GpuLaunchTemplate",
            machine_image=ecs.EcsOptimizedImage.amazon_linux2023(
                hardware_type=ecs.AmiHardwareType.GPU
            ),
            role=instance_role,
            security_group=instance_sg,
            user_data=user_data,
            require_imdsv2=True,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(
                        500,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        encrypted=True,
                    ),
                )
            ],
        )

        # ASG with MixedInstancesPolicy — heterogeneous GPU fleet
        # All g6e sizes have 1× L40S GPU; difference is RAM + vCPU.
        # ECS task placement matches tasks to instances by memory:
        #   Phase 1b (55 GB) → needs g6e.2xlarge+ (64 GB)
        #   Phase 1a/3/4 (30 GB) → fits on any size
        #
        # fleet_size governs both ASG max and SFN max_concurrency:
        # each clip needs 1 GPU instance, so they must match.
        fleet_size = 20

        asg = autoscaling.AutoScalingGroup(
            self,
            "GpuAsg",
            vpc=vpc,
            mixed_instances_policy=autoscaling.MixedInstancesPolicy(
                instances_distribution=autoscaling.InstancesDistribution(
                    on_demand_percentage_above_base_capacity=100,
                ),
                launch_template=launch_template,
                launch_template_overrides=[
                    autoscaling.LaunchTemplateOverrides(instance_type=ec2.InstanceType("g6e.2xlarge")),
                    autoscaling.LaunchTemplateOverrides(instance_type=ec2.InstanceType("g6e.4xlarge")),
                    autoscaling.LaunchTemplateOverrides(instance_type=ec2.InstanceType("g6e.8xlarge")),
                ],
            ),
            min_capacity=0,
            max_capacity=fleet_size,
            desired_capacity=0,
            new_instances_protected_from_scale_in=False,
        )

        capacity_provider = ecs.AsgCapacityProvider(
            self,
            "GpuCapacityProvider",
            auto_scaling_group=asg,
            capacity_provider_name="nurec-gpu",
            enable_managed_scaling=True,
            target_capacity_percent=100,
            enable_managed_termination_protection=False,
        )
        cluster.add_asg_capacity_provider(capacity_provider)

        # ── Shared Task Role ─────────────────────────────────────────────
        task_role = iam.Role(
            self,
            "EcsTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="NuRec pipeline ECS task: S3 read/write + Secrets",
        )
        output_bucket.grant_read_write(task_role)

        # §5.5: read from module-owned input bucket (populated by FiftyOne NuRecTrigger)
        input_bucket.grant_read(task_role)

        # Grant SSM SecureString read to task role (runtime credential access)
        task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    cdk.Fn.sub(
                        "arn:aws:ssm:${AWS::Region}:${AWS::AccountId}:parameter/idp/credentials/ngc-api-key"
                    ),
                    cdk.Fn.sub(
                        "arn:aws:ssm:${AWS::Region}:${AWS::AccountId}:parameter/idp/credentials/hf-token"
                    ),
                ],
            )
        )
        # IAM data-plane kms:Decrypt does not support alias ARNs as Resource
        # (see https://docs.aws.amazon.com/kms/latest/developerguide/cmks-in-iam-policies.html).
        # The kms:ViaService condition below is the effective guard, restricting
        # decryption to keys invoked through SSM (for SecureString parameter reads).
        task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Decrypt"],
                resources=["*"],
                conditions={"StringEquals": {"kms:ViaService": cdk.Fn.sub("ssm.${AWS::Region}.amazonaws.com")}},
            )
        )

        # ── Shared Execution Role ────────────────────────────────────────
        execution_role = iam.Role(
            self,
            "EcsExecutionRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AmazonECSTaskExecutionRolePolicy"
                )
            ],
        )
        # Execution role pulls NGC images — grant Secrets Manager read for registry auth
        ngc_pull_secret.grant_read(execution_role)
        # GuardDuty ECS Runtime Monitoring sidecar ECR access (same as NCore)
        execution_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ecr:BatchCheckLayerAvailability", "ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage"],
                resources=["arn:aws:ecr:*:307168627858:repository/aws-guardduty-agent*"],
            )
        )
        # Grant SSM SecureString read to execution role as well
        execution_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    cdk.Fn.sub(
                        "arn:aws:ssm:${AWS::Region}:${AWS::AccountId}:parameter/idp/credentials/ngc-api-key"
                    ),
                    cdk.Fn.sub(
                        "arn:aws:ssm:${AWS::Region}:${AWS::AccountId}:parameter/idp/credentials/hf-token"
                    ),
                ],
            )
        )
        # IAM data-plane kms:Decrypt does not support alias ARNs as Resource
        # (see https://docs.aws.amazon.com/kms/latest/developerguide/cmks-in-iam-policies.html).
        # The kms:ViaService condition below is the effective guard, restricting
        # decryption to keys invoked through SSM (for SecureString parameter reads).
        execution_role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Decrypt"],
                resources=["*"],
                conditions={"StringEquals": {"kms:ViaService": cdk.Fn.sub("ssm.${AWS::Region}.amazonaws.com")}},
            )
        )

        # ── Log Group ────────────────────────────────────────────────────
        task_log_group = logs.LogGroup(
            self,
            "TaskLogGroup",
            removal_policy=cdk.RemovalPolicy.DESTROY,
            retention=logs.RetentionDays.ONE_MONTH,
        )

        # ── Asset Harvester Docker Image (CDK builds + pushes to ECR) ───
        harvester_image_asset = ecr_assets.DockerImageAsset(
            self, "AssetHarvesterImage", directory=ASSET_HARVESTER_DIR
        )

        # ── Helper: create NGC container image with registry auth ────────
        def ngc_image(uri: str) -> ecs.ContainerImage:
            """NGC private registry image with pull credentials."""
            return ecs.ContainerImage.from_registry(
                uri,
                credentials=ngc_pull_secret,
            )

        def make_logging(prefix: str) -> ecs.LogDriver:
            return ecs.LogDrivers.aws_logs(
                stream_prefix=prefix, log_group=task_log_group
            )

        # ── Host Volumes ─────────────────────────────────────────────────
        workspace_volume = ecs.Volume(
            name="workspace", host=ecs.Host(source_path="/mnt/workspace")
        )
        scripts_volume = ecs.Volume(
            name="scripts", host=ecs.Host(source_path="/mnt/scripts")
        )
        workspace_mount = ecs.MountPoint(
            container_path="/workspace",
            source_volume="workspace",
            read_only=False,
        )
        scripts_mount = ecs.MountPoint(
            container_path="/mnt/scripts",
            source_volume="scripts",
            read_only=True,
        )

        # ── Task Definition 1: Phase 1a — Aux Data ──────────────────────
        task_def_1a = ecs.Ec2TaskDefinition(
            self,
            "AuxDataTaskDef",
            network_mode=ecs.NetworkMode.HOST,
            task_role=task_role,
            execution_role=execution_role,
            volumes=[workspace_volume, scripts_volume],
        )
        container_1a = task_def_1a.add_container(
            "worker",
            image=ngc_image(NGC_NRE_TOOLS),
            gpu_count=1,
            memory_limit_mib=30000,
            logging=make_logging("nurec-phase1a"),
            entry_point=["/bin/bash", "-c"],
            command=["bash /mnt/scripts/phase1a_aux.sh"],
            environment={
                "AWS_DEFAULT_REGION": self.region,
                "INPUT_BUCKET": input_bucket.bucket_name,
                "OUTPUT_BUCKET": output_bucket.bucket_name,
            },
            linux_parameters=ecs.LinuxParameters(
                self, "Phase1aLinuxParams", shared_memory_size=8192
            ),
        )
        container_1a.add_mount_points(workspace_mount, scripts_mount)

        # ── Task Definition 2: Phase 1b — Train + Export ─────────────────
        task_def_1b = ecs.Ec2TaskDefinition(
            self,
            "TrainTaskDef",
            network_mode=ecs.NetworkMode.HOST,
            task_role=task_role,
            execution_role=execution_role,
            volumes=[workspace_volume, scripts_volume],
        )
        container_1b = task_def_1b.add_container(
            "worker",
            image=ngc_image(NGC_NRE_GA),
            gpu_count=1,
            memory_limit_mib=55000,
            logging=make_logging("nurec-phase1b"),
            entry_point=["/bin/bash", "-c"],
            command=["bash /mnt/scripts/phase1b_train.sh"],
            environment={
                "AWS_DEFAULT_REGION": self.region,
                "INPUT_BUCKET": input_bucket.bucket_name,
                "OUTPUT_BUCKET": output_bucket.bucket_name,
            },
            linux_parameters=ecs.LinuxParameters(
                self, "Phase1bLinuxParams", shared_memory_size=65536
            ),
        )
        container_1b.add_mount_points(workspace_mount, scripts_mount)

        # ── Task Definition 3: Phase 3 — Asset Harvest ───────────────────
        task_def_3 = ecs.Ec2TaskDefinition(
            self,
            "HarvestTaskDef",
            network_mode=ecs.NetworkMode.HOST,
            task_role=task_role,
            execution_role=execution_role,
            volumes=[workspace_volume, scripts_volume],
        )
        container_3 = task_def_3.add_container(
            "worker",
            image=ecs.ContainerImage.from_docker_image_asset(harvester_image_asset),
            gpu_count=1,
            memory_limit_mib=30000,
            logging=make_logging("nurec-phase3"),
            entry_point=["/bin/bash", "-c"],
            command=["bash /mnt/scripts/phase3_harvest.sh"],
            environment={
                "AWS_DEFAULT_REGION": self.region,
                "INPUT_BUCKET": input_bucket.bucket_name,
                "OUTPUT_BUCKET": output_bucket.bucket_name,
            },
        )
        container_3.add_mount_points(workspace_mount, scripts_mount)

        # ── Task Definition 4: Phase 4 — Repackage + Upload ─────────────
        task_def_4 = ecs.Ec2TaskDefinition(
            self,
            "RepackageTaskDef",
            network_mode=ecs.NetworkMode.HOST,
            task_role=task_role,
            execution_role=execution_role,
            volumes=[workspace_volume, scripts_volume],
        )
        container_4 = task_def_4.add_container(
            "worker",
            image=ngc_image(NGC_NRE_GA),
            gpu_count=1,
            memory_limit_mib=30000,
            logging=make_logging("nurec-phase4"),
            entry_point=["/bin/bash", "-c"],
            command=["bash /mnt/scripts/phase4_repackage.sh"],
            environment={
                "OUTPUT_BUCKET": output_bucket.bucket_name,
                "AWS_DEFAULT_REGION": self.region,
            },
        )
        container_4.add_mount_points(workspace_mount, scripts_mount)

        # ── SFN Tasks ────────────────────────────────────────────────────
        def make_ecs_task(
            task_id: str,
            task_def: ecs.Ec2TaskDefinition,
            container: ecs.ContainerDefinition,
            timeout_sec: int,
            extra_env: list[tasks.TaskEnvironmentVariable] | None = None,
            retry_config=_USE_DEFAULT_RETRY,
        ) -> tasks.EcsRunTask:
            """Create an ECS RunTask SFN step.

            retry_config:
              - "default": 3 attempts, 120s interval, 2.0 backoff (legacy)
              - dict with max_attempts, interval_sec, backoff_rate
              - None: no retry (fail fast)
            """
            env = [
                tasks.TaskEnvironmentVariable(
                    name="CLIP_ID",
                    value=sfn.JsonPath.string_at("$.clip_id"),
                ),
            ]
            if extra_env:
                env.extend(extra_env)

            task = tasks.EcsRunTask(
                self,
                task_id,
                cluster=cluster,
                task_definition=task_def,
                launch_target=tasks.EcsEc2LaunchTarget(
                    placement_strategies=[
                        ecs.PlacementStrategy.packed_by_memory()
                    ],
                    capacity_provider_options=tasks.CapacityProviderOptions.custom([
                        ecs.CapacityProviderStrategy(
                            capacity_provider="nurec-gpu",
                            weight=1,
                            base=1,
                        )
                    ]),
                ),
                container_overrides=[
                    tasks.ContainerOverride(
                        container_definition=container,
                        environment=env,
                    )
                ],
                integration_pattern=sfn.IntegrationPattern.RUN_JOB,
                result_path=sfn.JsonPath.DISCARD,
                propagated_tag_source=ecs.PropagatedTagSource.TASK_DEFINITION,
                **({"timeout": Duration.seconds(timeout_sec)} if timeout_sec is not None else {}),
            )

            # Retry policy (v2 spec 1.1 + v3 infra resilience)
            #
            # States.TaskFailed covers both infra (RESOURCE:GPU — no instance
            # available, ASG still scaling) and app failures (OOM, script error).
            # SFN can't distinguish by cause, only by error string.
            #
            # Strategy: generous retries with long backoff on all phases.
            # ASG cold start is 5-8 min, so 300s intervals give instances
            # time to come up. Phase 1b gets retries too — an 82 min training
            # that fails on RESOURCE:GPU should retry, not die.
            #
            # max_concurrency is tied to ASG max_capacity, so infra failures
            # only happen during initial scale-up burst. After that, slots
            # free up naturally as Phase 1a completes (~30 min).
            if retry_config is _USE_DEFAULT_RETRY:
                retry_config = {"max_attempts": 5, "interval_sec": 300, "backoff_rate": 1.5}
            if retry_config is not None:
                task.add_retry(
                    errors=["States.TaskFailed", "ECS.InvalidParameterException"],
                    max_attempts=retry_config["max_attempts"],
                    interval=Duration.seconds(retry_config.get("interval_sec", 300)),
                    backoff_rate=retry_config.get("backoff_rate", 1.5),
                )
            return task

        # Phase 1a: 5 retries, 300s — handles ASG scale-up + transient ECS failures
        phase1a_task = make_ecs_task(
            "Phase1a_AuxData", task_def_1a, container_1a, 7200,  # 2h — mask2former on 6 cameras + lidar takes ~55min
            retry_config={"max_attempts": 5, "interval_sec": 300, "backoff_rate": 1.5},
        )
        # Phase 1b: 82 min training — 3 retries, 300s (RESOURCE:GPU can happen here too)
        phase1b_task = make_ecs_task(
            "Phase1b_Train", task_def_1b, container_1b, 7200,
            retry_config={"max_attempts": 3, "interval_sec": 300, "backoff_rate": 1.5},
        )
        # Phase 3: 5 retries, 300s — model loading can transiently fail
        phase3_task = make_ecs_task(
            "Phase3_Harvest", task_def_3, container_3, 1800,
            retry_config={"max_attempts": 5, "interval_sec": 300, "backoff_rate": 1.5},
        )
        # Phase 4: cheapest phase (2 min) — 3 retries, 30s
        phase4_task = make_ecs_task(
            "Phase4_Repackage",
            task_def_4,
            container_4,
            1800,
            extra_env=[
                tasks.TaskEnvironmentVariable(
                    name="OUTPUT_BUCKET",
                    value=output_bucket.bucket_name,
                ),
            ],
            retry_config={"max_attempts": 3, "interval_sec": 30, "backoff_rate": 2.0},
        )

        # ── SFN: Failure handler (v2 spec 1.6) ────────────────────────────
        # Catch on each phase routes to a shared failure Pass state.
        # The error info is captured in result_path so the Map iteration
        # records which clip failed without aborting the entire batch.
        clip_failed = sfn.Pass(
            self,
            "ClipFailed",
            comment="Clip processing failed — error captured in result",
        )

        # Add Catch to each phase — route to ClipFailed
        for phase_task in [phase1a_task, phase1b_task, phase3_task, phase4_task]:
            phase_task.add_catch(
                clip_failed,
                errors=["States.ALL"],
                result_path="$.error_info",
            )

        # ── SFN: Per-clip chain ──────────────────────────────────────────
        # Phase 1a generates aux data (sseg, depth, DINOv2, egomask) via nre-tools-ga
        # Phase 1b trains using the merged dataset (NCore + aux data)
        clip_chain = phase1a_task.next(phase1b_task).next(phase3_task).next(phase4_task)

        # ── SFN: Map state over clip_ids ─────────────────────────────────
        # max_concurrency = ASG max_capacity: each clip needs 1 GPU instance.
        # If max_concurrency > max_capacity, excess tasks fail with RESOURCE:GPU
        # before retries can rescue them (ASG can't scale beyond max).
        map_state = sfn.Map(
            self,
            "ProcessClips",
            items_path="$.clip_ids",
            max_concurrency=fleet_size,
            result_path="$.map_results",
            item_selector={
                "clip_id.$": "$$.Map.Item.Value",
            },
        )
        map_state.item_processor(clip_chain)

        # ── SFN: State Machine ───────────────────────────────────────────
        sfn_log_group = logs.LogGroup(
            self,
            "SfnLogGroup",
            removal_policy=cdk.RemovalPolicy.DESTROY,
            retention=logs.RetentionDays.ONE_MONTH,
        )

        state_machine = sfn.StateMachine(
            self,
            "Pipeline",
            state_machine_name="idp-nurec-pipeline",
            definition_body=sfn.DefinitionBody.from_chainable(
                map_state
            ),
            timeout=Duration.hours(12),
            logs=sfn.LogOptions(
                destination=sfn_log_group,
                level=sfn.LogLevel.ALL,
            ),
        )

        # ── SNS: Pipeline notifications (v2 spec 1.5) ───────────────────
        notification_topic = sns.Topic(
            self,
            "PipelineNotifications",
            topic_name="nurec-pipeline-notifications",
            display_name="NuRec Pipeline",
        )

        # EventBridge rule: SFN execution status changes → SNS
        events.Rule(
            self,
            "PipelineStateChangeRule",
            rule_name="nurec-pipeline-state-change",
            description="Notify on NuRec pipeline success/failure",
            event_pattern=events.EventPattern(
                source=["aws.states"],
                detail_type=["Step Functions Execution Status Change"],
                detail={
                    "stateMachineArn": [state_machine.state_machine_arn],
                    "status": ["SUCCEEDED", "FAILED", "TIMED_OUT", "ABORTED"],
                },
            ),
            targets=[events_targets.SnsTopic(notification_topic)],
        )

        # ── SSM: Publish outputs via SSMRegistry (5 params, NO notification-topic-arn) ──
        SSMRegistry.publish(
            self,
            "/idp/nurec/state-machine-arn",
            state_machine.state_machine_arn,
            "idp-nurec-pipeline SFN ARN for external triggering",
        )
        # §5.5: module-owned input bucket — populated by FiftyOne NuRecTrigger plugin
        SSMRegistry.publish(
            self,
            "/idp/nurec/input-bucket",
            input_bucket.bucket_name,
            "NuRec pipeline input bucket (§5.5 module-owned; staged by FiftyOne NuRecTrigger)",
        )
        SSMRegistry.publish(
            self,
            "/idp/nurec/output-bucket",
            output_bucket.bucket_name,
            "NuRec pipeline output bucket",
        )
        SSMRegistry.publish(
            self,
            "/idp/nurec/ecr-repo-uri",
            harvester_image_asset.image_uri,
            "ECR image URI for nurec-asset-harvester",
        )
        SSMRegistry.publish(
            self,
            "/idp/nurec/cluster-name",
            cluster.cluster_name,
            "ECS cluster name for NuRec pipeline",
        )

        # ── CfnOutputs ──────────────────────────────────────────────────
        cdk.CfnOutput(self, "StateMachineArn", value=state_machine.state_machine_arn)
        cdk.CfnOutput(self, "ClusterArn", value=cluster.cluster_arn)
        cdk.CfnOutput(self, "InputBucketName", value=input_bucket.bucket_name)
        cdk.CfnOutput(self, "OutputBucketName", value=output_bucket.bucket_name)
        cdk.CfnOutput(self, "AssetHarvesterImageUri", value=harvester_image_asset.image_uri)
        cdk.CfnOutput(self, "NotificationTopicArn", value=notification_topic.topic_arn)
