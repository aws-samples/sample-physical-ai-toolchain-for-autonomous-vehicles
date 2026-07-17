"""
Transfer Pipeline Stack — Unified Parametric SFN + ECS Pipeline.

Scalable weather augmentation for NCore V4 clips. Single parametric flow
driven by {duration_sec, multiview, num_input_frames}.

Architecture:
  ValidateInput → Map(clip_ids) →
    PreprocessClip (Fargate) → Map(weather_variants) →
      T2.5 SV Inference (EC2 g7e, sliding window if >93 frames) →
        Choice: multiview?
          No  → Done (SV output)
          Yes → Choice: duration_sec > 5?
            No  → Trim (Fargate) → Transfer 1 T2W (EC2 g6e)
            Yes → SplitTrim (Fargate) → T1 ChunkA T2W → T1 ChunkB V2W → Concat

Cross-stack contract (SSM params — migrated to /idp/ prefix per Phase 6):
  READ  /idp/credentials/hf-token        → HF token (SecureString, pre-existing)
  READ  /idp/credentials/ngc-api-key     → NGC API key (SecureString, pre-existing)
  WRITE /idp/transfer/state-machine-arn  → SFN ARN
  WRITE /idp/transfer/output-bucket      → output bucket
  WRITE /idp/transfer/input-bucket       → input bucket
  WRITE /idp/transfer/model-bucket       → model bucket
  WRITE /idp/transfer/configs-bucket     → configs bucket
  WRITE /idp/transfer/work-bucket        → work bucket
  WRITE /idp/transfer/cluster-name       → ECS cluster name
"""

import os

import aws_cdk as cdk
from aws_cdk import (
    Duration,
    custom_resources as cr,
    aws_codebuild as codebuild,
    aws_ec2 as ec2,
    aws_ecr as ecr,
    aws_ecr_assets as ecr_assets,
    aws_ecs as ecs,
    aws_events as events,
    aws_events_targets as events_targets,
    aws_iam as iam,
    aws_logs as logs,
    aws_s3 as s3,
    aws_s3_deployment as s3deploy,
    aws_sns as sns,
    aws_sns_subscriptions as sns_subs,
    aws_stepfunctions as sfn,
    aws_stepfunctions_tasks as tasks,
)
from constructs import Construct
from idp_constructs import SSMRegistry, GPUCluster, Tags

# ── Asset paths (relative to stacks/ directory) ─────────────────────────
PREPROCESS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "preprocess")
INFERENCE_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "inference")
TRANSFER1_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "transfer1")
TRIM_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "trim")
SPLIT_TRIM_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "split_trim")
CONCAT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "concat")
CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "configs")

# HuggingFace models to bootstrap — Transfer 2.5 (~52GB)
HF_MODELS = [
    "nvidia/Cosmos-Guardrail1",
    "nvidia/Cosmos-Predict2.5-2B",
    "nvidia/Cosmos-Reason1-7B",
    "nvidia/Cosmos-Transfer2.5-2B",
]

# HuggingFace models for Transfer 1 multiview (~77GB additional)
HF_MODELS_T1 = [
    "nvidia/Cosmos-Transfer1-7B-Sample-AV-Single2MultiView",
    "nvidia/Cosmos-Tokenize1-CV8x8x8-720p",
    "google-t5/t5-11b",
]


class TransferPipelineStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ── Tags (Phase 6: R2R weather augmentation) ─────────────────────
        Tags.apply(self, module="transfer", stage="6a", environment=environment)

        # ── Context parameters (R1 P0: hardcoded constants → CDK context) ─
        self.hf_token_param = self.node.try_get_context("hf_token_param") or "/idp/credentials/hf-token"
        # R1 P0: NGC API key path via CDK context instead of hardcoded
        self.ngc_api_key_param = self.node.try_get_context("ngc_api_key_param") or "/idp/credentials/ngc-api-key"
        self.max_gpu_instances = int(self.node.try_get_context("max_gpu_instances") or "20")
        # R1 P0: notification email via CDK context — no hardcoded email
        self.notification_email = self.node.try_get_context("notification_email") or ""
        # "retain_data" context flag controls resource retention on cdk destroy.
        # --context retain_data=true  → RETAIN policy (prod: buckets/logs/ECR survive destroy)
        # --context retain_data=false → DESTROY policy (default, dev: clean teardown)
        _rd = self.node.try_get_context("retain_data")
        retain_data = str(_rd).lower() == "true" if _rd is not None else False
        self.removal_policy = cdk.RemovalPolicy.RETAIN if retain_data else cdk.RemovalPolicy.DESTROY
        self.auto_delete = not retain_data

        # ── VPC ──────────────────────────────────────────────────────────
        self.vpc = ec2.Vpc.from_lookup(self, "DefaultVpc", is_default=True)

        # ── S3 Buckets ───────────────────────────────────────────────────
        self._create_buckets()

        # ── IAM Roles ────────────────────────────────────────────────────
        self._create_iam_roles()

        # ── CodeBuild Model Bootstrap ────────────────────────────────────
        self._create_model_bootstrap()

        # ── ECS GPU Clusters (GPUCluster shared construct) ───────────────
        self._create_gpu_clusters()

        # ── Task Definitions ─────────────────────────────────────────────
        self._create_task_definitions()

        # ── Step Functions State Machine ─────────────────────────────────
        self._create_state_machine()

        # ── SNS Notifications ────────────────────────────────────────────
        self._create_notifications()

        # ── SSM Outputs (R3 P0: SSMRegistry.publish under /idp/transfer/*) ─
        self._create_ssm_outputs()

    def _create_buckets(self):
        """Create S3 buckets for pipeline data."""
        # Input bucket - manually populated via sync script
        self.input_bucket = s3.Bucket(
            self,
            "InputBucket",
            bucket_name=f"idp-transfer-input-{self.account}-{self.region}",
            removal_policy=self.removal_policy,
            auto_delete_objects=self.auto_delete,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # Work bucket - preprocessed clips, 7-day expiry
        self.work_bucket = s3.Bucket(
            self,
            "WorkBucket",
            bucket_name=f"idp-transfer-work-{self.account}-{self.region}",
            removal_policy=self.removal_policy,
            auto_delete_objects=self.auto_delete,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="expire-work-files",
                    expiration=Duration.days(7),
                ),
            ],
        )

        # Models bucket - HF checkpoints, never expire
        self.models_bucket = s3.Bucket(
            self,
            "ModelsBucket",
            bucket_name=f"idp-transfer-models-{self.account}-{self.region}",
            removal_policy=self.removal_policy,
            auto_delete_objects=self.auto_delete,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # Output bucket - final weather videos
        self.output_bucket = s3.Bucket(
            self,
            "OutputBucket",
            bucket_name=f"idp-transfer-output-{self.account}-{self.region}",
            removal_policy=self.removal_policy,
            auto_delete_objects=self.auto_delete,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # Configs bucket - weather config JSONs downloaded at runtime
        self.configs_bucket = s3.Bucket(
            self,
            "ConfigsBucket",
            bucket_name=f"idp-transfer-configs-{self.account}-{self.region}",
            removal_policy=self.removal_policy,
            auto_delete_objects=self.auto_delete,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # Deploy config files to configs bucket
        s3deploy.BucketDeployment(
            self,
            "ConfigsDeployment",
            sources=[s3deploy.Source.asset(CONFIGS_DIR)],
            destination_bucket=self.configs_bucket,
            prune=True,  # Remove old configs not in source
        )

        # Upload Transfer 1 Docker build context (Dockerfile + scripts) to configs bucket.
        # CodeBuild downloads this at build time (avoids hardcoded local paths).
        s3deploy.BucketDeployment(
            self,
            "Transfer1BuildContextDeployment",
            sources=[s3deploy.Source.asset(TRANSFER1_DIR)],
            destination_bucket=self.configs_bucket,
            destination_key_prefix="transfer1-build-context",
            prune=True,
        )

    def _create_iam_roles(self):
        """Create IAM roles for ECS tasks, instances, and CodeBuild."""
        # ECS Task Role - S3 read/write + SSM get HF token
        self.task_role = iam.Role(
            self,
            "EcsTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="Transfer pipeline ECS task: S3 read/write + SSM params",
        )

        # Grant S3 permissions on all buckets
        for bucket in [self.input_bucket, self.work_bucket, self.models_bucket, self.output_bucket, self.configs_bucket]:
            bucket.grant_read_write(self.task_role)

        # NCore V4 clips are staged into transfer's own input bucket out-of-band
        # by the FiftyOne TransferTrigger operator (_stage_clips_for_transfer);
        # the ECS tasks read only from self.input_bucket (INPUT_BUCKET env). Transfer
        # therefore has no deploy-time dependency on the ncore module. See README
        # "Standalone Deployment".

        # Grant SSM parameter access for HF token
        self.task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    f"arn:aws:ssm:{self.region}:{self.account}:parameter{self.hf_token_param}",
                ],
            )
        )

        # ECS Execution Role - ECR pull + CloudWatch logs
        self.execution_role = iam.Role(
            self,
            "EcsExecutionRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AmazonECSTaskExecutionRolePolicy"
                )
            ],
        )

        # ECS Instance Role - ECS instance registration + SSM + S3
        self.instance_role = iam.Role(
            self,
            "EcsInstanceRole",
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

        # CodeBuild Role - S3 write to models bucket + SSM get HF token
        self.codebuild_role = iam.Role(
            self,
            "CodeBuildRole",
            assumed_by=iam.ServicePrincipal("codebuild.amazonaws.com"),
        )
        # scoped CloudWatch Logs access (was CloudWatchLogsFullAccess managed policy)
        self.codebuild_role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "logs:DescribeLogStreams",
                ],
                resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/codebuild/*"],
            )
        )

        self.models_bucket.grant_read_write(self.codebuild_role)
        self.codebuild_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    f"arn:aws:ssm:{self.region}:{self.account}:parameter{self.hf_token_param}",
                ],
            )
        )

    def _create_transfer1_image_build(self):
        """Create CodeBuild project to build and push Transfer 1 Docker image.

        The Transfer 1 image uses nvcr.io/nvidia/tritonserver as base (~62GB).
        This is too large to build locally via CDK DockerImageAsset.

        Prerequisites:
          NGC API key must be stored in SSM Parameter Store.
          Default path: /idp/credentials/ngc-api-key (override with --context ngc_api_key_param=<path>)
          Required to pull nvcr.io/nvidia/tritonserver base image.

        Auto-triggered on deploy via AwsCustomResource (fire-and-forget).
        """
        # Grant execution role access to pull the Transfer1 ECR image
        self.transfer1_ecr_repo.grant_pull(self.execution_role)

        # CodeBuild role for image build
        build_role = iam.Role(
            self,
            "Transfer1ImageBuildRole",
            assumed_by=iam.ServicePrincipal("codebuild.amazonaws.com"),
        )
        # scoped CloudWatch Logs access (was CloudWatchLogsFullAccess managed policy)
        build_role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "logs:DescribeLogStreams",
                ],
                resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/codebuild/*"],
            )
        )
        self.transfer1_ecr_repo.grant_pull_push(build_role)
        # ecr:GetAuthorizationToken REQUIRES resources=["*"] — it is an
        # account-level operation that does not support resource-level perms.
        # See https://docs.aws.amazon.com/AmazonECR/latest/userguide/security_iam_service-with-iam.html
        build_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ecr:GetAuthorizationToken"],
                resources=["*"],
            )
        )
        # Allow reading NGC API key from SSM
        build_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    f"arn:aws:ssm:{self.region}:{self.account}:parameter{self.ngc_api_key_param}"
                ],
            )
        )
        # Allow reading build context from configs bucket
        self.configs_bucket.grant_read(build_role)

        self.transfer1_image_build_project = codebuild.Project(
            self,
            "Transfer1ImageBuildProject",
            project_name="transfer-transfer1-image-build",
            description="Build and push Transfer 1 multiview Docker image to ECR",
            role=build_role,
            environment=codebuild.BuildEnvironment(
                build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                compute_type=codebuild.ComputeType.X2_LARGE,  # 72 GB disk, 8 vCPU
                # Privileged: required for Docker-in-Docker during container build.
                # CodeBuild runs `docker build` which needs privileged mode to launch the nested daemon.
                # ecr:GetAuthorizationToken is an account-level action with no resource-level form.
                privileged=True,
            ),
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {
                    "pre_build": {
                        "commands": [
                            # Fetch NGC API key from SSM and authenticate to nvcr.io
                            f"export NGC_API_KEY=$(aws ssm get-parameter --name {self.ngc_api_key_param} --with-decryption --query Parameter.Value --output text --region {self.region})",
                            "echo $NGC_API_KEY | docker login nvcr.io --username '$oauthtoken' --password-stdin",
                            # Authenticate to ECR
                            f"aws ecr get-login-password --region {self.region} | docker login --username AWS --password-stdin {self.account}.dkr.ecr.{self.region}.amazonaws.com",
                            "echo 'Pre-build: NGC + ECR auth complete'",
                        ]
                    },
                    "build": {
                        "commands": [
                            # Download build context (Dockerfile + scripts) from S3
                            f"aws s3 cp s3://{self.configs_bucket.bucket_name}/transfer1-build-context/ /tmp/transfer1-build/ --recursive --region {self.region}",
                            "chmod +x /tmp/transfer1-build/*.sh",
                            # Build and push the image
                            "docker build -t transfer-transfer1:latest /tmp/transfer1-build/",
                            f"docker tag transfer-transfer1:latest {self.transfer1_ecr_repo.repository_uri}:latest",
                            f"docker push {self.transfer1_ecr_repo.repository_uri}:latest",
                            "echo 'Transfer1 image pushed to ECR'",
                        ]
                    },
                },
            }),
            timeout=Duration.hours(3),  # tritonserver base pull (~30 min) + build (~30 min)
        )

        # Auto-trigger the image build on deploy (fire-and-forget)
        cr.AwsCustomResource(
            self,
            "Transfer1ImageBuildTrigger",
            on_create=cr.AwsSdkCall(
                service="CodeBuild",
                action="startBuild",
                parameters={"projectName": self.transfer1_image_build_project.project_name},
                physical_resource_id=cr.PhysicalResourceId.of("transfer1-image-build-trigger"),
                output_paths=["build.id"],
            ),
            policy=cr.AwsCustomResourcePolicy.from_sdk_calls(
                resources=[self.transfer1_image_build_project.project_arn],
            ),
        )

    def _create_model_bootstrap(self):
        """Create CodeBuild Custom Resource for HF model bootstrap."""
        # CodeBuild project
        bootstrap_project = codebuild.Project(
            self,
            "ModelBootstrapProject",
            project_name="transfer-model-bootstrap",
            description="Download HuggingFace model checkpoints to S3 in HF cache format",
            role=self.codebuild_role,
            environment=codebuild.BuildEnvironment(
                build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                compute_type=codebuild.ComputeType.LARGE,  # 8 vCPU for parallel downloads
            ),
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {
                    "install": {
                        "runtime-versions": {"python": "3.11"},
                        "commands": [
                            "python -m pip install --upgrade pip",
                            "pip install 'huggingface_hub>=0.25.0'",
                        ],
                    },
                    "build": {
                        "commands": [
                            f"export HF_TOKEN=$(aws ssm get-parameter --name {self.hf_token_param} --with-decryption --query Parameter.Value --output text --region {self.region})",
                            # Download to standard HF hub cache format so runtime can
                            # sync from S3 → local $HF_HOME and cosmos code finds models
                            # without re-downloading from HuggingFace.
                            "export HF_HOME=/tmp/hf-home",
                            "mkdir -p $HF_HOME",
                            # Download each model one at a time to avoid disk full.
                            # huggingface-cli download produces standard cache layout:
                            #   $HF_HOME/hub/models--<org>--<model>/snapshots/<rev>/...
                            *[line for model in HF_MODELS + HF_MODELS_T1 for line in [
                                f"echo '=== Downloading {model} ==='",
                                f"huggingface-cli download {model}",
                                # Sync this model's cache to S3 then clear local to save disk
                                f"aws s3 sync $HF_HOME/hub/ s3://{self.models_bucket.bucket_name}/hub/ --region {self.region} --size-only",
                                f"rm -rf $HF_HOME/hub/models--{model.replace('/', '--')}/blobs",
                            ]],
                            # Final verification
                            f"echo '=== Models in S3 ===' && aws s3 ls s3://{self.models_bucket.bucket_name}/hub/ --region {self.region}",
                        ],
                    },
                },
            }),
            timeout=Duration.minutes(90),  # Large models take time
        )

        # Auto-trigger model bootstrap on deploy (fire-and-forget)
        cr.AwsCustomResource(
            self,
            "ModelBootstrapTrigger",
            on_create=cr.AwsSdkCall(
                service="CodeBuild",
                action="startBuild",
                parameters={"projectName": bootstrap_project.project_name},
                physical_resource_id=cr.PhysicalResourceId.of("model-bootstrap-trigger"),
                output_paths=["build.id"],
            ),
            policy=cr.AwsCustomResourcePolicy.from_sdk_calls(
                resources=[bootstrap_project.project_arn],
            ),
        )

    def _create_gpu_clusters(self):
        """Create ECS GPU clusters using shared GPUCluster construct.

        Replaces ~120 lines of manual _create_capacity_provider() code with
        the shared GPUCluster construct per §7.3.
        """
        # Single-view cluster: g7e (1× B200) for Transfer 2.5 — spot only
        # On-demand g7e capacity is unavailable in us-east-2; spot is required.
        self.singleview_cluster = GPUCluster(
            self,
            "SingleViewCluster",
            instance_types=["g7e.2xlarge", "g7e.4xlarge", "g7e.8xlarge"],
            min_capacity=0,
            max_capacity=self.max_gpu_instances,
            use_mixed_instances=True,
            on_demand_percentage=0,  # 100% spot — on-demand g7e unavailable in us-east-2
            vpc=self.vpc,
        )

        # Multiview T1 cluster: g6e (1× L40S, 48GB VRAM) for Transfer 1
        # g6e.4xlarge has 128GB RAM — fits T5-11b (43GB) + model weights
        self.multiview_t1_cluster = GPUCluster(
            self,
            "MultiviewT1Cluster",
            instance_types=["g6e.4xlarge", "g6e.8xlarge", "g6e.16xlarge"],
            min_capacity=0,
            max_capacity=self.max_gpu_instances,
            use_mixed_instances=True,
            vpc=self.vpc,
        )

    def _create_task_definitions(self):
        """Create ECS task definitions for preprocess, inference, transfer1, trim, split_trim, concat."""
        # Log Group
        self.task_log_group = logs.LogGroup(
            self,
            "TaskLogGroup",
            removal_policy=self.removal_policy,
            retention=logs.RetentionDays.ONE_MONTH,
        )

        # Docker images built from assets
        self.preprocess_image = ecr_assets.DockerImageAsset(
            self, "PreprocessImage", directory=PREPROCESS_DIR
        )

        self.inference_image = ecr_assets.DockerImageAsset(
            self, "InferenceImage", directory=INFERENCE_DIR
        )

        # Transfer1 image is NOT built locally via DockerImageAsset.
        # The tritonserver base is ~62GB - too large for local Docker builds.
        # Instead: a CodeBuild project builds + pushes to a dedicated ECR repo.
        self.transfer1_ecr_repo = ecr.Repository(
            self,
            "Transfer1EcrRepo",
            repository_name="transfer-transfer1",
            removal_policy=self.removal_policy,
            empty_on_delete=self.auto_delete,
        )
        self._create_transfer1_image_build()

        self.trim_image = ecr_assets.DockerImageAsset(
            self, "TrimImage", directory=TRIM_DIR
        )

        self.split_trim_image = ecr_assets.DockerImageAsset(
            self, "SplitTrimImage", directory=SPLIT_TRIM_DIR
        )

        self.concat_image = ecr_assets.DockerImageAsset(
            self, "ConcatImage", directory=CONCAT_DIR
        )

        # Preprocess Task Definition (Fargate)
        self.preprocess_task_def = ecs.FargateTaskDefinition(
            self,
            "PreprocessTaskDef",
            cpu=4096,  # 4 vCPU
            memory_limit_mib=16384,  # 16GB RAM
            task_role=self.task_role,
            execution_role=self.execution_role,
        )

        self.preprocess_task_def.add_container(
            "preprocess",
            image=ecs.ContainerImage.from_docker_image_asset(self.preprocess_image),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="transfer-preprocess",
                log_group=self.task_log_group,
            ),
            environment={
                "AWS_DEFAULT_REGION": self.region,
            },
        )

        # Inference Task Definition (EC2) — Transfer 2.5 single-view
        self.inference_task_def = ecs.Ec2TaskDefinition(
            self,
            "InferenceTaskDef",
            network_mode=ecs.NetworkMode.HOST,
            task_role=self.task_role,
            execution_role=self.execution_role,
        )

        self.inference_task_def.add_container(
            "inference",
            image=ecs.ContainerImage.from_docker_image_asset(self.inference_image),
            gpu_count=1,
            memory_limit_mib=30000,  # 30GB RAM
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="transfer-inference",
                log_group=self.task_log_group,
            ),
            environment={
                "AWS_DEFAULT_REGION": self.region,
                "HF_TOKEN_PARAM": self.hf_token_param,
            },
            linux_parameters=ecs.LinuxParameters(
                self, "InferenceLinuxParams",
                shared_memory_size=8192,
                init_process_enabled=True,
            ),
            # Privileged: required for FUSE mount-s3 in ECS tasks. mount-s3 uses libfuse
            # which needs CAP_SYS_ADMIN — on ECS Fargate only full privileged works.
            # GPU+FUSE workloads on ECS require privileged=True; no less-privileged alternative today.
            # ecr:GetAuthorizationToken is an account-level action with no resource-level form.
            privileged=True,
        )

        # Transfer 1 Multiview Task Definition (EC2, g6e)
        self.transfer1_task_def = ecs.Ec2TaskDefinition(
            self,
            "Transfer1TaskDef",
            network_mode=ecs.NetworkMode.HOST,
            task_role=self.task_role,
            execution_role=self.execution_role,
        )

        self.transfer1_task_def.add_container(
            "transfer1",
            image=ecs.ContainerImage.from_ecr_repository(
                self.transfer1_ecr_repo, tag="latest"
            ),
            gpu_count=1,
            memory_limit_mib=100000,  # 100GB RAM (g6e.4xlarge has 128GB; leaves ~28GB headroom for OS/ECS)
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="transfer-transfer1",
                log_group=self.task_log_group,
            ),
            environment={
                "AWS_DEFAULT_REGION": self.region,
                "HF_TOKEN_PARAM": self.hf_token_param,
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "TOKENIZERS_PARALLELISM": "false",
            },
            linux_parameters=ecs.LinuxParameters(
                self, "Transfer1LinuxParams",
                shared_memory_size=8192,
                init_process_enabled=True,
            ),
            # Privileged: required for FUSE mount-s3 in ECS tasks. mount-s3 uses libfuse
            # which needs CAP_SYS_ADMIN — on ECS Fargate only full privileged works.
            # GPU+FUSE workloads on ECS require privileged=True; no less-privileged alternative today.
            # ecr:GetAuthorizationToken is an account-level action with no resource-level form.
            privileged=True,
        )

        # Trim Task Definition (Fargate) — ffmpeg trim + downscale
        self.trim_task_def = ecs.FargateTaskDefinition(
            self,
            "TrimTaskDef",
            cpu=2048,  # 2 vCPU
            memory_limit_mib=4096,  # 4GB RAM
            task_role=self.task_role,
            execution_role=self.execution_role,
        )

        self.trim_task_def.add_container(
            "trim",
            image=ecs.ContainerImage.from_docker_image_asset(self.trim_image),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="transfer-trim",
                log_group=self.task_log_group,
            ),
            environment={
                "AWS_DEFAULT_REGION": self.region,
            },
        )

        # Split+Trim Task Definition (Fargate) — split 160f→2×80f, subsample 80→57
        self.split_trim_task_def = ecs.FargateTaskDefinition(
            self,
            "SplitTrimTaskDef",
            cpu=2048,  # 2 vCPU
            memory_limit_mib=4096,  # 4GB RAM
            task_role=self.task_role,
            execution_role=self.execution_role,
        )

        self.split_trim_task_def.add_container(
            "split_trim",
            image=ecs.ContainerImage.from_docker_image_asset(self.split_trim_image),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="transfer-split-trim",
                log_group=self.task_log_group,
            ),
            environment={
                "AWS_DEFAULT_REGION": self.region,
            },
        )

        # Concat Task Definition (Fargate) — ffmpeg concat chunkA + chunkB
        self.concat_task_def = ecs.FargateTaskDefinition(
            self,
            "ConcatTaskDef",
            cpu=2048,  # 2 vCPU
            memory_limit_mib=4096,  # 4GB RAM
            task_role=self.task_role,
            execution_role=self.execution_role,
        )

        self.concat_task_def.add_container(
            "concat",
            image=ecs.ContainerImage.from_docker_image_asset(self.concat_image),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="transfer-concat",
                log_group=self.task_log_group,
            ),
            environment={
                "AWS_DEFAULT_REGION": self.region,
            },
        )

    def _create_state_machine(self):
        """Create Step Functions state machine — V6 unified parametric flow.

        Single SFN with 2 Choice nodes (IsMultiview, NeedsChunking) instead of
        3 separate mode branches. Input format:
          {clip_ids, weather_variants, multiview, duration_sec, num_steps,
           guidance, seed, num_input_frames}
        """
        # Helper function to create ECS tasks
        def make_ecs_task(
            task_id,
            task_def,
            launch_target,
            cluster,
            timeout_minutes=60,
            extra_env=None,
            include_weather=True,
            retry_max_attempts=4,
            retry_interval_seconds=300,
            retry_backoff_rate=2.0,
            heartbeat_minutes=None,
            chunk_value=None,
        ):
            env = [
                tasks.TaskEnvironmentVariable(name="CLIP_ID", value=sfn.JsonPath.string_at("$.clip_id")),
                tasks.TaskEnvironmentVariable(name="MULTIVIEW", value=sfn.JsonPath.string_at("States.Format('{}', $.multiview)")),
                tasks.TaskEnvironmentVariable(name="DURATION_SEC", value=sfn.JsonPath.string_at("States.Format('{}', $.duration_sec)")),
                tasks.TaskEnvironmentVariable(name="NUM_INPUT_FRAMES", value=sfn.JsonPath.string_at("States.Format('{}', $.num_input_frames)")),
                tasks.TaskEnvironmentVariable(name="NUM_STEPS", value=sfn.JsonPath.string_at("States.Format('{}', $.num_steps)")),
                tasks.TaskEnvironmentVariable(name="GUIDANCE", value=sfn.JsonPath.string_at("States.Format('{}', $.guidance)")),
                tasks.TaskEnvironmentVariable(name="SEED", value=sfn.JsonPath.string_at("States.Format('{}', $.seed)")),
                # Bucket names — all via self.*_bucket.bucket_name (no hardcoded names)
                tasks.TaskEnvironmentVariable(name="INPUT_BUCKET", value=self.input_bucket.bucket_name),
                tasks.TaskEnvironmentVariable(name="WORK_BUCKET", value=self.work_bucket.bucket_name),
                tasks.TaskEnvironmentVariable(name="MODELS_BUCKET", value=self.models_bucket.bucket_name),
                tasks.TaskEnvironmentVariable(name="OUTPUT_BUCKET", value=self.output_bucket.bucket_name),
                tasks.TaskEnvironmentVariable(name="CONFIGS_BUCKET", value=self.configs_bucket.bucket_name),
            ]
            if include_weather:
                env.append(tasks.TaskEnvironmentVariable(name="WEATHER_VARIANT", value=sfn.JsonPath.string_at("$.weather")))
            if chunk_value:
                env.append(tasks.TaskEnvironmentVariable(name="CHUNK", value=chunk_value))
            if extra_env:
                env.extend(extra_env)

            # Configure subnets for Fargate tasks (need public subnets with public IP)
            extra_props = {}
            if isinstance(launch_target, tasks.EcsFargateLaunchTarget):
                extra_props.update({
                    "subnets": ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
                    "assign_public_ip": True,
                })

            task = tasks.EcsRunTask(
                self,
                task_id,
                cluster=cluster,
                task_definition=task_def,
                launch_target=launch_target,
                container_overrides=[
                    tasks.ContainerOverride(
                        container_definition=task_def.default_container,
                        environment=env,
                    )
                ],
                integration_pattern=sfn.IntegrationPattern.RUN_JOB,
                result_path=sfn.JsonPath.DISCARD,
                task_timeout=sfn.Timeout.duration(Duration.minutes(timeout_minutes)),
                **({"heartbeat_timeout": sfn.Timeout.duration(Duration.minutes(heartbeat_minutes))} if heartbeat_minutes else {}),
                **extra_props,
            )

            # Add retry for ECS failures
            task.add_retry(
                errors=["States.TaskFailed", "ECS.InvalidParameterException"],
                max_attempts=retry_max_attempts,
                interval=Duration.seconds(retry_interval_seconds),
                backoff_rate=retry_backoff_rate,
            )

            return task

        # ── Shared launch targets ─────────────────────────────────────────
        fargate_target = tasks.EcsFargateLaunchTarget(
            platform_version=ecs.FargatePlatformVersion.LATEST,
        )

        singleview_ec2_target = tasks.EcsEc2LaunchTarget(
            placement_strategies=[ecs.PlacementStrategy.packed_by_memory()],
            capacity_provider_options=tasks.CapacityProviderOptions.custom([
                ecs.CapacityProviderStrategy(
                    capacity_provider=self.singleview_cluster.capacity_provider.capacity_provider_name,
                    weight=1,
                    base=1,
                )
            ]),
        )

        transfer1_ec2_target = tasks.EcsEc2LaunchTarget(
            placement_strategies=[ecs.PlacementStrategy.packed_by_memory()],
            capacity_provider_options=tasks.CapacityProviderOptions.custom([
                ecs.CapacityProviderStrategy(
                    capacity_provider=self.multiview_t1_cluster.capacity_provider.capacity_provider_name,
                    weight=1,
                    base=1,
                )
            ]),
        )

        # ── Input validation ──────────────────────────────────────────────
        invalid_input = sfn.Fail(
            self, "InvalidInput",
            error="InvalidInput",
            cause="duration_sec must be 4-10; multiview=true requires duration_sec >= 4",
        )

        # ── Preprocess task (Fargate) — no weather variant ────────────────
        preprocess_task = make_ecs_task(
            "PreprocessClip",
            self.preprocess_task_def,
            fargate_target,
            cluster=self.singleview_cluster.cluster,
            timeout_minutes=30,
            include_weather=False,
        )

        # ── T2.5 SV Inference (EC2 g7e) ──────────────────────────────────
        sv_inference_task = make_ecs_task(
            "SVInference",
            self.inference_task_def,
            singleview_ec2_target,
            cluster=self.singleview_cluster.cluster,
            timeout_minutes=120,
        )

        # ── Non-chunked MV path: Trim → T1 T2W ──────────────────────────
        trim_task = make_ecs_task(
            "TrimAndDownscale",
            self.trim_task_def,
            tasks.EcsFargateLaunchTarget(
                platform_version=ecs.FargatePlatformVersion.LATEST,
            ),
            cluster=self.singleview_cluster.cluster,
            timeout_minutes=10,
        )

        t1_single = make_ecs_task(
            "Transfer1T2W",
            self.transfer1_task_def,
            transfer1_ec2_target,
            cluster=self.multiview_t1_cluster.cluster,
            timeout_minutes=120,
            retry_max_attempts=5,
            retry_interval_seconds=300,
            retry_backoff_rate=1.5,
        )

        # ── Chunked MV path: SplitTrim → T1 ChunkA → T1 ChunkB → Concat ─
        split_trim_task = make_ecs_task(
            "SplitTrim",
            self.split_trim_task_def,
            fargate_target,
            cluster=self.singleview_cluster.cluster,
            timeout_minutes=15,
        )

        t1_chunk_a = make_ecs_task(
            "Transfer1ChunkA",
            self.transfer1_task_def,
            tasks.EcsEc2LaunchTarget(
                placement_strategies=[ecs.PlacementStrategy.packed_by_memory()],
                capacity_provider_options=tasks.CapacityProviderOptions.custom([
                    ecs.CapacityProviderStrategy(
                        capacity_provider=self.multiview_t1_cluster.capacity_provider.capacity_provider_name,
                        weight=1, base=1,
                    )
                ]),
            ),
            cluster=self.multiview_t1_cluster.cluster,
            timeout_minutes=120,
            retry_max_attempts=5,
            retry_interval_seconds=300,
            retry_backoff_rate=1.5,
            chunk_value="chunkA",
        )

        # ChunkB: V2W mode, conditioned on ChunkA output
        chunk_a_condition_path = sfn.JsonPath.string_at(
            f"States.Format('s3://{self.output_bucket.bucket_name}/{{}}/{{}}/chunkA/multiview_{{}}.mp4', $.clip_id, $.weather, $.weather)"
        )
        t1_chunk_b = make_ecs_task(
            "Transfer1ChunkB",
            self.transfer1_task_def,
            tasks.EcsEc2LaunchTarget(
                placement_strategies=[ecs.PlacementStrategy.packed_by_memory()],
                capacity_provider_options=tasks.CapacityProviderOptions.custom([
                    ecs.CapacityProviderStrategy(
                        capacity_provider=self.multiview_t1_cluster.capacity_provider.capacity_provider_name,
                        weight=1, base=1,
                    )
                ]),
            ),
            cluster=self.multiview_t1_cluster.cluster,
            timeout_minutes=120,
            retry_max_attempts=5,
            retry_interval_seconds=300,
            retry_backoff_rate=1.5,
            chunk_value="chunkB",
            extra_env=[
                tasks.TaskEnvironmentVariable(name="V2W_MODE", value="true"),
                tasks.TaskEnvironmentVariable(
                    name="NUM_INPUT_FRAMES",
                    value=sfn.JsonPath.string_at("States.Format('{}', $.num_input_frames)"),
                ),
                tasks.TaskEnvironmentVariable(name="INITIAL_CONDITION_VIDEO", value=chunk_a_condition_path),
            ],
        )

        concat_task = make_ecs_task(
            "ConcatChunks",
            self.concat_task_def,
            tasks.EcsFargateLaunchTarget(
                platform_version=ecs.FargatePlatformVersion.LATEST,
            ),
            cluster=self.singleview_cluster.cluster,
            timeout_minutes=15,
        )

        # ── Failure handling ──────────────────────────────────────────────
        clip_failed = sfn.Pass(self, "ClipFailed", comment="Clip processing failed")
        weather_failed = sfn.Pass(self, "WeatherFailed", comment="Weather variant failed")

        preprocess_task.add_catch(clip_failed, errors=["States.ALL"], result_path="$.error_info")
        sv_inference_task.add_catch(weather_failed, errors=["States.ALL"], result_path="$.error_info")
        trim_task.add_catch(weather_failed, errors=["States.ALL"], result_path="$.error_info")
        t1_single.add_catch(weather_failed, errors=["States.ALL"], result_path="$.error_info")
        split_trim_task.add_catch(weather_failed, errors=["States.ALL"], result_path="$.error_info")
        t1_chunk_a.add_catch(weather_failed, errors=["States.ALL"], result_path="$.error_info")
        t1_chunk_b.add_catch(weather_failed, errors=["States.ALL"], result_path="$.error_info")
        concat_task.add_catch(weather_failed, errors=["States.ALL"], result_path="$.error_info")

        # ── Build chains ──────────────────────────────────────────────────
        # Non-chunked MV path: Trim → T1 T2W
        non_chunked_mv = trim_task.next(t1_single)

        # Chunked MV path: SplitTrim → T1 ChunkA → T1 ChunkB → Concat
        chunked_mv = split_trim_task.next(t1_chunk_a).next(t1_chunk_b).next(concat_task)

        # SV-only done (no further processing needed)
        sv_done = sfn.Pass(self, "SVDone", comment="Single-view output complete")

        # Choice 2: NeedsChunking? (duration_sec > 5)
        needs_chunking = sfn.Choice(self, "NeedsChunking")
        needs_chunking.when(
            sfn.Condition.number_greater_than("$.duration_sec", 5),
            chunked_mv,
        ).otherwise(non_chunked_mv)

        # Choice 1: IsMultiview?
        is_multiview = sfn.Choice(self, "IsMultiview")
        is_multiview.when(
            sfn.Condition.boolean_equals("$.multiview", True),
            needs_chunking,
        ).otherwise(sv_done)

        # Weather chain inside Map: T2.5 SV → IsMultiview choice
        weather_chain = sv_inference_task.next(is_multiview)

        # ── Single unified weather Map ────────────────────────────────────
        weather_map = sfn.Map(
            self,
            "ProcessWeathers",
            items_path="$.weather_variants",
            max_concurrency=self.max_gpu_instances,
            result_path="$.weather_results",
            item_selector={
                "clip_id.$": "$.clip_id",
                "weather.$": "$$.Map.Item.Value",
                "multiview.$": "$.multiview",
                "duration_sec.$": "$.duration_sec",
                "num_input_frames.$": "$.num_input_frames",
                "num_steps.$": "$.num_steps",
                "guidance.$": "$.guidance",
                "seed.$": "$.seed",
            },
        )
        weather_map.item_processor(weather_chain)

        # Per-clip chain: Preprocess → Weather Map
        clip_chain = preprocess_task.next(weather_map)

        # Top-level Map over clip_ids
        clips_map = sfn.Map(
            self,
            "ProcessClips",
            items_path="$.clip_ids",
            max_concurrency=self.max_gpu_instances,
            result_path="$.clip_results",
            item_selector={
                "clip_id.$": "$$.Map.Item.Value",
                "weather_variants.$": "$.weather_variants",
                "multiview.$": "$.multiview",
                "duration_sec.$": "$.duration_sec",
                "num_input_frames.$": "$.num_input_frames",
                "num_steps.$": "$.num_steps",
                "guidance.$": "$.guidance",
                "seed.$": "$.seed",
            },
        )
        clips_map.item_processor(clip_chain)

        # Input validation: duration_sec > 10 or (multiview && duration_sec < 4) → Fail
        validate_input = sfn.Choice(self, "ValidateInput")
        validate_input.when(
            sfn.Condition.number_greater_than("$.duration_sec", 10),
            invalid_input,
        ).when(
            sfn.Condition.and_(
                sfn.Condition.boolean_equals("$.multiview", True),
                sfn.Condition.number_less_than("$.duration_sec", 4),
            ),
            invalid_input,
        ).otherwise(clips_map)

        # State Machine
        sfn_log_group = logs.LogGroup(
            self,
            "SfnLogGroup",
            removal_policy=self.removal_policy,
            retention=logs.RetentionDays.ONE_MONTH,
        )

        self.state_machine = sfn.StateMachine(
            self,
            "TransferPipeline",
            state_machine_name="idp-transfer-pipeline",
            definition_body=sfn.DefinitionBody.from_chainable(validate_input),
            timeout=Duration.hours(24),
            logs=sfn.LogOptions(
                destination=sfn_log_group,
                level=sfn.LogLevel.ALL,
            ),
        )

    def _create_notifications(self):
        """Create SNS topic for pipeline notifications."""
        self.notification_topic = sns.Topic(
            self,
            "PipelineNotifications",
            topic_name="transfer-pipeline-notifications",
            display_name="Transfer Pipeline v6",
        )

        # R1 P0: email from CDK context — no hardcoded email address
        if self.notification_email:
            self.notification_topic.add_subscription(
                sns_subs.EmailSubscription(self.notification_email)
            )

        # EventBridge rule: SFN execution status changes → SNS
        events.Rule(
            self,
            "PipelineStateChangeRule",
            rule_name="transfer-pipeline-state-change",
            description="Notify on Transfer pipeline success/failure",
            event_pattern=events.EventPattern(
                source=["aws.states"],
                detail_type=["Step Functions Execution Status Change"],
                detail={
                    "stateMachineArn": [self.state_machine.state_machine_arn],
                    "status": ["SUCCEEDED", "FAILED", "TIMED_OUT", "ABORTED"],
                },
            ),
            targets=[events_targets.SnsTopic(self.notification_topic)],
        )

    def _create_ssm_outputs(self):
        """Publish SSM parameters for cross-stack integration via SSMRegistry.

        R3 P0: All cross-stack outputs use SSMRegistry.publish() under /idp/transfer/*.
        Replaces legacy /r2r/pipeline/* paths.
        """
        SSMRegistry.publish(
            self,
            "/idp/transfer/state-machine-arn",
            self.state_machine.state_machine_arn,
            "Transfer Pipeline v6 SFN ARN for external triggering",
        )

        SSMRegistry.publish(
            self,
            "/idp/transfer/output-bucket",
            self.output_bucket.bucket_name,
            "Transfer pipeline output bucket name",
        )

        SSMRegistry.publish(
            self,
            "/idp/transfer/input-bucket",
            self.input_bucket.bucket_name,
            "Transfer pipeline input bucket name (NCore clips)",
        )

        SSMRegistry.publish(
            self,
            "/idp/transfer/model-bucket",
            self.models_bucket.bucket_name,
            "Transfer pipeline model bucket name",
        )

        SSMRegistry.publish(
            self,
            "/idp/transfer/configs-bucket",
            self.configs_bucket.bucket_name,
            "Transfer pipeline configs bucket name (weather prompts)",
        )

        SSMRegistry.publish(
            self,
            "/idp/transfer/work-bucket",
            self.work_bucket.bucket_name,
            "Transfer pipeline work bucket name (preprocessed clips)",
        )

        SSMRegistry.publish(
            self,
            "/idp/transfer/cluster-name",
            self.singleview_cluster.cluster.cluster_name,
            "Transfer pipeline primary ECS cluster name",
        )

        SSMRegistry.publish(
            self,
            "/idp/transfer/cluster-name-multiview-t1",
            self.multiview_t1_cluster.cluster.cluster_name,
            "Transfer pipeline multiview-t1 ECS cluster name",
        )

        # CloudFormation Outputs
        cdk.CfnOutput(self, "StateMachineArn", value=self.state_machine.state_machine_arn)
        cdk.CfnOutput(self, "ClusterName", value=self.singleview_cluster.cluster.cluster_name)
        cdk.CfnOutput(self, "MultiviewT1ClusterName", value=self.multiview_t1_cluster.cluster.cluster_name)
        cdk.CfnOutput(self, "InputBucketName", value=self.input_bucket.bucket_name)
        cdk.CfnOutput(self, "WorkBucketName", value=self.work_bucket.bucket_name)
        cdk.CfnOutput(self, "OutputBucketName", value=self.output_bucket.bucket_name)
        cdk.CfnOutput(self, "ModelsBucketName", value=self.models_bucket.bucket_name)
        cdk.CfnOutput(self, "ConfigsBucketName", value=self.configs_bucket.bucket_name)
        cdk.CfnOutput(self, "NotificationTopicArn", value=self.notification_topic.topic_arn)
