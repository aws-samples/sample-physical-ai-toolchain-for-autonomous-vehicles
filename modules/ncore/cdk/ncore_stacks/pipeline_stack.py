"""
NCore Pipeline Stack — Step Functions + Fargate conversion pipeline.

Converts PhysicalAI-AV clips to NCore V4 format using:
  - ECS Fargate tasks for convert (4vCPU/16GB/30GB) and validate (2vCPU/8GB/21GB)
  - Step Functions state machine with Map state for parallel clip processing
  - Lambda for indexing results into OpenSearch Serverless

State machine flow:
  Full-pipeline (default):  Resolve → Map(resolved_clips) → [ Convert → Validate ] → Index Lambda
  Standalone (ncore_standalone=true):  Map(resolved_clips) → [ Convert → Validate ]
    (caller supplies pre-resolved clips; no Resolve/Index Lambdas, no AOSS dependency)

Cross-stack contract (SSM params — migrated to /idp/ prefix per Phase 3):
  READ  /idp/curate/aoss-collection-arn    ← full mode only (Resolve/Index Lambdas)
  READ  /idp/curate/aoss-endpoint          ← full mode only
  READ  /idp/curate/aoss-index-metadata    ← full mode only
  READ  /idp/curate/aoss-index-ncore       ← full mode only
  WRITE /idp/ncore/input-bucket            ← §5.5 module-owned input bucket (dataset/ + curate-meta/ prefixes)
  WRITE /idp/ncore/state-machine-arn       ← replaces /ncore/pipeline/state-machine-arn
  WRITE /idp/ncore/output-bucket           ← replaces /shared/ncore-output-bucket-name
  WRITE /idp/ncore/index-lambda-role-arn   ← replaces /shared/ncore-index-lambda-role-arn
  WRITE /idp/ncore/resolve-lambda-role-arn ← replaces /shared/ncore-resolve-lambda-role-arn
"""
import json
import os

import aws_cdk as cdk
from aws_cdk import (
    Duration,
    aws_ec2 as ec2,
    aws_ecr_assets as ecr_assets,
    aws_ecs as ecs,
    aws_iam as iam,
    aws_lambda as _lambda,
    aws_logs as logs,
    aws_opensearchserverless as aoss_cfn,
    aws_s3 as s3,
    aws_stepfunctions as sfn,
    aws_stepfunctions_tasks as tasks,
)
from constructs import Construct
from idp_constructs import SSMRegistry, Tags, build_replication_config

# ── Constants (immutable logical identifiers — not deployment coordinates) ──
AOSS_COLLECTION_NAME = "av-search-v2"   # logical name of the AOSS collection
# ── Asset paths ──────────────────────────────────────────────────────────
PIPELINE_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "pipeline")
LAMBDA_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "lambda_index")
LAMBDA_RESOLVE_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "lambda_resolve")
DEPS_LAYER_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "deps_layer")


class NcorePipelineStack(cdk.Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ── Tags (Phase 3: validation deploy) ────────────────────────────
        Tags.apply(self, module="ncore", stage="validation", environment=environment)

        # ── Shared Lambda Layer (opensearch-py + requests-aws4auth) ──────
        # Only the Resolve/Index Lambdas use this; created inside the
        # full-pipeline block below so standalone mode skips Docker bundling.
        # ── Standalone mode switch ───────────────────────────────────────
        # "ncore_standalone=true": deploy NCore as a fully independent conversion
        # engine with NO curate/AOSS dependency. In this mode the Resolve and Index
        # Lambdas, the AOSS access policy, and all /idp/curate/* reads are skipped;
        # the state machine is just Map[Convert -> Validate], and the caller supplies
        # already-resolved clips (clip_id/source_clip_id/seek_sec/duration_sec).
        # Default (unset/false): full-pipeline mode, unchanged — reads curate AOSS.
        _standalone = self.node.try_get_context("ncore_standalone") in ("true", "1", True)

        # ── SSM: cross-stack coordinates (deploy-time resolution) ────────
        # AOSS coordinates are only needed for the Resolve/Index Lambdas (full mode).
        if not _standalone:
            # Replaces /shared/aoss-collection-arn per Phase 3 SSM migration
            aoss_collection_arn = SSMRegistry.get(self, "/idp/curate/aoss-collection-arn")
            # Replaces /shared/aoss-collection-endpoint per Phase 3 SSM migration
            aoss_endpoint = SSMRegistry.get(self, "/idp/curate/aoss-endpoint")
            # Replaces /shared/aoss-index-metadata per Phase 3 SSM migration
            aoss_index_metadata = SSMRegistry.get(self, "/idp/curate/aoss-index-metadata")
            # Replaces /shared/aoss-index-ncore per Phase 3 SSM migration
            aoss_index_ncore = SSMRegistry.get(self, "/idp/curate/aoss-index-ncore")

        # ── VPC ───────────────────────────────────────────────────────────
        vpc = ec2.Vpc.from_lookup(self, "DefaultVpc", is_default=True)

        # ── Input bucket: curate-source (shared) or standalone ────────────
        # Context "ncore_input_source":
        #   "curate" (default): NCore reads directly from curate's source bucket.
        #     No data copy needed — zero duplication for 32GB+ lidar files.
        #     DATASET_PREFIX="" (data lives at root: camera/, lidar/, etc.)
        #   "standalone": NCore creates its own input bucket. Customer populates
        #     it under dataset/ prefix. DATASET_PREFIX="dataset/"
        # ncore_standalone=true forces the standalone input bucket (no curate read).
        _input_source = self.node.try_get_context("ncore_input_source") or "curate"
        if _standalone:
            _input_source = "standalone"

        if _input_source == "curate":
            # Shared mode: read directly from curate source bucket
            input_bucket_name = SSMRegistry.get(self, "/idp/curate/source-bucket")
            input_bucket = s3.Bucket.from_bucket_name(self, "InputBucketRef", input_bucket_name)
            dataset_prefix = ""  # data at root in curate-source
        else:
            # Standalone mode: module-owned input bucket
            _remove_inputs = self.node.try_get_context("remove_inputs_bucket") in ("true", "1", True)
            input_bucket = s3.Bucket(
                self, "InputBucket",
                bucket_name=f"idp-ncore-input-{self.account}-{self.region}",
                versioned=True,
                removal_policy=cdk.RemovalPolicy.DESTROY if _remove_inputs else cdk.RemovalPolicy.RETAIN,
                auto_delete_objects=_remove_inputs,
                block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                encryption=s3.BucketEncryption.S3_MANAGED,
            )
            input_bucket_name = input_bucket.bucket_name
            dataset_prefix = "dataset/"

        # ── S3 output bucket (CDK-managed, pipeline writes here) ─────────
        # Default: RETAIN (safe). Pass --context remove_outputs_bucket=true to
        # cdk destroy to empty + delete the bucket (e.g. full teardown).
        _remove_outputs = self.node.try_get_context("remove_outputs_bucket") in ("true", "1", True)
        output_bucket = s3.Bucket(
            self,
            "OutputBucket",
            bucket_name=f"idp-ncore-output-{self.account}-{self.region}",
            versioned=True,
            removal_policy=cdk.RemovalPolicy.DESTROY if _remove_outputs else cdk.RemovalPolicy.RETAIN,
            auto_delete_objects=_remove_outputs,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # ── S3 Replication (§5.5: NCore output → downstream module inputs) ─
        # Context: list of SSM paths for destination bucket names.
        # Example: ["/idp/fiftyone/input-bucket"]
        # dev_mode: when True (default), Fargate tasks get public IPs for
        # easy egress without NAT; when False (--context dev_mode=false),
        # tasks run in private subnets requiring a VPC with NAT gateway.
        _dev_mode_raw = self.node.try_get_context("dev_mode")
        dev_mode = str(_dev_mode_raw).lower() not in ("false", "0") if _dev_mode_raw is not None else True
        _subnet_type = ec2.SubnetType.PUBLIC if dev_mode else ec2.SubnetType.PRIVATE_WITH_EGRESS

        _repl_ssm_paths = self.node.try_get_context("replication_destinations") or []
        if _repl_ssm_paths:
            _repl_dests = []
            for ssm_path in _repl_ssm_paths:
                dest_name = SSMRegistry.get(self, ssm_path)
                _repl_dests.append({
                    "bucket_arn": f"arn:aws:s3:::{dest_name}",
                    "ssm_path": ssm_path,
                })
            repl_role, repl_config = build_replication_config(
                self, output_bucket, _repl_dests,
            )
            output_bucket.node.default_child.replication_configuration = repl_config
            SSMRegistry.publish(
                self,
                "/idp/ncore/replication-role-arn",
                repl_role.role_arn,
                "S3 CRR role ARN — destination buckets must grant this principal",
            )

        # ── Docker image (single image for both convert + validate tasks) ─
        docker_image = ecr_assets.DockerImageAsset(
            self, "PipelineImage", directory=PIPELINE_DIR
        )
        container_image = ecs.ContainerImage.from_docker_image_asset(docker_image)

        # ── ECS Cluster ───────────────────────────────────────────────────
        cluster = ecs.Cluster(
            self, "PipelineCluster", vpc=vpc, cluster_name="ncore-pipeline"
        )

        # ── Shared Fargate Task Role ──────────────────────────────────────
        fargate_task_role = iam.Role(
            self,
            "FargateTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="NCore pipeline Fargate task: S3 read/write + SSM",
        )
        input_bucket.grant_read(fargate_task_role)            # §5.5: read from module-owned input bucket
        output_bucket.grant_read_write(fargate_task_role)     # output: read+write
        # ── Shared log group for Fargate tasks ───────────────────────────
        task_log_group = logs.LogGroup(
            self,
            "TaskLogGroup",
            removal_policy=cdk.RemovalPolicy.DESTROY,
            retention=logs.RetentionDays.ONE_WEEK,
        )

        # ── Convert Task Definition: 4 vCPU / 16 GB / 30 GB ephemeral ───
        convert_task_def = ecs.FargateTaskDefinition(
            self,
            "ConvertTaskDef",
            cpu=4096,
            memory_limit_mib=16384,
            ephemeral_storage_gib=30,
            task_role=fargate_task_role,
        )
        convert_container = convert_task_def.add_container(
            "ncore-worker",
            image=container_image,
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="ncore-convert", log_group=task_log_group
            ),
            environment={
                # §5.5: single input bucket with prefix-based routing replaces
                # direct reads from two curate buckets
                "INPUT_BUCKET": input_bucket.bucket_name,
                "DATASET_PREFIX": dataset_prefix,
                "CURATE_META_PREFIX": "curate-meta/",
                "OUTPUT_BUCKET": output_bucket.bucket_name,
                "AWS_DEFAULT_REGION": self.region,
            },
        )

        # ── Validate Task Definition: 2 vCPU / 8 GB / 21 GB ephemeral ──
        validate_task_def = ecs.FargateTaskDefinition(
            self,
            "ValidateTaskDef",
            cpu=2048,
            memory_limit_mib=8192,
            ephemeral_storage_gib=21,  # CDK minimum is 21 GiB
            task_role=fargate_task_role,
        )
        validate_container = validate_task_def.add_container(
            "ncore-worker",
            image=container_image,
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="ncore-validate", log_group=task_log_group
            ),
            environment={
                # §5.5: single input bucket with prefix-based routing
                "INPUT_BUCKET": input_bucket.bucket_name,
                "DATASET_PREFIX": dataset_prefix,
                "CURATE_META_PREFIX": "curate-meta/",
                "OUTPUT_BUCKET": output_bucket.bucket_name,
                "AWS_DEFAULT_REGION": self.region,
            },
        )

        # ── GuardDuty ECS Runtime Monitoring sidecar ECR access ─────────────
        # AWS GuardDuty injects a sidecar container into Fargate tasks when
        # ECS_FARGATE_AGENT_MANAGEMENT is enabled. The sidecar pulls from a
        # managed ECR repo in a different account. The execution role needs
        # cross-account ECR pull permissions for the GuardDuty agent image.
        _guardduty_ecr_pull = iam.PolicyStatement(
            actions=[
                "ecr:BatchCheckLayerAvailability",
                "ecr:GetDownloadUrlForLayer",
                "ecr:BatchGetImage",
            ],
            resources=["arn:aws:ecr:*:307168627858:repository/aws-guardduty-agent*"],
        )
        convert_task_def.execution_role.add_to_policy(_guardduty_ecr_pull)
        validate_task_def.execution_role.add_to_policy(_guardduty_ecr_pull)

        if not _standalone:
            # ── Shared Lambda Layer (opensearch-py + requests-aws4auth) ──────
            deps_layer = _lambda.LayerVersion(
                self, "NcoreDepsLayer",
                code=_lambda.Code.from_asset(
                    DEPS_LAYER_DIR,
                    bundling=cdk.BundlingOptions(
                        image=_lambda.Runtime.PYTHON_3_11.bundling_image,
                        command=[
                            "bash", "-c",
                            "pip install opensearch-py requests-aws4auth -t /asset-output/python/ "
                            "--platform manylinux2014_x86_64 --only-binary=:all: "
                            "--python-version 3.11 --implementation cp",
                        ],
                    ),
                ),
                compatible_runtimes=[_lambda.Runtime.PYTHON_3_11],
                description="opensearch-py + requests-aws4auth for NCore pipeline Lambdas",
            )

            # ── Lambda Role ───────────────────────────────────────────────────
            lambda_role = iam.Role(
                self,
                "IndexLambdaRole",
                assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
                managed_policies=[
                    iam.ManagedPolicy.from_aws_managed_policy_name(
                        "service-role/AWSLambdaBasicExecutionRole"
                    )
                ],
            )
            lambda_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["aoss:APIAccessAll"],
                    resources=[aoss_collection_arn],
                )
            )
            lambda_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["s3:GetObject"],
                    resources=[output_bucket.arn_for_objects("ncore-v4-status/*")],
                )
            )

            # ── Lambda Function ───────────────────────────────────────────────
            index_lambda = _lambda.Function(
                self,
                "IndexLambda",
                runtime=_lambda.Runtime.PYTHON_3_11,
                handler="lambda_index.handler",
                code=_lambda.Code.from_asset(LAMBDA_DIR),
                layers=[deps_layer],
                timeout=Duration.minutes(5),
                role=lambda_role,
                environment={
                    "OUTPUT_BUCKET": output_bucket.bucket_name,
                    "AOSS_HOST": aoss_endpoint,
                    "AOSS_REGION": self.region,
                    "AOSS_INDEX_NCORE": aoss_index_ncore,
                    "AOSS_INDEX_METADATA": aoss_index_metadata,
                },
            )

            # ── Resolve Lambda Role ────────────────────────────────────────────
            resolve_lambda_role = iam.Role(
                self,
                "ResolveLambdaRole",
                assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
                managed_policies=[
                    iam.ManagedPolicy.from_aws_managed_policy_name(
                        "service-role/AWSLambdaBasicExecutionRole"
                    )
                ],
            )
            resolve_lambda_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["aoss:APIAccessAll"],
                    resources=[aoss_collection_arn],
                )
            )

            # ── Resolve Lambda Function ───────────────────────────────────────
            resolve_lambda = _lambda.Function(
                self,
                "ResolveLambda",
                runtime=_lambda.Runtime.PYTHON_3_11,
                handler="lambda_resolve.handler",
                code=_lambda.Code.from_asset(LAMBDA_RESOLVE_DIR),
                layers=[deps_layer],
                memory_size=256,
                timeout=Duration.minutes(2),
                role=resolve_lambda_role,
                environment={
                    "AOSS_HOST": aoss_endpoint,
                    "AOSS_REGION": self.region,
                    "AOSS_INDEX_METADATA": aoss_index_metadata,
                    # §5.5: resolve lambda reads curate meta from input bucket under curate-meta/ prefix
                    "INPUT_BUCKET": input_bucket.bucket_name,
                    "CURATE_META_PREFIX": "curate-meta/",
                },
            )

            # ── Grant resolve Lambda read access to input bucket (curate meta JSONs) ─
            input_bucket.grant_read(resolve_lambda_role)

        # ── Step Functions — Convert Task ─────────────────────────────────
        convert_sfn_task = tasks.EcsRunTask(
            self,
            "ConvertTask",
            cluster=cluster,
            task_definition=convert_task_def,
            launch_target=tasks.EcsFargateLaunchTarget(
                platform_version=ecs.FargatePlatformVersion.LATEST
            ),
            assign_public_ip=dev_mode,
            subnets=ec2.SubnetSelection(subnet_type=_subnet_type),
            container_overrides=[
                tasks.ContainerOverride(
                    container_definition=convert_container,
                    environment=[
                        tasks.TaskEnvironmentVariable(
                            name="ACTION", value="convert"
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="CLIP_ID",
                            value=sfn.JsonPath.string_at("$.clip_id"),
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="SOURCE_CLIP_ID",
                            value=sfn.JsonPath.string_at("$.source_clip_id"),
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="SFN_EXECUTION_ID",
                            value=sfn.JsonPath.string_at("$$.Execution.Id"),
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="SEEK_SEC",
                            value=sfn.JsonPath.string_at("$.seek_sec"),
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="DURATION_SEC",
                            value=sfn.JsonPath.string_at("$.duration_sec"),
                        ),
                    ],
                )
            ],
            integration_pattern=sfn.IntegrationPattern.RUN_JOB,
            result_path=sfn.JsonPath.DISCARD,
        )
        convert_sfn_task.add_retry(
            errors=["States.TaskFailed"],
            max_attempts=1,
            interval=Duration.seconds(10),
            backoff_rate=1.5,
        )

        # ── Step Functions — Validate Task ────────────────────────────────
        validate_sfn_task = tasks.EcsRunTask(
            self,
            "ValidateTask",
            cluster=cluster,
            task_definition=validate_task_def,
            launch_target=tasks.EcsFargateLaunchTarget(
                platform_version=ecs.FargatePlatformVersion.LATEST
            ),
            assign_public_ip=dev_mode,
            subnets=ec2.SubnetSelection(subnet_type=_subnet_type),
            container_overrides=[
                tasks.ContainerOverride(
                    container_definition=validate_container,
                    environment=[
                        tasks.TaskEnvironmentVariable(
                            name="ACTION", value="validate"
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="CLIP_ID",
                            value=sfn.JsonPath.string_at("$.clip_id"),
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="SFN_EXECUTION_ID",
                            value=sfn.JsonPath.string_at("$$.Execution.Id"),
                        ),
                    ],
                )
            ],
            integration_pattern=sfn.IntegrationPattern.RUN_JOB,
            result_path=sfn.JsonPath.DISCARD,
        )
        validate_sfn_task.add_retry(
            errors=["States.TaskFailed"],
            max_attempts=1,
            interval=Duration.seconds(10),
            backoff_rate=1.5,
        )

        # ── Step Functions — Resolve Step (full-pipeline mode only) ────────
        if not _standalone:
            resolve_step = tasks.LambdaInvoke(
                self,
                "ResolveClips",
                lambda_function=resolve_lambda,
                payload=sfn.TaskInput.from_object({
                    "clip_ids": sfn.JsonPath.list_at("$.clip_ids"),
                }),
                result_path="$.resolve_result",
                payload_response_only=True,
            )

        # ── Step Functions — Map + Index ──────────────────────────────────
        # Standalone: caller supplies pre-resolved clips at $.resolved_clips.
        # Full mode: Resolve produces $.resolve_result.resolved_clips.
        # Per-item shape (clip_id/source_clip_id/seek_sec/duration_sec) is identical
        # in both modes, so Convert/Validate are unchanged.
        map_state = sfn.Map(
            self,
            "ProcessClips",
            items_path="$.resolved_clips" if _standalone else "$.resolve_result.resolved_clips",
            max_concurrency=100,
            result_path="$.map_results",
        )
        map_state.item_processor(convert_sfn_task.next(validate_sfn_task))

        if not _standalone:
            index_task = tasks.LambdaInvoke(
                self,
                "IndexResults",
                lambda_function=index_lambda,
                payload=sfn.TaskInput.from_json_path_at("$"),
                result_path="$.index_result",
            )

        sfn_log_group = logs.LogGroup(
            self,
            "SfnLogGroup",
            removal_policy=cdk.RemovalPolicy.DESTROY,
            retention=logs.RetentionDays.ONE_WEEK,
        )

        # Standalone: Map[Convert->Validate] is the entry state (no Resolve/Index).
        # Full-pipeline: Resolve -> Map -> Index.
        _sfn_definition = (
            map_state if _standalone else resolve_step.next(map_state.next(index_task))
        )

        state_machine = sfn.StateMachine(
            self,
            "ConvertPipeline",
            state_machine_name="idp-ncore-pipeline",
            definition_body=sfn.DefinitionBody.from_chainable(
                _sfn_definition
            ),
            timeout=Duration.hours(4),
            logs=sfn.LogOptions(
                destination=sfn_log_group,
                level=sfn.LogLevel.ALL,
            ),
        )

        # ── SSM: publish ARNs for downstream consumers ────────────────────
        # Replaces /ncore/pipeline/state-machine-arn per Phase 3 SSM migration
        SSMRegistry.publish(
            self,
            "/idp/ncore/state-machine-arn",
            state_machine.state_machine_arn,
            "idp-ncore-pipeline SFN ARN — read by FiftyOne and other consumers",
        )
        # Replaces /shared/ncore-output-bucket-name per Phase 3 SSM migration
        SSMRegistry.publish(
            self,
            "/idp/ncore/output-bucket",
            output_bucket.bucket_name,
            "NCore pipeline output bucket — ncore-v4 artifacts, status, validation",
        )
        SSMRegistry.publish(
            self,
            "/idp/ncore/input-bucket",
            input_bucket.bucket_name if _input_source == "standalone" else input_bucket_name,
            "NCore input bucket (curate-source when shared, own bucket when standalone)",
        )
        # Lambda role/ARN params + AOSS access policy are full-pipeline only.
        if not _standalone:
            # Replaces /shared/ncore-index-lambda-role-arn per Phase 3 SSM migration
            SSMRegistry.publish(
                self,
                "/idp/ncore/index-lambda-role-arn",
                index_lambda.role.role_arn,
                "NCore Pipeline Index Lambda role ARN — consumed by av-search-v2 AOSS policy",
            )
            SSMRegistry.publish(
                self,
                "/idp/ncore/index-lambda-arn",
                index_lambda.function_arn,
                "NCore index Lambda function ARN (invoked by FO plugin AOSS query flow)",
            )
            # Replaces /shared/ncore-resolve-lambda-role-arn per Phase 3 SSM migration
            SSMRegistry.publish(
                self,
                "/idp/ncore/resolve-lambda-role-arn",
                resolve_lambda.role.role_arn,
                "NCore Pipeline Resolve Lambda role ARN — consumed by av-search-v2 AOSS policy",
            )

            # ── AOSS data access policy ───────────────────────────────────
            # Note: collection name is a fixed logical identifier (not a deployment coord).
            # SSM dynamic refs are not supported inside policy JSON strings.
            aoss_cfn.CfnAccessPolicy(
                self,
                "AossDataAccess",
                name="ncore-pipeline-access",
                type="data",
                policy=json.dumps([
                    {
                        "Rules": [
                            {
                                "ResourceType": "collection",
                                "Resource": [f"collection/{AOSS_COLLECTION_NAME}"],
                                "Permission": [
                                    "aoss:CreateCollectionItems",
                                    "aoss:DeleteCollectionItems",
                                    "aoss:UpdateCollectionItems",
                                    "aoss:DescribeCollectionItems",
                                ],
                            },
                            {
                                "ResourceType": "index",
                                "Resource": [f"index/{AOSS_COLLECTION_NAME}/*"],
                                "Permission": [
                                    "aoss:CreateIndex",
                                    "aoss:DeleteIndex",
                                    "aoss:UpdateIndex",
                                    "aoss:DescribeIndex",
                                    "aoss:ReadDocument",
                                    "aoss:WriteDocument",
                                ],
                            },
                        ],
                        "Principal": [lambda_role.role_arn, resolve_lambda_role.role_arn],
                    }
                ]),
            )

        # ── FiftyOne IAM grant ────────────────────────────────────────────
        # NOTE: FiftyOne role permissions (states:StartExecution, ssm:GetParameter)
        # are granted from the FiftyOne CDK stack. SFN ARN published to SSM
        # at /idp/ncore/state-machine-arn for cross-stack discovery.

        # ── Outputs ───────────────────────────────────────────────────────
        cdk.CfnOutput(self, "StateMachineArn", value=state_machine.state_machine_arn)
        cdk.CfnOutput(self, "ClusterArn", value=cluster.cluster_arn)
        cdk.CfnOutput(self, "ConvertTaskDefArn", value=convert_task_def.task_definition_arn)
        cdk.CfnOutput(self, "ValidateTaskDefArn", value=validate_task_def.task_definition_arn)
        if not _standalone:
            cdk.CfnOutput(self, "IndexLambdaArn", value=index_lambda.function_arn)
            cdk.CfnOutput(self, "ResolveLambdaArn", value=resolve_lambda.function_arn)
        cdk.CfnOutput(
            self, "OutputBucketName",
            value=output_bucket.bucket_name,
            description="Dedicated ncore-v4 output bucket — SSM: /idp/ncore/output-bucket",
        )
