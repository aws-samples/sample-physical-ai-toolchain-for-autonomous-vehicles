"""Enrichment Stack — tag extraction + source enrichment pipelines.

Consolidates legacy tag_extraction_stack.py (362 lines) and
source_enrichment_stack.py (332 lines) into a single stack.

Deploys:
- PythonLayerVersion for opensearch-py + requests-aws4auth (R7 — build-time, no vendored blobs)
- 6 Lambda functions: tag_extract, tag_query, tag_summary, source_enrich, source_query, source_summary
- 2 Step Functions state machines (tag-extraction + source-enrichment) with Distributed Map
- Bedrock IAM for Claude/Nova (R6 — no Cohere)
- SSM params for SFN ARNs (consumed by cluster_stack post-process)

Refactors applied:
- R1: no hardcoded account/region
- R2: SSM paths /idp/curate/* instead of /shared/*
- R3: bucket names from SSM, not hardcoded
- R5: Tags.apply()
- R6: Cohere removed — only Claude/Nova Bedrock IAM
- R7: PythonLayerVersion replaces 22MB vendored layer
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import aws_cdk as cdk
import aws_cdk.aws_iam as iam
import aws_cdk.aws_lambda as lambda_
import aws_cdk.aws_s3 as s3
import aws_cdk.aws_s3_deployment as s3deploy
import aws_cdk.aws_stepfunctions as sfn
from constructs import Construct

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent / "shared"))
from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.tags import Tags


class EnrichmentStack(cdk.Stack):
    """CDK stack for tag extraction + source enrichment pipelines."""

    @staticmethod
    def _build_layer_if_needed(layer_dir: Path) -> None:
        """Run build.sh if python/ is empty or requirements.txt is newer."""
        python_dir = layer_dir / "python"
        requirements = layer_dir / "requirements.txt"
        build_script = layer_dir / "build.sh"
        needs_build = (
            not python_dir.exists()
            or not any(python_dir.iterdir())
            or (requirements.exists() and python_dir.exists()
                and requirements.stat().st_mtime > python_dir.stat().st_mtime)
        )
        if needs_build:
            if not build_script.exists():
                raise RuntimeError(f"Layer build required but build.sh missing: {build_script}")
            print(f"[enrichment_layer] Building Lambda layer via {build_script}...")
            subprocess.run(["bash", str(build_script)], check=True)
        # Final safety check — never deploy an empty layer
        if not python_dir.exists() or not any(python_dir.iterdir()):
            raise RuntimeError(f"Layer python/ is empty after build: {python_dir}")

    def __init__(self, scope: Construct, construct_id: str, *, environment: str = "dev", **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        Tags.apply(self, module="curate", stage="2", environment=environment)

        # ── CDK Context Parameters ───────────────────────────────────
        bedrock_region = self.node.try_get_context("bedrock_region") or "us-east-1"
        bedrock_model_id = self.node.try_get_context("bedrock_model_id") or "us.anthropic.claude-sonnet-4-6"
        max_concurrency = int(self.node.try_get_context("max_concurrency") or "25")

        # ── Cross-stack refs via SSM (R2+R3) ──────────────────────────
        aoss_endpoint = SSMRegistry.get(self, "/idp/curate/aoss-endpoint")
        aoss_index_name = SSMRegistry.get(self, "/idp/curate/aoss-index-metadata")
        aoss_collection_arn = SSMRegistry.get(self, "/idp/curate/aoss-collection-arn")
        output_bucket_name = SSMRegistry.get(self, "/idp/curate/output-bucket")

        # ── S3 Bucket for enrichment artifacts ────────────────────────
        enrichment_bucket = s3.Bucket(
            self, "EnrichmentBucket",
            bucket_name=f"idp-curate-enrichment-{cdk.Aws.ACCOUNT_ID}-{cdk.Aws.REGION}",
            removal_policy=cdk.RemovalPolicy.RETAIN,
            auto_delete_objects=False,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # Upload config, prompts, and validation files to S3
        lambdas_dir = os.path.join(os.path.dirname(__file__), "..", "lambdas")
        s3deploy.BucketDeployment(
            self, "DeployConfig",
            sources=[s3deploy.Source.asset(os.path.join(lambdas_dir, "config"))],
            destination_bucket=enrichment_bucket,
            destination_key_prefix="config/",
        )
        s3deploy.BucketDeployment(
            self, "DeployPrompts",
            sources=[s3deploy.Source.asset(os.path.join(lambdas_dir, "prompts"))],
            destination_bucket=enrichment_bucket,
            destination_key_prefix="prompts/",
        )
        assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets")
        s3deploy.BucketDeployment(
            self, "DeployValidation",
            sources=[s3deploy.Source.asset(os.path.join(assets_dir, "validation"))],
            destination_bucket=enrichment_bucket,
            destination_key_prefix="validation/",
        )

        # ── Lambda Layer (R7 — build-time, no vendored blobs) ───────
        # Auto-builds via build.sh when python/ is empty or requirements.txt
        # is newer. Raises RuntimeError if layer ends up empty.
        _runtime = lambda_.Runtime.PYTHON_3_12
        _arch = lambda_.Architecture.ARM_64

        layer_path = os.path.join(lambdas_dir, "enrichment_layer")

        # Build layer dependencies if needed
        self._build_layer_if_needed(Path(layer_path))

        enrichment_layer = lambda_.LayerVersion(
            self, "EnrichmentDepsLayer",
            # R7: build-time layer — pip install before cdk deploy, no vendored blobs
            code=lambda_.Code.from_asset(layer_path),
            compatible_runtimes=[_runtime],
            compatible_architectures=[_arch],
            description="opensearch-py + requests-aws4auth for AOSS connectivity",
        )

        # ==============================================================
        # Tag Extraction Pipeline
        # ==============================================================

        # ── Shared IAM Role for tag extraction Lambdas ────────────────
        tag_lambda_role = iam.Role(
            self, "TagExtractionLambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            description="Shared role for tag-extraction Lambda functions",
        )
        # S3 permissions
        tag_lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject"],
            resources=[f"{enrichment_bucket.bucket_arn}/*"],
        ))
        tag_lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:ListBucket"],
            resources=[enrichment_bucket.bucket_arn],
        ))
        # AOSS permissions (R1 — self.region/self.account)
        tag_lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["aoss:APIAccessAll"],
            resources=[aoss_collection_arn],
        ))
        # R6: Bedrock permissions — Claude/Nova only, no Cohere
        # Foundation models (direct invocation) + inference profiles (cross-region us.* prefix)
        tag_lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=[
                "arn:aws:bedrock:*::foundation-model/anthropic.claude-*",
                "arn:aws:bedrock:*::foundation-model/amazon.nova-*",
                f"arn:aws:bedrock:*:{cdk.Stack.of(self).account}:inference-profile/us.anthropic.*",
                f"arn:aws:bedrock:*:{cdk.Stack.of(self).account}:inference-profile/us.amazon.*",
            ],
        ))
        # P2: scoped to idp-curate Lambda/SFN log groups
        tag_lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*:log-stream:*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*:log-stream:*",
            ],
        ))
        # SSM read (R2 — /idp/* paths)
        tag_lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/*"],
        ))

        # ── Tag extraction Lambda environment ─────────────────────────
        tag_env = {
            "AOSS_ENDPOINT": aoss_endpoint,
            "AOSS_INDEX": aoss_index_name,
            "AOSS_REGION": self.region,
            "TAG_BUCKET": enrichment_bucket.bucket_name,
            "BEDROCK_REGION": bedrock_region,
            "BEDROCK_MODEL_ID": bedrock_model_id,
        }

        # ── Tag extraction Lambda functions ───────────────────────────
        tag_query_fn = lambda_.Function(
            self, "TagQueryFn",
            function_name="idp-curate-tag-query",
            runtime=_runtime,
            architecture=_arch,
            handler="handler.handler",
            code=lambda_.Code.from_asset(os.path.join(lambdas_dir, "tag_query")),
            layers=[enrichment_layer],
            role=tag_lambda_role,
            timeout=cdk.Duration.seconds(120),
            memory_size=256,
            environment=tag_env,
        )

        tag_extract_fn = lambda_.Function(
            self, "TagExtractFn",
            function_name="idp-curate-tag-extract",
            runtime=_runtime,
            architecture=_arch,
            handler="handler.handler",
            code=lambda_.Code.from_asset(os.path.join(lambdas_dir, "tag_extract")),
            layers=[enrichment_layer],
            role=tag_lambda_role,
            timeout=cdk.Duration.seconds(30),
            memory_size=256,
            environment=tag_env,
        )

        tag_summary_fn = lambda_.Function(
            self, "TagSummaryFn",
            function_name="idp-curate-tag-summary",
            runtime=_runtime,
            architecture=_arch,
            handler="handler.handler",
            code=lambda_.Code.from_asset(os.path.join(lambdas_dir, "tag_summary")),
            layers=[enrichment_layer],
            role=tag_lambda_role,
            timeout=cdk.Duration.seconds(60),
            memory_size=256,
            environment=tag_env,
        )

        # ── Tag extraction Step Functions (CfnStateMachine with raw ASL) ─
        tag_sfn_role = iam.Role(
            self, "TagExtractionSfnRole",
            assumed_by=iam.ServicePrincipal("states.amazonaws.com"),
            description="Execution role for tag-extraction Step Functions state machine",
        )
        tag_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["lambda:InvokeFunction"],
            resources=[
                tag_query_fn.function_arn,
                tag_extract_fn.function_arn,
                tag_summary_fn.function_arn,
                f"{tag_query_fn.function_arn}:*",
                f"{tag_extract_fn.function_arn}:*",
                f"{tag_summary_fn.function_arn}:*",
            ],
        ))
        tag_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject", "s3:ListBucket",
                     "s3:AbortMultipartUpload", "s3:ListBucketMultipartUploads"],
            resources=[
                enrichment_bucket.bucket_arn,
                f"{enrichment_bucket.bucket_arn}/*",
            ],
        ))
        tag_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["states:StartExecution", "states:DescribeExecution", "states:StopExecution"],
            resources=[
                f"arn:aws:states:{self.region}:{self.account}:stateMachine:idp-curate-tag-extraction",
                f"arn:aws:states:{self.region}:{self.account}:execution:idp-curate-tag-extraction:*",
            ],
        ))
        # logs:*LogDelivery + DescribeResourcePolicies + DescribeLogGroups require wildcard (AWS resource-level permission limitation)
        tag_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogDelivery", "logs:GetLogDelivery",
                     "logs:UpdateLogDelivery", "logs:DeleteLogDelivery",
                     "logs:ListLogDeliveries",
                     "logs:PutResourcePolicy", "logs:DescribeResourcePolicies",
                     "logs:DescribeLogGroups"],
            resources=["*"],
        ))
        # P2: scoped to idp-curate Lambda/SFN log groups
        tag_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:PutLogEvents"],
            resources=[
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*:log-stream:*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*:log-stream:*",
            ],
        ))

        tag_definition = {
            "StartAt": "Query",
            "States": {
                "Query": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": tag_query_fn.function_arn,
                        "Payload": {"Input.$": "$"},
                    },
                    "ResultSelector": {"body.$": "$.Payload"},
                    "ResultPath": "$.query_result",
                    "Next": "CheckEmpty",
                },
                "CheckEmpty": {
                    "Type": "Choice",
                    "Choices": [{
                        "Variable": "$.query_result.body.doc_count",
                        "NumericEquals": 0,
                        "Next": "NothingToDo",
                    }],
                    "Default": "ExtractMap",
                },
                "NothingToDo": {"Type": "Succeed"},
                "ExtractMap": {
                    "Type": "Map",
                    "MaxConcurrency": max_concurrency,
                    "ToleratedFailurePercentage": 10,
                    "ItemReader": {
                        "Resource": "arn:aws:states:::s3:getObject",
                        "ReaderConfig": {"InputType": "JSONL", "MaxItems": 10000},
                        "Parameters": {
                            "Bucket.$": "$.query_result.body.s3_bucket",
                            "Key.$": "$.query_result.body.s3_key",
                        },
                    },
                    "ItemProcessor": {
                        "ProcessorConfig": {
                            "Mode": "DISTRIBUTED",
                            "ExecutionType": "STANDARD",
                        },
                        "StartAt": "Extract",
                        "States": {
                            "Extract": {
                                "Type": "Task",
                                "Resource": "arn:aws:states:::lambda:invoke",
                                "Parameters": {
                                    "FunctionName": tag_extract_fn.function_arn,
                                    "Payload.$": "$",
                                },
                                "ResultSelector": {"result.$": "$.Payload"},
                                "Retry": [{
                                    "ErrorEquals": [
                                        "ThrottlingException",
                                        "ServiceUnavailableException",
                                        "Lambda.TooManyRequestsException",
                                    ],
                                    "IntervalSeconds": 5,
                                    "MaxAttempts": 3,
                                    "BackoffRate": 2,
                                }],
                                "End": True,
                            }
                        },
                    },
                    "ResultWriter": {
                        "Resource": "arn:aws:states:::s3:putObject",
                        "Parameters": {
                            "Bucket": enrichment_bucket.bucket_name,
                            "Prefix": "runs/map-results/",
                        },
                    },
                    "ResultPath": "$.map_result",
                    "Next": "Summary",
                },
                "Summary": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": tag_summary_fn.function_arn,
                        "Payload.$": "$",
                    },
                    "ResultSelector": {"summary.$": "$.Payload"},
                    "End": True,
                },
            },
        }

        tag_state_machine = sfn.CfnStateMachine(
            self, "TagExtractionStateMachine",
            state_machine_name="idp-curate-tag-extraction",
            role_arn=tag_sfn_role.role_arn,
            definition_string=json.dumps(tag_definition),
        )
        tag_state_machine.node.add_dependency(tag_sfn_role)

        # ==============================================================
        # Source Enrichment Pipeline
        # ==============================================================

        # ── Source enrichment IAM roles ────────────────────────────────
        source_query_role = iam.Role(
            self, "SourceQueryLambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
        )
        source_query_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:PutObject"],
            resources=[f"{enrichment_bucket.bucket_arn}/*"],
        ))
        source_query_role.add_to_policy(iam.PolicyStatement(
            actions=["aoss:APIAccessAll"],
            resources=[aoss_collection_arn],
        ))
        # P2: scoped to idp-curate Lambda/SFN log groups
        source_query_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*:log-stream:*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*:log-stream:*",
            ],
        ))

        source_enrich_role = iam.Role(
            self, "SourceEnrichLambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
        )
        # R3: output bucket name from SSM, not hardcoded
        source_enrich_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject"],
            resources=[f"arn:aws:s3:::{output_bucket_name}/*"],
        ))
        source_enrich_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
            resources=[
                f"{enrichment_bucket.bucket_arn}",
                f"{enrichment_bucket.bucket_arn}/*",
            ],
        ))
        source_enrich_role.add_to_policy(iam.PolicyStatement(
            actions=["aoss:APIAccessAll"],
            resources=[aoss_collection_arn],
        ))
        # P2: scoped to idp-curate Lambda/SFN log groups
        source_enrich_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*:log-stream:*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*:log-stream:*",
            ],
        ))

        source_summary_role = iam.Role(
            self, "SourceSummaryLambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
        )
        source_summary_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject"],
            resources=[f"{enrichment_bucket.bucket_arn}/*"],
        ))
        source_summary_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:ListBucket"],
            resources=[enrichment_bucket.bucket_arn],
        ))
        # P2: scoped to idp-curate Lambda/SFN log groups
        source_summary_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*:log-stream:*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*:log-stream:*",
            ],
        ))

        # ── Source enrichment Lambda environment ──────────────────────
        source_query_env = {
            "AOSS_ENDPOINT": aoss_endpoint,
            "AOSS_INDEX": aoss_index_name,
            "S3_BUCKET": enrichment_bucket.bucket_name,
        }
        source_enrich_env = {
            "AOSS_ENDPOINT": aoss_endpoint,
            "AOSS_INDEX": aoss_index_name,
            "S3_BUCKET": enrichment_bucket.bucket_name,
            "CURATE_OUTPUT_BUCKET": output_bucket_name,
            "CURATE_META_PREFIX": "av-curate-output/metas/v0/",
            "SOURCE_BUCKET": SSMRegistry.get(self, "/idp/curate/source-bucket"),
        }
        source_summary_env = {
            "S3_BUCKET": enrichment_bucket.bucket_name,
        }

        # ── Source enrichment Lambda functions ─────────────────────────
        source_query_fn = lambda_.Function(
            self, "SourceQueryFn",
            function_name="idp-curate-source-query",
            runtime=_runtime,
            architecture=_arch,
            handler="handler.handler",
            code=lambda_.Code.from_asset(os.path.join(lambdas_dir, "source_query")),
            layers=[enrichment_layer],
            role=source_query_role,
            timeout=cdk.Duration.seconds(128),
            memory_size=256,
            environment=source_query_env,
        )

        source_enrich_fn = lambda_.Function(
            self, "SourceEnrichFn",
            function_name="idp-curate-source-enrich",
            runtime=_runtime,
            architecture=_arch,
            handler="handler.handler",
            code=lambda_.Code.from_asset(os.path.join(lambdas_dir, "source_enrich")),
            layers=[enrichment_layer],
            role=source_enrich_role,
            timeout=cdk.Duration.seconds(30),
            memory_size=512,
            environment=source_enrich_env,
        )

        source_summary_fn = lambda_.Function(
            self, "SourceSummaryFn",
            function_name="idp-curate-source-summary",
            runtime=_runtime,
            architecture=_arch,
            handler="handler.handler",
            code=lambda_.Code.from_asset(os.path.join(lambdas_dir, "source_summary")),
            layers=[enrichment_layer],
            role=source_summary_role,
            timeout=cdk.Duration.seconds(30),
            memory_size=256,
            environment=source_summary_env,
        )

        # ── Source enrichment Step Functions ───────────────────────────
        source_sfn_role = iam.Role(
            self, "SourceEnrichmentSfnRole",
            assumed_by=iam.ServicePrincipal("states.amazonaws.com"),
            description="Execution role for source-enrichment Step Functions state machine",
        )
        source_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["lambda:InvokeFunction"],
            resources=[
                source_query_fn.function_arn,
                source_enrich_fn.function_arn,
                source_summary_fn.function_arn,
                f"{source_query_fn.function_arn}:*",
                f"{source_enrich_fn.function_arn}:*",
                f"{source_summary_fn.function_arn}:*",
            ],
        ))
        source_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject", "s3:ListBucket",
                     "s3:AbortMultipartUpload", "s3:ListBucketMultipartUploads"],
            resources=[
                enrichment_bucket.bucket_arn,
                f"{enrichment_bucket.bucket_arn}/*",
            ],
        ))
        source_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["states:StartExecution", "states:DescribeExecution", "states:StopExecution"],
            resources=[
                f"arn:aws:states:{self.region}:{self.account}:stateMachine:idp-curate-source-enrichment",
                f"arn:aws:states:{self.region}:{self.account}:execution:idp-curate-source-enrichment:*",
            ],
        ))
        # logs:*LogDelivery + DescribeResourcePolicies + DescribeLogGroups require wildcard (AWS resource-level permission limitation)
        source_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogDelivery", "logs:GetLogDelivery",
                     "logs:UpdateLogDelivery", "logs:DeleteLogDelivery",
                     "logs:ListLogDeliveries",
                     "logs:PutResourcePolicy", "logs:DescribeResourcePolicies",
                     "logs:DescribeLogGroups"],
            resources=["*"],
        ))
        # P2: scoped to idp-curate Lambda/SFN log groups
        source_sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:PutLogEvents"],
            resources=[
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/lambda/idp-curate-*:log-stream:*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*:log-stream:*",
            ],
        ))

        source_definition = {
            "StartAt": "Query",
            "States": {
                "Query": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": source_query_fn.function_arn,
                        "Payload": {"Input.$": "$"},
                    },
                    "ResultSelector": {"body.$": "$.Payload"},
                    "ResultPath": "$.query_result",
                    "Next": "CheckEmpty",
                },
                "CheckEmpty": {
                    "Type": "Choice",
                    "Choices": [{
                        "Variable": "$.query_result.body.doc_count",
                        "NumericEquals": 0,
                        "Next": "NothingToDo",
                    }],
                    "Default": "EnrichMap",
                },
                "NothingToDo": {"Type": "Succeed"},
                "EnrichMap": {
                    "Type": "Map",
                    "MaxConcurrency": max_concurrency,
                    "ToleratedFailurePercentage": 10,
                    "ItemReader": {
                        "Resource": "arn:aws:states:::s3:getObject",
                        "ReaderConfig": {"InputType": "JSONL", "MaxItems": 10000},
                        "Parameters": {
                            "Bucket.$": "$.query_result.body.s3_bucket",
                            "Key.$": "$.query_result.body.s3_key",
                        },
                    },
                    "ItemProcessor": {
                        "ProcessorConfig": {
                            "Mode": "DISTRIBUTED",
                            "ExecutionType": "STANDARD",
                        },
                        "StartAt": "Enrich",
                        "States": {
                            "Enrich": {
                                "Type": "Task",
                                "Resource": "arn:aws:states:::lambda:invoke",
                                "Parameters": {
                                    "FunctionName": source_enrich_fn.function_arn,
                                    "Payload.$": "$",
                                },
                                "ResultSelector": {"result.$": "$.Payload"},
                                "Retry": [{
                                    "ErrorEquals": [
                                        "ThrottlingException",
                                        "ServiceUnavailableException",
                                        "Lambda.TooManyRequestsException",
                                    ],
                                    "IntervalSeconds": 5,
                                    "MaxAttempts": 3,
                                    "BackoffRate": 2,
                                }],
                                "End": True,
                            }
                        },
                    },
                    "ResultWriter": {
                        "Resource": "arn:aws:states:::s3:putObject",
                        "Parameters": {
                            "Bucket": enrichment_bucket.bucket_name,
                            "Prefix": "source-enrichment/runs/map-results/",
                        },
                    },
                    "ResultPath": "$.map_result",
                    "Next": "Summary",
                },
                "Summary": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": source_summary_fn.function_arn,
                        "Payload.$": "$",
                    },
                    "ResultSelector": {"summary.$": "$.Payload"},
                    "End": True,
                },
            },
        }

        source_state_machine = sfn.CfnStateMachine(
            self, "SourceEnrichmentStateMachine",
            state_machine_name="idp-curate-source-enrichment",
            role_arn=source_sfn_role.role_arn,
            definition_string=json.dumps(source_definition),
        )
        source_state_machine.node.add_dependency(source_sfn_role)

        # ── SSM Publish — SFN ARNs for cluster_stack post-process ─────
        SSMRegistry.publish(
            self, "/idp/curate/tag-extraction-sfn-arn",
            tag_state_machine.ref,
            description="Tag extraction Step Functions state machine ARN",
        )
        SSMRegistry.publish(
            self, "/idp/curate/source-enrichment-sfn-arn",
            source_state_machine.ref,
            description="Source enrichment Step Functions state machine ARN",
        )
        # Publish Lambda role ARNs for AOSS data access policy
        SSMRegistry.publish(
            self, "/idp/curate/tag-extraction-lambda-role-arn",
            tag_lambda_role.role_arn,
            description="Tag extraction Lambda role ARN for AOSS access policy",
        )
        SSMRegistry.publish(
            self, "/idp/curate/source-enrichment-lambda-role-arn",
            source_enrich_role.role_arn,
            description="Source enrichment Lambda role ARN for AOSS access policy",
        )
        SSMRegistry.publish(
            self, "/idp/curate/source-enrichment-query-lambda-role-arn",
            source_query_role.role_arn,
            description="Source enrichment query Lambda role ARN for AOSS access policy",
        )
        SSMRegistry.publish(
            self, "/idp/curate/enrichment-bucket",
            enrichment_bucket.bucket_name,
            description="Curate enrichment bucket populated by both av-source-enrichment and av-tag-extraction SFNs",
        )

        # ── Outputs ──────────────────────────────────────────────────
        cdk.CfnOutput(self, "TagExtractionSFNArn",
            value=tag_state_machine.ref,
            description="Tag extraction Step Functions state machine ARN",
        )
        cdk.CfnOutput(self, "SourceEnrichmentSFNArn",
            value=source_state_machine.ref,
            description="Source enrichment Step Functions state machine ARN",
        )
        cdk.CfnOutput(self, "EnrichmentBucketName",
            value=enrichment_bucket.bucket_name,
            description="Enrichment artifacts S3 bucket",
        )
