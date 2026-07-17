"""AOSS Stack — OpenSearch Serverless VECTORSEARCH collection for curate module.

Deploys:
- OpenSearch Serverless collection (VECTORSEARCH) with encryption, network,
  and data-access policies
- Data access policy managed via Lambda-backed custom resource
  (CfnAccessPolicy CF handler has known issues — custom resource bypasses them)
- 2 S3 buckets (output + source) with RemovalPolicy.RETAIN
- 8 SSM parameters under /idp/curate/* via SSMRegistry.publish()

Indexes (created at runtime, defined here for documentation):
- av-clips-visual: 768D knn vector (Cosmos-Embed1)
- av-clips-metadata: BM25 + structured fields (egomotion, scene, tags)
- av-clips-caption: caption text (created at runtime by external cosmos-curate Docker)
- ncore-conversions: status records for NCore conversion tracking

Dependency model:
- This stack MUST be deployed before enrichment, cluster, or download stacks.
  It publishes /idp/curate/* SSM params consumed by downstream stacks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import aws_cdk as cdk
import aws_cdk.aws_iam as iam
import aws_cdk.aws_lambda as lambda_
import aws_cdk.aws_opensearchserverless as aoss
import aws_cdk.aws_s3 as s3
import aws_cdk.aws_events as events
import aws_cdk.aws_events_targets as targets
import aws_cdk.custom_resources as cr
from aws_cdk import Duration, RemovalPolicy
from constructs import Construct

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent / "shared"))
from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.buckets import import_or_create_bucket
from idp_constructs.tags import Tags

# ── Constants ─────────────────────────────────────────────────────────────────
COLLECTION_NAME = "av-search-v2"

# AOSS data access policy rules — same for all principals.
AOSS_POLICY_RULES = [
    {
        "ResourceType": "collection",
        "Resource": [f"collection/{COLLECTION_NAME}"],
        "Permission": [
            "aoss:CreateCollectionItems",
            "aoss:DeleteCollectionItems",
            "aoss:UpdateCollectionItems",
            "aoss:DescribeCollectionItems",
        ],
    },
    {
        "ResourceType": "index",
        "Resource": [f"index/{COLLECTION_NAME}/*"],
        "Permission": [
            "aoss:CreateIndex",
            "aoss:DeleteIndex",
            "aoss:UpdateIndex",
            "aoss:DescribeIndex",
            "aoss:ReadDocument",
            "aoss:WriteDocument",
        ],
    },
]

# Inline Lambda handler for AOSS access policy lifecycle.
# Reads static principals from properties + resolves optional principal role ARNs
# from SSM at deploy time. Missing SSM params are logged and skipped gracefully.
_AOSS_POLICY_HANDLER = """\
import json
import boto3

def handler(event, context):
    # Support both CloudFormation Custom Resource events (via CR Provider)
    # and direct EventBridge invocations (via SSM Parameter Change rule).
    # EventBridge sends RuleTargetInput directly; CR Provider wraps in standard format.
    props     = event.get('ResourceProperties', event)
    aoss_cl   = boto3.client('opensearchserverless')
    name      = props['Name']
    rt        = event.get('RequestType', 'Update')
    trigger   = event.get('TriggerSource', 'CloudFormation')
    print(f'Invoked: RequestType={rt}, Trigger={trigger}, PolicyName={name}')

    # Build principal list: static + optional SSM-resolved
    principals = json.loads(props['StaticPrincipals'])
    ssm_params = json.loads(props.get('OptionalSsmPrincipalParams', '[]'))

    if ssm_params:
        ssm_cl = boto3.client('ssm')
        for param_name in ssm_params:
            try:
                resp = ssm_cl.get_parameter(Name=param_name)
                arn  = resp['Parameter']['Value']
                principals.append(arn)
                print(f'Added optional principal from SSM {param_name}: {arn}')
            except ssm_cl.exceptions.ParameterNotFound:
                print(f'SSM param {param_name} not found — optional principal not connected, skipping')
            except Exception as e:
                print(f'Warning: could not read SSM {param_name}: {e}')

    # Assemble full policy document from rules + resolved principals
    rules  = json.loads(props['PolicyRules'])
    policy = json.dumps([{'Rules': rules, 'Principal': principals}])

    if rt in ('Create', 'Update'):
        try:
            resp = aoss_cl.get_access_policy(type='data', name=name)
            pv   = resp['accessPolicyDetail']['policyVersion']
            try:
                aoss_cl.update_access_policy(
                    type='data', name=name, policyVersion=pv, policy=policy)
            except aoss_cl.exceptions.ValidationException as e:
                if 'No changes detected' not in str(e):
                    raise
        except aoss_cl.exceptions.ResourceNotFoundException:
            aoss_cl.create_access_policy(type='data', name=name, policy=policy)

    elif rt == 'Delete':
        try:
            resp = aoss_cl.get_access_policy(type='data', name=name)
            pv   = resp['accessPolicyDetail']['policyVersion']
            aoss_cl.delete_access_policy(type='data', name=name, policyVersion=pv)
        except Exception:
            pass  # already gone — treat as success

    return {'PhysicalResourceId': f'aoss-data-policy-{name}'}
"""

# SSM param names where NCore publishes its Lambda role ARNs.
# AossPolicyFn reads these at deploy time; absent params = NCore not connected.
NCORE_SSM_PRINCIPAL_PARAMS = [
    "/idp/ncore/index-lambda-role-arn",
    "/idp/ncore/resolve-lambda-role-arn",
]

TAG_EXTRACTION_SSM_PRINCIPAL_PARAMS = [
    "/idp/curate/tag-extraction-lambda-role-arn",
]

SOURCE_ENRICHMENT_SSM_PRINCIPAL_PARAMS = [
    "/idp/curate/source-enrichment-lambda-role-arn",
    "/idp/curate/source-enrichment-query-lambda-role-arn",
]

# Pipeline stack publishes the ingest Lambda role ARN
PIPELINE_SSM_PRINCIPAL_PARAMS = [
    "/idp/curate/aoss-ingest-lambda-role-arn",
]

# FiftyOne instance role (queries AOSS for import_clips.py)
FIFTYONE_SSM_PRINCIPAL_PARAMS = [
    "/idp/fiftyone/instance-role-arn",
]

ALL_OPTIONAL_SSM_PARAMS = (
    NCORE_SSM_PRINCIPAL_PARAMS
    + TAG_EXTRACTION_SSM_PRINCIPAL_PARAMS
    + SOURCE_ENRICHMENT_SSM_PRINCIPAL_PARAMS
    + PIPELINE_SSM_PRINCIPAL_PARAMS
    + FIFTYONE_SSM_PRINCIPAL_PARAMS
)


class AossStack(cdk.Stack):
    """CDK stack for AOSS VECTORSEARCH collection + S3 buckets + SSM params."""

    def __init__(self, scope: Construct, construct_id: str, *, environment: str = "dev", **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        Tags.apply(self, module="curate", stage="2", environment=environment)

        # ── Encryption Policy ────────────────────────────────────────
        encryption_policy = aoss.CfnSecurityPolicy(
            self, "EncryptionPolicy",
            name=f"{COLLECTION_NAME}-enc",
            type="encryption",
            policy=json.dumps({
                "Rules": [{"ResourceType": "collection",
                            "Resource": [f"collection/{COLLECTION_NAME}"]}],
                "AWSOwnedKey": True,
            }),
        )

        # ── Network Policy ───────────────────────────────────────────
        network_policy = aoss.CfnSecurityPolicy(
            self, "NetworkPolicy",
            name=f"{COLLECTION_NAME}-net",
            type="network",
            policy=json.dumps([{
                "Rules": [
                    {"ResourceType": "collection",
                     "Resource": [f"collection/{COLLECTION_NAME}"]},
                    {"ResourceType": "dashboard",
                     "Resource": [f"collection/{COLLECTION_NAME}"]},
                ],
                "AllowFromPublic": True,
            }]),
        )

        # ── Collection ───────────────────────────────────────────────
        self.collection = aoss.CfnCollection(
            self, "Collection",
            name=COLLECTION_NAME,
            type="VECTORSEARCH",
            # R6: Cohere reference removed from description
            description="AV clips search — Cosmos-Embed1 visual kNN + BM25 metadata",
        )
        self.collection.apply_removal_policy(RemovalPolicy.DESTROY)
        self.collection.add_dependency(encryption_policy)
        self.collection.add_dependency(network_policy)

        # ── IAM Role: CurateAossRole ─────────────────────────────────
        # R1: no hardcoded account/region — uses self.account/self.region
        self.role = iam.Role(
            self, "CurateAossRole",
            assumed_by=iam.CompositePrincipal(
                iam.ServicePrincipal("ec2.amazonaws.com"),
            ),
            description="Role for curate AOSS ingest and query operations",
        )
        self.role.add_to_policy(iam.PolicyStatement(
            actions=["aoss:APIAccessAll"],
            resources=[self.collection.attr_arn],
        ))
        # R6: Cohere IAM removed — only Claude/Nova used in enrichment stack

        # ── AOSS Data Access Policy (Lambda custom resource) ─────────
        # Custom resource bypasses CfnAccessPolicy CF handler issues.
        # Lambda resolves optional principals (NCore, enrichment) from SSM
        # at deploy time; absent SSM params → not connected, policy deployed without them.
        policy_fn = lambda_.Function(
            self, "AossPolicyFn",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            code=lambda_.Code.from_inline(_AOSS_POLICY_HANDLER),
            timeout=Duration.minutes(1),
        )
        # AOSS policy management APIs (CreateAccessPolicy, UpdateAccessPolicy, etc.)
        # do not support resource-level permissions — wildcard is required. See:
        # https://docs.aws.amazon.com/opensearch-service/latest/developerguide/security-iam-serverless.html
        policy_fn.add_to_role_policy(iam.PolicyStatement(
            actions=[
                "aoss:CreateAccessPolicy",
                "aoss:UpdateAccessPolicy",
                "aoss:DeleteAccessPolicy",
                "aoss:GetAccessPolicy",
            ],
            resources=["*"],
        ))
        # R1: self.region/self.account instead of hardcoded values
        # R2: /idp/* SSM paths instead of /shared/*
        policy_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/*"],
        ))

        provider = cr.Provider(
            self, "AossPolicyProvider",
            on_event_handler=policy_fn,
        )

        # Static principals for the data access policy
        static_principals = [
            self.role.role_arn,
        ]

        # Optional: grant an external operator/diagnostics role read access to
        # AOSS. Off by default (public release). Enable with:
        #   cdk deploy -c diagnostics_role_arn=arn:aws:iam::<acct>:role/<name>
        # or a bare role name (resolved against this account).
        diagnostics_role = self.node.try_get_context("diagnostics_role_arn")
        if diagnostics_role:
            if not diagnostics_role.startswith("arn:"):
                diagnostics_role = (
                    f"arn:aws:iam::{cdk.Stack.of(self).account}:role/{diagnostics_role}"
                )
            static_principals.append(diagnostics_role)

        access_policy_cr = cdk.CustomResource(
            self, "AossDataAccessPolicy",
            service_token=provider.service_token,
            resource_type="Custom::AossAccessPolicy",
            properties={
                "Name": f"{COLLECTION_NAME}-access",
                "StaticPrincipals": json.dumps(static_principals),
                "OptionalSsmPrincipalParams": json.dumps(ALL_OPTIONAL_SSM_PARAMS),
                "PolicyRules": json.dumps(AOSS_POLICY_RULES),
                # Force re-evaluation on every deploy so newly-published SSM
                # params (from pipeline/enrichment stacks) get picked up.
                # Without this, the CR only fires on initial create.
                "ForceUpdate": str(__import__('time').time()),
            },
        )
        access_policy_cr.node.add_dependency(self.collection)

        # ── EventBridge: auto-refresh AOSS access policy on SSM changes ────
        # When pipeline/enrichment/fiftyone/ncore stacks publish their role ARN
        # to SSM, this rule triggers the AossPolicyFn to re-resolve principals.
        # Eliminates the need for a manual second-pass AOSS refresh after deploy.
        #
        # SSM Parameter Store emits native EventBridge events for Create/Update
        # operations — no CloudTrail dependency required.
        ssm_change_rule = events.Rule(
            self, "AossPolicyRefreshOnSsmChange",
            rule_name="idp-curate-aoss-policy-auto-refresh",
            description="Auto-refresh AOSS data access policy when role ARN SSM params change",
            event_pattern=events.EventPattern(
                source=["aws.ssm"],
                detail_type=["Parameter Store Change"],
                detail={
                    "name": [{"prefix": "/idp/curate/"}, {"prefix": "/idp/fiftyone/"}, {"prefix": "/idp/ncore/"}],
                    "operation": ["Create", "Update"],
                },
            ),
        )
        # Target: invoke the same AossPolicyFn with a refresh payload.
        # The Lambda handler already supports Update events — it re-resolves all
        # SSM params and calls UpdateAccessPolicy.
        ssm_change_rule.add_target(
            targets.LambdaFunction(
                policy_fn,
                event=events.RuleTargetInput.from_object({
                    "RequestType": "Update",
                    "ResourceProperties": {
                        "Name": f"{COLLECTION_NAME}-access",
                        "StaticPrincipals": json.dumps(static_principals),
                        "OptionalSsmPrincipalParams": json.dumps(ALL_OPTIONAL_SSM_PARAMS),
                        "PolicyRules": json.dumps(AOSS_POLICY_RULES),
                    },
                    "PhysicalResourceId": f"{COLLECTION_NAME}-access",
                    # EventBridge trigger marker (Lambda can log this for observability)
                    "TriggerSource": "EventBridge:SSMParameterChange",
                }),
            )
        )

        # ── S3 Buckets (output + source) with RemovalPolicy.RETAIN ───
        # R3: CDK-managed buckets with explicit naming convention.
        # Import-or-create: retained buckets survive teardown; on redeploy we
        # import them instead of failing with "bucket already exists".
        output_bucket = import_or_create_bucket(
            self, "OutputBucket",
            bucket_name=f"idp-curate-output-{self.account}-{self.region}",
            region=self.region,
            removal_policy=RemovalPolicy.RETAIN,
            auto_delete_objects=False,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            versioned=True,  # versioning enabled for data lineage
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        source_bucket = import_or_create_bucket(
            self, "SourceBucket",
            bucket_name=f"idp-curate-source-{self.account}-{self.region}",
            region=self.region,
            removal_policy=RemovalPolicy.RETAIN,
            auto_delete_objects=False,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # Grant AOSS role read access to both buckets
        output_bucket.grant_read(self.role)
        source_bucket.grant_read(self.role)

        # ── SSM Parameters — 8 params via SSMRegistry.publish() ──────
        # R2: /idp/curate/* paths instead of /shared/*
        SSMRegistry.publish(
            self, "/idp/curate/aoss-endpoint",
            self.collection.attr_collection_endpoint,
            description="AOSS collection endpoint URL — NCore pipeline + FiftyOne",
        )
        SSMRegistry.publish(
            self, "/idp/curate/aoss-collection-arn",
            self.collection.attr_arn,
            description="AOSS collection ARN — NCore pipeline + FiftyOne",
        )
        SSMRegistry.publish(
            self, "/idp/curate/aoss-index-visual",
            "av-clips-visual",
            description="AOSS index name for visual (Cosmos-Embed1 768D kNN)",
        )
        SSMRegistry.publish(
            self, "/idp/curate/aoss-index-metadata",
            "av-clips-metadata",
            description="AOSS index name for metadata (BM25 structured filters)",
        )
        SSMRegistry.publish(
            self, "/idp/curate/aoss-index-caption",
            "av-clips-caption",
            description="AOSS index name for captions — index created at runtime by external cosmos-curate Docker; CDK publishes name only",
        )
        SSMRegistry.publish(
            self, "/idp/curate/aoss-index-ncore",
            "ncore-conversions",
            description="AOSS index name for NCore conversion results",
        )
        SSMRegistry.publish(
            self, "/idp/curate/output-bucket",
            output_bucket.bucket_name,
            description="Curate pipeline output bucket — clips, embeddings, metadata",
        )
        SSMRegistry.publish(
            self, "/idp/curate/source-bucket",
            source_bucket.bucket_name,
            description="PAI source dataset bucket (source videos)",
        )

        # Models bucket — HF checkpoints synced via CodeBuild (image stack).
        # Lives here (aoss) so pipeline stack can resolve it at deploy time
        # without circular dependency (pipeline → image for LT, image → pipeline).
        models_bucket = import_or_create_bucket(
            self, "ModelsBucket",
            bucket_name=f"idp-curate-models-{self.account}-{self.region}",
            region=self.region,
            removal_policy=RemovalPolicy.RETAIN,
            auto_delete_objects=False,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )
        SSMRegistry.publish(
            self, "/idp/curate/models-bucket",
            models_bucket.bucket_name,
            description="Curate pipeline models S3 bucket name (HF checkpoints)",
        )

        # Export for image stack CodeBuild grant
        self.models_bucket = models_bucket

        # ── Outputs ──────────────────────────────────────────────────
        cdk.CfnOutput(self, "CollectionEndpoint",
            value=self.collection.attr_collection_endpoint,
            description="OpenSearch Serverless collection endpoint URL",
        )
        cdk.CfnOutput(self, "CollectionArn",
            value=self.collection.attr_arn,
            description="OpenSearch Serverless collection ARN",
        )
        cdk.CfnOutput(self, "OutputBucketName",
            value=output_bucket.bucket_name,
            description="Curate pipeline output bucket",
        )
        cdk.CfnOutput(self, "SourceBucketName",
            value=source_bucket.bucket_name,
            description="PAI source dataset bucket",
        )
