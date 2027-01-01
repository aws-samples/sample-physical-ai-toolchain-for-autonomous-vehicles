"""TrackingStack: experiment tracking with the MLflow App of Amazon SageMaker AI (-c tracking=true;
docs/deploy-and-run.md).

S3 is the truth: the App indexes the run.json files that pai track log writes, so a destroy loses only the aliases and
notes set by hand. Only operator credentials call the App (tests/test_iam_least_privilege.py). -c trackingResults is
off by default: results on PhysicalAI-AV are NVIDIA confidential information (scripts/track.py enforces it).
"""

import aws_cdk as cdk
from aws_cdk import CfnOutput, RemovalPolicy, Stack, aws_iam as iam
from constructs import Construct

from stacks import ssm_contract
from stacks.storage import Store

APP_NAME = "pai-auto-tracking"
# A required setting. It stays empty: pai track log does not call log_artifact.
ARTIFACT_PREFIX = "mlflow/"


class TrackingStack(Stack):
    def __init__(self, scope: Construct, cid: str, *, results: bool, artifacts: Store, **kw) -> None:
        super().__init__(scope, cid, **kw)

        bucket, key_arn = artifacts.ref(self)
        bucket_arn = f"arn:{self.partition}:s3:::{bucket}"
        objects = f"{bucket_arn}/{ARTIFACT_PREFIX}*"

        # Never widen this role beyond mlflow/*: the App reads a model version's source, any S3 URI, with it. The AWS
        # trust policy has no conditions. If the create fails with these, do not remove them: ask the owner
        # (docs/organisation-rollout.md).
        role = iam.Role(
            self,
            "TrackingAppRole",
            assumed_by=iam.ServicePrincipal(
                "sagemaker.amazonaws.com",
                conditions={
                    "StringEquals": {"aws:SourceAccount": self.account},
                    "ArnLike": {
                        "aws:SourceArn": f"arn:{self.partition}:sagemaker:{self.region}:{self.account}:mlflow-app/*"
                    },
                },
            ),
            description="MLflow App service role: the artifacts bucket's mlflow/ prefix only, never widened",
        )
        role.add_to_policy(iam.PolicyStatement(actions=["s3:GetObject", "s3:PutObject"], resources=[objects]))
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:ListBucket"],
                resources=[bucket_arn],
                conditions={"StringLike": {"s3:prefix": [f"{ARTIFACT_PREFIX}*"]}},
            )
        )
        role.add_to_policy(iam.PolicyStatement(actions=["s3:GetBucketLocation"], resources=[bucket_arn]))
        # Bucket Key: the encryption context is the bucket ARN (the prefix grants above limit the objects)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Decrypt", "kms:GenerateDataKey"],
                resources=[key_arn],
                conditions={
                    "StringEquals": {
                        "kms:ViaService": f"s3.{self.region}.amazonaws.com",
                        "kms:EncryptionContext:aws:s3:arn": bucket_arn,
                    }
                },
            )
        )

        # The pinned aws-cdk-lib has no CfnMlflowApp. No model registration: the checkpoints are AlpaSim drivers, not
        # endpoint models. CloudFormation has no KmsKeyId, so the metadata uses an AWS-owned key
        # (docs/organisation-rollout.md).
        app = cdk.CfnResource(
            self,
            "TrackingApp",
            type="AWS::SageMaker::MlflowApp",
            properties={
                "Name": APP_NAME,
                "ArtifactStoreUri": f"s3://{bucket}/{ARTIFACT_PREFIX}",
                "RoleArn": role.role_arn,
                "ModelRegistrationMode": "AutoModelRegistrationDisabled",
            },
        )
        # pai track log can make the index again from run.json, so it goes with the stack
        app.apply_removal_policy(RemovalPolicy.DESTROY)
        app.node.add_dependency(role)  # make the App after the role policy (DefaultPolicy)

        arn = app.get_att("Arn").to_string()
        CfnOutput(self, "TrackingUri", value=arn)
        ssm_contract.publish_all(self, "tracking", {"tracking-uri": arn, "results": "true" if results else "false"})
