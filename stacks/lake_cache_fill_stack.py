"""LakeCacheFillStack: the data-lake side of pai cache fill. A CodeBuild project puts the captions' guardrail word lists
at their data-lake keys and, with the Batch captions, builds the caption image. PhysicalAiAutoIngest ships its code, so
one deploy moves the code, the list and the grants' exact keys together (docs/design/cache-fill.md D2, D6, D7).
"""

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_codebuild as codebuild,
    aws_iam as iam,
    aws_kms as kms,
    aws_logs as logs,
    aws_secretsmanager as sm,
)
from constructs import Construct

from stacks import pins, ssm_contract
from stacks.base_stack import ECR_PULL_ACTIONS, ECR_PUSH_ACTIONS, aws_managed_key
from stacks.ingest_stack import CODE_PREFIX, lake_models
from stacks.storage import Store

PROJECT_NAME = "pai-auto-lake-cache-fill"
# The build's keys under pipeline/ingest/: the script, the pins, its
# list and the licence check; with the image also the build files of the caption image
FILL_CODE = ("cache_fill.sh", "pins.env", "hf_access.py", *pins.LAKE_GENERATED)
IMAGE_CODE = tuple(pins.CAPTION_IMAGE_FILES)


class LakeCacheFillStack(Stack):
    def __init__(self, scope: Construct, cid: str, *, lake: Store, image: bool, secrets_key: bool = True, **kw) -> None:
        """image: the caption job runs on Batch, so the build also makes the caption image. secrets_key: LakeHfToken
        uses LakeSecretsKey, else the AWS managed key."""
        super().__init__(scope, cid, **kw)

        # From the SSM contract: no cross-stack exports
        bucket = lake.bucket(self)

        # It protects only LakeHfToken, which a destroy deletes too: a retained key would bill and protect nothing.
        # 30 days of pending deletion match the deleted secret's recovery window.
        key = (
            kms.Key(
                self,
                "LakeSecretsKey",
                enable_key_rotation=True,
                removal_policy=RemovalPolicy.DESTROY,
                pending_window=Duration.days(30),
                description="pai-auto secrets: HF token of the data-lake fill (PhysicalAiAutoLakeCacheFill LakeSecretsKey)",
            )
            if secrets_key
            else None
        )
        # CDK makes the name and initial value (no name clash in the deletion grace period); pai secrets set hf writes
        # the value. Only LakeCacheFillRole reads it.
        secret = sm.Secret(
            self,
            "LakeHfToken",
            description="Hugging Face token of the designated pipeline account, for the data-lake fill (set with "
            "`secrets set hf`)",
            encryption_key=key,
        )
        if not secrets_key:
            aws_managed_key(secret)

        log_group = logs.LogGroup(self, "LakeCacheFillLogs")
        # S3 on exact keys only, with no list, delete or tagging
        role = iam.Role(
            self,
            "LakeCacheFillRole",
            # Only this stack's project assumes it, no other CodeBuild project of the account
            assumed_by=iam.ServicePrincipal(
                "codebuild.amazonaws.com",
                conditions={
                    "StringEquals": {"aws:SourceAccount": self.account},
                    "ArnLike": {
                        "aws:SourceArn": self.format_arn(
                            service="codebuild", resource="project", resource_name=PROJECT_NAME
                        )
                    },
                },
            ),
        )
        code = (*FILL_CODE, *(IMAGE_CODE if image else ()))
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject"], resources=[bucket.arn_for_objects(CODE_PREFIX + n) for n in code]
            )
        )
        # Head (GetObject) for the skip, one put each; the marker comes last.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject", "s3:PutObject"],
                resources=[bucket.arn_for_objects(m[k]) for m in lake_models().values() for k in ("key", "marker")],
            )
        )
        # The project's encryption key and the data lake objects' SSE-KMS
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Decrypt", "kms:Encrypt", "kms:ReEncrypt*", "kms:GenerateDataKey*"],
                resources=[bucket.encryption_key.key_arn],
            )
        )
        # The SECRETS_MANAGER variable of the project resolves LakeHfToken at the build's start
        role.add_to_policy(
            iam.PolicyStatement(actions=["secretsmanager:GetSecretValue"], resources=[secret.secret_arn])
        )
        if key:
            role.add_to_policy(
                iam.PolicyStatement(
                    actions=["kms:Decrypt"],
                    resources=[key.key_arn],
                    conditions={
                        "StringEquals": {
                            "kms:ViaService": f"secretsmanager.{self.region}.amazonaws.com",
                            "kms:EncryptionContext:SecretARN": [secret.secret_arn],
                        }
                    },
                )
            )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["logs:CreateLogStream", "logs:PutLogEvents"], resources=[log_group.log_group_arn]
            )
        )
        if image:
            # GetAuthorizationToken has no resource-level permissions
            role.add_to_policy(iam.PolicyStatement(actions=["ecr:GetAuthorizationToken"], resources=["*"]))
            role.add_to_policy(
                iam.PolicyStatement(
                    actions=ECR_PULL_ACTIONS + ECR_PUSH_ACTIONS,
                    resources=[
                        self.format_arn(service="ecr", resource="repository", resource_name=pins.CAPTION_IMAGE_REPO)
                    ],
                )
            )

        env = {
            "SIDE": "lake",
            "BUCKET": bucket.bucket_name,
            "FILL": "all",
            "MODELS": "default",
            "FORCE": "0",
            # cache_fill.sh refuses any other repository than the list's
            **({"IMAGE_REPO": pins.CAPTION_IMAGE_REPO} if image else {}),
        }
        # Not in a VPC: the CodeBuild-managed network reaches the Hub, GitHub, PyPI, ECR and S3. No inbound rules.
        project = codebuild.Project(
            self,
            "LakeCacheFill",
            project_name=PROJECT_NAME,
            description="Fill the data lake with the word lists of the captions' text guardrail (one tar each), and "
            "with the Batch captions build pai-auto/cache/caption (scripts/cache_fill.sh SIDE=lake).",
            role=role.without_policy_updates(),
            encryption_key=bucket.encryption_key,  # logs and temporary data (no artifacts)
            timeout=Duration.hours(2),
            environment=codebuild.BuildEnvironment(
                build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                compute_type=codebuild.ComputeType.LARGE,  # the disk of the image build
                privileged=image,  # docker buildx (the caption image build)
            ),
            environment_variables={
                **{k: codebuild.BuildEnvironmentVariable(value=v) for k, v in env.items()},
                # Resolved at run time: the value is not in the template or the logs
                "HF_TOKEN": codebuild.BuildEnvironmentVariable(
                    type=codebuild.BuildEnvironmentVariableType.SECRETS_MANAGER, value=secret.secret_arn
                ),
            },
            logging=codebuild.LoggingOptions(cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=log_group)),
            build_spec=codebuild.BuildSpec.from_object(
                {
                    "version": "0.2",
                    "phases": {
                        # Python 3.12 for cache_fill.sh's venv (a STANDARD_7_0 runtime)
                        "install": {"runtime-versions": {"python": "3.12"}},
                        "build": {
                            "commands": [
                                f'aws s3 cp "s3://$BUCKET/{CODE_PREFIX}cache_fill.sh" /tmp/cache_fill.sh --quiet',
                                "bash /tmp/cache_fill.sh",
                            ]
                        },
                    },
                }
            ),
        )
        ssm_contract.publish_all(
            self, "lake-cache-fill", {"project-name": project.project_name, "hf-secret-arn": secret.secret_arn}
        )
        CfnOutput(self, "ProjectName", value=project.project_name)
        CfnOutput(self, "StartExample", value="`cache fill [--models default|all|<key>,…] [--fill all|models|image]`")
