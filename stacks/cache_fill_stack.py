"""CacheFillStack (-c cacheFill=true): a CodeBuild project, started only by cache fill, fills the shared cache
(cache/hf/) and builds the alpasim-base, cosmos-curate, NuRec and scenario images. The GPU runtimes run third-party
code, so with -c cacheReadOnly=true they do not write what later runs read (docs/runbooks/cache-read-only-switch.md)."""

from aws_cdk import (
    CfnOutput,
    Duration,
    Stack,
    aws_codebuild as codebuild,
    aws_iam as iam,
    aws_logs as logs,
)
from constructs import Construct

from stacks import pins, ssm_contract
from stacks.base_stack import (
    CACHE_FILL_MARKER_PREFIX,
    CACHE_PREFIX,
    ECR_PULL_ACTIONS,
    ECR_PUSH_ACTIONS,
    curator_image_statements,
    grant_alpasim_image_cache,
    nurec_image_statements,
    secrets_key_decrypt,
)
from stacks.buckets import deny_list_versions
from stacks.storage import Store

PROJECT_NAME = "pai-auto-cache-fill"
# Outside cache/, so outside the S3 Files file system: only this role can write them (scripts/cache_fill.sh DONE_PREFIX)
FILL_MARKER_PREFIX = CACHE_FILL_MARKER_PREFIX  # read-only runners list it (stacks/base_stack.py grant_cache_client)


class CacheFillStack(Stack):
    def __init__(self, scope: Construct, cid: str, *, artifacts: Store, secrets_key: bool = True, **kw) -> None:
        """secrets_key: the HF token uses SecretsKey of PhysicalAiAutoBase (-c secretsKey)."""
        super().__init__(scope, cid, **kw)

        # From the SSM contract (/pai-auto/artifacts/*): no cross-stack exports
        bucket = artifacts.bucket(self)

        role = iam.Role(
            self,
            "CacheFillRole",
            # Only this stack's project, not another CodeBuild project of the account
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
        bucket.grant_read(role, "code/scripts/cache_fill.sh")
        bucket.grant_read(role, "code/scripts/cache_manifest.json")
        bucket.grant_read(role, "code/scripts/pins.env")  # PIN_* (PhysicalAiAutoBase writes it)
        bucket.grant_read(role, "code/scripts/alpasim_dockerfile.py")  # drops DCGM from the AlpaSim Dockerfile
        # The patches that every build applies to the pinned AlpaSim commit first (docs/alpasim-patches.md)
        bucket.grant_read(role, "code/scripts/alpasim_patches.sh")
        for name in pins.ALPASIM_PATCHES:
            bucket.grant_read(role, f"code/scripts/patches/{name}")
        bucket.grant_read(role, CACHE_PREFIX + "*")
        bucket.grant_put(role, CACHE_PREFIX + "*")
        bucket.grant_read(role, FILL_MARKER_PREFIX + "*")
        bucket.grant_put(role, FILL_MARKER_PREFIX + "*")
        deny_list_versions(bucket, role)  # grant_read allows s3:List* on the bucket
        grant_alpasim_image_cache(self, role, push=True)
        bucket.grant_read(
            role, "code/scripts/curator_dockerfile.py"
        )  # FILL=curator: pins FROM and rejects other images
        for st in curator_image_statements(self, push=True):
            role.add_to_policy(st)
        for st in nurec_image_statements(self, push=True):  # FILL=nurec: only this role pushes the NuRec images
            role.add_to_policy(st)
        # FILL=scenario: only this role pushes the scenario preview image; the preview job only pulls
        for rel in pins.SCENARIO_IMAGE_FILES.values():
            bucket.grant_read(role, f"code/{rel}")
        role.add_to_policy(
            iam.PolicyStatement(
                actions=ECR_PULL_ACTIONS + ECR_PUSH_ACTIONS,
                resources=[
                    self.format_arn(service="ecr", resource="repository", resource_name=pins.SCENARIO_IMAGE_REPO)
                ],
            )
        )

        hf_secret_arn = ssm_contract.read(self, "base", "hf-secret-arn")
        if secrets_key:  # CodeBuild grants GetSecretValue for the variable below; the key is SecretsKey
            role.add_to_policy(secrets_key_decrypt(self, hf_secret_arn))

        # Not in a VPC: the CodeBuild-managed network reaches HF, GitHub, GHCR, ECR, S3 and the nvidia/cuda registry,
        # with no NAT charges and no inbound rules.
        project = codebuild.Project(
            self,
            "CacheFill",
            project_name=PROJECT_NAME,
            description="Fill the shared cache (cache/hf/, pinned HF revisions) and push alpasim-base, with "
            "FILL=curator cosmos-curate, with FILL=nurec the NuRec images and with FILL=scenario the scenario image "
            "(scripts/cache_fill.sh). GPU runtimes only read them.",
            role=role,
            encryption_key=bucket.encryption_key,  # logs and temporary data use the bucket key too (no artifacts)
            timeout=Duration.hours(8),
            environment=codebuild.BuildEnvironment(
                build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                # 8 vCPU / 15 GB / 128 GB disk. FILL=nurec overrides it with BUILD_GENERAL1_XLARGE for the Bazel
                # build (bin/cache_fill.py)
                compute_type=codebuild.ComputeType.LARGE,
                # The NuRec build steps run on Docker's default bridge network, so they cannot reach the build
                # container's Docker API
                privileged=True,  # docker buildx (the alpasim-base build)
            ),
            environment_variables={
                "BUCKET": codebuild.BuildEnvironmentVariable(value=bucket.bucket_name),
                "FILL": codebuild.BuildEnvironmentVariable(value="all"),
                "MODELS": codebuild.BuildEnvironmentVariable(value="default"),
                "FORCE": codebuild.BuildEnvironmentVariable(value="0"),
                # Resolves at run time: the value is not in the template or the logs. cache fill starts an
                # image build with an empty HF_TOKEN (bin/cache_fill.py NO_TOKEN)
                "HF_TOKEN": codebuild.BuildEnvironmentVariable(
                    type=codebuild.BuildEnvironmentVariableType.SECRETS_MANAGER, value=hf_secret_arn
                ),
            },
            logging=codebuild.LoggingOptions(
                cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=logs.LogGroup(self, "CacheFillLogs"))
            ),
            build_spec=codebuild.BuildSpec.from_object(
                {
                    "version": "0.2",
                    "phases": {
                        # For the venv of cache_fill.sh; the 3.14 runtime of STANDARD_7_0 is not checked
                        "install": {"runtime-versions": {"python": "3.12"}},
                        "build": {
                            "commands": [
                                'aws s3 cp "s3://$BUCKET/code/scripts/cache_fill.sh" /tmp/cache_fill.sh --quiet',
                                "bash /tmp/cache_fill.sh",
                            ]
                        },
                    },
                }
            ),
        )
        ssm_contract.publish(self, "cache-fill", "project-name", project.project_name)
        CfnOutput(self, "ProjectName", value=project.project_name)
        CfnOutput(
            self,
            "StartExample",
            value="`cache fill [--models default|all|<key>,…] [--fill all|models|image|curator|nurec|scenario]`",
        )
