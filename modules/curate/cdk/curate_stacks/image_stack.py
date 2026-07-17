"""Image Stack — EC2 Image Builder for pre-baked curate AMI.

Builds a custom AMI with (all on EBS root volume — survives AMI creation):
  - Docker image cosmos-curate:1.0.0 in /var/lib/docker (Docker default storage)
  - Pipeline scripts at /opt/curate-scripts/

Models are managed separately via CodeBuild → S3 bucket, synced to instance at
boot (~30s). See _create_model_bootstrap().

Key design decision: Docker stays on EBS default data-root. NVMe instance store
does NOT survive AMI creation, so we never redirect Docker to NVMe during build.
At runtime, pipeline data (S3 sync, output) uses NVMe via volume mounts for
performance, but Docker itself runs from EBS.

The Image Builder pipeline is manual-trigger only. After it runs:
  1. The distribution config auto-creates a new Launch Template version with
     the custom AMI and sets it as $Default (via launchTemplateConfigurations).
  2. EventBridge + Lambda updates SSM `/idp/curate/pipeline-ami-id` for
     observability (humans can check which AMI is active).

SSM reads:
  - /idp/curate/pipeline-launch-template-id (LT ID from pipeline_stack)

SSM publishes:
  - /idp/curate/pipeline-ami-id  (placeholder on first deploy; updated after build)
  - /idp/curate/image-pipeline-arn
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import textwrap
from pathlib import Path

import aws_cdk as cdk
from aws_cdk import (
    Duration,
    custom_resources as cr,
    aws_codebuild as codebuild,
    aws_events as events,
    aws_events_targets as events_targets,
    aws_iam as iam,
    aws_imagebuilder as imagebuilder,
    aws_lambda as lambda_,
    aws_s3 as s3,
    aws_s3_assets as s3_assets,
    aws_ssm as ssm,
)
from constructs import Construct

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent / "shared"))
from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.tags import Tags

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "assets")


def _content_version(*contents: str) -> str:
    """Derive a deterministic semver from content hashes.

    Image Builder components/recipes are immutable — same name+version
    cannot be updated. This generates a unique version that auto-bumps
    whenever any input content changes, avoiding manual version bumps.

    Returns: "major.minor.patch" where each part is 0-255 (from hash bytes).
    """
    h = hashlib.sha256("|".join(contents).encode()).digest()
    return f"{h[0]}.{h[1]}.{h[2]}"

# HuggingFace models to bootstrap — Curate pipeline (~45GB)
HF_CURATE_MODELS = [
    "ttj/sac-logos-ava1-l14-linearMSE",
    "google-bert/bert-large-uncased",
    "openai/clip-vit-large-patch14",
    "nvidia/Cosmos-Embed1-224p",
    "nvidia/Cosmos-Embed1-336p",
    "nvidia/Cosmos-Embed1-448p",
    "nvidia/Cosmos-Reason1-7B",
    "nvidia/Cosmos-Reason2-8B",
]

# Docker image tag — single source of truth for build + verify steps
DOCKER_IMAGE = "cosmos-curate:1.0.0"

# DLAMI SSM public parameter (same base as pipeline_stack)
DLAMI_SSM = "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id"

# Image Builder component YAML — build script that runs as root on the build instance.
#
# KEY DESIGN: NVMe instance store does NOT survive AMI creation. Everything that
# must persist in the AMI goes on the EBS root volume under /opt/cosmos-curate/.
# At runtime, UserData copies from EBS → NVMe for performance.
#
# EBS layout (persists in AMI):
#   /var/lib/docker/  — Docker image cosmos-curate:1.0.0 (native storage)
#   /opt/curate-scripts/ — Pipeline scripts
#
COMPONENT_YAML = textwrap.dedent(f"""\
    name: CosmosCurateBuild
    description: Build cosmos-curate Docker image on EBS
    schemaVersion: 1.0
    phases:
      - name: build
        steps:
          - name: WaitForDLAMI
            action: ExecuteBash
            inputs:
              commands:
                - |
                  echo "=== Waiting for DLAMI setup ==="
                  MAX_WAIT=600
                  ELAPSED=0
                  while [ ! -f /opt/dlami/.setup-complete ] && [ ! -f /var/lib/cloud/instance/boot-finished ]; do
                    if [ $ELAPSED -ge $MAX_WAIT ]; then
                      echo "DLAMI setup did not complete after ${{MAX_WAIT}}s, proceeding anyway"
                      break
                    fi
                    sleep 10
                    ELAPSED=$((ELAPSED + 10))
                  done
                  echo "DLAMI setup complete (or timed out)."
          - name: SetupEBSDirs
            action: ExecuteBash
            inputs:
              commands:
                - |
                  echo "=== Setting up EBS directories (persist in AMI) ==="
                  mkdir -p /opt/curate-scripts
                  chown -R ubuntu:ubuntu /opt/curate-scripts
                  echo "=== Waiting for apt locks (unattended-upgrades on fresh DLAMI) ==="
                  for i in $(seq 1 30); do
                    if fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; then
                      echo "  Lock held, waiting 10s (attempt $i/30)..."
                      sleep 10
                    else
                      break
                    fi
                  done
                  echo "=== Installing ffmpeg (for faststart moov fix) ==="
                  apt-get update -qq && apt-get install -y -qq ffmpeg
          - name: EnsureDocker
            action: ExecuteBash
            inputs:
              commands:
                - |
                  echo "=== Ensuring Docker is running on EBS (default data-root) ==="
                  # IMPORTANT: Keep Docker on default EBS data-root (/var/lib/docker).
                  # NVMe doesn't survive AMI creation. Docker images on EBS DO survive.
                  # No daemon.json override — use default storage.
                  rm -f /etc/docker/daemon.json 2>/dev/null || true
                  systemctl restart docker || systemctl start docker
                  usermod -aG docker ubuntu
                  docker info | grep 'Docker Root Dir'
                  # Create a dedicated buildx builder — fixes "frontend grpc server
                  # closed unexpectedly" crash with the DLAMI's default builder.
                  docker buildx create --use --name curate-builder --driver docker-container
                  docker buildx inspect --bootstrap
                  echo "Buildx builder ready:" && docker buildx ls
          - name: InstallPixi
            action: ExecuteBash
            inputs:
              commands:
                - |
                  echo "=== Installing pixi ==="
                  mkdir -p /opt/cosmos-curate/build/.pixi/bin
                  chown -R ubuntu:ubuntu /opt/cosmos-curate/build
                  rm -rf /home/ubuntu/.pixi 2>/dev/null || true
                  ln -sf /opt/cosmos-curate/build/.pixi /home/ubuntu/.pixi
                  chown -h ubuntu:ubuntu /home/ubuntu/.pixi
                  su - ubuntu -c 'export PIXI_HOME=/opt/cosmos-curate/build/.pixi && curl -fsSL https://pixi.sh/install.sh | bash'
          - name: CloneAndBuildDocker
            action: ExecuteBash
            inputs:
              commands:
                - |
                  echo "=== Cloning cosmos-curate and building Docker image ==="
                  mkdir -p /opt/cosmos-curate/build
                  chown ubuntu:ubuntu /opt/cosmos-curate/build
                  su - ubuntu -c 'git clone --depth 1 --branch v1.4.0 https://github.com/nvidia-cosmos/cosmos-curate.git /opt/cosmos-curate/build/cosmos-curate'
                  su - ubuntu -c '
                    export PATH="/opt/cosmos-curate/build/.pixi/bin:$PATH"
                    cd /opt/cosmos-curate/build/cosmos-curate
                    pixi install
                    pixi run pip install -e .
                    pixi run cosmos-curate image build --curator-path /opt/cosmos-curate/build/cosmos-curate --image-name {DOCKER_IMAGE.split(':')[0]} --image-tag {DOCKER_IMAGE.split(':')[1]}
                  '
                  echo "Docker image built. Verifying..."
                  docker image inspect {DOCKER_IMAGE} > /dev/null && echo "Image verified OK"
          - name: CopyScripts
            action: ExecuteBash
            inputs:
              commands:
                - |
                  echo "=== Copying pipeline scripts to EBS ==="
                  if [ -d /tmp/curate-scripts-asset ]; then
                    cp -r /tmp/curate-scripts-asset/* /opt/curate-scripts/
                  fi
                  chmod +x /opt/curate-scripts/*.sh 2>/dev/null || true
                  chown -R ubuntu:ubuntu /opt/curate-scripts
                  echo 'Scripts ready' > /opt/curate-scripts/.ready
          - name: Cleanup
            action: ExecuteBash
            inputs:
              commands:
                - |
                  echo "=== Cleaning up build workspace ==="
                  # Remove build workspace (pixi, repo clone) but keep Docker image
                  rm -rf /opt/cosmos-curate/build 2>/dev/null || true
                  rm -rf /home/ubuntu/.pixi 2>/dev/null || true
                  apt-get clean 2>/dev/null || true
                  rm -rf /tmp/* 2>/dev/null || true
                  echo "=== AMI build complete ==="
                  echo "Persisted on EBS:"
                  echo "  Docker image: {DOCKER_IMAGE} (in /var/lib/docker)"
                  docker images {DOCKER_IMAGE.split(':')[0]}
                  echo "  Scripts:"
                  ls /opt/curate-scripts/
""")  # nosec B608  # EC2 Image Builder YAML build spec, not SQL; static interpolation


class ImageStack(cdk.Stack):
    """EC2 Image Builder stack for pre-baked curate AMI."""

    def __init__(self, scope: Construct, construct_id: str, *, environment: str = "dev", **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        Tags.apply(self, module="curate", stage="1", environment=environment)

        # ── Scripts asset (uploaded to S3 for the build instance) ──────
        scripts_asset = s3_assets.Asset(
            self, "ScriptsAsset",
            path=os.path.join(ASSETS_DIR, "scripts"),
        )

        # ── IAM Role for Image Builder instance ──────────────────────
        build_role = iam.Role(
            self, "BuildInstanceRole",
            role_name="idp-curate-image-builder-role",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
                iam.ManagedPolicy.from_aws_managed_policy_name("EC2InstanceProfileForImageBuilder"),
            ],
        )
        scripts_asset.grant_read(build_role)

        # S3 logging — Image Builder writes build logs to the output bucket
        build_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:PutObject", "s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::idp-curate-output-{self.account}-{self.region}",
                f"arn:aws:s3:::idp-curate-output-{self.account}-{self.region}/*",
            ],
        ))

        # CloudWatch logs
        build_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/idp/curate/*"],
        ))

        instance_profile = iam.CfnInstanceProfile(
            self, "BuildInstanceProfile",
            instance_profile_name="idp-curate-image-builder-profile",
            roles=[build_role.role_name],
        )

        # ── Image Builder Component ─────────────────────────────────
        component = imagebuilder.CfnComponent(
            self, "CurateBuildComponent",
            name="idp-curate-ami-build",
            platform="Linux",
            version=_content_version(COMPONENT_YAML),
            data=COMPONENT_YAML,
        )

        # ── Scripts download component (downloads S3 asset before main build) ──
        scripts_download_yaml = textwrap.dedent(f"""\
            name: DownloadCurateScripts
            description: Download pipeline scripts from S3 asset
            schemaVersion: 1.0
            phases:
              - name: build
                steps:
                  - name: DownloadScripts
                    action: ExecuteBash
                    inputs:
                      commands:
                        - |
                          echo "=== Downloading scripts asset from S3 ==="
                          mkdir -p /tmp/curate-scripts-asset
                          aws s3 cp "s3://{scripts_asset.s3_bucket_name}/{scripts_asset.s3_object_key}" /tmp/scripts.zip --region "{self.region}"
                          unzip -o /tmp/scripts.zip -d /tmp/curate-scripts-asset
                          echo "Scripts downloaded."
        """)

        scripts_component = imagebuilder.CfnComponent(
            self, "ScriptsDownloadComponent",
            name="idp-curate-scripts-download",
            platform="Linux",
            version=_content_version(scripts_download_yaml),
            data=scripts_download_yaml,
        )

        # ── Image Recipe ──────────────────────────────────────────────
        recipe = imagebuilder.CfnImageRecipe(
            self, "CurateRecipe",
            name="idp-curate-ami",
            version=_content_version(COMPONENT_YAML, scripts_download_yaml, DLAMI_SSM),
            parent_image=ssm.StringParameter.value_from_lookup(self, DLAMI_SSM),
            components=[
                imagebuilder.CfnImageRecipe.ComponentConfigurationProperty(
                    component_arn=scripts_component.attr_arn,
                ),
                imagebuilder.CfnImageRecipe.ComponentConfigurationProperty(
                    component_arn=component.attr_arn,
                ),
            ],
            block_device_mappings=[
                imagebuilder.CfnImageRecipe.InstanceBlockDeviceMappingProperty(
                    device_name="/dev/sda1",
                    ebs=imagebuilder.CfnImageRecipe.EbsInstanceBlockDeviceSpecificationProperty(
                        volume_size=500,
                        volume_type="gp3",
                        encrypted=True,
                        delete_on_termination=True,
                    ),
                ),
            ],
        )

        # ── Infrastructure Configuration ─────────────────────────────
        # Build on g6e — same GPU family as runtime (L40S, 48GB VRAM).
        # g6e required — captioning models need >24GB VRAM.
        infra_config = imagebuilder.CfnInfrastructureConfiguration(
            self, "InfraConfig",
            name="idp-curate-ami-infra",
            instance_profile_name=instance_profile.instance_profile_name,
            instance_types=["g6e.xlarge", "g6e.2xlarge"],
            terminate_instance_on_failure=True,
            logging=imagebuilder.CfnInfrastructureConfiguration.LoggingProperty(
                s3_logs=imagebuilder.CfnInfrastructureConfiguration.S3LogsProperty(
                    s3_bucket_name=f"idp-curate-output-{cdk.Aws.ACCOUNT_ID}-{cdk.Aws.REGION}",
                    s3_key_prefix="image-builder-logs/",
                ),
            ),
        )
        infra_config.add_dependency(instance_profile)

        # ── Distribution Configuration ───────────────────────────────
        # Read the pipeline Launch Template ID from SSM (published by pipeline_stack).
        # On successful build, Image Builder creates a new LT version with the
        # custom AMI and sets it as the default — no pipeline redeploy needed.
        lt_id = ssm.StringParameter.value_for_string_parameter(
            self, "/idp/curate/pipeline-launch-template-id",
        )

        dist_config = imagebuilder.CfnDistributionConfiguration(
            self, "DistConfig",
            name="idp-curate-ami-dist",
            distributions=[
                imagebuilder.CfnDistributionConfiguration.DistributionProperty(
                    region=self.region,
                    ami_distribution_configuration={
                        "Name": "idp-curate-{{imagebuilder:buildDate}}",
                        "AmiTags": {
                            "idp:module": "curate",
                            "idp:purpose": "curate-pipeline-ami",
                        },
                    },
                    launch_template_configurations=[
                        imagebuilder.CfnDistributionConfiguration.LaunchTemplateConfigurationProperty(
                            launch_template_id=lt_id,
                            set_default_version=True,
                        ),
                    ],
                ),
            ],
        )

        # ── Image Pipeline (manual trigger) ──────────────────────────
        pipeline = imagebuilder.CfnImagePipeline(
            self, "CuratePipeline",
            name="idp-curate-ami-pipeline",
            image_recipe_arn=recipe.attr_arn,
            infrastructure_configuration_arn=infra_config.attr_arn,
            distribution_configuration_arn=dist_config.attr_arn,
            status="ENABLED",
            # Manual schedule — no automatic triggers
            schedule=imagebuilder.CfnImagePipeline.ScheduleProperty(
                schedule_expression="cron(0 0 1 1 ? 2099)",
                pipeline_execution_start_condition="EXPRESSION_MATCH_ONLY",
            ),
            image_tests_configuration=imagebuilder.CfnImagePipeline.ImageTestsConfigurationProperty(
                image_tests_enabled=False,
            ),
        )

        # ── CodeBuild Model Bootstrap (HF → S3) ──────────────────────
        self._create_model_bootstrap()

        # ── SSM Publish ──────────────────────────────────────────────
        # AMI param: NOT managed by CDK to prevent overwrite on redeploy.
        # On first deploy, deploy.sh seeds it with the DLAMI. Image Builder
        # auto-updates it via EventBridge rule below on successful builds.
        # The pipeline stack reads it at deploy time via SSM lookup.
        dlami_ami_id = ssm.StringParameter.value_for_string_parameter(self, DLAMI_SSM)

        # ── Auto-update AMI param on Image Builder success ───────────
        # Lambda triggered by EventBridge when Image Builder builds succeed.
        # Also seeds the param on first deploy if it doesn't exist.
        ami_update_fn = lambda_.Function(
            self, "AmiUpdateFn",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            timeout=cdk.Duration.seconds(30),
            environment={
                "DEFAULT_AMI_ID": dlami_ami_id,
            },
            code=lambda_.Code.from_inline(
                "import boto3, json, os\n"
                "def handler(event, context):\n"
                "    ssm = boto3.client('ssm')\n"
                "    param_name = '/idp/curate/pipeline-ami-id'\n"
                "    # If called by EventBridge (Image Builder success)\n"
                "    if 'detail' in event:\n"
                "        detail = event['detail']\n"
                "        state = detail.get('state', {}).get('status', '')\n"
                "        if state != 'AVAILABLE':\n"
                "            print(f'Ignoring non-AVAILABLE state: {state}')\n"
                "            return {'action': 'IGNORED'}\n"
                "        # EB state-change events put the ARN in top-level 'resources',\n"
                "        # NOT in 'detail'. Fall back to detail field for safety.\n"
                "        image_arn = detail.get('image-build-version-arn', '')\n"
                "        if not image_arn:\n"
                "            resources = event.get('resources', [])\n"
                "            image_arn = resources[0] if resources else ''\n"
                "        if not image_arn:\n"
                "            print(f'No image ARN in event: {json.dumps(event)[:800]}')\n"
                "            return {'action': 'ERROR', 'reason': 'no image_arn'}\n"
                "        ib = boto3.client('imagebuilder')\n"
                "        resp = ib.get_image(imageBuildVersionArn=image_arn)\n"
                "        amis = resp['image'].get('outputResources', {}).get('amis', [])\n"
                "        ami_id = amis[0].get('image', '') if amis else ''\n"
                "        if not ami_id.startswith('ami-'):\n"
                "            print(f'No AMI in GetImage response for {image_arn}')\n"
                "            return {'action': 'ERROR', 'reason': 'no ami from GetImage'}\n"
                "    else:\n"
                "        # Called as Custom Resource (first deploy seed)\n"
                "        try:\n"
                "            ssm.get_parameter(Name=param_name)\n"
                "            print('Param exists, not overwriting')\n"
                "            return {'action': 'PRESERVED'}\n"
                "        except ssm.exceptions.ParameterNotFound:\n"
                "            ami_id = os.environ['DEFAULT_AMI_ID']\n"
                "    ssm.put_parameter(\n"
                "        Name=param_name, Value=ami_id,\n"
                "        Type='String', Overwrite=True,\n"
                "        Description='Curate pipeline AMI (auto-updated by Image Builder)',\n"
                "    )\n"
                "    print(f'Updated {param_name} to {ami_id}')\n"
                "    return {'action': 'UPDATED', 'ami_id': ami_id}\n"
            ),
        )
        ami_update_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter", "ssm:PutParameter"],
            resources=[f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/curate/pipeline-ami-id"],
        ))
        ami_update_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["imagebuilder:GetImage"],
            resources=[f"arn:aws:imagebuilder:{self.region}:{self.account}:image/*"],
        ))

        # EventBridge rule: Image Builder → image state change → AVAILABLE
        events.Rule(
            self, "ImageBuilderSuccessRule",
            event_pattern=events.EventPattern(
                source=["aws.imagebuilder"],
                detail_type=["EC2 Image Builder Image State Change"],
                detail={
                    "state": {"status": ["AVAILABLE"]},
                },
            ),
            targets=[events_targets.LambdaFunction(ami_update_fn)],
        )

        # Seed the param on first deploy (Custom Resource)
        cr.AwsCustomResource(
            self, "AmiParamSeed",
            on_create=cr.AwsSdkCall(
                service="Lambda",
                action="invoke",
                parameters={
                    "FunctionName": ami_update_fn.function_name,
                    "Payload": json.dumps({"seed": True}),
                },
                physical_resource_id=cr.PhysicalResourceId.of("ami-param-seed"),
            ),
            policy=cr.AwsCustomResourcePolicy.from_statements([
                iam.PolicyStatement(
                    actions=["lambda:InvokeFunction"],
                    resources=[ami_update_fn.function_arn],
                ),
            ]),
        )
        SSMRegistry.publish(
            self, "/idp/curate/image-pipeline-arn",
            pipeline.attr_arn,
            "EC2 Image Builder pipeline ARN for curate AMI",
        )

        # ── Outputs ──────────────────────────────────────────────────
        cdk.CfnOutput(self, "ImagePipelineArn", value=pipeline.attr_arn,
                       description="Trigger with: aws imagebuilder start-image-pipeline-execution --image-pipeline-arn <arn>")
        cdk.CfnOutput(self, "BuildInstanceRoleArn", value=build_role.role_arn)
        cdk.CfnOutput(self, "ModelsBucketName", value=self.models_bucket_name)

    def _create_model_bootstrap(self):
        """Create CodeBuild project to download HF models to S3.

        Pattern: same as transfer/_create_model_bootstrap().
        Downloads each model one at a time (snapshot_download → s3 sync → cleanup)
        to avoid disk-full on the CodeBuild instance.
        Auto-triggered on deploy via AwsCustomResource (fire-and-forget).
        """
        hf_token_param = "/idp/credentials/hf-token"  # nosec B105  # SSM parameter path, not a secret value

        # Models bucket is created by aoss_stack; look up by name from SSM
        self.models_bucket_name = SSMRegistry.get(self, "/idp/curate/models-bucket")
        models_bucket = s3.Bucket.from_bucket_name(
            self, "ModelsBucket", self.models_bucket_name
        )

        # CodeBuild role — S3 write to models bucket + SSM get HF token
        codebuild_role = iam.Role(
            self,
            "CodeBuildRole",
            assumed_by=iam.ServicePrincipal("codebuild.amazonaws.com"),
        )
        codebuild_role.add_to_policy(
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
        models_bucket.grant_read_write(codebuild_role)
        codebuild_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    f"arn:aws:ssm:{self.region}:{self.account}:parameter{hf_token_param}",
                ],
            )
        )

        # CodeBuild project
        bootstrap_project = codebuild.Project(
            self,
            "ModelBootstrapProject",
            project_name="curate-model-bootstrap",
            description="Download HuggingFace model checkpoints to S3 for curate pipeline",
            role=codebuild_role,
            environment=codebuild.BuildEnvironment(
                build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                compute_type=codebuild.ComputeType.LARGE,  # 8 vCPU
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
                            f"export HF_TOKEN=$(aws ssm get-parameter --name {hf_token_param} --with-decryption --query Parameter.Value --output text --region {self.region})",
                            "export HUGGINGFACE_HUB_CACHE=/tmp/hf-cache",
                            "mkdir -p $HUGGINGFACE_HUB_CACHE",
                            # Download, sync, and clean up each model one at a time to avoid disk full
                            *[line for model in HF_CURATE_MODELS for line in [
                                f"echo '=== Downloading {model} ===' && mkdir -p /tmp/models/{model.split('/')[-1]}",
                                f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{model}', local_dir='/tmp/models/{model.split('/')[-1]}')\"",
                                f"aws s3 sync /tmp/models/{model.split('/')[-1]}/ s3://{self.models_bucket_name}/{model}/ --region {self.region}",
                                f"rm -rf /tmp/models/{model.split('/')[-1]} /tmp/hf-cache/*",
                            ]],
                            # Verify upload
                            f"echo '=== Models in S3 ===' && aws s3 ls s3://{self.models_bucket_name}/ --region {self.region}",
                        ],
                    },
                },
            }),
            timeout=Duration.minutes(150),  # ~45GB of models — large nvidia checkpoints need time
        )

        # Auto-trigger model bootstrap on deploy (fire-and-forget)
        cr.AwsCustomResource(
            self,
            "ModelBootstrapTrigger",
            on_create=cr.AwsSdkCall(
                service="CodeBuild",
                action="startBuild",
                parameters={"projectName": bootstrap_project.project_name},
                physical_resource_id=cr.PhysicalResourceId.of("curate-model-bootstrap-trigger"),
                output_paths=["build.id"],
            ),
            policy=cr.AwsCustomResourcePolicy.from_sdk_calls(
                resources=[bootstrap_project.project_arn],
            ),
        )
