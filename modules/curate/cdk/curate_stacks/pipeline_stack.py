"""Pipeline Stack — direct RunInstances + Step Functions for cosmos-curate.

Launch-template + Step Functions orchestration (on-demand GPU via RunInstances)
pattern. Each run launches ONE GPU instance directly via ec2:RunInstances
(LaunchInstanceFn) from the launch template's $Latest version — no ASG, no
MixedInstancesPolicy, no LT-version-refresh dance. The pipeline runs as a
single `docker run --gpus all` on that instance, then it is terminated.

GPU Compatibility:
  L4 (g6) and L40S (g6e) are both Ada Lovelace (sm_89, compute capability 8.9).
  CUDA binaries are fully cross-compatible. AMIs built on one run on either.
  The curate models (Cosmos-Embed1 ~10GB, Cosmos-Reason2-8B ~16GB) fit within
  L4's 24GB VRAM. g6e is preferred for throughput, g6 as capacity fallback.

Instance fallback chain:
  g6e.12xlarge (4× L40S) → g6e.4xlarge (1× L40S) → g6e.2xlarge (1× L40S)
  Note: g6 (L4, 24GB VRAM) is NOT sufficient — captioning model OOMs.
  Regional GPU capacity is frequently constrained — patience required.

State machine flow:
  ScaleUp(ASG desired=1) -> WaitForInstance(SSM agent online) ->
  RunPipeline(SSM RunCommand) -> PollPipeline(loop) ->
  IngestToAOSS(bulk-index to AOSS) -> WaitForAOSSConsistency(15s) ->
  TriggerEnrichment(tag + source SFNs) -> ScaleDown(ASG desired=0) -> Done

Error handling: ScaleDown runs even on pipeline failure (Catch blocks).

Input contract (runtime, via SFN execution input):
  - chunk_start (required): integer, first chunk to process
  - chunk_end (required): integer, last chunk to process (inclusive)
  - sensors (required): sensor subset string — use "all" for all sensors, "minimal" for front camera only
  - limit (required): integer clip limit per chunk — use 0 for unlimited

  Example minimal invocation:
    {"chunk_start": 0, "chunk_end": 1, "sensors": "all", "limit": 0}

  Algorithm defaults (set automatically by SetDefaults state):
  - captioning_algorithm: set from CDK constant (currently "cosmos_r2")
  - embedding_algorithm: set from CDK constant (currently "cosmos-embed1-336p")
  - splitting_algorithm: set from CDK constant (currently "fixed-stride")

Deploy-time SSM reads:
  - /idp/curate/source-bucket, /idp/curate/output-bucket
  - /idp/curate/tag-extraction-sfn-arn, /idp/curate/source-enrichment-sfn-arn
  - /idp/shared/key-pair-name

AMI lifecycle: The Launch Template AMI is resolved at CDK synth time:
  1. CDK context override: -c curate_ami=ami-xxx
  2. SSM /idp/curate/pipeline-ami-id (written by Image Builder's AmiUpdateFn)
  NO FALLBACK — deploy FAILS if no custom AMI exists.
  The base DLAMI does NOT have cosmos-curate pre-installed; building
  from source on the fly is unreliable and wastes 30+ min of GPU time.

  Prerequisites for first deploy:
    1. Deploy idp-curate-image (Image Builder stack)
    2. Run the Image Builder pipeline (~25 min)
    3. Then deploy idp-curate-pipeline (this stack picks up the new AMI)

After Image Builder produces a new AMI, re-run 'cdk deploy idp-curate-pipeline'
to pick it up.

SSM publishes:
  - /idp/curate/pipeline-sfn-arn
  - /idp/curate/pipeline-launch-template-id (for Image Builder dist config)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk import (
    Duration,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_lambda as lambda_,
    aws_logs as logs,
    aws_s3_assets as s3_assets,
    aws_ssm as ssm,
    aws_stepfunctions as sfn,
)
from constructs import Construct

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent / "shared"))
from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.tags import Tags

# DLAMI SSM public parameter — fallback AMI when no custom AMI is available.
DEFAULT_AMI_SSM = "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id"

# SSM parameter where Image Builder publishes the custom AMI.
CUSTOM_AMI_SSM = "/idp/curate/pipeline-ami-id"

# ── Pipeline defaults (configurable via SFN input or env override) ────────────
DEFAULT_EMBEDDING_ALGO = "cosmos-embed1-336p"
DEFAULT_EMBEDDING_DIR = "ce1_embd_336p"  # cosmos-curate output dir for DEFAULT_EMBEDDING_ALGO
DEFAULT_CAPTIONING_ALGO = "cosmos_r2"
DEFAULT_SPLITTING_ALGO = "fixed-stride"


ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "assets")


class PipelineStack(cdk.Stack):
    """CDK stack for ASG-based curate pipeline + Step Functions orchestration."""

    @staticmethod
    def _build_ingest_layer_if_needed(layer_dir: Path) -> None:
        """Run build.sh if python/ is empty or requirements.txt is newer.

        Mirrors EnrichmentStack._build_layer_if_needed. Guarantees the AOSS
        ingest layer asset is a non-empty zip (deps pip-installed into python/),
        preventing the 'Uploaded file must be a non-empty zip' Lambda error.
        """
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
            print(f"[aoss_ingest_layer] Building Lambda layer via {build_script}...")
            subprocess.run(["bash", str(build_script)], check=True)
        # Final safety check — never deploy an empty layer
        if not python_dir.exists() or not any(python_dir.iterdir()):
            raise RuntimeError(f"Layer python/ is empty after build: {python_dir}")

    def __init__(self, scope: Construct, construct_id: str, *, environment: str = "dev", **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        Tags.apply(self, module="curate", stage="2", environment=environment)

        # ── CDK Context Parameters ────────────────────────────────────
        instance_type_str = self.node.try_get_context("curate:instance_type") or "g6e.12xlarge"
        disk_size_gb = int(self.node.try_get_context("curate:disk_size_gb") or 500)

        # ── Shared resource coordinates from SSM ──────────────────────
        dataset_bucket = SSMRegistry.get(self, "/idp/curate/source-bucket")
        output_bucket = SSMRegistry.get(self, "/idp/curate/output-bucket")
        key_pair_name = SSMRegistry.get(self, "/idp/shared/key-pair-name")
        tag_sfn_arn = SSMRegistry.get(self, "/idp/curate/tag-extraction-sfn-arn")
        src_sfn_arn = SSMRegistry.get(self, "/idp/curate/source-enrichment-sfn-arn")
        aoss_endpoint = SSMRegistry.get(self, "/idp/curate/aoss-endpoint")
        aoss_collection_arn = SSMRegistry.get(self, "/idp/curate/aoss-collection-arn")
        index_visual = SSMRegistry.get(self, "/idp/curate/aoss-index-visual")
        index_metadata = SSMRegistry.get(self, "/idp/curate/aoss-index-metadata")
        enrichment_bucket = SSMRegistry.get(self, "/idp/curate/enrichment-bucket")
        models_bucket = SSMRegistry.get(self, "/idp/curate/models-bucket")

        # ── VPC ───────────────────────────────────────────────────────
        vpc = ec2.Vpc.from_lookup(self, "DefaultVpc", is_default=True)

        # ── IAM Role for ASG instances ────────────────────────────────
        instance_role = iam.Role(
            self, "InstanceRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )

        # S3: read source bucket
        instance_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket", "s3:HeadObject"],
            resources=[
                f"arn:aws:s3:::{dataset_bucket}",
                f"arn:aws:s3:::{dataset_bucket}/*",
            ],
        ))
        # S3: read models bucket (synced from HF via CodeBuild)
        instance_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{models_bucket}",
                f"arn:aws:s3:::{models_bucket}/*",
            ],
        ))
        # S3: read/write output bucket
        instance_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{output_bucket}",
                f"arn:aws:s3:::{output_bucket}/*",
            ],
        ))
        # SSM: HF token + models-bucket param (runtime access)
        instance_role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/credentials/hf-token",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/curate/models-bucket",
            ],
        ))
        # KMS decrypt for SSM SecureString
        instance_role.add_to_policy(iam.PolicyStatement(
            actions=["kms:Decrypt"],
            resources=[f"arn:aws:kms:{self.region}:{self.account}:alias/aws/ssm"],
        ))
        # CloudWatch logs for pipeline
        instance_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/idp/curate/*"],
        ))

        # ── Security Group ────────────────────────────────────────────
        instance_sg = ec2.SecurityGroup(
            self, "InstanceSG",
            vpc=vpc,
            description="Curate pipeline GPU instance",
            allow_all_outbound=True,
        )

        # ── UserData ──────────────────────────────────────────────────
        # With a custom AMI, Docker data-root, scripts, and models are
        # pre-baked. UserData only ensures NVMe dirs exist for runtime data.
        # On a base DLAMI (no custom AMI), run-curate.sh handles graceful
        # degradation by building the Docker image on the fly.
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -euo pipefail",
            # ── Mount NVMe instance store ──────────────────────────────
            # g6e.12xlarge has 3.8 TB NVMe instance store — essential for
            # Docker data-root, models, and pipeline I/O performance.
            'ROOT_DEV=$(lsblk -dpno NAME,MOUNTPOINT | grep " /$" | cut -d\' \' -f1 || true)',
            'NVME_DEV=""',
            'for dev in $(lsblk -dpno NAME,TYPE | grep disk | cut -d\' \' -f1); do',
            '  if [ "$dev" != "$ROOT_DEV" ] && [ -b "$dev" ]; then',
            '    NVME_DEV="$dev"',
            '    break',
            '  fi',
            'done',
            'if [ -n "$NVME_DEV" ]; then',
            '  mkfs.ext4 -F "$NVME_DEV" 2>/dev/null || true',
            '  mkdir -p /opt/dlami/nvme',
            '  mount "$NVME_DEV" /opt/dlami/nvme 2>/dev/null || true',
            'fi',
            # Create runtime dirs on NVMe
            "mkdir -p /opt/dlami/nvme/docker",
            "mkdir -p /opt/dlami/nvme/av-data /opt/dlami/nvme/av-curate-output",
            "mkdir -p /opt/dlami/nvme/models /opt/dlami/nvme/cosmos_curate_config",
            "mkdir -p /opt/dlami/nvme/logs /opt/dlami/nvme/build",
            "chown -R ubuntu:ubuntu /opt/dlami/nvme",
            # ── Docker stays on EBS default storage ─────────────────
            # The custom AMI has the Docker image in /var/lib/docker (EBS).
            # Do NOT redirect Docker to NVMe — the image would become invisible.
            # Pipeline data uses NVMe via volume mounts (-v /opt/dlami/nvme:...).
            "usermod -aG docker ubuntu",
            # Signal ready
            "echo 'UserData complete' > /opt/curate-scripts/.ready 2>/dev/null || true",
        )

        # ── Scripts S3 asset (downloaded at runtime, not baked in AMI) ─────
        # CDK deploy uploads the latest scripts to S3. The RunPipeline Lambda
        # downloads them to the instance before running, so AMI rebuilds are
        # NOT required for script changes.
        scripts_asset = s3_assets.Asset(
            self, "ScriptsAsset",
            path=os.path.join(ASSETS_DIR, "scripts"),
        )
        scripts_asset.grant_read(instance_role)

        # ── Launch Template ───────────────────────────────────────────
        # AMI resolution priority:
        #   1. CDK context: -c curate_ami=ami-xxx (explicit override)
        #   2. SSM param /idp/curate/pipeline-ami-id (set by Image Builder)
        #   3. Base DLAMI from public SSM (fallback for first deploy)
        #
        # This resolves at SYNTH TIME (Python), not CFN deploy time.
        # After Image Builder runs, re-run 'cdk deploy idp-curate-pipeline'
        # to pick up the new AMI.
        ami_override = self.node.try_get_context("curate_ami")
        if ami_override:
            ami_id = ami_override
            ami_source = f"context override: {ami_id}"
        else:
            import boto3
            try:
                ssm_client = boto3.client("ssm", region_name=self.region)
                ami_id = ssm_client.get_parameter(Name=CUSTOM_AMI_SSM)["Parameter"]["Value"]
                ami_source = f"SSM {CUSTOM_AMI_SSM}: {ami_id}"
            except Exception:
                # First deploy: Image Builder hasn't run yet.
                # Deploy proceeds with base DLAMI — but run-curate.sh will
                # REFUSE TO RUN if the Docker image isn't pre-baked.
                # After Image Builder completes, redeploy this stack.
                ami_id = None
                ami_source = f"WARNING: base DLAMI fallback (Image Builder hasn't run yet)"
                print(f"  ⚠️  No custom AMI found at {CUSTOM_AMI_SSM}.")
                print(f"  ⚠️  Pipeline will FAIL at runtime until Image Builder produces a custom AMI.")
                print(f"  ⚠️  Run Image Builder, then: ./deploy.sh deploy curate")

        print(f"  Pipeline AMI: {ami_source}")

        if ami_id:
            machine_image = ec2.MachineImage.generic_linux({self.region: ami_id})
        else:
            machine_image = ec2.MachineImage.from_ssm_parameter(DEFAULT_AMI_SSM)

        launch_template = ec2.LaunchTemplate(
            self, "LaunchTemplate",
            launch_template_name="idp-curate-pipeline-lt",
            instance_type=ec2.InstanceType(instance_type_str),
            machine_image=machine_image,
            role=instance_role,
            security_group=instance_sg,
            user_data=user_data,
            key_pair=ec2.KeyPair.from_key_pair_name(self, "KeyPair", key_pair_name),
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/sda1",
                    volume=ec2.BlockDeviceVolume.ebs(
                        disk_size_gb,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        encrypted=True,
                    ),
                ),
            ],
            require_imdsv2=True,
        )

        # ── GPU instance selection (no ASG) ───────────────────────────
        # The pipeline needs exactly one GPU box per run. Instead of an
        # AutoScalingGroup + MixedInstancesPolicy (which caches a launch
        # template *version number* and cannot use "$Latest", forcing a
        # fragile version-refresh dance), the LaunchInstanceFn Lambda calls
        # ec2:RunInstances directly from the launch template's $Latest version
        # and walks this GPU fallback chain on InsufficientInstanceCapacity.
        #   g6e.12xlarge (4x L40S) preferred -> g6e.4xlarge -> g6e.2xlarge
        #   L4/L40S are both Ada Lovelace (sm_89); CUDA binaries cross-compat.
        # RunInstances accepts "$Latest", so a freshly baked Image Builder AMI
        # is used on the next run with zero extra machinery.
        gpu_fallback_types = [instance_type_str, "g6e.4xlarge", "g6e.2xlarge"]

        # ── CloudWatch Log Groups ─────────────────────────────────────
        logs.LogGroup(
            self, "PipelineLogGroup",
            log_group_name="/idp/curate/pipeline",
            retention=logs.RetentionDays.TWO_WEEKS,
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )

        # ==============================================================
        # Lambda functions for Step Functions steps
        # ==============================================================

        lambda_role = iam.Role(
            self, "PipelineLambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AWSLambdaBasicExecutionRole"
                ),
            ],
        )
        # EC2: launch/terminate the single pipeline GPU instance directly
        # from the launch template (no ASG).
        #
        # RunInstances/CreateTags/TerminateInstances DO support resource-level
        # scoping, so we scope them (least-privilege) rather than using "*":
        #  - RunInstances is scoped to the resource types it creates/consumes,
        #    all constrained to this region+account (and the specific launch
        #    template), so this role cannot launch from an arbitrary template.
        #  - CreateTags/TerminateInstances are scoped to instances in this
        #    region+account.
        # The paired Describe* actions genuinely have no resource-level form and
        # stay on "*" (see IAM least-privilege allowlist).
        _ec2_arn = lambda t: f"arn:aws:ec2:{self.region}:{self.account}:{t}"
        lambda_role.add_to_policy(iam.PolicyStatement(
            sid="RunPipelineInstance",
            actions=["ec2:RunInstances"],
            resources=[
                _ec2_arn("instance/*"),
                _ec2_arn("volume/*"),
                _ec2_arn("network-interface/*"),
                _ec2_arn("security-group/*"),
                _ec2_arn("subnet/*"),
                _ec2_arn("key-pair/*"),
                _ec2_arn(f"launch-template/{launch_template.launch_template_id}"),
                # AMIs are region-scoped and not account-owned (public DLAMI /
                # Image Builder output), so they use the region-wildcard form.
                f"arn:aws:ec2:{self.region}::image/*",
            ],
        ))
        lambda_role.add_to_policy(iam.PolicyStatement(
            sid="TagAndTerminatePipelineInstance",
            actions=[
                "ec2:CreateTags",
                "ec2:TerminateInstances",
            ],
            resources=[
                _ec2_arn("instance/*"),
                _ec2_arn("volume/*"),
            ],
        ))
        # Describe* actions do not support resource-level permissions.
        lambda_role.add_to_policy(iam.PolicyStatement(
            actions=[
                "ec2:DescribeInstances",
                "ec2:DescribeInstanceStatus",
            ],
            resources=["*"],
        ))
        # RunInstances must pass the instance profile to the launched EC2.
        lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["iam:PassRole"],
            resources=[instance_role.role_arn],
        ))
        # SSM: describe instance info + send command + get command invocation
        lambda_role.add_to_policy(iam.PolicyStatement(
            actions=[
                "ssm:DescribeInstanceInformation",
                "ssm:SendCommand",
                "ssm:GetCommandInvocation",
            ],
            resources=["*"],
        ))
        # EC2 describe actions do not support resource-level permissions, so
        # they must use Resource "*" (see IAM least-privilege allowlist).
        # DescribeLaunchTemplates(Versions) lets RunInstances resolve $Latest.
        lambda_role.add_to_policy(iam.PolicyStatement(
            actions=[
                "ec2:DescribeLaunchTemplates",
                "ec2:DescribeLaunchTemplateVersions",
            ],
            resources=["*"],
        ))
        # SFN: start enrichment state machines
        lambda_role.add_to_policy(iam.PolicyStatement(
            actions=["states:StartExecution"],
            resources=[
                f"arn:aws:states:{self.region}:{self.account}:stateMachine:idp-curate-tag-extraction",
                f"arn:aws:states:{self.region}:{self.account}:stateMachine:idp-curate-source-enrichment",
            ],
        ))

        # ── Launch Instance Lambda ────────────────────────────────────
        # Launches ONE GPU instance from the launch template's $Latest version,
        # walking the GPU instance-type fallback chain on capacity errors.
        # RunInstances accepts "$Latest" (unlike ASGs), so a freshly baked
        # Image Builder AMI is picked up automatically — no LT-version dance,
        # no ASG, no SSM AMI lookup.
        scale_up_fn = lambda_.Function(
            self, "LaunchInstanceFn",
            function_name="idp-curate-launch-instance",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            role=lambda_role,
            timeout=Duration.seconds(60),
            environment={
                "LAUNCH_TEMPLATE_ID": launch_template.launch_template_id,
                "INSTANCE_TYPES": ",".join(gpu_fallback_types),
                "SUBNET_IDS": ",".join(
                    vpc.select_subnets(subnet_type=ec2.SubnetType.PUBLIC).subnet_ids
                ),
            },
            code=lambda_.Code.from_inline(
                "import boto3, os\n"
                "\n"
                "def handler(event, context):\n"
                "    lt_id = os.environ['LAUNCH_TEMPLATE_ID']\n"
                "    types = os.environ['INSTANCE_TYPES'].split(',')\n"
                "    subnets = os.environ['SUBNET_IDS'].split(',')\n"
                "    ec2 = boto3.client('ec2')\n"
                "\n"
                "    last_err = None\n"
                "    for itype in types:\n"
                "        for subnet in subnets:\n"
                "            try:\n"
                "                resp = ec2.run_instances(\n"
                "                    LaunchTemplate={'LaunchTemplateId': lt_id, 'Version': '$Latest'},\n"
                "                    InstanceType=itype,\n"
                "                    SubnetId=subnet,\n"
                "                    MinCount=1, MaxCount=1,\n"
                "                    TagSpecifications=[{\n"
                "                        'ResourceType': 'instance',\n"
                "                        'Tags': [\n"
                "                            {'Key': 'Name', 'Value': 'idp-curate-pipeline'},\n"
                "                            {'Key': 'idp:module', 'Value': 'curate'},\n"
                "                        ],\n"
                "                    }],\n"
                "                )\n"
                "                iid = resp['Instances'][0]['InstanceId']\n"
                "                print(f'Launched {iid} ({itype} in {subnet}) from LT $Latest')\n"
                "                return {'status': 'LAUNCHED', 'instance_id': iid, 'instance_type': itype}\n"
                "            except ec2.exceptions.ClientError as e:\n"
                "                code = e.response['Error']['Code']\n"
                "                last_err = f'{itype}/{subnet}: {code}'\n"
                "                if code in ('InsufficientInstanceCapacity', 'Unsupported',\n"
                "                            'InstanceLimitExceeded', 'VcpuLimitExceeded'):\n"
                "                    print(f'Capacity miss {last_err}, trying next')\n"
                "                    continue\n"
                "                raise\n"
                "    raise RuntimeError(f'No GPU capacity across fallback chain. Last: {last_err}')\n"
            ),
        )

        # ── Wait For Instance Lambda ──────────────────────────────────
        # Polls the specific instance launched by LaunchInstanceFn until it is
        # running and its SSM agent is Online. No ASG lookup.
        wait_fn = lambda_.Function(
            self, "WaitForInstanceFn",
            function_name="idp-curate-wait-instance",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            role=lambda_role,
            timeout=Duration.seconds(60),
            code=lambda_.Code.from_inline(
                "import boto3\n"
                "\n"
                "def handler(event, context):\n"
                "    instance_id = event['instance_id']\n"
                "    ec2 = boto3.client('ec2')\n"
                "    ssm_client = boto3.client('ssm')\n"
                "    di = ec2.describe_instances(InstanceIds=[instance_id])\n"
                "    state = di['Reservations'][0]['Instances'][0]['State']['Name']\n"
                "    if state != 'running':\n"
                "        return {'ready': False, 'reason': f'instance state: {state}', 'instance_id': instance_id}\n"
                "    ssm_resp = ssm_client.describe_instance_information(\n"
                "        Filters=[{'Key': 'InstanceIds', 'Values': [instance_id]}]\n"
                "    )\n"
                "    if not ssm_resp['InstanceInformationList']:\n"
                "        return {'ready': False, 'reason': 'SSM agent not online', 'instance_id': instance_id}\n"
                "    ping = ssm_resp['InstanceInformationList'][0].get('PingStatus', 'Inactive')\n"
                "    if ping != 'Online':\n"
                "        return {'ready': False, 'reason': f'SSM ping: {ping}', 'instance_id': instance_id}\n"
                "    return {'ready': True, 'instance_id': instance_id}\n"
            ),
        )

        # ── Run Pipeline Lambda ───────────────────────────────────────
        run_pipeline_fn = lambda_.Function(
            self, "RunPipelineFn",
            function_name="idp-curate-run-pipeline",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            role=lambda_role,
            timeout=Duration.seconds(60),
            environment={
                "DATASET_BUCKET": dataset_bucket,
                "OUTPUT_BUCKET": output_bucket,
                "REGION": self.region,
                "SCRIPTS_BUCKET": scripts_asset.s3_bucket_name,
                "SCRIPTS_KEY": scripts_asset.s3_object_key,
                "HF_TOKEN_PARAM": "/idp/credentials/hf-token",
                "MODELS_BUCKET": models_bucket,
            },
            code=lambda_.Code.from_inline(
                "import boto3, os\n"
                "\n"
                "def handler(event, context):\n"
                "    instance_id = event['instance_id']\n"
                "    chunk_start = str(event.get('chunk_start', 0))\n"
                "    chunk_end = str(event.get('chunk_end', 0))\n"
                "    sensors = event.get('sensors', 'all')\n"
                "    limit = str(event.get('limit', 0))\n"
                "    captioning_algo = event.get('captioning_algorithm', '" + DEFAULT_CAPTIONING_ALGO + "')\n"
                "    embedding_algo = event.get('embedding_algorithm', '" + DEFAULT_EMBEDDING_ALGO + "')\n"
                "    splitting_algo = event.get('splitting_algorithm', '" + DEFAULT_SPLITTING_ALGO + "')\n"
                "    ssm = boto3.client('ssm')\n"
                "    resp = ssm.send_command(\n"
                "        InstanceIds=[instance_id],\n"
                "        DocumentName='AWS-RunShellScript',\n"
                "        TimeoutSeconds=7200,\n"
                "        OutputS3BucketName=os.environ['OUTPUT_BUCKET'],\n"
                "        OutputS3KeyPrefix='ssm-logs/',\n"
                "        Parameters={\n"
                "            'commands': [\n"
                "                f'export DATASET_BUCKET={os.environ[\"DATASET_BUCKET\"]}',\n"
                "                f'export OUTPUT_BUCKET={os.environ[\"OUTPUT_BUCKET\"]}',\n"
                "                f'export REGION={os.environ[\"REGION\"]}',\n"
                "                f'export HF_TOKEN_PARAM={os.environ[\"HF_TOKEN_PARAM\"]}',\n"
                "                f'export MODELS_BUCKET={os.environ[\"MODELS_BUCKET\"]}',\n"
                "                f'export CHUNK_START={chunk_start}',\n"
                "                f'export CHUNK_END={chunk_end}',\n"
                "                f'export SENSORS={sensors}',\n"
                "                f'export LIMIT={limit}',\n"
                "                f'export CAPTIONING_ALGO={captioning_algo}',\n"
                "                f'export EMBEDDING_ALGO={embedding_algo}',\n"
                "                f'export SPLITTING_ALGO={splitting_algo}',\n"
                "                '# Download latest scripts from CDK S3 asset (no AMI rebuild needed)',\n"
                "                f'aws s3 cp s3://{os.environ[\"SCRIPTS_BUCKET\"]}/{os.environ[\"SCRIPTS_KEY\"]} /tmp/scripts.zip --region {os.environ[\"REGION\"]} --quiet',\n"
                "                'mkdir -p /opt/curate-scripts && unzip -o -q /tmp/scripts.zip -d /opt/curate-scripts/',\n"
                "                'chmod +x /opt/curate-scripts/*.sh',\n"
                "                'bash /opt/curate-scripts/run-curate.sh',\n"
                "            ],\n"
                "            'executionTimeout': ['7200'],\n"
                "        },\n"
                "    )\n"
                "    command_id = resp['Command']['CommandId']\n"
                "    return {\n"
                "        'command_id': command_id,\n"
                "        'instance_id': instance_id,\n"
                "    }\n"
            ),
        )

        # ── Check Pipeline Lambda ─────────────────────────────────────
        check_pipeline_fn = lambda_.Function(
            self, "CheckPipelineFn",
            function_name="idp-curate-check-pipeline",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            role=lambda_role,
            timeout=Duration.seconds(30),
            code=lambda_.Code.from_inline(
                "import boto3\n"
                "\n"
                "def handler(event, context):\n"
                "    command_id = event['command_id']\n"
                "    instance_id = event['instance_id']\n"
                "    ssm = boto3.client('ssm')\n"
                "    resp = ssm.get_command_invocation(\n"
                "        CommandId=command_id,\n"
                "        InstanceId=instance_id,\n"
                "    )\n"
                "    status = resp['Status']\n"
                "    result = {\n"
                "        'status': status,\n"
                "        'command_id': command_id,\n"
                "        'instance_id': instance_id,\n"
                "    }\n"
                "    if status in ('Success', 'Failed', 'TimedOut', 'Cancelled'):\n"
                "        result['completed'] = True\n"
                "        result['exit_code'] = resp.get('ResponseCode', -1)\n"
                "        if status != 'Success':\n"
                "            result['stderr'] = resp.get('StandardErrorContent', '')[:2000]\n"
                "    else:\n"
                "        result['completed'] = False\n"
                "    return result\n"
            ),
        )

        # ── Scale Down Lambda ─────────────────────────────────────────
        scale_down_fn = lambda_.Function(
            self, "TerminateInstanceFn",
            function_name="idp-curate-terminate-instance",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            role=lambda_role,
            timeout=Duration.seconds(30),
            code=lambda_.Code.from_inline(
                "import boto3\n"
                "\n"
                "def _find(event):\n"
                "    if event.get('instance_id'):\n"
                "        return [event['instance_id']]\n"
                "    for v in event.values():\n"
                "        if isinstance(v, dict):\n"
                "            b = v.get('body', v)\n"
                "            if isinstance(b, dict) and b.get('instance_id'):\n"
                "                return [b['instance_id']]\n"
                "    return []\n"
                "\n"
                "def handler(event, context):\n"
                "    ec2 = boto3.client('ec2')\n"
                "    ids = _find(event)\n"
                "    if not ids:\n"
                "        r = ec2.describe_instances(Filters=[\n"
                "            {'Name': 'tag:Name', 'Values': ['idp-curate-pipeline']},\n"
                "            {'Name': 'instance-state-name', 'Values': ['pending', 'running']},\n"
                "        ])\n"
                "        ids = [i['InstanceId'] for res in r['Reservations'] for i in res['Instances']]\n"
                "    if ids:\n"
                "        ec2.terminate_instances(InstanceIds=ids)\n"
                "        print(f'Terminated {ids}')\n"
                "    return {'status': 'TERMINATED', 'instance_ids': ids}\n"
            ),
        )

        # ── Trigger Enrichment Lambda ─────────────────────────────────
        trigger_enrichment_fn = lambda_.Function(
            self, "TriggerEnrichmentFn",
            function_name="idp-curate-trigger-enrichment",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="index.handler",
            role=lambda_role,
            timeout=Duration.seconds(30),
            environment={
                "TAG_SFN_ARN": tag_sfn_arn,
                "SRC_SFN_ARN": src_sfn_arn,
            },
            code=lambda_.Code.from_inline(
                "import boto3, json, os\n"
                "\n"
                "def handler(event, context):\n"
                "    sfn = boto3.client('stepfunctions')\n"
                "    tag_arn = os.environ['TAG_SFN_ARN']\n"
                "    src_arn = os.environ['SRC_SFN_ARN']\n"
                "    tag_exec = sfn.start_execution(\n"
                "        stateMachineArn=tag_arn,\n"
                "        input=json.dumps({'mode': 'backfill'}),\n"
                "    )\n"
                "    src_exec = sfn.start_execution(\n"
                "        stateMachineArn=src_arn,\n"
                "        input=json.dumps({}),\n"
                "    )\n"
                "    return {\n"
                "        'tag_execution': tag_exec['executionArn'],\n"
                "        'src_execution': src_exec['executionArn'],\n"
                "    }\n"
            ),
        )

        # ── AOSS Ingest Lambda ─────────────────────────────────────
        # Reads curate output from S3, bulk-indexes into AOSS.
        # Separate layer (numpy + opensearchpy) since enrichment layer lacks numpy.
        # Build-time layer: deps are pip-installed into aoss_ingest_layer/python/
        # by build.sh (x86_64, py3.12). Never vendored — mirrors enrichment_layer.
        ingest_layer_path = os.path.join(
            os.path.dirname(__file__), "..", "lambdas", "aoss_ingest_layer"
        )
        self._build_ingest_layer_if_needed(Path(ingest_layer_path))
        ingest_layer = lambda_.LayerVersion(
            self, "IngestDepsLayer",
            description="opensearch-py + numpy + requests-aws4auth for AOSS ingest",
            code=lambda_.Code.from_asset(ingest_layer_path),
            compatible_runtimes=[lambda_.Runtime.PYTHON_3_12],
        )

        ingest_role = iam.Role(
            self, "IngestLambdaRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AWSLambdaBasicExecutionRole"
                ),
            ],
        )
        # S3 read for curate output + write to enrichment bucket (chunk lookup)
        ingest_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{output_bucket}",
                f"arn:aws:s3:::{output_bucket}/*",
                f"arn:aws:s3:::{dataset_bucket}",
                f"arn:aws:s3:::{dataset_bucket}/*",
            ],
        ))
        ingest_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:PutObject"],
            resources=[f"arn:aws:s3:::{enrichment_bucket}/*"],
        ))
        # AOSS data access
        ingest_role.add_to_policy(iam.PolicyStatement(
            actions=["aoss:APIAccessAll"],
            resources=[aoss_collection_arn],
        ))

        ingest_fn = lambda_.Function(
            self, "AossIngestFn",
            function_name="idp-curate-aoss-ingest",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.handler",
            role=ingest_role,
            timeout=Duration.minutes(15),
            memory_size=1024,
            layers=[ingest_layer],
            environment={
                "AOSS_ENDPOINT": aoss_endpoint,
                "OUTPUT_BUCKET": output_bucket,
                "OUTPUT_PREFIX": "av-curate-output",
                "SOURCE_BUCKET": dataset_bucket,
                "ENRICHMENT_BUCKET": enrichment_bucket,
                "REGION": self.region,
                "INDEX_VISUAL": index_visual,
                "INDEX_METADATA": index_metadata,
                "EMBEDDING_DIR": DEFAULT_EMBEDDING_DIR,
            },
            code=lambda_.Code.from_asset(
                os.path.join(os.path.dirname(__file__), "..", "lambdas", "aoss_ingest"),
                exclude=["python/", "requirements.txt", "*.pyc"],
            ),
        )

        sfn_log_group = logs.LogGroup(
            self, "SfnLogGroup",
            removal_policy=cdk.RemovalPolicy.DESTROY,
            retention=logs.RetentionDays.TWO_WEEKS,
        )

        # SFN execution role
        sfn_role = iam.Role(
            self, "SfnRole",
            assumed_by=iam.ServicePrincipal("states.amazonaws.com"),
        )
        sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["lambda:InvokeFunction"],
            resources=[
                scale_up_fn.function_arn,
                wait_fn.function_arn,
                run_pipeline_fn.function_arn,
                check_pipeline_fn.function_arn,
                scale_down_fn.function_arn,
                ingest_fn.function_arn,
                trigger_enrichment_fn.function_arn,
                f"{scale_up_fn.function_arn}:*",
                f"{wait_fn.function_arn}:*",
                f"{run_pipeline_fn.function_arn}:*",
                f"{check_pipeline_fn.function_arn}:*",
                f"{scale_down_fn.function_arn}:*",
                f"{ingest_fn.function_arn}:*",
                f"{trigger_enrichment_fn.function_arn}:*",
            ],
        ))
        # logs:*LogDelivery + DescribeResourcePolicies + DescribeLogGroups require wildcard
        sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogDelivery", "logs:GetLogDelivery",
                     "logs:UpdateLogDelivery", "logs:DeleteLogDelivery",
                     "logs:ListLogDeliveries",
                     "logs:PutResourcePolicy", "logs:DescribeResourcePolicies",
                     "logs:DescribeLogGroups"],
            resources=["*"],
        ))
        sfn_role.add_to_policy(iam.PolicyStatement(
            actions=["logs:PutLogEvents"],
            resources=[
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*",
                f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/vendedlogs/states/idp-curate-*:log-stream:*",
            ],
        ))

        # ASL definition with polling loops
        # Flow: ScaleUp -> WaitBoot -> CheckInstance -> (loop if not ready)
        #       -> RunPipeline -> PollPipeline -> (loop if not done)
        #       -> TriggerEnrichment -> ScaleDown -> Done
        # On any error in the main pipeline path: ScaleDown -> Fail
        sfn_definition = {
            "StartAt": "SetDefaults",
            "States": {
                # Inject algorithm defaults and normalize optional input fields.
                # Minimal trigger: {"chunk_start": 0, "chunk_end": 1}
                # Optional: sensors (default "all"), limit (default 0)
                "SetDefaults": {
                    "Type": "Pass",
                    "Result": {
                        "captioning_algorithm": DEFAULT_CAPTIONING_ALGO,
                        "embedding_algorithm": DEFAULT_EMBEDDING_ALGO,
                        "splitting_algorithm": DEFAULT_SPLITTING_ALGO,
                    },
                    "ResultPath": "$.defaults",
                    "Next": "LaunchInstance",
                },
                "LaunchInstance": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": scale_up_fn.function_arn,
                        "Payload.$": "$",
                    },
                    "ResultSelector": {"instance_id.$": "$.Payload.instance_id"},
                    "ResultPath": "$.launch",
                    "Next": "WaitForBoot",
                    "Catch": [{
                        "ErrorEquals": ["States.ALL"],
                        "ResultPath": "$.error_info",
                        "Next": "ScaleDownOnError",
                    }],
                },
                "WaitForBoot": {
                    "Type": "Wait",
                    "Seconds": 60,
                    "Next": "CheckInstance",
                },
                "CheckInstance": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": wait_fn.function_arn,
                        "Payload": {
                            "instance_id.$": "$.launch.instance_id",
                        },
                    },
                    "ResultSelector": {"body.$": "$.Payload"},
                    "ResultPath": "$.instance_check",
                    "Next": "IsInstanceReady",
                    "Catch": [{
                        "ErrorEquals": ["States.ALL"],
                        "ResultPath": "$.error_info",
                        "Next": "ScaleDownOnError",
                    }],
                },
                "IsInstanceReady": {
                    "Type": "Choice",
                    "Choices": [{
                        "Variable": "$.instance_check.body.ready",
                        "BooleanEquals": True,
                        "Next": "RunPipeline",
                    }],
                    "Default": "WaitAndRetryInstance",
                },
                "WaitAndRetryInstance": {
                    "Type": "Wait",
                    "Seconds": 30,
                    "Next": "CheckInstance",
                },
                "RunPipeline": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": run_pipeline_fn.function_arn,
                        "Payload": {
                            "instance_id.$": "$.instance_check.body.instance_id",
                            "chunk_start.$": "$.chunk_start",
                            "chunk_end.$": "$.chunk_end",
                            "sensors.$": "$.sensors",
                            "limit.$": "$.limit",
                            "captioning_algorithm.$": "$.defaults.captioning_algorithm",
                            "embedding_algorithm.$": "$.defaults.embedding_algorithm",
                            "splitting_algorithm.$": "$.defaults.splitting_algorithm",
                        },
                    },
                    "ResultSelector": {"body.$": "$.Payload"},
                    "ResultPath": "$.pipeline_cmd",
                    "Next": "WaitForPipeline",
                    "Catch": [{
                        "ErrorEquals": ["States.ALL"],
                        "ResultPath": "$.error_info",
                        "Next": "ScaleDownOnError",
                    }],
                },
                "WaitForPipeline": {
                    "Type": "Wait",
                    "Seconds": 60,
                    "Next": "CheckPipeline",
                },
                "CheckPipeline": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": check_pipeline_fn.function_arn,
                        "Payload": {
                            "command_id.$": "$.pipeline_cmd.body.command_id",
                            "instance_id.$": "$.pipeline_cmd.body.instance_id",
                        },
                    },
                    "ResultSelector": {"body.$": "$.Payload"},
                    "ResultPath": "$.pipeline_status",
                    "Next": "IsPipelineDone",
                    "Catch": [{
                        "ErrorEquals": ["States.ALL"],
                        "ResultPath": "$.error_info",
                        "Next": "ScaleDownOnError",
                    }],
                },
                "IsPipelineDone": {
                    "Type": "Choice",
                    "Choices": [
                        {
                            "And": [
                                {"Variable": "$.pipeline_status.body.completed", "BooleanEquals": True},
                                {"Variable": "$.pipeline_status.body.status", "StringEquals": "Success"},
                            ],
                            "Next": "IngestToAOSS",
                        },
                        {
                            "And": [
                                {"Variable": "$.pipeline_status.body.completed", "BooleanEquals": True},
                                {"Not": {"Variable": "$.pipeline_status.body.status", "StringEquals": "Success"}},
                            ],
                            "Next": "ScaleDownOnError",
                        },
                    ],
                    "Default": "WaitForPipeline",
                },
                "IngestToAOSS": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": ingest_fn.function_arn,
                        "Payload.$": "$",
                    },
                    "ResultSelector": {"body.$": "$.Payload"},
                    "ResultPath": "$.ingest",
                    "Next": "WaitForAOSSConsistency",
                    "TimeoutSeconds": 900,
                    "Catch": [{
                        "ErrorEquals": ["States.ALL"],
                        "ResultPath": "$.error_info",
                        "Next": "ScaleDownOnError",
                    }],
                },
                # AOSS eventual consistency: documents are not immediately
                # queryable after bulk ingest. Without this wait, the tag
                # extraction query returns 0 docs.
                "WaitForAOSSConsistency": {
                    "Type": "Wait",
                    "Seconds": 15,
                    "Next": "TriggerEnrichment",
                },
                "TriggerEnrichment": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": trigger_enrichment_fn.function_arn,
                        "Payload.$": "$",
                    },
                    "ResultSelector": {"body.$": "$.Payload"},
                    "ResultPath": "$.enrichment",
                    "Next": "ScaleDown",
                    "Catch": [{
                        "ErrorEquals": ["States.ALL"],
                        "ResultPath": "$.error_info",
                        "Next": "ScaleDownOnError",
                    }],
                },
                "ScaleDown": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": scale_down_fn.function_arn,
                        "Payload.$": "$",
                    },
                    "ResultPath": "$.scale_down",
                    "Next": "Done",
                },
                "ScaleDownOnError": {
                    "Type": "Task",
                    "Resource": "arn:aws:states:::lambda:invoke",
                    "Parameters": {
                        "FunctionName": scale_down_fn.function_arn,
                        "Payload.$": "$",
                    },
                    "ResultPath": "$.scale_down",
                    "Next": "FailPipeline",
                },
                "FailPipeline": {
                    "Type": "Fail",
                    "Error": "PipelineFailed",
                    "Cause": "Pipeline failed. Check SSM RunCommand logs and error_info in execution output.",
                },
                "Done": {
                    "Type": "Succeed",
                },
            },
        }

        state_machine = sfn.CfnStateMachine(
            self, "PipelineSFN",
            state_machine_name="idp-curate-pipeline",
            role_arn=sfn_role.role_arn,
            definition_string=json.dumps(sfn_definition),
            logging_configuration=sfn.CfnStateMachine.LoggingConfigurationProperty(
                destinations=[sfn.CfnStateMachine.LogDestinationProperty(
                    cloud_watch_logs_log_group=sfn.CfnStateMachine.CloudWatchLogsLogGroupProperty(
                        log_group_arn=sfn_log_group.log_group_arn,
                    ),
                )],
                include_execution_data=True,
                level="ALL",
            ),
        )
        state_machine.node.add_dependency(sfn_role)

        # ── SSM Publish ───────────────────────────────────────────────
        SSMRegistry.publish(
            self, "/idp/curate/pipeline-sfn-arn",
            state_machine.ref,
            "Curate pipeline Step Functions ARN",
        )
        SSMRegistry.publish(
            self, "/idp/curate/aoss-ingest-lambda-role-arn",
            ingest_role.role_arn,
            "AOSS ingest Lambda role ARN (for AOSS data access policy)",
        )
        SSMRegistry.publish(
            self, "/idp/curate/pipeline-launch-template-id",
            launch_template.launch_template_id,
            "Curate pipeline Launch Template ID (used by Image Builder dist config)",
        )

        # ── Outputs ───────────────────────────────────────────────────
        cdk.CfnOutput(self, "PipelineSFNArn", value=state_machine.ref)
        cdk.CfnOutput(self, "LaunchTemplateId", value=launch_template.launch_template_id)
