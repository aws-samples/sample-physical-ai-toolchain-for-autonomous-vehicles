"""
AutolabellingServingStack — g6.xlarge inference server.

Instance:  g6.xlarge (1x L4 24 GB, 4 vCPUs, 16 GB RAM)
AMI:       Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) 20260324
EBS:       100 GB gp3 (model weights only, no training data)

Context keys (cdk.json):
  autolabelling:ami_ssm_param  Override SSM path for DL AMI (optional)
  gateway_ips                  List of CIDR strings for ingress rules
  admin_ip                     Optional additional admin IP in CIDR notation
  desired                      ASG desired capacity (default 1 — always-on for inference)

SSM inputs:
  /idp/shared/key-pair-name    EC2 key pair name (operator pre-req)
  /idp/autolabelling/models-bucket  Models bucket name (from training stack)
  /idp/ncore/output-bucket     NCore output bucket name

Usage:
  cd modules/autolabelling/cdk && npx cdk deploy idp-autolabelling-serving
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import aws_cdk as cdk
from aws_cdk import (
    aws_autoscaling as autoscaling,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_s3 as s3,
    aws_s3_assets as s3_assets,
    aws_s3_deployment as s3deploy,
)
from constructs import Construct
from idp_constructs import SSMRegistry, Tags

# ── Constants ────────────────────────────────────────────────────────────────
INSTANCE_TYPE = "g6.xlarge"
EBS_SIZE_GB = 100

# Scripts dir relative to this file
_HERE = os.path.dirname(os.path.abspath(__file__))
_ASSETS_DIR = os.path.join(_HERE, "..", "assets")
# Model weights seeded into models-bucket at deploy time (serving_bootstrap.sh reads v3-best-model/).
_MODELS_DIR = os.path.join(_HERE, "..", "assets", "models")
# Inference checkpoint — NOT shipped with this MIT-0 sample (non-commercial
# NuScenes lineage; see assets/models/README.md). Operators drop their own
# checkpoint here before deploying. Its presence gates the GPU inference server.
_WEIGHTS_FILE = os.path.join(_MODELS_DIR, "v3-best-model", "centerpoint_v3_epoch20_inference.pth")


class AutolabellingServingStack(cdk.Stack):
    """CDK stack for the CenterPoint V3 inference server."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        weights_present: Optional[bool] = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ── Tags (Phase 3: validation deploy) ────────────────────────────
        Tags.apply(self, module="autolabelling", stage="validation", environment=environment)

        # ── Models bucket — owned here, published for training stack via SSM ──
        # Serving creates and owns this bucket. Training reads SSM param to push checkpoints.
        models_bucket = s3.Bucket(
            self, "ModelsBucket",
            bucket_name=f"idp-autolabelling-models-{self.account}-{self.region}",
            versioned=True,
            removal_policy=cdk.RemovalPolicy.RETAIN,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )
        SSMRegistry.publish(
            self,
            "/idp/autolabelling/models-bucket",
            models_bucket.bucket_name,
            "Autolabelling models bucket (owned by serving; consumed by training)",
        )

        # ── Weights gate ─────────────────────────────────────────────────
        # The inference checkpoint is not distributed with this sample (its
        # NuScenes lineage is non-commercial / OSPR-blocked). If no checkpoint
        # is present at synth time, stand up the models bucket only and skip the
        # GPU inference server so the deploy still succeeds gracefully. Train a
        # checkpoint (training stack) or drop a permissively-licensed one at
        # assets/models/v3-best-model/ and redeploy to enable inference.
        if weights_present is None:
            weights_present = os.path.isfile(_WEIGHTS_FILE)
        if not weights_present:
            msg = (
                "autolabelling: no inference checkpoint found at "
                "assets/models/v3-best-model/centerpoint_v3_epoch20_inference.pth — "
                "skipping the GPU inference server. The models bucket is still "
                "created so a trained checkpoint can be published later. "
                "FiftyOne av-search inference will be unavailable until then."
            )
            print(f"\n\033[33mWARNING: {msg}\033[0m\n", file=sys.stderr)
            cdk.CfnOutput(self, "WeightsMissing", value="true", description=msg)
            cdk.CfnOutput(
                self, "ModelsBucketName", value=models_bucket.bucket_name,
                description="Upload a checkpoint under v3-best-model/ then redeploy to enable inference.",
            )
            return

        s3deploy.BucketDeployment(
            self, "ModelsDeployment",
            sources=[s3deploy.Source.asset(_MODELS_DIR)],
            destination_bucket=models_bucket,
            destination_key_prefix="",
            prune=False,
        )
        models_bucket_name = models_bucket.bucket_name

        # ── AMI via SSM public parameter (same pattern as alpasim) ────────
        ami_ssm_param = self.node.try_get_context("autolabelling:ami_ssm_param") or \
            "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id"

        # ── Key pair via shared SSM parameter (operator pre-req) ─────────
        key_pair_name = SSMRegistry.get(self, "/idp/shared/key-pair-name")
        gateway_ips = self.node.try_get_context("gateway_ips")
        if not gateway_ips:
            raise ValueError(
                "Required: set gateway_ips in cdk.json or via "
                '--context gateway_ips=["<YOUR_IP>/32"]'
            )
        # try_get_context returns a raw string when passed via CLI; JSON-parse it.
        import json as _json
        if isinstance(gateway_ips, str):
            try:
                gateway_ips = _json.loads(gateway_ips)
            except ValueError:
                gateway_ips = [gateway_ips]
        # 'destroy' sentinel — skip SG rules when called from teardown
        gateway_ips = [ip for ip in gateway_ips if ip != "destroy"]

        # ── NCore output bucket (deploy-time) ────────────────────────────
        # Real data dependency: the serving instance reads NCore V4 clips directly
        # from this bucket at runtime (NCORE_BUCKET in bootstrap). For a standalone
        # deploy, override the ncore module lookup via context:
        #   -c ncore_output_bucket=<bucket-name>
        # Otherwise it resolves the ncore module's published SSM param.
        bucket_name = (
            self.node.try_get_context("ncore_output_bucket")
            or SSMRegistry.get(self, "/idp/ncore/output-bucket")
        )

        # ── Optional admin_ip context ────────────────────────────────────
        admin_ip: Optional[str] = self.node.try_get_context("admin_ip")
        admin_cidr = (f"{admin_ip}/32" if "/" not in admin_ip else admin_ip) if admin_ip else None

        # ── desired_capacity context — default 0 (scale to zero) ─────────
        desired = int(self.node.try_get_context("desired") or "1")

        # ── VPC (default VPC — portable, all AZs) ───────────────────────
        vpc = ec2.Vpc.from_lookup(self, "VPC", is_default=True)

        # ── Security group ───────────────────────────────────────────────
        sg = ec2.SecurityGroup(
            self, "ServingSG",
            vpc=vpc,
            description="Autolabelling serving - SSH + inference API",
            allow_all_outbound=True,
        )
        for cidr in gateway_ips:
            sg.add_ingress_rule(
                ec2.Peer.ipv4(cidr),
                ec2.Port.tcp(22),
                f"Gateway SSH ({cidr})",
            )
            sg.add_ingress_rule(
                ec2.Peer.ipv4(cidr),
                ec2.Port.tcp(8080),
                f"Gateway inference API ({cidr})",
            )
        if admin_cidr:
            sg.add_ingress_rule(
                ec2.Peer.ipv4(admin_cidr),
                ec2.Port.tcp(22),
                "Admin SSH",
            )
            sg.add_ingress_rule(
                ec2.Peer.ipv4(admin_cidr),
                ec2.Port.tcp(8080),
                "Admin inference API",
            )

        # Allow intra-VPC access on inference port (FiftyOne workstation → serving)
        sg.add_ingress_rule(
            ec2.Peer.ipv4(vpc.vpc_cidr_block),
            ec2.Port.tcp(8080),
            "VPC-internal inference API (FiftyOne workstation)",
        )

        # ── IAM role ─────────────────────────────────────────────────────
        role = iam.Role(
            self, "ServingRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )

        # Read access to NCore output bucket (pull model weights)
        # bucket_name is a deploy-time SSM token; Fn.sub wraps it into a valid ARN
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                cdk.Fn.sub("arn:aws:s3:::${BucketName}", {"BucketName": bucket_name}),
                cdk.Fn.sub("arn:aws:s3:::${BucketName}/*", {"BucketName": bucket_name}),
            ],
        ))

        # Read-only access to models-bucket (model weights + configs)
        models_bucket.grant_read(role)

        # IAM: allow writing SSM parameter for serving URL discovery at runtime
        # The EC2 instance writes /idp/autolabelling/endpoint after health check
        role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter", "ssm:GetParameter"],
            resources=[
                cdk.Fn.sub("arn:aws:ssm:${AWS::Region}:${AWS::AccountId}:parameter/idp/autolabelling/endpoint"),
            ],
        ))

        # ── S3 Assets ────────────────────────────────────────────────────
        # Bootstrap script (installs everything on the instance)
        bootstrap_asset = s3_assets.Asset(
            self, "ServingBootstrapAsset",
            path=os.path.join(_ASSETS_DIR, "serving_bootstrap.sh"),
        )
        bootstrap_asset.grant_read(role)

        # Source scripts (inference_server.py)
        src_asset = s3_assets.Asset(
            self, "ServingSrcAsset",
            path=os.path.join(_ASSETS_DIR, "serving"),
            exclude=["__pycache__", "*.pyc", ".venv", "*.egg-info"],
        )
        src_asset.grant_read(role)

        # OpenPCDet patch — adds the torch_scatter fallback to the upstream
        # dynamic_pillar_vfe.py (applied to a pinned clone at boot, so we don't
        # vendor the Apache-2.0 file). See assets/patches/README.md.
        dpvfe_patch_asset = s3_assets.Asset(
            self, "ServingDpvfePatch",
            path=os.path.join(_ASSETS_DIR, "patches", "openpcdet-dynamic-pillar-vfe.patch"),
        )
        dpvfe_patch_asset.grant_read(role)

        # ── User data — thin launcher only ───────────────────────────────
        user_data = ec2.UserData.for_linux()
        # Pass bucket names into userdata env (resolved at deploy time)
        user_data.add_commands(
            f"aws s3 cp s3://{bootstrap_asset.s3_bucket_name}/{bootstrap_asset.s3_object_key} /tmp/bootstrap.sh --region {self.region}",
            f"aws s3 cp s3://{src_asset.s3_bucket_name}/{src_asset.s3_object_key} /tmp/src.zip --region {self.region}",
            f"aws s3 cp s3://{dpvfe_patch_asset.s3_bucket_name}/{dpvfe_patch_asset.s3_object_key} /tmp/openpcdet-dynamic-pillar-vfe.patch --region {self.region}",
            # MODELS_BUCKET for model weights; NCORE_BUCKET retained for compatibility
            f"NCORE_BUCKET={bucket_name} MODELS_BUCKET={models_bucket_name} bash /tmp/bootstrap.sh",
        )

        # ── Launch template ──────────────────────────────────────────────
        launch_template = ec2.LaunchTemplate(
            self, "ServingLT",
            launch_template_name="autolabelling-serving",
            instance_type=ec2.InstanceType(INSTANCE_TYPE),
            machine_image=ec2.MachineImage.from_ssm_parameter(ami_ssm_param),
            security_group=sg,
            role=role,
            key_pair=ec2.KeyPair.from_key_pair_name(self, "KeyPair", key_pair_name),
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/sda1",
                    volume=ec2.BlockDeviceVolume.ebs(
                        EBS_SIZE_GB,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        delete_on_termination=True,
                        encrypted=True,
                    ),
                )
            ],
            user_data=user_data,
            require_imdsv2=True,
        )

        # ── ASG — tries all AZs until capacity found ────────────────────
        asg = autoscaling.AutoScalingGroup(
            self, "ServingASG",
            vpc=vpc,
            launch_template=launch_template,
            min_capacity=0,
            max_capacity=1,
            desired_capacity=desired,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
        )

        # ── Outputs ──────────────────────────────────────────────────────
        cdk.CfnOutput(self, "InstanceType", value=INSTANCE_TYPE)
        cdk.CfnOutput(self, "Region", value=self.region)
        cdk.CfnOutput(self, "InferencePort", value="8080")
        cdk.CfnOutput(
            self, "GetIP",
            value=(
                f"aws ec2 describe-instances "
                f"--filters Name=tag:aws:autoscaling:groupName,Values={asg.auto_scaling_group_name} "
                f"Name=instance-state-name,Values=running "
                f"--query 'Reservations[0].Instances[0].PublicIpAddress' "
                f"--output text --region {self.region}"
            ),
            description="Run this to get the instance public IP",
        )
        cdk.CfnOutput(
            self, "HealthCheck",
            value="curl http://<IP>:8080/health",
            description="Health check command (fill in IP from GetIP output)",
        )
