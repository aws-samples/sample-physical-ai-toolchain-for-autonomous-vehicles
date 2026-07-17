"""
AutolabellingTrainingStack — g6e.8xlarge benchmark/training instance.

Instance:  g6e.8xlarge (1× L40S 48 GB, 32 vCPUs, 256 GB RAM)
AMI:       Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) 20260320
EBS:       500 GB gp3 @ 6000 IOPS (OpenPCDet + data + results)

Context keys (cdk.json):
  autolabelling:ami_ssm_param  Override SSM path for DL AMI (optional)
  gateway_ips                  List of CIDR strings for ingress rules
  admin_ip                     Optional additional admin IP in CIDR notation
  desired                      ASG desired capacity (default 0 — scale up only for retraining)

SSM inputs:
  /idp/shared/key-pair-name         EC2 key pair name (operator pre-req)
  /idp/ncore/output-bucket          NCore output bucket name
  /idp/autolabelling/models-bucket  Models bucket (owned by serving stack)

This stack is OPTIONAL. Deploy it only when retraining or benchmarking.
Serving must be deployed first (it owns the models bucket).

Usage:
  cd modules/autolabelling/cdk && npx cdk deploy idp-autolabelling-training
"""
from __future__ import annotations

import os
from typing import Optional

import aws_cdk as cdk
from aws_cdk import (
    aws_autoscaling as autoscaling,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_s3 as s3,
    aws_s3_assets as s3_assets,
)
from constructs import Construct
from idp_constructs import SSMRegistry, Tags

# ── Constants ────────────────────────────────────────────────────────────────
INSTANCE_TYPE = "g6e.8xlarge"
EBS_SIZE_GB = 500
NCORE_DATA_PREFIX = "ncore-v4/"

# Scripts dir relative to this file
_HERE = os.path.dirname(os.path.abspath(__file__))
_ASSETS_DIR = os.path.join(_HERE, "..", "assets")


class AutolabellingTrainingStack(cdk.Stack):
    """CDK stack for the 3D cuboid auto-labelling training/benchmark."""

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
        Tags.apply(self, module="autolabelling", stage="validation", environment=environment)

        # ── Models bucket — owned by serving stack, referenced here ────────
        # Serving publishes /idp/autolabelling/models-bucket; training reads it
        # to know where to push checkpoints. Deploy serving before training.
        models_bucket_name = SSMRegistry.get(self, "/idp/autolabelling/models-bucket")
        models_bucket = s3.Bucket.from_bucket_name(
            self, "ModelsBucketRef", models_bucket_name,
        )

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
        import json as _json
        if isinstance(gateway_ips, str):
            try:
                gateway_ips = _json.loads(gateway_ips)
            except ValueError:
                gateway_ips = [gateway_ips]
        # 'destroy' sentinel — skip SG rules when called from teardown
        gateway_ips = [ip for ip in gateway_ips if ip != "destroy"]

        # ── NCore bucket via SSM (deploy-time resolution) ────────────────
        # ── NCore output bucket (deploy-time) ─────────────────────────────
        # Real data dependency: the training instance reads NCore V4 clips directly
        # from this bucket at runtime (NCORE_OUTPUT_BUCKET in bootstrap). For a
        # standalone deploy, override the ncore module lookup via context:
        #   -c ncore_output_bucket=<bucket-name>
        # Otherwise it resolves the ncore module's published SSM param.
        ncore_bucket_name = (
            self.node.try_get_context("ncore_output_bucket")
            or SSMRegistry.get(self, "/idp/ncore/output-bucket")
        )

        # ── Optional admin_ip context ────────────────────────────────────
        admin_ip: Optional[str] = self.node.try_get_context("admin_ip")
        admin_cidr = (f"{admin_ip}/32" if "/" not in admin_ip else admin_ip) if admin_ip else None

        # ── desired_capacity context — allows scale-to-zero for cost savings ─
        desired = int(self.node.try_get_context("desired") or "0")

        # ── VPC (default VPC — portable, all AZs) ───────────────────────
        vpc = ec2.Vpc.from_lookup(self, "VPC", is_default=True)

        # ── Security group ───────────────────────────────────────────────
        sg = ec2.SecurityGroup(
            self, "TrainingSG",
            vpc=vpc,
            description="Autolabelling training - SSH access only",
            allow_all_outbound=True,
        )
        for cidr in gateway_ips:
            sg.add_ingress_rule(
                ec2.Peer.ipv4(cidr),
                ec2.Port.tcp(22),
                f"Gateway SSH ({cidr})",
            )
        if admin_cidr:
            sg.add_ingress_rule(
                ec2.Peer.ipv4(admin_cidr),
                ec2.Port.tcp(22),
                "Admin SSH",
            )

        # ── IAM role ─────────────────────────────────────────────────────
        role = iam.Role(
            self, "TrainingRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )

        # §5.5 ownership fix: training only READS from ncore's bucket (no more PutObject).
        # Previously granted s3:PutObject on ncore — that was an ownership violation.
        # Training now writes to its own models bucket instead.
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                cdk.Fn.sub("arn:aws:s3:::${BucketName}", {"BucketName": ncore_bucket_name}),
                cdk.Fn.sub("arn:aws:s3:::${BucketName}/*", {"BucketName": ncore_bucket_name}),
            ],
        ))

        # Read-write on models-bucket (training pushes new checkpoints)
        models_bucket.grant_read_write(role)

        # ── S3 Assets ────────────────────────────────────────────────────
        # Bootstrap script (installs everything on the instance)
        bootstrap_asset = s3_assets.Asset(
            self, "BootstrapAsset",
            path=os.path.join(_ASSETS_DIR, "bootstrap.sh"),
        )
        bootstrap_asset.grant_read(role)

        # Source scripts (training scripts, tools)
        src_asset = s3_assets.Asset(
            self, "SrcAsset",
            path=_ASSETS_DIR,
            exclude=["__pycache__", "*.pyc", ".venv", "*.egg-info"],
        )
        src_asset.grant_read(role)

        # ── User data — thin launcher only ───────────────────────────────
        user_data = ec2.UserData.for_linux()
        # Pass bucket names and data prefix into userdata env (resolved at deploy time)
        user_data.add_commands(
            f"aws s3 cp s3://{bootstrap_asset.s3_bucket_name}/{bootstrap_asset.s3_object_key} /tmp/bootstrap.sh --region {self.region}",
            f"aws s3 cp s3://{src_asset.s3_bucket_name}/{src_asset.s3_object_key} /tmp/src.zip --region {self.region}",
            # NCORE_OUTPUT_BUCKET for training data, MODELS_BUCKET for weights + checkpoints
            f"NCORE_OUTPUT_BUCKET={ncore_bucket_name} NCORE_DATA_PREFIX={NCORE_DATA_PREFIX} MODELS_BUCKET={models_bucket_name} bash /tmp/bootstrap.sh",
        )

        # ── Launch template ──────────────────────────────────────────────
        launch_template = ec2.LaunchTemplate(
            self, "TrainingLT",
            launch_template_name="autolabelling-training",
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
                        iops=6000,
                        delete_on_termination=True,
                        encrypted=True,
                    ),
                )
            ],
            user_data=user_data,
            require_imdsv2=True,
        )

        # ── ASG — tries all AZs until capacity found ──────────────────────
        asg = autoscaling.AutoScalingGroup(
            self, "TrainingASG",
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
            self, "SSH",
            value="ssh -i ~/.ssh/<your-key-pair>.pem ubuntu@$(above command)",
            description="SSH command (fill in IP from GetIP output)",
        )
