"""Download Stack — EC2 data onboarding instance for HuggingFace → S3.

Deploys:
- EC2 m7i.xlarge instance for streaming HuggingFace data to S3
- VPC with public subnet (minimal, no NAT)
- IAM role with S3 write to source-bucket + SSM read for HF token
- Security group with SSH from gateway IP only

This is NOT part of the core pipeline deploy. Run separately when new data arrives.

Refactors applied:
- R1: no hardcoded account/region — CDK context for chunk_start/end/sensors
- R3: source bucket name from SSM, not hardcoded
- R4: HF token via SSMRegistry.secure_path(/idp/credentials/hf-token)
- R5: Tags.apply()
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk import (
    RemovalPolicy,
    aws_autoscaling as autoscaling,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_logs as logs,
    aws_s3_assets as s3_assets,
)
from constructs import Construct

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent / "shared"))
from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.tags import Tags


class DownloadStack(cdk.Stack):
    """CDK stack for EC2 data onboarding (HuggingFace → S3)."""

    def __init__(self, scope: Construct, construct_id: str, *, environment: str = "dev", **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        Tags.apply(self, module="curate", stage="2", environment=environment)

        # ── CDK Context Parameters ─────────────────────────────────
        # Note: chunk_start/end/sensors are NOT CDK params anymore.
        # Downloads are triggered at runtime via trigger-download.sh.

        # P2: gateway IP from CDK context (was hardcoded)
        gateway_ip = self.node.try_get_context("curate:download:gateway_ip")
        if not gateway_ip:
            raise ValueError(
                "Missing required CDK context 'curate:download:gateway_ip'. "
                "Set in cdk.json or pass via --context curate:download:gateway_ip=<CIDR>"
            )

        # ── Destination bucket from SSM (R2+R3) ───────────────────────
        dataset_bucket = SSMRegistry.get(self, "/idp/curate/source-bucket")

        # R4: HF token path via SSMRegistry.secure_path
        hf_token_path = SSMRegistry.secure_path("/idp/credentials/hf-token")

        # ── VPC — minimal public subnets across all AZs ───────────────
        # max_azs=3 so the download instance can land in ANY AZ. Combined with
        # the AutoScalingGroup below (which spans every public subnet), this
        # makes the stack resilient to transient single-AZ EC2 capacity
        # shortages (InsufficientInstanceCapacity) — the ASG retries other AZs
        # instead of failing the whole stack. Do NOT pin a single AZ here.
        vpc = ec2.Vpc(
            self, "DownloadVpc",
            max_azs=3,
            nat_gateways=0,
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="Public",
                    subnet_type=ec2.SubnetType.PUBLIC,
                    cidr_mask=24,
                )
            ],
        )

        # ── Security Group — SSH from gateway only ─────────────────────
        sg = ec2.SecurityGroup(
            self, "DownloadSG",
            vpc=vpc,
            description="idp-curate download EC2 - SSH from gateway only",
            allow_all_outbound=True,
        )
        sg.add_ingress_rule(
            peer=ec2.Peer.ipv4(gateway_ip),
            connection=ec2.Port.tcp(22),
            description="SSH from gateway only",
        )

        # ── IAM Role ──────────────────────────────────────────────────
        role = iam.Role(
            self, "DownloadRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket", "s3:HeadObject"],
            resources=[
                f"arn:aws:s3:::{dataset_bucket}",
                f"arn:aws:s3:::{dataset_bucket}/*",
            ],
        ))
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:PutObject"],
            # Download script mirrors HF dataset layout (data/*, markers/*, and auxiliary files)
            # into the curate source-bucket — grant write to the whole bucket since curate's
            # download EC2 is the only writer.
            resources=[f"arn:aws:s3:::{dataset_bucket}/*"],
        ))
        # SSM: HF token + IDP params (R2+R4)
        role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/credentials/hf-token",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/curate/*",
            ],
        ))
        # P2: scoped to SSM KMS key used for SecureString decryption
        role.add_to_policy(iam.PolicyStatement(
            actions=["kms:Decrypt"],
            resources=[f"arn:aws:kms:{self.region}:{self.account}:alias/aws/ssm"],
        ))
        role.add_to_policy(iam.PolicyStatement(
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
            resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/idp/curate/download:*"],
        ))

        # ── CloudWatch log group ──────────────────────────────────────
        logs.LogGroup(
            self, "DownloadLogGroup",
            log_group_name="/idp/curate/download",
            retention=logs.RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # ── S3 Asset: scripts ─────────────────────────────────────────
        assets_scripts_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "assets", "scripts",
        )
        scripts_asset = s3_assets.Asset(self, "DownloadScripts", path=assets_scripts_dir)
        scripts_asset.grant_read(role)

        # ── UserData — install deps only (no auto-download) ────────────
        # Downloads are triggered on-demand via SSM Run Command:
        #   ./scripts/trigger-download.sh --chunks 0-1 --sensors all
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            f"export AWS_DEFAULT_REGION={self.region}",
            f"aws s3 cp s3://{scripts_asset.s3_bucket_name}/{scripts_asset.s3_object_key} "
            f"/tmp/scripts.zip --region {self.region} "
            f"&& mkdir -p /opt/scripts && unzip -o /tmp/scripts.zip -d /opt/scripts/"
            f" && chmod +x /opt/scripts/*.sh",
            "bash /opt/scripts/bootstrap.sh >> /var/log/bootstrap.log 2>&1",
        )

        # ── EC2 Key Pair (shared, from SSM) ──────────────────────────
        key_pair_name = SSMRegistry.get(self, "/idp/shared/key-pair-name")
        key_pair = ec2.KeyPair.from_key_pair_name(self, "DownloadKeyPair", key_pair_name)

        # ── EC2 via AutoScalingGroup (desired=1, all AZs) ─────────────
        # An ASG spanning every public subnet lets EC2 place the single
        # download instance in whichever AZ currently has m7i.xlarge capacity,
        # and auto-retries across AZs on InsufficientInstanceCapacity. This
        # replaces the previous single ec2.Instance that was hard-pinned to one
        # AZ and failed the whole stack whenever that AZ was capacity-starved.
        #
        # A LaunchTemplate carries the key pair / role / SG / user-data so we do
        # not depend on the AUTOSCALING_GENERATE_LAUNCH_TEMPLATE feature flag
        # (keeps this change local to the download stack).
        launch_template = ec2.LaunchTemplate(
            self, "DownloadLaunchTemplate",
            instance_type=ec2.InstanceType.of(ec2.InstanceClass.M7I, ec2.InstanceSize.XLARGE),
            machine_image=ec2.MachineImage.latest_amazon_linux2023(),
            security_group=sg,
            role=role,
            user_data=user_data,
            key_pair=key_pair,
            associate_public_ip_address=True,
            require_imdsv2=True,
        )

        asg = autoscaling.AutoScalingGroup(
            self, "DownloadAsg",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
            launch_template=launch_template,
            min_capacity=1,
            max_capacity=1,
            desired_capacity=1,
            update_policy=autoscaling.UpdatePolicy.rolling_update(),
        )

        cdk.CfnOutput(
            self, "DownloadAsgName",
            value=asg.auto_scaling_group_name,
            description=(
                "AutoScalingGroup name for the download instance. Resolve the "
                "running instance id via: aws autoscaling "
                "describe-auto-scaling-groups --auto-scaling-group-names <this>."
            ),
        )
        cdk.CfnOutput(
            self, "SshKeyPairName",
            value=key_pair_name,
            description="Shared EC2 key pair name (from /idp/shared/key-pair-name)",
        )
