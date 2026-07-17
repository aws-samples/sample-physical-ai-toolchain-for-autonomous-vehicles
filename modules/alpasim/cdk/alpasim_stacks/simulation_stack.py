"""SimulationStack — GPU simulation infrastructure for alpasim module.

Phase 7b Step 2: full IaC resource set ported from source alpasim_stack.py.
SSM paths migrated to /idp/alpasim/*, IAM scoped from day 1, no region hardcodes.
"""
import json
import os

import aws_cdk as cdk
from aws_cdk import RemovalPolicy
import aws_cdk.aws_autoscaling as autoscaling
import aws_cdk.aws_ec2 as ec2
import aws_cdk.aws_iam as iam
import aws_cdk.aws_s3 as s3
import aws_cdk.aws_s3_assets as s3_assets
import aws_cdk.aws_opensearchserverless as aoss_cfn
from constructs import Construct

from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.tags import Tags

def _resolve_bucket(stack: cdk.Stack, ssm_path: str, context_key: str, label: str) -> str:
    """Resolve a bucket name: SSM → CDK context → error.  ``label`` used in error text.

    Priority: (1) SSM lookup via SSMRegistry, (2) CDK context fallback,
    (3) raise ValueError with actionable hint.
    """
    # SSMRegistry.lookup calls value_from_lookup (synth-time, cached in cdk.context.json).
    # On the first synth pass CDK returns "dummy-value-for-<path>" as a placeholder,
    # triggers a context lookup, and re-synthesizes with the real value. Let it through.
    try:
        ssm_val = SSMRegistry.lookup(stack, ssm_path)
        if ssm_val:
            return ssm_val  # Real value OR dummy placeholder (CDK handles re-synth)
    except Exception:
        pass  # SSM lookup failed (param doesn't exist yet, or no cache)
    ctx_val = stack.node.try_get_context(context_key)
    if ctx_val:
        return ctx_val
    raise ValueError(
        f"Cannot resolve {label}: SSM param '{ssm_path}' not found and CDK context key '{context_key}' not set. "
        f"Deploy the upstream producer stack first (e.g., nurec or curate), or pass --context {context_key}=<bucket-name>."
    )


class SimulationStack(cdk.Stack):
    """Alpasim GPU simulation stack (Phase 7b).

    Deploys VPC lookup, security group, S3 buckets, IAM role, launch template,
    ASG, SSM parameters, and CfnOutputs for the alpasim simulation workload.
    """

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Align with curate's default; override via `cdk deploy --context environment=dev` if needed.
        Tags.apply(self, module="alpasim", stage="simulate", environment="production")

        # ── Context parameters ──────────────────────────────────────────
        # IPs for SG ingress (passed via --context by deploy.sh)
        allowed_ip = self.node.try_get_context("alpasim:allowed_ip")
        gateway_ip = self.node.try_get_context("alpasim:gateway_ip")
        if not allowed_ip or not gateway_ip:
            raise ValueError(
                "alpasim:allowed_ip and alpasim:gateway_ip context required. "
                "deploy.sh resolves these from SSM automatically. "
                "For manual deploy: --context alpasim:allowed_ip=x/32 --context alpasim:gateway_ip=x/32"
            )
        key_pair_name = self.node.try_get_context("alpasim:key_pair_name") or \
            SSMRegistry.get(self, "/idp/shared/key-pair-name")
        instance_type_str = self.node.try_get_context("alpasim:instance_type") or "g6e.12xlarge"
        disk_size_gb = int(self.node.try_get_context("alpasim:disk_size_gb") or 500)
        ami_ssm_param = self.node.try_get_context("alpasim:ami_ssm_param") or \
            "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id"

        # External bucket names: SSM → CDK context → error (no hardcoded account IDs)
        fallback_usdz_bucket = _resolve_bucket(
            self, "/idp/nurec/output-bucket", "alpasim:fallback_usdz_bucket", "FALLBACK_USDZ_BUCKET")
        cosmos_curate_bucket = _resolve_bucket(
            self, "/idp/curate/output-bucket", "alpasim:cosmos_curate_bucket", "COSMOS_CURATE_BUCKET")

        # ── 1. VPC (default) ────────────────────────────────────────────
        vpc = ec2.Vpc.from_lookup(self, "DefaultVpc", is_default=True)

        # ── 2. Security Group ───────────────────────────────────────────
        sg = ec2.SecurityGroup(
            self, "AlpaSimSG",
            vpc=vpc,
            description="AlpaSim - SSH + DCV (HTTPS) only",
            allow_all_outbound=True,
        )
        # DCV-only access posture: the ONLY network-facing ports are SSH (admin)
        # and DCV over HTTPS (8443). The AlpaSim UI (8080) and manual-driver web
        # servers (8081-8084) bind to 127.0.0.1 and are reached from the browser
        # INSIDE the DCV desktop session. No application traffic ever crosses the
        # network in plaintext HTTP. (Jupyter/8889 removed — not used on AlpaSim.)
        for port, desc in [(22, "SSH"), (8443, "DCV (HTTPS)")]:
            sg.add_ingress_rule(ec2.Peer.ipv4(allowed_ip), ec2.Port.tcp(port), f"{desc} (user)")
            sg.add_ingress_rule(ec2.Peer.ipv4(gateway_ip), ec2.Port.tcp(port), f"{desc} (gateway)")

        # ── 3. S3 Buckets ──────────────────────────────────────────────
        # Category N (req 1.14/1.16, Checkov CKV_AWS_18): S3 server access logging.
        # Per ARCC BSC4 (data-plane logging), the input/output data buckets ship their
        # S3 server access logs to a SEPARATE, dedicated bucket so the audit trail is
        # isolated from the data it records (BSC4 anti-pattern: logging to the same
        # bucket without protection). Defined BEFORE the data buckets so they can
        # reference it. The log bucket logs its OWN access to itself
        # (``server_access_logs_prefix`` with no external destination → CDK self-logging),
        # which gives it a LoggingConfiguration too, so the regenerated CloudFormation
        # template carries a LoggingConfiguration for EVERY S3 bucket and introduces no
        # fresh CKV_AWS_18 finding. SSE-S3 (AES256) is required for server-access-log
        # delivery; all three buckets use it.
        access_logs_bucket = s3.Bucket(
            self, "AccessLogsBucket",
            bucket_name=f"idp-alpasim-logs-{self.account}-{self.region}",
            # NOT versioned: this is an append-only audit-log target. Versioning here
            # buys nothing and makes teardown fail — versioned + auto_delete_objects
            # leaves noncurrent versions/delete-markers, and S3 access-log delivery
            # lags into the delete window, so `cdk destroy` hits "bucket not empty"
            # (409). Keeping it unversioned lets auto_delete_objects clear it in one
            # pass. (input/output data buckets stay versioned.)
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
            server_access_logs_prefix="access-logs/",
        )
        input_bucket = s3.Bucket(
            self, "InputBucket",
            bucket_name=f"idp-alpasim-input-{self.account}-{self.region}",
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
            server_access_logs_bucket=access_logs_bucket,
            server_access_logs_prefix="input/",
        )
        output_bucket = s3.Bucket(
            self, "OutputBucket",
            bucket_name=f"idp-alpasim-output-{self.account}-{self.region}",
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
            server_access_logs_bucket=access_logs_bucket,
            server_access_logs_prefix="output/",
        )

        # ── 4. IAM Role ────────────────────────────────────────────────
        role = iam.Role(
            self, "AlpaSimRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            description="AlpaSim EC2 instance role - SSM, S3, SSM params",
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )

        # IAM: SSM read — alpasim + shared + nurec params
        role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter", "ssm:GetParameters"],
            resources=[
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/alpasim/*",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/shared/*",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/credentials/hf-token",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/credentials/ngc-api-key",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/nurec/output-bucket",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/curate/output-bucket",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/curate/aoss-endpoint",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/curate/aoss-collection-arn",
            ],
        ))

        # IAM: SSM write — bootstrap publishes instance-id + public-ip at runtime,
        # and install_dcv.sh self-heals the DCV password param when it is not
        # pre-seeded (generates a strong SecureString and stores it). Without
        # PutParameter on dcv-password the self-heal fails and the whole bootstrap
        # aborts at the DCV step.
        # DeleteParameter (beyond the source stack's PutParameter-only) lets bootstrap
        # clean up stale values on instance termination / ASG scale-down.
        role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter", "ssm:DeleteParameter"],
            resources=[
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/alpasim/instance-id",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/alpasim/public-ip",
                f"arn:aws:ssm:{self.region}:{self.account}:parameter/idp/alpasim/dcv-password",
            ],
        ))

        # IAM: KMS decrypt for SSM SecureString
        # AWS does not support KMS alias ARNs as IAM policy Resource for kms:Decrypt.
        # Use "*" scoped to the aws/ssm service via kms:ViaService condition (same pattern as nurec).
        role.add_to_policy(iam.PolicyStatement(
            actions=["kms:Decrypt"],
            resources=["*"],
            conditions={"StringEquals": {"kms:ViaService": f"ssm.{self.region}.amazonaws.com"}},
        ))

        # IAM: S3 — input (read/write for ingest-scene.sh) + output (read/write)
        input_bucket.grant_read_write(role)
        output_bucket.grant_read_write(role)

        # IAM: S3 — external cross-account buckets (read-only)
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{fallback_usdz_bucket}",
                f"arn:aws:s3:::{fallback_usdz_bucket}/*",
            ],
        ))
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{cosmos_curate_bucket}",
                f"arn:aws:s3:::{cosmos_curate_bucket}/*",
            ],
        ))

        # IAM: AOSS read — sync endpoint queries av-clips-metadata for video span.
        # Optional: the sync endpoint degrades gracefully (falls back to a default
        # video span) when AOSS is unavailable, so this whole grant can be skipped
        # for a standalone alpasim deploy that has no curate/AOSS collection.
        #   - default (full pipeline): resolve /idp/curate/aoss-collection-arn (deploy-time)
        #   - override the ARN:        -c alpasim:aoss_collection_arn=<arn>
        #   - skip entirely:           -c alpasim:skip_aoss=true
        _skip_aoss = self.node.try_get_context("alpasim:skip_aoss") in ("true", "1", True)
        if not _skip_aoss:
            aoss_collection_arn = (
                self.node.try_get_context("alpasim:aoss_collection_arn")
                or SSMRegistry.get(self, "/idp/curate/aoss-collection-arn")
            )
            role.add_to_policy(iam.PolicyStatement(
                actions=["aoss:APIAccessAll"],
                resources=[aoss_collection_arn],
            ))

            # AOSS data access policy — read-only access to av-clips-metadata index
            aoss_collection_name = self.node.try_get_context("aoss_collection_name") or "av-search-v2"
            aoss_cfn.CfnAccessPolicy(
                self, "AlpaSimAossReadAccess",
                name="alpasim-read",
                type="data",
                policy=json.dumps([{
                    "Rules": [
                        {
                            "ResourceType": "index",
                            "Resource": [f"index/{aoss_collection_name}/av-clips-metadata"],
                            "Permission": ["aoss:ReadDocument", "aoss:DescribeIndex"],
                        },
                    ],
                    "Principal": [role.role_arn],
                }]),
            )

        # ── 5. SSM Parameters (CDK-managed) ────────────────────────────
        SSMRegistry.publish(self, path="/idp/alpasim/input-bucket",
                            value=input_bucket.bucket_name, description="AlpaSim scene input bucket")
        SSMRegistry.publish(self, path="/idp/alpasim/output-bucket",
                            value=output_bucket.bucket_name, description="AlpaSim simulation results bucket")
        # These 3 SSM params beyond the v3 module contract are INTENTIONAL —
        # alpasim is one of two interactive workstations (fiftyone is the other).
        # Operator-facing tooling uses these to discover the workstation's
        # infrastructure (e.g., SSH via key-pair-name, security-group inspection,
        # ASG scale ops). They are NOT consumed by other IDP modules.
        SSMRegistry.publish(self, path="/idp/alpasim/security-group-id",
                            value=sg.security_group_id, description="AlpaSim security group ID")
        SSMRegistry.publish(self, path="/idp/alpasim/key-pair-name",
                            value=key_pair_name, description="EC2 key pair name for alpasim")

        # ── 6. Bootstrap Assets ─────────────────────────────────────────
        assets_asset = s3_assets.Asset(
            self, "AlpaSimAssets",
            path=os.path.join(os.path.dirname(__file__), "..", "assets"),
        )
        # IAM: CDK asset bucket read
        assets_asset.grant_read(role)

        # ── 7. UserData ─────────────────────────────────────────────────
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -euo pipefail",
            # Environment variables for bootstrap.sh
            f'export REGION="{self.region}"',
            'export SSM_PREFIX="/idp/alpasim"',
            'export SSM_PREFIX_NUREC="/idp/credentials"',
            f'export INPUT_BUCKET="{input_bucket.bucket_name}"',
            f'export OUTPUT_BUCKET="{output_bucket.bucket_name}"',
            f'export FALLBACK_USDZ_BUCKET="{fallback_usdz_bucket}"',
            f'export COSMOS_CURATE_BUCKET="{cosmos_curate_bucket}"',
            # Download CDK asset zip and extract bootstrap
            f'aws s3 cp "s3://{assets_asset.s3_bucket_name}/{assets_asset.s3_object_key}" /tmp/alpasim-assets.zip --region "{self.region}"',
            'mkdir -p /opt/alpasim',
            'unzip -o /tmp/alpasim-assets.zip -d /opt/alpasim',
            'chown -R ubuntu:ubuntu /opt/alpasim',
            'chmod +x /opt/alpasim/bootstrap.sh',
            '/opt/alpasim/bootstrap.sh',
        )

        # ── 8. Launch Template ──────────────────────────────────────────
        lt_kwargs = dict(
            launch_template_name="idp-alpasim-lt",
            instance_type=ec2.InstanceType(instance_type_str),
            machine_image=ec2.MachineImage.from_ssm_parameter(ami_ssm_param),
            role=role,
            security_group=sg,
            user_data=user_data,
            require_imdsv2=True,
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
            detailed_monitoring=False,
        )
        lt_kwargs["key_pair"] = ec2.KeyPair.from_key_pair_name(self, "KeyPair", key_pair_name)
        launch_template = ec2.LaunchTemplate(self, "AlpaSimLT", **lt_kwargs)

        # ── 9. Auto Scaling Group ───────────────────────────────────────
        asg = autoscaling.AutoScalingGroup(
            self, "AlpaSimASG",
            auto_scaling_group_name="idp-alpasim-asg",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
            launch_template=launch_template,
            min_capacity=0,
            max_capacity=1,
            desired_capacity=1,
            cooldown=cdk.Duration.seconds(300),
        )
        cdk.Tags.of(asg).add("Name", "idp-alpasim")
        cdk.Tags.of(asg).add("Project", "idp-alpasim")

        # SSM: ASG name (published after ASG creation)
        SSMRegistry.publish(self, path="/idp/alpasim/asg-name",
                            value=asg.auto_scaling_group_name, description="AlpaSim ASG name")

        # ── 10. CfnOutputs ─────────────────────────────────────────────
        ssm_prefix = "/idp/alpasim"
        cdk.CfnOutput(self, "AsgName",
                       value=asg.auto_scaling_group_name, description="Auto Scaling Group name")
        cdk.CfnOutput(self, "OutputBucketName",
                       value=output_bucket.bucket_name, description="Simulation results S3 bucket")
        cdk.CfnOutput(self, "ScaleUpCommand",
                       value=f"aws autoscaling set-desired-capacity "
                             f"--auto-scaling-group-name {asg.auto_scaling_group_name} "
                             f"--desired-capacity 1 --region {self.region}",
                       description="Start AlpaSim instance")
        cdk.CfnOutput(self, "ScaleDownCommand",
                       value=f"aws autoscaling set-desired-capacity "
                             f"--auto-scaling-group-name {asg.auto_scaling_group_name} "
                             f"--desired-capacity 0 --region {self.region}",
                       description="Stop AlpaSim instance")
        cdk.CfnOutput(self, "GetInstanceIp",
                       value=f"aws ssm get-parameter --name {ssm_prefix}/public-ip "
                             f"--region {self.region} --query Parameter.Value --output text",
                       description="Get current instance IP")
        cdk.CfnOutput(self, "SshCommand",
                       value=f"ssh -i ~/.ssh/{key_pair_name}.pem ubuntu@$("
                             f"aws ssm get-parameter --name {ssm_prefix}/public-ip "
                             f"--region {self.region} --query Parameter.Value --output text)",
                       description="SSH to instance")
