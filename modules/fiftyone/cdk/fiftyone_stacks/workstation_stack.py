"""WorkstationStack — GPU EC2/ASG for FiftyOne workstation.

Deploys:
- VPC lookup (shared VPC via SSM or default)
- SecurityGroup: gateway SSH (-c gateway_cidr, required operator-supplied CIDR,
  no default) always allowed on port 22; operator CIDRs (-c allowed_cidrs) for
  ports 22/8443 (SSH + DCV/HTTPS only). HTTP apps (FiftyOne 5151, media-proxy
  5152, CVAT 8080) bind 127.0.0.1 and are reached via the browser inside the
  DCV desktop — never exposed on the SG.
- IAM Role with least-privilege for downstream modules
- AOSS data access policy (fiftyone-workstation-access) with **full CRUD** —
  read-only subset returns 403 on _search (known AOSS quirk, matches ncore pattern)
- S3 input bucket (FiftyOne-owned; NCore output replicated here — replication
  wired per §5.5 — enable via context 'enable_replication_destination'=True)
- S3 output bucket (annotation + plugin outputs, FiftyOne OWNS this)
- S3 Assets for deploy/ and backend/ bundles
- LaunchTemplate (g6e.4xlarge) + ASG (desired=0, scale up manually)
- UserData fetches HF_TOKEN via SSM decrypt at boot (not inlined — SecureString)

SSM published:
- /idp/fiftyone/input-bucket  — FiftyOne input bucket (NCore data replica target)
- /idp/fiftyone/output-bucket — annotation/plugin-output bucket

Why input+output are separate: §5.5 requires FiftyOne to own its input data
via S3 replication from NCore output. The output bucket stores CVAT exports,
rendered videos, and plugin artifacts. Keeping them separate follows the
single-responsibility principle and avoids cross-contamination.
"""
from __future__ import annotations

import json
import os
import sys

from constructs import Construct
import aws_cdk as cdk
from aws_cdk import (
    Stack,
    aws_ec2 as ec2,
    aws_autoscaling as autoscaling,
    aws_iam as iam,
    aws_s3_assets as s3_assets,
    aws_s3 as s3,
    aws_opensearchserverless as aoss_cfn,
    CfnOutput,
    RemovalPolicy,
)

# Shared constructs — installed as editable package
sys.path.insert(0, str((lambda p: p.parent.parent.parent.parent / "shared")(
    __import__("pathlib").Path(__file__).resolve())))
from idp_constructs.ssm_registry import SSMRegistry
from idp_constructs.tags import Tags

class WorkstationStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Read from CDK context; default matches curate module's collection name.
        # Change via: -c aoss_collection_name=<name>
        aoss_collection_name = self.node.try_get_context("aoss_collection_name") or "av-search-v2"

        Tags.apply(self, module="fiftyone", stage="workstation", environment="dev")

        # ── VPC ───────────────────────────────────────────────────────
        # Default VPC lookup; production should use SSMRegistry.lookup for shared VPC
        vpc = ec2.Vpc.from_lookup(self, "VPC", is_default=True)

        # ── Security Group ────────────────────────────────────────────
        sg = ec2.SecurityGroup(self, "FiftyOneSG", vpc=vpc, description="FiftyOne dev SG")
        # CIDRs from CDK context: -c allowed_cidrs='["1.2.3.4/32","10.0.0.0/8"]'
        # try_get_context returns a raw string when passed via CLI; JSON-parse it.
        import json as _json
        _allowed_raw = self.node.try_get_context("allowed_cidrs") or []
        if isinstance(_allowed_raw, str):
            try:
                allowed_cidrs = _json.loads(_allowed_raw)
            except ValueError:
                allowed_cidrs = [_allowed_raw]  # treat bare CIDR as single-element list
        else:
            allowed_cidrs = _allowed_raw
        # Filter the 'destroy' sentinel (teardown passes this to satisfy synth)
        allowed_cidrs = [c for c in allowed_cidrs if c != "destroy"]
        # HTTP apps (FiftyOne 5151, media-proxy 5152, CVAT 8080) are NEVER exposed:
        # they bind to 127.0.0.1 and are reached from the browser INSIDE the DCV
        # desktop. The SG exposes only encrypted/administrative access:
        #   22   — SSH (operator + gateway; also enables optional local tunnels)
        #   8443 — NICE DCV over HTTPS (the sole browser entry point)
        PORTS = {"SSH": 22, "DCV": 8443}
        for cidr in allowed_cidrs:
            for name, port in PORTS.items():
                sg.add_ingress_rule(ec2.Peer.ipv4(cidr), ec2.Port.tcp(port), f"{name} from {cidr}")
        # Gateway SSH — always reachable for operator access.
        # Operator must supply gateway_cidr via context (no default) so ingress is
        # always scoped to a known source rather than a baked-in IP.
        # On destroy the value is irrelevant (SG is being deleted) so we accept a
        # sentinel 'destroy' value to allow teardown without real credentials.
        gateway_cidr = self.node.try_get_context("gateway_cidr")
        if not gateway_cidr:
            raise ValueError(
                "gateway_cidr context required. "
                "deploy.sh resolves this from SSM (/idp/shared/user-ip) automatically. "
                "For manual deploy: --context gateway_cidr=x.x.x.x/32"
            )
        if gateway_cidr != "destroy":
            sg.add_ingress_rule(ec2.Peer.ipv4(gateway_cidr), ec2.Port.tcp(22), f"SSH from gateway ({gateway_cidr})")

        # ── IAM Role ─────────────────────────────────────────────────
        # Stable name so AOSS data access policy survives redeploys
        role = iam.Role(
            self, "FiftyOneRole",
            role_name="idp-fiftyone-role",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )

        # ── Cross-module SSM reads (deploy-time tokens) ──────────────
        ncore_output_bucket = SSMRegistry.get(self, "/idp/ncore/output-bucket")
        ncore_input_bucket = SSMRegistry.get(self, "/idp/ncore/input-bucket")
        nurec_input_bucket = SSMRegistry.get(self, "/idp/nurec/input-bucket")
        transfer_input_bucket = SSMRegistry.get(self, "/idp/transfer/input-bucket")
        curate_output_bucket = SSMRegistry.get(self, "/idp/curate/output-bucket")
        curate_source_bucket = SSMRegistry.get(self, "/idp/curate/source-bucket")
        aoss_collection_arn = SSMRegistry.get(self, "/idp/curate/aoss-collection-arn")
        aoss_index_metadata = SSMRegistry.get(self, "/idp/curate/aoss-index-metadata")
        aoss_index_visual = SSMRegistry.get(self, "/idp/curate/aoss-index-visual")
        aoss_index_caption = SSMRegistry.get(self, "/idp/curate/aoss-index-caption")

        # S3 read: NCore + Curate output buckets
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{ncore_output_bucket}",
                f"arn:aws:s3:::{ncore_output_bucket}/*",
                f"arn:aws:s3:::{curate_output_bucket}",
                f"arn:aws:s3:::{curate_output_bucket}/*",
            ],
        ))

        # S3 write: NuRec input bucket (NuRecTrigger stages data here)
        # §5.6 hub staging: FiftyOne (orchestration hub) stages data INTO the
        # downstream module's INPUT contract bucket. This is the intended
        # cross-module handoff, not a §5.5 ownership violation.
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:PutObject", "s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{nurec_input_bucket}",
                f"arn:aws:s3:::{nurec_input_bucket}/*",
            ],
        ))

        # S3 write: NCore input bucket (NCoreTrigger stages data here)
        # §5.6 hub staging: FiftyOne (orchestration hub) stages data INTO the
        # downstream module's INPUT contract bucket. This is the intended
        # cross-module handoff, not a §5.5 ownership violation.
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:PutObject", "s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{ncore_input_bucket}",
                f"arn:aws:s3:::{ncore_input_bucket}/*",
            ],
        ))

        # S3 write: Transfer input bucket (TransferTrigger stages NCore clips here)
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:PutObject", "s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{transfer_input_bucket}",
                f"arn:aws:s3:::{transfer_input_bucket}/*",
            ],
        ))

        # S3 read: Curate source bucket (PAI dataset access)
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[
                f"arn:aws:s3:::{curate_source_bucket}",
                f"arn:aws:s3:::{curate_source_bucket}/*",
            ],
        ))

        # AOSS data-plane access
        role.add_to_policy(iam.PolicyStatement(
            actions=["aoss:APIAccessAll"],
            resources=[aoss_collection_arn],
        ))

        # SSM: read all /idp/* params at runtime (plugin discovery)
        role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[f"arn:aws:ssm:{Stack.of(self).region}:{Stack.of(self).account}:parameter/idp/*"],
        ))
        # SSM: self-seed the DCV desktop password on first boot if absent.
        # install_dcv.sh generates a strong password and stores it as a
        # SecureString when /idp/fiftyone/dcv-password does not yet exist, so a
        # clean `cdk deploy` yields a reachable desktop with no manual step.
        role.add_to_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter"],
            resources=[f"arn:aws:ssm:{Stack.of(self).region}:{Stack.of(self).account}:parameter/idp/fiftyone/dcv-password"],
        ))

        # SFN: trigger + inspect NCore, NuRec, Transfer, and annotation pipelines (§4.3)
        # ARNs resolved from SSM — no guessing at naming conventions.
        ncore_sfn_arn = SSMRegistry.get(self, "/idp/ncore/state-machine-arn")
        nurec_sfn_arn = SSMRegistry.get(self, "/idp/nurec/state-machine-arn")
        transfer_sfn_arn = SSMRegistry.get(self, "/idp/transfer/state-machine-arn")
        # Annotation SFN is optional — deployed independently (idp-fiftyone-annotation stack).
        # IAM scoped to account+region pattern; actual ARN published to SSM post-deploy.
        # This avoids circular dep: workstation → annotation → workstation.
        annotation_sfn_pattern = f"arn:aws:states:{Stack.of(self).region}:{Stack.of(self).account}:stateMachine:idp-fiftyone-annotation*"
        role.add_to_policy(iam.PolicyStatement(
            actions=["states:StartExecution"],
            resources=[ncore_sfn_arn, nurec_sfn_arn, transfer_sfn_arn, annotation_sfn_pattern],
        ))
        role.add_to_policy(iam.PolicyStatement(
            actions=["states:DescribeExecution", "states:StopExecution"],
            resources=[
                f"{ncore_sfn_arn}:*".replace(":stateMachine:", ":execution:"),
                f"{nurec_sfn_arn}:*".replace(":stateMachine:", ":execution:"),
                f"{transfer_sfn_arn}:*".replace(":stateMachine:", ":execution:"),
            ],
        ))
        role.add_to_policy(iam.PolicyStatement(
            actions=["states:ListExecutions"],
            resources=[ncore_sfn_arn, nurec_sfn_arn, transfer_sfn_arn, annotation_sfn_pattern],
        ))

        # ── AOSS data access policy ───────────────────────────────
        # Full CRUD required — AOSS _search requires more than just ReadDocument
        # (tested: read-only subset returns 403). Matches ncore pattern.
        aoss_access = aoss_cfn.CfnAccessPolicy(
            self,
            "FiftyOneAossAccess",
            name="fiftyone-access",
            type="data",
            policy=json.dumps([
                {
                    "Rules": [
                        {
                            "ResourceType": "collection",
                            "Resource": [f"collection/{aoss_collection_name}"],
                            "Permission": [
                                "aoss:CreateCollectionItems",
                                "aoss:DeleteCollectionItems",
                                "aoss:UpdateCollectionItems",
                                "aoss:DescribeCollectionItems",
                            ],
                        },
                        {
                            "ResourceType": "index",
                            "Resource": [f"index/{aoss_collection_name}/*"],
                            "Permission": [
                                "aoss:CreateIndex",
                                "aoss:DeleteIndex",
                                "aoss:UpdateIndex",
                                "aoss:DescribeIndex",
                                "aoss:ReadDocument",
                                "aoss:WriteDocument",
                            ],
                        },
                    ],
                    "Principal": [role.role_arn],
                }
            ]),
        )
        aoss_access.node.add_dependency(role)

        # ── Input Bucket (FiftyOne-owned, NCore replica target) ──────
        # §5.5: FiftyOne replicates NCore output into this bucket.
        input_bucket = s3.Bucket(
            self, "InputBucket",
            bucket_name=f"idp-fiftyone-input-{Stack.of(self).account}-{Stack.of(self).region}",
            versioned=True,  # Required for S3 CRR destination
            removal_policy=RemovalPolicy.RETAIN,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:ListBucket"],
            resources=[input_bucket.bucket_arn, f"{input_bucket.bucket_arn}/*"],
        ))

        # §5.5 replication destination policy — gated on context flag because
        # SSMRegistry has no try_get; the SSM param won't exist on first deploy
        # when NCore hasn't been deployed yet.
        if self.node.try_get_context("enable_replication_destination"):
            _repl_role_arn = SSMRegistry.get(self, "/idp/ncore/replication-role-arn")
            input_bucket.add_to_resource_policy(iam.PolicyStatement(
                principals=[iam.ArnPrincipal(_repl_role_arn)],
                actions=[
                    "s3:ReplicateObject",
                    "s3:ReplicateDelete",
                    "s3:ReplicateTags",
                    "s3:ObjectOwnerOverrideToBucketOwner",
                ],
                resources=[input_bucket.bucket_arn, f"{input_bucket.bucket_arn}/*"],
            ))

        # ── Output Bucket (annotation + plugin outputs) ──────────────
        output_bucket = s3.Bucket(
            self, "OutputBucket",
            bucket_name=f"idp-fiftyone-output-{Stack.of(self).account}-{Stack.of(self).region}",
            removal_policy=RemovalPolicy.RETAIN,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )
        role.add_to_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
            resources=[output_bucket.bucket_arn, f"{output_bucket.bucket_arn}/*"],
        ))

        # ── SSM Publish ──────────────────────────────────────────────
        SSMRegistry.publish(self, "/idp/fiftyone/input-bucket", input_bucket.bucket_name)
        SSMRegistry.publish(self, "/idp/fiftyone/output-bucket", output_bucket.bucket_name)
        SSMRegistry.publish(self, "/idp/fiftyone/instance-role-arn", role.role_arn)

        # ── S3 Assets (deploy + backend bundles) ─────────────────────
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        bootstrap_asset = s3_assets.Asset(
            self, "BootstrapBundle",
            path=os.path.join(project_root, "deploy"),
            exclude=["__pycache__", "*.pyc"],
        )
        backend_asset = s3_assets.Asset(
            self, "BackendBundle",
            path=os.path.join(project_root, "backend"),
            exclude=["__pycache__", "*.pyc", ".venv"],
        )
        bootstrap_asset.grant_read(role)
        backend_asset.grant_read(role)

        # ── AMI: PyTorch DL AMI + XFCE desktop (installed at bootstrap for DCV WebGL)
        ami_ssm_param = self.node.try_get_context("ami_ssm_param") or \
            "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id"
        machine_image = ec2.MachineImage.from_ssm_parameter(ami_ssm_param)

        # ── Key pair via shared SSM parameter (operator pre-req) ─────
        key_pair_name = SSMRegistry.get(self, "/idp/shared/key-pair-name")

        # ── UserData ─────────────────────────────────────────────────
        # Uses Stack.of(self).region instead of hardcoded region
        opensearch_endpoint = SSMRegistry.get(self, "/idp/curate/aoss-endpoint")
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            # Remove unattended-upgrades — it holds dpkg lock for 5-10 min on fresh DL AMIs, blocking all apt installs
            "pkill -9 unattended-upgr 2>/dev/null; pkill -9 dpkg 2>/dev/null; sleep 5; rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/cache/apt/archives/lock; dpkg --configure -a 2>/dev/null; apt-get remove -y unattended-upgrades 2>/dev/null || true",
            "command -v aws &>/dev/null || snap install aws-cli --classic",
            f"aws s3 cp s3://{bootstrap_asset.s3_bucket_name}/{bootstrap_asset.s3_object_key} /tmp/bootstrap-bundle.zip",
            "unzip -q /tmp/bootstrap-bundle.zip -d /tmp/deploy/",
            "chmod +x /tmp/deploy/bootstrap.sh /tmp/deploy/scripts/*.sh",
            f"HF_TOKEN=$(aws ssm get-parameter --name /idp/credentials/hf-token --with-decryption --query Parameter.Value --output text --region {Stack.of(self).region})",
            (
                f"BACKEND_BUCKET={backend_asset.s3_bucket_name}"
                f" BACKEND_KEY={backend_asset.s3_object_key}"
                f" OPENSEARCH_ENDPOINT={opensearch_endpoint}"
                f" ANNOTATION_BUCKET={output_bucket.bucket_name}"
                f" CURATE_BUCKET_NAME={curate_output_bucket}"
                f" OUTPUT_BUCKET={curate_output_bucket}"
                f" PAI_DATASET_BUCKET_NAME={curate_source_bucket}"
                f" NCORE_DATASET_BUCKET_NAME={ncore_input_bucket}"
                f" NCORE_OUTPUT_BUCKET_NAME={ncore_output_bucket}"
                f" AOSS_INDEX_METADATA={aoss_index_metadata}"
                f" AOSS_INDEX_VISUAL={aoss_index_visual}"
                f" AOSS_INDEX_CAPTION={aoss_index_caption}"
                f" HF_TOKEN=$HF_TOKEN"
                f" AWS_DEFAULT_REGION={Stack.of(self).region}"
                f" bash /tmp/deploy/bootstrap.sh 2>&1 | tee /var/log/fiftyone-userdata.log"
            ),
        )

        # ── Launch Template ──────────────────────────────────────────
        launch_template = ec2.LaunchTemplate(
            self, "FiftyOneLT",
            instance_type=ec2.InstanceType("g6e.4xlarge"),
            machine_image=machine_image,
            security_group=sg,
            role=role,
            key_pair=ec2.KeyPair.from_key_pair_name(self, "KeyPair", key_pair_name),
            user_data=user_data,
            require_imdsv2=True,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/sda1",
                    volume=ec2.BlockDeviceVolume.ebs(150, volume_type=ec2.EbsDeviceVolumeType.GP3, encrypted=True),
                )
            ],
        )

        # ── ASG (desired=0, starts idle — scale up with: aws autoscaling set-desired-capacity) ──
        asg = autoscaling.AutoScalingGroup(
            self, "FiftyOneASG",
            vpc=vpc,
            launch_template=launch_template,
            min_capacity=0,
            max_capacity=1,
            desired_capacity=1,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC),
        )
        cdk.Tags.of(asg).add("Name", "idp-fiftyone-dev")

        CfnOutput(self, "ASGName", value=asg.auto_scaling_group_name)

        # publish ASG name for operator tooling (FO workstation discovery)
        SSMRegistry.publish(
            self,
            path="/idp/fiftyone/workstation-asg-name",
            value=asg.auto_scaling_group_name,
            description="FiftyOne workstation Auto Scaling Group name (for operator scale ops)",
        )
