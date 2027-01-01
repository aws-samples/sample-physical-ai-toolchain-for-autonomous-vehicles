"""Shared parts of the EC2 runners: the DLAMI launch template, the instance role and the launch rights. A runner's
user data puts INSTANCE_STORE right after the billing guard.
"""

from __future__ import annotations

from aws_cdk import CfnOutput, Fn, Stack, aws_ec2 as ec2, aws_iam as iam
from constructs import Construct

from stacks import cost_tags, layout, ssm_contract
from stacks.sfn_runner.stages import instance_store_user_data

# The gp3 root volume: at the default 3000 IOPS / 125 MiB/s the image pulls, venvs and work folders are the
# bottleneck. About $0.14 per instance-hour (docs/cost-model.md).
ROOT_IOPS = 16000
ROOT_THROUGHPUT = 1000  # MiB/s

# The NVMe store, as Step Functions and bin/run-gpu.sh prepare it
INSTANCE_STORE = instance_store_user_data().splitlines()

# A launcher that runs the template's own user data puts the run ID in the RunId tag; these lines read it through
# IMDS, after INSTANCE_STORE. RUN_ATTEMPT is 1: those launchers do not relaunch. A tag that is not a ULID stops the
# instance.
RUN_ID_FROM_TAG = [
    'RUN_ID=$(curl -sf -H "X-aws-ec2-metadata-token: $(curl -sf -X PUT http://169.254.169.254/latest/api/token '
    "-H 'X-aws-ec2-metadata-token-ttl-seconds: 60')\" http://169.254.169.254/latest/meta-data/tags/instance/RunId)",
    '[[ "$RUN_ID" =~ ' + layout.RUN_ID_RE.pattern + " ]] "
    "|| { echo 'no run ID: the RunId tag is not a ULID (the launcher allocates it)'; shutdown -h +2; exit 1; }",
    "export RUN_ID RUN_ATTEMPT=1",
]

# The driver, Docker and nvidia-container-toolkit are in the AMI, so it pulls NGC containers at once.
DLAMI_SSM = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"

# The region from IMDSv2 (an AMI can lack the ec2-metadata command)
IMDS_REGION = [
    "TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')",
    'export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" '
    "http://169.254.169.254/latest/meta-data/placement/region)",
]


def instance_role(scope: Construct, cid: str) -> iam.Role:
    """The EC2 instance role (Session Manager, no SSH). Its managed policy allows ssm:GetParameter(s) on "*", so
    denies block the parameters outside the namespace and the desktop's secrets."""
    role = iam.Role(
        scope,
        cid,
        assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
        managed_policies=[
            # @secure_recommendation: SSM Session Manager access, no SSH
            iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
        ],
    )
    ssm_contract.deny_parameter_reads(role, outside_namespace=True)
    return role


def gpu_launch_template(
    scope: Construct,
    cid: str,
    *,
    name: str,
    role: iam.IRole,
    sg: ec2.ISecurityGroup,
    user_data: ec2.UserData,
    ebs_gb: int,
    hop_limit: int,
    instance_type: str | None = None,
    iops: int = ROOT_IOPS,
    throughput: int = ROOT_THROUGHPUT,
    delete_on_termination: bool | None = None,
    spot_options: ec2.LaunchTemplateSpotOptions | None = None,
    instance_tags: bool = False,
) -> ec2.LaunchTemplate:
    """The DLAMI launch template. instance_type None: the launcher selects it. hop_limit 2: containers reach IMDS.
    instance_tags: the tags in IMDS, for RUN_ID_FROM_TAG (they hold no secret)."""
    return ec2.LaunchTemplate(
        scope,
        cid,
        launch_template_name=name,
        machine_image=ec2.MachineImage.from_ssm_parameter(DLAMI_SSM, os=ec2.OperatingSystemType.LINUX),
        instance_type=ec2.InstanceType(instance_type) if instance_type else None,
        role=role,
        security_group=sg,
        user_data=user_data,
        require_imdsv2=True,  # @secure_recommendation: IMDSv2 required
        http_put_response_hop_limit=hop_limit,
        instance_metadata_tags=instance_tags or None,
        # An OS shutdown terminates: a stop keeps billing EBS
        instance_initiated_shutdown_behavior=ec2.InstanceInitiatedShutdownBehavior.TERMINATE,
        block_devices=[
            ec2.BlockDevice(
                device_name="/dev/sda1",
                volume=ec2.BlockDeviceVolume.ebs(
                    ebs_gb,
                    volume_type=ec2.EbsDeviceVolumeType.GP3,
                    iops=iops,
                    throughput=throughput,
                    encrypted=True,  # @secure_recommendation: encrypted EBS
                    delete_on_termination=delete_on_termination,
                ),
            )
        ],
        spot_options=spot_options,
    )


def publish_launch_template(
    stack: Stack, component: str, lt: ec2.LaunchTemplate, output_id: str = "LaunchTemplateId"
) -> None:
    """The launch template ID as a CfnOutput and in the SSM contract (<component>/launch-template-id)."""
    lt_id = lt.launch_template_id or ""
    CfnOutput(stack, output_id, value=lt_id)
    ssm_contract.publish(stack, component, "launch-template-id", lt_id)


def launch_template_of(stack: Stack) -> ec2.LaunchTemplate:
    """The launch template of a runner stack (one in each stack)."""
    lts = [c for c in stack.node.children if isinstance(c, ec2.LaunchTemplate)]
    if len(lts) != 1:
        raise ValueError(f"{stack.stack_name}: expected one LaunchTemplate, found {len(lts)}")
    return lts[0]


def runner_launch_statements(
    stack: Stack, *, lt_arns: list[str], subnet_ids: str, sg_id: str
) -> dict[str, iam.PolicyStatement]:
    """RunInstances from the runner launch templates (SID -> statement, in policy order). The caller adds the
    instance-type allowlist and PassRole."""

    def arn(resource: str, name: str) -> str:
        return stack.format_arn(service="ec2", resource=resource, resource_name=name)

    statements = [
        iam.PolicyStatement(sid="RunFromRunnerTemplates", actions=["ec2:RunInstances"], resources=lt_arns),
        iam.PolicyStatement(
            sid="RunTemplateResources",
            actions=["ec2:RunInstances"],
            resources=[arn("volume", "*"), arn("network-interface", "*")],
            conditions={"ArnEquals": {"ec2:LaunchTemplate": lt_arns}},
        ),
        # A Spot request has no ec2:LaunchTemplate key, so that condition would deny every Spot launch. The launchers
        # tag the Spot request with Project, so the tag is the condition. The instance must still pass the
        # launch template and the instance-type allowlist above, so nothing more can launch.
        iam.PolicyStatement(
            sid="RunSpotRequests",
            actions=["ec2:RunInstances"],
            resources=[arn("spot-instances-request", "*")],
            conditions={"StringEquals": {"aws:RequestTag/Project": cost_tags.PROJECT_TAG}},
        ),
        # Not by ec2:Vpc: this app's public-nat subnets would give a public IP, and an attached VPC has other tiers.
        # The contract lists only private subnets (docs/design/network-attach.md D6).
        iam.PolicyStatement(
            sid="RunInGpuVpc",
            actions=["ec2:RunInstances"],
            resources=[arn("subnet", "*")],
            conditions={"StringEquals": {"ec2:SubnetID": Fn.split(",", subnet_ids)}},
        ),
        iam.PolicyStatement(sid="RunWithGpuSg", actions=["ec2:RunInstances"], resources=[arn("security-group", sg_id)]),
        iam.PolicyStatement(
            sid="RunAmazonImages",
            actions=["ec2:RunInstances"],
            resources=[f"arn:{stack.partition}:ec2:{stack.region}::image/*"],
            conditions={"StringEquals": {"ec2:Owner": "amazon"}},
        ),
        iam.PolicyStatement(
            sid="TagOnLaunch",
            actions=["ec2:CreateTags"],
            resources=[arn(r, "*") for r in ("instance", "volume", "network-interface", "spot-instances-request")],
            conditions={"StringEquals": {"ec2:CreateAction": "RunInstances"}},
        ),
    ]
    return {s.sid: s for s in statements}


def pass_runner_roles(sid: str, role_arns: list[str]) -> iam.PolicyStatement:
    """PassRole of the runner roles, to EC2 only."""
    return iam.PolicyStatement(
        sid=sid,
        actions=["iam:PassRole"],
        resources=role_arns,
        conditions={"StringEquals": {"iam:PassedToService": "ec2.amazonaws.com"}},
    )
