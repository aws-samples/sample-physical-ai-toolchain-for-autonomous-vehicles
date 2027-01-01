"""NuRecStack: the g6e (L40S) launch template of `pai launch nurec` and `pai launch nurec-render`.

The DLAMI pulls the NuRec run image from this account's ECR at boot: NuRec is never baked into an AMI
(THIRD_PARTY_LICENSES.md).
"""

from aws_cdk import (
    Stack,
    CfnOutput,
    aws_ec2 as ec2,
    aws_iam as iam,
)
from constructs import Construct

from stacks.launch_template import gpu_launch_template, publish_launch_template
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.storage import Store


class NuRecStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        network: Attach | Shared,
        artifacts: Store,
        instance_role: iam.IRole,
        instance_sg: ec2.ISecurityGroup,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)
        vpc = network_vpc(self, network)
        # The default user data only shuts down: bin/run-gpu.sh and the runner Lambda give their own. This template
        # reads no bucket (artifacts is the runner stacks' common argument).
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            "echo 'pai-auto-nurec: run `launch nurec` or `launch nurec-render` (UserData not overridden)'",
            "shutdown -h +2",
        )

        lt = gpu_launch_template(
            self,
            "NuRecLt",
            name="pai-auto-nurec",
            role=instance_role,
            sg=instance_sg,
            user_data=user_data,
            # NuRec and Isaac Sim need RT cores: rendering does not run on A100 or H100.
            instance_type="g6e.2xlarge",
            hop_limit=2,  # the docker containers use the role
            # the run image (tens of GB), NCore data, checkpoints and the USDZ
            ebs_gb=500,
        )

        publish_launch_template(self, "nurec", lt)
        CfnOutput(self, "SubnetIds", value=",".join([s.subnet_id for s in vpc.private_subnets]))
