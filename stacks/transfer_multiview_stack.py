"""TransferMultiviewStack: Stage 5 multiview, the launch template for Cosmos-Transfer2.5 auto/multiview
(-c transferMultiview=true; no standing cost).

The 7 cameras of an NCore clip go to examples/multiview.py under torchrun with context parallel over all GPUs, with
the guardrails on. Upstream needs one GPU per view, so an 8-GPU instance. bin/run-gpu.sh and
pai-auto-stage-transfer-mv give the inputs. run.json has "Built on NVIDIA Cosmos", as for a single view.
"""

from aws_cdk import (
    Stack,
    CfnOutput,
    aws_ec2 as ec2,
    aws_iam as iam,
)
from constructs import Construct

from stacks.launch_template import gpu_launch_template, publish_launch_template

# The first of stacks/sfn_runner/stages.py TRANSFER_MV_TYPES
DEFAULT_INSTANCE_TYPE = "g7e.48xlarge"


class TransferMultiviewStack(Stack):
    def __init__(
        self, scope: Construct, cid: str, *, instance_role: iam.IRole, instance_sg: ec2.ISecurityGroup, **kw
    ) -> None:
        super().__init__(scope, cid, **kw)

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # The launcher gives the inputs. Without them, stop: an 8-GPU instance must not idle.
            "echo 'pai-auto-transfer-mv: run `launch transfer-mv --clip-id <uuid>` (UserData not overridden)'",
            "shutdown -h +10",
        )

        lt = gpu_launch_template(
            self,
            "TransferMultiviewLt",
            name="pai-auto-transfer-mv",
            role=instance_role,
            sg=instance_sg,
            user_data=user_data,
            instance_type=DEFAULT_INSTANCE_TYPE,
            hop_limit=1,  # no containers
            # both weight sets (tens of GB), the clip and the outputs
            ebs_gb=800,
        )

        publish_launch_template(self, "transfer-mv", lt, "TransferMultiviewLtId")
        CfnOutput(
            self, "RunExample", value="`launch transfer-mv --clip-id <uuid> [--preset real2real_rain] [--mv-chunks 3]`"
        )
