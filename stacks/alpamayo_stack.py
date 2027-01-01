"""AlpamayoStack: the launch template for the training and inference benches (Spot, 8-GPU instances).
Upstream validates the 10B SFT on 8 x H100 80GB. On 8 x A100 40GB it needs the optimizer on the CPU (z2off). An
interruption terminates the instance, and a resume is a new run (--resume-from)."""

from aws_cdk import (
    Stack,
    CfnOutput,
    aws_ec2 as ec2,
    aws_iam as iam,
)
from constructs import Construct

from stacks.launch_template import (
    IMDS_REGION,
    INSTANCE_STORE,
    RUN_ID_FROM_TAG,
    gpu_launch_template,
    publish_launch_template,
)
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.storage import Store


class AlpamayoStack(Stack):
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
        bucket = artifacts.bucket(self)

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # Billing guard if the bench hangs
            "shutdown -h +240  # worst-case hard limit (normal exit is handled by the scripts)",
            # HF weights, checkpoints and the pip cache can fill the root EBS volume and stop the training
            *INSTANCE_STORE,
            # The RunId tag (a ULID, else the instance stops at once)
            *RUN_ID_FROM_TAG,
            "[ -n \"${PAI_SCRATCH:-}\" ] || echo 'WARNING: 2-Super weights (67GB) + cache may exhaust root. Watch df -h.'",
            "",
            *IMDS_REGION,
            f"BUCKET={bucket.bucket_name}",
            "",
            # Detached, so an SSM disconnect does not stop it. A failed download stops at once, not after the guard.
            "aws s3 cp s3://$BUCKET/code/scripts/alpamayo_bench.sh /opt/alpamayo_bench.sh "
            "|| { echo 'script download failed'; shutdown -h +2; exit 1; }",
            "chmod +x /opt/alpamayo_bench.sh",
            "setsid nohup env BUCKET=$BUCKET /opt/alpamayo_bench.sh > /var/log/alpamayo_bench.log 2>&1 &",
        )

        lt = gpu_launch_template(
            self,
            "AlpamayoLt",
            name="pai-auto-alpamayo",
            role=instance_role,
            sg=instance_sg,
            user_data=user_data,
            # No instance_type: bin/launch-alpamayo.sh tries its candidate types in each AZ.
            hop_limit=2,
            ebs_gb=800,
            # With SAVE_STEPS the benches save a checkpoint every N steps. After an interruption, a new run with
            # RESUME_FROM=<that run> continues from the last checkpoint.
            spot_options=ec2.LaunchTemplateSpotOptions(
                request_type=ec2.SpotRequestType.ONE_TIME,
                interruption_behavior=ec2.SpotInstanceInterruption.TERMINATE,
            ),
            instance_tags=True,
        )  # the RunId tag in IMDS (RUN_ID_FROM_TAG)

        publish_launch_template(self, "alpamayo", lt)
        CfnOutput(self, "SubnetIds", value=",".join([s.subnet_id for s in vpc.private_subnets]))
