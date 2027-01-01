"""AutolabelStack: the launch template of lidar 3D cuboid auto-labelling (CenterPoint V3 / OpenPCDet), on
GpuInstanceRole. The repository bundles no weights: the operator checks the licence of each checkpoint in
datasets/autolabel/model/. Weights trained on nuScenes can carry its non-commercial terms."""

from aws_cdk import (
    Stack,
    CfnOutput,
    aws_ec2 as ec2,
    aws_iam as iam,
)
from constructs import Construct

from stacks.launch_template import IMDS_REGION, INSTANCE_STORE, gpu_launch_template, publish_launch_template
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.sfn_runner.stages import default_guard
from stacks.storage import Store


class AutolabelStack(Stack):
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

        # The default user data runs on the default clip and weights. run-gpu.sh replaces it.
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # on a normal exit, the trap of run_autolabel.sh stops the instance
            f"shutdown -h +{default_guard('autolabel')}   # billing guard",
            *INSTANCE_STORE,
            *IMDS_REGION,
            f"BUCKET={bucket.bucket_name}",
            "aws s3 cp s3://$BUCKET/code/scripts/run_autolabel.sh /opt/run_autolabel.sh "
            "|| { echo 'script download failed'; shutdown -h +2; exit 1; }",
            "setsid nohup env BUCKET=$BUCKET AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION HOME=/root "
            "bash /opt/run_autolabel.sh > /var/log/autolabel.launch.log 2>&1 &",
        )

        lt = gpu_launch_template(
            self,
            "AutolabelLt",
            name="pai-auto-autolabel",
            role=instance_role,
            sg=instance_sg,
            user_data=user_data,
            # One L4 is enough for CenterPoint inference. 8 vCPUs build the OpenPCDet CUDA extensions faster.
            instance_type="g6.2xlarge",
            hop_limit=1,  # no containers
            ebs_gb=200,
        )  # torch, the CUDA extensions, the lidar store (about 1 GB per clip) and the outputs

        publish_launch_template(self, "autolabel", lt)
        CfnOutput(self, "SubnetIds", value=",".join([s.subnet_id for s in vpc.private_subnets]))
