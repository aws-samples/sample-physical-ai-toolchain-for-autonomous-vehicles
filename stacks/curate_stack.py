"""CurateStack: the launch template of Stage 3, scene-aware curation with NVIDIA Cosmos Curator (-c curate=true).
The instance pulls the cosmos-curate image (about 43 GB) from the ECR image cache, or builds it at boot. The
image is FROM nvidia/cuda (NVIDIA Deep Learning Container License) and stays in the private ECR, not in an AMI.
"""

from aws_cdk import (
    Stack,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_secretsmanager as sm,
)
from constructs import Construct

from stacks.base_stack import curator_image_statements
from stacks.launch_template import IMDS_REGION, INSTANCE_STORE, gpu_launch_template, publish_launch_template
from stacks.sfn_runner.stages import default_guard
from stacks.storage import Store


class CurateStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        ngc_secret: sm.ISecret,
        instance_role: iam.IRole,
        instance_sg: ec2.ISecurityGroup,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)
        bucket = artifacts.bucket(self)  # PhysicalAiAutoArtifacts, through the SSM contract

        # For a direct launch; bin/run-gpu.sh curate replaces it
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # Billing guard (the default of stages.py); the trap in run_curate.sh handles a normal exit
            f"shutdown -h +{default_guard('curate')}",
            *INSTANCE_STORE,
            *IMDS_REGION,
            f"BUCKET={bucket.bucket_name}",
            f"SECRET_ARN={ngc_secret.secret_arn}",
            "aws s3 cp s3://$BUCKET/code/scripts/run_curate.sh /opt/run_curate.sh || { shutdown -h +2; exit 1; }",
            "setsid nohup env BUCKET=$BUCKET SECRET_ARN=$SECRET_ARN "
            "AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION HOME=/root "
            "bash /opt/run_curate.sh > /var/log/curate.launch.log 2>&1 &",
        )

        lt = gpu_launch_template(
            self,
            "CurateLt",
            name="pai-auto-curate",
            role=instance_role,
            sg=instance_sg,
            user_data=user_data,
            # The Curator needs 48 GB of GPU memory and 32 GB of RAM or more (L40S); run-gpu.sh TYPES override it
            instance_type="g6e.2xlarge",
            hop_limit=1,  # the container uses no AWS API (the host does the S3 I/O)
            # image (about 43 GB) + build cache + weights (about 40 GB without the cache) + input and output
            ebs_gb=600,
        )

        publish_launch_template(self, "curate", lt, "CurateLtId")

        # The role is PhysicalAiAutoBase's, so this stack attaches its own policy: the image cache pull only
        iam.Policy(
            self, "CuratorImageRead", roles=[instance_role], statements=curator_image_statements(self, push=False)
        )
