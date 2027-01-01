"""AlpaSimStack: the launch template of the AlpaSim closed-loop evaluation.
No market options, as Spot capacity can be unavailable for a long time: the launcher selects on-demand or Spot."""

from aws_cdk import (
    Stack,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_secretsmanager as sm,
)
from constructs import Construct

from stacks.launch_template import IMDS_REGION, INSTANCE_STORE, gpu_launch_template, publish_launch_template
from stacks.sfn_runner.stages import default_guard
from stacks.storage import Store


class AlpaSimStack(Stack):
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
        bucket = artifacts.bucket(self)

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # Billing guard. A launch with this user data has no run ID, so run_alpasim.sh stops at once.
            f"shutdown -h +{default_guard('alpasim')}  # worst-case hard limit (normal exit handled by script)",
            *INSTANCE_STORE,
            "",
            *IMDS_REGION,
            f"BUCKET={bucket.bucket_name}",
            f"SECRET_ARN={ngc_secret.secret_arn}",
            "",
            "aws s3 cp s3://$BUCKET/code/scripts/run_alpasim.sh /opt/run_alpasim.sh "
            "|| { echo 'script download failed'; shutdown -h +2; exit 1; }",
            "chmod +x /opt/run_alpasim.sh",
            "setsid nohup env BUCKET=$BUCKET SECRET_ARN=$SECRET_ARN "
            "AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION "
            "/opt/run_alpasim.sh > /var/log/alpasim.launch.log 2>&1 &",
        )

        lt = gpu_launch_template(
            self,
            "AlpaSimLt",
            name="pai-auto-alpasim",
            role=instance_role,
            sg=instance_sg,
            user_data=user_data,
            # The NuRec renderer needs RT cores. g6e.4xlarge is the recommended type for the VaVAM driver.
            instance_type="g6e.4xlarge",
            # the runner drops container traffic to IMDS (docs/design/generative-simulation.md D21)
            hop_limit=2,
            ebs_gb=500,
        )
        publish_launch_template(self, "alpasim", lt)
