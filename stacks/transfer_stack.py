"""TransferStack: Stage 5, the launch template for Cosmos-Transfer2.5 data augmentation (Real2Real).

A launch is enough: run_transfer.sh makes the weather and time-of-day variants of a clip, copies them to S3 and
terminates the instance. About 65GB of VRAM: g7e.2xlarge, or p5.4xlarge in a Capacity Block, which needs
--instance-market-options MarketType=capacity-block, else InvalidParameterValue
(docs/runbooks/gpu-capacity-exhausted.md).
The HF licences of Cosmos-Transfer2.5-2B, Cosmos-Guardrail1 and Cosmos-Predict2.5-2B must be accepted.
"""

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
from stacks.sfn_runner.stages import default_guard
from stacks.storage import Store


class TransferStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        instance_role: iam.IRole,
        instance_sg: ec2.ISecurityGroup,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)
        bucket = artifacts.bucket(self)

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # Billing guard for one sample. run_transfer.sh sets its own from UD_GUARD_MIN and the samples.
            f"shutdown -h +{default_guard('transfer')}",
            *INSTANCE_STORE,
            # The launchers put the run ID in the RunId tag
            *RUN_ID_FROM_TAG,
            "",
            *IMDS_REGION,
            'IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)',
            f"BUCKET={bucket.bucket_name}",
            # The boot logs go into the run's folder
            "RUN_DIR=$(aws s3 cp s3://$BUCKET/code/scripts/layout.py /opt/layout.py --quiet "
            '&& python3 -I /opt/layout.py run-folders artifacts transfer "$RUN_ID" | head -n 1) && [ -n "$RUN_DIR" ] '
            "|| { echo 'no code/scripts/layout.py (pai infra deploy PhysicalAiAutoBase)'; shutdown -h +2; exit 1; }",
            "S3DBG=s3://$BUCKET/${RUN_DIR%/}",
            "",
            # Breadcrumbs show a launch that failed before its log. No bash -x: it would put the HF token in the S3 log.
            'echo "boot $(date -u +%T) $IID" > /tmp/boot.log',
            "aws s3 cp /tmp/boot.log $S3DBG/boot-$RUN_ATTEMPT.log || true",
            "aws s3 cp s3://$BUCKET/code/scripts/run_transfer.sh /opt/run_transfer.sh "
            "|| { echo 'dl FAIL' >> /tmp/boot.log; "
            "aws s3 cp /tmp/boot.log $S3DBG/boot-$RUN_ATTEMPT.log; shutdown -h +2; exit 1; }",
            "chmod +x /opt/run_transfer.sh",
            "setsid nohup env BUCKET=$BUCKET AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION "
            f"UD_GUARD_MIN={default_guard('transfer')} bash /opt/run_transfer.sh > /var/log/transfer.launch.log 2>&1 &",
            # Copy the launch log for 10 minutes, so an early failure is visible
            'setsid nohup bash -c "for i in \\$(seq 1 20); do sleep 30; '
            "aws s3 cp /var/log/transfer.launch.log "
            '$S3DBG/launch-trace-$RUN_ATTEMPT.log >/dev/null 2>&1; done" &',
        )

        lt = gpu_launch_template(
            self,
            "TransferLt",
            name="pai-auto-transfer",
            role=instance_role,
            sg=instance_sg,
            user_data=user_data,
            # p5.4xlarge: --instance-type at launch (a Capacity Block)
            instance_type="g7e.2xlarge",
            hop_limit=1,
            ebs_gb=500,  # tens of GB of checkpoints and the work area
            instance_tags=True,
        )  # RUN_ID_FROM_TAG

        publish_launch_template(self, "transfer", lt, "TransferLtId")
        CfnOutput(
            self,
            "LaunchExample",
            value=(
                "aws ec2 run-instances --launch-template "
                "LaunchTemplateName=pai-auto-transfer,Version='$Latest' "
                "--subnet-id <private-subnet> "
                "[--instance-type p5.4xlarge --instance-market-options "
                "MarketType=capacity-block --capacity-reservation-specification "
                "CapacityReservationTarget={CapacityReservationId=cr-...}]"
            ),
        )
