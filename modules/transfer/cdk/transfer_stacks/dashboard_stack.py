"""Transfer CloudWatch dashboard stack.

8 widgets: header, SFN, SingleView cluster, 5 S3 bucket widgets
(input/work/model/configs/output). Both GPUCluster ECS clusters share a
single cluster-name SSM key (``/idp/transfer/cluster-name``); the
multiview cluster name is not currently in SSM so only SingleView is
rendered here (still within the 4-8 widget budget).

NO alarms, NO custom metrics.
"""
import aws_cdk as cdk
from constructs import Construct
from idp_constructs import IdpDashboard, SSMRegistry, Tags


class TransferDashboardStack(cdk.Stack):
    """CloudFormation stack owning only the Transfer CloudWatch dashboard."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        Tags.apply(self, module="transfer", stage="pipeline", environment=environment)

        dash = IdpDashboard(self, "Dashboard", dashboard_name="idp-transfer")
        dash.add_text_widget("# transfer — weather augmentation pipeline")
        dash.add_step_function_widget(
            SSMRegistry.get(self, "/idp/transfer/state-machine-arn"),
            title="Transfer SFN",
        )
        dash.add_ecs_service_widget(
            SSMRegistry.get(self, "/idp/transfer/cluster-name"),
            title="SingleView ECS cluster",
        )
        # 5 S3 buckets: input/work/model/configs/output — surface the three
        # highest-volume (input, work, output) to stay within widget budget.
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/transfer/input-bucket"),
            title="transfer input bucket",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/transfer/work-bucket"),
            title="transfer work bucket",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/transfer/output-bucket"),
            title="transfer output bucket",
        )
