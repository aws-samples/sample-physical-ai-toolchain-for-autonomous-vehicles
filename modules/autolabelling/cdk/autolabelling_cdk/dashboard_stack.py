"""Autolabelling CloudWatch dashboard stack (covers serving + training).

2 widgets: header, models-bucket (single consolidated bucket).
GPU ASG names are NOT yet published to SSM (D6 plan §3) — ASG widgets
are added as a follow-up once ``/idp/autolabelling/*-asg-name`` lands.

NO alarms, NO custom metrics.
"""
import aws_cdk as cdk
from constructs import Construct
from idp_constructs import IdpDashboard, SSMRegistry, Tags


class AutolabellingDashboardStack(cdk.Stack):
    """CloudFormation stack owning only the Autolabelling CloudWatch dashboard."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        Tags.apply(self, module="autolabelling", stage="serving", environment=environment)

        dash = IdpDashboard(self, "Dashboard", dashboard_name="idp-autolabelling")
        dash.add_text_widget("# autolabelling — models bucket + serving endpoint")
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/autolabelling/models-bucket"),
            title="models bucket (weights + checkpoints)",
        )
        # TODO: add serving endpoint health widget once /idp/autolabelling/endpoint
        # is reliably populated (requires running instance). Add ASG widgets when
        # /idp/autolabelling/*-asg-name SSM params land (D6 plan §3).
