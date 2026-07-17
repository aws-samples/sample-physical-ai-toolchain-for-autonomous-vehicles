"""Alpasim CloudWatch dashboard stack.

5 widgets: header, ASG, input bucket, output bucket, (ASG widget also
exposes GroupDesiredCapacity so scale-lag vs in-service is visible).

NO alarms, NO custom metrics.
"""
import aws_cdk as cdk
from constructs import Construct
from idp_constructs import IdpDashboard, SSMRegistry, Tags


class AlpasimDashboardStack(cdk.Stack):
    """CloudFormation stack owning only the Alpasim CloudWatch dashboard."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        Tags.apply(self, module="alpasim", stage="simulation", environment=environment)

        dash = IdpDashboard(self, "Dashboard", dashboard_name="idp-alpasim")
        dash.add_text_widget("# alpasim — GPU simulation")
        # GroupInServiceInstances vs GroupDesiredCapacity on the same axis
        # so operators can spot scale-lag at a glance.
        dash.add_asg_widget(
            SSMRegistry.get(self, "/idp/alpasim/asg-name"),
            title="alpasim ASG",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/alpasim/input-bucket"),
            title="alpasim input bucket",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/alpasim/output-bucket"),
            title="alpasim output bucket",
        )
