"""NuRec CloudWatch dashboard stack.

5 widgets: header, SFN, ECS cluster, input bucket, output bucket.
The nurec GPU ASG name is NOT currently published via SSM (see D6 plan),
so we omit the ASG widget until ``/idp/nurec/asg-name`` is added — which
keeps this stack at the minimum 4 widgets allowed by the plan.

NO alarms, NO custom metrics.
"""
import aws_cdk as cdk
from constructs import Construct
from idp_constructs import IdpDashboard, SSMRegistry, Tags


class NurecDashboardStack(cdk.Stack):
    """CloudFormation stack owning only the NuRec CloudWatch dashboard."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        Tags.apply(self, module="nurec", stage="pipeline", environment=environment)

        dash = IdpDashboard(self, "Dashboard", dashboard_name="idp-nurec")
        dash.add_text_widget("# nurec — GPU pipeline")
        # ExecutionsSucceeded + ExecutionsFailed sit on the same axis so
        # the failure ratio is visually obvious beside throughput.
        dash.add_step_function_widget(
            SSMRegistry.get(self, "/idp/nurec/state-machine-arn"),
            title="NuRec SFN",
        )
        dash.add_ecs_service_widget(
            SSMRegistry.get(self, "/idp/nurec/cluster-name"),
            title="nurec ECS cluster",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/nurec/input-bucket"),
            title="nurec input bucket",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/nurec/output-bucket"),
            title="nurec output bucket",
        )
