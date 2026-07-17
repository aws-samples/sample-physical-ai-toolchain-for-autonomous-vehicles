"""NCore CloudWatch dashboard stack.

Resolves NCore resources via SSM (state machine ARN, input/output buckets)
and assembles an :class:`IdpDashboard` with 5 widgets:

  * Header
  * Step Functions (idp-ncore-pipeline)
  * ECS cluster (ncore-pipeline) — Fargate task aggregates
  * S3 input bucket
  * S3 output bucket

NO alarms, NO custom metrics — per D6 scope.
"""
import aws_cdk as cdk
from constructs import Construct
from idp_constructs import IdpDashboard, SSMRegistry, Tags

# Cluster name is a logical identifier — keep in lock-step with
# ncore_stacks/pipeline_stack.py (ecs.Cluster cluster_name="ncore-pipeline").
NCORE_CLUSTER_NAME = "ncore-pipeline"


class NcoreDashboardStack(cdk.Stack):
    """CloudFormation stack that owns only the NCore CloudWatch dashboard."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Match pipeline_stack.py tagging so dashboards roll up under the
        # same cost allocation group as the pipeline they observe.
        Tags.apply(self, module="ncore", stage="validation", environment=environment)

        dash = IdpDashboard(self, "Dashboard", dashboard_name="idp-ncore")
        dash.add_text_widget("# ncore — conversion pipeline")
        # ExecutionsFailed + ExecutionsSucceeded are co-plotted by the helper
        # so operators see the failure ratio against throughput on one chart.
        dash.add_step_function_widget(
            SSMRegistry.get(self, "/idp/ncore/state-machine-arn"),
            title="NCore SFN",
        )
        dash.add_ecs_service_widget(NCORE_CLUSTER_NAME, title="ncore-pipeline ECS")
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/ncore/input-bucket"),
            title="ncore input bucket",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/ncore/output-bucket"),
            title="ncore output bucket",
        )
