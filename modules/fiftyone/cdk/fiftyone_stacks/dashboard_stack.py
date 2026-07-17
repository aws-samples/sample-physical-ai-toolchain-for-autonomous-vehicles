"""FiftyOne CloudWatch dashboard stack.

Covers WorkstationStack + AnnotationStack.

5 widgets: header, annotation SFN, workstation input bucket,
workstation output bucket, FiftyOne output consumed by AnnotationStack.
Workstation ASG name is not yet published to SSM (D6 plan §3).

NO alarms, NO custom metrics.
"""
import aws_cdk as cdk
from constructs import Construct
from idp_constructs import IdpDashboard, SSMRegistry, Tags


class FiftyoneDashboardStack(cdk.Stack):
    """CloudFormation stack owning only the FiftyOne CloudWatch dashboard."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        Tags.apply(self, module="fiftyone", stage="workstation", environment=environment)

        dash = IdpDashboard(self, "Dashboard", dashboard_name="idp-fiftyone")
        dash.add_text_widget("# fiftyone — workstation + annotation")
        # Annotation render SFN: success/fail counters + ExecutionTime.
        dash.add_step_function_widget(
            SSMRegistry.get(self, "/idp/fiftyone/annotation-sfn-arn"),
            title="FiftyOne annotation SFN",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/fiftyone/input-bucket"),
            title="fiftyone input bucket",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/fiftyone/output-bucket"),
            title="fiftyone output bucket",
        )
