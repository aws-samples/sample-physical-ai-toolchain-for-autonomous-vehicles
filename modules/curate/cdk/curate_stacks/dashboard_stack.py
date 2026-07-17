"""Curate CloudWatch dashboard stack.

Covers the curate stacks (aoss + enrichment + pipeline + download).
The on-demand pipeline GPU instance is excluded: no first-class AWS/*
namespace for per-instance GPU metrics is emitted by default.

7 widgets:

  * Header
  * Tag-extraction SFN
  * Source-enrichment SFN
  * AOSS source bucket
  * AOSS output bucket
  * AOSS collection (SearchRequestCount / IngestionRequestCount)
  * (placeholder header for enrichment section)

NO alarms, NO custom metrics.
"""
import aws_cdk as cdk
import aws_cdk.aws_cloudwatch as cloudwatch
from constructs import Construct
from idp_constructs import IdpDashboard, SSMRegistry, Tags


class CurateDashboardStack(cdk.Stack):
    """CloudFormation stack owning only the Curate CloudWatch dashboard."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        environment: str = "dev",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        Tags.apply(self, module="curate", stage="enrichment", environment=environment)

        dash = IdpDashboard(self, "Dashboard", dashboard_name="idp-curate")
        dash.add_text_widget("# curate — enrichment + AOSS")
        # Two distinct SFNs: tag-extraction and source-enrichment — surface
        # each separately so failure signals are not masked by aggregation.
        dash.add_step_function_widget(
            SSMRegistry.get(self, "/idp/curate/tag-extraction-sfn-arn"),
            title="curate tag-extraction SFN",
        )
        dash.add_step_function_widget(
            SSMRegistry.get(self, "/idp/curate/source-enrichment-sfn-arn"),
            title="curate source-enrichment SFN",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/curate/source-bucket"),
            title="curate source bucket",
        )
        dash.add_s3_bucket_widget(
            SSMRegistry.get(self, "/idp/curate/output-bucket"),
            title="curate output bucket",
        )

        # AOSS metrics are AWS-emitted under AWS/AOSS; dimension is
        # ClientId for v2 collections. We surface the two highest-signal
        # counters plus search latency for end-user visibility.
        aoss_dims = {"ClientId": self.account, "CollectionName": "av-search-v2"}
        dash.dashboard.add_widgets(cloudwatch.GraphWidget(
            title="AOSS requests (av-search-v2)",
            width=24,
            left=[
                cloudwatch.Metric(
                    namespace="AWS/AOSS",
                    metric_name="SearchRequestCount",
                    dimensions_map=aoss_dims,
                    period=dash.period,
                    statistic="Sum",
                ),
                cloudwatch.Metric(
                    namespace="AWS/AOSS",
                    metric_name="IngestionRequestCount",
                    dimensions_map=aoss_dims,
                    period=dash.period,
                    statistic="Sum",
                ),
            ],
            right=[cloudwatch.Metric(
                namespace="AWS/AOSS",
                metric_name="SearchRequestLatency",
                dimensions_map=aoss_dims,
                period=dash.period,
                statistic="Average",
            )],
        ))
