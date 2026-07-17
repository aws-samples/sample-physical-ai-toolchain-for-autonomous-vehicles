"""Reusable CloudWatch dashboard wrapper with per-resource widget helpers.

Thin facade over ``aws_cdk.aws_cloudwatch.Dashboard`` that offers small,
typed builders for the AWS-emitted metrics we care about per module.

NO custom metrics are emitted by this construct — only AWS/* namespaces
are referenced (Lambda, States, ECS, S3, EC2, AutoScaling). NO alarms are
created; this is a dashboards-only surface per the D6 scope decision.

Callers are responsible for applying ``Tags.apply`` — this construct does
NOT auto-tag internally, matching the sibling :class:`GPUCluster` style.
"""

from typing import Optional

import aws_cdk as cdk
import aws_cdk.aws_autoscaling as autoscaling
import aws_cdk.aws_cloudwatch as cloudwatch
import aws_cdk.aws_ecs as ecs
import aws_cdk.aws_lambda as _lambda
import aws_cdk.aws_s3 as s3
import aws_cdk.aws_stepfunctions as sfn
import constructs


class IdpDashboard(constructs.Construct):
    """CloudWatch dashboard with per-AWS-service widget helpers.

    Each ``add_*`` helper appends a single row of widgets to the dashboard.
    All helpers use AWS-emitted metrics only; there are no custom metrics
    and no alarms.

    Attrs:
        dashboard: The underlying ``cloudwatch.Dashboard``.
        period: Default :class:`aws_cdk.Duration` applied to every metric.
    """

    def __init__(
        self,
        scope: constructs.Construct,
        construct_id: str,
        *,
        dashboard_name: str,
        period: Optional[cdk.Duration] = None,
        region: Optional[str] = None,
    ) -> None:
        """Create a CloudWatch dashboard.

        Args:
            scope: CDK construct scope.
            construct_id: Construct ID.
            dashboard_name: Physical dashboard name (e.g. ``"idp-ncore"``).
            period: Default metric period. Defaults to 5 minutes.
            region: Optional region override for all metrics rendered.
                Defaults to the enclosing stack's region.
        """
        super().__init__(scope, construct_id)
        self.period: cdk.Duration = period or cdk.Duration.minutes(5)
        self._region: Optional[str] = region
        self.dashboard: cloudwatch.Dashboard = cloudwatch.Dashboard(
            self,
            "Dashboard",
            dashboard_name=dashboard_name,
        )

    # ── Internal helpers ────────────────────────────────────────────────
    def _metric(
        self,
        namespace: str,
        metric_name: str,
        dimensions: dict,
        statistic: str = "Sum",
    ) -> cloudwatch.Metric:
        """Build a :class:`cloudwatch.Metric` with construct-level defaults."""
        return cloudwatch.Metric(
            namespace=namespace,
            metric_name=metric_name,
            dimensions_map=dimensions,
            period=self.period,
            statistic=statistic,
            region=self._region,
        )

    # ── Public helpers ──────────────────────────────────────────────────
    def add_lambda_widget(
        self,
        fn: _lambda.IFunction | str,
        *,
        title: Optional[str] = None,
    ) -> None:
        """Add a Lambda widget (Invocations/Errors/Duration/Throttles).

        *fn* may be an ``IFunction`` or a raw function name string for
        dashboard-only stacks that import function names via SSM.
        """
        fn_name = fn if isinstance(fn, str) else fn.function_name
        dims = {"FunctionName": fn_name}
        self.dashboard.add_widgets(cloudwatch.GraphWidget(
            title=title or f"Lambda {fn_name}",
            width=24,
            left=[
                self._metric("AWS/Lambda", "Invocations", dims),
                self._metric("AWS/Lambda", "Errors", dims),
                self._metric("AWS/Lambda", "Throttles", dims),
            ],
            # Duration on the right axis (different unit: ms vs. counts).
            right=[self._metric("AWS/Lambda", "Duration", dims, statistic="Average")],
        ))

    def add_step_function_widget(
        self,
        sm: sfn.IStateMachine | str,
        *,
        title: Optional[str] = None,
    ) -> None:
        """Add a Step Functions widget.

        *sm* may be an ``IStateMachine`` or a raw state-machine ARN
        string — the latter supports dashboard-only stacks that resolve
        the ARN via SSM.

        ExecutionsFailed + ExecutionsSucceeded are co-plotted so operators
        see the failure ratio against the total throughput on one graph.
        ExecutionTime moves to the right axis (ms) to avoid scale clash
        with the count metrics on the left axis.
        """
        arn = sm if isinstance(sm, str) else sm.state_machine_arn
        dims = {"StateMachineArn": arn}
        self.dashboard.add_widgets(cloudwatch.GraphWidget(
            title=title or "Step Functions",
            width=24,
            left=[
                self._metric("AWS/States", "ExecutionsSucceeded", dims),
                self._metric("AWS/States", "ExecutionsFailed", dims),
            ],
            right=[self._metric("AWS/States", "ExecutionTime", dims, statistic="Average")],
        ))

    def add_ecs_service_widget(
        self,
        cluster: ecs.ICluster | str,
        service_name: Optional[str] = None,
        *,
        title: Optional[str] = None,
    ) -> None:
        """Add an ECS widget scoped to a cluster (or cluster+service).

        *cluster* may be an ``ICluster`` or a raw cluster name string —
        the latter is convenient for dashboard-only stacks that import
        a cluster by name via SSM without reconstructing an ICluster
        (which would require VPC context the dashboard does not need).

        When *service_name* is ``None`` the metrics are cluster-scope
        (Fargate task-level aggregates); otherwise the widget narrows
        to the named service.
        """
        cluster_name = cluster if isinstance(cluster, str) else cluster.cluster_name
        dims: dict = {"ClusterName": cluster_name}
        if service_name is not None:
            dims["ServiceName"] = service_name
        self.dashboard.add_widgets(cloudwatch.GraphWidget(
            title=title or f"ECS {cluster_name}",
            width=24,
            left=[
                self._metric("AWS/ECS", "CPUUtilization", dims, statistic="Average"),
                self._metric("AWS/ECS", "MemoryUtilization", dims, statistic="Average"),
            ],
        ))

    def add_s3_bucket_widget(
        self,
        bucket: s3.IBucket | str,
        *,
        title: Optional[str] = None,
    ) -> None:
        """Add an S3 daily-storage widget (BucketSizeBytes/NumberOfObjects).

        *bucket* may be an ``IBucket`` or a raw bucket name string.

        These are AWS-emitted daily metrics; StorageType dimension is
        required. BucketSizeBytes uses StandardStorage and
        NumberOfObjects uses AllStorageTypes per CW documentation.
        """
        bucket_name = bucket if isinstance(bucket, str) else bucket.bucket_name
        bytes_dims = {"BucketName": bucket_name, "StorageType": "StandardStorage"}
        objs_dims = {"BucketName": bucket_name, "StorageType": "AllStorageTypes"}
        self.dashboard.add_widgets(cloudwatch.GraphWidget(
            title=title or f"S3 {bucket_name}",
            width=24,
            left=[self._metric("AWS/S3", "BucketSizeBytes", bytes_dims, statistic="Average")],
            right=[self._metric("AWS/S3", "NumberOfObjects", objs_dims, statistic="Average")],
        ))

    def add_asg_widget(
        self,
        asg: autoscaling.IAutoScalingGroup | str,
        *,
        title: Optional[str] = None,
    ) -> None:
        """Add an ASG widget (GroupInServiceInstances/GroupDesiredCapacity).

        *asg* may be an ``IAutoScalingGroup`` or a raw ASG name string —
        the latter supports dashboard-only stacks that import the ASG
        name from SSM without reconstructing an ``IAutoScalingGroup``.

        Both series share the left axis so a scale-lag (desired >
        in-service) is visually obvious.
        """
        asg_name = asg if isinstance(asg, str) else asg.auto_scaling_group_name
        dims = {"AutoScalingGroupName": asg_name}
        self.dashboard.add_widgets(cloudwatch.GraphWidget(
            title=title or f"ASG {asg_name}",
            width=24,
            left=[
                self._metric("AWS/AutoScaling", "GroupInServiceInstances", dims, statistic="Average"),
                self._metric("AWS/AutoScaling", "GroupDesiredCapacity", dims, statistic="Average"),
            ],
        ))

    def add_text_widget(self, markdown: str, *, width: int = 24) -> None:
        """Add a markdown text widget (section header / legend row)."""
        self.dashboard.add_widgets(cloudwatch.TextWidget(markdown=markdown, width=width))
