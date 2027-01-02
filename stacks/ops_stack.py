"""OpsStack: the dashboard, alerts and cost controls of one Region, from AWS/* and custom metrics only.

It takes no construct of another stack (it finds resources by name and SEARCH), so it deploys and destroys in any
order. Budgets, Cost Anomaly Detection and the cost-allocation tags are account-level: turn them on in one Region.
"""

import json

import jsii
from aws_cdk import (
    ArnFormat,
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_budgets as budgets,
    aws_ce as ce,
    aws_cloudwatch as cw,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_kms as kms,
    aws_lambda as _lambda,
    aws_logs as logs,
    aws_sns as sns,
    aws_sns_subscriptions as subs,
)
from constructs import Construct

from stacks import ssm_contract
from stacks.log_groups import handler_log_group

# PutMetricData is limited to this namespace.
NAMESPACE = "pai-auto/ops"
# CloudFormation names the Ingest and Search queues from the logical ID, maybe with the stack name in front, so the
# list has both forms. EventBridge matches ARN prefixes: a leading wildcard fails with "Rule is too complex".
BATCH_QUEUE_PREFIXES = [
    "pai-auto-gpu",
    "pai-auto-transfer-",
    "QcQueue",
    "PhysicalAiAutoIngest-QcQueue",
    "CaptionQueue",
    "PhysicalAiAutoIngest-CaptionQueue",
    "AnonymiseQueue",
    "PhysicalAiAutoIngest-AnonymiseQueue",
    "RecordingQueue",
    "PhysicalAiAutoIngest-RecordingQueue",
    "DatasetImportQueue",
    "PhysicalAiAutoIngest-DatasetImportQueue",
    "EmbedQueue",
    "PhysicalAiAutoSearch-EmbedQueue",
    "pai-auto-alpasim-library",
    "pai-auto-scenario",
]


def queue_watched(queue_name: str) -> bool:
    """True if the FAILED alerts and the state log watch this job queue."""
    return queue_name.startswith(tuple(BATCH_QUEUE_PREFIXES))


# The first parts of constants.py BUCKET_NAME. SEARCH matches part of a name, so they also match the access log buckets.
BUCKET_TOKENS = ["pai-auto-datalake", "pai-auto-artifacts"]
# Unique in the account: a second Region fails to make it and shows the error.
BUDGET_NAME = "pai-auto-monthly"
STAGE_TAG_DOC = "docs/cost-model.md#cost-allocation-tags"

# Inline, boto3 only
COLLECTOR_CODE = r"""
import os
import boto3

ec2 = boto3.client("ec2")
batch = boto3.client("batch")
cw = boto3.client("cloudwatch")
NS = os.environ["NAMESPACE"]
PROJECTS = os.environ["PROJECTS"].split(",")
WAITING = ["SUBMITTED", "PENDING", "RUNNABLE"]
ACTIVE = WAITING + ["STARTING", "RUNNING"]


def handler(event, context):
    data = []

    def put(name, value, **dims):
        data.append({"MetricName": name, "Value": value, "Unit": "Count",
                     "Dimensions": [{"Name": k, "Value": v} for k, v in dims.items()]})

    # Running Project-tagged instances (by Stage tag and by purchase option)
    by_stage, by_market, total = {}, {"spot": 0, "on-demand": 0}, 0
    pages = ec2.get_paginator("describe_instances").paginate(Filters=[
        {"Name": "tag:Project", "Values": PROJECTS},
        {"Name": "instance-state-name", "Values": ["pending", "running"]}])
    for page in pages:
        for r in page["Reservations"]:
            for i in r["Instances"]:
                tags = {t["Key"]: t["Value"] for t in i.get("Tags", [])}
                stage = tags.get("Stage") or (
                    "batch" if "aws:batch:compute-environment" in tags else "untagged")
                by_stage[stage] = by_stage.get(stage, 0) + 1
                by_market["spot" if i.get("InstanceLifecycle") == "spot" else "on-demand"] += 1
                total += 1
    put("RunningInstances", total)                     # always (it shows a return to 0)
    for m, n in by_market.items():
        put("RunningInstances", n, Market=m)
    for s, n in by_stage.items():                      # no Stage with 0 (fewer custom metric charges)
        put("RunningInstances", n, Stage=s)

    # The waiting and active jobs of the Project-tagged Batch queues
    for page in batch.get_paginator("describe_job_queues").paginate():
        for q in page["jobQueues"]:
            if q.get("tags", {}).get("Project") not in PROJECTS:
                continue
            counts = {}
            for st in ACTIVE:
                n = 0
                for p in batch.get_paginator("list_jobs").paginate(
                        jobQueue=q["jobQueueArn"], jobStatus=st):
                    n += len(p["jobSummaryList"])
                counts[st] = n
            put("QueueDepth", sum(counts[s] for s in WAITING), JobQueue=q["jobQueueName"])
            for st, n in counts.items():
                if n:
                    put("Jobs", n, JobQueue=q["jobQueueName"], Status=st)

    for k in range(0, len(data), 500):
        cw.put_metric_data(Namespace=NS, MetricData=data[k:k + 500])
    return {"metrics": len(data)}
"""


@jsii.implements(events.IRuleTarget)
class _SnsTarget:
    """EventBridge -> SNS. The caller grants the permissions, with conditions, in the topic and key policies."""

    def __init__(self, topic: sns.ITopic, *, message: events.RuleTargetInput, retry_attempts: int) -> None:
        self._topic, self._message, self._retries = topic, message, retry_attempts

    def bind(self, rule: events.IRule, id: str | None = None) -> events.RuleTargetConfig:
        return events.RuleTargetConfig(
            arn=self._topic.topic_arn,
            input=self._message,
            retry_policy=events.CfnRule.RetryPolicyProperty(maximum_retry_attempts=self._retries),
        )


@jsii.implements(events.IRuleTarget)
class LogGroupTarget:
    """EventBridge -> CloudWatch Logs, ARN only: the caller's resource policy grants the permissions."""

    def __init__(self, log_group: logs.ILogGroup) -> None:
        self._lg = log_group

    def bind(self, rule: events.IRule, id: str | None = None) -> events.RuleTargetConfig:
        stack = Stack.of(self._lg)
        return events.RuleTargetConfig(
            arn=stack.format_arn(
                service="logs",
                resource="log-group",
                resource_name=self._lg.log_group_name,
                arn_format=ArnFormat.COLON_RESOURCE_NAME,
            )
        )


class OpsStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        project_tags: list[str],
        alert_email: str | None = None,
        budget_usd: float | None = None,
        budget_scope: str = "account",
        anomaly: bool = True,
        anomaly_threshold_usd: float = 50.0,
        collector: bool = True,
        activate_cost_tags: bool = False,
        cost_tags_run: str | None = None,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)

        # ------------------------------------------------------------------
        # The KMS key and the SNS topic of the alerts
        # ------------------------------------------------------------------
        # Only short-lived alerts and logs, so unlike the data keys a destroy schedules its deletion.
        key = kms.Key(
            self,
            "AlertsKey",
            enable_key_rotation=True,
            description="Physical AI ops: SNS alerts topic and ops log groups",
            removal_policy=RemovalPolicy.DESTROY,
            pending_window=Duration.days(7),
        )
        same_account = {"StringEquals": {"aws:SourceAccount": self.account}}
        publishers = ["events.amazonaws.com"]
        if budget_usd:
            publishers.append("budgets.amazonaws.com")
            if anomaly:
                publishers.append("costalerts.amazonaws.com")
        key.add_to_resource_policy(
            iam.PolicyStatement(
                sid="AlertPublishers",
                principals=[iam.ServicePrincipal(p) for p in publishers],
                actions=["kms:GenerateDataKey*", "kms:Decrypt"],
                resources=["*"],
                conditions=same_account,
            )
        )
        # The Orchestration alarms publish here. No condition, as in the AWS docs: CloudWatch may not send
        # aws:SourceAccount on its KMS calls. The topic policy limits who publishes.
        key.add_to_resource_policy(
            iam.PolicyStatement(
                sid="CloudWatchAlarms",
                principals=[iam.ServicePrincipal("cloudwatch.amazonaws.com")],
                actions=["kms:GenerateDataKey*", "kms:Decrypt"],
                resources=["*"],
            )
        )
        # Only the log groups of this account and Region
        key.add_to_resource_policy(
            iam.PolicyStatement(
                sid="CloudWatchLogs",
                principals=[iam.ServicePrincipal(f"logs.{self.region}.amazonaws.com")],
                actions=["kms:Encrypt*", "kms:Decrypt*", "kms:ReEncrypt*", "kms:GenerateDataKey*", "kms:Describe*"],
                resources=["*"],
                conditions={
                    "ArnLike": {
                        "kms:EncryptionContext:aws:logs:arn": self.format_arn(
                            service="logs",
                            resource="log-group",
                            resource_name="*",
                            arn_format=ArnFormat.COLON_RESOURCE_NAME,
                        )
                    }
                },
            )
        )

        topic = sns.Topic(
            self,
            "AlertsTopic",
            topic_name="pai-auto-ops-alerts",
            display_name="Physical AI ops alerts",
            master_key=key,
            enforce_ssl=True,
        )
        if alert_email:
            # Nothing arrives until the confirmation link is opened
            topic.add_subscription(subs.EmailSubscription(alert_email))
        for svc in publishers[1:] + ["cloudwatch.amazonaws.com"]:  # events: below, by rule ARN
            topic.add_to_resource_policy(
                iam.PolicyStatement(
                    sid=svc.split(".")[0].capitalize() + "Publish",
                    principals=[iam.ServicePrincipal(svc)],
                    actions=["sns:Publish"],
                    resources=[topic.topic_arn],
                    conditions=same_account,
                )
            )

        # ------------------------------------------------------------------
        # Batch job FAILED -> SNS. A runner exits 1 when its work is incomplete, so FAILED is real
        # (docs/runbooks/batch-job-failed.md)
        # ------------------------------------------------------------------
        queue_match = events.Match.any_of(
            *[
                events.Match.prefix(
                    self.format_arn(
                        service="batch", resource="job-queue", resource_name=p, arn_format=ArnFormat.SLASH_RESOURCE_NAME
                    )
                )
                for p in BATCH_QUEUE_PREFIXES
            ]
        )
        failed = events.Rule(
            self,
            "BatchJobFailed",
            description="Physical AI Batch job FAILED -> SNS",
            event_pattern=events.EventPattern(
                source=["aws.batch"],
                detail_type=["Batch Job State Change"],
                detail={"status": ["FAILED"], "jobQueue": queue_match},
            ),
        )
        # Not targets.SnsTopic: it allows events.amazonaws.com on the topic and the key without conditions.
        topic.add_to_resource_policy(
            iam.PolicyStatement(
                sid="EventsPublish",
                principals=[iam.ServicePrincipal("events.amazonaws.com")],
                actions=["sns:Publish"],
                resources=[topic.topic_arn],
                conditions={"ArnEquals": {"aws:SourceArn": failed.rule_arn}},
            )
        )
        failed.add_target(
            _SnsTarget(
                topic,
                retry_attempts=8,
                message=events.RuleTargetInput.from_text(
                    f"[pai-auto] Batch job {events.EventField.from_path('$.detail.jobName')} "
                    f"({events.EventField.from_path('$.detail.jobId')}) FAILED in {events.EventField.region}: "
                    f"{events.EventField.from_path('$.detail.statusReason')} — queue "
                    f"{events.EventField.from_path('$.detail.jobQueue')}. Runbook: docs/runbooks/README.md"
                ),
            )
        )

        # State changes -> logs -> counts (Batch has no state metrics)
        batch_log = logs.LogGroup(
            self, "BatchEvents", log_group_name="/aws/events/pai-auto/batch-jobs", encryption_key=key
        )
        # A fixed name builds the ARN: a rule_arn reference makes a policy <-> rule dependency loop
        states_rule_name = "pai-auto-batch-job-states"
        states = events.Rule(
            self,
            "BatchJobStates",
            rule_name=states_rule_name,
            description="Physical AI Batch job state changes -> CloudWatch Logs (dashboard)",
            event_pattern=events.EventPattern(
                source=["aws.batch"], detail_type=["Batch Job State Change"], detail={"jobQueue": queue_match}
            ),
        )
        # Not targets.CloudWatchLogGroup: it writes the resource policy with a Lambda custom resource.
        logs_policy = logs.ResourcePolicy(
            self,
            "BatchEventsPolicy",
            policy_statements=[
                iam.PolicyStatement(
                    principals=[
                        iam.ServicePrincipal("events.amazonaws.com"),
                        iam.ServicePrincipal("delivery.logs.amazonaws.com"),
                    ],
                    actions=["logs:CreateLogStream", "logs:PutLogEvents"],
                    resources=[batch_log.log_group_arn],
                    conditions={
                        "ArnEquals": {
                            "aws:SourceArn": self.format_arn(
                                service="events", resource="rule", resource_name=states_rule_name
                            )
                        }
                    },
                )
            ],
        )
        states.add_target(LogGroupTarget(batch_log))
        states.node.add_dependency(logs_policy)
        logs.MetricFilter(
            self,
            "BatchJobStateCount",
            log_group=batch_log,
            metric_namespace=NAMESPACE,
            metric_name="BatchJobStateChanges",
            metric_value="1",
            filter_pattern=logs.FilterPattern.exists("$.detail.status"),
            # A metric filter cannot cut the name out of the ARN
            dimensions={"Status": "$.detail.status", "JobQueueArn": "$.detail.jobQueue"},
        )

        # ------------------------------------------------------------------
        # The collector Lambda
        # ------------------------------------------------------------------
        if collector:
            fn_log = logs.LogGroup(self, "CollectorLogs", encryption_key=key)
            fn = _lambda.Function(
                self,
                "Collector",
                description="Physical AI ops: running instances by Stage tag, Batch queue depth",
                runtime=_lambda.Runtime.PYTHON_3_13,
                handler="index.handler",
                code=_lambda.Code.from_inline(COLLECTOR_CODE),
                timeout=Duration.seconds(60),
                memory_size=128,
                log_group=fn_log,
                environment={"NAMESPACE": NAMESPACE, "PROJECTS": ",".join(project_tags)},
            )
            # No resource-level permissions for these
            fn.add_to_role_policy(
                iam.PolicyStatement(
                    actions=["ec2:DescribeInstances", "batch:DescribeJobQueues", "batch:ListJobs"], resources=["*"]
                )
            )
            fn.add_to_role_policy(
                iam.PolicyStatement(
                    actions=["cloudwatch:PutMetricData"],
                    resources=["*"],
                    conditions={"StringEquals": {"cloudwatch:namespace": NAMESPACE}},
                )
            )
            events.Rule(
                self,
                "CollectorSchedule",
                schedule=events.Schedule.rate(Duration.minutes(5)),
                description="Physical AI ops collector every 5 minutes",
            ).add_target(targets.LambdaFunction(fn, retry_attempts=0))

        # ------------------------------------------------------------------
        # Budgets and Cost Anomaly Detection (account-level)
        # ------------------------------------------------------------------
        if budget_usd:
            cost_filters = None
            if budget_scope == "project":
                # No cost until the Project cost-allocation tag is active in Billing (docs/cost-model.md)
                cost_filters = {"TagKeyValue": [f"user:Project${p}" for p in project_tags]}

            def note(kind: str, threshold: float) -> budgets.CfnBudget.NotificationWithSubscribersProperty:
                return budgets.CfnBudget.NotificationWithSubscribersProperty(
                    notification=budgets.CfnBudget.NotificationProperty(
                        notification_type=kind,
                        comparison_operator="GREATER_THAN",
                        threshold=threshold,
                        threshold_type="PERCENTAGE",
                    ),
                    subscribers=[
                        budgets.CfnBudget.SubscriberProperty(subscription_type="SNS", address=topic.topic_arn)
                    ],
                )

            budget = budgets.CfnBudget(
                self,
                "MonthlyBudget",
                budget=budgets.CfnBudget.BudgetDataProperty(
                    budget_name=BUDGET_NAME,
                    budget_type="COST",
                    time_unit="MONTHLY",
                    budget_limit=budgets.CfnBudget.SpendProperty(amount=budget_usd, unit="USD"),
                    cost_filters=cost_filters,
                ),
                notifications_with_subscribers=[note("ACTUAL", 80), note("ACTUAL", 100), note("FORECASTED", 100)],
            )
            budget.node.add_dependency(topic)  # Budgets checks the topic policy, so it must exist first

            if anomaly:
                # A services monitor: the only type that a member account can create. An account has at most one,
                # so an account that has one sets [ops] cost_anomaly = false.
                monitor = ce.CfnAnomalyMonitor(
                    self,
                    "ProjectAnomalyMonitor",
                    monitor_name="pai-auto-project",
                    monitor_type="DIMENSIONAL",
                    monitor_dimension="SERVICE",
                )
                sub = ce.CfnAnomalySubscription(
                    self,
                    "ProjectAnomalySubscription",
                    subscription_name="pai-auto-project",
                    frequency="IMMEDIATE",  # SNS takes IMMEDIATE only
                    monitor_arn_list=[monitor.attr_monitor_arn],
                    subscribers=[ce.CfnAnomalySubscription.SubscriberProperty(type="SNS", address=topic.topic_arn)],
                    threshold_expression=json.dumps(
                        {
                            "Dimensions": {
                                "Key": "ANOMALY_TOTAL_IMPACT_ABSOLUTE",
                                "MatchOptions": ["GREATER_THAN_OR_EQUAL"],
                                "Values": [f"{anomaly_threshold_usd:g}"],
                            }
                        }
                    ),
                )
                sub.node.add_dependency(topic)

        # ------------------------------------------------------------------
        # The cost-allocation tags (a Billing account setting; no CloudFormation type). In an organisation, deploy in
        # the management account: a member fails with AccessDenied. A key that no resource has yet comes back in
        # Errors and the deploy succeeds: up to 24 hours later, deploy with -c costTagsRun=<new value>. A stack delete
        # does not deactivate the tags: set them to Inactive in the Billing console.
        # ------------------------------------------------------------------
        if activate_cost_tags:
            from aws_cdk import custom_resources as cr

            from stacks import cost_tags

            call = cr.AwsSdkCall(
                service="CostExplorer",
                action="updateCostAllocationTagsStatus",
                region="us-east-1",
                parameters={
                    "CostAllocationTagsStatus": [{"TagKey": k, "Status": "Active"} for k in cost_tags.RUNTIME_KEYS]
                },
                physical_resource_id=cr.PhysicalResourceId.of(f"pai-auto-cost-allocation-tags-{cost_tags_run or '1'}"),
            )
            cr.AwsCustomResource(
                self,
                "CostAllocationTags",
                on_create=call,
                on_update=call,
                install_latest_aws_sdk=False,
                log_group=handler_log_group(self, key),
                policy=cr.AwsCustomResourcePolicy.from_statements(
                    [iam.PolicyStatement(actions=["ce:UpdateCostAllocationTagsStatus"], resources=["*"])]
                ),
            )

        # ------------------------------------------------------------------
        # The dashboard (no alarms)
        # ------------------------------------------------------------------
        board = cw.Dashboard(
            self, "Dashboard", dashboard_name=f"pai-auto-ops-{self.region}", default_interval=Duration.days(7)
        )
        five = Duration.minutes(5)
        hour = Duration.hours(1)
        day = Duration.days(1)

        def search(expr: str, stat: str, period: Duration, label: str = "", region: str | None = None):
            return cw.MathExpression(
                expression=f"SEARCH('{expr}', '{stat}', {int(period.to_seconds())})",
                label=label,
                period=period,
                search_region=region,
            )

        def graph(
            title: str,
            left: list,
            right: list | None = None,
            width: int = 12,
            stacked: bool = False,
            left_label: str | None = None,
        ):
            return cw.GraphWidget(
                title=title,
                left=left,
                right=right or [],
                width=width,
                height=6,
                stacked=stacked,
                left_y_axis=cw.YAxisProps(label=left_label, min=0, show_units=False),
            )

        board.add_widgets(
            cw.TextWidget(
                width=24,
                height=2,
                markdown=(
                    f"# Physical AI ops — {self.region}\n"
                    "GPU instances by `Stage` tag (set by `bin/run-gpu.sh` / `bin/desktop.sh`), Batch, NAT, storage and cost. "
                    "Batch failures go to SNS `pai-auto-ops-alerts`. Runbooks: `docs/runbooks/`. "
                    f"Tags: `{STAGE_TAG_DOC}`."
                ),
            )
        )

        # Row 1: GPU instances
        board.add_widgets(
            graph(
                "Running instances by Stage tag (Project-tagged)",
                [search(f'{{{NAMESPACE},Stage}} MetricName="RunningInstances"', "Maximum", five)],
                stacked=True,
                left_label="instances",
            ),
            graph(
                "Running instances: Spot vs on-demand",
                [search(f'{{{NAMESPACE},Market}} MetricName="RunningInstances"', "Maximum", five)],
                stacked=True,
                left_label="instances",
                width=6,
            ),
            graph(
                "GPU vCPUs in use (G / P, account-wide; compare with quotas)",
                [
                    search(
                        '{AWS/Usage,Class,Resource,Service,Type} Service="EC2" Resource="vCPU" Type="Resource" '
                        '(Class="G/OnDemand" OR Class="G/Spot" OR Class="P/OnDemand" OR Class="P/Spot")',
                        "Maximum",
                        five,
                    )
                ],
                left_label="vCPU",
                width=6,
            ),
        )

        # Row 2: Batch
        board.add_widgets(
            graph(
                "Batch queue depth (SUBMITTED+PENDING+RUNNABLE)",
                [search(f'{{{NAMESPACE},JobQueue}} MetricName="QueueDepth"', "Maximum", five)],
                left_label="jobs",
                width=8,
            ),
            graph(
                "Batch active jobs by status",
                [search(f'{{{NAMESPACE},JobQueue,Status}} MetricName="Jobs"', "Maximum", five)],
                stacked=True,
                left_label="jobs",
                width=8,
            ),
            graph(
                "Batch job state changes (FAILED / SUCCEEDED / …)",
                [search(f'{{{NAMESPACE},JobQueueArn,Status}} MetricName="BatchJobStateChanges"', "Sum", hour)],
                left_label="events / h",
                width=8,
            ),
        )

        # Row 3: NAT, billed per GB. Downloads are BytesInFromDestination.
        board.add_widgets(
            graph(
                "NAT gateway bytes per hour (downloads = in from destination)",
                [
                    search(
                        '{AWS/NATGateway,NatGatewayId} MetricName="BytesInFromDestination"',
                        "Sum",
                        hour,
                        "in from destination",
                    ),
                    search(
                        '{AWS/NATGateway,NatGatewayId} MetricName="BytesOutToDestination"',
                        "Sum",
                        hour,
                        "out to destination",
                    ),
                ],
                left_label="bytes",
            ),
            graph(
                "NAT errors / drops",
                [
                    search('{AWS/NATGateway,NatGatewayId} MetricName="ErrorPortAllocation"', "Sum", five),
                    search('{AWS/NATGateway,NatGatewayId} MetricName="PacketsDropCount"', "Sum", five),
                ],
                left_label="count",
            ),
        )

        # Row 4: storage (the S3 size metrics come once a day)
        bucket_terms = " OR ".join(f"BucketName={t}" for t in BUCKET_TOKENS)
        board.add_widgets(
            graph(
                "S3 bucket size (data lake, artifacts bucket, access logs)",
                [
                    search(
                        f'{{AWS/S3,BucketName,StorageType}} MetricName="BucketSizeBytes" ({bucket_terms})',
                        "Average",
                        day,
                    )
                ],
                left_label="bytes",
                width=8,
            ),
            graph(
                "S3 Files: storage (cache/ and runs/)",
                [search('{AWS/S3/Files,FileSystemId} MetricName="StorageBytes"', "Average", hour)],
                left_label="bytes",
                width=8,
            ),
            graph(
                "S3 Files: data read / write, import failures",
                [
                    search('{AWS/S3/Files,FileSystemId} MetricName="DataReadBytes"', "Sum", hour, "read"),
                    search('{AWS/S3/Files,FileSystemId} MetricName="DataWriteBytes"', "Sum", hour, "write"),
                ],
                right=[
                    search('{AWS/S3/Files,FileSystemId} MetricName="ImportFailures"', "Sum", hour, "import failures")
                ],
                left_label="bytes",
                width=8,
            ),
        )

        # Row 4b: Step Functions. Their alarms live in PhysicalAiAutoOrchestration.
        board.add_widgets(
            graph(
                "Step Functions executions started / succeeded (pai-auto-*)",
                [
                    search(
                        '{AWS/States,StateMachineArn} MetricName="ExecutionsStarted" pai-auto-', "Sum", hour, "started"
                    ),
                    search(
                        '{AWS/States,StateMachineArn} MetricName="ExecutionsSucceeded" pai-auto-',
                        "Sum",
                        hour,
                        "succeeded",
                    ),
                ],
                left_label="executions / h",
            ),
            graph(
                "Step Functions executions failed / timed out / aborted (alarmed)",
                [
                    search('{AWS/States,StateMachineArn} MetricName="ExecutionsFailed" pai-auto-', "Sum", hour),
                    search('{AWS/States,StateMachineArn} MetricName="ExecutionsTimedOut" pai-auto-', "Sum", hour),
                    search('{AWS/States,StateMachineArn} MetricName="ExecutionsAborted" pai-auto-', "Sum", hour),
                ],
                left_label="executions / h",
            ),
        )

        # Row 5: ECR and cost. EstimatedCharges exists only in us-east-1, with "Receive Billing Alerts" on
        board.add_widgets(
            graph(
                "ECR pulls (alpasim-base / buildcache)",
                [search('{AWS/ECR,RepositoryName} MetricName="RepositoryPullCount"', "Sum", hour)],
                left_label="pulls",
                width=8,
            ),
            graph(
                "Estimated charges, month to date (account, USD)",
                [
                    cw.Metric(
                        namespace="AWS/Billing",
                        metric_name="EstimatedCharges",
                        dimensions_map={"Currency": "USD"},
                        statistic="Maximum",
                        period=Duration.hours(6),
                        region="us-east-1",
                        label="total",
                    )
                ],
                left_label="USD",
                width=8,
            ),
            cw.TextWidget(
                width=8,
                height=6,
                markdown=(
                    "### Budgets and cost\n"
                    f"- Budget `{BUDGET_NAME}`: "
                    + (
                        f"**{budget_usd:g} USD/month** ({budget_scope}), alerts at 80 % / "
                        "100 % actual and 100 % forecast"
                        if budget_usd
                        else "not created here (set `[ops] budget_usd = <USD>` in `pai.toml`, then deploy)"
                    )
                    + "\n"
                    "- Cost Explorer → group by tag `Stage` / `Component` / `RunId` (activate the tags first)\n"
                    "- Cost model: `docs/cost-model.md`"
                ),
            ),
        )

        CfnOutput(self, "AlertsTopicArn", value=topic.topic_arn)
        CfnOutput(self, "DashboardName", value=board.dashboard_name)
        ssm_contract.publish_all(
            self,
            "ops",
            {
                "alerts-topic-arn": topic.topic_arn,
                "alerts-key-arn": key.key_arn,  # IAM publishers of the encrypted topic need it
                "dashboard-name": board.dashboard_name,
            },
        )
