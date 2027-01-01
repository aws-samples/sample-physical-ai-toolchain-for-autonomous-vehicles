"""Every log group of the app: its retention, its owner, and the groups of the CDK handler Lambdas and Batch jobs.
Without a group of their stack, Lambda writes to /aws/lambda/<function> and Batch to /aws/batch/job: these groups
never expire, and no stack deletes them.
"""

from __future__ import annotations

import jsii
from aws_cdk import (
    ArnFormat,
    AspectPriority,
    Aspects,
    CfnResource,
    IAspect,
    IStableNumberProducer,
    Lazy,
    RemovalPolicy,
    Stack,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_kms as kms,
    aws_lambda as lambda_,
    aws_logs as logs,
    custom_resources as cr,
)
from constructs import Construct, IConstruct

# Days; -c logRetentionDays and -c auditLogRetentionDays override them (app.py)
DEFAULT_RETENTION_DAYS = 30
SECURITY_RETENTION_DAYS = 90
# The values that CloudWatch Logs accepts
ALLOWED_RETENTION_DAYS = (
    1,
    3,
    5,
    7,
    14,
    30,
    60,
    90,
    120,
    150,
    180,
    365,
    400,
    545,
    731,
    1096,
    1827,
    2192,
    2557,
    2922,
    3288,
    3653,
)

# Fixed names: the desktop's IAM grants the ingest group by its name
JOB_LOG_GROUPS = {"gpu": "/pai-auto/batch/gpu", "ingest": "/pai-auto/batch/ingest", "search": "/pai-auto/batch/search"}
# Where a job definition without a log configuration logs
BATCH_DEFAULT_LOG_GROUP = "/aws/batch/job"


class SecurityLogGroup(logs.LogGroup):
    """A log group of the security class (-c auditLogRetentionDays)."""


def handler_log_group(scope: Construct, key: kms.IKey | None = None) -> logs.LogGroup:
    """The DeployLogs group of the stack's CDK handler Lambdas, made by the first call. `key` (first call only):
    the stack's KMS key, if its policy allows the logs service."""
    stack = Stack.of(scope)
    return stack.node.try_find_child("DeployLogs") or logs.LogGroup(stack, "DeployLogs", encryption_key=key)


@jsii.implements(IStableNumberProducer)
class _Days:
    def __init__(self, group: ServiceLogGroup) -> None:
        self.group = group

    def produce(self) -> int:
        if self.group.days is None:
            raise ValueError(f"{self.group.node.path}: no retention (app.py calls log_groups.apply)")
        return self.group.days


class ServiceLogGroup(Construct):
    """The log group that a service makes for a resource of this stack (AgentCore runtime, HyperPod cluster). It
    writes there during the create, so an AWS::Logs::LogGroup would fail ("already exists"); two custom resources
    own it. A group that existed is taken over (a delete or rollback deletes it); names hold this app's resource IDs,
    so only its logs can be lost."""

    def __init__(self, scope: Construct, cid: str, *, log_group_name: str) -> None:
        super().__init__(scope, cid)
        self.days: int | None = None
        arn = Stack.of(self).format_arn(
            service="logs", resource="log-group", resource_name=log_group_name, arn_format=ArnFormat.COLON_RESOURCE_NAME
        )
        name = {"logGroupName": log_group_name}

        def policy(*actions: str) -> cr.AwsCustomResourcePolicy:
            # Both ARN forms that IAM matches (with and without :*)
            return cr.AwsCustomResourcePolicy.from_statements(
                [iam.PolicyStatement(actions=[f"logs:{a}" for a in actions], resources=[arn, f"{arn}:*"])]
            )

        # The physical ID is the name, so a new name deletes the old group
        create = cr.AwsSdkCall(
            service="CloudWatchLogs",
            action="createLogGroup",
            parameters=name,
            physical_resource_id=cr.PhysicalResourceId.of(log_group_name),
            ignore_error_codes_matching="ResourceAlreadyExistsException",
        )
        group = cr.AwsCustomResource(
            self,
            "Group",
            on_create=create,
            on_update=create,
            on_delete=cr.AwsSdkCall(
                service="CloudWatchLogs",
                action="deleteLogGroup",
                parameters=name,
                ignore_error_codes_matching="ResourceNotFoundException",
            ),
            policy=policy("CreateLogGroup", "DeleteLogGroup"),
            install_latest_aws_sdk=False,
            log_group=handler_log_group(self),
        )
        retention = cr.AwsSdkCall(
            service="CloudWatchLogs",
            action="putRetentionPolicy",
            parameters={**name, "retentionInDays": Lazy.number(_Days(self))},
            physical_resource_id=cr.PhysicalResourceId.of(log_group_name),
        )
        cr.AwsCustomResource(
            self,
            "Retention",
            on_create=retention,
            on_update=retention,
            policy=policy("PutRetentionPolicy"),
            install_latest_aws_sdk=False,
            log_group=handler_log_group(self),
        ).node.add_dependency(group)


def job_log_group(scope: Construct, kind: str) -> logs.LogGroup:
    """The awslogs group of every Batch job definition of a stack (one stream prefix each). Readers take it from
    the job's log configuration."""
    return logs.LogGroup(scope, "BatchJobLogs", log_group_name=JOB_LOG_GROUPS[kind])


def log_class(group: logs.CfnLogGroup) -> str:
    """ "security" for a SecurityLogGroup and a VPC flow log group, else "default"."""
    l2 = group.node.scope
    if isinstance(l2, SecurityLogGroup) or isinstance(l2.node.scope, ec2.FlowLog):
        return "security"
    return "default"


def names_a_log_group(fn: CfnResource) -> bool:
    """True if a Lambda function names its log group. aws-cdk-lib handlers that are plain CfnResources have no log
    setting."""
    if isinstance(fn, lambda_.CfnFunction):
        config = Stack.of(fn).resolve(fn.logging_config) or {}
        return bool(config.get("logGroup"))
    return False


@jsii.implements(IAspect)
class _Retention:
    def __init__(self, days: dict[str, int]) -> None:
        self.days = days

    def visit(self, node: IConstruct) -> None:
        if isinstance(node, Stack):
            # A stack comes before its children, so a DeployLogs made here gets the retention and tags too
            fns = [
                c
                for c in node.node.find_all()
                if isinstance(c, CfnResource)
                and Stack.of(c) is node
                and c.cfn_resource_type == "AWS::Lambda::Function"
                and not names_a_log_group(c)
            ]
            for fn in fns:
                fn.add_property_override("LoggingConfig.LogGroup", handler_log_group(node).log_group_name)
        elif isinstance(node, logs.CfnLogGroup):
            node.retention_in_days = self.days[log_class(node)]
            node.apply_removal_policy(RemovalPolicy.DESTROY)
        elif isinstance(node, ServiceLogGroup):
            node.days = self.days["default"]


def apply(app: Construct, days: dict[str, int]) -> None:
    """Give every log group the retention of its class and DESTROY, and each Lambda that names no group DeployLogs.
    app.py checks `days` (ALLOWED_RETENTION_DAYS)."""
    Aspects.of(app).add(_Retention(days), priority=AspectPriority.MUTATING)
