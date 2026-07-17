"""Unit tests for IdpDashboard construct."""
import json

import aws_cdk as cdk
import aws_cdk.aws_autoscaling as autoscaling
import aws_cdk.aws_ec2 as ec2
import aws_cdk.aws_ecs as ecs
import aws_cdk.aws_lambda as _lambda
import aws_cdk.aws_s3 as s3
import aws_cdk.aws_stepfunctions as sfn
from aws_cdk.assertions import Template

from idp_constructs import IdpDashboard


def _body_literal(template: Template) -> object:
    """Return the raw ``DashboardBody`` (Fn::Join object) for substring scans."""
    dashboards = template.find_resources("AWS::CloudWatch::Dashboard")
    return list(dashboards.values())[0]["Properties"]["DashboardBody"]


def _build() -> tuple[cdk.Stack, IdpDashboard, Template]:
    """Build a fresh stack + populated dashboard for widget-count assertions."""
    app = cdk.App()
    stack = cdk.Stack(app, "TestStack", env=cdk.Environment(
        account="123456789012", region="us-east-2",
    ))
    vpc = ec2.Vpc(stack, "VPC")
    dash = IdpDashboard(stack, "D", dashboard_name="idp-test")

    # One of each helper — tests that each helper emits exactly one widget.
    dash.add_text_widget("# header")
    dash.add_lambda_widget(_lambda.Function(
        stack, "Fn", runtime=_lambda.Runtime.PYTHON_3_11,
        handler="h.handler",
        code=_lambda.Code.from_inline("def handler(e,c): return 0"),
    ))
    dash.add_step_function_widget(sfn.StateMachine.from_state_machine_arn(
        stack, "Sm", "arn:aws:states:us-east-2:123456789012:stateMachine:test",
    ))
    dash.add_ecs_service_widget(ecs.Cluster(stack, "C", vpc=vpc))
    dash.add_s3_bucket_widget(s3.Bucket(stack, "B"))
    dash.add_asg_widget(autoscaling.AutoScalingGroup(
        stack, "Asg", vpc=vpc,
        instance_type=ec2.InstanceType("t3.micro"),
        machine_image=ec2.MachineImage.latest_amazon_linux2(),
    ))
    return stack, dash, Template.from_stack(stack)


class TestIdpDashboard:
    def test_creates_one_dashboard_resource(self) -> None:
        _, _, template = _build()
        template.resource_count_is("AWS::CloudWatch::Dashboard", 1)

    def test_emits_six_widgets(self) -> None:
        """One widget per helper call (6 calls total)."""
        _, _, template = _build()
        dashboards = template.find_resources("AWS::CloudWatch::Dashboard")
        assert len(dashboards) == 1
        body_token = list(dashboards.values())[0]["Properties"]["DashboardBody"]
        # Body is a CDK token (Fn::Join) because metric dimensions reference
        # other resources; count widgets from the joined literal fragments
        # (the rendered DashboardBody uses escaped ``\"type\":`` segments).
        literal = json.dumps(body_token)
        assert literal.count('\\"type\\"') == 6

    def test_lambda_widget_references_aws_lambda_namespace(self) -> None:
        _, _, template = _build()
        literal = json.dumps(_body_literal(template))
        assert "AWS/Lambda" in literal

    def test_step_function_widget_references_aws_states_namespace(self) -> None:
        _, _, template = _build()
        literal = json.dumps(_body_literal(template))
        assert "AWS/States" in literal

    def test_s3_widget_references_aws_s3_namespace(self) -> None:
        _, _, template = _build()
        literal = json.dumps(_body_literal(template))
        assert "AWS/S3" in literal

    def test_asg_widget_references_aws_autoscaling_namespace(self) -> None:
        _, _, template = _build()
        literal = json.dumps(_body_literal(template))
        assert "AWS/AutoScaling" in literal

    def test_dashboard_attribute_exposed(self) -> None:
        import aws_cdk.aws_cloudwatch as cloudwatch
        _, dash, _ = _build()
        assert isinstance(dash.dashboard, cloudwatch.Dashboard)
