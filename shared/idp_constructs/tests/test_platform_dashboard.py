"""Unit tests for IdpPlatformDashboard construct."""
import json

import aws_cdk as cdk
from aws_cdk.assertions import Template

from idp_constructs import IdpPlatformDashboard


def _build() -> Template:
    app = cdk.App()
    stack = cdk.Stack(app, "PlatformDashTest", env=cdk.Environment(
        account="123456789012", region="us-east-2",
    ))
    IdpPlatformDashboard(stack, "Platform")
    return Template.from_stack(stack)


class TestIdpPlatformDashboard:
    def test_creates_single_dashboard(self) -> None:
        template = _build()
        template.resource_count_is("AWS::CloudWatch::Dashboard", 1)

    def test_emits_expected_widget_count(self) -> None:
        """6 module rows × (1 text + 1 sfn-or-asg + 1 bucket) = 18 widgets."""
        template = _build()
        dashboards = template.find_resources("AWS::CloudWatch::Dashboard")
        body_token = list(dashboards.values())[0]["Properties"]["DashboardBody"]
        literal = json.dumps(body_token)
        assert literal.count('\\"type\\"') == 18
