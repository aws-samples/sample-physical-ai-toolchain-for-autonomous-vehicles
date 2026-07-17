"""Unit tests for SSMRegistry."""

import pytest
import aws_cdk as cdk
from aws_cdk.assertions import Template

from idp_constructs import SSMRegistry


def _stack() -> cdk.Stack:
    return cdk.Stack(cdk.App(), "TestStack")


class TestPublish:
    def test_publish_creates_ssm_parameter(self) -> None:
        stack = _stack()
        SSMRegistry.publish(stack, "/idp/test/param", "test-value")
        template = Template.from_stack(stack)
        template.has_resource_properties("AWS::SSM::Parameter", {
            "Name": "/idp/test/param",
            "Value": "test-value",
        })

    def test_publish_sets_description(self) -> None:
        stack = _stack()
        SSMRegistry.publish(stack, "/idp/test/param", "v", description="My desc")
        template = Template.from_stack(stack)
        template.has_resource_properties("AWS::SSM::Parameter", {
            "Description": "My desc",
        })

    def test_publish_default_description(self) -> None:
        stack = _stack()
        SSMRegistry.publish(stack, "/idp/test/param", "v")
        template = Template.from_stack(stack)
        template.has_resource_properties("AWS::SSM::Parameter", {
            "Description": "IDP: /idp/test/param",
        })

    def test_publish_rejects_invalid_prefix(self) -> None:
        stack = _stack()
        with pytest.raises(ValueError, match="/idp"):
            SSMRegistry.publish(stack, "/other/bad", "v")

    def test_publish_construct_id_format(self) -> None:
        stack = _stack()
        param = SSMRegistry.publish(stack, "/idp/test/param", "v")
        assert param.node.id == "SSM-idp-test-param"


class TestGet:
    def test_get_returns_string(self) -> None:
        stack = _stack()
        result = SSMRegistry.get(stack, "/idp/test/param")
        assert isinstance(result, str)

    def test_get_rejects_invalid_prefix(self) -> None:
        stack = _stack()
        with pytest.raises(ValueError, match="/idp"):
            SSMRegistry.get(stack, "/other/bad")

    def test_get_uses_deploy_time_resolution(self) -> None:
        stack = _stack()
        SSMRegistry.get(stack, "/idp/test/param")
        template = Template.from_stack(stack)
        # value_for_string_parameter emits a CFN Parameter of type
        # AWS::SSM::Parameter::Value<String> with Default = the SSM path.
        template.has_parameter("*", {
            "Type": "AWS::SSM::Parameter::Value<String>",
            "Default": "/idp/test/param",
        })


class TestLookup:
    def test_lookup_returns_string(self) -> None:
        app = cdk.App()
        stack = cdk.Stack(
            app, "EnvStack",
            env=cdk.Environment(account="123456789012", region="us-east-2"),
        )
        result = SSMRegistry.lookup(stack, "/idp/test/param")
        assert isinstance(result, str)

    def test_lookup_rejects_invalid_prefix(self) -> None:
        stack = _stack()
        with pytest.raises(ValueError, match="/idp"):
            SSMRegistry.lookup(stack, "/other/bad")


class TestSecurePath:
    def test_secure_path_returns_path(self) -> None:
        assert SSMRegistry.secure_path("/idp/credentials/x") == "/idp/credentials/x"

    def test_secure_path_rejects_non_credentials(self) -> None:
        with pytest.raises(ValueError, match="/idp/credentials"):
            SSMRegistry.secure_path("/idp/shared/x")
