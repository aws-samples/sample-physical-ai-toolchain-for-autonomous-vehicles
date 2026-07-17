"""Unit tests for Tags construct."""

import aws_cdk as cdk
import aws_cdk.aws_s3 as s3
from aws_cdk.assertions import Template, Match

from idp_constructs import Tags


def _make_stack_with_tags(**kwargs: str) -> Template:
    """Helper: create a stack, apply tags, add a taggable resource, return Template."""
    app = cdk.App()
    stack = cdk.Stack(app, "TestStack")
    Tags.apply(stack, **kwargs)
    # S3 bucket is a simple taggable resource for assertion
    s3.Bucket(stack, "Bucket")
    return Template.from_stack(stack)


class TestTagsApply:
    def test_apply_adds_module_tag(self) -> None:
        template = _make_stack_with_tags(module="nurec", stage="6b", environment="production")
        template.has_resource_properties("AWS::S3::Bucket", {
            "Tags": Match.array_with([{"Key": "idp:module", "Value": "nurec"}]),
        })

    def test_apply_adds_stage_tag(self) -> None:
        template = _make_stack_with_tags(module="nurec", stage="6b", environment="production")
        template.has_resource_properties("AWS::S3::Bucket", {
            "Tags": Match.array_with([{"Key": "idp:stage", "Value": "6b"}]),
        })

    def test_apply_adds_environment_tag(self) -> None:
        template = _make_stack_with_tags(module="nurec", stage="6b", environment="production")
        template.has_resource_properties("AWS::S3::Bucket", {
            "Tags": Match.array_with([{"Key": "idp:environment", "Value": "production"}]),
        })

    def test_apply_tags_propagate_to_children(self) -> None:
        """Tags applied to a stack propagate to child constructs."""
        app = cdk.App()
        stack = cdk.Stack(app, "ParentStack")
        Tags.apply(stack, module="transfer", stage="1b", environment="dev")
        # Child bucket should inherit tags from the stack scope
        s3.Bucket(stack, "ChildBucket")
        template = Template.from_stack(stack)
        template.has_resource_properties("AWS::S3::Bucket", {
            "Tags": [{"Key": "idp:environment", "Value": "dev"},
                      {"Key": "idp:module", "Value": "transfer"},
                      {"Key": "idp:stage", "Value": "1b"}],
        })
