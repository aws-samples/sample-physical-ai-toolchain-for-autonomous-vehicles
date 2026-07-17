"""Unit tests for AossStack."""
import json

from aws_cdk.assertions import Match, Template

from curate_stacks.aoss_stack import AossStack


def _make_template(app, env) -> Template:
    stack = AossStack(app, "TestAoss", env=env)
    return Template.from_stack(stack)


def test_aoss_collection_exists(app, env):
    """AOSS collection exists with VECTORSEARCH type."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::OpenSearchServerless::Collection", {
        "Name": "av-search-v2",
        "Type": "VECTORSEARCH",
    })


def test_encryption_policy_exists(app, env):
    """Encryption policy exists for the collection."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::OpenSearchServerless::SecurityPolicy", {
        "Type": "encryption",
    })


def test_network_policy_exists(app, env):
    """Network policy exists for the collection."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::OpenSearchServerless::SecurityPolicy", {
        "Type": "network",
    })


def test_ssm_params_published(app, env):
    """7 SSM StringParameters created under /idp/curate/*."""
    template = _make_template(app, env)
    for path in [
        "/idp/curate/aoss-endpoint",
        "/idp/curate/aoss-collection-arn",
        "/idp/curate/aoss-index-visual",
        "/idp/curate/aoss-index-metadata",
        "/idp/curate/aoss-index-ncore",
        "/idp/curate/output-bucket",
        "/idp/curate/source-bucket",
    ]:
        template.has_resource_properties("AWS::SSM::Parameter", {
            "Name": path,
        })


def test_s3_buckets_with_retain(app, env):
    """2 S3 buckets with RETAIN removal policy."""
    template = _make_template(app, env)
    buckets = template.find_resources("AWS::S3::Bucket")
    retain_count = sum(
        1 for b in buckets.values()
        if b.get("DeletionPolicy") == "Retain"
    )
    assert retain_count >= 2, f"Expected >=2 RETAIN buckets, got {retain_count}"


def test_tags_applied(app, env):
    """Tags.apply() called with module='curate'."""
    template = _make_template(app, env)
    template.has_resource("AWS::OpenSearchServerless::Collection", {
        "Properties": {"Tags": Match.array_with([
            {"Key": "idp:module", "Value": "curate"},
        ])},
    })


def test_no_cohere_in_template(app, env):
    """R6 regression guard: no Cohere references in synthesized template."""
    template = _make_template(app, env)
    template_json = json.dumps(template.to_json()).lower()
    assert "cohere" not in template_json, "Found Cohere reference in AOSS template"
