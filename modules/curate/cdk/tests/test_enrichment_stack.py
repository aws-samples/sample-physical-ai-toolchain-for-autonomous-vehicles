"""Unit tests for EnrichmentStack."""
import json

from aws_cdk.assertions import Match, Template

from curate_stacks.enrichment_stack import EnrichmentStack


def _make_template(app, env) -> Template:
    stack = EnrichmentStack(app, "TestEnrichment", env=env)
    return Template.from_stack(stack)


def test_six_lambda_functions_exist(app, env):
    """6 Lambda functions exist (3 tag + 3 source)."""
    template = _make_template(app, env)
    lambdas = template.find_resources("AWS::Lambda::Function")
    # Filter out framework Lambdas (BucketDeployment, etc.)
    curate_lambdas = [
        lid for lid, l in lambdas.items()
        if "idp-curate-" in l.get("Properties", {}).get("FunctionName", "")
    ]
    assert len(curate_lambdas) == 6, f"Expected 6 curate Lambda functions, got {len(curate_lambdas)}: {curate_lambdas}"


def test_tag_extraction_sfn_exists(app, env):
    """Tag extraction Step Functions state machine exists."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::StepFunctions::StateMachine", {
        "StateMachineName": "idp-curate-tag-extraction",
    })


def test_source_enrichment_sfn_exists(app, env):
    """Source enrichment Step Functions state machine exists."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::StepFunctions::StateMachine", {
        "StateMachineName": "idp-curate-source-enrichment",
    })


def test_lambda_layer_exists(app, env):
    """Lambda layer for opensearch-py + requests-aws4auth exists."""
    template = _make_template(app, env)
    layers = template.find_resources("AWS::Lambda::LayerVersion")
    assert len(layers) >= 1, f"Expected >=1 Lambda layer, got {len(layers)}"


def test_bedrock_iam_policy_present(app, env):
    """Bedrock InvokeModel IAM policy present for Claude/Nova."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::IAM::Policy", {
        "PolicyDocument": {
            "Statement": Match.array_with([
                Match.object_like({
                    "Action": "bedrock:InvokeModel",
                    "Effect": "Allow",
                }),
            ]),
        },
    })


def test_no_cohere_in_iam_policies(app, env):
    """R6 regression guard: no Cohere in IAM policies."""
    template = _make_template(app, env)
    template_json = json.dumps(template.to_json()).lower()
    assert "cohere" not in template_json, "Found Cohere reference in enrichment template"


def test_ssm_params_for_sfn_arns(app, env):
    """SSM params for SFN ARNs published."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::SSM::Parameter", {
        "Name": "/idp/curate/tag-extraction-sfn-arn",
    })
    template.has_resource_properties("AWS::SSM::Parameter", {
        "Name": "/idp/curate/source-enrichment-sfn-arn",
    })


def test_ssm_enrichment_bucket(app, env):
    """SSM param for enrichment bucket name published."""
    template = _make_template(app, env)
    template.has_resource_properties("AWS::SSM::Parameter", {
        "Name": "/idp/curate/enrichment-bucket",
    })


def test_tags_applied(app, env):
    """Tags.apply() called with module='curate'."""
    template = _make_template(app, env)
    template.has_resource("AWS::S3::Bucket", {
        "Properties": {"Tags": Match.array_with([
            {"Key": "idp:module", "Value": "curate"},
        ])},
    })
