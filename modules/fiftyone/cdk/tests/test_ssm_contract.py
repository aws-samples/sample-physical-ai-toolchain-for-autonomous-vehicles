"""SSM contract tests — verify published and consumed parameters."""
import json

from aws_cdk.assertions import Match, Template


def test_publishes_input_bucket(workstation_template: Template):
    """WorkstationStack publishes /idp/fiftyone/input-bucket."""
    workstation_template.has_resource_properties("AWS::SSM::Parameter", {
        "Name": "/idp/fiftyone/input-bucket",
        "Type": "String",
    })


def test_publishes_output_bucket(workstation_template: Template):
    """WorkstationStack publishes /idp/fiftyone/output-bucket."""
    workstation_template.has_resource_properties("AWS::SSM::Parameter", {
        "Name": "/idp/fiftyone/output-bucket",
        "Type": "String",
    })


def test_publishes_annotation_sfn_arn(annotation_template: Template):
    """AnnotationStack publishes /idp/fiftyone/annotation-sfn-arn."""
    annotation_template.has_resource_properties("AWS::SSM::Parameter", {
        "Name": "/idp/fiftyone/annotation-sfn-arn",
        "Type": "String",
    })


def test_consumes_downstream_ssm_params(workstation_template: Template):
    """WorkstationStack references downstream SSM params via deploy-time tokens.

    Verifies that the template contains {{resolve:ssm:...}} references for
    the 3 consumed SSM paths from ncore and curate modules.
    """
    template_json = json.dumps(workstation_template.to_json())
    for path in [
        "/idp/ncore/output-bucket",
        "/idp/curate/output-bucket",
        "/idp/curate/aoss-collection-arn",
    ]:
        assert path in template_json, f"Expected SSM reference to {path} in template"
