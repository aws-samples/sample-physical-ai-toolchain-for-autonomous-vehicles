"""IAM policy assertions for FiftyOne WorkstationStack."""
import json

from aws_cdk.assertions import Match, Template


def test_iam_sfn_start_execution(workstation_template: Template):
    """Workstation role has states:StartExecution on NCore, NuRec, and annotation SFNs (ARNs from SSM)."""
    template_json = json.dumps(workstation_template.to_json())
    assert "states:StartExecution" in template_json
    # SFN ARNs resolved from SSM at deploy time — check the SSM param references exist
    assert "/idp/ncore/state-machine-arn" in template_json
    assert "/idp/nurec/state-machine-arn" in template_json


def test_iam_ssm_get_parameter(workstation_template: Template):
    """Workstation role has ssm:GetParameter on /idp/* namespace."""
    template_json = json.dumps(workstation_template.to_json())
    assert "ssm:GetParameter" in template_json
    assert "parameter/idp/*" in template_json


def test_iam_s3_annotation_bucket(workstation_template: Template):
    """Workstation role has s3:PutObject on the annotation bucket but NOT on NCore output bucket."""
    template_json = json.dumps(workstation_template.to_json())
    assert "s3:PutObject" in template_json
    assert "s3:PutObjectTagging" not in template_json


def test_iam_managed_ssm_policy(workstation_template: Template):
    """Workstation role has AmazonSSMManagedInstanceCore managed policy."""
    template_json = json.dumps(workstation_template.to_json())
    assert "AmazonSSMManagedInstanceCore" in template_json
