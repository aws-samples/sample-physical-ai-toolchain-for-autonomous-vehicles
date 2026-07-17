"""Encryption + network hardening assertions for FiftyOne WorkstationStack.

These are offline synth-based CFN template assertions (no AWS creds, no mocks),
reusing the shared ``workstation_template`` fixture from conftest.py.

Covers the EC2/network hardening gap closed in Task 7:
- IMDSv2 required on the LaunchTemplate            (R4.4)
- Root EBS volume encrypted at rest                (R3.3)
- No security-group ingress from 0.0.0.0/0         (R4.1)
- No literal gateway IP in synthesized template    (R1.8)

Assertion style mirrors modules/nurec/cdk/tests/test_pipeline_stack.py
(uses aws_cdk.assertions.Match + template.has_resource / find_resources).
"""
import json

from aws_cdk.assertions import Match, Template


def test_imdsv2_required(workstation_template: Template):
    """LaunchTemplate enforces IMDSv2 (MetadataOptions.HttpTokens == required). R4.4."""
    workstation_template.has_resource("AWS::EC2::LaunchTemplate", {
        "Properties": {
            "LaunchTemplateData": Match.object_like({
                "MetadataOptions": Match.object_like({
                    "HttpTokens": "required",
                }),
            }),
        },
    })


def test_root_ebs_volume_encrypted(workstation_template: Template):
    """Root EBS volume in BlockDeviceMappings is encrypted at rest. R3.3."""
    workstation_template.has_resource("AWS::EC2::LaunchTemplate", {
        "Properties": {
            "LaunchTemplateData": Match.object_like({
                "BlockDeviceMappings": Match.array_with([
                    Match.object_like({
                        "Ebs": Match.object_like({
                            "Encrypted": True,
                        }),
                    }),
                ]),
            }),
        },
    })


def test_no_open_ingress_from_anywhere(workstation_template: Template):
    """No SecurityGroup ingress rule (inline or standalone) allows 0.0.0.0/0. R4.1."""
    template_dict = workstation_template.to_json()
    resources = template_dict.get("Resources", {})

    # Inline SecurityGroupIngress on AWS::EC2::SecurityGroup resources
    for logical_id, res in resources.items():
        if res.get("Type") == "AWS::EC2::SecurityGroup":
            for rule in res.get("Properties", {}).get("SecurityGroupIngress", []):
                assert rule.get("CidrIp") != "0.0.0.0/0", (
                    f"{logical_id} has an open 0.0.0.0/0 ingress rule: {rule}"
                )

    # Standalone AWS::EC2::SecurityGroupIngress resources
    for logical_id, res in resources.items():
        if res.get("Type") == "AWS::EC2::SecurityGroupIngress":
            cidr = res.get("Properties", {}).get("CidrIp")
            assert cidr != "0.0.0.0/0", (
                f"{logical_id} is an open 0.0.0.0/0 ingress resource"
            )


def test_no_literal_gateway_ip_in_template(workstation_template: Template):
    """The synthesized template must not embed the old hardcoded gateway IP. R1.8."""
    # The maintainer's former hardcoded gateway IP must never reappear in synth
    # output. Sourced from the IDP_SCRUB_GATEWAY_IP env var so the real value is
    # not committed to this public repo; skipped when unset.
    import os as _os
    import pytest as _pytest
    forbidden_gateway_ip = _os.environ.get("IDP_SCRUB_GATEWAY_IP")
    if not forbidden_gateway_ip:
        _pytest.skip("set IDP_SCRUB_GATEWAY_IP to run the literal-IP guard")
    template_json = json.dumps(workstation_template.to_json())
    assert forbidden_gateway_ip not in template_json, (
        "Synthesized template contains the forbidden literal gateway IP"
    )
