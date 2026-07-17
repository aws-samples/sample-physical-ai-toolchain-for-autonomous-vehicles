"""Unit tests for SimulationStack (Phase 7b Step 5).

Synth-based CFN template assertions — no real AWS calls, no mocks.
"""
import json

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Match, Template

from alpasim_stacks.simulation_stack import SimulationStack


_TEST_ALLOWED_IP = "203.0.113.42/32"
_TEST_KEY_PAIR = "test-key-pair"
_FULL_CTX = {
    "alpasim:instance_type": "g6e.12xlarge",
    "alpasim:ami_ssm_param": (
        "/aws/service/deeplearning/ami/x86_64/"
        "oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id"
    ),
    "alpasim:gateway_ip": "203.0.113.1/32",
    "alpasim:disk_size_gb": 500,
    "alpasim:allowed_ip": _TEST_ALLOWED_IP,
    "alpasim:key_pair_name": _TEST_KEY_PAIR,
    "alpasim:fallback_usdz_bucket": "test-nurec-output-bucket",
    "alpasim:cosmos_curate_bucket": "test-curate-output-bucket",
}


def _make_template(ctx_overrides: dict | None = None) -> Template:
    ctx = dict(_FULL_CTX)
    if ctx_overrides:
        ctx.update(ctx_overrides)
    app = cdk.App(context=ctx)
    env = cdk.Environment(account="123456789012", region="us-east-2")
    stack = SimulationStack(app, "idp-alpasim", env=env)
    return Template.from_stack(stack)


# ── Test 1: missing context raises ─────────────────────────────────────
def test_required_context_missing_raises():
    """Stack.__init__ must raise ValueError when alpasim:allowed_ip is missing."""
    app = cdk.App()  # empty context
    env = cdk.Environment(account="123456789012", region="us-east-2")
    with pytest.raises(ValueError, match="allowed_ip"):
        SimulationStack(app, "x", env=env)


# ── Test 2: VPC is looked up, not created ──────────────────────────────
def test_vpc_lookup():
    template = _make_template()
    template.resource_count_is("AWS::EC2::VPC", 0)


# ── Test 3: S3 bucket count + encryption + public access block ─────────
def test_s3_buckets_count_and_encryption():
    template = _make_template()
    # Three buckets: input, output, and the dedicated server-access-log bucket
    # (Category N remediation, req 2.14/2.16). All three share the same SSE-S3 +
    # BLOCK_ALL posture, so the all-buckets assertion below still holds.
    template.resource_count_is("AWS::S3::Bucket", 3)
    template.all_resources_properties("AWS::S3::Bucket", {
        "BucketEncryption": Match.object_like({
            "ServerSideEncryptionConfiguration": Match.array_with([
                Match.object_like({
                    "ServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"},
                }),
            ]),
        }),
        "PublicAccessBlockConfiguration": {
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    })


# ── Test 3b: S3 server access logging at source (Category N, req 2.14/2.16) ──
def test_s3_buckets_have_access_logging():
    """Every S3 bucket carries a LoggingConfiguration so Checkov CKV_AWS_18 clears.

    Category N remediation (fix-at-source, req 1.16/2.16): the input/output data
    buckets ship their S3 server access logs to a dedicated AccessLogsBucket under
    distinct prefixes; the log bucket self-logs (prefix only, no external
    destination) so the regenerated template introduces no fresh CKV_AWS_18 finding.
    Mirrors the Checkov check (presence of LoggingConfiguration on every bucket).
    _Requirements: 2.14, 2.16, 3.14_
    """
    template = _make_template()
    buckets = template.find_resources("AWS::S3::Bucket")
    assert len(buckets) == 3, f"expected 3 buckets, got {len(buckets)}"

    # CKV_AWS_18 mirror: no S3 bucket may lack a LoggingConfiguration.
    for logical_id, bucket in buckets.items():
        assert "LoggingConfiguration" in bucket["Properties"], (
            f"{logical_id} has no LoggingConfiguration (CKV_AWS_18 would fail)"
        )

    # Identify each bucket by its physical name and assert the logging wiring.
    log_bucket_logical_id = None
    seen_prefixes = {}
    for logical_id, bucket in buckets.items():
        props = bucket["Properties"]
        name = json.dumps(props.get("BucketName"))
        log_cfg = props["LoggingConfiguration"]
        if "idp-alpasim-input-" in name:
            seen_prefixes["input"] = log_cfg.get("LogFilePrefix")
            assert "DestinationBucketName" in log_cfg, "input bucket must log to the dedicated bucket"
        elif "idp-alpasim-output-" in name:
            seen_prefixes["output"] = log_cfg.get("LogFilePrefix")
            assert "DestinationBucketName" in log_cfg, "output bucket must log to the dedicated bucket"
        elif "idp-alpasim-logs-" in name:
            log_bucket_logical_id = logical_id
            # Self-logging: prefix set, no external destination.
            assert log_cfg.get("LogFilePrefix") == "access-logs/"

    # Distinct prefixes on the two data buckets (req: a DISTINCT prefix per bucket).
    assert seen_prefixes.get("input") == "input/"
    assert seen_prefixes.get("output") == "output/"
    assert seen_prefixes["input"] != seen_prefixes["output"]

    # The dedicated access-log bucket exists and the data buckets target it
    # (CDK-managed wiring → DestinationBucketName is a Ref to its logical id).
    assert log_bucket_logical_id is not None, "dedicated idp-alpasim-logs bucket not found"
    for logical_id, bucket in buckets.items():
        name = json.dumps(bucket["Properties"].get("BucketName"))
        if "idp-alpasim-input-" in name or "idp-alpasim-output-" in name:
            dest = json.dumps(bucket["Properties"]["LoggingConfiguration"].get("DestinationBucketName"))
            assert log_bucket_logical_id in dest, (
                f"{logical_id} must ship logs to the dedicated AccessLogsBucket"
            )


# ── Test 4: bucket names include region + account (literal or token) ───
def test_s3_bucket_names_use_region_and_account():
    template = _make_template()
    template_json = json.dumps(template.to_json())
    # Both bucket-name literal prefixes render somewhere in the template
    # (either as plain strings with concrete env, or inside Fn::Join for token env).
    assert "idp-alpasim-input-" in template_json
    assert "idp-alpasim-output-" in template_json
    # And the test env's region + account end up in the final names.
    assert "us-east-2" in template_json
    assert "123456789012" in template_json


# ── Test 5: IAM role with ec2 service principal ────────────────────────
def test_iam_role_service_principal_ec2():
    template = _make_template()
    template.has_resource_properties("AWS::IAM::Role", {
        "AssumeRolePolicyDocument": Match.object_like({
            "Statement": Match.array_with([
                Match.object_like({
                    "Principal": {"Service": "ec2.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }),
            ]),
        }),
    })


# ── Test 6: SSM read policy enumerates specific ARNs, no wildcard ──────
def test_iam_ssm_read_policy_enumerates_specific_arns():
    template = _make_template()
    template_json = json.dumps(template.to_json())
    for path in [
        "parameter/idp/alpasim/*",
        "parameter/idp/shared/*",
        "parameter/idp/credentials/hf-token",
        "parameter/idp/credentials/ngc-api-key",
        "parameter/idp/nurec/output-bucket",
    ]:
        assert path in template_json, f"Expected SSM ARN suffix {path!r} in template"
    # Ensure no SSM-action statement uses Resource: "*"
    for policy in template.find_resources("AWS::IAM::Policy").values():
        for stmt in policy["Properties"]["PolicyDocument"]["Statement"]:
            actions = stmt.get("Action")
            actions = actions if isinstance(actions, list) else [actions]
            if any(isinstance(a, str) and a.startswith("ssm:") for a in actions):
                assert stmt.get("Resource") != "*", \
                    f"SSM statement must not use Resource '*': {stmt}"


# ── Test 7: KMS decrypt scoped to aws/ssm alias ────────────────────────
def test_iam_kms_decrypt_scoped_by_condition():
    """kms:Decrypt with Resource '*' must be scoped by a kms:ViaService condition."""
    template = _make_template()
    for policy in template.find_resources("AWS::IAM::Policy").values():
        for stmt in policy["Properties"]["PolicyDocument"]["Statement"]:
            actions = stmt.get("Action")
            actions = actions if isinstance(actions, list) else [actions]
            if any(isinstance(a, str) and a == "kms:Decrypt" for a in actions):
                if stmt.get("Resource") == "*":
                    # Must have a ViaService condition to scope it
                    condition = stmt.get("Condition", {})
                    via_service = condition.get("StringEquals", {}).get("kms:ViaService", "")
                    assert "ssm" in via_service, \
                        f"kms:Decrypt with Resource '*' must have kms:ViaService condition: {stmt}"


# ── Test 8: Security Group ingress rules per port + CIDR ───────────────
def test_security_group_ingress_rules():
    """DCV-only posture: SG exposes exactly SSH (22) + DCV/HTTPS (8443).

    The AlpaSim UI (8080), manual-driver web servers (8081-8084), and the former
    Jupyter port (8889) must NOT be present — those apps bind 127.0.0.1 and are
    reached from the browser inside the DCV desktop.
    """
    template = _make_template()
    # Required ports present, scoped to the allowed CIDR.
    for port in (22, 8443):
        template.has_resource_properties("AWS::EC2::SecurityGroup", {
            "SecurityGroupIngress": Match.array_with([
                Match.object_like({
                    "FromPort": port,
                    "ToPort": port,
                    "IpProtocol": "tcp",
                    "CidrIp": _TEST_ALLOWED_IP,
                }),
            ]),
        })
    # Forbidden ports absent from EVERY ingress rule (inline or standalone).
    forbidden = {8889, 8080, 8081, 8082, 8083, 8084}
    tpl = template.to_json()
    ingress_ports = set()
    for res in tpl["Resources"].values():
        if res["Type"] == "AWS::EC2::SecurityGroup":
            for r in res["Properties"].get("SecurityGroupIngress", []):
                ingress_ports.add(r.get("FromPort"))
        if res["Type"] == "AWS::EC2::SecurityGroupIngress":
            ingress_ports.add(res["Properties"].get("FromPort"))
    leaked = forbidden & ingress_ports
    assert not leaked, f"HTTP app ports must not be exposed on the SG: {sorted(leaked)}"
    assert ingress_ports <= {22, 8443}, (
        f"SG exposes unexpected ports (only 22+8443 allowed): {sorted(ingress_ports)}"
    )


# ── Test 9: Launch template instance type + block device ──────────────
def test_launch_template_instance_type_and_block_device():
    template = _make_template()
    template.has_resource_properties("AWS::EC2::LaunchTemplate", {
        "LaunchTemplateData": Match.object_like({
            "InstanceType": "g6e.12xlarge",
            "BlockDeviceMappings": Match.array_with([
                Match.object_like({
                    "DeviceName": "/dev/sda1",
                    "Ebs": Match.object_like({
                        "VolumeType": "gp3",
                        "VolumeSize": 500,
                        "Encrypted": True,
                    }),
                }),
            ]),
        }),
    })


# ── Test 9b: Launch template requires IMDSv2 (Category D, req 2.5) ──────
def test_launch_template_requires_imdsv2():
    """LaunchTemplate enforces IMDSv2 (MetadataOptions.HttpTokens == required).

    Defense-in-depth for the Category D remediation (the token-less IMDSv1
    fallback was removed from bootstrap.sh Step 8): the instance itself rejects
    unauthenticated IMDSv1 metadata requests. Mirrors the FiftyOne workstation
    assertion in modules/fiftyone/cdk/tests/test_workstation_hardening.py.
    _Requirements: 2.5_
    """
    template = _make_template()
    template.has_resource_properties("AWS::EC2::LaunchTemplate", {
        "LaunchTemplateData": Match.object_like({
            "MetadataOptions": Match.object_like({
                "HttpTokens": "required",
            }),
        }),
    })


# ── Test 10: ASG capacity configuration ────────────────────────────────
def test_asg_min_max_desired():
    template = _make_template()
    template.has_resource_properties("AWS::AutoScaling::AutoScalingGroup", {
        "MinSize": "0",
        "MaxSize": "1",
        "DesiredCapacity": "1",
    })


# ── Test 11: Five SSM parameters published with expected names ─────────
def test_ssm_params_published():
    template = _make_template()
    template.resource_count_is("AWS::SSM::Parameter", 5)
    for name in [
        "/idp/alpasim/input-bucket",
        "/idp/alpasim/output-bucket",
        "/idp/alpasim/security-group-id",
        "/idp/alpasim/asg-name",
        "/idp/alpasim/key-pair-name",
    ]:
        template.has_resource_properties("AWS::SSM::Parameter", {"Name": name})


# ── Test 12: idp:module tag applied to resources ───────────────────────
def test_idp_module_tag_applied():
    template = _make_template()
    template.has_resource_properties("AWS::EC2::SecurityGroup", {
        "Tags": Match.array_with([
            Match.object_like({"Key": "idp:module", "Value": "alpasim"}),
        ]),
    })


# ── Test 13: UserData references bootstrap.sh ──────────────────────────
def test_userdata_references_bootstrap():
    template = _make_template()
    template_json = json.dumps(template.to_json())
    assert "bootstrap.sh" in template_json


# ── Test 14: SSM write policy scoped to instance-id + public-ip only ───
def test_iam_ssm_write_policy_scoped():
    """ssm:PutParameter / ssm:DeleteParameter must be scoped to the
    bootstrap-owned params (instance-id, public-ip, dcv-password), never wildcard.

    dcv-password is included because install_dcv.sh self-heals the password param
    (generates + stores it) when it is not pre-seeded; without this grant the
    self-heal fails and the DCV bootstrap step aborts."""
    template = _make_template()
    found_write_stmt = False
    for policy in template.find_resources("AWS::IAM::Policy").values():
        for stmt in policy["Properties"]["PolicyDocument"]["Statement"]:
            actions = stmt.get("Action")
            actions = actions if isinstance(actions, list) else [actions]
            if "ssm:PutParameter" in actions or "ssm:DeleteParameter" in actions:
                found_write_stmt = True
                # Render the Resource list to JSON for substring assertions
                resources_json = json.dumps(stmt.get("Resource"))
                assert "parameter/idp/alpasim/instance-id" in resources_json
                assert "parameter/idp/alpasim/public-ip" in resources_json
                assert "parameter/idp/alpasim/dcv-password" in resources_json, \
                    "self-heal requires PutParameter on dcv-password"
                # No wildcard on write
                assert stmt.get("Resource") != "*", \
                    "ssm:PutParameter must not use Resource: '*'"
    assert found_write_stmt, "Expected a PutParameter/DeleteParameter statement"


# ── Test 15: Cross-account bucket ARNs present + scoped ────────────────
def test_iam_cross_account_bucket_reads_scoped():
    """nurec-artifacts and cosmos-curate external bucket reads must
    appear with specific ARNs in the synthesized IAM policies (not wildcarded).
    Bucket names are parameterized via SSM/context — no hardcoded account IDs."""
    template = _make_template()
    template_json = json.dumps(template.to_json())
    # Bucket names must NOT contain any hardcoded 12-digit account ID
    import re
    account_ids = re.findall(r"\b\d{12}\b", template_json)
    # Filter out the test fixture account (123456789012) — that's expected
    real_accounts = [a for a in account_ids if a != "123456789012"]
    assert not real_accounts, \
        f"Template must not contain hardcoded account IDs, found: {set(real_accounts)}"
    # IAM policies must still reference S3 bucket ARNs (parameterized)
    found_s3_get = False
    for policy in template.find_resources("AWS::IAM::Policy").values():
        for stmt in policy["Properties"]["PolicyDocument"]["Statement"]:
            actions = stmt.get("Action")
            actions = actions if isinstance(actions, list) else [actions]
            if "s3:GetObject" in actions and "s3:ListBucket" in actions:
                found_s3_get = True
                resources_json = json.dumps(stmt.get("Resource"))
                assert "arn:aws:s3:::" in resources_json, \
                    "S3 cross-account statement must have bucket ARNs"
    assert found_s3_get, "Expected at least one S3 GetObject+ListBucket statement"


# ── Test 16: AMI resolved via SSM parameter token, not hardcoded ami-* ─
def test_launch_template_ami_via_ssm_token():
    """LaunchTemplate ImageId must be an SSM-token Ref, not a literal
    ami-* string (ensures a deploy won't fail on a stale region-specific AMI)."""
    template = _make_template()
    lt_resources = template.find_resources("AWS::EC2::LaunchTemplate")
    assert len(lt_resources) == 1, "Expected exactly one LaunchTemplate"
    lt = next(iter(lt_resources.values()))
    image_id = lt["Properties"]["LaunchTemplateData"]["ImageId"]
    # ImageId should be a dict (Ref / SsmParameterValue), not a raw "ami-*" string
    assert isinstance(image_id, dict), \
        f"ImageId must be an SSM-token dict, got {type(image_id).__name__}: {image_id!r}"
    image_id_json = json.dumps(image_id)
    assert "SsmParameterValue" in image_id_json or "Ref" in image_id_json, \
        f"ImageId should be an SSM Ref, got: {image_id_json}"
    assert not image_id_json.startswith('"ami-'), "ImageId must not be a literal ami-*"


# ── Encryption / network guard assertions (spec task 19) ──────────────────────
# Offline synth-based CFN template assertions reusing _make_template().

def test_no_open_ingress_0_0_0_0():
    """No SecurityGroup ingress rule (inline or standalone) allows 0.0.0.0/0. R4.1."""
    template = _make_template()
    resources = template.to_json()["Resources"]
    for logical_id, res in resources.items():
        if res.get("Type") == "AWS::EC2::SecurityGroup":
            for rule in res.get("Properties", {}).get("SecurityGroupIngress", []):
                assert rule.get("CidrIp") != "0.0.0.0/0", (
                    f"{logical_id} has an open 0.0.0.0/0 ingress rule: {rule}"
                )
        if res.get("Type") == "AWS::EC2::SecurityGroupIngress":
            cidr = res.get("Properties", {}).get("CidrIp")
            assert cidr != "0.0.0.0/0", (
                f"{logical_id} is an open 0.0.0.0/0 ingress resource"
            )


def test_no_literal_gateway_ip_in_template():
    """Synthesized template must not embed the old hardcoded gateway IP. R1.8."""
    # The maintainer's former hardcoded gateway IP must never reappear in synth
    # output. Sourced from the IDP_SCRUB_GATEWAY_IP env var so the real value is
    # not committed to this public repo; skipped when unset.
    import os as _os
    import pytest as _pytest
    forbidden_gateway_ip = _os.environ.get("IDP_SCRUB_GATEWAY_IP")
    if not forbidden_gateway_ip:
        _pytest.skip("set IDP_SCRUB_GATEWAY_IP to run the literal-IP guard")
    template = _make_template()
    template_json = json.dumps(template.to_json())
    assert forbidden_gateway_ip not in template_json, (
        "Synthesized template contains the forbidden literal gateway IP"
    )


def test_aoss_access_policy_present_by_default():
    """Default (full-pipeline) mode wires the curate AOSS read policy."""
    template = _make_template()
    template.resource_count_is("AWS::OpenSearchServerless::AccessPolicy", 1)
    # IAM grant for the sync endpoint's AOSS query is present.
    assert "aoss:APIAccessAll" in json.dumps(template.to_json())


def test_skip_aoss_omits_curate_aoss_dependency():
    """Standalone: -c alpasim:skip_aoss=true drops the AOSS coupling to curate.

    Guarantees for a curate-independent deploy:
      - no AOSS access policy,
      - no aoss:APIAccessAll IAM grant,
      - no deploy-time SSM CFN parameter for /idp/curate/aoss-collection-arn.
    """
    template = _make_template({"alpasim:skip_aoss": "true"})
    template.resource_count_is("AWS::OpenSearchServerless::AccessPolicy", 0)

    tj = template.to_json()
    assert "aoss:APIAccessAll" not in json.dumps(tj), \
        "skip_aoss must remove the AOSS APIAccessAll IAM grant"

    # The deploy-time SSM read manifests as an AWS::SSM::Parameter::Value CFN
    # parameter; with skip_aoss there must be no such param for the curate AOSS ARN.
    params = tj.get("Parameters", {})
    curate_aoss_params = [
        k for k, v in params.items()
        if "aoss" in json.dumps(v).lower() and "curate" in json.dumps(v).lower()
    ]
    assert not curate_aoss_params, \
        f"skip_aoss must not read /idp/curate/aoss-collection-arn at deploy time; found {curate_aoss_params}"


def test_aoss_collection_arn_override():
    """-c alpasim:aoss_collection_arn=<arn> uses the override instead of the SSM read."""
    arn = "arn:aws:aoss:us-east-2:123456789012:collection/explicit"
    template = _make_template({"alpasim:aoss_collection_arn": arn})
    tj = template.to_json()
    # AOSS policy still present (we still want AOSS), but no SSM CFN param for the ARN.
    template.resource_count_is("AWS::OpenSearchServerless::AccessPolicy", 1)
    params = tj.get("Parameters", {})
    curate_aoss_arn_params = [
        k for k, v in params.items()
        if "aosscollectionarn" in k.lower()
    ]
    assert not curate_aoss_arn_params, \
        f"ARN override must not trigger the SSM deploy-time read; found {curate_aoss_arn_params}"
    assert arn in json.dumps(tj), "override ARN should appear in the IAM policy"
