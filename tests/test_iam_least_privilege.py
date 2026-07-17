"""IAM least-privilege guard test (offline, no AWS credentials).

Spec: oss-publication-readiness — Task 18.
Requirements: R2.1, R2.2, R2.3, R2.4.

This test synthesizes each module's CloudFormation template (offline, no AWS
calls) and asserts IAM least-privilege properties over the SYNTHESIZED template
(which includes CDK-auto-generated grants, not just the hand-written product
IAM in the stack source).

Per module, over the synthesized template, it asserts:
  (a) No Allow statement has BOTH Action "*" AND Resource "*"           — R2.1
  (b) No role attaches the AWS managed policy AdministratorAccess        — R2.2
  (c) No resource ARN of the form arn:aws:<service>:*:*  (region AND     — R2.4
      account both literal "*"); S3 ARNs (arn:aws:s3:::...) and
      account-scoped ARNs (arn:aws:iam::<account>:...) are NOT flagged.
  (d) Every Allow statement using Resource "*" must have ALL of its      — R2.3
      actions in the Legitimate-Wildcard Allowlist below.

Design reference: "Legitimate-Wildcard Allowlist" (Workstream 2). The design's
allowlist was derived from a source scan of the product IAM code. The SYNTHESIZED
template additionally contains CDK-construct-generated wildcard grants (ECS
container-agent actions, ASG-drain ec2:Describe*/ecs:* hooks, Step Functions
vended-log-delivery actions, AOSS access-policy management). All of these are
AWS-standard actions that either do not support resource-level permissions or
are constrained by a request Condition (e.g. ecs:cluster ArnEquals,
kms:ViaService). The allowlist below is tuned to cover EXACTLY the legitimate
Class-A statements actually observed in the covered modules' synthesized output.

This is an ADDITIVE guard test — it does not modify any product IAM code. If a
genuine Action:"*"+Resource:"*", AdministratorAccess attachment, or
arn:aws:<svc>:*:* ARN ever appears, the test fails (it must NOT be weakened to
accommodate such a violation).

Offline-synth note (R9.1): all 7 modules synthesize offline here. ncore (and
fiftyone's annotation stack) bundle a Lambda deps layer via Docker on their
default synth path; this test disables asset bundling
(aws:cdk:bundling-stacks=[]) so they synth without Docker — the same trick used
by modules/ncore/cdk/tests/test_pipeline_stack.py._make_offline_template. As a
defensive measure, if a module's synth ever hits a Docker/credential/context
blocker in a constrained environment, that module's parametrized case SKIPs
(rather than errors) so the suite still runs clean offline. Each module is its
own parametrized test case and skips independently.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Template

# ─────────────────────────────────────────────────────────────────────────────
# Legitimate-Wildcard Allowlist (encoded from the design + tuned to synth output)
# ─────────────────────────────────────────────────────────────────────────────
# Each entry is an IAM action that is PERMITTED to appear in an Allow statement
# whose Resource is "*", with an inline comment stating WHY "*" is required.
#
# Group 1 — entries from the design's "Legitimate-Wildcard Allowlist" table
# (Workstream 2), all observed paired with Resource:"*" in the synthesized
# templates of the covered modules.
LEGITIMATE_WILDCARD_ALLOWLIST: frozenset[str] = frozenset({
    "ecr:GetAuthorizationToken",            # account-level action; no resource-level perms
    "kms:Decrypt",                          # constrained by kms:ViaService condition to ssm.<region>
    "autoscaling:DescribeAutoScalingGroups",  # Describe* — no resource-level constraint
    "ssm:DescribeInstanceInformation",      # Describe* — no resource-level constraint
    "ssm:SendCommand",                      # discovery; scope deferred (Class B)
    "ssm:GetCommandInvocation",             # no resource-level constraint
    "ec2:DescribeInstances",                # Describe* — no resource-level constraint
    "ec2:DescribeLaunchTemplates",          # Describe* — no resource-level constraint
    "ec2:DescribeLaunchTemplateVersions",   # Describe* — no resource-level constraint
    "logs:CreateLogGroup",                  # log-group bootstrap
    "logs:CreateLogStream",                 # log-stream bootstrap (no resource-level constraint at create)
    "logs:PutLogEvents",                    # log write bootstrap
    "logs:PutResourcePolicy",               # log-delivery resource policy; no resource-level perms
    "logs:DescribeResourcePolicies",        # Describe* — no resource-level constraint
    "logs:DescribeLogGroups",               # Describe* — no resource-level constraint

    # ── Group 2 — CDK-construct-generated grants observed ONLY in the
    # SYNTHESIZED template (not in the design's source-scan table). These are
    # emitted by aws-cdk-lib constructs (ECS clusters with EC2 capacity, ASG
    # ECS-drain Lambda hooks, Step Functions logging) and are AWS-standard
    # least-privilege patterns: the action either does not support
    # resource-level permissions, or the statement carries a request Condition
    # (ecs:cluster ArnEquals) that scopes it to the owned cluster.

    # CloudWatch Logs vended-log-delivery (Step Functions StateMachine logging).
    # The CreateLogDelivery/*Delivery family does not support resource-level
    # permissions (AWS-managed; CDK emits these for SFN log config).
    "logs:CreateLogDelivery",               # vended-log-delivery; no resource-level perms
    "logs:GetLogDelivery",                  # vended-log-delivery; no resource-level perms
    "logs:UpdateLogDelivery",               # vended-log-delivery; no resource-level perms
    "logs:DeleteLogDelivery",               # vended-log-delivery; no resource-level perms
    "logs:ListLogDeliveries",               # vended-log-delivery; no resource-level perms

    # ECS container-instance agent actions (EC2-backed ECS capacity). These are
    # the AWS-documented AmazonEC2ContainerServiceforEC2Role actions; Poll /
    # DiscoverPollEndpoint / StartTelemetrySession do not support
    # resource-level permissions.
    "ecs:Poll",                             # ECS agent; no resource-level perms
    "ecs:StartTelemetrySession",            # ECS agent; no resource-level perms
    "ecs:DiscoverPollEndpoint",             # ECS agent; no resource-level perms
    "ecs:StopTask",                         # pipeline task lifecycle (CDK SFN integration)
    "ecs:ListTasks",                        # scoped by ecs:cluster ArnEquals condition
    "ecs:DescribeTasks",                    # scoped by ecs:cluster ArnEquals condition
    "ecs:DescribeContainerInstances",       # ASG-drain hook; scoped by ecs:cluster condition
    "ecs:UpdateContainerInstancesState",    # ASG-drain hook; scoped by ecs:cluster condition

    # EC2 Describe* used by the CDK ASG→ECS drain Lambda hook. Describe actions
    # do not support resource-level constraints.
    "ec2:DescribeHosts",                    # Describe* — no resource-level constraint
    "ec2:DescribeInstanceAttribute",        # Describe* — no resource-level constraint
    "ec2:DescribeInstanceStatus",           # Describe* — no resource-level constraint

    # AOSS access-policy management (curate AossStack custom-resource Lambda).
    # Observed paired with Resource:"*" in the synthesized template; the AOSS
    # *AccessPolicy management APIs do not support resource-level permissions
    # (documented inline in aoss_stack.py with the AWS doc link). These are the
    # only aoss actions genuinely paired with "*" — the data-plane aoss actions
    # (APIAccessAll, *CollectionItems, *Index, *Document) are scoped to a
    # collection ARN and therefore do NOT appear here.
    "aoss:CreateAccessPolicy",              # policy-management API; no resource-level perms
    "aoss:UpdateAccessPolicy",              # policy-management API; no resource-level perms
    "aoss:DeleteAccessPolicy",              # policy-management API; no resource-level perms
    "aoss:GetAccessPolicy",                 # policy-management API; no resource-level perms
})

# ─────────────────────────────────────────────────────────────────────────────
# Check (c): prohibited resource-ARN pattern  arn:aws:<service>:*:*:
# A NON-EMPTY service segment followed immediately by  :*:*:  means region AND
# account are both the literal "*". S3 ARNs (arn:aws:s3:::bucket/*) have EMPTY
# region+account (":::") and must NOT match. Account-scoped ARNs such as
# arn:aws:iam::<account>:... must NOT match.
_ARN_SERVICE_STAR_STAR = re.compile(r"arn:aws:[a-z0-9-]+:\*:\*:")

_ENV = cdk.Environment(account="123456789012", region="us-east-2")
_REPO_ROOT = Path(__file__).resolve().parent.parent

# Substrings in a synth exception that indicate the module cannot synth OFFLINE
# (Docker bundling or live-AWS lookups). Such modules SKIP rather than error.
_OFFLINE_BLOCKER_SIGNS = (
    "docker",
    "failed to bundle asset",
    "unable to locate credentials",
    "need to perform aws calls",
    "cannot retrieve value from context provider",
    "context provider",
    "the security token included in the request is invalid",
    "could not assume role",
)


def _is_offline_blocker(exc: BaseException) -> bool:
    """True if the exception indicates a Docker/credential/context blocker."""
    msg = f"{exc} {getattr(exc, 'args', '')}".lower()
    return any(sign in msg for sign in _OFFLINE_BLOCKER_SIGNS)


def _add_sys_path(p: Path) -> None:
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)


def _load_module_by_file(qualname: str, file_path: Path):
    """Load a stack module by file path (mirrors fiftyone conftest) to avoid
    cross-module package-name conflicts when several modules are synthed in one
    pytest process."""
    spec = importlib.util.spec_from_file_location(
        qualname, file_path, submodule_search_locations=[]
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ─────────────────────────────────────────────────────────────────────────────
# Statement / template traversal helpers
# ─────────────────────────────────────────────────────────────────────────────
def _as_list(value) -> list:
    """Normalize an Action/Resource (str | list | None) to a list."""
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _is_allow(statement: dict) -> bool:
    """Least-privilege checks target ALLOW statements. A Deny with wildcards is
    restrictive (a security control), not an over-permissive grant."""
    return statement.get("Effect", "Allow") == "Allow"


def _has_wildcard(values) -> bool:
    return any(v == "*" for v in _as_list(values))


def _iter_policy_statements(template: Template):
    """Yield (logical_id, statement) over every IAM policy-document statement in
    the synthesized template: AWS::IAM::Policy, AWS::IAM::ManagedPolicy, and the
    inline Policies[] of AWS::IAM::Role."""
    resources = template.to_json().get("Resources", {})
    for logical_id, res in resources.items():
        rtype = res.get("Type")
        props = res.get("Properties", {}) or {}
        if rtype in ("AWS::IAM::Policy", "AWS::IAM::ManagedPolicy"):
            doc = props.get("PolicyDocument", {}) or {}
            for stmt in doc.get("Statement", []) or []:
                yield logical_id, stmt
        elif rtype == "AWS::IAM::Role":
            for inline in props.get("Policies", []) or []:
                doc = inline.get("PolicyDocument", {}) or {}
                for stmt in doc.get("Statement", []) or []:
                    yield logical_id, stmt


def _iter_role_managed_policy_arns(template: Template):
    """Yield (role_logical_id, arn_json_str) over ManagedPolicyArns of every
    AWS::IAM::Role in the synthesized template."""
    resources = template.to_json().get("Resources", {})
    for logical_id, res in resources.items():
        if res.get("Type") == "AWS::IAM::Role":
            for arn in res.get("Properties", {}).get("ManagedPolicyArns", []) or []:
                yield logical_id, json.dumps(arn)


# ─────────────────────────────────────────────────────────────────────────────
# The reusable guard assertion
# ─────────────────────────────────────────────────────────────────────────────
def assert_iam_least_privilege(template: Template, stack_label: str) -> None:
    """Run IAM least-privilege checks (a)-(d) over a synthesized template."""
    # (b) No role attaches AdministratorAccess.  R2.2
    for role_id, arn_json in _iter_role_managed_policy_arns(template):
        assert ":policy/AdministratorAccess" not in arn_json, (
            f"[{stack_label}] role {role_id} attaches AdministratorAccess "
            f"managed policy: {arn_json}"
        )

    for logical_id, stmt in _iter_policy_statements(template):
        if not _is_allow(stmt):
            continue
        actions = _as_list(stmt.get("Action"))
        resources = _as_list(stmt.get("Resource"))
        action_is_star = _has_wildcard(actions)
        resource_is_star = _has_wildcard(resources)

        # (a) No Allow statement with BOTH Action "*" AND Resource "*".  R2.1
        assert not (action_is_star and resource_is_star), (
            f"[{stack_label}] statement {logical_id} uses Action '*' AND "
            f"Resource '*' (full-admin inline grant): actions={actions}"
        )

        # (c) No arn:aws:<service>:*:* resource ARN (region+account both "*").  R2.4
        for resource in resources:
            resource_json = json.dumps(resource)
            assert not _ARN_SERVICE_STAR_STAR.search(resource_json), (
                f"[{stack_label}] statement {logical_id} uses a region+account "
                f"wildcard ARN (arn:aws:<svc>:*:*): {resource_json}"
            )

        # (d) Any Allow statement with Resource "*" must have ALL actions in the
        #     Legitimate-Wildcard Allowlist.  R2.3
        if resource_is_star:
            not_allowed = [
                a for a in actions
                if not (isinstance(a, str) and a in LEGITIMATE_WILDCARD_ALLOWLIST)
            ]
            assert not not_allowed, (
                f"[{stack_label}] statement {logical_id} grants Resource '*' for "
                f"action(s) NOT in the Legitimate-Wildcard Allowlist: {not_allowed}. "
                f"Either scope the resource to a specific ARN, or (if the action "
                f"genuinely cannot support resource-level permissions) add it to "
                f"LEGITIMATE_WILDCARD_ALLOWLIST with a justification comment."
            )


# ─────────────────────────────────────────────────────────────────────────────
# Per-module offline synth builders. Each returns list[(stack_label, Template)].
# Builders that hit Docker/credential blockers raise; the test converts that to
# a SKIP for that module only.
# ─────────────────────────────────────────────────────────────────────────────
_DLAMI_SSM = (
    "/aws/service/deeplearning/ami/x86_64/"
    "oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id"
)

_CURATE_CTX = {
    "cluster_name": "test-curate-cluster",
    "controller_instance_type": "ml.m7i.4xlarge",
    "worker_instance_type": "ml.g6e.24xlarge",
    "chunk_start": "0",
    "chunk_end": "10",
    "sensors": "all",
    "auto_destroy": True,
    "bedrock_region": "us-east-1",
    "bedrock_model_id": "us.anthropic.claude-sonnet-4-6",
    "max_concurrency": "25",
    "curate:download:gateway_ip": "203.0.113.1/32",
}


def _synth_nurec():
    _add_sys_path(_REPO_ROOT / "modules" / "nurec" / "cdk")
    from nurec_stacks.pipeline_stack import NuRecPipelineStack
    app = cdk.App()
    stack = NuRecPipelineStack(app, "IamNurec", env=_ENV, environment="dev")
    return [("nurec/pipeline", Template.from_stack(stack))]


def _synth_autolabelling():
    _add_sys_path(_REPO_ROOT / "modules" / "autolabelling" / "cdk")
    from autolabelling_cdk.serving_stack import AutolabellingServingStack
    from autolabelling_cdk.training_stack import AutolabellingTrainingStack
    app = cdk.App(context={
        "validation_ami_ids": {"serving": "TODO-ami", "training": "TODO-ami"},
        "validation_key_pair": "TODO-keypair",
        "gateway_ips": ["203.0.113.1/32"],
    })
    serving = AutolabellingServingStack(app, "IamServing", env=_ENV, environment="dev")
    training = AutolabellingTrainingStack(app, "IamTraining", env=_ENV, environment="dev")
    return [
        ("autolabelling/serving", Template.from_stack(serving)),
        ("autolabelling/training", Template.from_stack(training)),
    ]


def _synth_alpasim():
    _add_sys_path(_REPO_ROOT / "modules" / "alpasim" / "cdk")
    from alpasim_stacks.simulation_stack import SimulationStack
    app = cdk.App(context={
        "alpasim:instance_type": "g6e.12xlarge",
        "alpasim:ami_ssm_param": _DLAMI_SSM,
        "alpasim:gateway_ip": "203.0.113.1/32",
        "alpasim:disk_size_gb": 500,
        "alpasim:allowed_ip": "203.0.113.42/32",
        "alpasim:key_pair_name": "test-key-pair",
        "alpasim:fallback_usdz_bucket": "test-nurec-output-bucket",
        "alpasim:cosmos_curate_bucket": "test-curate-output-bucket",
    })
    stack = SimulationStack(app, "IamAlpasim", env=_ENV)
    return [("alpasim/simulation", Template.from_stack(stack))]


def _synth_fiftyone():
    stacks_dir = _REPO_ROOT / "modules" / "fiftyone" / "cdk" / "fiftyone_stacks"
    out = []
    # workstation — requires gateway_cidr (raises ValueError without it)
    ws_mod = _load_module_by_file(
        "fiftyone_stacks.workstation_stack", stacks_dir / "workstation_stack.py"
    )
    ws_app = cdk.App(context={
        "allowed_cidrs": ["10.0.0.1/32"],
        "gateway_cidr": "203.0.113.1/32",  # RFC 5737 TEST-NET, not a real operator IP
        "ami_ssm_param": _DLAMI_SSM,
    })
    ws_stack = ws_mod.WorkstationStack(ws_app, "IamWorkstation", env=_ENV)
    out.append(("fiftyone/workstation", Template.from_stack(ws_stack)))
    # annotation — skip Docker layer bundling via empty bundling-stacks
    ann_mod = _load_module_by_file(
        "fiftyone_stacks.annotation_stack", stacks_dir / "annotation_stack.py"
    )
    ann_app = cdk.App(context={"aws:cdk:bundling-stacks": []})
    ann_stack = ann_mod.AnnotationStack(ann_app, "IamAnnotation", env=_ENV)
    out.append(("fiftyone/annotation", Template.from_stack(ann_stack)))
    return out


def _synth_transfer():
    _add_sys_path(_REPO_ROOT / "modules" / "transfer" / "cdk")
    from transfer_stacks.pipeline_stack import TransferPipelineStack
    app = cdk.App(context={"notification_email": "test@example.com"})
    stack = TransferPipelineStack(app, "IamTransfer", env=_ENV, environment="dev")
    return [("transfer/pipeline", Template.from_stack(stack))]


def _synth_curate():
    """Curate has 4 IAM-bearing stacks. Each must be built in its own App
    (the curate stacks are independent; one App per stack mirrors the existing
    per-stack unit tests and avoids 'synthesis called multiple times')."""
    _add_sys_path(_REPO_ROOT / "modules" / "curate" / "cdk")
    from curate_stacks.aoss_stack import AossStack
    from curate_stacks.download_stack import DownloadStack
    from curate_stacks.enrichment_stack import EnrichmentStack
    from curate_stacks.pipeline_stack import PipelineStack
    out = []
    out.append(("curate/aoss",
                Template.from_stack(AossStack(cdk.App(context=_CURATE_CTX), "IamAoss", env=_ENV))))
    out.append(("curate/download",
                Template.from_stack(DownloadStack(cdk.App(context=_CURATE_CTX), "IamDownload", env=_ENV))))
    out.append(("curate/enrichment",
                Template.from_stack(EnrichmentStack(cdk.App(context=_CURATE_CTX), "IamEnrichment", env=_ENV))))
    out.append(("curate/pipeline",
                Template.from_stack(PipelineStack(cdk.App(context=_CURATE_CTX), "IamPipeline", env=_ENV, environment="dev"))))
    return out


def _synth_ncore():
    """NCore bundles a Lambda deps layer via Docker for its default synth path.
    Disable asset bundling (aws:cdk:bundling-stacks=[]) so the template can be
    produced offline without Docker — mirrors the offline builder in
    modules/ncore/cdk/tests/test_pipeline_stack.py (_make_offline_template)."""
    _add_sys_path(_REPO_ROOT / "modules" / "ncore" / "cdk")
    from ncore_stacks.pipeline_stack import NcorePipelineStack
    app = cdk.App(context={"aws:cdk:bundling-stacks": []})
    stack = NcorePipelineStack(app, "IamNcore", env=_ENV, environment="dev")
    return [("ncore/pipeline", Template.from_stack(stack))]


# Each module is its own parametrized test case so they skip independently.
MODULE_SYNTHS = {
    "nurec": _synth_nurec,
    "autolabelling": _synth_autolabelling,
    "alpasim": _synth_alpasim,
    "fiftyone": _synth_fiftyone,
    "transfer": _synth_transfer,
    "curate": _synth_curate,
    "ncore": _synth_ncore,
}


@pytest.mark.parametrize("module_name", sorted(MODULE_SYNTHS))
def test_iam_least_privilege(module_name):
    """Synthesize a module's template(s) offline and assert IAM least-privilege.

    Validates: Requirements R2.1, R2.2, R2.3, R2.4
    """
    builder = MODULE_SYNTHS[module_name]
    try:
        templates = builder()
    except Exception as exc:  # noqa: BLE001 — broad to triage offline blockers
        if _is_offline_blocker(exc):
            pytest.skip(
                f"{module_name}: requires Docker/AWS creds for offline synth "
                f"({type(exc).__name__}: {str(exc)[:120]})"
            )
        raise
    assert templates, f"{module_name}: builder produced no templates"
    for stack_label, template in templates:
        assert_iam_least_privilege(template, stack_label)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests for the guard logic itself — prove the gate is NOT vacuous, i.e.
# that assert_iam_least_privilege actually catches each violation class. These
# use tiny synthetic CloudFormation dicts wrapped in a Template, so they run
# instantly with no synth.
# ─────────────────────────────────────────────────────────────────────────────
class _FakeTemplate:
    """Minimal stand-in exposing .to_json() for the traversal helpers."""

    def __init__(self, resources: dict):
        self._doc = {"Resources": resources}

    def to_json(self):
        return self._doc


def _policy(statements: list) -> dict:
    return {
        "P": {
            "Type": "AWS::IAM::Policy",
            "Properties": {"PolicyDocument": {"Statement": statements}},
        }
    }


def test_guard_passes_on_clean_template():
    tmpl = _FakeTemplate(_policy([
        {"Effect": "Allow", "Action": ["s3:GetObject"],
         "Resource": ["arn:aws:s3:::idp-bucket/*"]},
        {"Effect": "Allow", "Action": ["ecr:GetAuthorizationToken"], "Resource": "*"},
    ]))
    assert_iam_least_privilege(tmpl, "clean")  # must not raise


def test_guard_catches_action_star_resource_star():
    tmpl = _FakeTemplate(_policy([
        {"Effect": "Allow", "Action": "*", "Resource": "*"},
    ]))
    with pytest.raises(AssertionError, match="Action '\\*' AND"):
        assert_iam_least_privilege(tmpl, "admin-inline")


def test_guard_catches_administrator_access():
    tmpl = _FakeTemplate({
        "R": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "ManagedPolicyArns": ["arn:aws:iam::aws:policy/AdministratorAccess"],
            },
        }
    })
    with pytest.raises(AssertionError, match="AdministratorAccess"):
        assert_iam_least_privilege(tmpl, "admin-managed")


def test_guard_catches_service_region_account_wildcard_arn():
    tmpl = _FakeTemplate(_policy([
        {"Effect": "Allow", "Action": ["ssm:GetParameter"],
         "Resource": ["arn:aws:ssm:*:*:parameter/idp/*"]},
    ]))
    with pytest.raises(AssertionError, match=r"arn:aws:<svc>:\*:\*"):
        assert_iam_least_privilege(tmpl, "wild-arn")


def test_guard_catches_non_allowlisted_wildcard_action():
    tmpl = _FakeTemplate(_policy([
        {"Effect": "Allow", "Action": ["s3:*"], "Resource": "*"},
    ]))
    with pytest.raises(AssertionError, match="NOT in the Legitimate-Wildcard Allowlist"):
        assert_iam_least_privilege(tmpl, "wild-s3")


def test_guard_does_not_flag_s3_arn_as_wildcard():
    """arn:aws:s3:::bucket/* has empty region+account and must NOT trip check (c)."""
    tmpl = _FakeTemplate(_policy([
        {"Effect": "Allow", "Action": ["s3:GetObject"],
         "Resource": ["arn:aws:s3:::idp-bucket/*"]},
    ]))
    assert_iam_least_privilege(tmpl, "s3-arn")  # must not raise


def test_guard_does_not_flag_account_scoped_iam_arn():
    """arn:aws:iam::<account>:... must NOT trip check (c)."""
    tmpl = _FakeTemplate(_policy([
        {"Effect": "Allow", "Action": ["iam:PassRole"],
         "Resource": ["arn:aws:iam::123456789012:role/idp-role"]},
    ]))
    assert_iam_least_privilege(tmpl, "iam-arn")  # must not raise


def test_guard_ignores_deny_statements():
    """A Deny with Action*+Resource* is restrictive, not over-permissive."""
    tmpl = _FakeTemplate(_policy([
        {"Effect": "Deny", "Action": "*", "Resource": "*"},
    ]))
    assert_iam_least_privilege(tmpl, "deny-all")  # must not raise
