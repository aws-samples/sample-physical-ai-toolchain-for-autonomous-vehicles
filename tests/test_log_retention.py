"""Every log group of the app has the retention of its class and belongs to its stack (stacks/log_groups.py)."""

from __future__ import annotations

import re

import pytest

import cfn
from stacks import log_groups as L

# The security class. Every other group is the default class.
SECURITY = {("PhysicalAiAutoNetwork", "VpcFlowLogLogGroup")}
# Groups that a service makes and its stack owns through custom resource calls (ServiceLogGroup)
SERVICE = {
    "PhysicalAiAutoSearchRuntime": '"logGroupName":"/aws/bedrock-agentcore/runtimes/${Runtime.AgentRuntimeId}-DEFAULT"',
    "PhysicalAiAutoHyperPod": '"logGroupName":"/aws/sagemaker/Clusters/pai-auto-hyperpod/',
}


def assert_retention(asm: cfn.Assembly, default: int, security: int) -> None:
    groups = {(stack, cfn.base_id(lid)): r for stack, lid, r in asm.all_resources("AWS::Logs::LogGroup")}
    assert SECURITY <= set(groups)
    for key, r in groups.items():
        assert r["Properties"].get("RetentionInDays") == (security if key in SECURITY else default), key
        assert r.get("DeletionPolicy") == "Delete", key
    for stack, name in SERVICE.items():
        calls = {
            re.search(r'"action":"(\w+)"', c)[1]: c
            for c in (
                cfn.render(r["Properties"][phase])
                for r in asm.resources(stack, "Custom::AWS").values()
                for phase in ("Create", "Delete")
                if phase in r["Properties"]
            )
            if name in c
        }
        assert set(calls) == {"createLogGroup", "deleteLogGroup", "putRetentionPolicy"}, stack
        assert f'"retentionInDays":{default}}}' in calls["putRetentionPolicy"], stack


def test_every_log_group_has_the_retention_of_its_class_and_belongs_to_its_stack(full_asm):
    assert_retention(full_asm, L.DEFAULT_RETENTION_DAYS, L.SECURITY_RETENTION_DAYS)


def test_the_context_keys_set_the_retention_of_each_class():
    ctx = {
        "search": "true",
        "searchRuntime": "true",
        "hyperpod": "true",
        "logRetentionDays": "14",
        "auditLogRetentionDays": 365,
    }
    assert_retention(cfn.synth(ctx), 14, 365)


def test_a_retention_that_cloudwatch_logs_does_not_accept_stops_the_synth():
    """The other refused values: tests/test_context.py."""
    with pytest.raises(
        RuntimeError, match=re.escape("[global] log_retention_days = 31: not a retention that CloudWatch Logs accepts")
    ):
        cfn.synth({"logRetentionDays": "31"})


def test_every_lambda_function_logs_to_a_log_group_of_its_stack(full_asm):
    fns = list(full_asm.all_resources("AWS::Lambda::Function"))
    assert fns
    for stack, lid, fn in fns:
        ref = fn["Properties"].get("LoggingConfig", {}).get("LogGroup", {}).get("Ref")
        assert ref in full_asm.resources(stack, "AWS::Logs::LogGroup"), f"{stack}/{lid} logs to /aws/lambda/<function>"
