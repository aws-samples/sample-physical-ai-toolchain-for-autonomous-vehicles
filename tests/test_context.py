"""The rules of the app's -c values (stacks/context.py). A synth in each area's test file proves that app.py calls the
rule."""

from __future__ import annotations

import re

import pytest

from stacks import config, context, log_groups, storage

TRUE = (True, "true", "True", "TRUE")
FALSE = (False, "false", "False", "FALSE")


def test_a_boolean_is_true_or_false_in_any_case_or_a_json_boolean():
    for default in (False, True, None):
        assert all(context.ctx_bool({"g": v}.get, "g", default) is True for v in TRUE)
        assert all(context.ctx_bool({"g": v}.get, "g", default) is False for v in FALSE)
        # a missing or empty value gives the default
        assert context.ctx_bool({}.get, "g", default) is default
        assert context.ctx_bool({"g": ""}.get, "g", default) is default


@pytest.mark.parametrize("value", ["yes", 1, 0])  # 1 and 0 equal True and False in Python, and 0 is falsy
def test_any_other_boolean_value_stops_the_synth(value):
    with pytest.raises(ValueError, match=r"^g = .*: expected true or false"):
        context.ctx_bool({"g": value}.get, "g", False)
    with pytest.raises(ValueError, match="expected true or false"):
        storage.ctx_bool({"g": value}, "g")


def test_the_storage_command_line_reads_a_gate_with_the_same_rule():
    for v in (*TRUE, *FALSE, "", None):
        assert storage.ctx_bool({"g": v}, "g") is context.ctx_bool({"g": v}.get, "g", False)


def _log_days(key: str, value) -> int:
    return context.ctx_log_days({key: value}.get, key, 30, log_groups.ALLOWED_RETENTION_DAYS)


def test_a_log_retention_is_a_number_of_days_that_cloudwatch_logs_accepts():
    assert _log_days("logRetentionDays", None) == _log_days("logRetentionDays", "") == 30
    assert _log_days("logRetentionDays", "14") == 14 and _log_days("auditLogRetentionDays", 365) == 365


@pytest.mark.parametrize(
    "key,value,msg",
    [
        ("logRetentionDays", "31", "not a retention that CloudWatch Logs accepts"),
        ("logRetentionDays", "30d", "expected a whole number of days"),
        ("auditLogRetentionDays", "0", "1 or more"),
        ("auditLogRetentionDays", True, "expected a whole number of days"),
    ],
)
def test_a_retention_that_cloudwatch_logs_does_not_accept_stops_the_synth(key, value, msg):
    with pytest.raises(ValueError, match=rf"{re.escape(config.label(key))} = .*{msg}"):
        _log_days(key, value)


@pytest.mark.parametrize(
    "key, low, high, unit, default",
    [
        ("captionTimeoutHours", 1, 24, "hours", 8),
        ("captionWindows", 0, 100000, "windows", 8),
        ("splitTimeoutHours", 1, 24, "hours", 4),
        ("ingestDiskGib", 21, 200, "GiB", 100),
        ("searchEmbedTimeoutHours", 1, 168, "hours", 24),
        ("searchEmbedStallMinutes", 10, 720, "minutes", 60),
    ],
)
def test_the_job_limits_and_the_caption_windows_are_whole_numbers_in_their_range(key, low, high, unit, default):
    """The job limits are billing guards: no value turns one off. captionWindows 0 is every window."""
    n = lambda v: context.ctx_whole({key: v}.get, key, low, high, unit)  # noqa: E731
    assert n(None) == n("") == config.BY_CTX[key].default == default
    assert n(str(low)) == low and n(high) == high
    refused = rf"^{re.escape(config.label(key))} = .*whole number of {unit}, {low}-{high}"
    for v in (str(low - 1), high + 1, "8h", True, -1):
        with pytest.raises(ValueError, match=refused):
            n(v)


def test_a_model_sha256_override_is_64_lowercase_hex():
    assert context.sha256_override(None, "anonymiseFaceSha256") is None
    assert context.sha256_override("a" * 64, "anonymiseFaceSha256") == "a" * 64
    for bad in ("a" * 63, "B" * 64, "", 1):
        with pytest.raises(ValueError, match=r"\[stages\.anonymise\] lp_sha256: not the sha256 of the model file"):
            context.sha256_override(bad, "anonymiseLpSha256")


def test_raw_readers_are_iam_role_arns():
    role, gov = "arn:aws:iam::123456789012:role/reader", "arn:aws-us-gov:iam::123456789012:role/path/other"
    assert context.raw_readers(None) == context.raw_readers("") == []
    assert context.raw_readers(f" {role}, {gov},") == [role, gov]
    with pytest.raises(
        ValueError, match=r"\[storage\] raw_readers: not an IAM role ARN .*: arn:aws:iam::123456789012:user/x$"
    ):
        context.raw_readers(f"{role},arn:aws:iam::123456789012:user/x")


def test_gpu_regions_are_one_or_two_distinct_region_names():
    assert context.gpu_regions(None, "us-east-2") == context.gpu_regions("", "us-east-2") == ["us-east-2"]
    assert context.gpu_regions(None, None) == [None]  # the CLI's region, not known at synth time
    assert context.gpu_regions("us-east-2", "us-west-2") == ["us-east-2"]
    assert context.gpu_regions(" us-east-2 , us-west-2", "us-east-2") == ["us-east-2", "us-west-2"]
    assert context.gpu_regions("us-gov-west-1", None) == ["us-gov-west-1"]


@pytest.mark.parametrize(
    "value,msg",
    [
        ("us-east-2,us-west-2,us-east-1", "expected 1-2 distinct regions"),
        ("us-east-2,us-east-2", "expected 1-2 distinct regions"),
        (",", "expected 1-2 distinct regions"),
        ("us-east-2a", "not a region name: us-east-2a"),
    ],
)
def test_a_wrong_gpu_regions_stops_the_synth(value, msg):
    with pytest.raises(ValueError, match=rf"\[global\] gpu_regions = .*{re.escape(msg)}"):
        context.gpu_regions(value, "us-east-2")


def test_a_region_without_the_account_regional_namespace_stops_the_synth():
    context.check_bucket_namespace(("us-east-2", "us-west-2", None))
    with pytest.raises(ValueError, match="^me-central-1: the S3 account regional namespace"):
        context.check_bucket_namespace(("us-east-2", "us-east-2", "me-central-1"))


def test_the_data_lake_fill_is_made_while_a_caption_path_runs():
    """[tools.lake-cache-fill] enabled = false removes PhysicalAiAutoLakeCacheFill only when no caption path runs."""
    for auto in (True, False):
        for hyperpod in (True, False):
            assert context.lake_fill(auto, hyperpod, True) is (auto or hyperpod)
    assert context.lake_fill(False, False, False) is False


@pytest.mark.parametrize(
    "auto,hyperpod,path",
    [
        (True, False, "[stages.captions] enabled (-c autoCaption)"),
        (True, True, "[stages.captions] enabled (-c autoCaption)"),
        (False, True, "the HyperPod captions ([stages.hyperpod] lake or lake_bucket)"),
    ],
)
def test_the_data_lake_fill_off_stops_the_synth_while_a_caption_path_runs(auto, hyperpod, path):
    """A caption is stored only after the text guardrail, whose word lists the fill puts in the data lake."""
    with pytest.raises(
        ValueError,
        match=r"^-c lakeCacheFill=false \(\[tools\.lake-cache-fill\] enabled = false\) with " + re.escape(path) + ":",
    ):
        context.lake_fill(auto, hyperpod, False)


def test_az_id_code():
    regions = ("us-east-1", "ap-northeast-1", "eu-central-1", "us-gov-west-1")
    assert [context.az_id_code(r) for r in regions] == ["use1", "apne1", "euc1", "usgw1"]


def test_each_gpu_region_takes_its_own_skip_azs():
    two = ["us-east-2", "us-west-2"]
    value = "us-east-2a, use2-az1,us-west-2b,usw2-az3,"
    assert context.skip_az_entries(value, "us-east-2", two) == (["us-east-2a"], ["use2-az1"])
    assert context.skip_az_entries(value, "us-west-2", two) == (["us-west-2b"], ["usw2-az3"])
    # the CLI's region (not known at synth time) takes every AZ name
    assert context.skip_az_entries("us-east-1e", None, [None]) == (["us-east-1e"], [])


@pytest.mark.parametrize("value", ["use1-az3", "us-east-1e", "us-west-2-lax-1a"])
def test_a_skip_az_of_no_gpu_region_stops_the_synth(value):
    """The entry stops the synth instead of being dropped, so the mount target never lands in the AZ that the
    operator meant to skip."""
    with pytest.raises(
        ValueError, match=rf"\[tools\.cache\] skip_azs = .*{value} is not an AZ name or AZ ID of a GPU region"
    ):
        context.skip_az_entries(f"us-east-2a,{value}", "us-east-2", ["us-east-2"])
