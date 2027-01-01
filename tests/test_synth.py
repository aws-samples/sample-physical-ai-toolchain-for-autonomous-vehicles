"""The app synthesizes offline with and without the -c gates, and each gate does what app.py says."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import cfn


def test_default_deploy_set(default_asm):
    """Without flags only the near-zero-idle stacks exist (the always-billing ones need -c)."""
    assert set(default_asm.templates) == cfn.DEFAULT_STACKS
    assert not default_asm.errors


def test_all_flags(full_asm):
    assert set(full_asm.templates) == cfn.ALL_STACKS
    assert not full_asm.errors


def test_workers_of_a_run_synthesize_each_context_once(tmp_path, monkeypatch):
    runs = []

    def fake_app(outdir, context_json, region, config):
        runs.append(context_json)
        time.sleep(0.2)  # the other worker asks for the same context while this one synthesizes
        (outdir / "manifest.json").write_text('{"artifacts": {}}')
        return 0, ""

    monkeypatch.setenv(cfn.RUN_CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(cfn, "_run_app", fake_app)
    synth = cfn._synth_cached.__wrapped__  # without the per-process cache: each call is another worker
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda _: synth('{"k": "a"}', cfn.TEST_REGION, ""), range(2))
    assert runs == ['{"k": "a"}'] and a.outdir == b.outdir
    synth('{"k": "b"}', cfn.TEST_REGION, "")
    assert len(runs) == 2


def test_tracking_results_switch_is_off_unless_the_owner_turns_it_on():
    """scripts/track.py reads tracking/results. The switch without the App stops the synth."""

    def results(ctx):
        (p,) = [
            r
            for r in cfn.synth(ctx).resources("PhysicalAiAutoTracking", "AWS::SSM::Parameter").values()
            if r["Properties"]["Name"].endswith("/tracking/results")
        ]
        return p["Properties"]["Value"]

    assert results({"tracking": "true"}) == "false"
    assert results({"tracking": "true", "trackingResults": "true"}) == "true"
    with pytest.raises(RuntimeError, match=re.escape("[tools.tracking] results = true needs")):
        cfn.synth({"trackingResults": "true"})


def test_the_gates_take_the_boolean_rule():
    """A misspelt gate stops the synth: a silent default could create an always-billing stack or keep a default-on one
    (tests/test_context.py)."""
    asm = cfn.synth({"search": "TRUE", "ops": False})
    assert set(asm.templates) == (cfn.DEFAULT_STACKS - {"PhysicalAiAutoOps"}) | {"PhysicalAiAutoSearch"}
    with pytest.raises(RuntimeError, match=re.escape('[stages.search] enabled = "yes": expected true or false')):
        cfn.synth({"search": "yes"})


def test_the_s3_files_cache_is_on_by_default_and_s3files_false_removes_it(default_asm):
    """One mount target in each private subnet (3 AZs in the test context). The desktop's s3files: actions go too."""
    fss = default_asm.resources("PhysicalAiAutoBase", "AWS::S3Files::FileSystem").values()
    assert sorted(r["Properties"]["Prefix"] for r in fss) == ["cache/", "runs/"]
    assert len(default_asm.resources("PhysicalAiAutoBase", "AWS::S3Files::MountTarget")) == 2 * 3
    off = cfn.synth({"s3files": "false"})
    assert not [r for r in off.resources("PhysicalAiAutoBase").values() if r["Type"].startswith("AWS::S3Files::")]
    desk = cfn.statements_for_role(off, "PhysicalAiAutoDesktop", "DesktopInstanceRole")
    assert not [a for a in cfn.allowed_actions(desk) if a.startswith("s3files:")]


def _mount_target_azs(asm, stack: str) -> list[str]:
    """The AZ of each S3 Files mount target: entry i of network/private-subnet-ids is private subnet i of the region."""
    net = "PhysicalAiAutoNetwork" + (
        stack[len("PhysicalAiAutoBase") :] if stack.startswith("PhysicalAiAutoBase-") else ""
    )
    subnets = asm.resources(net, "AWS::EC2::Subnet")
    azs = [subnets[k]["Properties"]["AvailabilityZone"] for k in sorted(subnets) if k.startswith("Vpcprivate")]
    return [
        azs[r["Properties"]["SubnetId"]["Fn::Select"][0]]
        for r in asm.resources(stack, "AWS::S3Files::MountTarget").values()
    ]


def test_s3files_skip_azs_override():
    """Mount targets stay out of unsupported AZs (us-east-1 use1-az3 in practice)."""
    asm = cfn.synth({"s3filesSkipAzs": "us-east-1e"}, region="us-east-1")  # 6 AZs
    mt_azs = _mount_target_azs(asm, "PhysicalAiAutoBase")
    assert "us-east-1e" not in mt_azs and len(mt_azs) == 2 * 5


def test_s3files_skip_azs_rejects_entries_outside_the_gpu_regions():
    """A dropped entry would put a mount target in the AZ that the operator meant to skip (tests/test_context.py)."""
    with pytest.raises(RuntimeError, match=re.escape("[tools.cache] skip_azs")):
        cfn.synth({"s3filesSkipAzs": "use1-az3"})


def test_s3files_skip_azs_split_between_two_gpu_regions():
    asm = cfn.synth({"gpuRegions": "us-east-2,us-west-2", "s3filesSkipAzs": "us-west-2a"})
    sec = asm.resources("PhysicalAiAutoNetwork-us-west-2", "AWS::EC2::Subnet").values()
    assert "us-west-2a" in {r["Properties"]["AvailabilityZone"] for r in sec}
    assert "us-west-2a" not in _mount_target_azs(asm, "PhysicalAiAutoBase-us-west-2")
    assert len(_mount_target_azs(asm, "PhysicalAiAutoBase")) == 2 * 3  # nothing skipped in the primary region


@pytest.mark.parametrize(
    "ctx,count",
    [(cfn.ALL_FLAGS, 7), ({**cfn.ALL_FLAGS, "gpuRegions": "us-east-2,us-west-2"}, 9)],
    ids=["all", "two-gpu-regions"],
)
def test_every_bucket_has_a_pai_auto_name_in_its_namespace_that_fits_the_limit(ctx, count):
    """The namespace keeps another account from taking a bucket name after a teardown (docs/naming-conventions.md)."""
    names = {
        "AWS::S3::Bucket": ("BucketName", r"pai-auto-[a-z0-9-]+-\$\{AWS::AccountId\}-\$\{AWS::Region\}-an"),
        "AWS::S3Tables::TableBucket": (
            "TableBucketName",
            r"pai-auto-[a-z0-9-]+-\$\{AWS::AccountId\}-\$\{AWS::Region\}",
        ),
    }
    found = 0
    for stack, lid, r in cfn.synth(ctx).all_resources():
        if r["Type"] not in names:
            continue
        found += 1
        prop, pattern = names[r["Type"]]
        name = cfn.render(r["Properties"][prop])
        assert re.fullmatch(pattern, name), (stack, lid, name)
        if r["Type"] == "AWS::S3::Bucket":
            assert r["Properties"].get("BucketNamespace") == "account-regional", (stack, lid)
        for region in ("ap-southeast-3", "ap-northeast-3", "us-gov-west-1"):
            full = name.replace("${AWS::AccountId}", cfn.TEST_ACCOUNT).replace("${AWS::Region}", region)
            assert len(full) <= 63 and re.fullmatch(r"[a-z0-9][a-z0-9-]*[a-z0-9]", full), (stack, lid, full)
    # the data lake, the restricted and the artifacts bucket, their access logs, the lineage table bucket (+ the second
    # region's two)
    assert found == count


def test_a_region_without_the_account_regional_namespace_stops_the_synth():
    """The CLI regions: tests/test_context.py."""
    with pytest.raises(RuntimeError, match="me-central-1: the S3 account regional namespace"):
        cfn.synth({"gpuRegions": "us-east-2,me-central-1"})


# --- the contract between the stacks and bin/*.sh -----------------------------------------------------------------
def test_launchers_read_the_vpc_from_the_contract_of_both_modes(full_asm):
    """Only PhysicalAiAutoNetwork owns a VPC, and attach mode has none."""
    reads = set()
    for p in sorted((cfn.REPO_ROOT / "bin").glob("*.sh")):
        reads |= set(re.findall(r"\bpai_get\s+([\w-]+)\s+vpc-id\b", p.read_text()))
    assert reads == {"base", "ingest"}
    assert {s for s in full_asm.templates if full_asm.resources(s, "AWS::EC2::VPC")} == {"PhysicalAiAutoNetwork"}


def test_outputs_consumed_by_scripts_exist(full_asm):
    """The bin/lib/checks.sh helpers, and smoke's Stack:OutputKey list of launch templates."""
    outs, typed = set(), set()
    for p in sorted((cfn.REPO_ROOT / "bin").glob("*.sh")):
        t = p.read_text()
        outs |= {
            (*m, p.name) for m in re.findall(r'\b(?:stack_output|lt_ok)\s+"\$\w+"\s+"?(PhysicalAiAuto\w+)"?\s+(\w+)', t)
        }
        typed |= {
            (*m, p.name)
            for m in re.findall(r'\bstack_resource\s+"\$\w+"\s+(PhysicalAiAuto\w+)\s+(\w+)\s+(AWS::[\w:]+)', t)
        }
        if p.name == "smoke.sh":
            outs |= {(*m, p.name) for m in re.findall(r"\b(PhysicalAiAuto\w+):(\w+)\b", t)}
    assert len(outs) >= 15 and len(typed) >= 4, (outs, typed)
    for stack, key, src in sorted(outs):
        assert key in full_asm.templates[stack].get("Outputs", {}), f"{src}: {stack} has no output {key}"
    # bin/lib/checks.sh filters by type as well: exactly one resource may match prefix + type
    for stack, prefix, rtype, src in sorted(typed):
        matches = [
            l for l, r in full_asm.templates[stack]["Resources"].items() if l.startswith(prefix) and r["Type"] == rtype
        ]
        assert len(matches) == 1, f"{src}: {stack} has {len(matches)} {rtype} starting with {prefix}: {matches}"


# all+desktopTrigger: the trigger policy grows with -c curate / autolabel / orchestration. all+gpuRegions: the
# region-suffixed stacks. annotation-set: fewer gates and a replica key. all-secretsKey: the secrets on
# aws/secretsmanager. hyperpod-captions: the data-lake fill without the caption image (no ECR).
NAG_CONTEXTS = {
    "all": cfn.ALL_FLAGS,
    "all-secretsKey": {**cfn.ALL_FLAGS, "secretsKey": "false"},  # pragma: allowlist secret  a -c gate, not a secret
    "hyperpod-captions": {
        "autoCaption": "false",
        "hyperpod": "true",
        "hyperpodLake": "true",
        "annotationRender": "true",
    },
    "all+desktopTrigger": {**cfn.ALL_FLAGS, "desktopTrigger": "true"},
    "all+gpuRegions": {**cfn.ALL_FLAGS, "gpuRegions": "us-east-2,us-west-2"},
    "all+attach": {**cfn.ALL_FLAGS, **cfn.ATTACH_CONTEXT, "desktopTrigger": "true"},
    "annotation-set": {
        **{
            k: "true"
            for k in (
                "autoCaption",
                "autolabel",
                "cacheFill",
                "curate",
                "dataLakeRead",
                "desktopTrigger",
                "hyperpod",
                "lineageRuns",
                "orchestration",
                "orchestrationHyperPod",
                "replicateClips",
                "search",
                "lineage",
                "searchTags",
                "annotationRender",
                "recordings",
                "anonymise",
            )
        },
        "replicaBucket": "example-gpu-bucket",
        "replicaSources": "physicalai-av",
        "replicaKeyArn": "arn:aws:kms:us-east-2:111111111111:key/00000000-0000-0000-0000-000000000000",
    },
}


@pytest.mark.parametrize("context", list(NAG_CONTEXTS.values()), ids=list(NAG_CONTEXTS))
def test_cdk_nag_aws_solutions_clean(context):
    """Each finding is fixed or suppressed with a reason in stacks/nag.py. No cdk-nag: a skip, a fail under make nag."""
    if importlib.util.find_spec("cdk_nag") is None:
        msg = "cdk-nag not installed: pip install -r requirements-dev.txt"
        if os.environ.get("PAI_REQUIRE_NAG") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    asm = cfn.synth({**context, "nag": "true"})
    findings = [m for m in asm.errors + cfn.warnings(asm) if re.search(r"AwsSolutions-|CdkNagValidationFailure", m)]
    assert not findings, "unsuppressed cdk-nag findings:\n" + "\n".join(findings[:40])
    assert "PhysicalAiAutoAnnotation" in asm.templates and not asm.errors  # every context has -c annotationRender=true


def test_restore_events_of_the_restricted_bucket_reach_their_log_group(default_asm):
    """`pai data restore` reads it. Only the rule may write: plain resources, no Lambda custom resource."""
    stack = "PhysicalAiAutoIngest"
    assert [
        r
        for r in default_asm.resources(stack, "AWS::Logs::LogGroup").values()
        if r["Properties"].get("LogGroupName") == "/aws/events/pai-auto/restore"
    ]
    (rule,) = [
        r
        for r in default_asm.resources(stack, "AWS::Events::Rule").values()
        if "Object Restore Completed" in r["Properties"]["EventPattern"]["detail-type"]
    ]
    assert rule["Properties"]["EventPattern"]["source"] == ["aws.s3"]
    assert rule["Properties"]["EventPattern"]["detail"]["bucket"]["name"]
    (policy,) = default_asm.resources(stack, "AWS::Logs::ResourcePolicy").values()
    text = json.dumps(policy["Properties"]["PolicyDocument"])
    assert "pai-auto-restore-completed" in text and "logs:PutLogEvents" in text
    assert not default_asm.resources(stack, "Custom::CloudwatchLogResourcePolicy")


def test_every_launch_from_a_launch_template_names_its_latest_version(full_asm):
    """An update does not move the default version: a launch of that version boots the first user data."""
    cmds = [
        (f"{stack} {key}", cfn.render(out["Value"]))
        for stack, tmpl in full_asm.templates.items()
        for key, out in tmpl.get("Outputs", {}).items()
    ]
    for p in sorted((cfn.REPO_ROOT / "bin").rglob("*.sh")):
        cmds += [(p.name, line) for line in p.read_text().splitlines()]
    launches = [(src, c) for src, c in cmds if re.search(r'--launch-template "?LaunchTemplate(Id|Name)=', c)]
    assert len(launches) >= 6, launches
    for src, c in launches:
        assert re.search(r"Version=(\\\$|'\$)Latest", c), f"{src}: {c.strip()}"
