"""Cost-allocation tags of stacks/cost_tags.py and bin/lib/cost-tags.sh (docs/cost-model.md#cost-allocation-tags).

An unknown type without tags fails here, so a new resource type is classified on purpose.
"""

from __future__ import annotations

import itertools
import json
import re
import subprocess

import pytest

import cfn
from helpers import fake_aws_env, run_bash, write_exe
from stacks import cost_tags

ROOT = cfn.REPO_ROOT
CONTEXT = {**cfn.ALL_FLAGS, "budget": "300", "budgetScope": "project", "alertEmail": "ops@example.com"}
TAG = r"\{Key=([^,]+),Value=([^}]*)\}"  # one tag in --tag-specifications shorthand

# resource schema tagging.taggable = false, or no Tags at all
NOT_TAGGABLE = {
    "AWS::BedrockAgentCore::ResourcePolicy",
    "AWS::CDK::Metadata",
    "AWS::CloudFormation::CustomResource",
    "AWS::EC2::Route",
    "AWS::Glue::Database",
    "AWS::Glue::Table",
    "AWS::EC2::SecurityGroupEgress",
    "AWS::EC2::SecurityGroupIngress",
    "AWS::EC2::SubnetRouteTableAssociation",
    "AWS::EC2::VPCGatewayAttachment",
    "AWS::IAM::InstanceProfile",
    "AWS::IAM::ManagedPolicy",
    "AWS::IAM::Policy",
    "AWS::KMS::Alias",
    "AWS::Lambda::EventInvokeConfig",
    "AWS::Lambda::LayerVersion",
    "AWS::Lambda::Permission",
    "AWS::Logs::MetricFilter",
    "AWS::Logs::ResourcePolicy",
    "AWS::S3::BucketPolicy",
    "AWS::S3Files::MountTarget",
    "AWS::Scheduler::Schedule",
    "AWS::SNS::Subscription",
    "AWS::SNS::TopicPolicy",
    "AWS::SQS::QueuePolicy",
}


@pytest.fixture(scope="module")
def asm() -> cfn.Assembly:
    a = cfn.synth(CONTEXT)
    assert not a.errors
    return a


def _as_dict(tags) -> dict[str, str]:
    if isinstance(tags, dict):  # Batch / SSM Parameter: map
        return dict(tags)
    return {t["Key"]: t["Value"] for t in tags or []}


def _expected(stack: str) -> dict[str, str]:
    return {
        "Project": cfn.project_tag(stack),
        "Application": cost_tags.APPLICATION,
        "Environment": cost_tags.DEFAULT_ENVIRONMENT,
        "CostCenter": cost_tags.DEFAULT_COST_CENTER,
        "Component": cost_tags.COMPONENTS[stack],
    }


def _tag_sets(rtype: str, props: dict):
    """(where, tags) pairs that must carry the keys. None = not taggable, or a documented exception."""
    if rtype == "AWS::EC2::LaunchTemplate":
        specs = {ts["ResourceType"]: ts["Tags"] for ts in props.get("TagSpecifications") or []}
        yield "launch-template", specs.get("launch-template")
        data = {ts["ResourceType"]: ts["Tags"] for ts in props["LaunchTemplateData"].get("TagSpecifications") or []}
        yield "instance", data.get("instance")
        yield "volume", data.get("volume")
    elif rtype == "AWS::Batch::ComputeEnvironment":
        # the CE's own Tags are createOnly: check the billed EC2 side
        cr = props.get("ComputeResources") or {}
        if cr.get("Type") in ("EC2", "SPOT"):
            yield "ComputeResources", cr.get("Tags")
    elif rtype in ("AWS::CE::AnomalyMonitor", "AWS::CE::AnomalySubscription"):
        # createOnly: a replacement restarts the training of the anomaly detection. Project only (checked below)
        return
    elif rtype == "AWS::Budgets::Budget":
        yield "ResourceTags", props.get("ResourceTags")
    else:
        yield "Tags", props.get("Tags")


def test_every_taggable_resource_has_the_cost_keys(asm):
    seen, problems = set(), []
    for stack, lid, r in asm.all_resources():
        rtype = r["Type"]
        if rtype in NOT_TAGGABLE or rtype.startswith("Custom::"):
            continue
        seen.add(rtype)
        want = _expected(stack)
        for where, tags in _tag_sets(rtype, r.get("Properties", {})):
            if tags is None:
                problems.append(
                    f"{stack}/{lid} ({rtype}) {where}: no tags (add to NOT_TAGGABLE only if "
                    "CloudFormation cannot tag this type)"
                )
                continue
            got = _as_dict(tags)
            wrong = {k: got.get(k) for k, v in want.items() if got.get(k) != v}
            if wrong:
                problems.append(f"{stack}/{lid} ({rtype}) {where}: {wrong}")
    assert not problems, "\n".join(problems[:40])
    assert {
        "AWS::EC2::LaunchTemplate",
        "AWS::Batch::ComputeEnvironment",
        "AWS::EC2::NatGateway",
        "AWS::S3Vectors::VectorBucket",
        "AWS::Neptune::DBCluster",
        "AWS::SageMaker::Cluster",
        "AWS::CodeBuild::Project",
        "AWS::S3::Bucket",
        "AWS::Budgets::Budget",
    } <= seen


def test_create_only_tag_types_carry_only_the_project_tag(asm):
    """Adding a tag key to these replaces the resource."""
    found = set()
    for stack, lid, r in asm.all_resources():
        if r["Type"] not in cost_tags.CREATE_ONLY_TAG_TYPES:
            continue
        found.add(r["Type"])
        p = r["Properties"]
        tags = _as_dict(p.get("Tags") if "Tags" in p else p.get("ResourceTags"))
        assert tags == {"Project": _expected(stack)["Project"]}, f"{stack}/{lid}: {tags}"
    assert found == set(cost_tags.CREATE_ONLY_TAG_TYPES)


def test_the_anomaly_monitor_is_one_that_a_member_account_can_create(asm):
    """A CUSTOM monitor fails the deploy: "Linked accounts can only create AWS Services monitor"."""
    monitors = asm.resources("PhysicalAiAutoOps", "AWS::CE::AnomalyMonitor")
    assert monitors
    for lid, r in monitors.items():
        p = r["Properties"]
        assert (p["MonitorType"], p.get("MonitorDimension")) == ("DIMENSIONAL", "SERVICE"), lid
        assert "MonitorSpecification" not in p, lid


def test_batch_hosts_carry_a_stage(asm):
    stages = {}
    for stack, lid, r in asm.all_resources("AWS::Batch::ComputeEnvironment"):
        cr = r["Properties"].get("ComputeResources") or {}
        if cr.get("Type") in ("EC2", "SPOT"):
            stages[f"{stack}/{cfn.base_id(lid)}"] = cr["Tags"].get("Stage")
    assert stages == {
        "PhysicalAiAutoGpuBatch/CeSpot": "6-8",
        "PhysicalAiAutoGpuBatch/CeOnDemand": "6-8",
        "PhysicalAiAutoGpuBatch/CeSpotPrefetch": "6-8",
        "PhysicalAiAutoGpuBatch/CeOnDemandPrefetch": "6-8",
        "PhysicalAiAutoGpuBatch/CeTransferSpot": "5",
        "PhysicalAiAutoGpuBatch/CeTransferOnDemand": "5",  # pragma: allowlist secret  CDK logical IDs
        "PhysicalAiAutoIngest/CaptionCeSpot": "3b",
        "PhysicalAiAutoIngest/CaptionCeOnDemand": "3b",
        "PhysicalAiAutoIngest/AnonymiseCeSpot": "2",
        "PhysicalAiAutoIngest/AnonymiseCeOnDemand": "2",
        "PhysicalAiAutoSearch/EmbedCeSpot": "4",
        "PhysicalAiAutoSearch/EmbedCeOnDemand": "4",
    }


def test_job_definitions_propagate_tags(asm):
    for stack, lid, r in asm.all_resources("AWS::Batch::JobDefinition"):
        assert r["Properties"].get("PropagateTags") is True, f"{stack}/{lid}"


def test_environment_and_cost_center_come_from_context():
    a = cfn.synth({"environment": "prod", "costCenter": "cc-1234"})
    for stack, lid, r in a.all_resources("AWS::S3::Bucket"):
        tags = _as_dict(r["Properties"]["Tags"])
        assert (tags["Environment"], tags["CostCenter"]) == ("prod", "cc-1234"), f"{stack}/{lid}"


def test_an_invalid_tag_value_fails_the_synth():
    """A comma would split the tag in the CLI shorthand of the launchers."""
    with pytest.raises(RuntimeError, match="tag values are 1-128 chars"):
        cfn.synth({"costCenter": "a,b"})


def test_step_functions_jobs_are_tagged(asm):
    """RunLabel is empty without a label. The role may only tag with those keys."""
    checked = []
    for lid, r in asm.resources("PhysicalAiAutoOrchestration", "AWS::StepFunctions::StateMachine").items():
        body = cfn.render(r["Properties"]["DefinitionString"])
        if "batch:submitJob" not in body:
            continue
        checked.append(lid)
        submits = re.findall(r'"Tags":\{[^}]*\}', body)
        assert submits, lid
        for s in submits:
            tags = json.loads("{" + s + "}")["Tags"]
            assert set(k.removesuffix(".$") for k in tags) == {*cost_tags.RUNTIME_KEYS, cost_tags.LABEL_KEY}, tags
            # the Outer loop's two jobs are no run: RunId is the execution's ID
            assert (
                tags["RunId.$"].endswith("run_id")
                or tags["RunId.$"].startswith("$.ids.run_ids.")
                or (lid.startswith("OuterStateMachine") and tags["RunId.$"] == "$.outer.id")
            )
            assert tags["Application"] == cost_tags.APPLICATION
        assert '"PropagateTags":true' in body
    assert any(c.startswith("LoopStateMachine") for c in checked) and any(c.startswith("StageNurec") for c in checked)
    stmts = [
        s
        for _, _, s in cfn.iter_policy_statements(asm.templates["PhysicalAiAutoOrchestration"])
        if "batch:TagResource" in cfn.as_list(s.get("Action"))
    ]
    assert stmts
    for s in stmts:
        assert cfn.as_list(s["Action"]) == ["batch:TagResource"]
        rendered = [cfn.render(x) for x in cfn.as_list(s["Resource"])]
        # Batch checks the tag grant on the job, the job definition and the queue
        assert any(":job/*" in r for r in rendered)
        assert any(":job-definition/" in r for r in rendered), rendered
        assert all(any(k in r for k in (":job/", ":job-definition/", ":job-queue/")) for r in rendered), rendered
        assert sorted(s["Condition"]["ForAllValues:StringEquals"]["aws:TagKeys"]) == sorted(
            [*cost_tags.RUNTIME_KEYS, cost_tags.LABEL_KEY]
        )


def test_the_runner_lambda_tags_its_launches_with_the_run_label(sfn_env):
    """No RunLabel without a label."""
    from sfn_fakes import FakeEc2, launch, use

    for label, want in (("bench-a", {cost_tags.LABEL_KEY: "bench-a"}), ("", {})):
        ec2 = FakeEc2()
        use(ec2)
        launch(label=label)
        tags = {t["Key"]: t["Value"] for t in ec2.calls[-1]["TagSpecifications"][0]["Tags"]}
        assert {k: v for k, v in tags.items() if k == cost_tags.LABEL_KEY} == want and tags["RunId"]


# --- launchers ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("market", ["spot", "on-demand"])
def test_the_launch_sweep_tags_the_instance_its_volumes_and_a_spot_request(tmp_path, market):
    """pai_launch_first is used by run-gpu.sh, desktop.sh and search.sh."""
    log = tmp_path / "argv"
    env = fake_aws_env(tmp_path, f'printf "%s\\n" "$@" > "{log}"; echo i-0abc\n')
    run_bash(
        '. "$1/bin/lib/cost-tags.sh"; . "$1/bin/lib/launch.sh"\n'
        "PAI_ENVIRONMENT=e PAI_COST_CENTER=c pai_cost_tags pai-auto 6 nurec run-1 >/dev/null\n"
        'pai_launch_first "$2" g6e.4xlarge "subnet-a us-east-2a" "g6e.4xlarge us-east-2a" lt-0\n',
        ROOT,
        market,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    argv = log.read_text().splitlines()
    assert argv[:2] == ["ec2", "run-instances"] and argv.count("--tag-specifications") == 1, argv
    specs = [a for a in argv if a.startswith("ResourceType=")]
    want = ["instance", "volume"] + (["spot-instances-request"] if market == "spot" else [])
    assert [s.split(",", 1)[0].removeprefix("ResourceType=") for s in specs] == want, specs
    assert all(set(cost_tags.RUNTIME_KEYS) <= set(dict(re.findall(TAG, s))) for s in specs), specs


def test_the_desktop_image_tags_its_ami_and_snapshots():
    src = (ROOT / "bin/desktop.sh").read_text()
    call = src[src.index("aws ec2 create-image") :].split("--output", 1)[0]
    assert "--tag-specifications" in call and "pai_tag_spec image" in call and "pai_tag_spec snapshot" in call, call


def test_lib_emits_all_runtime_keys():
    script = r"""set -u
. "$1/bin/lib/cost-tags.sh"
aws() { case "$1" in ssm) echo ParameterNotFound >&2; return 254 ;; *) printf 'Environment\tstaging\nCostCenter\tcc-9\n' ;; esac; }
pai_cost_tags pai-auto 6 nurec nurec-1 lt-0123 >/dev/null
printf '%s\n' "${PAI_TAG_ARGS[@]}" "$PAI_SPOT_TAG_SPEC"
pai_tag_spec image Name=n
PAI_ENVIRONMENT=dev pai_cost_tags pai-auto 6 nurec 'bad value' >/dev/null 2>&1 && echo ACCEPTED-BAD || true
"""
    out = run_bash(script, ROOT, capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    assert lines[0] == "--tag-specifications"
    for line, rtype in zip(lines[1:5], ("instance", "volume", "spot-instances-request", "image")):
        assert line.startswith(f"ResourceType={rtype},Tags=[")
        got = dict(re.findall(TAG, line))
        assert set(cost_tags.RUNTIME_KEYS) <= set(got), line
        assert (got["Environment"], got["CostCenter"], got["Application"]) == ("staging", "cc-9", cost_tags.APPLICATION)
    assert "Name" in dict(re.findall(TAG, lines[4]))
    assert "ACCEPTED-BAD" not in out


def test_a_run_label_is_its_own_key_that_the_activation_check_lists_but_does_not_wait_for(tmp_path):
    """The activation of PhysicalAiAutoOps covers RUNTIME_KEYS only."""
    script = """set -u
. "$1/bin/lib/cost-tags.sh"
aws() { echo ParameterNotFound >&2; return 254; }
pai_cost_tags pai-auto 6 nurec run-1 "" bench-a >/dev/null; echo "$PAI_TAGS"
pai_cost_tags pai-auto 6 nurec run-1 >/dev/null; echo "$PAI_TAGS"
( RUN_TAG=bench-a; pai_run_label; echo "label=$RUN_LABEL" )
( RUN_TAG='bad value'; pai_run_label ) 2>/dev/null && echo ACCEPTED-BAD || true
"""
    labelled, plain, label, *rest = run_bash(
        script, ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    keys = [dict(re.findall(TAG, t)) for t in (labelled, plain)]
    assert keys[0][cost_tags.LABEL_KEY] == "bench-a" and keys[0]["RunId"] == "run-1"
    assert set(keys[1]) == set(cost_tags.RUNTIME_KEYS) and cost_tags.LABEL_KEY not in cost_tags.RUNTIME_KEYS
    assert label == "label=bench-a" and rest == []
    for state, shown in (("", "not seen"), (f"{cost_tags.LABEL_KEY}\tUserDefined\tInactive\n", "Inactive")):
        active = "".join(f"{k}\tUserDefined\tActive\n" for k in cost_tags.RUNTIME_KEYS)
        write_exe(tmp_path, "aws", f"printf '{active}{state}'\n", shebang="#!/bin/sh\n")
        r = subprocess.run(
            ["bash", "bin/cost-tags.sh"],
            cwd=ROOT,
            env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0 and f"{cost_tags.LABEL_KEY}: {shown}" in r.stdout, r.stdout + r.stderr


def test_lib_prefers_the_ssm_contract_over_launch_template_tags():
    """Launch Template tags can keep their creation-time values."""
    script = r"""set -u
. "$1/bin/lib/cost-tags.sh"
aws() { case "$*" in
  *base/environment*) echo prod ;; *base/cost-center*) echo cc-1 ;;
  *) printf 'Environment\tstale\nCostCenter\tstale\n' ;; esac; }
pai_cost_tags pai-auto 6 nurec nurec-1 lt-0123
"""
    out = run_bash(script, ROOT, capture_output=True, text=True, check=True).stdout
    assert "Environment=prod CostCenter=cc-1" in out, out


def test_one_project_value_everywhere():
    """The stacks, the launchers and the desktop's pai-status tag and filter by one value."""
    bash = run_bash('. "$1/bin/lib/cost-tags.sh"; printf %s "$PAI_PROJECT"', ROOT, capture_output=True, text=True)
    assert bash.stdout == cost_tags.PROJECT_TAG, bash.stderr
    status = (ROOT / "scripts/desktop/bin/pai-status").read_text()
    assert re.findall(r"^PROJECT=(\S+)", status, re.M) == [cost_tags.PROJECT_TAG], (
        "pai-status filters by another Project"
    )


def test_lib_and_python_agree():
    """Without SSM values or a launch template, bin/lib/cost-tags.sh tags with the default Environment and
    CostCenter."""
    out = run_bash(
        '. "$1/bin/lib/cost-tags.sh"; aws() { echo ParameterNotFound >&2; return 254; }\n'
        'pai_cost_tags pai-auto 6 nurec run-1 >/dev/null; printf "%s\\n" "$_PAI_TAG_VALUE" "$PAI_TAGS"\n',
        ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert out[0] == f"^{cost_tags.VALUE_RE.pattern}$", out[0]
    tags = dict(re.findall(TAG, out[1]))
    assert (tags["Environment"], tags["CostCenter"]) == (cost_tags.DEFAULT_ENVIRONMENT, cost_tags.DEFAULT_COST_CENTER)


# --- `infra cost-tags` ----------------------------------------------------------------------------------------
def test_cost_tags_target_is_read_only(tmp_path):
    """Activation is CDK (-c activateCostTags=true). --execute is refused without any AWS call."""
    script = (ROOT / "bin/cost-tags.sh").read_text()
    assert "update-cost-allocation-tags-status" not in script, "infra cost-tags activates tags"
    log = tmp_path / "calls"
    write_exe(
        tmp_path,
        "aws",
        f"echo \"$*\" >> {log}\nprintf 'Project\\tUserDefined\\tActive\\nStage\\tUserDefined\\tInactive\\n'\n",
        shebang="#!/bin/sh\n",
    )
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    r = subprocess.run(["bash", "bin/cost-tags.sh"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 4, r.stderr  # Stage inactive, the others not seen yet
    assert "Stage: Inactive" in r.stdout and "RunId: not seen" in r.stdout
    assert "[ops] activate_cost_tags = true" in r.stdout
    call = log.read_text().split()
    asked = list(itertools.takewhile(lambda w: not w.startswith("--"), call[call.index("--tag-keys") + 1 :]))
    assert call[:2] == ["ce", "list-cost-allocation-tags"] and asked == [*cost_tags.RUNTIME_KEYS, cost_tags.LABEL_KEY]
    log.write_text("")
    r = subprocess.run(["bash", "bin/cost-tags.sh", "--execute"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "[ops] activate_cost_tags = true" in r.stderr and log.read_text() == ""


def test_activate_cost_tags_is_a_cdk_custom_resource(default_asm):
    """UpdateCostAllocationTagsStatus (us-east-1) for exactly RUNTIME_KEYS, with a role that may do only that. Off by
    default. -c costTagsRun runs it again."""
    assert not default_asm.resources("PhysicalAiAutoOps", "Custom::AWS")
    asm = cfn.synth({"activateCostTags": "true", "costTagsRun": "2"})
    ((lid, res),) = asm.resources("PhysicalAiAutoOps", "Custom::AWS").items()
    assert lid.startswith("CostAllocationTags")
    create = json.loads(cfn.render(res["Properties"]["Create"]))
    assert (create["service"], create["action"], create["region"]) == (
        "CostExplorer",
        "updateCostAllocationTagsStatus",
        "us-east-1",
    )
    assert create["parameters"] == {
        "CostAllocationTagsStatus": [{"TagKey": k, "Status": "Active"} for k in cost_tags.RUNTIME_KEYS]
    }
    assert create["physicalResourceId"] == {"id": "pai-auto-cost-allocation-tags-2"}
    assert res["Properties"]["Update"] == res["Properties"]["Create"]
    assert "Delete" not in res["Properties"]  # deleting the stack does not deactivate billing tags
    policies = [
        r
        for r in asm.resources("PhysicalAiAutoOps", "AWS::IAM::Policy").values()
        if any("ce:" in str(st.get("Action")) for st in r["Properties"]["PolicyDocument"]["Statement"])
    ]
    assert len(policies) == 1
    acts = {a for st in policies[0]["Properties"]["PolicyDocument"]["Statement"] for a in cfn.as_list(st["Action"])}
    assert acts == {"ce:UpdateCostAllocationTagsStatus"}
    with pytest.raises(RuntimeError, match=re.escape("[ops] cost_tags_run")):
        cfn.synth({"activateCostTags": "true", "costTagsRun": "bad value!"})
