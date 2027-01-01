"""PhysicalAiAutoScenario, the scenario preview job ([stages.scenario] enabled = true), on the synthesized
templates. cdk-nag: tests/test_synth.py."""

from __future__ import annotations

import json
import shutil

import cfn
from helpers import ROOT, run_python
from stacks import orchestration_stack as orch
from stacks import pins, ssm_contract
from stacks.sfn_runner import stages as S

STACK = "PhysicalAiAutoScenario"


def _path(resource) -> str:
    """The object path of a rendered S3 ARN (after the bucket), or the ARN."""
    r = cfn.render(resource)
    return r.split(":::", 1)[1].split("/", 1)[1] if ":::" in r and "/" in r.split(":::", 1)[1] else r


def test_the_stack_is_off_by_default(default_asm, full_asm):
    assert STACK not in default_asm.templates and STACK in full_asm.templates


def test_the_job_runs_on_fargate_with_egress_443_only_a_timeout_and_the_image_of_its_stack(full_asm):
    """The private subnets of every compute environment: tests/test_hardening.py."""
    asm = full_asm
    (job,) = asm.resources(STACK, "AWS::Batch::JobDefinition").values()
    p = job["Properties"]
    assert p["JobDefinitionName"] == "pai-auto-scenario" and p["PlatformCapabilities"] == ["FARGATE"]
    assert p["Timeout"]["AttemptDurationSeconds"] == S.SCENARIO_PREVIEW_MIN * 60 and p["RetryStrategy"]["Attempts"] == 1
    ((lid, _),) = asm.resources(STACK, "AWS::ECR::Repository").items()
    tag = pins.scenario_image()["tag"]
    assert cfn.render(p["ContainerProperties"]["Image"]).endswith(f"/${{{lid}}}:{tag}")
    assert p["ContainerProperties"]["Command"][-1].endswith("exec python3 -I /tmp/code/scripts/scenario/job.py")
    assert "pip install" not in p["ContainerProperties"]["Command"][-1]  # the image's hash lock only
    (queue,) = asm.resources(STACK, "AWS::Batch::JobQueue").values()
    assert queue["Properties"]["JobQueueName"] == "pai-auto-scenario"
    (ce,) = asm.resources(STACK, "AWS::Batch::ComputeEnvironment").values()
    assert ce["Properties"]["ComputeResources"]["Type"] == "FARGATE"
    (sg,) = asm.resources(STACK, "AWS::EC2::SecurityGroup").values()
    assert "SecurityGroupIngress" not in sg["Properties"]
    assert [(e["IpProtocol"], e["FromPort"], e["CidrIp"]) for e in sg["Properties"]["SecurityGroupEgress"]] == [
        ("tcp", 443, "0.0.0.0/0")
    ]


def test_the_scenario_repository_is_private_immutable_and_keeps_the_pinned_tag(full_asm):
    """KMS without a key is aws/ecr. A destroy deletes the images: a cache that the fill builds again."""
    (repo,) = full_asm.resources(STACK, "AWS::ECR::Repository").values()
    r = repo["Properties"]
    assert (r["RepositoryName"], r["ImageTagMutability"]) == (pins.SCENARIO_IMAGE_REPO, "IMMUTABLE")
    assert r["EncryptionConfiguration"] == {"EncryptionType": "KMS"}
    assert r["ImageScanningConfiguration"] == {"ScanOnPush": True} and "RepositoryPolicyText" not in r
    assert (repo["DeletionPolicy"], r["EmptyOnDelete"]) == ("Delete", True)
    rules = sorted(json.loads(r["LifecyclePolicy"]["LifecyclePolicyText"])["rules"], key=lambda x: x["rulePriority"])
    assert [x["selection"] for x in rules] == [
        {
            "tagStatus": "tagged",
            "tagPatternList": [pins.scenario_image()["tag"]],
            "countType": "imageCountMoreThan",
            "countNumber": 1,
        },
        {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 2},
    ]


def test_the_job_role_reads_its_inputs_and_writes_only_its_run_folders_and_status_records(full_asm):
    asm = full_asm
    got = {}
    for st in cfn.allow_statements_for_role(asm, STACK, "ScenarioJobRole"):
        for a in cfn.as_list(st["Action"]):
            got.setdefault(a, set()).update(_path(r) for r in cfn.as_list(st["Resource"]))
    code = {r for r in got["s3:GetObject"] if r.endswith(".zip")}
    assert len(code) == 1, "its code asset"
    assert got["s3:GetObject"] - code == {
        "datasets/scenarios/*",
        "datasets/*.xodr",
        "runs/stage=nurec/*",
        "runs/stage=scenario/*",
        "catalog/status/stage=scenario/*",
    }
    assert got["s3:PutObject"] == {"runs/stage=scenario/*", "catalog/status/stage=scenario/*"}
    assert got["s3:PutObjectTagging"] == got["s3:PutObject"]  # each PUT sends its class tag (s3_put.py)
    assert set(got) == {
        "s3:GetObject",
        "s3:ListBucket",
        "s3:PutObject",
        "s3:PutObjectTagging",
        "kms:Decrypt",
        "kms:GenerateDataKey",
    }
    (listing,) = [
        s for s in cfn.allow_statements_for_role(asm, STACK, "ScenarioJobRole") if s["Action"] == "s3:ListBucket"
    ]
    assert sorted(listing["Condition"]["StringLike"]["s3:prefix"]) == [
        "datasets/scenarios/*",
        "runs/stage=nurec/*",
        "runs/stage=scenario/*",
    ]


def test_the_contract_names_the_queue_the_job_definition_the_code_and_the_image(full_asm):
    params = {
        r["Properties"]["Name"]: r["Properties"]["Value"]
        for r in full_asm.resources(STACK, "AWS::SSM::Parameter").values()
    }
    want = {
        "job-queue": "pai-auto-scenario",
        "job-definition": "pai-auto-scenario",
        "code-sha256": S.scenario_job_sha256(ROOT),
        "image-tag": pins.scenario_image()["tag"],
    }
    assert params == {ssm_contract.param_name("scenario", k): v for k, v in want.items()}


def test_the_job_s_code_asset_loads_without_the_checkout(tmp_path):
    """The asset alone (stages.scenario_job_files) holds every file that the preview's modules load by path."""
    files = S.scenario_job_files(ROOT)
    assert all(f in files for f in ("scripts/scenario/preview.py", "containers/search_tags/tag_schema_v2.json"))
    code = tmp_path / "code"
    shutil.copytree(orch.report_code(files, "pai-test-scenario-"), code)
    load = "import importlib.util as u, sys\nfor p in sys.argv[1:]:\n    s = u.spec_from_file_location(p, p)\n"
    load += "    s.loader.exec_module(u.module_from_spec(s))\n"
    mods = [str(code / f) for f in files if f.startswith("scripts/scenario/")]
    r = run_python("-I", "-c", load, *mods, capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert r.returncode == 0, r.stderr


def test_the_job_runs_as_root_only_to_start_esmini_as_the_image_s_user(full_asm):
    """job.py starts esmini as uid 65534 (the image's USER) and refuses to run unless it is root."""
    (job,) = full_asm.resources(STACK, "AWS::Batch::JobDefinition").values()
    assert job["Properties"]["ContainerProperties"]["User"] == "0"


def test_the_cache_fill_reads_the_image_s_build_files_and_pushes_its_repository(full_asm):
    statements = cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoCacheFill", "CacheFillRole")
    reads = {
        _path(r) for s in statements if "s3:GetObject*" in cfn.as_list(s["Action"]) for r in cfn.as_list(s["Resource"])
    }
    assert {f"code/{p}" for p in pins.SCENARIO_IMAGE_FILES.values()} <= reads
    pushes = {
        cfn.render(r).rsplit("repository/", 1)[1]
        for s in statements
        if "ecr:PutImage" in cfn.as_list(s["Action"])
        for r in cfn.as_list(s["Resource"])
    }
    assert pins.SCENARIO_IMAGE_REPO in pushes
