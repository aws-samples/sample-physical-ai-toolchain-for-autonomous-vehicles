"""PhysicalAiAutoLakeCacheFill, the data-lake side of pai cache fill, and the caption image of PhysicalAiAutoIngest
(docs/design/cache-fill.md D2, D5, D6, D7, D13). The policy, secrets and script: test_iam_least_privilege.py,
test_hardening.py, test_cache_fill_lake.py."""

from __future__ import annotations

import hashlib
import json

import pytest

import cfn
from stacks import pins, ssm_contract

STACK = "PhysicalAiAutoLakeCacheFill"
HYPERPOD_CAPTIONS = {"autoCaption": "false", "hyperpod": "true", "hyperpodLake": "true"}


def _one(asm, stack: str, rtype: str) -> dict:
    (res,) = asm.resources(stack, rtype).values()
    return res


def _env(project: dict) -> dict:
    return {v["Name"]: (v["Type"], v["Value"]) for v in project["Properties"]["Environment"]["EnvironmentVariables"]}


def test_the_project_runs_the_fill_script_on_the_lake_side(default_asm):
    """Privileged and LARGE for the image build. HF_TOKEN resolves from LakeHfToken at the build's start."""
    p = _one(default_asm, STACK, "AWS::CodeBuild::Project")["Properties"]
    assert p["Name"] == "pai-auto-lake-cache-fill"
    assert (p["Environment"]["PrivilegedMode"], p["Environment"]["ComputeType"]) == (True, "BUILD_GENERAL1_LARGE")
    assert p["Environment"]["Image"] == "aws/codebuild/standard:7.0" and "VpcConfig" not in p
    assert p["TimeoutInMinutes"] == 120
    assert "paiautodatalakekeyarn" in cfn.render(p["EncryptionKey"])
    env = _env(_one(default_asm, STACK, "AWS::CodeBuild::Project"))
    lake = next(lid for lid in default_asm.resources(STACK, "AWS::SecretsManager::Secret") if lid.startswith("LakeHf"))
    assert env.pop("HF_TOKEN") == ("SECRETS_MANAGER", {"Ref": lake})
    assert "paiautodatalakebucket" in cfn.render(env.pop("BUCKET")[1])
    assert env == {
        k: ("PLAINTEXT", v)
        for k, v in {
            "SIDE": "lake",
            "FILL": "all",
            "MODELS": "default",
            "FORCE": "0",
            "IMAGE_REPO": pins.CAPTION_IMAGE_REPO,
        }.items()
    }
    (group,) = default_asm.resources(STACK, "AWS::Logs::LogGroup")
    assert p["LogsConfig"]["CloudWatchLogs"]["GroupName"] == {"Ref": group}
    role = cfn.role_logical_id(default_asm.templates[STACK], "LakeCacheFillRole")
    assert p["ServiceRole"] == {"Fn::GetAtt": [role, "Arn"]}
    build = json.loads(p["Source"]["BuildSpec"])["phases"]["build"]["commands"]
    assert build == [
        'aws s3 cp "s3://$BUCKET/pipeline/ingest/cache_fill.sh" /tmp/cache_fill.sh --quiet',
        "bash /tmp/cache_fill.sh",
    ]
    # only the data lake's contract: the code comes from PhysicalAiAutoIngest at run time
    deps = set(default_asm.manifest["artifacts"][STACK].get("dependencies") or []) & set(default_asm.templates)
    assert deps == {"PhysicalAiAutoDataLake"}
    params = {r["Properties"]["Name"]: r for r in default_asm.resources(STACK, "AWS::SSM::Parameter").values()}
    assert set(params) == {
        ssm_contract.param_name("lake-cache-fill", k) for k in ssm_contract.CONTRACT["lake-cache-fill"]
    }


def test_the_hyperpod_captions_alone_make_the_fill_without_the_image():
    """The build fills only the word lists."""
    asm = cfn.synth(HYPERPOD_CAPTIONS)
    project = _one(asm, STACK, "AWS::CodeBuild::Project")
    assert project["Properties"]["Environment"]["PrivilegedMode"] is False
    assert "IMAGE_REPO" not in _env(project) and _env(project)["SIDE"] == ("PLAINTEXT", "lake")
    assert not asm.resources("PhysicalAiAutoIngest", "AWS::ECR::Repository")
    # the explicit bucket form of the HyperPod captions makes it too
    explicit = cfn.synth(
        {
            "autoCaption": "false",
            "hyperpod": "true",
            "hyperpodLakeBucket": "pai-test-lake",
            "hyperpodLakeKeyArn": cfn.REPLICA_CONTEXT["replicaKeyArn"],
        }
    )
    assert STACK in explicit.templates


@pytest.mark.parametrize(
    "ctx", [{"autoCaption": "false"}, {"autoCaption": "false", "hyperpod": "true"}], ids=["no-captions", "hyperpod"]
)
def test_no_caption_path_makes_no_fill(ctx):
    asm = cfn.synth(ctx)
    assert STACK not in asm.templates
    assert not asm.resources("PhysicalAiAutoIngest", "AWS::ECR::Repository")
    assert "cache_fill.sh" not in _shipped(asm)


def test_the_setting_off_is_refused_while_a_caption_path_runs():
    """Each case: tests/test_context.py."""
    with pytest.raises(
        RuntimeError,
        match=r"-c lakeCacheFill=false \(\[tools\.lake-cache-fill\] enabled = false\) with \[stages\.captions\] "
        r"enabled \(-c autoCaption\): ",
    ):
        cfn.synth({"lakeCacheFill": "false"})


def _shipped(asm) -> dict[str, bytes]:
    """The files that PhysicalAiAutoIngest's PipelineCode puts under pipeline/ingest/ (name -> content)."""
    (dep,) = [
        r
        for lid, r in asm.resources("PhysicalAiAutoIngest", "Custom::CDKBucketDeployment").items()
        if lid.startswith("PipelineCode")
    ]
    files: dict[str, bytes] = {}
    for k in dep["Properties"]["SourceObjectKeys"]:
        d = asm.outdir / f"asset.{k.removesuffix('.zip')}"
        for p in sorted(p for p in d.rglob("*") if p.is_file()):
            files[p.relative_to(d).as_posix()] = p.read_bytes()
    return files


def test_ingest_ships_every_file_that_the_fill_reads(default_asm):
    """The caption image's build files have the sha256 of the list, so the fill's context check passes on the deployed
    copy."""
    shipped = _shipped(default_asm)
    reads = {
        cfn.render(r).rsplit("/pipeline/ingest/", 1)[1]
        for st in cfn.allow_statements_for_role(default_asm, STACK, "LakeCacheFillRole")
        for r in cfn.as_list(st["Resource"])
        if "/pipeline/ingest/" in cfn.render(r)
    }
    assert reads and reads <= set(shipped), sorted(reads - set(shipped))
    for name, path in {"cache_fill.sh": "scripts/cache_fill.sh", "hf_access.py": "scripts/hf_access.py"}.items():
        assert shipped[name] == (cfn.REPO_ROOT / path).read_bytes(), name
    for name, render in pins.LAKE_GENERATED.items():
        assert shipped[name].decode() == render(), name
    image = json.loads(shipped["lake_cache_manifest.json"])["images"]["caption"]
    assert image["tag"] == pins.caption_image()["tag"]
    assert {n: hashlib.sha256(shipped[n]).hexdigest() for n in image["files"]} == image["files"]
    assert shipped["pins.env"].decode() == pins.env_file()


def test_the_caption_job_runs_the_pinned_tag_of_its_own_repository(default_asm):
    """The account's build makes the image, so the synth knows its tag, not a digest (D5)."""
    tag = pins.caption_image()["tag"]
    ingest = default_asm.resources("PhysicalAiAutoIngest")
    (repo_lid,) = [lid for lid, r in ingest.items() if r["Type"] == "AWS::ECR::Repository"]
    (jd,) = [r for lid, r in ingest.items() if lid.startswith("CaptionJobDef")]
    image = jd["Properties"]["ContainerProperties"]["Image"]
    # <account>.dkr.ecr.<region>.<suffix>/<repository>:<tag>, the account and region from the repository's own ARN
    assert json.dumps({"Fn::GetAtt": [repo_lid, "Arn"]}) in json.dumps(image) and ".dkr.ecr." in cfn.render(image)
    assert cfn.render(image).endswith(f".${{AWS::URLSuffix}}/${{{repo_lid}}}:{tag}"), cfn.render(image)
    params = {
        r["Properties"]["Name"]: r["Properties"]["Value"] for r in ingest.values() if r["Type"] == "AWS::SSM::Parameter"
    }
    assert params[ssm_contract.param_name("ingest", "caption-image-tag")] == tag


def test_the_caption_repository_is_private_immutable_and_keeps_the_pinned_tag(default_asm):
    """A destroy deletes it with its images: a cache (D5)."""
    (repo,) = default_asm.resources("PhysicalAiAutoIngest", "AWS::ECR::Repository").values()
    p = repo["Properties"]
    assert p["RepositoryName"] == pins.CAPTION_IMAGE_REPO
    assert p["EncryptionConfiguration"] == {"EncryptionType": "KMS"} and p["ImageTagMutability"] == "IMMUTABLE"
    assert p["ImageScanningConfiguration"] == {"ScanOnPush": True} and "RepositoryPolicyText" not in p
    assert (repo["DeletionPolicy"], p["EmptyOnDelete"]) == ("Delete", True)
    rules = sorted(json.loads(p["LifecyclePolicy"]["LifecyclePolicyText"])["rules"], key=lambda r: r["rulePriority"])
    assert [r["selection"] for r in rules] == [
        {
            "tagStatus": "tagged",
            "tagPatternList": [pins.caption_image()["tag"]],
            "countType": "imageCountMoreThan",
            "countNumber": 1,
        },
        {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 2},
    ]


def test_the_caption_hosts_take_the_newest_gpu_ami_at_each_update(full_asm):
    """The image's CUDA needs a newer driver than the AMI of a CE's creation day. During an update a running job may run
    to its timeout_hours guard, up to the 360 minutes that AWS Batch allows (D13)."""
    ces = {
        cfn.base_id(lid): r["Properties"]
        for lid, r in full_asm.resources("PhysicalAiAutoIngest", "AWS::Batch::ComputeEnvironment").items()
    }
    for ce in ("CaptionCeSpot", "CaptionCeOnDemand"):
        assert ces[ce]["ComputeResources"]["UpdateToLatestImageVersion"] is True, ce
        assert ces[ce]["UpdatePolicy"] == {"JobExecutionTimeoutMinutes": 360}, ce
    for ce in ("AnonymiseCeSpot", "AnonymiseCeOnDemand"):
        assert "UpdateToLatestImageVersion" not in ces[ce]["ComputeResources"], ce


def test_the_secret_and_its_key_go_with_the_stack(default_asm):
    """A destroy deletes both, the key after 30 days (D7)."""
    secret = _one(default_asm, STACK, "AWS::SecretsManager::Secret")
    assert "Name" not in secret["Properties"] and "GenerateSecretString" in secret["Properties"]
    assert secret.get("DeletionPolicy") == "Delete"
    key = _one(default_asm, STACK, "AWS::KMS::Key")
    assert key["Properties"]["EnableKeyRotation"] is True and key["Properties"]["PendingWindowInDays"] == 30
    assert key.get("DeletionPolicy") == "Delete"
