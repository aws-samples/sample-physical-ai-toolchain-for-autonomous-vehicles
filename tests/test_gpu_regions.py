"""-c gpuRegions: the GPU side in 1-2 regions. Each PhysicalAiAutoBase publishes the list in the SSM contract
(base/gpu-regions) for bin/transfer-hunter.sh and bin/run-gpu.sh."""

from __future__ import annotations

import re
import subprocess

import pytest

import cfn
import test_hardening as hardening
from helpers import SETTINGS_ENV, catalog_python, write_exe
from stacks import config, layout
from stacks.base_stack import catalog_env

SECOND = "us-west-2"
# repeated per region; the flag-gated ones only with their flag
GPU_SIDE = {
    "PhysicalAiAutoArtifacts",
    "PhysicalAiAutoBase",
    "PhysicalAiAutoNuRec",
    "PhysicalAiAutoAlpaSim",
    "PhysicalAiAutoTransfer",
    "PhysicalAiAutoAlpamayo",
    "PhysicalAiAutoGpuBatch",
}
GPU_SIDE_FLAGGED = {
    "PhysicalAiAutoCurate",
    "PhysicalAiAutoAutolabel",
    "PhysicalAiAutoAnnotation",
    "PhysicalAiAutoAutolabelTrain",
    "PhysicalAiAutoCacheFill",
    "PhysicalAiAutoTransferMultiview",
    "PhysicalAiAutoCosmos3",
    "PhysicalAiAutoAlpamayoExport",
    "PhysicalAiAutoRolloutJudge",
}
# per region too: the monitoring (-c ops=false drops it) and the VPC (none in attach mode, one region only)
PER_REGION = {"PhysicalAiAutoOps", "PhysicalAiAutoNetwork"}
TWO = {"gpuRegions": f"{cfn.TEST_REGION},{SECOND}"}


def _stacks(asm: cfn.Assembly) -> dict[str, tuple[str, str]]:
    """artifact id -> (environment, stack name)"""
    return {
        n: (a["environment"], a["properties"].get("stackName", n))
        for n, a in asm.manifest["artifacts"].items()
        if a.get("type") == "aws:cloudformation:stack"
    }


def _gpu_regions(asm: cfn.Assembly, stack: str) -> str:
    (value,) = [
        r["Properties"]["Value"]
        for r in asm.resources(stack, "AWS::SSM::Parameter").values()
        if r["Properties"]["Name"] == "/pai-auto/base/gpu-regions"
    ]
    return value


def test_default_is_one_region(default_asm):
    envs = {env for env, _ in _stacks(default_asm).values()}
    assert envs == {f"aws://{cfn.TEST_ACCOUNT}/{cfn.TEST_REGION}"}
    assert _gpu_regions(default_asm, "PhysicalAiAutoBase") == cfn.TEST_REGION


def test_explicit_single_region_is_the_default(default_asm):
    asm = cfn.synth({"gpuRegions": cfn.TEST_REGION})
    assert set(asm.templates) == set(default_asm.templates)
    for s in default_asm.templates:
        assert asm.templates[s] == default_asm.templates[s], s


def test_second_region_adds_the_gpu_side_with_suffixed_ids(default_asm):
    """The second region's stacks keep the stack names. The first region's logical IDs and types stay, so nothing
    there is replaced."""
    asm = cfn.synth(TWO)
    stacks = _stacks(asm)
    assert set(stacks) - set(default_asm.templates) == {f"{s}-{SECOND}" for s in GPU_SIDE | PER_REGION}
    for s in GPU_SIDE | PER_REGION:
        assert stacks[f"{s}-{SECOND}"] == (f"aws://{cfn.TEST_ACCOUNT}/{SECOND}", s)
        assert stacks[s] == (f"aws://{cfn.TEST_ACCOUNT}/{cfn.TEST_REGION}", s)
    for s in ("PhysicalAiAutoBase", f"PhysicalAiAutoBase-{SECOND}"):
        assert _gpu_regions(asm, s) == TWO["gpuRegions"]

    def shape(a, stack):
        return {lid: r["Type"] for lid, r in a.resources(stack).items() if lid != "CDKMetadata"}

    for s in default_asm.templates:
        assert shape(asm, s) == shape(default_asm, s), s


def test_second_region_with_flags():
    asm = cfn.synth({**cfn.ALL_FLAGS, **TWO, "dataLakeRead": "true"})
    added = set(asm.templates) - cfn.ALL_STACKS
    assert added == {f"{s}-{SECOND}" for s in GPU_SIDE | GPU_SIDE_FLAGGED | PER_REGION}
    assert not asm.errors
    hardening.test_no_public_ip_anywhere(asm)
    # the data lake read (a same-region SSM contract) stays in the primary region; both write status records to the
    # one catalogue, with its key through S3 of the home region
    pri = cfn.statements_for_role(asm, "PhysicalAiAutoBase", "GpuInstanceRole")
    sec = cfn.statements_for_role(asm, f"PhysicalAiAutoBase-{SECOND}", "GpuInstanceRole")

    def lake_reads(sts):
        return [s for s in sts if "datalake" in str(s) and s.get("Sid") not in ("CatalogStatus", "CatalogStatusKey")]

    assert lake_reads(pri) and not lake_reads(sec)
    for sts in (pri, sec):
        (key,) = [s for s in sts if s.get("Sid") == "CatalogStatusKey"]
        assert key["Condition"]["StringEquals"] == {"kms:ViaService": f"s3.{cfn.TEST_REGION}.amazonaws.com"}


def test_second_region_has_its_own_alerts_but_no_account_level_cost_resources():
    """EventBridge rules and the collector are regional; the cost resources are account-wide."""
    asm = cfn.synth({**TWO, "budget": "100", "alertEmail": "ops@example.com"})
    sec = f"PhysicalAiAutoOps-{SECOND}"
    rules = {r["Properties"].get("Description", "") for r in asm.resources(sec, "AWS::Events::Rule").values()}
    assert any("FAILED -> SNS" in d for d in rules) and any("collector" in d for d in rules), rules
    assert asm.resources(sec, "AWS::SNS::Subscription")
    for rtype in ("AWS::Budgets::Budget", "AWS::CE::AnomalyMonitor", "AWS::CE::AnomalySubscription"):
        assert not asm.resources(sec, rtype), rtype
        assert asm.resources("PhysicalAiAutoOps", rtype), rtype
    assert sec not in cfn.synth({**TWO, "ops": "false"}).templates


def test_every_base_names_the_data_lake_of_the_home_region_as_the_catalogue():
    """A second GPU region cannot read the home region's SSM contract, so scripts/catalog.env names the catalogue."""
    asm = cfn.synth(TWO)
    want = catalog_env(layout.bucket_name("datalake", cfn.TEST_ACCOUNT, cfn.TEST_REGION), cfn.TEST_REGION).encode()
    for stack in ("PhysicalAiAutoBase", f"PhysicalAiAutoBase-{SECOND}"):
        (dep,) = [
            r for lid, r in asm.resources(stack, "Custom::CDKBucketDeployment").items() if lid.startswith("Scripts")
        ]
        files = [
            asm.outdir / f"asset.{k.removesuffix('.zip')}" / "catalog.env"
            for k in dep["Properties"]["SourceObjectKeys"]
        ]
        assert [p.read_bytes() for p in files if p.is_file()] == [want], stack


def test_primary_gpu_region_can_differ_from_the_data_lake():
    stacks = _stacks(cfn.synth({"gpuRegions": SECOND}))
    assert stacks["PhysicalAiAutoIngest"][0].endswith(f"/{cfn.TEST_REGION}")
    for s in GPU_SIDE | {"PhysicalAiAutoDesktop", "PhysicalAiAutoOps"}:
        assert stacks[s] == (f"aws://{cfn.TEST_ACCOUNT}/{SECOND}", s)
    # one network in each region: the data lake region's has no suffix
    assert stacks["PhysicalAiAutoNetwork"][0].endswith(f"/{cfn.TEST_REGION}")
    assert stacks[f"PhysicalAiAutoNetwork-{SECOND}"] == (f"aws://{cfn.TEST_ACCOUNT}/{SECOND}", "PhysicalAiAutoNetwork")


@pytest.mark.parametrize(
    "gpu",
    [cfn.TEST_REGION, SECOND, f"{cfn.TEST_REGION},{SECOND}"],
    ids=["one-region", "lake-A-gpu-B", "lake-A-gpu-A-and-B"],
)
def test_each_side_has_its_fill_in_its_own_region(gpu):
    """The layouts of docs/design/cache-fill.md."""
    stacks = _stacks(cfn.synth({"gpuRegions": gpu, "cacheFill": "true"}))
    lake = f"aws://{cfn.TEST_ACCOUNT}/{cfn.TEST_REGION}"
    assert {n: v for n, v in stacks.items() if v[1] == "PhysicalAiAutoLakeCacheFill"} == {
        "PhysicalAiAutoLakeCacheFill": (lake, "PhysicalAiAutoLakeCacheFill")
    }
    fills = {env for env, name in stacks.values() if name == "PhysicalAiAutoCacheFill"}
    assert fills == {f"aws://{cfn.TEST_ACCOUNT}/{r}" for r in gpu.split(",")}


def test_bad_gpu_regions_fail_synth():
    """At most two regions; tests/test_context.py has the other refused values."""
    with pytest.raises(RuntimeError, match=re.escape("[global] gpu_regions")):
        cfn.synth({"gpuRegions": "us-east-2,us-west-2,us-east-1"})


@pytest.mark.parametrize(
    "ctx",
    [
        {"dataLakeRead": "true"},
        {"lineage": "true", "lineageRuns": "true"},
        {"hyperpod": "true", "hyperpodLake": "true"},
    ],
    ids=["dataLakeRead", "lineageRuns", "hyperpodLake"],
)
def test_same_region_contract_flags_need_the_data_lake_region_first(ctx):
    with pytest.raises(RuntimeError, match=re.escape(f"{config.line(list(ctx)[-1], True)} needs the first")):
        cfn.synth({"gpuRegions": f"{SECOND},{cfn.TEST_REGION}", **ctx})


@pytest.mark.parametrize(
    "flag,bucket,key,gate",
    [
        ("lineageRuns", "runsBucket", "runsKeyArn", "lineage"),
        ("hyperpodLake", "hyperpodLakeBucket", "hyperpodLakeKeyArn", "hyperpod"),
    ],
)
def test_contract_flag_and_explicit_bucket_are_alternatives(flag, bucket, key, gate):
    with pytest.raises(RuntimeError, match="are alternatives"):
        cfn.synth({gate: "true", flag: "true", bucket: "pai-test-lake", key: cfn.REPLICA_CONTEXT["replicaKeyArn"]})


def test_teardown_context_maps_the_stack_ids_to_its_region():
    """teardown.sh passes -c gpuRegions=$REGION, so it destroys that region's PhysicalAiAutoBase only.

    tests/test_search_runtime.py runs its dry run."""
    asm = cfn.synth({"gpuRegions": SECOND}, region=SECOND)
    assert _stacks(asm)["PhysicalAiAutoBase"][0] == f"aws://{cfn.TEST_ACCOUNT}/{SECOND}"


# --- launchers against a stub aws CLI: GPU regions from the contract, private subnets only ---
# FAKE_NO_LAKE=1: no datalake/bucket in the contract (tests/test_run_id_line.py uses the fixture too)
_STUB_AWS = r"""echo "aws $*" >> "$FAKE_LOG"
case "$*" in
  *"configure get region"*) echo us-east-2 ;;
  *"get-parameter"*"/base/gpu-regions"*) echo "us-east-2,us-west-2" ;;
  *"get-parameter"*"/transfer/launch-template-id"*) echo "lt-0abc" ;;
  *"get-parameter"*"/base/vpc-id"*) echo "vpc-0abc" ;;
  *"get-parameter"*"/artifacts/bucket"*) echo "pai-test-artifacts" ;;
  *"get-parameter"*"/datalake/bucket"*) [ -z "${FAKE_NO_LAKE:-}" ] && echo "pai-test-lake" && exit 0
    echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *"get-parameter"*"/base/private-subnet-ids"*) echo "subnet-0a,subnet-0b" ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *"describe-capacity-reservations"*) printf 'us-east-2b\tp5.4xlarge\n' ;;
  *"describe-subnets"*) printf 'subnet-0a\tus-east-2b\nsubnet-0b\tus-east-2c\n' ;;
  *"run-instances"*"--dry-run"*) echo "An error occurred (DryRunOperation) Request would have succeeded" >&2; exit 254 ;;
  *"run-instances"*) echo "i-0123456789abcdef0" ;;
  *) echo None ;;
esac
"""


@pytest.fixture()
def stub_aws(tmp_path):
    bindir = tmp_path / "stub"
    bindir.mkdir()
    write_exe(bindir, "aws", _STUB_AWS)
    log = tmp_path / "aws.log"

    def run(script: str, *args, **extra):
        log.write_text("")
        (tmp_path / "allocate.log").unlink(missing_ok=True)  # catalog_python's record of the allocate calls
        env = {
            **SETTINGS_ENV,
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "FAKE_LOG": str(log),
            "HUNTER_DIR": str(tmp_path / "hunt"),
            "NOTIFY": "0",
            "PYTHON": str(catalog_python(bindir)),
            **extra,
        }
        # the launchers' shebang interpreter, as on the operator's computer
        r = subprocess.run(
            ["/bin/bash", str(cfn.REPO_ROOT / "bin" / script), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return r, log.read_text().splitlines()

    return run


def test_transfer_hunter_takes_the_contract_regions_and_the_private_subnets_of_each(stub_aws):
    """bin/lib/launch.sh pai_private_subnets; tests/test_network_attach.py checks its filters. The hunter launches
    from the launch template only."""
    r, calls = stub_aws("transfer-hunter.sh", "2099-01-01 00:00")
    assert r.returncode == 0, r.stderr  # the stub's first run-instances "hits"
    assert any("--region us-east-2 ssm get-parameter --name /pai-auto/base/gpu-regions" in c for c in calls), calls
    for region in ("us-east-2", "us-west-2"):
        assert any(f"--region {region} ssm get-parameter --name /pai-auto/base/private-subnet-ids" in c for c in calls)
        assert any(
            f"--region {region} ec2 describe-subnets" in c and "Name=subnet-id,Values=subnet-0a,subnet-0b" in c
            for c in calls
        ), calls
    launches = [c for c in calls if "run-instances" in c]
    assert launches and all("LaunchTemplateId=lt-0abc" in c and "--subnet-id subnet-0" in c for c in launches)
    assert not any("--associate-public-ip-address" in c or "--image-id" in c for c in calls)


def test_launch_transfer_cb_defaults_to_a_private_subnet_and_rejects_others(stub_aws):
    r, calls = stub_aws("launch-transfer-cb.sh", "cr-0abc", "us-east-2")
    assert r.returncode == 0, r.stderr
    launch = [c for c in calls if "run-instances" in c and "--dry-run" not in c]
    assert len(launch) == 1 and "--subnet-id subnet-0a" in launch[0] and "LaunchTemplateId=lt-0abc" in launch[0]
    assert "MarketType=capacity-block" in launch[0] and "--instance-type p5.4xlarge" in launch[0]
    r, calls = stub_aws("launch-transfer-cb.sh", "cr-0abc", "us-east-2", "subnet-public")
    assert r.returncode == 1 and "not a PhysicalAiAutoBase private subnet" in r.stderr
    assert not [c for c in calls if "run-instances" in c]
