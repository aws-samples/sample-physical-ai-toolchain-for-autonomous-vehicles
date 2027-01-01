"""A GPU start in a capacity reservation. One rule (stacks/sfn_runner/stages.py reservation_launch) serves the runner
Lambda and bin/run-gpu.sh. Offline (tests/sfn_fakes.py, a stub aws)."""

from __future__ import annotations

import datetime as dt
import json
import types

import pytest
from click.testing import CliRunner

import cfn
from helpers import SETTINGS_ENV, fake_aws_env, load_module, run_bash, write_exe
from pipeline_cli import cli
from pipeline_cli.core import runner
from pipeline_cli.lib import launch as lib
from sfn_fakes import ClientError, FakeEc2, FakeS3, launch, use, validate
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
RID = "cr-0123456789abcdef0"
NOW = dt.datetime(2026, 1, 5, 8, 0, tzinfo=dt.timezone.utc)


def _cr(**kw) -> dict:
    """An active On-Demand Capacity Reservation of a nurec type, one instance free."""
    return {
        "CapacityReservationId": RID,
        "InstanceType": "g6e.4xlarge",
        "AvailabilityZone": "us-east-2b",
        "InstancePlatform": "Linux/UNIX",
        "Tenancy": "default",
        "State": "active",
        "AvailableInstanceCount": 1,
        "TotalInstanceCount": 2,
        "EndDateType": "unlimited",
        "ReservationType": "default",
        "Tags": [{"Key": "Project", "Value": "pai-auto"}],
        **kw,
    }


def _block(end: dt.datetime, **kw) -> dict:
    return _cr(ReservationType="capacity-block", EndDateType="limited", EndDate=end.isoformat(), **kw)


def _check(cr: dict, wait_min: int = 60, stage: str = "nurec", azs=("us-east-2a", "us-east-2b")) -> dict:
    return S.reservation_launch(stage, {}, cr, azs, wait_min, "pai-auto", now=NOW)


@pytest.mark.parametrize(
    "cr, why",
    [
        (_cr(State="scheduled", StartDate="2026-01-06T11:30:00Z"), "starts at 2026-01-06 11:30 UTC"),
        (_cr(State="expired"), "is expired"),
        (_cr(Tags=[{"Key": "Project", "Value": "other"}]), "aws ec2 create-tags --resources " + RID),
        (_cr(InstancePlatform="Windows"), "is for Windows"),
        (_cr(Tenancy="dedicated"), "tenancy dedicated"),
        (_cr(InstanceType="m7i.large"), "a type that the stage does not run"),
        (_cr(AvailabilityZone="us-east-2c"), "an AZ without a private subnet"),
        (_cr(AvailableInstanceCount=0), "is full: 2 of 2"),
        (_block(NOW + dt.timedelta(minutes=20)), "EC2 terminates its instances from"),
    ],
)
def test_a_reservation_that_cannot_take_the_run_refuses_it_with_the_way_outside(cr, why):
    with pytest.raises(S.InvalidInput, match="nothing started") as e:
        _check(cr)
    assert why in str(e.value) and "--reservation none" in str(e.value) and "still bills" in str(e.value)


def test_a_reservation_sets_type_az_and_market_and_warns_when_it_ends_before_the_run():
    r = _check(_cr())
    assert (r["type"], r["az"], r["market"], r["warnings"]) == ("g6e.4xlarge", "us-east-2b", "on-demand", [])
    # EC2 empties a Capacity Block 30 minutes before its end, here inside the run's wait
    r = _check(_block(NOW + dt.timedelta(minutes=80)), wait_min=60)
    assert r["market"] == "capacity-block" and "the run can stop before its end" in r["warnings"][0]
    # an On-Demand Capacity Reservation that ends first: the instance runs on as On-Demand
    r = _check(_cr(EndDateType="limited", EndDate=(NOW + dt.timedelta(minutes=30)).isoformat()), wait_min=60)
    assert r["market"] == "on-demand" and "billed as On-Demand" in r["warnings"][0]


def test_a_reservation_takes_no_types_and_runs_on_ec2_only():
    assert S.reservation_request("nurec", "batch", "none", []) == ""
    with pytest.raises(S.InvalidInput, match="backend ec2 only"):
        S.reservation_request("nurec", "batch", RID, [])
    with pytest.raises(S.InvalidInput, match="give no TYPES"):
        S.reservation_request("nurec", "ec2", RID, ["g6e.8xlarge"])
    with pytest.raises(S.InvalidInput, match="cr-"):
        S.reservation_id("cr-x; rm")


def test_the_lambda_launches_once_into_the_reservation_and_never_waits(sfn_env):
    """A failed try is LaunchFailed: the state machine retries only GpuCapacityExhausted."""
    ec2, s3 = FakeEc2(), FakeS3()
    ec2.reservations[RID] = _block(dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1))
    use(ec2, s3)
    r = launch(reservation=RID)
    (c,) = ec2.calls
    assert c["CapacityReservationSpecification"] == {"CapacityReservationTarget": {"CapacityReservationId": RID}}
    assert c["InstanceMarketOptions"] == {"MarketType": "capacity-block"}
    assert (c["InstanceType"], c["SubnetId"], r["market"]) == ("g6e.4xlarge", "subnet-b", "capacity-block")
    assert [t["ResourceType"] for t in c["TagSpecifications"]] == ["instance", "volume"]

    full = FakeEc2(fail=lambda kw: ClientError("InsufficientInstanceCapacity", "reservation full"))
    full.reservations[RID] = _cr()
    s3 = FakeS3()
    use(full, s3)
    with pytest.raises(H.LaunchFailed, match="--reservation none"):
        launch(reservation=RID)
    assert len(full.calls) == 1 and "InstanceMarketOptions" not in full.calls[0]
    assert not any(s3.slots.values()), "the slot is free again"


def test_validate_refuses_a_reservation_before_any_gpu_starts(sfn_env):
    ec2 = FakeEc2()
    use(ec2, FakeS3())
    params = {"CLIP_ID": "25cd4769-5dcf-4b53-be9f-15bc7d5c1fe2"}
    with pytest.raises(S.InvalidInput, match="InvalidCapacityReservationId.NotFound"):
        validate("nurec", "ec2", params, reservation=RID)
    ec2.reservations[RID] = _cr(AvailableInstanceCount=0)
    with pytest.raises(S.InvalidInput, match="is full"):
        validate("nurec", "ec2", params, reservation=RID)
    with pytest.raises(S.InvalidInput, match="backend ec2 only"):
        validate("nurec", "batch", params, reservation=RID)
    assert not ec2.calls


def test_the_stage_machines_pass_the_reservation_and_iam_takes_only_tagged_ones(full_asm):
    states = dict(cfn.iter_states(cfn.state_machines(full_asm)["pai-auto-stage-nurec"]["asl"]))
    assert states["Defaults"]["Parameters"]["reservation"] == ""
    for name in ("Validate", "Ec2Launch"):
        assert states[name]["Parameters"]["reservation.$"] == "$.args.reservation", name
    sts = cfn.statements_for_role(full_asm, "PhysicalAiAutoOrchestration", "Ec2RunnerServiceRole")
    st = next(s for s in sts if s.get("Sid") == "RunInReservations")
    # this account's reservations only, not one that another account shares (RAM)
    assert cfn.render(st["Resource"]).endswith(f":{cfn.TEST_ACCOUNT}:capacity-reservation/*")
    assert st["Condition"] == {"StringEquals": {f"aws:ResourceTag/{S.RESERVATION_TAG}": "pai-auto"}}
    assert any("ec2:DescribeCapacityReservations" in cfn.as_list(s["Action"]) for s in sts)


def test_the_shell_reads_the_default_and_launches_in_the_capacity_block_market(tmp_path):
    """--reservation, else [global] gpu_reservation; none wins. bin/run-gpu.sh passes RES_ARGS the same way."""
    log = tmp_path / "aws.log"
    env = fake_aws_env(tmp_path, f'echo "$*" >> "{log}"; echo i-0abc')
    env["PAI_CONTEXT_JSON"] = json.dumps({"gpuReservation": RID})
    script = (
        '. "$1/bin/lib/launch.sh"; RESERVATION="$2" pai_reservation || exit 9; echo "res=$RES_ID"\n'
        "PAI_TAG_ARGS=(--tag-specifications x)\n"
        'pai_launch_first capacity-block g6e.4xlarge "subnet-b us-east-2b" "g6e.4xlarge us-east-2b" lt-0 -- '
        '--capacity-reservation-specification "CapacityReservationTarget={CapacityReservationId=$RES_ID}"\n'
        'echo "rc=$? $market"'
    )
    for given, want in (("", RID), ("none", ""), ("cr-00000000ffffffff0", "cr-00000000ffffffff0")):
        r = run_bash(script, ROOT, given, env=env, capture_output=True, text=True, timeout=30)
        assert f"res={want}\n" in r.stdout and r.stdout.endswith("rc=0 capacity-block\n"), r.stdout + r.stderr
    call = log.read_text().splitlines()[-1]
    assert "--instance-market-options MarketType=capacity-block" in call and "spot" not in call.lower()
    r = run_bash(script, ROOT, "cr-bad", env={**env, **SETTINGS_ENV}, capture_output=True, text=True, timeout=30)
    assert r.returncode == 9 and "(cr-…) or none" in r.stderr


def test_the_default_steps_aside_where_it_cannot_apply_and_a_full_reservation_returns_to_the_caller(tmp_path):
    """A code outside capacity_codes.txt returns 1, so that bin/run-gpu.sh records the run and prints the way out."""
    env = fake_aws_env(
        tmp_path, 'echo "An error occurred (ReservationCapacityExceeded) when calling RunInstances: full" >&2; exit 254'
    )
    env["PAI_CONTEXT_JSON"] = json.dumps({"gpuReservation": RID})
    script = (
        '. "$1/bin/lib/launch.sh"; RESERVATION="$2" pai_reservation || exit 9\n'
        'pai_reservation_off "--backend batch"; echo "off=$? res=$RES_ID"\n'
        'RES_ID="$2"; PAI_TAG_ARGS=(--tag-specifications x)\n'
        'pai_launch_first on-demand g6e.4xlarge "subnet-b us-east-2b" "g6e.4xlarge us-east-2b" lt-0\n'
        'echo "rc=$? $LAST_ERR"'
    )
    r = run_bash(script, ROOT, "", env=env, capture_output=True, text=True, timeout=30)
    assert "off=0 res=\n" in r.stdout and f"gpu_reservation {RID} of pai.toml is not used" in r.stderr, r.stderr
    r = run_bash(script, ROOT, RID, env=env, capture_output=True, text=True, timeout=30)
    assert f"off=1 res={RID}\n" in r.stdout and "rc=1 An error occurred (ReservationCapacityExceeded)" in r.stdout
    assert "ERROR" not in r.stderr, r.stderr
    # the fan-out starts its groups at the same time, so it refuses a --reservation before any AWS call
    env.pop("PAI_CONTEXT_JSON")
    r = run_bash(
        '"$1/bin/transfer-fanout.sh"',
        ROOT,
        env={**env, "CLIPS_PREFIX": "clips/d1/", "RESERVATION": RID},
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
    )
    assert r.returncode == 1 and "CLIPS_PREFIX one per group" in r.stderr, r.stderr


def test_parallel_alpasim_batch_launches_run_without_a_reservation(tmp_path, monkeypatch):
    """--parallel > 1 starts several run-gpu.sh at once."""
    ab = load_module("alpasim_batch_rsv", ROOT / "scripts/alpasim_batch.py")
    gpu = write_exe(
        tmp_path, "run-gpu.sh", 'echo "res=${RESERVATION:-}"; echo "[PHASE +1s] SUCCESS: done"\n', plain=True
    )
    monkeypatch.setattr(ab, "RUN_GPU", gpu)
    monkeypatch.delenv("RESERVATION", raising=False)
    (tmp_path / "b.yaml").write_text("runs:\n  - scenes: [clipgt-a]\n    drivers: [vavam]\n")
    run = ab.expand(ab.load_batch(tmp_path / "b.yaml"))[0]
    for parallel, want in ((2, "res=none\n"), (1, "res=\n")):
        args = types.SimpleNamespace(parallel=parallel, dry_run=False, region=None, harness=None, echo_withheld=False)
        ab.launch(run, args, tmp_path, 1)
        assert (tmp_path / "run-001.log").read_text().startswith(want), parallel


def test_pipeline_run_refuses_a_reservation_and_a_failed_plan_shows_the_way_outside(cli_calls, monkeypatch):
    r = CliRunner().invoke(
        cli.root, ["pipeline", "run", "--clips", "clips/x/", "--reservation", RID, "--region", "us-east-2"]
    )
    assert (
        r.exit_code == 1
        and "GPU Batch" in r.output
        and f"launch transfer --clips '<clip>' --reservation {RID}" in (r.output)
    ), r.output
    assert not cli_calls
    monkeypatch.setattr(runner, "run", lambda *a, **k: 1)  # the plan's dry run refused
    words = ["launch", "nurec", "--dataset-s3", "s3://b/datasets/x/", "--reservation", RID, "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, words)
    assert r.exit_code == 1, r.output
    line = next(x for x in r.output.splitlines() if x.startswith("without the reservation"))
    regions = "--region us-east-2 --src-region us-east-2"
    assert f"launch nurec {regions} --dataset-s3 s3://b/datasets/x/ --reservation none" in line
    assert RID not in line and "--yes" not in line


def test_the_default_reservation_comes_from_pai_toml(tmp_path, monkeypatch):
    toml = tmp_path / "pai.toml"
    toml.write_text(f'[global]\ngpu_reservation = "{RID}"\n')
    monkeypatch.setenv("PAI_CONFIG", str(toml))
    assert lib.reservation_of({}) == RID and lib.reservation_of({"RESERVATION": "none"}) == ""
    for steps_aside in ({"BACKEND": "batch"}, {"TYPES": "g6e.4xlarge"}):
        assert lib.reservation_of(steps_aside) == "", steps_aside
    # the Transfer fan-out drops it; a one-instance launch with a clips prefix keeps it
    assert lib.reservation_of({}, fanout=True) == "" and lib.reservation_of({"CLIPS_PREFIX": "clips/d1/"}) == RID
    # a failed plan of a command that is not a stage launch gets no `--reservation none` line
    monkeypatch.setattr(runner, "run", lambda *a, **k: 1)
    r = CliRunner().invoke(cli.root, ["pipeline", "summary", "pai-auto-transfer-x", "--region", "us-east-2"])
    assert r.exit_code == 1 and "without the reservation" not in r.output, r.output
